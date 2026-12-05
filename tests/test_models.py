import unittest

import torch
import torch.nn.functional as F

from imacd import Experiment, ImaCD
from imacd.losses import MINE, healthy_alignment, map_diversity, objective
from imacd.training import build_model as build_imacd
from baselines import default_config
from baselines.losses import coral_loss, ramp_lambda
from baselines.models import build_model, grad_reverse
from baselines.paired import PairedClassifier
from baselines.training import alignment_loss
from power_split import PowerExperiment
from power_split.model import PowerImaCD

torch.set_num_threads(2)


class ModelTests(unittest.TestCase):
    def test_regularization_models_and_gradients(self):
        for variant in ("full", "no_mi", "no_diversity", "no_both"):
            with self.subTest(variant=variant):
                cfg = Experiment(variant=variant, embed_dim=8, backbone_channels=8)
                model = ImaCD(5, 8, 8)
                critic = MINE(8, 8) if variant != "no_both" else None
                refs, query, y = torch.randn(5, 3, 128), torch.randn(5, 1, 128), torch.arange(5)
                out = model(refs, query)
                self.assertEqual(model.label_weights.shape, (4, 8, 8))
                for matrix in model.label_weights:
                    torch.testing.assert_close(matrix.T @ matrix, torch.eye(8), atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(out["anchors"][:, 0], out["z_n"])
                loss, terms = objective(out, y, model.label_weights, critic,
                                        mi_weight=cfg.mi_weight, diversity_weight=cfg.diversity_weight)
                torch.testing.assert_close(
                    loss, terms["classification"] + cfg.alignment_weight * terms["alignment"]
                    + cfg.mi_weight * terms["mi"] + cfg.diversity_weight * terms["diversity"])
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()
                                    if p.grad is not None))

    def test_regularizer_formulas(self):
        critic = MINE(8, 8)
        query, anchor = torch.randn(5, 8), torch.randn(5, 8)
        torch.manual_seed(71)
        actual = critic(query, anchor)
        torch.manual_seed(71)
        joint = critic.t(torch.cat([query, anchor], -1)).mean()
        marginal = critic.t(torch.cat([query, anchor[torch.randperm(5)]], -1))
        expected = -(joint - (marginal.clamp(-20, 20).exp().mean() + 1e-8).log())
        torch.testing.assert_close(actual, expected)
        matrices = torch.ones(3, 8, 8, requires_grad=True)
        self.assertAlmostEqual(map_diversity(matrices).item(), 2 ** .5 - 1e-6, places=5)
        self.assertEqual(map_diversity(matrices[:1]).item(), 0)

    def test_mapping_variants(self):
        refs, query, labels = torch.randn(5, 3, 128), torch.randn(5, 1, 128), torch.arange(5)
        for mapping in ("linear", "mlp", "fixed", "all_class"):
            for variant in ("full", "no_alignment"):
                with self.subTest(mapping=mapping, variant=variant):
                    cfg = Experiment(mapping=mapping, variant=variant, embed_dim=8, backbone_channels=8)
                    model = build_imacd(cfg)
                    output = model(refs, query)
                    if mapping == "all_class":
                        torch.testing.assert_close(output["anchors"], torch.einsum(
                            "bd,cde->bce", output["z_n"], model.label_weights))
                    elif mapping == "fixed":
                        model.eval()
                        other = model(refs * 2 + torch.randn_like(refs), query)
                        torch.testing.assert_close(model(refs, query)["anchors"], other["anchors"])
                        self.assertEqual(hasattr(model, "normal_encoder"), variant == "full")
                    else:
                        torch.testing.assert_close(output["anchors"][:, 0], output["z_n"])
                    loss, _ = objective(output, labels, model.diversity_parameters(), MINE(8, 8),
                                        alignment_weight=cfg.alignment_weight)
                    loss.backward()
                    self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_power_split_model(self):
        refs, query = torch.randn(4, 3, 128), torch.randn(4, 1, 128)
        mlp = PowerImaCD(4, 8, 8, "mlp")
        self.assertIs(mlp.normal_encoder, mlp.query_encoder)
        self.assertTrue(any(isinstance(m, torch.nn.GroupNorm) for m in mlp.modules()))
        hidden = mlp.mapping_nets[0][0].weight
        torch.testing.assert_close(hidden.T @ hidden, 2 * torch.eye(8), atol=1e-5, rtol=1e-5)
        self.assertEqual(mlp.diversity_parameters().shape, (3, 2 * 8 * 8 + 2 * 8))
        for alignment in (True, False):
            model = PowerImaCD(4, 8, 8, "fixed", alignment=alignment)
            out = model(refs, query)
            constant = F.normalize(model.fixed_seed, dim=-1).expand(4, -1)
            torch.testing.assert_close(out["anchors"][:, 0], constant)
            self.assertEqual(torch.allclose(out["z_n"], constant), not alignment)
        self.assertEqual(PowerExperiment(variant="no_both").mi_weight, 0)

    def test_paired_and_alignment_baselines(self):
        for method in ("dann", "coral", "msdal"):
            for norm in ("batch", "group"):
                model = build_model(method, 5, 8, channels=8, disc_hidden=8, n_domains=2, encoder_norm=norm)
                cfg = default_config(method)
                feat, y, d = model.features(torch.randn(4, 1, 128)), torch.arange(4), torch.tensor([0, 1, 0, 1])
                alignment_loss(model, cfg, feat, y, d, 1.0, 2).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            single = build_model(method, 5, 8, channels=8, disc_hidden=8, n_domains=1)
            feat = single.features(torch.randn(4, 1, 128))
            torch.testing.assert_close(alignment_loss(single, cfg, feat, torch.arange(4), torch.zeros(4, dtype=torch.long), 1.0, 1),
                                       F.cross_entropy(single.classify(feat), torch.arange(4)))
        for method in ("query", "concat", "siamese"):
            PairedClassifier(method, 5, 8, 8)(torch.randn(4, 3, 128), torch.randn(4, 1, 128))["logits"].sum().backward()

    def test_training_speed_subsets(self):
        self.assertEqual([default_config(train_speeds=s).batch_size for s in ((20,), (20, 25), (20, 25, 30))],
                         [64, 64, 63])
        self.assertEqual(Experiment(train_speeds=(35, 20)).train_speeds, (20, 35))
        self.assertNotEqual(Experiment(train_speeds=(20,)).name, Experiment().name)
        for bad in ((), (40,), (20, 20)):
            with self.assertRaises(ValueError):
                Experiment(train_speeds=bad)

    def test_adaptation_losses(self):
        x = torch.randn(4, 8, requires_grad=True)
        grad_reverse(x, 0.5).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, -0.5))
        self.assertEqual(coral_loss(x, x).item(), 0)
        self.assertAlmostEqual(ramp_lambda(0), 0)
        self.assertGreater(ramp_lambda(1), 0.99)

    def test_alignment_definition_and_no_healthy_batch(self):
        out = dict(z_n=torch.randn(4, 8), z_q=torch.randn(4, 8), logits=torch.randn(4, 5, requires_grad=True))
        y = torch.tensor([0, 1, 0, 2])
        expected = (1 - F.cosine_similarity(out["z_q"][[0, 2]], out["z_n"][[0, 2]], dim=-1)).mean()
        torch.testing.assert_close(healthy_alignment(out["z_q"], out["z_n"], y), expected)
        loss, terms = objective(out, torch.ones(4, dtype=torch.long), torch.randn(4, 8, 8),
                                mi_weight=0, diversity_weight=0)
        torch.testing.assert_close(loss, terms["classification"])
        with self.assertRaises(ValueError):
            objective(out, y, torch.randn(4, 8, 8))

    def test_reject_invalid_configuration(self):
        for kwargs in (dict(variant="missing"), dict(installation=3), dict(temperature=0),
                       dict(variant="no_mi", model_type="query"), dict(mine_hidden=0),
                       dict(mapping="missing"), dict(mapping="mlp", model_type="query")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Experiment(**kwargs)
