"""Test-time Gaussian noise (Fig. 14, Tables S4-S6) and reference-only noise with K=1/3 (Table 4, Table S7).

Noise is added to raw windows before preprocessing. Each physical window gets one
realization (seed 2026), rescaled for every SNR and shared by all methods. Scopes:
'query' perturbs queries; 'joint' also perturbs the healthy references that a method
reads; 'reference' perturbs only the K references of linear Ima-CD, whose scale is then
estimated from those K noisy windows. Checkpoints are those of experiments.main
(missing ones are trained).

Example: python -m experiments.noise --datasets wt1,wt2,power --seeds 42-51 --runs outputs/main
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from imacd.pairing import HEALTHY_LABEL, reference_partition
from imacd.training import metrics
from . import common

SNRS = (15, 10, 5, 0)
REFERENCES = 3


@dataclass
class EvaluationData:
    queries: np.ndarray
    labels: np.ndarray
    query_domains: np.ndarray
    query_windows: np.ndarray
    references: np.ndarray
    reference_domains: np.ndarray
    reference_windows: np.ndarray
    _noise: dict = field(default_factory=dict, repr=False)

    def sampled_references(self, seed):
        """The evaluation reference triplets: seeded per (training seed, query index), as in testing."""
        pools = {int(d): np.flatnonzero(self.reference_domains == d) for d in np.unique(self.reference_domains)}
        return np.stack([np.random.default_rng(np.random.SeedSequence([seed, i])).choice(
            pools[int(d)], REFERENCES, replace=True) for i, d in enumerate(self.query_domains)])

    def noisy(self, references, snr_db, noise_seed):
        waves = self.references if references else self.queries
        if (noise_seed, references) not in self._noise:
            domains = self.reference_domains if references else self.query_domains
            windows = self.reference_windows if references else self.query_windows
            labels = np.zeros(len(waves), dtype=np.int64) if references else self.labels
            self._noise[noise_seed, references] = np.stack([
                noise_at_zero_db(w, noise_seed, int(d), int(y), int(i))
                for w, d, y, i in zip(waves, domains, labels, windows)])
        return waves + self._noise[noise_seed, references] * np.float32(10.0 ** (-snr_db / 20.0))


def noise_at_zero_db(wave, noise_seed, domain, label, window):
    """Zero-mean Gaussian noise with the same RMS as the raw window (0 dB)."""
    rng = np.random.default_rng(np.random.SeedSequence([noise_seed, domain, label, window]))
    noise = rng.standard_normal(len(wave))
    noise -= noise.mean()
    noise *= np.sqrt(np.mean(np.square(wave, dtype=np.float64))) / np.sqrt(np.mean(noise ** 2))
    return noise.astype(np.float32)


def load_evaluation_data(dataset, data_root, speeds=None):
    """Raw queries and reserved healthy references in the order used for testing."""
    q, y, qd, qw, r, rd, rw = [], [], [], [], [], [], []
    for label in range(len(common.classes(dataset))):
        for speed in speeds or common.test_speeds(dataset):
            waves = common.read_windows(dataset, data_root, label, speed)
            domain = common.domain_id(dataset, speed)
            selection = np.arange(len(waves))
            if label == HEALTHY_LABEL:
                ref, selection = reference_partition(len(waves), domain)
                r.append(waves[ref]), rd.append(np.full(len(ref), domain)), rw.append(ref)
            q.append(waves[selection]), y.append(np.full(len(selection), label))
            qd.append(np.full(len(selection), domain)), qw.append(selection)
    return EvaluationData(*(np.concatenate(v) for v in (q, y, qd, qw, r, rd, rw)))


def normalization_for(dataset, model):
    if model in common.ALIGNMENT:
        return "pool_healthy" if dataset == "power" else "window"
    return "paired_healthy" if dataset == "power" or model in ("imacd", "imacd_mlp") else "window"


def noise_targets(scope, model, normalization):
    """(queries noisy, references noisy) for the signals the method actually reads."""
    reads_references = model in ("concat", "siamese", "imacd", "imacd_mlp") or normalization != "window"
    return scope in ("query", "joint"), scope in ("joint", "reference") and reads_references


def _center(x):
    return x - x.mean(axis=-1, keepdims=True)


def _std(x):
    return x.std(axis=-1, keepdims=True) + 1e-6


@torch.inference_mode()
def evaluate(network, data, dataset, model, seed, device, *, scope="clean", snr_db=None, k=REFERENCES,
             noise_seed=2026, batch_size=64, clean_anchors=None):
    normalization = normalization_for(dataset, model)
    query_noise, reference_noise = noise_targets(scope, model, normalization)
    queries = data.noisy(False, snr_db, noise_seed) if query_noise else data.queries
    references = data.noisy(True, snr_db, noise_seed) if reference_noise else data.references
    paired = model not in common.ALIGNMENT
    if paired:
        ref_indices = data.sampled_references(seed)
    elif normalization == "pool_healthy":
        pool = {d: np.float32(references[data.reference_domains == d].std() + 1e-6)
                for d in np.unique(data.reference_domains)}
        pool_std = np.asarray([pool[d] for d in data.query_domains])[:, None]
    predictions, anchors, embeddings = [], [], []
    for start in range(0, len(data.labels), batch_size):
        window = slice(start, start + batch_size)
        query = queries[window]
        if paired:
            normal = references[ref_indices[window, :k]]
            if normalization == "window":
                normal, query = _center(normal) / _std(normal), _center(query) / _std(query)
            else:
                scale = _std(normal.reshape(len(normal), -1))
                normal, query = _center(normal) / scale[:, :, None], _center(query) / scale
            output = network(torch.from_numpy(normal).to(device), torch.from_numpy(query[:, None]).to(device))
        else:
            std = pool_std[window] if normalization == "pool_healthy" else _std(query)
            output = network(torch.from_numpy(_center(query) / std)[:, None].to(device))
        predictions.append(output["logits"].argmax(dim=1).cpu().numpy())
        embeddings.append(output["feat" if model in common.ALIGNMENT else "z_q"].cpu())
        if model in ("imacd", "imacd_mlp"):
            anchors.append(output["z_n"].cpu())
    result = metrics(data.labels, np.concatenate(predictions), len(common.classes(dataset)))
    result["anchors"] = torch.cat(anchors) if anchors else None
    result["embeddings"] = torch.cat(embeddings).numpy()
    if clean_anchors is not None:
        cosine = torch.nn.functional.cosine_similarity(result["anchors"], clean_anchors, dim=1)
        result["anchor_shift"] = float((1.0 - cosine.clamp(-1.0, 1.0)).mean())
    return result


def main(argv=None):
    p = common.parser(__doc__, "noise")
    p.add_argument("--models", type=common.choices(common.METHODS), default=common.METHODS)
    p.add_argument("--runs", type=Path, default=Path("outputs") / "main", help="output root of experiments.main")
    p.add_argument("--noise-seed", type=int, default=2026)
    args = p.parse_args(argv)
    common.setup(args)
    rows = []
    for dataset in args.datasets:
        root = common.data_root(args, dataset)
        data = load_evaluation_data(dataset, root)
        for model in args.models:
            for seed in args.seeds:
                path, test = common.run(dataset, model, seed, root, args.runs, args.device)
                network = common.load_model(dataset, model, path, args.device)
                case = dict(dataset=dataset, model=model, seed=seed)

                def record(scope, snr_db, k, result, **extra):
                    rows.append(dict(case, scope=scope, snr_db=snr_db, k=k, n=result["n"],
                                     accuracy_pct=100 * result["accuracy"], macro_f1_pct=100 * result["macro_f1"],
                                     **extra))

                clean = evaluate(network, data, dataset, model, seed, args.device)
                if clean["predictions"] != test["predictions"]:
                    raise RuntimeError(f"Clean evaluation differs from the run's test result: {path}")
                record("clean", None, REFERENCES, clean)
                for scope in ("query", "joint"):
                    for snr in SNRS:
                        record(scope, snr, REFERENCES, evaluate(network, data, dataset, model, seed, args.device,
                                                                scope=scope, snr_db=snr, noise_seed=args.noise_seed))
                if model == "imacd":
                    clean_k = {1: evaluate(network, data, dataset, model, seed, args.device, k=1), REFERENCES: clean}
                    for snr in (None,) + SNRS:
                        pair = clean_k if snr is None else {
                            k: evaluate(network, data, dataset, model, seed, args.device, scope="reference",
                                        snr_db=snr, k=k, noise_seed=args.noise_seed,
                                        clean_anchors=clean_k[k]["anchors"]) for k in (1, REFERENCES)}
                        for k in (1, REFERENCES):
                            extra = dict(anchor_shift=pair[k].get("anchor_shift", 0.0))
                            if k == REFERENCES:
                                extra["k3_minus_k1_accuracy_pp"] = 100 * (pair[3]["accuracy"] - pair[1]["accuracy"])
                            record("reference_only", snr, k, pair[k], **extra)
                print(f"[noise] {dataset} {model} seed={seed} done", flush=True)
                common.write_csv(args.output / "per_seed.csv", rows)
    common.write_csv(args.output / "summary.csv", common.summarize(
        rows, ("dataset", "model", "scope", "snr_db", "k"),
        ("accuracy_pct", "macro_f1_pct", "anchor_shift", "k3_minus_k1_accuracy_pp")))


if __name__ == "__main__":
    main()
