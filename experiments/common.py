"""Model registry, run management and result tables shared by the paper experiments."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev

import torch

import baselines
import power_split
from baselines.evaluation import load_model as load_wt_alignment
from imacd import Experiment, train as train_wt
from imacd import config as WT
from imacd.data import find_mat, read_segments
from imacd.training import load_model as load_wt_paired, metrics
from power_split import baselines as power_baselines
from power_split import config as PC
from power_split.data import windows as power_windows
from power_split.training import load_model as load_power_paired

DATASETS = ("wt1", "wt2", "power")
METHODS = ("cnn", "concat", "siamese", "dann", "coral", "msdal", "imacd", "imacd_mlp")
ALIGNMENT = ("dann", "coral", "msdal")
PAIRED_TYPES = {"cnn": "query", "concat": "concat", "siamese": "siamese"}
# Paper ablation labels (Table 3) as (fault mapping, objective variant) of linear Ima-CD.
ABLATIONS = {"A1": ("linear", "no_mi"), "A2": ("linear", "no_diversity"), "A3": ("linear", "no_both"),
             "A4": ("linear", "no_alignment"), "A5": ("fixed", "no_alignment"),
             "A6": ("all_class", "no_alignment"), "A7": ("fixed", "full"), "A8": ("all_class", "full")}
MODELS = METHODS + tuple(ABLATIONS)
SEEDS = WT.SEEDS


def classes(dataset):
    return PC.CLASSES if dataset == "power" else WT.CLASSES


def train_speeds(dataset):
    return PC.TRAIN_SPEEDS if dataset == "power" else WT.TRAIN_SPEEDS


def test_speeds(dataset):
    return PC.TEST_SPEEDS if dataset == "power" else WT.TEST_SPEEDS


def domain_id(dataset, speed):
    return PC.domain_id(speed) if dataset == "power" else WT.domain_id(int(dataset[-1]), speed)


def speed_of(dataset, domain):
    return domain % 10000 if dataset == "power" else domain % 1000


def read_windows(dataset, data_root, label, speed):
    """The first 160 nonoverlapping raw windows of one class and speed."""
    if dataset == "power":
        return power_windows(data_root, PC.CLASSES[label], speed)
    return read_segments(find_mat(data_root, WT.CLASSES[label], int(dataset[-1]), speed), 160)


def make_config(dataset, model, seed, data_root, device, speeds=None):
    speeds = tuple(speeds or train_speeds(dataset))
    if model in ALIGNMENT:
        if dataset == "power":
            return power_baselines.default_config(model, data_root=data_root, seed=seed, device=device,
                                                  train_speeds=speeds)
        return baselines.default_config(model, installation=int(dataset[-1]), data_root=data_root,
                                        seed=seed, device=device, train_speeds=speeds)
    mapping, variant = ABLATIONS.get(model, ("mlp" if model == "imacd_mlp" else "linear", "full"))
    model_type = PAIRED_TYPES.get(model, "imacd")
    settings = dict(data_root=data_root, mapping=mapping, variant=variant, model_type=model_type,
                    train_speeds=speeds, seed=seed, device=device)
    if dataset == "power":
        return power_split.PowerExperiment(**settings)
    # WT paired controls keep window z-scoring and their recorded learning rate.
    if model_type != "imacd":
        settings.update(input_normalization="window", lr=1e-3)
    return Experiment(installation=int(dataset[-1]), **settings)


def _run_dir(dataset, model, cfg, output):
    if model in ALIGNMENT:
        name = (power_baselines if dataset == "power" else baselines.training).run_name(cfg)
    else:
        name = cfg.name
    return Path(output) / dataset / name


def run(dataset, model, seed, data_root, output, device, speeds=None):
    """Train one model unless its finished run exists; return the run directory and test metrics."""
    cfg = make_config(dataset, model, seed, data_root, device, speeds)
    path = _run_dir(dataset, model, cfg, output)
    if (path / "metrics.json").is_file():
        return path, json.loads((path / "metrics.json").read_text(encoding="utf-8"))["test"]
    if path.exists():
        raise RuntimeError(f"Incomplete run directory; delete it to retrain: {path}")
    if model in ALIGNMENT:
        package = power_baselines if dataset == "power" else baselines
        checkpoint = package.train(cfg, path.parent)
        test = package.evaluate(checkpoint, device=device)
        (path / "metrics.json").write_text(json.dumps(dict(cfg=vars(cfg), test=test), indent=1), encoding="utf-8")
    else:
        test = (power_split.train if dataset == "power" else train_wt)(cfg, path.parent)["test"]
    return path, test


def load_model(dataset, model, path, device):
    """Load the selected (best-validation) checkpoint of one run in evaluation mode."""
    checkpoint = Path(path) / "best.pt"
    if model in ALIGNMENT:
        loader = power_baselines.load_model if dataset == "power" else load_wt_alignment
    else:
        loader = load_power_paired if dataset == "power" else load_wt_paired
    return loader(checkpoint, device)[0]


def per_speed(dataset, test):
    """Metrics for all test queries and for each test speed."""
    rows = [dict(test_speed="all", **{k: test[k] for k in ("accuracy", "macro_f1", "n")})]
    speeds = [speed_of(dataset, d) for d in test["domains"]]
    for speed in sorted(set(speeds)):
        keep = [i for i, s in enumerate(speeds) if s == speed]
        part = metrics([test["labels"][i] for i in keep], [test["predictions"][i] for i in keep],
                       len(classes(dataset)))
        rows.append(dict(test_speed=speed, **{k: part[k] for k in ("accuracy", "macro_f1", "n")}))
    return rows


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, keys, measures):
    """Mean and sample standard deviation of each measure across rows sharing `keys`."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for key, members in groups.items():
        summary = dict(zip(keys, key), n_seeds=len(members))
        for measure in measures:
            values = [float(r[measure]) for r in members if r.get(measure) not in (None, "")]
            summary[measure + "_mean"] = mean(values) if values else None
            summary[measure + "_sd"] = stdev(values) if len(values) > 1 else None
        out.append(summary)
    return out


def choices(allowed):
    def parse(text):
        values = tuple(v.strip() for v in text.split(",") if v.strip())
        if not values or set(values) - set(allowed):
            raise argparse.ArgumentTypeError("choose from " + ",".join(allowed))
        return values
    return parse


def seeds(text):
    if "-" in text:
        low, high = map(int, text.split("-"))
        return tuple(range(low, high + 1))
    return tuple(int(v) for v in text.split(","))


def parser(description, output):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--datasets", type=choices(DATASETS), default=DATASETS)
    p.add_argument("--seeds", type=seeds, default=SEEDS, help="e.g. 42-51 or 42,46")
    p.add_argument("--wt-root", default=os.environ.get("WT_DATA_ROOT", WT.DATA_ROOT))
    p.add_argument("--power-root", default=os.environ.get("POWER_SPLIT_DATA_ROOT", PC.DATA_ROOT))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=Path("outputs") / output)
    p.add_argument("--deterministic", action="store_true",
                   help="use deterministic cuDNN kernels so that reruns are repeatable")
    return p


def setup(args):
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def data_root(args, dataset):
    return args.power_root if dataset == "power" else args.wt_root
