"""Training-speed coverage (Fig. 13, Tables S1-S3) and the training-speed comparisons.

Each model is retrained on every nonempty subset of source speeds (15 per WT
installation, 3 for the power-split gearbox); validation and test speeds are fixed.
For each k, metrics are averaged over equally weighted subsets within a seed and then
across seeds. `--analyze-only` recomputes the summaries from an existing per_seed.csv.

Example: python -m experiments.coverage --datasets wt1,wt2,power --seeds 42-51
"""
from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import random
from statistics import mean, stdev

from . import common

PROPOSED = ("imacd", "imacd_mlp")
SHIFTED_PAIR = ("20-25", "30-35")
REPLICATES = 4000


def speed_subsets(dataset):
    speeds = common.train_speeds(dataset)
    return [subset for k in range(1, len(speeds) + 1) for subset in combinations(speeds, k)]


def bootstrap(values, identity):
    """Two-sided 95% percentile interval of the mean over training seeds resampled with replacement."""
    if len(values) < 3 or stdev(values) <= 1e-12:
        return None, None
    rng = random.Random(int(sha256(repr(identity).encode()).hexdigest()[:16], 16))
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(REPLICATES))
    return draws[int(.025 * (REPLICATES - 1))], draws[int(.975 * (REPLICATES - 1))]


def comparison_key(dataset, proposed, baseline, metric, k):
    # Seeds the bootstrap; the strings follow the original analysis so published intervals reproduce.
    domain = "private" if dataset == "power" else dataset
    return ("speed_sensitivity", domain, domain, "healthy", "all", proposed, baseline, metric, k)


def analyze(rows, output):
    pooled = [dict(r, k=int(r["k"]), seed=int(r["seed"]), accuracy_pct=float(r["accuracy_pct"]),
                   macro_f1_pct=float(r["macro_f1_pct"])) for r in rows if str(r["test_speed"]) == "all"]
    groups = {}
    for r in pooled:
        groups.setdefault((r["dataset"], r["model"], r["k"], r["seed"]), []).append(r)
    seed_means = [dict(dataset=d, model=m, k=k, seed=s, n_subsets=len(members),
                       **{x: mean(r[x] for r in members) for x in ("accuracy_pct", "macro_f1_pct")})
                  for (d, m, k, s), members in sorted(groups.items())]
    common.write_csv(output / "coverage_summary.csv",
                     common.summarize(seed_means, ("dataset", "model", "k"), ("accuracy_pct", "macro_f1_pct")))

    index = {(r["dataset"], r["model"], r["train_speeds"], r["seed"]): r for r in pooled}
    gaps = []
    for dataset, proposed, k in sorted({(r["dataset"], r["model"], r["k"]) for r in pooled if r["model"] in PROPOSED}):
        for baseline in sorted({r["model"] for r in pooled if r["dataset"] == dataset} - set(PROPOSED)):
            for metric in ("accuracy_pct", "macro_f1_pct"):
                by_seed = {}
                for (d, m, speeds, seed), row in index.items():
                    other = index.get((d, baseline, speeds, seed))
                    if d == dataset and m == proposed and row["k"] == k and other is not None:
                        by_seed.setdefault(seed, []).append(row[metric] - other[metric])
                deltas = [mean(by_seed[s]) for s in sorted(by_seed)]
                if not deltas:
                    continue
                low, high = bootstrap(deltas, comparison_key(dataset, proposed, baseline, metric, k))
                gaps.append(dict(dataset=dataset, proposed=proposed, baseline=baseline, metric=metric, k=k,
                                 n_seeds=len(deltas), gap_mean_pp=mean(deltas),
                                 gap_sd_pp=stdev(deltas) if len(deltas) > 1 else None,
                                 ci95_low_pp=low, ci95_high_pp=high))
    common.write_csv(output / "paired_gaps.csv", gaps)

    shifts = []
    seeds = sorted({r["seed"] for r in pooled})
    for dataset, model in sorted({(r["dataset"], r["model"]) for r in pooled if r["dataset"] != "power"}):
        far, near = ((dataset, model, speeds) for speeds in SHIFTED_PAIR)
        values = [index[near + (s,)]["accuracy_pct"] - index[far + (s,)]["accuracy_pct"]
                  for s in seeds if far + (s,) in index and near + (s,) in index]
        if values:
            shifts.append(dict(dataset=dataset, model=model, farther=SHIFTED_PAIR[0], nearer=SHIFTED_PAIR[1],
                               n_seeds=len(values), nearer_minus_farther_accuracy_pp=mean(values)))
    common.write_csv(output / "speed_shift.csv", shifts)
    common.write_csv(output / "per_speed_summary.csv",
                     common.summarize(rows, ("dataset", "model", "train_speeds", "test_speed"),
                                      ("accuracy_pct", "macro_f1_pct")))


def main(argv=None):
    p = common.parser(__doc__, "coverage")
    p.add_argument("--models", type=common.choices(common.METHODS), default=common.METHODS)
    p.add_argument("--analyze-only", action="store_true")
    args = p.parse_args(argv)
    common.setup(args)
    if args.analyze_only:
        analyze(common.read_csv(args.output / "per_seed.csv"), args.output)
        return
    rows = []
    for dataset in args.datasets:
        for speeds in speed_subsets(dataset):
            for model in args.models:
                for seed in args.seeds:
                    _, test = common.run(dataset, model, seed, common.data_root(args, dataset),
                                         args.output / "runs", args.device, speeds)
                    for part in common.per_speed(dataset, test):
                        rows.append(dict(dataset=dataset, model=model, train_speeds="-".join(map(str, speeds)),
                                         k=len(speeds), seed=seed, test_speed=part["test_speed"], n=part["n"],
                                         accuracy_pct=100 * part["accuracy"], macro_f1_pct=100 * part["macro_f1"]))
                    print(f"[coverage] {dataset} {model} speeds={speeds} seed={seed} "
                          f"accuracy={rows[-len(common.test_speeds(dataset)) - 1]['accuracy_pct']:.2f}%", flush=True)
                    common.write_csv(args.output / "per_seed.csv", rows)
    analyze(rows, args.output)


if __name__ == "__main__":
    main()
