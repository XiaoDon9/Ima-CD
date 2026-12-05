"""Main comparison (Fig. 7, Table S8) and ablations A1-A8 (Fig. 8, Table S9).

Example: python -m experiments.main --datasets wt1,wt2,power --seeds 42-51
"""
from __future__ import annotations

from . import common


def main(argv=None):
    p = common.parser(__doc__, "main")
    p.add_argument("--models", type=common.choices(common.MODELS), default=common.MODELS,
                   help="methods (" + ",".join(common.METHODS) + ") and ablations A1-A8")
    args = p.parse_args(argv)
    common.setup(args)
    rows = []
    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                _, test = common.run(dataset, model, seed, common.data_root(args, dataset),
                                     args.output, args.device)
                rows.append(dict(dataset=dataset, model=model, seed=seed, n=test["n"],
                                 accuracy_pct=100 * test["accuracy"], macro_f1_pct=100 * test["macro_f1"]))
                print(f"[main] {dataset} {model} seed={seed} accuracy={rows[-1]['accuracy_pct']:.2f}% "
                      f"macro-F1={rows[-1]['macro_f1_pct']:.2f}%", flush=True)
                common.write_csv(args.output / "per_seed.csv", rows)
    common.write_csv(args.output / "summary.csv",
                     common.summarize(rows, ("dataset", "model"), ("accuracy_pct", "macro_f1_pct")))


if __name__ == "__main__":
    main()
