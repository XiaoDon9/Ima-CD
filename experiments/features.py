"""Query-embedding analysis (Figs. 9-12): t-SNE coordinates, nearest-neighbour statistics,
confusion matrices of the seed-46 checkpoints, and class-wise rates across all seeds.

Embeddings are the unit-normalized query features (Ima-CD z_q, DANN encoder features).
t-SNE: Euclidean distance, PCA initialization, perplexity 30, 1000 iterations (the
scikit-learn default), random_state 42. Neighbours use the original 256-d space. WT
projections cover the three test speeds; the power-split projection adds the source-speed
queries so that their labels can be compared with the 8000 rpm predictions.

Example: python -m experiments.features --runs outputs/main
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.manifold import TSNE

from . import common
from .noise import evaluate, load_evaluation_data

MODELS = ("dann", "imacd", "imacd_mlp")
NEIGHBOURS = 10


def nearest(embeddings, queries, candidates):
    """Indices of the 10 nearest candidates (Euclidean) for each query, excluding the query itself."""
    q, c = embeddings[queries].astype(np.float64), embeddings[candidates].astype(np.float64)
    distances = (q * q).sum(1)[:, None] + (c * c).sum(1)[None, :] - 2 * q @ c.T
    distances[queries[:, None] == candidates[None, :]] = np.inf
    return candidates[np.argsort(distances, axis=1, kind="stable")[:, :NEIGHBOURS]]


def neighbour_rows(dataset, model, embeddings, labels, speeds, target):
    rows = []
    if dataset == "power":
        source = np.flatnonzero(~target)
        for label in np.unique(labels[target]):
            queries = np.flatnonzero(target & (labels == label))
            found = labels[nearest(embeddings, queries, source)]
            for neighbour_label in np.unique(labels[source]):
                rows.append(dict(dataset=dataset, model=model, statistic="source_neighbour_label_share",
                                 query_class=common.classes(dataset)[label],
                                 neighbour_class=common.classes(dataset)[neighbour_label],
                                 share_pct=100 * float((found == neighbour_label).mean()),
                                 queries_with_all_neighbours=int((found == neighbour_label).all(1).sum())))
        return rows
    everyone = np.arange(len(labels))
    cross_speed = [np.mean(labels[nearest(embeddings, np.array([i]), everyone[speeds != speeds[i]])] == labels[i])
                   for i in everyone]
    same_state = [np.mean(speeds[nearest(embeddings, np.array([i]), everyone[labels == labels[i]])] == speeds[i])
                  for i in everyone]
    rows.append(dict(dataset=dataset, model=model, statistic="other_speed_neighbours_same_label",
                     share_pct=100 * float(np.mean(cross_speed))))
    rows.append(dict(dataset=dataset, model=model, statistic="same_state_neighbours_same_speed",
                     share_pct=100 * float(np.mean(same_state))))
    return rows


def confusion_rows(dataset, model, seed, labels, predictions, speeds):
    names = common.classes(dataset)
    rows = []
    for speed in ["all"] + sorted(set(speeds.tolist())):
        keep = np.ones(len(labels), bool) if speed == "all" else speeds == speed
        for t in range(len(names)):
            for p in range(len(names)):
                rows.append(dict(dataset=dataset, model=model, seed=seed, test_speed=speed, true_class=names[t],
                                 predicted_class=names[p], count=int(((labels == t) & (predictions == p) & keep).sum())))
    return rows


def main(argv=None):
    p = common.parser(__doc__, "features")
    p.add_argument("--runs", type=Path, default=Path("outputs") / "main", help="output root of experiments.main")
    p.add_argument("--analysis-seed", type=int, default=46, help="training seed of the analysed checkpoints")
    args = p.parse_args(argv)
    common.setup(args)
    neighbours, confusions, rates = [], [], []
    for dataset in args.datasets:
        root = common.data_root(args, dataset)
        target_data = load_evaluation_data(dataset, root)
        source_data = load_evaluation_data(dataset, root, common.train_speeds(dataset)) if dataset == "power" else None
        for model in MODELS:
            for seed in args.seeds:
                _, test = common.run(dataset, model, seed, root, args.runs, args.device)
                cm = np.asarray(test["confusion"], dtype=float)
                for t, row in enumerate(cm):
                    for q, count in enumerate(row):
                        rates.append(dict(dataset=dataset, model=model, seed=seed,
                                          true_class=common.classes(dataset)[t],
                                          predicted_class=common.classes(dataset)[q],
                                          rate_pct=100 * count / row.sum()))
            path, _ = common.run(dataset, model, args.analysis_seed, root, args.runs, args.device)
            network = common.load_model(dataset, model, path, args.device)
            parts = [(target_data, True)] + ([(source_data, False)] if source_data is not None else [])
            results = [(evaluate(network, data, dataset, model, args.analysis_seed, args.device), data, is_target)
                       for data, is_target in parts]
            embeddings = np.concatenate([r["embeddings"] for r, _, _ in results])
            labels = np.concatenate([d.labels for _, d, _ in results])
            predictions = np.concatenate([np.asarray(r["predictions"]) for r, _, _ in results])
            speeds = np.concatenate([[common.speed_of(dataset, x) for x in d.query_domains] for _, d, _ in results])
            target = np.concatenate([np.full(len(d.labels), t) for _, d, t in results])
            neighbours += neighbour_rows(dataset, model, embeddings, labels, speeds, target)
            confusions += confusion_rows(dataset, model, args.analysis_seed, labels[target],
                                         predictions[target], speeds[target])
            xy = TSNE(n_components=2, perplexity=30, init="pca", metric="euclidean",
                      learning_rate="auto", random_state=42).fit_transform(embeddings)
            common.write_csv(args.output / f"tsne_{dataset}_{model}_seed{args.analysis_seed}.csv", [
                dict(x=float(a), y=float(b), true_class=common.classes(dataset)[t], speed=int(s),
                     predicted_class=common.classes(dataset)[q], target_speed=bool(g))
                for (a, b), t, s, q, g in zip(xy, labels, speeds, predictions, target)])
            print(f"[features] {dataset} {model} seed={args.analysis_seed} done", flush=True)
    common.write_csv(args.output / "neighbours.csv", neighbours)
    common.write_csv(args.output / "confusion.csv", confusions)
    common.write_csv(args.output / "class_rates.csv",
                     common.summarize(rates, ("dataset", "model", "true_class", "predicted_class"), ("rate_pct",)))


if __name__ == "__main__":
    main()
