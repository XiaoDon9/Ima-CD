# Cross-domain diagnostics via imagination

PyTorch implementation of **Ima-CD** for low-to-high-speed fault diagnosis with
healthy references at the target speed, together with the comparison methods,
ablations and analyses of the paper. Experiments cover the public WT planetary
gearbox (installations WT-1 and WT-2) and a three-branch power-split gearbox.

## Setup

Tested with Python 3.9 and PyTorch 2.0.1. Install a PyTorch build suitable
for your hardware, then:

```powershell
pip install -r requirements.txt
```

## Data

**WT planetary gearbox.** Download the
[WT dataset](https://github.com/Liudd-BJUT/WT-planetary-gearbox-dataset) and
set `WT_DATA_ROOT` (or pass `--wt-root`) to a folder organized as
`<class>\<installation>\*_<speed>.MAT`, with classes `healthy`, `broken`,
`missing_tooth`, `root_crack` and `wear`, installations `1` and `2`, and
speeds 20–55 Hz. Vibration is read from the second column of `Data`.

**Power-split gearbox.** The recordings are not public; they are available
from the corresponding author on reasonable request. Set
`POWER_SPLIT_DATA_ROOT` (or pass `--power-root`) to a folder containing
`npz\<class>__<rpm>r_200Nm__S4_Z.npz` for classes `normal`, `crack`,
`pitting` and `wear` at 1000, 3000, 6000 and 8000 rpm. Each file holds the
Z-axis acceleration of measurement point 4 (65 536 Hz) as the 1-D array `vib`.

Each recording contributes its first 160 nonoverlapping 4096-sample windows.
Training uses 20/25/30/35 Hz (WT) or 1000/3000 rpm, checkpoints are selected at
40 Hz or 6000 rpm, and testing uses 45/50/55 Hz or 8000 rpm. At every speed,
32 healthy windows form a fixed reference pool disjoint from the healthy
queries; each query is paired with three references from the pool at its speed.

## Reproducing the paper

Run from the repository root. Every command accepts `--datasets wt1,wt2,power`,
`--seeds 42-51` (default), `--device` and `--output`, and resumes finished runs.

| Paper | Command | Main output |
|---|---|---|
| Fig. 7 and Table S8; ablations A1–A8 (Fig. 8, Table S9) | `python -m experiments.main` | `outputs\main\summary.csv` |
| Training-speed coverage (Fig. 13, Tables S1–S3) and speed comparisons | `python -m experiments.coverage` | `outputs\coverage\*.csv` |
| Test-time noise (Fig. 14, Tables S4–S6) and reference-only noise (Table 4, Table S7) | `python -m experiments.noise` | `outputs\noise\summary.csv` |
| Embeddings, neighbours and confusion matrices (Figs. 9–12) | `python -m experiments.features` | `outputs\features\*.csv` |
| Parameters and MACs (Table 2) | `python -m experiments.complexity` | printed table |

`experiments.noise` and `experiments.features` evaluate the checkpoints in
`--runs` (default `outputs\main`) and train any that are missing.
`experiments.coverage --analyze-only` recomputes its summaries from
`per_seed.csv`.

Model names are `cnn`, `concat` (R-Concat), `siamese`, `dann`, `coral`,
`msdal`, `imacd` (linear maps) and `imacd_mlp`. The ablations of linear
Ima-CD are:

| Name | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 |
|---|---|---|---|---|---|---|---|---|
| `mapping` | linear | linear | linear | linear | fixed | all_class | fixed | all_class |
| `variant` | no_mi | no_diversity | no_both | no_alignment | no_alignment | no_alignment | full | full |

GPU training uses cuDNN's default kernels, as for the paper. These are not
deterministic, so a rerun with the same seed can differ from the published run;
`--deterministic` makes reruns repeatable.

## Python API

```python
from imacd import Experiment, train
import power_split

result = train(Experiment(data_root=r"D:\datasets\WT", installation=1, mapping="mlp", seed=42),
               output_dir=r"outputs\runs")
result = power_split.train(power_split.PowerExperiment(data_root=r"D:\datasets\power_split", seed=42),
                           output_dir=r"outputs\runs")
print(result["test"]["accuracy"])
```

DANN, CORAL and MSDAL are trained with `baselines.train(baselines.default_config(...))`
and `power_split.baselines.train(...)`.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests use synthetic signals and do not need the recordings.

## License

Code is licensed under [MIT](LICENSE). The WT dataset is subject to its
providers' terms.
