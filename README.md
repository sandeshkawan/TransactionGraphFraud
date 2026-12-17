# Transaction Graph Fraud Detection

An educational portfolio project. It **ranks transactions for human review** by combining each
transaction's own features with its relationships in a transaction graph, and it compares a
non-graph baseline against a graph-based model on public benchmarks, using time-based, leakage-checked
evaluation.

> **A high score is a review signal, not proof of fraud.** This is a research prototype. It does not
> block payments or accuse anyone, and benchmark results do not transfer automatically to real banks.

## What's inside

| Path | Purpose |
|---|---|
| `config.yaml` | data paths, splits, thresholds, top-K, random seed |
| `src/tgfd/download.py` | downloads public data (no login) or prints manual steps; writes `data/manifest.json` with URLs, dates, licences and SHA-256 |
| `src/tgfd/load.py` | reads raw files exactly as published |
| `src/tgfd/harmonize.py` | maps each dataset onto the canonical schema |
| `src/tgfd/graph.py` | graph construction (transaction graph / account graph), point-in-time look-ups, neighbourhoods |
| `src/tgfd/features.py` | leak-safe features and time-based splits |
| `src/tgfd/train.py` | trains baseline and graph models, runs leakage and seed checks, saves reports |
| `src/tgfd/evaluate.py` | PR-AUC, precision/recall at thresholds, precision@K, confusion matrix, FPR, ROC-AUC |
| `src/tgfd/synthetic.py` | generates the clearly labelled synthetic demo dataset |
| `app/dashboard.py` | Streamlit dashboard |
| `docs/DATASETS.md` | dataset research, comparison table, citations, licences, decisions |
| `docs/DATA_CARD.md` | sources, canonical schema, transformations, limitations |
| `docs/MODEL_CARD.md` | models, evaluation results, intended use, limitations |
| `reports/<dataset>/` | metrics.json, PR curves and recall-over-time plots |
| `tests/` | point-in-time (leakage) unit tests |

## Datasets in one paragraph
**Elliptic** (real Bitcoin transaction graph, CC BY-NC-ND 4.0) is the primary benchmark and downloads
automatically. **IBM AMLworld HI-Small** (synthetic bank transfers, CDLA-Sharing-1.0) is supported as a
separate benchmark, but Kaggle requires a login, so you download one file by hand. A **synthetic demo**
dataset is generated locally. The datasets are **never merged**, because their labels mean different
things and they share no identifiers. Details and citations are in [docs/DATASETS.md](docs/DATASETS.md).

## Setup (Windows PowerShell)

Requires Python 3.10 or newer (tested with 3.13). CPU only.

```powershell
cd D:\TransactionGraphFraud
```

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

If PowerShell blocks script activation, you don't need to activate: the commands above and below call
the venv's `python.exe` directly.

## Run

**1. Get the data**

```powershell
.\.venv\Scripts\python.exe -m tgfd.download --dataset elliptic
```

```powershell
.\.venv\Scripts\python.exe -m tgfd.download --dataset synthetic_demo
```

Optional, IBM AMLworld (needs a free Kaggle account; the command prints the exact steps and then
verifies the file once you have placed `HI-Small_Trans.csv` in `data\raw\ibm_aml_hi_small\`):

```powershell
.\.venv\Scripts\python.exe -m tgfd.download --dataset ibm_aml_hi_small
```

**2. Build the canonical tables and features, then train and evaluate** (one dataset per command)

```powershell
.\.venv\Scripts\python.exe -m tgfd.train --dataset elliptic
```

```powershell
.\.venv\Scripts\python.exe -m tgfd.train --dataset synthetic_demo
```

```powershell
.\.venv\Scripts\python.exe -m tgfd.train --dataset ibm_aml_hi_small
```

Elliptic takes about a minute, mostly reading the 690 MB CSV. IBM HI-Small (about 5M rows) needs
several GB of RAM and a few minutes.

**3. Tests**

```powershell
.\.venv\Scripts\python.exe tests\test_point_in_time.py
```

**4. Dashboard**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\dashboard.py
```

The dashboard opens at http://localhost:8501. Pick a dataset in the sidebar; synthetic data is marked
in red. You can view the dataset size, label balance, split and metrics; filter by time or date,
amount and risk score; open a flagged transaction to see its graph neighbourhood; and see which
features drove its score.

## Graph design and prediction unit
- **Elliptic:** node = transaction; directed edge = BTC flowing from one transaction to a later one.
  **One prediction = one transaction.** Graph features aggregate only *parent* (earlier) transactions.
- **IBM / synthetic:** node = pseudonymous account; directed, timestamped edge = transfer.
  **One prediction = one transfer.** Features use only transfers *strictly before* that transfer.

## Results summary (test split)

| Dataset | Model | PR-AUC | ROC-AUC | Recall / FPR at tuned threshold |
|---|---|---|---|---|
| Elliptic (steps 35-49) | baseline | 0.630 | 0.876 | 0.72 / 15.4% |
| Elliptic | graph | 0.602 | 0.887 | 0.58 / 4.8% |
| Elliptic | all features (**leaky upper bound**) | 0.789 | 0.930 | n/a |
| Synthetic demo (**not real**) | baseline | 0.547 | 0.973 | 0.70 / 2.3% |
| Synthetic demo (**not real**) | graph | 0.819 | 0.994 | 0.73 / 0.26% |

On Elliptic, the leak-safe graph model has about the same PR-AUC as the baseline (0.60 each,
averaged over 5 seeds), but it raises far fewer false positives at a slightly lower recall. All models
break down after the dark-market shutdown at step 43. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
for the full analysis.

## Data and licence notes
- Raw and processed data, and trained models, are git-ignored. Re-create them with the commands above.
- Elliptic data is CC BY-NC-ND 4.0: non-commercial use only; cite Weber et al. (2019) and Elliptic.
- IBM AMLworld data is CDLA-Sharing-1.0; cite Altman et al. (2023).
- The repo contains no API keys, passwords or tokens, and none are needed.
