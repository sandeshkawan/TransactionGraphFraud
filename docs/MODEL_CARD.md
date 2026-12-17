# Model card

## Intended use
An **educational research prototype**. It ranks transactions so that a human analyst can decide
which ones to review first. It does **not** block payments, does not accuse anyone, and can't
guarantee that it detects fraud. A high score is a review signal, not proof of anything. Benchmark
results do not transfer automatically to a real bank's data.

**Out of scope:** automated decisions about people or accounts, production deployment, and any use
of Elliptic data for commercial purposes (CC BY-NC-ND 4.0).

## Models
Both models are scikit-learn `HistGradientBoostingClassifier` with identical settings (CPU only,
`class_weight="balanced"`, early stopping, seed 42). Only the input features differ, so the
comparison isolates the effect of the graph information.

| Model | Elliptic features | Account-graph features (IBM / synthetic) |
|---|---|---|
| **baseline** (non-graph) | f2-f22: the transaction's own local features (21) | amount (log), payment format, currency, cross-currency, same bank, self-transfer, hour, weekday, round amount, sender's prior out-count, hours since sender's previous payment, amount vs sender's prior mean, sender out-count in the last 24h and 168h (14) |
| **graph** | baseline + f95-f130 (Elliptic's backward/parent aggregates) + in-degree, parents-with-parents, and mean of parents' local features 1 and 2 hops back (101) | baseline + sender's incoming history and pass-through ratio, receiver's in/out history and whether it's a new account, 24h/168h fan-in/fan-out windows, distinct counterparties (1 and 2 hops), repeat-pair count, and reverse-pair count (cycle hint) (36) |
| graph_propagation_only (Elliptic ablation) | baseline + only this project's own propagated parent features (65) | n/a |
| upper_bound_all_features_LEAKY (Elliptic) | all f2-f166, **including future-information columns**. Shown only as an upper bound | n/a |

### Leakage controls
- Features never use labels.
- Account features use only transfers strictly before the scored transfer's timestamp (same-minute
  transfers excluded). This is unit-tested in `tests/test_point_in_time.py`.
- Elliptic: only parent (earlier) transactions are aggregated. f23-f94 and f131-f166 are excluded from
  the leak-safe models, and the time step (f1) is not a feature.
- Time-based splits. The threshold is tuned on validation only, and test is used once.
- Shuffled-label check: models trained on permuted labels should score about the base rate.

## Evaluation results (test split, run on 17 Dec 2026)

### Elliptic (public benchmark): train steps 1-29, val 30-34, test 35-49
Test set: 16,670 labelled transactions, 1,083 illicit (base rate 6.5%). 50,834 unlabelled test transactions are scored but not evaluated.

| Model | PR-AUC | ROC-AUC | Tuned thr. | Precision | Recall | FPR | Precision@100 | Precision@500 |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.630 | 0.876 | 0.413 | 0.244 | 0.717 | 15.4% | 0.98 | 0.90 |
| **graph** | 0.602 | **0.887** | 0.284 | **0.458** | 0.581 | **4.8%** | 0.97 | 0.88 |
| graph_propagation_only | 0.572 | 0.872 | 0.373 | 0.322 | 0.613 | 9.0% | 0.91 | 0.87 |
| upper bound (LEAKY) | 0.789 | 0.930 | 0.984 | 0.992 | 0.646 | 0.04% | 1.00 | 0.99 |

Seed stability over 5 seeds: baseline PR-AUC 0.598 ± 0.023, graph 0.603 ± 0.008.
Confusion matrices at the tuned threshold: baseline TP 776 / FP 2,402 / FN 307 / TN 13,185; graph TP 629 / FP 745 / FN 454 / TN 14,842.

**Reading the Elliptic results honestly**
- Graph features **did not improve PR-AUC** on the test period. Over 5 seeds the two models are
  within noise (0.60 vs 0.60). On validation the graph model looked much better (0.82 vs 0.69), so
  the extra features fit the earlier periods and didn't carry over. That is a typical temporal
  distribution-shift failure.
- The graph model is more conservative. At the threshold tuned for 70% validation recall, it raises
  about **69% fewer false positives** (745 vs 2,402) but misses more illicit transactions (recall
  0.58 vs 0.72). Which is better depends on how many alerts the review team can handle.
- **All models fail after the dark-market shutdown (steps 43-49):** recall drops below about 20%,
  as the original paper also reported. New behaviour that isn't in the training data goes undetected.
- The leaky upper bound (0.79 PR-AUC) shows how much published Elliptic results can be inflated by
  future-information columns.
- The shuffled-label check averaged 0.21 PR-AUC against a validation base rate of 0.17 (3 runs: 0.24,
  0.25, 0.14). The validation set is small (3,513 rows) and noisy. I treat this as a minor caveat
  rather than evidence of leakage, since labels never enter the features.

### Synthetic demo (NOT real data): chronological 60/20/20
Test set: 12,163 transfers, 128 injected-pattern positives (base rate 1.05%).

| Model | PR-AUC | ROC-AUC | Tuned thr. | Precision | Recall | FPR | Precision@100 |
|---|---|---|---|---|---|---|---|
| baseline | 0.547 | 0.973 | 0.366 | 0.245 | 0.695 | 2.3% | 0.63 |
| graph | **0.819** | 0.994 | 0.950 | 0.752 | 0.734 | 0.26% | 0.84 |

On the synthetic data the graph features help a lot (0.83 vs 0.55 mean over 5 seeds), because the
injected patterns (fan-in, fan-out, cycles, chains) are relational by design. This only shows that
the pipeline works; it is **not** evidence of real-world performance. The top features include
payment format and amount, which the generator makes too easy to spot.

### IBM AMLworld HI-Small
Not run here, because the data needs a Kaggle login. After a manual download, run
`python -m tgfd.train --dataset ibm_aml_hi_small`. For context, the IBM paper reports minority-class F1
of roughly 0.29-0.63 on HI-Small depending on the model (from the paper's Table 2; not reproduced here).

## Thresholds
- `fixed_0.5` and `fixed_0.8` are reported for reference. Scores come from class-balanced training,
  so they are **not calibrated probabilities**.
- `tuned_on_val_recall_0.7` is the highest threshold that reaches 70% recall on validation. Recall on
  test can be lower because of drift.
- `top_k`: precision and recall if a team can review only K cases in the whole test period.

## Limitations and failure modes
- Concept drift (new typologies, market events) breaks the models. Retraining and monitoring would be
  needed in any real setting.
- Elliptic labels come from Elliptic's own attribution and cover only 23% of transactions. The
  unlabelled majority may contain undetected illicit activity.
- Explanations in the dashboard are occlusion-based (score change when one feature is set to its
  training median). They are approximate and not causal.
- No fairness analysis is possible: the datasets contain no demographic attributes, which is expected
  for this data. Real deployments would need one.
