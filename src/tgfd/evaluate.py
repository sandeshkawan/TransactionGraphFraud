"""Imbalance-aware evaluation: PR-AUC, precision/recall at thresholds, precision@K, confusion
matrices, false-positive rate, ROC-AUC (secondary), and per-period stability."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def threshold_for_recall(y: np.ndarray, score: np.ndarray, target_recall: float) -> float:
    """Highest threshold whose recall on (validation) data is still >= target_recall."""
    p, r, thr = precision_recall_curve(y, score)
    ok = np.where(r[:-1] >= target_recall)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def at_threshold(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = score >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {
        "threshold": round(float(thr), 6), "flagged": tp + fp,
        "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if tp else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else float("nan"),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def at_k(y: np.ndarray, score: np.ndarray, k: int) -> dict:
    k = min(k, len(y))
    top = np.argsort(-score, kind="stable")[:k]
    hits = int((y[top] == 1).sum())
    return {"k": k, "precision_at_k": hits / k if k else float("nan"),
            "recall_at_k": hits / max(int((y == 1).sum()), 1), "positives_found": hits}


def evaluate(y: np.ndarray, score: np.ndarray, thresholds: dict[str, float], top_k: list[int]) -> dict:
    y = np.asarray(y).astype(int); score = np.asarray(score, dtype=float)
    res = {
        "n": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, score)) if y.sum() else float("nan"),
        "roc_auc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan"),
        "thresholds": {name: at_threshold(y, score, t) for name, t in thresholds.items()},
        "top_k": [at_k(y, score, k) for k in top_k],
    }
    return res


def per_period(df: pd.DataFrame, score_col: str, thr: float, period_col: str = "time_step") -> pd.DataFrame:
    rows = []
    for p, g in df.groupby(period_col):
        y = g["label"].astype(int).to_numpy(); s = g[score_col].to_numpy()
        pred = s >= thr
        rows.append({
            period_col: p, "n_labelled": len(g), "positives": int(y.sum()),
            "pr_auc": average_precision_score(y, s) if y.sum() else np.nan,
            "recall": (pred & (y == 1)).sum() / y.sum() if y.sum() else np.nan,
            "precision": (pred & (y == 1)).sum() / pred.sum() if pred.sum() else np.nan,
        })
    return pd.DataFrame(rows)


def pr_curve_points(y, score, max_points: int = 300) -> pd.DataFrame:
    p, r, _ = precision_recall_curve(np.asarray(y).astype(int), score)
    idx = np.unique(np.linspace(0, len(p) - 1, min(max_points, len(p))).astype(int))
    return pd.DataFrame({"recall": r[idx], "precision": p[idx]})
