"""Train the baseline and graph models for ONE dataset, evaluate them, and save artefacts.

Models (both are scikit-learn HistGradientBoostingClassifier, CPU only, identical settings, so the
comparison isolates the effect of graph features):
  * baseline - transaction-level features only (no relationships to other transactions/accounts)
  * graph    - baseline + graph-neighbourhood features (leak-safe, historical only)
  * upper_bound_all_features_LEAKY (Elliptic only) - all 165 published features, including
    columns Elliptic says contain future information. Reported ONLY as an optimistic upper bound.

Training uses labelled rows of the train split only. The validation split picks the
"tuned" threshold. The test split is touched once, for the final report.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from .config import dataset_cfg, load_config, models_dir, processed_dir, reports_dir
from .evaluate import evaluate, per_period, pr_curve_points, threshold_for_recall

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def make_model(seed: int, cfg: dict) -> HistGradientBoostingClassifier:
    m = cfg["model"]
    return HistGradientBoostingClassifier(
        max_iter=m["max_iter"], learning_rate=m["learning_rate"], max_leaf_nodes=m["max_leaf_nodes"],
        l2_regularization=m["l2_regularization"], early_stopping=m["early_stopping"],
        validation_fraction=0.1, n_iter_no_change=30, class_weight=m["class_weight"], random_state=seed,
    )


def leakage_checks(df: pd.DataFrame, groups: dict, dataset: str) -> dict:
    checks = {}
    tcol = "time_step"
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    checks["train_before_val_before_test"] = bool(tr[tcol].max() <= va[tcol].min() and va[tcol].max() <= te[tcol].min())
    checks["no_label_columns_in_features"] = all("label" not in c for g in groups.values() for c in g)
    if dataset == "elliptic":
        from .load import ELLIPTIC_ADDRESS_FUTURE, ELLIPTIC_FORWARD_FUTURE
        bad = set(ELLIPTIC_ADDRESS_FUTURE) | set(ELLIPTIC_FORWARD_FUTURE)
        checks["leak_safe_sets_exclude_future_columns"] = not (bad & (set(groups["baseline"]) | set(groups["graph"])))
        checks["time_step_not_a_feature"] = "f1" not in set(groups["baseline"]) | set(groups["graph"])
    return checks


def shuffled_label_check(X, y, Xv, yv, seed, cfg) -> float:
    """Train on randomly permuted labels; PR-AUC should collapse to about the base rate.
    A much higher value would suggest leakage through features or the pipeline."""
    from sklearn.metrics import average_precision_score
    vals = []
    for i in range(3):
        rng = np.random.default_rng(seed + i)
        m = make_model(seed + i, cfg).set_params(max_iter=100)
        m.fit(X, rng.permutation(y))
        vals.append(float(average_precision_score(yv, m.predict_proba(Xv)[:, 1])))
    return {"mean": float(np.mean(vals)), "runs": vals}


def run(dataset: str) -> dict:
    cfg = load_config()
    seed = cfg["random_seed"]
    ev = cfg["evaluation"]
    out = processed_dir(dataset)
    df = pd.read_parquet(out / "features.parquet")
    groups = json.loads((out / "feature_groups.json").read_text(encoding="utf-8"))
    if dataset != "elliptic" or not dataset_cfg(dataset).get("include_upper_bound_all_features", False):
        groups.pop("upper_bound_all_features_LEAKY", None)

    lab = df[df["label"].notna()].copy()
    lab["label"] = lab["label"].astype(int)
    tr, va, te = (lab[lab.split == s] for s in ("train", "val", "test"))
    report = {
        "dataset": dataset, "display_name": dataset_cfg(dataset)["display_name"],
        "kind": dataset_cfg(dataset)["kind"],
        "prediction_unit": dataset_cfg(dataset)["prediction_unit"],
        "split_sizes": {s: {"labelled": int(len(g)), "positives": int(g.label.sum()),
                            "time_step_min": int(g.time_step.min()), "time_step_max": int(g.time_step.max())}
                        for s, g in (("train", tr), ("val", va), ("test", te))},
        "unlabelled_rows_scored_not_evaluated": int(df["label"].isna().sum()),
        "leakage_checks": leakage_checks(df, groups, dataset),
        "models": {},
    }
    scores = df[["tx_id", "split", "label", "time_step"]].copy()
    curves, period_tables = {}, {}
    for name, cols in groups.items():
        t0 = time.time()
        model = make_model(seed, cfg)
        model.fit(tr[cols], tr["label"])
        scores[f"score_{name}"] = model.predict_proba(df[cols])[:, 1].astype("float32")
        sv = scores.loc[va.index, f"score_{name}"].to_numpy()
        st = scores.loc[te.index, f"score_{name}"].to_numpy()
        thr = {f"fixed_{t}": t for t in ev["fixed_thresholds"]}
        thr[f"tuned_on_val_recall_{ev['target_recall']}"] = threshold_for_recall(va["label"].to_numpy(), sv, ev["target_recall"])
        res_test = evaluate(te["label"].to_numpy(), st, thr, ev["top_k"])
        res_val = evaluate(va["label"].to_numpy(), sv, thr, ev["top_k"])
        tuned_name = [k for k in thr if k.startswith("tuned")][0]
        pt = per_period(te.assign(**{f"score_{name}": st}), f"score_{name}", thr[tuned_name])
        period_tables[name] = pt
        curves[name] = pr_curve_points(te["label"], st)
        report["models"][name] = {
            "n_features": len(cols), "n_iter": int(model.n_iter_), "fit_seconds": round(time.time() - t0, 1),
            "validation": {"pr_auc": res_val["pr_auc"], "roc_auc": res_val["roc_auc"]},
            "test": res_test,
            "test_per_period": pt.round(4).to_dict(orient="records"),
        }
        joblib.dump({"model": model, "features": cols}, models_dir(dataset) / f"{name}.joblib")
        print(f"[{dataset}] {name:32s} test PR-AUC={res_test['pr_auc']:.4f} ROC-AUC={res_test['roc_auc']:.4f} "
              f"({len(cols)} features, {report['models'][name]['fit_seconds']}s)")

    # permutation importance (graph model) on a validation sample, scored by PR-AUC
    cols = groups["graph"]
    model = joblib.load(models_dir(dataset) / "graph.joblib")["model"]
    samp = va.sample(min(len(va), 20000), random_state=seed)
    if samp["label"].sum() > 0:
        pi = permutation_importance(model, samp[cols], samp["label"], scoring="average_precision",
                                    n_repeats=3, random_state=seed, n_jobs=1)
        imp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False)
        report["models"]["graph"]["top_permutation_importance_val"] = imp.head(15).round(5).to_dict()

    # leakage sanity: shuffled labels
    sample_tr = tr.sample(min(len(tr), 200000), random_state=seed)
    report["leakage_checks"]["shuffled_label_val_pr_auc"] = shuffled_label_check(
        sample_tr[cols], sample_tr["label"].to_numpy(), va[cols], va["label"].to_numpy(), seed, cfg)
    report["leakage_checks"]["val_base_rate"] = float(va["label"].mean())

    # seed stability: refit baseline and graph with other seeds (randomness = early-stopping split)
    from sklearn.metrics import average_precision_score
    stab = {}
    for name in ("baseline", "graph"):
        vals = [report["models"][name]["test"]["pr_auc"]]
        for s in ev.get("extra_seeds", []):
            m = make_model(s, cfg).fit(tr[groups[name]], tr["label"])
            vals.append(float(average_precision_score(te["label"], m.predict_proba(te[groups[name]])[:, 1])))
        stab[name] = {"test_pr_auc_mean": float(np.mean(vals)), "test_pr_auc_std": float(np.std(vals)), "n_seeds": len(vals)}
    report["seed_stability"] = stab
    print(f"[{dataset}] seed stability: {stab}")

    rdir = reports_dir(dataset)
    scores.to_parquet(out / "scores.parquet", index=False)
    (rdir / "metrics.json").write_text(json.dumps(_clean(report), indent=1, allow_nan=False), encoding="utf-8")
    pd.concat({k: v for k, v in curves.items()}, names=["model"]).reset_index(level=0).round(4).to_csv(rdir / "pr_curves.csv", index=False)
    _plots(dataset, curves, period_tables, report, rdir)
    return report


def _clean(obj):
    """Strict JSON: NaN/inf become null, numpy types become Python types, floats rounded."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else round(float(obj), 5)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _plots(dataset, curves, period_tables, report, rdir):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, c in curves.items():
        ax.plot(c["recall"], c["precision"], label=f"{name} (PR-AUC {report['models'][name]['test']['pr_auc']:.3f})")
    ax.axhline(report["models"]["baseline"]["test"]["base_rate"], ls=":", c="grey", label="random (base rate)")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(f"{dataset}: test precision-recall")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(rdir / "pr_curve.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, pt in period_tables.items():
        ax.plot(pt["time_step"], pt["recall"], marker="o", ms=3, label=name)
    ax.set_xlabel("time step (Elliptic) / day (account datasets)"); ax.set_ylabel("Recall at tuned threshold")
    ax.set_title(f"{dataset}: recall over the test period"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(rdir / "recall_over_time.png", dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Run the pipeline for one dataset")
    ap.add_argument("--dataset", required=True, choices=list(load_config()["datasets"]))
    ap.add_argument("--skip-prep", action="store_true", help="reuse processed features")
    args = ap.parse_args()
    if not args.skip_prep:
        from .features import build_features
        from .harmonize import harmonize
        harmonize(args.dataset)
        build_features(args.dataset)
    run(args.dataset)


if __name__ == "__main__":
    main()
