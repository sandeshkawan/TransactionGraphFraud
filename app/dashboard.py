"""Streamlit dashboard - Transaction Graph Fraud Detection (educational prototype).

Run from the project folder:
    .\.venv\Scripts\python.exe -m streamlit run app\dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tgfd.config import load_config  # noqa: E402
from tgfd.graph import account_neighbourhood, elliptic_neighbourhood  # noqa: E402

CFG = load_config()
PROC = ROOT / CFG["paths"]["processed"]
REPORTS = ROOT / CFG["paths"]["reports"]
MODELS = ROOT / CFG["paths"]["models"]

st.set_page_config(page_title="Transaction Graph Fraud Detection", layout="wide")

DISCLAIMER = ("**A high score is a signal for human review, not proof of fraud.** This is an educational "
              "research prototype. It does not block payments or make decisions about people, and benchmark "
              "results do not transfer automatically to real banks.")


# ------------------------------------------------------------------ data access
def available() -> list[str]:
    return [d for d in CFG["datasets"] if (PROC / d / "scores.parquet").exists() and (REPORTS / d / "metrics.json").exists()]


@st.cache_data(show_spinner="Loading data...")
def load(ds: str):
    tx = pd.read_parquet(PROC / ds / "transactions.parquet")
    sc = pd.read_parquet(PROC / ds / "scores.parquet")
    df = tx.merge(sc.drop(columns=["label", "time_step"]), on="tx_id", how="left")
    edges = pd.read_parquet(PROC / ds / "edges.parquet") if ds == "elliptic" else None
    metrics = json.loads((REPORTS / ds / "metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((PROC / ds / "summary.json").read_text(encoding="utf-8"))
    return df, edges, metrics, summary


@st.cache_data(show_spinner="Loading features...")
def load_features(ds: str):
    f = pd.read_parquet(PROC / ds / "features.parquet")
    return f.set_index("tx_id")


@st.cache_resource
def load_model(ds: str, name: str):
    return joblib.load(MODELS / ds / f"{name}.joblib")


@st.cache_data
def train_medians(ds: str, cols: tuple[str, ...]):
    f = load_features(ds)
    return f.loc[f["split"] == "train", list(cols)].median()


def contributions(ds: str, model_name: str, tx_id: str) -> pd.DataFrame:
    """Occlusion explanation: how much the score drops if one feature is replaced by its
    training-set median. Simple and model-agnostic; not a causal explanation."""
    bundle = load_model(ds, model_name)
    model, cols = bundle["model"], bundle["features"]
    f = load_features(ds)
    x = f.loc[[tx_id], cols]
    base = float(model.predict_proba(x)[:, 1][0])
    med = train_medians(ds, tuple(cols))
    rep = pd.concat([x] * len(cols), ignore_index=True)
    for i, c in enumerate(cols):
        rep.iloc[i, i] = med[c]
    drop = base - model.predict_proba(rep)[:, 1]
    out = pd.DataFrame({"feature": cols, "value": x.iloc[0].values, "train_median": med.values,
                        "score_change_if_typical": -drop, "contribution": drop})
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index), base


# ------------------------------------------------------------------ plotting helpers
def draw_graph(g: nx.DiGraph, node_info: dict, center: str, title: str) -> go.Figure:
    pos = nx.spring_layout(g, seed=7, k=0.6)
    ex, ey = [], []
    for u, v in g.edges():
        ex += [pos[u][0], pos[v][0], None]; ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=1, color="#9aa0a6"), hoverinfo="none"))
    # arrow heads
    for u, v in g.edges():
        fig.add_annotation(x=pos[v][0], y=pos[v][1], ax=pos[u][0], ay=pos[u][1], xref="x", yref="y",
                           axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1,
                           arrowcolor="#9aa0a6", standoff=8)
    nodes = list(g.nodes())
    score = [node_info.get(n, {}).get("score", np.nan) for n in nodes]
    text = [node_info.get(n, {}).get("hover", n) for n in nodes]
    size = [22 if n == center else 12 for n in nodes]
    sym = ["star" if n == center else "circle" for n in nodes]
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers", hovertext=text, hoverinfo="text",
        marker=dict(size=size, symbol=sym, color=score, colorscale="YlOrRd", cmin=0, cmax=1,
                    line=dict(width=1, color="#333"), colorbar=dict(title="risk score"))))
    fig.update_layout(title=title, showlegend=False, height=520, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def label_text(v) -> str:
    return "unknown (not labelled)" if pd.isna(v) else ("positive" if int(v) == 1 else "negative")


# ------------------------------------------------------------------ page
st.title("Transaction Graph Fraud Detection")
st.warning(DISCLAIMER)

ds_list = available()
if not ds_list:
    st.error("No trained datasets found. Run for example:\n\n"
             "`python -m tgfd.download --dataset synthetic_demo`\n\n`python -m tgfd.train --dataset synthetic_demo`")
    st.stop()

with st.sidebar:
    ds = st.selectbox("Dataset / benchmark", ds_list, format_func=lambda d: CFG["datasets"][d]["display_name"])
    kind = CFG["datasets"][ds]["kind"]
    if kind == "synthetic":
        st.error("SYNTHETIC DEMO DATA - generated locally, not real transactions. Scores here say nothing about real-world performance.")
    else:
        st.info("Public benchmark data. Results are benchmark results, not real-bank performance.")

df, edges, metrics, summary = load(ds)
models = list(metrics["models"])

tab_overview, tab_explore = st.tabs(["Overview & metrics", "Explore flagged transactions"])

with tab_overview:
    c = st.columns(5)
    c[0].metric("Transactions", f"{summary['n_transactions']:,}")
    c[1].metric("Entities (accounts)", f"{summary['n_entities']:,}" if summary["n_entities"] else "n/a")
    c[2].metric("Graph edges", f"{summary['n_edges']:,}")
    c[3].metric("Positive labels", f"{summary['n_positive']:,}")
    c[4].metric("Unlabelled", f"{summary['n_unknown']:,}")
    st.caption(f"**Label definition:** {summary['label_definition']}  \n"
               f"**One prediction =** {metrics['prediction_unit'].replace('_', ' ')}. "
               "Unlabelled rows are scored but never treated as legitimate and never used in metrics.")

    lab = pd.DataFrame({"label": ["positive", "negative", "unknown"],
                        "count": [summary["n_positive"], summary["n_negative"], summary["n_unknown"]]})
    lc, rc = st.columns([1, 2])
    lc.subheader("Label balance")
    lc.bar_chart(lab.set_index("label"))
    rc.subheader("Time-based split")
    rc.dataframe(pd.DataFrame(metrics["split_sizes"]).T, width="stretch")

    st.subheader("Test-set metrics (each model trained on the train split only)")
    rows = []
    for m, v in metrics["models"].items():
        t = v["test"]
        tuned = [x for k, x in t["thresholds"].items() if k.startswith("tuned")][0]
        p100 = [x for x in t["top_k"] if x["k"] == 100]
        rows.append({
            "model": m, "features": v["n_features"], "PR-AUC": t["pr_auc"], "ROC-AUC": t["roc_auc"],
            "tuned threshold": tuned["threshold"], "precision@tuned": tuned["precision"],
            "recall@tuned": tuned["recall"], "FPR@tuned": tuned["false_positive_rate"],
            "precision@100": p100[0]["precision_at_k"] if p100 else np.nan,
        })
    st.dataframe(pd.DataFrame(rows).set_index("model").style.format(precision=3), width="stretch")
    if "upper_bound_all_features_LEAKY" in metrics["models"]:
        st.caption("`upper_bound_all_features_LEAKY` uses Elliptic columns that contain future information "
                   "(per Elliptic's own known-issues note). It is shown only as an optimistic upper bound.")
    if "seed_stability" in metrics:
        st.caption("Seed stability (test PR-AUC mean ± std over seeds): " + ", ".join(
            f"{k}: {v['test_pr_auc_mean']:.3f} ± {v['test_pr_auc_std']:.3f}" for k, v in metrics["seed_stability"].items()))

    sel_m = st.selectbox("Confusion matrix / thresholds for model", models, index=models.index("graph"))
    thr_tab = pd.DataFrame({k: {**{a: b for a, b in x.items() if a != "confusion_matrix"}, **x["confusion_matrix"]}
                            for k, x in metrics["models"][sel_m]["test"]["thresholds"].items()}).T
    st.dataframe(thr_tab.style.format(precision=3), width="stretch")
    st.dataframe(pd.DataFrame(metrics["models"][sel_m]["test"]["top_k"]).style.format(precision=3), width="stretch")

    i1, i2 = st.columns(2)
    if (REPORTS / ds / "pr_curve.png").exists():
        i1.image(str(REPORTS / ds / "pr_curve.png"))
    if (REPORTS / ds / "recall_over_time.png").exists():
        i2.image(str(REPORTS / ds / "recall_over_time.png"))
    with st.expander("Leakage checks"):
        st.json(metrics["leakage_checks"])

with tab_explore:
    model_name = st.selectbox("Score from model", [m for m in models if "LEAKY" not in m],
                              index=[m for m in models if "LEAKY" not in m].index("graph"))
    scol = f"score_{model_name}"
    f1, f2, f3, f4 = st.columns(4)
    split = f1.multiselect("Split", ["train", "val", "test"], default=["test"])
    sub = df[df["split"].isin(split)]
    if ds == "elliptic":
        lo, hi = int(sub.time_step.min()), int(sub.time_step.max())
        tr = f2.slider("Time step (about 2 weeks each)", lo, hi, (lo, hi)) if lo < hi else (lo, hi)
        sub = sub[sub.time_step.between(*tr)]
        f3.caption("Amounts are anonymised in Elliptic, so no amount filter.")
    else:
        dmin, dmax = sub.event_time.min().date(), sub.event_time.max().date()
        dr = f2.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
        if isinstance(dr, tuple) and len(dr) == 2:
            sub = sub[(sub.event_time.dt.date >= dr[0]) & (sub.event_time.dt.date <= dr[1])]
        amax = float(np.nanpercentile(df["amount"], 99.9))
        ar = f3.slider("Amount sent (99.9th pct cap)", 0.0, amax, (0.0, amax))
        sub = sub[sub.amount.between(*ar) | ((ar[1] >= amax) & (sub.amount >= ar[0]))]
    sr = f4.slider("Risk score", 0.0, 1.0, (float(CFG["dashboard"]["default_review_threshold"]), 1.0), 0.01)
    sub = sub[sub[scol].between(*sr)]
    only_lab = st.checkbox("Only labelled rows", value=False)
    if only_lab:
        sub = sub[sub.label.notna()]
    st.write(f"**{len(sub):,}** transactions match. Showing the 500 highest scores - the review queue.")
    show_cols = ["tx_id", scol, "label_raw", "time_step"] + (["event_time", "amount", "currency", "payment_format", "src_entity", "dst_entity"] if ds != "elliptic" else [])
    queue = sub.sort_values(scol, ascending=False).head(500)
    st.dataframe(queue[show_cols], width="stretch", height=260)

    if len(queue):
        pick = st.selectbox("Select a flagged transaction", queue["tx_id"].tolist())
        row = df[df.tx_id == pick].iloc[0]
        st.markdown(f"### {pick}  -  score {row[scol]:.3f}  -  label: {label_text(row['label'])} (original value: {row['label_raw']})")
        st.info("Review signal only. Check the evidence below before drawing any conclusion.")
        g_col, e_col = st.columns([3, 2])
        with g_col:
            if ds == "elliptic":
                g = elliptic_neighbourhood(edges, pick, CFG["dashboard"]["neighbourhood_hops"], CFG["dashboard"]["max_neighbourhood_nodes"])
                info = df[df.tx_id.isin(list(g.nodes()))].set_index("tx_id")
                node_info = {n: {"score": info.at[n, scol] if n in info.index else np.nan,
                                 "hover": f"{n}<br>score {info.at[n, scol]:.3f}<br>label {label_text(info.at[n, 'label'])}"
                                 if n in info.index else n} for n in g.nodes()}
                st.plotly_chart(draw_graph(g, node_info, pick, "Local money-flow neighbourhood (arrows = BTC flow; parents left of the arrow happened earlier)"), width="stretch")
                st.caption("The model only used parents (earlier transactions). Children are shown for context.")
            else:
                after = st.checkbox("Also show later transfers (context only, not used by the model)", value=False)
                nb = account_neighbourhood(df, row, CFG["dashboard"]["max_neighbourhood_nodes"], include_after=after)
                g = nx.MultiDiGraph()
                for _, r in nb.iterrows():
                    g.add_edge(r.src_entity, r.dst_entity)
                acc_score = pd.concat([nb.groupby("src_entity")[scol].max(), nb.groupby("dst_entity")[scol].max()]).groupby(level=0).max()
                node_info = {n: {"score": acc_score.get(n, np.nan), "hover": f"{n}<br>max transfer score {acc_score.get(n, np.nan):.3f}"} for n in g.nodes()}
                gd = nx.DiGraph(g)
                st.plotly_chart(draw_graph(gd, node_info, row.src_entity, "Accounts around the selected transfer (star = sender)"), width="stretch")
                st.dataframe(nb[["tx_id", "event_time", "src_entity", "dst_entity", "amount", "currency", "payment_format", scol, "label_raw"]]
                             .sort_values("event_time"), width="stretch", height=220)
        with e_col:
            st.markdown("**Features behind the score**")
            ctab, base = contributions(ds, model_name, pick)
            top = ctab.head(12).iloc[::-1]
            fig = go.Figure(go.Bar(x=top["contribution"], y=top["feature"], orientation="h",
                                   marker_color=np.where(top["contribution"] > 0, "#d62728", "#1f77b4")))
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10),
                              title="Score drop if feature set to a typical (median) value",
                              xaxis_title="+ pushes score up / - pulls it down")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(ctab.head(12)[["feature", "value", "train_median"]].style.format(precision=3), width="stretch")
            st.caption("Occlusion explanation: approximate, ignores feature interactions, not causal.")
