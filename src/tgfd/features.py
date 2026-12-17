"""Feature creation with point-in-time (leak-safe) rules, and time-based splits.

Every feature for a prediction uses only information that existed before that prediction:
* no labels of any transaction are used as features;
* account-graph features use transfers with timestamp strictly earlier than the scored transfer
  (same-minute transfers are excluded, which is stricter than file order);
* Elliptic graph features use only parent/ancestor transactions (earlier in the money flow),
  and Elliptic's own future-looking columns (f23-f94, f131-f166) are excluded from leak-safe sets.

Output: data/processed/<dataset>/features.parquet plus a JSON list of feature groups.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import dataset_cfg, load_config, processed_dir
from .graph import EventIndex, parent_adjacency, row_normalise
from .load import (ELLIPTIC_BACKWARD_AGG, ELLIPTIC_FEATURES, ELLIPTIC_LOCAL_SAFE)


# =========================================================================== splits
def assign_split(tx: pd.DataFrame, dataset: str) -> pd.Series:
    sp = dataset_cfg(dataset)["split"]
    if dataset == "elliptic":
        ts = tx["time_step"]
        return pd.Series(np.select([ts <= sp["train_max_time_step"], ts <= sp["val_max_time_step"]],
                                   ["train", "val"], "test"), index=tx.index)
    # chronological: cut at timestamps so one minute never straddles two splits
    t = tx["event_time"].sort_values(kind="stable").reset_index(drop=True)
    c1 = t.iloc[int(len(t) * sp["train_frac"])]
    c2 = t.iloc[int(len(t) * (sp["train_frac"] + sp["val_frac"]))]
    return pd.Series(np.select([tx["event_time"] < c1, tx["event_time"] < c2], ["train", "val"], "test"),
                     index=tx.index)


# =========================================================================== Elliptic
def elliptic_features() -> tuple[pd.DataFrame, dict]:
    out = processed_dir("elliptic")
    tx = pd.read_parquet(out / "transactions.parquet")
    nf = pd.read_parquet(out / "node_features.parquet")
    edges = pd.read_parquet(out / "edges.parquet")
    nf = nf.set_index("tx_id").loc[tx["tx_id"]].reset_index()

    P = parent_adjacency(edges, tx["tx_id"])
    Pn = row_normalise(P)
    X = nf[ELLIPTIC_LOCAL_SAFE].to_numpy(dtype=float)
    feats = pd.DataFrame({"tx_id": tx["tx_id"]})
    feats[ELLIPTIC_LOCAL_SAFE] = X
    feats[ELLIPTIC_BACKWARD_AGG] = nf[ELLIPTIC_BACKWARD_AGG].to_numpy(dtype=float)

    in_deg = np.asarray(P.sum(axis=1)).ravel()
    feats["g_in_degree"] = in_deg
    feats["g_parents_with_parents"] = P @ (in_deg > 0).astype(float)
    graph_cols = ["g_in_degree", "g_parents_with_parents"]
    H = X
    hops = load_config()["graph_features"]["elliptic_hops"]
    blocks = []
    for h in range(1, hops + 1):
        H = Pn @ H                              # mean of ancestors' local features, h hops back
        cols = [f"g_hop{h}_mean_{c}" for c in ELLIPTIC_LOCAL_SAFE]
        blocks.append(pd.DataFrame(H, columns=cols))
        graph_cols += cols
    feats = pd.concat([feats] + blocks, axis=1)
    # all original columns, for the clearly-labelled "upper bound (leaky)" reference model
    leaky_cols = [c for c in ELLIPTIC_FEATURES if c != "f1"]
    extra = nf[[c for c in leaky_cols if c not in feats]].astype(float).reset_index(drop=True)
    feats = pd.concat([feats.reset_index(drop=True), extra], axis=1)
    feats["split"] = assign_split(tx, "elliptic").values
    feats["label"] = tx["label"].values
    feats["time_step"] = tx["time_step"].values
    groups = {
        "baseline": ELLIPTIC_LOCAL_SAFE,
        "graph": ELLIPTIC_LOCAL_SAFE + ELLIPTIC_BACKWARD_AGG + graph_cols,
        # ablation: only the graph features computed by this project (no Elliptic aggregates)
        "graph_propagation_only": ELLIPTIC_LOCAL_SAFE + graph_cols,
        "upper_bound_all_features_LEAKY": leaky_cols,
    }
    return feats, groups


# =========================================================================== account graph (IBM / synthetic)
def account_features(dataset: str) -> tuple[pd.DataFrame, dict]:
    out = processed_dir(dataset)
    tx = pd.read_parquet(out / "transactions.parquet")
    ents = pd.read_parquet(out / "entities.parquet").set_index("entity_id")
    windows = [w * 60 for w in load_config()["graph_features"]["windows_hours"]]  # minutes

    t = ((tx["event_time"] - tx["event_time"].min()).dt.total_seconds() // 60).astype(np.int64).to_numpy()
    codes, _ = pd.factorize(pd.concat([tx["src_entity"], tx["dst_entity"]]), sort=False)
    s = codes[: len(tx)].astype(np.int64)
    d = codes[len(tx):].astype(np.int64)
    amt = tx["amount"].to_numpy(dtype=float)

    f = pd.DataFrame({"tx_id": tx["tx_id"]})
    # ---------------- baseline: the transaction itself + the sender's own history
    f["amount_log"] = np.log1p(amt)
    f["payment_format"] = pd.Categorical(tx["payment_format"]).codes
    f["currency"] = pd.Categorical(tx["currency"]).codes
    f["cross_currency"] = (tx["currency"] != tx["currency_paid"]).astype(int).values
    sb = ents["source_bank"]
    f["same_bank"] = (tx["src_entity"].map(sb).values == tx["dst_entity"].map(sb).values).astype(int)
    f["self_transfer"] = (s == d).astype(int)
    f["hour"] = tx["event_time"].dt.hour.values
    f["weekday"] = tx["event_time"].dt.weekday.values
    f["round_amount"] = (np.mod(amt, 100) == 0).astype(int)

    out_idx = EventIndex(s, t, amt)           # money leaving each account
    in_idx = EventIndex(d, t, amt)            # money arriving at each account
    c, tot, since = out_idx.query(s, t)
    f["src_prior_out_count"] = c
    f["src_hours_since_prev_out"] = since / 60
    f["src_amount_vs_prior_mean"] = np.where(c > 0, amt / np.maximum(tot / np.maximum(c, 1), 1e-9), np.nan)
    for w in windows:
        f[f"src_out_count_{w // 60}h"] = out_idx.query(s, t, w)[0]
    baseline = [c_ for c_ in f.columns if c_ != "tx_id"]

    # ---------------- graph: relationships with counterparties and their histories
    g = {}
    c_in, tot_in, since_in = in_idx.query(s, t)
    g["src_prior_in_count"] = c_in
    g["src_prior_in_sum_log"] = np.log1p(tot_in)
    g["src_hours_since_prev_in"] = since_in / 60          # receive-then-forward pattern
    g["src_passthrough_ratio"] = np.log1p(tot) - np.log1p(tot_in)
    dc_in, dtot_in, dsince_in = in_idx.query(d, t)
    dc_out, dtot_out, _ = out_idx.query(d, t)
    g["dst_prior_in_count"] = dc_in
    g["dst_prior_in_sum_log"] = np.log1p(dtot_in)
    g["dst_hours_since_prev_in"] = dsince_in / 60
    g["dst_prior_out_count"] = dc_out
    g["dst_prior_out_sum_log"] = np.log1p(dtot_out)
    g["dst_is_new_account"] = (dc_in + dc_out == 0).astype(int)
    for w in windows:
        h = w // 60
        g[f"src_in_count_{h}h"] = in_idx.query(s, t, w)[0]
        g[f"dst_in_count_{h}h"] = in_idx.query(d, t, w)[0]
        g[f"dst_out_count_{h}h"] = out_idx.query(d, t, w)[0]

    # distinct counterparties (fan-out of sender, fan-in of receiver) before t
    n_ent = int(max(s.max(), d.max())) + 1
    fwd_key, rev_key = s * n_ent + d, d * n_ent + s
    both, _ = pd.factorize(np.concatenate([fwd_key, rev_key]))
    pair_code, rev_code = both[: len(tx)].astype(np.int64), both[len(tx):].astype(np.int64)
    first = pd.DataFrame({"p": pair_code, "t": t, "s": s, "d": d}).groupby("p", sort=False).agg(t=("t", "min"), s=("s", "first"), d=("d", "first"))
    fo = EventIndex(first["s"].to_numpy(), first["t"].to_numpy())
    fi = EventIndex(first["d"].to_numpy(), first["t"].to_numpy())
    g["src_distinct_receivers"] = fo.query(s, t)[0]
    g["dst_distinct_senders"] = fi.query(d, t)[0]
    g["dst_distinct_receivers"] = fo.query(d, t)[0]   # 2-hop: where the receiver sends money
    g["src_distinct_senders"] = fi.query(s, t)[0]     # 2-hop: who funds the sender
    pidx = EventIndex(pair_code, t)
    g["pair_prior_count"] = pidx.query(pair_code, t)[0]
    g["reverse_pair_prior_count"] = pidx.query(rev_code, t)[0]  # receiver previously paid the sender
    for k, v in g.items():
        f[k] = v
    graph = baseline + list(g)

    f["split"] = assign_split(tx, dataset).values
    f["label"] = tx["label"].values
    f["time_step"] = tx["time_step"].values
    return f, {"baseline": baseline, "graph": graph}


def build_features(dataset: str) -> dict:
    feats, groups = elliptic_features() if dataset == "elliptic" else account_features(dataset)
    out = processed_dir(dataset)
    feats.to_parquet(out / "features.parquet", index=False)
    (out / "feature_groups.json").write_text(json.dumps(groups, indent=2), encoding="utf-8")
    counts = feats.groupby("split")["label"].agg(n="size", positives=lambda x: int((x == 1).sum()),
                                                  labelled=lambda x: int(x.notna().sum()))
    print(f"[{dataset}] features: {feats.shape}, groups: { {k: len(v) for k, v in groups.items()} }")
    print(counts)
    return groups


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    build_features(ap.parse_args().dataset)
