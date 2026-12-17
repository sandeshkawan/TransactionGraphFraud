"""Map each raw dataset onto the documented canonical schema (see docs/DATA_CARD.md).

Canonical tables written to data/processed/<dataset>/:

transactions.parquet  one row per transaction
    dataset, source_record_id, tx_id, event_time, time_step, amount, currency, amount_paid,
    currency_paid, payment_format, src_entity, dst_entity, label, label_raw, label_definition
entities.parquet      one row per entity (account) - empty for Elliptic (no addresses published)
    dataset, entity_id, entity_type, source_bank, source_account
edges.parquet         graph edges used by the models
    dataset, edge_type, src, dst, node_type, tx_id, event_time, time_step
node_features.parquet (Elliptic only) tx_id + original anonymised features f1..f166

Rules enforced here:
* label: 1 = positive class of THAT dataset, 0 = negative class, <NA> = unknown.
  Unknown is never converted to 0.
* label_definition says what "positive" means; definitions differ across datasets, so datasets
  are never pooled into one training set.
* No identifiers are linked across datasets (tx_id / entity_id are namespaced by dataset).
* Account ids are replaced by deterministic pseudonyms (sha1 hash prefix) for display; the
  original ids (already synthetic in IBM AMLworld) are kept only in entities.parquet for
  traceability.
"""
from __future__ import annotations

import argparse
import hashlib

import numpy as np
import pandas as pd

from .config import dataset_cfg, processed_dir
from .load import load_aml_style_raw, load_elliptic_raw

LABEL_DEFINITIONS = {
    "elliptic": ("illicit_entity_tx: transaction initiated by an entity Elliptic assigned to an illicit "
                 "category (scams, malware, ransomware, Ponzi schemes, etc.). Class '1' = illicit, "
                 "'2' = licit, 'unknown' = not labelled."),
    "ibm_aml_hi_small": ("synthetic_laundering_tx: transaction marked as laundering by the AMLworld "
                         "generator, which tracks illicit funds through any number of hops. Ground truth "
                         "of a simulation, not of real investigations."),
    "synthetic_demo": ("synthetic_injected_pattern_tx: transaction belonging to a laundering pattern "
                       "injected by this project's own generator. Demo only."),
}


def _pseudonym(prefix: str, values: pd.Series) -> pd.Series:
    uniq = values.unique()
    mapping = {v: f"{prefix}_{hashlib.sha1(v.encode()).hexdigest()[:12]}" for v in uniq}
    return values.map(mapping)


def harmonize_elliptic() -> dict:
    feats, edges, classes = load_elliptic_raw()
    lab_map = {"1": 1, "2": 0}
    tx = pd.DataFrame({
        "dataset": "elliptic",
        "source_record_id": feats["txId"].astype(str),
        "tx_id": "ell_" + feats["txId"].astype(str),
        "event_time": pd.NaT,                      # only coarse time steps are published
        "time_step": feats["f1"].astype("int16"),
        "amount": np.nan,                          # amounts are anonymised inside f2..f166
        "currency": "BTC (anonymised)",
        "amount_paid": np.nan, "currency_paid": None, "payment_format": None,
        "src_entity": None, "dst_entity": None,    # wallet addresses are not part of this dataset
    })
    cls = classes.set_index("txId")["class"]
    raw_lab = feats["txId"].map(cls).fillna("unknown")
    tx["label_raw"] = raw_lab.values
    tx["label"] = pd.array(raw_lab.map(lab_map), dtype="Int8")
    tx["label_definition"] = "illicit_entity_tx"

    ts = feats.set_index("txId")["f1"]
    e = pd.DataFrame({
        "dataset": "elliptic", "edge_type": "btc_flow",
        "src": "ell_" + edges["txId1"].astype(str), "dst": "ell_" + edges["txId2"].astype(str),
        "node_type": "transaction", "tx_id": None, "event_time": pd.NaT,
        "time_step": edges["txId1"].map(ts).astype("int16"),
    })
    # sanity: Elliptic states there are no edges between time steps
    cross = (edges["txId1"].map(ts) != edges["txId2"].map(ts)).sum()
    nf = feats.rename(columns={"txId": "tx_id"})
    nf["tx_id"] = "ell_" + nf["tx_id"].astype(str)
    ents = pd.DataFrame(columns=["dataset", "entity_id", "entity_type", "source_bank", "source_account"])
    return _write("elliptic", tx, ents, e, nf, extra={"cross_time_step_edges": int(cross)})


def harmonize_aml_style(dataset: str) -> dict:
    cfg = dataset_cfg(dataset)
    raw = load_aml_style_raw(dataset)
    dropped = 0
    if cfg.get("drop_after_primary_period"):
        end = pd.Timestamp(cfg["primary_period_end"])
        keep = raw["Timestamp"] < end
        dropped = int((~keep).sum())
        raw = raw[keep]
    src_key = raw["From Bank"] + "|" + raw["From Account"]
    dst_key = raw["To Bank"] + "|" + raw["To Account"]
    src_id = _pseudonym("acct", src_key)
    dst_id = _pseudonym("acct", dst_key)
    prefix = "ibm" if dataset.startswith("ibm") else "syn"
    tx = pd.DataFrame({
        "dataset": dataset,
        "source_record_id": raw["row_number"].astype(str),
        "tx_id": prefix + "_" + raw["row_number"].astype(str),
        "event_time": raw["Timestamp"],
        "time_step": -1,
        "amount": raw["Amount Paid"].astype("float64"),        # amount as sent by the payer
        "currency": raw["Payment Currency"].astype(str),
        "amount_paid": raw["Amount Received"].astype("float64"),  # amount credited to the payee
        "currency_paid": raw["Receiving Currency"].astype(str),
        "payment_format": raw["Payment Format"].astype(str),
        "src_entity": src_id.values, "dst_entity": dst_id.values,
        "label_raw": raw["Is Laundering"].astype(str),
        "label": pd.array(raw["Is Laundering"].astype("int8"), dtype="Int8"),
        "label_definition": LABEL_DEFINITIONS[dataset].split(":")[0],
    })
    tx = tx.sort_values(["event_time", "source_record_id"], kind="stable").reset_index(drop=True)
    day0 = tx["event_time"].min().normalize()
    tx["time_step"] = ((tx["event_time"] - day0).dt.days + 1).astype("int16")  # day number

    ent = pd.concat([
        pd.DataFrame({"entity_id": src_id.values, "source_bank": raw["From Bank"].values, "source_account": raw["From Account"].values}),
        pd.DataFrame({"entity_id": dst_id.values, "source_bank": raw["To Bank"].values, "source_account": raw["To Account"].values}),
    ]).drop_duplicates("entity_id")
    ent.insert(0, "dataset", dataset)
    ent.insert(2, "entity_type", "bank_account")
    e = pd.DataFrame({
        "dataset": dataset, "edge_type": "transfer", "src": tx["src_entity"], "dst": tx["dst_entity"],
        "node_type": "account", "tx_id": tx["tx_id"], "event_time": tx["event_time"], "time_step": tx["time_step"],
    })
    return _write(dataset, tx, ent, e, None, extra={"dropped_after_primary_period": dropped})


def _write(dataset, tx, ents, edges, node_feats, extra) -> dict:
    out = processed_dir(dataset)
    tx.to_parquet(out / "transactions.parquet", index=False)
    ents.to_parquet(out / "entities.parquet", index=False)
    edges.to_parquet(out / "edges.parquet", index=False)
    if node_feats is not None:
        node_feats.to_parquet(out / "node_features.parquet", index=False)
    summary = {
        "dataset": dataset,
        "n_transactions": int(len(tx)),
        "n_entities": int(len(ents)),
        "n_edges": int(len(edges)),
        "n_positive": int((tx["label"] == 1).sum()),
        "n_negative": int((tx["label"] == 0).sum()),
        "n_unknown": int(tx["label"].isna().sum()),
        "label_definition": LABEL_DEFINITIONS[dataset],
        **extra,
    }
    pd.Series(summary).to_json(out / "summary.json", indent=2)
    print(summary)
    return summary


def harmonize(dataset: str) -> dict:
    return harmonize_elliptic() if dataset == "elliptic" else harmonize_aml_style(dataset)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    harmonize(ap.parse_args().dataset)
