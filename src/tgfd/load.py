"""Read raw dataset files exactly as published (no transformations beyond parsing)."""
from __future__ import annotations

import pandas as pd

from .config import dataset_cfg, raw_dir

# Elliptic: features CSV has no header. Column 0 = txId, column 1 = time step, columns 2..166 =
# anonymised features. Following Elliptic's Kaggle description we name the 166 feature columns
# f1..f166, where f1 is the time step. Elliptic's "Known issues" note refers to these names.
ELLIPTIC_FEATURES = [f"f{i}" for i in range(1, 167)]
ELLIPTIC_LOCAL_SAFE = [f"f{i}" for i in range(2, 23)]          # transaction's own local features
ELLIPTIC_ADDRESS_FUTURE = [f"f{i}" for i in range(23, 95)]     # address history incl. future activity
ELLIPTIC_BACKWARD_AGG = [f"f{i}" for i in range(95, 131)]      # parents (earlier transactions)
ELLIPTIC_FORWARD_FUTURE = [f"f{i}" for i in range(131, 167)]   # children (later transactions)


def load_elliptic_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = raw_dir("elliptic")
    missing = [f for f in ["elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv"]
               if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing} in {d}. Run: python -m tgfd.download --dataset elliptic")
    feats = pd.read_csv(d / "elliptic_txs_features.csv", header=None,
                        names=["txId"] + ELLIPTIC_FEATURES, dtype={"txId": "int64"})
    edges = pd.read_csv(d / "elliptic_txs_edgelist.csv")          # columns: txId1, txId2
    classes = pd.read_csv(d / "elliptic_txs_classes.csv", dtype={"class": str})  # txId, class
    return feats, edges, classes


AML_COLS = ["Timestamp", "From Bank", "From Account", "To Bank", "To Account", "Amount Received",
            "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]


def load_aml_style_raw(dataset: str) -> pd.DataFrame:
    """IBM AMLworld *_Trans.csv layout (also used by the synthetic demo generator).

    The original header repeats the name "Account" for sender and receiver, so columns are
    renamed by position (as IBM's own Multi-GNN formatting script does).
    """
    d = raw_dir(dataset)
    fname = dataset_cfg(dataset).get("raw_file", "synthetic_transactions.csv")
    f = d / fname
    if not f.exists():
        hint = ("python -m tgfd.download --dataset synthetic_demo" if dataset == "synthetic_demo"
                else "python -m tgfd.download --dataset ibm_aml_hi_small  (prints manual Kaggle steps)")
        raise FileNotFoundError(f"Missing {f}. Run: {hint}")
    df = pd.read_csv(f, header=0, names=AML_COLS,
                     dtype={"From Bank": str, "From Account": str, "To Bank": str, "To Account": str,
                            "Receiving Currency": "category", "Payment Currency": "category",
                            "Payment Format": "category", "Is Laundering": "int8"})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M")
    df.insert(0, "row_number", range(len(df)))  # original record position for traceability
    return df
