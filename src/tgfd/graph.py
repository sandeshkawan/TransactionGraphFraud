"""Graph construction.

Two graph designs are used, because the datasets describe different things:

1. Elliptic - transaction graph. Node = Bitcoin transaction, directed edge u -> v = bitcoins
   output by u are spent by v (so u happened before v). One prediction = one transaction node.
   For leak-safe features we only look *backwards* along edges (a node's parents/ancestors),
   because children are later transactions that would not exist at prediction time.

2. IBM AMLworld / synthetic demo - account graph. Node = pseudonymous bank account, directed,
   timestamped multi-edge = one transfer. One prediction = one transfer (edge). Features for a
   transfer at time t use only edges with timestamp strictly earlier than t.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp


# --------------------------------------------------------------------------- Elliptic
def parent_adjacency(edges: pd.DataFrame, node_ids: pd.Series) -> sp.csr_matrix:
    """Sparse matrix P with P[i, j] = 1 if node j is a parent of node i (edge j -> i)."""
    idx = pd.Series(np.arange(len(node_ids)), index=node_ids.values)
    child = idx.reindex(edges["dst"].values).values
    parent = idx.reindex(edges["src"].values).values
    ok = ~(np.isnan(child) | np.isnan(parent))
    n = len(node_ids)
    return sp.csr_matrix((np.ones(ok.sum()), (child[ok].astype(int), parent[ok].astype(int))), shape=(n, n))


def row_normalise(m: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(m.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=float), where=deg > 0)
    return sp.diags(inv) @ m


# --------------------------------------------------------------------------- account graph helper
class EventIndex:
    """Fast 'what happened to this entity strictly before time t' look-ups.

    Events (entity, time, value) are sorted by a combined key so that counts, sums and the time of
    the last event in any window [t - w, t) are answered with two binary searches per query.
    """

    def __init__(self, entity: np.ndarray, time: np.ndarray, value: np.ndarray | None = None):
        self.span = int(time.max()) + 10**7  # larger than any time + window
        key = entity.astype(np.int64) * self.span + time.astype(np.int64)
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        self.time = time[order].astype(np.int64)
        v = np.ones(len(entity)) if value is None else value[order].astype(float)
        self.csum = np.concatenate([[0.0], np.cumsum(v)])

    def query(self, entity: np.ndarray, t: np.ndarray, window: int | None = None):
        base = entity.astype(np.int64) * self.span
        hi = np.searchsorted(self.key, base + t, side="left")
        lo_all = np.searchsorted(self.key, base, side="left")
        lo = lo_all if window is None else np.searchsorted(self.key, base + np.maximum(t - window, 0), side="left")
        count = hi - lo
        total = self.csum[hi] - self.csum[lo]
        has_prev = hi > lo_all
        last = np.where(has_prev, self.time[np.maximum(hi - 1, 0)], -1)
        since = np.where(has_prev, t - last, np.nan)
        return count.astype(float), total, since


# --------------------------------------------------------------------------- dashboard neighbourhoods
def elliptic_neighbourhood(edges: pd.DataFrame, center: str, hops: int = 2, max_nodes: int = 60) -> nx.DiGraph:
    """Small directed ego-graph around a transaction (parents and children), capped for readability."""
    g = nx.DiGraph()
    g.add_node(center)
    frontier = {center}
    by_src = edges.groupby("src")["dst"].apply(list) if len(edges) < 5_000_000 else None
    by_dst = edges.groupby("dst")["src"].apply(list)
    for _ in range(hops):
        nxt = set()
        for n in frontier:
            for p in by_dst.get(n, []):
                g.add_edge(p, n); nxt.add(p)
            for c in (by_src.get(n, []) if by_src is not None else []):
                g.add_edge(n, c); nxt.add(c)
            if g.number_of_nodes() >= max_nodes:
                return g
        frontier = nxt
    return g


def account_neighbourhood(tx: pd.DataFrame, row: pd.Series, max_edges: int = 60, include_after: bool = False) -> pd.DataFrame:
    """Transfers touching the selected transfer's two accounts, before it (and optionally after)."""
    a, b, t = row["src_entity"], row["dst_entity"], row["event_time"]
    m = tx["src_entity"].isin([a, b]) | tx["dst_entity"].isin([a, b])
    sub = tx[m]
    if not include_after:
        sub = sub[sub["event_time"] <= t]
    sub = sub.sort_values("event_time").tail(max_edges)
    if row["tx_id"] not in set(sub["tx_id"]):
        sub = pd.concat([sub, row.to_frame().T])
    return sub
