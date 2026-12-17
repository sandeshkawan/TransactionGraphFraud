"""Generate a clearly labelled SYNTHETIC transaction dataset for demos and tests.

Nothing here is real. Accounts are random pseudonyms, amounts are drawn from simple
distributions, and "laundering" groups are injected with textbook patterns (fan-out, fan-in,
cycles, layering chains, scatter-gather) loosely inspired by the pattern types described for
IBM AMLworld / AMLSim. Results on this data say nothing about real-world performance.

The output uses the same column layout as IBM AMLworld's *_Trans.csv so that the same
loader, features and models run on both.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .config import dataset_cfg, load_config, raw_dir

COLUMNS = ["Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
           "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
FORMATS = ["ACH", "Cheque", "Credit Card", "Wire", "Cash", "Reinvestment"]
FORMAT_P = [0.35, 0.15, 0.25, 0.1, 0.1, 0.05]


def generate(out_name: str = "synthetic_transactions.csv") -> pd.DataFrame:
    cfg = dataset_cfg("synthetic_demo")
    rng = np.random.default_rng(load_config()["random_seed"])
    n_acc = cfg["n_accounts"]
    start = datetime(2030, 1, 1)  # deliberately a future, obviously-fake date range
    horizon_min = cfg["n_days"] * 24 * 60

    banks = np.array([f"BANK{b:03d}" for b in rng.integers(1, 40, n_acc)])
    accounts = np.array([f"SYN{h:08X}" for h in rng.choice(16**8, n_acc, replace=False)])
    activity = rng.pareto(1.5, n_acc) + 1          # heavy-tailed activity
    activity /= activity.sum()
    # each account has a few habitual payees -> realistic repeated edges
    habitual = {i: rng.choice(n_acc, size=rng.integers(1, 6), replace=False) for i in range(n_acc)}

    rows = []
    n = cfg["n_normal_transactions"]
    src = rng.choice(n_acc, size=n, p=activity)
    t = np.sort(rng.integers(0, horizon_min, n))
    for s, tm in zip(src, t):
        d = rng.choice(habitual[s]) if rng.random() < 0.7 else rng.integers(n_acc)
        if d == s:
            d = (d + 1) % n_acc
        amt = float(np.round(rng.lognormal(5.5, 1.3), 2))
        fmt = rng.choice(FORMATS, p=FORMAT_P)
        rows.append((tm, s, d, amt, "US Dollar", fmt, 0))

    # inject laundering groups using mostly fresh "mule" accounts plus some normal ones
    for _ in range(cfg["n_laundering_groups"]):
        kind = rng.choice(["fan_out", "fan_in", "cycle", "chain", "scatter_gather"])
        t0 = int(rng.integers(0, horizon_min - 3 * 24 * 60))
        k = int(rng.integers(3, 9))
        members = rng.choice(n_acc, size=k + 2, replace=False)
        base = float(rng.uniform(2_000, 20_000))
        step = lambda: int(rng.integers(5, 6 * 60))  # minutes between hops
        tm = t0
        if kind == "fan_out":
            for m in members[1:k + 1]:
                tm += step(); rows.append((tm, members[0], m, round(base / k * rng.uniform(.9, 1.1), 2), "US Dollar", "Wire", 1))
        elif kind == "fan_in":
            for m in members[1:k + 1]:
                tm += step(); rows.append((tm, m, members[0], round(base / k * rng.uniform(.9, 1.1), 2), "US Dollar", "ACH", 1))
        elif kind == "cycle":
            ring = list(members[:k]) + [members[0]]
            amt = base
            for a, b in zip(ring[:-1], ring[1:]):
                tm += step(); amt *= rng.uniform(0.95, 0.99); rows.append((tm, a, b, round(amt, 2), "US Dollar", "Wire", 1))
        elif kind == "chain":
            amt = base
            for a, b in zip(members[:k], members[1:k + 1]):
                tm += step(); amt *= rng.uniform(0.95, 0.99); rows.append((tm, a, b, round(amt, 2), "US Dollar", "Cash" if rng.random() < .3 else "Wire", 1))
        else:  # scatter_gather
            mids = members[1:k + 1]
            for m in mids:
                tm += step(); rows.append((tm, members[0], m, round(base / k, 2), "US Dollar", "Wire", 1))
            for m in mids:
                tm += step(); rows.append((tm, m, members[k + 1], round(base / k * .97, 2), "US Dollar", "Wire", 1))

    df = pd.DataFrame(rows, columns=["t", "s", "d", "amt", "cur", "fmt", "y"]).sort_values("t", kind="stable")
    ts = [(start + timedelta(minutes=int(m))).strftime("%Y/%m/%d %H:%M") for m in df["t"]]
    out = pd.DataFrame({
        0: ts, 1: banks[df["s"]], 2: accounts[df["s"]], 3: banks[df["d"]], 4: accounts[df["d"]],
        5: df["amt"].values, 6: df["cur"].values, 7: df["amt"].values, 8: df["cur"].values,
        9: df["fmt"].values, 10: df["y"].values,
    })
    out.columns = COLUMNS
    dest = raw_dir("synthetic_demo") / out_name
    out.to_csv(dest, index=False)
    print(f"SYNTHETIC data written to {dest}: {len(out):,} transactions, "
          f"{int(out['Is Laundering'].sum()):,} injected laundering transactions")
    return out


if __name__ == "__main__":
    generate()
