"""Leakage tests for the point-in-time feature helpers.

Run:  python tests\\test_point_in_time.py      (or: python -m pytest tests)
"""
import numpy as np

from tgfd.evaluate import at_k, threshold_for_recall
from tgfd.graph import EventIndex


def test_event_index_is_strictly_prior():
    # entity 0 has events at t=0, 10, 10, 20 with values 1, 2, 3, 4
    idx = EventIndex(np.array([0, 0, 0, 0, 1]), np.array([0, 10, 10, 20, 5]), np.array([1., 2., 3., 4., 9.]))
    count, total, since = idx.query(np.array([0, 0, 0, 1]), np.array([10, 11, 0, 5]))
    assert list(count) == [1, 3, 0, 0]         # same-timestamp and later events are excluded
    assert list(total) == [1, 6, 0, 0]
    assert since[0] == 10 and since[1] == 1 and np.isnan(since[2]) and np.isnan(since[3])


def test_event_index_window():
    idx = EventIndex(np.array([0, 0, 0]), np.array([0, 50, 90]))
    c, _, _ = idx.query(np.array([0]), np.array([100]), window=60)   # [40, 100)
    assert c[0] == 2


def test_metrics_helpers():
    y = np.array([1, 0, 1, 0, 0]); s = np.array([.9, .8, .7, .2, .1])
    assert at_k(y, s, 2)["precision_at_k"] == 0.5
    assert threshold_for_recall(y, s, 1.0) == 0.7


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
