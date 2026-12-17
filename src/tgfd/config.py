"""Load config.yaml and resolve project paths."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def path(key: str) -> Path:
    """Absolute path for an entry under `paths:` in config.yaml."""
    p = PROJECT_ROOT / load_config()["paths"][key]
    if key != "manifest":
        p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir(dataset: str) -> Path:
    d = path("raw") / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def processed_dir(dataset: str) -> Path:
    d = path("processed") / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def reports_dir(dataset: str) -> Path:
    d = path("reports") / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir(dataset: str) -> Path:
    d = path("models") / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def dataset_cfg(dataset: str) -> dict:
    cfg = load_config()["datasets"]
    if dataset not in cfg:
        raise KeyError(f"Unknown dataset '{dataset}'. Known: {list(cfg)}")
    return cfg[dataset]
