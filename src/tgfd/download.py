"""Download public datasets into data/raw/ and record them in data/manifest.json.

Only sources that are downloadable WITHOUT login, credentials or accepting terms are fetched
automatically. For the rest the script prints exact manual steps and then verifies/registers the
files once you have placed them in data/raw/<dataset>/ yourself.

Usage (PowerShell, from the project folder):
    python -m tgfd.download --dataset elliptic
    python -m tgfd.download --dataset ibm_aml_hi_small      # prints manual steps / registers file
    python -m tgfd.download --dataset synthetic_demo        # generates synthetic data locally
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

from .config import path, raw_dir

# ---------------------------------------------------------------------------------------------
# Source registry. Every URL below was opened and checked on 2026-12-17.
# ---------------------------------------------------------------------------------------------
SOURCES = {
    "elliptic": {
        "publisher": "Elliptic (Weber et al., KDD'19 Workshop on Anomaly Detection in Finance)",
        "landing_page": "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set",
        "mirror_note": (
            "Unmodified copy of the three Elliptic CSV files hosted by PyTorch Geometric for its "
            "EllipticBitcoinDataset loader (no login needed). See "
            "https://pytorch-geometric.readthedocs.io/en/stable/_modules/torch_geometric/datasets/elliptic.html"
        ),
        "license": "CC BY-NC-ND 4.0 (non-commercial, no derivatives of the data, attribution required)",
        "files": {
            "elliptic_txs_features.csv": "https://data.pyg.org/datasets/elliptic/elliptic_txs_features.csv.zip",
            "elliptic_txs_edgelist.csv": "https://data.pyg.org/datasets/elliptic/elliptic_txs_edgelist.csv.zip",
            "elliptic_txs_classes.csv": "https://data.pyg.org/datasets/elliptic/elliptic_txs_classes.csv.zip",
        },
    },
    "ibm_aml_hi_small": {
        "publisher": "IBM Research (Altman et al., NeurIPS 2023 Datasets & Benchmarks)",
        "landing_page": "https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
        "license": "CDLA-Sharing-1.0 (per Kaggle metadata and https://github.com/IBM/AML-Data)",
        "manual_files": ["HI-Small_Trans.csv"],
    },
}

IBM_MANUAL_STEPS = r"""
IBM AMLworld data is hosted on Kaggle, which requires a free Kaggle account to download.
This project will NOT log in for you and does not need your Kaggle password or API token.

Manual steps:
  1. In your browser open:
     https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
  2. Sign in to Kaggle (or create a free account) and review the dataset licence (CDLA-Sharing-1.0).
  3. In the file list click HI-Small_Trans.csv and use its download button
     (about 450 MB; do NOT download the whole 41 GB dataset).
  4. If it arrives zipped, extract it.
  5. Move HI-Small_Trans.csv to:
     {target}
  6. Run again:  python -m tgfd.download --dataset ibm_aml_hi_small
     (this verifies the file, records its SHA-256 in data/manifest.json)
"""


def sha256(file: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(file, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _load_manifest() -> dict:
    mp = path("manifest")
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {"note": "Files in data/raw are NOT committed to git. Re-download with tgfd.download.", "datasets": {}}


def _save_manifest(m: dict) -> None:
    mp = path("manifest")
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")


def _register(dataset: str, entries: list[dict], extra: dict) -> None:
    m = _load_manifest()
    m["datasets"][dataset] = {
        **extra,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": entries,
    }
    _save_manifest(m)


def _download(url: str, dest: Path) -> None:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(dest, "wb") as fh:
            for block in r.iter_content(chunk_size=1 << 20):
                fh.write(block)
                done += len(block)
                if total:
                    print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def download_elliptic(force: bool = False) -> None:
    src = SOURCES["elliptic"]
    out = raw_dir("elliptic")
    entries = []
    for csv_name, url in src["files"].items():
        csv_path = out / csv_name
        zip_path = out / (csv_name + ".zip")
        if csv_path.exists() and not force:
            print(f"  {csv_name} already present - skipping download")
        else:
            print(f"Downloading {url}")
            _download(url, zip_path)
            with zipfile.ZipFile(zip_path) as zf:
                members = [n for n in zf.namelist() if n.endswith(".csv")]
                if len(members) != 1:
                    raise RuntimeError(f"Unexpected zip contents in {zip_path}: {zf.namelist()}")
                # extract only the expected CSV under our own file name (no arbitrary paths)
                with zf.open(members[0]) as zsrc, open(csv_path, "wb") as dst:
                    while block := zsrc.read(1 << 20):
                        dst.write(block)
        entries.append({
            "file": f"data/raw/elliptic/{csv_name}",
            "source_url": url,
            "bytes": csv_path.stat().st_size,
            "sha256": sha256(csv_path),
        })
        if zip_path.exists():
            entries.append({
                "file": f"data/raw/elliptic/{zip_path.name}",
                "source_url": url,
                "bytes": zip_path.stat().st_size,
                "sha256": sha256(zip_path),
            })
    _register("elliptic", entries, {k: v for k, v in src.items() if k != "files"})
    print("Elliptic data ready in", out)


def register_ibm() -> bool:
    src = SOURCES["ibm_aml_hi_small"]
    out = raw_dir("ibm_aml_hi_small")
    f = out / "HI-Small_Trans.csv"
    if not f.exists():
        print(IBM_MANUAL_STEPS.format(target=f))
        return False
    with open(f, "r", encoding="utf-8") as fh:
        header = fh.readline().strip()
    expected = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering"
    if header.replace(" ,", ",") != expected:
        print("WARNING: header differs from the expected IBM AMLworld layout:\n ", header)
    print("Computing SHA-256 (this file is large, give it a minute)...")
    _register("ibm_aml_hi_small", [{
        "file": "data/raw/ibm_aml_hi_small/HI-Small_Trans.csv",
        "source_url": src["landing_page"],
        "bytes": f.stat().st_size,
        "sha256": sha256(f),
        "obtained_by": "manual download by the user (Kaggle login required)",
    }], {k: v for k, v in src.items() if k != "manual_files"})
    print("IBM HI-Small registered in data/manifest.json")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["elliptic", "ibm_aml_hi_small", "synthetic_demo"])
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args()
    if args.dataset == "elliptic":
        download_elliptic(force=args.force)
    elif args.dataset == "ibm_aml_hi_small":
        register_ibm()
    else:
        from .synthetic import generate
        generate()
        f = raw_dir("synthetic_demo") / "synthetic_transactions.csv"
        _register("synthetic_demo", [{
            "file": "data/raw/synthetic_demo/synthetic_transactions.csv", "source_url": "generated locally by tgfd.synthetic",
            "bytes": f.stat().st_size, "sha256": sha256(f)}],
            {"publisher": "this project (synthetic, not real data)", "license": "same as this repository"})


if __name__ == "__main__":
    main()
