"""Download the FORCE 2020 lithology competition data reproducibly.

Sources
-------
* Competition repo (CSV tables, penalty matrix):
  https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition  (lithology_competition/data)
* Zenodo record 10.5281/zenodo.4351156 (scoring matrix spreadsheet, CC BY 4.0).

Files are written to data/raw/ and the training zip is extracted to data/raw/train.csv.
The SHA-256 of every file is printed and written to results/data_checksums.json.
The published final-scoring table is parsed from the competition readme into
results/leaderboard_reference.csv so the README can cite it without retyping numbers.

Usage:  python src/download.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

GH_RAW = "https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/master"
GH_DATA = f"{GH_RAW}/lithology_competition/data"
ZENODO = "https://zenodo.org/api/records/4351156/files"

# name -> (url, optional md5 published by Zenodo)
FILES = {
    "train.zip": (f"{GH_DATA}/train.zip", None),
    "hidden_test.csv": (f"{GH_DATA}/hidden_test.csv", None),
    "leaderboard_test_features.csv": (f"{GH_DATA}/leaderboard_test_features.csv", None),
    "leaderboard_test_target.csv": (f"{GH_DATA}/leaderboard_test_target.csv", None),
    "penalty_matrix.npy": (f"{GH_DATA}/penalty_matrix.npy", None),
    "lithology_scoring_matrix_cost_function.xlsx": (
        f"{ZENODO}/lithology%20scoring%20matrix%20cost%20function.xlsx/content",
        "61bd1a80b00a22b53ce8cd54150a1da0",
    ),
}
README_URL = f"{GH_RAW}/readme.md"


def _hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "force2020-lithology-download"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def parse_leaderboard(readme_text: str) -> list[dict]:
    """Parse the 'Results of final scoring' markdown table from the competition readme."""
    rows = []
    for line in readme_text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and re.fullmatch(r"-?\d+\.\d+", cells[1] or ""):
            rows.append(
                {
                    "team": cells[0],
                    "leaderboard_score": float(cells[1]),
                    "leaderboard_rank": int(cells[2]),
                    "final_test_score": float(cells[3]),
                    "final_rank": int(cells[4]),
                }
            )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    checksums = {}
    failed = []
    for name, (url, md5) in FILES.items():
        dest = RAW / name
        if args.force or not dest.exists():
            print(f"downloading {name} ...", flush=True)
            try:
                _fetch(url, dest)
            except Exception as exc:  # report and continue, user gets the link
                print(f"  FAILED: {exc}\n  get it manually from {url}\n  and save it as {dest}")
                failed.append(name)
                continue
        if md5 and _hash(dest, "md5") != md5:
            print(f"  MD5 mismatch for {name} (expected {md5}) - delete it and re-run")
            failed.append(name)
            continue
        checksums[name] = _hash(dest, "sha256")
        print(f"{checksums[name]}  {name}")

    train_csv = RAW / "train.csv"
    if (RAW / "train.zip").exists() and (args.force or not train_csv.exists()):
        with zipfile.ZipFile(RAW / "train.zip") as z:
            members = [m for m in z.namelist() if m.lower().endswith(".csv")]
            if len(members) != 1:
                print(f"unexpected zip content: {z.namelist()}")
                return 1
            with z.open(members[0]) as src, open(train_csv, "wb") as dst:
                dst.write(src.read())
    if train_csv.exists():
        checksums["train.csv"] = _hash(train_csv, "sha256")
        print(f"{checksums['train.csv']}  train.csv (extracted)")

    (RESULTS / "data_checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")

    try:
        with urllib.request.urlopen(README_URL, timeout=60) as r:
            rows = parse_leaderboard(r.read().decode("utf-8"))
        if rows:
            import csv

            with open(RESULTS / "leaderboard_reference.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(f"parsed {len(rows)} final-scoring rows from {README_URL}")
    except Exception as exc:
        print(f"could not fetch leaderboard table ({exc}); see {README_URL}")

    if failed:
        print(f"\n{len(failed)} file(s) failed: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
