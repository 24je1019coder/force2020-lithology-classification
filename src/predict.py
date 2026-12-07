"""Predict lithology for one well from a CSV of well logs.

The input needs WELL and DEPTH_MD columns plus as many of these logs as are available:
GR, RHOB, NPHI, DTC, PEF, CALI, RDEP, RMED, SP, DRHO, BS (missing logs are allowed and are imputed).
Semicolon (competition format) and comma separated files are both accepted.
Give the whole well: GR normalisation and the depth-window features use the full log of the well.

Usage:
  python src/predict.py --input data/raw/hidden_test.csv --well "16/2-7" --out predictions.csv
"""

from __future__ import annotations

import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from common import DEPTH, LITHOLOGY_NAMES, MODELS, WELL
from prepare import FEATURES, prepare


def read_any_csv(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Predict lithology for one well.")
    ap.add_argument("--input", required=True, help="CSV with WELL, DEPTH_MD and log columns")
    ap.add_argument("--well", required=True, help="well name as written in the WELL column")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--model", default=None, help="random_forest or lightgbm (default: model selected by CV)")
    args = ap.parse_args(argv)

    config = json.loads((MODELS / "config.json").read_text())
    name = args.model or config["selected_model"]
    model = joblib.load(MODELS / f"{name}.joblib")

    df = read_any_csv(args.input)
    for col in (WELL, DEPTH):
        if col not in df.columns:
            print(f"error: input has no {col} column", file=sys.stderr)
            return 2
    df = df[df[WELL].astype(str) == args.well]
    if df.empty:
        print(f"error: well '{args.well}' not found in {args.input}", file=sys.stderr)
        return 2

    feats, _ = prepare(df.reset_index(drop=True))
    X = feats[FEATURES].astype(np.float32)
    proba = model.predict_proba(X)
    classes = model.classes_
    pred = classes[proba.argmax(axis=1)]

    out = pd.DataFrame({
        WELL: feats[WELL],
        DEPTH: feats[DEPTH],
        "LITHOLOGY_CODE": pred.astype(int),
        "LITHOLOGY": [LITHOLOGY_NAMES[int(c)] for c in pred],
        "PROBABILITY": proba.max(axis=1).round(4),
    }).sort_values(DEPTH)
    out.to_csv(args.out, index=False)
    summary = out["LITHOLOGY"].value_counts(normalize=True).mul(100).round(1)
    print(f"{len(out)} samples of well {args.well} predicted with {name} -> {args.out}")
    print(summary.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
