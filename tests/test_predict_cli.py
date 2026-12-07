"""Smoke test for the prediction CLI. Skipped until data and trained models exist."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "hidden_test.csv"
MODEL = ROOT / "models" / "config.json"


@pytest.mark.skipif(not (DATA.exists() and MODEL.exists()), reason="needs data/ and models/ (run download + train)")
def test_predict_one_well(tmp_path):
    out = tmp_path / "pred.csv"
    cmd = [sys.executable, str(ROOT / "src" / "predict.py"), "--input", str(DATA), "--well", "16/2-7",
           "--out", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    pred = pd.read_csv(out)
    assert list(pred.columns) == ["WELL", "DEPTH_MD", "LITHOLOGY_CODE", "LITHOLOGY", "PROBABILITY"]
    assert (pred["WELL"] == "16/2-7").all() and len(pred) > 1000
    assert pred["DEPTH_MD"].is_monotonic_increasing
    assert pred["PROBABILITY"].between(0, 1).all()


@pytest.mark.skipif(not MODEL.exists(), reason="needs models/")
def test_unknown_well_fails_cleanly(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text("WELL;DEPTH_MD;GR\nA;1000;50\n")
    r = subprocess.run([sys.executable, str(ROOT / "src" / "predict.py"), "--input", str(csv), "--well", "B",
                        "--out", str(tmp_path / "o.csv")], capture_output=True, text=True)
    assert r.returncode == 2 and "not found" in r.stderr
