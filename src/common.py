"""Shared constants and loaders for the FORCE 2020 lithology project."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"

TARGET = "FORCE_2020_LITHOFACIES_LITHOLOGY"
WELL = "WELL"
DEPTH = "DEPTH_MD"
SEED = 42

# Lithology codes used by the competition (order = row/column order of penalty_matrix.npy,
# taken from lithology_competition/data/test_code.py in the competition repo).
LITHOLOGY_CODES = [30000, 65030, 65000, 80000, 74000, 70000, 70032, 88000, 86000, 99000, 90000, 93000]
LITHOLOGY_NAMES = {
    30000: "Sandstone",
    65030: "Sandstone/Shale",
    65000: "Shale",
    80000: "Marl",
    74000: "Dolomite",
    70000: "Limestone",
    70032: "Chalk",
    88000: "Halite",
    86000: "Anhydrite",
    99000: "Tuff",
    90000: "Coal",
    93000: "Basement",
}
CODE_TO_INDEX = {c: i for i, c in enumerate(LITHOLOGY_CODES)}

# Colours loosely following common lithology-log conventions (sand yellow, shale grey/green, ...)
LITHOLOGY_COLORS = {
    30000: "#f4d03f",
    65030: "#c8a96e",
    65000: "#7f8c8d",
    80000: "#82e0aa",
    74000: "#d7bde2",
    70000: "#5dade2",
    70032: "#aed6f1",
    88000: "#f1948a",
    86000: "#bb8fce",
    99000: "#e67e22",
    90000: "#17202a",
    93000: "#922b21",
}


def read_force_csv(path: Path | str) -> pd.DataFrame:
    """Read a competition CSV (semicolon separated)."""
    return pd.read_csv(path, sep=";")


def load_train() -> pd.DataFrame:
    return read_force_csv(RAW / "train.csv")


def load_hidden_test() -> pd.DataFrame:
    """Final-scoring blind test set of the competition (10 wells, labels included)."""
    return read_force_csv(RAW / "hidden_test.csv")


def load_leaderboard_test() -> pd.DataFrame:
    """Open leaderboard test set (10 wells): features and targets come in two files."""
    feats = read_force_csv(RAW / "leaderboard_test_features.csv")
    target = read_force_csv(RAW / "leaderboard_test_target.csv")
    if not (feats[WELL].values == target[WELL].values).all() or not np.allclose(
        feats[DEPTH].values, target[DEPTH].values
    ):
        raise ValueError("leaderboard features and targets are not row-aligned")
    feats[TARGET] = target[TARGET].values
    return feats


def penalty_matrix() -> np.ndarray:
    return np.load(RAW / "penalty_matrix.npy")


def penalty_score(y_true_codes, y_pred_codes, A: np.ndarray | None = None) -> float:
    """Competition score: minus the mean penalty (0 is perfect, more negative is worse)."""
    A = penalty_matrix() if A is None else A
    t = np.array([CODE_TO_INDEX[int(c)] for c in y_true_codes])
    p = np.array([CODE_TO_INDEX[int(c)] for c in y_pred_codes])
    return float(-A[t, p].mean())
