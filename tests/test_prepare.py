import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prepare import FEATURES, RANGE_RULES, add_features, clean  # noqa: E402


def _frame(**cols):
    n = len(next(iter(cols.values())))
    base = {"WELL": ["W1"] * n, "DEPTH_MD": np.arange(n) * 0.152 + 1000.0}
    base.update(cols)
    return pd.DataFrame(base)


def test_sentinels_become_nan():
    df = _frame(SP=[-999.0, 50.0, -999.25], GR=[60.0, -999.0, 70.0])
    out, report = clean(df)
    assert out["SP"].isna().tolist() == [True, False, True]
    assert out["GR"].isna().tolist() == [False, True, False]
    assert report["SP: null sentinel"]["samples_set_to_nan"] == 2


@pytest.mark.parametrize("rule", RANGE_RULES, ids=lambda r: r.log)
def test_range_rule_edges(rule):
    inside = (rule.low + rule.high) / 2
    low_val = rule.low if rule.low_inclusive else rule.low + 1e-6
    values = [inside, low_val, rule.high, rule.low - 1.0, rule.high + 1.0]
    out, report = clean(_frame(**{rule.log: values}))
    assert out[rule.log].isna().tolist() == [False, False, False, True, True]
    assert report[f"{rule.log}: range"]["samples_set_to_nan"] == 2


def test_resistivity_zero_is_invalid():
    out, _ = clean(_frame(RDEP=[0.0, 0.5, -0.01]))
    assert out["RDEP"].isna().tolist() == [True, False, True]


def test_valid_values_are_not_modified():
    df = _frame(RHOB=[2.31, 2.65], NPHI=[0.25, 0.1], GR=[45.2, 120.7])
    out, _ = clean(df)
    pd.testing.assert_frame_equal(out, df)


def test_clean_does_not_mutate_input():
    df = _frame(GR=[-999.0, 50.0])
    clean(df)
    assert df["GR"].iloc[0] == -999.0


def test_features_per_well_and_order_preserved():
    df = pd.DataFrame(
        {
            "WELL": ["B", "A", "B", "A", "B", "A"],
            "DEPTH_MD": [10.0, 5.0, 10.152, 5.152, 10.304, 5.304],
            "GR": [10.0, 100.0, 20.0, 110.0, 30.0, 120.0],
            "RDEP": [1.0, 10.0, 100.0, 1.0, 10.0, 100.0],
        }
    )
    out = add_features(df)
    assert set(FEATURES) <= set(out.columns)
    assert out.index.equals(df.index)
    np.testing.assert_allclose(out["LOG_RDEP"], np.log10(df["RDEP"]))
    # GR normalised within each well: the smallest value in each well is below its P5 -> slightly negative
    assert out.loc[df["WELL"] == "A", "GR_NORM"].between(-0.2, 1.2).all()
    # gradient is computed inside a well, never across the boundary between two wells
    grad_a = out.loc[df["WELL"] == "A"].sort_values("DEPTH_MD")["GR_NORM_GRAD"]
    assert np.isnan(grad_a.iloc[0]) and grad_a.iloc[1:].notna().all()
    assert out["MISSING_RHOB"].eq(1).all()
