"""Cleaning and feature engineering for FORCE 2020 well logs.

Pipeline (each step is applied per well and never looks at labels):
1. Physical-range cleaning: values that cannot be real measurements are set to NaN (never clipped,
   never replaced by a "better" value). Every rule and the number of samples it touched is reported.
2. log10 of resistivities (resistivity spans 4 decades; its information is in the ratio, not the difference).
3. Per-well GR normalisation to the well's own P5-P95 range (removes tool / calibration / borehole offsets
   between wells, keeps the shape of the curve).
4. Depth-window features per well: centred rolling mean and depth gradient of key logs (context from
   neighbouring samples - a geologist never reads one depth sample alone).
5. Missing-value flags. The median fill itself is fitted on training wells only inside the model
   pipeline (sklearn SimpleImputer in src/train.py), so test wells never leak into the fill values.

Run `python src/prepare.py` to apply the cleaning to the training wells and write
results/cleaning_report.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from common import DEPTH, RESULTS, WELL, load_train

# Logs used as model inputs. Chosen because they are present in most wells (see notebooks/01_explore).
# DTS, SGR, RMIC, RXO, ROPA, MUDWEIGHT are missing in 70-95% of samples; ROP/MUDWEIGHT are drilling
# parameters, not formation measurements.
INPUT_LOGS = ["GR", "RHOB", "NPHI", "DTC", "PEF", "CALI", "RDEP", "RMED", "SP", "DRHO", "BS"]

# Null sentinels written by logging software instead of a blank.
SENTINELS = (-999.0, -999.25, -999.9, -9999.0)


@dataclass(frozen=True)
class RangeRule:
    log: str
    low: float
    high: float
    reason: str
    low_inclusive: bool = True


# Physical validity windows. Outside them the value is not a formation property (tool failure,
# washout, unit error, null code), so it is set to NaN.
RANGE_RULES = [
    RangeRule("GR", 0.0, 500.0, "GR is a count rate >= 0; >500 API exceeds even very hot organic shales"),
    RangeRule("RHOB", 1.0, 3.2, "bulk density below fresh water (1.0) or above common heavy minerals (~3.2 g/cc)"),
    RangeRule("NPHI", -0.05, 1.0, "neutron porosity is a fraction; small negatives allowed for matrix-scale noise"),
    RangeRule("DTC", 40.0, 240.0, "compressional slowness between fast dolomite (~43) and fluid (~190-240 us/ft)"),
    RangeRule("PEF", 0.0, 10.0, "rock-forming minerals are 1.8-5.1 b/e; >10 means barite mud or tool error"),
    RangeRule("CALI", 4.0, 30.0, "hole diameter below 4 in or above 30 in is not a real caliper reading"),
    RangeRule("RDEP", 0.0, 2000.0, "resistivity must be > 0; tools saturate near 2000 ohm.m", low_inclusive=False),
    RangeRule("RMED", 0.0, 2000.0, "resistivity must be > 0; tools saturate near 2000 ohm.m", low_inclusive=False),
    RangeRule("DRHO", -1.0, 1.0, "density correction beyond +-1 g/cc means the density reading is not valid"),
    RangeRule("BS", 4.0, 36.0, "bit sizes used offshore are 6-26 in"),
]

WINDOW_LOGS = ["GR_NORM", "RHOB", "NPHI", "DTC", "LOG_RDEP", "PEF"]
WINDOW = 7  # samples; at the 0.152 m sampling this is ~1 m


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a copy with invalid values set to NaN, plus a report of what each rule touched."""
    out = df.copy()
    report: dict[str, dict] = {}
    logs = [c for c in INPUT_LOGS if c in out.columns]

    for log in logs:
        mask = out[log].isin(SENTINELS)
        n = int(mask.sum())
        if n:
            out.loc[mask, log] = np.nan
        report[f"{log}: null sentinel"] = {"samples_set_to_nan": n, "rule": f"value in {list(SENTINELS)}"}

    for r in RANGE_RULES:
        if r.log not in out.columns:
            continue
        v = out[r.log]
        too_low = (v < r.low) if r.low_inclusive else (v <= r.low)
        mask = v.notna() & (too_low | (v > r.high))
        n = int(mask.sum())
        if n:
            out.loc[mask, r.log] = np.nan
        lo = "[" if r.low_inclusive else "("
        report[f"{r.log}: range"] = {
            "samples_set_to_nan": n,
            "rule": f"keep {lo}{r.low}, {r.high}]",
            "reason": r.reason,
        }
    return out, report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a *cleaned* frame. Works per well; row order is preserved."""
    out = df.copy()
    for c in INPUT_LOGS:  # a well file may lack a log entirely
        if c not in out.columns:
            out[c] = np.nan

    # missing flags on the cleaned raw logs (before anything is derived from them)
    for c in INPUT_LOGS:
        out[f"MISSING_{c}"] = out[c].isna().astype(np.int8)

    out["LOG_RDEP"] = np.log10(out["RDEP"])
    out["LOG_RMED"] = np.log10(out["RMED"])

    g = out.groupby(WELL, sort=False)["GR"]
    p5, p95 = g.transform(lambda s: s.quantile(0.05)), g.transform(lambda s: s.quantile(0.95))
    spread = (p95 - p5).where(lambda s: s > 0)
    out["GR_NORM"] = (out["GR"] - p5) / spread

    # depth-window features, computed on depth-sorted samples of each well
    order = out.sort_values([WELL, DEPTH]).index
    s = out.loc[order]
    grouped = s.groupby(WELL, sort=False)
    for c in WINDOW_LOGS:
        out.loc[order, f"{c}_MEAN{WINDOW}"] = (
            grouped[c].rolling(WINDOW, center=True, min_periods=1).mean().reset_index(level=0, drop=True)
        )
        dz = grouped[DEPTH].diff()
        out.loc[order, f"{c}_GRAD"] = grouped[c].diff() / dz.where(dz > 0)
    return out


FEATURES = (
    [DEPTH]
    + [c for c in INPUT_LOGS if c not in ("RDEP", "RMED")]
    + ["LOG_RDEP", "LOG_RMED", "GR_NORM"]
    + [f"{c}_MEAN{WINDOW}" for c in WINDOW_LOGS]
    + [f"{c}_GRAD" for c in WINDOW_LOGS]
    + [f"MISSING_{c}" for c in INPUT_LOGS]
)


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """clean + add_features; returns the full frame (features in FEATURES) and the cleaning report."""
    cleaned, report = clean(df)
    return add_features(cleaned), report


def main() -> None:
    train = load_train()
    _, report = clean(train)
    total = {"rows": int(len(train)), "wells": int(train[WELL].nunique()), "rules": report}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "cleaning_report.json").write_text(json.dumps(total, indent=2) + "\n")
    for name, r in report.items():
        if r["samples_set_to_nan"]:
            print(f"{name:22s} {r['samples_set_to_nan']:>8d}  {r['rule']}")
    print(f"{len(FEATURES)} model features")


if __name__ == "__main__":
    main()
