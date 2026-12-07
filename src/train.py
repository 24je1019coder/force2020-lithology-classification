"""Train Random Forest and LightGBM lithology classifiers with leave-wells-out validation.

* GroupKFold (5 folds) by WELL on the 98 training wells: every validation fold contains only wells the
  model has never seen, which is how the model will be used on a new well.
* The median imputer is inside the sklearn Pipeline, so in each fold it is fitted on that fold's
  training wells only.
* The final model is chosen on the cross-validation penalty score (never on the test wells), then
  refitted on all 98 training wells and saved to models/ with a JSON config.

Usage:  python src/train.py [--folds 5]
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from common import MODELS, RESULTS, SEED, TARGET, WELL, load_train, penalty_matrix, penalty_score
from prepare import FEATURES, prepare

# Random Forest is trained on every RF_STRIDE-th sample of each well. Neighbouring samples are 0.15 m
# apart and almost identical, so this loses little information and keeps memory within a laptop's RAM.
RF_STRIDE = 4

PARAMS = {
    "random_forest": dict(
        n_estimators=200, min_samples_leaf=5, max_features="sqrt", n_jobs=-1, random_state=SEED
    ),
    "lightgbm": dict(
        n_estimators=300,
        learning_rate=0.08,
        num_leaves=63,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    ),
}


def make_model(name: str) -> Pipeline:
    est = RandomForestClassifier(**PARAMS[name]) if name == "random_forest" else LGBMClassifier(**PARAMS[name])
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", est)])


def row_subset(name: str, df: pd.DataFrame) -> np.ndarray:
    """Positional indices of rows used to fit `name` (all rows, or a per-well stride for RF)."""
    if name != "random_forest":
        return np.arange(len(df))
    pos_in_well = df.groupby(WELL).cumcount().to_numpy()
    return np.flatnonzero(pos_in_well % RF_STRIDE == 0)


def scores(y_true, y_pred, A) -> dict:
    present = np.unique(y_true)  # macro-F1 over classes that exist in these wells
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "penalty_score": penalty_score(y_true, y_pred, A),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    df, _ = prepare(load_train())
    df = df.reset_index(drop=True)
    X = df[FEATURES].astype(np.float32)
    y = df[TARGET].to_numpy()
    groups = df[WELL].to_numpy()
    A = penalty_matrix()
    print(f"prepared {len(df)} samples, {df[WELL].nunique()} wells, {len(FEATURES)} features "
          f"in {time.time() - t0:.0f}s", flush=True)

    cv = GroupKFold(n_splits=args.folds)
    cv_results = {}
    for name in PARAMS:
        fit_rows = row_subset(name, df)
        folds = []
        for k, (tr, va) in enumerate(cv.split(X, y, groups)):
            assert not set(groups[tr]) & set(groups[va]), "a well is in both train and validation"
            tr = np.intersect1d(tr, fit_rows)  # validation always uses every sample
            t = time.time()
            model = make_model(name).fit(X.iloc[tr], y[tr])
            pred = model.predict(X.iloc[va])
            s = scores(y[va], pred, A)
            s.update(fold=k, n_val_wells=int(len(np.unique(groups[va]))), n_val_samples=int(len(va)))
            folds.append(s)
            print(f"{name:14s} fold {k}: acc={s['accuracy']:.4f} macroF1={s['macro_f1']:.4f} "
                  f"penalty={s['penalty_score']:.4f} ({time.time() - t:.0f}s)", flush=True)
        summary = {m: {"mean": float(np.mean([f[m] for f in folds])), "std": float(np.std([f[m] for f in folds]))}
                   for m in ("accuracy", "macro_f1", "penalty_score")}
        cv_results[name] = {"folds": folds, "summary": summary}

    best = max(cv_results, key=lambda n: cv_results[n]["summary"]["penalty_score"]["mean"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "cv_metrics.json").write_text(json.dumps(
        {"n_folds": args.folds, "split": "GroupKFold by WELL on 98 training wells",
         "selected_model": best, "selection_rule": "highest mean CV penalty score", "models": cv_results},
        indent=2) + "\n")
    print(f"selected by CV: {best}", flush=True)

    MODELS.mkdir(parents=True, exist_ok=True)
    for name in PARAMS:
        rows = row_subset(name, df)
        t = time.time()
        model = make_model(name).fit(X.iloc[rows], y[rows])
        joblib.dump(model, MODELS / f"{name}.joblib", compress=3)
        print(f"final {name} fitted on {len(rows)} samples ({time.time() - t:.0f}s)", flush=True)

    config = {
        "selected_model": best,
        "features": FEATURES,
        "classes": [int(c) for c in np.unique(y)],
        "params": PARAMS,
        "rf_row_stride": RF_STRIDE,
        "seed": SEED,
        "train_wells": sorted(map(str, np.unique(groups))),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    (MODELS / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
