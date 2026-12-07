"""Evaluate the trained models on wells that were never used for training or model selection.

Test sets (both from the competition repo, 10 wells each, no overlap with the 98 training wells):
* hidden_test      - the blind set used for the competition's final scoring
* leaderboard_test - the open test set used for the public leaderboard

Writes results/metrics.json, results/per_class_report.csv, results/top_confusions.csv,
results/figures/confusion_matrix.png and results/figures/test_well_true_vs_pred.png.

Usage:  python src/evaluate.py
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from common import (  # noqa: E402
    DEPTH, FIGURES, LITHOLOGY_CODES, LITHOLOGY_COLORS, LITHOLOGY_NAMES, MODELS, RESULTS, TARGET, WELL,
    load_hidden_test, load_leaderboard_test, penalty_matrix,
)
from prepare import FEATURES, prepare  # noqa: E402
from train import scores  # noqa: E402

TEST_SETS = {"hidden_test": load_hidden_test, "leaderboard_test": load_leaderboard_test}


def plot_confusion(y_true, y_pred, title, path):
    labels = [c for c in LITHOLOGY_CODES if c in set(y_true) | set(y_pred)]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm, dtype=float), where=row > 0)
    names = [LITHOLOGY_NAMES[c] for c in labels]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=6.5,
                        color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(labels)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True (geoscientist label)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="fraction of true class (row-normalised)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return labels, cm


def plot_well(d: pd.DataFrame, pred, well: str, path):
    order = np.argsort(d[DEPTH].to_numpy())
    z = d[DEPTH].to_numpy()[order]
    tracks = [("GR", "GR (API)", "green"), ("RHOB", "RHOB (g/cc)", "red"), ("NPHI", "NPHI (v/v)", "blue")]
    fig, axes = plt.subplots(1, 5, figsize=(11, 10), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.6, 0.6]})
    for ax, (c, lab, col) in zip(axes, tracks):
        ax.plot(d[c].to_numpy()[order], z, color=col, lw=0.6)
        ax.set_xlabel(lab); ax.xaxis.set_label_position("top"); ax.grid(alpha=0.3)
    axes[2].invert_xaxis()
    used = set()
    for ax, lab, codes in [(axes[3], "True", d[TARGET].to_numpy()[order]), (axes[4], "Predicted", pred[order])]:
        for c in np.unique(codes):
            ax.fill_betweenx(z, 0, 1, where=codes == c, color=LITHOLOGY_COLORS[c], step="mid")
            used.add(c)
        ax.set_xticks([]); ax.set_xlabel(lab); ax.xaxis.set_label_position("top")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LITHOLOGY_COLORS[c]) for c in LITHOLOGY_CODES if c in used]
    axes[4].legend(handles, [LITHOLOGY_NAMES[c] for c in LITHOLOGY_CODES if c in used],
                   loc="center left", bbox_to_anchor=(1.05, 0.5), fontsize=8)
    axes[0].set_ylim(z.max(), z.min()); axes[0].set_ylabel("Measured depth (m)")
    fig.suptitle(f"Unseen test well {well}: geoscientist label vs model prediction")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main() -> None:
    config = json.loads((MODELS / "config.json").read_text())
    selected = config["selected_model"]
    models = {n: joblib.load(MODELS / f"{n}.joblib") for n in ("random_forest", "lightgbm")}
    A = penalty_matrix()
    FIGURES.mkdir(parents=True, exist_ok=True)

    metrics = {"selected_model": selected, "selection": "chosen on cross-validation, not on test wells",
               "train_wells": len(config["train_wells"]), "test_sets": {}}
    preds = {}
    for set_name, loader in TEST_SETS.items():
        raw = loader()
        assert not set(raw[WELL]) & set(config["train_wells"]), "test well found in training wells"
        df, _ = prepare(raw)
        X = df[FEATURES].astype(np.float32)
        y = df[TARGET].to_numpy()
        entry = {"wells": int(df[WELL].nunique()), "samples": int(len(df)), "models": {}}
        for name, model in models.items():
            p = model.predict(X)
            entry["models"][name] = scores(y, p, A)
            preds[(set_name, name)] = (df, p)
            print(f"{set_name:17s} {name:14s} " + " ".join(f"{k}={v:.4f}" for k, v in entry["models"][name].items()))
        metrics["test_sets"][set_name] = entry

    # detailed analysis on the competition's final (hidden) test set with the selected model
    df, p = preds[("hidden_test", selected)]
    y = df[TARGET].to_numpy()
    rep = classification_report(y, p, labels=sorted(set(y)), output_dict=True, zero_division=0)
    per_class = pd.DataFrame(
        [{"code": c, "lithology": LITHOLOGY_NAMES[c], "precision": rep[str(c)]["precision"],
          "recall": rep[str(c)]["recall"], "f1": rep[str(c)]["f1-score"], "support": int(rep[str(c)]["support"])}
         for c in LITHOLOGY_CODES if str(c) in rep])
    per_class.round(4).to_csv(RESULTS / "per_class_report.csv", index=False)

    labels, cm = plot_confusion(y, p, f"Hidden test wells ({df[WELL].nunique()}) - {selected}",
                                FIGURES / "confusion_matrix.png")
    pairs = []
    for i, t in enumerate(labels):
        for j, q in enumerate(labels):
            if i != j and cm[i, j]:
                pairs.append({"true": LITHOLOGY_NAMES[t], "predicted": LITHOLOGY_NAMES[q], "samples": int(cm[i, j]),
                              "share_of_true_class": cm[i, j] / cm[i].sum(),
                              "share_of_all_errors": cm[i, j] / (cm.sum() - np.trace(cm))})
    top = pd.DataFrame(pairs).sort_values("samples", ascending=False).head(12)
    top.round(4).to_csv(RESULTS / "top_confusions.csv", index=False)

    # one test well for the side-by-side plot: the hidden-test well with the most lithology classes
    well = df.groupby(WELL)[TARGET].nunique().idxmax()
    m = (df[WELL] == well).to_numpy()
    plot_well(df[m], p[m], well, FIGURES / "test_well_true_vs_pred.png")
    metrics["plotted_well"] = {"well": well, **scores(y[m], p[m], A)}
    metrics["per_well_hidden_test"] = {
        w: scores(y[(df[WELL] == w).to_numpy()], p[(df[WELL] == w).to_numpy()], A) for w in sorted(df[WELL].unique())
    }

    lb_path = RESULTS / "leaderboard_reference.csv"
    if lb_path.exists():
        lb = pd.read_csv(lb_path)
        ours = metrics["test_sets"]["hidden_test"]["models"][selected]["penalty_score"]
        metrics["competition_comparison"] = {
            "source": "https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition (readme, "
                      "'Results of final scoring', 13 teams scored on the hidden test set)",
            "winner_final_score": float(lb["final_test_score"].max()),
            "median_final_score": float(lb["final_test_score"].median()),
            "last_final_score": float(lb["final_test_score"].min()),
            "our_hidden_test_score": ours,
            "teams_scoring_better_than_us": int((lb["final_test_score"] > ours).sum()),
            "teams_scored": int(len(lb)),
        }

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(per_class.round(3).to_string(index=False))
    print(top.round(3).to_string(index=False))
    print(json.dumps(metrics.get("competition_comparison", {}), indent=2))


if __name__ == "__main__":
    main()
