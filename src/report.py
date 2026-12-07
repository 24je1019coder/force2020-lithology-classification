"""Write the numeric tables of README.md from the files in results/ (so no number is typed by hand).

Replaces everything between <!-- name:start --> and <!-- name:end --> markers in README.md.
Usage:  python src/report.py
"""

from __future__ import annotations

import json
import re

import pandas as pd

from common import RESULTS, ROOT

NICE = {"random_forest": "Random Forest", "lightgbm": "LightGBM"}


def fmt(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def cv_table(cv: dict) -> str:
    lines = ["| Model | Accuracy | Macro-F1 | Penalty score |", "|---|---|---|---|"]
    for name, r in cv["models"].items():
        s = r["summary"]
        lines.append(f"| {NICE[name]} | " + " | ".join(
            f"{fmt(s[m]['mean'])} ± {fmt(s[m]['std'])}" for m in ("accuracy", "macro_f1", "penalty_score")) + " |")
    return "\n".join(lines)


def test_table(m: dict) -> str:
    lines = ["| Test set | Wells | Samples | Model | Accuracy | Macro-F1 | Penalty score |",
             "|---|---|---|---|---|---|---|"]
    for set_name, e in m["test_sets"].items():
        for name, s in e["models"].items():
            star = " (selected)" if name == m["selected_model"] else ""
            lines.append(f"| {set_name} | {e['wells']} | {e['samples']:,} | {NICE[name]}{star} | "
                         f"{fmt(s['accuracy'])} | {fmt(s['macro_f1'])} | {fmt(s['penalty_score'])} |")
    return "\n".join(lines)


def comparison(m: dict) -> str:
    c = m.get("competition_comparison")
    if not c:
        return "_Leaderboard table could not be downloaded._"
    return (
        f"| | Penalty score on the hidden test wells |\n|---|---|\n"
        f"| Competition winner | {fmt(c['winner_final_score'], 4)} |\n"
        f"| Median of the {c['teams_scored']} teams scored | {fmt(c['median_final_score'], 4)} |\n"
        f"| Last of the {c['teams_scored']} teams scored | {fmt(c['last_final_score'], 4)} |\n"
        f"| **This project ({NICE[m['selected_model']]})** | **{fmt(c['our_hidden_test_score'], 4)}** |\n\n"
        f"{c['teams_scoring_better_than_us']} of the {c['teams_scored']} finalist teams scored better. "
        f"Source: {c['source']}."
    )


def per_class() -> str:
    df = pd.read_csv(RESULTS / "per_class_report.csv")
    lines = ["| Lithology | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.lithology} | {fmt(r.precision)} | {fmt(r.recall)} | {fmt(r.f1)} | {r.support:,} |")
    return "\n".join(lines)


def confusions() -> str:
    df = pd.read_csv(RESULTS / "top_confusions.csv").head(8)
    lines = ["| True | Predicted as | Samples | % of true class | % of all errors |", "|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.true} | {r.predicted} | {r.samples:,} | {100 * r.share_of_true_class:.1f} | "
                     f"{100 * r.share_of_all_errors:.1f} |")
    return "\n".join(lines)


def cleaning() -> str:
    rep = json.loads((RESULTS / "cleaning_report.json").read_text())
    lines = ["| Log | Rule (value kept if inside) | Samples set to NaN | Physical reason |", "|---|---|---|---|"]
    for name, r in rep["rules"].items():
        if r["samples_set_to_nan"] or "range" in name:
            log = name.split(":")[0]
            lines.append(f"| {log} | {r['rule']} | {r['samples_set_to_nan']:,} | {r.get('reason', 'null code')} |")
    return f"Applied to {rep['rows']:,} training samples from {rep['wells']} wells.\n\n" + "\n".join(lines)


def plotted_well(m: dict) -> str:
    w = m["plotted_well"]
    return (f"Well **{w['well']}** (hidden test): accuracy {fmt(w['accuracy'])}, macro-F1 {fmt(w['macro_f1'])}, "
            f"penalty score {fmt(w['penalty_score'])}.")


def main() -> None:
    m = json.loads((RESULTS / "metrics.json").read_text())
    cv = json.loads((RESULTS / "cv_metrics.json").read_text())
    blocks = {"cv": cv_table(cv), "test": test_table(m), "comparison": comparison(m), "perclass": per_class(),
              "confusions": confusions(), "cleaning": cleaning(), "well": plotted_well(m)}
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    for key, body in blocks.items():
        pat = re.compile(rf"(<!-- {key}:start -->\n).*?(<!-- {key}:end -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"README is missing the {key} markers")
        text = pat.sub(lambda mo: mo.group(1) + body + "\n" + mo.group(2), text)
    readme.write_text(text, encoding="utf-8")
    print("README tables updated from results/")


if __name__ == "__main__":
    main()
