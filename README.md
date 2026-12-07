# Lithology prediction from well logs - FORCE 2020 (Norwegian Sea)

Predict the lithology (sandstone, shale, limestone, halite, ...) at every depth sample of a well from its
wireline logs, and test the model honestly on **wells it has never seen**.

![Test well: true vs predicted](results/figures/test_well_true_vs_pred.png)

## Problem

A petrophysicist interprets lithology from logs such as gamma ray (GR), bulk density (RHOB), neutron porosity
(NPHI), sonic (DTC), photoelectric factor (PEF) and resistivity. It is slow and subjective across hundreds of
wells. The FORCE 2020 competition released 118 Norwegian Sea wells with lithology labels hand-made by
geoscientists; the task is to reproduce those labels from the logs alone.

## Data

| | |
|---|---|
| Source | FORCE 2020 lithology competition, [competition repo](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition) (`lithology_competition/data`) and [Zenodo record](https://doi.org/10.5281/zenodo.4351156) |
| Wells | 98 training wells, 10 open-leaderboard test wells, 10 hidden (final-scoring) test wells - no well is in two sets |
| Samples | one row per 0.152 m of measured depth (about 1.17 M training rows) |
| Labels | 12 lithology classes (`FORCE_2020_LITHOFACIES_LITHOLOGY`) |
| Licence | Zenodo record CC BY 4.0; original well data from the Norwegian government under NOLD 2.0 |

**Citation:** Bormann P., Aursand P., Dilib F., Manral S., Dischington P. (2020). *FORCE 2020 well well log and
lithofacies dataset for machine learning competition.* Zenodo. DOI [10.5281/zenodo.4351156](https://doi.org/10.5281/zenodo.4351156).

The raw data are **not** in this repository. Download them with:

```bash
python src/download.py
```

This fetches `train.zip` (extracted to `train.csv`), `hidden_test.csv`, `leaderboard_test_features.csv`,
`leaderboard_test_target.csv`, `penalty_matrix.npy` and the scoring spreadsheet into `data/raw/`, prints the
SHA-256 of every file (also saved in [results/data_checksums.json](results/data_checksums.json)) and parses the
published final-scoring table into [results/leaderboard_reference.csv](results/leaderboard_reference.csv).
If a download is blocked, the script prints the exact URL and the target path so you can fetch it by hand.

Training class counts (samples, %, number of wells containing each class) are in
[results/class_counts_train.csv](results/class_counts_train.csv). Halite appears in only 3 training wells and
chalk in 11, so a well-wise split can leave a class almost unseen in some folds.

Exploration (class counts, missing data per log and per well, log plots, cross-plots) is in
[notebooks/01_explore.ipynb](notebooks/01_explore.ipynb).

![Cross-plots](results/figures/crossplots.png)

## Cleaning rules

Values that cannot be physical measurements are set to NaN. Nothing is clipped, smoothed or replaced by a
"better" value, and no rule looks at the labels. The counts below are produced by `python src/prepare.py`
([results/cleaning_report.json](results/cleaning_report.json)) and the rules are unit-tested in
[tests/test_prepare.py](tests/test_prepare.py).

<!-- cleaning:start -->
Applied to 1,170,511 training samples from 98 wells.

| Log | Rule (value kept if inside) | Samples set to NaN | Physical reason |
|---|---|---|---|
| SP | value in [-999.0, -999.25, -999.9, -9999.0] | 402 | null code |
| GR | keep [0.0, 500.0] | 72 | GR is a count rate >= 0; >500 API exceeds even very hot organic shales |
| RHOB | keep [1.0, 3.2] | 54 | bulk density below fresh water (1.0) or above common heavy minerals (~3.2 g/cc) |
| NPHI | keep [-0.05, 1.0] | 0 | neutron porosity is a fraction; small negatives allowed for matrix-scale noise |
| DTC | keep [40.0, 240.0] | 232 | compressional slowness between fast dolomite (~43) and fluid (~190-240 us/ft) |
| PEF | keep [0.0, 10.0] | 59,075 | rock-forming minerals are 1.8-5.1 b/e; >10 means barite mud or tool error |
| CALI | keep [4.0, 30.0] | 880 | hole diameter below 4 in or above 30 in is not a real caliper reading |
| RDEP | keep (0.0, 2000.0] | 0 | resistivity must be > 0; tools saturate near 2000 ohm.m |
| RMED | keep (0.0, 2000.0] | 7 | resistivity must be > 0; tools saturate near 2000 ohm.m |
| DRHO | keep [-1.0, 1.0] | 8,366 | density correction beyond +-1 g/cc means the density reading is not valid |
| BS | keep [4.0, 36.0] | 0 | bit sizes used offshore are 6-26 in |
<!-- cleaning:end -->

## Features

* 11 input logs: GR, RHOB, NPHI, DTC, PEF, CALI, RDEP, RMED, SP, DRHO, BS, plus measured depth. Logs missing in
  70-95% of samples (DTS, SGR, RMIC, RXO, ...) and drilling parameters (ROP, MUDWEIGHT) are not used.
* `log10` of deep and medium resistivity: resistivity spans four decades and behaves multiplicatively.
* Per-well GR normalisation to the well's own P5-P95 range: removes tool and calibration offsets between wells.
* Depth context: centred 7-sample (~1 m) rolling mean and depth gradient of GR_NORM, RHOB, NPHI, DTC, log RDEP, PEF,
  computed inside each well only.
* A missing flag per input log; the median fill is fitted on training wells only (inside the model pipeline,
  so it is refitted in every cross-validation fold).

Not used on purpose: the GROUP/FORMATION stratigraphy columns and X/Y location, which many competition teams
used. This model predicts from the logs and depth only.

## Method and why the split is by well

Neighbouring samples in a well are 15 cm apart and almost identical. If depths of one well were in both train and
test, the model would be graded on near-copies of its training rows and the score would be far too optimistic.
In practice the model is used on a **new well**, so it is validated the same way:

1. **GroupKFold (5 folds) by well** on the 98 training wells - each fold's validation wells are unseen.
2. The model is **selected on the cross-validation penalty score**, never on the test wells.
3. The selected model is refitted on all 98 wells and scored once on the 10 hidden test wells and the 10
   leaderboard test wells.

Models: a Random Forest baseline (trained on every 4th sample of each well to fit in laptop RAM) and LightGBM
(all samples). Seeds are fixed (42). Metrics: accuracy, macro-F1 (each class counts equally, important because
shale is 61.6% of training samples) and the competition **penalty score**: minus the average cost from the organisers'
penalty matrix, where geologically close mistakes (e.g. limestone vs chalk) cost less than distant ones
(e.g. sandstone vs halite). 0 is perfect; more negative is worse.

## Results

All numbers below are written into this README by `python src/report.py` from
[results/cv_metrics.json](results/cv_metrics.json), [results/metrics.json](results/metrics.json) and the CSVs
in `results/`.

**Cross-validation on the 98 training wells (GroupKFold by well, mean ± std over 5 folds)**

<!-- cv:start -->
| Model | Accuracy | Macro-F1 | Penalty score |
|---|---|---|---|
| Random Forest | 0.715 ± 0.036 | 0.349 ± 0.053 | -0.749 ± 0.080 |
| LightGBM | 0.704 ± 0.040 | 0.330 ± 0.019 | -0.774 ± 0.094 |
<!-- cv:end -->

**Unseen test wells**

<!-- test:start -->
| Test set | Wells | Samples | Model | Accuracy | Macro-F1 | Penalty score |
|---|---|---|---|---|---|---|
| hidden_test | 10 | 122,397 | Random Forest (selected) | 0.777 | 0.476 | -0.585 |
| hidden_test | 10 | 122,397 | LightGBM | 0.781 | 0.510 | -0.564 |
| leaderboard_test | 10 | 136,786 | Random Forest (selected) | 0.790 | 0.340 | -0.542 |
| leaderboard_test | 10 | 136,786 | LightGBM | 0.754 | 0.437 | -0.616 |
<!-- test:end -->

**Comparison with the competition (hidden test set, same penalty matrix)**

<!-- comparison:start -->
| | Penalty score on the hidden test wells |
|---|---|
| Competition winner | -0.4690 |
| Median of the 13 teams scored | -0.5091 |
| Last of the 13 teams scored | -0.9441 |
| **This project (Random Forest)** | **-0.5846** |

12 of the 13 finalist teams scored better. Source: https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition (readme, 'Results of final scoring', 13 teams scored on the hidden test set).
<!-- comparison:end -->

The finalists also used stratigraphy (GROUP/FORMATION), well location and heavy feature engineering and
ensembling; this project is a deliberately simple, logs-only model, so the gap is expected.

**Per-class results (hidden test wells, selected model)**

<!-- perclass:start -->
| Lithology | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Sandstone | 0.707 | 0.706 | 0.707 | 14,045 |
| Sandstone/Shale | 0.523 | 0.235 | 0.325 | 12,283 |
| Shale | 0.823 | 0.972 | 0.891 | 71,827 |
| Marl | 0.217 | 0.095 | 0.132 | 4,396 |
| Dolomite | 0.000 | 0.000 | 0.000 | 287 |
| Limestone | 0.594 | 0.607 | 0.601 | 8,374 |
| Chalk | 0.741 | 0.261 | 0.386 | 2,905 |
| Halite | 0.991 | 0.885 | 0.935 | 6,498 |
| Anhydrite | 0.896 | 0.303 | 0.453 | 597 |
| Tuff | 0.221 | 0.062 | 0.096 | 941 |
| Coal | 0.883 | 0.586 | 0.704 | 244 |
<!-- perclass:end -->

![Confusion matrix](results/figures/confusion_matrix.png)

<!-- well:start -->
Well **17/4-1** (hidden test): accuracy 0.698, macro-F1 0.345, penalty score -0.928.
<!-- well:end -->

This well was chosen automatically as the hidden-test well with the most lithology classes, so it is a hard
case, not a showcase: halite is found well, but the chalk/limestone, marl and sandstone/shale intervals above
2,700 m are often called shale or marl.

## Error analysis

Largest confusions on the hidden test wells (from [results/top_confusions.csv](results/top_confusions.csv)):

<!-- confusions:start -->
| True | Predicted as | Samples | % of true class | % of all errors |
|---|---|---|---|---|
| Sandstone/Shale | Shale | 7,833 | 63.8 | 28.6 |
| Marl | Shale | 2,473 | 56.3 | 9.0 |
| Sandstone | Shale | 1,931 | 13.8 | 7.1 |
| Limestone | Shale | 1,714 | 20.5 | 6.3 |
| Chalk | Limestone | 1,557 | 53.6 | 5.7 |
| Sandstone/Shale | Sandstone | 1,377 | 11.2 | 5.0 |
| Shale | Sandstone/Shale | 1,074 | 1.5 | 3.9 |
| Limestone | Sandstone | 1,049 | 12.5 | 3.8 |
<!-- confusions:end -->

Why these mistakes happen (petrophysics, not just statistics):

* **Sandstone/Shale -> Shale** is the largest single error. The class is a *mixture* (interbedded or shaly
  sand). Its GR, density and neutron sit between clean sand and shale, and when the beds are thinner than the
  ~0.6 m vertical resolution of density/neutron tools the logs average them, so the reading looks like shale.
  Shale is also 61.6% of the training samples, so the model leans to it when the evidence is ambiguous.
* **Marl -> Shale / Limestone.** Marl is a clay-carbonate mixture. With more clay it reads like shale (higher GR,
  higher NPHI); with more carbonate it reads like limestone. There is no sharp log boundary between the three.
* **Chalk -> Limestone.** Chalk *is* a limestone (CaCO3) - same PEF (~5.1) and similar GR. The difference is
  texture and porosity (chalk is fine-grained and often very porous), which shows mainly in density/neutron
  levels that overlap with porous limestone. The penalty matrix treats this as a cheap mistake for that reason.
* **Tuff -> Shale.** Altered volcanic ash turns into clay minerals, so GR, density and neutron look shale-like;
  tuff is also rare (1.3% of training samples), so the model has few examples.
* **Dolomite -> Shale / Limestone.** Only 1,688 training samples (0.14%), and thin dolomite stringers are averaged with
  their host rock by the tools.
* **Anhydrite -> Limestone.** Both are dense, low-GR, low-NPHI, with PEF around 5. Anhydrite's very high density
  (~2.98 g/cc) is the key separator, so when RHOB is missing or affected by the hole it falls back to limestone.
* What works well: **Halite** (very low density ~2.03 g/cc and near-zero GR/NPHI, unique on the cross-plot) and
  **Shale**. Coal (very low density) is found more than half of the time.

Note on model choice: LightGBM scored better than the Random Forest on the hidden test wells but worse on
the leaderboard test wells (see the table above). The Random Forest was selected beforehand on cross-validation,
and that choice was not changed after seeing the test results. The spread between folds and between the two
test sets shows how much the score depends on which wells are tested.

## How to run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) (or plain `pip`).

```bash
git clone https://github.com/24je1019coder/force2020-lithology-classification.git
cd force2020-lithology-classification
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt   # or: python -m venv .venv && pip install -r requirements.txt
# activate: .venv\Scripts\activate (Windows) or source .venv/bin/activate (Linux/macOS)

python src/download.py      # data -> data/raw/  (~160 MB download)
python src/prepare.py       # cleaning report
python -m pytest -q         # unit tests for the cleaning rules
python src/train.py         # 5-fold GroupKFold CV + final models -> models/  (~30 min on a 12-thread laptop)
python src/evaluate.py      # test-well metrics and figures -> results/
python src/report.py        # refresh the README tables from results/
```

**Reproducibility check.** A fresh clone run through all the steps above reproduced the cleaning report, data
checksums, every test-set metric and the per-class/confusion tables exactly, and the Random Forest CV exactly.
LightGBM CV scores moved in the third decimal place on 2 of 5 folds (multi-threaded floating-point summation
in LightGBM is not bit-for-bit deterministic); this did not change which model was selected.

### CLI

```bash
python src/predict.py --input data/raw/hidden_test.csv --well "16/2-7" --out predictions_16_2-7.csv
```

The input CSV (semicolon or comma separated) needs `WELL`, `DEPTH_MD` and any of the input logs; missing logs
are imputed. Pass the whole well, because GR normalisation and the depth-window features use the full log.
Output columns: `WELL, DEPTH_MD, LITHOLOGY_CODE, LITHOLOGY, PROBABILITY`. `--model random_forest` switches model.

### Docker

After `python src/train.py` has created `models/`:

```bash
docker build -t force2020-litho .
docker run --rm -v "$PWD/data:/app/data" force2020-litho --input data/raw/hidden_test.csv --well "16/2-7" --out data/pred_16_2-7.csv
```

(On Windows PowerShell use `-v "${PWD}/data:/app/data"`.)

## Project structure

```
├── src/
│   ├── common.py       constants (lithology codes, names, colours), loaders, penalty score
│   ├── download.py     reproducible download + SHA-256 + leaderboard table
│   ├── prepare.py      physical-range cleaning and feature engineering
│   ├── train.py        GroupKFold-by-well CV, model selection, final fit -> models/
│   ├── evaluate.py     unseen-well metrics, confusion matrix, well plot -> results/
│   ├── predict.py      CLI for one well
│   └── report.py       fills README tables from results/
├── notebooks/01_explore.ipynb
├── tests/test_prepare.py
├── results/            metrics (JSON/CSV) and figures - committed
├── data/               raw data - not committed (see Data)
├── models/             trained models - not committed (created by train.py)
├── Dockerfile
├── requirements.txt          pinned, full environment
└── requirements-predict.txt  pinned, CLI/Docker runtime only
```

## GitHub "About" (to paste)

* Description: `Lithology prediction from well logs (FORCE 2020, 118 Norwegian Sea wells) with leave-wells-out validation`
* Topics: `python`, `well-logs`, `petrophysics`, `machine-learning`, `petroleum-engineering`, `lithology`, `lightgbm`, `random-forest`, `geoscience`, `force-2020`

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data: CC BY 4.0 (Zenodo) / NOLD 2.0 (Norwegian government), not redistributed here.
