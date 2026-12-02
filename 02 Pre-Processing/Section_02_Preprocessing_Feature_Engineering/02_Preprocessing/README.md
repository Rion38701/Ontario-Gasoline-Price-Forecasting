# Section 02 — Data Preprocessing and Feature Engineering

**Research project:** News-Augmented Hybrid Machine Learning Framework for Regional Gasoline Price Forecasting  
**Course:** MENG-4040-0NA — Dr. Weijing Ma  
**Researchers:** Rion Rodrigues; Daud Adhami  
**Study cutoff:** 2026-11-30

## Data sources and original files

This section uses the exact two CSV files saved by the executed Section 01 notebook:

- `ontario_regular_gasoline_weekly.csv`
- `eia_us_regional_regular_gasoline_weekly.csv`

It searches within the encompassing `ML Project` folder, including nested Section 01 directories. It does **not** re-download data, edit any original file, or replace a missing government record. If multiple Section 01 datasets are found, it refuses to choose a snapshot silently. Source SHA-256 hashes are included in its output manifest.

## Directory structure

Extract `02_Preprocessing/` directly under your existing `ML Project/` directory. Its contents are:

- `Section_02_Feature_Engineering.ipynb`: research methodology, measured data results, tables and figures.
- `src/feature_engineering.py`: modular, reusable feature generation and exports.
- `tests/test_feature_engineering.py`: deterministic software tests using **synthetic fixtures solely for validation**. These fixtures are not project evidence or empirical results.
- `data/model_ready/`: generated chronological model datasets.
- `outputs/tables/`, `outputs/figures/`, `outputs/reports/`: reproducible artifacts and provenance.

Run the notebook with a Python 3.10+ kernel and the dependencies defined in `requirements.txt`. The notebook may be executed from the `02_Preprocessing/` directory or the project root. To run tests independently from `02_Preprocessing`, use `python -m unittest discover -s tests -v`.

## Forecasting specification

The target is **next week's Ontario regular gasoline retail price, in CAD cents per litre, for a specific city**. Prediction origin is Monday week `t`; target date is Monday week `t+1`. Observed Ontario prices at `t` and prior weeks form the baseline predictors. EIA predictors are **dated week `t-1` or earlier** to reduce the risk of using information that would not have been published at prediction time.

- Market-level observations with Ontario `Market_Type == City` are included. Published province-wide average series are excluded to avoid counting aggregates as independent cities.
- Individual market calendars are reindexed to *actual weekly dates*. Missing prices are never filled, interpolated, or treated as zeros. Training examples require observed next-calendar-week prices.
- Group-specific lag and trailing-window features do not draw information from other Ontario markets.
- Regional U.S. prices remain in their reported USD/gallon units as **additional covariates**. They are not treated as Ontario prices, and model comparisons use identical Ontario target rows.
- Partition dates are selected chronologically using unique **target weeks**. No market-week target appears in more than one split. Feature scaling and category encoding must be fitted on the *training split only*, during Section 03.

## Data exports

Each paired model family (Ontario-only and Ontario+U.S.) contains exactly the same target dates and Ontario observations. `ontario_only_full_*` retains all eligible Ontario observations for supplementary coverage analysis; it uses a separate chronological split and should **not** be compared directly to paired-model test performance.

The notebook writes nine CSV files:

- `ontario_only_full_{train,validation,test}.csv`
- `ontario_only_matched_{train,validation,test}.csv`
- `cross_regional_matched_{train,validation,test}.csv`

Each contains identifiers (`Market`, `Week_Monday`, `Target_Week`), numeric input features and the `Target_next_week` label. The output feature registry defines every input's meaning and availability assumption.

## Important limitations and interpretation

Date-based EIA lagging is a conservative weekly proxy, **not proof** that every historical EIA publication was available at the forecast origin. A later point-in-time release audit is needed before production claims. Similarly, Ontario survey dates are not definitive public release timestamps. This implementation assumes latest Ontario observations are available at the prediction origin; a stricter operational system would lag Ontario features as required by verified release timings.

The files produced by this section establish forecasting-ready data and reproducibility, not model performance. Experimental metrics, hyperparameter selection, ablations and error/fairness audits belong in subsequent project sections.
