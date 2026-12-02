# Section 03 — Machine Learning Model Development

**Research project:** A News-Augmented Hybrid Machine Learning Framework for Regional Gasoline Price Forecasting  
**Researchers:** Rion Rodrigues and Daud Adhami  
**Course:** MENG-4040-0NA  
**Instructor:** Professor Weijing Ma

## Scope

This research stage trains one-week-ahead Ontario regular gasoline price forecasters using the chronological, government-source-derived outputs from Section 02. It compares a persistence baseline, linear regression, random forest, histogram-based gradient boosting, and a feedforward neural network. Models are fitted and compared in two matched configurations: Ontario-only and Ontario plus lagged U.S. national/regional features. No LLM/news covariates enter this stage.

## Data provenance and expected inputs

The notebook locates the *unique* Section 02 `data/model_ready` folder within the top-level `ML Project` directory, regardless of any intervening nested folders, and requires the six exact CSVs:

- `ontario_only_matched_train.csv`
- `ontario_only_matched_validation.csv`
- `ontario_only_matched_test.csv`
- `cross_regional_matched_train.csv`
- `cross_regional_matched_validation.csv`
- `cross_regional_matched_test.csv`

These files must have been generated from the real Ontario and EIA inputs by the completed Section 02 notebook. The separate `ontario_only_full_*.csv` files are **not** used in paired cross-regional tests, because their observation sets can differ. No raw data, precomputed estimates, or fictitious performance values are bundled.

## Reproducible execution

1. Place the entire `03_ML_Models` directory anywhere below your existing top-level `ML Project` folder. Keep its `src` directory next to `Section_03_Model_Development.ipynb`.
2. Ensure Section 02 exported the six matched model-ready CSVs.
3. In the active Jupyter Python environment, install `pip install -r requirements.txt` (the command must run from the directory containing this file, or use its full path).
4. Open `Section_03_Model_Development.ipynb` and execute all cells in order. Model training may be computationally intensive, particularly the tree ensembles and neural networks.
5. The notebook saves trained model artifacts, a provenance manifest, candidate validation scores, final held-out results, comparisons, per-market diagnostics, and research figures under `outputs/`.

For isolated software verification: run `python -m unittest discover -s tests -v` in the `03_ML_Models` directory. Test fixtures are synthetic and are deliberately not included in any research outputs.

## Research protocol

- The forecast target is the price in the next calendar week in **Canadian cents per litre**.
- Both regional configurations use exactly the same market-target weeks for fair comparisons.
- Hyperparameters are chosen using the chronological validation partition, then selected models are refitted on training+validation and scored once on the untouched test partition.
- All scaling and category encoding are fitted within training data, inside saved sklearn pipelines.
- Reports distinguish descriptive accuracy gains from statistical significance; uncertainty and stress-testing analyses are scheduled for Section 05.
- News-derived data will be assessed in Section 04, in a separate ablation.
- Actual publication-time verification of the EIA weekly regional features remains a documented limitation; conservative one-week lags do not alone prove historical real-time availability.

## Outputs

`outputs/tables/` — 6 CSV research tables  
`outputs/predictions/` — individual held-out forecast rows  
`outputs/models/` — 8 trained and serialized model pipelines  
`outputs/figures/` — 4 diagnostics plots  
`outputs/reports/` — source/model manifest and automatically generated data-derived results narrative

## Software requirements

Python 3.10+ recommended with pandas, NumPy, scikit-learn >=1.3, matplotlib, joblib, and Jupyter/IPython. The pinned random seed is 42. Results may vary slightly across scikit-learn versions and computers; versions are logged in the manifest.
