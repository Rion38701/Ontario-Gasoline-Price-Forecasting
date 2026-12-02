# Section 05 — Performance Evaluation and Regional Audit

MENG-4040-0NA | Rion Rodrigues and Daud Adhami | Professor Weijing Ma

## Purpose

This code evaluates **saved out-of-sample predictions** from Sections 03 and 04. It does not train or update models, and does not fabricate missing headline classifications, gasoline prices, or metrics. Its Markdown is written as an academic research artifact.

## Project placement and use

Extract the `05_Evaluation/` folder anywhere under the **same `ML Project/` root** as Sections 02–04; keep `src/` beside the notebook. Open `Section_05_Performance_Evaluation.ipynb` and run all cells. Install dependencies once using `pip install -r requirements.txt` from the extracted `05_Evaluation/` directory.

The notebook recursively discovers the actual processed source CSVs below `ML Project/`, regardless of nested folder names. It **requires** Section 03's saved `holdout_test_predictions.csv` and validation-selected `table_03_validation_selected_settings.csv`. It **optionally** reads Section 04's `matched_news_era_predictions.csv` and associated news-coverage outputs. Archived Section 04 backups (`archive_pre_corrected_llm`) are excluded from active source discovery. Multiple *active* source copies remain an error until reconciled. The current-version `llm_extracted_headlines_v3.csv` is preferred over the earlier pilot audit.

Section 04 may still be processing its local LLM subset. In that case, Section 05 runs the independent Section 03 evaluation and explicitly records the Section 04 ablation as unavailable. A later run adds the news-era comparison once its complete saved predictions exist. The notebook never reuses Section 03 holdout values as replacements for Section 04 news-era data.

## Reproducibility outputs

Executing the notebook creates `outputs/tables/`, `outputs/figures/`, `outputs/reports/section05_evaluation_manifest.json`, and a data-derived `outputs/reports/section05_empirical_summary.md`.

Section 03 and Section 04 use **distinct** held-out time periods. Their MAE or RMSE estimates must never be compared directly. Paired contrasts are calculated only on identical market-weeks within the same study.

## Statistical and ethical cautions

A four-week circular moving-block bootstrap (2,000 draws) resamples weekly cross-market-averaged absolute-error differences. The confidence intervals and null-centered p-values are approximate, conditional on the block length. Holm adjustment addresses within-family multiplicity. The geography audit describes *regional error disparity*, not demographic bias. Corrected Section 04 uses a previously examined news-era test interval, so all its feature contrasts are descriptive/exploratory without confirmatory p-values. Where LLM annotations are sparse, their ablation is descriptive only; zeros representing unavailable classification are not evidence that energy-market news was absent.

## Tests

Run `python -m pytest -q tests` from `05_Evaluation` to check date alignment, paired-sample guards, reproducible block bootstrap output, and both available/missing Section 04 workflows. Test fixtures are generated in temporary directories and are **not** submitted as empirical observations.

## Compatibility with corrected Section 04

This version explicitly ignores archived earlier Section 04 prediction files and uses the versioned 24-headline annotation cache (if present), so it does not confuse pilot labels with current classifications. The full numerical evaluation always reads actual saved model predictions; the notebook does not invent missing results.
