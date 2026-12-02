# Section 05 — Statistical Evaluation and Error Analysis

## Study design
The Section 03 and Section 04 studies use separate chronological held-out intervals. All statistical comparisons reported here pair models evaluated on identical observed market-weeks within the same study. Statistical procedures do not re-fit models or use the test set for model selection.

## Section 03: Original-price-study holdout
The persistence model achieved MAE 4.229 and RMSE 6.063 CAD cents/litre. The model family chosen by the pre-existing validation record (Linear Regression) achieved MAE 4.149 and RMSE 5.924 on 3,794 held-out market-weeks. Across 14 Ontario markets, the minimum and maximum MAE were 2.895 and 5.220 CAD cents/litre, respectively (gap 2.326). These group-level differences describe unequal predictive reliability across locations; they do not demonstrate demographic bias or establish a causal mechanism.

## Inferential protocol
For pre-specified same-market-week comparisons, the difference in absolute errors is averaged within each target week and bootstrapped using four-week circular blocks to partially retain serial dependence. The 95% percentile intervals and null-centered approximate p values are reported with Holm adjustments. Observed estimates and confidence intervals remain conditional on this chosen block length and holdout period.

## Section 04: news-era ablation
The news-era matched sample included 252 market-week rows across 18 held-out weeks. Adding LLM-derived features to GDELT metadata changed MAE by +0.000 CAD cents/litre (positive means the full model has lower error). Valid LLM annotations were available in 6 of 18 held-out forecast-origin weeks. Limited news sample: descriptive LLM ablation only; all current-version LLM directional impact labels equal zero. Corrected Section 04 provides a separate annotation coverage indicator, but missing LLM labels still carry zero-valued derived features; zeros are not evidence of neutral real-world news. The corrected Section 04 analysis was performed after initial inspection of the same test interval and remains exploratory rather than a fresh confirmatory test. These observations are associations, not causal estimates.

## Interpretation and ethics
Large absolute errors and realized large price changes are analyzed descriptively; the high-change threshold is obtained from training-period labels only. Regional disparity is assessed using error rates per Ontario market, not protected-class demographics. The project should not be used as an authoritative retail-price quote or consumer financial guidance, especially when rapid supply shocks or missing news coverage occur.
