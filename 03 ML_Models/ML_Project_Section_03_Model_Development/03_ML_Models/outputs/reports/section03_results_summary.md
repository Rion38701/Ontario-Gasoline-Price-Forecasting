# Section 03 — Observed Machine Learning Results

Test performance below is computed from the original government-data-derived Section 02 data, not from synthetic data or visual inspection.

The Ontario+U.S. matched population had 3,794 held-out city-week observations. The persistence baseline achieved a test MAE of 4.229 Canadian cents per litre and an RMSE of 6.063. The lowest-validation-MAE advanced family for Ontario+U.S. was Linear Regression (standard), with a held-out test MAE of 4.149 and RMSE of 5.924. In the identical-observation comparison for that family, including lagged U.S. features decreased the test MAE by 0.035 Canadian cents per litre relative to the corresponding Ontario-only model. This is a descriptive difference, not a statistically significant result; formal inference and event/news ablations are reserved for Sections 04–05.

The forecasting systems use observed week-t Ontario prices and U.S. observations dated week t−1 or older. The records do not prove historical real-time publication availability. Test comparisons should be interpreted as forecasting benchmarks, not causal claims about market linkages.