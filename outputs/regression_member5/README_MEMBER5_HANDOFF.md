# Member 5 Deliverables and Handoff

## Input
`outputs/regression_member4/energydata_cleaned_member4.csv`

## Notebook
`notebooks/03_regression_member5_feature_selection.ipynb`

## Main outputs
- `01_correlation_heatmap.png`
- `02_appliances_distribution.png`
- `03_candidate_feature_distributions.png`
- `04_top_feature_correlations.png`
- `selected_features.csv` and `selected_features.json`
- `regression_train_scaled.csv` and `regression_test_scaled.csv`
- `scaler_parameters.csv`
- `cross_validation_r2_summary.csv`
- `feature_correlation_ranking.csv`
- `random_feature_audit.csv`
- `member5_handoff_summary.json`

## Member 6 handoff
Use `regression_train_scaled.csv` and `regression_test_scaled.csv`. The target is `Appliances`. Do not use `source_row_index` as a model feature. The selected predictor columns are already standardized; the target remains in Wh. Keep the same feature order in training and testing.

The split is reproducible (`test_size=0.20`, `random_state=42`). Feature ranking is calculated from the training partition only. The scaler is fitted on training data only. The 5-fold CV check uses a Pipeline so scaling is fitted separately inside each fold.
