# Member 6 Deliverables — Modeling, Metrics & Prediction

## Input (from Member 5)
- `outputs/regression_member5/regression_train_scaled.csv` (4,000 rows × 10 standardized predictors + `Appliances`)
- `outputs/regression_member5/regression_test_scaled.csv` (1,000 rows × 10 standardized predictors + `Appliances`)
- `outputs/regression_member5/selected_features.json`
- `outputs/regression_member5/scaler_parameters.csv`
- `outputs/regression_member5/feature_correlation_ranking.csv`
- `outputs/regression_member5/member5_handoff_summary.json`

## Notebook
- `notebooks/04_regression_member6_modeling_evaluation.ipynb`

## Key Results Summary (Held-Out Test Set, n = 1,000)

| Model | Features | Train R² | 5-Fold CV R² | Test MSE (Wh²) | Test RMSE (Wh) | Test MAE (Wh) | Test R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple Linear Regression (`hour`) | 1 | 0.1228 | 0.1209 | 1458.54 | 38.19 | 28.20 | 0.1255 |
| Multiple Linear Regression (Top 10) | 10 | 0.2233 | 0.2184 | 1281.36 | 35.80 | 27.22 | 0.2318 |
| Decision Tree (Default, Unpruned) | 10 | 1.0000 | 0.1043 | 1447.05 | 38.04 | 22.95 | 0.1324 |
| Decision Tree (CV-Tuned: `max_depth=10, min_samples_leaf=20`) | 10 | 0.5000 | 0.3513 | 1069.73 | 32.71 | 22.91 | 0.3586 |
| **Random Forest Regressor (200 trees)** | **10** | **0.9383** | **0.5091** | **701.22** | **26.48** | **18.13** | **0.5796** |

## Exported Outputs (`outputs/regression_member6/`)
### Tables & Metadata
- `regression_metrics_table.csv` — Final comparison table (Train R², 5-Fold CV R², Test MSE, RMSE, MAE, R²)
- `multiple_linear_regression_coefficients.csv` — Standardized ($\beta$) and raw-unit ($b$) MLR slopes
- `model_feature_importance.csv` — Feature importance comparison across MLR, Tuned Decision Tree, and Random Forest
- `test_predictions_actual_vs_predicted.csv` — Row-level held-out test predictions & residuals keyed by `source_row_index`
- `new_readings_predictions.csv` — Predicted `Appliances` (Wh) for 5 realistic unseen environmental scenarios
- `member6_summary.json` — Machine-readable summary of all settings, equations, and metrics

### Visualizations
- `01_simple_linear_regression_train_test.png` — Lab 5 style Training vs. Test regression lines (`Appliances` vs. `hour`) with hourly mean curve
- `02_mlr_standardized_coefficients.png` — Horizontal bar chart of Multiple Linear Regression standardized coefficients
- `03_decision_tree_cv_tuning.png` — 5-fold CV hyperparameter tuning curve (`max_depth` × `min_samples_leaf`) on training data
- `04_feature_importance_comparison.png` — Random Forest importance vs. Multiple LR normalized $|\beta|$
- `05_model_metrics_comparison.png` — 3-panel comparison of Test RMSE, Test R², and Train vs. CV vs. Test R²
- `06_predicted_vs_actual_scatter.png` — 2×2 Predicted vs. Actual scatter grid with `y = x` ideal line & fit trend
- `07_residual_analysis_plots.png` — 2×4 Residuals vs. Predicted scatter and residual error distributions
- `08_new_readings_predictions.png` — Grouped bar chart of predicted energy usage across 5 new unseen environmental scenarios

## Leakage & Integrity Safeguards
- `source_row_index` is strictly excluded from predictors.
- 5-fold CV uses a `Pipeline([StandardScaler, model])` on the training split only; Multiple LR CV R² (`0.218383`) matches Member 5's handoff checksum exactly.
- Decision Tree tuning (`GridSearchCV`) runs strictly on the training set (`4,000` rows); the held-out test set (`1,000` rows) is evaluated once at the end.
- New environmental readings are standardized with Member 5's exact `scaler_parameters.csv` (`Mean`, `Scale`) before prediction.
