# Data Mining Course Project — Final Technical Documentation

**Repository:** https://github.com/yousefmichael/DataMining_Project.git  
**Word Report (with all 31 embedded diagrams):** [`Final_Data_Mining_Project_Report.docx`](Final_Data_Mining_Project_Report.docx)  
**Tasks Covered:**
1. **Classification #4:** Customer Churn Prediction ([`notebooks/01_classification_churn.ipynb`](notebooks/01_classification_churn.ipynb))
2. **Regression #4:** Energy Consumption Prediction ([`notebooks/02_regression_energy.ipynb`](notebooks/02_regression_energy.ipynb))
3. **Association Rules #2:** Product Recommendation System ([`notebooks/03_association_retail.ipynb`](notebooks/03_association_retail.ipynb))

---

## 1. End-to-End Project Architecture

![End-to-End Project Architecture](outputs/project_architecture_diagram.png)

```mermaid
flowchart LR
    subgraph T1["Task 1: Classification #4 (Telco Churn)"]
        C1["Telco-Customer-Churn_5k.csv<br/>(5,000 × 21)"] --> C2["Clean & Impute 6 Blanks<br/>LabelEncode y • 80/20 Split"]
        C2 --> C3["OneHot (45→10) • Scale<br/>Train-Only Oversampling"]
        C3 --> C4["KNN (k=31) & GaussianNB<br/>ROC-AUC: 0.821 / 0.823"]
    end

    subgraph T2["Task 2: Regression #4 (Appliances Energy)"]
        R1["energydata_complete_dirty.csv<br/>(20,135 → 19,735 unique)"] --> R2["Drop 400 Dups • Parse Date<br/>Drop rv1/rv2 • IQR Peak Audit"]
        R2 --> R3["80/20 Split • Train Imputer<br/>Top-20 Selection • Scale"]
        R3 --> R4["Simple LR • Multiple LR<br/>DT (d=8) • RF (d=14, R²=0.441)"]
    end

    subgraph T3["Task 3: Association Rules #2 (Online Retail)"]
        A1["Online_Retail_5k.csv<br/>(5,014 rows, 264 invoices)"] --> A2["Dedup • Drop Non-Products<br/>3×IQR Qty/Price → 4,605"]
        A2 --> A3["Cap ≤100 Items → 237 Baskets<br/>154 Train / 32 Test Baskets"]
        A3 --> A4["Apriori → 3,852 Rules<br/>Hit Rate@3: 39.1% vs 7.9%"]
    end
```

---

## 2. University Grading Rubric Compliance (`DM Task Updated 2.pdf`)

| Part (Marks) | Requirement | Classification #4 | Regression #4 | Association Rules #2 |
|---|---|---|---|---|
| **A (2 Marks)** | Bring dataset | IBM Telco Churn (`5,000 × 21`) | UCI Appliances Energy (`20,135 → 19,735 × 29`) | UCI Online Retail (`5,014` rows, `264` invoices) |
| **B (4 Marks)** | Remove duplicates | `0` exact duplicates (9 distinct-ID basic plans kept) | Removed `400` exact duplicates (`20,135 → 19,735`) | Removed `79` duplicate line items (`5,014 → 4,935`) |
| **B (4 Marks)** | Missing values | `6` blank `TotalCharges` (`tenure=0`) imputed with `0` | `1,045` sensor NaNs imputed on Train split only | `0` missing `Description`; `1,193` missing `CustomerID` kept for invoice baskets |
| **B (4 Marks)** | Outliers' detection | `1.5×IQR` check on numeric cols (`0` outliers) | `1.5×IQR` audit; proved `>175 Wh` peaks = `38.66%` of total energy & preserved uncapped | `3×IQR` removed `320` extreme wholesale Quantity/UnitPrice rows (`→ 4,605`) |
| **B (4 Marks)** | Encoding & scaling | `LabelEncoder(y)`, `OneHotEncoder(X→45)`, `StandardScaler` | Timestamp → `hour`/`day_of_week`/`is_weekend`; `StandardScaler` | Binary basket list-of-lists (scaling N/A for Apriori) |
| **B (4 Marks)** | Imbalance & selection | Train-only `resample` (`50/50`) + Top `k=10` via CV | Dropped noise `rv1`/`rv2` + Top `20` via Train `|r|` | Dropped non-product codes, cap `≤100` items, frequent items `≥5` baskets (`135` items) |
| **C (1 Mark)** | Train/Test Split / CV | 80/20 Stratified Split (`4,000`/`1,000`) + 5-Fold CV | 80/20 Train/Test Split (`15,788`/`3,947`) | Train/Test Basket Split (`154` Train / `32` Test) |
| **D (2 Marks)** | Predict new values | 3 new customer profiles (High / Medium / Low risk) | 5 new unseen environmental scenarios (`03:00`–`19:00`) | 4 new shopper baskets recommended (rule + popularity fallback) |
| **E (2 Marks)** | Predicted vs. Actual | Confusion Matrices + probability plot | 2×2 Predicted vs. Actual scatter grid (`y = x`) | Train predicted confidence vs. Test actual confidence (`693` rules, `MAE = 0.182`) |
| **F (3 Marks)** | Evaluation metrics | Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC | MSE, RMSE, MAE, Train $R^2$, Test $R^2$ | Support, Confidence, Lift (`3,852` rules) + Hit Rate@3/5/10 |
| **G (2 Marks)** | Supporting visualizations | **13 PNGs** | **10 PNGs** (+ Arabic explanations) | **7 PNGs** |

---

## 3. Task 1 — Classification #4: Customer Churn Prediction

* **Notebook:** [`notebooks/01_classification_churn.ipynb`](notebooks/01_classification_churn.ipynb)
* **Dataset:** `datasets/Telco-Customer-Churn_5k.csv` (`5,000` rows × `21` columns; `Churn = No`: `3,688` [73.76%], `Churn = Yes`: `1,312` [26.24%])

### Preprocessing & Modeling Summary
1. **Cleaning:** Verified `0` exact duplicates / `0` duplicate `customerID`s; converted `TotalCharges` to numeric and imputed `6` blanks (all with `tenure = 0`) with `0` via `SimpleImputer`; checked `1.5×IQR` across `tenure`, `MonthlyCharges`, and `TotalCharges` (`0` outliers).
2. **Encoding, Splitting & Selection:** Encoded `Churn` with `LabelEncoder` (`No=0`, `Yes=1`), performed an 80/20 stratified split (`4,000` Train / `1,000` Test), one-hot encoded categoricals into `45` features, selected the optimal **Top 10 features** (`tenure`, `MonthlyCharges`, `TotalCharges`, `InternetService_Fiber optic`, `OnlineSecurity_No`, `OnlineBackup_No`, `TechSupport_No`, `Contract_Month-to-month`, `Contract_Two year`, `PaymentMethod_Electronic check`) via 5-fold CV, scaled via train-only `StandardScaler`, and balanced **only the training split** via `resample`.
3. **Models:** Trained **K-Nearest Neighbors (`n_neighbors=31`)** and **Gaussian Naive Bayes** with probability calibration.

### Evaluation Metrics (`outputs/classification/classification_metrics.csv`)

| Model | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC | 5-Fold CV F1 (Train) |
|---|---:|---:|---:|---:|---:|---:|
| **KNN (`k=31`)** | **0.7410** | **0.5037** | 0.7710 | **0.6094** | 0.8206 | 0.5964 ± 0.0164 |
| **GaussianNB** | 0.7220 | 0.4817 | **0.8053** | 0.6029 | **0.8227** | **0.5973 ± 0.0119** |

### New Customer Predictions (`outputs/classification/new_customer_predictions.csv`)

| Customer Profile | KNN Predicted | KNN $P(\text{Churn})$ | GaussianNB Predicted | GaussianNB $P(\text{Churn})$ |
|---|---|---:|---|---:|
| High-risk profile | **Yes** | 0.867 | **Yes** | 0.746 |
| Medium-risk profile | No | 0.307 | No | 0.301 |
| Low-risk profile | No | 0.087 | No | 0.176 |

### Classification Visualizations (13 Diagrams)

| Diagram | Description |
|---|---|
| ![Cleaning Summary](outputs/classification/cleaning_summary.png) | **3.1 Cleaning Summary:** All 5,000 records preserved cleanly after deduplication, 6 `TotalCharges` imputations, and IQR audit. |
| ![Outlier Boxplots](outputs/classification/outlier_boxplots.png) | **3.2 Outlier Boxplots:** `tenure`, `MonthlyCharges`, and `TotalCharges` show zero statistical outliers beyond `1.5×IQR`. |
| ![Numeric Distributions](outputs/classification/numeric_distributions.png) | **3.3 Numeric Distributions by Churn:** Churners cluster heavily at short tenures (`0–12` months) and high monthly bills. |
| ![Churn Rate by Category](outputs/classification/churn_rate_by_category.png) | **3.4 Churn Rate by Category:** Month-to-month contracts, Fiber Optic, and Electronic Check show the highest churn rates. |
| ![Correlation Heatmap](outputs/classification/correlation_heatmap.png) | **3.5 Correlation Heatmap:** Maps inter-feature correlations and associations with `Churn`. |
| ![Class Balance](outputs/classification/class_balance_before_after.png) | **3.6 Class Balance Before vs. After:** Training set balanced `73.8/26.2 → 50/50`; test set kept unmodified. |
| ![Feature Selection](outputs/classification/feature_selection_k.png) | **3.7 Feature Selection (`k`-curve):** `k = 10` maximizes average 5-fold CV F1 (`0.5718`) across KNN and GaussianNB. |
| ![KNN Neighbors CV](outputs/classification/knn_n_neighbors_cv.png) | **3.8 KNN `n_neighbors` CV Curve:** `k = 31` maximizes CV F1 (`0.5964`) and ROC-AUC (`0.8198`). |
| ![Confusion Matrix KNN](outputs/classification/confusion_matrix_knn.png) | **3.9 Confusion Matrix (KNN):** `539` TN, `202` TP (`77.1%` recall), `199` FP, `60` FN. |
| ![Confusion Matrix NB](outputs/classification/confusion_matrix_nb.png) | **3.10 Confusion Matrix (GaussianNB):** `511` TN, `211` TP (`80.5%` recall), `227` FP, `51` FN. |
| ![ROC Curves](outputs/classification/roc_curves.png) | **3.11 ROC Curves:** Strong separation with `AUC = 0.8227` (GaussianNB) and `0.8206` (KNN). |
| ![Predicted vs Actual](outputs/classification/predicted_vs_actual.png) | **3.12 Predicted vs. Actual:** Compares calibrated churn probabilities against ground-truth labels on the 1,000 test rows. |
| ![Decision Boundaries](outputs/classification/decision_boundaries.png) | **3.13 Decision Boundaries:** Contrasts KNN's local neighborhood boundaries with GaussianNB's smooth probabilistic contours. |

---

## 4. Task 2 — Regression #4: Energy Consumption Prediction

* **Notebook:** [`notebooks/02_regression_energy.ipynb`](notebooks/02_regression_energy.ipynb)
* **Dataset:** `datasets/energydata_complete_dirty.csv` (`20,135` raw rows → `19,735` unique 10-minute intervals × `29` columns; target `Appliances` in `[10, 1,080]` Wh)

### Preprocessing & Modeling Summary
1. **Cleaning:** Removed `400` exact duplicate rows (`20,135 → 19,735`); audited `1,045` missing sensor values (`0.22%–0.96%` across 10 sensors); parsed `date` into `hour`, `day_of_week`, `is_weekend`; verified & dropped identical synthetic random control columns `rv1` and `rv2`.
2. **Outliers' Detection (Physical Peak Justification):** `1.5×IQR` flagged `2,138` intervals (`10.83%`) above `175 Wh` (`1.05 kW` average power). Domain verification proved these `10.83%` intervals consume **`38.66%` of total household electricity**, peak during dinner (`17:00–18:00`) and midday laundry (`11:00–13:00`), and have `2×` higher lighting usage — confirming genuine appliance bursts rather than sensor faults, so `Appliances` was preserved **uncapped (`10–1,080 Wh`)**.
3. **Leakage-Free Split, Imputation, Selection & Scaling:** Split **80/20** (`15,788` Train / `3,947` Test) first, then fitted `SimpleImputer(strategy='mean')`, Top-20 Pearson correlation selection (`hour`, `lights`, `RH_out`, `T2`, `T6`, `T_out`, `RH_8`, `RH_1`, `Windspeed`, `T3`, ...), and `StandardScaler` exclusively on the training partition.
4. **4 Clean Depth-Limited Models:** Simple LR (`hour`), Multiple LR (Top 20), Decision Tree (`max_depth=8, min_samples_leaf=30`), and Random Forest (`200` trees, `max_depth=14, min_samples_leaf=4, max_features='sqrt'`).

### Evaluation Metrics (`outputs/regression/regression_metrics_table.csv`)

| Model | Features | Train $R^2$ | Test $R^2$ | Train–Test Gap | Test MSE ($\text{Wh}^2$) | Test RMSE (Wh) | Test MAE (Wh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simple Linear Regression (`hour`) | 1 | 0.0474 | 0.0453 | 0.0022 | 10,205.11 | 101.02 | 56.20 |
| Multiple Linear Regression (Top 20) | 20 | 0.1642 | 0.1434 | 0.0208 | 9,156.36 | 95.69 | 53.82 |
| Decision Tree (`max_depth=8, leaf=30`) | 20 | 0.3175 | 0.2223 | 0.0952 | 8,312.45 | 91.17 | 47.25 |
| **Random Forest (`200` trees, `max_depth=14`)** | 20 | **0.6618** | **0.4406** | 0.2212 | **5,979.86** | **77.33** | **37.60** |

### New Unseen Environmental Scenarios (`outputs/regression/new_readings_predictions.csv`)

| Scenario | Hour | Lights (Wh) | Simple LR | Multiple LR | Decision Tree | **Random Forest** |
|---|---:|---:|---:|---:|---:|---:|
| 1. Overnight Idle (03:00) | 3 | 0 | 70.36 | 39.45 | 49.02 | **50.65 Wh** |
| 2. Morning Routine (08:00) | 8 | 10 | 86.47 | 122.24 | 145.82 | **116.46 Wh** |
| 3. Midday Laundry (12:00) | 12 | 0 | 99.36 | 166.04 | 176.04 | **174.09 Wh** |
| 4. Warm Sunny Afternoon (15:00) | 15 | 0 | 109.02 | 76.83 | 92.64 | **129.79 Wh** |
| 5. Peak Evening Cooking (19:00) | 19 | 30 | 121.91 | 246.07 | 128.04 | **186.46 Wh** |

### Regression Visualizations (10 Diagrams)

| Diagram | Description |
|---|---|
| ![Cleaning Audit](outputs/regression/01_cleaning_duplicates_missing.png) | **4.1 Cleaning Audit:** `400` exact duplicates removed (`20,135 → 19,735`) + `1,045` missing sensor readings across 10 columns. |
| ![Outlier Detection](outputs/regression/02_outlier_detection_and_peaks.png) | **4.2 Outliers' Detection & Peaks:** `>175 Wh` spikes represent `38.66%` of total energy and concentrate during cooking/laundry hours. |
| ![Temporal EDA](outputs/regression/03_eda_temporal_behavioral.png) | **4.3 Behavioral EDA:** Non-linear diurnal curve (peak `~190 Wh` at 18:00), day-of-week profile, and strong lighting-load link. |
| ![Feature Correlations](outputs/regression/04_feature_correlations_and_heatmap.png) | **4.4 Top-20 Features & Heatmap:** Top predictors led by `hour` (`+0.22`) & `lights` (`+0.20`), plus thermal sensor multicollinearity. |
| ![Simple LR](outputs/regression/05_simple_linear_regression_train_test.png) | **4.5 Simple LR (Train vs. Test):** Shows OLS line (`60.7 + 3.22·hour`) underfitting the curved hourly actual mean. |
| ![Coefficients & Importance](outputs/regression/06_mlr_coefficients_and_rf_importance.png) | **4.6 MLR Coefficients vs. RF Importance:** `hour` carries `13.9%` of Random Forest importance, far ahead of linear weighting. |
| ![Model Metrics](outputs/regression/07_model_metrics_comparison.png) | **4.7 4-Model Performance & Overfitting Check:** Monotonic RMSE drop (`101.02 → 77.33 Wh`), $R^2$ gain (`0.045 → 0.441`), controlled gap. |
| ![Predicted vs Actual](outputs/regression/08_predicted_vs_actual_scatter.png) | **4.8 Predicted vs. Actual Scatter:** Random Forest aligns closest to `y = x` (`slope = 0.36`) and captures real peaks up to `~500 Wh`. |
| ![Residual Diagnostics](outputs/regression/09_residual_analysis_plots.png) | **4.9 Residual Analysis:** Zero-centered residuals across all models; Random Forest yields the tightest error bell (`MAE = 37.60 Wh`). |
| ![New Readings](outputs/regression/10_new_readings_predictions.png) | **4.10 New Unseen Scenarios:** Smooth physical progression from `51 Wh` overnight idle to `186 Wh` peak evening cooking. |

---

## 5. Task 3 — Association Rules #2: Product Recommendation System

* **Notebook:** [`notebooks/03_association_retail.ipynb`](notebooks/03_association_retail.ipynb)
* **Dataset:** `datasets/Online_Retail_5k.csv` (`5,014` line items × `8` columns across `264` non-cancelled invoices and `1,589` unique products)

### Preprocessing, Apriori Mining & Evaluation Summary
1. **Cleaning:** Removed `79` duplicate line items (`5,014 → 4,935`), filtered `10` non-product administrative codes (`→ 4,925`), removed `320` extreme wholesale outliers beyond `3×IQR` on `Quantity`/`UnitPrice` (`→ 4,605`), preserved `1,193` rows with missing `CustomerID` because baskets group by `InvoiceNo`.
2. **Basket Construction & Split:** Capped extreme wholesale baskets at `≤100` items (`237` baskets), split multi-item baskets into **`154` Train** and **`32` Held-Out Test** baskets, and retained `135` frequent items (`≥5` train baskets).
3. **Apriori Mining (`apyori`):** Mined on Train baskets with `min_support=0.03`, `min_confidence=0.40`, `min_lift=3.0`, `min_length=2`, `max_length=3` → **`3,852` association rules** (`outputs/association/association_rules.csv`).

### Top Association Rules (`outputs/association/association_rules.csv`)

| Antecedent | Consequent | Support | Confidence | Lift |
|---|---|---:|---:|---:|
| `PINK DRAWER KNOB ACRYLIC EDWARDIAN` | `CLEAR DRAWER KNOB ACRYLIC EDWARDIAN` | 0.0325 | 1.0000 | **22.00** |
| `FELTCRAFT CUSHION RABBIT` | `FELTCRAFT CUSHION OWL` | 0.0325 | 0.8333 | **16.04** |
| `EDWARDIAN PARASOL BLACK` | `EDWARDIAN PARASOL RED` | 0.0325 | 0.8333 | **14.26** |
| `JUMBO SHOPPER VINTAGE RED PAISLEY, RETRO COFFEE MUGS` | `SAVE THE PLANET MUG` | 0.0390 | 1.0000 | **14.00** |
| `WHITE HANGING HEART T-LIGHT HOLDER, WOODEN FRAME ANTIQUE WHITE` | `WOODEN PICTURE FRAME WHITE FINISH` | 0.0779 | 1.0000 | **12.83** |

### Offline Recommendation Evaluation (`202` Hidden-Item Trials on Held-Out Test Baskets)

| Metric | Apriori Rules Recommender | Popularity Baseline | Lift over Popularity |
|---|---:|---:|---:|
| **Hit Rate @ 3** | **39.1%** | 7.9% | **4.95×** |
| **Hit Rate @ 5** | **42.6%** | 15.8% | **2.70×** |
| **Hit Rate @ 10** | **43.1%** | 34.7% | **1.24×** |
| **Test Confidence Calibration MAE** (`693` rules) | **0.182** | — | Strong test consistency |

### Association Rules Visualizations (7 Diagrams)

| Diagram | Description |
|---|---|
| ![Cleaning Funnel](outputs/association/cleaning_summary.png) | **5.1 Cleaning Summary:** Tracks `5,014 → 4,935` (dedup) `→ 4,925` (non-product filter) `→ 4,605` (`3×IQR` wholesale filter). |
| ![Top Products](outputs/association/top_products.png) | **5.2 Top Purchased Products:** Identifies top-selling store items used for EDA and cold-start recommendation fallback. |
| ![Basket Sizes](outputs/association/basket_sizes.png) | **5.3 Basket Size Distribution:** Distribution of unique items per invoice across the 237 capped transactions (`≤100` items). |
| ![Support vs Confidence](outputs/association/support_confidence.png) | **5.4 Support vs. Confidence (Lift-Colored):** Maps all `3,852` mined rules; highest-lift bundles cluster at `Confidence ≥ 0.70`. |
| ![Top Rules](outputs/association/top_rules.png) | **5.5 Top Association Rules by Lift:** Highlights complementary sets up to `Lift = 22.0×`. |
| ![Hit Rate](outputs/association/hit_rate.png) | **5.6 Hit Rate@K Comparison:** Apriori outperforms popularity by nearly `5×` at Hit Rate@3 (`39.1%` vs. `7.9%`). |
| ![Predicted vs Actual](outputs/association/predicted_vs_actual.png) | **5.7 Predicted vs. Actual Rule Confidence:** Validates rule confidence on held-out test baskets (`693` rules, `MAE = 0.182`). |

---

## 6. Dataset References & Academic Citations

1. **Classification #4 — IBM Telco Customer Churn:**  
   IBM Sample Data Sets. *Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)*. Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. **Regression #4 — UCI Appliances Energy Prediction (ID 374):**  
   Candanedo, L. (2017). *Appliances Energy Prediction [Dataset]*. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
3. **Association Rules #2 — UCI Online Retail (ID 352):**  
   Chen, D. (2015). *Online Retail [Dataset]*. UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/352/online+retail
