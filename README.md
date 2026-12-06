# 💤 Next-Night Sleep Duration Prediction

A Machine Learning project aimed at predicting a user's next-night sleep duration (`sleep_hours_next`) using daily physical activity metrics and historical sleep patterns. The models are evaluated on both continuous regression accuracy and sleep duration classification (`Short`, `Normal`, `Long`).

---

## 📊 Dataset & Preprocessing

The dataset (`mixed_sleep_tasks.csv`) combines wearable and behavioral data from the **LifeSnaps** and **GLOBEM** datasets, totaling **41,733 records** before cleaning.

### Data Cleaning & Feature Engineering Pipeline
* **Target & History Filtering:** Removed records with missing target values (`sleep_hours_next`) or missing historical sleep records.
* **Non-Wear Filtering:** Excluded rows where daily `steps` were `0` or missing, as these indicate days when the wearable device was not worn.
* **Feature Selection & Leakage Prevention:** 
  * Dropped `lastnight_minutesToFallAsleep` due to near-zero variance in Fitbit sensor logs.
  * Applied One-Hot Encoding to `day_of_week` (Monday–Sunday) and removed the redundant `is_weekend` flag to prevent multicollinearity.
  * Dropped remaining rows with missing values post-split, resulting in **27,416 training samples** and **6,908 testing samples** (17 features total).
* **Classification Binning:** Categorized predicted and actual sleep hours into three clinical/behavioral classes for secondary evaluation:
  * **Short:** $< 6\text{ hours}$
  * **Normal:** $6\text{ – }9\text{ hours}$
  * **Long:** $> 9\text{ hours}$

---

## 🔍 Key Exploratory Findings

Correlation analysis revealed that historical sleep consistency is the strongest predictor of next-night sleep duration:
* **Top Positive Correlations:** 7-day rolling mean sleep (`mean7d_minutesAsleep`, $r = 0.37$) and previous night's sleep (`lastnight_minutesAsleep`, $r = 0.21$).
* **Top Negative Correlation:** Minutes awake during the previous night (`lastnight_minutesAwake`, $r = -0.13$).

---

## 🤖 Modeling & Evaluation Results

Three approaches were benchmarked using **5-Fold Cross-Validation** on the training set and evaluated on the held-out test set:

1. **M0 (Baseline):** Predicts next-night sleep directly using the user's 7-day rolling average (`mean7d_minutesAsleep / 60`).
2. **M1 (Linear Regression):** Standard-scaled linear regression pipeline.
3. **M2 (XGBoost Regressor):** Hyperparameter-tuned gradient boosted trees (`n_estimators=200`, `max_depth=5`, `learning_rate=0.03`).

### Performance Comparison (Test Set)

| Model | MAE (Hours) ↓ | RMSE (Hours) ↓ | $R^2$ Score ↑ | Macro F1 (Class) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **M0: Baseline (7d Mean)** | 1.1413 | 1.5142 | 0.1010 | **0.4307** |
| **M1: Linear Regression** | 1.1024 | 1.4549 | 0.1721 | 0.3554 |
| **M2: XGBoost (Tuned)** | **1.1001** | **1.4508** | **0.1769** | 0.3596 |

### Key Takeaways
* **Regression Improvement:** **XGBoost (M2)** achieved the lowest prediction error, reducing MAE by **~3.6%** compared to the 7-day average baseline.
* **The Regression-to-the-Mean Trade-off:** While M1 and M2 improved overall continuous accuracy ($R^2$), their predictions clustered closely around the population mean. Consequently, they achieved ~98% recall on the `Normal` sleep class but struggled to capture extreme `Short` or `Long` sleep nights compared to the raw historical baseline (`Macro F1`).

---

## 🛠️ Tech Stack & Usage

* **Language:** Python 3
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`

### How to Run
1. Clone the repository and ensure `mixed_sleep_tasks.csv` is placed in the root directory.
2. Install required dependencies:
   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn
