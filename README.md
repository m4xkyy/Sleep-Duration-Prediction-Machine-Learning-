# 💤 Next-Night Sleep Duration Prediction

## 🎯 Project Goal & Impact
Irregular sleep impacts daily productivity and long-term health. This project predicts a user's next-night sleep duration (`sleep_hours_next`) using daily physical activity and historical sleep metrics—demonstrating how wearable data can power proactive wellness alerts.

## 🛠️ Key Technical Highlights
- **Data Cleaning at Scale:** Processed 41,733 records from the LifeSnaps and GLOBEM datasets. Filtered out zero-step non-wear days and zero-variance sensor logs to ensure data integrity (final dataset: 34,324 clean records).
- **Feature Engineering:** Extracted 17 predictive features across historical sleep patterns (7-day rolling mean, previous night's sleep/awake minutes), physical activity (`steps`), and cyclical calendar indicators (One-Hot Encoded days of the week).
- **Rigorous Validation:** Evaluated models using 5-Fold Cross-Validation across both continuous metrics (**MAE, RMSE, $R^2$**) and clinical sleep categories (**Short <6h, Normal 6–9h, Long >9h**).

## 📈 Results & Key Takeaways

| Model | MAE (Hours) ↓ | RMSE (Hours) ↓ | $R^2$ Score ↑ | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline (7-Day Mean)** | 1.1413 | 1.5142 | 0.1010 | Captures individual habits but misses daily fluctuations |
| **Linear Regression** | 1.1024 | 1.4549 | 0.1721 | Significant error reduction; tends to predict near population mean |
| **XGBoost (Tuned)** | **1.1001** | **1.4508** | **0.1769** | **Best overall accuracy (~3.6% MAE reduction over baseline)** |

- **Analytical Insight:** While XGBoost achieved the lowest continuous error, evaluating it on sleep categories revealed a "regression-to-the-mean" effect—high recall (98%) for normal sleep, but lower sensitivity to extreme short/long sleep nights due to natural class imbalance in human sleep data.

## 💻 Tech Stack & Usage
* **Language & Libraries:** Python 3, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`
* **Setup & Execution:**
  ```bash
  pip install pandas numpy scikit-learn xgboost matplotlib seaborn
<img width="2780" height="1178" alt="sleep_graph" src="https://github.com/user-attachments/assets/c5108e28-73d7-4163-b1eb-af76ca554ffc" />
