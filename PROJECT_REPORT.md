# InsureWise: Medical Insurance Cost Prediction
## Comprehensive Technical Project Report

**Academic Context:** ITM SKILL UNIVERSITY • B.Tech CSE (2025–2029)  
**Subject:** Machine Learning Fundamentals  
**Repository:** [ML-miniproject](https://github.com/sawantom304-web/ML-miniproject)

### Project Team Members
| Sr. No. | Name | Roll No. | Contact / GitHub |
| :---: | :--- | :---: | :--- |
| 1 | **Prince Singh** | 150096725168 | [@PRINCE7021](https://github.com/PRINCE7021) |
| 2 | **Om Sawant** | 150096725194 | [@sawantom304-web](https://github.com/sawantom304-web) |
| 3 | **Om Maurya** | 150096725208 | [@Omkumarmaurya99](https://github.com/Omkumarmaurya99) |
| 4 | **Kushal Nakrani** | 150096725176 | [kushalnakrani67@gmail.com](mailto:kushalnakrani67@gmail.com) |
| 5 | **Vyom Shah** | 150096725053 | [@VYOMSHAH14](https://github.com/VYOMSHAH14) |

---

## 1. Executive Summary & Abstract

Accurate forecasting of annual medical insurance expenditure is vital for both healthcare insurers and policyholders. Traditional static pricing matrices often fail to reflect non-linear interdependencies between lifestyle risk indicators (e.g., tobacco usage, body mass index) and chronological age.

**InsureWise** implements an end-to-end Machine Learning pipeline that ingests demographic and biophysical records, evaluates multiple regression paradigms, and provides instant actuarial predictions via a high-performance interactive web dashboard built with Streamlit.

The system evaluates baseline **Ordinary Least Squares (OLS) Linear Regression** against non-linear **Polynomial Regression (Degree 2 and Degree 3)**. Rigorous evaluation reveals that **Polynomial Regression (Degree 2)** delivers superior predictive accuracy, achieving a **Test $R^2$ of 0.883** and lowering Root Mean Squared Error (RMSE) from **$5,956.34 (baseline) to $4,646.06**.

---

## 2. Dataset Exploration & Statistical Profile

The project leverages a verified medical insurance dataset containing 1,338 records. During data cleaning and preprocessing:
- Missing target values check: zero missing records.
- Exact duplicates: 1 duplicate record dropped $\rightarrow$ **1,337 unique records**.
- Target variable: `charges` representing yearly medical insurance expenditure in USD ($).

### Feature Breakdown

| Feature | Data Type | Description | Observed Range / Values |
| :--- | :--- | :--- | :--- |
| **`age`** | Numeric (Integer) | Policyholder chronological age | 18 – 64 years |
| **`sex`** | Categorical | Biological gender | `female`, `male` |
| **`bmi`** | Numeric (Float) | Body Mass Index ($kg/m^2$) | 15.96 – 53.13 $kg/m^2$ |
| **`children`** | Numeric (Integer) | Number of dependent children | 0 – 5 dependents |
| **`smoker`** | Categorical | Tobacco smoking habit | `yes`, `no` |
| **`region`** | Categorical | US geographic quadrant | `northeast`, `northwest`, `southeast`, `southwest` |
| **`charges`** | Numeric (Float) | Yearly insurance cost (Target) | $1,121.87 – $63,770.43 |

---

## 3. Exploratory Data Analysis (EDA) Insights

1. **Smoking Impact (Primary Driver):**
   - Smoking status exhibits the strongest correlation with medical charges.
   - Smokers incur a median annual cost exceeding **$34,000**, compared to approximately **$7,300** for non-smokers.
2. **BMI Non-Linear Compounding:**
   - For non-smokers, insurance charges increase gradually with BMI.
   - For smokers with $\text{BMI} \ge 30$ (clinical obesity), a massive exponential surge occurs, propelling charges past **$40,000/year**.
3. **Age Trajectory:**
   - Healthcare utilization increases predictably with age, showing an upward linear trend across both smoker and non-smoker cohorts.

---

## 4. Machine Learning Pipeline Architecture

To prevent data leakage and guarantee modular production readiness, Scikit-Learn `Pipeline` and `ColumnTransformer` constructs are utilized:

```
[ Raw Customer Input ]
         │
         ├──► Numerical Features (age, bmi, children)
         │         ├── SimpleImputer(strategy='median')
         │         └── StandardScaler()
         │
         ├──► Categorical Features (sex, smoker, region)
         │         ├── SimpleImputer(strategy='most_frequent')
         │         └── OneHotEncoder(drop='first', handle_unknown='ignore')
         │
         ▼
[ Preprocessed Feature Matrix ]
         │
         ├──► PolynomialFeatures(degree=2, include_bias=False)
         │
         ▼
[ LinearRegression() Estimator ] ──► Predicted Charges ($ USD)
```

---

## 5. Comparative Model Evaluation

All models were evaluated on an 80/20 train-test split (1,069 train records, 268 test records) using standard evaluation metrics:

| Model | Train MAE | Test MAE | Train RMSE | Test RMSE | Train $R^2$ | Test $R^2$ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Linear Regression** | $4,209.99 | $4,177.05 | $6,047.88 | $5,956.34 | 0.742 | 0.807 | Baseline |
| **Polynomial Degree 2** | **$2,934.33** | **$2,867.32** | **$4,874.07** | **$4,646.06** | **0.832** | **0.883** | **★ Selected Best Model** |
| **Polynomial Degree 3** | $2,927.42 | $3,048.86 | $4,784.81 | $4,870.27 | 0.838 | 0.871 | Overfitting |

### Why Polynomial Degree 2 Was Selected:
- **Error Reduction:** Decreased test RMSE by **$1,310.28 (22% reduction)** compared to Linear Regression.
- **Interactions:** Captures crucial risk cross-terms like $\text{BMI} \times \text{Smoker}$ without requiring manual feature engineering.
- **Generalization:** Polynomial Degree 3 yielded higher test RMSE ($4,870.27 vs. $4,646.06), indicating mild overfitting due to excessive degree parameters.

The winning model is persisted at `models/best_model.pkl`.

---

## 6. Interactive Web Application (`app.py`)

The application features:
1. **Single Customer Simulator:** Live inputs for age, sex, BMI, children, smoker, and region with instant annual and monthly expense estimates.
2. **Age-Wise Risk Trajectory:** Visualizes smoker vs. non-smoker projections from age 18 to 64.
3. **Batch Scoring Engine:** Upload CSV cohorts, generate instant vectorized predictions, and download exportable results.
4. **Live Currency Switching:** Real-time conversion between USD ($) and Indian Rupees (₹) with custom FX exchange rate adjustment.
5. **Interactive Cohort Explorer:** Multi-select filtering across demographic segments.

---

## 7. Submission Deliverables Summary

- `InsureWise_Project_Report.docx` — Full academic Word report with formatted styling
- `InsureWise_Presentation.pptx` — 6 widescreen presentation slides
- `PROJECT_REPORT.md` — In-browser readable Markdown report
- `PRESENTATION.md` — In-browser readable slide deck
- `app.py` — Production Streamlit application
- `train_model.py` — Training and evaluation script
- `models/` — Serialized best model (`best_model.pkl`) and metrics
