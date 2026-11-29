# InsureWise: Medical Insurance Cost Prediction
## Presentation Slide Deck

---

### Slide 1: Title Slide
- **Project Title:** InsureWise: Medical Insurance Cost Prediction
- **Subtitle:** Regression Modeling, Actuarial Risk Analysis & Interactive Streamlit Dashboard
- **Category:** Machine Learning Fundamentals Mini Project
- **Academic Program:** ITM Skill University • B.Tech CSE (2025–2029) • Cohort: Jeff Bezos
- **Team Members:**
  1. Prince Singh (Roll No. 150096725168 / @PRINCE7021)
  2. Om Sawant (Roll No. 150096725194 / @sawantom304-web)
  3. Om Maurya (Roll No. 150096725208 / @Omkumarmaurya99)
  4. Kushal Nakrani (Roll No. 150096725176 / kushalnakrani67@gmail.com)
  5. Vyom Shah (Roll No. 150096725053 / @VYOMSHAH14)

---

### Slide 2: Problem Statement & Objectives
- **The Challenge:** Traditional healthcare underwriting relies on static lookup matrices that fail to account for non-linear risk compounding (e.g. tobacco smoking intersecting with obesity).
- **The Solution:** End-to-end Machine Learning pipeline predicting annual medical expenditure with statistical rigor.
- **Key Objectives:**
  - Ingest and clean medical demographic data (1,337 unique records).
  - Benchmark Ordinary Least Squares Linear Regression against Polynomial Regression (Degrees 2 and 3).
  - Deploy a full-featured Streamlit web application with real-time currency conversion (USD/INR) and batch CSV scoring.

---

### Slide 3: Dataset Profile & Feature Preprocessing
- **Dataset Size:** 1,337 unique observations, 0 missing values.
- **Attributes:**
  - `age` (18–64 years)
  - `sex` (female, male)
  - `bmi` (15.96 – 53.13 $kg/m^2$)
  - `children` (0–5 dependents)
  - `smoker` (yes, no)
  - `region` (northeast, northwest, southeast, southwest)
- **Target Variable:** `charges` (continuous annual medical cost in USD).
- **Preprocessing Pipeline:**
  - Numerical Pipeline: Median Imputation + StandardScaler
  - Categorical Pipeline: Mode Imputation + OneHotEncoder(drop='first')
  - Train/Test Split: 80% Training / 20% Testing

---

### Slide 4: Model Evaluation & Benchmarking
| Model | Test MAE | Test RMSE | Test $R^2$ | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Linear Regression** | $4,177.05 | $5,956.34 | 0.807 | Baseline |
| **Polynomial Degree 2** | **$2,867.32** | **$4,646.06** | **0.883** | **★ Selected Best Model** |
| **Polynomial Degree 3** | $3,048.86 | $4,870.27 | 0.871 | Overfitting |

- **Key Finding:** Polynomial Degree 2 reduced test RMSE by **$1,310 (22%)** and explains **88.3%** of cost variation.
- Persisted to `models/best_model.pkl`.

---

### Slide 5: Interactive Web Dashboard Features
- **Single Customer Predictor:** Instant simulation of policyholder charges, monthly breakdown, and percentile ranking.
- **Smoker vs. Non-Smoker Trajectory:** Visualizes cost curves across ages 18–64 holding BMI and dependents constant.
- **Batch CSV Inference:** Upload cohort CSV files and download predictions instantly.
- **Currency Switcher:** Real-time conversion between USD ($) and INR (₹).

---

### Slide 6: Conclusion & Future Roadmap
- **Takeaways:** High statistical reliability ($R^2 = 0.883$), intuitive SaaS interface, clear demonstration of lifestyle risk impact on insurance costs.
- **Future Enhancements:**
  1. Gradient Boosting benchmarks (XGBoost, LightGBM, CatBoost).
  2. Integration of diagnostic biomarkers (blood pressure, cholesterol, medical history).
  3. REST API containerization with FastAPI & Docker.
