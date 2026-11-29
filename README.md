# InsureWise: Medical Insurance Cost Prediction Platform

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/Status-Production%20Ready-059669?style=for-the-badge)

**An End-to-End Actuarial Machine Learning & Interactive Healthcare Analytics System**

[Academic Report (DOCX)](./InsureWise_Project_Report.docx) • [Presentation Slides (PPTX)](./InsureWise_Presentation.pptx) • [Online Technical Report (MD)](./PROJECT_REPORT.md) • [Slide Deck (MD)](./PRESENTATION.md)

</div>

---

## 🏛️ Academic & Project Metadata

| Field | Details |
| :--- | :--- |
| **Institution** | **ITM Skill University** |
| **Department / Degree** | Department of Computer Science & Engineering • B.Tech CSE |
| **Batch / Cohort** | 2025 – 2029 • Jeff Bezos Cohort |
| **Course Subject** | Machine Learning Fundamentals |
| **Project Title** | InsureWise: Medical Insurance Cost Prediction |
| **Core Domain** | Healthcare Economics, Risk Stratification & Predictive Regression Modeling |

---

## 👥 Team Members & Contributors

| Sr. No. | Name | Roll No. | GitHub / Email | Role / Contribution |
| :---: | :--- | :---: | :--- | :--- |
| 1 | **Prince Singh** | 150096725168 | [@PRINCE7021](https://github.com/PRINCE7021) | ML Architecture, Benchmarking & Documentation |
| 2 | **Om Sawant** | 150096725194 | [@sawantom304-web](https://github.com/sawantom304-web) | Repository Owner, Model Prototyping & Streamlit App |
| 3 | **Om Maurya** | 150096725208 | [@Omkumarmaurya99](https://github.com/Omkumarmaurya99) | Data Analysis & Statistical Preprocessing |
| 4 | **Kushal Nakrani** | 150096725176 | [kushalnakrani67@gmail.com](mailto:kushalnakrani67@gmail.com) | EDA Visualizations & Feature Correlation |
| 5 | **Vyom Shah** | 150096725053 | [@VYOMSHAH14](https://github.com/VYOMSHAH14) | Model Testing, Validation & Batch Inference |

---

## 📖 Executive Summary & Problem Context

Accurate forecasting of annual medical insurance costs is critical for both insurance underwriters and policyholders. Traditional underwriting models frequently rely on rigid, static actuarial rating tables that fail to capture **complex, compounding non-linear relationships**—such as the dramatic exponential surge in healthcare expenditure when elevated Body Mass Index (BMI) intersects with tobacco smoking.

**InsureWise** solves this challenge by developing a modular, production-ready machine learning framework that:
1. Cleans, preprocesses, and standardizes demographic and clinical risk features without data leakage.
2. Formulates, trains, and empirically benchmarks baseline Ordinary Least Squares (OLS) Linear Regression against non-linear Polynomial Regression (Degrees 2 and 3).
3. Delivers a feature-rich, full-width **Streamlit web application** supporting instant policyholder simulation, age-wise actuarial trajectory curves, batch customer CSV scoring, and real-time USD ($) to Indian Rupee (₹) conversion.

---

## 🚀 Key Highlights & Architectural Features

- **High Predictive Accuracy ($R^2 = 0.883$):** Polynomial Degree 2 captures 88.3% of the total variance in medical charges, reducing Root Mean Squared Error (RMSE) by **22% ($1,310.28 drop)** over standard linear regression.
- **Data Leakage-Proof Scikit-Learn Pipeline:** Uses `ColumnTransformer` with isolated imputation and scaling for numerical variables (`age`, `bmi`, `children`) and frequency imputation with dummy encoding for categorical features (`sex`, `smoker`, `region`).
- **Interactive Underwriting Dashboard:** A customized full-width Streamlit application with zero dark-mode rendering defects, custom CSS cards, and real-time interactive parameter adjustments.
- **Actuarial Risk Trajectory Curves:** Matplotlib projections detailing the widening cost divergence between smokers and non-smokers across the working lifespan (ages 18–64).
- **Dual Currency Architecture:** Dynamic conversion between USD ($) and Indian Rupees (₹) with live configurable foreign exchange rates.
- **Vectorized Batch Scoring Engine:** Process and evaluate hundreds of customer profiles simultaneously via CSV upload with instant downloadable reports.

---

## 📊 Dataset Profile & Feature Engineering

The project is trained on the verified US Medical Insurance dataset containing **1,338 records** (1 duplicate removed during data cleaning $\rightarrow$ **1,337 unique observations**).

### Features Schema

| Feature Name | Data Type | Description | Observed Domain / Values | Transformation Applied |
| :--- | :--- | :--- | :--- | :--- |
| **`age`** | Integer | Chronological age of the insured | 18 – 64 years | Median Imputer + `StandardScaler` |
| **`sex`** | String / Object | Biological sex of beneficiary | `female`, `male` | Most Frequent Imputer + `OneHotEncoder(drop='first')` |
| **`bmi`** | Float | Body mass index ($kg/m^2$) | 15.96 – 53.13 $kg/m^2$ | Median Imputer + `StandardScaler` |
| **`children`**| Integer | Number of dependent children | 0 – 5 dependents | Median Imputer + `StandardScaler` |
| **`smoker`** | String / Object | Tobacco usage habit | `yes`, `no` | Most Frequent Imputer + `OneHotEncoder(drop='first')` |
| **`region`** | String / Object | US residential quadrant | `northeast`, `northwest`, `southeast`, `southwest` | Most Frequent Imputer + `OneHotEncoder(drop='first')` |
| **`charges`** | Float | Yearly medical insurance cost (**Target**) | $1,121.87 – $63,770.43 | Continuous ground truth |

---

## 🔬 Empirical Data Insights (EDA)

Exploratory Data Analysis revealed critical actuarial drivers:
1. **Smoking is the Predominant Cost Driver:** Smokers incur a median annual cost exceeding **$34,000**, compared to approximately **$7,300** for non-smokers (over a 4.5× difference).
2. **BMI × Smoking Compounding Interaction:** For non-smokers, insurance costs increase slowly as BMI rises. However, for smokers with $\text{BMI} \ge 30$ (clinically obese), costs surge exponentially past **$40,000/year**.
3. **Linear Age Drift:** Costs exhibit a consistent upward slope as age advances from 18 to 64, driven by cumulative natural healthcare consumption.

All exploratory visualizations are preserved in the [`graphs/`](./graphs/) directory.

---

## ⚙️ Model Evaluation & Comparative Benchmark

Models were trained and validated using an 80/20 train-test partition (1,069 training records, 268 holdout testing records):

```
+---------------------------------------------------------------------------------------------------------+
|                                    MODEL PERFORMANCE BENCHMARK MATRIX                                   |
+---------------------------------+---------------+---------------+----------------+----------------------+
| Algorithm                       | Test MAE ($)  | Test RMSE ($) | Test R² Score  | Actuarial Decision   |
+---------------------------------+---------------+---------------+----------------+----------------------+
| Linear Regression (OLS)         | $4,177.05     | $5,956.34     | 0.807          | Baseline             |
| Polynomial Regression (Deg 2)   | $2,867.32     | $4,646.06     | 0.883          | ★ SELECTED BEST MODEL |
| Polynomial Regression (Deg 3)   | $3,048.86     | $4,870.27     | 0.871          | Overfitted Holdout   |
+---------------------------------+---------------+---------------+----------------+----------------------+
```

### Why Polynomial Degree 2 Was Selected as the Production Engine:
- **Optimal Bias-Variance Tradeoff:** Degree 2 generates pairwise polynomial interaction terms (such as $\text{age} \times \text{smoker}$ and $\text{bmi} \times \text{smoker}$), capturing the non-linear inflection points without introducing excess parameter instability.
- **Superior Generalization:** Degree 3 introduced 84 synthetic polynomial interaction dimensions, resulting in validation variance degradation ($RMSE = \$4,870.27$ vs. $\$4,646.06$).
- **Model Serialization:** The best-performing Degree 2 pipeline is serialized and loaded in real time via `models/best_model.pkl`.

---

## 📁 Repository Directory Structure

```text
ML-miniproject/
│
├── app.py                         # Production Streamlit interactive web application
├── train_model.py                 # End-to-end training, cross-validation & artifact exporter
├── insurance.csv                  # Verified medical insurance dataset (1,338 records)
├── insurance.ipynb                # Comprehensive Jupyter exploration and experimentation notebook
├── requirements.txt               # Pinned, validated runtime dependencies
├── .gitignore                     # Git tracking exclusions (bytecode, virtualenvs, cache)
│
├── InsureWise_Project_Report.docx # Formatted academic project documentation report (.docx)
├── InsureWise_Presentation.pptx   # 6-slide widescreen presentation deck (.pptx)
├── PROJECT_REPORT.md              # In-browser full technical report (Markdown)
├── PRESENTATION.md                # In-browser presentation slides (Markdown)
│
├── models/                        # Serialized models and performance metrics
│   ├── best_model.pkl             # Persisted Scikit-Learn Polynomial Degree 2 pipeline
│   ├── best_model_name.txt        # Active engine identifier ("Polynomial Degree 2")
│   └── model_comparison.csv       # Comparative performance audit table
│
└── graphs/                        # High-resolution generated analytical plots
    ├── actual_vs_predicted.png    # Residual parity plot
    ├── age_vs_charges.png         # Chronological age distribution
    ├── bmi_regression.png         # BMI trend line
    ├── bmi_vs_charges.png         # BMI stratified by smoking status
    ├── charges_outliers.png       # Boxplot outlier detection
    ├── correlation_heatmap.png    # Pearson correlation matrix
    ├── overfitting_analysis.png   # Train vs. test RMSE error bar comparison
    ├── region_vs_charges.png      # Geographical breakdown
    ├── residual_analysis.png      # Homoscedasticity residual evaluation
    └── smoking_vs_charges.png     # Tobacco impact boxplot
```

---

## 🛠️ Installation & Setup Guide

### 1. Prerequisites
- **Python 3.9, 3.10, or 3.11** installed on your system.
- Git CLI.

### 2. Clone the Repository
```bash
git clone https://github.com/sawantom304-web/ML-miniproject.git
cd ML-miniproject
```

### 3. Create & Activate Virtual Environment (Recommended)
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🖥️ Running the Application & Pipelines

### Launch the Streamlit Interactive Dashboard
```bash
streamlit run app.py
```
*The web dashboard will automatically open in your default browser at `http://localhost:8501`.*

### Retrain Models & Regenerate Visualizations
```bash
python train_model.py
```
*Executes the complete machine learning workflow, generates all plots in `graphs/`, updates `models/model_comparison.csv`, and serializes the best model into `models/best_model.pkl`.*

### Run the Jupyter Research Notebook
```bash
jupyter notebook insurance.ipynb
```

---

## 📑 Academic Documentation & Submission Materials

This repository contains ready-to-submit documentation for university examinations and technical portfolio reviews:

1. **[InsureWise_Project_Report.docx](./InsureWise_Project_Report.docx):** Complete academic report containing cover page, problem definition, mathematical formulations, tabular benchmarks, and deployment architecture.
2. **[InsureWise_Presentation.pptx](./InsureWise_Presentation.pptx):** Professional 6-slide widescreen presentation deck formatted with corporate color palettes and structured key takeaways.
3. **[PROJECT_REPORT.md](./PROJECT_REPORT.md):** In-browser markdown mirror for direct viewing on GitHub.
4. **[PRESENTATION.md](./PRESENTATION.md):** In-browser slide-by-slide markdown transcript.

---

## 👥 Contributors & Acknowledgements

| Member | Details |
| :--- | :--- |
| **Prince Singh** | ML Pipeline Architecture, Evaluation Benchmarks & Documentation ([@PRINCE7021](https://github.com/PRINCE7021)) |
| **Om Sawant** | Repository Owner, Prototyping & Streamlit App ([@sawantom304-web](https://github.com/sawantom304-web)) |
| **Om Maurya** | Data Exploration & Preprocessing ([@Omkumarmaurya99](https://github.com/Omkumarmaurya99)) |
| **Kushal Nakrani** | Feature Engineering & Analytics ([kushalnakrani67@gmail.com](mailto:kushalnakrani67@gmail.com)) |
| **Vyom Shah** | Model Validation & Testing ([@VYOMSHAH14](https://github.com/VYOMSHAH14)) |

- **Academic Institution:** **ITM Skill University** — Department of Computer Science & Engineering (Cohort: Jeff Bezos, 2025–2029)
