# InsureWise: Medical Insurance Cost Prediction

InsureWise is a machine-learning mini project that predicts yearly medical
insurance charges from customer information. It includes a data analysis and
model-training notebook, a Python training script, saved regression models, and
an interactive Streamlit dashboard.

## Features

- Loads and cleans medical insurance data
- Performs exploratory data analysis and visualizes relationships
- Handles missing values, duplicate records, categorical encoding, and scaling
- Compares linear and polynomial regression models
- Evaluates models using MAE, MSE, RMSE, and R-squared
- Saves the best-performing model
- Provides an interactive insurance-charge prediction interface
- Supports display of charges in USD and INR

## Project Structure

| Path | Description |
| --- | --- |
| `app.py` | Streamlit web application |
| `train_model.py` | Complete data preparation, training, evaluation, and model-saving script |
| `insurance.ipynb` | Jupyter Notebook version of the project |
| `insurance.csv` | Medical insurance dataset |
| `models/best_model.pkl` | Saved best-performing trained model |
| `models/best_model_name.txt` | Name of the selected model |
| `models/model_comparison.csv` | Comparison of model performance |
| `graphs/` | Generated exploratory and model-analysis visualizations |
| `InsureWise_Project_Report.docx` | Comprehensive academic project documentation report (.docx) |
| `InsureWise_Presentation.pptx` | 6-slide presentation covering architecture, benchmarks and UI (.pptx) |
| `PROJECT_REPORT.md` | Full project documentation report readable directly in GitHub |
| `PRESENTATION.md` | Presentation slide deck readable directly in GitHub |
| `requirements.txt` | Python dependencies |

## Input Features

The models use the following customer attributes:

- Age
- Sex
- BMI
- Number of children
- Smoking status
- Region

The target variable is `charges`, representing yearly medical insurance cost.

## Models

The project trains and compares:

- Linear Regression
- Polynomial Regression, degree 2
- Polynomial Regression, degree 3

Model selection is based on the lowest test RMSE.

The notebook's comparison run produced the following test results:

| Model | Test MAE | Test RMSE | Test R2 |
| --- | ---: | ---: | ---: |
| Linear Regression | 4177.05 | 5956.34 | 0.81 |
| Polynomial Degree 2 | 2867.32 | 4646.06 | 0.88 |
| Polynomial Degree 3 | 3048.86 | 4870.27 | 0.87 |

## Requirements

- Python 3.10 or newer
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib
- Seaborn

Install dependencies from the project directory:

```bash
python -m pip install -r requirements.txt
```

## Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, usually
`http://localhost:8501`.

## Train the Models

Run the training script from the project directory:

```bash
python train_model.py
```

This creates model files in `models/` and visualizations in `graphs/`.

## Run the Notebook

Start Jupyter from the project directory:

```bash
jupyter notebook insurance.ipynb
```

Run the cells in order. The notebook saves a model comparison table and the
selected model in the `models/` directory.
