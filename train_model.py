
# ============================================================
# PROJECT: INSUREWISE - MEDICAL INSURANCE COST PREDICTION
# MACHINE LEARNING FUNDAMENTALS MINI PROJECT
# ============================================================

# %% 1. IMPORT LIBRARIES

import os
import warnings

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

sns.set_style("whitegrid")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "insurance.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
GRAPHS_DIR = os.path.join(BASE_DIR, "graphs")

# Create folders
os.makedirs(GRAPHS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 60)
print("INSUREWISE - MEDICAL INSURANCE COST PREDICTION")
print("=" * 60)


# %% 2. LOAD DATASET

# Dataset loaded using relative or directory-aware path
df = pd.read_csv(DATA_FILE if os.path.exists(DATA_FILE) else "insurance.csv")

print("\nFIRST FIVE ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nDATASET INFORMATION")
df.info()

print("\nSTATISTICAL SUMMARY")
print(df.describe())


# %% 3. DATA CLEANING

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

print("\nDATA TYPES")
print(df.dtypes)

print("\nUNIQUE SMOKER VALUES")
print(df["smoker"].unique())

print("\nUNIQUE REGION VALUES")
print(df["region"].unique())

print("\nUNIQUE GENDER VALUES")
print(df["sex"].unique())

# Remove rows with missing target values
df = df.dropna(subset=["charges"]).copy()

# Remove exact duplicate records
df = df.drop_duplicates().copy()

print("\nDATA CLEANING COMPLETED")
print("Final Dataset Shape:", df.shape)


# %% 4. EXPLORATORY DATA ANALYSIS (EDA)

# 4.1 Age vs Charges

plt.figure(figsize=(8, 5))

sns.scatterplot(data=df, x="age", y="charges")

plt.title("Age vs Insurance Charges")
plt.xlabel("Age")
plt.ylabel("Insurance Charges ($)")

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "age_vs_charges.png"))
plt.show()


# 4.2 BMI vs Charges

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="bmi",
    y="charges",
    hue="smoker"
)

plt.title("BMI vs Insurance Charges")
plt.xlabel("BMI")
plt.ylabel("Insurance Charges ($)")

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "bmi_vs_charges.png"))
plt.show()


# 4.3 Smoking vs Charges

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="smoker", y="charges")

plt.title("Smoking Status vs Insurance Charges")
plt.xlabel("Smoker")
plt.ylabel("Insurance Charges ($)")

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "smoking_vs_charges.png"))
plt.show()


# 4.4 Region vs Charges

plt.figure(figsize=(8, 5))

sns.boxplot(data=df, x="region", y="charges")

plt.title("Region vs Insurance Charges")
plt.xlabel("Region")
plt.ylabel("Insurance Charges ($)")

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "region_vs_charges.png"))
plt.show()


# 4.5 BMI Regression Plot

plt.figure(figsize=(8, 5))

sns.regplot(
    data=df,
    x="bmi",
    y="charges",
    scatter_kws={"alpha": 0.4},
    line_kws={"color": "red"}
)

plt.title("BMI vs Charges - Regression Line")
plt.xlabel("BMI")
plt.ylabel("Insurance Charges ($)")

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "bmi_regression.png"))
plt.show()


# 4.6 Correlation Heatmap

numeric_df = df.select_dtypes(include=[np.number])

correlation = numeric_df.corr()

plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "correlation_heatmap.png"))
plt.show()

print("\nCORRELATION WITH CHARGES")
print(correlation["charges"].sort_values(ascending=False))


# %% 5. OUTLIER DETECTION USING IQR

plt.figure(figsize=(8, 5))

sns.boxplot(y=df["charges"])

plt.title("Insurance Charges - Outlier Detection")
plt.ylabel("Charges ($)")

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "charges_outliers.png"))
plt.show()

# Calculate Q1 and Q3
Q1 = df["charges"].quantile(0.25)
Q3 = df["charges"].quantile(0.75)

# Calculate IQR
IQR = Q3 - Q1

# Calculate lower and upper limits
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

# Find outliers
outliers = df[
    (df["charges"] < lower_limit) |
    (df["charges"] > upper_limit)
]

print("\nOUTLIER ANALYSIS")

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

print("Total Outliers:", len(outliers))

print("\nOUTLIER RECORDS")
print(outliers.head(10))

# We are keeping genuine outliers in the dataset.


# %% 6. FEATURE SELECTION

# Input features
X = df.drop("charges", axis=1)

# Target variable
y = df["charges"]

print("\nINPUT FEATURES")
print(X.head())

print("\nTARGET VARIABLE")
print(y.head())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)


# %% 7. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTRAIN TEST SPLIT COMPLETED")

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# %% 8. ENCODING AND SCALING

numeric_features = ["age", "bmi", "children"]

categorical_features = ["sex", "smoker", "region"]


def create_preprocessor():

    # Numerical preprocessing
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            drop="first"
        ))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    return preprocessor


print("\nENCODING AND SCALING SETUP COMPLETED")


# %% 9. LINEAR REGRESSION

linear_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("regressor", LinearRegression())
])

# Train model
linear_model.fit(X_train, y_train)

# Predictions
linear_train_predictions = linear_model.predict(X_train)

linear_test_predictions = linear_model.predict(X_test)

print("\nLINEAR REGRESSION COMPLETED")

print("First 5 Predictions:")
print(linear_test_predictions[:5])


# %% 10. POLYNOMIAL REGRESSION DEGREE 2 AND 3

# Polynomial Regression Degree 2

poly2_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("polynomial", PolynomialFeatures(
        degree=2,
        include_bias=False
    )),
    ("regressor", LinearRegression())
])

# Polynomial Regression Degree 3

poly3_model = Pipeline([
    ("preprocessor", create_preprocessor()),
    ("polynomial", PolynomialFeatures(
        degree=3,
        include_bias=False
    )),
    ("regressor", LinearRegression())
])

# Train Degree 2
poly2_model.fit(X_train, y_train)

# Train Degree 3
poly3_model.fit(X_train, y_train)

# Degree 2 Predictions
poly2_train_predictions = poly2_model.predict(X_train)

poly2_test_predictions = poly2_model.predict(X_test)

# Degree 3 Predictions
poly3_train_predictions = poly3_model.predict(X_train)

poly3_test_predictions = poly3_model.predict(X_test)

print("\nPOLYNOMIAL REGRESSION COMPLETED")

print("Degree 2 Model Trained")
print("Degree 3 Model Trained")


# %% 11. MODEL EVALUATION

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    rmse = np.sqrt(mse)

    r2 = r2_score(actual, predicted)

    return mae, mse, rmse, r2


# Linear Regression Metrics

linear_train_metrics = calculate_metrics(
    y_train, linear_train_predictions
)

linear_test_metrics = calculate_metrics(
    y_test, linear_test_predictions
)


# Polynomial Degree 2 Metrics

poly2_train_metrics = calculate_metrics(
    y_train, poly2_train_predictions
)

poly2_test_metrics = calculate_metrics(
    y_test, poly2_test_predictions
)


# Polynomial Degree 3 Metrics

poly3_train_metrics = calculate_metrics(
    y_train, poly3_train_predictions
)

poly3_test_metrics = calculate_metrics(
    y_test, poly3_test_predictions
)


print("\nLINEAR REGRESSION")
print("Training Metrics:", linear_train_metrics)
print("Testing Metrics:", linear_test_metrics)

print("\nPOLYNOMIAL DEGREE 2")
print("Training Metrics:", poly2_train_metrics)
print("Testing Metrics:", poly2_test_metrics)

print("\nPOLYNOMIAL DEGREE 3")
print("Training Metrics:", poly3_train_metrics)
print("Testing Metrics:", poly3_test_metrics)


# %% 12. MODEL COMPARISON

results = []

# Linear Regression
results.append({
    "Model": "Linear Regression",
    "Train MAE": linear_train_metrics[0],
    "Test MAE": linear_test_metrics[0],
    "Train MSE": linear_train_metrics[1],
    "Test MSE": linear_test_metrics[1],
    "Train RMSE": linear_train_metrics[2],
    "Test RMSE": linear_test_metrics[2],
    "Train R2": linear_train_metrics[3],
    "Test R2": linear_test_metrics[3]
})

# Polynomial Degree 2
results.append({
    "Model": "Polynomial Degree 2",
    "Train MAE": poly2_train_metrics[0],
    "Test MAE": poly2_test_metrics[0],
    "Train MSE": poly2_train_metrics[1],
    "Test MSE": poly2_test_metrics[1],
    "Train RMSE": poly2_train_metrics[2],
    "Test RMSE": poly2_test_metrics[2],
    "Train R2": poly2_train_metrics[3],
    "Test R2": poly2_test_metrics[3]
})

# Polynomial Degree 3
results.append({
    "Model": "Polynomial Degree 3",
    "Train MAE": poly3_train_metrics[0],
    "Test MAE": poly3_test_metrics[0],
    "Train MSE": poly3_train_metrics[1],
    "Test MSE": poly3_test_metrics[1],
    "Train RMSE": poly3_train_metrics[2],
    "Test RMSE": poly3_test_metrics[2],
    "Train R2": poly3_train_metrics[3],
    "Test R2": poly3_test_metrics[3]
})

results_df = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")

print(results_df.round(2).to_string(index=False))

# Save comparison
results_df.to_csv(
    os.path.join(MODELS_DIR, "model_comparison.csv"),
    index=False
)

print("\nComparison table saved successfully!")


# %% 13. OVERFITTING ANALYSIS

model_names = [
    "Linear Regression",
    "Polynomial Degree 2",
    "Polynomial Degree 3"
]

train_errors = [
    linear_train_metrics[2],
    poly2_train_metrics[2],
    poly3_train_metrics[2]
]

test_errors = [
    linear_test_metrics[2],
    poly2_test_metrics[2],
    poly3_test_metrics[2]
]

x = np.arange(len(model_names))

width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    train_errors,
    width,
    label="Training RMSE"
)

plt.bar(
    x + width / 2,
    test_errors,
    width,
    label="Testing RMSE"
)

plt.xlabel("Machine Learning Models")
plt.ylabel("RMSE")

plt.title("Training vs Testing Error - Overfitting Analysis")

plt.xticks(x, model_names)

plt.legend()

plt.tight_layout()

plt.savefig(os.path.join(GRAPHS_DIR, "overfitting_analysis.png"))

plt.show()


# %% 14. ACTUAL VS PREDICTED GRAPH

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    poly2_test_predictions,
    alpha=0.6
)

minimum = min(
    y_test.min(),
    poly2_test_predictions.min()
)

maximum = max(
    y_test.max(),
    poly2_test_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Charges ($)")

plt.ylabel("Predicted Charges ($)")

plt.title("Actual vs Predicted Insurance Charges")

plt.legend()

plt.tight_layout()

plt.savefig(os.path.join(GRAPHS_DIR, "actual_vs_predicted.png"))

plt.show()


# %% 15. RESIDUAL ANALYSIS

residuals = y_test - poly2_test_predictions

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x=poly2_test_predictions,
    y=residuals
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Charges ($)")

plt.ylabel("Residuals")

plt.title("Residual Analysis")

plt.tight_layout()

plt.savefig(os.path.join(GRAPHS_DIR, "residual_analysis.png"))

plt.show()

print("\nRESIDUAL ANALYSIS COMPLETED")


# %% 16. BEST MODEL SELECTION AND SAVING

trained_models = {
    "Linear Regression": linear_model,
    "Polynomial Degree 2": poly2_model,
    "Polynomial Degree 3": poly3_model
}

# Select model with lowest testing RMSE
best_index = results_df["Test RMSE"].idxmin()

best_model_name = results_df.loc[
    best_index, "Model"
]

best_model = trained_models[best_model_name]

# Save trained model
joblib.dump(
    best_model,
    os.path.join(MODELS_DIR, "best_model.pkl")
)

# Save model name
with open(
    os.path.join(MODELS_DIR, "best_model_name.txt"),
    "w"
) as file:

    file.write(best_model_name)

print("\nBEST MODEL SELECTED")

print("Model Name:", best_model_name)

print("\nBEST MODEL PERFORMANCE")

print(
    results_df.loc[
        best_index,
        ["Test MAE", "Test MSE", "Test RMSE", "Test R2"]
    ]
)

print("\nMODEL SAVED SUCCESSFULLY!")


# %% 17. TEST WITH A NEW CUSTOMER

# Load saved model
loaded_model = joblib.load(
    os.path.join(MODELS_DIR, "best_model.pkl")
)

# New customer details
new_customer = pd.DataFrame([{
    "age": 35,
    "sex": "male",
    "bmi": 28.5,
    "children": 2,
    "smoker": "yes",
    "region": "southeast"
}])

# Predict insurance charges
predicted_charges = loaded_model.predict(
    new_customer
)

print("\n" + "=" * 60)

print("NEW CUSTOMER INSURANCE PREDICTION")

print("=" * 60)

print("\nCUSTOMER DETAILS")

print(new_customer.to_string(index=False))

print("\nPREDICTED YEARLY INSURANCE CHARGES")

print(f"${predicted_charges[0]:,.2f} USD")

print("\n" + "=" * 60)

print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")

print("=" * 60)

print("\nCheck the models folder for saved models.")

print("Check the graphs folder for all visualizations.")
