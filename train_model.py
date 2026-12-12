
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/housing.csv")

# Display first 10 records  
print("========== HOUSING DATA ==========")
print(df.head(10))

# Dataset shape
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# Dataset information
print("\n========== DATASET INFORMATION ==========")
print(df.info())

# Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# Check column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Check data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# Check duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

# Target variable analysis
print("\n========== HOUSE PRICE SUMMARY ==========")
print(df["median_house_value"].describe())

# 1. Distribution of house prices
plt.figure(figsize=(8, 5))
sns.histplot(df["median_house_value"], bins=50, kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("Median House Value")
plt.ylabel("Frequency")
plt.show()


# 2. House prices based on median income
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="median_income",
    y="median_house_value",
    alpha=0.3
)
plt.title("Median Income vs House Price")
plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.show()


# 3. Correlation heatmap
plt.figure(figsize=(10, 7))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Separate features and target
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# Numerical data preprocessing
numerical_transformer = SimpleImputer(strategy="median")

# Categorical data preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\n========== DATA PREPROCESSING ==========")
print("Original features:", X.shape)
print("Training data:", X_train_processed.shape)
print("Testing data:", X_test_processed.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)
print("Missing values handled successfully!")

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train_processed, y_train)

# Make predictions
y_pred = model.predict(X_test_processed)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n========== LINEAR REGRESSION RESULTS ==========")
print(f"Mean Absolute Error (MAE): ${mae:,.2f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")
print(f"R2 Percentage: {r2 * 100:.2f}%")

from sklearn.ensemble import RandomForestRegressor

# Create Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model
rf_model.fit(X_train_processed, y_train)

# Make predictions
rf_pred = rf_model.predict(X_test_processed)

# Evaluate the model
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)

print("\n========== RANDOM FOREST RESULTS ==========")
print(f"MAE: ${rf_mae:,.2f}")
print(f"RMSE: ${rf_rmse:,.2f}")
print(f"R2 Score: {rf_r2:.4f}")
print(f"R2 Percentage: {rf_r2 * 100:.2f}%")

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MAE": [mae, rf_mae],
    "RMSE": [rmse, rf_rmse],
    "R2 Score": [r2, rf_r2]
})

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

best_model = "Random Forest" if rf_r2 > r2 else "Linear Regression"
print("\nBest Model:", best_model)

import os
import joblib

# Create models folder
os.makedirs("models", exist_ok=True)

# Select the best model based on R2 score
if rf_r2 > r2:
    best_model = rf_model
    best_model_name = "Random Forest"
else:
    best_model = model
    best_model_name = "Linear Regression"

# Save model and preprocessing pipeline together
model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", best_model)
])

# Train the complete pipeline on training data
model_pipeline.fit(X_train, y_train)

# Save pipeline
joblib.dump(model_pipeline, "models/house_price_model.pkl")

print("\n========== MODEL SAVING ==========")
print("Best Model:", best_model_name)
print("Model saved successfully!")
print("Location: models/house_price_model.pkl")

# Actual vs Predicted House Prices
plt.figure(figsize=(8, 6))

plt.scatter(y_test, rf_pred, alpha=0.4)

# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

print("Visualization saved as actual_vs_predicted.png")
