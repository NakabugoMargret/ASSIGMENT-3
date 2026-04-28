# wine_quality_prediction.py
# Group 4: Wine Quality Prediction Coursework

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Create output folder
output_dir = "group4_output"
Path(output_dir).mkdir(exist_ok=True)

# Redirect output to file
output_file = open(os.path.join(output_dir, "results.txt"), "w")

def print_both(text):
    """Print to both console and file"""
    print(text)
    output_file.write(text + "\n")

# Configure matplotlib to use non-interactive backend
plt.switch_backend('Agg')

# -------------------------------
# Part A: Data Loading & Preprocessing
# -------------------------------
# Check if winequality-red.csv exists
if not os.path.exists("winequality-red.csv"):
    print_both("ERROR: Dataset 'winequality-red.csv' not found!")
    print_both("\nTo run this analysis, you need to:")
    print_both("1. Download the wine quality dataset")
    print_both("2. Place 'winequality-red.csv' in the same folder as this script")
    print_both("\nThe dataset should have the following structure:")
    print_both("- Columns: fixed acidity, volatile acidity, citric acid, residual sugar,")
    print_both("           chlorides, free sulfur dioxide, total sulfur dioxide, density,")
    print_both("           pH, sulphates, alcohol, quality")
    print_both("- Delimiter: semicolon (;)")
    output_file.close()
    exit(1)

df = pd.read_csv("winequality-red.csv", sep=None, engine='python')

print_both("First 5 rows:\n" + str(df.head()))
print_both("Shape: " + str(df.shape))
print_both("Data types:\n" + str(df.dtypes))
print_both("Missing values:\n" + str(df.isnull().sum()))

# Standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df.drop("quality", axis=1))

# -------------------------------
# Part B: Exploratory Data Analysis
# -------------------------------
print_both("\n=== TARGET VARIABLE STATS ===")
print_both(str(df["quality"].describe()))

plt.figure(figsize=(8, 5))
plt.hist(df["quality"], bins=10)
plt.xlabel("Wine Quality")
plt.ylabel("Frequency")
plt.title("Wine Quality Distribution")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_quality_distribution.png"), dpi=100)
plt.close()
print_both("Saved: 01_quality_distribution.png")

plt.figure(figsize=(8, 5))
sns.scatterplot(x="alcohol", y="quality", data=df)
plt.title("Alcohol vs Quality")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "02_alcohol_vs_quality.png"), dpi=100)
plt.close()
print_both("Saved: 02_alcohol_vs_quality.png")

plt.figure(figsize=(8, 5))
sns.scatterplot(x="volatile acidity", y="quality", data=df)
plt.title("Volatile Acidity vs Quality")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "03_acidity_vs_quality.png"), dpi=100)
plt.close()
print_both("Saved: 03_acidity_vs_quality.png")

corr = df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "04_correlation_matrix.png"), dpi=100, bbox_inches='tight')
plt.close()
print_both("Saved: 04_correlation_matrix.png")

# -------------------------------
# Part C: Feature Engineering
# -------------------------------
print_both("\n=== FEATURE ENGINEERING ===")
df["sulphates_density_ratio"] = df["sulphates"] / df["density"]
df["alcohol_squared"] = df["alcohol"] ** 2
df["acid_alcohol_interaction"] = df["volatile acidity"] * df["alcohol"]
print_both("Added features: sulphates_density_ratio, alcohol_squared, acid_alcohol_interaction")

# -------------------------------
# Part D: Regression Modeling
# -------------------------------
print_both("\n=== MODEL TRAINING ===")
X = df.drop("quality", axis=1)
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print_both(f"Training set size: {X_train.shape[0]}")
print_both(f"Testing set size: {X_test.shape[0]}")

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
print_both("Linear Regression model trained")

# Decision Tree
dt = DecisionTreeRegressor(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
dt_preds = dt.predict(X_test)
print_both("Decision Tree model trained")

# -------------------------------
# Part E: Model Evaluation
# -------------------------------
print_both("\n=== MODEL EVALUATION ===")

def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print_both(f"\n{name}:")
    print_both(f"  RMSE: {rmse:.4f}")
    print_both(f"  MAE: {mae:.4f}")
    print_both(f"  R²: {r2:.4f}")
    return {"RMSE": rmse, "MAE": mae, "R2": r2}

lr_results = evaluate("Linear Regression", y_test, lr_preds)
dt_results = evaluate("Decision Tree", y_test, dt_preds)

# Residual plots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(y_test, lr_preds - y_test, alpha=0.5)
axes[0].axhline(y=0, color='r', linestyle='--')
axes[0].set_xlabel("Actual Values")
axes[0].set_ylabel("Residuals")
axes[0].set_title("Linear Regression Residuals")

axes[1].scatter(y_test, dt_preds - y_test, alpha=0.5, color='orange')
axes[1].axhline(y=0, color='r', linestyle='--')
axes[1].set_xlabel("Actual Values")
axes[1].set_ylabel("Residuals")
axes[1].set_title("Decision Tree Residuals")

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "05_residual_plots.png"), dpi=100)
plt.close()
print_both("Saved: 05_residual_plots.png")

# Cross-validation
print_both("\n=== CROSS-VALIDATION (5-Fold) ===")
lr_cv = cross_val_score(lr, X, y, cv=5, scoring="r2")
dt_cv = cross_val_score(dt, X, y, cv=5, scoring="r2")

print_both(f"Linear Regression CV R²: {lr_cv.mean():.4f} ± {lr_cv.std():.4f}")
print_both(f"Decision Tree CV R²: {dt_cv.mean():.4f} ± {dt_cv.std():.4f}")

# -------------------------------
# Part F: Summary
# -------------------------------
print_both("\n" + "="*50)
print_both("SUMMARY & RECOMMENDATIONS")
print_both("="*50)
print_both("\nKey Findings:")
print_both("- Alcohol and volatile acidity are key predictors of wine quality")
print_both(f"- Linear Regression R²: {lr_results['R2']:.4f}")
print_both(f"- Decision Tree R²: {dt_results['R2']:.4f}")
print_both(f"- Best cross-validation performer: {'Decision Tree' if dt_cv.mean() > lr_cv.mean() else 'Linear Regression'}")

print_both("\nLimitations:")
print_both("- Subjective wine quality scores")
print_both("- Small to medium dataset size")
print_both("- Potential imbalanced target distribution")

print_both("\nRecommendations for Improvement:")
print_both("1. Try ensemble models (Random Forest, Gradient Boosting)")
print_both("2. Perform hyperparameter tuning")
print_both("3. Test different feature scaling methods")
print_both("4. Consider feature selection for better interpretability")

print_both("\n" + "="*50)
print_both("Analysis complete! Results saved to: " + output_dir)
print_both("="*50)

# Close output file
output_file.close()

print(f"\n✓ All outputs saved to '{output_dir}' folder")
