import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("stu_perform_dset.csv")

# Display dataset
print("Student Performance Dataset")
print(df)

# Dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Handle missing values
df = df.dropna()

print("\nDataset after removing missing values:")
print(df)

# Encode categorical data
df = pd.get_dummies(df, columns=["Department"], dtype=int)

print("\nEncoded Dataset:")
print(df)

# Select features and target

X = df.drop("Marks", axis=1)
y = df["Marks"]

print("\nFeatures (X):")
print(X)

print("\nTarget (y):")
print(y)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Train Linear Regression Model

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

# Predict marks
y_pred = model.predict(X_test)

print("\nActual Marks:")
print(y_test)

print("\nPredicted Marks:")
print(y_pred)

# Model Evaluation

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# Data Visualization

import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")

plt.title("Actual vs Predicted Marks")

plt.show()