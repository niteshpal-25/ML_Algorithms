"""
Linear Regression Example
Dataset: California Housing
Target: House Price Prediction
"""

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load Dataset
housing = fetch_california_housing()

X = housing.data
y = housing.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=" * 50)
print("Linear Regression Results")
print("=" * 50)

print(f"MAE : {mae:.4f}")
print(f"MSE : {mse:.4f}")
print(f"R2 Score : {r2:.4f}")

print("\nSample Predictions")
for i in range(5):
    print(
        f"Actual={y_test[i]:.2f} "
        f"Predicted={y_pred[i]:.2f}"
    )