"""
KNN Classification
Dataset: Iris
"""

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load Data
iris = load_iris()

X = iris.data
y = iris.target

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model
model = KNeighborsClassifier(n_neighbors=5)

# Train
model.fit(X_train,y_train)

# Predict
y_pred = model.predict(X_test)

print("="*50)
print("KNN Results")
print("="*50)

print("Accuracy:")
print(accuracy_score(y_test,y_pred))

print("\nSample Predictions")
print(y_pred[:10])