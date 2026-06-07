"""
Decision Tree
Loan Approval Prediction
"""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Sample Dataset
data = {
    "Income":[30000,50000,70000,90000,25000,60000,80000,40000],
    "CreditScore":[550,650,700,750,500,680,720,600],
    "LoanAmount":[200000,150000,100000,120000,250000,130000,90000,180000],
    "Approved":[0,1,1,1,0,1,1,0]
}

df = pd.DataFrame(data)

X = df[["Income","CreditScore","LoanAmount"]]
y = df["Approved"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = DecisionTreeClassifier()

# Train
model.fit(X_train,y_train)

# Predict
y_pred = model.predict(X_test)

print("="*50)
print("Decision Tree Results")
print("="*50)

print("Accuracy:",accuracy_score(y_test,y_pred))

sample = [[65000,700,100000]]

result = model.predict(sample)

print("\nLoan Approval Prediction:")
print("Approved" if result[0]==1 else "Rejected")