"""
Naive Bayes Spam Detection
Using CountVectorizer + MultinomialNB
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Email Dataset
emails = [
    "Win money now",
    "Claim your free prize",
    "Limited time offer",
    "Meeting at 10 AM",
    "Project update attached",
    "Let's discuss the report",
    "Congratulations you won lottery",
    "Get free coupons today",
    "Monthly salary credited",
    "Important office meeting"
]

# Labels
# 1 = Spam
# 0 = Not Spam
labels = [1,1,1,0,0,0,1,1,0,0]

# Convert Text into Numbers
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(emails)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    labels,
    test_size=0.2,
    random_state=42
)

# Create Model
model = MultinomialNB()

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("=" * 50)
print("Naive Bayes Results")
print("=" * 50)

print("Accuracy:")
print(accuracy_score(y_test, y_pred))

# Test New Email
sample_email = [
    "You have won a free iphone"
]

sample_vector = vectorizer.transform(sample_email)

prediction = model.predict(sample_vector)

print("\nSample Email:")
print(sample_email[0])

print(
    "Prediction:",
    "Spam" if prediction[0] == 1 else "Not Spam"
)