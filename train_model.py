import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib


import time

start = time.time()

data = pd.read_csv("dataset/creditcard.csv")

print("Loading time:", time.time()-start)
# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

# Features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# Scale Amount column
scaler = StandardScaler()
X["Amount"] = scaler.fit_transform(X[["Amount"]])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=20)
model.fit(X_train, y_train)

# Evaluate model
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "model/fraud_model.pkl")

print("Model saved successfully")