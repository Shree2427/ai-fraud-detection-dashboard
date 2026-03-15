from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
model = joblib.load("model/fraud_model.pkl")

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

fraud_count = len(data[data["Class"] == 1])
legit_count = len(data[data["Class"] == 0])
total_transactions = len(data)

fraud_rate = round((fraud_count / total_transactions) * 100, 2)

@app.route("/")
def home():
    return render_template(
        "index.html",
        fraud_count=fraud_count,
        legit_count=legit_count,
        total_transactions=total_transactions,
        fraud_rate=fraud_rate
    )

@app.route("/predict", methods=["POST"])
def predict():

    features = []

    for i in range(30):
        value = float(request.form[f"feature{i}"])
        features.append(value)

    features = np.array(features).reshape(1, -1)

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "⚠ Fraud Transaction"
    else:
        result = "✅ Legitimate Transaction"

    return render_template(
        "index.html",
        prediction_text=result,
        fraud_count=fraud_count,
        legit_count=legit_count,
        total_transactions=total_transactions,
        fraud_rate=fraud_rate
    )

if __name__ == "__main__":
    app.run(debug=True)