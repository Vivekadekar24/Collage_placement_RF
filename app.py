from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
from sympy import python

app = Flask(__name__)

# Load Models
models = {
    "logistic": joblib.load("model/logistic.pkl"),
    "decision_tree": joblib.load("model/decision_tree.pkl"),
    "random_forest": joblib.load("model/random_forest.pkl")
}

scaler = joblib.load("model/scaler.pkl")
encoders = joblib.load("model/encoders.pkl")
accuracies = joblib.load("model/accuracies.pkl")

# Home Page
@app.route("/")
def home():
    return render_template("index.html")

# Predict Route
@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Get selected model
        model_name = "random_forest"

        model = models[model_name]

        input_data = []

        # Same order as training
        for col in scaler.feature_names_in_:

            value = request.form.get(col)

            # Encode categorical
            if col in encoders:
                value = encoders[col].transform([value])[0]
            else:
                value = float(value)

            input_data.append(value)

        # Scale input
        input_scaled = scaler.transform([input_data])

        # Prediction
        prediction = model.predict(input_scaled)[0]

        probability = model.predict_proba(input_scaled)[0][1] * 100

        result = "PLACED ✅" if prediction == 1 else "NOT PLACED ❌"

        return render_template(
            "index.html",
            result=result,
            probability=round(probability, 2)
        )

    except Exception as e:

        return render_template(
            "index.html",
            result="ERROR ❌",
            probability=0,
            error=str(e)
        )

# Run App
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
