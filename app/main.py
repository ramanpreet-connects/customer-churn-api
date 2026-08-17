from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model and preprocessing pipeline
model = joblib.load("app/model.pkl")
transformer = joblib.load("app/transformer.pkl")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data
        data = request.get_json()

        # Extract customer information
        customer = data["customer"]

        # Convert customer data into a single-row DataFrame
        customer_df = pd.DataFrame([customer])

        # Apply the same preprocessing used during training
        X_transformed = transformer.transform(customer_df)

        # Generate prediction
        prediction = model.predict(X_transformed)[0]

        # Generate churn probability
        probability = model.predict_proba(X_transformed)[0][1]

        # Convert prediction to Yes/No
        churn_prediction = "Yes" if prediction == 1 else "No"

        return jsonify({
            "churn_probability": float(probability),
            "churn_prediction": churn_prediction
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(host="localhost", port=8000)