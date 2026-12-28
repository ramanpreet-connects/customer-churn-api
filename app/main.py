from pathlib import Path
from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
MODEL_PATH = BASE_DIR / "model.pkl"
TRANSFORMER_PATH = BASE_DIR / "transformer.pkl"
SAMPLE_CSV_PATH = ROOT_DIR / "test_data" / "all_customers.csv"

NUMERIC_COLUMNS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "tenure_years",
    "spend_per_month",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

# Load the trained model and preprocessing pipeline
model = joblib.load(MODEL_PATH)
transformer = joblib.load(TRANSFORMER_PATH)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Align raw customer DataFrame with the columns expected by the transformer."""
    features = df.copy()

    # Coerce base numeric columns
    for col in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
        if col in features.columns:
            features[col] = pd.to_numeric(features[col], errors="coerce")
        else:
            features[col] = np.nan

    # Compute engineered features when missing
    if "tenure_years" in features.columns:
        features["tenure_years"] = pd.to_numeric(features["tenure_years"], errors="coerce")
    else:
        features["tenure_years"] = np.nan
    features["tenure_years"] = features["tenure_years"].fillna(features["tenure"] / 12.0)

    if "spend_per_month" in features.columns:
        features["spend_per_month"] = pd.to_numeric(features["spend_per_month"], errors="coerce")
    else:
        features["spend_per_month"] = np.nan

    safe_tenure = features["tenure"].where(features["tenure"] > 0, np.nan)
    computed_spend = (features["TotalCharges"] / safe_tenure).fillna(features["MonthlyCharges"])
    features["spend_per_month"] = features["spend_per_month"].fillna(computed_spend)

    # Ensure all categorical columns exist
    for col in CATEGORICAL_COLUMNS:
        if col not in features.columns:
            features[col] = np.nan

    return features[FEATURE_COLUMNS]


def clean_records(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame rows to JSON-safe Python dicts."""
    safe_df = df.replace([np.inf, -np.inf], np.nan)
    safe_df = safe_df.where(pd.notnull(safe_df), None)
    return safe_df.to_dict(orient="records")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": "loaded",
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON data
        data = request.get_json()
        if not data or "customer" not in data:
            return jsonify({"error": "Request JSON must include a 'customer' object."}), 400

        # Extract customer information
        customer = data["customer"]
        if not isinstance(customer, dict):
            return jsonify({"error": "'customer' must be a JSON object."}), 400

        # Convert customer data into a single-row DataFrame
        customer_df = pd.DataFrame([customer])
        features_df = prepare_features(customer_df)

        # Apply the same preprocessing used during training
        X_transformed = transformer.transform(features_df)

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


@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    try:
        use_sample = request.args.get("sample", "").lower() in ("1", "true", "yes")

        if use_sample:
            if not SAMPLE_CSV_PATH.exists():
                return jsonify({"error": "Sample dataset not found."}), 404
            df = pd.read_csv(SAMPLE_CSV_PATH)
        else:
            if "file" not in request.files:
                return jsonify({"error": "No CSV file provided. Use form field 'file'."}), 400
            file = request.files["file"]
            if not file.filename:
                return jsonify({"error": "Uploaded file has no filename."}), 400
            if not file.filename.lower().endswith(".csv"):
                return jsonify({"error": "Please upload a valid .csv file."}), 400
            df = pd.read_csv(file)

        if df.empty:
            return jsonify({"error": "The CSV file contains no customer rows."}), 400

        # Drop unnamed index columns if present for cleaner display
        display_df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed:")], errors="ignore").copy()

        # Run vectorized scoring
        features_df = prepare_features(display_df)
        X_transformed = transformer.transform(features_df)
        predictions = model.predict(X_transformed)
        probabilities = model.predict_proba(X_transformed)[:, 1]

        display_df["churn_prediction"] = ["Yes" if p == 1 else "No" for p in predictions]
        display_df["churn_probability"] = [round(float(p), 4) for p in probabilities]

        total = int(len(display_df))
        churn_count = int((predictions == 1).sum())
        stay_count = total - churn_count
        avg_prob = float(np.mean(probabilities)) if total > 0 else 0.0

        low_risk = int((probabilities < 0.35).sum())
        medium_risk = int(((probabilities >= 0.35) & (probabilities < 0.65)).sum())
        high_risk = int((probabilities >= 0.65).sum())

        return jsonify({
            "summary": {
                "total": total,
                "churn_count": churn_count,
                "stay_count": stay_count,
                "churn_rate": round(churn_count / total, 4) if total > 0 else 0.0,
                "avg_probability": round(avg_prob, 4),
                "risk_counts": {
                    "low": low_risk,
                    "medium": medium_risk,
                    "high": high_risk,
                },
            },
            "columns": list(display_df.columns),
            "rows": clean_records(display_df),
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 400


if __name__ == "__main__":
    app.run(host="localhost", port=8000)
