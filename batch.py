import pandas as pd
import requests
import argparse
import logging
import os


# ==========================================
# Logging Setup
# ==========================================

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/batch_log.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


# ==========================================
# Command-line Argument
# ==========================================

parser = argparse.ArgumentParser(
    description="Batch score customers using the churn prediction API"
)

parser.add_argument(
    "--input",
    required=True,
    help="Path to the customer CSV file"
)

args = parser.parse_args()


# ==========================================
# Load Customer Data
# ==========================================

df = pd.read_csv(args.input)

print("Customer data loaded successfully.")
print("Number of customers:", len(df))


# ==========================================
# API Configuration
# ==========================================

API_URL = "http://localhost:8000/predict"


# ==========================================
# Batch Prediction
# ==========================================

results = []

total_requests = 0
failed_requests = 0
probabilities = []


for index, row in df.iterrows():

    total_requests += 1

    try:

        # Convert row into dictionary
        customer_data = row.to_dict()

        # Remove CSV index column if present
        customer_data.pop("Unnamed: 0", None)

        # Remove customerID because the API does not use it
        customer_data.pop("customerID", None)

        # Prepare JSON payload
        payload = {
            "customer": customer_data
        }

        # Send request to Flask API
        response = requests.post(
            API_URL,
            json=payload,
            timeout=10
        )

        # Check response status
        if response.status_code == 200:

            prediction_result = response.json()

            churn_prediction = prediction_result[
                "churn_prediction"
            ]

            churn_probability = prediction_result[
                "churn_probability"
            ]

            probabilities.append(
                float(churn_probability)
            )

            results.append({
                "churn_prediction": churn_prediction,
                "churn_probability": churn_probability
            })

        else:

            failed_requests += 1

            results.append({
                "churn_prediction": "ERROR",
                "churn_probability": None
            })

            logging.error(
                f"Request failed for customer {index}. "
                f"Status code: {response.status_code}"
            )

    except Exception as e:

        failed_requests += 1

        results.append({
            "churn_prediction": "ERROR",
            "churn_probability": None
        })

        logging.error(
            f"Exception for customer {index}: {str(e)}"
        )


# ==========================================
# Add Predictions to Original Data
# ==========================================

results_df = pd.DataFrame(results)

scored_df = pd.concat(
    [
        df.reset_index(drop=True),
        results_df
    ],
    axis=1
)


# ==========================================
# Save Scored Customers
# ==========================================

output_file = "scored_customers.csv"

scored_df.to_csv(
    output_file,
    index=False
)


# ==========================================
# Calculate Average Probability
# ==========================================

if probabilities:
    average_probability = sum(probabilities) / len(probabilities)
else:
    average_probability = 0


# ==========================================
# Logging
# ==========================================

logging.info(
    f"Total requests: {total_requests}"
)

logging.info(
    f"Failed requests: {failed_requests}"
)

logging.info(
    f"Average churn probability: "
    f"{average_probability:.4f}"
)


# ==========================================
# Display Results
# ==========================================

print("\n===================================")
print("BATCH SCORING COMPLETED")
print("===================================")

print("Total requests:", total_requests)
print("Failed requests:", failed_requests)

print(
    "Average churn probability:",
    round(average_probability, 4)
)

print(
    "\nScored customer file:",
    output_file
)

print(
    "Log file:",
    "logs/batch_log.txt"
)