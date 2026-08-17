# Customer Churn Prediction API

An end-to-end customer churn prediction system using a Random Forest machine
learning model. The project provides a real-time Flask API for individual
customer predictions and a batch scoring pipeline for scoring multiple
customers automatically.

## Project Features

- Random Forest churn prediction model
- Reusable preprocessing pipeline
- Real-time Flask `/predict` API
- Batch scoring for multiple customers
- Churn probability and prediction output
- Request and error logging
- Basic monitoring
- Model maintenance strategy

## Project Structure

```text
customer-churn-api/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── model.pkl
│   ├── transformer.pkl
│   └── utils.py
│
├── test_data/
│   ├── sample_input.json
│   └── all_customers.csv
│
├── logs/
│
├── batch.py
├── requirements.txt
├── README.md
└── .gitignore