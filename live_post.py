"""
Script to send a POST request to the deployed FastAPI Census Income prediction endpoint.
Prints the HTTP status code and inference result.
"""

import os
import sys
import requests

# Set your deployed cloud URL here or pass via command line / environment variable
DEFAULT_URL = os.environ.get(
    "LIVE_API_URL", "https://census-fastapi-deploy.onrender.com"
)
base_url = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL
predict_url = f"{base_url.rstrip('/')}/predict"

sample_record = {
    "age": 39,
    "workclass": "State-gov",
    "fnlgt": 77516,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "race": "White",
    "sex": "Male",
    "capital-gain": 2174,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}

print(f"POSTing to endpoint: {predict_url}")
try:
    response = requests.post(predict_url, json=sample_record, timeout=60)
    print(f"HTTP Status Code: {response.status_code}")
    print(f"Inference Result: {response.json()}")
except Exception as exc:
    print(f"Error calling live API: {exc}")
