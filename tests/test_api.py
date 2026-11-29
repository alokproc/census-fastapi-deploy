"""
Unit tests for FastAPI endpoints (GET root and POST /predict).
"""

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_get_root():
    """Test the root GET endpoint for status code and greeting message."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "greeting" in data
    assert data["greeting"] == "Welcome to the Census Income Prediction API!"


def test_post_predict_low_income():
    """Test the POST /predict endpoint for <=50K prediction class."""
    payload = {
        "age": 25,
        "workclass": "Private",
        "fnlgt": 226802,
        "education": "11th",
        "education-num": 7,
        "marital-status": "Never-married",
        "occupation": "Machine-op-inspct",
        "relationship": "Own-child",
        "race": "Black",
        "sex": "Male",
        "capital-gain": 0,
        "capital-loss": 0,
        "hours-per-week": 40,
        "native-country": "United-States",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"] == "<=50K"


def test_post_predict_high_income():
    """Test the POST /predict endpoint for >50K prediction class."""
    payload = {
        "age": 52,
        "workclass": "Self-emp-not-inc",
        "fnlgt": 209642,
        "education": "Masters",
        "education-num": 14,
        "marital-status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital-gain": 14084,
        "capital-loss": 0,
        "hours-per-week": 50,
        "native-country": "United-States",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"] == ">50K"


def test_post_predict_invalid_data():
    """Test that malformed/invalid payloads return 422 Unprocessable Entity."""
    invalid_payload = {
        "age": "invalid_integer_string",
        "workclass": "Private",
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data
