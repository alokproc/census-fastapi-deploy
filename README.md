# Deploying an ML Model to a Cloud Application Platform with FastAPI

[![Continuous Integration](https://github.com/alokproc/census-fastapi-deploy/actions/workflows/ci.yml/badge.svg)](https://github.com/alokproc/census-fastapi-deploy/actions/workflows/ci.yml)

## Project Overview
This project builds, tests, packages, and deploys an end-to-end Machine Learning inference pipeline using **FastAPI** to predict whether an individual's annual income exceeds $50,000 USD based on the 1994 US Census Bureau dataset.

The system incorporates:
- Clean data ingestion and preprocessing (One-Hot Encoding, Label Binarization).
- A classification model (`RandomForestClassifier`) evaluated with Precision, Recall, and F1-Score.
- Slice-based performance evaluations across categorical segments (`slice_output.txt`).
- A RESTful API built with **FastAPI** and **Pydantic** validation models with automatic OpenAPI schema examples.
- Automated Continuous Integration via **GitHub Actions** running `pytest` and `flake8`.
- Automated Continuous Deployment to **Render** gated on passing CI checks.

---

## Platform & Repository Links
- **Platform**: GitHub
- **Repository URL**: [https://github.com/alokproc/census-fastapi-deploy](https://github.com/alokproc/census-fastapi-deploy)
- **Live Deployment URL**: [https://census-fastapi-deploy.onrender.com](https://census-fastapi-deploy.onrender.com)
- **API Documentation**: [https://census-fastapi-deploy.onrender.com/docs](https://census-fastapi-deploy.onrender.com/docs)

---

## Directory Structure
```text
.
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI workflow
├── data/
│   └── census.csv              # Cleaned Census demographic dataset
├── model/
│   ├── encoder.pkl             # Fitted OneHotEncoder artifact
│   ├── lb.pkl                  # Fitted LabelBinarizer artifact
│   └── model.pkl               # Trained RandomForestClassifier artifact
├── screenshots/
│   ├── continuous_integration.png
│   ├── continuous_deployment.png
│   ├── example.png
│   ├── live_get.png
│   └── live_post.png
├── starter/
│   ├── __init__.py
│   ├── train_model.py          # Model training, evaluation & slice runner
│   └── ml/
│       ├── __init__.py
│       ├── data.py             # Feature preprocessing logic
│       ├── model.py            # Model training, inference & persistence
│       └── slices.py           # Slice performance metrics calculation
├── tests/
│   ├── __init__.py
│   ├── test_api.py             # Unit tests for FastAPI endpoints
│   └── test_model.py           # Unit tests for ML pipeline & metrics
├── .flake8                     # Flake8 lint configuration
├── live_post.py                # Script to query the live API endpoint
├── main.py                     # FastAPI server application
├── model_card.md               # Model Card documentation
├── requirements.txt            # Python dependencies
├── sanitycheck.py              # Udacity rubric sanity verification script
└── setup.py                    # Local package installation setup
```

---

## Environment Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/alokproc/census-fastapi-deploy.git
cd census-fastapi-deploy
```

### 2. Create and Activate Virtual Environment
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies & Local Package
```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

---

## Model Training & Slice Metrics

To train the Random Forest classifier, evaluate test set performance, save the artifacts (`model.pkl`, `encoder.pkl`, `lb.pkl`), and generate slice performance metrics:

```bash
python starter/train_model.py
```

The slice metrics across all unique categories of `education` will be printed to stdout and saved to `slice_output.txt`.

### Test Set Performance
- **Precision**: 0.7972
- **Recall**: 0.5754
- **F1-Score**: 0.6684

---

## Testing & Linting

### Run Unit Tests
```bash
pytest -v
```
All 9 unit tests across `tests/test_model.py` and `tests/test_api.py` will run and pass.

### Run Code Linting
```bash
flake8 .
```
Validates PEP 8 compliance using the `.flake8` configuration with 0 errors.

### Run Udacity Sanity Check
```bash
echo "tests/test_api.py" | python sanitycheck.py
```
Outputs: `Your test cases look good!`

---

## Running the API Locally

Launch the Uvicorn development server:
```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

- Open **Interactive API Docs (Swagger UI)**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Open **Alternative Docs (ReDoc)**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### Testing the Endpoints Locally
- **GET `/`**:
  ```bash
  curl http://127.0.0.1:8000/
  # Output: {"greeting": "Welcome to the Census Income Prediction API!"}
  ```

- **POST `/predict`**:
  ```bash
  curl -X POST "http://127.0.0.1:8000/predict" \
       -H "Content-Type: application/json" \
       -d '{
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
         "native-country": "United-States"
       }'
  # Output: {"prediction": "<=50K"}
  ```

---

## Live API Query

Run the live test script against the deployed service:
```bash
python live_post.py
```
Or specify a custom URL:
```bash
python live_post.py https://census-fastapi-deploy.onrender.com
```

---

## Continuous Integration & Deployment (CI/CD)

1. **Continuous Integration**:
   - Every push and pull request to `main` triggers `.github/workflows/ci.yml`.
   - The workflow sets up Python 3.11, installs all requirements and the local package, executes `flake8` linting, and runs `pytest` test suites.

2. **Continuous Deployment**:
   - Render is connected to the GitHub repository.
   - Auto-deploy is enabled with **"After CI Checks Pass"**, ensuring deployment only occurs after all CI steps succeed.
