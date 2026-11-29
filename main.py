from pathlib import Path
from typing import Dict
from fastapi import FastAPI, HTTPException
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from starter.ml.data import process_data
from starter.ml.model import inference, load_model

app = FastAPI(
    title="Census Income Prediction API",
    description="FastAPI service for predicting whether an individual's salary is <=50K or >50K.",
    version="1.0.0",
)

MODEL_DIR = Path(__file__).resolve().parent / "model"
model = load_model(MODEL_DIR / "model.pkl")
encoder = load_model(MODEL_DIR / "encoder.pkl")
lb = load_model(MODEL_DIR / "lb.pkl")

CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


class CensusPayload(BaseModel):
    age: int = Field(..., description="Age of individual", examples=[39])
    workclass: str = Field(..., description="Employment sector", examples=["State-gov"])
    fnlgt: int = Field(..., description="Final sampling weight", examples=[77516])
    education: str = Field(..., description="Highest education level", examples=["Bachelors"])
    education_num: int = Field(..., alias="education-num", description="Numerical education level", examples=[13])
    marital_status: str = Field(..., alias="marital-status", description="Marital status", examples=["Never-married"])
    occupation: str = Field(..., description="Occupation title", examples=["Adm-clerical"])
    relationship: str = Field(..., description="Relationship in household", examples=["Not-in-family"])
    race: str = Field(..., description="Race / ethnicity", examples=["White"])
    sex: str = Field(..., description="Biological sex", examples=["Male"])
    capital_gain: int = Field(..., alias="capital-gain", description="Capital gains", examples=[2174])
    capital_loss: int = Field(..., alias="capital-loss", description="Capital losses", examples=[0])
    hours_per_week: int = Field(..., alias="hours-per-week", description="Work hours per week", examples=[40])
    native_country: str = Field(..., alias="native-country", description="Country of origin", examples=["United-States"])

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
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
            },
            "examples": [
                {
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
            ],
        },
    )


@app.get("/")
def read_root() -> Dict[str, str]:
    """
    Root endpoint returning a welcoming greeting.
    """
    return {"greeting": "Welcome to the Census Income Prediction API!"}


@app.post("/predict")
def predict_income(payload: CensusPayload) -> Dict[str, str]:
    """
    Inference endpoint predicting whether annual salary is <=50K or >50K.
    """
    try:
        data_dict = payload.model_dump(by_alias=True)
        input_df = pd.DataFrame([data_dict])

        # Preprocess input matching training feature columns
        X_proc, _, _, _ = process_data(
            input_df,
            categorical_features=CAT_FEATURES,
            training=False,
            encoder=encoder,
            lb=lb,
        )

        preds = inference(model, X_proc)
        prediction_label = lb.inverse_transform(preds)[0]
        return {"prediction": str(prediction_label)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
