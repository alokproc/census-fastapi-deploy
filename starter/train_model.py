"""
Script to train machine learning model on Census data, evaluate metrics,
save model artifacts, and compute performance on data slices.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    save_model,
    train_model,
)
from starter.ml.slices import compute_slice_metrics


def main():
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "census.csv"
    model_dir = project_root / "model"
    slice_output_path = project_root / "slice_output.txt"

    print(f"Loading data from: {data_path}")
    data = pd.read_csv(data_path)

    # Train / test split (80% train, 20% test)
    train, test = train_test_split(data, test_size=0.20, random_state=42)

    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ]

    print("Processing training data...")
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=cat_features, label="salary", training=True
    )

    print("Training model...")
    model = train_model(X_train, y_train)

    print("Processing test data...")
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=cat_features,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    print("Evaluating model performance on test set...")
    preds = inference(model, X_test)
    precision, recall, fbeta = compute_model_metrics(y_test, preds)

    print("\n--- Test Set Evaluation ---")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {fbeta:.4f}\n")

    print(f"Saving model artifacts to: {model_dir}")
    save_model(model, model_dir / "model.pkl")
    save_model(encoder, model_dir / "encoder.pkl")
    save_model(lb, model_dir / "lb.pkl")

    print("Computing performance on data slices (education)...")
    compute_slice_metrics(
        df=test,
        slice_feature="education",
        model=model,
        encoder=encoder,
        lb=lb,
        categorical_features=cat_features,
        label="salary",
        output_filepath=slice_output_path,
    )
    print(f"Slice performance saved to: {slice_output_path}")


if __name__ == "__main__":
    main()
