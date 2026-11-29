from pathlib import Path
from starter.ml.data import process_data
from starter.ml.model import compute_model_metrics, inference


def compute_slice_metrics(
    df,
    slice_feature,
    model,
    encoder,
    lb,
    categorical_features,
    label="salary",
    output_filepath=None,
):
    """
    Computes performance metrics when the value of a given categorical feature
    is held fixed (slices of data).

    Inputs
    ------
    df : pd.DataFrame
        Dataframe containing features and label.
    slice_feature : str
        Categorical feature to slice on (e.g., 'education').
    model : object
        Trained machine learning model.
    encoder : OneHotEncoder
        Fitted categorical encoder.
    lb : LabelBinarizer
        Fitted label binarizer.
    categorical_features : list[str]
        List of categorical column names.
    label : str
        Target column name.
    output_filepath : str or Path, optional
        File path to save the slice metrics table.

    Returns
    -------
    slice_results : list[dict]
        List of dictionaries with slice value and metrics.
    """
    slice_results = []
    lines = []
    header = (
        f"Performance Slices for Feature: {slice_feature}\n"
        f"{'Value':<30} | {'Count':<8} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}\n"
        f"{'-'*76}"
    )
    lines.append(header)
    print(header)

    unique_vals = sorted(df[slice_feature].dropna().unique())
    for val in unique_vals:
        slice_df = df[df[slice_feature] == val]
        n_samples = len(slice_df)

        X_slice, y_slice, _, _ = process_data(
            slice_df,
            categorical_features=categorical_features,
            label=label,
            training=False,
            encoder=encoder,
            lb=lb,
        )

        preds = inference(model, X_slice)
        precision, recall, f1 = compute_model_metrics(y_slice, preds)

        result_row = {
            "feature": slice_feature,
            "value": str(val),
            "count": n_samples,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        slice_results.append(result_row)

        row_str = f"{str(val):<30} | {n_samples:<8} | {precision:<10.4f} | {recall:<10.4f} | {f1:<10.4f}"
        lines.append(row_str)
        print(row_str)

    if output_filepath:
        out_path = Path(output_filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")

    return slice_results
