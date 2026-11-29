# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
- **Developer / Author**: Alok Yadav
- **Model Date**: November 2026
- **Model Version**: 1.0.0
- **Model Type**: Random Forest Classifier (`sklearn.ensemble.RandomForestClassifier`)
- **Hyperparameters**: `n_estimators=100`, `max_depth=15`, `min_samples_split=5`, `random_state=42`
- **Preprocessing**: Categorical features are encoded using `OneHotEncoder(sparse_output=False, handle_unknown="ignore")`. The target variable `salary` is binarized using `LabelBinarizer` into binary classes (`<=50K` as 0, `>50K` as 1).

## Intended Use
- **Primary Intended Uses**: The model is intended to classify whether an individual's annual compensation exceeds $50,000 USD based on demographic, occupational, and educational profile data.
- **Intended Users**: Data scientists, machine learning engineers, and researchers studying census demographics and income patterns.
- **Out-of-Scope Uses**: This model should not be used as the sole decision-maker for automated hiring, credit underwriting, loan eligibility, or compensation determination.

## Training Data
- **Dataset**: Census Income Dataset (extracted from the 1994 US Census Bureau database, also known as the Adult dataset).
- **Size & Split**: The original dataset contains 32,561 records. 80% of the dataset (26,048 records) was allocated for training using a stratified-compatible pseudo-random split (`test_size=0.20`, `random_state=42`).
- **Features Used**: Continuous features (`age`, `fnlgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`) and categorical features (`workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`).

## Evaluation Data
- **Size & Split**: 20% of the original dataset (6,513 records) held out as an unseen test evaluation set.
- **Preprocessing Pipeline**: Evaluated strictly through the fitted training pipeline without data leakage (`training=False`).

## Metrics
The model was evaluated on the held-out test dataset using standard classification metrics: Precision, Recall, and F1-Score (F-beta with beta=1.0).

- **Overall Test Performance**:
  - **Precision**: 0.7972 (79.72% of predicted high earners actually earn >$50K)
  - **Recall**: 0.5754 (57.54% of actual high earners were successfully retrieved)
  - **F1-Score**: 0.6684

- **Slice Performance Highlights (by `education`)**:
  - High education levels (`Doctorate`, `Prof-school`, `Masters`) showed high precision (>0.81) and recall (>0.86), resulting in strong F1-scores (>0.84).
  - Lower education levels (`10th`, `11th`, `7th-8th`) exhibited lower recall on the high-income class due to data imbalance and fewer positive instances in those categories.
  - Complete performance breakdowns across all 16 unique education slices are documented in `slice_output.txt`.

## Ethical Considerations
- **Demographic Disparities**: The dataset includes sensitive demographic attributes, including `race`, `sex`, and `native-country`. Historical societal inequalities present in 1994 data may cause the model to assign lower probabilities of high income to marginalized groups.
- **Fairness & Bias**: Due to uneven representation in high-income brackets across gender and ethnicity in the training set, model predictions reflect historical biases and should be evaluated with fairness metrics before any downstream application.

## Caveats and Recommendations
- **Temporal Relevance**: The data was collected in 1994. Economic conditions, inflation, educational returns, and occupational distributions have evolved substantially over the past three decades ($50,000 in 1994 represents significantly higher purchasing power today).
- **Class Imbalance**: High earners (`>50K`) comprise approximately 24% of the total dataset, which causes lower recall for smaller demographic slices.
- **Recommendation**: Retrain on contemporary census data with modern wage thresholds before applying in production environments, and calibrate decision thresholds depending on whether precision or recall is prioritized.
