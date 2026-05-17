# Credit Scoring Model using Machine Learning

This project predicts whether a borrower is **creditworthy** (`good`) or **risky** (`bad`) using a supervised ML pipeline.

## What this includes

- Data loading from the **German Credit dataset** (OpenML/UCI mirror)
- Preprocessing:
  - Missing-value imputation
  - Categorical encoding (One-Hot Encoding)
  - Feature scaling for numeric columns
- Feature engineering:
  - `amount_per_month`
  - `amount_per_age`
  - `amount_per_existing_credit`
- Model training and comparison:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - Gradient Boosting
- Hyperparameter tuning with `GridSearchCV` + 5-fold stratified CV
- Evaluation metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - ROC-AUC
- Outputs:
  - Best model artifact
  - Full JSON report
  - ROC curve image

## Run locally

```bash
python -m pip install -r requirements.txt
python credit_scoring_model.py
```

## Output files

After running, check:

- `outputs/best_credit_model.joblib`
- `outputs/model_results.json`
- `outputs/roc_curve_best_model.png`

## Colorful HTML preview

To view an interactive dashboard with the latest metrics:

```bash
python -m http.server 8000
```

Then open:

- `http://localhost:8000/preview.html`

## User Input -> Prediction

To let users enter input values and get prediction output:

```bash
python -m pip install -r requirements.txt
python app.py
```

Then open:

- `http://127.0.0.1:5000/preview.html`

Use the **Try Your Own Input (Prediction)** section and click **Predict**.

