from pathlib import Path
import json

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from credit_scoring_model import add_engineered_features, load_credit_data

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "best_credit_model.joblib"
MODEL_META_PATH = OUTPUT_DIR / "model_meta.json"

app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")


@app.after_request
def add_cors_headers(response):
    # Allow requests from file:// and localhost pages.
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return response


STATIC_DEFAULTS = {
    "checking_status": "no checking",
    "duration": 24.0,
    "credit_history": "existing paid",
    "purpose": "radio/tv",
    "credit_amount": 3000.0,
    "savings_status": "<100",
    "employment": "1<=X<4",
    "installment_commitment": 2.0,
    "personal_status": "male single",
    "other_parties": "none",
    "residence_since": 2.0,
    "property_magnitude": "real estate",
    "age": 35.0,
    "other_payment_plans": "none",
    "housing": "own",
    "existing_credits": 1.0,
    "job": "skilled",
    "num_dependents": 1.0,
    "own_telephone": "none",
    "foreign_worker": "yes",
}

STATIC_OPTIONS = {
    "checking_status": ["<0", "0<=X<200", ">=200", "no checking"],
    "credit_history": [
        "no credits/all paid",
        "all paid",
        "existing paid",
        "delayed previously",
        "critical/other existing credit",
    ],
    "purpose": [
        "new car",
        "used car",
        "furniture/equipment",
        "radio/tv",
        "domestic appliance",
        "repairs",
        "education",
        "vacation",
        "retraining",
        "business",
        "other",
    ],
    "savings_status": ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"],
    "employment": ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
    "personal_status": [
        "male div/sep",
        "female div/dep/mar",
        "male single",
        "male mar/wid",
        "female single",
    ],
    "other_parties": ["none", "co applicant", "guarantor"],
    "property_magnitude": ["real estate", "life insurance", "car", "no known property"],
    "other_payment_plans": ["bank", "stores", "none"],
    "housing": ["rent", "own", "for free"],
    "job": ["unemp/unskilled non res", "unskilled resident", "skilled", "high qualif/self emp/mgmt"],
    "own_telephone": ["none", "yes"],
    "foreign_worker": ["yes", "no"],
}


def _build_static_defaults_and_options():
    return STATIC_DEFAULTS.copy(), STATIC_OPTIONS.copy(), list(STATIC_DEFAULTS.keys())


def _build_defaults_and_options():
    try:
        x_raw, _ = load_credit_data()
        x_raw = x_raw.copy()
    except Exception:
        return _build_static_defaults_and_options()

    defaults = {}
    options = {}
    for col in x_raw.columns:
        if pd.api.types.is_numeric_dtype(x_raw[col]):
            defaults[col] = float(x_raw[col].median())
        else:
            defaults[col] = str(x_raw[col].mode().iloc[0])
            options[col] = sorted([str(v) for v in x_raw[col].dropna().unique().tolist()])

    return defaults, options, list(x_raw.columns)


DEFAULTS, OPTIONS, RAW_COLUMNS = _build_defaults_and_options()

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Run `python credit_scoring_model.py` first."
    )

MODEL = joblib.load(MODEL_PATH)
if MODEL_META_PATH.exists():
    with MODEL_META_PATH.open("r", encoding="utf-8") as f:
        model_meta = json.load(f)
    DECISION_THRESHOLD = float(model_meta.get("decision_threshold", 0.5))
else:
    DECISION_THRESHOLD = 0.5


@app.get("/")
@app.get("/preview.html")
def preview_page():
    return send_from_directory(BASE_DIR, "preview_clean.html")


@app.get("/preview_clean.html")
def preview_clean_page():
    return send_from_directory(BASE_DIR, "preview_clean.html")


@app.get("/outputs/<path:filename>")
def output_files(filename):
    return send_from_directory(OUTPUT_DIR, filename)


@app.get("/meta")
def meta():
    return jsonify(
        {
            "defaults": DEFAULTS,
            "options": OPTIONS,
            "decision_threshold": DECISION_THRESHOLD,
        }
    )


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return ("", 204)

    payload = request.get_json(silent=True) or {}

    row = {col: DEFAULTS[col] for col in RAW_COLUMNS}
    for key, value in payload.items():
        if key not in row:
            continue
        row[key] = value

    # Force numeric columns to numeric types.
    for col in RAW_COLUMNS:
        if isinstance(DEFAULTS[col], float):
            row[col] = float(row[col])

    x_input = pd.DataFrame([row], columns=RAW_COLUMNS)
    x_input = add_engineered_features(x_input)

    prob_good = float(MODEL.predict_proba(x_input)[0, 1])
    pred_good = int(prob_good >= DECISION_THRESHOLD)
    label = "Good Borrower" if pred_good == 1 else "Risky Borrower"

    return jsonify(
        {
            "prediction": pred_good,
            "label": label,
            "probability_good": prob_good,
            "probability_risky": 1.0 - prob_good,
            "decision_threshold": DECISION_THRESHOLD,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)
