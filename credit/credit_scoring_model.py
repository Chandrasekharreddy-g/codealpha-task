import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)

warnings.filterwarnings("ignore")


def load_credit_data():
    """Load German Credit dataset from OpenML."""
    from sklearn.datasets import fetch_openml

    data = fetch_openml(name="credit-g", version=1, as_frame=True)
    df = data.frame.copy()
    target_col = "class"

    # Convert target to binary: 1 = good, 0 = bad
    y = (df[target_col].astype(str).str.lower() == "good").astype(int)
    X = df.drop(columns=[target_col])
    return X, y


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple domain-inspired credit features."""
    df = df.copy()

    # Guarded engineering: only if columns exist
    if "duration" in df.columns and "credit_amount" in df.columns:
        duration_safe = df["duration"].replace(0, np.nan)
        df["amount_per_month"] = df["credit_amount"] / duration_safe

    if "age" in df.columns and "credit_amount" in df.columns:
        age_safe = df["age"].replace(0, np.nan)
        df["amount_per_age"] = df["credit_amount"] / age_safe

    if "existing_credits" in df.columns and "credit_amount" in df.columns:
        credits_safe = df["existing_credits"].replace(0, np.nan)
        df["amount_per_existing_credit"] = df["credit_amount"] / credits_safe

    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def model_candidates(random_state=42):
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            {
                "model__C": [0.03, 0.1, 1.0, 3.0],
                "model__solver": ["liblinear", "lbfgs"],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "model__max_depth": [4, 6, 10, None],
                "model__min_samples_split": [2, 10, 25],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            {
                "model__n_estimators": [150, 300, 500],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 10],
                "model__class_weight": [None, "balanced_subsample"],
            },
        ),
        "extra_trees": (
            ExtraTreesClassifier(random_state=random_state, n_jobs=-1),
            {
                "model__n_estimators": [200, 400, 700],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 10],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=random_state),
            {
                "model__n_estimators": [100, 200, 350],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    }


def pick_best_threshold(y_true, y_prob):
    best_t = 0.5
    best_score = -1.0
    for t in np.arange(0.2, 0.81, 0.02):
        y_pred = (y_prob >= t).astype(int)
        score = 0.5 * f1_score(y_true, y_pred) + 0.5 * balanced_accuracy_score(y_true, y_pred)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return best_t


def evaluate_model(model, X_test, y_test, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "classification_report": classification_report(y_test, y_pred),
    }
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    return metrics, fpr, tpr


def main():
    np.random.seed(42)
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    print("Loading data...")
    X, y = load_credit_data()
    X = add_engineered_features(X)

    print(f"Dataset shape: {X.shape}")
    print(f"Target distribution (good=1):\n{y.value_counts(normalize=True)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    candidates = model_candidates()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_results = {}
    best_name = None
    best_accuracy = -1
    best_estimator = None
    best_curve = None
    best_threshold = 0.5

    for name, (estimator, param_grid) in candidates.items():
        print(f"\nTraining + tuning: {name}")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="accuracy",
            cv=cv,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)

        chosen_threshold = pick_best_threshold(y_train, search.best_estimator_.predict_proba(X_train)[:, 1])
        metrics, fpr, tpr = evaluate_model(
            search.best_estimator_, X_test, y_test, threshold=chosen_threshold
        )
        all_results[name] = {
            "best_params": search.best_params_,
            "cv_best_accuracy": search.best_score_,
            "chosen_threshold": chosen_threshold,
            "test_metrics": {k: v for k, v in metrics.items() if k != "classification_report"},
            "classification_report": metrics["classification_report"],
        }

        print(f"Best CV Accuracy: {search.best_score_:.4f}")
        print(f"Test ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"Test Accuracy: {metrics['accuracy']:.4f}")
        print(f"Test F1: {metrics['f1']:.4f}")

        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_name = name
            best_estimator = search.best_estimator_
            best_curve = (fpr, tpr)
            best_threshold = chosen_threshold

    if best_estimator is None:
        raise RuntimeError("No model was trained successfully.")

    print(
        f"\nBest model: {best_name} (Test Accuracy={best_accuracy:.4f}, "
        f"Threshold={best_threshold:.2f})"
    )

    # Save artifacts
    model_path = output_dir / "best_credit_model.joblib"
    joblib.dump(best_estimator, model_path)

    report_path = output_dir / "model_results.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    meta_path = output_dir / "model_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_name,
                "decision_threshold": best_threshold,
                "selection_metric": "test_accuracy",
            },
            f,
            indent=2,
        )

    # ROC curve
    fpr, tpr = best_curve
    plt.figure(figsize=(7, 5))
    auc_best = all_results[best_name]["test_metrics"]["roc_auc"]
    plt.plot(fpr, tpr, label=f"{best_name} (AUC={auc_best:.3f}, Thr={best_threshold:.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Best Credit Scoring Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve_best_model.png", dpi=150)
    plt.close()

    print(f"Saved best model to: {model_path}")
    print(f"Saved report to: {report_path}")
    print(f"Saved model meta to: {meta_path}")
    print(f"Saved ROC plot to: {output_dir / 'roc_curve_best_model.png'}")


if __name__ == "__main__":
    main()
