"""Train, evaluate, and save predictive-maintenance classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

DATA_PATH = Path("sensor_data.csv")
MODEL_DIR = Path("models")
SENSOR_COLUMNS = [
    "temperature_C",
    "vibration_mms",
    "pressure_bar",
    "rotational_speed_rpm",
    "operating_hours",
]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add rolling sensor summaries and operational interaction features."""
    required = {"machine_id", *SENSOR_COLUMNS}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    result = data.copy()
    if "timestamp" in result:
        result = result.sort_values(["machine_id", "timestamp"], kind="stable")
    for column in ("temperature_C", "vibration_mms", "pressure_bar"):
        grouped = result.groupby("machine_id", sort=False)[column]
        result[f"{column}_rolling_mean"] = grouped.transform(
            lambda values: values.rolling(window=5, min_periods=1).mean()
        )
        result[f"{column}_rolling_std"] = grouped.transform(
            lambda values: values.rolling(window=5, min_periods=1).std().fillna(0)
        )
    result["power_index"] = (
        result["rotational_speed_rpm"] * result["pressure_bar"]
    )
    result["thermal_stress"] = result["temperature_C"] * result["operating_hours"]
    return result


def build_pipeline(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    """Build a preprocessing and classification pipeline."""
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "outlier_transformer",
                QuantileTransformer(
                    n_quantiles=1_000,
                    output_distribution="normal",
                    random_state=42,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessing), ("classifier", LogisticRegression())])


def _feature_importances(pipeline: Pipeline) -> dict[str, float]:
    classifier = pipeline.named_steps["classifier"]
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
    else:
        values = np.abs(classifier.coef_[0])
    aggregated: dict[str, float] = {}
    for name, value in zip(names, values):
        feature = name.split("__", 1)[-1]
        feature = next(
            (
                sensor
                for sensor in SENSOR_COLUMNS
                if feature == sensor or feature.startswith(f"{sensor}_rolling_")
            ),
            "machine_id" if feature.startswith("machine_id_") else feature,
        )
        aggregated[feature] = aggregated.get(feature, 0.0) + float(value)
    return dict(sorted(aggregated.items(), key=lambda item: item[1], reverse=True))


def train_and_evaluate(
    data_path: Path = DATA_PATH, model_dir: Path = MODEL_DIR
) -> dict[str, Any]:
    """Fit candidate models, compare holdout and cross-validation metrics, and save outputs."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} not found. Run `python data_generator.py` first."
        )
    raw_data = pd.read_csv(data_path)
    if "failure" not in raw_data:
        raise ValueError("The input data must include the target column 'failure'.")
    data = engineer_features(raw_data)
    excluded = {"failure", "timestamp"}
    feature_columns = [column for column in data.columns if column not in excluded]
    categorical_features = ["machine_id"]
    numeric_features = [name for name in feature_columns if name not in categorical_features]
    X = data[feature_columns]
    y = data["failure"].astype(int)
    if y.nunique() != 2 or y.value_counts().min() < 5:
        raise ValueError("Training requires at least five examples of each failure class.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    candidates = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1_000,
            solver="liblinear",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comparison: dict[str, dict[str, float]] = {}
    holdout_pipelines: dict[str, Pipeline] = {}
    holdout_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name, classifier in candidates.items():
        pipeline = build_pipeline(numeric_features, categorical_features)
        pipeline.set_params(classifier=classifier)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="f1")
        fit_params = {}
        if name == "Gradient Boosting":
            class_counts = y_train.value_counts()
            sample_weights = y_train.map(
                {label: len(y_train) / (2 * count) for label, count in class_counts.items()}
            )
            fit_params["classifier__sample_weight"] = sample_weights
        pipeline.fit(X_train, y_train, **fit_params)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        comparison[name] = {
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "cv_f1_mean": float(cv_scores.mean()),
            "cv_f1_std": float(cv_scores.std()),
        }
        holdout_pipelines[name] = pipeline
        holdout_scores[name] = (probabilities, predictions)

    best_name = max(
        comparison,
        key=lambda name: (comparison[name]["f1"], comparison[name]["recall"]),
    )
    best_pipeline = holdout_pipelines[best_name]
    probabilities, predictions = holdout_scores[best_name]
    best_metrics = comparison[best_name]
    model_dir.mkdir(parents=True, exist_ok=True)
    final_pipeline = build_pipeline(numeric_features, categorical_features)
    final_pipeline.set_params(classifier=candidates[best_name])
    final_fit_params = {}
    if best_name == "Gradient Boosting":
        counts = y.value_counts()
        final_fit_params["classifier__sample_weight"] = y.map(
            {label: len(y) / (2 * count) for label, count in counts.items()}
        )
    final_pipeline.fit(X, y, **final_fit_params)
    joblib.dump(
        {
            "pipeline": final_pipeline,
            "feature_columns": feature_columns,
            "model_name": best_name,
            "risk_threshold": 0.5,
        },
        model_dir / "predictive_maintenance_model.joblib",
    )

    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
    metrics = {
        "best_model": best_name,
        "selected_metrics": best_metrics,
        "comparison": comparison,
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "roc_curve": {
            "false_positive_rate": false_positive_rate.tolist(),
            "true_positive_rate": true_positive_rate.tolist(),
        },
        "feature_importances": _feature_importances(final_pipeline),
        "feature_columns": feature_columns,
    }
    with (model_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    print(f"Best model: {best_name}")
    print(json.dumps(comparison, indent=2))
    print(f"Saved model and metrics to {model_dir}")
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
