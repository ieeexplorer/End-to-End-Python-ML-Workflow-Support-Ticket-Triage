"""
Support Ticket Triage - End-to-End ML Workflow
Enhancements: SMOTE, MLflow tracking, additional validation.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
TARGET_LABELS = ["Low", "Medium", "High"]


@dataclass
class TicketConfig:
    n_samples: int = 1200          # increased for better SMOTE
    test_size: float = 0.20
    random_state: int = RANDOM_STATE
    use_smote: bool = True


from features import SupportTicketFeatureEngineer


def generate_synthetic_support_tickets(
    n_samples: int = 1200,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    random.seed(random_state)
    np.random.seed(random_state)

    categories = ["Access", "Network", "Hardware", "Software", "Security", "Billing"]
    products = ["Office365", "VPN", "Laptop", "ERP", "Payroll", "CRM", "WiFi", "SSO"]
    channels = ["Email", "Phone", "Portal", "Chat"]
    customer_tiers = ["Standard", "Gold", "Platinum"]

    urgency_phrases = {
        "High": [
            "production outage", "system down", "security breach suspected",
            "critical outage", "server unreachable", "urgent compliance issue",
            "multi user issue", "service unavailable", "payment processing blocked",
        ],
        "Medium": [
            "slow performance", "intermittent login issue", "report failing",
            "error code appears", "workflow delayed", "access request pending",
            "single team affected", "degraded service", "application crash sometimes",
        ],
        "Low": [
            "password reset for one user", "feature request", "cosmetic bug",
            "general question", "training request", "license clarification",
            "how to update profile", "small display issue", "new starter setup next week",
        ],
    }

    category_bias = {
        "Security": {"High": 0.55, "Medium": 0.30, "Low": 0.15},
        "Network": {"High": 0.50, "Medium": 0.35, "Low": 0.15},
        "Billing": {"High": 0.10, "Medium": 0.35, "Low": 0.55},
        "Access": {"High": 0.15, "Medium": 0.45, "Low": 0.40},
        "Hardware": {"High": 0.20, "Medium": 0.50, "Low": 0.30},
        "Software": {"High": 0.20, "Medium": 0.50, "Low": 0.30},
    }

    prefixes = ["User reports", "Customer says", "Service desk logged", "Manager reports", "Alert indicates", "Support team noted"]
    suffixes = ["please investigate", "needs update", "seen since this morning", "impacting deadline", "requires follow up", "temporary workaround failed"]

    def weighted_choice(weight_map: Dict[str, float]) -> str:
        return random.choices(list(weight_map.keys()), list(weight_map.values()), k=1)[0]

    rows = []
    for idx in range(n_samples):
        category = random.choice(categories)
        product = random.choice(products)
        channel = random.choices(channels, weights=[0.35, 0.20, 0.30, 0.15], k=1)[0]
        customer_tier = random.choices(customer_tiers, weights=[0.65, 0.25, 0.10], k=1)[0]

        priority = weighted_choice(category_bias[category])

        if customer_tier == "Platinum" and random.random() < 0.25:
            priority = random.choices(TARGET_LABELS, weights=[0.10, 0.45, 0.45], k=1)[0]

        ticket_text = f"{random.choice(prefixes)} {random.choice(urgency_phrases[priority])} in {product.lower()} for {category.lower()} via {channel.lower()}; {random.choice(suffixes)}."

        if random.random() < 0.05:
            other_label = random.choice([l for l in TARGET_LABELS if l != priority])
            ticket_text += " " + random.choice(urgency_phrases[other_label])

        affected_users = {"High": np.random.randint(20, 200), "Medium": np.random.randint(2, 30), "Low": np.random.randint(1, 5)}[priority]
        sla_hours = {"High": np.random.choice([1, 2, 4]), "Medium": np.random.choice([8, 12, 24]), "Low": np.random.choice([24, 48, 72])}[priority]
        attachment_count = {"High": np.random.randint(1, 4), "Medium": np.random.randint(0, 3), "Low": np.random.randint(0, 2)}[priority]
        has_error_code = int(random.random() < {"High": 0.70, "Medium": 0.40, "Low": 0.05}[priority])

        rows.append({
            "ticket_id": f"TKT-{100000 + idx}",
            "category": category,
            "product": product,
            "channel": channel,
            "customer_tier": customer_tier,
            "ticket_text": ticket_text,
            "affected_users": affected_users,
            "sla_hours": sla_hours,
            "attachment_count": attachment_count,
            "has_error_code": has_error_code,
            "priority": priority,
        })
    return pd.DataFrame(rows)


def validate_dataset(df: pd.DataFrame) -> None:
    required_columns = {"ticket_id", "category", "product", "channel", "customer_tier", "ticket_text",
                        "affected_users", "sla_hours", "attachment_count", "has_error_code", "priority"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Empty dataset")
    if df["priority"].isna().any():
        raise ValueError("Missing target values")
    unexpected = set(df["priority"].unique()) - set(TARGET_LABELS)
    if unexpected:
        raise ValueError(f"Unexpected labels: {sorted(unexpected)}")
    for col in ["affected_users", "sla_hours", "attachment_count", "has_error_code"]:
        if (df[col] < 0).any():
            raise ValueError(f"Negative values in {col}")
    if df["ticket_text"].astype(str).str.len().eq(0).any():
        raise ValueError("Empty ticket text")


def build_model_pipeline(use_smote: bool = True):
    text_features = "ticket_text"
    categorical_features = ["category", "product", "channel", "customer_tier"]
    numeric_features = [
        "affected_users", "sla_hours", "attachment_count", "has_error_code",
        "text_length", "urgent_keyword_count", "vip_flag", "impact_density"
    ]

    preprocessor = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=1200, strip_accents="unicode"), text_features),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler(with_mean=False))]), numeric_features),
    ])

    # Base classifier
    classifier = LogisticRegression(max_iter=1500, random_state=RANDOM_STATE)

    if use_smote:
        # ImbPipeline allows SMOTE after preprocessing but before classifier
        full_pipeline = ImbPipeline([
            ("feature_engineering", SupportTicketFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", classifier)
        ])
    else:
        full_pipeline = Pipeline([
            ("feature_engineering", SupportTicketFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

    param_grid = [
        {
            "classifier": [LogisticRegression(max_iter=1500, random_state=RANDOM_STATE)],
            "classifier__C": [0.5, 1.0],
            "classifier__class_weight": [None, "balanced"],
        },
        {
            "classifier": [LinearSVC(random_state=RANDOM_STATE)],
            "classifier__C": [0.5, 1.0],
            "classifier__class_weight": [None, "balanced"],
        }
    ]

    # If SMOTE is used, param keys need 'classifier' inside the ImbPipeline
    # For simplicity, we keep the same param_grid because ImbPipeline still expects 'classifier__*'
    model_search = GridSearchCV(
        estimator=full_pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="precision_weighted",
        n_jobs=1,
        verbose=0
    )
    return model_search


def split_features_target(df):
    X = df.drop(columns=["priority"])
    y = df["priority"]
    return X, y


def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision_weighted": round(precision_score(y_test, preds, average="weighted"), 4),
        "classification_report": classification_report(y_test, preds)
    }


def save_outputs(df, trained_model, metrics, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "synthetic_support_tickets.csv", index=False)
    joblib.dump(trained_model, output_dir / "support_ticket_triage_model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def run_training(config: TicketConfig):
    # Start MLflow run
    mlflow.set_experiment("Support_Ticket_Triage")
    with mlflow.start_run(run_name=f"samples_{config.n_samples}_smote_{config.use_smote}"):
        mlflow.log_params({
            "n_samples": config.n_samples,
            "test_size": config.test_size,
            "random_state": config.random_state,
            "use_smote": config.use_smote
        })

        df = generate_synthetic_support_tickets(n_samples=config.n_samples, random_state=config.random_state)
        validate_dataset(df)

        X, y = split_features_target(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.test_size, stratify=y, random_state=config.random_state
        )

        model = build_model_pipeline(use_smote=config.use_smote)
        model.fit(X_train, y_train)

        metrics = evaluate_model(model, X_test, y_test)

        # Log metrics
        mlflow.log_metrics({"accuracy": metrics["accuracy"], "precision_weighted": metrics["precision_weighted"]})
        mlflow.sklearn.log_model(model, "model")

        output_dir = Path("artifacts")
        save_outputs(df, model, metrics, output_dir)

        print("="*70)
        print("Support Ticket Triage - Training Summary")
        print("="*70)
        print(f"Best estimator: {model.best_estimator_.named_steps['classifier']}")
        print(f"Best params: {model.best_params_}")
        print(f"Accuracy: {metrics['accuracy']}")
        print(f"Weighted precision: {metrics['precision_weighted']}")
        print("-"*70)
        print(metrics["classification_report"])
        print("-"*70)
        print(f"Artifacts saved to {output_dir.resolve()}")
        print(f"MLflow run ID: {mlflow.active_run().info.run_id}")

        return metrics


def predict_examples(model_path: Path):
    model = joblib.load(model_path)
    examples = pd.DataFrame([
        {"ticket_id": "TKT-EX-001", "category": "Security", "product": "SSO", "channel": "Phone",
         "customer_tier": "Platinum", "ticket_text": "Executive users report MFA outage and severe access failure in sso; urgent investigation needed.",
         "affected_users": 75, "sla_hours": 1, "attachment_count": 2, "has_error_code": 1},
        {"ticket_id": "TKT-EX-002", "category": "Billing", "product": "CRM", "channel": "Email",
         "customer_tier": "Standard", "ticket_text": "Customer asks how to update invoice address and requests general guidance.",
         "affected_users": 1, "sla_hours": 48, "attachment_count": 0, "has_error_code": 0},
    ])
    preds = model.predict(examples)
    print("Sample Predictions:")
    for tid, p in zip(examples["ticket_id"], preds):
        print(f"{tid}: {p}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=1200)
    parser.add_argument("--no-smote", action="store_true", help="Disable SMOTE")
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--model-path", type=str, default="artifacts/support_ticket_triage_model.joblib")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.predict_only:
        predict_examples(Path(args.model_path))
        return
    config = TicketConfig(n_samples=args.n_samples, use_smote=not args.no_smote)
    run_training(config)


if __name__ == "__main__":
    main()