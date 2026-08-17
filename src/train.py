"""
Training & Model Evaluation Pipeline for AI Phishing Email Detector.
Trains and compares multiple machine learning classifiers, evaluates metrics,
and persists the best performing model.
"""

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

from src.data_loader import prepare_train_test_splits
from src.preprocessor import TextPreprocessor
from src.feature_extractor import CyberFeatureExtractor


def evaluate_model(model, X_train, y_train, X_test, y_test, model_name: str) -> dict:
    """
    Fits model and calculates Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Risk probability if supported
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        y_proba = 1 / (1 + np.exp(-scores))  # Sigmoid scaling for LinearSVC
    else:
        y_proba = y_pred

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "model_name": model_name,
        "model_object": model,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "predictions": y_pred,
        "probabilities": y_proba
    }

    print(f"\n==================== {model_name} ====================")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print("Confusion Matrix:\n", cm)
    
    return metrics


def train_pipeline(data_path: str = "data/raw/emails.csv", model_dir: str = "models"):
    """
    Runs the complete training and comparison pipeline.
    """
    print("1. Loading and splitting dataset...")
    train_df, test_df = prepare_train_test_splits(file_path=data_path)

    print("\n2. Cleaning email text...")
    preprocessor = TextPreprocessor()
    train_cleaned = preprocessor.transform_series(train_df["text"])
    test_cleaned = preprocessor.transform_series(test_df["text"])

    print("\n3. Extracting features (TF-IDF + Cyber Heuristics)...")
    extractor = CyberFeatureExtractor()
    X_train, _ = extractor.fit_transform(train_cleaned, train_df["text"])
    X_test, _ = extractor.transform(test_cleaned, test_df["text"])

    y_train = train_df["label"].values
    y_test = test_df["label"].values

    print(f"Feature matrix shape: Train={X_train.shape}, Test={X_test.shape}")

    # Models to compare
    models = {
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear Support Vector Machine": LinearSVC(random_state=42, max_iter=2000),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = []
    for name, model in models.items():
        res = evaluate_model(model, X_train, y_train, X_test, y_test, name)
        results.append(res)

    # Sort models by F1-score (or Recall/Precision balance)
    results_df = pd.DataFrame([
        {
            "Model": r["model_name"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1-Score": r["f1"],
            "ROC-AUC": r["roc_auc"]
        }
        for r in results
    ]).sort_values(by="F1-Score", ascending=False)

    print("\n\n==================== MODEL COMPARISON SUMMARY ====================")
    print(results_df.to_string(index=False))

    # Save best model pipeline
    best_model_name = results_df.iloc[0]["Model"]
    best_result = next(r for r in results if r["model_name"] == best_model_name)
    best_model = best_result["model_object"]

    os.makedirs(model_dir, exist_ok=True)
    save_path = os.path.join(model_dir, "phishing_detector.joblib")

    artifact = {
        "preprocessor": preprocessor,
        "feature_extractor": extractor,
        "model": best_model,
        "model_name": best_model_name,
        "metrics": {
            "precision": best_result["precision"],
            "recall": best_result["recall"],
            "f1": best_result["f1"],
            "roc_auc": best_result["roc_auc"]
        }
    }

    joblib.dump(artifact, save_path)
    print(f"\nSaved top model ({best_model_name}) pipeline to {save_path}")

    return artifact, results_df


if __name__ == "__main__":
    train_pipeline()
