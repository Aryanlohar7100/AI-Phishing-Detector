"""
Prediction & Inference Engine for AI Phishing Email Detector.
Provides clean risk scoring (0-100%) and initial explanation triggers for raw email strings.
"""

import os
import joblib
import numpy as np
import pandas as pd

from src.preprocessor import TextPreprocessor
from src.feature_extractor import CyberFeatureExtractor
from src.train import train_pipeline


class PhishingPredictor:
    """
    Inference pipeline for classifying emails and generating risk scores.
    """

    def __init__(self, model_path: str = "models/phishing_detector.joblib"):
        self.model_path = model_path
        self.preprocessor = None
        self.feature_extractor = None
        self.model = None
        self.model_name = ""
        self._load_or_train_model()

    def _load_or_train_model(self):
        """Loads saved joblib artifact or runs training pipeline if missing."""
        if os.path.exists(self.model_path):
            print(f"Loading trained model pipeline from {self.model_path}...")
            artifact = joblib.load(self.model_path)
            self.preprocessor = artifact["preprocessor"]
            self.feature_extractor = artifact["feature_extractor"]
            self.model = artifact["model"]
            self.model_name = artifact.get("model_name", "Classifier")
        else:
            print("No existing model found. Running training pipeline to build model...")
            artifact, _ = train_pipeline(model_dir=os.path.dirname(self.model_path) or "models")
            self.preprocessor = artifact["preprocessor"]
            self.feature_extractor = artifact["feature_extractor"]
            self.model = artifact["model"]
            self.model_name = artifact["model_name"]

    def predict(self, raw_email_text: str) -> dict:
        """
        Predicts whether an email is phishing or legitimate, returning a risk score and trigger analysis.
        
        Args:
            raw_email_text: Raw string body of email.
            
        Returns:
            Dictionary containing prediction status, risk_score (0-100%), risk_level, and detected heuristics.
        """
        if not raw_email_text or not raw_email_text.strip():
            return {
                "error": "Empty text provided.",
                "is_phishing": False,
                "risk_score": 0.0,
                "risk_level": "UNKNOWN"
            }

        raw_series = pd.Series([raw_email_text])
        cleaned_series = self.preprocessor.transform_series(raw_series)

        # Feature Extraction
        X, h_df = self.feature_extractor.transform(cleaned_series, raw_series)
        heuristic = h_df.iloc[0].to_dict()

        # Class Prediction
        prediction_class = int(self.model.predict(X)[0])

        # Risk Probability Calculation
        if hasattr(self.model, "predict_proba"):
            probability = float(self.model.predict_proba(X)[0][1])
        elif hasattr(self.model, "decision_function"):
            score = float(self.model.decision_function(X)[0])
            probability = float(1 / (1 + np.exp(-score)))
        else:
            probability = float(prediction_class)

        risk_score = round(probability * 100, 2)

        # Determine Risk Category
        if risk_score >= 70.0:
            risk_level = "HIGH RISK"
        elif risk_score >= 40.0:
            risk_level = "MEDIUM RISK"
        else:
            risk_level = "LOW RISK"

        # Generate Trigger Explanations
        triggers = []
        if heuristic["urgency_score"] > 0:
            triggers.append(f"Contains {heuristic['urgency_score']} high-pressure/urgency keywords.")
        if heuristic["has_url"] == 1:
            triggers.append(f"Embedded links detected (Total links: {heuristic['url_count']}).")
        if heuristic["caps_ratio"] > 0.12:
            triggers.append(f"High uppercase text ratio ({round(heuristic['caps_ratio']*100, 1)}% ALL-CAPS).")
        if heuristic["has_currency"] == 1:
            triggers.append("Financial / monetary reference detected ($/€/USD).")
        if heuristic["exclamation_count"] >= 2:
            triggers.append(f"Frequent exclamation marks used ({heuristic['exclamation_count']} exclamation points).")

        return {
            "prediction": "Phishing" if prediction_class == 1 else "Legitimate",
            "is_phishing": bool(prediction_class == 1),
            "risk_score": risk_score,
            "risk_level": risk_level,
            "model_used": self.model_name,
            "triggers": triggers if triggers else ["No aggressive heuristic triggers detected."],
            "heuristics": heuristic
        }


if __name__ == "__main__":
    predictor = PhishingPredictor()

    sample_phishing = (
        "URGENT: Your PayPal account has been locked due to suspicious activity. "
        "Click http://paypa1-verify-security.com within 24 hours to prevent account deletion!"
    )
    sample_legit = (
        "Hi team, attached is the Q3 project report. Please review line items before our 10 AM meeting."
    )

    print("\n--- Testing Sample 1 (Phishing Candidate) ---")
    print(predictor.predict(sample_phishing))

    print("\n--- Testing Sample 2 (Legitimate Candidate) ---")
    print(predictor.predict(sample_legit))
