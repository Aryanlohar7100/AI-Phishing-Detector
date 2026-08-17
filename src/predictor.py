"""
Real-Time Email Predictor Module for AI Phishing Email Detector (Step 17 Production-Hardened).
Loads saved model and feature extractor artifacts to predict risk scores for new email text with
production-grade input validation, risk tiering, contextual explanations, and actionable recommendations.
"""

import os
import logging
import joblib
import pandas as pd
import numpy as np

from src.preprocessor import TextPreprocessor
from src.feature_extractor import CyberFeatureExtractor

# Configure application logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("PhishingPredictor")

MAX_INPUT_CHAR_LIMIT = 10000


class PhishingPredictor:
    """
    Production-grade inference module that loads saved model and vectorizer artifacts
    to classify raw email strings with input validation, risk tiering, and explanations.
    """

    def __init__(
        self,
        model_path: str = "models/phishing_model_v3.joblib",
        vectorizer_path: str = "models/tfidf_vectorizer_v3.joblib"
    ):
        # Fallback resolution if v3 is not found
        if not os.path.exists(model_path) and os.path.exists("models/phishing_model_v2.joblib"):
            logger.warning("Model v3 not found at %s. Falling back to Model v2.", model_path)
            model_path = "models/phishing_model_v2.joblib"
            vectorizer_path = "models/tfidf_vectorizer_v2.joblib"
        elif not os.path.exists(model_path) and os.path.exists("models/phishing_model.joblib"):
            logger.warning("Model v3/v2 not found. Falling back to Model v1.", model_path)
            model_path = "models/phishing_model.joblib"
            vectorizer_path = "models/tfidf_vectorizer.joblib"

        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.extractor = None
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads saved trained model and vectorizer from disk cleanly."""
        if not os.path.exists(self.model_path) or not os.path.exists(self.vectorizer_path):
            logger.error("Model artifacts missing from disk at %s, %s", self.model_path, self.vectorizer_path)
            raise FileNotFoundError(
                f"Missing saved artifacts at {self.model_path} or {self.vectorizer_path}. "
                "Please ensure model artifacts are generated first."
            )

        try:
            self.model = joblib.load(self.model_path)
            self.extractor = joblib.load(self.vectorizer_path)
            logger.info("Successfully loaded model from %s and vectorizer from %s", self.model_path, self.vectorizer_path)
        except Exception as e:
            logger.error("Failed to load model artifacts: %s", str(e))
            raise RuntimeError(f"Error loading model artifacts: {str(e)}") from e

    def predict(self, raw_email_text: str) -> dict:
        """
        Classifies a raw email string and returns risk assessment metadata.

        Args:
            raw_email_text: Raw message string to evaluate.

        Returns:
            Dictionary containing prediction label, risk score, category, signals, and recommendations.
        """
        try:
            # 1. Production Input Validation
            if not isinstance(raw_email_text, str) or not raw_email_text.strip():
                return {
                    "status": "success",
                    "prediction": "LEGITIMATE",
                    "predicted_class": 0,
                    "risk_score": 0.0,
                    "risk_category": "Low Risk",
                    "was_truncated": False,
                    "recommendation": "No text content detected. Safe message.",
                    "reasons": ["Empty or whitespace message."],
                    "formatted_output": "PREDICTION: LEGITIMATE\nRISK SCORE: 0.00%\nRISK CATEGORY: Low Risk"
                }

            input_text = raw_email_text.strip()
            was_truncated = False
            if len(input_text) > MAX_INPUT_CHAR_LIMIT:
                input_text = input_text[:MAX_INPUT_CHAR_LIMIT]
                was_truncated = True
                logger.info("Input truncated from %d to %d characters for inference safety.", len(raw_email_text), MAX_INPUT_CHAR_LIMIT)

            # 2. Text Preprocessing
            raw_series = pd.Series([input_text])
            cleaned_series = self.preprocessor.transform_series(raw_series)

            # 3. Feature Extraction
            X, heuristics_df = self.extractor.transform(cleaned_series, raw_series)
            h = heuristics_df.iloc[0].to_dict()

            # Handle matrix slicing for backward-compatible models if feature counts differ
            n_expected = self.model.coef_.shape[1]
            if X.shape[1] > n_expected:
                X_eval = X[:, :n_expected]
            else:
                X_eval = X

            # 4. Model Inference
            predicted_class = int(self.model.predict(X_eval)[0])

            if hasattr(self.model, "predict_proba"):
                phishing_probability = float(self.model.predict_proba(X_eval)[0][1])
            else:
                phishing_probability = float(predicted_class)

            risk_score = round(phishing_probability * 100, 2)
            label = "PHISHING" if predicted_class == 1 else "LEGITIMATE"

            # 5. Risk Category Tiering (Presentation Layer)
            if risk_score >= 70.0:
                risk_category = "Critical Risk"
                recommendation = "🚨 Do NOT click links, download attachments, or enter credentials. Report this email to IT security immediately."
            elif risk_score >= 50.0:
                risk_category = "High Risk"
                recommendation = "⚠️ Highly suspicious indicators detected. Verify sender identity via an official channel before acting."
            elif risk_score >= 30.0:
                risk_category = "Suspicious / Review"
                recommendation = "🟡 Message contains moderate risk signals (urgent language or monetary references). Exercise caution."
            else:
                risk_category = "Low Risk"
                recommendation = "✅ Message appears consistent with normal legitimate communication."

            # 6. Contextual Explanation Reasons
            reasons = []
            if h.get("brand_typosquat_similarity", 0) > 0.70:
                reasons.append("Lookalike / typosquatted domain detected matching popular brand name.")
            if h.get("url_obfuscated_protocol", 0) == 1:
                reasons.append("Obfuscated URL or broken protocol tag (e.g. h_t_t_p) detected.")
            if h.get("active_credential_harvest_request", 0) == 1:
                reasons.append("Active credential or password verification request detected.")
            if h.get("urlless_action_threat", 0) == 1:
                reasons.append("Urgent account threat or past due invoice prompt detected in text.")
            if h.get("url_suspicious_tld", 0) == 1:
                reasons.append("Link leads to a high-risk or suspicious top-level domain (.xyz, .top, .info).")
            if h.get("url_is_shortened", 0) == 1:
                reasons.append("Shortened link detected (bit.ly, tinyurl), masking true destination.")
            if h.get("urgency_score", 0) > 0:
                reasons.append(f"Urgent pressure language detected ({int(h['urgency_score'])} urgency keywords found).")
            if h.get("has_currency", 0) == 1:
                reasons.append("Monetary references or financial lure indicators detected.")
            if h.get("caps_ratio", 0) > 0.12:
                reasons.append(f"High uppercase letter ratio ({h['caps_ratio']*100:.1f}% uppercase text).")
            if h.get("legit_otp_notification_pattern", 0) == 1 and h.get("has_url", 0) == 0:
                reasons.append("Passive one-way security code broadcast detected (low link risk).")

            if not reasons:
                reasons.append("No suspicious domain heuristic indicators triggered.")

            return {
                "status": "success",
                "prediction": label,
                "predicted_class": predicted_class,
                "risk_score": risk_score,
                "risk_category": risk_category,
                "was_truncated": was_truncated,
                "recommendation": recommendation,
                "reasons": reasons,
                "formatted_output": f"PREDICTION: {label}\nRISK SCORE: {risk_score:.2f}%\nRISK CATEGORY: {risk_category}"
            }

        except Exception as e:
            logger.error("Prediction pipeline error: %s", str(e), exc_info=True)
            return {
                "status": "error",
                "prediction": "LEGITIMATE",
                "predicted_class": 0,
                "risk_score": 0.0,
                "risk_category": "Low Risk",
                "was_truncated": False,
                "recommendation": "Unable to process message due to a technical evaluation error. Please try again.",
                "reasons": ["Error processing message text."],
                "formatted_output": "PREDICTION: ERROR\nRISK SCORE: 0.00%"
            }


if __name__ == "__main__":
    predictor = PhishingPredictor()

    test_examples = [
        {
            "name": "Suspended Bank Lure",
            "text": "URGENT: Your bank account has been suspended. Click http://fake-bank.com immediately to verify your account."
        },
        {
            "name": "Routine Work Update",
            "text": "Hi team, tomorrow's project meeting has been moved to 3 PM. Please join the meeting on time."
        },
        {
            "name": "Legitimate Bank 2FA Code",
            "text": "Bank 2FA Passcode: 849201 is your one-time passcode for online banking access. Do not share."
        }
    ]

    print("==================== PRODUCTION PREDICTOR TEST ====================\n")
    for ex in test_examples:
        res = predictor.predict(ex["text"])
        print(f"--- {ex['name']} ---")
        print(f"Input: \"{ex['text'][:65]}...\"")
        print(res["formatted_output"])
        print(f"Category:       {res['risk_category']}")
        print(f"Recommendation: {res['recommendation']}")
        print(f"Reasons:        {res['reasons']}")
        print("-" * 60 + "\n")
