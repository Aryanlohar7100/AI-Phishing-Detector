"""
Unit tests for PhishingPredictor inference engine.
"""

from src.predict import PhishingPredictor


def test_predictor_phishing():
    predictor = PhishingPredictor()
    phishing_email = (
        "URGENT: Your PayPal account has been suspended! Please click http://paypa1-verify-security.com "
        "to verify your identity within 24 hours."
    )
    result = predictor.predict(phishing_email)
    
    assert "prediction" in result
    assert result["prediction"] == "Phishing"
    assert result["is_phishing"] is True
    assert result["risk_score"] > 50.0
    assert result["risk_level"] in ["HIGH RISK", "MEDIUM RISK"]


def test_predictor_legitimate():
    predictor = PhishingPredictor()
    legit_email = (
        "Hi team, please find attached the quarterly project status report for Q3. "
        "Let me know if you have any questions before our meeting tomorrow."
    )
    result = predictor.predict(legit_email)
    
    assert "prediction" in result
    assert result["prediction"] == "Legitimate"
    assert result["is_phishing"] is False
    assert result["risk_score"] < 50.0
