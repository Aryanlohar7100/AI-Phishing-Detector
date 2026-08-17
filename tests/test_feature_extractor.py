"""
Unit tests for CyberFeatureExtractor.
"""

import pandas as pd
from src.feature_extractor import CyberFeatureExtractor
from src.preprocessor import TextPreprocessor


def test_feature_extractor_shapes():
    raw_texts = pd.Series([
        "URGENT: Click http://phish.com to save your $500 balance!",
        "Regular team sync at 2 PM today."
    ])

    preprocessor = TextPreprocessor()
    cleaned_texts = preprocessor.transform_series(raw_texts)

    extractor = CyberFeatureExtractor(max_tfidf_features=50)
    X, h_df = extractor.fit_transform(cleaned_texts, raw_texts)

    assert X.shape[0] == 2
    assert "urgency_score" in h_df.columns
    assert "has_url" in h_df.columns
    assert h_df.iloc[0]["has_url"] == 1
    assert h_df.iloc[0]["urgency_score"] > 0
    assert h_df.iloc[1]["has_url"] == 0


def test_heuristic_urgency_counter():
    extractor = CyberFeatureExtractor()
    raw = pd.Series(["URGENT action required immediately to unlock account"])
    h_df = extractor.extract_heuristic_features(raw)
    assert h_df.iloc[0]["urgency_score"] >= 3
