"""
Unit tests for TextPreprocessor.
"""

import pytest
from src.preprocessor import TextPreprocessor


def test_preprocessor_html_stripping():
    preprocessor = TextPreprocessor()
    raw = "<html><body><h1>Hello World</h1></body></html>"
    cleaned = preprocessor.clean(raw)
    assert "<html>" not in cleaned
    assert "hello world" in cleaned


def test_preprocessor_special_tokens():
    preprocessor = TextPreprocessor(replace_urls=True, replace_emails=True, replace_currency=True)
    raw = "Pay $50.00 at http://test.com or email help@test.org"
    cleaned = preprocessor.clean(raw)
    assert "[url]" in cleaned
    assert "[email]" in cleaned
    assert "[currency]" in cleaned


def test_preprocessor_empty_input():
    preprocessor = TextPreprocessor()
    assert preprocessor.clean(None) == ""
    assert preprocessor.clean("") == ""
