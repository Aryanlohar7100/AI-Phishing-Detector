"""
Text Preprocessor Module for AI Phishing Email Detector.
Normalizes text, strips HTML tags, and replaces key indicators (URLs, Emails, Currency, Numbers)
with unified tokens.
"""

import re
import html


class TextPreprocessor:
    """
    Cleans and normalizes email text for machine learning models.
    """
    
    # Regex Patterns
    URL_PATTERN = re.compile(r'https?:?//[^\s<>"]+|www\.[^\s<>"]+', re.IGNORECASE)
    EMAIL_PATTERN = re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', re.IGNORECASE)
    CURRENCY_PATTERN = re.compile(r'[\$\&pound;\&euro;¥₹]\s?\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:,\d{3})*(?:\.\d+)?\s?(?:dollars|usd|eur|gbp)', re.IGNORECASE)
    NUMBER_PATTERN = re.compile(r'\b\d+\b')
    HTML_TAG_PATTERN = re.compile(r'<[^>]+>')
    EXTRA_WHITESPACE_PATTERN = re.compile(r'\s+')

    def __init__(
        self,
        replace_urls: bool = True,
        replace_emails: bool = True,
        replace_currency: bool = True,
        replace_numbers: bool = False,
        lowercase: bool = True
    ):
        self.replace_urls = replace_urls
        self.replace_emails = replace_emails
        self.replace_currency = replace_currency
        self.replace_numbers = replace_numbers
        self.lowercase = lowercase

    def clean(self, text: str) -> str:
        """
        Cleans a single string input.
        
        Args:
            text: Raw email body text.
            
        Returns:
            Cleaned and normalized text string.
        """
        if not isinstance(text, str):
            return ""

        # 1. Unescape HTML entities (e.g. &amp; -> &, &lt; -> <)
        cleaned = html.unescape(text)

        # 2. Strip HTML tags
        cleaned = self.HTML_TAG_PATTERN.sub(' ', cleaned)

        # 3. Replace URLs if enabled
        if self.replace_urls:
            cleaned = self.URL_PATTERN.sub(' [URL] ', cleaned)

        # 4. Replace Email Addresses if enabled
        if self.replace_emails:
            cleaned = self.EMAIL_PATTERN.sub(' [EMAIL] ', cleaned)

        # 5. Replace Currency / Money amounts if enabled
        if self.replace_currency:
            cleaned = self.CURRENCY_PATTERN.sub(' [CURRENCY] ', cleaned)

        # 6. Replace Numbers if enabled
        if self.replace_numbers:
            cleaned = self.NUMBER_PATTERN.sub(' [NUMBER] ', cleaned)

        # 7. Convert to lowercase if enabled
        if self.lowercase:
            cleaned = cleaned.lower()

        # 8. Collapse whitespace
        cleaned = self.EXTRA_WHITESPACE_PATTERN.sub(' ', cleaned).strip()

        return cleaned

    def transform_series(self, series):
        """
        Applies cleaning to a pandas Series of text documents.
        """
        return series.apply(self.clean)


if __name__ == "__main__":
    # Self-test / Demo
    sample_raw = """
    <html><body>
    URGENT: Pay your unpaid bill of $499.00 at http://paypa1-security.com! 
    Contact support@bank.com immediately or call 18005550199.
    </body></html>
    """
    preprocessor = TextPreprocessor()
    result = preprocessor.clean(sample_raw)
    print("Original:\n", sample_raw.strip())
    print("\nCleaned:\n", result)
