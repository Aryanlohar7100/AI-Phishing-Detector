"""
Feature Extractor Module 4.0 for AI Phishing Email Detector (Step 14).
Combines TF-IDF N-gram text representations with 42 cybersecurity domain heuristics,
including Levenshtein brand similarity, URL lexical signals, passive 2FA/OTP broadcast patterns,
active credential harvest requests, URL-less threat indicators, and contextual interaction evidence.
"""

import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

CREDENTIAL_KEYWORDS = [
    "password", "login", "verify", "verification", "credentials", "otp", "pin",
    "account access", "authentication", "reset password", "confirm identity", "passcode"
]

THREAT_KEYWORDS = [
    "suspended", "blocked", "locked", "disabled", "terminated", "warning",
    "violation", "unauthorized", "immediate action", "restricted", "closure"
]

URGENCY_KEYWORDS = [
    "urgent", "immediately", "immediate", "today", "24 hours", "48 hours",
    "final day", "deadline", "expires", "last chance", "act now", "overdue", "final notice"
]

FINANCIAL_KEYWORDS = [
    "payment", "invoice", "refund", "transaction", "bank", "card", "billing",
    "subscription", "amount", "transfer", "dollar", "fee", "cost", "charge", "balance"
]

REWARD_KEYWORDS = [
    "prize", "reward", "lottery", "bonus", "gift", "free", "congratulations",
    "winner", "claim", "offer", "voucher"
]

BRAND_KEYWORDS = [
    "microsoft", "google", "apple", "paypal", "amazon", "chase", "usps", "dhl",
    "fedex", "netflix", "zoom", "docusign", "dropbox", "sharepoint", "stripe", "uber", "facebook"
]

SUSPICIOUS_URL_KEYWORDS = [
    "login", "verify", "secure", "update", "account", "payment", "refund",
    "support", "bank", "unlock", "claim", "billing", "signin", "auth"
]

SUSPICIOUS_TLDS = [".xyz", ".top", ".online", ".work", ".site", ".club", ".info", ".live", ".ru", ".cn", ".tk"]
SHORTENER_DOMAINS = ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "buff.ly", "ow.ly"]


def levenshtein_similarity(s1: str, s2: str) -> float:
    """Computes normalized Levenshtein similarity between two strings (0.0 to 1.0)."""
    if not s1 or not s2:
        return 0.0
    s1, s2 = s1.lower(), s2.lower()
    if s1 == s2:
        return 1.0
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    dist = dp[m][n]
    max_len = max(m, n)
    return 1.0 - (dist / max_len)


class CyberFeatureExtractor:
    """
    Extracts TF-IDF features along with domain-specific cyber heuristics (Feature Engineering 4.0).
    """

    def __init__(self, max_tfidf_features: int = 1000, ngram_range: tuple = (1, 2)):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_tfidf_features,
            sublinear_tf=True
        )
        self.is_fitted = False

    def extract_heuristic_features(self, raw_text_series: pd.Series) -> pd.DataFrame:
        """
        Computes Feature Engineering 4.0 numerical features.
        """
        heuristics = []

        url_regex = re.compile(r'https?://[^\s<>"]+|www\.[^\s<>"]+|h_t_t_p://[^\s<>"]+|h\.t\.t\.p://[^\s<>"]+', re.IGNORECASE)
        currency_regex = re.compile(r'[\$\£\€\¥\₹]|\b(?:usd|eur|gbp|dollars)\b', re.IGNORECASE)
        ip_url_regex = re.compile(r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', re.IGNORECASE)
        repeated_punct_regex = re.compile(r'!!|\?\?|!\?|\?!', re.IGNORECASE)
        obfuscated_proto_regex = re.compile(r'h_t_t_p|h\.t\.t\.p|u\.r\.g\.e\.n\.t|w\.a\.r\.n\.i\.n\.g|a\.c\.t\.i\.o\.n', re.IGNORECASE)
        digit_subst_domain_regex = re.compile(r'[a-z]*[0134578][a-z]*\.(com|net|org|info|xyz|top)', re.IGNORECASE)

        # Feature Engineering 4.0 Context Patterns
        passive_otp_regex = re.compile(r'code is \d{4,8}|verification code is|one-time (password|passcode|code) is|security (pin|code|passcode) is|do not share|your otp is|single-use (authentication |security )?code', re.IGNORECASE)
        active_harvest_regex = re.compile(r'verify your (password|credentials|account|identity)|re-enter (your )?credentials|submit (updated )?bank|confirm your (pin|password)|enter your (otp|code) at|log in to (restore|verify)|process wire payment|re-authenticate at', re.IGNORECASE)
        urlless_threat_regex = re.compile(r'action required regarding|account (suspended|restricted)|unpaid (vendor )?invoice|subscription has expired|vpn connection credentials|direct deposit routing error|past due balance', re.IGNORECASE)

        urlless_phish_patterns = [
            "bank account has been suspended",
            "contact customer service",
            "verify your account details online",
            "action required regarding your account",
            "direct deposit routing error",
            "account status has been updated",
            "security review required",
            "confirm your identity"
        ]

        for text in raw_text_series:
            if not isinstance(text, str):
                text = ""

            text_len = max(len(text), 1)
            lower_text = text.lower()
            words = lower_text.split()
            word_count = max(len(words), 1)

            # 1. TEXT STYLE FEATURES
            caps_count = sum(1 for c in text if c.isupper())
            caps_ratio = caps_count / text_len
            digit_count = sum(1 for c in text if c.isdigit())
            digit_ratio = digit_count / text_len
            exclamation_count = text.count('!')
            question_count = text.count('?')
            repeated_punct_count = len(repeated_punct_regex.findall(text))
            avg_word_len = text_len / word_count

            # 2. URL FEATURES
            urls = url_regex.findall(text)
            url_count = len(urls)
            has_url = 1 if url_count > 0 else 0

            avg_url_len = 0.0
            max_url_len = 0
            has_http = 0
            has_https = 0
            url_ip_used = 1 if ip_url_regex.search(text) else 0
            url_suspicious_tld = 0
            url_is_shortened = 0
            max_url_dots = 0
            url_has_at_symbol = 0
            url_suspicious_kw_count = 0
            url_digit_substitutions = 0
            url_excessive_hyphens = 0
            brand_typosquat_similarity = 0.0

            if url_count > 0:
                url_lens = [len(u) for u in urls]
                avg_url_len = float(np.mean(url_lens))
                max_url_len = int(np.max(url_lens))

                for u in urls:
                    u_lower = u.lower()
                    if u_lower.startswith("http://"):
                        has_http = 1
                    if u_lower.startswith("https://"):
                        has_https = 1
                    if "@" in u:
                        url_has_at_symbol = 1

                    dots = u.count(".")
                    if dots > max_url_dots:
                        max_url_dots = dots

                    if "-" in u_lower and u_lower.count("-") >= 2:
                        url_excessive_hyphens = 1

                    if digit_subst_domain_regex.search(u_lower):
                        url_digit_substitutions = 1

                    if any(u_lower.endswith(tld) or (tld + "/") in u_lower for tld in SUSPICIOUS_TLDS):
                        url_suspicious_tld = 1

                    if any(shortener in u_lower for shortener in SHORTENER_DOMAINS):
                        url_is_shortened = 1

                    for skw in SUSPICIOUS_URL_KEYWORDS:
                        if skw in u_lower:
                            url_suspicious_kw_count += 1

                    host_part = u_lower.replace("https://", "").replace("http://", "").split("/")[0]
                    host_tokens = re.split(r'[\.\-\_]', host_part)

                    for b in BRAND_KEYWORDS:
                        for token in host_tokens:
                            if len(token) >= 3 and token != b:
                                sim = levenshtein_similarity(b, token)
                                if sim >= 0.70 and sim > brand_typosquat_similarity:
                                    brand_typosquat_similarity = float(sim)

            # 3. OBFUSCATION & CONTEXT SIGNALS (Feature Engineering 4.0)
            url_obfuscated_protocol = 1 if obfuscated_proto_regex.search(text) else 0
            urlless_phish_signals = sum(1 for pat in urlless_phish_patterns if pat in lower_text)

            legit_otp_notification_pattern = 1 if passive_otp_regex.search(text) else 0
            active_credential_harvest_request = 1 if active_harvest_regex.search(text) else 0
            urlless_action_threat = 1 if (has_url == 0 and urlless_threat_regex.search(text)) else 0
            legit_security_otp_interaction = float(legit_otp_notification_pattern * (1.0 - has_url))

            # 4. KEYWORD DOMAIN COUNTS
            cred_count = sum(lower_text.count(kw) for kw in CREDENTIAL_KEYWORDS)
            threat_count = sum(lower_text.count(kw) for kw in THREAT_KEYWORDS)
            urgency_score = sum(lower_text.count(kw) for kw in URGENCY_KEYWORDS)
            fin_count = sum(lower_text.count(kw) for kw in FINANCIAL_KEYWORDS)
            reward_count = sum(lower_text.count(kw) for kw in REWARD_KEYWORDS)
            brand_count = sum(lower_text.count(kw) for kw in BRAND_KEYWORDS)
            has_currency = 1 if currency_regex.search(text) else 0

            total_suspicious_kws = cred_count + threat_count + urgency_score + fin_count + reward_count
            suspicious_kw_density = total_suspicious_kws / word_count

            # 5. CONTEXTUAL INTERACTION SIGNALS
            interaction_urgency_credential = float(urgency_score * cred_count)
            interaction_threat_credential = float(threat_count * cred_count)
            interaction_financial_sus_url = float(fin_count * (url_suspicious_tld + url_is_shortened + url_suspicious_kw_count))
            interaction_reward_sus_url = float(reward_count * (url_suspicious_tld + url_is_shortened + url_suspicious_kw_count))
            interaction_threat_url = float(threat_count * has_url)
            interaction_brand_typosquat_credential = float(brand_typosquat_similarity * cred_count)
            interaction_urlless_threat = float(urlless_phish_signals * threat_count)

            heuristics.append({
                # Core & URL Features
                "urgency_score": urgency_score,
                "caps_ratio": caps_ratio,
                "exclamation_count": exclamation_count,
                "question_count": question_count,
                "has_url": has_url,
                "url_count": url_count,
                "has_currency": has_currency,
                "avg_url_len": avg_url_len,
                "max_url_len": max_url_len,
                "has_http": has_http,
                "has_https": has_https,
                "url_ip_used": url_ip_used,
                "url_suspicious_tld": url_suspicious_tld,
                "url_is_shortened": url_is_shortened,
                "max_url_dots": max_url_dots,
                "url_has_at_symbol": url_has_at_symbol,
                "url_suspicious_kw_count": url_suspicious_kw_count,

                # Domain Keyword Counts
                "credential_keyword_count": cred_count,
                "threat_keyword_count": threat_count,
                "financial_keyword_count": fin_count,
                "reward_keyword_count": reward_count,
                "brand_mention_count": brand_count,

                # Style & Obfuscation Signals
                "word_count": word_count,
                "char_count": text_len,
                "avg_word_len": avg_word_len,
                "digit_ratio": digit_ratio,
                "repeated_punctuation_count": repeated_punct_count,
                "suspicious_keyword_density": suspicious_kw_density,
                "url_obfuscated_protocol": url_obfuscated_protocol,
                "urlless_phish_signals": urlless_phish_signals,
                "url_digit_substitutions": url_digit_substitutions,
                "url_excessive_hyphens": url_excessive_hyphens,
                "brand_typosquat_similarity": brand_typosquat_similarity,

                # Interaction Features (3.0)
                "interaction_urgency_credential": interaction_urgency_credential,
                "interaction_threat_credential": interaction_threat_credential,
                "interaction_financial_sus_url": interaction_financial_sus_url,
                "interaction_reward_sus_url": interaction_reward_sus_url,
                "interaction_threat_url": interaction_threat_url,
                "interaction_brand_typosquat_credential": interaction_brand_typosquat_credential,
                "interaction_urlless_threat": interaction_urlless_threat,

                # Feature Engineering 4.0 Additions
                "legit_otp_notification_pattern": legit_otp_notification_pattern,
                "active_credential_harvest_request": active_credential_harvest_request,
                "urlless_action_threat": urlless_action_threat,
                "legit_security_otp_interaction": legit_security_otp_interaction
            })

        return pd.DataFrame(heuristics)

    def fit_transform(self, cleaned_texts: pd.Series, raw_texts: pd.Series):
        """Fits vectorizer on cleaned texts and combines with raw text heuristic features."""
        tfidf_matrix = self.vectorizer.fit_transform(cleaned_texts)
        self.is_fitted = True

        heuristics_df = self.extract_heuristic_features(raw_texts)
        heuristics_matrix = csr_matrix(heuristics_df.values)

        combined_matrix = hstack([tfidf_matrix, heuristics_matrix])
        return combined_matrix, heuristics_df

    def transform(self, cleaned_texts: pd.Series, raw_texts: pd.Series):
        """Transforms new data using fitted vectorizer and combines with raw text heuristic features."""
        if not self.is_fitted:
            raise RuntimeError("CyberFeatureExtractor must be fitted before calling transform().")

        tfidf_matrix = self.vectorizer.transform(cleaned_texts)
        heuristics_df = self.extract_heuristic_features(raw_texts)
        heuristics_matrix = csr_matrix(heuristics_df.values)

        combined_matrix = hstack([tfidf_matrix, heuristics_matrix])
        return combined_matrix, heuristics_df

    def get_feature_names(self) -> list:
        """Returns all feature names (TF-IDF tokens + Feature Engineering 4.0 Heuristics)."""
        tfidf_names = list(self.vectorizer.get_feature_names_out())
        heuristic_names = list(self.extract_heuristic_features(pd.Series(["test"])).columns)
        return tfidf_names + heuristic_names
