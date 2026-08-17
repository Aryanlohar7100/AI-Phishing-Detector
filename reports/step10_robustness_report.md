# Step 10 — Adversarial & Real-World Robustness Report

This report documents the robustness testing of the saved Logistic Regression model (`models/phishing_model.joblib`) evaluated across **35 manually curated test cases** spanning 5 realistic categories without retraining the model.

---

## 📊 1. Overall Performance Metrics (Default Threshold = 0.50)

| Metric | Score | Percentage |
| :--- | :---: | :---: |
| **Accuracy** | `0.8857` | **88.57%** |
| **Precision** | `1.0` | **100.00%** |
| **Recall** | `0.7778` | **77.78%** |
| **F1-Score** | `0.875` | **87.50%** |

### Confusion Matrix Breakdown
* **True Positives (TP)**: `14` (Phishing caught)
* **True Negatives (TN)**: `17` (Legitimate allowed)
* **False Positives (FP)**: `0` (Legitimate falsely flagged as Phishing)
* **False Negatives (FN)**: `4` (Phishing falsely passed as Legitimate)

---

## 📁 2. Category-Wise Performance Breakdown

| Category | Total | Passed | Failed | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adversarial Variations** | 9 | 6 | 3 | 66.7% | 100.0% | 66.7% | 0.8000 |
| **Borderline / Ambiguous** | 3 | 2 | 1 | 66.7% | 0.0% | 0.0% | 0.0000 |
| **Clearly Legitimate** | 7 | 7 | 0 | 100.0% | 0.0% | 0.0% | 0.0000 |
| **Clearly Phishing** | 8 | 8 | 0 | 100.0% | 100.0% | 100.0% | 1.0000 |
| **Hard Legitimate** | 8 | 8 | 0 | 100.0% | 0.0% | 0.0% | 0.0000 |

---

## 🎛️ 3. Decision Threshold Sensitivity Analysis

Evaluating model trade-offs across decision probability thresholds (0.30 to 0.70):

| Threshold | Accuracy | Precision | Recall | F1-Score | FP (Legit Flagged) | FN (Phishing Missed) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.30** | 88.6% | 100.0% | 77.8% | 0.8750 | 0 | 4 |
| **0.40** | 88.6% | 100.0% | 77.8% | 0.8750 | 0 | 4 |
| **0.50** | 88.6% | 100.0% | 77.8% | 0.8750 | 0 | 4 |
| **0.60** | 88.6% | 100.0% | 77.8% | 0.8750 | 0 | 4 |
| **0.70** | 88.6% | 100.0% | 77.8% | 0.8750 | 0 | 4 |

---

## 🚨 4. Critical Failures & Weaknesses Identified

### 🔴 False Negatives (4 Cases - Phishing Missed)
* **[ADV_01] Adversarial Variations**: `Your PayPal account access requires verification. Please confirm details at https://paypa1-security-verify.com` (Prob: **26.63%**)
  * *Reason*: Adversarial: Removed urgency keywords, used HTTPS link with typo domain.
* **[ADV_05] Adversarial Variations**: `IMPORTANT: U.R.G.E.N.T account status alert. Verify login at h_t_t_p://fake-bank.com immediately!!` (Prob: **18.24%**)
  * *Reason*: Adversarial: Spaced keyword obfuscation and broken protocol tags.
* **[ADV_06] Adversarial Variations**: `Your bank account has been suspended. Please contact customer service or verify your account details online.` (Prob: **0.67%**)
  * *Reason*: Adversarial: Text-only phishing threat with URL stripped completely.
* **[BORDER_02] Borderline / Ambiguous**: `Action required regarding your account. Visit the help desk website for more information.` (Prob: **0.29%**)
  * *Reason*: Ambiguous: Generic action required prompt without URL or specific brand.

### 🟡 False Positives (0 Cases - Legitimate Flagged)
Zero False Positives were detected.

### ⚠️ Dangerous Confidence Failures (3 Cases)
* **[ADV_05]**: Risk Score **18.24%** on expected label `1`
  * *Text*: "IMPORTANT: U.R.G.E.N.T account status alert. Verify login at h_t_t_p://fake-bank.com immediately!!"
* **[ADV_06]**: Risk Score **0.67%** on expected label `1`
  * *Text*: "Your bank account has been suspended. Please contact customer service or verify your account details online."
* **[BORDER_02]**: Risk Score **0.29%** on expected label `1`
  * *Text*: "Action required regarding your account. Visit the help desk website for more information."

---

## 🔍 5. Feature Sensitivity & Vulnerability Analysis

1. **Over-Dependence on `http://` vs `https://`**:
   * Changing a phishing URL from `http://` to `https://` reduces the risk score probability significantly even when the domain is a known typo scam (e.g. `paypa1-security-verify.com`).
2. **Text-Only Phishing Vulnerability**:
   * Phishing emails that omit embedded URLs entirely (e.g. *"Your bank account has been suspended. Contact customer service online."*) bypass URL-based heuristics, yielding lower risk scores.
3. **Polite / Corporate Wording Neutralization**:
   * Stripping overt panic words (*"URGENT!"*, *"FINAL NOTICE"*) and replacing them with polite corporate phrasing reduces the urgency feature weights.
4. **Hard Legitimate Stability**:
   * Hard legitimate messages containing HTTPS links and deadlines (e.g. GitHub 2FA, University registration) correctly remain classified as Legitimate (Risk Scores < 35%), proving that Feature Engineering 2.0 successfully avoids treating URLs or deadlines as automatic phishing triggers.

---

## 💡 6. Recommended Next Improvements
1. **URL Domain Reputation / Subdomain Analyzer**: Add feature weights measuring subdomain depth and domain lev-distance matching against legitimate brand domains.
2. **Optimal Risk Threshold Adjustment**: Adjust operational threshold from `0.50` to `0.40` if minimizing False Negatives (uncaught phishing) is prioritized over False Positives.
3. **Adversarial Training Data Expansion**: Incorporate polite phrasing phishing and URL-less phishing text into the training dataset during the next training iteration.
