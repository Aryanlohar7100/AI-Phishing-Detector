# Step 14 — Feature Engineering 4.0 Proposal

This proposal outlines the minimal, targeted feature additions for **Feature Engineering 4.0** designed specifically to resolve the **9 False Positives** (Legitimate 2FA SMS) and **6 False Negatives** (URL-less Phishing) identified in Step 13.

---

## 🎯 Proposed Feature Engineering 4.0 Additions

| Feature Name | Feature Type | Purpose | Implementation Logic | Expected Benefit | Potential FP / Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `legit_otp_notification_pattern` | Binary (0 or 1) | Detects passive 2FA security code broadcasts without link solicitation | Regex matching passive SMS templates: `code is \d{4,8}`, `verification code is`, `one-time password is`, `security code is`, `do not share`, `your OTP is` | Eliminates False Positives on legitimate 2FA SMS (e.g. Bank 2FA, GitHub 2FA, WhatsApp code) | Low risk if constrained to passive broadcast phrasing. |
| `active_credential_harvest_request` | Count / Binary | Detects active solicitation of credentials, passwords, or payment routing | Regex matching action phrases: `verify your password`, `re-enter credentials`, `submit bank routing`, `confirm your PIN`, `enter your OTP at`, `log in to restore` | Boosts risk score on URL-less phishing attempting credential harvesting | Minimal risk on legitimate text; legitimate emails rarely ask users to submit credentials. |
| `urlless_action_threat` | Binary (0 or 1) | Captures urgent account/billing threats when NO URL is present (`has_url == 0`) | Logical AND: `has_url == 0` AND matching text patterns like `action required regarding`, `account suspended`, `unpaid vendor invoice`, `subscription has expired`, `vpn connection credentials` | Resolves False Negatives on URL-less text phishing (e.g. payroll errors, past due invoice threats) | Low risk because combined with `has_url == 0` check. |
| `legit_security_otp_interaction` | Continuous (Float) | Interaction evidence signal balancing passive 2FA SMS | Formula: `legit_otp_notification_pattern * (1.0 - has_url)` | Provides clear linear model weight separating 2FA SMS broadcasts from phishing links | None. |

---

## 🛡️ Safety & Non-Suppression Guarantee

* **No Keyword Suppression**: We do **NOT** remove or suppress `password`, `PIN`, `verification`, or `OTP` keywords from `credential_keyword_count`.
* **Contextual Differentiation**: The model will learn the intent distinction:
  * **Passive 2FA SMS**: `legit_otp_notification_pattern = 1`, `has_url = 0` $\rightarrow$ Negative weight offsets high credential count.
  * **Active Phishing Harvest**: `active_credential_harvest_request = 1`, `urlless_action_threat = 1` $\rightarrow$ Positive weight boosts threat score.

---

## 📊 Summary of Architectural Changes

* **Existing Features Preserved**: All 38 Feature Engineering 3.0 heuristics and TF-IDF n-grams are preserved 100%.
* **New Features Added**: 4 targeted context signals added to `src/feature_extractor.py`.
* **Total Heuristic Features**: Increased from 38 to 42.
