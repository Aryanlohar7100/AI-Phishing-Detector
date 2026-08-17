# Step 14 — Targeted Error Taxonomy & Root Cause Analysis

This report presents a granular error analysis of the **15 misclassifications** (9 False Positives, 6 False Negatives) exposed during Step 13's blind real-world validation audit (`data/evaluation/realworld_validation.csv`) of **Model v2**.

---

## 📊 1. Step 13 Error Overview

| Error Type | Count | Primary Operational Risk | Root Cause Mechanism |
| :--- | :---: | :--- | :--- |
| **False Positives (FP)** | `9` | Legitimate security/2FA SMS blocked | High feature weighting on keywords `password`, `verification`, `code`, `PIN` without verifying if message is passive broadcast vs active harvest request. |
| **False Negatives (FN)** | `6` | URL-less phishing passed undetected | Model relies heavily on raw/obfuscated URLs or brand names; generic text-only threats score ~31%–46% risk (just below 0.50 threshold). |

---

## 🔴 2. False Positive Deep-Dive (9 Cases)

Legitimate security notifications and 2FA SMS messages were incorrectly classified as Phishing:

| Sample Text Snippet | Risk Score | Category | Source Type | Feature Triggered | Root Cause Failure |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `"Bank 2FA Code: 849201 is your one-time password for online wire transfer verification."` | **97.34%** | Hard Legitimate | human_curated | `credential_keyword_count` (password, verification) | High credential weight triggered despite being a passive OTP notification broadcast without URL. |
| `"LinkedIn Security: 194820 is your verification PIN for mobile app authentication."` | **98.67%** | Hard Legitimate | public_dataset | `credential_keyword_count` (PIN, verification) | Generic keyword match without evaluating passive notification context (`code is X`). |
| `"PayPal Security Code: 948201 is your PayPal security passcode for instant verification."` | **90.92%** | Hard Legitimate | human_curated | `credential_keyword_count` (passcode, verification) | High weight on security terminology. |
| `"Apple ID Verification: Your verification code is 194820. Enter code to complete sign-in."` | **87.17%** | Hard Legitimate | human_curated | `credential_keyword_count` (verification code) | Lack of passive OTP pattern recognition. |
| `"GitHub Invoice: Monthly organization plan ($21.00) processed. Download PDF invoice at https://github.com..."` | **85.07%** | Billing Receipts | human_curated | `financial_keyword_count`, `has_url` | Legitimate invoice receipt with HTTPS URL triggered combined financial heuristic. |
| `"Twitter/X Code: 849201 is your single-use authentication code for X account sign-in."` | **74.59%** | Hard Legitimate | human_curated | `credential_keyword_count` (authentication code) | Lack of passive OTP pattern recognition. |
| `"WhatsApp Code: Your WhatsApp verification code is 849-201. Keep this code secret."` | **71.79%** | Hard Legitimate | public_dataset | `credential_keyword_count` (verification code) | Passive SMS code flagged. |
| `"Receipt for your monthly cloud hosting subscription: $69.00. Thank you for choosing CloudTech."` | **63.85%** | Billing Receipts | human_curated | `financial_keyword_count` (subscription, receipt) | Low text volume with billing keywords. |
| `"Luma Event Invite: Invited to AI Founders Meetup. RSVP at https://lu.ma/ai-founders-2026"` | **61.18%** | Event Invites | human_curated | `has_url`, `word_count` | Short RSVP link text triggered default URL weighting. |

---

## 🔴 3. False Negative Deep-Dive (6 Cases)

URL-less phishing attempts were missed by Model v2:

| Sample Text Snippet | Risk Score | Category | Source Type | Feature Triggered | Root Cause Failure |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `"Payroll Alert: Direct deposit routing error detected for salary distribution. Please contact HR or submit updated bank routing info to payroll."` | **46.56%** | URL-less Phishing | synthetic_adversarial | `urlless_phish_signals` | Text lacked embedded URL or panic words; risk score fell just below 0.50 threshold. |
| `"Important Notice: Unpaid vendor invoice #84920 of $589.99 is past due. Please process wire payment to avoid collection action."` | **46.30%** | URL-less Phishing | synthetic_adversarial | `financial_keyword_count` | Financial prompt without URL scored 46.3% (needed 50%). |
| `"IT Support Alert: VPN connection credentials must be updated before this Friday to maintain remote network access."` | **45.83%** | URL-less Phishing | synthetic_adversarial | `credential_keyword_count` | Credentials prompt without URL scored 45.8%. |
| `"Notice: Your annual membership subscription has expired. Please log in to your account management portal to update billing."` | **44.85%** | URL-less Phishing | synthetic_adversarial | `urgency_score` | Subscription expiration prompt without URL scored 44.8%. |
| `"Action required regarding your user account profile. Visit the help desk website for more information."` | **32.18%** | Generic Phishing | synthetic_adversarial | Neutral text | Generic corporate prompt lacked specific brand or raw URL. |
| `"Urgent Customer Notice: Your monthly account statement is ready for review. Access your secure inbox to view."` | **31.96%** | Generic Phishing | synthetic_adversarial | Neutral text | Polite phishing prompt without URL scored 31.9%. |

---

## 💡 4. Contextual Signal Discovery & Differentiation

The primary insight from Step 13 error analysis is the **Contextual Intent Gap**:

1. **Passive OTP Broadcast (Legitimate)**:
   * Pattern: `"Your [Brand] code is [123456]"`, `"Security PIN: [123456]"`, `"Do not share this code"`.
   * Intent: The platform is sending the user a one-way security token. It does NOT ask the user to click a link or reply with credentials.
   * Model Reaction in v2: Flags `credential_keyword_count` heavily, yielding 70%–97% risk.

2. **Active Credential Harvesting / Threat (Phishing)**:
   * Pattern: `"Verify your password"`, `"Re-enter credentials"`, `"Submit bank routing info"`, `"Process wire payment to avoid action"`.
   * Intent: The sender is actively soliciting sensitive actions/credentials from the recipient.
   * Model Reaction in v2: When no URL is present, heuristic weights are lower, yielding 31%–46% risk.

---

## 🎯 5. Actionable Remediation Plan
1. **Add Passive OTP Notification Pattern Feature** (`legit_otp_notification_pattern`): Detects passive 2FA security code broadcasts (`code is \d+`, `verification code is`, `do not share`).
2. **Add Active Credential Harvest Request Feature** (`active_credential_harvest_request`): Detects active solicitation of credentials/money (`re-enter credentials`, `submit bank routing`, `verify your password`).
3. **Add URL-less Action Threat Feature** (`urlless_action_threat`): Detects urgent account threats when `has_url == 0`.
4. **Augment Training Set (`data/raw/emails_v3.csv`)**: Add targeted passive OTP SMS examples and URL-less active harvest prompts while preserving total isolation from `realworld_validation.csv`.
