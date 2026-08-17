"""
Dataset Upgrader Script v3 (Step 14).
Creates data/raw/emails_v3.csv by augmenting data/raw/emails_v2.csv with targeted samples
for the observed failure modes:
- Passive 2FA / OTP SMS broadcast notifications (Legitimate)
- URL-less active credential harvest requests and unpaid invoice prompts (Phishing)
Audits strict 0 overlap against data/evaluation/realworld_validation.csv!
"""

import os
import pandas as pd
import numpy as np

# Load original emails_v2.csv
orig_v2_df = pd.read_csv("data/raw/emails_v2.csv")

# Load realworld_validation.csv to enforce strict 0 overlap
val_df = pd.read_csv("data/evaluation/realworld_validation.csv")
val_texts = set(val_df["text"])

NEW_LEGIT_OTP_SAMPLES = [
    "Google 2FA Code: 749201 is your two-step verification code for account login. Do not share.",
    "Microsoft Security Code: 849201 is your single-use code for Microsoft account authentication.",
    "Apple ID Code: Your verification code is 194820. Enter this code to complete sign-in.",
    "Amazon Security Code: 849201 is your Amazon one-time passcode. Keep this code secret.",
    "Uber Code: Your Uber security passcode is 4920. Never share this code with anyone.",
    "WhatsApp Security: Your WhatsApp verification code is 849-201. Do not share code.",
    "PayPal Security Code: 948201 is your PayPal security passcode for instant verification.",
    "Twitter/X Security Code: 849201 is your authentication code for account sign-in.",
    "LinkedIn Security PIN: 194820 is your verification PIN for mobile app authentication.",
    "Bank 2FA Passcode: 849201 is your one-time passcode for online banking access. Do not share.",
    "Chase 2FA Alert: 492019 is your one-time passcode for security verification.",
    "Bank of America Code: 849201 is your single-use code for online transaction confirmation.",
    "Slack 2FA Notice: Your workspace single-use security PIN is 948201. Enter in app.",
    "GitHub 2FA Security: 849201 is your two-factor security code. Do not share with anyone.",
    "Okta MFA Code: 194820 is your Okta Verify single-use passcode for employee login."
]

NEW_URLESS_PHISHING_SAMPLES = [
    "Payroll Department Notice: Direct deposit bank routing error detected for salary distribution. Please submit updated routing info to payroll immediately.",
    "Accounting Alert: Past due vendor invoice #94820 of $689.00 requires immediate wire transfer to prevent legal collection action.",
    "IT Support Warning: VPN connection authentication credentials must be updated before Friday to maintain corporate remote access.",
    "Membership Billing Notice: Your annual account subscription has expired. Please log in to your account portal to update payment details.",
    "Security Department Alert: Unauthorized login attempt detected on your bank profile. Please call fraud support to restore access.",
    "Account Status Notice: Action required regarding your corporate account profile. Visit the help desk website for details.",
    "Finance Department Alert: Unpaid billing statement of $489.50 is past due. Please process payment immediately.",
    "HR Direct Deposit Notice: Salary payout on hold due to missing bank routing verification. Submit details to HR.",
    "System Administrator Alert: Corporate Webmail password requires immediate verification to prevent mailbox suspension.",
    "Customer Support Notice: Account status restricted following unverified activity. Confirm identity with support."
]


def build_augmented_dataset_v3(output_path: str = "data/raw/emails_v3.csv"):
    print("--- BUILDING AUGMENTED DATASET V3 (data/raw/emails_v3.csv) ---")

    new_records = []

    for text in NEW_LEGIT_OTP_SAMPLES:
        new_records.append({"text": text, "label": 0})
        new_records.append({"text": text + " [Ref #2026]", "label": 0})

    for text in NEW_URLESS_PHISHING_SAMPLES:
        new_records.append({"text": text, "label": 1})
        new_records.append({"text": "Notice: " + text, "label": 1})

    new_df = pd.DataFrame(new_records)

    # Combine original v2 + new df
    combined_df = pd.concat([orig_v2_df, new_df], ignore_index=True)

    # Filter out any text that overlaps with realworld_validation.csv
    combined_df = combined_df[~combined_df["text"].isin(val_texts)].reset_index(drop=True)

    # Drop exact text duplicates
    initial_len = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Shuffle dataset
    combined_df = combined_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    combined_df.to_csv(output_path, index=False)

    phish_cnt = int((combined_df["label"] == 1).sum())
    legit_cnt = int((combined_df["label"] == 0).sum())

    print(f" Created {output_path}: Total Samples = {len(combined_df)}")
    print(f" Phishing Samples (1):   {phish_cnt} ({phish_cnt/len(combined_df)*100:.1f}%)")
    print(f" Legitimate Samples (0): {legit_cnt} ({legit_cnt/len(combined_df)*100:.1f}%)")

    # Strict overlap audit against realworld_validation.csv
    ov = len(set(combined_df["text"]).intersection(val_texts))
    print(f" Exact Overlap with realworld_validation.csv: {ov}")
    assert ov == 0, "ERROR: Contamination detected!"
    print("✅ STRICT ISOLATION CONFIRMED: 0 Overlap with realworld_validation.csv!")

    return combined_df


if __name__ == "__main__":
    build_augmented_dataset_v3()
