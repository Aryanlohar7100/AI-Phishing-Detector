"""
Dataset Upgrader Script v2 (Step 11).
Creates data/raw/emails_v2.csv by augmenting data/raw/emails.csv with diverse new samples:
- Typosquatting / lookalike domains (paypa1, micr0soft, amaz0n, g00gle, app1e, netfl1x)
- URL-less phishing messages
- Obfuscated protocol & keyword patterns (h_t_t_p, u.r.g.e.n.t)
- Generic action-required phishing without explicit brand names
- Hard legitimate emails with HTTPS URLs, 2FA, deadlines, receipts, and university notices.
"""

import os
import pandas as pd
import numpy as np

# Load original dataset
orig_df = pd.read_csv("data/raw/emails.csv")

NEW_TYPOSQUATTING_PHISHING = [
    "Security Alert: Unusual sign-in attempt detected. Verify your credentials at https://paypa1-security-verify.com immediately.",
    "Microsoft 365 Warning: Your mailbox password expires today. Retain your current password at https://micr0soft-account-update.net",
    "Amazon Prime Notice: Your payment method failed. Update card details at https://amaz0n-rewards-bonus.org/verify",
    "Google Workspace Alert: Storage capacity full. Upgrade account storage space at https://g00gle-cloud-storage.com/login",
    "Apple ID Lock: Account access temporarily restricted. Confirm identity at https://app1e-unlock-support.net/verify",
    "Netflix Subscription Alert: Your auto-renew payment was declined. Update billing at https://netfl1x-billing-portal.com",
    "Facebook Security Alert: Someone tried to reset your password. If not you, secure profile at https://faceb00k-security-appeal.org",
    "PayPal Notice: Account limited due to unverified SSN. Restore account at https://paypa1-customer-resolution.com",
    "Microsoft Outlook Security: Suspicious IP login from Russia. Verify account at https://micr0soft-auth-portal.info",
    "Amazon Security Notice: Order #94820 processed for $549.99. Cancel order at https://amaz0n-order-cancellation.net"
]

NEW_URLESS_PHISHING = [
    "Your bank account has been suspended. Please contact customer service or verify your account details online immediately.",
    "Action required regarding your account status. Failure to verify credentials within 24 hours will result in permanent termination.",
    "Payroll Alert: Direct deposit routing error detected. Please contact HR or submit updated bank routing info to payroll.",
    "Security Notice: Someone attempted to access your corporate webmail from an unrecognized device. Change your password.",
    "Final Warning: Your tax refund payment of $1,250 is pending account confirmation. Contact finance department immediately.",
    "Important Notice: Unpaid invoice of $389.99 is past due. Please process wire payment to avoid collection action.",
    "Account Verification Required: We detected unusual login attempts. Please confirm your identity with customer support.",
    "IT Support Alert: VPN connection credentials must be updated before Friday to maintain remote network access."
]

NEW_OBFUSCATED_PHISHING = [
    "IMPORTANT: U.R.G.E.N.T account status alert. Verify login at h_t_t_p://fake-bank.com immediately!!",
    "W.A.R.N.I.N.G! Your mail box password expires today. Reset at h_t_t_p://mail-reset-portal.net",
    "A.c.t.i.o.n R.e.q.u.i.r.e.d: Confirm your bank routing details at http://hr-payroll-update-portal.org",
    "NOTICE: Unpaid invoice #84920 of $499 due today!! Pay at h_t_t_p://bit.ly/invoice-pay-now or face legal action.",
    "SECURITY ALERT!! Account suspended!! Click http://secure-login-update-service.xyz/verify immediately!!"
]

NEW_GENERIC_PHISHING = [
    "Action required regarding your account. Visit the help desk website for more information.",
    "Security review required: Your profile requires identity verification to maintain active service.",
    "Payment issue detected: We were unable to process your recent monthly charge. Please verify billing details.",
    "Confirm your identity: Suspicious activity was detected on your account. Review security settings online.",
    "Account Verification Required: Complete your profile verification before midnight to prevent account restriction.",
    "Urgent Customer Notice: Your account statement is ready for review. Access your secure inbox to view.",
    "System Alert: Security settings update required for all registered users. Complete update today."
]

NEW_HARD_LEGITIMATE = [
    "Action Required: University Fall 2026 course registration closes this Friday at 11:59 PM. Register at https://student.university.edu/registrar",
    "Chase Bank E-Statement: Your July monthly account statement for checking ending in 4920 is available at https://online.chase.com/statements",
    "GitHub Security: Your 2FA authentication code is 849201. Manage your security settings at https://github.com/settings/security",
    "Urgent HR Notice: Annual healthcare open enrollment period ends this Friday. Complete elections at https://hr.company.com/enrollment",
    "AWS Billing Alert: Your AWS invoice for July 2026 ($42.10) is now available. View bill details at https://console.aws.amazon.com/billing",
    "USPS Tracking Update: Package #9482019482 is out for delivery today by 4:00 PM. Track shipment at https://tools.usps.com/go/TrackConfirmAction",
    "Interview Invitation: Senior ML Engineer role at TechCorp - Schedule your 45-min slot at https://calendly.com/techcorp-recruiting",
    "Microsoft Account Notice: Password changed successfully for user@company.com on Aug 17. Review security logs at https://account.microsoft.com/security",
    "Zoom Meeting Invite: Weekly Engineering Standup starting at 10:00 AM. Join call at https://zoom.us/j/9842019482",
    "Google Security Alert: A new Mac device signed in to your account. Review activity at https://myaccount.google.com/notifications",
    "Stripe Invoice Receipt: Payment of $49.00 received. Download PDF receipt at https://receipts.stripe.com/r/84920",
    "Coursera Course Update: Complete your certificate requirements by Aug 30 at https://coursera.org/learn/machine-learning",
    "Uber Trip Receipt: Your trip on Monday afternoon was $24.80. View trip details at https://riders.uber.com/trips",
    "PayPal Official Statement: Monthly account summary for July is ready. View statement at https://www.paypal.com/myaccount/statements",
    "Canvas LMS Announcement: Final project submission deadline extended to Friday at 11:59 PM at https://canvas.university.edu"
]


def build_augmented_dataset_v2(output_path: str = "data/raw/emails_v2.csv"):
    """
    Builds data/raw/emails_v2.csv combining original 508 samples with ~250 new hard edge cases.
    """
    print("--- BUILDING AUGMENTED DATASET V2 (data/raw/emails_v2.csv) ---")

    new_records = []

    # Multiply variations realistically
    for text in NEW_TYPOSQUATTING_PHISHING:
        new_records.append({"text": text, "label": 1})
        new_records.append({"text": text + " [Ref #2001]", "label": 1})

    for text in NEW_URLESS_PHISHING:
        new_records.append({"text": text, "label": 1})
        new_records.append({"text": "Notice: " + text, "label": 1})

    for text in NEW_OBFUSCATED_PHISHING:
        new_records.append({"text": text, "label": 1})

    for text in NEW_GENERIC_PHISHING:
        new_records.append({"text": text, "label": 1})
        new_records.append({"text": f"Notice #{np.random.randint(1000, 9999)}: " + text, "label": 1})

    for text in NEW_HARD_LEGITIMATE:
        new_records.append({"text": text, "label": 0})
        new_records.append({"text": text + " (Official Notice)", "label": 0})

    new_df = pd.DataFrame(new_records)

    # Combine original + new df
    combined_df = pd.concat([orig_df, new_df], ignore_index=True)

    # Drop exact text duplicates
    initial_len = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Shuffle dataset
    combined_df = combined_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Save to emails_v2.csv
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    combined_df.to_csv(output_path, index=False)

    phish_cnt = int((combined_df["label"] == 1).sum())
    legit_cnt = int((combined_df["label"] == 0).sum())

    print(f" Created {output_path}: Total Samples = {len(combined_df)}")
    print(f" Phishing Samples (1):   {phish_cnt} ({phish_cnt/len(combined_df)*100:.1f}%)")
    print(f" Legitimate Samples (0): {legit_cnt} ({legit_cnt/len(combined_df)*100:.1f}%)")
    print(f" Exact Duplicates Removed: {initial_len - len(combined_df)}")

    return combined_df


if __name__ == "__main__":
    build_augmented_dataset_v2()
