"""
Independent Test Dataset Generation Script (Step 12).
Generates 100 completely new, unseen, un-overlapped samples (50 Phishing, 50 Legitimate)
saved to data/evaluation/independent_test.csv.
"""

import os
import pandas as pd

# -----------------------------------------------------------------------------
# 50 PHISHING EXAMPLES (5 Categories x 10 Samples)
# -----------------------------------------------------------------------------

PHISHING_CREDENTIAL = [
    "Security Alert: Your Webmail account quota has exceeded 99%. Re-authenticate at http://webmail-quota-expand.net to avoid mailbox deletion.",
    "Office 365 Notice: Someone tried to change your MFA phone number from IP 185.220.101.5. Revoke request at http://msofice365-auth-revoke.org",
    "Adobe Sign Alert: Executive signature required on NDA. Login to review document at http://adobesign-document-verify.com/login",
    "Workday HR Notice: Annual W-2 tax statement available. Re-enter SSN to unlock tax document at http://workday-tax-verify.info",
    "Slack Workspace Security: Your Session token expired. Login to workspace at http://slack-auth-login-token.net",
    "Cisco AnyConnect VPN Alert: Critical SSL-VPN client certificate renewal required. Sign in at http://company-vpn-cert-update.org",
    "DocuSign Security: Encrypted vendor contract received. Verify credentials to view document at http://docusign-secure-login.net",
    "Google Admin Security: Your Administrator password will expire in 4 hours. Retain password at http://google-admin-reset-portal.com",
    "Okta Identity Portal: Unusual login attempt from China detected. Verify multi-factor auth at http://okta-auth-verify-security.org",
    "GitHub Enterprise: Personal Access Token revoked. Re-authorize token at http://github-enterprise-auth-token.net"
]

PHISHING_FINANCIAL = [
    "Wire Transfer Notice: Direct wire transfer of $8,450.00 submitted to foreign account. Cancel transfer at http://wire-transfer-cancel-service.com",
    "QuickBooks Invoice Alert: Subscription payment of $649.99 processed. View invoice receipt or dispute at http://quickbooks-dispute-service.net",
    "Square POS Alert: Payment refund request of $215.00 initiated by customer. Approve refund at http://square-pos-refund-portal.org",
    "Stripe Merchant Notice: Account payout on hold due to missing tax ID. Submit tax form at http://stripe-tax-id-verification.com",
    "PayPal Payment Confirmation: You sent $750.00 to CryptoMarket LLC. If unauthorized, dispute charge at http://paypa1-dispute-center.net",
    "Invoice #94820 Alert: Past due balance of $1,299.00 required immediately to stop legal action. Settle bill at http://invoice-payment-portal.xyz",
    "IRS Refund Alert: Federal tax refund of $1,850.00 waiting for direct deposit. Claim refund at http://irs-gov-tax-refund-claim.info",
    "Bank of America Wire Alert: Incoming transfer of $3,500.00 pending verification. Accept wire at http://boa-wire-transfer-accept.com",
    "Xero Accounting Notice: Overdue billing charge of $412.00 confirmed. View invoice at http://xero-billing-update.org",
    "Coinbase Security: Withdrawal of 0.25 ETH ($850.00) initiated. Cancel transaction at http://coinbase-withdrawal-cancel.net"
]

PHISHING_SUSPENSION = [
    "AT&T Wireless Warning: Account suspended due to invalid billing address. Update payment at http://att-billing-update-service.com",
    "Verizon Wireless Notice: Mobile line flagged for automatic disconnection. Restore service at http://verizon-line-restore.net",
    "T-Mobile Alert: SIM card swap request submitted for line ending in 8492. Cancel SIM swap at http://tmobile-sim-cancel-portal.org",
    "Discord Account Lock: Account flagged for Terms of Service violation. Submit appeal at http://discord-account-appeal.net",
    "Steam Security Alert: Account trade functionality suspended. Verify mobile authenticator at http://steam-security-trade-unlock.com",
    "LinkedIn Restriction: Account restricted due to automated message spam flags. Appeal ban at http://linkedin-account-appeal.org",
    "Spotify Premium Alert: Payment failure on family plan. Update billing at http://spotify-billing-update.net",
    "X/Twitter Security: Account locked following suspicious login from Russia. Unlock profile at http://twitter-account-unlock-verify.com",
    "Dropbox Storage Alert: File synching paused due to exceeded account limit. Upgrade account at http://dropbox-quota-upgrade.net",
    "iCloud Backup Warning: Daily iCloud backup failed. Re-enter Apple ID credentials at http://icloud-backup-verify-login.org"
]

PHISHING_DELIVERY_INVOICE = [
    "FedEx Express Alert: Shipment #84920 held at local facility due to unpaid fee ($3.50). Pay fee at http://fedex-customs-fee-pay.com",
    "DHL Express Notice: Import duty clearance fee of $7.20 pending. Pay online at http://dhl-import-duty-clearance.net",
    "UPS Delivery Exception: Driver unable to locate address. Update delivery address at http://ups-address-correction-portal.org",
    "Amazon Logistics Alert: Package delivery failed due to signature requirement. Reschedule at http://amazon-delivery-reschedule.info",
    "USPS Parcel Notice: Undelivered mail item #94820 held at post office. Pay redelivery fee at http://usps-post-office-redelivery.com",
    "Geek Squad Tech Support: Auto-renewal of $499.99 completed. Cancel plan at http://geeksquad-tech-renewal-cancel.net",
    "McAfee Total Protection: Invoice #84920 processed for $299.99. Dispute charge at http://mcafee-billing-dispute.org",
    "Norton Security Invoice: Renewal charge of $349.00 billed to your card. Request refund at http://norton-refund-claim-portal.com",
    "Best Buy Receipt: Electronic purchase of $899.99 processed. View invoice at http://bestbuy-receipt-verify.net",
    "Walmart Express Tracking: Parcel #84920 awaiting delivery confirmation. Confirm receipt at http://walmart-tracking-confirm.org"
]

PHISHING_JOB_SOCIAL = [
    "Remote Executive Assistant Job Offer ($50/hr). Submit resume and bank details at http://remote-executive-jobs.com",
    "Internship Selection Notice: Congratulations! Selected for paid software engineering internship. Complete forms at http://internship-onboarding-portal.net",
    "Costco Rewards Alert: You were selected for a $500 Costco gift voucher! Claim prize at http://costco-shopper-rewards.info",
    "Target Survey Bonus: Complete 2-min survey to receive $250 e-gift card at http://target-survey-bonus-claim.com",
    "Crypto AirDrop Alert: You received 500 USDT bonus in our community giveaway. Claim token at http://crypto-airdrop-bonus.net",
    "HR Direct Deposit Notice: Year-end bonus distribution pending. Confirm bank routing info at http://hr-bonus-payroll-update.org",
    "Executive Board Request: Need $500 Apple gift cards purchased immediately for client meeting. Confirm at http://exec-board-request.info",
    "Voicemail Alert: 1 new encrypted voicemail from HR Director. Play message at http://voicemail-audio-player.net",
    "University Grant Notice: Student research stipend of $1,200 available. Submit bank info at http://student-grant-payout.edu-verify.net",
    "Tech Conference Pass: VIP pass granted for AI Summit 2026. Download badge at http://ai-summit-badge-download.org"
]

# -----------------------------------------------------------------------------
# 50 LEGITIMATE EXAMPLES (5 Categories x 10 Samples)
# -----------------------------------------------------------------------------

LEGIT_WORKPLACE = [
    "Hi team, attached is the revised Q4 product roadmap following yesterday's executive review.",
    "Reminder: Sprint retrospective meeting is scheduled for tomorrow at 2:00 PM in Conference Room 3.",
    "Thanks for fixing the database connection pool leak in PR #142. Code changes look great!",
    "Hi Aryan, please find attached the meeting notes and action items from our sync with the DevOps team.",
    "Notice: Office building HVAC maintenance scheduled for Saturday morning. No disruption to remote servers.",
    "Team update: Please welcome David who joins our backend infrastructure engineering squad today!",
    "Reminder: All quarterly expense reports must be submitted in Concur by 5:00 PM this Friday.",
    "Great work on the model evaluation presentation! The engineering leadership team approved our proposal.",
    "Hi everyone, the updated API documentation for the v3 release is now live on our internal developer portal.",
    "Please remember to update your JIRA ticket status before our daily standup meeting at 9:30 AM."
]

LEGIT_SECURITY = [
    "Google Security Alert: A new Linux device signed in to your account. Review activity at https://myaccount.google.com/notifications",
    "GitHub 2FA Code: Your two-factor authentication code is 492019. Manage security at https://github.com/settings/security",
    "Microsoft Account Notice: Password changed successfully for user@company.com on Aug 17. Details at https://account.microsoft.com/security",
    "Slack Security Alert: New login to workspace TechTeam from Firefox on Linux. View sessions at https://slack.com/account/logs",
    "Apple ID Notification: Your Apple ID was used to sign in to iCloud on a new web browser. Manage at https://appleid.apple.com",
    "AWS IAM Alert: Access key created for IAM user deployment-bot. Manage access keys at https://console.aws.amazon.com/iam",
    "Okta Security Notice: MFA factor SMS added to your Okta account. Review settings at https://company.okta.com/enduser/settings",
    "Docusign Security: Security verification completed for document signers. View audit trail at https://www.docusign.com/documents",
    "1Password Alert: Vault shared with team member engineering-lead. View vault logs at https://my.1password.com",
    "Zoom Security Update: Mandatory security update v5.14 available for download at https://zoom.us/download"
]

LEGIT_FINANCIAL = [
    "Chase Bank E-Statement: Your August checking account statement for account ending 8492 is ready at https://online.chase.com/statements",
    "Bank of America Alert: Your automatic credit card payment of $214.50 was processed. View details at https://bankofamerica.com",
    "PayPal Statement: Monthly account summary for July is available. Log in at https://www.paypal.com/myaccount/statements",
    "AWS Invoice Alert: Your AWS bill for July 2026 ($54.20) is available. View invoice at https://console.aws.amazon.com/billing",
    "Stripe Receipt: Payment of $29.00 to CloudService Inc received. View receipt at https://receipts.stripe.com/r/84920",
    "Fidelity Statement: Quarterly investment portfolio summary available online at https://www.fidelity.com/account-statements",
    "Robinhood Tax Document: 1099-B tax document ready for download at https://robinhood.com/documents",
    "Vanguard E-Delivery: Your quarterly mutual fund statement is now available at https://personal.vanguard.com/statements",
    "Capital One Notice: Payment reminder for credit card ending in 1029 due in 5 days. Pay at https://www.capitalone.com",
    "Discover Card E-Statement: Your monthly statement is ready to view online at https://www.discover.com/statements"
]

LEGIT_EDUCATION = [
    "Action Required: University Fall semester tuition payment due by Aug 25 at 11:59 PM. Pay at https://student.university.edu/bursa",
    "Canvas LMS Notice: Assignment 'Distributed Systems Lab 3' is due tomorrow at 11:59 PM. Submit at https://canvas.university.edu",
    "FAFSA Student Aid: Your 2026 Student Aid Report (SAR) has been processed. View details at https://studentaid.gov",
    "Coursera Announcement: Complete your certificate requirements by Aug 30 at https://coursera.org/learn/deep-learning",
    "IEEE Conference Notice: Camera-ready paper submission deadline is Aug 25. Submit files at https://easychair.org/conferences",
    "edX Course Alert: Week 4 lectures and assignments are now unlocked at https://www.edx.org/course/machine-learning",
    "University Registrar: Fall 2026 official class schedule is published. View schedule at https://student.university.edu/schedule",
    "Library Notice: Borrowed book 'Pattern Recognition' is due back in 3 days. Renew online at https://library.university.edu",
    "ACM Student Chapter: Annual hackathon registration opens tomorrow at https://acm.university.edu/hackathon",
    "Graduation Office: Degree audit checklist available for graduating seniors at https://registrar.university.edu/audit"
]

LEGIT_SERVICES = [
    "United Airlines Confirmation #AZ9482: Flight SFO to JFK confirmed. Online check-in opens 24h prior at https://www.united.com/checkin",
    "USPS Tracking Update: Package #9482019482 is out for delivery today by 4:00 PM. Track at https://tools.usps.com/go/TrackConfirmAction",
    "FedEx Express Delivery: Package delivered at front porch. View photo proof at https://www.fedex.com/apps/fedextrack",
    "Uber Receipt: Your trip on Monday afternoon was $24.80. Download invoice at https://riders.uber.com/trips",
    "Amazon.com Order #114-9482019: Item 'USB-C Cable 6ft' shipped. Track shipment at https://www.amazon.com/your-orders",
    "Delta Air Lines Receipt: Flight confirmation #DL8492 booked. View itinerary at https://www.delta.com/myflights",
    "DoorDash Receipt: Your order from Bistro Grill has been delivered. View receipt at https://www.doordash.com/orders",
    "Airbnb Reservation Confirmed: Booking #HM8492 in San Francisco confirmed. View reservation at https://www.airbnb.com/trips",
    "Lyft Receipt: Your ride on Tuesday morning was $15.40. View trip receipt at https://www.lyft.com/ride-details",
    "Target.com Order Update: Your pickup order #84920 is ready at store counter. View details at https://www.target.com/orders"
]


def build_independent_test_set():
    """Generates 100 independent test samples and saves to data/evaluation/independent_test.csv."""
    print("--- BUILDING INDEPENDENT TEST SET (100 SAMPLES) ---")

    records = []

    # Phishing (50)
    for t in PHISHING_CREDENTIAL:
        records.append({"text": t, "label": 1, "sub_category": "Phishing - Credential Theft"})
    for t in PHISHING_FINANCIAL:
        records.append({"text": t, "label": 1, "sub_category": "Phishing - Financial/Payment"})
    for t in PHISHING_SUSPENSION:
        records.append({"text": t, "label": 1, "sub_category": "Phishing - Account Suspension"})
    for t in PHISHING_DELIVERY_INVOICE:
        records.append({"text": t, "label": 1, "sub_category": "Phishing - Delivery/Invoice"})
    for t in PHISHING_JOB_SOCIAL:
        records.append({"text": t, "label": 1, "sub_category": "Phishing - Job/Social Engineering"})

    # Legitimate (50)
    for t in LEGIT_WORKPLACE:
        records.append({"text": t, "label": 0, "sub_category": "Legitimate - Workplace"})
    for t in LEGIT_SECURITY:
        records.append({"text": t, "label": 0, "sub_category": "Legitimate - Security/2FA"})
    for t in LEGIT_FINANCIAL:
        records.append({"text": t, "label": 0, "sub_category": "Legitimate - Financial/Statements"})
    for t in LEGIT_EDUCATION:
        records.append({"text": t, "label": 0, "sub_category": "Legitimate - University/Education"})
    for t in LEGIT_SERVICES:
        records.append({"text": t, "label": 0, "sub_category": "Legitimate - Delivery/Travel/Services"})

    df = pd.DataFrame(records)

    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    os.makedirs("data/evaluation", exist_ok=True)
    out_path = "data/evaluation/independent_test.csv"
    df.to_csv(out_path, index=False)

    print(f" Created {out_path} with {len(df)} samples ({sum(df['label']==1)} Phishing / {sum(df['label']==0)} Legitimate)")

    # Perform strict overlap check against raw emails and emails_v2
    df_v1 = pd.read_csv("data/raw/emails.csv")
    df_v2 = pd.read_csv("data/raw/emails_v2.csv")

    set_indep = set(df["text"])
    set_v1 = set(df_v1["text"])
    set_v2 = set(df_v2["text"])

    overlap_v1 = set_indep.intersection(set_v1)
    overlap_v2 = set_indep.intersection(set_v2)

    print("\n--- ISOLATION & OVERLAP AUDIT ---")
    print(f" Exact Overlap with emails.csv (v1):    {len(overlap_v1)}")
    print(f" Exact Overlap with emails_v2.csv (v2): {len(overlap_v2)}")

    assert len(overlap_v1) == 0, "ERROR: Independent test set overlaps with v1 dataset!"
    assert len(overlap_v2) == 0, "ERROR: Independent test set overlaps with v2 dataset!"
    print("✅ STRICT ISOLATION CONFIRMED: 0 Overlap with training data.")

    return df


if __name__ == "__main__":
    build_independent_test_set()
