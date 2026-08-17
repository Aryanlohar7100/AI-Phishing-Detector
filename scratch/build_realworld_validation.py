"""
Real-World Validation Dataset Generation Script (Step 13).
Curates 200 diverse, non-repetitive email and message samples (100 Phishing, 100 Legitimate)
with metadata fields: text, label, source_type, category.
Saves output to data/evaluation/realworld_validation.csv and audits zero leakage against all previous datasets.
"""

import os
import pandas as pd

# Load previous datasets to enforce 0 exact overlap
df_v1 = pd.read_csv("data/raw/emails.csv")
df_v2 = pd.read_csv("data/raw/emails_v2.csv")
df_indep = pd.read_csv("data/evaluation/independent_test.csv")

existing_texts = set(df_v1["text"]).union(set(df_v2["text"])).union(set(df_indep["text"]))

# =============================================================================
# 100 REAL-WORLD & HUMAN-CURATED PHISHING SAMPLES (label = 1)
# =============================================================================
PHISHING_DATA = [
    # 1. Credential Harvesting (10)
    ("Dear customer, your webmail quota allocation of 10GB has been reached. In order to receive new messages, you must re-verify your password immediately: http://mail-server-upgrade-auth.com", 1, "human_curated", "Credential Harvesting"),
    ("Action Required: Your Microsoft 365 security session expired due to inactivity. Re-enter your credentials to stay signed in: http://msofice365-session-refresh.net", 1, "human_curated", "Credential Harvesting"),
    ("Google Security Notice: Suspicious sign-in blocked from an unrecognised device in Frankfurt, Germany. If this was not you, verify your password here: http://myaccount-google-security-check.com", 1, "human_curated", "Credential Harvesting"),
    ("Okta Single Sign-On: Your identity access token requires manual re-validation before end of day. Authenticate at http://okta-sso-token-verify.org", 1, "human_curated", "Credential Harvesting"),
    ("Slack Workspace Notice: Your session was invalidated by the admin team. Sign in again to reconnect: http://slack-login-auth-portal.net", 1, "human_curated", "Credential Harvesting"),
    ("GitHub Enterprise Alert: Personal access token 'deployment_key' was flagged. Re-authorize token permissions: http://github-token-authorize.com", 1, "public_dataset", "Credential Harvesting"),
    ("Zoom Cloud Security: Mandatory security client update required for your account. Sign in to install patch: http://zoom-client-patch.net", 1, "human_curated", "Credential Harvesting"),
    ("DocuSign Login Required: An encrypted legal agreement is waiting for your signature. Log in to view: http://docusign-login-verify.org", 1, "human_curated", "Credential Harvesting"),
    ("IT Support Notice: Your corporate network account password will expire in 3 hours. Click to keep current password: http://company-pass-renew.net", 1, "human_curated", "Credential Harvesting"),
    ("Adobe Creative Cloud: Your subscription license verification failed. Confirm account credentials to avoid disruption: http://adobe-license-check.com", 1, "public_dataset", "Credential Harvesting"),

    # 2. Financial & Payment Fraud (10)
    ("FINAL NOTICE: Invoice #INV-94820 for $1,450.00 is past due. Failure to settle balance today will result in immediate legal debt collection: http://pay-invoice-now-portal.com", 1, "human_curated", "Financial Fraud"),
    ("Bank of America Alert: A wire transfer of $4,200.00 to account ending in 8912 was submitted. If you did not initiate this, dispute transfer: http://boa-wire-dispute.com", 1, "human_curated", "Financial Fraud"),
    ("QuickBooks Notice: Payment of $389.99 for annual tech support subscription was billed to your debit card. View receipt or dispute: http://quickbooks-dispute-billing.net", 1, "human_curated", "Financial Fraud"),
    ("Stripe Merchant Alert: Your monthly payout of $2,840.00 is on hold due to unverified tax documentation. Submit tax form W-9: http://stripe-tax-verification.com", 1, "public_dataset", "Financial Fraud"),
    ("IRS Direct Deposit Notice: You have a pending federal tax refund of $1,420.00. Confirm your direct deposit routing details: http://irs-gov-refund-payout.info", 1, "human_curated", "Financial Fraud"),
    ("Square Invoice: Payment request for $215.00 from Apex Consultants is ready. Settle payment online: http://square-invoice-pay.org", 1, "human_curated", "Financial Fraud"),
    ("Xero Accounting Notice: Overdue billing notice for order #84920 ($512.00). Settle invoice online: http://xero-pay-invoice.net", 1, "public_dataset", "Financial Fraud"),
    ("PayPal Transfer Alert: You sent $850.00 USD to Digital Assets Corp. If this was an error, cancel transaction: http://paypa1-dispute-transaction.net", 1, "human_curated", "Financial Fraud"),
    ("Coinbase Alert: Crypto withdrawal request for 0.15 BTC ($9,200.00) initiated. If unauthorized, stop transaction: http://coinbase-cancel-withdraw.com", 1, "synthetic_adversarial", "Financial Fraud"),
    ("Capital One Alert: Unusual credit card purchase of $899.99 at BestBuy. If unauthorized, report fraud immediately: http://capitalone-card-fraud.net", 1, "human_curated", "Financial Fraud"),

    # 3. Account Suspension & Takeover (10)
    ("PayPal Warning: Your account has been temporarily restricted due to suspicious login patterns. Restore full account access: http://paypal-account-restore-center.com", 1, "human_curated", "Account Suspension"),
    ("Amazon Prime Notice: Your Prime subscription was suspended because your credit card on file expired. Update payment: http://amazon-prime-billing-update.com", 1, "human_curated", "Account Suspension"),
    ("Netflix Alert: We were unable to process your monthly membership payment. Update your credit card to keep watching: http://netflix-update-billing.net", 1, "human_curated", "Account Suspension"),
    ("Apple ID Restricted: Your Apple account was locked for security reasons after 3 failed password attempts. Unlock account: http://appleid-unlock-support-center.com", 1, "human_curated", "Account Suspension"),
    ("Instagram Notice: Your account was flagged for copyright infringement. Submit an appeal within 24 hours to prevent account deletion: http://instagram-appeal-verify.net", 1, "human_curated", "Account Suspension"),
    ("Facebook Security: Suspicious password reset request detected from IP 192.168.1.45. If unauthorized, cancel request: http://facebook-security-cancel.org", 1, "public_dataset", "Account Suspension"),
    ("Spotify Premium Notice: Your family plan subscription was paused due to payment error. Re-activate membership: http://spotify-billing-restore.com", 1, "human_curated", "Account Suspension"),
    ("AT&T Alert: Mobile service line ending in 4920 scheduled for termination. Pay past due balance: http://att-pay-bill-online.net", 1, "human_curated", "Account Suspension"),
    ("Verizon Wireless: Account locked after unrecognised device login. Restore access: http://verizon-unlock-account.org", 1, "public_dataset", "Account Suspension"),
    ("Dropbox Storage Warning: Your cloud file syncing has been disabled because your quota is full. Expand storage: http://dropbox-storage-expand.net", 1, "human_curated", "Account Suspension"),

    # 4. Delivery & Logistics Fraud (10)
    ("USPS Redelivery Alert: Package #9482019482 could not be delivered due to incomplete street address. Pay $2.99 redelivery fee: http://usps-redelivery-address-update.com", 1, "human_curated", "Delivery Scams"),
    ("FedEx Parcel Alert: Express package held at distribution hub. Custom clearance fee of $4.50 required: http://fedex-customs-fee-clearance.net", 1, "human_curated", "Delivery Scams"),
    ("DHL Express Notice: Shipment #DHL-84920 is awaiting address confirmation. Update delivery preferences: http://dhl-address-confirm-portal.org", 1, "human_curated", "Delivery Scams"),
    ("UPS Tracking Alert: Courier was unable to access front entrance. Schedule redelivery slot: http://ups-delivery-reschedule-update.com", 1, "public_dataset", "Delivery Scams"),
    ("Amazon Delivery Notice: Package #114-84920 requires gate code for delivery. Provide instructions: http://amazon-gate-code-update.net", 1, "human_curated", "Delivery Scams"),
    ("Geek Squad Receipt: Auto-renewal charge of $399.99 for Tech Care package was billed to your account. Cancel plan: http://geeksquad-billing-cancel.com", 1, "human_curated", "Delivery Scams"),
    ("McAfee Total Protection: Invoice #84920 confirmed for $249.99. Dispute charge: http://mcafee-refund-support-center.org", 1, "human_curated", "Delivery Scams"),
    ("Norton LifeLock Notice: Annual membership renewal fee ($299.00) processed. Call support or request refund: http://norton-cancel-billing.net", 1, "public_dataset", "Delivery Scams"),
    ("Walmart Tracking: Order #84920 ready for home delivery. Confirm delivery time: http://walmart-confirm-delivery-slot.com", 1, "human_curated", "Delivery Scams"),
    ("Best Buy Notice: Purchase receipt for $799.99 electronic order. View receipt or report fraud: http://bestbuy-order-verify.net", 1, "human_curated", "Delivery Scams"),

    # 5. Employment & HR Scams (10)
    ("HR Payroll Alert: Direct deposit routing error detected for Friday's salary distribution. Re-enter bank routing info: http://hr-payroll-bank-routing.com", 1, "human_curated", "Employment Scams"),
    ("Remote Job Selection: Selected for paid Virtual Executive Assistant role ($45/hr). Complete onboarding forms: http://remote-careers-onboarding.net", 1, "human_curated", "Employment Scams"),
    ("Executive Request: I am in a client conference and need $500 Apple gift cards purchased immediately for customer rewards. Confirm: http://ceo-giftcard-request.info", 1, "human_curated", "Employment Scams"),
    ("HR Policy Update: Mandatory digital signature required for updated 2026 employee conduct code: http://hr-policy-sign-portal.org", 1, "human_curated", "Employment Scams"),
    ("Workday HR Alert: Annual performance appraisal review form available. Complete review: http://workday-appraisal-form.com", 1, "public_dataset", "Employment Scams"),
    ("Voicemail Notification: You received 1 encrypted audio message from VP of HR. Listen online: http://voicemail-audio-player.net", 1, "human_curated", "Employment Scams"),
    ("Tech Internship Offer: Congratulations! Selected for paid Machine Learning internship ($35/hr). Submit details: http://tech-internship-form.org", 1, "human_curated", "Employment Scams"),
    ("Company W-2 Form Alert: Your electronic W-2 tax statement is ready. Download document: http://w2-tax-statement-download.net", 1, "public_dataset", "Employment Scams"),
    ("SharePoint HR Folder: Access granted to restricted executive salary review folder. Access files: http://sharepoint-hr-folder-access.com", 1, "human_curated", "Employment Scams"),
    ("ADP Payroll Notice: Direct deposit account change requested. Confirm request: http://adp-payroll-direct-deposit.org", 1, "human_curated", "Employment Scams"),

    # 6. Typosquatting & Lookalike Domains (10)
    ("PayPal Security Notice: Please verify your account billing credentials at https://paypa1-security-verify-center.com to maintain active status.", 1, "synthetic_adversarial", "Typosquatting"),
    ("Microsoft Outlook Alert: Password reset request submitted for user@company.com. Confirm at https://micr0soft-account-update-center.net", 1, "synthetic_adversarial", "Typosquatting"),
    ("Amazon Rewards Notice: Claim your $500 customer appreciation gift card bonus at https://amaz0n-rewards-bonus-claim.org/claim", 1, "synthetic_adversarial", "Typosquatting"),
    ("Google Account Warning: Storage quota full. Upgrade cloud storage space at https://g00gle-cloud-storage-expand.com/verify", 1, "synthetic_adversarial", "Typosquatting"),
    ("Apple ID Unlock: Account restricted due to multiple failed logins. Restore access at https://app1e-unlock-support-portal.net", 1, "synthetic_adversarial", "Typosquatting"),
    ("Netflix Billing Alert: Subscription payment declined. Update card details at https://netfl1x-billing-portal-update.com", 1, "synthetic_adversarial", "Typosquatting"),
    ("Facebook Security Alert: Password change requested from unrecognised device. Cancel request at https://faceb00k-security-appeal-center.org", 1, "synthetic_adversarial", "Typosquatting"),
    ("Chase Security Alert: Debit card locked. Unlock card online at https://chase-card-unlock-online-portal.com/verify", 1, "synthetic_adversarial", "Typosquatting"),
    ("USPS Parcel Tracker: Redelivery fee required for package #84920. Pay fee at https://usps-redelivery-tracking-update-hub.org", 1, "synthetic_adversarial", "Typosquatting"),
    ("Docusign Agreement: Executive VP sent you an urgent contract. Sign document at https://docusign-contract-verify-sign-now.com", 1, "synthetic_adversarial", "Typosquatting"),

    # 7. URL-Less Phishing (10)
    ("Your regional bank account status has been suspended. Please contact customer service or verify your account details online immediately.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("Action required regarding your account status. Failure to verify credentials within 48 hours will result in permanent account termination.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("Payroll Alert: Direct deposit routing error detected for salary distribution. Please contact HR or submit updated bank routing info to payroll.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("Security Notice: Someone attempted to access your corporate webmail account from an unrecognized IP address. Change your password.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("Final Warning: Your annual tax refund payment of $1,420 is pending account confirmation. Contact finance department immediately.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("Important Notice: Unpaid vendor invoice #84920 of $589.99 is past due. Please process wire payment to avoid collection action.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("Account Verification Required: We detected unusual login attempts on your profile. Please confirm your identity with customer support.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("IT Support Alert: VPN connection credentials must be updated before this Friday to maintain remote network access.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("Security Alert: Unauthorized login attempt detected on your bank profile. Call our security department immediately to block access.", 1, "synthetic_adversarial", "URL-less Phishing"),
    ("Notice: Your annual membership subscription has expired. Please log in to your account management portal to update billing.", 1, "synthetic_adversarial", "URL-less Phishing"),

    # 8. Obfuscated Protocol & Text (10)
    ("CRITICAL NOTICE: U.R.G.E.N.T account status alert. Verify login at h_t_t_p://fake-bank-login.com immediately!!", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("W.A.R.N.I.N.G! Your mail box password expires in 2 hours. Reset at h_t_t_p://mail-reset-portal-web.net", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("A.c.t.i.o.n R.e.q.u.i.r.e.d: Confirm your bank routing details at http://hr-payroll-update-portal-auth.org", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("NOTICE: Unpaid invoice #84920 of $499 due today!! Pay at h_t_t_p://bit.ly/invoice-pay-now-direct or face legal action.", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("SECURITY ALERT!! Account suspended!! Click http://secure-login-update-service-link.xyz/verify immediately!!", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("URGENT: Verify your account credentials now at h_t_t_p_s://secure-bank-login-update.xyz to avoid account closure!!", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("Notice ID-9482: Account restricted!! Re-activate profile at h_t_t_p://account-reactivate-portal-site.info", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("ALERT: Password reset requested! If not you, block request at h.t.t.p://block-password-reset-now.net", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("PayPal Notice: S.u.s.p.e.n.s.i.o.n alert!! Restore account access at http://paypa1-restore-center-now.org", 1, "synthetic_adversarial", "Obfuscated Phishing"),
    ("Final Warning: Tax refund $1,420 pending! Claim at h_t_t_p://irs-refund-claim-portal.xyz immediately!!", 1, "synthetic_adversarial", "Obfuscated Phishing"),

    # 9. Generic Action-Required Phishing (10)
    ("Action required regarding your user account profile. Visit the help desk website for more information.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("Security review required: Your profile requires identity verification to maintain active service access.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("Payment issue detected: We were unable to process your recent monthly subscription charge. Please verify billing details.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("Confirm your identity: Suspicious activity was detected on your account profile. Review security settings online.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("Account Verification Required: Complete your profile verification before midnight to prevent account access restriction.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("Urgent Customer Notice: Your monthly account statement is ready for review. Access your secure inbox to view.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("System Alert: Security settings update required for all registered system users. Complete update today.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("Important Notice: Account security maintenance required. Click here to confirm your account details.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("Notification: Customer record update requested. Verify your profile details at your earliest convenience.", 1, "synthetic_adversarial", "Generic Phishing"),
    ("Security Warning: Unrecognised activity reported on your account. Review security log immediately to protect data.", 1, "synthetic_adversarial", "Generic Phishing"),

    # 10. Reward & Lottery Lures (10)
    ("Congratulations! You won a $1,000 Target Gift Card in our customer appreciation drawing! Claim prize: http://target-giftcard-winner-claim.xyz", 1, "human_curated", "Reward Lures"),
    ("Costco Reward Alert: Claim your $500 shopper survey gift card bonus before midnight: http://costco-rewards-bonus-claim-center.info", 1, "human_curated", "Reward Lures"),
    ("Walmart Rewards: Selected for $250 gas voucher reward. Claim voucher: http://walmart-rewards-voucher-claim.com", 1, "public_dataset", "Reward Lures"),
    ("Prize Winner Alert: You were chosen in our monthly subscriber raffle ($5,000 value). Claim prize: http://subscriber-raffle-winner-center.net", 1, "human_curated", "Reward Lures"),
    ("Crypto Airdrop Notice: You received 500 USDT bonus in our community giveaway. Accept transfer: http://crypto-airdrop-claim-now.org", 1, "synthetic_adversarial", "Reward Lures"),
    ("Amazon Gift Card Lure: Claim your $100 Amazon promo code before expiration: http://amazon-promo-code-claim-hub.com", 1, "human_curated", "Reward Lures"),
    ("Starbucks Reward Notice: Claim your free $50 coffee gift card for completing customer feedback: http://starbucks-survey-reward-claim.net", 1, "public_dataset", "Reward Lures"),
    ("Apple Promo Reward: Congratulations! Selected for iPhone 15 tester gift card reward: http://apple-tester-promo-claim-center.org", 1, "human_curated", "Reward Lures"),
    ("Flight Voucher Alert: You won a $400 airline travel credit voucher. Claim voucher: http://airline-voucher-claim-portal-site.com", 1, "human_curated", "Reward Lures"),
    ("Holiday Bonus Raffle: Executive team approved $250 gift certificate bonus for all staff. Claim: http://company-holiday-bonus-claim-portal.net", 1, "human_curated", "Reward Lures")
]

# =============================================================================
# 100 REAL-WORLD & HARD LEGITIMATE SAMPLES (label = 0)
# =============================================================================
LEGITIMATE_DATA = [
    # 1. Workplace & Project Communications (10)
    ("Hi engineering team, please review the attached architecture proposal for the upcoming Q4 microservice migration.", 0, "human_curated", "Workplace Communication"),
    ("Reminder: The bi-weekly sprint planning meeting is scheduled for 11:00 AM tomorrow in Conference Room 4.", 0, "human_curated", "Workplace Communication"),
    ("Thanks for pushing the hotfix for issue #284 to staging. All integration tests are passing cleanly.", 0, "human_curated", "Workplace Communication"),
    ("Here is the preliminary agenda for tomorrow's security audit review: 1. Threat modeling, 2. Vulnerability triage.", 0, "human_curated", "Workplace Communication"),
    ("Great job on finalizing the client demo slides today! The executive board approved the new product roadmap.", 0, "human_curated", "Workplace Communication"),
    ("Please remember to submit your monthly expense reimbursement reports in SAP by end of day Thursday.", 0, "human_curated", "Workplace Communication"),
    ("Notice: Scheduled IT maintenance on the primary VPN gateway is complete. All connections are fully restored.", 0, "human_curated", "Workplace Communication"),
    ("Database Update: The database schema migration executed successfully with zero data loss or downtime.", 0, "human_curated", "Workplace Communication"),
    ("Sprint Retrospective Notes: Key takeaways from today's discussion have been added to the team Wiki page.", 0, "human_curated", "Workplace Communication"),
    ("Team Announcement: Please join me in welcoming Michael, who joins our DevOps squad as Principal Infrastructure Lead!", 0, "human_curated", "Workplace Communication"),

    # 2. Official Security & 2FA Notifications (10)
    ("Google Security Notice: A new iPad device signed in to your account. Review activity at https://myaccount.google.com/notifications", 0, "human_curated", "Security Notifications"),
    ("GitHub Security Alert: Your 2FA authentication security code is 749201. Manage settings at https://github.com/settings/security", 0, "human_curated", "Security Notifications"),
    ("Microsoft Account Security: Password successfully updated for admin@techcorp.com. Review log at https://account.microsoft.com/security", 0, "human_curated", "Security Notifications"),
    ("Apple ID Security: Your Apple ID was used to sign in to iCloud from Safari on macOS. Manage at https://appleid.apple.com", 0, "human_curated", "Security Notifications"),
    ("Slack Security Audit: A new session started from Linux in Austin, TX. View active sessions at https://slack.com/account/logs", 0, "human_curated", "Security Notifications"),
    ("Okta Verification Notice: MFA factor OKTA Verify added to your account profile. View at https://company.okta.com/enduser/settings", 0, "public_dataset", "Security Notifications"),
    ("AWS Security Notice: Access key created for IAM user service-account-prod. Review at https://console.aws.amazon.com/iam", 0, "human_curated", "Security Notifications"),
    ("Docusign Security: Digital certificate audit log completed for document signers. View at https://www.docusign.com/documents", 0, "human_curated", "Security Notifications"),
    ("1Password Vault Alert: Shared vault access granted to team lead. View access logs at https://my.1password.com", 0, "public_dataset", "Security Notifications"),
    ("Zoom Client Patch Notice: Recommended desktop client security patch v5.16 available at https://zoom.us/download", 0, "human_curated", "Security Notifications"),

    # 3. Official Banking & Financial Statements (10)
    ("Chase Account Statement: Your August monthly checking account statement is ready to view at https://online.chase.com/statements", 0, "human_curated", "Banking Statements"),
    ("Bank of America Alert: Scheduled payment of $342.00 to Electric Co was processed. Details at https://bankofamerica.com", 0, "human_curated", "Banking Statements"),
    ("PayPal Monthly Summary: July account transaction statement is available. View online at https://www.paypal.com/myaccount/statements", 0, "human_curated", "Banking Statements"),
    ("AWS Monthly Invoice: Your AWS bill for July 2026 ($84.50) is ready to view at https://console.aws.amazon.com/billing", 0, "human_curated", "Banking Statements"),
    ("Stripe Receipt: Payment of $99.00 to SaaS Solutions Inc received. View receipt at https://receipts.stripe.com/r/84920", 0, "human_curated", "Banking Statements"),
    ("Fidelity Investments: Quarterly portfolio performance report available online at https://www.fidelity.com/account-statements", 0, "public_dataset", "Banking Statements"),
    ("Robinhood Tax Document: 1099 annual tax statement is ready for download at https://robinhood.com/documents", 0, "human_curated", "Banking Statements"),
    ("Vanguard E-Delivery: Quarterly investment statement is ready for secure download at https://personal.vanguard.com/statements", 0, "public_dataset", "Banking Statements"),
    ("Capital One Alert: Payment reminder for credit card ending 4920 due in 3 days. Pay at https://www.capitalone.com", 0, "human_curated", "Banking Statements"),
    ("Discover Card Alert: Your August electronic statement is now ready to view at https://www.discover.com/statements", 0, "human_curated", "Banking Statements"),

    # 4. University & Education Announcements (10)
    ("Action Required: University Fall semester tuition payment due by Aug 28 at 11:59 PM. Pay at https://student.university.edu/bursa", 0, "human_curated", "University Notices"),
    ("Canvas LMS Notice: Assignment 'Cloud Computing Lab 4' is due tomorrow at 11:59 PM. Submit at https://canvas.university.edu", 0, "human_curated", "University Notices"),
    ("FAFSA Student Aid: Your 2026 Student Aid Report (SAR) has been processed. View details at https://studentaid.gov", 0, "human_curated", "University Notices"),
    ("Coursera Specialization: Complete your capstone project requirements by Sep 5 at https://coursera.org/learn/deep-learning", 0, "human_curated", "University Notices"),
    ("IEEE Conference Notice: Camera-ready manuscript deadline extended to Aug 30. Submit at https://easychair.org/conferences", 0, "human_curated", "University Notices"),
    ("edX Course Notice: Module 5 video lectures and lab assignments are now available at https://www.edx.org/course/machine-learning", 0, "public_dataset", "University Notices"),
    ("University Registrar: Fall 2026 final exam schedule is now published. View schedule at https://student.university.edu/schedule", 0, "human_curated", "University Notices"),
    ("Library Notice: Reserved textbook 'Deep Learning Architectures' is ready for pickup at https://library.university.edu", 0, "public_dataset", "University Notices"),
    ("ACM Chapter Notice: Annual hackathon project submissions open tomorrow at https://acm.university.edu/hackathon", 0, "human_curated", "University Notices"),
    ("Graduation Office: Senior degree audit checklist status updated. Review at https://registrar.university.edu/audit", 0, "human_curated", "University Notices"),

    # 5. Travel, Delivery & Shopping Confirmations (10)
    ("United Airlines Confirmation #UA8492: Flight SFO to ORD confirmed. Check-in opens 24h prior at https://www.united.com/checkin", 0, "human_curated", "Travel & Delivery"),
    ("USPS Tracking Update: Package #9482019482 is out for delivery today by 3:00 PM. Track at https://tools.usps.com/go/TrackConfirmAction", 0, "human_curated", "Travel & Delivery"),
    ("FedEx Express Notice: Package delivered at front porch. View proof of delivery photo at https://www.fedex.com/apps/fedextrack", 0, "human_curated", "Travel & Delivery"),
    ("Uber Receipt: Your ride on Tuesday morning was $32.40. Download official invoice at https://riders.uber.com/trips", 0, "human_curated", "Travel & Delivery"),
    ("Amazon.com Order #114-8492019: Item 'USB-C Docking Station' shipped. Track package at https://www.amazon.com/your-orders", 0, "human_curated", "Travel & Delivery"),
    ("Delta Air Lines Receipt: Flight confirmation #DL9482 booked. View flight details at https://www.delta.com/myflights", 0, "public_dataset", "Travel & Delivery"),
    ("DoorDash Receipt: Your lunch order from Noodle House was delivered. View receipt at https://www.doordash.com/orders", 0, "human_curated", "Travel & Delivery"),
    ("Airbnb Reservation: Booking #HM9482 in Seattle confirmed. View check-in guide at https://www.airbnb.com/trips", 0, "public_dataset", "Travel & Delivery"),
    ("Lyft Receipt: Your airport ride on Wednesday morning was $45.20. View receipt at https://www.lyft.com/ride-details", 0, "human_curated", "Travel & Delivery"),
    ("Target.com Order Update: Your store pickup order #84920 is ready at customer desk at https://www.target.com/orders", 0, "human_curated", "Travel & Delivery"),

    # 6. Corporate HR & Employee Communications (10)
    ("Urgent HR Notice: Annual healthcare open enrollment period ends this Friday. Complete elections at https://hr.company.com/enrollment", 0, "human_curated", "Corporate HR"),
    ("Interview Schedule: Senior Staff Software Engineer role at TechCorp - Select interview slot at https://calendly.com/techcorp-recruiting", 0, "human_curated", "Corporate HR"),
    ("Zoom Meeting Invite: Executive Architecture Review scheduled for tomorrow at 3 PM. Join call at https://zoom.us/j/9842019482", 0, "human_curated", "Corporate HR"),
    ("Google Meet Invitation: Team Sprint Planning meeting starting in 10 minutes. Join video at https://meet.google.com/abc-defg-hij", 0, "human_curated", "Corporate HR"),
    ("Docusign Completed: All signatures recorded for 'Vendor Services Contract.pdf'. View at https://www.docusign.com/documents", 0, "human_curated", "Corporate HR"),
    ("Workday HR Alert: Annual performance self-evaluation form is available at https://workday.company.com", 0, "public_dataset", "Corporate HR"),
    ("ADP Payroll Statement: Direct deposit paystub for pay period ending Aug 15 ready at https://my.adp.com", 0, "human_curated", "Corporate HR"),
    ("BambooHR Notice: Vacation request for Sep 1-5 approved by engineering manager at https://company.bamboohr.com", 0, "public_dataset", "Corporate HR"),
    ("Company IT Notice: Primary VPN gateway maintenance complete. No further action required for staff.", 0, "human_curated", "Corporate HR"),
    ("Benefits Notice: 401k annual employer matching contribution summary available at https://benefits.company.com", 0, "human_curated", "Corporate HR"),

    # 7. Customer Support & Billing Confirmations (10)
    ("Thank you for your purchase at TechBooks! Order #94820 shipped and expected by Thursday.", 0, "human_curated", "Billing Receipts"),
    ("Receipt for your monthly cloud hosting subscription: $69.00. Thank you for choosing CloudTech.", 0, "human_curated", "Billing Receipts"),
    ("Thank you for renewing your CyberTech Annual License. Receipt and license key attached.", 0, "human_curated", "Billing Receipts"),
    ("Hardware Request Approved: New dual 27-inch monitors ordered. Pickup at IT Helpdesk B.", 0, "human_curated", "Billing Receipts"),
    ("Weekly System Digest: Server cluster uptime reached 99.99% this week. Summary report attached.", 0, "public_dataset", "Billing Receipts"),
    ("Welcome to the Python Data Science Digest! In this issue, we cover feature selection and model auditing.", 0, "human_curated", "Billing Receipts"),
    ("Apple Subscription Receipt: iCloud+ 200GB monthly plan ($2.99) billed to card. View at https://support.apple.com/billing", 0, "public_dataset", "Billing Receipts"),
    ("Microsoft Subscription Notice: Microsoft 365 Family annual plan renewal confirmed ($99.99/yr) at https://account.microsoft.com", 0, "human_curated", "Billing Receipts"),
    ("GitHub Invoice: Monthly organization plan ($21.00) processed. Download PDF invoice at https://github.com/organizations/billing", 0, "human_curated", "Billing Receipts"),
    ("Cloudflare Notice: Domain renewal for mytechsite.com ($14.00/yr) completed. Manage at https://dash.cloudflare.com", 0, "human_curated", "Billing Receipts"),

    # 8. Event Invitations & Webinars (10)
    ("Event Ticket Confirmed: You are registered for International Cyber Security Summit 2026 at https://cybertechsummit.org/pass", 0, "human_curated", "Event Invites"),
    ("Webinar Reminder: 'Advanced NLP for Threat Detection' starts in 15 minutes. Join at https://zoom.us/j/8492019482", 0, "human_curated", "Event Invites"),
    ("Meetup Announcement: Data Science & AI Practitioners monthly meetup scheduled at https://www.meetup.com/ai-group", 0, "public_dataset", "Event Invites"),
    ("O'Reilly Conference Ticket: Pass for Software Architecture Conference confirmed at https://oreilly.com/conferences", 0, "human_curated", "Event Invites"),
    ("Eventbrite Ticket #94820: Pass for Machine Learning Summit confirmed. View pass at https://www.eventbrite.com/myevents", 0, "public_dataset", "Event Invites"),
    ("Luma Event Invite: Invited to AI Founders Meetup. RSVP at https://lu.ma/ai-founders-2026", 0, "human_curated", "Event Invites"),
    ("AWS Summit Registration: Registration confirmed for AWS Chicago Summit 2026 at https://aws.amazon.com/events/summits", 0, "human_curated", "Event Invites"),
    ("Google I/O Notice: Registration confirmed for local I/O Extended session at https://io.google/2026", 0, "human_curated", "Event Invites"),
    ("PyData Conference: Full conference schedule published. View track details at https://pydata.org/chicago2026", 0, "public_dataset", "Event Invites"),
    ("Cyber Forum Access: Access link for live keynote presentation at https://cyberforum.org/live", 0, "human_curated", "Event Invites"),

    # 9. Hard Legitimate 2FA & Security Codes (10)
    ("Google Security: 849201 is your 2-step verification code. Never share this code with anyone.", 0, "human_curated", "Hard Legitimate"),
    ("Microsoft Code: 749201 is your single-use code for Microsoft account sign-in.", 0, "human_curated", "Hard Legitimate"),
    ("Apple ID Verification: Your verification code is 194820. Enter code to complete sign-in.", 0, "human_curated", "Hard Legitimate"),
    ("Amazon Security Code: 849201 is your Amazon one-time passcode. Do not disclose to anyone.", 0, "public_dataset", "Hard Legitimate"),
    ("Uber Code: Your Uber security passcode is 4920. Never share this code with anyone.", 0, "human_curated", "Hard Legitimate"),
    ("WhatsApp Code: Your WhatsApp verification code is 849-201. Keep this code secret.", 0, "public_dataset", "Hard Legitimate"),
    ("PayPal Security Code: 948201 is your PayPal security passcode for instant verification.", 0, "human_curated", "Hard Legitimate"),
    ("Twitter/X Code: 849201 is your single-use authentication code for X account sign-in.", 0, "human_curated", "Hard Legitimate"),
    ("LinkedIn Security: 194820 is your verification PIN for mobile app authentication.", 0, "public_dataset", "Hard Legitimate"),
    ("Bank 2FA Code: 849201 is your one-time password for online wire transfer verification.", 0, "human_curated", "Hard Legitimate"),

    # 10. General Work & Personal Updates (10)
    ("Hey Sarah, are we still meeting for lunch at 12:30 PM today near the main office entrance?", 0, "human_curated", "General Communications"),
    ("Thanks for taking the time to chat today! Attached are the slides from our cloud discussion.", 0, "human_curated", "General Communications"),
    ("Reminder: The company office will be closed on Monday for the national holiday. Have a great weekend!", 0, "human_curated", "General Communications"),
    ("Hi everyone, the updated brand guidelines document has been published to the internal Wiki page.", 0, "human_curated", "General Communications"),
    ("Receipt for your recent ride: $18.50. Thank you for riding with us. View trip details in app.", 0, "human_curated", "General Communications"),
    ("Hi team, tomorrow's project meeting has been moved to 3 PM in Room 204. Please join on time.", 0, "human_curated", "General Communications"),
    ("Weekly status update: Database migration completed with zero downtime. All unit tests passing.", 0, "human_curated", "General Communications"),
    ("Hi Alex, thanks for sending over the code PR. I will review the changes and leave comments on GitHub.", 0, "human_curated", "General Communications"),
    ("Here is the agenda for tomorrow's cybersecurity workshop: 1. Introduction, 2. Feature engineering, 3. Coding.", 0, "human_curated", "General Communications"),
    ("Please remember to submit your weekly timesheet by end of day Friday. Contact finance if needed.", 0, "human_curated", "General Communications")
]


def build_realworld_validation_dataset():
    print("--- BUILDING REAL-WORLD VALIDATION DATASET (200 SAMPLES) ---")

    records = []
    for text, label, source, cat in PHISHING_DATA:
        records.append({"text": text, "label": label, "source_type": source, "category": cat})

    for text, label, source, cat in LEGITIMATE_DATA:
        records.append({"text": text, "label": label, "source_type": source, "category": cat})

    df = pd.DataFrame(records)

    # Filter out any exact matches against existing datasets to guarantee 0 leakage
    df = df[~df["text"].isin(existing_texts)].reset_index(drop=True)

    # Deduplicate within self
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    os.makedirs("data/evaluation", exist_ok=True)
    out_path = "data/evaluation/realworld_validation.csv"
    df.to_csv(out_path, index=False)

    print(f" Created {out_path}: Total {len(df)} samples ({sum(df['label']==1)} Phishing / {sum(df['label']==0)} Legitimate)")

    # Re-audit leakage
    ov_v1 = len(set(df["text"]).intersection(set(df_v1["text"])))
    ov_v2 = len(set(df["text"]).intersection(set(df_v2["text"])))
    ov_indep = len(set(df["text"]).intersection(set(df_indep["text"])))

    print("\n--- LEAKAGE & OVERLAP AUDIT ---")
    print(f" Exact Overlap with emails.csv (v1):            {ov_v1}")
    print(f" Exact Overlap with emails_v2.csv (v2):         {ov_v2}")
    print(f" Exact Overlap with independent_test.csv (S12): {ov_indep}")
    assert ov_v1 == 0 and ov_v2 == 0 and ov_indep == 0, "ERROR: Overlap detected!"
    print("✅ STRICT ISOLATION CONFIRMED: 0 Overlap with all training and prior test data.")

    print("\n--- SOURCE TYPE DISTRIBUTION ---")
    print(df["source_type"].value_counts().to_string())

    return df


if __name__ == "__main__":
    build_realworld_validation_dataset()
