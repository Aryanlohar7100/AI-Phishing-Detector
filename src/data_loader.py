"""
Data Loader Module for AI Phishing Email Detector.
Handles dataset loading, synthetic sample generation for testing, and train/test splitting.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Sample email dataset for out-of-the-box experimentation
SAMPLE_EMAILS = [
    # --- PHISHING EMAILS (label = 1) ---
    {
        "text": "URGENT: Your PayPal account has been suspended! Please click http://paypa1-security-verify.com to verify your identity within 24 hours or your account will be permanently locked.",
        "label": 1
    },
    {
        "text": "Dear customer, we detected unusual login activity on your bank account from IP 192.168.1.1. Confirm your credentials immediately at http://secure-bank-login-update.net/verify",
        "label": 1
    },
    {
        "text": "FINAL NOTICE: You have an unpaid invoice of $499.00. Download the attached receipt or click http://bit.ly/invoice-pay-now to prevent legal action.",
        "label": 1
    },
    {
        "text": "Congratulations! You have won $10,000 in the Amazon Annual Rewards Raffle. Claim your prize now at http://amazon-rewards-winner.xyz before deadline!",
        "label": 1
    },
    {
        "text": "IT Helpdesk Alert: Your email password expires today. Click http://company-mail-reset-portal.org/login to keep your current password.",
        "label": 1
    },
    {
        "text": "HR Notice: Direct deposit payroll update required immediately. Verify your bank account details at http://hr-payroll-portal.info to avoid salary delay.",
        "label": 1
    },
    {
        "text": "Security Warning: Someone accessed your Microsoft 365 account. If this was not you, reset your password now at http://msofice365-security-check.com",
        "label": 1
    },
    {
        "text": "Urgent Action Required! Your Netflix subscription payment failed. Update billing info at http://netflix-billing-update-center.com or service will terminate.",
        "label": 1
    },
    {
        "text": "You have 1 new encrypted voicemail from CEO. Click http://voicemail-listen-player.online to listen to the audio file.",
        "label": 1
    },
    {
        "text": "Tax Refund Notification: IRS detected an overpayment of $1,250. Click http://irs-tax-refund-gov-claim.com to submit your bank info for refund deposit.",
        "label": 1
    },
    {
        "text": "Account Security Alert: Suspicious transaction of $850.00 processed on your credit card. Cancel transaction here: http://card-alert-verify.com",
        "label": 1
    },
    {
        "text": "Important Notice: Your cloud storage is 99% full. Upgrade for free today by logging in at http://cloud-storage-login-bonus.net",
        "label": 1
    },
    {
        "text": "WARNING: Your Apple ID is temporarily locked due to multiple failed login attempts. Unlock now: http://appleid-unlock-support-team.com",
        "label": 1
    },
    {
        "text": "Shipping Notification: Package delivery failed due to incorrect address. Pay $2.99 redelivery fee at http://usps-redelivery-tracking-update.org",
        "label": 1
    },
    {
        "text": "Action Required: Confirm your wire transfer of $4,500. If unauthorized, stop transaction immediately at http://wire-transfer-cancel-portal.com",
        "label": 1
    },

    # --- LEGITIMATE EMAILS (label = 0) ---
    {
        "text": "Hi team, please find attached the quarterly project status report for Q3. Let me know if you have any questions before our meeting tomorrow.",
        "label": 0
    },
    {
        "text": "Reminder: We have our weekly team sync scheduled for Wednesday at 10:00 AM in Conference Room B and via Zoom link.",
        "label": 0
    },
    {
        "text": "Thank you for your recent purchase at BookStore! Your order #84920 has been shipped and is expected to arrive by Friday.",
        "label": 0
    },
    {
        "text": "Hi Aryan, thanks for sending over the updated code pull request. I will review the changes and leave comments on GitHub shortly.",
        "label": 0
    },
    {
        "text": "Here is the agenda for tomorrow's cybersecurity workshop: 1. Introduction to ML, 2. Feature engineering, 3. Hands-on coding session.",
        "label": 0
    },
    {
        "text": "Your monthly utility bill statement for July is now available in your online account. Total balance: $64.20 due on August 25.",
        "label": 0
    },
    {
        "text": "Great job on the presentation today! The client was very impressed with the proposed system architecture and project timeline.",
        "label": 0
    },
    {
        "text": "Please remember to submit your weekly timesheet by end of day Friday. Contact finance if you have any questions.",
        "label": 0
    },
    {
        "text": "Hi team, the office internet maintenance is complete. All internal servers and VPN connections are now fully operational.",
        "label": 0
    },
    {
        "text": "Receipt for your recent ride: $18.50. Thank you for riding with us. View your trip details in the app anytime.",
        "label": 0
    },
    {
        "text": "Welcome to the Python Data Science newsletter! In this edition, we explore scikit-learn models and feature extraction techniques.",
        "label": 0
    },
    {
        "text": "Hey, are we still meeting for lunch at 12:30 PM today near the main office entrance?",
        "label": 0
    },
    {
        "text": "Project update: The database migration was successful with zero downtime. All automated tests are passing.",
        "label": 0
    },
    {
        "text": "Notes from today's sprint planning: Sprint goals set for feature engineering module and baseline model evaluation.",
        "label": 0
    },
    {
        "text": "Thank you for subscribing to CyberTech Monthly. Here is your receipt and subscription confirmation.",
        "label": 0
    }
]


def generate_expanded_sample_data() -> pd.DataFrame:
    """
    Generates an expanded sample dataset of 120 emails by duplicating and slightly 
    modifying base samples to allow robust train/test splitting out of the box.
    """
    records = []
    # Duplicate base samples with slight variation to create 120 total samples
    for i in range(4):
        for sample in SAMPLE_EMAILS:
            text = sample["text"]
            if i > 0:
                text = f"[Ref {i+100}] " + text
            records.append({"text": text, "label": sample["label"]})
    
    return pd.DataFrame(records)


def load_dataset(file_path: str = "data/raw/emails.csv") -> pd.DataFrame:
    """
    Loads raw CSV dataset. If dataset does not exist, automatically creates a sample dataset.
    
    Args:
        file_path: Path to the dataset CSV file.
        
    Returns:
        DataFrame containing 'text' and 'label' columns.
    """
    if not os.path.exists(file_path):
        print(f"Dataset not found at {file_path}. Generating starter dataset...")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df_sample = generate_expanded_sample_data()
        df_sample.to_csv(file_path, index=False)
        print(f"Starter dataset created at {file_path} with {len(df_sample)} rows.")
    
    df = pd.read_csv(file_path)
    
    # Validation
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Dataset at {file_path} must contain 'text' and 'label' columns.")
        
    # Clean nulls
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)
    
    return df


def prepare_train_test_splits(
    file_path: str = "data/raw/emails.csv",
    output_dir: str = "data/processed",
    test_size: float = 0.2,
    random_state: int = 42
):
    """
    Loads raw dataset, performs train/test split, and saves processed CSV splits.
    
    Args:
        file_path: Path to raw dataset CSV.
        output_dir: Directory where train.csv and test.csv will be saved.
        test_size: Proportion of test dataset (default 0.2 = 20%).
        random_state: Fixed random seed for reproducible splits.
    """
    df = load_dataset(file_path)
    
    # Stratified train/test split on DataFrame
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"]
    )
    
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    return train_df, test_df


if __name__ == "__main__":
    from src.preprocessor import TextPreprocessor
    from src.feature_extractor import CyberFeatureExtractor

    print("--- DATASET TRAIN/TEST SPLIT VERIFICATION ---")

    # 1. Load full raw dataset
    raw_df = load_dataset("data/raw/emails.csv")
    total_samples = len(raw_df)

    # 2. Separate Raw Text and Target Labels (y)
    raw_text = raw_df["text"]
    y_all = raw_df["label"].values

    # 3. Preprocess Text
    preprocessor = TextPreprocessor()
    cleaned_text = preprocessor.transform_series(raw_text)

    # 4. Extract Features (X matrix)
    extractor = CyberFeatureExtractor(max_tfidf_features=1000, ngram_range=(1, 2))
    X_all, _ = extractor.fit_transform(cleaned_text, raw_text)

    # 5. Perform Train/Test Split on Features (X) and Labels (y)
    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        random_state=42,
        stratify=y_all
    )

    # 6. Concise Verification Metrics Printout
    phishing_train = sum(y_train == 1)
    legit_train = sum(y_train == 0)
    phishing_test = sum(y_test == 1)
    legit_test = sum(y_test == 0)

    print(f"Total Samples: {total_samples}")
    print(f"Training Samples (X_train, y_train): {X_train.shape[0]}")
    print(f"Testing Samples  (X_test, y_test):  {X_test.shape[0]}")
    print(f"Feature Count per Sample:            {X_train.shape[1]}")
    print("\nClass Distribution:")
    print(f"  - Training Set: {phishing_train} Phishing (1), {legit_train} Legitimate (0)")
    print(f"  - Testing Set:  {phishing_test} Phishing (1), {legit_test} Legitimate (0)")

