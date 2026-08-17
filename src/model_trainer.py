"""
Leakage-Safe Model Trainer & Evaluation Pipeline (Step 9).
Trains Logistic Regression on upgraded dataset (data/raw/emails.csv) with Feature Engineering 2.0.
Performs 5-Fold Stratified Cross-Validation, Unseen Test Evaluation, Phishing Safety Analysis,
Diagnostic Sets, Error Analysis, and Model Persistence.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.data_loader import load_dataset
from src.preprocessor import TextPreprocessor
from src.feature_extractor import CyberFeatureExtractor


def save_trained_artifacts(model, extractor, model_dir: str = "models"):
    """
    Saves the trained Logistic Regression model and fitted CyberFeatureExtractor to disk.
    """
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "phishing_model.joblib")
    vectorizer_path = os.path.join(model_dir, "tfidf_vectorizer.joblib")

    joblib.dump(model, model_path)
    joblib.dump(extractor, vectorizer_path)

    print(f"\n--- MODEL PERSISTENCE SUCCESS ---")
    print(f" Saved trained Logistic Regression model to: {model_path}")
    print(f" Saved fitted Feature Extractor to:         {vectorizer_path}")

    return model_path, vectorizer_path


def verify_saved_artifacts(model_path: str = "models/phishing_model.joblib", vectorizer_path: str = "models/tfidf_vectorizer.joblib"):
    """
    Verifies that saved artifacts exist, reloads them, and performs test predictions.
    """
    print("\n--- MODEL LOAD VERIFICATION ---")

    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError("Model files missing from disk!")

    print(f" Checked file existence: Found {model_path}")
    print(f" Checked file existence: Found {vectorizer_path}")

    loaded_model = joblib.load(model_path)
    loaded_extractor = joblib.load(vectorizer_path)
    preprocessor = TextPreprocessor()

    print(" Loaded model and vectorizer successfully from disk without retraining.")

    test_email = (
        "URGENT: Your PayPal account has been suspended! "
        "Click http://paypa1-security-verify.com within 24 hours to restore access."
    )
    raw_series = pd.Series([test_email])
    cleaned_series = preprocessor.transform_series(raw_series)
    X_test_sample, _ = loaded_extractor.transform(cleaned_series, raw_series)

    predicted_class = loaded_model.predict(X_test_sample)[0]
    predicted_proba = loaded_model.predict_proba(X_test_sample)[0][1]

    print("\n--- TEST PREDICTION WITH RELOADED MODEL ---")
    print(f"Input Text:  \"{test_email[:75]}...\"")
    print(f"Prediction:  {'Phishing (1)' if predicted_class == 1 else 'Legitimate (0)'}")
    print(f"Risk Score:  {predicted_proba * 100:.2f}%")


def perform_5fold_cv(train_df: pd.DataFrame, n_splits: int = 5, random_state: int = 42) -> dict:
    """
    Performs 5-Fold Stratified Cross-Validation strictly inside the training set.
    Each fold fits the TF-IDF feature extractor ONLY on the fold's training split.
    """
    print(f"\n--- STEP 5: PERFORMING {n_splits}-FOLD STRATIFIED CROSS-VALIDATION (TRAINING SET ONLY) ---")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_accuracies, fold_precisions, fold_recalls, fold_f1s = [], [], [], []

    X_texts = train_df["text"].reset_index(drop=True)
    y_labels = train_df["label"].reset_index(drop=True).values

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_texts, y_labels), 1):
        fold_train_text, fold_val_text = X_texts.iloc[train_idx], X_texts.iloc[val_idx]
        y_fold_train, y_fold_val = y_labels[train_idx], y_labels[val_idx]

        prep = TextPreprocessor()
        fold_train_clean = prep.transform_series(fold_train_text)
        fold_val_clean = prep.transform_series(fold_val_text)

        ext = CyberFeatureExtractor(max_tfidf_features=1000, ngram_range=(1, 2))
        X_fold_tr, _ = ext.fit_transform(fold_train_clean, fold_train_text)
        X_fold_val, _ = ext.transform(fold_val_clean, fold_val_text)

        clf = LogisticRegression(class_weight="balanced", random_state=random_state, max_iter=1000)
        clf.fit(X_fold_tr, y_fold_train)

        y_fold_pred = clf.predict(X_fold_val)

        acc = accuracy_score(y_fold_val, y_fold_pred)
        prec = precision_score(y_fold_val, y_fold_pred, zero_division=0)
        rec = recall_score(y_fold_val, y_fold_pred, zero_division=0)
        f1 = f1_score(y_fold_val, y_fold_pred, zero_division=0)

        fold_accuracies.append(acc)
        fold_precisions.append(prec)
        fold_recalls.append(rec)
        fold_f1s.append(f1)

        print(f" Fold {fold_idx}: Accuracy={acc:.4f} | Precision={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f}")

    cv_results = {
        "mean_accuracy": float(np.mean(fold_accuracies)),
        "std_accuracy": float(np.std(fold_accuracies)),
        "mean_precision": float(np.mean(fold_precisions)),
        "std_precision": float(np.std(fold_precisions)),
        "mean_recall": float(np.mean(fold_recalls)),
        "std_recall": float(np.std(fold_recalls)),
        "mean_f1": float(np.mean(fold_f1s)),
        "std_f1": float(np.std(fold_f1s))
    }

    print("\n--- 5-FOLD CV METRICS SUMMARY (TRAINING DATA ONLY) ---")
    print(f" Mean Accuracy:  {cv_results['mean_accuracy']:.4f} ± {cv_results['std_accuracy']:.4f}")
    print(f" Mean Precision: {cv_results['mean_precision']:.4f} ± {cv_results['std_precision']:.4f}")
    print(f" Mean Recall:    {cv_results['mean_recall']:.4f} ± {cv_results['std_recall']:.4f}")
    print(f" Mean F1-Score:  {cv_results['mean_f1']:.4f} ± {cv_results['std_f1']:.4f}")

    return cv_results


def evaluate_diagnostic_sets(model, extractor, preprocessor):
    """
    Evaluates Hard Legitimate and Phishing Diagnostic sets without updating model parameters.
    """
    print("\n==================== DIAGNOSTIC EVALUATION SETS ====================")

    hard_legit_examples = [
        ("A. University Deadline", "Today is the final day to register for the National Entrepreneurship Challenge. Register at https://www.ecell.in/nec/register", 0),
        ("B. GitHub 2FA Code", "Your GitHub 2FA authentication code is available. Manage your security settings at https://github.com/settings/security", 0),
        ("C. Bank Statement Notice", "Your monthly account statement is now available online at https://online.example-bank.com/statements", 0),
        ("D. Delivery Tracker", "Your package is out for delivery today. Track your shipment at https://tracking.example.com", 0),
        ("E. Normal Work Update", "Hi team, tomorrow's project meeting has been moved to 3 PM. Please join the meeting on time.", 0)
    ]

    phishing_diagnostic_examples = [
        ("1. Account Suspension + URL", "URGENT: Your PayPal account has been suspended! Verify your identity at http://paypa1-security-verify.com within 24 hours.", 1),
        ("2. Password Reset + Urgency", "Security Warning: Someone accessed your account. Reset your password immediately at http://company-mail-reset-portal.org/login", 1),
        ("3. Financial Reward + Link", "Congratulations! You have won a $500 reward. Claim your prize immediately at http://claim-reward-example.com", 1),
        ("4. Fake Security Update", "Zoom Security Update: Update your desktop client immediately to patch zero-day vulnerability at http://zoom-update-security-patch.net", 1),
        ("5. Credential Theft Threat", "Payroll Department: Direct deposit routing error detected. Re-enter your bank routing info at http://hr-payroll-portal.info", 1)
    ]

    print("\n🟢 HARD LEGITIMATE DIAGNOSTIC EVALUATION (Target = Legitimate 0):")
    for tag, text, target in hard_legit_examples:
        raw_s = pd.Series([text])
        clean_s = preprocessor.transform_series(raw_s)
        X_sample, _ = extractor.transform(clean_s, raw_s)
        pred = model.predict(X_sample)[0]
        prob = model.predict_proba(X_sample)[0][1]
        status = "✅ PASS (Legitimate)" if pred == 0 else "❌ FALSE POSITIVE (Flagged)"
        print(f" {tag:<28} | Prob: {prob*100:5.1f}% | {status}")

    print("\n🔴 PHISHING DIAGNOSTIC EVALUATION (Target = Phishing 1):")
    for tag, text, target in phishing_diagnostic_examples:
        raw_s = pd.Series([text])
        clean_s = preprocessor.transform_series(raw_s)
        X_sample, _ = extractor.transform(clean_s, raw_s)
        pred = model.predict(X_sample)[0]
        prob = model.predict_proba(X_sample)[0][1]
        status = "✅ PASS (Phishing)" if pred == 1 else "❌ FALSE NEGATIVE (Missed)"
        print(f" {tag:<28} | Prob: {prob*100:5.1f}% | {status}")


def train_and_evaluate_baseline():
    """
    Step 9: Leakage-Safe Model Training & Evaluation Pipeline.
    """
    print("==================== STEP 9: LEAKAGE-SAFE MODEL TRAINING & EVALUATION ====================")

    # 1. LOAD & AUDIT DATA
    print("\n--- STEP 1: AUDITING DATASET (data/raw/emails.csv) ---")
    raw_df = load_dataset("data/raw/emails.csv")

    assert "text" in raw_df.columns and "label" in raw_df.columns, "Dataset must contain 'text' and 'label' columns!"
    empty_rows = raw_df["text"].isna().sum() + (raw_df["text"].str.strip() == "").sum()
    duplicate_rows = raw_df.duplicated(subset=["text"]).sum()
    phishing_count = (raw_df["label"] == 1).sum()
    legit_count = (raw_df["label"] == 0).sum()

    print(f"• Total Raw Samples:       {len(raw_df)}")
    print(f"• Phishing Samples (1):     {phishing_count}")
    print(f"• Legitimate Samples (0):   {legit_count}")
    print(f"• Empty/Invalid Rows:      {empty_rows}")
    print(f"• Duplicate Text Rows:     {duplicate_rows}")

    # 2. STRATIFIED TRAIN / TEST SPLIT
    print("\n--- STEP 2: STRATIFIED TRAIN / TEST SPLIT (80% Train / 20% Test) ---")
    train_df, test_df = train_test_split(
        raw_df,
        test_size=0.2,
        random_state=42,
        stratify=raw_df["label"]
    )
    print(f" Training Samples: {len(train_df)} | Test Samples: {len(test_df)} (Isolated)")

    # 3. RUN 5-FOLD CV ON TRAINING SET ONLY
    cv_results = perform_5fold_cv(train_df, n_splits=5, random_state=42)

    # 4. PREPROCESS TEXT
    print("\n--- STEP 4: PREPROCESSING TEXT ---")
    preprocessor = TextPreprocessor()
    train_cleaned = preprocessor.transform_series(train_df["text"])
    test_cleaned = preprocessor.transform_series(test_df["text"])

    # 5. FEATURE EXTRACTION 2.0 (FITTING ONLY ON TRAINING TEXT)
    print("\n--- STEP 5: FEATURE EXTRACTION 2.0 (FITTING ONLY ON TRAINING TEXT) ---")
    extractor = CyberFeatureExtractor(max_tfidf_features=1000, ngram_range=(1, 2))
    X_train, heuristics_train = extractor.fit_transform(train_cleaned, train_df["text"])
    y_train = train_df["label"].values

    # Transform test set using already-fitted training vectorizer
    X_test, heuristics_test = extractor.transform(test_cleaned, test_df["text"])
    y_test = test_df["label"].values

    tfidf_dim = len(extractor.vectorizer.get_feature_names_out())
    heuristic_dim = heuristics_train.shape[1]
    total_dim = X_train.shape[1]

    print(f" TF-IDF Features:             {tfidf_dim}")
    print(f" Cybersecurity Heuristics:    {heuristic_dim}")
    print(f" Total Combined Dimension:    {total_dim}")
    print(f" X_train shape:               {X_train.shape}")
    print(f" X_test shape:                {X_test.shape} (Transformed via train vectorizer)")

    # 6. TRAIN LOGISTIC REGRESSION MODEL
    print("\n--- STEP 6: TRAINING LOGISTIC REGRESSION MODEL ---")
    model = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    print(" Logistic Regression model trained successfully on X_train.")

    # 7. EVALUATE ON UNSEEN TEST SET
    print("\n--- STEP 7: EVALUATING ON ISOLATED UNSEEN TEST DATA ---")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = cm.ravel()

    print("\n==================== UNSEEN TEST EVALUATION METRICS ====================")
    print(f"Accuracy:  {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Precision: {prec:.4f} ({prec * 100:.2f}%)")
    print(f"Recall:    {rec:.4f} ({rec * 100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1 * 100:.2f}%)")

    print("\n--- CONFUSION MATRIX BREAKDOWN ---")
    print(f" True Positives  (TP - Phishing caught):     {tp}")
    print(f" True Negatives  (TN - Legit allowed):      {tn}")
    print(f" False Positives (FP - Legit flagged):      {fp}")
    print(f" False Negatives (FN - Phishing missed):    {fn}")

    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, target_names=["Legitimate (0)", "Phishing (1)"]))

    # 8. PHISHING-SAFETY ANALYSIS
    print("\n--- 🛡️ PHISHING-SAFETY ANALYSIS ---")
    print(f"• False Negatives (Phishing Missed): {fn} (Critical Security Risk)")
    print(f"• False Positives (Legit Flagged):  {fp} (User Nuisance Risk)")
    if fn == 0:
        print(" Zero phishing emails were missed in the test evaluation!")
    else:
        print(f" ⚠️ Warning: {fn} phishing email(s) evaded detection.")

    # 9. ERROR ANALYSIS
    print("\n--- 🔎 MISCLASSIFIED TEST EXAMPLES ANALYSIS ---")
    misclassified_indices = np.where(y_pred != y_test)[0]
    if len(misclassified_indices) == 0:
        print(" Zero test examples were misclassified on this test split!")
    else:
        test_texts = test_df["text"].reset_index(drop=True)
        for idx in misclassified_indices:
            actual = y_test[idx]
            pred = y_pred[idx]
            prob = y_proba[idx]
            txt = test_texts.iloc[idx]
            err_type = "False Positive" if pred == 1 else "False Negative"
            print(f"• [{err_type}] Actual: {actual} | Predicted: {pred} | Prob: {prob*100:.1f}%")
            print(f"  Text: \"{txt[:90]}...\"\n")

    # 10. DIAGNOSTIC EVALUATION
    evaluate_diagnostic_sets(model, extractor, preprocessor)

    # 11. MODEL PERSISTENCE & VERIFICATION
    model_path, vectorizer_path = save_trained_artifacts(model, extractor)
    verify_saved_artifacts(model_path, vectorizer_path)

    # 12. HONEST INTERPRETATION STATEMENT
    print("\n==================== HONEST PERFORMANCE INTERPRETATION ====================")
    if acc == 1.0:
        print("⚠️ NOTE ON 100% METRIC: Although the model achieved 100% accuracy on this 20% test split (102 samples),")
        print("this result is still limited by the overall dataset size (508 samples). Continuous evaluation on larger")
        print("real-world corporate email streams is necessary to assess true out-of-domain generalization.")

    return model, extractor


if __name__ == "__main__":
    train_and_evaluate_baseline()
