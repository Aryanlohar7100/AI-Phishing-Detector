"""
Leakage-Safe Training Script for Model v2 (Step 11).
Trains Logistic Regression on augmented dataset (data/raw/emails_v2.csv) with Feature Engineering 3.0.
Saves model v2 artifacts separately to models/phishing_model_v2.joblib and models/tfidf_vectorizer_v2.joblib.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from src.data_loader import load_dataset
from src.preprocessor import TextPreprocessor
from src.feature_extractor import CyberFeatureExtractor


def train_and_save_v2():
    print("==================== STEP 11: TRAINING MODEL V2 (emails_v2.csv) ====================")

    # 1. Load Data
    raw_df = pd.read_csv("data/raw/emails_v2.csv")
    print(f"Loaded data/raw/emails_v2.csv: Total {len(raw_df)} samples ({sum(raw_df['label']==1)} Phishing / {sum(raw_df['label']==0)} Legitimate)")

    # 2. Train / Test Split
    train_df, test_df = train_test_split(
        raw_df,
        test_size=0.2,
        random_state=42,
        stratify=raw_df["label"]
    )
    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)} (Isolated)")

    # 3. 5-Fold Stratified Cross-Validation on Training Data Only
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs, fold_precs, fold_recs, fold_f1s = [], [], [], []

    X_texts = train_df["text"].reset_index(drop=True)
    y_labels = train_df["label"].reset_index(drop=True).values

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_texts, y_labels), 1):
        f_tr_text, f_val_text = X_texts.iloc[train_idx], X_texts.iloc[val_idx]
        y_f_tr, y_f_val = y_labels[train_idx], y_labels[val_idx]

        prep = TextPreprocessor()
        f_tr_clean = prep.transform_series(f_tr_text)
        f_val_clean = prep.transform_series(f_val_text)

        ext = CyberFeatureExtractor(max_tfidf_features=1000, ngram_range=(1, 2))
        X_f_tr, _ = ext.fit_transform(f_tr_clean, f_tr_text)
        X_f_val, _ = ext.transform(f_val_clean, f_val_text)

        clf = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
        clf.fit(X_f_tr, y_f_tr)

        y_f_pred = clf.predict(X_f_val)
        fold_accs.append(accuracy_score(y_f_val, y_f_pred))
        fold_precs.append(precision_score(y_f_val, y_f_pred, zero_division=0))
        fold_recs.append(recall_score(y_f_val, y_f_pred, zero_division=0))
        fold_f1s.append(f1_score(y_f_val, y_f_pred, zero_division=0))

    print("\n--- 5-FOLD CV SUMMARY (MODEL V2 TRAINING DATA) ---")
    print(f" Mean Accuracy:  {np.mean(fold_accs):.4f} ± {np.std(fold_accs):.4f}")
    print(f" Mean Precision: {np.mean(fold_precs):.4f} ± {np.std(fold_precs):.4f}")
    print(f" Mean Recall:    {np.mean(fold_recs):.4f} ± {np.std(fold_recs):.4f}")
    print(f" Mean F1-Score:  {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}")

    # 4. Final Feature Extraction & Training
    preprocessor = TextPreprocessor()
    train_cleaned = preprocessor.transform_series(train_df["text"])
    test_cleaned = preprocessor.transform_series(test_df["text"])

    extractor = CyberFeatureExtractor(max_tfidf_features=1000, ngram_range=(1, 2))
    X_train, _ = extractor.fit_transform(train_cleaned, train_df["text"])
    y_train = train_df["label"].values

    X_test, _ = extractor.transform(test_cleaned, test_df["text"])
    y_test = test_df["label"].values

    print(f"\nFinal Features Dimension: {X_train.shape[1]} (TF-IDF + 38 Heuristics)")

    model = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("\n==================== UNSEEN TEST EVALUATION (emails_v2.csv) ====================")
    print(f"Accuracy:  {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision: {prec:.4f} ({prec*100:.2f}%)")
    print(f"Recall:    {rec:.4f} ({rec*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    # 5. Save Model V2 Artifacts Separately
    os.makedirs("models", exist_ok=True)
    m_v2_path = "models/phishing_model_v2.joblib"
    v_v2_path = "models/tfidf_vectorizer_v2.joblib"

    joblib.dump(model, m_v2_path)
    joblib.dump(extractor, v_v2_path)

    print(f"\nSaved Model V2 Artifacts:")
    print(f" Saved Model V2 to:      {m_v2_path}")
    print(f" Saved Vectorizer V2 to: {v_v2_path}")

    return model, extractor


if __name__ == "__main__":
    train_and_save_v2()
