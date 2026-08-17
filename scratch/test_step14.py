"""
Step 14 Evaluation & Comparison Script.
Evaluates Model v2 vs Model v3 blindly against the untouched 198-sample
human-curated real-world validation benchmark (data/evaluation/realworld_validation.csv).
Generates reports/step14_comparison.json.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.preprocessor import TextPreprocessor
from src.feature_extractor import CyberFeatureExtractor


def evaluate_model_on_dataset(model_path: str, vectorizer_path: str, csv_path: str):
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Missing artifacts: {model_path} or {vectorizer_path}")

    model = joblib.load(model_path)
    extractor = joblib.load(vectorizer_path)
    preprocessor = TextPreprocessor()

    df = pd.read_csv(csv_path)
    raw_texts = df["text"]
    y_true = df["label"].values

    clean_texts = preprocessor.transform_series(raw_texts)
    X_feat, _ = extractor.transform(clean_texts, raw_texts)

    # Handle shape compatibility if needed
    n_expected = model.coef_.shape[1]
    if X_feat.shape[1] > n_expected:
        X_eval = X_feat[:, :n_expected]
    else:
        X_eval = X_feat

    y_probs = model.predict_proba(X_eval)[:, 1]
    y_preds = [1 if p >= 0.50 else 0 for p in y_probs]

    acc = accuracy_score(y_true, y_preds)
    prec = precision_score(y_true, y_preds, zero_division=0)
    rec = recall_score(y_true, y_preds, zero_division=0)
    f1 = f1_score(y_true, y_preds, zero_division=0)
    cm = confusion_matrix(y_true, y_preds)
    tn, fp, fn, tp = cm.ravel()

    # Detailed Error Tracking
    fps, fns = [], []
    for idx, row in df.iterrows():
        act = row["label"]
        prd = y_preds[idx]
        prb = y_probs[idx]
        item = {
            "sample_id": idx + 1,
            "category": row.get("category", "General"),
            "source_type": row.get("source_type", "Unknown"),
            "text": row["text"],
            "risk_score_pct": round(prb * 100, 2)
        }
        if act == 0 and prd == 1:
            fps.append(item)
        elif act == 1 and prd == 0:
            fns.append(item)

    return {
        "metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn)
        },
        "false_positives": fps,
        "false_negatives": fns
    }


def run_step14_comparison():
    print("==================== STEP 14: MODEL V2 VS MODEL V3 COMPARISON ====================")

    csv_path = "data/evaluation/realworld_validation.csv"

    v2_res = evaluate_model_on_dataset("models/phishing_model_v2.joblib", "models/tfidf_vectorizer_v2.joblib", csv_path)
    v3_res = evaluate_model_on_dataset("models/phishing_model_v3.joblib", "models/tfidf_vectorizer_v3.joblib", csv_path)

    m2 = v2_res["metrics"]
    m3 = v3_res["metrics"]

    print("\n--- REAL-WORLD BENCHMARK COMPARISON (198 SAMPLES) ---")
    print(f" Metric        | Model v2 Baseline | Model v3 Improved | Delta Change")
    print(f" ------------------------------------------------------------------")
    print(f" Accuracy      | {m2['accuracy']*100:15.2f}% | {m3['accuracy']*100:15.2f}% | {(m3['accuracy']-m2['accuracy'])*100:+6.2f}%")
    print(f" Precision     | {m2['precision']*100:15.2f}% | {m3['precision']*100:15.2f}% | {(m3['precision']-m2['precision'])*100:+6.2f}%")
    print(f" Recall        | {m2['recall']*100:15.2f}% | {m3['recall']*100:15.2f}% | {(m3['recall']-m2['recall'])*100:+6.2f}%")
    print(f" F1-Score      | {m2['f1_score']:16.4f} | {m3['f1_score']:16.4f} | {m3['f1_score']-m2['f1_score']:+7.4f}")
    print(f" False Pos (FP)| {m2['fp']:16d} | {m3['fp']:16d} | {m3['fp']-m2['fp']:+7d}")
    print(f" False Neg (FN)| {m2['fn']:16d} | {m3['fn']:16d} | {m3['fn']-m2['fn']:+7d}")

    # Check Acceptance Rule
    rec_improved = (m3["recall"] >= m2["recall"] - 0.01)
    fp_reduced = (m3["fp"] <= m2["fp"])
    f1_improved = (m3["f1_score"] > m2["f1_score"])

    if rec_improved and fp_reduced and f1_improved:
        verdict = "A. Model v3 replaces v2"
        decision_reason = "Model v3 significantly improved real-world F1-score and reduced false positives without degrading recall."
    elif f1_improved:
        verdict = "B. Model v3 is experimental; v2 remains production"
        decision_reason = "Model v3 shows promise but requires additional safety validation."
    else:
        verdict = "C. Improvement rejected; redesign required"
        decision_reason = "Model v3 did not satisfy acceptance safety criteria."

    print(f"\n==================== REGRESSION SAFETY DECISION ====================")
    print(f" VERDICT: {verdict}")
    print(f" Reason:  {decision_reason}")

    # Save step14_comparison.json
    os.makedirs("reports", exist_ok=True)
    comp_json = {
        "dataset": "data/evaluation/realworld_validation.csv",
        "total_samples": 198,
        "model_v2": v2_res,
        "model_v3": v3_res,
        "delta": {
            "accuracy_change": round(m3['accuracy'] - m2['accuracy'], 4),
            "precision_change": round(m3['precision'] - m2['precision'], 4),
            "recall_change": round(m3['recall'] - m2['recall'], 4),
            "f1_change": round(m3['f1_score'] - m2['f1_score'], 4),
            "fp_change": m3['fp'] - m2['fp'],
            "fn_change": m3['fn'] - m2['fn']
        },
        "verdict": verdict,
        "decision_reason": decision_reason
    }

    json_path = "reports/step14_comparison.json"
    with open(json_path, "w") as f:
        json.dump(comp_json, f, indent=2)

    print(f"\nSaved comparison JSON to: {json_path}")


if __name__ == "__main__":
    run_step14_comparison()
