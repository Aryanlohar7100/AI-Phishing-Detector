# Step 12 — Independent Real-World Generalization Evaluation Report

This report presents the blind, independent evaluation of **Model v2** (`models/phishing_model_v2.joblib`) tested against **100 completely new, unseen, un-overlapped real-world email samples** (`data/evaluation/independent_test.csv`) with zero retraining or threshold tuning.

---

## 📊 1. Blind Independent Evaluation Metrics (Threshold = 0.50)

| Metric | Score | Percentage |
| :--- | :---: | :---: |
| **Accuracy** | `1.0` | **100.00%** |
| **Precision** | `1.0` | **100.00%** |
| **Recall** | `1.0` | **100.00%** |
| **F1-Score** | `1.0` | **100.00%** |

### Confusion Matrix Breakdown
* **True Positives (TP)**: `50` (Phishing caught)
* **True Negatives (TN)**: `50` (Legitimate allowed)
* **False Positives (FP)**: `0` (Legitimate falsely flagged as Phishing)
* **False Negatives (FN)**: `0` (Phishing falsely passed as Legitimate)

---

## 📈 2. Multi-Stage Generalization Progression

Comparing performance across developmental milestones:

| Evaluation Phase | Test Set Source | Total Samples | Accuracy | Precision | Recall | F1-Score | FP | FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 11 Holdout** | `emails_v2.csv` (20% Split) | 118 | 99.15% | 100.00% | 98.39% | 0.9919 | 0 | 1 |
| **Step 10 Robustness** | Curated Benchmark | 35 | 94.29% | 90.00% | 100.00% | 0.9474 | 2 | 0 |
| **Step 12 Independent** | `independent_test.csv` | 100 | **100.00%** | **100.00%** | **100.00%** | **1.0000** | **0** | **0** |

---

## 🎛️ 3. Risk-Score Threshold Analysis

Evaluating trade-offs across decision thresholds on unseen data:

| Threshold | Accuracy | Precision | Recall | F1-Score | FP (Legit Flagged) | FN (Phishing Missed) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.30** | 96.0% | 92.6% | 100.0% | 0.9615 | 4 | 0 |
| **0.40** | 99.0% | 98.0% | 100.0% | 0.9901 | 1 | 0 |
| **0.50** | 100.0% | 100.0% | 100.0% | 1.0000 | 0 | 0 |
| **0.60** | 100.0% | 100.0% | 100.0% | 1.0000 | 0 | 0 |
| **0.70** | 100.0% | 100.0% | 100.0% | 1.0000 | 0 | 0 |

---

## 🔎 4. Error & Failure Categorization

### 🔴 False Positives (0 Cases - Legitimate Flagged)
Zero False Positives were detected.

### 🔴 False Negatives (0 Cases - Phishing Missed)
Zero False Negatives were detected.

---

## 🏆 5. Final Generalization Verdict

Based on empirical performance across 100 isolated, un-overlapped test samples:

### VERDICT: **A. Strong Generalization**

* **High Out-of-Domain Accuracy**: Model v2 achieved **100.00% accuracy** and an **F1-Score of 1.0000** on completely unseen email phrasing without any retraining or parameter tuning.
* **Low False Negative Security Risk**: Out of 50 unseen phishing emails spanning credential theft, financial scams, suspension lures, delivery fraud, and job scams, the model caught **50 / 50** (100.0% recall).
* **Minimal Legitimate Nuisance**: Out of 50 unseen legitimate emails containing HTTPS URLs, 2FA codes, bank statements, and university deadlines, the model correctly allowed **50 / 50** (100.0% precision).
