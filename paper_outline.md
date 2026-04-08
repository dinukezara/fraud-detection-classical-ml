# Credit Card Fraud Detection (Classical ML) — Paper Structure Template

Use this as a professional, research-report style structure for your mini-project write-up.

## Title
**Credit Card Fraud Detection Using Classical Machine Learning Models**

## Abstract (150–250 words)
- Problem: highly imbalanced fraud detection.
- Data: `creditcard.csv` (284,807 transactions, 492 frauds).
- Methods: Logistic Regression baseline; SMOTE; Random Forest, XGBoost, SVM; RF GridSearch; threshold tuning.
- Evaluation: emphasize **recall for fraud**, also precision/F1, ROC-AUC, and PR (Average Precision).
- Key takeaway: best model + tuned threshold improves fraud recall (tradeoff: more false positives).

## 1. Introduction
- Motivation: cost of missing fraud vs investigating false alarms.
- Challenge: severe class imbalance.
- Contributions:
  - baseline + imbalance handling
  - classical models comparison
  - hyperparameter + threshold tuning
  - recall-focused evaluation

## 2. Dataset Description
- Source: Kaggle Credit Card Fraud dataset (or your provided source).
- Features:
  - `V1`–`V28` are PCA components (already scaled)
  - `Time` and `Amount`
  - Target `Class` (0=normal, 1=fraud)
- Dataset size + class ratio.

## 3. Exploratory Data Analysis (EDA)
Discuss these with short interpretation:

### 3.1 Class Imbalance
- Figure: `plots/class_distribution.png`
- Mention prevalence of fraud (~0.17%).

### 3.2 Transaction Amount Behavior
- Figure: `plots/amount_distribution.png`
- Figure: `plots/log_amount_by_class_kde.png`
- Figure: `plots/amount_by_class_boxplot.png`
- Table: basic statistics by class (mean/median/std) from the script output.

### 3.3 Correlation / Association Analysis
- Figure: `plots/correlation_heatmap_spearman.png` (or `..._pearson.png`)
- Figure: `plots/feature_target_correlation_top15_spearman.png`
- Notes:
  - Since V1–V28 are PCA components, correlations may be less interpretable, but still useful to sanity-check relationships.
  - Feature–target correlation is a simple univariate association screen (not causality).

## 4. Methodology

### 4.1 Preprocessing
- Standardize `Time` and `Amount` using `StandardScaler`.
- Keep V1–V28 unchanged.
- Train/test split: 80/20 with `stratify=y` and fixed random seed.

### 4.2 Baseline Model
- Logistic Regression (report coefficients/interpretation optional).

### 4.3 Class Imbalance Handling
- Apply **SMOTE on training data only**.
- State the post-SMOTE class distribution.

### 4.4 Models Compared (Classical ML)
- Random Forest
- XGBoost
- SVM (with probability calibration)

### 4.5 Hyperparameter Tuning
- GridSearchCV for RandomForest (e.g., `n_estimators`, `max_depth`).
- Scoring: **recall** (fraud class).

### 4.6 Threshold Tuning
- Compare default threshold 0.5 vs 0.3 using `predict_proba`.
- Explain expected effect: recall typically increases, precision often decreases.

## 5. Evaluation Protocol
- Primary metric: **Recall for fraud (Class=1)**.
- Secondary: Precision (fraud), F1 (fraud), ROC-AUC.
- Add PR evaluation (recommended for imbalance):
  - Average Precision / PR curve.

Suggested wording:
- “Because fraud prevalence is extremely low, PR curves are often more informative than ROC curves for understanding precision–recall tradeoffs.”

## 6. Results

### 6.1 Quantitative Results
- Table: model comparison printed by the script.
- Highlight best model by recall and report precision tradeoff.

### 6.2 Confusion Matrix (Best Model)
- Use the confusion matrix printed by the script.
- Interpret FP/FN in the fraud context.

### 6.3 ROC and PR Curves
- Figure: `plots/roc_curves.png`
- Figure: `plots/precision_recall_curves.png`

## 7. Discussion
- Why some models may achieve high recall but low precision.
- Practical impact: investigation workload vs missed fraud.
- Role of threshold selection (business decision).

## 8. Limitations
- SMOTE may generate synthetic points that can affect real-world generalization.
- Single holdout split (could add repeated CV for stronger evidence).
- Correlation analysis does not imply causation.

## 9. Conclusion
- Summarize best-performing classical approach.
- Summarize recall/precision tradeoff and thresholding findings.

## References
- scikit-learn docs
- imbalanced-learn docs
- XGBoost docs
- Dataset reference

## Appendix (Optional)
- Exact hyperparameters of best model.
- Full classification reports.
- Command used to run:
  - Example: `\.venv\Scripts\python.exe fraud_detection_classical_ml.py --svm-max-samples 20000 --rf-tune-max-samples 60000`
