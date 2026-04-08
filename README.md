# Fraud Detection (Classical ML)

Classical machine learning pipeline for credit card fraud detection using `creditcard.csv`.

## What’s included
- End-to-end ML workflow: preprocessing, SMOTE (train-only), model training (LogReg, RF, XGBoost, calibrated SVM), RF tuning, threshold tuning
- Evaluation artifacts: plots and metrics exports
- IEEE-style LaTeX report (`paper.tex`) + BibTeX references (`references.bib`)

## How to run
```bash
python fraud_detection_classical_ml.py
```

## Notes
- The dataset file `creditcard.csv` is **not committed** (see `.gitignore`). Place it in the repo root before running.
