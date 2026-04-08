"""Credit Card Fraud Detection (Classical ML)

Dataset:
- creditcard.csv
- Target: Class (0 = normal, 1 = fraud)

This script follows a step-by-step workflow:
1) Load + explore
2) EDA
3) Preprocess (scale Amount/Time, split)
4) Baseline (Logistic Regression)
5) Handle imbalance (SMOTE on train only)
6) Train advanced models (RF, XGBoost, SVM)
7) Hyperparameter tuning (GridSearchCV for RF)
8) Threshold tuning (e.g., 0.3)
9) Evaluation (confusion matrix, ROC, model comparison)
10) Clean structure with functions

Run:
    .venv\\Scripts\\python.exe fraud_detection_classical_ml.py

Notes:
- Focus metric: recall for fraud (Class=1)
- No deep learning models are used.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "xgboost import failed. Install with: pip install xgboost"
    ) from exc


RANDOM_STATE = 42
PLOTS_DIR = Path("plots")


@dataclass(frozen=True)
class Config:
    csv_path: Path = Path("creditcard.csv")
    plots_dir: Path = Path("plots")
    results_dir: Path = Path("results")
    smote_sampling_strategy: float = 1.0

    # Practical runtime controls for large datasets.
    # These keep the script runnable end-to-end on modest machines.
    svm_max_train_samples: int = 50_000
    rf_tuning_max_train_samples: int = 120_000

    corr_method: str = "spearman"
    corr_top_k: int = 15

    export_results: bool = True



@dataclass
class ModelResult:
    name: str
    threshold: float
    estimator: Any
    roc_auc: float
    precision_1: float
    recall_1: float
    f1_1: float


def subsample_arrays(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly subsample (X, y) to at most max_samples rows.

    This is mainly used to make SVM training and RF grid search practical
    on very large (SMOTE-expanded) datasets.
    """
    if max_samples <= 0 or X.shape[0] <= max_samples:
        return X, y

    rng = np.random.default_rng(random_state)
    idx = rng.choice(X.shape[0], size=max_samples, replace=False)
    return X[idx], y[idx]


# -----------------------------
# STEP 1: Load and Explore Data
# -----------------------------

def load_data(csv_path: str | Path) -> pd.DataFrame:
    """Load the dataset into a DataFrame."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find dataset: {csv_path.resolve()}")
    df = pd.read_csv(csv_path)
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Print basic dataset exploration outputs."""
    print("\n" + "=" * 70)
    print("STEP 1: LOAD + EXPLORE")
    print("=" * 70)

    print(f"Shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")

    print("\nInfo:")
    df.info()

    print("\nMissing values per column:")
    missing = df.isna().sum().sort_values(ascending=False)
    print(missing[missing > 0] if (missing > 0).any() else "No missing values detected.")

    print("\nClass distribution (counts):")
    print(df["Class"].value_counts())

    print("\nClass distribution (percent):")
    print(df["Class"].value_counts(normalize=True).mul(100).round(4))


def plot_class_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot value counts of target column."""
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = df["Class"].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    sns.barplot(x=counts.index.astype(str), y=counts.values, palette="viridis")
    plt.title("Class Distribution (0=Normal, 1=Fraud)")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close()


# -----------------------------
# STEP 2: Exploratory Data Analysis (EDA)
# -----------------------------

def eda_amount_distribution(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4))
    sns.histplot(df["Amount"], bins=50, kde=True)
    plt.title("Distribution of Transaction Amount")
    plt.xlabel("Amount")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_dir / "amount_distribution.png", dpi=150)
    plt.close()

    # Log-Amount distribution by class (more paper-friendly)
    df_plot = df[["Amount", "Class"]].copy()
    df_plot["LogAmount"] = np.log1p(df_plot["Amount"])
    plt.figure(figsize=(8, 4))
    sns.kdeplot(data=df_plot, x="LogAmount", hue="Class", common_norm=False, fill=True, alpha=0.35)
    plt.title("Log(1+Amount) Distribution by Class")
    plt.xlabel("log(1 + Amount)")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(out_dir / "log_amount_by_class_kde.png", dpi=150)
    plt.close()

    # Amount by class (log scale often helps)
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x="Class", y="Amount")
    plt.title("Amount by Class")
    plt.xlabel("Class")
    plt.ylabel("Amount")
    plt.tight_layout()
    plt.savefig(out_dir / "amount_by_class_boxplot.png", dpi=150)
    plt.close()


def compare_fraud_vs_normal_stats(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("STEP 2: EDA")
    print("=" * 70)

    grouped = df.groupby("Class")["Amount"].describe()
    print("\nBasic statistics for Amount by Class:")
    print(grouped)


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path, method: str = "spearman") -> None:
    """Correlation matrix heatmap (paper-style EDA).

    Note: V1..V28 are PCA components, so correlations may be less interpretable,
    but this plot is still useful for sanity-checking relationships.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr(method=method)

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0.0,
        linewidths=0.2,
        cbar_kws={"shrink": 0.8},
    )
    plt.title(f"Feature Correlation Heatmap ({method.title()})")
    plt.tight_layout()
    plt.savefig(out_dir / f"correlation_heatmap_{method}.png", dpi=160)
    plt.close()


def plot_feature_target_correlation(
    df: pd.DataFrame,
    out_dir: Path,
    method: str = "spearman",
    top_k: int = 15,
) -> pd.Series:
    """Compute correlation of each feature with the target and plot top-k by abs value."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if "Class" not in df.columns:
        raise ValueError("Target column 'Class' not found.")

    features = df.drop(columns=["Class"])
    target = df["Class"]

    # For binary target, Spearman (rank) correlation is a common, simple association measure.
    corr = features.corrwith(target, method=method).sort_values(key=lambda s: s.abs(), ascending=False)
    top = corr.head(max(1, int(top_k)))

    plt.figure(figsize=(10, 5))
    sns.barplot(x=top.values, y=top.index, orient="h", palette="viridis")
    plt.axvline(0, color="black", linewidth=1)
    plt.title(f"Top {len(top)} Feature–Target Correlations (Class) ({method.title()})")
    plt.xlabel("Correlation")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(out_dir / f"feature_target_correlation_top{len(top)}_{method}.png", dpi=160)
    plt.close()

    return corr


def plot_annotated_correlation_heatmap_topk(
    df: pd.DataFrame,
    out_dir: Path,
    method: str = "spearman",
    top_k: int = 15,
) -> None:
    """Annotated correlation heatmap (with numeric values) for a top-k subset.

    A full 31x31 annotated heatmap is typically unreadable. This plot picks the
    top-k features by absolute correlation with the target `Class` and renders
    a smaller annotated heatmap.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    if "Class" not in df.columns:
        raise ValueError("Target column 'Class' not found.")

    # Pick top-k features by |corr(feature, Class)|
    feature_corr = (
        df.drop(columns=["Class"]).corrwith(df["Class"], method=method)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    top_features = feature_corr.head(max(2, int(top_k))).index.tolist()

    cols = top_features + ["Class"]
    corr = df[cols].corr(method=method)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0.0,
        linewidths=0.2,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8},
    )
    plt.title(f"Annotated Correlation Heatmap (Top {len(top_features)} + Class) ({method.title()})")
    plt.tight_layout()
    plt.savefig(out_dir / f"correlation_heatmap_{method}_annotated_top{len(top_features)}.png", dpi=200)
    plt.close()


# -----------------------------
# STEP 3: Data Preprocessing
# -----------------------------

def make_preprocessor() -> ColumnTransformer:
    """Scale only Amount and Time; keep V1..V28 as-is (already scaled)."""
    return ColumnTransformer(
        transformers=[
            ("scale_time_amount", StandardScaler(), ["Time", "Amount"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    if "Class" not in df.columns:
        raise ValueError("Target column 'Class' not found.")
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)
    return X, y


def train_test_split_stratified(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )


# -----------------------------
# Shared evaluation helpers
# -----------------------------

def safe_predict_proba(estimator: Any, X: Any) -> np.ndarray:
    """Get positive-class probability in a consistent way."""
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)[:, 1]
        return proba

    # For estimators without predict_proba, use decision_function and map to [0,1]
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        # Min-max scaling to [0,1] as a fallback (not a true probability)
        scores = np.asarray(scores)
        denom = (scores.max() - scores.min())
        if denom == 0:
            return np.zeros_like(scores, dtype=float)
        return (scores - scores.min()) / denom

    raise TypeError("Estimator does not support predict_proba or decision_function.")


def evaluate_classifier(
    name: str,
    estimator: Any,
    X_test: Any,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> Tuple[ModelResult, np.ndarray, np.ndarray]:
    """Compute report, ROC-AUC, and return a ModelResult + predictions."""
    proba = safe_predict_proba(estimator, X_test)
    y_pred = (proba >= threshold).astype(int)

    print("\n" + "-" * 70)
    print(f"Model: {name} | threshold={threshold}")
    print("-" * 70)
    print(classification_report(y_test, y_pred, digits=4))

    roc_auc = roc_auc_score(y_test, proba)
    print(f"ROC-AUC: {roc_auc:.6f}")

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average=None, labels=[0, 1]
    )

    result = ModelResult(
        name=name,
        threshold=float(threshold),
        estimator=estimator,
        roc_auc=float(roc_auc),
        precision_1=float(precision[1]),
        recall_1=float(recall[1]),
        f1_1=float(f1[1]),
    )

    return result, y_pred, proba


# -----------------------------
# STEP 4: Baseline (Logistic Regression)
# -----------------------------

def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    preprocessor = make_preprocessor()
    # class_weight='balanced' can help a lot for imbalanced data; kept off for baseline.
    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    model = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
    model.fit(X_train, y_train)
    return model


# -----------------------------
# STEP 5: Handle Class Imbalance (SMOTE)
# -----------------------------

def apply_smote_to_training_data(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit preprocessor on X_train only, transform, then SMOTE on transformed features."""
    X_train_scaled = preprocessor.fit_transform(X_train)

    smote = SMOTE(random_state=RANDOM_STATE, sampling_strategy=sampling_strategy)
    X_res, y_res = smote.fit_resample(X_train_scaled, y_train)

    print("\n" + "=" * 70)
    print("STEP 5: SMOTE (TRAIN ONLY)")
    print("=" * 70)
    print("Original training distribution:")
    print(y_train.value_counts())
    print("\nAfter SMOTE distribution:")
    print(pd.Series(y_res).value_counts())

    return X_res, y_res


# -----------------------------
# STEP 6: Train Advanced Models
# -----------------------------

def train_random_forest(X_train_smote: np.ndarray, y_train_smote: np.ndarray) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=None,
    )
    clf.fit(X_train_smote, y_train_smote)
    return clf


def train_xgboost(X_train_smote: np.ndarray, y_train_smote: np.ndarray) -> XGBClassifier:
    clf = XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="logloss",
    )
    clf.fit(X_train_smote, y_train_smote)
    return clf


def train_svm(
    X_train_smote: np.ndarray,
    y_train_smote: np.ndarray,
    max_train_samples: int,
) -> CalibratedClassifierCV:
    # SVM can be very slow on large datasets; use a capped subsample for practicality.
    X_sub, y_sub = subsample_arrays(X_train_smote, y_train_smote, max_samples=max_train_samples)

    # SVC probability=True can be slow; calibration gives probabilities after fitting.
    base = SVC(
        kernel="rbf",
        C=2.0,
        gamma="scale",
        class_weight=None,
        random_state=RANDOM_STATE,
    )
    clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    clf.fit(X_sub, y_sub)
    return clf


# -----------------------------
# STEP 7: Hyperparameter Tuning
# -----------------------------

def tune_random_forest(
    X_train_smote: np.ndarray,
    y_train_smote: np.ndarray,
    max_train_samples: int,
) -> GridSearchCV:
    print("\n" + "=" * 70)
    print("STEP 7: GRID SEARCH (RANDOM FOREST)")
    print("=" * 70)

    # Grid search on full SMOTE data can be very expensive; subsample for tuning.
    X_tune, y_tune = subsample_arrays(
        X_train_smote,
        y_train_smote,
        max_samples=max_train_samples,
        random_state=RANDOM_STATE,
    )

    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)

    # Keep the grid small enough to finish quickly while still tuning
    # the key parameters requested (n_estimators, max_depth).
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 12, 20],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # We emphasize recall for the fraud class.
    grid = GridSearchCV(
        rf,
        param_grid=param_grid,
        scoring="recall",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_tune, y_tune)

    print("\nBest parameters:")
    print(grid.best_params_)
    print(f"Best CV recall (scoring='recall'): {grid.best_score_:.6f}")

    return grid


# -----------------------------
# STEP 8: Threshold Tuning
# -----------------------------

def threshold_sweep_report(
    name: str,
    estimator: Any,
    X_test_scaled: np.ndarray,
    y_test: pd.Series,
    thresholds: List[float],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    proba = safe_predict_proba(estimator, X_test_scaled)

    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average=None, labels=[0, 1]
        )
        roc_auc = roc_auc_score(y_test, proba)
        rows.append(
            {
                "model": name,
                "threshold": t,
                "precision_1": precision[1],
                "recall_1": recall[1],
                "f1_1": f1[1],
                "roc_auc": roc_auc,
            }
        )

    df = pd.DataFrame(rows).sort_values(by="threshold")
    print("\n" + "=" * 70)
    print("STEP 8: THRESHOLD TUNING")
    print("=" * 70)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return df


# -----------------------------
# STEP 9: Evaluation + Plotting
# -----------------------------

def plot_roc_curves(
    results: List[Tuple[str, np.ndarray, pd.Series]],
    out_dir: Path,
) -> None:
    """Plot ROC curves for multiple model probability outputs."""
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    for name, proba, y_true in results:
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves.png", dpi=150)
    plt.close()


def plot_precision_recall_curves(
    results: List[Tuple[str, np.ndarray, pd.Series]],
    out_dir: Path,
) -> None:
    """Plot Precision-Recall curves (recommended for imbalanced classification)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 6))
    for name, proba, y_true in results:
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        plt.plot(recall, precision, label=f"{name} (AP={ap:.4f})")

    # Baseline precision is the positive class prevalence
    baseline = float(np.mean(results[0][2])) if results else 0.0
    plt.hlines(baseline, 0, 1, linestyles="dashed", colors="gray", label=f"Baseline={baseline:.4f}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curves")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_dir / "precision_recall_curves.png", dpi=150)
    plt.close()


def print_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, name: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    print("\n" + "=" * 70)
    print(f"Confusion Matrix: {name}")
    print("=" * 70)
    print(cm)


def comparison_table(model_results: List[ModelResult]) -> pd.DataFrame:
    df = pd.DataFrame(
        [
            {
                "Model": r.name,
                "Threshold": r.threshold,
                "Precision (Fraud=1)": r.precision_1,
                "Recall (Fraud=1)": r.recall_1,
                "F1 (Fraud=1)": r.f1_1,
                "ROC-AUC": r.roc_auc,
            }
            for r in model_results
        ]
    ).sort_values(by="Recall (Fraud=1)", ascending=False)
    return df


def export_results(
    cfg: Config,
    comparison_df: pd.DataFrame,
    best_model_name: str,
    best_threshold: float,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> None:
    """Export paper-friendly artifacts (CSV + JSON) to cfg.results_dir."""
    if not cfg.export_results:
        return

    cfg.results_dir.mkdir(parents=True, exist_ok=True)

    # Model comparison table
    comparison_path = cfg.results_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    # Best model summary
    cm = confusion_matrix(y_true, y_pred)
    roc_auc = float(roc_auc_score(y_true, y_proba))
    ap = float(average_precision_score(y_true, y_proba))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1]
    )

    summary = {
        "dataset": {
            "csv_path": str(cfg.csv_path),
            "n_rows": int(len(y_true)),
            "positive_rate_test": float(np.mean(y_true)),
        },
        "config": {
            "smote_sampling_strategy": cfg.smote_sampling_strategy,
            "svm_max_train_samples": cfg.svm_max_train_samples,
            "rf_tuning_max_train_samples": cfg.rf_tuning_max_train_samples,
            "corr_method": cfg.corr_method,
            "corr_top_k": cfg.corr_top_k,
        },
        "best_model": {
            "name": best_model_name,
            "threshold": float(best_threshold),
            "precision_fraud": float(precision[1]),
            "recall_fraud": float(recall[1]),
            "f1_fraud": float(f1[1]),
            "roc_auc": roc_auc,
            "average_precision": ap,
            "confusion_matrix": {
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            },
        },
    }

    summary_path = cfg.results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nResults exported:")
    print(f"- {comparison_path.resolve()}")
    print(f"- {summary_path.resolve()}")


# -----------------------------
# Main workflow
# -----------------------------

def main() -> None:
    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid")

    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection (Classical ML)")
    parser.add_argument("--csv", default="creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument("--smote", type=float, default=1.0, help="SMOTE sampling_strategy (1.0 = balance) ")
    parser.add_argument(
        "--svm-max-samples",
        type=int,
        default=50_000,
        help="Max SMOTE-training samples used for SVM (speed control).",
    )
    parser.add_argument(
        "--rf-tune-max-samples",
        type=int,
        default=120_000,
        help="Max SMOTE-training samples used for RF GridSearchCV (speed control).",
    )
    parser.add_argument(
        "--corr-method",
        default="spearman",
        choices=["pearson", "spearman"],
        help="Correlation method for EDA plots.",
    )
    parser.add_argument(
        "--corr-top-k",
        type=int,
        default=15,
        help="Top-k features to show in feature-vs-target correlation plot.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory to write exported results (CSV/JSON).",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Disable writing results CSV/JSON exports.",
    )
    args = parser.parse_args()

    cfg = Config(
        csv_path=Path(args.csv),
        plots_dir=PLOTS_DIR,
        results_dir=Path(args.results_dir),
        smote_sampling_strategy=float(args.smote),
        svm_max_train_samples=int(args.svm_max_samples),
        rf_tuning_max_train_samples=int(args.rf_tune_max_samples),
        corr_method=str(args.corr_method),
        corr_top_k=int(args.corr_top_k),
        export_results=(not bool(args.no_export)),
    )

    df = load_data(cfg.csv_path)

    # STEP 1
    explore_data(df)
    plot_class_distribution(df, cfg.plots_dir)

    # STEP 2
    compare_fraud_vs_normal_stats(df)
    eda_amount_distribution(df, cfg.plots_dir)
    plot_correlation_heatmap(df, cfg.plots_dir, method=cfg.corr_method)
    _ = plot_feature_target_correlation(
        df,
        cfg.plots_dir,
        method=cfg.corr_method,
        top_k=cfg.corr_top_k,
    )
    plot_annotated_correlation_heatmap_topk(
        df,
        cfg.plots_dir,
        method=cfg.corr_method,
        top_k=cfg.corr_top_k,
    )

    # STEP 3
    print("\n" + "=" * 70)
    print("STEP 3: PREPROCESSING")
    print("=" * 70)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split_stratified(X, y, test_size=0.2)
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print("Train class distribution:")
    print(y_train.value_counts())

    # STEP 4: Baseline Logistic Regression (pipeline handles scaling Time/Amount)
    print("\n" + "=" * 70)
    print("STEP 4: BASELINE LOGISTIC REGRESSION")
    print("=" * 70)

    lr_model = train_logistic_regression(X_train, y_train)
    lr_result, _, lr_proba = evaluate_classifier(
        "Logistic Regression (baseline)", lr_model, X_test, y_test, threshold=0.5
    )

    # STEP 5: SMOTE (train only)
    preprocessor = make_preprocessor()
    X_train_smote, y_train_smote = apply_smote_to_training_data(
        preprocessor,
        X_train,
        y_train,
        sampling_strategy=cfg.smote_sampling_strategy,
    )

    # Transform test with the SAME fitted preprocessor
    X_test_scaled = preprocessor.transform(X_test)

    # STEP 6: Advanced models (trained on SMOTE data)
    print("\n" + "=" * 70)
    print("STEP 6: ADVANCED MODELS (TRAINED ON SMOTE DATA)")
    print("=" * 70)

    rf = train_random_forest(X_train_smote, y_train_smote)
    rf_result_05, rf_pred_05, rf_proba = evaluate_classifier(
        "Random Forest", rf, X_test_scaled, y_test, threshold=0.5
    )

    xgb = train_xgboost(X_train_smote, y_train_smote)
    xgb_result_05, xgb_pred_05, xgb_proba = evaluate_classifier(
        "XGBoost", xgb, X_test_scaled, y_test, threshold=0.5
    )

    svm = train_svm(X_train_smote, y_train_smote, max_train_samples=cfg.svm_max_train_samples)
    svm_result_05, svm_pred_05, svm_proba = evaluate_classifier(
        "SVM (calibrated)", svm, X_test_scaled, y_test, threshold=0.5
    )

    # STEP 7: Hyperparameter tuning for RF
    tuned_rf_grid = tune_random_forest(
        X_train_smote,
        y_train_smote,
        max_train_samples=cfg.rf_tuning_max_train_samples,
    )
    tuned_rf = tuned_rf_grid.best_estimator_
    tuned_rf_result_05, tuned_rf_pred_05, tuned_rf_proba = evaluate_classifier(
        "Random Forest (tuned)", tuned_rf, X_test_scaled, y_test, threshold=0.5
    )

    # STEP 8: Threshold tuning example (0.3) for best candidate (tuned RF)
    thresholds = [0.5, 0.3]
    _ = threshold_sweep_report(
        "Random Forest (tuned)", tuned_rf, X_test_scaled, y_test, thresholds=thresholds
    )

    tuned_rf_result_03, tuned_rf_pred_03, tuned_rf_proba_03 = evaluate_classifier(
        "Random Forest (tuned)", tuned_rf, X_test_scaled, y_test, threshold=0.3
    )

    # STEP 9: Evaluation
    # Choose best model by recall at tuned threshold (0.3) as requested.
    best_name = "Random Forest (tuned)"
    best_threshold = 0.3
    print_confusion_matrix(y_test, tuned_rf_pred_03, f"{best_name} @ threshold={best_threshold}")

    plot_roc_curves(
        results=[
            ("LogReg", lr_proba, y_test),
            ("RF", rf_proba, y_test),
            ("XGB", xgb_proba, y_test),
            ("SVM", svm_proba, y_test),
            ("RF tuned", tuned_rf_proba, y_test),
        ],
        out_dir=cfg.plots_dir,
    )

    plot_precision_recall_curves(
        results=[
            ("LogReg", lr_proba, y_test),
            ("RF", rf_proba, y_test),
            ("XGB", xgb_proba, y_test),
            ("SVM", svm_proba, y_test),
            ("RF tuned", tuned_rf_proba, y_test),
        ],
        out_dir=cfg.plots_dir,
    )

    all_results = [
        lr_result,
        rf_result_05,
        xgb_result_05,
        svm_result_05,
        tuned_rf_result_05,
        tuned_rf_result_03,
    ]

    table = comparison_table(all_results)
    print("\n" + "=" * 70)
    print("MODEL COMPARISON (sorted by Recall for fraud)")
    print("=" * 70)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    export_results(
        cfg=cfg,
        comparison_df=table,
        best_model_name=best_name,
        best_threshold=best_threshold,
        y_true=y_test,
        y_pred=tuned_rf_pred_03,
        y_proba=tuned_rf_proba_03,
    )

    print("\nArtifacts:")
    print(f"- Plots saved in: {cfg.plots_dir.resolve()}")


if __name__ == "__main__":
    main()
