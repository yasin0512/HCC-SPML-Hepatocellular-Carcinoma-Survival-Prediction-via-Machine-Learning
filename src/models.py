"""
models.py
---------
Classifier definitions and cross-validated evaluation for HCC-SPML.

Models (both tasks use the same set):
  1. Logistic Regression  — interpretable linear baseline
  2. Random Forest        — ensemble (bagging), handles non-linearity
  3. Support Vector Machine (SVM) — non-linear decision boundary

Evaluation
----------
  - 10-fold stratified cross-validation (as per paper)
  - Metrics: Accuracy, AUC-ROC, Sensitivity, Specificity, F1-score
  - Confusion matrix per model
  - ROC curves (for Task 2: separate curves for each class)

Class imbalance handling
------------------------
  class_weight='balanced' is applied to Logistic Regression and SVM.
  Random Forest uses class_weight='balanced_subsample'.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, roc_auc_score, confusion_matrix,
    f1_score, classification_report,
)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

def get_models() -> dict:
    """
    Return a dict of model name → scikit-learn estimator.
    All models are configured with class_weight='balanced' to handle
    the class imbalance inherent in HCC survival datasets.
    """
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,          # needed for ROC / AUC
            class_weight="balanced",
            random_state=42,
        ),
    }


# ---------------------------------------------------------------------------
# Cross-validated evaluation (10-fold, as per paper)
# ---------------------------------------------------------------------------

def cross_val_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    models: dict = None,
    n_splits: int = 10,
    random_state: int = 42,
    task_name: str = "Task",
) -> dict:
    """
    Evaluate classifiers via stratified K-fold cross-validation.

    Parameters
    ----------
    X         : np.ndarray  (n_samples, n_features)
    y         : np.ndarray  (n_samples,)  binary labels
    models    : dict  name → estimator  (defaults to get_models())
    n_splits  : int   number of CV folds (paper uses 10)
    random_state : int
    task_name : str   label for console output

    Returns
    -------
    results : dict
        {model_name: {
            "accuracy_mean", "accuracy_std",
            "auc_mean",      "auc_std",
            "f1_mean",       "f1_std",
        }}
    """
    if models is None:
        models = get_models()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = {}

    print(f"\n  {'Model':<24} {'Accuracy':>10} {'AUC':>10} {'F1':>10}")
    print("  " + "-" * 56)

    for name, model in models.items():
        cv_out = cross_validate(
            model, X, y,
            cv=skf,
            scoring={
                "accuracy": "accuracy",
                "auc":      "roc_auc",
                "f1":       "f1",
            },
            return_train_score=False,
            n_jobs=-1,
        )
        results[name] = {
            "accuracy_mean": float(np.mean(cv_out["test_accuracy"])),
            "accuracy_std":  float(np.std(cv_out["test_accuracy"])),
            "auc_mean":      float(np.mean(cv_out["test_auc"])),
            "auc_std":       float(np.std(cv_out["test_auc"])),
            "f1_mean":       float(np.mean(cv_out["test_f1"])),
            "f1_std":        float(np.std(cv_out["test_f1"])),
        }
        r = results[name]
        print(
            f"  {name:<24} "
            f"{r['accuracy_mean']:.4f}±{r['accuracy_std']:.3f}  "
            f"{r['auc_mean']:.4f}±{r['auc_std']:.3f}  "
            f"{r['f1_mean']:.4f}±{r['f1_std']:.3f}"
        )

    return results


# ---------------------------------------------------------------------------
# Full-dataset training (for confusion matrices and ROC curves)
# ---------------------------------------------------------------------------

def train_all(
    X: np.ndarray,
    y: np.ndarray,
    models: dict = None,
) -> dict:
    """
    Train all classifiers on the full dataset and return fitted estimators.

    Parameters
    ----------
    X, y : full dataset arrays
    models : dict  (defaults to get_models())

    Returns
    -------
    fitted : dict  {model_name: fitted_estimator}
    """
    if models is None:
        models = get_models()

    fitted = {}
    for name, model in models.items():
        model.fit(X, y)
        fitted[name] = model
        print(f"  [trained] {name}")
    return fitted


def compute_confusion_matrices(
    fitted: dict,
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    """
    Compute confusion matrices for all fitted models.

    Returns
    -------
    cms : dict  {model_name: np.ndarray shape (2,2)}
    """
    cms = {}
    for name, model in fitted.items():
        y_pred = model.predict(X)
        cms[name] = confusion_matrix(y, y_pred)
    return cms


def compute_roc_data(
    fitted: dict,
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    """
    Compute ROC curve data (FPR, TPR, AUC) for each model.

    Returns
    -------
    roc : dict  {model_name: {"fpr", "tpr", "auc"}}
    """
    from sklearn.metrics import roc_curve, auc

    roc = {}
    for name, model in fitted.items():
        y_prob = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, y_prob)
        roc[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": float(auc(fpr, tpr)),
        }
    return roc


def print_classification_reports(fitted: dict, X: np.ndarray, y: np.ndarray):
    """Print sklearn classification report for each model."""
    for name, model in fitted.items():
        y_pred = model.predict(X)
        print(f"\n{'='*50}")
        print(f"  {name}")
        print('='*50)
        print(classification_report(y, y_pred, target_names=["Class 0", "Class 1"]))
