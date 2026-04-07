"""
evaluation.py
-------------
Evaluation metrics and visualisations for HCC-SPML.

Plots produced
--------------
  1. Confusion matrices  — one subplot per model  (Task 1 and Task 2)
  2. ROC curves          — all models on one plot, one plot per class (Task 2)
  3. Model performance comparison bar chart (Accuracy + AUC)
  4. Feature importance  — Random Forest bar chart
  5. Class distribution  — pie / bar for Task 1 and Task 2
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay


# ---------------------------------------------------------------------------
# 1. Confusion matrices
# ---------------------------------------------------------------------------

def plot_confusion_matrices(
    cms: dict,
    task_name: str = "Task 1",
    class_labels: list = None,
    save_path: str = None,
):
    """
    Display confusion matrices for all models side-by-side.

    Parameters
    ----------
    cms        : {model_name: np.ndarray (2,2)}
    task_name  : str  used in the plot title
    class_labels : list  e.g. ["Deceased", "Alive"]
    save_path  : str or None
    """
    if class_labels is None:
        class_labels = ["Class 0", "Class 1"]

    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    colors = ["#4575b4", "#d73027", "#1a9641"]

    for ax, (name, cm), color in zip(axes, cms.items(), colors):
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=class_labels,
        )
        disp.plot(
            ax=ax,
            colorbar=False,
            cmap="Blues",
            values_format="d",
        )
        ax.set_title(name, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted", fontsize=10)
        ax.set_ylabel("Actual", fontsize=10)

        # Annotate Σ column and row totals
        total = cm.sum()
        ax.text(
            1.15, 0.5,
            f"n={total}",
            transform=ax.transAxes,
            va="center", ha="left", fontsize=9,
            color="gray",
        )

    fig.suptitle(
        f"HCC-SPML — Confusion Matrices ({task_name})",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluation] Confusion matrices saved → {save_path}")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# 2. ROC curves
# ---------------------------------------------------------------------------

def plot_roc_curves(
    roc_data: dict,
    title: str = "ROC Curves",
    save_path: str = None,
):
    """
    Plot ROC curves for all models on a single axes.

    Parameters
    ----------
    roc_data  : {model_name: {"fpr", "tpr", "auc"}}
    title     : str
    save_path : str or None
    """
    palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")

    for (name, data), color in zip(roc_data.items(), palette):
        ax.plot(
            data["fpr"], data["tpr"],
            color=color, linewidth=2,
            label=f"{name}  (AUC = {data['auc']:.3f})",
        )

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(linestyle="--", alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluation] ROC curve saved → {save_path}")
    plt.show()
    plt.close()


def plot_roc_curves_per_class(
    fitted: dict,
    X: np.ndarray,
    y: np.ndarray,
    class_names: list = None,
    save_path_prefix: str = None,
):
    """
    Plot separate ROC curves for each class (one-vs-rest).
    Replicates paper Fig. 2(a) and Fig. 2(b) for Task 2.

    Parameters
    ----------
    fitted       : {model_name: fitted estimator}
    X, y         : data arrays
    class_names  : list e.g. ["< 2 years", "≥ 2 years"]
    save_path_prefix : str  base path; '_class0.png' and '_class1.png' appended
    """
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    if class_names is None:
        class_names = ["Class 0", "Class 1"]

    palette = ["#e41a1c", "#377eb8", "#4daf4a"]
    n_classes = len(class_names)

    for cls_idx, cls_name in enumerate(class_names):
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")

        for (name, model), color in zip(fitted.items(), palette):
            y_prob = model.predict_proba(X)[:, cls_idx]
            # For class 0: ROC is computed against the inverted label
            y_bin = (y == cls_idx).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, y_prob)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"{name}  (AUC = {roc_auc:.3f})")

        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(
            f"ROC Curve — Class \"{cls_name}\"",
            fontsize=13, fontweight="bold",
        )
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(linestyle="--", alpha=0.3)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.05])

        plt.tight_layout()
        if save_path_prefix:
            path = f"{save_path_prefix}_class{cls_idx}.png"
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"[evaluation] ROC curve (class {cls_idx}) saved → {path}")
        plt.show()
        plt.close()


# ---------------------------------------------------------------------------
# 3. Performance comparison bar chart
# ---------------------------------------------------------------------------

def plot_performance_comparison(
    cv_results: dict,
    task_name: str = "Task 1",
    save_path: str = None,
):
    """
    Side-by-side bar chart comparing Accuracy and AUC across models.

    Parameters
    ----------
    cv_results : {model_name: {"accuracy_mean", "auc_mean", ...}}
    task_name  : str
    save_path  : str or None
    """
    names    = list(cv_results.keys())
    acc_vals = [cv_results[n]["accuracy_mean"] for n in names]
    acc_errs = [cv_results[n]["accuracy_std"]  for n in names]
    auc_vals = [cv_results[n]["auc_mean"]      for n in names]
    auc_errs = [cv_results[n]["auc_std"]       for n in names]
    f1_vals  = [cv_results[n]["f1_mean"]       for n in names]
    f1_errs  = [cv_results[n]["f1_std"]        for n in names]

    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    bar_cfg = dict(width=0.55, capsize=5, alpha=0.85)

    for ax, vals, errs, label, color in zip(
        axes,
        [acc_vals, auc_vals, f1_vals],
        [acc_errs, auc_errs, f1_errs],
        ["Accuracy", "AUC-ROC", "F1-Score"],
        ["#4575b4", "#d73027", "#1a9641"],
    ):
        bars = ax.bar(x, vals, yerr=errs, color=color, **bar_cfg)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=10)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f"{label} (10-fold CV)", fontsize=12)
        ax.set_ylim(0, min(1.15, max(vals) * 1.25))
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9,
            )

    fig.suptitle(
        f"HCC-SPML — Model Performance Comparison ({task_name})",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluation] Performance comparison saved → {save_path}")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# 4. Feature importance (Random Forest)
# ---------------------------------------------------------------------------

def plot_feature_importance(
    fitted: dict,
    feature_names: list,
    save_path: str = None,
):
    """
    Plot feature importances from the Random Forest model.

    Parameters
    ----------
    fitted       : {model_name: fitted estimator}
    feature_names : list[str]
    save_path    : str or None
    """
    rf_name = next((n for n in fitted if "Random Forest" in n), None)
    if rf_name is None:
        print("[evaluation] No Random Forest model found; skipping feature importance.")
        return

    importances = fitted[rf_name].feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_names = [feature_names[i] for i in indices]
    sorted_vals  = importances[indices]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(
        range(len(sorted_names)), sorted_vals[::-1],
        color="#4575b4", alpha=0.85,
    )
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names[::-1], fontsize=10)
    ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)", fontsize=11)
    ax.set_title("Random Forest — Feature Importance", fontsize=13, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for bar, val in zip(bars, sorted_vals[::-1]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluation] Feature importance plot saved → {save_path}")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# 5. Dataset class distribution
# ---------------------------------------------------------------------------

def plot_class_distribution(
    y1: np.ndarray,
    y2: np.ndarray,
    save_path: str = None,
):
    """
    Bar charts showing class balance for Task 1 and Task 2.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Task 1
    ax = axes[0]
    labels1 = ["Deceased (0)", "Alive (1)"]
    counts1 = [(y1 == 0).sum(), (y1 == 1).sum()]
    bars = ax.bar(labels1, counts1, color=["#d73027", "#4575b4"], alpha=0.85, width=0.5)
    ax.set_title("Task 1 — Binary Mortality", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Patients", fontsize=11)
    for bar, cnt in zip(bars, counts1):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, str(cnt),
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(counts1) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Task 2
    ax = axes[1]
    labels2 = ["< 2 years (0)", "≥ 2 years (1)"]
    counts2 = [(y2 == 0).sum(), (y2 == 1).sum()]
    bars = ax.bar(labels2, counts2, color=["#fc8d59", "#1a9641"], alpha=0.85, width=0.5)
    ax.set_title("Task 2 — 2-Year Survival (Deceased Only)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Patients", fontsize=11)
    for bar, cnt in zip(bars, counts2):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5, str(cnt),
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(counts2) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("HCC-SPML — Dataset Class Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[evaluation] Class distribution plot saved → {save_path}")
    plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Console summary table
# ---------------------------------------------------------------------------

def print_results_table(cv_results: dict, task_name: str = "Task"):
    """Pretty-print cross-validation results."""
    print(f"\n{'='*72}")
    print(f"  {task_name} — 10-Fold Cross-Validation Results")
    print(f"{'='*72}")
    print(f"  {'Model':<24} {'Accuracy':>14} {'AUC-ROC':>14} {'F1-Score':>14}")
    print(f"  {'-'*66}")
    for name, m in cv_results.items():
        print(
            f"  {name:<24} "
            f"{m['accuracy_mean']:.4f}±{m['accuracy_std']:.3f}  "
            f"{m['auc_mean']:.4f}±{m['auc_std']:.3f}  "
            f"{m['f1_mean']:.4f}±{m['f1_std']:.3f}"
        )
    print(f"{'='*72}\n")
