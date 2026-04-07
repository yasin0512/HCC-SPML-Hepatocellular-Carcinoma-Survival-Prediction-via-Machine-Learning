"""
main.py
-------
Entry point for HCC-SPML:
Hepatocellular Carcinoma Survival Prediction via Machine Learning.

Usage
-----
    python main.py --data <path_to_excel_or_csv> [--output_dir outputs]

Pipeline
--------
  Step 1 — Data loading, sample selection, and dual-label construction
  Step 2 — Task 1: Binary mortality classification (alive vs. deceased)
           Train Logistic Regression, Random Forest, SVM
           Evaluate with 10-fold CV → Accuracy, AUC, F1
           Visualise: confusion matrices, ROC curves, performance comparison
  Step 3 — Task 2: 2-year survival classification (deceased patients only)
           Same model set and evaluation protocol
           Visualise: confusion matrices, per-class ROC curves
  Step 4 — Feature importance analysis (Random Forest)
  Step 5 — Dataset distribution summary

Reference
---------
  Lin, T.-J., & Chang, C.-Y.
  "HCC-SPML: Hepatocellular Carcinoma Survival Prediction via Machine Learning."
  CICET 2025.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import full_pipeline
from models import (
    get_models,
    cross_val_evaluate,
    train_all,
    compute_confusion_matrices,
    compute_roc_data,
    print_classification_reports,
)
from evaluation import (
    plot_confusion_matrices,
    plot_roc_curves,
    plot_roc_curves_per_class,
    plot_performance_comparison,
    plot_feature_importance,
    plot_class_distribution,
    print_results_table,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="HCC-SPML — Hepatocellular Carcinoma Survival Prediction via Machine Learning"
    )
    parser.add_argument(
        "--data", type=str, required=True,
        help="Path to clinical dataset (.xlsx or .csv).",
    )
    parser.add_argument(
        "--output_dir", type=str, default="outputs",
        help="Directory to save output plots. Default: outputs/",
    )
    parser.add_argument(
        "--cv_folds", type=int, default=10,
        help="Number of cross-validation folds (paper uses 10). Default: 10",
    )
    parser.add_argument(
        "--skip_task2", action="store_true",
        help="Skip Task 2 (2-year survival classification).",
    )
    return parser.parse_args()


def section(title: str):
    print(f"\n{'='*62}")
    print(f"  {title}")
    print(f"{'='*62}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Step 1 — Data preparation
    # ------------------------------------------------------------------
    section("STEP 1 — Data Loading & Preprocessing")
    data = full_pipeline(args.data, scale=True)

    X1, y1 = data["X1"], data["y1"]
    X2, y2 = data["X2"], data["y2"]
    feat_names = data["feature_names"]

    print(f"\n  Task 1 dataset: {X1.shape[0]} patients × {X1.shape[1]} features")
    print(f"  Task 2 dataset: {X2.shape[0]} deceased patients × {X2.shape[1]} features")

    # Class distribution plot
    dist_path = os.path.join(args.output_dir, "class_distribution.png")
    plot_class_distribution(y1, y2, save_path=dist_path)

    # ------------------------------------------------------------------
    # Step 2 — Task 1: Binary mortality classification
    # ------------------------------------------------------------------
    section("STEP 2 — Task 1: Binary Mortality Classification")
    print(f"\n  Running {args.cv_folds}-fold stratified cross-validation...\n")

    models = get_models()
    cv1 = cross_val_evaluate(X1, y1, models, n_splits=args.cv_folds, task_name="Task 1")
    print_results_table(cv1, task_name="Task 1 — Binary Mortality")

    perf1_path = os.path.join(args.output_dir, "task1_performance.png")
    plot_performance_comparison(cv1, task_name="Task 1 — Binary Mortality", save_path=perf1_path)

    # Train on full dataset for confusion matrices and ROC
    print("\n  Training on full dataset for visualisation...")
    fitted1 = train_all(X1, y1, get_models())
    print_classification_reports(fitted1, X1, y1)

    cms1 = compute_confusion_matrices(fitted1, X1, y1)
    cm1_path = os.path.join(args.output_dir, "task1_confusion_matrices.png")
    plot_confusion_matrices(
        cms1, task_name="Task 1 — Binary Mortality",
        class_labels=["Deceased (0)", "Alive (1)"],
        save_path=cm1_path,
    )

    roc1 = compute_roc_data(fitted1, X1, y1)
    roc1_path = os.path.join(args.output_dir, "task1_roc_curves.png")
    plot_roc_curves(
        roc1,
        title="ROC Curves — Task 1 (Binary Mortality)",
        save_path=roc1_path,
    )

    # ------------------------------------------------------------------
    # Step 3 — Task 2: 2-year survival classification
    # ------------------------------------------------------------------
    if not args.skip_task2:
        section("STEP 3 — Task 2: 2-Year Survival Classification (Deceased Only)")
        print(f"\n  Running {args.cv_folds}-fold stratified cross-validation...\n")

        models2 = get_models()
        cv2 = cross_val_evaluate(X2, y2, models2, n_splits=args.cv_folds, task_name="Task 2")
        print_results_table(cv2, task_name="Task 2 — 2-Year Survival")

        perf2_path = os.path.join(args.output_dir, "task2_performance.png")
        plot_performance_comparison(cv2, task_name="Task 2 — 2-Year Survival", save_path=perf2_path)

        print("\n  Training on full dataset for visualisation...")
        fitted2 = train_all(X2, y2, get_models())
        print_classification_reports(fitted2, X2, y2)

        cms2 = compute_confusion_matrices(fitted2, X2, y2)
        cm2_path = os.path.join(args.output_dir, "task2_confusion_matrices.png")
        plot_confusion_matrices(
            cms2, task_name="Task 2 — 2-Year Survival",
            class_labels=["< 2 years (0)", "≥ 2 years (1)"],
            save_path=cm2_path,
        )

        # Per-class ROC curves (replicates paper Fig. 2a and 2b)
        roc2_prefix = os.path.join(args.output_dir, "task2_roc")
        plot_roc_curves_per_class(
            fitted2, X2, y2,
            class_names=["< 2 years", "≥ 2 years"],
            save_path_prefix=roc2_prefix,
        )

    # ------------------------------------------------------------------
    # Step 4 — Feature importance (Random Forest, Task 1)
    # ------------------------------------------------------------------
    section("STEP 4 — Feature Importance Analysis")
    fi_path = os.path.join(args.output_dir, "feature_importance.png")
    plot_feature_importance(fitted1, feat_names, save_path=fi_path)

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    print(f"\n{'='*62}")
    print("  HCC-SPML pipeline complete.")
    print(f"  All outputs saved to: {os.path.abspath(args.output_dir)}/")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()
