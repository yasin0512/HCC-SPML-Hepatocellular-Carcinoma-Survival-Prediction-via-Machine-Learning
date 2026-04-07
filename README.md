# HCC-SPML: Hepatocellular Carcinoma Survival Prediction via Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Conference](https://img.shields.io/badge/CICET-2025-orange)](paper/)

Official implementation of the paper:

> **HCC-SPML: Hepatocellular Carcinoma Survival Prediction via Machine Learning**  
> Tsung-Jung Lin, Chih-Yung Chang  
> *The International Conference on Recent Advancements in Computing in AI, IoT and Computer Engineering Technology (CICET 2025)*

---

## Overview

HCC-SPML is a **multi-task machine learning framework** for predicting post-surgical prognosis in hepatocellular carcinoma (HCC) patients. Given the high variability in post-operative outcomes — influenced by tumor burden, liver function, histological characteristics, and comorbidities — this framework moves beyond traditional staging systems (TNM, BCLC) by simultaneously solving two clinically meaningful prediction tasks:

| Task | Problem | Output |
|---|---|---|
| **Task 1** | Binary mortality classification | Alive (1) vs. Deceased (0) after surgery |
| **Task 2** | Two-year survival classification (deceased only) | Survived ≥ 2 years (1) vs. < 2 years (0) |

---

## Framework Architecture

```
Raw Clinical Dataset  (703 HCC surgical cases, 127 variables)
          │
          ▼
┌──────────────────────────────────────────┐
│  Stage 1 — Sample Selection              │
│  ┌──────────────────────────────────┐    │
│  │ Surgery code > 20                │    │
│  │   (definitive hepatic resection) │    │
│  │ Death cause ∈ {C22.0, 0000}      │    │
│  │   (liver cancer or still alive)  │    │
│  └──────────────────────────────────┘    │
└──────────────────────────────────────────┘
          │   215 patients retained
          ▼
┌──────────────────────────────────────────┐
│  Stage 2 — Dual-Label Construction       │
│  ┌────────────────────┐                  │
│  │ Task 1 label       │  1=alive, 0=dead │
│  └────────────────────┘                  │
│  ┌────────────────────┐                  │
│  │ Task 2 label       │  1=≥24m, 0=<24m  │
│  │ (deceased only)    │                  │
│  └────────────────────┘                  │
└──────────────────────────────────────────┘
          │
          ▼
┌──────────────────────────────────────────┐
│  Stage 3 — Feature Engineering           │
│  • 7 clinical features selected          │
│  • Min-max normalisation [0, 1]          │
│  • Missing value removal                 │
└──────────────────────────────────────────┘
          │
          ▼
┌──────────────────────────────────────────┐
│  Stage 4 — Multi-Task Classification     │
│  ┌──────────────────────────────────┐    │
│  │ Logistic Regression (baseline)   │    │
│  │ Random Forest  (best performer)  │    │
│  │ SVM (RBF kernel)                 │    │
│  └──────────────────────────────────┘    │
│  Evaluation: 10-fold stratified CV       │
│  Metrics: Accuracy · AUC · F1 · CM       │
└──────────────────────────────────────────┘
```

---

## Clinical Background

Hepatocellular carcinoma (HCC) is the sixth most commonly diagnosed malignancy worldwide and ranks fourth among cancer-related causes of death. In Taiwan, it consistently appears among the top ten causes of cancer mortality. The etiology of HCC is closely linked to chronic liver conditions — most notably cirrhosis arising from hepatitis B or C virus infection, excessive alcohol use, and dietary aflatoxin exposure.

Despite advances in surgical technique and perioperative management, post-operative survival in HCC patients remains highly heterogeneous. Conventional staging tools such as TNM and BCLC rely on a limited set of clinical parameters and fail to capture the complex, nonlinear interactions among clinical, pathological, and demographic variables. This framework addresses that gap using machine learning models trained on real clinical data.

---

## Repository Structure

```
HCC-SPML/
├── main.py                   # Pipeline entry point
├── src/
│   ├── preprocessing.py      # Sample selection, date conversion, label construction, normalisation
│   ├── models.py             # Classifier definitions, 10-fold CV evaluation, confusion matrices, ROC
│   └── evaluation.py         # All visualisation functions (5 plot types)
├── outputs/                  # Generated plots (created at runtime)
├── paper/
│   └── HCCSPML_CICET2025.pdf # Published conference paper
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Dataset

> ⚠️ **The clinical dataset is NOT included in this repository** due to patient privacy regulations (personal health information).

### Source

The original dataset was collected by the **Gastroenterology Division, Taipei City Hospital, Ren-Ai Branch**. It contains **703 hepatocellular carcinoma surgical cases** with **127 clinical variables** recorded across multiple years.

### Sample Selection Criteria

| Criterion | Value | Rationale |
|---|---|---|
| Surgery code | > 20 | Definitive hepatic resection only |
| Death cause | `C22.0` or `0000` | Liver cancer-specific death OR still alive |

After filtering and removing cases with missing values: **~166 patients** (matching the paper's confusion matrix totals of 40+126 = 166).

### Input Features

The model uses **7 clinical variables** as input features:

| Feature | Description | Type |
|---|---|---|
| `gender` | Patient sex (0 = male, 1 = female) | Binary |
| `age` | Age at diagnosis (years) | Continuous |
| `AFP` | Alpha-fetoprotein level (ng/mL) — tumour marker | Continuous |
| `tumor_size` | Maximum tumour diameter (cm) | Continuous |
| `histological_grade` | Pathological differentiation grade (1–4) | Ordinal |
| `vascular_invasion` | Lymphovascular invasion status | Categorical |
| `fibrosis_score` | Liver fibrosis degree (Metavir F0–F6) | Ordinal |

### Target Labels

**Task 1 — Binary Mortality Classification**
```
label_mortality:
  1 = patient alive at last follow-up
  0 = patient deceased (from HCC)
```

**Task 2 — Two-Year Survival Classification (deceased patients only)**
```
label_2yr_survival:
  1 = survival months ≥ 24 (survived more than 2 years)
  0 = survival months  < 24 (died within 2 years)
```

Survival months are computed as the number of months from **date of surgical resection** to **date of last contact or death**.

### Adapting to Your Own Dataset

1. Prepare a CSV or Excel file with the columns described above.
2. Update `COLUMN_MAPPING` in `src/preprocessing.py` to map your column names to the expected English names.
3. Update `SURGERY_CODE_COL`, `DEATH_CAUSE_COL`, `SURGERY_DATE_COL`, `LAST_CONTACT_COL`, and `SURVIVAL_STATUS_COL` to match your dataset's column names.
4. Adjust the date conversion logic if your dataset uses a different date format (the default expects ROC calendar format: `YYYMMDD` as an integer).

---

## Installation

```bash
git clone https://github.com/<your-username>/HCC-SPML.git
cd HCC-SPML
pip install -r requirements.txt
```

**Python 3.10+** is required.

---

## Usage

```bash
python main.py --data <path/to/dataset.xlsx> [OPTIONS]
```

### Options

| Argument | Default | Description |
|---|---|---|
| `--data` | *(required)* | Path to input dataset (`.xlsx` or `.csv`) |
| `--output_dir` | `outputs/` | Directory to save generated plots |
| `--cv_folds` | `10` | Number of cross-validation folds (paper uses 10) |
| `--skip_task2` | `False` | Skip Task 2 (run Task 1 only) |

### Example

```bash
python main.py --data data/hcc_patients.xlsx --output_dir outputs --cv_folds 10
```

---

## Output Plots

| File | Description |
|---|---|
| `class_distribution.png` | Bar chart of class balance for Task 1 and Task 2 |
| `task1_performance.png` | Accuracy, AUC, F1 comparison across models (Task 1) |
| `task1_confusion_matrices.png` | Confusion matrices for all 3 models (Task 1) |
| `task1_roc_curves.png` | ROC curves for all models (Task 1) |
| `task2_performance.png` | Accuracy, AUC, F1 comparison across models (Task 2) |
| `task2_confusion_matrices.png` | Confusion matrices for all 3 models (Task 2) |
| `task2_roc_class0.png` | ROC curve per model for class "< 2 years" (Task 2) |
| `task2_roc_class1.png` | ROC curve per model for class "≥ 2 years" (Task 2) |
| `feature_importance.png` | Random Forest feature importance bar chart |

---

## Models

Three classifiers are compared across both tasks:

| Model | Description | Key Advantage |
|---|---|---|
| **Logistic Regression** | Linear probabilistic classifier | Interpretable; linear decision boundary |
| **Random Forest** | Ensemble of decision trees (bagging) | Captures non-linear interactions; robust to overfitting |
| **SVM (RBF)** | Support vector machine with RBF kernel | Non-linear decision boundary; effective in high-dimensional spaces |

All models use `class_weight='balanced'` to account for the inherent class imbalance in HCC survival datasets.

### Evaluation Protocol

- **10-fold stratified cross-validation** (stratified to preserve class ratios across folds)
- **Metrics**: Accuracy, AUC-ROC, F1-Score, Sensitivity, Specificity
- **Visualisation**: Confusion matrices, ROC curves (overall and per-class for Task 2)

---

## Multi-Task Learning Objective

The framework optimises two binary cross-entropy losses simultaneously:

**Task 1 loss:**

$$\mathcal{L}^{(1)} = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i^{(1)} \log \hat{y}_i^{(1)} + (1 - y_i^{(1)}) \log(1 - \hat{y}_i^{(1)}) \right]$$

**Task 2 loss:**

$$\mathcal{L}^{(2)} = -\frac{1}{n'} \sum_{i=1}^{n'} \left[ y_i^{(2)} \log \hat{y}_i^{(2)} + (1 - y_i^{(2)}) \log(1 - \hat{y}_i^{(2)}) \right]$$

**Total multi-task loss:**

$$\mathcal{L}_{total} = \mathcal{L}^{(1)} + \lambda \cdot \mathcal{L}^{(2)}, \quad \lambda \in [0, 1]$$

where $n'$ is the number of deceased patients used in Task 2.

---

## Key Results (Paper)

From the published paper, using 10-fold cross-validation:

**Task 1 — Binary Mortality Classification**

| Model | True Positive | False Positive | True Negative | False Negative |
|---|---|---|---|---|
| Random Forest | 87 | 20 | 20 | 39 |
| Logistic Regression | 93 | 14 | 19 | 40 |
| SVM | 95 | 12 | 8 | 51 |

**Random Forest achieved the best sensitivity-specificity balance**, maintaining the lowest false-negative rate — critical in clinical settings where missing a high-risk patient carries significant consequences.

**Task 2 — Two-Year Survival**

Random Forest also outperformed the other classifiers in AUC across both survival classes (< 2 years and ≥ 2 years), demonstrating consistent discriminatory power.

---

## Paper

The published paper is available in [`paper/HCCSPML_CICET2025.pdf`](paper/HCCSPML_CICET2025.pdf).

**Citation:**
```bibtex
@inproceedings{lin2025hccspml,
  title     = {HCC-SPML: Hepatocellular Carcinoma Survival Prediction via Machine Learning},
  author    = {Lin, Tsung-Jung and Chang, Chih-Yung},
  booktitle = {The International Conference on Recent Advancements in Computing
               in AI, IoT and Computer Engineering Technology (CICET 2025)},
  year      = {2025}
}
```

---

## Related Repository

This project is part of a two-paper series on HCC survival prediction:

| Repo | Paper | Focus |
|---|---|---|
| **HCC-SPML** (this repo) | CICET 2025 | Multi-task classification (mortality + 2-year survival) |
| [ISPF](https://github.com/<your-username>/ISPF) | CICET 2025 | Regression (survival months) + K-means pre-clustering |

---

## License

This project is released under the [MIT License](LICENSE).
