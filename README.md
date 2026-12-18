# CISC3017 Bioinformatics — Final Project (2026)

**Category 1: Machine Learning Project** — featuring (1) a full three-stage cross-dataset TCR antigen specificity ML pipeline and (2) complete Lecture 07 / Exercise 5 multi-dataset clinical benchmark reproduction & improvement (`Lung Cancer`, `Kidney Disease`, `Early Gastric Cancer`), accompanied by exploratory data profiling utilities.

## Group Members & Contribution Statement

| Student Name | Student No. | Primary Responsibilities |
| :--- | :---: | :--- |
| **HOI KAI CHENG** | `UC325381` | Dataset audit & anti-leakage deduplication (fixing Pandas `NaN` key propagation), Step 1 baseline reproduction (data cleaning, encoding, stratified split, LR/RF baselines), Step 2 cross-dataset transfer & distribution shift quantification, Lecture 07 benchmark integration, and GitHub reproducibility packaging. |
| **LAM CHENG IO** | `UC325523` | Step 3 bioinformatics & clinical feature engineering (CDR3 physicochemical/core loop descriptors, V/J gene family & MHC interactions, multi-scale k-mer TF-IDF, clinical/morphometric ratios), imbalance-aware class weighting & validation-only hyperparameter tuning (LightGBM / LogReg / MLP / Ensemble), ablation & strict novel-CDR3 / cross-ROI validation, 6 high-resolution 300-DPI figures, and report writing/review. |

---

## Repository Structure

```text
CISC3017/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── inclass_dataset.xlsx                         # In-class VDJdb workbook (24,275 raw -> 21,809 unique)
│   ├── out-of-class dataset.xlsx                    # Out-of-class VDJdb workbook (69,359 raw -> 36,850 unseen unique)
│   ├── TCR dataset for analysis.xlsx                # McPAS-TCR reference dataset (optional)
│   └── lecture07/                                   # Lecture 07 / Exercise 5 clinical benchmark datasets
│       ├── lung_cancer/                             # LungCancer.csv (n=800, 41 features), LungCancer_cfs.csv
│       ├── kidney_disease/                          # KidneyDisease.csv (n=300, 30 biomarkers)
│       └── early_gastric_cancer/                    # EarlyGastricCancer.csv (n=7,710 cells, 33 tissue ROIs)
├── category1_ml/                                    # Main Category 1: Machine Learning Project
│   ├── ml_pipeline.py                               # Track 1: 3-stage cross-dataset ML pipeline (SEED=42)
│   ├── lecture07_pipeline.py                        # Track 2: Lecture 07 multi-dataset benchmark & improvement (SEED=42)
│   ├── build_ml_report.py                           # Synchronized Word report generator (reads both JSON logs)
│   ├── ml_results.json                              # Full Track 1 metrics, shift stats & validation tuning log
│   ├── lecture07_results.json                       # Full Track 2 metrics, leakage diagnostics & feature gains
│   ├── figures/                                     # 6 publication-grade 300-DPI PNG figures
│   │   ├── fig1_eda_distribution_shift.png
│   │   ├── fig2_model_performance_comparison.png
│   │   ├── fig3_interpretability_confusion_importance.png
│   │   ├── fig4_ablation_and_per_class_f1.png
│   │   ├── fig5_lecture07_benchmark_comparison.png
│   │   └── fig6_lecture07_feature_importance_corr.png
│   ├── tables/                                      # Exported CSV audit & fair comparison tables
│   │   ├── deduplication_audit.csv
│   │   ├── fair_comparison.csv
│   │   ├── per_class_comparison.csv
│   │   ├── top30_feature_importance.csv
│   │   └── lecture07_benchmark_comparison.csv
│   └── reports/
│       └── CISC3017_Category1_ML_Project_Report.docx
└── scripts/                                         # Standalone EDA & data profiling utilities
    ├── profile_data.py
    ├── profile_overlap.py
    └── profile_score.py
```

---

## Environment Setup

Tested on **Python 3.12**:

```bash
python -m pip install -r requirements.txt
```

## One-Click Reproduction (Category 1 ML)

All random seeds are globally fixed to `SEED = 42` (`PYTHONHASHSEED`, `random`, `numpy`, `torch`, `scikit-learn`, and `lightgbm` deterministic mode).

```bash
# 1. Track 1: Full 3-stage cross-dataset ML pipeline (VDJdb In-class -> Unseen Out-of-class + Figures 1-4)
python category1_ml/ml_pipeline.py

# 2. Track 2: Lecture 07 / Exercise 5 multi-dataset clinical benchmarks (Lung, Kidney, Gastric + Figures 5-6)
python category1_ml/lecture07_pipeline.py

# 3. Regenerate the unified Word report directly from ml_results.json & lecture07_results.json
python category1_ml/build_ml_report.py
```

---

## Key Experimental Results

### Track 1 — Cross-Dataset VDJdb Transfer (Unseen Out-of-Class, `n = 36,850`, 0% Overlap)

| Stage / Model | Accuracy | Macro-F1 | Weighted-F1 | Macro ROC-AUC | Macro PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Step 1 Baseline RF (In-class Test, `n=3,272`) | 0.8209 | 0.6717 | 0.8136 | 0.9369 | 0.7466 |
| **Step 2 Transfer Baseline RF (Unseen Out)** | **0.8219** | **0.6696** | **0.8140** | **0.9349** | **0.7318** |
| **Step 3 Improved Hybrid Ensemble (Unseen Out)** | **0.8245** | **0.6964** | **0.8209** | **0.9408** | **0.7492** |
| *Gain (Step 3 vs. Step 2 Transfer Baseline)* | *+0.0026* | ***+0.0268*** | *+0.0069* | *+0.0059* | *+0.0174* |

### Track 2 — Lecture 07 / Exercise 5 Structured Medical Benchmarks (Leakage-Free CV)

| Dataset | Validation Protocol | Ex5 DT Baseline (Acc / F1 / AUC) | Improved Ensemble (Acc / F1 / AUC) | Gain (Macro-F1 / AUC) |
| :--- | :--- | :---: | :---: | :---: |
| Lung Cancer (`n=800`, Binary) | 10-Fold Stratified CV (`ID` dropped) | 0.7000 / 0.6897 / 0.7563 | **0.7975 / 0.7930 / 0.8651** | **+0.1033 / +0.1088** |
| Kidney Disease (`n=294`, 4-Class) | 5-Fold Clean CV (No pre-split SMOTE / `Disease_ID`) | 0.7381 / 0.5724 / 0.7602 | **0.8129 / 0.6648 / 0.9352** | **+0.0924 / +0.1750** |
| Kidney Binary MN vs IgAN (`n=300`) | 5-Fold Clean CV (In-fold class weights) | 0.9033 / 0.9001 / 0.9003 | **0.9633 / 0.9621 / 0.9879** | **+0.0620 / +0.0876** |
| Early Gastric Cancer (`n=7,710`, 33 ROIs) | 5-Fold Cross-ROI Group CV (`X/Y` dropped) | 0.6171 / 0.3816 / 0.5626 | **0.5916 / 0.5718 / 0.5959** | **+0.1902 / +0.0333** |
| Early Gastric — Unseen ROI-Level (`n=33` ROIs) | Aggregated cell probabilities per unseen ROI | — | **Acc 0.6667 / F1 0.6617 / AUC 0.8759** | Slide-level generalization |
