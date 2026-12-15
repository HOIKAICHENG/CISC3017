# CISC3017 Bioinformatics — Final Project (2026)

University of Macau · **Category 1: Machine Learning Project** (Cross-Dataset Prediction of Human TCR Antigen Specificity), accompanied by exploratory profiling utilities and a Category 2 biostatistical reference analysis.

---

## Repository Structure

```text
CISC3017/
├── .gitignore
├── README.md
├── requirements.txt
├── data/                                            # Curated TCR-epitope datasets
│   ├── inclass_dataset.xlsx                         # In-class VDJdb workbook (24,275 raw -> 21,809 unique)
│   ├── out-of-class dataset.xlsx                    # Out-of-class VDJdb workbook (69,359 raw -> 36,850 unseen unique)
│   └── TCR dataset for analysis.xlsx                # McPAS-TCR reference dataset (optional)
├── category1_ml/                                    # Main Category 1: Machine Learning Project
│   ├── ml_pipeline.py                               # End-to-end 3-stage ML pipeline (SEED=42)
│   ├── build_ml_report.py                           # Synchronized Word report generator
│   ├── ml_results.json                              # Full reproducible metrics, shift stats & tuning log
│   ├── figures/                                     # 4 publication-grade 300-DPI PNG figures
│   │   ├── fig1_eda_distribution_shift.png
│   │   ├── fig2_model_performance_comparison.png
│   │   ├── fig3_interpretability_confusion_importance.png
│   │   └── fig4_ablation_and_per_class_f1.png
│   ├── tables/                                      # Exported CSV audit & comparison tables
│   │   ├── deduplication_audit.csv
│   │   ├── fair_comparison.csv
│   │   ├── per_class_comparison.csv
│   │   └── top30_feature_importance.csv
│   └── reports/
│       └── CISC3017_Category1_ML_Project_Report.docx
├── category2_biostatistics/                         # Category 2 biostatistics reference pipeline
│   ├── analysis.py
│   ├── build_report.py
│   ├── results.json
│   ├── figures/
│   ├── tables/
│   └── reports/
│       └── CISC3017_Biostatistics_Project_Report.docx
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
# 1. Run full 3-stage ML pipeline (Step 1 Baseline -> Step 2 Leakage-Free Transfer -> Step 3 Improvement)
python category1_ml/ml_pipeline.py

# 2. Regenerate the Word report directly from ml_results.json and category1_ml/figures/
python category1_ml/build_ml_report.py
```

### Optional Utilities

```bash
# Data overlap & exploratory profiling
python scripts/profile_overlap.py
python scripts/profile_data.py
python scripts/profile_score.py

# Category 2 biostatistics reference analysis
python category2_biostatistics/analysis.py
python category2_biostatistics/build_report.py
```

---

## Key Category 1 Results (Unseen Out-of-Class, `n = 36,850`, 0% Overlap)

| Stage / Model | Accuracy | Macro-F1 | Weighted-F1 | Macro ROC-AUC | Macro PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Step 1 Baseline RF (In-class Test, `n=3,272`) | 0.8209 | 0.6717 | 0.8136 | 0.9369 | 0.7466 |
| **Step 2 Transfer Baseline RF (Unseen Out)** | **0.8219** | **0.6696** | **0.8140** | **0.9349** | **0.7318** |
| **Step 3 Improved Hybrid Ensemble (Unseen Out)** | **0.8245** | **0.6964** | **0.8209** | **0.9408** | **0.7492** |
| *Gain (Step 3 vs. Step 2 Transfer Baseline)* | *+0.0026* | ***+0.0268*** | *+0.0069* | *+0.0059* | *+0.0174* |

- **Anti-leakage verification**: 100% of `inclass_dataset.xlsx` keys overlap inside `out-of-class dataset.xlsx`; evaluating without deduplication artificially inflates Baseline RF Macro-F1 to `0.7286` (+5.90 pp).
- **Strict novel-CDR3 generalization** (`n = 33,743` unseen records with zero CDR3 overlap with in-class): Macro-F1 improves from `0.6601` to **`0.6868` (+2.67 pp)**.
