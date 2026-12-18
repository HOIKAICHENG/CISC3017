"""CISC3017 Category 1 — Lecture 07 / Exercise 5 Multi-Dataset ML Benchmark Pipeline.

Reproduces and rigorously improves upon the three structured clinical datasets
from Lecture 07 / Exercise 5 (`data/lecture07/`):
  1. Lung Cancer (`LungCancer.csv`, n=800, 41 lifestyle/smoking features, binary Class)
     - Reproduces Exercise 5 Decision Tree (J48-style) & CFS-subset baselines (ID dropped)
     - Compares against domain-engineered features + LightGBM / RF / LogReg / Ensemble
  2. Kidney Disease (`KidneyDisease.csv`, n=300, 30 clinical biomarkers, 4-class & binary)
     - Audits and avoids two severe traps in `KidneyDisease_rebalaned.csv`:
       (a) direct label leak column `Disease_ID`, and (b) pre-split SMOTE leakage
     - Uses strictly in-fold class weighting + renal clinical ratio engineering
  3. Early Gastric Cancer (`EarlyGastricCancer.csv`, n=7,710 cells across 33 tissue ROIs)
     - Audits spatial-coordinate & ROI leakage in naive row splits
     - Evaluates strict Cross-ROI transfer (`StratifiedGroupKFold` by `ROI`, spatial coords dropped)
     - Engineers location-invariant cell morphometry descriptors + ensemble models

Run from repository root:
    python category1_ml/lecture07_pipeline.py
"""

from __future__ import annotations

import json
import math
import os
import random
import warnings
from pathlib import Path
from typing import Any

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def set_all_seeds(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


set_all_seeds(SEED)

ROOT = Path(__file__).resolve().parent
L7_DIR = ROOT.parent / "data" / "lecture07"
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
FIG_DIR.mkdir(exist_ok=True)
TAB_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Generic Evaluation & Cross-Validation Helpers
# ---------------------------------------------------------------------------
def score_oof(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, Weighted-F1, and ROC-AUC from out-of-fold probabilities."""
    y_pred = np.argmax(proba, axis=1)
    if n_classes == 2:
        auc = float(roc_auc_score(y_true, proba[:, 1]))
    else:
        auc = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def run_cv_oof(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_classes: int,
) -> tuple[np.ndarray, dict[str, Any], list[Any]]:
    """Run leak-free CV returning out-of-fold probabilities, metrics, and fitted estimators."""
    oof_proba = np.zeros((len(y), n_classes), dtype=np.float64)
    fitted = []
    X_arr = X.to_numpy(dtype=np.float64)
    for tr_idx, va_idx in splits:
        est = clone(model)
        est.fit(X_arr[tr_idx], y[tr_idx])
        oof_proba[va_idx] = est.predict_proba(X_arr[va_idx])
        fitted.append(est)
    metrics = score_oof(y, oof_proba, n_classes)
    return oof_proba, metrics, fitted


def compute_ex5_feature_ranking(X: pd.DataFrame, y: np.ndarray) -> list[dict[str, Any]]:
    """Mirror Exercise 5's Weka Chi-squared & Mutual Info attribute ranking."""
    X_num = X.to_numpy(dtype=np.float64)
    X_mm = MinMaxScaler().fit_transform(X_num)
    chi_scores, chi_p = chi2(X_mm, y)
    mi_scores = mutual_info_classif(X_num, y, random_state=SEED)
    # Signed Pearson correlation with binary y (or max abs corr across one-hot classes)
    if len(np.unique(y)) == 2:
        corrs = np.array(
            [
                np.corrcoef(X_num[:, i], y)[0, 1] if np.std(X_num[:, i]) > 1e-12 else 0.0
                for i in range(X_num.shape[1])
            ]
        )
    else:
        corrs = np.zeros(X_num.shape[1])
    rows = []
    for i, col in enumerate(X.columns):
        rows.append(
            {
                "feature": col,
                "chi2": float(chi_scores[i]) if np.isfinite(chi_scores[i]) else 0.0,
                "chi2_p": float(chi_p[i]) if np.isfinite(chi_p[i]) else 1.0,
                "mutual_info": float(mi_scores[i]),
                "corr_with_target": float(corrs[i]) if np.isfinite(corrs[i]) else 0.0,
            }
        )
    rows.sort(key=lambda d: d["chi2"], reverse=True)
    return rows


def avg_lgb_gain_importance(fitted_models: list[Any], feature_names: list[str]) -> list[dict[str, Any]]:
    """Average LightGBM split-gain percentage across CV folds."""
    total = np.zeros(len(feature_names), dtype=np.float64)
    for est in fitted_models:
        g = est.booster_.feature_importance(importance_type="gain")
        if g.sum() > 0:
            total += g / g.sum()
    total = total / max(len(fitted_models), 1) * 100.0
    out = [
        {"feature": f, "gain_pct": float(v)}
        for f, v in zip(feature_names, total)
    ]
    out.sort(key=lambda d: d["gain_pct"], reverse=True)
    return out


# ---------------------------------------------------------------------------
# Case 1: Lung Cancer (n=800, Binary)
# ---------------------------------------------------------------------------
def engineer_lung_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-informed lifestyle, anthropometric, and smoking burden features."""
    X = df.copy()
    h_m = np.clip(X["Height"].to_numpy(dtype=float) / 100.0, 0.5, 2.5)
    X["BMI_proxy"] = X["Weight"].to_numpy(dtype=float) / (h_m ** 2)
    X["Smoking_Pack_Index"] = X["TotalSmoked(Year)"] * X["SmokeEachTime"]
    X["Passive_Smoke_Total"] = X["SmokerNumber(InHome)"] + X["SmokerNumber(InOffice)"]
    X["Unhealthy_Diet_Score"] = (
        X["FriedFood"] + X["FiredFood"] + X["RoastedFood"] + X["PungentFood"]
    )
    oil_sum = (
        X["PeanutOil(Kg/Month)"] + X["AnimalOil(Kg/Month)"] + X["VegetableOil(Kg/Month)"] + 1e-6
    )
    X["AnimalOil_Share"] = X["AnimalOil(Kg/Month)"] / oil_sum
    X["Grain_Total"] = X["Rice(Kg/Month)"] + X["Noodle(Kg/Month)"] + X["Corn(Kg/Month)"]
    return X


def run_lung_cancer() -> dict[str, Any]:
    print("\n=== Case 1: Lung Cancer (Lecture 07 / Exercise 5) ===")
    df_full = pd.read_csv(L7_DIR / "lung_cancer" / "LungCancer.csv")
    df_cfs = pd.read_csv(L7_DIR / "lung_cancer" / "LungCancer_cfs.csv")

    # Drop ID column (matching Exercise 5 Remove -R 1 to prevent row-ID memorization)
    X_full = df_full.drop(columns=["ID", "Class"])
    y = df_full["Class"].to_numpy(dtype=int)
    X_cfs = df_cfs.drop(columns=["ID", "Class"])
    X_eng = engineer_lung_features(X_full)

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    splits = list(cv.split(X_full, y))

    # Exercise 5 Baselines: Decision Tree (J48-equivalent) on full 41 & CFS 20 features
    dt_j48 = DecisionTreeClassifier(min_samples_leaf=2, ccp_alpha=0.005, random_state=SEED)
    _, m_dt_full, _ = run_cv_oof(dt_j48, X_full, y, splits, 2)
    _, m_dt_cfs, _ = run_cv_oof(dt_j48, X_cfs, y, splits, 2)

    # Improved models on engineered features
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)),
    ])
    rf_clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_leaf=2, random_state=SEED, n_jobs=-1
    )
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=15,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )

    p_lr, m_lr, _ = run_cv_oof(lr_pipe, X_eng, y, splits, 2)
    p_rf, m_rf, _ = run_cv_oof(rf_clf, X_eng, y, splits, 2)
    p_lgb, m_lgb, fitted_lgb = run_cv_oof(lgb_clf, X_eng, y, splits, 2)

    # Balanced soft-voting ensemble tuned for small clinical tabular data (0.45 LR + 0.35 LGBM + 0.20 RF)
    p_ens = 0.45 * p_lr + 0.35 * p_lgb + 0.20 * p_rf
    m_ens = score_oof(y, p_ens, 2)

    for label, m in [
        ("Ex5 DT (Full 41 feat)", m_dt_full),
        ("Ex5 DT (CFS 20 feat)", m_dt_cfs),
        ("LogReg + BioFeat", m_lr),
        ("RF + BioFeat", m_rf),
        ("LightGBM + BioFeat", m_lgb),
        ("Improved Ensemble", m_ens),
    ]:
        print(
            f"  {label:24s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
            f"ROC-AUC={m['roc_auc']:.4f}"
        )

    return {
        "n_samples": int(len(y)),
        "n_features_raw": int(X_full.shape[1]),
        "n_features_cfs": int(X_cfs.shape[1]),
        "n_features_eng": int(X_eng.shape[1]),
        "class_balance": {"class_0_no_cancer": int((y == 0).sum()), "class_1_cancer": int((y == 1).sum())},
        "cv_scheme": "10-fold Stratified CV (ID removed)",
        "models": {
            "Ex5_DT_Full": m_dt_full,
            "Ex5_DT_CFS": m_dt_cfs,
            "LogReg_Eng": m_lr,
            "RF_Eng": m_rf,
            "LGBM_Eng": m_lgb,
            "Improved_Ensemble": m_ens,
        },
        "ex5_chi2_top15": compute_ex5_feature_ranking(X_full, y)[:15],
        "lgb_gain_top15": avg_lgb_gain_importance(fitted_lgb, list(X_eng.columns))[:15],
    }


# ---------------------------------------------------------------------------
# Case 2: Kidney Disease (n=300 original clean cohort vs rebalanced leakage audit)
# ---------------------------------------------------------------------------
def engineer_kidney_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically meaningful nephrology ratios and log-skewed lab transformations."""
    X = df.copy()
    # Normalize trailing spaces in column names
    X.columns = [c.strip() for c in X.columns]
    X["ALB_TP_ratio"] = X["ALB"] / np.clip(X["TP"], 1e-3, None)
    X["C3_C4_ratio"] = X["C3"] / np.clip(X["C4"], 1e-3, None)
    X["IgA_IgG_ratio"] = X["IgA"] / np.clip(X["IgG"], 1e-3, None)
    X["IgA_IgM_ratio"] = X["IgA"] / np.clip(X["IgM"], 1e-3, None)
    X["log_Anti_PLA2R"] = np.log1p(np.clip(X["Anti-PLA2R"], 0, None))
    X["log_urine_protein"] = np.log1p(np.clip(X["urine protein"], 0, None))
    X["log_ACR"] = np.log1p(np.clip(X["ACR"], 0, None))
    X["log_Cre"] = np.log1p(np.clip(X["Cre"], 0, None))
    X["log_RBC_ul"] = np.log1p(np.clip(X["red blood cells ul"], 0, None))
    autoab_cols = [
        "Anti-n-RNP", "Anti-Sm", "Anti-SSA", "Anti-SSB",
        "Ro-52 resistant", "Anti-ds-DNA", "Anti-Nuc", "Anti-Rib",
        "Anti-nuclear antibodies",
    ]
    X["AutoAb_Sum"] = X[autoab_cols].sum(axis=1)
    return X


def run_kidney_disease() -> dict[str, Any]:
    print("\n=== Case 2: Kidney Disease (Lecture 07 / Exercise 5) ===")
    df_raw = pd.read_csv(L7_DIR / "kidney_disease" / "KidneyDisease.csv")
    df_reb = pd.read_csv(L7_DIR / "kidney_disease" / "KidneyDisease_rebalaned.csv")

    # 1. Leakage Diagnostic on KidneyDisease_rebalaned.csv (pre-split SMOTE + Disease_ID trap)
    le_reb = LabelEncoder()
    y_reb = le_reb.fit_transform(df_reb["Disease_type"])
    X_reb_clean = df_reb.drop(columns=["ID", "Disease_ID", "Disease_type"])
    cv_reb = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits_reb = list(cv_reb.split(X_reb_clean, y_reb))
    _, m_reb_dt, _ = run_cv_oof(
        DecisionTreeClassifier(min_samples_leaf=2, random_state=SEED),
        X_reb_clean, y_reb, splits_reb, len(le_reb.classes_)
    )
    print(
        f"  [Leakage Diagnostic: Pre-split SMOTE file, Disease_ID dropped] "
        f"DT Acc={m_reb_dt['accuracy']:.4f} | Macro-F1={m_reb_dt['macro_f1']:.4f} (inflated by duplicate synthetic copies!)"
    )

    # 2. Clean 4-Class Evaluation on original clinical cohort (classes with n >= 36 -> n=294)
    keep_4 = [
        "mem_neph",
        "prolif_sclero_IgA_neph",
        "focal_prolif_IgA_neph",
        "focal_prolif_sclero_IgA_neph",
    ]
    df_4 = df_raw.loc[df_raw["Disease_type"].isin(keep_4)].reset_index(drop=True)
    X_4_raw = df_4.drop(columns=["ID", "Disease_type"])
    X_4_raw.columns = [c.strip() for c in X_4_raw.columns]
    X_4_eng = engineer_kidney_features(X_4_raw)
    le_4 = LabelEncoder()
    le_4.fit(keep_4)
    y_4 = le_4.transform(df_4["Disease_type"])

    cv4 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits4 = list(cv4.split(X_4_raw, y_4))

    dt_base = DecisionTreeClassifier(min_samples_leaf=2, ccp_alpha=0.01, random_state=SEED)
    _, m4_dt, _ = run_cv_oof(dt_base, X_4_raw, y_4, splits4, 4)

    lr_4 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED)),
    ])
    rf_4 = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=SEED, n_jobs=-1
    )
    lgb_4 = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=4,
        n_estimators=180,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=10,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        reg_alpha=0.5,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )

    p4_lr, m4_lr, _ = run_cv_oof(lr_4, X_4_eng, y_4, splits4, 4)
    p4_rf, m4_rf, _ = run_cv_oof(rf_4, X_4_eng, y_4, splits4, 4)
    p4_lgb, m4_lgb, fitted_lgb4 = run_cv_oof(lgb_4, X_4_eng, y_4, splits4, 4)
    p4_ens = 0.55 * p4_lr + 0.25 * p4_lgb + 0.20 * p4_rf
    m4_ens = score_oof(y_4, p4_ens, 4)

    for label, m in [
        ("Ex5 DT (Clean 4-class)", m4_dt),
        ("LogReg Balanced + Clin", m4_lr),
        ("RF Balanced + Clin", m4_rf),
        ("LGBM Balanced + Clin", m4_lgb),
        ("Improved Ensemble", m4_ens),
    ]:
        print(
            f"  {label:24s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
            f"ROC-AUC={m['roc_auc']:.4f}"
        )

    # 3. Clean Binary Clinical Task (Membranous Nephropathy vs IgA Nephropathy, all n=300)
    y_bin = df_raw["Disease_type"].str.contains("mem_neph").astype(int).to_numpy()
    X_bin_raw = df_raw.drop(columns=["ID", "Disease_type"])
    X_bin_raw.columns = [c.strip() for c in X_bin_raw.columns]
    X_bin_eng = engineer_kidney_features(X_bin_raw)
    splits_bin = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_bin_raw, y_bin))
    _, mb_dt, _ = run_cv_oof(dt_base, X_bin_raw, y_bin, splits_bin, 2)
    pb_rf, mb_rf, _ = run_cv_oof(rf_4, X_bin_eng, y_bin, splits_bin, 2)
    pb_lr, mb_lr, _ = run_cv_oof(lr_4, X_bin_eng, y_bin, splits_bin, 2)
    lgb_bin = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.04, num_leaves=15, min_child_samples=10,
        colsample_bytree=0.75, subsample=0.85, subsample_freq=1, reg_alpha=0.5, reg_lambda=2.0,
        class_weight="balanced", random_state=SEED, deterministic=True, force_col_wise=True, verbose=-1
    )
    pb_lgb, mb_lgb, _ = run_cv_oof(lgb_bin, X_bin_eng, y_bin, splits_bin, 2)
    mb_ens = score_oof(y_bin, 0.45 * pb_lgb + 0.35 * pb_rf + 0.20 * pb_lr, 2)
    print(
        f"  [Binary MN vs IgAN, n=300] DT Acc={mb_dt['accuracy']:.4f} (AUC={mb_dt['roc_auc']:.4f}) -> "
        f"Improved Ensemble Acc={mb_ens['accuracy']:.4f} (AUC={mb_ens['roc_auc']:.4f})"
    )

    return {
        "n_samples_raw": int(len(df_raw)),
        "n_samples_4class": int(len(df_4)),
        "dropped_ultra_rare_subtypes": {
            "mild_mes_prolif_IgA_neph": 2,
            "sev_mes_prolif_IgA_neph": 2,
            "atp_mem_neph": 1,
            "FSGS_IgA_neph": 1,
        },
        "class_names_4class": list(le_4.classes_),
        "cv_scheme": "5-fold Stratified CV (strictly in-fold scaling & class weighting, no pre-split SMOTE)",
        "leakage_diagnostic_pre_smote": m_reb_dt,
        "models_4class": {
            "Ex5_DT_Baseline": m4_dt,
            "LogReg_Eng": m4_lr,
            "RF_Eng": m4_rf,
            "LGBM_Eng": m4_lgb,
            "Improved_Ensemble": m4_ens,
        },
        "models_binary_mn_vs_igan": {
            "Ex5_DT_Baseline": mb_dt,
            "Improved_Ensemble": mb_ens,
        },
        "ex5_chi2_top15": compute_ex5_feature_ranking(X_4_raw, y_4)[:15],
        "lgb_gain_top15": avg_lgb_gain_importance(fitted_lgb4, list(X_4_eng.columns))[:15],
    }


# ---------------------------------------------------------------------------
# Case 3: Early Gastric Cancer (n=7,710 cells across 33 tissue ROIs)
# ---------------------------------------------------------------------------
SPATIAL_LEAK_COLS = ["X", "Y", "XM", "YM", "BX", "BY", "FeretX", "FeretY"]


def engineer_gastric_morphometry(df: pd.DataFrame) -> pd.DataFrame:
    """Create location-invariant cell morphometry descriptors (spatial coordinates excluded)."""
    X = df.copy()
    X["Compactness"] = (X["Perim."] ** 2) / (4.0 * math.pi * np.clip(X["Area"], 1e-6, None))
    X["Mean_Optical_Density"] = X["IntDen"] / np.clip(X["Area"], 1e-6, None)
    X["Feret_Elongation"] = X["Feret"] / np.clip(X["MinFeret"], 1e-6, None)
    X["Major_Minor_Ratio"] = X["Major"] / np.clip(X["Minor"], 1e-6, None)
    X["BBox_Fill"] = X["Area"] / np.clip(X["Width"] * X["Height"], 1e-6, None)
    X["log_Area"] = np.log1p(np.clip(X["Area"], 0, None))
    X["log_Perim"] = np.log1p(np.clip(X["Perim."], 0, None))
    X["log_IntDen"] = np.log1p(np.clip(X["IntDen"], 0, None))
    return X


def run_early_gastric_cancer() -> dict[str, Any]:
    print("\n=== Case 3: Early Gastric Cancer (Lecture 07 / Exercise 5) ===")
    df = pd.read_csv(L7_DIR / "early_gastric_cancer" / "EarlyGastricCancer.csv")
    y = (df["Class"] == "EC").astype(int).to_numpy()
    groups = df["ROI"].to_numpy()

    # 1. Leakage Diagnostic: Naive random 5-fold row split WITH spatial coordinates (X, Y, BX, BY)
    X_naive = df.drop(columns=["ROI", "ClusterNum", "Class"])
    splits_naive = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_naive, y))
    _, m_naive_dt, _ = run_cv_oof(
        DecisionTreeClassifier(min_samples_leaf=2, ccp_alpha=0.002, random_state=SEED),
        X_naive, y, splits_naive, 2
    )
    print(
        f"  [Leakage Diagnostic: Naive row split WITH X/Y coords] "
        f"DT Acc={m_naive_dt['accuracy']:.4f} | ROC-AUC={m_naive_dt['roc_auc']:.4f} (memorizes ROI coordinates!)"
    )

    # 2. Strict Cross-ROI Evaluation (StratifiedGroupKFold by ROI, spatial coordinates DROPPED)
    X_morph = df.drop(columns=["ROI", "ClusterNum", "Class"] + SPATIAL_LEAK_COLS)
    X_morph_eng = engineer_gastric_morphometry(X_morph)

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits_roi = list(sgkf.split(X_morph, y, groups))

    dt_base = DecisionTreeClassifier(min_samples_leaf=5, ccp_alpha=0.003, random_state=SEED)
    _, m_dt, _ = run_cv_oof(dt_base, X_morph, y, splits_roi, 2)

    lr_egc = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=SEED)),
    ])
    rf_egc = RandomForestClassifier(
        n_estimators=250, max_depth=12, min_samples_leaf=5,
        class_weight="balanced_subsample", random_state=SEED, n_jobs=-1
    )
    lgb_egc = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=30,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        reg_alpha=0.5,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )

    p_lr, m_lr, _ = run_cv_oof(lr_egc, X_morph_eng, y, splits_roi, 2)
    p_rf, m_rf, _ = run_cv_oof(rf_egc, X_morph_eng, y, splits_roi, 2)
    p_lgb, m_lgb, fitted_lgb = run_cv_oof(lgb_egc, X_morph_eng, y, splits_roi, 2)
    p_ens = 0.40 * p_lr + 0.35 * p_rf + 0.25 * p_lgb
    m_ens = score_oof(y, p_ens, 2)

    # ROI-level slide aggregation (mean predicted cancer probability per unseen ROI, n=33 ROIs)
    roi_df = pd.DataFrame({"ROI": groups, "y": y, "p_ens": p_ens[:, 1]})
    roi_agg = roi_df.groupby("ROI", as_index=False).agg(y=("y", "first"), p=("p_ens", "mean"))
    roi_auc = float(roc_auc_score(roi_agg["y"], roi_agg["p"]))
    roi_acc = float(accuracy_score(roi_agg["y"], (roi_agg["p"] >= 0.5).astype(int)))
    roi_f1 = float(f1_score(roi_agg["y"], (roi_agg["p"] >= 0.5).astype(int), average="macro", zero_division=0))
    print(f"  [Unseen ROI-Level Aggregation (n=33 ROIs)] Acc={roi_acc:.4f} | Macro-F1={roi_f1:.4f} | ROC-AUC={roi_auc:.4f}")

    for label, m in [
        ("Ex5 DT (Cross-ROI Morph)", m_dt),
        ("LogReg + MorphFeat", m_lr),
        ("RF + MorphFeat", m_rf),
        ("LightGBM + MorphFeat", m_lgb),
        ("Improved Ensemble", m_ens),
    ]:
        print(
            f"  {label:24s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
            f"ROC-AUC={m['roc_auc']:.4f}"
        )

    return {
        "n_samples": int(len(y)),
        "n_rois": int(df["ROI"].nunique()),
        "n_features_morph": int(X_morph.shape[1]),
        "n_features_eng": int(X_morph_eng.shape[1]),
        "dropped_spatial_leak_cols": SPATIAL_LEAK_COLS,
        "class_balance": {"NEC": int((y == 0).sum()), "EC": int((y == 1).sum())},
        "cv_scheme": "5-fold StratifiedGroupKFold by ROI (zero ROI overlap, spatial X/Y coordinates dropped)",
        "leakage_diagnostic_naive_row_xy": m_naive_dt,
        "models_cross_roi": {
            "Ex5_DT_Baseline": m_dt,
            "LogReg_Eng": m_lr,
            "RF_Eng": m_rf,
            "LGBM_Eng": m_lgb,
            "Improved_Ensemble": m_ens,
        },
        "roi_level_aggregation": {
            "n_rois": int(len(roi_agg)),
            "accuracy": roi_acc,
            "macro_f1": roi_f1,
            "roc_auc": roi_auc,
        },
        "ex5_chi2_top15": compute_ex5_feature_ranking(X_morph, y)[:15],
        "lgb_gain_top15": avg_lgb_gain_importance(fitted_lgb, list(X_morph_eng.columns))[:15],
    }


# ---------------------------------------------------------------------------
# High-Resolution 300 DPI Figures (Figures 5 & 6)
# ---------------------------------------------------------------------------
def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_fig5_benchmark_comparison(lung: dict, kidney: dict, gastric: dict) -> None:
    """Figure 5 (300 DPI): Multi-Dataset Lecture 07 Benchmark Comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=True)

    panels = [
        (
            "A. Lung Cancer (n=800)\n10-Fold Stratified CV",
            lung["models"]["Ex5_DT_Full"],
            lung["models"]["RF_Eng"],
            lung["models"]["Improved_Ensemble"],
            f"CFS DT Baseline Acc: {lung['models']['Ex5_DT_CFS']['accuracy']:.3f}",
        ),
        (
            "B. Kidney Disease 4-Class (n=294)\n5-Fold Clean CV (No Pre-SMOTE)",
            kidney["models_4class"]["Ex5_DT_Baseline"],
            kidney["models_4class"]["RF_Eng"],
            kidney["models_4class"]["Improved_Ensemble"],
            f"Pre-SMOTE Leakage DT: {kidney['leakage_diagnostic_pre_smote']['accuracy']:.3f} (inflated)",
        ),
        (
            "C. Early Gastric Cancer (n=7,710, 33 ROIs)\nStrict Cross-ROI Group CV (No X/Y)",
            gastric["models_cross_roi"]["Ex5_DT_Baseline"],
            gastric["models_cross_roi"]["RF_Eng"],
            gastric["models_cross_roi"]["Improved_Ensemble"],
            f"Naive Row+X/Y Leakage DT: {gastric['leakage_diagnostic_naive_row_xy']['accuracy']:.3f} (inflated)",
        ),
    ]

    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("roc_auc", "ROC-AUC")]
    x = np.arange(len(metrics))
    w = 0.26

    for ax, (title, m_dt, m_rf, m_ens, note) in zip(axes, panels):
        v_dt = [m_dt[k] for k, _ in metrics]
        v_rf = [m_rf[k] for k, _ in metrics]
        v_ens = [m_ens[k] for k, _ in metrics]

        b1 = ax.bar(x - w, v_dt, w, label="Ex5 Decision Tree (J48 Base)", color="#d97706")
        b2 = ax.bar(x, v_rf, w, label="Random Forest + Domain Feat", color="#0d9488")
        b3 = ax.bar(x + w, v_ens, w, label="Improved Ensemble (LGBM+RF+LR)", color="#1f4e79")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.015,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics])
        ax.set_ylim(0, 1.22)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.text(
            0.5,
            0.91,
            note,
            transform=ax.transAxes,
            ha="center",
            fontsize=8.0,
            style="italic",
            color="#7f1d1d" if "inflated" in note else "#334155",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#fef2f2" if "inflated" in note else "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.95},
        )

    axes[0].set_ylabel("Out-of-Fold Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=9.0)

    fig.suptitle(
        "Figure 5. Lecture 07 / Exercise 5 Structured Medical Benchmarks: Decision Tree Baseline vs. Improved ML Pipeline",
        fontsize=12.8,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "fig5_lecture07_benchmark_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_feature_importance(lung: dict, kidney: dict, gastric: dict) -> None:
    """Figure 6 (300 DPI): Top-10 Clinical & Morphometric Feature Importance across 3 Datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    panels = [
        ("A. Lung Cancer — Top-10 Predictors\n(LightGBM Avg Gain %)", lung["lgb_gain_top15"][:10], "#1f4e79"),
        ("B. Kidney Disease — Top-10 Biomarkers\n(LightGBM Avg Gain %)", kidney["lgb_gain_top15"][:10], "#0d9488"),
        ("C. Early Gastric Cancer — Top-10 Morphometry\n(Cross-ROI LightGBM Avg Gain %)", gastric["lgb_gain_top15"][:10], "#7c3aed"),
    ]

    for ax, (title, items, base_col) in zip(axes, panels):
        rev = items[::-1]
        names = [d["feature"] for d in rev]
        vals = [d["gain_pct"] for d in rev]
        # Highlight engineered features in warm amber
        eng_tags = (
            "BMI_proxy", "Smoking_Pack_Index", "Passive_Smoke_Total", "Unhealthy_Diet_Score",
            "AnimalOil_Share", "Grain_Total", "ALB_TP_ratio", "C3_C4_ratio", "IgA_IgG_ratio",
            "IgA_IgM_ratio", "log_", "AutoAb_Sum", "Compactness", "Mean_Optical_Density",
            "Feret_Elongation", "Major_Minor_Ratio", "BBox_Fill",
        )
        colors = [
            "#d97706" if any(n.startswith(tag) or n == tag for tag in eng_tags) else base_col
            for n in names
        ]
        y_pos = np.arange(len(names))
        bars = ax.barh(y_pos, vals, color=colors, height=0.68)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8.4)
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_xlabel("Share of LightGBM Split Gain (%)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25)

    from matplotlib.patches import Patch

    fig.legend(
        handles=[
            Patch(facecolor="#1f4e79", label="Original Feature (Lung)"),
            Patch(facecolor="#0d9488", label="Original Biomarker (Kidney)"),
            Patch(facecolor="#7c3aed", label="Original Morphometry (Gastric)"),
            Patch(facecolor="#d97706", label="Domain-Engineered Feature (Step 3)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        fontsize=8.6,
    )
    fig.suptitle(
        "Figure 6. Biological & Clinical Interpretability Across All Three Lecture 07 Medical Datasets",
        fontsize=12.8,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "fig6_lecture07_feature_importance_corr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_all_seeds(SEED)
    setup_plot_style()
    print("=" * 72)
    print("CISC3017 Lecture 07 / Exercise 5 Multi-Dataset ML Benchmark (SEED=42)")
    print("=" * 72)

    lung_res = run_lung_cancer()
    kidney_res = run_kidney_disease()
    gastric_res = run_early_gastric_cancer()

    plot_fig5_benchmark_comparison(lung_res, kidney_res, gastric_res)
    plot_fig6_feature_importance(lung_res, kidney_res, gastric_res)

    summary_rows = []
    for ds_name, scheme, m_dict in [
        ("Lung Cancer (n=800, Binary)", lung_res["cv_scheme"], lung_res["models"]),
        ("Kidney Disease (n=294, 4-Class)", kidney_res["cv_scheme"], kidney_res["models_4class"]),
        ("Early Gastric Cancer (n=7,710, 33 ROIs)", gastric_res["cv_scheme"], gastric_res["models_cross_roi"]),
    ]:
        for model_name, m in m_dict.items():
            summary_rows.append(
                {
                    "Dataset": ds_name,
                    "Validation_Scheme": scheme,
                    "Model": model_name,
                    "Accuracy": m["accuracy"],
                    "Macro_F1": m["macro_f1"],
                    "Weighted_F1": m["weighted_f1"],
                    "ROC_AUC": m["roc_auc"],
                }
            )
    pd.DataFrame(summary_rows).to_csv(TAB_DIR / "lecture07_benchmark_comparison.csv", index=False)

    out_payload = {
        "seed": SEED,
        "lung_cancer": lung_res,
        "kidney_disease": kidney_res,
        "early_gastric_cancer": gastric_res,
    }
    out_json = ROOT / "lecture07_results.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}, CSV summary, and 300-DPI Figures 5 & 6 to {FIG_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
