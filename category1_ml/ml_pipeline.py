"""CISC3017 Category 1: Machine Learning Project Pipeline.

Three progressive stages on curated human TCR-epitope records (VDJdb format):
  - Step 1: Baseline Reproduction on inclass_dataset.xlsx
            (data cleaning, sequence & categorical encoding, stratified 70/15/15 split,
             Logistic Regression & Random Forest baselines, multi-metric evaluation).
  - Step 2: Cross-dataset Transfer on deduplicated unseen out-of-class dataset.xlsx
            (strict zero-overlap deduplication against inclass_dataset, unseen label mapping,
             frozen Step 1 encoders/scalers, distribution shift & generalization drop analysis).
  - Step 3: Method Improvement + Fair Validation
            (bioinformatics CDR3 physicochemical & structural core descriptors, V/J gene family
             & pairing features, multi-scale 2-4mer TF-IDF, class-imbalance-aware LightGBM +
             regularized linear/neural models with validation-only tuning, ablation study, and
             fair comparison on identical unseen out-of-class and strict novel-CDR3 test sets).

Run from the repository root:
    python category1_ml/ml_pipeline.py
"""

from __future__ import annotations

import json
import math
import os
import random
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

# Fixed global random seed BEFORE importing ML libraries for full reproducibility.
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def set_all_seeds(seed: int = SEED) -> None:
    """Fix all random seeds for reproducible splits, models, and subsampling."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


set_all_seeds(SEED)

# ---------------------------------------------------------------------------
# Paths and Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "data"
IN_PATH = DATA_DIR / "inclass_dataset.xlsx"
OUT_PATH = DATA_DIR / "out-of-class dataset.xlsx"

FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
FIG_DIR.mkdir(exist_ok=True)
TAB_DIR.mkdir(exist_ok=True)

VALID_AA = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA_SET = set(VALID_AA)
TOP_K_SPECIES = 5  # Top 5 species in in-class + "Other" (6 classes total)

# Standard bioinformatics amino acid physicochemical scales
# Kyte-Doolittle hydropathy index
KD_HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
# Average residue molecular weight (Da, minus water)
AA_MW = {
    "A": 71.08, "C": 103.14, "D": 115.09, "E": 129.12, "F": 147.18,
    "G": 57.05, "H": 137.14, "I": 113.16, "K": 128.17, "L": 113.16,
    "M": 131.20, "N": 114.10, "P": 97.12, "Q": 128.13, "R": 156.19,
    "S": 87.08, "T": 101.11, "V": 99.13, "W": 186.21, "Y": 163.18,
}
# Approximate side-chain net charge at physiological pH 7.4
AA_CHARGE = {
    "K": 1.0, "R": 1.0, "H": 0.1,
    "D": -1.0, "E": -1.0,
}
AROMATIC_SET = set("FWY")
ALIPHATIC_SET = set("AVIL")
POLAR_SET = set("STNQYC")
BASIC_SET = set("KRH")
ACIDIC_SET = set("DE")
TURN_SET = set("PG")


# ---------------------------------------------------------------------------
# Data Loading, Cleaning, and Anti-Leakage Deduplication
# ---------------------------------------------------------------------------
def build_record_key(df: pd.DataFrame) -> pd.Series:
    """Create a NaN-safe composite key across TCR, epitope, and MHC columns."""
    key_cols = ["Gene", "CDR3", "V", "J", "Epitope", "MHC A"]
    parts = [df[c].fillna("MISSING").astype(str).str.strip() for c in key_cols]
    return (
        parts[0] + "|" + parts[1] + "|" + parts[2] + "|"
        + parts[3] + "|" + parts[4] + "|" + parts[5]
    )


def load_and_clean_excel(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load VDJdb-style workbook, standardize fields, and filter valid CDR3 sequences."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_excel(path, sheet_name="Sheet1")
    n_raw = len(df)
    missing_cols = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}

    # Clean CDR3 sequence
    df["CDR3"] = df["CDR3"].fillna("").astype(str).str.strip().str.upper()

    # Clean categorical columns without introducing NaN propagation
    cat_cols = [
        "Gene", "V", "J", "Species", "MHC A", "MHC B",
        "MHC class", "Epitope", "Epitope gene", "Epitope species",
    ]
    for col in cat_cols:
        if col in df.columns:
            cleaned = df[col].fillna("MISSING").astype(str).str.strip()
            df[col] = cleaned.replace("", "MISSING")

    # Validate CDR3: non-empty, length >= 5, only 20 canonical amino acids
    valid_mask = df["CDR3"].map(
        lambda s: len(s) >= 5 and all(ch in VALID_AA_SET for ch in s)
    )
    n_invalid_cdr3 = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    df["cdr3_len"] = df["CDR3"].str.len()
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce").fillna(0).astype(int)
    df["record_key"] = build_record_key(df)

    stats_dict = {
        "raw_rows": int(n_raw),
        "invalid_cdr3_dropped": n_invalid_cdr3,
        "valid_rows": int(len(df)),
        "missing_cols": missing_cols,
    }
    return df, stats_dict


def collapse_by_record_key(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one unique TCR-epitope-MHC record per key (highest Score retained)."""
    return (
        df.sort_values("Score", ascending=False, kind="mergesort")
        .drop_duplicates("record_key", keep="first")
        .reset_index(drop=True)
    )


def prepare_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    """Load, clean, deduplicate, and map labels strictly without cross-dataset leakage."""
    raw_in, in_clean_stats = load_and_clean_excel(IN_PATH)
    raw_out, out_clean_stats = load_and_clean_excel(OUT_PATH)

    # Collapse duplicates inside in-class BEFORE splitting
    in_df = collapse_by_record_key(raw_in)
    in_keys = set(in_df["record_key"])

    # ANTI-LEAKAGE: remove every out-of-class row whose record_key appears in in-class
    overlap_mask = raw_out["record_key"].isin(in_keys)
    n_out_overlap_rows = int(overlap_mask.sum())
    raw_out_unseen = raw_out.loc[~overlap_mask].copy()
    out_unseen_df = collapse_by_record_key(raw_out_unseen)

    # Full deduplicated out-of-class kept ONLY for leakage demonstration diagnostic
    full_out_dedup = collapse_by_record_key(raw_out)

    # Verify zero key overlap
    assert len(set(in_df["record_key"]) & set(out_unseen_df["record_key"])) == 0, (
        "Data leakage detected between in-class and unseen out-of-class!"
    )

    # Identify strict novel-CDR3 subset (sequences never seen in in-class)
    in_cdr3_set = set(in_df["CDR3"])
    out_unseen_df["is_novel_cdr3"] = ~out_unseen_df["CDR3"].isin(in_cdr3_set)

    # Determine Top-K Epitope species strictly from in-class dataset
    in_species_counts = in_df["Epitope species"].value_counts()
    top_species = list(in_species_counts.head(TOP_K_SPECIES).index)
    class_names = top_species + ["Other"]

    # Detect unseen species appearing in out-of-class
    in_all_species = set(in_df["Epitope species"].unique())
    out_all_species = set(out_unseen_df["Epitope species"].unique())
    unseen_species = sorted(out_all_species - in_all_species)
    unseen_species_counts = {
        sp: int((out_unseen_df["Epitope species"] == sp).sum())
        for sp in unseen_species
    }

    def map_species(series: pd.Series) -> pd.Series:
        return series.where(series.isin(top_species), "Other")

    in_df["target"] = map_species(in_df["Epitope species"])
    out_unseen_df["target"] = map_species(out_unseen_df["Epitope species"])
    full_out_dedup["target"] = map_species(full_out_dedup["Epitope species"])

    missing_summary = {
        "inclass_missing_cols": in_clean_stats["missing_cols"],
        "outofclass_missing_cols": out_clean_stats["missing_cols"],
    }

    audit = {
        "inclass_raw_rows": in_clean_stats["raw_rows"],
        "inclass_invalid_cdr3": in_clean_stats["invalid_cdr3_dropped"],
        "inclass_unique_records": int(len(in_df)),
        "inclass_internal_duplicates_removed": int(in_clean_stats["valid_rows"] - len(in_df)),
        "outofclass_raw_rows": out_clean_stats["raw_rows"],
        "outofclass_invalid_cdr3": out_clean_stats["invalid_cdr3_dropped"],
        "outofclass_overlap_rows_removed": n_out_overlap_rows,
        "outofclass_unseen_raw_rows": int(len(raw_out_unseen)),
        "outofclass_unseen_unique_records": int(len(out_unseen_df)),
        "outofclass_full_unique_records": int(len(full_out_dedup)),
        "inclass_keys_present_in_outofclass": int(len(in_keys & set(full_out_dedup["record_key"]))),
        "overlap_pct_of_inclass": float(len(in_keys & set(full_out_dedup["record_key"])) / len(in_keys) * 100.0),
        "outofclass_novel_cdr3_records": int(out_unseen_df["is_novel_cdr3"].sum()),
        "outofclass_shared_cdr3_records": int((~out_unseen_df["is_novel_cdr3"]).sum()),
        "top_species": top_species,
        "class_names": class_names,
        "unseen_species_mapped_to_other": unseen_species_counts,
        "missing_values": missing_summary,
    }
    return in_df, out_unseen_df, full_out_dedup, class_names, audit


# ---------------------------------------------------------------------------
# Feature Engineering Utilities
# ---------------------------------------------------------------------------
def compute_aac_and_len(seqs: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Baseline numeric features: CDR3 length + 20 standard amino acid frequencies."""
    n = len(seqs)
    mat = np.zeros((n, 21), dtype=np.float32)
    aa_idx = {aa: i + 1 for i, aa in enumerate(VALID_AA)}
    for row_i, seq in enumerate(seqs):
        length = len(seq)
        mat[row_i, 0] = length
        inv_len = 1.0 / length
        for ch in seq:
            idx = aa_idx.get(ch)
            if idx is not None:
                mat[row_i, idx] += inv_len
    names = ["cdr3_len"] + [f"aac_{aa}" for aa in VALID_AA]
    return mat, names


def compute_bio_physicochemical(seqs: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Rich bioinformatics CDR3 physicochemical, structural-core, and regional features."""
    n = len(seqs)
    feat_names = (
        ["cdr3_len", "core_len"]
        + [f"aac_{aa}" for aa in VALID_AA]
        + [
            "hydro_mean", "hydro_std", "hydro_max", "hydro_min",
            "charge_total", "charge_mean",
            "mw_total", "mw_mean",
            "frac_aromatic", "frac_aliphatic", "frac_polar",
            "frac_basic", "frac_acidic", "frac_turn_pg",
            "shannon_entropy",
            # Structural antigen-contacting central loop CDR3[3:-3]
            "core_hydro_mean", "core_hydro_std", "core_charge_mean",
            "core_mw_mean", "core_frac_aromatic", "core_frac_polar",
            "core_frac_basic", "core_frac_acidic",
            # Regional polarity/hydrophobicity gradients (N-half minus C-half)
            "grad_hydro_n_minus_c", "grad_charge_n_minus_c",
        ]
    )
    mat = np.zeros((n, len(feat_names)), dtype=np.float32)
    aa_idx = {aa: i + 2 for i, aa in enumerate(VALID_AA)}
    base_offset = 22  # after cdr3_len, core_len, and 20 AAC

    for row_i, seq in enumerate(seqs):
        L = len(seq)
        inv_L = 1.0 / L
        core = seq[3:-3] if L > 6 else seq
        cL = len(core)
        inv_cL = 1.0 / cL

        mat[row_i, 0] = L
        mat[row_i, 1] = cL

        counts = Counter(seq)
        hydros = []
        charge_sum = 0.0
        mw_sum = 0.0
        n_arom = n_aliph = n_polar = n_basic = n_acid = n_turn = 0

        for ch in seq:
            idx = aa_idx.get(ch)
            if idx is not None:
                mat[row_i, idx] += inv_L
            h = KD_HYDRO[ch]
            hydros.append(h)
            charge_sum += AA_CHARGE.get(ch, 0.0)
            mw_sum += AA_MW[ch]
            if ch in AROMATIC_SET:
                n_arom += 1
            if ch in ALIPHATIC_SET:
                n_aliph += 1
            if ch in POLAR_SET:
                n_polar += 1
            if ch in BASIC_SET:
                n_basic += 1
            if ch in ACIDIC_SET:
                n_acid += 1
            if ch in TURN_SET:
                n_turn += 1

        h_arr = np.asarray(hydros, dtype=np.float32)
        entropy = -sum((cnt * inv_L) * math.log2(cnt * inv_L) for cnt in counts.values())

        # Core loop properties
        c_hydros = np.asarray([KD_HYDRO[ch] for ch in core], dtype=np.float32)
        c_charge = sum(AA_CHARGE.get(ch, 0.0) for ch in core) * inv_cL
        c_mw = sum(AA_MW[ch] for ch in core) * inv_cL
        c_arom = sum(1 for ch in core if ch in AROMATIC_SET) * inv_cL
        c_polar = sum(1 for ch in core if ch in POLAR_SET) * inv_cL
        c_basic = sum(1 for ch in core if ch in BASIC_SET) * inv_cL
        c_acid = sum(1 for ch in core if ch in ACIDIC_SET) * inv_cL

        # N-half vs C-half gradients
        mid = L // 2
        n_half = seq[:mid]
        c_half = seq[mid:]
        grad_h = float(np.mean([KD_HYDRO[ch] for ch in n_half]) - np.mean([KD_HYDRO[ch] for ch in c_half]))
        grad_q = float(
            np.mean([AA_CHARGE.get(ch, 0.0) for ch in n_half])
            - np.mean([AA_CHARGE.get(ch, 0.0) for ch in c_half])
        )

        mat[row_i, base_offset:] = [
            float(h_arr.mean()), float(h_arr.std()), float(h_arr.max()), float(h_arr.min()),
            charge_sum, charge_sum * inv_L,
            mw_sum + 18.015, mw_sum * inv_L,
            n_arom * inv_L, n_aliph * inv_L, n_polar * inv_L,
            n_basic * inv_L, n_acid * inv_L, n_turn * inv_L,
            entropy,
            float(c_hydros.mean()), float(c_hydros.std()), c_charge,
            c_mw, c_arom, c_polar, c_basic, c_acid,
            grad_h, grad_q,
        ]
    return mat, feat_names


def extract_gene_hierarchy(df: pd.DataFrame) -> pd.DataFrame:
    """Derive V/J gene family, MHC allele group, terminal motifs, and interaction columns."""
    out = pd.DataFrame(index=df.index)
    v_str = df["V"].astype(str)
    j_str = df["J"].astype(str)
    mhc_str = df["MHC A"].astype(str)
    gene_str = df["Gene"].astype(str)
    cdr3 = df["CDR3"].astype(str)

    # Strip allele suffix (*01) -> gene family; strip subgene (-1) -> superfamily
    out["V_family"] = v_str.str.split("*").str[0]
    out["V_superfamily"] = out["V_family"].str.split("-").str[0]
    out["J_family"] = j_str.str.split("*").str[0]
    # 2-digit HLA allele group (e.g., HLA-A*02:01 -> HLA-A*02)
    out["MHC_group"] = mhc_str.str.split(":").str[0]
    # Domain-informed interaction pairs
    out["VJ_pair"] = out["V_family"] + "|" + out["J_family"]
    out["V_MHC_pair"] = out["V_family"] + "|" + out["MHC_group"]
    out["J_MHC_pair"] = out["J_family"] + "|" + out["MHC_group"]
    out["Gene_MHC_pair"] = gene_str + "|" + out["MHC_group"]
    # Anchor/flanking sequence motifs
    out["N_motif2"] = cdr3.str[:2]
    out["C_motif2"] = cdr3.str[-2:]
    out["N_motif3"] = cdr3.str[:3]
    out["C_motif3"] = cdr3.str[-3:]
    out["CDR3_core"] = cdr3.map(lambda s: s[3:-3] if len(s) > 6 else s)
    return out


class BaselineFeatureExtractor:
    """Step 1 & 2 Baseline Encoder: fit ONLY on Step 1 training split."""

    def __init__(self) -> None:
        self.cat_cols = ["Gene", "V", "J", "MHC A", "MHC class"]
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.kmer_vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 2),
            min_df=5,
            max_features=300,
            lowercase=False,
        )
        self.feature_names_: list[str] = []

    def fit_transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        num_raw, num_names = compute_aac_and_len(df["CDR3"])
        num_scaled = self.scaler.fit_transform(num_raw)
        cat_mat = self.ohe.fit_transform(df[self.cat_cols])
        kmer_mat = self.kmer_vec.fit_transform(df["CDR3"])

        self.feature_names_ = (
            num_names
            + list(self.ohe.get_feature_names_out(self.cat_cols))
            + [f"kmer2_{k}" for k in self.kmer_vec.get_feature_names_out()]
        )
        return sparse.hstack(
            [sparse.csr_matrix(num_scaled), cat_mat, kmer_mat], format="csr", dtype=np.float32
        )

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        num_raw, _ = compute_aac_and_len(df["CDR3"])
        num_scaled = self.scaler.transform(num_raw)
        cat_mat = self.ohe.transform(df[self.cat_cols])
        kmer_mat = self.kmer_vec.transform(df["CDR3"])
        return sparse.hstack(
            [sparse.csr_matrix(num_scaled), cat_mat, kmer_mat], format="csr", dtype=np.float32
        )


class EnhancedBioFeatureExtractor:
    """Step 3 Bioinformatics Feature Encoder: fit ONLY on Step 1 training split."""

    def __init__(self) -> None:
        self.base_cat_cols = ["Gene", "V", "J", "MHC A", "MHC class"]
        self.eng_cat_cols = [
            "V_family", "V_superfamily", "J_family", "MHC_group",
            "VJ_pair", "V_MHC_pair", "J_MHC_pair", "Gene_MHC_pair",
            "N_motif2", "C_motif2", "N_motif3", "C_motif3",
        ]
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(
            handle_unknown="ignore", min_frequency=3, sparse_output=True
        )
        self.kmer_full = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            sublinear_tf=True,
            min_df=4,
            max_features=1200,
            lowercase=False,
        )
        self.kmer_core = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 3),
            sublinear_tf=True,
            min_df=4,
            max_features=400,
            lowercase=False,
        )
        self.feature_names_: list[str] = []
        self.num_feature_count_: int = 0

    def _concat_cats(self, df: pd.DataFrame, hier: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([df[self.base_cat_cols], hier[self.eng_cat_cols]], axis=1)

    def fit_transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        hier = extract_gene_hierarchy(df)
        num_raw, num_names = compute_bio_physicochemical(df["CDR3"])
        self.num_feature_count_ = len(num_names)
        num_scaled = self.scaler.fit_transform(num_raw)

        cat_df = self._concat_cats(df, hier)
        cat_mat = self.ohe.fit_transform(cat_df)
        k_full = self.kmer_full.fit_transform(df["CDR3"])
        k_core = self.kmer_core.fit_transform(hier["CDR3_core"])

        self.feature_names_ = (
            num_names
            + list(self.ohe.get_feature_names_out(self.base_cat_cols + self.eng_cat_cols))
            + [f"kmer_{k}" for k in self.kmer_full.get_feature_names_out()]
            + [f"core_kmer_{k}" for k in self.kmer_core.get_feature_names_out()]
        )
        return sparse.hstack(
            [sparse.csr_matrix(num_scaled), cat_mat, k_full, k_core],
            format="csr",
            dtype=np.float32,
        )

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        hier = extract_gene_hierarchy(df)
        num_raw, _ = compute_bio_physicochemical(df["CDR3"])
        num_scaled = self.scaler.transform(num_raw)
        cat_df = self._concat_cats(df, hier)
        cat_mat = self.ohe.transform(cat_df)
        k_full = self.kmer_full.transform(df["CDR3"])
        k_core = self.kmer_core.transform(hier["CDR3_core"])
        return sparse.hstack(
            [sparse.csr_matrix(num_scaled), cat_mat, k_full, k_core],
            format="csr",
            dtype=np.float32,
        )


# ---------------------------------------------------------------------------
# Evaluation & Distribution Shift Analysis
# ---------------------------------------------------------------------------
def evaluate_predictions(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute comprehensive multi-class classification metrics."""
    y_pred = np.argmax(y_proba, axis=1)
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    macro_auc = float(roc_auc_score(y_bin, y_proba, average="macro", multi_class="ovr"))
    weighted_auc = float(roc_auc_score(y_bin, y_proba, average="weighted", multi_class="ovr"))
    macro_pr_auc = float(average_precision_score(y_bin, y_proba, average="macro"))

    per_class = {}
    for i, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": float(report[cname]["precision"]),
            "recall": float(report[cname]["recall"]),
            "f1": float(report[cname]["f1-score"]),
            "support": int(report[cname]["support"]),
            "roc_auc": float(roc_auc_score(y_bin[:, i], y_proba[:, i])),
            "pr_auc": float(average_precision_score(y_bin[:, i], y_proba[:, i])),
        }

    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_roc_auc": macro_auc,
        "weighted_roc_auc": weighted_auc,
        "macro_pr_auc": macro_pr_auc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_top5_subset(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Evaluate strictly on the 5 known viral species (excluding 'Other')."""
    other_idx = class_names.index("Other")
    mask = y_true != other_idx
    y_sub = y_true[mask]
    p_sub = y_proba[mask][:, :other_idx]
    p_sub = p_sub / np.clip(p_sub.sum(axis=1, keepdims=True), 1e-12, None)
    y_pred = np.argmax(p_sub, axis=1)
    y_bin = label_binarize(y_sub, classes=list(range(other_idx)))
    return {
        "n_samples": int(mask.sum()),
        "accuracy": float(accuracy_score(y_sub, y_pred)),
        "macro_f1": float(f1_score(y_sub, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_sub, y_pred, average="weighted", zero_division=0)),
        "macro_roc_auc": float(roc_auc_score(y_bin, p_sub, average="macro", multi_class="ovr")),
    }


def compute_distribution_shift(
    in_df: pd.DataFrame,
    out_df: pd.DataFrame,
    class_names: list[str],
) -> dict[str, Any]:
    """Quantify covariate and label distribution shift between in-class and unseen out-of-class."""
    in_p = np.array([(in_df["target"] == c).mean() for c in class_names], dtype=float)
    out_p = np.array([(out_df["target"] == c).mean() for c in class_names], dtype=float)
    js_label = float(jensenshannon(in_p, out_p))

    # CDR3 length distribution shift
    bins = np.arange(5, 32)
    in_h, _ = np.histogram(in_df["cdr3_len"], bins=bins, density=True)
    out_h, _ = np.histogram(out_df["cdr3_len"], bins=bins, density=True)
    js_len = float(jensenshannon(in_h + 1e-12, out_h + 1e-12))

    # Unseen category coverage rates in out-of-class vs in-class
    in_hier = extract_gene_hierarchy(in_df)
    out_hier = extract_gene_hierarchy(out_df)

    unseen_rates = {}
    for col in ["Gene", "V", "J", "MHC A", "MHC class"]:
        known = set(in_df[col].unique())
        unseen_rates[col] = float((~out_df[col].isin(known)).mean())
    for col in ["V_family", "J_family", "MHC_group", "VJ_pair", "V_MHC_pair"]:
        known = set(in_hier[col].unique())
        unseen_rates[col] = float((~out_hier[col].isin(known)).mean())

    return {
        "label_proportions_inclass": {c: float(p) for c, p in zip(class_names, in_p)},
        "label_proportions_unseen_out": {c: float(p) for c, p in zip(class_names, out_p)},
        "label_shift_pp": {c: float((op - ip) * 100.0) for c, ip, op in zip(class_names, in_p, out_p)},
        "label_js_divergence": js_label,
        "cdr3_len_in_mean": float(in_df["cdr3_len"].mean()),
        "cdr3_len_in_std": float(in_df["cdr3_len"].std()),
        "cdr3_len_out_mean": float(out_df["cdr3_len"].mean()),
        "cdr3_len_out_std": float(out_df["cdr3_len"].std()),
        "cdr3_len_js_divergence": js_len,
        "unseen_category_row_rates": unseen_rates,
        "novel_cdr3_rate": float(out_df["is_novel_cdr3"].mean()),
    }


def make_power_sample_weights(y: np.ndarray, n_classes: int, alpha: float) -> np.ndarray:
    """Compute smooth inverse-frequency sample weights w_c = (N / (K * n_c))^alpha."""
    if alpha <= 0.0:
        return np.ones(len(y), dtype=np.float32)
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    total = float(len(y))
    class_w = (total / (n_classes * np.clip(counts, 1.0, None))) ** alpha
    w = class_w[y]
    w = w / w.mean()
    return w.astype(np.float32)


def categorize_feature_group(name: str) -> str:
    """Group engineered feature names into biological domains for interpretability plots."""
    if name.startswith(("MHC A_", "MHC class_", "MHC_group_", "Gene_MHC_pair_")):
        return "MHC Restriction"
    if name.startswith(("V_MHC_pair_", "J_MHC_pair_", "VJ_pair_", "V_", "J_", "Gene_")):
        return "V/J Gene & Pairing"
    if name.startswith(("kmer_", "core_kmer_", "N_motif", "C_motif")):
        return "CDR3 Sequence k-mer / Motif"
    return "CDR3 Physicochemical"


# ---------------------------------------------------------------------------
# High-Resolution 300 DPI Visualizations
# ---------------------------------------------------------------------------
def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_fig1_eda_distribution_shift(
    in_df: pd.DataFrame,
    out_df: pd.DataFrame,
    class_names: list[str],
    shift: dict[str, Any],
) -> None:
    """Figure 1 (300 DPI): EDA & Cross-Dataset Distribution Shift."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel A: Class distribution comparison
    ax = axes[0]
    x = np.arange(len(class_names))
    w = 0.37
    in_vals = [shift["label_proportions_inclass"][c] * 100 for c in class_names]
    out_vals = [shift["label_proportions_unseen_out"][c] * 100 for c in class_names]

    b1 = ax.bar(x - w / 2, in_vals, w, label=f"In-class (n={len(in_df):,})", color="#1f4e79")
    b2 = ax.bar(x + w / 2, out_vals, w, label=f"Unseen Out-of-class (n={len(out_df):,})", color="#d97706")
    for idx_b, bars in enumerate((b1, b2)):
        for bar in bars:
            h = bar.get_height()
            dx = -0.04 if idx_b == 0 else 0.04
            ax.text(
                bar.get_x() + bar.get_width() / 2 + dx,
                h + 0.9,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=22, ha="right")
    ax.set_ylabel("Class Proportion (%)")
    ax.set_ylim(0, max(max(in_vals), max(out_vals)) * 1.18)
    ax.set_title(f"A. Target Class Distribution\n(JS Div. = {shift['label_js_divergence']:.4f})")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: CDR3 length distribution by chain & dataset
    ax = axes[1]
    bins = np.arange(7, 25) - 0.5
    for gene, col_in, col_out in [
        ("TRA", "#1f4e79", "#60a5fa"),
        ("TRB", "#b45309", "#fbbf24"),
    ]:
        s_in = in_df.loc[in_df["Gene"] == gene, "cdr3_len"]
        s_out = out_df.loc[out_df["Gene"] == gene, "cdr3_len"]
        ax.hist(
            s_in, bins=bins, density=True, histtype="step", linewidth=2.0,
            color=col_in, label=f"{gene} In-class (μ={s_in.mean():.2f})"
        )
        ax.hist(
            s_out, bins=bins, density=True, histtype="step", linewidth=1.8, linestyle="--",
            color=col_out, label=f"{gene} Unseen Out (μ={s_out.mean():.2f})"
        )
    ax.set_xlabel("CDR3 Length (amino acids)")
    ax.set_ylabel("Density")
    ax.set_title("B. CDR3 Length Distribution by Chain\n(In-class vs. Unseen Out-of-class)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Covariate / Sequence Novelty & Shift Rates
    ax = axes[2]
    shift_items = [
        ("Novel CDR3\nSequences", shift["novel_cdr3_rate"] * 100, "#dc2626"),
        ("Unseen V-MHC\nPairs", shift["unseen_category_row_rates"]["V_MHC_pair"] * 100, "#ea580c"),
        ("Unseen V-J\nPairs", shift["unseen_category_row_rates"]["VJ_pair"] * 100, "#d97706"),
        ("Unseen MHC A\nAlleles", shift["unseen_category_row_rates"]["MHC A"] * 100, "#2563eb"),
        ("Unseen V\nAlleles", shift["unseen_category_row_rates"]["V"] * 100, "#0d9488"),
        ("Unseen MHC\nGroups (2-dig)", shift["unseen_category_row_rates"]["MHC_group"] * 100, "#16a34a"),
    ]
    labels_c = [it[0] for it in shift_items]
    vals_c = [it[1] for it in shift_items]
    cols_c = [it[2] for it in shift_items]
    y_pos = np.arange(len(labels_c))[::-1]
    bars = ax.barh(y_pos, vals_c, color=cols_c, height=0.6)
    for bar, v in zip(bars, vals_c):
        ax.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_c, fontsize=8.5)
    ax.set_xlabel("Unseen Out-of-class Record Rate (%)")
    ax.set_xlim(0, max(vals_c) * 1.18)
    ax.set_title("C. Novelty & Covariate Shift Audit\n(Unseen Out-of-class vs. In-class)")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Figure 1. Exploratory Data Analysis & Cross-Dataset Distribution Shift (Deduplicated Unique Records)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_eda_distribution_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_performance_and_roc(
    step1_metrics: dict[str, Any],
    step2_metrics: dict[str, Any],
    step3_metrics: dict[str, Any],
    y_out: np.ndarray,
    proba_step2: np.ndarray,
    proba_step3: np.ndarray,
    class_names: list[str],
    baseline_label: str,
    improved_label: str,
) -> None:
    """Figure 2 (300 DPI): Multi-Metric Stage Comparison & Multi-Class ROC Curves."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))

    # Panel A: Grouped Bar Chart across key metrics
    ax = axes[0]
    metric_keys = ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]
    metric_labels = ["Accuracy", "Macro-F1", "Weighted-F1", "Macro\nROC-AUC", "Macro\nPR-AUC"]
    x = np.arange(len(metric_keys))
    w = 0.25

    v1 = [step1_metrics[k] for k in metric_keys]
    v2 = [step2_metrics[k] for k in metric_keys]
    v3 = [step3_metrics[k] for k in metric_keys]

    b1 = ax.bar(x - w, v1, w, label=f"Step 1: {baseline_label} (In-class Test)", color="#64748b")
    b2 = ax.bar(x, v2, w, label=f"Step 2: {baseline_label} (Unseen Out)", color="#d97706")
    b3 = ax.bar(x + w, v3, w, label=f"Step 3: {improved_label} (Unseen Out)", color="#1f4e79")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Score")
    ax.set_title("A. Progressive Stage Performance Comparison")
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        fontsize=8.3,
        loc="upper center",
        ncol=1,
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Multi-class ROC Curves on Unseen Out-of-class
    ax = axes[1]
    n_classes = len(class_names)
    y_bin = label_binarize(y_out, classes=list(range(n_classes)))

    # Compute macro-average ROC for Step 2 and Step 3
    all_fpr = np.linspace(0, 1, 300)
    for proba, name, color, ls, lw in [
        (proba_step2, f"Step 2 Transfer Baseline (Macro AUC={step2_metrics['macro_roc_auc']:.3f})", "#d97706", "--", 2.4),
        (proba_step3, f"Step 3 Improved Model (Macro AUC={step3_metrics['macro_roc_auc']:.3f})", "#1f4e79", "-", 2.8),
    ]:
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
            mean_tpr += np.interp(all_fpr, fpr, tpr)
        mean_tpr /= n_classes
        ax.plot(all_fpr, mean_tpr, color=color, linestyle=ls, linewidth=lw, label=name)

    # Per-class ROC for Step 3 (light thin curves)
    palette = sns.color_palette("tab10", n_classes)
    for i, cname in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba_step3[:, i])
        auc_i = step3_metrics["per_class"][cname]["roc_auc"]
        ax.plot(fpr, tpr, color=palette[i], alpha=0.55, linewidth=1.2, label=f"  {cname} (AUC={auc_i:.3f})")

    ax.plot([0, 1], [0, 1], "k:", linewidth=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"B. Multi-Class ROC Curves on Unseen Out-of-class (n={len(y_out):,})")
    ax.legend(frameon=False, fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Figure 2. Cross-Dataset Generalization & Step 3 Improvement Evaluation",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_model_performance_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_interpretability(
    step3_metrics: dict[str, Any],
    feature_importances: list[dict[str, Any]],
    domain_shares: dict[str, float],
    class_names: list[str],
) -> None:
    """Figure 3 (300 DPI): Normalized Confusion Matrix + Top-20 Feature Importance."""
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.2), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Normalized Confusion Matrix Heatmap
    ax = axes[0]
    cm = np.asarray(step3_metrics["confusion_matrix"], dtype=float)
    cm_norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm_norm[i, j]*100:.1f}%\n({int(cm[i, j]):,})"

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Row-Normalized Recall"},
        annot_kws={"size": 7.8},
        ax=ax,
    )
    ax.set_xlabel("Predicted Epitope Species")
    ax.set_ylabel("True Epitope Species")
    ax.set_title(
        f"A. Confusion Matrix — Step 3 Improved Model\n"
        f"(Unseen Out-of-class, n={step3_metrics['n_samples']:,})"
    )
    ax.tick_params(axis="x", rotation=22)
    ax.tick_params(axis="y", rotation=0)

    # Panel B: Top-20 Feature Importance (Gain) colored by biological group
    ax = axes[1]
    top20 = feature_importances[:20][::-1]
    names = [d["feature"] for d in top20]
    gains = [d["gain_pct"] for d in top20]
    groups = [d["group"] for d in top20]

    group_colors = {
        "MHC Restriction": "#1f4e79",
        "V/J Gene & Pairing": "#0d9488",
        "CDR3 Physicochemical": "#d97706",
        "CDR3 Sequence k-mer / Motif": "#7c3aed",
    }
    colors = [group_colors.get(g, "#64748b") for g in groups]

    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, gains, color=colors, height=0.68)
    for bar, v in zip(bars, gains):
        ax.text(v + 0.12, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.set_xlabel("Share of Total LightGBM Split Gain (%)")
    ax.set_xlim(0, max(gains) * 1.18)
    ax.set_title("B. Top-20 Most Predictive Features (Tuned LightGBM Gain)")
    ax.grid(axis="x", alpha=0.25)

    # Legend showing total gain contribution per biological feature domain
    from matplotlib.patches import Patch

    handles = [
        Patch(facecolor=col, label=f"{grp} (Total: {domain_shares.get(grp, 0.0):.1f}%)")
        for grp, col in group_colors.items()
    ]
    ax.legend(handles=handles, frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.0, loc="lower right")

    fig.suptitle(
        "Figure 3. Model Interpretability: Error Structure & Biological Feature Contributions",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_interpretability_confusion_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_ablation_and_per_class(
    ablation_rows: list[dict[str, Any]],
    step2_metrics: dict[str, Any],
    step3_metrics: dict[str, Any],
    class_names: list[str],
) -> None:
    """Figure 4 (300 DPI): Ablation Progression & Per-Class F1 Improvement."""
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.2))

    # Panel A: Ablation progression on Unseen Out-of-class
    ax = axes[0]
    labels = [r["short_label"] for r in ablation_rows]
    x = np.arange(len(labels))
    for metric, label, color, marker in [
        ("accuracy", "Accuracy", "#1f4e79", "o"),
        ("weighted_f1", "Weighted-F1", "#0d9488", "s"),
        ("macro_f1", "Macro-F1", "#dc2626", "^"),
        ("macro_roc_auc", "Macro ROC-AUC", "#7c3aed", "D"),
    ]:
        vals = [r[metric] for r in ablation_rows]
        ax.plot(x, vals, marker=marker, linewidth=2.2, markersize=7, color=color, label=label)
        for xi, yi in zip(x, vals):
            offset = 0.018 if metric in ("macro_roc_auc", "accuracy") else -0.032
            ax.text(xi, yi + offset, f"{yi:.3f}", ha="center", fontsize=7.6, color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
    ax.set_ylim(0.35, 1.03)
    ax.set_ylabel("Unseen Out-of-class Score")
    ax.set_title("A. Ablation Study on Unseen Out-of-class Set")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Per-Class F1 comparison
    ax = axes[1]
    x2 = np.arange(len(class_names))
    w = 0.36
    f1_s2 = [step2_metrics["per_class"][c]["f1"] for c in class_names]
    f1_s3 = [step3_metrics["per_class"][c]["f1"] for c in class_names]

    b1 = ax.bar(x2 - w / 2, f1_s2, w, label="Step 2 Transfer Baseline", color="#d97706")
    b2 = ax.bar(x2 + w / 2, f1_s3, w, label="Step 3 Improved Model", color="#1f4e79")
    for xi, (v2, v3) in enumerate(zip(f1_s2, f1_s3)):
        delta = v3 - v2
        sign = "+" if delta >= 0 else ""
        ax.text(xi - w / 2, v2 + 0.012, f"{v2:.3f}", ha="center", fontsize=7.8)
        ax.text(xi + w / 2, v3 + 0.012, f"{v3:.3f}", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(
            xi,
            max(v2, v3) + 0.055,
            f"({sign}{delta:.3f})",
            ha="center",
            fontsize=8.0,
            color="#15803d" if delta >= 0 else "#b91c1c",
            fontweight="bold",
        )

    ax.set_xticks(x2)
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1-Score")
    ax.set_title("B. Per-Class F1 Gain on Unseen Out-of-class Set")
    ax.legend(frameon=False, fontsize=8.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Figure 4. Ablation Breakdown & Minority-Class Generalization Gains",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ablation_and_per_class_f1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main End-to-End 3-Stage Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    set_all_seeds(SEED)
    setup_plot_style()

    print("=" * 72)
    print("CISC3017 Category 1: Machine Learning Project Pipeline (SEED=42)")
    print("=" * 72)

    # 1. Load, clean, and strictly deduplicate datasets
    in_df, out_unseen_df, full_out_dedup, class_names, audit = prepare_datasets()
    label_to_idx = {c: i for i, c in enumerate(class_names)}
    n_classes = len(class_names)

    y_in = in_df["target"].map(label_to_idx).to_numpy(dtype=int)
    y_out_unseen = out_unseen_df["target"].map(label_to_idx).to_numpy(dtype=int)
    y_full_out = full_out_dedup["target"].map(label_to_idx).to_numpy(dtype=int)
    novel_cdr3_mask = out_unseen_df["is_novel_cdr3"].to_numpy(dtype=bool)

    print(f"[Data] In-class raw={audit['inclass_raw_rows']:,} -> unique={audit['inclass_unique_records']:,}")
    print(
        f"[Data] Out-of-class raw={audit['outofclass_raw_rows']:,} "
        f"-> overlap removed={audit['outofclass_overlap_rows_removed']:,} "
        f"-> unseen unique={audit['outofclass_unseen_unique_records']:,}"
    )
    print(f"[Data] Unseen species mapped to 'Other': {audit['unseen_species_mapped_to_other']}")
    print(f"[Data] Strict novel-CDR3 unseen records: {audit['outofclass_novel_cdr3_records']:,}")

    # Distribution shift analysis
    shift_stats = compute_distribution_shift(in_df, out_unseen_df, class_names)

    # -----------------------------------------------------------------------
    # STEP 1: Baseline Reproduction (Stratified 70/15/15 Split on In-class)
    # -----------------------------------------------------------------------
    print("\n--- STEP 1: Baseline Reproduction (In-class Dataset) ---")
    idx_all = np.arange(len(in_df))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx_all, y_in, test_size=0.30, stratify=y_in, random_state=SEED
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    train_df = in_df.iloc[idx_train].reset_index(drop=True)
    val_df = in_df.iloc[idx_val].reset_index(drop=True)
    test_df = in_df.iloc[idx_test].reset_index(drop=True)

    split_summary = {
        "train_n": int(len(train_df)),
        "val_n": int(len(val_df)),
        "test_n": int(len(test_df)),
        "unseen_out_n": int(len(out_unseen_df)),
        "novel_cdr3_out_n": int(novel_cdr3_mask.sum()),
    }
    print(
        f"[Split] Train={split_summary['train_n']:,} | "
        f"Val={split_summary['val_n']:,} | Test={split_summary['test_n']:,}"
    )

    # Fit Baseline Encoder STRICTLY on train_df
    base_enc = BaselineFeatureExtractor()
    X_tr_base = base_enc.fit_transform(train_df)
    X_va_base = base_enc.transform(val_df)
    X_te_base = base_enc.transform(test_df)
    X_out_base = base_enc.transform(out_unseen_df)
    X_full_out_base = base_enc.transform(full_out_dedup)
    print(f"[Step 1] Baseline feature dimension: {X_tr_base.shape[1]}")

    # Baseline 1: Logistic Regression
    base_lr = LogisticRegression(
        C=1.0, max_iter=1000, random_state=SEED
    )
    base_lr.fit(X_tr_base, y_train)
    p_va_blr = base_lr.predict_proba(X_va_base)
    p_te_blr = base_lr.predict_proba(X_te_base)
    p_out_blr = base_lr.predict_proba(X_out_base)

    # Baseline 2: Random Forest
    base_rf = RandomForestClassifier(
        n_estimators=150, max_depth=35, min_samples_leaf=2, random_state=SEED, n_jobs=-1
    )
    base_rf.fit(X_tr_base, y_train)
    p_va_brf = base_rf.predict_proba(X_va_base)
    p_te_brf = base_rf.predict_proba(X_te_base)
    p_out_brf = base_rf.predict_proba(X_out_base)

    step1_models = {
        "Baseline_LogReg": {
            "val": evaluate_predictions(y_val, p_va_blr, class_names),
            "test": evaluate_predictions(y_test, p_te_blr, class_names),
            "out_unseen": evaluate_predictions(y_out_unseen, p_out_blr, class_names),
            "out_top5": evaluate_top5_subset(y_out_unseen, p_out_blr, class_names),
            "out_novel_cdr3": evaluate_predictions(
                y_out_unseen[novel_cdr3_mask], p_out_blr[novel_cdr3_mask], class_names
            ),
        },
        "Baseline_RF": {
            "val": evaluate_predictions(y_val, p_va_brf, class_names),
            "test": evaluate_predictions(y_test, p_te_brf, class_names),
            "out_unseen": evaluate_predictions(y_out_unseen, p_out_brf, class_names),
            "out_top5": evaluate_top5_subset(y_out_unseen, p_out_brf, class_names),
            "out_novel_cdr3": evaluate_predictions(
                y_out_unseen[novel_cdr3_mask], p_out_brf[novel_cdr3_mask], class_names
            ),
        },
    }

    for mname, res in step1_models.items():
        t = res["test"]
        print(
            f"  [Step 1 In-class Test] {mname:16s} | "
            f"Acc={t['accuracy']:.4f} | Macro-F1={t['macro_f1']:.4f} | "
            f"W-F1={t['weighted_f1']:.4f} | Macro-AUC={t['macro_roc_auc']:.4f}"
        )

    # Select stronger Step 1 baseline by Validation Macro-F1 as primary Transfer Baseline
    primary_base_name = max(
        step1_models.keys(), key=lambda k: step1_models[k]["val"]["macro_f1"]
    )
    primary_base_model = base_lr if primary_base_name == "Baseline_LogReg" else base_rf
    primary_base_proba_out = p_out_blr if primary_base_name == "Baseline_LogReg" else p_out_brf

    # -----------------------------------------------------------------------
    # STEP 2: Cross-dataset Transfer (Frozen Step 1 Baseline -> Unseen Out)
    # -----------------------------------------------------------------------
    print(f"\n--- STEP 2: Cross-Dataset Transfer (Primary Baseline: {primary_base_name}) ---")
    for mname, res in step1_models.items():
        o = res["out_unseen"]
        t = res["test"]
        print(
            f"  [Step 2 Unseen Out]    {mname:16s} | "
            f"Acc={o['accuracy']:.4f} ({o['accuracy']-t['accuracy']:+.4f}) | "
            f"Macro-F1={o['macro_f1']:.4f} ({o['macro_f1']-t['macro_f1']:+.4f}) | "
            f"W-F1={o['weighted_f1']:.4f} | Macro-AUC={o['macro_roc_auc']:.4f}"
        )

    # Leakage diagnostic: naive evaluation on full out-of-class (including overlap)
    p_full_out_base = primary_base_model.predict_proba(X_full_out_base)
    naive_leakage_metrics = evaluate_predictions(y_full_out, p_full_out_base, class_names)
    print(
        f"  [Leakage Diagnostic]   Naive Full Out   | "
        f"Acc={naive_leakage_metrics['accuracy']:.4f} | "
        f"Macro-F1={naive_leakage_metrics['macro_f1']:.4f} "
        f"(inflated vs unseen Acc={step1_models[primary_base_name]['out_unseen']['accuracy']:.4f}, "
        f"Macro-F1={step1_models[primary_base_name]['out_unseen']['macro_f1']:.4f})"
    )

    # -----------------------------------------------------------------------
    # STEP 3: Method Improvement + Fair Validation
    # -----------------------------------------------------------------------
    print("\n--- STEP 3: Method Improvement + Validation-Only Tuning ---")
    # Fit Enhanced Bioinformatics Feature Extractor STRICTLY on train_df
    bio_enc = EnhancedBioFeatureExtractor()
    X_tr_bio = bio_enc.fit_transform(train_df)
    X_va_bio = bio_enc.transform(val_df)
    X_te_bio = bio_enc.transform(test_df)
    X_out_bio = bio_enc.transform(out_unseen_df)
    print(f"[Step 3] Enhanced bioinformatics feature dimension: {X_tr_bio.shape[1]}")

    # Ablation 1: Random Forest + Enhanced BioFeatures (isolates Feature Engineering)
    rf_bio = RandomForestClassifier(
        n_estimators=150, max_depth=35, min_samples_leaf=2, random_state=SEED, n_jobs=-1
    )
    rf_bio.fit(X_tr_bio, y_train)
    p_va_rf_bio = rf_bio.predict_proba(X_va_bio)
    p_te_rf_bio = rf_bio.predict_proba(X_te_bio)
    p_out_rf_bio = rf_bio.predict_proba(X_out_bio)
    res_rf_bio_out = evaluate_predictions(y_out_unseen, p_out_rf_bio, class_names)
    print(
        f"  [Ablation 1: RF + BioFeat]       Unseen Out | "
        f"Acc={res_rf_bio_out['accuracy']:.4f} | Macro-F1={res_rf_bio_out['macro_f1']:.4f} | "
        f"W-F1={res_rf_bio_out['weighted_f1']:.4f} | Macro-AUC={res_rf_bio_out['macro_roc_auc']:.4f}"
    )

    # Ablation 2: LightGBM (unweighted default) + Enhanced BioFeatures (isolates Model Upgrade)
    lgb_unw = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=n_classes,
        n_estimators=300,
        learning_rate=0.06,
        num_leaves=47,
        max_bin=127,
        colsample_bytree=0.5,
        subsample=0.8,
        subsample_freq=1,
        random_state=SEED,
        deterministic=True,
        force_col_wise=True,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_unw.fit(
        X_tr_bio,
        y_train,
        eval_set=[(X_va_bio, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )
    p_va_lgb_unw = lgb_unw.predict_proba(X_va_bio)
    p_te_lgb_unw = lgb_unw.predict_proba(X_te_bio)
    p_out_lgb_unw = lgb_unw.predict_proba(X_out_bio)
    res_lgb_unw_out = evaluate_predictions(y_out_unseen, p_out_lgb_unw, class_names)
    print(
        f"  [Ablation 2: LGBM Unweighted]    Unseen Out | "
        f"Acc={res_lgb_unw_out['accuracy']:.4f} | Macro-F1={res_lgb_unw_out['macro_f1']:.4f} | "
        f"W-F1={res_lgb_unw_out['weighted_f1']:.4f} | Macro-AUC={res_lgb_unw_out['macro_roc_auc']:.4f}"
    )

    # Ablation 3: Validation-only tuning of LightGBM (class-weight power + regularization)
    lgb_candidates = [
        {"alpha": 0.00, "num_leaves": 47, "min_child_samples": 20, "colsample_bytree": 0.5, "reg_lambda": 1.0},
        {"alpha": 0.35, "num_leaves": 47, "min_child_samples": 20, "colsample_bytree": 0.5, "reg_lambda": 1.5},
        {"alpha": 0.50, "num_leaves": 63, "min_child_samples": 15, "colsample_bytree": 0.45, "reg_lambda": 2.0},
        {"alpha": 0.65, "num_leaves": 63, "min_child_samples": 15, "colsample_bytree": 0.45, "reg_lambda": 2.5},
    ]
    tuning_log_lgb = []
    best_lgb_score = -1.0
    best_lgb_model = None
    best_lgb_cfg = None

    for cfg in lgb_candidates:
        sw = make_power_sample_weights(y_train, n_classes, cfg["alpha"])
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=cfg["num_leaves"],
            max_bin=127,
            min_child_samples=cfg["min_child_samples"],
            colsample_bytree=cfg["colsample_bytree"],
            subsample=0.85,
            subsample_freq=1,
            reg_alpha=0.2,
            reg_lambda=cfg["reg_lambda"],
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(
            X_tr_bio,
            y_train,
            sample_weight=sw,
            eval_set=[(X_va_bio, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        p_va = clf.predict_proba(X_va_bio)
        val_m = evaluate_predictions(y_val, p_va, class_names)
        # Composite selection score emphasizing Macro-F1 while preserving Weighted-F1
        comp = 0.65 * val_m["macro_f1"] + 0.35 * val_m["weighted_f1"]
        tuning_log_lgb.append(
            {
                **cfg,
                "best_iteration": int(clf.best_iteration_),
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "val_weighted_f1": val_m["weighted_f1"],
                "val_macro_auc": val_m["macro_roc_auc"],
                "val_composite": float(comp),
            }
        )
        if comp > best_lgb_score:
            best_lgb_score = comp
            best_lgb_model = clf
            best_lgb_cfg = cfg

    assert best_lgb_model is not None and best_lgb_cfg is not None
    p_va_lgb_tuned = best_lgb_model.predict_proba(X_va_bio)
    p_te_lgb_tuned = best_lgb_model.predict_proba(X_te_bio)
    p_out_lgb_tuned = best_lgb_model.predict_proba(X_out_bio)
    res_lgb_tuned_out = evaluate_predictions(y_out_unseen, p_out_lgb_tuned, class_names)
    print(
        f"  [Ablation 3: LGBM Tuned+W]       Unseen Out | "
        f"Acc={res_lgb_tuned_out['accuracy']:.4f} | Macro-F1={res_lgb_tuned_out['macro_f1']:.4f} | "
        f"W-F1={res_lgb_tuned_out['weighted_f1']:.4f} | Macro-AUC={res_lgb_tuned_out['macro_roc_auc']:.4f} "
        f"(cfg={best_lgb_cfg})"
    )

    # Companion High-Dim Linear Model (Regularized Logistic Regression on Enhanced BioFeatures)
    lr_candidates = [
        {"C": 0.5, "alpha": 0.35},
        {"C": 1.0, "alpha": 0.35},
        {"C": 2.0, "alpha": 0.35},
        {"C": 1.0, "alpha": 0.50},
        {"C": 2.0, "alpha": 0.50},
    ]
    best_lr_score = -1.0
    best_lr_model = None
    best_lr_cfg = None
    for cfg in lr_candidates:
        sw = make_power_sample_weights(y_train, n_classes, cfg["alpha"])
        clf = LogisticRegression(C=cfg["C"], max_iter=1000, random_state=SEED)
        clf.fit(X_tr_bio, y_train, sample_weight=sw)
        val_m = evaluate_predictions(y_val, clf.predict_proba(X_va_bio), class_names)
        comp = 0.65 * val_m["macro_f1"] + 0.35 * val_m["weighted_f1"]
        if comp > best_lr_score:
            best_lr_score = comp
            best_lr_model = clf
            best_lr_cfg = cfg

    assert best_lr_model is not None and best_lr_cfg is not None
    p_va_lr_bio = best_lr_model.predict_proba(X_va_bio)
    p_te_lr_bio = best_lr_model.predict_proba(X_te_bio)
    p_out_lr_bio = best_lr_model.predict_proba(X_out_bio)
    res_lr_bio_out = evaluate_predictions(y_out_unseen, p_out_lr_bio, class_names)
    print(
        f"  [Companion: Rich LogReg+W]       Unseen Out | "
        f"Acc={res_lr_bio_out['accuracy']:.4f} | Macro-F1={res_lr_bio_out['macro_f1']:.4f} | "
        f"W-F1={res_lr_bio_out['weighted_f1']:.4f} | Macro-AUC={res_lr_bio_out['macro_roc_auc']:.4f} "
        f"(cfg={best_lr_cfg})"
    )

    # Companion Neural Model: TruncatedSVD (fit strictly on train) + MLPClassifier
    svd = TruncatedSVD(n_components=180, random_state=SEED)
    X_tr_svd = svd.fit_transform(X_tr_bio)
    X_va_svd = svd.transform(X_va_bio)
    X_te_svd = svd.transform(X_te_bio)
    X_out_svd = svd.transform(X_out_bio)
    svd_scaler = StandardScaler()
    X_tr_svd = svd_scaler.fit_transform(X_tr_svd)
    X_va_svd = svd_scaler.transform(X_va_svd)
    X_te_svd = svd_scaler.transform(X_te_svd)
    X_out_svd = svd_scaler.transform(X_out_svd)

    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        alpha=1e-3,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=60,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=8,
        random_state=SEED,
    )
    mlp.fit(X_tr_svd, y_train)
    p_va_mlp = mlp.predict_proba(X_va_svd)
    p_te_mlp = mlp.predict_proba(X_te_svd)
    p_out_mlp = mlp.predict_proba(X_out_svd)
    res_mlp_out = evaluate_predictions(y_out_unseen, p_out_mlp, class_names)
    print(
        f"  [Companion: SVD + MLP]           Unseen Out | "
        f"Acc={res_mlp_out['accuracy']:.4f} | Macro-F1={res_mlp_out['macro_f1']:.4f} | "
        f"W-F1={res_mlp_out['weighted_f1']:.4f} | Macro-AUC={res_mlp_out['macro_roc_auc']:.4f}"
    )

    # Final Step 3 Improved Model: Validation-tuned Soft-Voting Ensemble (LGBM + Rich LogReg + MLP)
    best_ens_score = -1.0
    best_weights = (1.0, 0.0, 0.0)
    for w_lgb in np.linspace(0.3, 0.9, 13):
        for w_lr in np.linspace(0.0, 0.7, 15):
            w_mlp = round(1.0 - w_lgb - w_lr, 4)
            if w_mlp < -1e-6 or w_mlp > 0.35:
                continue
            w_mlp = max(0.0, w_mlp)
            p_va_ens = w_lgb * p_va_lgb_tuned + w_lr * p_va_lr_bio + w_mlp * p_va_mlp
            y_va_pred = np.argmax(p_va_ens, axis=1)
            mf1 = f1_score(y_val, y_va_pred, average="macro", zero_division=0)
            wf1 = f1_score(y_val, y_va_pred, average="weighted", zero_division=0)
            comp = 0.65 * mf1 + 0.35 * wf1
            if comp > best_ens_score:
                best_ens_score = comp
                best_weights = (round(float(w_lgb), 3), round(float(w_lr), 3), round(float(w_mlp), 3))

    w_lgb, w_lr, w_mlp = best_weights
    p_va_ens = w_lgb * p_va_lgb_tuned + w_lr * p_va_lr_bio + w_mlp * p_va_mlp
    p_te_ens = w_lgb * p_te_lgb_tuned + w_lr * p_te_lr_bio + w_mlp * p_te_mlp
    p_out_ens = w_lgb * p_out_lgb_tuned + w_lr * p_out_lr_bio + w_mlp * p_out_mlp

    res_ens_val = evaluate_predictions(y_val, p_va_ens, class_names)
    res_ens_test = evaluate_predictions(y_test, p_te_ens, class_names)
    res_ens_out = evaluate_predictions(y_out_unseen, p_out_ens, class_names)
    res_ens_top5 = evaluate_top5_subset(y_out_unseen, p_out_ens, class_names)
    res_ens_novel = evaluate_predictions(
        y_out_unseen[novel_cdr3_mask], p_out_ens[novel_cdr3_mask], class_names
    )

    print(
        f"  [Step 3 Final Ensemble {best_weights}] Unseen Out | "
        f"Acc={res_ens_out['accuracy']:.4f} | Macro-F1={res_ens_out['macro_f1']:.4f} | "
        f"W-F1={res_ens_out['weighted_f1']:.4f} | Macro-AUC={res_ens_out['macro_roc_auc']:.4f}"
    )
    print(
        f"  [Strict Novel-CDR3 Check]        Base Macro-F1="
        f"{step1_models[primary_base_name]['out_novel_cdr3']['macro_f1']:.4f} -> "
        f"Improved Macro-F1={res_ens_novel['macro_f1']:.4f}"
    )

    # -----------------------------------------------------------------------
    # Feature Importance (Gain) from Tuned LightGBM
    # -----------------------------------------------------------------------
    raw_gains = best_lgb_model.booster_.feature_importance(importance_type="gain")
    total_gain = float(raw_gains.sum()) if raw_gains.sum() > 0 else 1.0
    feat_imp_all = []
    domain_totals: dict[str, float] = {}
    for fname, g in zip(bio_enc.feature_names_, raw_gains):
        pct = float(g / total_gain * 100.0)
        grp = categorize_feature_group(fname)
        domain_totals[grp] = domain_totals.get(grp, 0.0) + pct
        if g > 0:
            feat_imp_all.append({"feature": fname, "gain": float(g), "gain_pct": pct, "group": grp})
    feat_imp_all.sort(key=lambda d: d["gain"], reverse=True)

    # -----------------------------------------------------------------------
    # Fair Comparison & Ablation Tables
    # -----------------------------------------------------------------------
    ablation_summary = [
        {
            "stage": "Step 2 Transfer Baseline",
            "short_label": f"Transfer Base\n({primary_base_name.replace('Baseline_', '')})",
            "model": primary_base_name,
            "features": "Baseline (AAC+Len+2mer+Cat)",
            **{k: step1_models[primary_base_name]["out_unseen"][k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]},
            "novel_cdr3_macro_f1": step1_models[primary_base_name]["out_novel_cdr3"]["macro_f1"],
        },
        {
            "stage": "Step 3 Ablation A",
            "short_label": "+BioFeatures\n(RF)",
            "model": "RF + Enhanced BioFeatures",
            "features": "BioPhysChem+VJ-Fam+2-4mer",
            **{k: res_rf_bio_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]},
            "novel_cdr3_macro_f1": evaluate_predictions(y_out_unseen[novel_cdr3_mask], p_out_rf_bio[novel_cdr3_mask], class_names)["macro_f1"],
        },
        {
            "stage": "Step 3 Ablation B",
            "short_label": "+LightGBM\n(Unweighted)",
            "model": "LightGBM (Unweighted)",
            "features": "BioPhysChem+VJ-Fam+2-4mer",
            **{k: res_lgb_unw_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]},
            "novel_cdr3_macro_f1": evaluate_predictions(y_out_unseen[novel_cdr3_mask], p_out_lgb_unw[novel_cdr3_mask], class_names)["macro_f1"],
        },
        {
            "stage": "Step 3 Ablation C",
            "short_label": "+ClassWeight\n& Val-Tuned",
            "model": "LightGBM (Val-Tuned + Weighted)",
            "features": "BioPhysChem+VJ-Fam+2-4mer",
            **{k: res_lgb_tuned_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]},
            "novel_cdr3_macro_f1": evaluate_predictions(y_out_unseen[novel_cdr3_mask], p_out_lgb_tuned[novel_cdr3_mask], class_names)["macro_f1"],
        },
        {
            "stage": "Step 3 Final Improved",
            "short_label": "Final Ensemble\n(LGBM+LR+MLP)",
            "model": f"Hybrid Ensemble {best_weights}",
            "features": "BioPhysChem+VJ-Fam+2-4mer",
            **{k: res_ens_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]},
            "novel_cdr3_macro_f1": res_ens_novel["macro_f1"],
        },
    ]

    # Save CSV tables
    pd.DataFrame(
        [
            {"Dataset": "inclass_dataset.xlsx", "Raw Rows": audit["inclass_raw_rows"], "Overlap Removed": 0, "Internal Dup Removed": audit["inclass_internal_duplicates_removed"], "Final Unique Records": audit["inclass_unique_records"]},
            {"Dataset": "out-of-class dataset.xlsx (Unseen)", "Raw Rows": audit["outofclass_raw_rows"], "Overlap Removed": audit["outofclass_overlap_rows_removed"], "Internal Dup Removed": audit["outofclass_unseen_raw_rows"] - audit["outofclass_unseen_unique_records"], "Final Unique Records": audit["outofclass_unseen_unique_records"]},
        ]
    ).to_csv(TAB_DIR / "deduplication_audit.csv", index=False)

    fair_rows = [
        {"Stage": "Step 1 (In-class Test)", "Model": "Baseline LogReg", "Eval Set": f"In-class Test (n={len(y_test):,})", **{k: step1_models["Baseline_LogReg"]["test"][k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 1 (In-class Test)", "Model": "Baseline RF", "Eval Set": f"In-class Test (n={len(y_test):,})", **{k: step1_models["Baseline_RF"]["test"][k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 2 (Transfer)", "Model": "Baseline LogReg", "Eval Set": f"Unseen Out-of-class (n={len(y_out_unseen):,})", **{k: step1_models["Baseline_LogReg"]["out_unseen"][k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 2 (Transfer)", "Model": "Baseline RF", "Eval Set": f"Unseen Out-of-class (n={len(y_out_unseen):,})", **{k: step1_models["Baseline_RF"]["out_unseen"][k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 3 (Ablation A)", "Model": "RF + BioFeatures", "Eval Set": f"Unseen Out-of-class (n={len(y_out_unseen):,})", **{k: res_rf_bio_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 3 (Ablation B)", "Model": "LightGBM (Unweighted)", "Eval Set": f"Unseen Out-of-class (n={len(y_out_unseen):,})", **{k: res_lgb_unw_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 3 (Ablation C)", "Model": "LightGBM (Val-Tuned + Weighted)", "Eval Set": f"Unseen Out-of-class (n={len(y_out_unseen):,})", **{k: res_lgb_tuned_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 3 (Companion)", "Model": "Rich LogReg (Val-Tuned + Weighted)", "Eval Set": f"Unseen Out-of-class (n={len(y_out_unseen):,})", **{k: res_lr_bio_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 3 (Companion)", "Model": "SVD + MLP Classifier", "Eval Set": f"Unseen Out-of-class (n={len(y_out_unseen):,})", **{k: res_mlp_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 3 (Final Improved)", "Model": "Hybrid Ensemble (LGBM+LR+MLP)", "Eval Set": f"Unseen Out-of-class (n={len(y_out_unseen):,})", **{k: res_ens_out[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
        {"Stage": "Step 3 (In-class Test)", "Model": "Hybrid Ensemble (LGBM+LR+MLP)", "Eval Set": f"In-class Test (n={len(y_test):,})", **{k: res_ens_test[k] for k in ["accuracy", "macro_f1", "weighted_f1", "macro_roc_auc", "macro_pr_auc"]}},
    ]
    pd.DataFrame(fair_rows).to_csv(TAB_DIR / "fair_comparison.csv", index=False)

    per_class_rows = []
    base_pc = step1_models[primary_base_name]["out_unseen"]["per_class"]
    imp_pc = res_ens_out["per_class"]
    for c in class_names:
        per_class_rows.append(
            {
                "Class": c,
                "Support": imp_pc[c]["support"],
                "Baseline_Precision": base_pc[c]["precision"],
                "Baseline_Recall": base_pc[c]["recall"],
                "Baseline_F1": base_pc[c]["f1"],
                "Baseline_ROC_AUC": base_pc[c]["roc_auc"],
                "Improved_Precision": imp_pc[c]["precision"],
                "Improved_Recall": imp_pc[c]["recall"],
                "Improved_F1": imp_pc[c]["f1"],
                "Improved_ROC_AUC": imp_pc[c]["roc_auc"],
                "F1_Gain": imp_pc[c]["f1"] - base_pc[c]["f1"],
            }
        )
    pd.DataFrame(per_class_rows).to_csv(TAB_DIR / "per_class_comparison.csv", index=False)
    pd.DataFrame(feat_imp_all[:30]).to_csv(TAB_DIR / "top30_feature_importance.csv", index=False)

    # -----------------------------------------------------------------------
    # Generate 4 High-Resolution (300 DPI) Figures
    # -----------------------------------------------------------------------
    print("\n--- Generating 300 DPI Figures ---")
    plot_fig1_eda_distribution_shift(in_df, out_unseen_df, class_names, shift_stats)
    plot_fig2_performance_and_roc(
        step1_models[primary_base_name]["test"],
        step1_models[primary_base_name]["out_unseen"],
        res_ens_out,
        y_out_unseen,
        primary_base_proba_out,
        p_out_ens,
        class_names,
        baseline_label=primary_base_name.replace("Baseline_", "Base "),
        improved_label="Improved Ensemble",
    )
    plot_fig3_interpretability(res_ens_out, feat_imp_all, domain_totals, class_names)
    plot_fig4_ablation_and_per_class(
        ablation_summary,
        step1_models[primary_base_name]["out_unseen"],
        res_ens_out,
        class_names,
    )
    print(f"Saved 4 figures (300 DPI) to {FIG_DIR}")

    # -----------------------------------------------------------------------
    # Save Full JSON Results for Report Generation & Reproducibility
    # -----------------------------------------------------------------------
    full_results = {
        "seed": SEED,
        "deduplication_audit": audit,
        "split_summary": split_summary,
        "distribution_shift": shift_stats,
        "feature_dimensions": {
            "baseline_dim": int(X_tr_base.shape[1]),
            "enhanced_bio_dim": int(X_tr_bio.shape[1]),
            "physicochemical_num_features": int(bio_enc.num_feature_count_),
        },
        "primary_baseline_name": primary_base_name,
        "step1_and_step2_baselines": step1_models,
        "leakage_diagnostic_full_out": naive_leakage_metrics,
        "step3_models": {
            "RF_BioFeatures": {
                "val": evaluate_predictions(y_val, p_va_rf_bio, class_names),
                "test": evaluate_predictions(y_test, p_te_rf_bio, class_names),
                "out_unseen": res_rf_bio_out,
            },
            "LGBM_Unweighted": {
                "val": evaluate_predictions(y_val, p_va_lgb_unw, class_names),
                "test": evaluate_predictions(y_test, p_te_lgb_unw, class_names),
                "out_unseen": res_lgb_unw_out,
            },
            "LGBM_Tuned_Weighted": {
                "best_config": best_lgb_cfg,
                "best_iteration": int(best_lgb_model.best_iteration_),
                "tuning_log": tuning_log_lgb,
                "val": evaluate_predictions(y_val, p_va_lgb_tuned, class_names),
                "test": evaluate_predictions(y_test, p_te_lgb_tuned, class_names),
                "out_unseen": res_lgb_tuned_out,
            },
            "Rich_LogReg_Weighted": {
                "best_config": best_lr_cfg,
                "val": evaluate_predictions(y_val, p_va_lr_bio, class_names),
                "test": evaluate_predictions(y_test, p_te_lr_bio, class_names),
                "out_unseen": res_lr_bio_out,
            },
            "SVD_MLP": {
                "val": evaluate_predictions(y_val, p_va_mlp, class_names),
                "test": evaluate_predictions(y_test, p_te_mlp, class_names),
                "out_unseen": res_mlp_out,
            },
            "Final_Hybrid_Ensemble": {
                "blend_weights": {
                    "lgbm_tuned": w_lgb,
                    "rich_logreg": w_lr,
                    "svd_mlp": w_mlp,
                },
                "val": res_ens_val,
                "test": res_ens_test,
                "out_unseen": res_ens_out,
                "out_top5_only": res_ens_top5,
                "out_novel_cdr3": res_ens_novel,
            },
        },
        "ablation_summary": ablation_summary,
        "feature_importance_top30": feat_imp_all[:30],
        "feature_domain_gain_pct": domain_totals,
    }

    out_json = ROOT / "ml_results.json"
    out_json.write_text(json.dumps(full_results, indent=2), encoding="utf-8")
    print(f"Saved full JSON results to {out_json}")
    print("=" * 72)
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
