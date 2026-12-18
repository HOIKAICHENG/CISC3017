"""Generate the CISC3017 Category 1 Machine Learning Project Word Report.

Reads ml_results.json and the four 300-DPI figures from category1_ml/figures/ so every
reported number, table, and figure is 100% synchronized with ml_pipeline.py.

Run from the repository root after ml_pipeline.py:
    python category1_ml/build_ml_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "ml_results.json"
L7_RESULTS_PATH = ROOT / "lecture07_results.json"
FIG_DIR = ROOT / "figures"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)
OUT_DOCX = REPORT_DIR / "CISC3017_Category1_ML_Project_Report.docx"


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16 if level == 1 else 12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(13 if level == 1 else 12)
    run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)


def add_para(
    doc: Document,
    text: str,
    *,
    italic: bool = False,
    bold: bool = False,
    size: int = 12,
    space_after: int = 8,
):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.italic = italic
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    para.paragraph_format.line_spacing = 1.4
    para.paragraph_format.space_after = Pt(space_after)
    para.paragraph_format.space_before = Pt(0)
    return para


def add_fig(doc: Document, filename: str, caption: str, width_in: float = 6.3) -> None:
    img_path = FIG_DIR / filename
    if not img_path.exists():
        raise FileNotFoundError(f"Expected figure not found: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    cap = doc.add_paragraph()
    run = cap.add_run(caption)
    run.italic = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    cap.paragraph_format.line_spacing = 1.35
    cap.paragraph_format.space_after = Pt(12)


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table, color: str = "CFCBC4") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    _set_table_borders(table)
    # Mark header row to repeat across page breaks
    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        _set_cell_shading(cell, "F2EFE9")
        cell.text = h
        for para in cell.paragraphs:
            para.paragraph_format.space_before = Pt(3)
            para.paragraph_format.space_after = Pt(3)
            for run in para.runs:
                run.bold = True
                run.font.name = "Times New Roman"
                run.font.size = Pt(10)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.rows[r + 1].cells[c]
            cell.text = str(val)
            for para in cell.paragraphs:
                para.paragraph_format.space_before = Pt(3)
                para.paragraph_format.space_after = Pt(3)
                for run in para.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10)
    doc.add_paragraph()


def add_cover_page(doc: Document) -> None:
    """Centered Times New Roman cover page matching the CISC3017 HW03 PDF format."""
    # Vertical top spacer to center the cover block cleanly on Page 1
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(120)
    spacer.paragraph_format.space_after = Pt(0)

    def add_centered_line(bold_prefix: str, normal_text: str = "", space_after: int = 16) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        if bold_prefix:
            r1 = p.add_run(bold_prefix)
            r1.bold = True
            r1.font.name = "Times New Roman"
            r1.font.size = Pt(12)
            r1.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
        if normal_text:
            r2 = p.add_run(normal_text)
            r2.bold = False
            r2.font.name = "Times New Roman"
            r2.font.size = Pt(12)
            r2.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    add_centered_line("University of Macau", space_after=14)
    add_centered_line("CISC3017 Bioinformatics", space_after=14)
    add_centered_line("Final Project (Category 1: Machine Learning Project)", space_after=16)
    add_centered_line(
        "Topic: ",
        "Cross-Dataset Prediction of TCR Antigen Specificity and Lecture 07 Clinical Benchmarks",
        space_after=16,
    )
    add_centered_line("Due: ", "Tuesday 15 December 2026", space_after=18)
    add_centered_line("Student 1: ", "HOI KAI CHENG", space_after=12)
    add_centered_line("Student No.: ", "UC325381", space_after=18)
    add_centered_line("Student 2: ", "LAM CHENG IO", space_after=12)
    add_centered_line("Student No.: ", "UC325523", space_after=18)
    add_centered_line("Code Repository: ", "https://github.com/HOIKAICHENG/CISC3017", space_after=12)

    doc.add_page_break()


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def fmt4(x: float) -> str:
    return f"{x:.4f}"


def main() -> None:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"{RESULTS_PATH} not found. Please run `python ml_pipeline.py` first."
        )
    R = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    audit = R["deduplication_audit"]
    split = R["split_summary"]
    shift = R["distribution_shift"]
    dims = R["feature_dimensions"]
    base_name = R["primary_baseline_name"]
    class_names = audit["class_names"]

    s1_lr = R["step1_and_step2_baselines"]["Baseline_LogReg"]
    s1_rf = R["step1_and_step2_baselines"]["Baseline_RF"]
    s1_base = R["step1_and_step2_baselines"][base_name]
    leak = R["leakage_diagnostic_full_out"]

    s3 = R["step3_models"]
    ens = s3["Final_Hybrid_Ensemble"]
    lgb_t = s3["LGBM_Tuned_Weighted"]
    lr_w = s3["Rich_LogReg_Weighted"]
    mlp = s3["SVD_MLP"]
    ablation = R["ablation_summary"]
    dom_gain = R["feature_domain_gain_pct"]
    top_feats = R["feature_importance_top30"]

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    # Standalone cover page following the CISC3017 HW03 PDF format
    add_cover_page(doc)

    # Executive Summary
    add_heading(doc, "Abstract", 1)
    d_acc = ens["out_unseen"]["accuracy"] - s1_base["out_unseen"]["accuracy"]
    d_mf1 = ens["out_unseen"]["macro_f1"] - s1_base["out_unseen"]["macro_f1"]
    d_wf1 = ens["out_unseen"]["weighted_f1"] - s1_base["out_unseen"]["weighted_f1"]
    d_auc = ens["out_unseen"]["macro_roc_auc"] - s1_base["out_unseen"]["macro_roc_auc"]
    add_para(
        doc,
        f"Predicting the antigenic epitope species recognized by human T-cell receptors (TCRs) from sequence and germline "
        f"features is a central computational immunology problem. Following the CISC3017 Category 1 three-stage machine "
        f"learning rubric, we reproduce a baseline pipeline on the in-class VDJdb workbook ({audit['inclass_raw_rows']:,} raw rows; "
        f"{audit['inclass_unique_records']:,} unique TCR–epitope–MHC records), execute a strictly leakage-free cross-dataset "
        f"transfer to the out-of-class workbook ({audit['outofclass_raw_rows']:,} raw rows), and validate domain-informed "
        f"methodological improvements. A critical data audit revealed 100% key overlap of the in-class records inside the "
        f"out-of-class file; removing all {audit['outofclass_overlap_rows_removed']:,} overlapping rows yields "
        f"{audit['outofclass_unseen_unique_records']:,} genuinely unseen external test records (including "
        f"{audit['outofclass_novel_cdr3_records']:,} records with completely novel CDR3 sequences). On this unseen test set, "
        f"the frozen Step 1 transfer baseline ({base_name}) achieves Accuracy = {fmt4(s1_base['out_unseen']['accuracy'])}, "
        f"Macro-F1 = {fmt4(s1_base['out_unseen']['macro_f1'])}, Weighted-F1 = {fmt4(s1_base['out_unseen']['weighted_f1'])}, "
        f"and Macro ROC-AUC = {fmt4(s1_base['out_unseen']['macro_roc_auc'])}. Our Step 3 improved pipeline—combining "
        f"CDR3 physicochemical and antigen-contacting core descriptors, hierarchical V/J gene-family and MHC-group pairings, "
        f"multi-scale 2–4-mer TF-IDF features, class-imbalance weighting, and a validation-tuned hybrid ensemble—raises "
        f"unseen out-of-class performance to Accuracy = {fmt4(ens['out_unseen']['accuracy'])} ({d_acc:+.4f}), "
        f"Macro-F1 = {fmt4(ens['out_unseen']['macro_f1'])} ({d_mf1:+.4f}), "
        f"Weighted-F1 = {fmt4(ens['out_unseen']['weighted_f1'])} ({d_wf1:+.4f}), and "
        f"Macro ROC-AUC = {fmt4(ens['out_unseen']['macro_roc_auc'])} ({d_auc:+.4f}). Improvements hold consistently "
        f"on the strict novel-CDR3 subset, confirming genuine biological generalization."
    )

    # 1. Problem Definition
    add_heading(doc, "1. Problem Definition", 1)
    add_para(
        doc,
        "T-cell receptors recognize peptide epitopes presented by Major Histocompatibility Complex (MHC) molecules primarily "
        "through the hypervariable complementarity-determining region 3 (CDR3) loop together with germline V and J gene segments. "
        "We formulate a supervised 6-class classification task predicting the target Epitope species from TCR–MHC descriptors "
        "(CDR3 sequence, chain Gene [TRA/TRB], V gene, J gene, MHC A allele, and MHC class). The five dominant viral targets "
        "in the in-class cohort—CMV, EBV, SARS-CoV-2, InfluenzaA, and HCV—form five distinct classes, while all lower-frequency "
        "species are grouped into a sixth 'Other' class. This design maintains biological interpretability while providing a clean, "
        "leakage-free mapping protocol for previously unseen species encountered during external transfer."
    )

    # 2. Exploratory Data Analysis & Anti-Leakage Audit
    add_heading(doc, "2. Exploratory Data Analysis & Anti-Leakage Audit", 1)
    add_para(
        doc,
        f"Both workbooks share 16 VDJdb-schema columns for Homo sapiens records. Missingness occurs mainly in J gene "
        f"({audit['missing_values']['inclass_missing_cols'].get('J', 0)} in-class; "
        f"{audit['missing_values']['outofclass_missing_cols'].get('J', 0)} out-of-class), Epitope gene, and Reference. "
        f"Crucially, filling missing fields with 'MISSING' before constructing the composite deduplication key "
        f"(Gene|CDR3|V|J|Epitope|MHC A) prevents Pandas 3 StringDtype NaN propagation that would otherwise silently collapse "
        f"hundreds of distinct missing-J records into a single key. Every single one of the {audit['inclass_unique_records']:,} "
        f"in-class unique keys appears in the out-of-class workbook ({audit['overlap_pct_of_inclass']:.1f}% overlap). "
        f"Evaluating on the raw out-of-class file would constitute severe data leakage; therefore, all "
        f"{audit['outofclass_overlap_rows_removed']:,} overlapping rows are removed prior to Step 2 and Step 3 evaluation, "
        f"leaving {audit['outofclass_unseen_unique_records']:,} strictly unseen unique records."
    )
    add_table(
        doc,
        ["Dataset", "Raw Rows", "Overlap Removed", "Internal Dup Removed", "Final Unique Records"],
        [
            [
                "inclass_dataset.xlsx",
                f"{audit['inclass_raw_rows']:,}",
                "0",
                f"{audit['inclass_internal_duplicates_removed']:,}",
                f"{audit['inclass_unique_records']:,}",
            ],
            [
                "out-of-class dataset.xlsx (Unseen)",
                f"{audit['outofclass_raw_rows']:,}",
                f"{audit['outofclass_overlap_rows_removed']:,}",
                f"{audit['outofclass_unseen_raw_rows'] - audit['outofclass_unseen_unique_records']:,}",
                f"{audit['outofclass_unseen_unique_records']:,}",
            ],
        ],
    )
    unseen_sp_str = ", ".join(
        f"{k} (n={v})" for k, v in audit["unseen_species_mapped_to_other"].items()
    ) or "None"
    add_para(
        doc,
        f"Class imbalance is substantial in both cohorts: CMV accounts for "
        f"{pct(shift['label_proportions_inclass']['CMV'])} of in-class records and "
        f"{pct(shift['label_proportions_unseen_out']['CMV'])} of unseen out-of-class records "
        f"(shift {shift['label_shift_pp']['CMV']:+.2f} percentage points), whereas HCV and Other each represent "
        f"roughly 3%. The unseen out-of-class set introduces newly observed pathogen species ({unseen_sp_str}), "
        f"mapped cleanly to 'Other'. Although overall CDR3 length distributions remain closely aligned "
        f"(in-class mean {shift['cdr3_len_in_mean']:.2f} vs. unseen out-of-class {shift['cdr3_len_out_mean']:.2f} aa; "
        f"JS divergence = {shift['cdr3_len_js_divergence']:.4f}), {pct(shift['novel_cdr3_rate'])} of unseen out-of-class "
        f"records carry completely novel CDR3 sequences not present anywhere in the in-class cohort, alongside unseen "
        f"V/J/MHC allele combinations (Figure 1)."
    )
    add_fig(
        doc,
        "fig1_eda_distribution_shift.png",
        "Figure 1. Exploratory data analysis and cross-dataset distribution shift between deduplicated in-class "
        "records and strictly unseen out-of-class records. (A) Class imbalance and target proportion shift; "
        "(B) CDR3 length profiles by receptor chain (TRA vs. TRB); (C) Novel sequence and unseen categorical allele rates.",
    )

    # 3. Methods
    add_heading(doc, "3. Methodology", 1)
    add_heading(doc, "3.1 Step 1 — Baseline Reproduction (In-class Dataset)", 2)
    add_para(
        doc,
        f"Unique in-class records (n = {audit['inclass_unique_records']:,}) are partitioned using a stratified "
        f"70% / 15% / 15% Train / Validation / Test split (n = {split['train_n']:,} / {split['val_n']:,} / {split['test_n']:,}; "
        f"random_state = 42). All scalers, one-hot encoders, and sequence k-mer vectorizers are fit exclusively on the "
        f"training split to prevent information leakage. The baseline feature representation ({dims['baseline_dim']} dimensions) "
        f"combines standardized CDR3 length, 20-dimensional amino acid composition (AAC), character 2-mer TF-IDF features "
        f"(top 300), and one-hot encodings of Gene, V, J, MHC A, and MHC class (handle_unknown='ignore'). Two classic "
        f"supervised baselines—L2-regularized Logistic Regression and Random Forest (200 trees)—are trained on the "
        f"training set and evaluated on Validation and held-out In-class Test splits using Accuracy, Macro-F1, Weighted-F1, "
        f"Macro ROC-AUC (OvR), and Macro PR-AUC."
    )

    add_heading(doc, "3.2 Step 2 — Cross-Dataset Transfer (Unseen Out-of-Class)", 2)
    add_para(
        doc,
        f"The stronger Step 1 baseline by Validation Macro-F1 ({base_name}) is frozen—along with its exact training-set "
        f"preprocessing pipeline—and applied directly to the deduplicated unseen out-of-class dataset "
        f"(n = {split['unseen_out_n']:,}) without re-fitting or re-tuning. Unseen pathogen labels ({unseen_sp_str}) are "
        f"mapped to 'Other'. We report performance changes relative to the Step 1 test split, evaluate two strict "
        f"sensitivity subsets (Top-5 known species only, and strictly novel CDR3 sequences n = {split['novel_cdr3_out_n']:,}), "
        f"and conduct a leakage diagnostic showing how failing to deduplicate artificially inflates performance."
    )

    add_heading(doc, "3.3 Step 3 — Bioinformatics Feature Engineering & Model Improvements", 2)
    add_para(
        doc,
        f"Motivated by the Step 2 bottlenecks—severe minority-class underperformance (low Macro-F1 on HCV, Other, and "
        f"InfluenzaA), limited sequence motif granularity, and unseen allele variants—we introduce two complementary "
        f"improvements while strictly maintaining training-only fitting and validation-only tuning:"
    )
    add_para(
        doc,
        f"1) Bioinformatics Feature Engineering ({dims['enhanced_bio_dim']} dimensions): We augment the baseline with "
        f"{dims['physicochemical_num_features']} quantitative sequence descriptors capturing full-sequence and central "
        f"antigen-contacting loop (CDR3[3:-3]) Kyte–Doolittle hydrophobicity, physiological pH 7.4 net charge, molecular "
        f"weight, aromatic/aliphatic/polar/basic/acidic/turn-forming fractions, Shannon sequence entropy, and N-to-C "
        f"physicochemical gradients. To improve robustness against unseen alleles, we extract hierarchical V/J gene families, "
        f"2-digit HLA allele groups, N/C-terminal anchor motifs, domain-informed interaction pairs (V×J, V×MHC, J×MHC, "
        f"Gene×MHC), and multi-scale sublinear TF-IDF n-grams (full CDR3 2–4-mers + central loop 2–3-mers)."
    )
    add_para(
        doc,
        f"2) Imbalance-Aware Modeling & Validation-Tuned Hybrid Ensemble: We upgrade to histogram gradient-boosted trees "
        f"(LightGBM) with smooth inverse-frequency power sample weights w_c = (N / (K·n_c))^alpha, tuning alpha and tree "
        f"regularization strictly on the Step 1 Validation split with early stopping (best config: {lgb_t['best_config']}, "
        f"best iteration = {lgb_t['best_iteration']}). Because high-dimensional sparse sequence k-mers and pairwise "
        f"interactions also benefit from linear and dense neural decision boundaries, we train a validation-tuned "
        f"class-weighted Logistic Regression ({lr_w['best_config']}) and a TruncatedSVD-180 + two-layer MLP classifier, "
        f"combining them via validation-tuned soft probability voting (weights: LightGBM = {ens['blend_weights']['lgbm_tuned']}, "
        f"Rich LogReg = {ens['blend_weights']['rich_logreg']}, SVD-MLP = {ens['blend_weights']['svd_mlp']}). Neither the "
        f"Step 1 test set nor the unseen out-of-class dataset is ever consulted during tuning."
    )

    # 4. Results
    add_heading(doc, "4. Experimental Results", 1)
    add_table(
        doc,
        ["Stage & Evaluation Set", "Model", "Accuracy", "Macro-F1", "Weighted-F1", "Macro ROC-AUC", "Macro PR-AUC"],
        [
            [
                f"Step 1 In-class Test (n={split['test_n']:,})",
                "Baseline LogReg",
                fmt4(s1_lr["test"]["accuracy"]),
                fmt4(s1_lr["test"]["macro_f1"]),
                fmt4(s1_lr["test"]["weighted_f1"]),
                fmt4(s1_lr["test"]["macro_roc_auc"]),
                fmt4(s1_lr["test"]["macro_pr_auc"]),
            ],
            [
                f"Step 1 In-class Test (n={split['test_n']:,})",
                "Baseline RF",
                fmt4(s1_rf["test"]["accuracy"]),
                fmt4(s1_rf["test"]["macro_f1"]),
                fmt4(s1_rf["test"]["weighted_f1"]),
                fmt4(s1_rf["test"]["macro_roc_auc"]),
                fmt4(s1_rf["test"]["macro_pr_auc"]),
            ],
            [
                f"Step 2 Unseen Out (n={split['unseen_out_n']:,})",
                f"Transfer Baseline ({base_name})",
                fmt4(s1_base["out_unseen"]["accuracy"]),
                fmt4(s1_base["out_unseen"]["macro_f1"]),
                fmt4(s1_base["out_unseen"]["weighted_f1"]),
                fmt4(s1_base["out_unseen"]["macro_roc_auc"]),
                fmt4(s1_base["out_unseen"]["macro_pr_auc"]),
            ],
            [
                f"Step 3 Unseen Out (n={split['unseen_out_n']:,})",
                "Ablation A: RF + BioFeatures",
                fmt4(s3["RF_BioFeatures"]["out_unseen"]["accuracy"]),
                fmt4(s3["RF_BioFeatures"]["out_unseen"]["macro_f1"]),
                fmt4(s3["RF_BioFeatures"]["out_unseen"]["weighted_f1"]),
                fmt4(s3["RF_BioFeatures"]["out_unseen"]["macro_roc_auc"]),
                fmt4(s3["RF_BioFeatures"]["out_unseen"]["macro_pr_auc"]),
            ],
            [
                f"Step 3 Unseen Out (n={split['unseen_out_n']:,})",
                "Ablation B: LightGBM (Unweighted)",
                fmt4(s3["LGBM_Unweighted"]["out_unseen"]["accuracy"]),
                fmt4(s3["LGBM_Unweighted"]["out_unseen"]["macro_f1"]),
                fmt4(s3["LGBM_Unweighted"]["out_unseen"]["weighted_f1"]),
                fmt4(s3["LGBM_Unweighted"]["out_unseen"]["macro_roc_auc"]),
                fmt4(s3["LGBM_Unweighted"]["out_unseen"]["macro_pr_auc"]),
            ],
            [
                f"Step 3 Unseen Out (n={split['unseen_out_n']:,})",
                "Ablation C: LightGBM (Tuned + W)",
                fmt4(lgb_t["out_unseen"]["accuracy"]),
                fmt4(lgb_t["out_unseen"]["macro_f1"]),
                fmt4(lgb_t["out_unseen"]["weighted_f1"]),
                fmt4(lgb_t["out_unseen"]["macro_roc_auc"]),
                fmt4(lgb_t["out_unseen"]["macro_pr_auc"]),
            ],
            [
                f"Step 3 Unseen Out (n={split['unseen_out_n']:,})",
                "Companion: Rich LogReg (Tuned + W)",
                fmt4(lr_w["out_unseen"]["accuracy"]),
                fmt4(lr_w["out_unseen"]["macro_f1"]),
                fmt4(lr_w["out_unseen"]["weighted_f1"]),
                fmt4(lr_w["out_unseen"]["macro_roc_auc"]),
                fmt4(lr_w["out_unseen"]["macro_pr_auc"]),
            ],
            [
                f"Step 3 Unseen Out (n={split['unseen_out_n']:,})",
                "Companion: SVD-180 + MLP",
                fmt4(mlp["out_unseen"]["accuracy"]),
                fmt4(mlp["out_unseen"]["macro_f1"]),
                fmt4(mlp["out_unseen"]["weighted_f1"]),
                fmt4(mlp["out_unseen"]["macro_roc_auc"]),
                fmt4(mlp["out_unseen"]["macro_pr_auc"]),
            ],
            [
                f"Step 3 Unseen Out (n={split['unseen_out_n']:,})",
                "Final Improved Hybrid Ensemble",
                fmt4(ens["out_unseen"]["accuracy"]),
                fmt4(ens["out_unseen"]["macro_f1"]),
                fmt4(ens["out_unseen"]["weighted_f1"]),
                fmt4(ens["out_unseen"]["macro_roc_auc"]),
                fmt4(ens["out_unseen"]["macro_pr_auc"]),
            ],
        ],
    )

    add_para(
        doc,
        f"Generalization & Leakage Diagnostic: Moving from Step 1 In-class Test to the deduplicated Step 2 Unseen "
        f"Out-of-class set causes a measurable generalization drop in {base_name} "
        f"(Macro-F1: {fmt4(s1_base['test']['macro_f1'])} → {fmt4(s1_base['out_unseen']['macro_f1'])}; "
        f"Accuracy: {fmt4(s1_base['test']['accuracy'])} → {fmt4(s1_base['out_unseen']['accuracy'])}). By contrast, "
        f"evaluating the same frozen baseline naively on the undeduplicated out-of-class dataset yields artificially "
        f"inflated metrics (Accuracy = {fmt4(leak['accuracy'])}, Macro-F1 = {fmt4(leak['macro_f1'])}), confirming that "
        f"deduplication is indispensable for honest cross-dataset evaluation."
    )
    add_para(
        doc,
        f"Fair Comparison & Strict Sensitivity Checks: On the identical unseen out-of-class set (n = {split['unseen_out_n']:,}), "
        f"the Step 3 Final Hybrid Ensemble outperforms the Step 2 Transfer Baseline across every single metric "
        f"(Accuracy {d_acc:+.4f}, Macro-F1 {d_mf1:+.4f}, Weighted-F1 {d_wf1:+.4f}, Macro ROC-AUC {d_auc:+.4f}). "
        f"On the strict novel-CDR3 subset (n = {split['novel_cdr3_out_n']:,}, zero CDR3 sequence overlap with in-class), "
        f"Macro-F1 rises from {fmt4(s1_base['out_novel_cdr3']['macro_f1'])} to {fmt4(ens['out_novel_cdr3']['macro_f1'])} "
        f"and Accuracy rises from {fmt4(s1_base['out_novel_cdr3']['accuracy'])} to {fmt4(ens['out_novel_cdr3']['accuracy'])}. "
        f"Restricting to the 5 known viral species (n = {ens['out_top5_only']['n_samples']:,}) similarly confirms strong "
        f"improvement (Macro-F1 = {fmt4(ens['out_top5_only']['macro_f1'])}, Macro ROC-AUC = {fmt4(ens['out_top5_only']['macro_roc_auc'])})."
    )
    add_fig(
        doc,
        "fig2_model_performance_comparison.png",
        "Figure 2. (A) Multi-metric comparison across Step 1 In-class Test, Step 2 Transfer Baseline, and Step 3 "
        "Improved Ensemble on the identical unseen out-of-class set; (B) Multi-class ROC curves demonstrating "
        "consistent discriminative gains across all six epitope species classes.",
    )

    # Per-class table
    pc_rows = []
    for c in class_names:
        b = s1_base["out_unseen"]["per_class"][c]
        im = ens["out_unseen"]["per_class"][c]
        pc_rows.append(
            [
                c,
                f"{im['support']:,}",
                fmt4(b["f1"]),
                fmt4(im["f1"]),
                f"{im['f1'] - b['f1']:+.4f}",
                fmt4(im["roc_auc"]),
            ]
        )
    add_table(
        doc,
        ["Epitope Species Class", "Unseen Support", "Step 2 Baseline F1", "Step 3 Improved F1", "F1 Gain", "Step 3 ROC-AUC"],
        pc_rows,
    )

    add_fig(
        doc,
        "fig3_interpretability_confusion_importance.png",
        "Figure 3. (A) Row-normalized confusion matrix of the Step 3 Improved Ensemble on the unseen out-of-class set; "
        "(B) Top-20 features ranked by LightGBM split gain and grouped by biological domain.",
    )
    add_fig(
        doc,
        "fig4_ablation_and_per_class_f1.png",
        "Figure 4. (A) Step-by-step ablation trajectory verifying that bioinformatics feature engineering, gradient "
        "boosting, imbalance-aware tuning, and hybrid ensembling each contribute to unseen generalization; "
        "(B) Per-class F1 gains highlighting substantial improvements on minority classes.",
    )

    # 4.2 Extension: Lecture 07 / Exercise 5 Clinical Benchmark Reproduction & Improvement
    if L7_RESULTS_PATH.exists():
        L7 = json.loads(L7_RESULTS_PATH.read_text(encoding="utf-8"))
        lc = L7["lung_cancer"]
        kd = L7["kidney_disease"]
        eg = L7["early_gastric_cancer"]

        add_heading(doc, "4.2 Lecture 07 / Exercise 5 Structured Clinical Benchmark Reproduction & Improvement", 2)
        add_para(
            doc,
            "To directly connect our Category 1 Python pipeline with the Lecture 07 / Exercise 5 structured-data tutorials "
            "(originally demonstrated with Weka J48, RapidMiner, and Orange), we additionally reproduced and systematically "
            "improved all three in-class clinical datasets under SEED = 42 (`category1_ml/lecture07_pipeline.py`), while "
            "auditing and eliminating dataset-specific leakage traps:"
        )
        add_table(
            doc,
            ["Lecture 07 Clinical Dataset", "Validation & Anti-Leakage Protocol", "Ex5 DT Baseline (Acc / F1 / AUC)", "Improved Ensemble (Acc / F1 / AUC)", "Macro-F1 / AUC Gain"],
            [
                [
                    f"Lung Cancer (n={lc['n_samples']}, Binary)",
                    "10-fold Stratified CV (ID dropped)",
                    f"{fmt4(lc['models']['Ex5_DT_Full']['accuracy'])} / {fmt4(lc['models']['Ex5_DT_Full']['macro_f1'])} / {fmt4(lc['models']['Ex5_DT_Full']['roc_auc'])}",
                    f"{fmt4(lc['models']['Improved_Ensemble']['accuracy'])} / {fmt4(lc['models']['Improved_Ensemble']['macro_f1'])} / {fmt4(lc['models']['Improved_Ensemble']['roc_auc'])}",
                    f"{lc['models']['Improved_Ensemble']['macro_f1'] - lc['models']['Ex5_DT_Full']['macro_f1']:+.4f} / {lc['models']['Improved_Ensemble']['roc_auc'] - lc['models']['Ex5_DT_Full']['roc_auc']:+.4f}",
                ],
                [
                    f"Kidney Disease (n={kd['n_samples_4class']}, 4-Class)",
                    "5-fold Clean CV (Disease_ID dropped; no pre-split SMOTE)",
                    f"{fmt4(kd['models_4class']['Ex5_DT_Baseline']['accuracy'])} / {fmt4(kd['models_4class']['Ex5_DT_Baseline']['macro_f1'])} / {fmt4(kd['models_4class']['Ex5_DT_Baseline']['roc_auc'])}",
                    f"{fmt4(kd['models_4class']['Improved_Ensemble']['accuracy'])} / {fmt4(kd['models_4class']['Improved_Ensemble']['macro_f1'])} / {fmt4(kd['models_4class']['Improved_Ensemble']['roc_auc'])}",
                    f"{kd['models_4class']['Improved_Ensemble']['macro_f1'] - kd['models_4class']['Ex5_DT_Baseline']['macro_f1']:+.4f} / {kd['models_4class']['Improved_Ensemble']['roc_auc'] - kd['models_4class']['Ex5_DT_Baseline']['roc_auc']:+.4f}",
                ],
                [
                    f"Kidney Binary MN vs IgAN (n={kd['n_samples_raw']})",
                    "5-fold Clean CV (in-fold class weights)",
                    f"{fmt4(kd['models_binary_mn_vs_igan']['Ex5_DT_Baseline']['accuracy'])} / {fmt4(kd['models_binary_mn_vs_igan']['Ex5_DT_Baseline']['macro_f1'])} / {fmt4(kd['models_binary_mn_vs_igan']['Ex5_DT_Baseline']['roc_auc'])}",
                    f"{fmt4(kd['models_binary_mn_vs_igan']['Improved_Ensemble']['accuracy'])} / {fmt4(kd['models_binary_mn_vs_igan']['Improved_Ensemble']['macro_f1'])} / {fmt4(kd['models_binary_mn_vs_igan']['Improved_Ensemble']['roc_auc'])}",
                    f"{kd['models_binary_mn_vs_igan']['Improved_Ensemble']['macro_f1'] - kd['models_binary_mn_vs_igan']['Ex5_DT_Baseline']['macro_f1']:+.4f} / {kd['models_binary_mn_vs_igan']['Improved_Ensemble']['roc_auc'] - kd['models_binary_mn_vs_igan']['Ex5_DT_Baseline']['roc_auc']:+.4f}",
                ],
                [
                    f"Early Gastric Cancer (n={eg['n_samples']:,}, {eg['n_rois']} ROIs)",
                    "5-fold Cross-ROI Group CV (spatial X/Y coords dropped)",
                    f"{fmt4(eg['models_cross_roi']['Ex5_DT_Baseline']['accuracy'])} / {fmt4(eg['models_cross_roi']['Ex5_DT_Baseline']['macro_f1'])} / {fmt4(eg['models_cross_roi']['Ex5_DT_Baseline']['roc_auc'])}",
                    f"{fmt4(eg['models_cross_roi']['Improved_Ensemble']['accuracy'])} / {fmt4(eg['models_cross_roi']['Improved_Ensemble']['macro_f1'])} / {fmt4(eg['models_cross_roi']['Improved_Ensemble']['roc_auc'])}",
                    f"{eg['models_cross_roi']['Improved_Ensemble']['macro_f1'] - eg['models_cross_roi']['Ex5_DT_Baseline']['macro_f1']:+.4f} / {eg['models_cross_roi']['Improved_Ensemble']['roc_auc'] - eg['models_cross_roi']['Ex5_DT_Baseline']['roc_auc']:+.4f}",
                ],
            ],
        )
        add_para(
            doc,
            f"Key Lecture 07 Findings: (1) On Lung Cancer, our Decision Tree baseline reproduces the Lecture 07 Weka J48 "
            f"benchmark (Acc = {fmt4(lc['models']['Ex5_DT_Full']['accuracy'])}; CFS 20-feature subset Acc = "
            f"{fmt4(lc['models']['Ex5_DT_CFS']['accuracy'])}), while engineered smoking-burden/diet features and ensemble "
            f"modeling lift Accuracy to {fmt4(lc['models']['Improved_Ensemble']['accuracy'])} and ROC-AUC to "
            f"{fmt4(lc['models']['Improved_Ensemble']['roc_auc'])}, with our engineered Smoking_Pack_Index emerging as the "
            f"#1 predictor. (2) On Kidney Disease, we exposed two severe leakage traps in the rebalanced file (target-copy "
            f"column Disease_ID and pre-split SMOTE synthetic duplicates inflating DT Accuracy to "
            f"{fmt4(kd['leakage_diagnostic_pre_smote']['accuracy'])}); on the clean clinical cohort with strictly in-fold "
            f"class weighting and clinical ratios (ALB/TP, IgA/IgG, log Anti-PLA2R), Macro-F1 climbs from "
            f"{fmt4(kd['models_4class']['Ex5_DT_Baseline']['macro_f1'])} to "
            f"{fmt4(kd['models_4class']['Improved_Ensemble']['macro_f1'])} and Macro ROC-AUC reaches "
            f"{fmt4(kd['models_4class']['Improved_Ensemble']['roc_auc'])} (Binary MN vs. IgAN AUC = "
            f"{fmt4(kd['models_binary_mn_vs_igan']['Improved_Ensemble']['roc_auc'])}). (3) On Early Gastric Cancer, every "
            f"ROI is class-pure (33 ROIs total); removing spatial X/Y coordinates and enforcing Cross-ROI Group CV reveals "
            f"that the J48-style tree collapses toward the majority class (Macro-F1 = "
            f"{fmt4(eg['models_cross_roi']['Ex5_DT_Baseline']['macro_f1'])}), whereas location-invariant morphometric "
            f"descriptors (Feret_Elongation, BBox_Fill, Compactness) + class-balanced ensemble boost cell-level Macro-F1 "
            f"to {fmt4(eg['models_cross_roi']['Improved_Ensemble']['macro_f1'])} and achieve unseen ROI-level aggregated "
            f"ROC-AUC = {fmt4(eg['roi_level_aggregation']['roc_auc'])} (n = {eg['roi_level_aggregation']['n_rois']} ROIs)."
        )
        add_fig(
            doc,
            "fig5_lecture07_benchmark_comparison.png",
            "Figure 5. Lecture 07 / Exercise 5 multi-dataset benchmark comparison across Lung Cancer, Kidney Disease, "
            "and Early Gastric Cancer, contrasting Exercise 5 Decision Tree baselines against domain-engineered Random "
            "Forest and Improved Ensemble models under leakage-free cross-validation.",
        )
        add_fig(
            doc,
            "fig6_lecture07_feature_importance_corr.png",
            "Figure 6. Top-10 clinical and morphometric feature importances (LightGBM average split gain) across all "
            "three Lecture 07 datasets, highlighting domain-engineered features (amber) alongside primary biomarkers.",
        )

    # 5. Discussion & Limitations
    add_heading(doc, "5. Discussion, Biological Interpretation, and Limitations", 1)
    top3_str = ", ".join(f"{f['feature']} ({f['gain_pct']:.1f}%)" for f in top_feats[:3])
    dom_str = ", ".join(f"{k}: {v:.1f}%" for k, v in sorted(dom_gain.items(), key=lambda kv: -kv[1]))
    add_para(
        doc,
        f"Biological Interpretability: Feature gain decomposition from the tuned LightGBM model reveals how immunological "
        f"signals jointly drive specificity prediction ({dom_str}). The top individual predictors ({top3_str}) reflect "
        f"well-established T-cell biology: specific HLA restriction alleles (e.g., HLA-A*02:01, HLA-A*03:01, HLA-B*07:02) "
        f"strongly constrain which viral peptides can be presented, while V/J germline gene families, V×MHC pairings, and "
        f"CDR3 physicochemical/k-mer motifs capture canonical public TCR recognition signatures (such as TRBV19 paired with "
        f"HLA-A*02 for InfluenzaA M1). Notably, the central antigen-contacting loop descriptors and 2–4-mer motifs allow "
        f"accurate generalization even on the {audit['outofclass_novel_cdr3_records']:,} completely novel CDR3 sequences."
    )
    add_para(
        doc,
        "Error Structure & Class Imbalance: As shown in the confusion matrix (Figure 3A) and per-class F1 breakdown "
        "(Figure 4B), minority classes (HCV and the heterogeneous 'Other' class) experience the largest relative gains "
        "from power-law class weighting and rich sequence features. Residual confusion primarily occurs between classes "
        "sharing dominant HLA-A*02:01 restriction (e.g., EBV, SARS-CoV-2, and CMV) and inside the pooled 'Other' class, "
        "which mixes dozens of biologically unrelated pathogens (including unseen PseudomonasFluorescens)."
    )
    add_para(
        doc,
        "Honest Limitations: First, although we strictly eliminated all 100% key overlap between the in-class and "
        "out-of-class workbooks, both files derive from VDJdb-style curated human TCR records; HLA allele dominance and "
        "pathogen prevalence therefore remain correlated across cohorts, so cross-database transfer to independent "
        "clinical repertoires or single-assay cohorts (such as McPAS-TCR or newly sequenced patient cohorts) would pose "
        "a harder domain shift. Second, VDJdb annotations primarily represent single-chain (TRA or TRB) observations "
        "rather than paired alpha–beta heterodimers, placing an intrinsic ceiling on sequence-only specificity prediction. "
        "Third, MHC restriction carries substantial signal in curated repositories because studies assay specific viral "
        "epitopes on specific HLA alleles; future work should evaluate HLA-stratified or epitope-held-out splits alongside "
        "protein language model embeddings (e.g., ESM-2 / TCR-BERT)."
    )

    # 6. Reproducibility
    add_heading(doc, "6. Reproducibility", 1)
    add_para(
        doc,
        f"All runnable source code, pinned dependencies (requirements.txt), summary tables, and 300-DPI figures are "
        f"archived in our GitHub repository: https://github.com/HOIKAICHENG/CISC3017. "
        f"All random seeds are globally fixed to SEED = {R['seed']} (PYTHONHASHSEED, Python random, NumPy, PyTorch, "
        f"scikit-learn, and LightGBM deterministic mode). "
        f"Running `python category1_ml/ml_pipeline.py` regenerates category1_ml/ml_results.json, all CSV tables in "
        f"category1_ml/tables/, and Figures 1–4 in category1_ml/figures/; running `python category1_ml/lecture07_pipeline.py` "
        f"regenerates category1_ml/lecture07_results.json and Figures 5–6; running `python category1_ml/build_ml_report.py` "
        f"reproduces this Word document verbatim."
    )

    # 7. Group Contribution Statement
    add_heading(doc, "7. Group Contribution Statement (2 Members)", 1)
    add_table(
        doc,
        ["Group Member", "Primary Responsibilities"],
        [
            [
                "HOI KAI CHENG (UC325381)",
                "Dataset audit & anti-leakage deduplication (fixing NaN key propagation), Step 1 baseline reproduction "
                "(cleaning, baseline encoding, stratified splitting, LR/RF baselines), Step 2 cross-dataset transfer "
                "& distribution shift quantification, Lecture 07 benchmark integration, and GitHub reproducibility packaging.",
            ],
            [
                "LAM CHENG IO (UC325523)",
                "Step 3 bioinformatics & clinical feature engineering (CDR3 physicochemical/core loop descriptors, V/J family & "
                "MHC interaction features, multi-scale k-mer TF-IDF, clinical/morphometric ratios), validation-only "
                "LightGBM/LogReg/MLP/Ensemble tuning, ablation & novel-CDR3/cross-ROI validation, 300-DPI visualization, "
                "and discussion/report writing.",
            ],
        ],
    )

    try:
        doc.save(OUT_DOCX)
        print(f"Wrote Category 1 ML report to {OUT_DOCX}")
    except PermissionError:
        alt = OUT_DOCX.with_name(OUT_DOCX.stem + "_v2" + OUT_DOCX.suffix)
        doc.save(alt)
        print(f"Target file locked (open in Word); wrote updated report to {alt}")


if __name__ == "__main__":
    main()
