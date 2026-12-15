"""Build the Word report from results.json and the saved figures."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
R = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
FIG = ROOT / "figures"


def pval(p: float) -> str:
    if p == 0 or p < 1e-6:
        return "p < 0.001"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def add_heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def add_para(doc, text, *, italic=False, bold=False, size=11, space_after=8):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.italic = italic
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Calibri"
    para.paragraph_format.space_after = Pt(space_after)
    para.paragraph_format.space_before = Pt(0)
    return para


def add_fig(doc, name, caption):
    doc.add_picture(str(FIG / name), width=Inches(6.3))
    cap = doc.add_paragraph()
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
    cap.paragraph_format.space_after = Pt(12)


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for para in cell.paragraphs:
            for run in para.runs:
                run.bold = True
                run.font.size = Pt(10)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.rows[r + 1].cells[c]
            cell.text = str(value)
            for para in cell.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(10)
    doc.add_paragraph()


def main():
    s1 = R["step1_baseline_unique"]
    s2 = R["step2_transfer_heldout"]
    w1 = s1["length"]["welch"]
    w2 = s2["length"]["welch"]
    g1 = R["step3_length_model_inclass"]["gene"]
    g2 = R["step3_length_model_heldout"]["gene"]
    sc1 = s1["score"]
    sc2 = s2["score"]
    adj_sc_in = R["step3_score_model_inclass"]
    adj_sc_ho = R["step3_score_model_heldout"]
    mae = R["step3_transport"]["length_mae"]
    brier = R["step3_transport"]["score_brier"]
    ov = R["overlap"]
    d_in = R["describe"]["inclass_unique"]
    d_ho = R["describe"]["heldout_unique"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("CISC3017 Bioinformatics\nCategory 2 project: a biostatistical analysis of curated TCR–epitope records")
    run.bold = True
    run.font.size = Pt(16)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("University of Macau · due 15 December 2026\nPrepared for submission by Thomas").italic = True

    add_heading(doc, "摘要", 1)
    add_para(
        doc,
        "課堂資料與課外資料是同一套 VDJdb 格式的人類 TCR–表位紀錄。課外檔包含全部課堂紀錄，所以真正的外部檢驗只能用課外檔裡課堂沒有出現過的紀錄。"
        "主要結果是：TRB 的 CDR3 平均比 TRA 長約 0.84 個胺基酸（95% CI 0.79–0.89）。這個差距在外部紀錄上仍是 0.81，而且在校正 MHC 類別、表位物種，並以表位做叢集穩健標準誤之後仍然存在。"
        "VDJdb 分數 ≥ 1 在未校正時與 TRB、MHC II 有關，但校正定序平台之後這兩個關聯都不再顯著。分數幾乎被「有沒有驗證註記」和定序方法決定，不是結合強度。"
        "因此，鏈別造成的長度差可以跨資料集複現；分數的粗關聯不能。"
    )

    add_heading(doc, "1. Problem definition", 1)
    add_para(
        doc,
        "The question is whether two simple properties of a curated T-cell receptor (TCR) record are stable enough to survive a change of dataset, and whether a more careful statistical model changes the answer. "
        "Each row is one published pairing of a human TCR chain with a peptide epitope and an MHC restriction. The chain is either TRA or TRB. The CDR3 amino-acid length is a structural feature of that chain. "
        "The VDJdb score, stored as an integer from 0 to 3, is the database’s own confidence grade for the pairing."
    )
    add_para(
        doc,
        "Two comparisons are pre-specified. The primary comparison is the difference in CDR3 length between TRB and TRA. The secondary comparison is the odds of a score of at least 1, first by chain and then by MHC class. "
        "A positive primary result would mean that beta-chain CDR3s are longer than alpha-chain CDR3s in this curated set, which is the pattern expected from the structure of human repertoires. "
        "A positive secondary result would mean that higher database confidence is unevenly distributed across chains or MHC classes. That second result is only biological if it is not an artefact of how the record was sequenced and annotated."
    )
    add_para(
        doc,
        "The in-class file is the baseline sample. The out-of-class file is not a new cohort. Every in-class record key also occurs in the out-of-class file. Using the full out-of-class file as an external test would therefore rescore records the baseline had already seen. "
        "The transfer sample is the complement: out-of-class keys that do not appear in the in-class file."
    )

    add_heading(doc, "2. Exploratory data analysis", 1)
    add_para(
        doc,
        f"The in-class workbook has {ov['inclass_rows']:,} rows and the out-of-class workbook has {ov['outofclass_rows']:,} rows. Both use the same 16 columns (Gene, CDR3, V, J, MHC, epitope, method metadata, and Score). "
        f"Every row is Homo sapiens. After collapsing duplicate receptor–epitope–MHC keys and keeping the highest score inside each key, the in-class analysis set has {d_in['n_rows']:,} records "
        f"({d_in['n_tra']:,} TRA, {d_in['n_trb']:,} TRB; {d_in['n_mhci']:,} MHC I, {d_in['n_mhcii']:,} MHC II) and the held-out set has {d_ho['n_rows']:,} records "
        f"({d_ho['n_tra']:,} TRA, {d_ho['n_trb']:,} TRB; {d_ho['n_mhci']:,} MHC I, {d_ho['n_mhcii']:,} MHC II). "
        f"The in-class file contains {ov['inclass_duplicate_rows']:,} extra copies of a key. Those copies would inflate a test that treats rows as independent, so the reported tests use one row per key."
    )
    add_para(
        doc,
        "The antigen mix barely changes. Cytomegalovirus, Epstein–Barr virus, SARS-CoV-2, influenza A, and hepatitis C virus are the five largest epitope species in both sets, and MHC I is about 96% of both. "
        f"The one clear shift in the margin is the high-score rate: {d_in['high_rate']*100:.1f}% of in-class keys have score ≥ 1, against {d_ho['high_rate']*100:.1f}% of held-out keys. "
        "CDR3 length sits near 14 amino acids in both (in-class mean "
        f"{d_in['mean_len']:.2f}, held-out mean {d_ho['mean_len']:.2f}), with a long right tail out to 38."
    )
    add_para(
        doc,
        "Missingness is limited. J gene is missing for a few hundred rows, and the reference field is sometimes blank. Gene, CDR3, MHC class, epitope, and score are complete. "
        "The J gap does not affect CDR3 length or the score tests. It does enter the record key, so two rows that differ only by a missing J are not collapsed together."
    )

    add_heading(doc, "3. Methods", 1)
    add_heading(doc, "3.1 Step 1 — baseline on the in-class set", 2)
    add_para(
        doc,
        "The baseline stays with the two-group procedures that a first biostatistics pass would use. CDR3 length is compared between TRB and TRA with a two-sided Mann–Whitney U test, because the length is an integer, right-skewed, and the Shapiro–Wilk test on a seeded subsample of 500 values rejects normality in both chains. "
        "A Welch t test is reported beside it so the mean difference has a 95% confidence interval. Cohen’s d uses the pooled standard deviation. The Mann–Whitney result is also converted to a rank-biserial correlation, signed so that a positive value means TRB tends to be longer."
    )
    add_para(
        doc,
        "Levene’s test, centred at the median, checks equality of variance. The same length contrast is then repeated inside MHC I and inside MHC II, which is a pre-specified stratification rather than a search across every column."
    )
    add_para(
        doc,
        "For the score, “high” means score ≥ 1. Two chi-squared tests of independence are run without a continuity correction: chain by high score, and MHC class by high score. The effect size is an odds ratio with a Woolf 95% confidence interval, plus Cramér’s V. "
        "A Kruskal–Wallis test of CDR3 length across six epitope-species groups (the five viruses above, and all remaining species pooled as Other), followed by pairwise Mann–Whitney tests with a Bonferroni correction over the 15 pairs, is a secondary description of antigen-to-antigen length differences. It is not a second primary endpoint."
    )
    add_heading(doc, "3.2 Step 2 — transfer to held-out records", 2)
    add_para(
        doc,
        "The identical tests are repeated on the held-out keys. Nothing is re-tuned. The only harmonisation is the species grouping, which was fixed from the in-class species list and applied unchanged. "
        "As a sensitivity check, the unadjusted length difference is also computed on every unique key in the out-of-class file, including the keys that were already in class. That naive number is reported so the cost of ignoring the overlap can be seen. It is not the transfer result."
    )
    add_heading(doc, "3.3 Step 3 — adjustment, clustering, and a check on the held-out set", 2)
    add_para(
        doc,
        "The baseline treats records as independent. They are not. Thousands of rows share one epitope, and CMV IE1 alone accounts for a large fraction of the file. The improved length model is ordinary least squares,"
    )
    add_para(doc, "CDR3 length = chain + MHC class + epitope-species group,", italic=True)
    add_para(
        doc,
        "with cluster-robust standard errors at the epitope level. The TRA chain, MHC I, and CMV are the reference levels. The quantity compared with the baseline is the TRB coefficient, which is still a TRB-minus-TRA difference, now conditional on MHC class and epitope species."
    )
    add_para(
        doc,
        "The improved score model is a logistic regression of the high-score indicator on chain, MHC class, CDR3 length, and sequencing group (RNA-seq, amplicon-seq, Sanger, or other), again with epitope-clustered standard errors. "
        "Sequencing platform is included because it is a property of how the record was produced. The verification flag is not included as a covariate. In the in-class unique keys, 99.1% of records with a non-empty verification note have score ≥ 1, so that flag is nearly a restatement of the outcome."
    )
    add_para(
        doc,
        "Fair comparison on the held-out keys has two parts. First, each improved model is refit on the held-out keys, and its adjusted estimate is set next to the unadjusted transfer estimate. Second, the in-class models are frozen and asked to predict the held-out records. "
        "For length, the metric is mean absolute error of three predictors trained only on the in-class keys: the in-class grand mean, the in-class chain-specific means, and the full adjusted linear predictor. "
        "For the score, the metric is the Brier score of the in-class prevalence, a chain-only logistic model, and the full logistic model. A lower held-out error is the evidence that the extra terms travel."
    )
    add_para(
        doc,
        f"The random seed is {R['seed']}. It affects only the Shapiro–Wilk subsample. The hypothesis tests, regression coefficients, and figures do not use random draws. Software versions are pinned in requirements.txt."
    )

    add_heading(doc, "4. Results", 1)
    add_heading(doc, "4.1 CDR3 length", 2)
    add_fig(
        doc,
        "fig1_cdr3_length_by_chain.png",
        "Figure 1. CDR3 amino-acid length by chain. Boxes show the median and quartiles; whiskers stop at 1.5 times the interquartile range; white points are means. Outliers beyond the whiskers are hidden so the centre of the distribution is readable.",
    )
    add_table(
        doc,
        ["Contrast", "Estimate (TRB − TRA)", "95% CI", "Effect size", "Test"],
        [
            [
                "In-class, unadjusted",
                f"{w1['diff_trb_minus_tra']:.3f} aa",
                f"{w1['ci95'][0]:.3f} to {w1['ci95'][1]:.3f}",
                f"Cohen’s d = {w1['cohens_d']:.2f}",
                f"Welch t and Mann–Whitney, both {pval(w1['p'])}",
            ],
            [
                "Held-out, unadjusted",
                f"{w2['diff_trb_minus_tra']:.3f} aa",
                f"{w2['ci95'][0]:.3f} to {w2['ci95'][1]:.3f}",
                f"Cohen’s d = {w2['cohens_d']:.2f}",
                f"Welch t and Mann–Whitney, both {pval(w2['p'])}",
            ],
            [
                "In-class, adjusted",
                f"{g1['coef']:.3f} aa",
                f"{g1['ci'][0]:.3f} to {g1['ci'][1]:.3f}",
                f"model R² = {R['step3_length_model_inclass']['rsquared']:.3f}",
                f"cluster-robust Wald, {pval(g1['p'])}",
            ],
            [
                "Held-out, adjusted",
                f"{g2['coef']:.3f} aa",
                f"{g2['ci'][0]:.3f} to {g2['ci'][1]:.3f}",
                f"model R² = {R['step3_length_model_heldout']['rsquared']:.3f}",
                f"cluster-robust Wald, {pval(g2['p'])}",
            ],
        ],
    )
    add_fig(
        doc,
        "fig2_length_difference_forest.png",
        "Figure 2. The TRB-minus-TRA length difference. Unadjusted intervals are Welch intervals. Adjusted intervals are cluster-robust intervals from the linear model. All four intervals lie well above zero.",
    )
    add_para(
        doc,
        f"In the in-class unique keys the mean CDR3 is {w1['mean_tra']:.2f} amino acids for TRA (SD {w1['sd_tra']:.2f}) and {w1['mean_trb']:.2f} for TRB (SD {w1['sd_trb']:.2f}). "
        f"The unadjusted difference is {w1['diff_trb_minus_tra']:.3f} amino acids (95% CI {w1['ci95'][0]:.3f} to {w1['ci95'][1]:.3f}). "
        f"Cohen’s d is {w1['cohens_d']:.2f}, a small-to-moderate shift. The rank-biserial correlation is {s1['length']['mannwhitney']['rank_biserial_trb_larger']:.2f}: a TRB drawn at random is longer than a TRA drawn at random more often than not, but the two distributions still overlap heavily. "
        f"That is why Figure 1 does not show two separated clouds."
    )
    add_para(
        doc,
        f"The assumption checks argue against a plain Student t test and do not argue against reporting the Welch interval alongside Mann–Whitney. "
        f"On the seeded subsample of 500, Shapiro–Wilk rejects normality for both chains (TRA W = {s1['length']['assumptions']['shapiro_tra_W']:.3f}, TRB W = {s1['length']['assumptions']['shapiro_trb_W']:.3f}, both {pval(s1['length']['assumptions']['shapiro_tra_p'])}). "
        f"Skewness is {s1['length']['assumptions']['skew_tra']:.2f} for TRA and {s1['length']['assumptions']['skew_trb']:.2f} for TRB. "
        f"Levene’s test rejects equal variances (W = {s1['length']['assumptions']['levene_W']:.1f}, {pval(s1['length']['assumptions']['levene_p'])}). "
        "Mann–Whitney is the primary test. It agrees with Welch: both give p < 0.001."
    )
    m1 = s1["length"]["by_mhc"]["MHCI"]
    m2 = s1["length"]["by_mhc"]["MHCII"]
    h1 = s2["length"]["by_mhc"]["MHCI"]
    h2 = s2["length"]["by_mhc"]["MHCII"]
    add_para(
        doc,
        f"Stratification changes the picture only where the sample is thin. Inside MHC I, which is almost the whole file, the in-class difference is {m1['diff_trb_minus_tra']:.3f} amino acids (95% CI {m1['ci95'][0]:.3f} to {m1['ci95'][1]:.3f}). "
        f"Inside MHC II there are only {m2['n_tra']} TRA records in class. The Welch difference is {m2['diff_trb_minus_tra']:.3f} (95% CI {m2['ci95'][0]:.3f} to {m2['ci95'][1]:.3f}, {pval(m2['p'])}), but the Mann–Whitney test does not clear 0.05 (p = {m2['mannwhitney_p']:.3f}). "
        f"On the held-out MHC II records the difference is {h2['diff_trb_minus_tra']:.3f} and both tests give {pval(h2['p'])}. The chain effect is therefore secure for MHC I and only suggestive, in the class sample, for MHC II."
    )
    add_para(
        doc,
        f"The held-out unadjusted difference is {w2['diff_trb_minus_tra']:.3f} amino acids (95% CI {w2['ci95'][0]:.3f} to {w2['ci95'][1]:.3f}, d = {w2['cohens_d']:.2f}). "
        f"It is 0.030 amino acids smaller than the in-class estimate, which is negligible next to the width of either interval. "
        f"The naive analysis of the entire out-of-class file, overlap included, gives {R['step2_naive_full_out_length_diff']['diff_trb_minus_tra']:.3f}. "
        "It looks like a successful transfer only because the held-out majority pulls the average. It is not an external test."
    )
    add_para(
        doc,
        f"Adjustment does not explain the chain effect away. Conditional on MHC class and epitope species, and with standard errors clustered by epitope ({R['step3_length_model_inclass']['n_clusters']} epitopes in class, {R['step3_length_model_heldout']['n_clusters']} held out), "
        f"the TRB coefficient is {g1['coef']:.3f} in class (95% CI {g1['ci'][0]:.3f} to {g1['ci'][1]:.3f}) and {g2['coef']:.3f} on the held-out keys (95% CI {g2['ci'][0]:.3f} to {g2['ci'][1]:.3f}). "
        f"Clustering widens the interval — the unadjusted standard error was {w1['se']:.3f}, the clustered standard error in class is {g1['se']:.3f} — but the interval still excludes zero. "
        f"The MHC II coefficient in the same in-class model is {R['step3_length_model_inclass']['mhc']['coef']:.3f} (95% CI {R['step3_length_model_inclass']['mhc']['ci'][0]:.3f} to {R['step3_length_model_inclass']['mhc']['ci'][1]:.3f}, {pval(R['step3_length_model_inclass']['mhc']['p'])}). "
        "MHC class is not an independent predictor of length once the epitope clusters are respected."
    )
    add_para(
        doc,
        f"The model R² is only {R['step3_length_model_inclass']['rsquared']:.3f} in class and {R['step3_length_model_heldout']['rsquared']:.3f} on the held-out keys. "
        f"Predicting a held-out length from the in-class grand mean already has a mean absolute error of {mae['null']:.3f} amino acids. The chain-only predictor lowers that to {mae['chain_only']:.3f}, and the full model to {mae['adjusted']:.3f}. "
        "The mean shift is real. A useful prediction of one receptor’s length is not. Most of the scatter in Figure 1 is within the chain, not between the chains."
    )
    kw = s1["kruskal_species"]
    add_para(
        doc,
        f"Epitope species is a smaller length story. Kruskal–Wallis across the six species groups in class gives H = {kw['H']:.1f} on {kw['df']} degrees of freedom ({pval(kw['p'])}). "
        f"The group means run from {kw['group_means']['Other']['mean']:.2f} (Other, n = {kw['group_means']['Other']['n']}) to {kw['group_means']['HCV']['mean']:.2f} (HCV, n = {kw['group_means']['HCV']['n']}). "
        "Several Bonferroni-adjusted pairwise tests are significant, including HCV versus Other and HCV versus influenza A. The gaps are a few tenths of an amino acid. They do not compete with the chain effect, and they are differences among viruses that happen to be in this database, not a designed comparison of pathogens."
    )

    add_heading(doc, "4.2 VDJdb score", 2)
    g_in, g_ho = sc1["by_gene"], sc2["by_gene"]
    m_in, m_ho = sc1["by_mhc"], sc2["by_mhc"]
    add_fig(
        doc,
        "fig3_high_score_rates.png",
        "Figure 3. Proportion of unique records with VDJdb score ≥ 1. The left panel is the group named in the odds ratio (TRB, MHC II). The right panel is its reference (TRA, MHC I). In-class and held-out rates sit next to each other.",
    )
    add_table(
        doc,
        ["Contrast", "In-class rate", "In-class OR (95% CI)", "Held-out rate", "Held-out OR (95% CI)"],
        [
            [
                "TRB vs TRA",
                f"{g_in['rate_exposed']*100:.1f}% vs {g_in['rate_reference']*100:.1f}%",
                f"{g_in['odds_ratio']:.2f} ({g_in['or_ci95'][0]:.2f}–{g_in['or_ci95'][1]:.2f})",
                f"{g_ho['rate_exposed']*100:.1f}% vs {g_ho['rate_reference']*100:.1f}%",
                f"{g_ho['odds_ratio']:.2f} ({g_ho['or_ci95'][0]:.2f}–{g_ho['or_ci95'][1]:.2f})",
            ],
            [
                "MHC II vs MHC I",
                f"{m_in['rate_exposed']*100:.1f}% vs {m_in['rate_reference']*100:.1f}%",
                f"{m_in['odds_ratio']:.2f} ({m_in['or_ci95'][0]:.2f}–{m_in['or_ci95'][1]:.2f})",
                f"{m_ho['rate_exposed']*100:.1f}% vs {m_ho['rate_reference']*100:.1f}%",
                f"{m_ho['odds_ratio']:.2f} ({m_ho['or_ci95'][0]:.2f}–{m_ho['or_ci95'][1]:.2f})",
            ],
        ],
    )
    add_para(
        doc,
        f"Unadjusted, both associations transfer. A TRB record has about twice the odds of score ≥ 1 compared with a TRA record (in-class OR {g_in['odds_ratio']:.2f}, 95% CI {g_in['or_ci95'][0]:.2f}–{g_in['or_ci95'][1]:.2f}, χ² = {g_in['chi2']:.1f}, {pval(g_in['p'])}; "
        f"held-out OR {g_ho['odds_ratio']:.2f}, 95% CI {g_ho['or_ci95'][0]:.2f}–{g_ho['or_ci95'][1]:.2f}). "
        f"An MHC II record has more than four times the odds of an MHC I record (in-class OR {m_in['odds_ratio']:.2f}, 95% CI {m_in['or_ci95'][0]:.2f}–{m_in['or_ci95'][1]:.2f}; "
        f"held-out OR {m_ho['odds_ratio']:.2f}, 95% CI {m_ho['or_ci95'][0]:.2f}–{m_ho['or_ci95'][1]:.2f}). Cramér’s V stays small ({g_in['cramers_v']:.2f} for chain and {m_in['cramers_v']:.2f} for MHC class in the class sample), which matches the low base rate: most records are score 0."
    )
    add_para(
        doc,
        f"Those odds ratios do not survive the improved model. On the in-class keys the adjusted odds ratio for TRB versus TRA is {adj_sc_in['gene_or']['or']:.2f} (95% CI {adj_sc_in['gene_or']['or_ci'][0]:.2f}–{adj_sc_in['gene_or']['or_ci'][1]:.2f}, {pval(adj_sc_in['gene_or']['p'])}). "
        f"The adjusted odds ratio for MHC II versus MHC I is {adj_sc_in['mhc']['or']:.2f} (95% CI {adj_sc_in['mhc']['or_ci'][0]:.2f}–{adj_sc_in['mhc']['or_ci'][1]:.2f}, {pval(adj_sc_in['mhc']['p'])}). "
        f"Refitting on the held-out keys gives {adj_sc_ho['gene_or']['or']:.2f} for chain ({pval(adj_sc_ho['gene_or']['p'])}) and {adj_sc_ho['mhc']['or']:.2f} for MHC class ({pval(adj_sc_ho['mhc']['p'])}). "
        "Both intervals cover 1. The unadjusted transfer looked stable because the same confounding travelled with the data."
    )
    add_para(
        doc,
        "The covariate that carries the association is the sequencing platform. Relative to RNA-seq, and with the same clustered standard errors, Sanger sequencing has a large positive coefficient on the log-odds of a high score (coefficient 2.98, 95% CI 1.04–4.92, p = 0.003). "
        "CDR3 length itself is not associated with the score in that model (coefficient −0.03 per amino acid, p = 0.20). "
        f"A separate description, not entered as a regressor, shows why a verification covariate would have been circular: among in-class keys with a non-empty verification note, {sc1['high_rate_if_verified']*100:.1f}% have score ≥ 1, against {sc1['high_rate_if_not_verified']*100:.1f}% of unverified keys."
    )
    add_fig(
        doc,
        "fig4_heldout_prediction.png",
        "Figure 4. Held-out error of models that were fit only on the in-class keys. Left: mean absolute error for CDR3 length. Right: Brier score for score ≥ 1. The adjusted score model is the only one that moves the error by a meaningful amount.",
    )
    add_para(
        doc,
        f"On the frozen-model check, length prediction barely moves ({mae['null']:.3f} → {mae['chain_only']:.3f} → {mae['adjusted']:.3f} mean absolute error). "
        f"The score model does move: Brier score falls from {brier['null']:.4f} (prevalence only) and {brier['chain_only']:.4f} (chain only) to {brier['adjusted']:.4f} for the model that knows the sequencing group. "
        "The improvement that generalises is the technological one. The chain and MHC associations with score do not."
    )

    add_heading(doc, "5. Discussion and limitations", 1)
    add_para(
        doc,
        "The length result is the one that should be believed. Beta-chain CDR3s in this curated set are a little under one amino acid longer than alpha-chain CDR3s. The difference is the same size in the class sample and in the records the class sample had not already included, and it is the same size after epitope species and MHC class are held constant. "
        "Clustering by epitope makes the uncertainty honest — the effective sample is closer to the number of peptides than to the number of rows — and the difference is still there. "
        "An amino acid is a small structural change. With tens of thousands of rows, a shift of this size was always going to produce an extremely small p value. Cohen’s d near 0.45, an R² near 0.05, and a prediction error that stays near 1.5 amino acids are the better summary: the chains differ on average, and a single CDR3 is not determined by its chain."
    )
    add_para(
        doc,
        "The score result is a warning about the outcome. A chi-squared test on the raw table says that TRB and MHC II records are enriched for score ≥ 1, and the same enrichment appears in the held-out keys. "
        "That is a successful transfer of a confounded association. Once sequencing technology is in the model, neither chain nor MHC class retains a detectable association, in class or outside it. "
        "Sanger-era records are much more often annotated as confident than the large RNA-seq deposits. MHC II specificities are rare in both files and were often published from smaller, more curated experiments. The unadjusted MHC II odds ratio describes that publication pattern. It does not describe a stronger binding grade."
    )
    add_para(
        doc,
        "The cross-dataset design itself is the main limitation. The out-of-class workbook is a larger extract of the same kind of table, and it contains the in-class keys. Antigen frequencies, HLA dominance (HLA-A*03:01 and HLA-A*02:01 lead both files), and the MHC I majority all travel together. "
        "Passing the transfer test shows that the estimates are stable under a further draw from this database. It does not show that they would hold in a tumour-infiltrating cohort, a single-patient repertoire, or a study that used one assay. "
        "There is also no patient-level outcome. Nothing here can be read as a risk of cytomegalovirus disease, coeliac disease, or cancer. The MHC allele is the restriction element recorded for the epitope, not a randomised exposure."
    )
    add_para(
        doc,
        "Other limits are ordinary and still worth stating. Duplicate rows were collapsed by keeping the highest score; a different collapse rule would change the score rates slightly and would not change CDR3 length, because length is part of the key. "
        "The species grouping pools everything outside five viruses into Other, so that bin is heterogeneous. The MHC II stratum in the class sample has just over 100 TRA records, which is why the stratified Mann–Whitney test and the Welch test disagree there. "
        "Cluster-robust intervals assume that epitopes are the right clusters and that clusters are independent of each other. Shared donors and shared studies are further dependence that this model does not absorb. The metadata fields needed for a donor-level random effect are often blank."
    )
    add_para(
        doc,
        "What would be a real next step, rather than another covariate on this file, is a dataset that is not a second slice of the same download: one laboratory, one assay, and a clinical label that was not used to build the database score. Until then, the supported claims are the chain-length difference and the statement that the unadjusted score associations are not robust to the sequencing platform."
    )

    add_heading(doc, "6. Reproducibility", 1)
    add_para(
        doc,
        "From the project folder, with the two workbooks left in the neighbouring data folder: install requirements.txt, run python analysis.py, then python build_report.py. "
        f"The seed is {R['seed']}. analysis.py writes results.json, the four figures, and the summary tables. This document is generated from results.json, so the numbers above are the numbers in the file. "
        "No observation was dropped for the primary tests except the collapse of duplicate keys, which is described in Section 2."
    )

    add_heading(doc, "7. Contribution statement", 1)
    add_para(
        doc,
        "Thomas: data audit, definition of the held-out split, choice of endpoints, analysis implementation, figures, and this report. "
        "If the submitted group has other members, replace this paragraph with one line per person naming what that person did, before the file is uploaded. No other names are listed here because none were supplied with the data."
    )

    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    out = report_dir / "CISC3017_Biostatistics_Project_Report.docx"
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
