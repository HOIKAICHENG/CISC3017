"""CISC3017 Category 2 biostatistics project.

Baseline on the in-class VDJdb-style table, transfer to out-of-class records
that are not already in the in-class table, then an adjusted model checked
on those held-out records.

Run from this folder:
    python analysis.py
    python build_report.py
"""

from __future__ import annotations

import json
import random  # [FIXED] Import random to fix all global random seeds
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

# [FIXED] Unified random seed to 42 across Python random and NumPy
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).resolve().parent
# [FIXED] Updated DATA directory to the shared data/ folder at repository root
DATA = ROOT.parent / "data"
IN_PATH = DATA / "inclass_dataset.xlsx"
OUT_PATH = DATA / "out-of-class dataset.xlsx"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

SPECIES_KEEP = ["CMV", "EBV", "SARS-CoV-2", "InfluenzaA", "HCV"]
TRA_COLOR = "#1b4f72"
TRB_COLOR = "#b9770e"


def grab(raw, key: str) -> str:
    try:
        value = json.loads(raw).get(key, "")
    except (TypeError, json.JSONDecodeError):
        return ""
    return "" if value is None else str(value)


def seq_group(value: str) -> str:
    if value in {"rna-seq", "amplicon-seq", "sanger"}:
        return value
    return "other"


def species_group(value: str) -> str:
    return value if value in SPECIES_KEEP else "Other"


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Sheet1")
    # [FIXED] Normalize CDR3 string before measuring length
    df["CDR3"] = df["CDR3"].fillna("").astype(str).str.strip().str.upper()
    df["cdr3_len"] = df["CDR3"].str.len()
    df["high"] = (df["Score"] >= 1).astype(int)
    df["sequencing"] = df["Method"].map(lambda s: grab(s, "sequencing"))
    df["verification"] = df["Method"].map(lambda s: grab(s, "verification"))
    df["seq_group"] = df["sequencing"].map(seq_group)
    df["species_group"] = df["Epitope species"].fillna("Other").astype(str).str.strip().map(species_group)
    df["verified"] = df["verification"].str.strip().ne("").astype(int)
    # [FIXED] Fill NaN before concatenating record_key to prevent NaN key collapse & unseen row loss
    key_cols = ["Gene", "CDR3", "V", "J", "Epitope", "MHC A"]
    key_parts = [df[c].fillna("MISSING").astype(str).str.strip() for c in key_cols]
    df["record_key"] = (
        key_parts[0]
        + "|"
        + key_parts[1]
        + "|"
        + key_parts[2]
        + "|"
        + key_parts[3]
        + "|"
        + key_parts[4]
        + "|"
        + key_parts[5]
    )
    df["epitope_id"] = df["Epitope"].fillna("MISSING").astype(str).str.strip()
    return df


def collapse(df: pd.DataFrame) -> pd.DataFrame:
    """One row per TCR-epitope-MHC key. Score becomes the maximum in the key."""
    base = (
        df.sort_values("Score", ascending=False)
        .drop_duplicates("record_key", keep="first")
        .copy()
    )
    base["high"] = (base["Score"] >= 1).astype(int)
    return base.reset_index(drop=True)


def mean_diff_welch(x: np.ndarray, y: np.ndarray) -> dict:
    """Difference mean(x) - mean(y), Welch CI and test. x is TRB, y is TRA."""
    nx, ny = len(x), len(y)
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    diff = mx - my
    se = np.sqrt(vx / nx + vy / ny)
    df_w = (vx / nx + vy / ny) ** 2 / (
        (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    )
    t_stat = diff / se
    p = float(2 * stats.t.sf(abs(t_stat), df_w))
    tcrit = float(stats.t.ppf(0.975, df_w))
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    d = diff / pooled
    return {
        "n_trb": nx,
        "n_tra": ny,
        "mean_trb": mx,
        "mean_tra": my,
        "sd_trb": float(np.sqrt(vx)),
        "sd_tra": float(np.sqrt(vy)),
        "diff_trb_minus_tra": diff,
        "se": float(se),
        "df": float(df_w),
        "t": float(t_stat),
        "p": p,
        "ci95": [diff - tcrit * se, diff + tcrit * se],
        "cohens_d": float(d),
    }


def mann_whitney(trb: np.ndarray, tra: np.ndarray) -> dict:
    res = stats.mannwhitneyu(trb, tra, alternative="two-sided")
    n1, n2 = len(trb), len(tra)
    # Positive when TRB tends to be larger than TRA.
    r_rb = (2 * res.statistic) / (n1 * n2) - 1
    return {
        "U_trb": float(res.statistic),
        "p": float(res.pvalue),
        "rank_biserial_trb_larger": float(r_rb),
    }


def chi_or(df: pd.DataFrame, row: str, positive: str) -> dict:
    """2x2 of high score versus a binary factor. positive is the exposed level."""
    tab = pd.crosstab(df[row] == positive, df["high"])
    # rows: False, True for the factor; columns 0, 1 for high. Reindex to be safe.
    tab = tab.reindex(index=[False, True], columns=[0, 1], fill_value=0)
    chi = stats.chi2_contingency(tab.to_numpy(), correction=False)
    a = int(tab.loc[True, 1])  # exposed and high
    b = int(tab.loc[True, 0])
    c = int(tab.loc[False, 1])
    d = int(tab.loc[False, 0])
    # Haldane-Anscombe if any zero, which is not expected.
    aa, bb, cc, dd = a, b, c, d
    if min(a, b, c, d) == 0:
        aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = np.log((aa / bb) / (cc / dd))
    se = np.sqrt(1 / aa + 1 / bb + 1 / cc + 1 / dd)
    or_ = float(np.exp(log_or))
    ci = [float(np.exp(log_or - 1.96 * se)), float(np.exp(log_or + 1.96 * se))]
    n = int(tab.to_numpy().sum())
    v = float(np.sqrt(chi.statistic / n))  # 2x2 Cramer's V
    return {
        "factor": row,
        "exposed": positive,
        "table_exposed_high": {"high": a, "not_high": b},
        "table_reference_high": {"high": c, "not_high": d},
        "rate_exposed": a / (a + b) if (a + b) else None,
        "rate_reference": c / (c + d) if (c + d) else None,
        "chi2": float(chi.statistic),
        "df": int(chi.dof),
        "p": float(chi.pvalue),
        "odds_ratio": or_,
        "or_ci95": ci,
        "cramers_v": v,
        "n": n,
    }


def assumption_checks(tra: np.ndarray, trb: np.ndarray) -> dict:
    # Shapiro is only informative on a modest sample; n is tens of thousands.
    take = min(500, len(tra), len(trb))
    tra_s = rng.choice(tra, size=take, replace=False)
    trb_s = rng.choice(trb, size=take, replace=False)
    sh_tra = stats.shapiro(tra_s)
    sh_trb = stats.shapiro(trb_s)
    lev = stats.levene(tra, trb, center="median")
    return {
        "shapiro_subsample_n": take,
        "shapiro_tra_W": float(sh_tra.statistic),
        "shapiro_tra_p": float(sh_tra.pvalue),
        "shapiro_trb_W": float(sh_trb.statistic),
        "shapiro_trb_p": float(sh_trb.pvalue),
        "skew_tra": float(stats.skew(tra)),
        "skew_trb": float(stats.skew(trb)),
        "levene_W": float(lev.statistic),
        "levene_p": float(lev.pvalue),
    }


def length_bundle(df: pd.DataFrame) -> dict:
    tra = df.loc[df["Gene"] == "TRA", "cdr3_len"].to_numpy()
    trb = df.loc[df["Gene"] == "TRB", "cdr3_len"].to_numpy()
    out = {
        "welch": mean_diff_welch(trb, tra),
        "mannwhitney": mann_whitney(trb, tra),
        "assumptions": assumption_checks(tra, trb),
        "by_mhc": {},
    }
    for mhc, sub in df.groupby("MHC class"):
        if sub["Gene"].nunique() < 2:
            continue
        out["by_mhc"][str(mhc)] = mean_diff_welch(
            sub.loc[sub["Gene"] == "TRB", "cdr3_len"].to_numpy(),
            sub.loc[sub["Gene"] == "TRA", "cdr3_len"].to_numpy(),
        )
        out["by_mhc"][str(mhc)]["mannwhitney_p"] = mann_whitney(
            sub.loc[sub["Gene"] == "TRB", "cdr3_len"].to_numpy(),
            sub.loc[sub["Gene"] == "TRA", "cdr3_len"].to_numpy(),
        )["p"]
    return out


def score_bundle(df: pd.DataFrame) -> dict:
    return {
        "by_gene": chi_or(df, "Gene", "TRB"),
        "by_mhc": chi_or(df, "MHC class", "MHCII"),
        "verified_rate_if_high": float(df.loc[df["high"] == 1, "verified"].mean()),
        "high_rate_if_verified": float(df.loc[df["verified"] == 1, "high"].mean())
        if (df["verified"] == 1).any()
        else None,
        "high_rate_if_not_verified": float(df.loc[df["verified"] == 0, "high"].mean()),
        "n_verified": int(df["verified"].sum()),
    }


def kruskal_species(df: pd.DataFrame) -> dict:
    groups = []
    labels = []
    for name, sub in df.groupby("species_group"):
        groups.append(sub["cdr3_len"].to_numpy())
        labels.append(str(name))
    stat, p = stats.kruskal(*groups)
    # Pairwise Mann-Whitney, Bonferroni.
    pairs = []
    m = len(labels) * (len(labels) - 1) // 2
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            res = stats.mannwhitneyu(groups[i], groups[j], alternative="two-sided")
            pairs.append(
                {
                    "a": labels[i],
                    "b": labels[j],
                    "p": float(res.pvalue),
                    "p_bonferroni": float(min(1.0, res.pvalue * m)),
                    "mean_a": float(np.mean(groups[i])),
                    "mean_b": float(np.mean(groups[j])),
                    "n_a": int(len(groups[i])),
                    "n_b": int(len(groups[j])),
                }
            )
    pairs.sort(key=lambda r: r["p"])
    return {
        "H": float(stat),
        "df": len(labels) - 1,
        "p": float(p),
        "n_pairs": m,
        "group_means": {
            lab: {"n": int(len(g)), "mean": float(np.mean(g))}
            for lab, g in zip(labels, groups)
        },
        "top_pairs": pairs[:8],
    }


def fit_length(df: pd.DataFrame):
    model = smf.ols(
        "cdr3_len ~ C(Gene, Treatment(reference='TRA'))"
        " + C(Q('MHC class'), Treatment(reference='MHCI'))"
        " + C(species_group, Treatment(reference='CMV'))",
        data=df,
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["epitope_id"]},
    )
    return model


def fit_score(df: pd.DataFrame):
    model = smf.logit(
        "high ~ C(Gene, Treatment(reference='TRA'))"
        " + C(Q('MHC class'), Treatment(reference='MHCI'))"
        " + cdr3_len"
        " + C(seq_group, Treatment(reference='rna-seq'))",
        data=df,
    ).fit(
        disp=False,
        cov_type="cluster",
        cov_kwds={"groups": df["epitope_id"]},
    )
    return model


def coef_table(model, keys: list[str]) -> dict:
    out = {}
    ci = model.conf_int()
    for name in model.params.index:
        if not any(k in name for k in keys) and name != "Intercept":
            continue
        out[name] = {
            "coef": float(model.params[name]),
            "se": float(model.bse[name]),
            "p": float(model.pvalues[name]),
            "ci95": [float(ci.loc[name, 0]), float(ci.loc[name, 1])],
        }
    return out


def design_align(train: pd.DataFrame, test: pd.DataFrame, formula: str, family: str):
    """Fit on train and predict on test with the train design columns."""
    if family == "ols":
        model = fit_length(train)
    else:
        model = fit_score(train)
    # statsmodels predict accepts the original columns.
    pred = np.asarray(model.predict(test), dtype=float)
    return model, pred


def describe_frame(df: pd.DataFrame, label: str) -> dict:
    return {
        "label": label,
        "n_rows": int(len(df)),
        "n_keys": int(df["record_key"].nunique()) if "record_key" in df else int(len(df)),
        "n_tra": int((df["Gene"] == "TRA").sum()),
        "n_trb": int((df["Gene"] == "TRB").sum()),
        "n_mhci": int((df["MHC class"] == "MHCI").sum()),
        "n_mhcii": int((df["MHC class"] == "MHCII").sum()),
        "high_rate": float(df["high"].mean()),
        "mean_len": float(df["cdr3_len"].mean()),
        "n_epitopes": int(df["epitope_id"].nunique()),
        "species": df["Epitope species"].astype(str).value_counts().head(8).to_dict(),
    }


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e6e0d6", zorder=0)
    ax.set_axisbelow(True)


def fig_length(in_df, hold_df):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), sharey=True)
    panels = [("In-class", in_df), ("Held-out out-of-class", hold_df)]
    for ax, (title, df) in zip(axes, panels):
        data = [
            df.loc[df["Gene"] == "TRA", "cdr3_len"],
            df.loc[df["Gene"] == "TRB", "cdr3_len"],
        ]
        bp = ax.boxplot(
            data,
            tick_labels=["TRA", "TRB"],
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#1c1914", "linewidth": 1.4},
        )
        for patch, color in zip(bp["boxes"], [TRA_COLOR, TRB_COLOR]):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        means = [float(s.mean()) for s in data]
        ax.scatter([1, 2], means, color="white", edgecolor="#1c1914", zorder=3, s=28)
        ax.set_title(title)
        ax.set_xlabel("")
        ns = f"TRA n={len(data[0]):,}   TRB n={len(data[1]):,}"
        ax.text(0.5, -0.16, ns, transform=ax.transAxes, ha="center", fontsize=8, color="#5c564c")
        style_ax(ax)
    axes[0].set_ylabel("CDR3 length (amino acids)")
    fig.suptitle("CDR3 length by chain", fontsize=13)
    fig.tight_layout()
    # [FIXED] Upgraded figure resolution to 300 DPI
    fig.savefig(FIG / "fig1_cdr3_length_by_chain.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_forest(blocks: list[dict]):
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ys = np.arange(len(blocks))[::-1]
    for y, block in zip(ys, blocks):
        lo, hi = block["ci"]
        ax.plot([lo, hi], [y, y], color="#1b4f72", lw=1.6)
        ax.plot(block["est"], y, "o", color="#b9770e", ms=7)
    ax.axvline(0, color="#8c2f2f", lw=0.8, ls="--")
    ax.set_yticks(ys)
    ax.set_yticklabels([b["label"] for b in blocks])
    ax.set_xlabel("TRB minus TRA, CDR3 amino acids (95% CI)")
    ax.set_title("Chain-length difference, unadjusted and adjusted")
    style_ax(ax)
    fig.tight_layout()
    # [FIXED] Upgraded figure resolution to 300 DPI
    fig.savefig(FIG / "fig2_length_difference_forest.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_score(in_s, hold_s):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharey=True)
    # [FIXED] Removed unused local variables (specs, series, labels)
    # Grouped bars of the exposed rate and the reference rate.
    x = np.arange(2)
    width = 0.36
    in_exp = [in_s["by_gene"]["rate_exposed"], in_s["by_mhc"]["rate_exposed"]]
    in_ref = [in_s["by_gene"]["rate_reference"], in_s["by_mhc"]["rate_reference"]]
    ho_exp = [hold_s["by_gene"]["rate_exposed"], hold_s["by_mhc"]["rate_exposed"]]
    ho_ref = [hold_s["by_gene"]["rate_reference"], hold_s["by_mhc"]["rate_reference"]]
    ax = axes[0]
    ax.bar(x - width / 2, in_exp, width, label="Exposed, in-class", color="#1b4f72")
    ax.bar(x + width / 2, ho_exp, width, label="Exposed, held-out", color="#5dade2")
    ax.set_xticks(x)
    ax.set_xticklabels(["TRB\n(vs TRA)", "MHC II\n(vs MHC I)"])
    ax.set_ylabel("Proportion with VDJdb score ≥ 1")
    ax.set_title("Exposed groups")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    ax = axes[1]
    ax.bar(x - width / 2, in_ref, width, label="Reference, in-class", color="#b9770e")
    ax.bar(x + width / 2, ho_ref, width, label="Reference, held-out", color="#f5cba7")
    ax.set_xticks(x)
    ax.set_xticklabels(["TRA", "MHC I"])
    ax.set_title("Reference groups")
    ax.legend(frameon=False, fontsize=8)
    style_ax(ax)
    fig.suptitle("High VDJdb score by chain and MHC class", fontsize=13)
    fig.tight_layout()
    # [FIXED] Upgraded figure resolution to 300 DPI and removed unused variable cleanup
    fig.savefig(FIG / "fig3_high_score_rates.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_transport(length_mae: dict, score_brier: dict):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3))
    order = ["null", "chain_only", "adjusted"]
    nice = ["Null", "Chain only", "Adjusted"]
    ax = axes[0]
    vals = [length_mae[k] for k in order]
    ax.bar(nice, vals, color=["#7f8c8d", "#1b4f72", "#b9770e"])
    ax.set_ylabel("Mean absolute error (amino acids)")
    ax.set_title("Held-out CDR3 length")
    style_ax(ax)
    ax = axes[1]
    vals = [score_brier[k] for k in order]
    ax.bar(nice, vals, color=["#7f8c8d", "#1b4f72", "#b9770e"])
    ax.set_ylabel("Brier score")
    ax.set_title("Held-out score ≥ 1")
    style_ax(ax)
    fig.suptitle("Models trained in class, scored on held-out records", fontsize=13)
    fig.tight_layout()
    # [FIXED] Upgraded figure resolution to 300 DPI
    fig.savefig(FIG / "fig4_heldout_prediction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gene_row(model) -> dict:
    name = [n for n in model.params.index if "Gene" in n and "TRB" in n][0]
    ci = model.conf_int()
    return {
        "name": name,
        "coef": float(model.params[name]),
        "se": float(model.bse[name]),
        "p": float(model.pvalues[name]),
        "ci": [float(ci.loc[name, 0]), float(ci.loc[name, 1])],
    }


def mhc_row(model, scale: str) -> dict:
    name = [n for n in model.params.index if "MHC" in n and "MHCII" in n][0]
    ci = model.conf_int()
    coef = float(model.params[name])
    lo, hi = float(ci.loc[name, 0]), float(ci.loc[name, 1])
    if scale == "or":
        return {
            "name": name,
            "or": float(np.exp(coef)),
            "or_ci": [float(np.exp(lo)), float(np.exp(hi))],
            "p": float(model.pvalues[name]),
        }
    return {
        "name": name,
        "coef": coef,
        "ci": [lo, hi],
        "p": float(model.pvalues[name]),
    }


def main():
    raw_in = load_raw(IN_PATH)
    raw_out = load_raw(OUT_PATH)
    in_keys = set(raw_in["record_key"])
    raw_hold = raw_out.loc[~raw_out["record_key"].isin(in_keys)].copy()

    inclass = collapse(raw_in)
    heldout = collapse(raw_hold)
    full_out = collapse(raw_out)

    overlap = {
        "inclass_rows": int(len(raw_in)),
        "outofclass_rows": int(len(raw_out)),
        "inclass_unique_keys": int(raw_in["record_key"].nunique()),
        "outofclass_unique_keys": int(raw_out["record_key"].nunique()),
        "shared_keys": int(len(in_keys & set(raw_out["record_key"]))),
        "heldout_rows": int(len(raw_hold)),
        "heldout_unique_keys": int(raw_hold["record_key"].nunique()),
        "inclass_duplicate_rows": int(raw_in["record_key"].duplicated().sum()),
        "note": (
            "Every in-class key is present in the out-of-class file. "
            "Transfer uses only keys that are absent from the in-class file."
        ),
    }

    results = {
        "seed": SEED,
        "overlap": overlap,
        "describe": {
            "inclass_rows": describe_frame(raw_in, "in-class rows"),
            "inclass_unique": describe_frame(inclass, "in-class unique keys"),
            "heldout_unique": describe_frame(heldout, "held-out unique keys"),
            "full_out_unique": describe_frame(full_out, "all out-of-class unique keys"),
        },
        "step1_baseline_unique": {
            "length": length_bundle(inclass),
            "score": score_bundle(inclass),
            "kruskal_species": kruskal_species(inclass),
        },
        "step1_baseline_rows_sensitivity": {
            "length_welch_diff": mean_diff_welch(
                raw_in.loc[raw_in["Gene"] == "TRB", "cdr3_len"].to_numpy(),
                raw_in.loc[raw_in["Gene"] == "TRA", "cdr3_len"].to_numpy(),
            )["diff_trb_minus_tra"],
        },
        "step2_transfer_heldout": {
            "length": length_bundle(heldout),
            "score": score_bundle(heldout),
            "kruskal_species": kruskal_species(heldout),
        },
    }

    # Naive transfer on the whole out-of-class file, which still contains class records.
    results["step2_naive_full_out_length_diff"] = mean_diff_welch(
        full_out.loc[full_out["Gene"] == "TRB", "cdr3_len"].to_numpy(),
        full_out.loc[full_out["Gene"] == "TRA", "cdr3_len"].to_numpy(),
    )

    len_in = fit_length(inclass)
    len_ho = fit_length(heldout)
    sc_in = fit_score(inclass)
    sc_ho = fit_score(heldout)

    results["step3_length_model_inclass"] = {
        "n": int(len_in.nobs),
        "rsquared": float(len_in.rsquared),
        "gene": gene_row(len_in),
        "mhc": mhc_row(len_in, "coef"),
        "n_clusters": int(inclass["epitope_id"].nunique()),
    }
    results["step3_length_model_heldout"] = {
        "n": int(len_ho.nobs),
        "rsquared": float(len_ho.rsquared),
        "gene": gene_row(len_ho),
        "mhc": mhc_row(len_ho, "coef"),
        "n_clusters": int(heldout["epitope_id"].nunique()),
    }
    results["step3_score_model_inclass"] = {
        "n": int(sc_in.nobs),
        "pseudo_rsquared": float(sc_in.prsquared),
        "gene_or": {
            "or": float(np.exp(gene_row(sc_in)["coef"])),
            "or_ci": [float(np.exp(x)) for x in gene_row(sc_in)["ci"]],
            "p": gene_row(sc_in)["p"],
        },
        "mhc": mhc_row(sc_in, "or"),
        "n_clusters": int(inclass["epitope_id"].nunique()),
    }
    results["step3_score_model_heldout"] = {
        "n": int(sc_ho.nobs),
        "pseudo_rsquared": float(sc_ho.prsquared),
        "gene_or": {
            "or": float(np.exp(gene_row(sc_ho)["coef"])),
            "or_ci": [float(np.exp(x)) for x in gene_row(sc_ho)["ci"]],
            "p": gene_row(sc_ho)["p"],
        },
        "mhc": mhc_row(sc_ho, "or"),
        "n_clusters": int(heldout["epitope_id"].nunique()),
    }

    # Transport: train on in-class, score on held-out.
    pred_len_full = np.asarray(len_in.predict(heldout), dtype=float)
    pred_len_chain = np.asarray(
        smf.ols("cdr3_len ~ C(Gene, Treatment(reference='TRA'))", data=inclass)
        .fit()
        .predict(heldout),
        dtype=float,
    )
    pred_len_null = np.full(len(heldout), float(inclass["cdr3_len"].mean()))
    y_len = heldout["cdr3_len"].to_numpy(dtype=float)
    length_mae = {
        "null": float(np.mean(np.abs(pred_len_null - y_len))),
        "chain_only": float(np.mean(np.abs(pred_len_chain - y_len))),
        "adjusted": float(np.mean(np.abs(pred_len_full - y_len))),
    }

    def brier(pred, y):
        return float(np.mean((pred - y) ** 2))

    y_sc = heldout["high"].to_numpy(dtype=float)
    p_null = np.full(len(heldout), float(inclass["high"].mean()))
    p_chain = np.asarray(
        smf.logit("high ~ C(Gene, Treatment(reference='TRA'))", data=inclass)
        .fit(disp=False)
        .predict(heldout),
        dtype=float,
    )
    p_full = np.asarray(sc_in.predict(heldout), dtype=float)
    score_brier = {
        "null": brier(p_null, y_sc),
        "chain_only": brier(p_chain, y_sc),
        "adjusted": brier(p_full, y_sc),
    }
    results["step3_transport"] = {"length_mae": length_mae, "score_brier": score_brier}

    # Figures use the deduplicated analysis sets, which are the reported primary sets.
    fig_length(inclass, heldout)
    fig_forest(
        [
            {
                "label": "In-class, unadjusted",
                "est": results["step1_baseline_unique"]["length"]["welch"]["diff_trb_minus_tra"],
                "ci": results["step1_baseline_unique"]["length"]["welch"]["ci95"],
            },
            {
                "label": "Held-out, unadjusted",
                "est": results["step2_transfer_heldout"]["length"]["welch"]["diff_trb_minus_tra"],
                "ci": results["step2_transfer_heldout"]["length"]["welch"]["ci95"],
            },
            {
                "label": "In-class, adjusted",
                "est": results["step3_length_model_inclass"]["gene"]["coef"],
                "ci": results["step3_length_model_inclass"]["gene"]["ci"],
            },
            {
                "label": "Held-out, adjusted",
                "est": results["step3_length_model_heldout"]["gene"]["coef"],
                "ci": results["step3_length_model_heldout"]["gene"]["ci"],
            },
        ]
    )
    fig_score(
        results["step1_baseline_unique"]["score"],
        results["step2_transfer_heldout"]["score"],
    )
    fig_transport(length_mae, score_brier)

    inclass[
        ["Gene", "cdr3_len", "high", "MHC class", "species_group", "seq_group", "Score"]
    ].head(20).to_csv(TAB / "analysis_rows_preview.csv", index=False)
    pd.DataFrame(
        [
            {"set": "in-class unique", **{k: results["describe"]["inclass_unique"][k] for k in ["n_rows", "n_tra", "n_trb", "n_mhci", "n_mhcii", "high_rate", "mean_len"]}},
            {"set": "held-out unique", **{k: results["describe"]["heldout_unique"][k] for k in ["n_rows", "n_tra", "n_trb", "n_mhci", "n_mhcii", "high_rate", "mean_len"]}},
        ]
    ).to_csv(TAB / "sample_summary.csv", index=False)

    out_path = ROOT / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out_path)
    print("length MAE", length_mae)
    print("score Brier", score_brier)
    print(
        "in-class TRB-TRA",
        round(results["step1_baseline_unique"]["length"]["welch"]["diff_trb_minus_tra"], 3),
        "p",
        results["step1_baseline_unique"]["length"]["welch"]["p"],
    )
    print(
        "held-out TRB-TRA",
        round(results["step2_transfer_heldout"]["length"]["welch"]["diff_trb_minus_tra"], 3),
    )


if __name__ == "__main__":
    main()
