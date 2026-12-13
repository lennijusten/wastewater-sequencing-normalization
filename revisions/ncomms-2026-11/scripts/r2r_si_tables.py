"""Build the supplementary tables added in the revised manuscript as display-ready rows + captions.

Writes ../si/si_tables.json: [{"id", "label", "title", "body", "rows"}], rows[0] is the header.
Ids are the final Supplementary Table numbers, in order of first citation in the main text:
S2, S3, S5 to S11, S13, and S15. Tables S1, S4, S12, and S14 are built by the scripts in code/.
Function names follow the same numbers (t2 builds Table S2).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

REV = Path(__file__).resolve().parents[1]
TAB = REV / "tables"
SRC = {"pcr": "WW-PCR", "epic": "Epic Cosmos", "nhsn": "NHSN"}
P_ORDER = ["SARS-CoV-2", "Influenza A", "Influenza B", "Influenza (combined)", "RSV", "HMPV", "Norovirus",
           "Rotavirus", "Enterovirus D68"]
S_ORDER = ["pcr", "epic", "nhsn"]
DASH = "—"


def rd(name):
    return pd.read_csv(TAB / f"r2r_{name}.tsv", sep="\t")


def order(d):
    d = d.copy()
    d["_p"] = d["pathogen"].map(P_ORDER.index); d["_s"] = d["source"].map(S_ORDER.index)
    return d.sort_values(["_p", "_s"]).drop(columns=["_p", "_s"])


def f(x, nd=2, sign=False):
    if x is None or pd.isna(x): return DASH
    x = round(float(x), nd)
    if x == 0: x, sign = 0.0, False
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


def ci(lo, hi, nd=2):
    return DASH if pd.isna(lo) or pd.isna(hi) else f"{f(lo, nd, True)} to {f(hi, nd, True)}"


def pv(p):
    if pd.isna(p): return DASH
    return f"{p:.2e}"


def t13():
    d = order(rd("paired_mgs_vs_pcr_summary"))
    d = d[~((d.pathogen == "Rotavirus") & (d.source == "epic"))]
    rows = [["Pathogen", "Clinical comparator", "Sites (states)", "Median R, WW-PCR", "Median R, WW-MGS total read",
             "Median R, WW-MGS tobamovirus-normalized", "Median difference, tobamovirus-normalized − WW-PCR (95% CI)",
             "p", "Sites where WW-MGS is higher", "Median difference, total read − WW-PCR"]]
    for r in d.itertuples():
        c = ci(r.ci_low, r.ci_high)
        rows.append([r.pathogen, SRC[r.source], f"{r.n_sites} ({r.n_states})", f(r.median_r_pcr_raw), f(r.median_r_mgs_total),
                     f(r.median_r_mgs_tobamovirus), f(r.median_diff_tob_minus_pcr, 2, True) + ("" if c == DASH else f" ({c})"),
                     pv(r.p), f"{r.n_mgs_higher} of {r.n_sites}", f(r.median_diff_total_minus_pcr, 2, True)])
    return dict(id="S13", title="Paired comparison of WW-MGS and WW-PCR concordance with clinical data at sites with both measurements.",
                body=" For each pathogen and clinical comparator, Spearman R against the comparator was computed for raw WW-PCR "
                     "concentration, WW-MGS total read relative abundance, and tobamovirus genus-normalized WW-MGS, using the same "
                     "sites and the same weeks for all three. Differences are per-site R for WW-MGS minus R for WW-PCR, so positive "
                     "values indicate higher concordance for WW-MGS. Confidence intervals (state-clustered bootstrap) and two-sided "
                     "Wilcoxon signed-rank p values are reported where at least six states contribute. Sites compared against "
                     "WW-PCR were limited to those with WastewaterSCAN or NWSS data for the pathogen.", rows=rows)


def t6():
    d = rd("smoothing_cells"); d = d[d.normalization == "tobamovirus"]
    V = [("unsmoothed", "None"), ("3wk_centered", "3-week centered"), ("5wk_centered", "5-week centered (primary)"),
         ("7wk_centered", "7-week centered"), ("3wk_trailing", "3-week trailing"), ("5wk_trailing", "5-week trailing")]
    rows = [["Pathogen", "Comparison source", "Sites", "Baseline R, no smoothing", "Baseline R, primary"] + [f"ΔR, {l}" for _, l in V]]
    w = d.pivot_table(index=["pathogen", "source"], columns="variant", values=["median", "r_base", "n_sites"], aggfunc="first")
    idx = order(w.index.to_frame(index=False))
    for p, s in idx.itertuples(index=False):
        x = w.loc[(p, s)]
        rows.append([p, SRC[s], str(int(x[("n_sites", "5wk_centered")])), f(x[("r_base", "unsmoothed")]), f(x[("r_base", "5wk_centered")])]
                    + [f(x[("median", v)], 2, True) for v, _ in V])
    rk = rd("smoothing_ranking"); rk = rk[rk.normalization == "tobamovirus"].set_index("variant")
    rows.append(["Combinations with positive median ΔR", "", "", "", ""] + [f"{int(rk.loc[v, 'n_cells_median_positive'])} of 18" for v, _ in V])
    rows.append(["Rank among seven denominators", "", "", "", ""] + [str(int(rk.loc[v, "rank_in_variant"])) for v, _ in V])
    return dict(id="S6", title="Sensitivity of tobamovirus genus normalization to the smoothing method.",
                body=" Median per-site ΔR (Spearman R for tobamovirus genus-normalized abundance minus R for total read relative "
                     "abundance) for each pathogen and comparison source, computed with no smoothing, with centered moving averages "
                     "of three, five and seven weeks, and with trailing moving averages of three and five weeks, which use only past "
                     "observations. Baseline R is the median Spearman R for total read relative abundance. The final rows give the "
                     "number of pathogen × comparison-source combinations with a positive median ΔR and the rank of tobamovirus genus "
                     "among the seven denominators by the median of these medians.", rows=rows)


def t7():
    d = order(rd("split_half_summary"))
    rows = [["Pathogen", "Comparison source", "Sites", "First half, median ΔR (95% CI)", "First half, sites with ΔR > 0",
             "Second half, median ΔR (95% CI)", "Second half, sites with ΔR > 0"]]
    for r in d.itertuples():
        def cell(m, lo, hi):
            c = ci(lo, hi); return f(m, 2, True) + ("" if c == DASH else f" ({c})")
        rows.append([r.pathogen, SRC[r.source], str(r.n_sites), cell(r.median_dr_tob_h1, r.ci_low_h1, r.ci_high_h1), f"{r.n_pos_h1} of {r.n_sites}",
                     cell(r.median_dr_tob_h2, r.ci_low_h2, r.ci_high_h2), f"{r.n_pos_h2} of {r.n_sites}"])
    return dict(id="S7", title="Tobamovirus genus normalization in the first and second halves of each site's time series.",
                body=" Each site's overlapping weeks with a comparator were split at the midpoint, and ΔR for tobamovirus genus "
                     "normalization was computed separately in each half. Sites were included when both halves met the minimum "
                     "requirements of the primary analysis, so site counts are lower than in Supplementary Table S4. Confidence "
                     "intervals are reported where at least six sites (WW-PCR) or six states (Epic Cosmos, NHSN) contribute.", rows=rows)


def t5():
    d = rd("pairwise_normalizer_differences")
    C = [("tobamovirus_minus_pmmov", "Tobamovirus genus − PMMoV"), ("tobamovirus_minus_rrna", "Tobamovirus genus − non-rRNA"),
         ("pmmov_minus_rrna", "PMMoV − non-rRNA")]
    rows = [["Pathogen", "Comparison source", "Sites"] + [x for _, l in C for x in (f"{l}, median difference in R (95% CI)", f"{l}, adjusted p")]]
    base = order(d[d.comparison == C[0][0]])
    for r in base.itertuples():
        row = [r.pathogen, SRC[r.source], str(r.n_sites)]
        for c, _ in C:
            x = d[(d.comparison == c) & (d.pathogen == r.pathogen) & (d.source == r.source)].iloc[0]
            k = ci(x.ci_low, x.ci_high, 3)
            row += [f(x["median"], 3, True) + ("" if k == DASH else f" ({k})"), pv(x.p_bh)]
        rows.append(row)
    return dict(id="S5", title="Paired differences in concordance between normalization approaches.",
                body=" For each site, Spearman R under one normalization was subtracted from R under another, and the median "
                     "difference was tested against zero by two-sided Wilcoxon signed-rank test with Benjamini-Hochberg correction "
                     "across combinations within each comparison. Confidence intervals and p values are reported where at least six "
                     "sites (WW-PCR) or six states (Epic Cosmos, NHSN) contribute.", rows=rows)


def t2():
    d = rd("per_site_marker_rrna").sort_values("site_name")
    rows = [["Site", "Samples", "Median rRNA fraction", "PMMoV vs rRNA, Spearman R", "p", "PMMoV vs rRNA, sample-to-sample changes",
             "Tobamovirus genus vs rRNA, Spearman R", "p", "Tobamovirus genus vs rRNA, sample-to-sample changes"]]
    sci = pv
    for r in d.itertuples():
        rows.append([r.site_name, str(r.n), f(r.rrna_median), f(r.rho_pmmov_rrna), sci(r.p_pmmov_rrna), f(r.rho_pmmov_rrna_diff),
                     f(r.rho_tobamovirus_rrna), sci(r.p_tobamovirus_rrna), f(r.rho_tobamovirus_rrna_diff)])
    rows.append(["Median across sites", "", f(d.rrna_median.median()), f(d.rho_pmmov_rrna.median()), "", f(d.rho_pmmov_rrna_diff.median()),
                 f(d.rho_tobamovirus_rrna.median()), "", f(d.rho_tobamovirus_rrna_diff.median())])
    return dict(id="S2", title="Per-site correlation between marker fraction and rRNA fraction.",
                body=" Spearman correlation between the rRNA fraction of each sample and the fraction of total reads assigned to "
                     "PMMoV or to the tobamovirus genus, by site. The columns for sample-to-sample changes give the same correlation "
                     "after differencing consecutive samples within a site (change in log marker fraction against change in rRNA "
                     "fraction), which removes slow trends shared by the two series.", rows=rows)


def t3():
    d = rd("marker_counting_noise")
    rows = [["Marker", "Median read pairs per sample", "5th percentile", "Minimum", "Poisson CV at median (%)", "Poisson CV at 5th percentile (%)",
             "Samples with fewer than 100 read pairs (%)", "Samples with fewer than 30 read pairs (%)"]]
    for r in d.itertuples():
        rows.append([r.marker, f"{r.median_count:,.0f}", f"{r.p05_count:,.0f}", f"{r.min_count:,.0f}", f(r.poisson_cv_at_median_pct, 1),
                     f(r.poisson_cv_at_p05_pct, 1), f(100 * r.frac_samples_below_100, 1), f(100 * r.frac_samples_below_30, 1)])
    return dict(id="S3", title="Read counts and expected counting noise for each normalization marker.",
                body=" Read pairs assigned to each marker in the subsample used for taxonomic profiling (median 8 million read pairs "
                     "per sample, n = 1,425 samples). The Poisson coefficient of variation (CV) is 100/√count and gives the "
                     "relative noise expected from counting alone. SABC, strict-anaerobic-gut-bacteria composite.", rows=rows)


def t15():
    d = order(rd("dedup_delta_r"))
    # duplicate share per sample, among complete samples with at least ten read pairs of the pathogen
    j = pd.read_csv(TAB / "r2r_dedup_counts.tsv.gz", sep="\t")
    j = j[j["complete"] & (j["clade_counts"] >= 10)]
    q = (1 - j["reads_clade_dedup"] / j["clade_counts"]).groupby(j["pathogen"]).median()
    dup = lambda p: DASH if p not in q.index else f"{100 * q[p]:.0f}"
    rows = [["Pathogen", "Comparison source", "Sites", "Duplicate read pairs, median sample (%)", "Median ΔR, all read pairs",
             "Median ΔR, deduplicated (95% CI)", "Change"]]
    for r in d.itertuples():
        c = ci(r.ci_low_dedup, r.ci_high_dedup)
        rows.append([r.pathogen, SRC[r.source], str(r.n_sites_total), dup(r.pathogen), f(r.median_total, 2, True),
                     f(r.median_dedup, 2, True) + ("" if c == DASH else f" ({c})"), f(r.change, 2, True)])
    return dict(id="S15", title="Sensitivity of tobamovirus genus normalization to deduplication of pathogen reads.",
                body=" Median per-site ΔR for tobamovirus genus normalization computed from all pathogen read pairs (primary "
                     "analysis) and from pathogen read pairs after removal of duplicates identified by alignment coordinates. "
                     "Denominators were unchanged. Duplicate read pairs are the percentage of a pathogen's read pairs removed in the "
                     "median sample with at least ten read pairs of that pathogen. Confidence intervals are reported where at least six sites (WW-PCR) or six states "
                     "(Epic Cosmos, NHSN) contribute.", rows=rows)


def t8():
    d = order(rd("unequal_precision"))
    rows = [["Pathogen", "Comparison source", "Sites", "Weeks of overlap (range)", "Median ΔR", "95% CI, sites or states resampled",
             "95% CI, weeks and sites resampled", "Median ΔR weighted by weeks"]]
    for r in d.itertuples():
        rows.append([r.pathogen, SRC[r.source], str(r.n_sites), f"{r.min_weeks} to {r.max_weeks}", f(r.median_dr, 2, True),
                     ci(r.ci_low, r.ci_high, 3), ci(r.two_stage_ci_low, r.two_stage_ci_high, 3), f(r.weighted_median_dr, 2, True)])
    return dict(id="S8", title="Confidence intervals for median ΔR with and without resampling of weeks within each time series.",
                body=" Median per-site ΔR for tobamovirus genus normalization. The first interval is the one reported in the main "
                     "text and resamples sites (WW-PCR) or states (Epic Cosmos, NHSN), treating each site's correlation as fixed; it "
                     "is reported where at least six sites or states contribute. The second interval comes from a two-stage "
                     "bootstrap that first resamples blocks of weeks within each site's time series and then resamples sites or "
                     "states, so it also reflects uncertainty in each site's correlation. The final column weights each site by its "
                     "number of overlapping weeks.", rows=rows)


def t10():
    d = rd("mixed_model_variance")
    models = ["no covariate", "series length", "compositional variation", "compositional variation and series length"]
    rows = [["Term", "No covariate", "Series length", "Compositional variation", "Both covariates"]]
    for t, tl in (("Pathogen × comparison source", "Pathogen × comparison source"), ("State", "State"),
                  ("Site within state", "Site"), ("Site × pathogen", "Site × pathogen"), ("Residual", "Residual")):
        r = [tl + ", share of variance (%)"]
        for m in models:
            x = d[(d["model"] == m) & (d["term"] == t)].iloc[0]
            v = f"{100 * x['share']:.0f}"
            if m == "no covariate":
                v += f" ({100 * x['share_low']:.0f} to {100 * x['share_high']:.0f})"
            r.append(v)
        rows.append(r)
    pf = lambda p: f"{p:.3f}" if p < 0.095 else f"{p:.2f}"
    for term, lab in (("Series length (ΔR per ten weeks)", "Series length, change in ΔR per ten weeks (standard error; p)"),
                      ("Compositional variation (ΔR per 0.1 log10 units)",
                       "Compositional variation, change in ΔR per 0.1 log10 units (standard error; p)")):
        r = [lab]
        for m in models:
            x = d[(d["model"] == m) & (d["term"] == term)]
            if len(x) == 0:
                r.append(DASH)
            else:
                x = x.iloc[0]
                r.append(f"{f(x['estimate'], 3, True)} ({x['se']:.3f}; {pf(x['p'])})")
        rows.append(r)
    w = d[d["model"] == "compositional variation within and between states"].set_index("term")
    wi, be = w.loc["Compositional variation within state (ΔR per 0.1 log10 units)"], w.loc["Compositional variation between states (ΔR per 0.1 log10 units)"]
    one = lambda m, t: d[(d["model"] == m) & (d["term"] == t)].iloc[0]
    fz = one("Fisher z scale", "Compositional variation (per 0.1 log10 units)")
    rk = one("rank within pathogen × comparison source", "Compositional variation (per 0.1 log10 units)")
    lo = one("compositional variation", "Residual SD by pathogen × comparison source, minimum")["estimate"]
    hi = one("compositional variation", "Residual SD by pathogen × comparison source, maximum")["estimate"]
    return dict(id="S10", title="Variance components of ΔR under tobamovirus genus normalization.",
                body=" Linear mixed models of per-site ΔR (297 values from 25 sites in eight states) with random intercepts for "
                     "pathogen × comparison source, state, site, and site × pathogen, fit by restricted maximum likelihood. The "
                     "site × pathogen intercept accounts for the same wastewater series being compared with up to three sources. "
                     "Models were fit without covariates, with series length (weeks of overlap with the comparison source), with "
                     "compositional variation (the standard deviation of the five-week smoothed log10 tobamovirus fraction over "
                     "the weeks of each series), and with both. Intervals for the variance shares of the model without covariates "
                     "are 95% intervals from a parametric bootstrap (500 draws). When compositional variation was split into the "
                     "state mean and the deviation of each series from it, the coefficients were "
                     f"{f(be['estimate'], 3, True)} (standard error {be['se']:.3f}; p = {pf(be['p'])}) between states and "
                     f"{f(wi['estimate'], 3, True)} ({wi['se']:.3f}; p = {pf(wi['p'])}) within states. The model assumes residuals "
                     "with equal variance, whereas ΔR is bounded and the residual standard deviation ranged from "
                     f"{lo:.2f} to {hi:.2f} across pathogen × comparison source combinations, so the variance shares mainly describe "
                     "the combinations with the most variable ΔR. The coefficient for compositional variation was also positive "
                     f"for the difference of Fisher z-transformed correlations ({f(fz['estimate'], 3, True)}; standard error "
                     f"{fz['se']:.3f}; p = {pf(fz['p'])}) and for the percentile rank of ΔR within each pathogen × comparison source "
                     f"({f(rk['estimate'], 3, True)}; {rk['se']:.3f}; p = {pf(rk['p'])}).", rows=rows)


def t11():
    d = rd("population_pooled_association")
    rows = [["Outcome", "Sewershed measure", "Spearman ρ", "p", "Sites"]]
    pf = lambda p: f"{p:.2f}" if p >= 0.095 else (f"{p:.3f}" if p >= 0.00095 else f"{p:.1g}")
    for r in d.itertuples():
        rows.append([r.outcome, r.measure, f(r.rho, 2), pf(r.p), str(r.n_sites)])
    # partial rank correlations of pooled ΔR with each measure, adjusted for the other (r2r_composition_summary.tsv)
    c = rd("composition_summary")
    c = c[c["analysis"] == "population"].set_index("quantity")
    for q, lab in (("Partial rank correlation, pooled dR vs share of state population given compositional variation",
                    "Share of state population served, adjusted for compositional variation (partial rank correlation)"),
                   ("Partial rank correlation, pooled dR vs compositional variation given share of state population",
                    "Compositional variation, adjusted for share of state population served (partial rank correlation)")):
        x = c.loc[q]
        rows.append(["ΔR", lab, f(x["estimate"], 2), pf(x["p"]), str(int(x["n_sites"]))])
    return dict(id="S11", title="Association of concordance and ΔR with the population served by each site.",
                body=" Spearman correlation across the 24 sites with a disclosed sewershed population, for comparisons with Epic "
                     "Cosmos and National Healthcare Safety Network data. To pool across pathogens, the median for each pathogen "
                     "and comparison source was subtracted from each site's value and the results were averaged within each site. "
                     "The share of the state population served is the sewershed population divided by the 2024 state population "
                     "(U.S. Census Bureau). The last two rows give the partial rank correlation of ΔR with the share of the state "
                     "population served and with compositional variation (the standard deviation of the five-week smoothed log10 "
                     "tobamovirus fraction over each site's series), each adjusted for the other.", rows=rows)


def t9():
    d = rd("within_site_regression")
    cols = [("SARS-CoV-2", "All comparison sources"), ("SARS-CoV-2", "WW-PCR"), ("SARS-CoV-2", "Epic Cosmos"),
            ("SARS-CoV-2", "NHSN"), ("Norovirus", "All comparison sources")]
    head = ["Quantity", "SARS-CoV-2, all sources", "SARS-CoV-2, WW-PCR", "SARS-CoV-2, Epic Cosmos", "SARS-CoV-2, NHSN",
            "Norovirus, all sources"]
    get = lambda p, s_, q: d[(d["pathogen"] == p) & (d["source"] == s_) & (d["quantity"] == q)].iloc[0]
    coef = lambda x: f"{x['estimate']:.2f} ({x['ci_low']:.2f} to {x['ci_high']:.2f})"
    pct = lambda x: f"{100 * x['estimate']:.0f} ({100 * x['ci_low']:.0f} to {100 * x['ci_high']:.0f})"
    rows = [head]
    rows.append(["Observations (series; sites)"] + [f"{int(get(p, s_, 'b_tob')['n_observations']):,} ({int(get(p, s_, 'b_tob')['n_series'])}; "
                                                    f"{int(get(p, s_, 'b_tob')['n_sites'])})" for p, s_ in cols])
    for q, lab, fmt in (("b_tobfraction", "Coefficient, tobamovirus fraction of reads (one-marker model)", coef),
                        ("b_tobfraction_first_difference", "Coefficient after first-differencing, tobamovirus fraction of reads", coef),
                        ("b_nonrrna", "Coefficient, non-rRNA share of reads", coef),
                        ("b_tob", "Coefficient, tobamovirus share of non-rRNA reads", coef),
                        ("r2_composition", "Discrepancy variance explained by both shares (%)", pct),
                        ("r2_added_depth", "Added by sequencing depth (%)", pct),
                        ("r2_added_season", "Added by calendar season (%)", pct),
                        ("r2_season_alone", "Explained by calendar season alone (%)", pct),
                        ("var_reduction_nonrrna", "Discrepancy variance removed by non-rRNA normalization (%)", pct),
                        ("var_reduction_tob", "Discrepancy variance removed by tobamovirus genus normalization (%)", pct),
                        ("b_nonrrna_first_difference", "Coefficient after first-differencing, non-rRNA share of reads", coef),
                        ("b_tob_first_difference", "Coefficient after first-differencing, tobamovirus share of non-rRNA reads", coef)):
        rows.append([lab] + [fmt(get(p, s_, q)) for p, s_ in cols])
        if q == "var_reduction_tob":
            rows.append(["Sites where tobamovirus genus normalization reduced the discrepancy variance"]
                        + [f"{int(get(p, s_, 'sites_var_reduced_tob')['estimate'])} of {int(get(p, s_, 'sites_var_reduced_tob')['n_sites'])}"
                           for p, s_ in cols])
            rows.append(["Median across sites of discrepancy variance removed by tobamovirus genus normalization (%)"]
                        + [f"{100 * get(p, s_, 'median_site_var_reduction_tob')['estimate']:.0f}" for p, s_ in cols])
    return dict(id="S9", title="Sample-level regression of total read relative abundance within sites.",
                body=" For each site and comparison source, log10 total read relative abundance of each sample was regressed on "
                     "the log10 comparator value for the same week, with a separate intercept and slope for each series, and on "
                     "the log10 tobamovirus fraction of reads (one-marker model). A coefficient of 1 means that pathogen "
                     "abundance changes in exact proportion with the tobamovirus fraction, as normalization assumes. In a "
                     "second model, the tobamovirus fraction was replaced by its two factors, the log10 non-rRNA share of reads "
                     "and the log10 tobamovirus share of non-rRNA reads, which separates the rRNA correction from the rest. The discrepancy is the "
                     "within-series variation in abundance that the comparator does not explain. Sequencing depth (log10 read "
                     "pairs) and calendar season (two annual harmonics) were added to the model with both shares. Samples "
                     "without pathogen reads and series with fewer than 12 samples were excluded, and first differences are "
                     "between consecutive samples at most 14 days apart. Values in parentheses are 95% confidence intervals "
                     "from 2,000 bootstrap resamples of states, the unit of inference for Epic Cosmos and National Healthcare "
                     "Safety Network comparisons. For the site counts, the series of each site were pooled. An observation is "
                     "one sample in one series, so a sample compared with several sources is counted once for each.", rows=rows)


if __name__ == "__main__":
    out = [fn() for fn in (t2, t3, t5, t6, t7, t8, t9, t10, t11, t13, t15)]
    for t in out:
        t["label"] = f"Supplementary Table {t['id']}."
        assert len({len(r) for r in t["rows"]}) == 1, t["id"]
        print(t["id"], len(t["rows"]), "x", len(t["rows"][0]))
    (REV / "si").mkdir(exist_ok=True)
    json.dump(out, open(REV / "si" / "si_tables.json", "w"), ensure_ascii=False, indent=1)
