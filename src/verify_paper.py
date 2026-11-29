"""Standalone programmatic verification for Paper 1 (MIVS-CL): v2 clinical/TCGA CSVs,
4 vector figures, 4 LaTeX tables, clean Tectonic log, PDF SHA-256 sync, docs, and exact claims."""
from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results_v2"
RES3_DIR = ROOT / "results_v3"
MS_DIR = ROOT / "manuscript"


def sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a binary file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    req_v2 = [
        "cohort_summary_v2.csv",
        "tcga_benchmark_v2.csv",
        "k_sensitivity_v2.csv",
        "partial_omics_v2.csv",
        "survival_assignments_v2.csv",
        "pam50_contingency_v2.csv",
        "subtype_concordance_v2.csv",
        "clinical_cox_v2.csv",
        "reactome_pathways_v2.csv",
        "modality_ablation_v2.csv",
        "environment_v2.json",
    ]
    for fn in req_v2:
        p = RES_DIR / fn
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty v2 result: {p}"

    req_figs = [
        "p1_fig1_framework.pdf",
        "p1_fig2_tcga_benchmark.pdf",
        "p1_fig3_partial_omics.pdf",
        "p1_fig4_clinical_biology.pdf",
        "p1_fig5_revision_validation.pdf",
    ]
    for fn in req_figs:
        p = MS_DIR / "figures" / fn
        assert p.is_file() and p.stat().st_size > 1000, f"Missing/empty figure: {p}"

    req_tabs = [
        "p1_tab1_cohorts.tex",
        "p1_tab2_main_benchmark.tex",
        "p1_tab3_partial_ablation.tex",
        "p1_tab4_clinical_bio.tex",
        "p1_tab5_incomplete_sota_real.tex",
    ]
    for fn in req_tabs:
        p = MS_DIR / "tables" / fn
        assert p.is_file() and p.stat().st_size > 100, f"Missing/empty table: {p}"

    req_v3 = [
        "incomplete_10tcga_v3.csv",
        "real_partial_tcga_v3.csv",
        "real_partial_leakage_v3.csv",
        "noise_scale_stress_v3.csv",
        "convergence_v3.json",
        "hyperparam_sensitivity_v3.csv",
        "environment_v3.json",
    ]
    for fn in req_v3:
        p = RES3_DIR / fn
        assert p.is_file() and p.stat().st_size > 0, f"Missing/empty v3 result: {p}"

    for doc_name, min_bytes in [("README.md", 800), ("STUDY_GUIDE_CN.md", 3000)]:
        doc_path = ROOT / doc_name
        assert doc_path.is_file() and doc_path.stat().st_size > min_bytes, f"Missing/short {doc_name}"

    main_pdf = MS_DIR / "main.pdf"
    root_pdf = ROOT / "MIVS-CL_Incomplete_MultiOmics_IEEE.pdf"
    assert main_pdf.is_file() and root_pdf.is_file(), "Missing compiled Paper 1 PDF"
    h1, h2 = sha256(main_pdf), sha256(root_pdf)
    assert h1 == h2, f"PDF hash mismatch: {h1} vs {h2}"

    log_text = (MS_DIR / "main.log").read_text(errors="ignore")
    for bad in [
        "Undefined control sequence",
        "Reference `",
        "Citation `",
        "Overfull \\hbox",
        "Underfull \\hbox (badness 10000)",
        "! Emergency stop",
        "! LaTeX Error",
    ]:
        assert bad not in log_text, f"Found {bad!r} in manuscript/main.log"

    summary = pd.read_csv(RES_DIR / "cohort_summary_v2.csv")
    bench = pd.read_csv(RES_DIR / "tcga_benchmark_v2.csv")
    ksens = pd.read_csv(RES_DIR / "k_sensitivity_v2.csv")
    partial = pd.read_csv(RES_DIR / "partial_omics_v2.csv")
    conc = pd.read_csv(RES_DIR / "subtype_concordance_v2.csv")
    cox = pd.read_csv(RES_DIR / "clinical_cox_v2.csv")
    reactome = pd.read_csv(RES_DIR / "reactome_pathways_v2.csv")

    assert f"{int(summary['n_samples'].sum()):,}" == "3,113"
    assert f"{int(summary['n_events'].sum()):,}" == "1,235"

    cl = bench[bench["method"] == "CL-VSSC (No-DZ PI)"]
    mavs = bench[bench["method"] == "OpenLoop_MAVS"]
    assert f"{cl['neg_log10_perm_p'].median():.3f}" == "1.248"
    assert f"{cl['neg_log10_perm_p'].mean():.3f}" == "1.299"
    assert f"{cl['silhouette'].mean():.3f}" == "0.509"
    assert f"{mavs['neg_log10_perm_p'].mean():.3f}" == "1.056"
    assert f"{mavs['neg_log10_perm_p'].median():.3f}" == "0.659"

    k_sig_cl = int((ksens[ksens["method"] == "CL-VSSC (No-DZ PI)"]["perm_p"] < 0.05).sum())
    assert f"{k_sig_cl}/40" == "23/40"

    pm = partial.groupby(["missing_rate", "method"]).mean(numeric_only=True)
    assert f"{pm.loc[(0.1, 'CL-VSSC (No-DZ PI)'), 'clean_retention_ari']:.3f}" == "0.751"
    assert f"{pm.loc[(0.1, 'CL-VSSC (No-DZ PI)'), 'clean_retention_acc']:.3f}" == "0.901"
    assert f"{pm.loc[(0.1, 'CL-VSSC (No-DZ PI)'), 'neg_log10_p']:.3f}" == "2.509"
    assert f"{pm.loc[(0.1, 'OpenLoop_MAVS (0-imp)'), 'neg_log10_p']:.3f}" == "1.522"
    assert f"{pm.loc[(0.3, 'SNF (0-imp)'), 'neg_log10_p']:.3f}" == "0.959"
    assert f"{pm.loc[(0.3, 'CL-VSSC (No-DZ PI)'), 'neg_log10_p']:.3f}" == "2.099"
    assert f"{pm.loc[(0.5, 'CL-VSSC (No-DZ PI)'), 'neg_log10_p']:.3f}" == "1.351"

    bic_c = conc[conc["cohort"] == "BIC"].iloc[0]
    assert f"{bic_c['chi2']:.2f}" == "725.96"
    bic_c1 = cox[(cox["cohort"] == "BIC") & (cox["term"] == "cluster_1_vs_5")].iloc[0]
    assert f"{bic_c1['hr']:.2f}" == "2.92"
    pw0 = reactome[reactome["cohort"] == "BIC"].iloc[0]
    assert pw0["stId"] == "R-HSA-9018519"

    mod_ab = pd.read_csv(RES_DIR / "modality_ablation_v2.csv")
    wov = mod_ab[mod_ab["config"] == "w/o Var. Sep."]
    assert int((wov["perm_p"] < 0.05).sum()) == 3
    assert f"{float(wov['neg_log10_perm_p'].median()):.3f}" == "0.681"
    assert f"{float(wov['silhouette'].mean()):.3f}" == "0.487"
    mir = mod_ab[mod_ab["config"] == "miRNA"]
    assert f"{float(mir['neg_log10_perm_p'].mean()):.3f}" == "0.864"

    inc10 = pd.read_csv(RES3_DIR / "incomplete_10tcga_v3.csv")
    g1 = inc10.groupby(["missing_rate", "method"]).mean(numeric_only=True)
    assert f"{g1.loc[(0.3, 'MIVS-CL'), 'clean_retention_ari']:.3f}" == "0.431"
    assert f"{g1.loc[(0.3, 'MIVS-CL'), 'neg_log10_perm_p']:.3f}" == "1.597"
    assert f"{g1.loc[(0.5, 'MIVS-CL'), 'clean_retention_ari']:.3f}" == "0.261"
    real_p = pd.read_csv(RES3_DIR / "real_partial_tcga_v3.csv")
    assert int(real_p[real_p["method"] == "MIVS-CL"]["n_total"].sum()) == 4824
    leak = pd.read_csv(RES3_DIR / "real_partial_leakage_v3.csv")
    assert f"{float(leak[leak['method'] == 'MIVS-CL']['leakage_nmi'].mean()):.3f}" == "0.031"
    assert f"{float(leak[leak['method'] == 'MIVS-CL']['leakage_cramers_v'].mean()):.3f}" == "0.144"
    assert f"{float(leak[leak['method'] == 'SNF (0-imp)']['leakage_nmi'].mean()):.3f}" == "0.310"
    assert f"{float(leak[leak['method'] == 'SNF (0-imp)']['leakage_cramers_v'].mean()):.3f}" == "0.413"
    kirc_pat = leak[(leak["cohort"] == "KIRC") & (leak["method"] == "MIVS-CL")].iloc[0]
    assert f"{float(kirc_pat['pattern_surv_neg_log10_p']):.3f}" == "2.288"
    stress = pd.read_csv(RES3_DIR / "noise_scale_stress_v3.csv")
    nc = stress[stress["experiment"] == "noise_corruption"]
    assert f"{float(nc[nc['method'] == 'MIVS-CL']['w_target'].mean()):.3f}" == "0.014"

    tex = (MS_DIR / "main.tex").read_text()
    for bad_p1 in ["Building upon", "extending MAVS", "its precursor"]:
        assert bad_p1 not in tex, f"Stale MAVS-supplement phrase {bad_p1!r} found in manuscript/main.tex"

    expected_tokens = [
        "3{,}113",
        "1{,}235",
        "4{,}824",
        "1{,}708",
        "1.248",
        "1.299",
        "0.509",
        "1.056",
        "0.659",
        "23/40",
        "0.431",
        "1.597",
        "0.261",
        "0.014",
        "0.031",
        "0.310",
        "0.144",
        "0.413",
        "2.288",
        "0.681",
        "0.487",
        "0.864",
        "0.494",
        "725.96",
        "97.6\\%",
        "2.92",
        "0.797",
        "1.77\\times 10^{-8}",
    ]
    for tok in expected_tokens:
        assert tok in tex, f"Verified metric token {tok!r} missing from manuscript/main.tex"

    print(
        f"PAPER1_VERIFICATION_PASSED | PDF SHA-256={h1[:16]}... | "
        "11 v2 + 7 v3 files, 5 figs, 5 tabs, clean log, docs, and CSV claims verified."
    )


if __name__ == "__main__":
    main()
