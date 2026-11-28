# Paper 1 — MIVS-CL: Scale-Invariant Orthogonal Variable Separation & Mask-Aware Consensus Graph Learning

Standalone 8-page IEEE Transactions manuscript, clinical/TCGA benchmark archives, figure/table generator, and Chinese study guide for **MIVS-CL** (*Mask-Aware Incomplete Multi-Omics Variable Separation with Closed-Loop Graph Learning*).

- **Target Venues**: *IEEE Journal of Biomedical and Health Informatics (JBHI)*, *IEEE/ACM Transactions on Computational Biology and Bioinformatics (TCBB)*, or *IEEE Transactions on Big Data (TBD)*
- **Compiled Manuscript (8 pages)**: [MIVS-CL_Incomplete_MultiOmics_IEEE.pdf](MIVS-CL_Incomplete_MultiOmics_IEEE.pdf) (SHA-256 identical to [manuscript/main.pdf](manuscript/main.pdf))
- **TeX Source & References (24 verified entries)**: [manuscript/main.tex](manuscript/main.tex), [manuscript/references.bib](manuscript/references.bib)
- **Chinese Formula & Defense Guide**: [STUDY_GUIDE_CN.md](STUDY_GUIDE_CN.md)

---

## Folder Contents

- `MIVS-CL_Incomplete_MultiOmics_IEEE.pdf`: Publication-ready 8-page `IEEEtran` manuscript (7 display equations, Algorithm 1, 4 figures, 4 tables).
- `manuscript/`: Self-contained LaTeX source (`main.tex`, `references.bib`, generated `figures/p1_fig1..4.pdf`, `tables/p1_tab1..4.tex`).
- `results_v2/`: `11` verified CSV/JSON files (`10` core NVIDIA A100-SXM4-40GB files covering the 10-TCGA pan-cancer survival benchmark ($N=3{,}113$, $1{,}235$ events, $5{,}000$ permutations), $k \in \{3,4,5,6\}$ sweeps, $10\%\text{--}50\%$ missing-omics retention, cBioPortal PAM50/CNS concordance, Age/Stage-adjusted Cox PH, and Reactome pathway enrichment; plus supplementary `modality_ablation_v2.csv` executed on local ARM CPU covering Single/Dual/Tri-omics and orthogonal specific-subspace ablations).
- `src/`: Solver (`cl_vssc.py`), peer baselines (`baselines.py`), TCGA data loader (`tcga_loader.py`), TCGA/clinical runners (`run_v2_tcga_suite.py`, `run_v2_clinical_bio.py`, `run_v2_modality_ablation.py`), figure/table builder (`make_assets.py`), and consistency checker (`verify_paper.py`).
- `tests/smoke_test.py`: Offline regression test verifying mask imputation, smooth weighting, and baselines.

---

## Core Experimental Highlights (`results_v2/`)

1. **10-TCGA Clean Survival Benchmark (`tcga_benchmark_v2.csv`)**: MIVS-CL (`CLVSSC(dead_zone=0.0)`) achieves $p_{\mathrm{perm}}<0.05$ across **5/10** cohorts (`AML`, `BIC`, `GBM`, `KIRC`, `LIHC`; `SARC` $0.0680$), median $-\log_{10}p_{\mathrm{perm}}=1.248$ (mean $1.299$, Silhouette $0.509$), beating `MIVS-OpenLoop` (CSV key `OpenLoop_MAVS`, `1.056` mean, `0.659` median) on `7/10` cohorts and reaching **`23/40`** significant across $k \in \{3,4,5,6\}$. (Trade-off honestly reported: parameter-free `MCGC` attains higher arithmetic mean `1.545` and Silhouette `0.795` on complete curated sets.)
2. **Incomplete Multi-Omics Retention (`partial_omics_v2.csv`, $10\%\text{--}50\%$ Missing Blocks)**: At $10\%$ missingness, MIVS-CL leads every competitor (`ARI=0.751`, `ACC=0.901`, $-\log_{10}p_{\mathrm{asymp}}=2.509$ vs.\ `NEMO` `0.708 / 0.861 / 2.346` and zero-imputed `MIVS-OpenLoop` `1.522`). At $30\%\text{--}50\%$, it preserves significant stratification (`2.099` and `1.351`, `1.447` for `DZ-PI`) while zero-imputed `SNF` (`0.959 -> 0.412`), `MIVS-OpenLoop` (`0.658`), and `Subtype-GAN` (`<0.02` ARI) collapse.
3. **External Clinical & Pathway Validation**: Aligns closely with BRCA PAM50 ($n=541$, $\chi^2=725.96$, $p=3.84\times 10^{-144}$, `97.6%` Basal purity in C3) and GBM CNS ($n=76$, $V=0.735$, purity `0.961`), retains independent Cox hazard ratios after Age & AJCC Stage adjustment in BIC ($c=0.797$, `C1 vs C5 HR=2.92`) and LIHC ($c=0.648$, `C4 vs C3 HR=1.85`), and enriches Reactome estrogen/ESR/ERBB4 signaling (`R-HSA-9018519`, $\mathrm{FDR}=1.77\times 10^{-8}$).
4. **Progressive Modality & Orthogonal Separation Ablations (`modality_ablation_v2.csv`, local ARM CPU)**: Removing orthogonal specific-subspace separation (`w/o Var. Sep.`) drops significant cohorts from `5/10` to `3/10`, median $-\log_{10}p_{\mathrm{perm}}$ to `0.681`, and Silhouette to `0.487`. Single-assay `miRNA` reaches `1/10` (`0.864` mean), while full tri-omics unlocks synergy on LIHC (`1.559` vs.\ $\le 0.860$ for all single/dual subsets) and closed-loop weighting assigns mean weights `Methy 0.494`, `mRNA 0.386`, and `miRNA 0.119` without survival labels.

---

## Local Build & Verification

Run inside this folder using the shared Python environment (`/Users/kral/Documents/Research/MAVS-Reliability-2026-11-05/.venv/bin/python -B`, or any activated env with the project dependencies):

```sh
/Users/kral/Documents/Research/MAVS-Reliability-2026-11-05/.venv/bin/python -B src/make_assets.py
cd manuscript && tectonic --keep-logs main.tex && cp main.pdf ../MIVS-CL_Incomplete_MultiOmics_IEEE.pdf && cd ..
/Users/kral/Documents/Research/MAVS-Reliability-2026-11-05/.venv/bin/python -B tests/smoke_test.py
/Users/kral/Documents/Research/MAVS-Reliability-2026-11-05/.venv/bin/python -B src/verify_paper.py
```

---

## Publication & Cross-Citation Ethics

- Strictly separated from `Paper2_CL-VSSC_ClosedLoop_Control` in problem formulation, figures, tables, theorems, and prose—never duplicate plots across submissions or submit overlapping manuscripts simultaneously.
- If submitting sequentially or hosting public repositories alongside peer review, explicitly disclose and cite any accepted/preprint companion work accurately rather than omitting related outputs.
