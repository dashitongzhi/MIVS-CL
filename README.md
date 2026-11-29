# Paper 1 — MIVS-CL: Scale-Invariant Orthogonal Variable Separation & Mask-Aware Consensus Graph Learning

Standalone 9-page IEEE Transactions manuscript, clinical/TCGA benchmark archives, figure/table generator, and Chinese study guide for **MIVS-CL** (*Mask-Aware Incomplete Multi-Omics Variable Separation with Closed-Loop Graph Learning*).

- **Target Venues**: *IEEE Journal of Biomedical and Health Informatics (JBHI)*, *IEEE/ACM Transactions on Computational Biology and Bioinformatics (TCBB)*, or *IEEE Transactions on Big Data (TBD)*
- **Compiled Manuscript (9 pages)**: [MIVS-CL_Incomplete_MultiOmics_IEEE.pdf](MIVS-CL_Incomplete_MultiOmics_IEEE.pdf) (SHA-256 identical to [manuscript/main.pdf](manuscript/main.pdf))
- **TeX Source & References (25 verified entries)**: [manuscript/main.tex](manuscript/main.tex), [manuscript/references.bib](manuscript/references.bib)
- **Chinese Formula & Defense Guide**: [STUDY_GUIDE_CN.md](STUDY_GUIDE_CN.md)

---

## Folder Contents

- `MIVS-CL_Incomplete_MultiOmics_IEEE.pdf`: Publication-ready 9-page `IEEEtran` manuscript (7 display equations, Algorithm 1, 5 figures, 5 tables).
- `manuscript/`: Self-contained LaTeX source (`main.tex`, `references.bib`, generated `figures/p1_fig1..5.pdf`, `tables/p1_tab1..5.tex`).
- `results_v2/`: `11` verified CSV/JSON files (`10` core NVIDIA A100-SXM4-40GB files covering the 10-TCGA pan-cancer survival benchmark ($N=3{,}113$, $1{,}235$ events, $5{,}000$ permutations), $k \in \{3,4,5,6\}$ sweeps, $10\%\text{--}50\%$ missing-omics retention, cBioPortal PAM50/CNS concordance, Age/Stage-adjusted Cox PH, and Reactome pathway enrichment; plus supplementary `modality_ablation_v2.csv` executed on local ARM CPU covering Single/Dual/Tri-omics and orthogonal specific-subspace ablations).
- `results_v3/`: `7` verified CSV/JSON files (`6` core benchmarks executed on **Google Colab NVIDIA Tesla T4**, `2,802.81 s` total GPU runtime, PyTorch `2.14.1+cu130`, `5,000` permutations: `incomplete_10tcga_v3.csv`, `real_partial_tcga_v3.csv`, `noise_scale_stress_v3.csv`, `convergence_v3.json`, `hyperparam_sensitivity_v3.csv`, `environment_v3.json`; plus `real_partial_leakage_v3.csv` auditing MNAR missingness-pattern mask leakage across all 10 real unaligned TCGA cohorts).
- `src/`: Solver (`cl_vssc.py`), incomplete SOTA baselines (`incomplete_sota.py` for `IMSC-AGL`, `GIMC`, `UEAF`), peer baselines (`baselines.py`), TCGA data loader (`tcga_loader.py`), TCGA/clinical/revision runners (`run_v2_tcga_suite.py`, `run_v2_clinical_bio.py`, `run_v2_modality_ablation.py`, `run_v3_revision_suite.py`, `run_v3_missingness_leakage.py`), figure/table builder (`make_assets.py`), and consistency checker (`verify_paper.py`).
- `tests/smoke_test.py`: Offline regression test verifying mask imputation, smooth weighting, operator-norm scaling, convergence tracking, and baselines (`ALL_V3_SMOKE_TESTS_PASSED`).

---

## Core Experimental Highlights (`results_v2/` & `results_v3/`)

1. **10-TCGA Clean Survival Benchmark (`results_v2/tcga_benchmark_v2.csv`)**: MIVS-CL (`CLVSSC(dead_zone=0.0)`) achieves $p_{\mathrm{perm}}<0.05$ across **5/10** cohorts (`AML`, `BIC`, `GBM`, `KIRC`, `LIHC`; `SARC` $0.0680$), median $-\log_{10}p_{\mathrm{perm}}=1.248$ (mean $1.299$, Silhouette $0.509$), beating `MIVS-OpenLoop` (CSV key `OpenLoop_MAVS`, `1.056` mean, `0.659` median) on `7/10` cohorts and reaching **`23/40`** significant across $k \in \{3,4,5,6\}$. (Trade-off honestly reported: parameter-free `MCGC` attains higher arithmetic mean `1.545` and Silhouette `0.795` on complete curated sets.)
2. **Extended 10-TCGA Incomplete SOTA & Real Partial Cohorts (`results_v3/`, Tesla T4)**:
   - **Missing-Block 10-TCGA (`incomplete_10tcga_v3.csv`, 10 cohorts $\times$ 3 seeds = 30 runs, 5,000 perms)**: Compared against native incomplete multi-view baselines (`IMSC-AGL`, `GIMC`, `UEAF`, `NEMO`) and zero-imputed (`MIVS-OpenLoop`, `SNF`): at `10%` missingness, MIVS-CL reaches `0.704 / 0.855 / 1.509` (`18/30` sig); at `30%`, MIVS-CL leads all 7 methods in both ARI retention (`0.431`) and mean survival significance (`1.597`, `17/30` sig vs. `1.454` NEMO, `1.573` UEAF, `1.297` IMSC-AGL, `1.251` GIMC, `0.768` SNF); at `50%`, MIVS-CL retains highest ARI (`0.261`) while UEAF attains higher permutation survival (`1.316`, `14/30` vs. `1.023`, `9/30`).
   - **Real Unaligned Partial TCGA & Missingness-Leakage Audit (`real_partial_tcga_v3.csv`, `real_partial_leakage_v3.csv`, $N_{\mathrm{total}}=4{,}824$, `1,708` partial-only across `10/10` cohorts)**: Raw missingness indicators correlate with survival under MNAR cohort structure (e.g., `KIRC` $-\log_{10}p=2.288$, $p=5.15\times 10^{-3}$; `SKCM` $p=1.69\times 10^{-24}$). Zero-imputed `SNF (0-imp)`'s `7/10` separation (`1.947`) coincides with severe missingness-mask leakage (`NMI=0.310`, Cramér's $V=0.413$, peaking at `0.490–0.672` on `BIC`/`KIRC`/`LUSC`/`OV`), whereas `MIVS-CL` achieves `4/10` significant (`1.497` mean, `0.980` median, `0.519` Silhouette, `6.599 s` T4 runtime) with nearly $10\times$ lower mask leakage (`NMI=0.031`, $V=0.144$, lower NMI than `IMSC-AGL` `0.038`, `UEAF` `0.040`, and `GIMC` `0.049`, and matching `NEMO` `0.030`).
3. **External Clinical & Pathway Validation (`results_v2/`)**: Aligns closely with BRCA PAM50 ($n=541$, $\chi^2=725.96$, $p=3.84\times 10^{-144}$, `97.6%` Basal purity in C3) and GBM CNS ($n=76$, $V=0.735$, purity `0.961`), retains independent Cox hazard ratios after Age & AJCC Stage adjustment in BIC ($c=0.797$, `C1 vs C5 HR=2.92`) and LIHC ($c=0.648$, `C4 vs C3 HR=1.85`), and enriches Reactome estrogen/ESR/ERBB4 signaling (`R-HSA-9018519`, $\mathrm{FDR}=1.77\times 10^{-8}$).
4. **Progressive Modality, Noise Stress, Convergence & Sensitivity (`results_v2/` + `results_v3/`)**:
   - **Modality & Var. Sep. Ablation (`modality_ablation_v2.csv`, local ARM CPU)**: Removing orthogonal specific-subspace separation (`w/o Var. Sep.`) drops significant cohorts from `5/10` to `3/10` (`0.681` median, `0.487` Silhouette); tri-omics unlocks synergy on LIHC (`1.559` vs. $\le 0.860$); closed-loop weights allocate `Methy 0.494`, `mRNA 0.386`, `miRNA 0.119`.
   - **Stress, Convergence & Sensitivity (`noise_scale_stress_v3.csv`, `convergence_v3.json`, `hyperparam_sensitivity_v3.csv`, Tesla T4)**: Under $\sigma=3.0$ / $50\%$ corruption, MIVS-CL suppresses the corrupted weight to `w=0.014` (`ARI=0.483`, $-\log_{10}p_{\mathrm{perm}}=1.823$); under $4\times$ replicated mRNA blocks, `ARI >= 0.970` with and without operator-norm scaling. Across 45 closed-loop iterations, relative subspace steps $\|\Delta Z\|_F/\|Z\|_F$ decay `24x-38x` (`0.184-0.232 -> 0.005-0.010`) alongside monotonic Lyapunov decrease (`BIC 0.712 -> 0.641`); fixed defaults achieve the peak sensitivity median (`1.249`, `5/10` sig).

---

## Venue & Submission Guidance

- **Primary Target**: *IEEE Journal of Biomedical and Health Informatics (JBHI)* — strongest biomedical positioning (TCGA clinical missingness, PAM50/CNS concordance, Age/Stage Cox PH, Reactome pathways, real unaligned partial TCGA cohorts).
- **Strong Alternatives**: *IEEE/ACM Transactions on Computational Biology and Bioinformatics (TCBB)* or *IEEE Transactions on Big Data (TBD)* (suitable if emphasizing incomplete graph learning and multi-view SOTA comparison against `IMSC-AGL` / `GIMC` / `UEAF`).
- **Scope Distinction**: Keep Paper 1 strictly focused on small/medium clinical oncology cohorts ($N \le 4{,}824$), incomplete assays, and biological interpretability, completely disjoint from Paper 2 (`CL-VSSC`, OFO control theory & 10k–300k single-cell hardware scaling).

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
