"""Stage C (v2): cBioPortal PAM50/Molecular Subtype Alignment, Multivariable Cox PH, and Reactome Pathway Enrichment."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import lifelines
import numpy as np
import pandas as pd
import requests
import torch
from lifelines import CoxPHFitter
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.stats import chi2_contingency, kruskal

_THIS_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for _cand in [str(_THIS_DIR), "/content", str(Path.cwd() / "src")]:
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

from tcga_loader import _dedup_by_priority, _read_r_omic_matrix  # noqa: E402


CBIO_STUDIES = {
    "BIC": "brca_tcga_pan_can_atlas_2018",
    "GBM": "gbm_tcga_pan_can_atlas_2018",
    "KIRC": "kirc_tcga_pan_can_atlas_2018",
    "LIHC": "lihc_tcga_pan_can_atlas_2018",
}


def fetch_cbioportal_clinical(study_id: str) -> pd.DataFrame:
    rows = []
    for ctype in ["PATIENT", "SAMPLE"]:
        url = f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType={ctype}&projection=SUMMARY&pageSize=100000"
        data = None
        for attempt in range(1, 4):
            try:
                resp = requests.get(url, timeout=45)
                resp.raise_for_status()
                data = resp.json()
                break
            except Exception as exc:
                print(f"    [warn] cBioPortal {study_id} {ctype} attempt {attempt} failed: {exc}", flush=True)
                if attempt < 3:
                    time.sleep(3)
        if data is None:
            continue
        for item in data:
            rows.append(
                {
                    "patientId": str(item.get("patientId", "")).upper(),
                    "attr": str(item.get("clinicalAttributeId", "")).upper(),
                    "val": str(item.get("value", "")),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()
    df = df.drop_duplicates(subset=["patientId", "attr"], keep="first")
    piv = df.pivot(index="patientId", columns="attr", values="val")
    return piv


def parse_stage(val: object) -> float:
    if not isinstance(val, str):
        return np.nan
    s = val.upper().strip()
    if "IV" in s:
        return 4.0
    if "III" in s:
        return 3.0
    if "II" in s:
        return 2.0
    if re.search(r"\bI\b|STAGE\s*I[ABC]?$", s):
        return 1.0
    return np.nan


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def main() -> None:
    work_dir = Path("/content") if Path("/content").exists() else Path.cwd()
    data_dir = work_dir / "tcga_benchmark_data"
    out_dir = work_dir / "results_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    assign_df = pd.read_csv(out_dir / "survival_assignments_v2.csv")

    concordance_rows = []
    cox_rows = []

    print("[Stage C] Querying cBioPortal PanCancer clinical data...", flush=True)
    for cohort, study in CBIO_STUDIES.items():
        clin = fetch_cbioportal_clinical(study)
        if clin.empty:
            print(f"  {cohort}: [warn] empty clinical response, skipping cBioPortal evaluation.", flush=True)
            continue
        sub = assign_df[assign_df["cohort"] == cohort].copy()
        sub["patient12"] = sub["sample_id"].astype(str).str[:12]
        merged = sub.merge(clin, left_on="patient12", right_index=True, how="left")
        print(f"  {cohort}: matched {merged[clin.columns[0]].notna().sum()}/{len(merged)} patients (attrs: {[c for c in clin.columns if any(k in c for k in ['SUBTYPE','AGE','STAGE'])][:8]})", flush=True)

        # 1. Subtype concordance (PAM50 for BIC, Subtype for GBM/etc.)
        sub_col = next((c for c in ["SUBTYPE", "BRCA_SUBTYPE_PAM50", "PAM50"] if c in merged.columns), None)
        if sub_col is not None:
            valid = merged[merged[sub_col].notna() & (~merged[sub_col].isin(["", "NA", "nan", "Not Available"]))].copy()
            if len(valid) >= 50 and valid[sub_col].nunique() >= 2:
                ct = pd.crosstab(valid["cl_vssc_cluster"], valid[sub_col])
                chi2, chi_p, _, _ = chi2_contingency(ct)
                n_v = len(valid)
                r_ct, c_ct = ct.shape
                cramer_v = float(np.sqrt(chi2 / max(1, n_v * (min(r_ct, c_ct) - 1))))
                purity = float(ct.max(axis=1).sum() / n_v)
                ari = float(adjusted_rand_score(valid[sub_col], valid["cl_vssc_cluster"]))
                nmi = float(normalized_mutual_info_score(valid[sub_col], valid["cl_vssc_cluster"]))
                concordance_rows.append(
                    {
                        "cohort": cohort,
                        "reference_attr": sub_col,
                        "n_matched": n_v,
                        "chi2": round(float(chi2), 2),
                        "chi2_p": float(chi_p),
                        "cramer_v": round(cramer_v, 4),
                        "purity": round(purity, 4),
                        "ari": round(ari, 4),
                        "nmi": round(nmi, 4),
                    }
                )
                if cohort == "BIC":
                    ct.to_csv(out_dir / "pam50_contingency_v2.csv")
                    print(f"    BIC PAM50: n={n_v}, chi2={chi2:.1f} (p={chi_p:.2e}), Cramer V={cramer_v:.3f}, purity={purity:.3f}, NMI={nmi:.3f}", flush=True)

        # 2. Multivariable Cox Proportional Hazards adjusted for Age & Pathologic Stage
        age_col = next((c for c in ["AGE", "DIAGNOSIS_AGE"] if c in merged.columns), None)
        stage_col = next((c for c in ["AJCC_PATHOLOGIC_TUMOR_STAGE", "PATHOLOGIC_STAGE", "CLINICAL_STAGE"] if c in merged.columns), None)
        if age_col is not None:
            df_cox = pd.DataFrame(
                {
                    "time": pd.to_numeric(merged["time"], errors="coerce") / 365.25,
                    "event": pd.to_numeric(merged["event"], errors="coerce"),
                    "cluster": merged["cl_vssc_cluster"].astype(int),
                    "age": pd.to_numeric(merged[age_col], errors="coerce"),
                }
            )
            has_stage = False
            if stage_col is not None:
                st = merged[stage_col].apply(parse_stage)
                if st.notna().sum() >= 0.6 * len(df_cox) and st.nunique() >= 2:
                    df_cox["stage"] = st
                    has_stage = True
            df_cox = df_cox.dropna()
            df_cox = df_cox[df_cox["time"] > 0]
            if len(df_cox) >= 80:
                df_cox["age_z"] = (df_cox["age"] - df_cox["age"].mean()) / max(df_cox["age"].std(), 1e-6)
                # Set lowest-mortality-rate cluster as reference
                ev_rates = df_cox.groupby("cluster")["event"].mean()
                ref_c = int(ev_rates.idxmin())
                other_cs = [int(c) for c in sorted(df_cox["cluster"].unique()) if int(c) != ref_c]
                design = pd.DataFrame({"time": df_cox["time"], "event": df_cox["event"], "age_per10y": df_cox["age"] / 10.0})
                if has_stage:
                    design["stage_I_IV"] = df_cox["stage"]
                for oc in other_cs:
                    design[f"cluster_{oc+1}_vs_{ref_c+1}"] = (df_cox["cluster"] == oc).astype(float)

                cph = CoxPHFitter(penalizer=0.02)
                cph.fit(design, duration_col="time", event_col="event")
                summ = cph.summary
                for term, r in summ.iterrows():
                    cox_rows.append(
                        {
                            "cohort": cohort,
                            "n_cox": len(df_cox),
                            "events_cox": int(df_cox["event"].sum()),
                            "has_stage": has_stage,
                            "term": term,
                            "coef": float(r["coef"]),
                            "hr": float(r["exp(coef)"]),
                            "ci95_low": float(r["exp(coef) lower 95%"]),
                            "ci95_high": float(r["exp(coef) upper 95%"]),
                            "p_value": float(r["p"]),
                            "concordance": float(cph.concordance_index_),
                        }
                    )
                print(f"    {cohort} Cox PH (n={len(df_cox)}, c-idx={cph.concordance_index_:.3f}, stage={has_stage})", flush=True)

    pd.DataFrame(concordance_rows).to_csv(out_dir / "subtype_concordance_v2.csv", index=False)
    pd.DataFrame(cox_rows).to_csv(out_dir / "clinical_cox_v2.csv", index=False)

    # 3. Differential expression & Reactome Pathway Enrichment on BIC and KIRC
    print("\n=== Stage C.3: Differential Expression & Reactome Enrichment ===", flush=True)
    reactome_rows = []
    for cohort in ["BIC", "KIRC"]:
        exp_path = data_dir / cohort.lower() / "exp"
        df_exp = _read_r_omic_matrix(exp_path)
        df_exp = _dedup_by_priority(df_exp, 12)
        sub = assign_df[assign_df["cohort"] == cohort].copy()
        sub["patient12"] = sub["sample_id"].astype(str).str[:12]
        common = [p for p in sub["patient12"] if p in df_exp.index]
        sub_al = sub.set_index("patient12").loc[common]
        X_mat = df_exp.loc[common].to_numpy(dtype=np.float64)
        if np.nanmin(X_mat) >= -1e-6 and np.nanmax(X_mat) > 50.0:
            X_mat = np.log2(1.0 + np.clip(X_mat, 0.0, None))
        vars_g = np.nanvar(X_mat, axis=0)
        cand_idx = np.argsort(vars_g)[-3000:]
        y_cl = sub_al["cl_vssc_cluster"].to_numpy()
        groups = [np.flatnonzero(y_cl == c) for c in np.unique(y_cl)]
        stats_rows = []
        for gi in cand_idx:
            col = X_mat[:, gi]
            samples = [col[g] for g in groups if len(g) >= 5]
            if len(samples) < 2:
                continue
            try:
                stat, pv = kruskal(*samples, nan_policy="omit")
                stats_rows.append((str(df_exp.columns[gi]), float(stat), float(pv)))
            except Exception:
                pass
        de_df = pd.DataFrame(stats_rows, columns=["gene", "kruskal_H", "p_value"]).dropna()
        de_df["fdr"] = benjamini_hochberg(de_df["p_value"].to_numpy())
        de_df = de_df.sort_values("p_value")
        top_genes = []
        for g in de_df["gene"].head(200):
            sym = str(g).split("|")[0].strip().strip('"').upper()
            if re.match(r"^[A-Z0-9\-]{2,15}$", sym) and sym != "?":
                top_genes.append(sym)
        top_genes = list(dict.fromkeys(top_genes))[:150]
        print(f"  {cohort}: submitting {len(top_genes)} DE genes (n_fdr<0.01={(de_df['fdr']<0.01).sum()}) to Reactome...", flush=True)

        rj = {}
        for attempt in range(1, 4):
            try:
                resp = requests.post(
                    "https://reactome.org/AnalysisService/identifiers/projection?pageSize=15&page=1",
                    data="\n".join(top_genes),
                    headers={"Content-Type": "text/plain"},
                    timeout=45,
                )
                resp.raise_for_status()
                rj = resp.json()
                break
            except Exception as exc:
                print(f"    [warn] Reactome {cohort} attempt {attempt} failed: {exc}", flush=True)
                if attempt < 3:
                    time.sleep(3)
        for pw in rj.get("pathways", [])[:15]:
            ent = pw.get("entities", {})
            reactome_rows.append(
                {
                    "cohort": cohort,
                    "stId": pw.get("stId"),
                    "pathway_name": pw.get("name"),
                    "entities_found": ent.get("found"),
                    "entities_total": ent.get("total"),
                    "p_value": ent.get("pValue"),
                    "fdr": ent.get("fdr"),
                }
            )
    pd.DataFrame(reactome_rows).to_csv(out_dir / "reactome_pathways_v2.csv", index=False)

    # Combine environment & metadata into out_dir / environment_v2.json
    env_info: Dict[str, object] = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "lifelines_version": lifelines.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cpu_count": os.cpu_count(),
    }
    stage_a_env = out_dir / "stage_a_env.json"
    if stage_a_env.exists():
        env_info.update(json.loads(stage_a_env.read_text()))
    stage_b_meta = out_dir / "stage_b_meta.json"
    if stage_b_meta.exists():
        env_info["singlecell_datasets"] = json.loads(stage_b_meta.read_text())
    (out_dir / "environment_v2.json").write_text(json.dumps(env_info, indent=2))

    # Create final results_v2 archive on /content/
    zip_path = Path(shutil.make_archive(str(work_dir / "cl_vssc_results_v2"), "zip", out_dir))
    print(f"STAGE_C_COMPLETE: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
