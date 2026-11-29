"""Audit missingness-pattern leakage (NMI, ARI, Cramer's V) on real unaligned partial TCGA cohorts."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from lifelines.statistics import multivariate_logrank_test
from scipy.stats import chi2_contingency
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from baselines import run_nemo, run_snf  # noqa: E402
from cl_vssc import CLVSSC  # noqa: E402
from incomplete_sota import run_gimc, run_imsc_agl, run_ueaf  # noqa: E402
from run_v3_revision_suite import load_tcga_cohort_partial  # noqa: E402
from tcga_loader import CANONICAL_K, COHORTS, download_and_extract_cohort  # noqa: E402


def _cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    ct = pd.crosstab(a, b)
    r, c = ct.shape
    denom = ct.to_numpy().sum() * min(r - 1, c - 1)
    if denom <= 0:
        return 0.0
    chi2 = float(chi2_contingency(ct)[0])
    return float(np.sqrt(max(0.0, chi2 / denom)))


def main() -> None:
    root_dir = _THIS_DIR.parent
    out_dir = root_dir / "results_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/tmp/paper1_tcga_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        t0 = time.time()
        print(f"Pre-downloading 10 TCGA archives into {cache_dir} (5 workers)...", flush=True)
        with ThreadPoolExecutor(max_workers=5) as ex:
            list(ex.map(lambda c: download_and_extract_cohort(c, cache_dir), COHORTS))
        print(f"Archives ready in {time.time() - t0:.1f}s.", flush=True)

        methods = {
            "MIVS-CL": lambda v, k, m: CLVSSC(k, dead_zone=0.0, seed=42).fit(v, masks=m),
            "NEMO": lambda v, k, m: run_nemo(v, k, masks=m, seed=42),
            "IMSC-AGL": lambda v, k, m: run_imsc_agl(v, k, masks=m, seed=42),
            "GIMC": lambda v, k, m: run_gimc(v, k, masks=m, seed=42),
            "UEAF": lambda v, k, m: run_ueaf(v, k, masks=m, seed=42),
            "SNF (0-imp)": lambda v, k, m: run_snf(v, k, seed=42),
        }

        rows: List[Dict[str, object]] = []
        for cohort in COHORTS:
            views_p, masks_p, surv_p, _, meta_p = load_tcga_cohort_partial(cohort, cache_dir, top_features=2000)
            k_c = CANONICAL_K[cohort]
            pattern_id = (
                masks_p[0].astype(int) * 4
                + masks_p[1].astype(int) * 2
                + masks_p[2].astype(int)
            )
            n_patterns = int(len(np.unique(pattern_id)))
            if n_patterns >= 2:
                res = multivariate_logrank_test(surv_p["time"], pattern_id, surv_p["event"])
                p_pat = float(max(res.p_value, 1e-300))
                neg_pat = float(-np.log10(p_pat))
            else:
                p_pat, neg_pat = 1.0, 0.0

            print(
                f"  [{cohort.upper():4s}] n_total={meta_p['n_total']} n_partial={meta_p['n_partial']} "
                f"patterns={n_patterns} pattern_surv_-log10p={neg_pat:.3f} (p={p_pat:.3e})",
                flush=True,
            )

            for m_name, fn in methods.items():
                out = fn(views_p, k_c, masks_p)
                labels = np.asarray(out["labels"], dtype=int)
                nmi = float(normalized_mutual_info_score(pattern_id, labels))
                ari = float(adjusted_rand_score(pattern_id, labels))
                cv = _cramers_v(pattern_id, labels)
                rows.append(
                    {
                        "cohort": cohort.upper(),
                        "n_total": int(meta_p["n_total"]),
                        "n_complete": int(meta_p["n_complete"]),
                        "n_partial": int(meta_p["n_partial"]),
                        "n_patterns": n_patterns,
                        "pattern_surv_p": p_pat,
                        "pattern_surv_neg_log10_p": neg_pat,
                        "method": m_name,
                        "leakage_nmi": nmi,
                        "leakage_ari": ari,
                        "leakage_cramers_v": cv,
                    }
                )

        df = pd.DataFrame(rows)
        out_csv = out_dir / "real_partial_leakage_v3.csv"
        df.to_csv(out_csv, index=False)
        print(f"\nSaved {len(df)} rows -> {out_csv}", flush=True)
        print("\n=== Mean Leakage Across All 10 Cohorts ===", flush=True)
        print(
            df.groupby("method", sort=False)[["leakage_nmi", "leakage_cramers_v", "leakage_ari"]]
            .mean()
            .round(4)
            .to_string(),
            flush=True,
        )
        hi = df[df["n_partial"] >= 20]
        print(f"\n=== Mean Leakage on Substantial-Partial Cohorts (n_partial >= 20, {hi['cohort'].nunique()} cohorts) ===", flush=True)
        print(
            hi.groupby("method", sort=False)[["leakage_nmi", "leakage_cramers_v", "leakage_ari"]]
            .mean()
            .round(4)
            .to_string(),
            flush=True,
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"Cleaned temporary cache {cache_dir}", flush=True)


if __name__ == "__main__":
    main()
