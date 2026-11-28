"""Supplementary v2 ablation: progressive Single/Dual/Tri-omics integration and orthogonal specific-subspace separation across 10 TCGA cohorts."""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from baselines import evaluate_clustering  # noqa: E402
from cl_vssc import CLVSSC, get_device  # noqa: E402
from tcga_loader import CANONICAL_K, COHORTS, load_tcga_cohort  # noqa: E402


DEFAULT_CACHE = Path(
    "/Users/kral/.gemini/antigravity/brain/095c203e-3c30-43b0-a34f-93d9fb5aad45/scratch/tcga_cache"
)


def main() -> None:
    root_dir = _THIS_DIR.parent
    out_dir = root_dir / "results_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = DEFAULT_CACHE
    data_dir.mkdir(parents=True, exist_ok=True)

    dev = get_device()
    dev_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.processor() or platform.machine()})"
    print(f"[Modality Ablation] Python {platform.python_version()} | PyTorch {torch.__version__} | {dev} ({dev_label})", flush=True)

    rows: List[Dict[str, object]] = []
    for cohort in COHORTS:
        views, surv_df, sample_ids, _ = load_tcga_cohort(cohort, data_dir, top_features=2000)
        k_c = CANONICAL_K[cohort]

        configs: List[Tuple[str, List[np.ndarray], Dict[str, object]]] = [
            ("mRNA", [views[0]], {"use_feedback": False}),
            ("Methy", [views[1]], {"use_feedback": False}),
            ("miRNA", [views[2]], {"use_feedback": False}),
            ("mRNA+Methy", [views[0], views[1]], {}),
            ("mRNA+miRNA", [views[0], views[2]], {}),
            ("Methy+miRNA", [views[1], views[2]], {}),
            ("w/o Var. Sep.", views, {"use_variable_separation": False}),
            ("Tri-omics (MIVS-CL)", views, {}),
        ]

        print(f"  Running {cohort.upper()} (n={len(sample_ids)}, k={k_c})...", flush=True)
        for cfg_name, cfg_views, extra_kw in configs:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            model = CLVSSC(k_c, dead_zone=0.0, seed=42, **extra_kw)
            out = model.fit(cfg_views)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.time() - t0

            metrics = evaluate_clustering(
                out["labels"],
                survival_df=surv_df,
                embedding=out.get("F"),
                compute_perm=True,
                n_perm=5000,
                perm_seed=42,
            )
            rows.append(
                {
                    "cohort": cohort.upper(),
                    "config": cfg_name,
                    "n_views": len(cfg_views),
                    "n_samples": len(sample_ids),
                    "n_events": int(surv_df["event"].sum()),
                    "k": k_c,
                    "neg_log10_p": metrics.get("neg_log10_p", 0.0),
                    "logrank_p": metrics.get("logrank_p", 1.0),
                    "neg_log10_perm_p": metrics.get("neg_log10_perm_p", 0.0),
                    "perm_p": metrics.get("perm_p", 1.0),
                    "silhouette": metrics.get("silhouette", np.nan),
                    "runtime_sec": round(elapsed, 4),
                    "device": dev_label,
                }
            )

    df = pd.DataFrame(rows)
    out_csv = out_dir / "modality_ablation_v2.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}", flush=True)

    summary = (
        df.groupby("config", sort=False)
        .agg(
            sig_perm=("perm_p", lambda s: int((s < 0.05).sum())),
            mean_perm=("neg_log10_perm_p", "mean"),
            median_perm=("neg_log10_perm_p", "median"),
            mean_sil=("silhouette", "mean"),
        )
        .reset_index()
    )
    print("\n=== Modality & Variable-Separation Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
