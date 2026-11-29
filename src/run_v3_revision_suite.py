"""Stage v3 Revision Suite on GPU: Incomplete-view SOTA baselines (IMSC-AGL, GIMC, UEAF),
real unaligned partial TCGA cohorts, noise/scale stress, convergence trajectories, and hyperparameter sensitivity."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lifelines
import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for _cand in [str(_THIS_DIR), "/content/paper1", str(Path.cwd() / "src")]:
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

from baselines import (  # noqa: E402
    corrupt_view,
    evaluate_clustering,
    run_mcgc,
    run_nemo,
    run_openloop_mavs,
    run_snf,
)
from cl_vssc import CLVSSC, get_device  # noqa: E402
from incomplete_sota import run_gimc, run_imsc_agl, run_ueaf  # noqa: E402
from tcga_loader import (  # noqa: E402
    CANONICAL_K,
    COHORTS,
    _dedup_by_priority,
    _read_r_omic_matrix,
    _read_survival_table,
    download_and_extract_cohort,
    load_tcga_cohort,
)


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def permutation_logrank_p_fast(
    times: np.ndarray,
    events: np.ndarray,
    labels: np.ndarray,
    n_perm: int = 5000,
    seed: int = 42,
    device: torch.device | None = None,
) -> float:
    """Exact GPU/CPU batched 5,000-permutation multivariate log-rank p-value matching baselines.permutation_logrank_p."""
    dev = device if device is not None else get_device()
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=np.float64)
    labels = np.asarray(labels)
    valid = np.isfinite(times) & np.isfinite(events) & (times > 0)
    times, events, labels = times[valid], events[valid], labels[valid]
    _, inv = np.unique(labels, return_inverse=True)
    K = int(inv.max()) + 1 if len(inv) > 0 else 0
    t_ev = np.unique(times[events > 0.5])
    if K < 2 or len(t_ev) == 0:
        return 1.0

    R = (times[None, :] >= t_ev[:, None]).astype(np.float64)
    N_m = np.maximum(R.sum(axis=1), 1e-12)
    O_m = np.array([events[times == t].sum() for t in t_ev], dtype=np.float64)
    factor_m = np.where(N_m > 1.0, O_m * (N_m - O_m) / np.maximum(N_m - 1.0, 1.0), 0.0)

    obs_minus_exp = torch.tensor(events - ((O_m / N_m) @ R), dtype=torch.float64, device=dev)
    diag_w = torch.tensor((factor_m / N_m) @ R, dtype=torch.float64, device=dev)
    R_scaled = torch.tensor((np.sqrt(np.maximum(factor_m, 0.0)) / N_m)[:, None] * R, dtype=torch.float64, device=dev)

    n = len(times)
    G_obs = torch.zeros((1, n, K), dtype=torch.float64, device=dev)
    G_obs[0, torch.arange(n, device=dev), torch.tensor(inv, dtype=torch.long, device=dev)] = 1.0

    def _stats_batch(G_b: torch.Tensor) -> torch.Tensor:
        Z = torch.einsum("n,bnk->bk", obs_minus_exp, G_b)
        dval = torch.einsum("n,bnk->bk", diag_w, G_b)
        U = torch.einsum("mn,bnk->bmk", R_scaled, G_b)
        V = -torch.einsum("bmk,bml->bkl", U, U)
        idx = torch.arange(K, device=dev)
        V[:, idx, idx] += dval
        Z_r = Z[:, :-1]
        V_r = V[:, :-1, :-1] + 1e-12 * torch.eye(K - 1, dtype=torch.float64, device=dev).unsqueeze(0)
        sol = torch.linalg.solve(V_r, Z_r.unsqueeze(-1)).squeeze(-1)
        st = torch.sum(Z_r * sol, dim=1)
        return torch.nan_to_num(st, nan=0.0, posinf=0.0, neginf=0.0)

    T_obs = float(_stats_batch(G_obs)[0].item())
    rng = np.random.default_rng(seed)
    G_base = G_obs[0]
    ge_count = 0
    batch_size = 1000
    done = 0
    while done < n_perm:
        bs = min(batch_size, n_perm - done)
        perms = torch.tensor(np.argsort(rng.random((bs, n)), axis=1), dtype=torch.long, device=dev)
        G_b = G_base[perms]
        T_p = _stats_batch(G_b)
        ge_count += int((T_p >= T_obs - 1e-12).sum().item())
        done += bs
    return float((1 + ge_count) / (1 + n_perm))


def eval_with_fast_perm(
    labels: np.ndarray,
    surv_df: pd.DataFrame,
    true_labels: np.ndarray | None = None,
    embedding: np.ndarray | None = None,
    device: torch.device | None = None,
) -> Dict[str, float]:
    metrics = evaluate_clustering(labels, true_labels=true_labels, survival_df=surv_df, embedding=embedding, compute_perm=False)
    pp = permutation_logrank_p_fast(surv_df["time"].to_numpy(), surv_df["event"].to_numpy(), labels, n_perm=5000, seed=42, device=device)
    metrics["perm_p"] = pp
    metrics["neg_log10_perm_p"] = float(-np.log10(max(pp, 1e-300)))
    return metrics


def load_tcga_cohort_partial(
    cohort: str,
    data_dir: Path,
    top_features: int = 2000,
) -> Tuple[List[np.ndarray], List[np.ndarray], pd.DataFrame, List[str], Dict[str, object]]:
    """Load union of 12-char TCGA patients with survival and >=1 observed omics modality."""
    c_dir = download_and_extract_cohort(cohort, data_dir)
    om12: Dict[str, pd.DataFrame] = {}
    for mod in ["exp", "methy", "mirna"]:
        df = _read_r_omic_matrix(c_dir / mod)
        om12[mod] = _dedup_by_priority(df, 12)
    sv12 = _dedup_by_priority(_read_survival_table(c_dir / "survival"), 12)

    s_exp, s_met, s_mir = set(om12["exp"].index), set(om12["methy"].index), set(om12["mirna"].index)
    s_all = sorted(set(sv12.index) & (s_exp | s_met | s_mir))
    s_complete = set(sv12.index) & s_exp & s_met & s_mir

    surv_final = sv12.loc[s_all].reset_index(drop=True)
    n_total = len(s_all)
    n_comp = len(s_complete)
    n_part = n_total - n_comp

    views: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    mod_obs = {}

    for mod in ["exp", "methy", "mirna"]:
        obs_ids = [pid for pid in s_all if pid in om12[mod].index]
        mask = np.array([pid in om12[mod].index for pid in s_all], dtype=bool)
        mod_obs[mod] = len(obs_ids)

        sub = om12[mod].loc[obs_ids].copy()
        sub = sub.dropna(axis=1, how="all")
        med = sub.median(axis=0)
        sub = sub.fillna(med).fillna(0.0)

        vals = sub.to_numpy(dtype=np.float64)
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        if mod in ("exp", "mirna") and vmin >= -1e-6 and vmax > 50.0:
            vals = np.log2(1.0 + np.clip(vals, 0.0, None))

        var = vals.var(axis=0)
        keep_mask = var > 1e-10
        vals = vals[:, keep_mask]
        var = var[keep_mask]
        if vals.shape[1] > top_features:
            top_idx = np.argsort(var)[-top_features:]
            top_idx.sort()
            vals = vals[:, top_idx]

        padded = np.zeros((n_total, vals.shape[1]), dtype=np.float32)
        padded[mask] = vals.astype(np.float32)
        views.append(padded)
        masks.append(mask)

    total_entries = 3 * n_total
    missing_entries = sum(int((~m).sum()) for m in masks)
    meta = {
        "cohort": cohort.upper(),
        "canonical_k": CANONICAL_K[cohort],
        "n_total": n_total,
        "n_complete": n_comp,
        "n_partial": n_part,
        "n_events": int(surv_final["event"].sum()),
        "obs_exp": mod_obs["exp"],
        "obs_methy": mod_obs["methy"],
        "obs_mirna": mod_obs["mirna"],
        "missing_entry_frac": float(missing_entries / max(1, total_entries)),
    }
    return views, masks, surv_final, s_all, meta


def inject_correlated_block_imbalance(views: List[np.ndarray], view_idx: int = 0, dup_factor: int = 4, seed: int = 0) -> List[np.ndarray]:
    """Expand view_idx with correlated replicated features (plus tiny jitter) to create strong spectral scale imbalance."""
    rng = np.random.default_rng(seed)
    out = [np.array(v, copy=True, dtype=np.float32) for v in views]
    base = out[view_idx]
    blocks = [base]
    f_std = np.where(base.std(axis=0, keepdims=True) < 1e-6, 1.0, base.std(axis=0, keepdims=True))
    for _ in range(dup_factor - 1):
        blocks.append((base + rng.normal(0.0, 0.05, size=base.shape).astype(np.float32) * f_std).astype(np.float32))
    out[view_idx] = np.concatenate(blocks, axis=1).astype(np.float32)
    return out


def main() -> None:
    t_start = time.time()
    work_dir = Path("/content/paper1") if Path("/content/paper1").exists() else _THIS_DIR.parent
    data_dir = work_dir / "tcga_benchmark_data"
    out_dir = work_dir / "results_v3"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = get_device()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[v3 Revision Suite] Python {platform.python_version()} | PyTorch {torch.__version__} | {dev} ({gpu_name})", flush=True)

    # Parallel download of all 10 TCGA archives before sequential parsing
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda c: download_and_extract_cohort(c, data_dir), COHORTS))
    print("  All 10 TCGA archives downloaded & extracted.", flush=True)

    # Load clean 10 TCGA cohorts
    clean_loaded: Dict[str, tuple] = {}
    for cohort in COHORTS:
        views, surv_df, ids, meta = load_tcga_cohort(cohort, data_dir, top_features=2000)
        clean_loaded[cohort] = (views, surv_df, ids, meta)
        print(f"  [Clean] {cohort.upper():4s}: n={meta['n_samples']:3d}, events={meta['n_events']:3d}", flush=True)

    # ------------------------------------------------------------------
    # Exp 1: All 10 TCGA Incomplete Benchmark (10/30/50% x 3 seeds, 5000 perms)
    # ------------------------------------------------------------------
    exp1_csv = out_dir / "incomplete_10tcga_v3.csv"
    if not exp1_csv.exists():
        print("\n=== Exp 1: 10-TCGA Incomplete SOTA Benchmark (5,000 perms) ===", flush=True)
        inc_methods = {
            "MIVS-CL": lambda v, k, m: CLVSSC(k, dead_zone=0.0, seed=42).fit(v, masks=m),
            "NEMO": lambda v, k, m: run_nemo(v, k, masks=m, seed=42),
            "IMSC-AGL": lambda v, k, m: run_imsc_agl(v, k, masks=m, seed=42),
            "GIMC": lambda v, k, m: run_gimc(v, k, masks=m, seed=42),
            "UEAF": lambda v, k, m: run_ueaf(v, k, masks=m, seed=42),
            "MIVS-OpenLoop (0-imp)": lambda v, k, m: run_openloop_mavs(v, k, seed=42),
            "SNF (0-imp)": lambda v, k, m: run_snf(v, k, seed=42),
        }
        rows1 = []
        for cohort in COHORTS:
            clean_views, surv_df, _, _ = clean_loaded[cohort]
            k_c = CANONICAL_K[cohort]
            n = clean_views[0].shape[0]
            clean_refs = {m_name: fn(clean_views, k_c, None)["labels"] for m_name, fn in inc_methods.items()}
            for mr in [0.10, 0.30, 0.50]:
                for s_seed in [0, 1, 2]:
                    rng = np.random.default_rng(500 + int(mr * 100) + s_seed)
                    masks = [rng.random(n) >= mr for _ in range(3)]
                    for i in range(n):
                        if not any(m[i] for m in masks):
                            masks[int(rng.integers(0, 3))][i] = True
                    views_p = []
                    for v_i in range(3):
                        arr = np.array(clean_views[v_i], copy=True, dtype=np.float32)
                        arr[~masks[v_i]] = 0.0
                        views_p.append(arr)
                    for m_name, fn in inc_methods.items():
                        sync_cuda()
                        t0 = time.time()
                        out = fn(views_p, k_c, masks)
                        sync_cuda()
                        elapsed = time.time() - t0
                        metrics = eval_with_fast_perm(
                            out["labels"],
                            surv_df=surv_df,
                            true_labels=clean_refs[m_name],
                            embedding=out.get("F"),
                            device=dev,
                        )
                        rows1.append(
                            {
                                "cohort": cohort.upper(),
                                "missing_rate": mr,
                                "seed": s_seed,
                                "method": m_name,
                                "clean_retention_ari": metrics.get("ari", 1.0),
                                "clean_retention_acc": metrics.get("acc", 1.0),
                                "neg_log10_p": metrics.get("neg_log10_p", 0.0),
                                "neg_log10_perm_p": metrics.get("neg_log10_perm_p", 0.0),
                                "perm_p": metrics.get("perm_p", 1.0),
                                "silhouette": metrics.get("silhouette", np.nan),
                                "runtime_sec": round(elapsed, 4),
                            }
                        )
            print(f"  [Exp1] {cohort.upper()} done", flush=True)
        df1 = pd.DataFrame(rows1)
        df1.to_csv(exp1_csv, index=False)
        print(df1.groupby(["missing_rate", "method"])[["clean_retention_ari", "clean_retention_acc", "neg_log10_perm_p"]].mean().round(3).to_string(), flush=True)

    # ------------------------------------------------------------------
    # Exp 2: Real Unaligned Partial TCGA Cohorts (5,000 perms)
    # ------------------------------------------------------------------
    exp2_csv = out_dir / "real_partial_tcga_v3.csv"
    if not exp2_csv.exists():
        print("\n=== Exp 2: Real Unaligned Partial TCGA Cohorts ===", flush=True)
        real_methods = {
            "MIVS-CL": lambda v, k, m: CLVSSC(k, dead_zone=0.0, seed=42).fit(v, masks=m),
            "NEMO": lambda v, k, m: run_nemo(v, k, masks=m, seed=42),
            "IMSC-AGL": lambda v, k, m: run_imsc_agl(v, k, masks=m, seed=42),
            "GIMC": lambda v, k, m: run_gimc(v, k, masks=m, seed=42),
            "UEAF": lambda v, k, m: run_ueaf(v, k, masks=m, seed=42),
            "SNF (0-imp)": lambda v, k, m: run_snf(v, k, seed=42),
        }
        rows2 = []
        for cohort in COHORTS:
            views_p, masks_p, surv_p, _, meta_p = load_tcga_cohort_partial(cohort, data_dir, top_features=2000)
            k_c = CANONICAL_K[cohort]
            print(
                f"  [Partial TCGA] {cohort.upper():4s}: total={meta_p['n_total']}, complete={meta_p['n_complete']}, "
                f"partial_only={meta_p['n_partial']}, miss_frac={meta_p['missing_entry_frac']:.3f}",
                flush=True,
            )
            for m_name, fn in real_methods.items():
                sync_cuda()
                t0 = time.time()
                out = fn(views_p, k_c, masks_p)
                sync_cuda()
                elapsed = time.time() - t0
                metrics = eval_with_fast_perm(
                    out["labels"],
                    surv_df=surv_p,
                    embedding=out.get("F"),
                    device=dev,
                )
                rows2.append(
                    {
                        "cohort": cohort.upper(),
                        "n_total": meta_p["n_total"],
                        "n_complete": meta_p["n_complete"],
                        "n_partial": meta_p["n_partial"],
                        "n_events": meta_p["n_events"],
                        "missing_entry_frac": round(meta_p["missing_entry_frac"], 4),
                        "method": m_name,
                        "neg_log10_p": metrics.get("neg_log10_p", 0.0),
                        "neg_log10_perm_p": metrics.get("neg_log10_perm_p", 0.0),
                        "perm_p": metrics.get("perm_p", 1.0),
                        "silhouette": metrics.get("silhouette", np.nan),
                        "runtime_sec": round(elapsed, 4),
                    }
                )
        df2 = pd.DataFrame(rows2)
        df2.to_csv(exp2_csv, index=False)
        part_only = df2[df2["n_partial"] > 0]
        print("  Summary over cohorts with n_partial > 0:")
        print(part_only.groupby("method")[["neg_log10_perm_p", "silhouette"]].agg(["mean", "median"]).round(3).to_string(), flush=True)

    # ------------------------------------------------------------------
    # Exp 3: Corrupted-Modality & Scale-Imbalance Stress Tests
    # ------------------------------------------------------------------
    exp3_csv = out_dir / "noise_scale_stress_v3.csv"
    if not exp3_csv.exists():
        print("\n=== Exp 3: Corrupted-Modality & Scale-Imbalance Stress ===", flush=True)
        stress_cohorts = ["bic", "gbm", "kirc", "lihc"]
        stress_methods = {
            "MIVS-CL": lambda v, k: CLVSSC(k, dead_zone=0.0, seed=42).fit(v),
            "Uniform (w/o FB)": lambda v, k: CLVSSC(k, use_feedback=False, seed=42).fit(v),
            "MIVS-OpenLoop": lambda v, k: run_openloop_mavs(v, k, seed=42),
            "MCGC": lambda v, k: run_mcgc(v, k, seed=42),
            "NEMO": lambda v, k: run_nemo(v, k, seed=42),
            "SNF": lambda v, k: run_snf(v, k, seed=42),
        }
        rows3 = []
        for cohort in stress_cohorts:
            clean_views, surv_df, _, _ = clean_loaded[cohort]
            k_c = CANONICAL_K[cohort]
            clean_refs = {m_name: fn(clean_views, k_c)["labels"] for m_name, fn in stress_methods.items()}
            # 3a: Corrupted view (sigma=3.0, dropout=0.5)
            for v_idx, mod_lbl in [(0, "mRNA"), (1, "Methy"), (2, "miRNA")]:
                for s_seed in [0, 1, 2]:
                    v_corr = corrupt_view(clean_views, view_idx=v_idx, noise_std=3.0, dropout_rate=0.50, seed=700 + 10 * v_idx + s_seed)
                    for m_name, fn in stress_methods.items():
                        out = fn(v_corr, k_c)
                        metrics = eval_with_fast_perm(
                            out["labels"], surv_df=surv_df, true_labels=clean_refs[m_name], embedding=out.get("F"), device=dev
                        )
                        w_c = float(out["final_weights"][v_idx]) if "final_weights" in out else np.nan
                        rows3.append(
                            {
                                "experiment": "noise_corruption",
                                "cohort": cohort.upper(),
                                "target_view": mod_lbl,
                                "seed": s_seed,
                                "method": m_name,
                                "clean_retention_ari": metrics.get("ari", 1.0),
                                "neg_log10_perm_p": metrics.get("neg_log10_perm_p", 0.0),
                                "perm_p": metrics.get("perm_p", 1.0),
                                "w_target": w_c,
                            }
                        )
            # 3b: Correlated feature-block spectral scale imbalance (4x replication of mRNA)
            for s_seed in [0, 1, 2]:
                v_imb = inject_correlated_block_imbalance(clean_views, view_idx=0, dup_factor=4, seed=900 + s_seed)
                ref_op = CLVSSC(k_c, dead_zone=0.0, use_op_norm=True, seed=42).fit(clean_views)["labels"]
                ref_noop = CLVSSC(k_c, dead_zone=0.0, use_op_norm=False, seed=42).fit(clean_views)["labels"]
                for m_name, kw, ref in [
                    ("MIVS-CL (OpNorm)", {"use_op_norm": True}, ref_op),
                    ("MIVS-CL (w/o OpNorm)", {"use_op_norm": False}, ref_noop),
                ]:
                    out = CLVSSC(k_c, dead_zone=0.0, seed=42, **kw).fit(v_imb)
                    metrics = eval_with_fast_perm(
                        out["labels"], surv_df=surv_df, true_labels=ref, embedding=out.get("F"), device=dev
                    )
                    rows3.append(
                        {
                            "experiment": "scale_imbalance",
                            "cohort": cohort.upper(),
                            "target_view": "mRNA_4x",
                            "seed": s_seed,
                            "method": m_name,
                            "clean_retention_ari": metrics.get("ari", 1.0),
                            "neg_log10_perm_p": metrics.get("neg_log10_perm_p", 0.0),
                            "perm_p": metrics.get("perm_p", 1.0),
                            "w_target": float(out["final_weights"][0]),
                        }
                    )
            print(f"  [Exp3] {cohort.upper()} done", flush=True)
        df3 = pd.DataFrame(rows3)
        df3.to_csv(exp3_csv, index=False)
        print(df3.groupby(["experiment", "method"])[["clean_retention_ari", "neg_log10_perm_p", "w_target"]].mean().round(3).to_string(), flush=True)

    # ------------------------------------------------------------------
    # Exp 4: Empirical Convergence Trajectories & Hyperparameter Sensitivity
    # ------------------------------------------------------------------
    conv_json = out_dir / "convergence_v3.json"
    sens_csv = out_dir / "hyperparam_sensitivity_v3.csv"
    if not (conv_json.exists() and sens_csv.exists()):
        print("\n=== Exp 4: Convergence & Hyperparameter Sensitivity ===", flush=True)
        traj = {}
        for cohort in ["aml", "bic", "gbm", "kirc", "lihc"]:
            views, _, _, _ = clean_loaded[cohort]
            out = CLVSSC(CANONICAL_K[cohort], dead_zone=0.0, seed=42).fit(views)
            traj[cohort.upper()] = {
                "lyapunov_history": [float(x) for x in out["lyapunov_history"]],
                "delta_z_history": [float(x) for x in out["delta_z_history"]],
                "spectral_gap_history": [float(x) for x in out["spectral_gap_history"]],
                "weights_history": [[float(y) for y in row] for row in out["weights_history"]],
            }
        conv_json.write_text(json.dumps(traj, indent=2))

        sweeps = [
            ("tau", 0.10, {"tau": 0.10}),
            ("tau", 0.20, {"tau": 0.20}),
            ("tau", 0.40, {"tau": 0.40}),
            ("eta_w", 0.15, {"eta_w": 0.15}),
            ("eta_w", 0.30, {"eta_w": 0.30}),
            ("eta_w", 0.50, {"eta_w": 0.50}),
            ("lambda_Z", 1.0, {"lambda_z": 1.0}),
            ("lambda_Z", 2.0, {"lambda_z": 2.0}),
            ("lambda_Z", 4.0, {"lambda_z": 4.0}),
            ("gamma_prune", 0.0, {"use_spectral_control": False}),
            ("gamma_prune", 0.14, {"gamma_prune": 0.14}),
            ("gamma_prune", 0.28, {"gamma_prune": 0.28}),
            ("r_shared", 16, {"shared_dim": 16}),
            ("r_shared", 24, {"shared_dim": 24}),
            ("r_shared", 32, {"shared_dim": 32}),
        ]
        rows4 = []
        for cohort in COHORTS:
            views, surv_df, _, _ = clean_loaded[cohort]
            k_c = CANONICAL_K[cohort]
            for param_name, param_val, kw in sweeps:
                out = CLVSSC(k_c, dead_zone=0.0, seed=42, **kw).fit(views)
                metrics = eval_with_fast_perm(
                    out["labels"], surv_df=surv_df, embedding=out.get("F"), device=dev
                )
                rows4.append(
                    {
                        "cohort": cohort.upper(),
                        "param_name": param_name,
                        "param_val": param_val,
                        "neg_log10_perm_p": metrics.get("neg_log10_perm_p", 0.0),
                        "perm_p": metrics.get("perm_p", 1.0),
                        "silhouette": metrics.get("silhouette", np.nan),
                    }
                )
        df4 = pd.DataFrame(rows4)
        df4.to_csv(sens_csv, index=False)
        print(
            df4.groupby(["param_name", "param_val"])
            .agg(sig_cnt=("perm_p", lambda s: int((s < 0.05).sum())), mean_perm=("neg_log10_perm_p", "mean"), med_perm=("neg_log10_perm_p", "median"), mean_sil=("silhouette", "mean"))
            .round(3)
            .to_string(),
            flush=True,
        )

    env = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "lifelines_version": lifelines.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "total_sec": round(time.time() - t_start, 2),
    }
    (out_dir / "environment_v3.json").write_text(json.dumps(env, indent=2))
    print(f"\nALL_V3_REVISION_EXPERIMENTS_COMPLETE in {env['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
