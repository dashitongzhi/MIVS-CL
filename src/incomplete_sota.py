"""Native incomplete multi-view clustering baselines (IMSC-AGL, GIMC, UEAF) supporting arbitrary sample-level masks."""
from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
import torch

from baselines import _cluster_embeddings, _njw_cluster
from cl_vssc import (
    build_knn_affinity,
    doubly_stochastic_normalize,
    fast_left_svd,
    get_device,
    normalized_laplacian,
    preprocess_views,
    spectral_eigendecomposition,
)


@torch.no_grad()
def run_imsc_agl(
    views: List[np.ndarray],
    n_clusters: int,
    masks: Optional[List[np.ndarray]] = None,
    n_iters: int = 20,
    lam1: float = 0.5,
    lam2: float = 0.2,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """Incomplete Multiview Spectral Clustering with Adaptive Graph Learning (Wen et al., IEEE TCYB 2020)."""
    dev = get_device(device)
    torch.manual_seed(seed)
    X_list, M_list = preprocess_views(views, dev, masks=masks)
    V = len(X_list)
    n = X_list[0].shape[0]
    k_nn = max(8, min(20, n // 8))

    obs_indices = []
    K_obs_list = []
    S_full_init = torch.zeros((n, n), dtype=torch.float32, device=dev)
    pair_cnt = torch.zeros((n, n), dtype=torch.float32, device=dev)

    for v_i, x in enumerate(X_list):
        m = M_list[v_i]
        obs_idx = torch.nonzero(m > 0.5, as_tuple=False).squeeze(1)
        obs_indices.append(obs_idx)
        if len(obs_idx) >= 3:
            x_sub = x[obs_idx]
            A_sub = build_knn_affinity(x_sub, k=min(k_nn, len(obs_idx) - 1))
            K_obs_list.append(A_sub)
            S_full_init[obs_idx[:, None], obs_idx[None, :]] += A_sub
            pair_cnt += m[:, None] * m[None, :]
        else:
            K_obs_list.append(None)

    S = torch.where(pair_cnt > 0.5, S_full_init / pair_cnt.clamp_min(1.0), torch.zeros_like(S_full_init))
    S.fill_diagonal_(0.0)
    if float(S.sum(dim=1).min().item()) < 1e-8:
        empty = S.sum(dim=1) < 1e-8
        S[empty] = 1.0 / max(1, n - 1)
        S.fill_diagonal_(0.0)
    S = doubly_stochastic_normalize(S)
    F, _, _, _ = spectral_eigendecomposition(S, n_clusters)

    alpha = torch.full((V,), 1.0 / V, dtype=torch.float32, device=dev)
    U_full_list = [F.clone() for _ in range(V)]

    for _ in range(n_iters):
        Z_full_list = []
        losses = []
        for v_i in range(V):
            obs_idx = obs_indices[v_i]
            K_obs = K_obs_list[v_i]
            if K_obs is None or len(obs_idx) < 3:
                Z_full_list.append(torch.zeros((n, n), dtype=torch.float32, device=dev))
                losses.append(1.0)
                continue

            m_sub = len(obs_idx)
            F_sub = F[obs_idx]
            # Graph-regularized self-representation over observed kernel K_obs
            eye_sub = torch.eye(m_sub, dtype=torch.float32, device=dev)
            pair_sim = F_sub @ F_sub.T
            rhs = K_obs + 0.5 * lam2 * pair_sim
            Z_sub = torch.linalg.solve(K_obs + lam1 * eye_sub, rhs)
            Z_sub = 0.5 * (Z_sub.clamp_min(0.0) + Z_sub.clamp_min(0.0).T)
            Z_sub.fill_diagonal_(0.0)
            Z_sub = Z_sub / Z_sub.sum(dim=1, keepdim=True).clamp_min(1e-8)

            Z_full = torch.zeros((n, n), dtype=torch.float32, device=dev)
            Z_full[obs_idx[:, None], obs_idx[None, :]] = Z_sub
            Z_full_list.append(Z_full)

            U_sub, _, _, _ = spectral_eigendecomposition(Z_sub, min(n_clusters, max(2, m_sub - 1)))
            if U_sub.shape[1] < n_clusters:
                pad = torch.zeros((m_sub, n_clusters - U_sub.shape[1]), dtype=torch.float32, device=dev)
                U_sub = torch.cat([U_sub, pad], dim=1)
            U_full = F.clone()
            U_full[obs_idx] = U_sub[:, :n_clusters]
            U_full_list[v_i] = U_full

            rec_err = float((K_obs - K_obs @ Z_sub).pow(2).mean().item()) + 1e-6
            losses.append(rec_err)

        # Adaptive inverse-loss view weights
        inv_l = torch.tensor([1.0 / np.sqrt(l + 1e-6) for l in losses], dtype=torch.float32, device=dev)
        alpha = inv_l / inv_l.sum().clamp_min(1e-8)

        # Consensus graph S & spectral alignment F
        num = torch.zeros((n, n), dtype=torch.float32, device=dev)
        den = torch.zeros((n, n), dtype=torch.float32, device=dev)
        for v_i in range(V):
            pm = M_list[v_i][:, None] * M_list[v_i][None, :]
            num = num + alpha[v_i] * pm * Z_full_list[v_i]
            den = den + alpha[v_i] * pm
        S_new = torch.where(den > 1e-8, num / den.clamp_min(1e-8), S)
        S = 0.5 * S + 0.5 * doubly_stochastic_normalize(S_new)

        F_target = sum(alpha[v_i] * (U_full_list[v_i] @ (U_full_list[v_i].T @ F)) for v_i in range(V))
        F_spec, _, _, _ = spectral_eigendecomposition(S, n_clusters)
        F_mix = 0.65 * F_spec + 0.35 * F_target
        q_f, _ = torch.linalg.qr(F_mix, mode="reduced")
        F = q_f

    labels, emb = _njw_cluster(S, n_clusters, seed=seed)
    return {"labels": labels, "S": S.detach().cpu().numpy(), "F": emb, "final_weights": alpha.detach().cpu().numpy()}


@torch.no_grad()
def run_gimc(
    views: List[np.ndarray],
    n_clusters: int,
    masks: Optional[List[np.ndarray]] = None,
    n_iters: int = 25,
    gamma: float = 0.25,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """Generalized Incomplete Multi-View Clustering with Flexible Locality Diffusion (Wen et al., IEEE TCYB 2021)."""
    dev = get_device(device)
    torch.manual_seed(seed)
    X_list, M_list = preprocess_views(views, dev, masks=masks)
    V = len(X_list)
    n = X_list[0].shape[0]
    r = min(max(n_clusters, 16), n - 1)
    k_nn = max(8, min(20, n // 8))

    L_diff_list = []
    for v_i, x in enumerate(X_list):
        m = M_list[v_i]
        obs_idx = torch.nonzero(m > 0.5, as_tuple=False).squeeze(1)
        L_full = torch.zeros((n, n), dtype=torch.float32, device=dev)
        if len(obs_idx) >= 3:
            A_sub = build_knn_affinity(x[obs_idx], k=min(k_nn, len(obs_idx) - 1))
            # 2-step locality structure diffusion: A_diff = 0.5 * A_sub + 0.5 * (A_sub @ A_sub)
            A_diff = 0.5 * A_sub + 0.5 * (A_sub @ A_sub)
            A_diff = 0.5 * (A_diff + A_diff.T)
            A_diff = A_diff / A_diff.sum(dim=1, keepdim=True).clamp_min(1e-8)
            L_sub = normalized_laplacian(0.5 * (A_diff + A_diff.T))
            L_full[obs_idx[:, None], obs_idx[None, :]] = L_sub
        L_diff_list.append(L_full)

    X_cat = torch.cat(X_list, dim=1)
    H, _ = fast_left_svd(X_cat, r)
    alpha = torch.full((V,), 1.0 / V, dtype=torch.float32, device=dev)
    W_list = [torch.zeros((x.shape[1], r), dtype=torch.float32, device=dev) for x in X_list]

    for _ in range(n_iters):
        view_objs = []
        for v_i, x in enumerate(X_list):
            m_col = M_list[v_i][:, None]
            Hm = H * m_col
            gram = Hm.T @ Hm + 1e-3 * torch.eye(r, dtype=torch.float32, device=dev)
            W_v = torch.linalg.solve(gram, Hm.T @ x).T
            W_list[v_i] = W_v
            rec = float(((x - H @ W_v.T) * m_col).pow(2).mean().item())
            loc = float(torch.trace(H.T @ L_diff_list[v_i] @ H).item()) / max(1, n)
            view_objs.append(rec + gamma * max(0.0, loc) + 1e-6)

        inv_o = torch.tensor([1.0 / o for o in view_objs], dtype=torch.float32, device=dev)
        alpha = inv_o / inv_o.sum().clamp_min(1e-8)

        # Update common latent embedding H using masked ridge system + locality Laplacian
        L_w = sum(alpha[v_i] * L_diff_list[v_i] for v_i in range(V))
        num_H = torch.zeros_like(H)
        diag_mask = torch.zeros((n, 1), dtype=torch.float32, device=dev)
        wt_gram = torch.zeros((r, r), dtype=torch.float32, device=dev)
        for v_i, x in enumerate(X_list):
            m_col = M_list[v_i][:, None]
            num_H = num_H + alpha[v_i] * m_col * (x @ W_list[v_i])
            diag_mask = diag_mask + alpha[v_i] * m_col
            wt_gram = wt_gram + alpha[v_i] * (W_list[v_i].T @ W_list[v_i])

        # Alternating gradient-proximal step with Laplacian smoothing
        grad_H = num_H - diag_mask * (H @ (wt_gram / max(1, V))) - gamma * (L_w @ H)
        H = 0.65 * H + 0.35 * grad_H
        H, _ = torch.linalg.qr(H, mode="reduced")

    S_h = build_knn_affinity(H, k=k_nn)
    labels, emb = _njw_cluster(S_h, n_clusters, seed=seed)
    return {"labels": labels, "S": S_h.detach().cpu().numpy(), "F": emb, "final_weights": alpha.detach().cpu().numpy()}


@torch.no_grad()
def run_ueaf(
    views: List[np.ndarray],
    n_clusters: int,
    masks: Optional[List[np.ndarray]] = None,
    n_iters: int = 25,
    beta_g: float = 0.3,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """Unified Embedding Alignment with Missing Views Inferring (Wen et al., AAAI 2019)."""
    dev = get_device(device)
    torch.manual_seed(seed)
    X_list, M_list = preprocess_views(views, dev, masks=masks)
    V = len(X_list)
    n = X_list[0].shape[0]
    r = min(max(n_clusters, 16), n - 1)
    k_nn = max(8, min(20, n // 8))

    X_cat = torch.cat(X_list, dim=1)
    H, _ = fast_left_svd(X_cat, r)
    P_list = [H.T @ x for x in X_list]
    X_imp = []
    for v_i, x in enumerate(X_list):
        m_col = M_list[v_i][:, None]
        X_imp.append(m_col * x + (1.0 - m_col) * (H @ P_list[v_i]))

    S = build_knn_affinity(H, k=k_nn)
    alpha = torch.full((V,), 1.0 / V, dtype=torch.float32, device=dev)

    for _ in range(n_iters):
        L_s = normalized_laplacian(S)
        losses = []
        # Update reverse projections P^(v) and infer missing entries
        for v_i, x in enumerate(X_list):
            m_col = M_list[v_i][:, None]
            P_v = H.T @ X_imp[v_i]
            P_list[v_i] = P_v
            X_imp[v_i] = m_col * x + (1.0 - m_col) * (H @ P_v)
            rec = float(((x - H @ P_v) * m_col).pow(2).mean().item()) + 1e-6
            losses.append(rec)

        inv_l = torch.tensor([1.0 / np.sqrt(l) for l in losses], dtype=torch.float32, device=dev)
        alpha = inv_l / inv_l.sum().clamp_min(1e-8)

        # Update aligned unified embedding H on Stiefel manifold
        grad_H = -beta_g * (L_s @ H)
        for v_i in range(V):
            grad_H = grad_H + alpha[v_i] * (X_imp[v_i] @ P_list[v_i].T)
        u_h, _, vt_h = torch.linalg.svd(grad_H, full_matrices=False)
        H = 0.5 * H + 0.5 * (u_h @ vt_h)
        u_h2, _, vt_h2 = torch.linalg.svd(H, full_matrices=False)
        H = u_h2 @ vt_h2

        S_h = build_knn_affinity(H, k=k_nn)
        S = 0.6 * S + 0.4 * S_h
        S = 0.5 * (S + S.T)

    labels, emb = _njw_cluster(S, n_clusters, seed=seed)
    return {"labels": labels, "S": S.detach().cpu().numpy(), "F": emb, "final_weights": alpha.detach().cpu().numpy()}
