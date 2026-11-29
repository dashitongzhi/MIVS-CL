"""Generate publication-grade vector figures and programmatic LaTeX tables for Paper 1 (MIVS-CL) from results_v2/."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
RES2_DIR = ROOT / "results_v2"
FIG_DIR = ROOT / "manuscript" / "figures"
TAB_DIR = ROOT / "manuscript" / "tables"

import textwrap

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "font.size": 8.6,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.0,
        "figure.dpi": 220,
    }
)

COHORTS = ["AML", "BIC", "COAD", "GBM", "KIRC", "LIHC", "LUSC", "OV", "SARC", "SKCM"]

PALETTE: Dict[str, str] = {
    "CL-VSSC (No-DZ PI)": "#0072B2",
    "CL-VSSC (Null-SNR PI)": "#9E0142",
    "CL-VSSC (DZ-PI)": "#009E73",
    "CL-VSSC (P-only)": "#56B4E9",
    "CL-VSSC (w/o Feedback)": "#4D4D4D",
    "OpenLoop_MAVS": "#D55E00",
    "SNF": "#009E73",
    "SNF (0-imp)": "#009E73",
    "OpenLoop_MAVS (0-imp)": "#D55E00",
    "NEMO": "#CC79A7",
    "MCGC": "#E69F00",
    "Seurat-WNN": "#8C564B",
    "Attention-MOAE": "#9467BD",
    "Subtype-GAN": "#7F7F7F",
    "Subtype-GAN (0-imp)": "#7F7F7F",
    "CL-VSSC-Anchor": "#0072B2",
    "CL-VSSC-Anchor (Local PI)": "#9E0142",
    "CL-VSSC-Anchor (Local+Null)": "#01665E",
    "CL-VSSC-Anchor (Null-SNR)": "#5E4FA2",
    "CL-VSSC-Anchor (DZ-PI)": "#009E73",
    "CL-VSSC-Anchor (w/o FB)": "#4D4D4D",
    "CL-VSSC (Dense)": "#003B5C",
    "LMVSC": "#D55E00",
}

LINESTYLES: Dict[str, object] = {
    "CL-VSSC (No-DZ PI)": "-",
    "CL-VSSC (Null-SNR PI)": "-",
    "CL-VSSC (DZ-PI)": "--",
    "CL-VSSC (w/o Feedback)": "--",
    "OpenLoop_MAVS": "--",
    "OpenLoop_MAVS (0-imp)": "--",
    "SNF": "-.",
    "SNF (0-imp)": "-.",
    "NEMO": ":",
    "MCGC": (0, (3, 1, 1, 1)),
    "Seurat-WNN": (0, (5, 1)),
    "Attention-MOAE": (0, (3, 1, 1, 1, 1, 1)),
    "Subtype-GAN": (0, (5, 2)),
    "Subtype-GAN (0-imp)": (0, (5, 2)),
    "CL-VSSC-Anchor": "-",
    "CL-VSSC-Anchor (Local PI)": "-",
    "CL-VSSC-Anchor (Local+Null)": "--",
    "CL-VSSC-Anchor (Null-SNR)": "-.",
    "CL-VSSC-Anchor (DZ-PI)": "--",
    "CL-VSSC-Anchor (w/o FB)": ":",
    "CL-VSSC (Dense)": "-.",
    "LMVSC": ":",
}

MARKERS: Dict[str, str] = {
    "CL-VSSC (No-DZ PI)": "o",
    "CL-VSSC (Null-SNR PI)": "*",
    "CL-VSSC (DZ-PI)": "P",
    "CL-VSSC (w/o Feedback)": "x",
    "OpenLoop_MAVS": "s",
    "OpenLoop_MAVS (0-imp)": "s",
    "SNF": "^",
    "SNF (0-imp)": "^",
    "NEMO": "D",
    "MCGC": "v",
    "Seurat-WNN": "*",
    "Attention-MOAE": "h",
    "Subtype-GAN": "d",
    "Subtype-GAN (0-imp)": "d",
    "CL-VSSC-Anchor": "o",
    "CL-VSSC-Anchor (Local PI)": "p",
    "CL-VSSC-Anchor (Local+Null)": "*",
    "CL-VSSC-Anchor (Null-SNR)": "h",
    "CL-VSSC-Anchor (DZ-PI)": "P",
    "CL-VSSC-Anchor (w/o FB)": "x",
    "CL-VSSC (Dense)": "s",
    "LMVSC": "<",
}

DISPLAY_P1: Dict[str, str] = {
    "CL-VSSC (No-DZ PI)": "MIVS-CL",
    "CL-VSSC (DZ-PI)": "MIVS-CL (DZ-PI)",
    "CL-VSSC (P-only)": "P-only",
    "CL-VSSC (w/o Feedback)": "Uniform (w/o FB)",
    "CL-VSSC (w/o SpecCtrl)": "w/o Spec. Ref.",
    "OpenLoop_MAVS": "MIVS-OpenLoop",
    "OpenLoop_MAVS (0-imp)": "MIVS-OpenLoop (0-imp)",
    "SNF": "SNF",
    "SNF (0-imp)": "SNF (0-imp)",
    "NEMO": "NEMO",
    "MCGC": "MCGC",
    "Seurat-WNN": "Seurat-WNN",
    "Attention-MOAE": "Attention-MOAE",
    "Subtype-GAN": "Subtype-GAN",
    "Subtype-GAN (0-imp)": "Subtype-GAN (0-imp)",
    "IMSC-AGL": "IMSC-AGL",
    "GIMC": "GIMC",
    "UEAF": "UEAF",
    "MIVS-CL": "MIVS-CL",
    "MIVS-OpenLoop": "MIVS-OpenLoop",
    "MIVS-OpenLoop (0-imp)": "MIVS-OpenLoop (0-imp)",
    "Uniform (w/o FB)": "Uniform (w/o FB)",
}


def draw_module_card(ax, x, y, w, h, title, header_fc="#0B4F78", body_fc="#F4F9FD", ec="#0072B2"):
    """Draw structured IEEE module container with header ribbon."""
    outer = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.15,rounding_size=1.0",
        facecolor=body_fc, edgecolor=ec, linewidth=1.35, zorder=1,
    )
    ax.add_patch(outer)
    hh = 3.6
    hdr = FancyBboxPatch(
        (x, y + h - hh), w, hh, boxstyle="round,pad=0.15,rounding_size=0.8",
        facecolor=header_fc, edgecolor=ec, linewidth=1.0, zorder=2,
    )
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", fontsize=8.1, fontweight="bold", color="white", zorder=3)


def draw_subblock(ax, x, y, w, h, text, fc="white", ec="#8BB8D8", fs=7.1, text_color="#1A1A1A"):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.6",
        facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=text_color, linespacing=1.32, zorder=3)


def draw_ortho_arrow(ax, pts, label=None, lx=None, ly=None, color="#222222", ls="-", lw=1.45):
    """Draw strictly orthogonal (non-crossing) multi-segment arrow with rounded corners."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, solid_joinstyle="round", zorder=4)
    arr = FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>,head_length=5.2,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        tx = lx if lx is not None else 0.5 * (pts[0][0] + pts[-1][0])
        ty = ly if ly is not None else 0.5 * (pts[0][1] + pts[-1][1])
        ax.text(
            tx, ty, label, ha="center", va="center", fontsize=7.1, color=color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=6,
        )


def sci_tex(val: float) -> str:
    s = f"{float(val):.1e}"
    base, exp = s.split("e")
    return f"${base}\\times 10^{{{int(exp)}}}$"


# =====================================================================
# PAPER 1 ASSETS (MIVS-CL): Clinical & Incomplete Multi-Omics Cancer
# =====================================================================

def make_p1_fig1_framework() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    # 1. Input block
    draw_module_card(ax, 1.0, 21.5, 17.5, 20.5, "1. Clinical Assays", header_fc="#3D4852", body_fc="#F6F8FA", ec="#52606D")
    draw_subblock(
        ax, 2.0, 29.0, 15.5, 8.2,
        r"$\{X^{(v)}\in\mathbb{R}^{n\times d_v},\; m^{(v)}\}_{v=1}^V$" + "\n"
        + r"10 TCGA ($N{=}3{,}113$)",
        ec="#B8C4CE", fs=7.0,
    )
    draw_subblock(
        ax, 2.0, 22.7, 15.5, 5.2,
        "10%–50% Missing Blocks\n(No zero-imputation)",
        fc="#FFF9F0", ec="#E0A96D", fs=6.8,
    )

    # 2. Orthogonal Stiefel Plant & Imputation
    draw_module_card(ax, 22.0, 21.5, 31.0, 20.5, "2. Scale-Invariant Stiefel Plant & Imputation", header_fc="#005587", body_fc="#EFF6FB", ec="#0072B2")
    draw_subblock(
        ax, 23.2, 30.2, 28.6, 7.2,
        r"$X^{(v)} = Z P^{(v)} + U^{(v)} Q^{(v)} + E^{(v)},\quad Z^\top U^{(v)} = 0$" + "\n"
        + r"Operator-norm scale $s_v^2 = \sigma_{\max}^2(\hat{X}^{(v)})$ + polar retraction $\Pi_{\mathcal{S}}$",
        ec="#91C4E8", fs=7.1,
    )
    draw_subblock(
        ax, 23.2, 22.7, 28.6, 6.2,
        r"Online Subspace Imputation:  $\hat{X}_i^{(v)}(t) = Z_i(t)P^{(v)}(t)$  ($m_i^{(v)}{=}0$)" + "\n"
        + r"Softly denoised shared embedding:  $\bar{X}_{\mathrm{sh}}^{(v)} = \hat{X}^{(v)} - \beta_u U^{(v)} Q^{(v)}$",
        fc="#FFFFFF", ec="#91C4E8", fs=6.9,
    )

    # 3. Co-Observed Consensus Graph
    draw_module_card(ax, 56.8, 21.5, 26.2, 20.5, "3. Co-Observed Consensus Graph", header_fc="#006A4E", body_fc="#EFF9F5", ec="#009E73")
    draw_subblock(
        ax, 58.0, 30.2, 23.8, 7.2,
        r"Self-tuning observed $k$-NN ($m_i^{(v)}m_j^{(v)}{=}1$)" + "\n"
        + r"Intersection fusion $S_{\mathrm{w},ij}(t)$ (Eq. 3)",
        ec="#8CD3BC", fs=7.0,
    )
    draw_subblock(
        ax, 58.0, 22.7, 23.8, 6.2,
        r"Ky Fan trace $J_{\mathrm{spec}} = \operatorname{Tr}(F^\top L(S)F)$" + "\n"
        + r"Dual pruning $\mu(t)$ & eigenbasis $F(t)$",
        ec="#8CD3BC", fs=7.0,
    )

    # 4. Clinical Output
    draw_module_card(ax, 86.5, 22.5, 12.5, 19.5, "4. Validation", header_fc="#3D4852", body_fc="#F6F8FA", ec="#52606D")
    draw_subblock(
        ax, 87.5, 24.0, 10.5, 13.5,
        r"Subtypes $\hat{y}$" + "\n" + "5,000-perm\nPAM50 / CNS\nAge+Stage Cox\nReactome FDR",
        ec="#B8C4CE", fs=7.0,
    )

    # 5. Feedback Loop (Bottom)
    draw_module_card(ax, 24.5, 1.2, 55.5, 15.0, "5. Mask-Aware Reliability Sensor & Smooth Simplex Mirror-Descent Loop", header_fc="#A64400", body_fc="#FFF7F0", ec="#D55E00")
    draw_subblock(
        ax, 25.8, 2.3, 25.8, 9.2,
        r"Observed-only cut + DOF residual $\tilde{r}_v(t)$" + "\n"
        + r"$e_v(t) = \frac{1}{c}J_{\mathrm{spec},v} + \frac{\gamma_{\mathrm{cons}}}{c}\mathrm{Tr}(F^\top L_v F) + \gamma_{\mathrm{rec}}\tilde{r}_v$",
        ec="#EDB98A", fs=6.6,
    )
    draw_subblock(
        ax, 53.6, 2.3, 25.2, 9.2,
        r"Leaky integrator $I_v(t{+}1) = (1{-}\beta_I)I_v(t) + \beta_I e_v(t)$" + "\n"
        + r"Simplex mirror descent $w_v(t{+}1) \in \Delta^V$ ($\delta_{\mathrm{dz}}{=}0$)",
        ec="#EDB98A", fs=6.6,
    )
    draw_ortho_arrow(ax, [(51.6, 6.9), (53.6, 6.9)], color="#A64400", lw=1.2)

    # Orthogonal Non-Crossing Routing Channels
    draw_ortho_arrow(ax, [(18.5, 31.8), (22.0, 31.8)], color="#3D4852")
    draw_ortho_arrow(ax, [(53.0, 31.8), (56.8, 31.8)], label=r"$\bar{X}_{\mathrm{sh}}^{(v)}$", lx=54.9, ly=34.2, color="#0072B2")
    draw_ortho_arrow(ax, [(83.0, 31.8), (86.5, 31.8)], label=r"$F(T)$", lx=84.7, ly=34.2, color="#009E73")

    # Sensor outputs (down from Plant & Graph into left sub-card of Feedback)
    draw_ortho_arrow(ax, [(42.5, 21.5), (42.5, 16.2)], label=r"$Z, P^{(v)}, \tilde{r}_v$", lx=46.8, ly=20.0, color="#D55E00", ls="--")
    draw_ortho_arrow(ax, [(74.5, 21.5), (74.5, 19.3), (48.0, 19.3), (48.0, 16.2)], label=r"$F(t), L_v$", lx=64.0, ly=20.4, color="#D55E00")

    # Controller weights w(t) (up from right sub-card to Plant & Graph without crossing sensor paths!)
    draw_ortho_arrow(ax, [(66.0, 16.2), (66.0, 21.5)], label=r"$w(t)$", lx=69.2, ly=17.8, color="#984EA3")
    draw_ortho_arrow(ax, [(53.6, 9.2), (52.5, 9.2), (52.5, 17.5), (29.5, 17.5), (29.5, 21.5)], label=r"$w(t)$", lx=26.2, ly=19.2, color="#984EA3")

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "p1_fig1_framework.pdf", bbox_inches="tight")
    plt.close(fig)


def make_p1_fig2_tcga_benchmark(bench: pd.DataFrame, ksens: pd.DataFrame) -> None:
    ext_methods = [
        "CL-VSSC (No-DZ PI)",
        "OpenLoop_MAVS",
        "SNF",
        "NEMO",
        "MCGC",
        "Seurat-WNN",
        "Attention-MOAE",
        "Subtype-GAN",
    ]
    piv = bench.pivot(index="cohort", columns="method", values="neg_log10_perm_p").loc[COHORTS, ext_methods]
    perm_p_piv = bench.pivot(index="cohort", columns="method", values="perm_p").loc[COHORTS, ext_methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.45), gridspec_kw={"width_ratios": [1.3, 1.0]})

    mat = piv.to_numpy()
    im = ax1.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=3.7)
    ax1.set_xticks(np.arange(len(ext_methods)))
    ax1.set_xticklabels([DISPLAY_P1[m] for m in ext_methods], rotation=26, ha="right")
    ax1.set_yticks(np.arange(len(COHORTS)))
    ax1.set_yticklabels(COHORTS)
    ax1.set_title(r"(a) Survival $-\log_{10}(p_{\mathrm{perm}})$ (10 TCGA Cohorts)", pad=8)

    for i in range(len(COHORTS)):
        row_max = mat[i].max()
        for j in range(len(ext_methods)):
            val = mat[i, j]
            pv = perm_p_piv.iloc[i, j]
            txt_c = "white" if val >= 2.05 else "#111111"
            star = "*" if pv < 0.05 else ""
            wt = "bold" if val >= row_max - 1e-6 else "normal"
            ax1.text(j, i, f"{val:.2f}{star}", ha="center", va="center", color=txt_c, fontweight=wt, fontsize=7.0)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.025)
    cbar.set_label(r"$-\log_{10}(p_{\mathrm{perm}})$", fontsize=8.0)

    ks = [3, 4, 5, 6]
    for m in ext_methods:
        sub = ksens[ksens["method"] == m].groupby("k")["neg_log10_perm_p"].mean().reindex(ks)
        sig_cnt = int((ksens[ksens["method"] == m]["perm_p"] < 0.05).sum())
        ax2.plot(
            ks, sub.to_numpy(),
            label=f"{DISPLAY_P1[m]} ({sig_cnt}/40)",
            color=PALETTE[m], linestyle=LINESTYLES[m], marker=MARKERS[m],
            linewidth=2.3 if m == "CL-VSSC (No-DZ PI)" else 1.4, markersize=5.0,
        )
    ax2.axhline(1.301, color="#888888", ls="--", lw=1.0)
    ax2.set_xticks(ks)
    ax2.set_xlabel(r"Target cluster count $k$")
    ax2.set_ylabel(r"Mean $-\log_{10}(p_{\mathrm{perm}})$ (10 cohorts)")
    ax2.set_title(r"(b) Cluster-Count Sensitivity Sweep ($k \in \{3,4,5,6\}$)", pad=8)
    ax2.set_ylim(0.58, 2.38)
    ax2.grid(alpha=0.20, ls=":")
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.93, fontsize=6.5)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "p1_fig2_tcga_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)


def make_p1_fig3_partial_omics(partial: pd.DataFrame, mod_ab: pd.DataFrame, bench: pd.DataFrame) -> None:
    mrs = [0.0, 0.1, 0.3, 0.5]
    p_methods = [
        "CL-VSSC (No-DZ PI)",
        "CL-VSSC (DZ-PI)",
        "NEMO",
        "SNF (0-imp)",
        "OpenLoop_MAVS (0-imp)",
        "Subtype-GAN (0-imp)",
    ]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 3.85))
    x_pct = [int(r * 100) for r in mrs]

    for m in p_methods:
        sub_ari = partial[partial["method"] == m].groupby("missing_rate")["clean_retention_ari"].agg(["mean", "std"]).reindex(mrs)
        se_ari = sub_ari["std"] / np.sqrt(12.0)
        ax1.errorbar(
            x_pct, sub_ari["mean"].to_numpy(), yerr=se_ari.to_numpy(), capsize=2.2,
            label=DISPLAY_P1[m], color=PALETTE[m], linestyle=LINESTYLES[m],
            marker=MARKERS[m], lw=2.2 if "No-DZ" in m else 1.4, markersize=4.8,
        )
        sub_surv = partial[partial["method"] == m].groupby("missing_rate")["neg_log10_p"].agg(["mean", "std"]).reindex(mrs)
        se_surv = sub_surv["std"] / np.sqrt(12.0)
        ax2.errorbar(
            x_pct, sub_surv["mean"].to_numpy(), yerr=se_surv.to_numpy(), capsize=2.2,
            label=DISPLAY_P1[m], color=PALETTE[m], linestyle=LINESTYLES[m],
            marker=MARKERS[m], lw=2.2 if "No-DZ" in m else 1.4, markersize=4.8,
        )

    ax1.set_xticks(x_pct)
    ax1.set_xlabel("Patient-level missing modality rate (%)")
    ax1.set_ylabel("Clean subtype retention (ARI)")
    ax1.set_title("(a) Subtype Retention under Missing Assays", pad=7)
    ax1.set_ylim(-0.02, 1.06)
    ax1.grid(alpha=0.20, ls=":")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.4)

    ax2.axhline(1.301, color="#888888", ls="--", lw=1.0, label=r"$p=0.05$ threshold")
    ax2.set_xticks(x_pct)
    ax2.set_xlabel("Patient-level missing modality rate (%)")
    ax2.set_ylabel(r"Mean survival $-\log_{10}(p_{\mathrm{asymp}})$")
    ax2.set_title("(b) Survival Preservation (4 Cohorts)", pad=7)
    ax2.set_ylim(0.25, 3.12)
    ax2.grid(alpha=0.20, ls=":")
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.93, fontsize=5.8)

    # Panel (c): Progressive Modality & Specific-Subspace Ablation (10 TCGA, 5000 permutations)
    cfg_order = [
        ("miRNA", "miRNA", "#9AA5B1"),
        ("mRNA", "mRNA", "#7B9ACC"),
        ("Methy", "Methy", "#7B9ACC"),
        ("mRNA+Methy", "mRNA+Methy", "#4D88B8"),
        ("Methy+miRNA", "Methy+miRNA", "#4D88B8"),
        ("mRNA+miRNA", "mRNA+miRNA", "#4D88B8"),
        ("w/o Var. Sep.", "w/o Var. Sep.", "#D55E00"),
        ("Tri-omics (MIVS-CL)", "MIVS-CL (3-omics)", "#0072B2"),
    ]
    y_pos = np.arange(len(cfg_order))
    means_c, meds_c, sigs_c, labels_c, cols_c = [], [], [], [], []
    for raw_k, disp_k, col in cfg_order:
        sub_c = mod_ab[mod_ab["config"] == raw_k]
        means_c.append(float(sub_c["neg_log10_perm_p"].mean()))
        meds_c.append(float(sub_c["neg_log10_perm_p"].median()))
        sigs_c.append(int((sub_c["perm_p"] < 0.05).sum()))
        labels_c.append(disp_k)
        cols_c.append(col)

    ax3.barh(y_pos, means_c, height=0.60, color=cols_c, alpha=0.88, label="Mean")
    ax3.scatter(meds_c, y_pos, color="#111111", marker="D", s=22, zorder=4, label="Median")
    ax3.axvline(1.301, color="#888888", ls="--", lw=1.0)
    for yp, mn, sg in zip(y_pos, means_c, sigs_c):
        ax3.text(mn + 0.04, yp, f"{mn:.2f} ({sg}/10)", va="center", ha="left", fontsize=6.4, color="#222222")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(labels_c, fontsize=7.0)
    ax3.set_xlim(0.0, 2.35)
    ax3.set_xlabel(r"10-TCGA $-\log_{10}(p_{\mathrm{perm}})$ (mean bar, median $\diamond$)")
    ax3.set_title("(c) Modality & Orthogonal Separation Ablation", pad=7)
    ax3.grid(axis="x", alpha=0.20, ls=":")
    cl_w = bench[bench["method"] == "CL-VSSC (No-DZ PI)"]
    w_txt = (
        "Mean learned $w_v$:\n"
        f"mRNA {cl_w['w_exp'].mean():.2f} | Methy {cl_w['w_methy'].mean():.2f}\n"
        f"miRNA {cl_w['w_mirna'].mean():.2f}"
    )
    ax3.text(
        0.98, 0.04, w_txt, transform=ax3.transAxes, ha="right", va="bottom",
        fontsize=6.0, bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F7FA", edgecolor="#CBD2D9", lw=0.7),
    )
    ax3.legend(loc="lower right", bbox_to_anchor=(0.98, 0.24), frameon=True, framealpha=0.93, fontsize=6.0)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "p1_fig3_partial_omics.pdf", bbox_inches="tight")
    plt.close(fig)


def make_clinical_biology_figure(
    assign: pd.DataFrame,
    bench: pd.DataFrame,
    pam50: pd.DataFrame,
    cox: pd.DataFrame,
    reactome: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(11.4, 6.15))
    km_colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]

    ax = axs[0, 0]
    sub_bic = assign[assign["cohort"] == "BIC"].copy()
    row_bic = bench[(bench["cohort"] == "BIC") & (bench["method"] == "CL-VSSC (No-DZ PI)")].iloc[0]
    kmf = KaplanMeierFitter()
    for ci in sorted(sub_bic["cl_vssc_cluster"].unique()):
        c_sub = sub_bic[sub_bic["cl_vssc_cluster"] == ci]
        kmf.fit(c_sub["time"].to_numpy() / 365.25, c_sub["event"].to_numpy(), label=f"C{ci+1} (n={len(c_sub)})")
        kmf.plot_survival_function(ax=ax, ci_show=False, color=km_colors[ci % len(km_colors)], lw=1.9)
    ax.set_title(f"(a) BIC Survival ($n={len(sub_bic)}$, events={int(sub_bic['event'].sum())})")
    ax.set_xlabel("Overall survival (years)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(-0.02, 1.04)
    ax.grid(alpha=0.20, ls=":")
    ax.legend(loc="lower left", fontsize=6.9, frameon=True, framealpha=0.93)
    ax.text(
        0.61, 0.84,
        f"perm p = {row_bic['perm_p']:.4f}\nasymp p = {row_bic['logrank_p']:.2e}",
        transform=ax.transAxes, fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB"),
    )

    ax = axs[0, 1]
    p_df = pam50.set_index("cl_vssc_cluster")
    col_labels = [c.replace("BRCA_", "") for c in p_df.columns]
    counts = p_df.to_numpy(dtype=float)
    row_frac = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    im = ax.imshow(row_frac, cmap="Blues", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=16, ha="right")
    ax.set_yticks(np.arange(len(p_df)))
    ax.set_yticklabels([f"C{int(i)+1}" for i in p_df.index])
    ax.set_title(r"(b) BRCA PAM50 Alignment ($n=541,\;\chi^2=726.0,\;V=0.579$)")
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            cnt = int(counts[i, j])
            frac = row_frac[i, j]
            col_t = "white" if frac >= 0.52 else "#111111"
            ax.text(j, i, f"{cnt}\n({frac*100:.0f}%)", ha="center", va="center", color=col_t, fontsize=6.8)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="Cluster composition")

    ax = axs[1, 0]
    sel = cox[
        ((cox["cohort"] == "BIC") & (cox["term"].isin(["stage_I_IV", "age_per10y", "cluster_1_vs_5", "cluster_3_vs_5"])))
        | ((cox["cohort"] == "LIHC") & (cox["term"].isin(["stage_I_IV", "cluster_4_vs_3"])))
        | ((cox["cohort"] == "KIRC") & (cox["term"].isin(["stage_I_IV", "cluster_1_vs_4"])))
    ].copy()
    label_map = {
        ("BIC", "cluster_1_vs_5"): "BIC: C1 vs C5 (HER2/Mixed)",
        ("BIC", "cluster_3_vs_5"): "BIC: C3 vs C5 (Basal)",
        ("BIC", "stage_I_IV"): "BIC: AJCC Stage (I-IV)",
        ("BIC", "age_per10y"): "BIC: Age (+10 yr)",
        ("LIHC", "cluster_4_vs_3"): "LIHC: C4 vs C3 (Subtypes)",
        ("LIHC", "stage_I_IV"): "LIHC: AJCC Stage (I-IV)",
        ("KIRC", "cluster_1_vs_4"): "KIRC: C1 vs C4 (Subtypes)",
        ("KIRC", "stage_I_IV"): "KIRC: AJCC Stage (I-IV)",
    }
    sel["lbl"] = [label_map[(r["cohort"], r["term"])] for _, r in sel.iterrows()]
    sel = sel.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(sel))
    colors = ["#0072B2" if "cluster" in t else "#666666" for t in sel["term"]]
    for idx_r, r in sel.iterrows():
        if idx_r % 2 == 1:
            ax.axhspan(idx_r - 0.45, idx_r + 0.45, facecolor="#F5F7FA", edgecolor="none", zorder=0)
        ax.errorbar(
            r["hr"], idx_r,
            xerr=[[r["hr"] - r["ci95_low"]], [r["ci95_high"] - r["hr"]]],
            fmt="o", color=colors[idx_r], capsize=3.0, lw=1.6, markersize=5.5, zorder=3,
        )
        p_txt = "p<0.001" if r["p_value"] < 0.001 else f"p={r['p_value']:.3f}"
        ax.text(r["ci95_high"] * 1.08, idx_r, f"HR={r['hr']:.2f} ({p_txt})", va="center", fontsize=6.6)
    ax.axvline(1.0, color="#B22222", ls="--", lw=1.0, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 15.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sel["lbl"])
    ax.set_xlabel("Multivariable Cox Hazard Ratio (95% CI, log scale)")
    ax.set_title("(c) Stage- & Age-Adjusted Multivariable Cox PH")
    ax.grid(axis="x", alpha=0.20, ls=":")

    ax = axs[1, 1]
    bic_pw = reactome[reactome["cohort"] == "BIC"].head(8).copy().iloc[::-1].reset_index(drop=True)
    neg_log_fdr = -np.log10(np.clip(bic_pw["fdr"].to_numpy(dtype=float), 1e-12, 1.0))
    wrapped_names = [
        textwrap.fill(str(r["pathway_name"]), width=32, max_lines=2)
        for _, r in bic_pw.iterrows()
    ]
    y_pw = np.arange(len(bic_pw))
    bars = ax.barh(y_pw, neg_log_fdr, color="#009E73", edgecolor="white", height=0.72)
    for bar, (_, r) in zip(bars, bic_pw.iterrows()):
        ax.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2, f"{int(r['entities_found'])}/{int(r['entities_total'])}", va="center", fontsize=6.7)
    ax.axvline(-np.log10(0.05), color="#666666", ls="--", lw=0.95)
    ax.set_yticks(y_pw)
    ax.set_yticklabels(wrapped_names, fontsize=6.4, linespacing=1.05)
    ax.set_xlim(0, neg_log_fdr.max() + 1.6)
    ax.set_xlabel(r"Reactome Pathway $-\log_{10}(\mathrm{FDR})$")
    ax.set_title("(d) BIC Subtype DE Gene Pathway Enrichment (Top 8)")
    ax.grid(axis="x", alpha=0.20, ls=":")

    fig.tight_layout(h_pad=2.2, w_pad=2.3)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_p1_tab1_cohorts(summary: pd.DataFrame) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Preprocessed 10-TCGA Multi-Omics Cancer Cohorts (Aligned Tumor Samples, Overall Survival $T>0$, Top-2{,}000 Variance Selection)}",
        r"\label{tab:p1_cohorts}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{lllrrrrrrrc}",
        r"\toprule",
        r"Cohort & Cancer Type & Match & $n$ & Events (\%) & $k$ & \shortstack{$d_{\mathrm{exp}}$\\(raw $\rightarrow$ filt)} & \shortstack{$d_{\mathrm{methy}}$\\(raw $\rightarrow$ filt)} & \shortstack{$d_{\mathrm{mirna}}$\\(raw $\rightarrow$ filt)} & \shortstack{$\log_2$\\(exp/miR)} \\",
        r"\midrule",
    ]
    short_names = {
        "AML": "Acute myeloid leukemia",
        "BIC": "Breast carcinoma",
        "COAD": "Colon adenocarcinoma",
        "GBM": "Glioblastoma",
        "KIRC": "Kidney clear cell",
        "LIHC": "Liver hepatocellular",
        "LUSC": "Lung squamous",
        "OV": "Ovarian serous",
        "SARC": "Sarcoma",
        "SKCM": "Skin melanoma",
    }
    for _, r in summary.iterrows():
        c = r["cohort"]
        log_str = ("Y" if r["log2_exp"] else "N") + " / " + ("Y" if r["log2_mirna"] else "N")
        lines.append(
            f"{c} & {short_names[c]} & {r['match_mode']} & {int(r['n_samples']):,} & "
            f"{int(r['n_events']):,} ({r['event_rate']*100:.1f}\\%) & {int(r['canonical_k'])} & "
            f"{int(r['raw_d_exp']):,} $\\rightarrow$ {int(r['d_exp']):,} & "
            f"{int(r['raw_d_methy']):,} $\\rightarrow$ {int(r['d_methy']):,} & "
            f"{int(r['raw_d_mirna']):,} $\\rightarrow$ {int(r['d_mirna']):,} & {log_str} \\\\"
        )
    tot_n = int(summary["n_samples"].sum())
    tot_ev = int(summary["n_events"].sum())
    lines.append(r"\midrule")
    lines.append(
        f"Total & 10 TCGA types & --- & {tot_n:,} & "
        f"{tot_ev:,} ({tot_ev / tot_n * 100:.1f}\\%) & 4--5 & "
        r"\shortstack{12,042--20,531\\$\rightarrow$ 2,000} & \shortstack{5,000\\$\rightarrow$ 2,000} & \shortstack{534--1,046\\$\rightarrow$ 534--901} & 9/10 $\log_2$ \\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TAB_DIR / "p1_tab1_cohorts.tex").write_text("\n".join(lines) + "\n")


def write_p1_tab2_main_benchmark(bench: pd.DataFrame, ksens: pd.DataFrame) -> None:
    methods = [
        "CL-VSSC (No-DZ PI)",
        "OpenLoop_MAVS",
        "SNF",
        "NEMO",
        "MCGC",
        "Seurat-WNN",
        "Attention-MOAE",
        "Subtype-GAN",
    ]
    piv_perm = bench.pivot(index="cohort", columns="method", values="neg_log10_perm_p").loc[COHORTS, methods]
    perm_p = bench.pivot(index="cohort", columns="method", values="perm_p").loc[COHORTS, methods]
    asymp_p = bench.pivot(index="cohort", columns="method", values="logrank_p").loc[COHORTS, methods]
    fdr_perm = bench.pivot(index="cohort", columns="method", values="fdr_q_perm").loc[COHORTS, methods]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Multi-Omics Survival Stratification across 10 TCGA Cohorts: 5{,}000-Permutation $-\log_{10}(p_{\mathrm{perm}})$, $k$-Sweep, and A100 Runtime}",
        r"\label{tab:p1_benchmark}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.14}",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Cohort ($k$) & MIVS-CL & \shortstack{MIVS-\\OpenLoop} & SNF & NEMO & MCGC & \shortstack{Seurat-\\WNN} & \shortstack{Attention-\\MOAE} & \shortstack{Subtype-\\GAN} \\",
        r"\midrule",
    ]
    k_map = bench.groupby("cohort")["k"].first().to_dict()
    for c in COHORTS:
        vals = piv_perm.loc[c]
        mx = vals.max()
        cells = []
        for m in methods:
            v = vals[m]
            star = "$^*$" if perm_p.loc[c, m] < 0.05 else ""
            cells.append(f"\\textbf{{{v:.2f}}}{star}" if v >= mx - 1e-6 else f"{v:.2f}{star}")
        lines.append(f"{c} ({int(k_map[c])}) & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")

    def add_row(label: str, d: Dict[str, str]) -> None:
        lines.append(label + " & " + " & ".join(d[m] for m in methods) + r" \\")

    add_row(r"Sig.\ cohorts ($p_{\mathrm{perm}} < 0.05$)", {m: f"{int((perm_p[m] < 0.05).sum())}/10" for m in methods})
    add_row(r"Sig.\ cohorts ($p_{\mathrm{asymp}} < 0.05$)", {m: f"{int((asymp_p[m] < 0.05).sum())}/10" for m in methods})
    add_row(r"BH-FDR cohorts ($q_{\mathrm{perm}} < 0.05$)", {m: f"{int((fdr_perm[m] < 0.05).sum())}/10" for m in methods})
    add_row(r"Mean $-\log_{10}(p_{\mathrm{perm}})$", {m: f"{piv_perm[m].mean():.3f}" for m in methods})
    meds = {m: float(piv_perm[m].median()) for m in methods}
    mx_med = max(meds.values())
    add_row(r"Median $-\log_{10}(p_{\mathrm{perm}})$", {m: (f"\\textbf{{{meds[m]:.3f}}}" if meds[m] >= mx_med - 1e-6 else f"{meds[m]:.3f}") for m in methods})
    ksig = {m: f"{int((ksens[ksens['method'] == m]['perm_p'] < 0.05).sum())}/40" if m in set(ksens["method"]) else "---" for m in methods}
    add_row(r"$k$-sweep sig.\ ($k\in\{3,4,5,6\}$)", ksig)
    sils = bench.groupby("method")["silhouette"].mean().to_dict()
    add_row("Mean Silhouette score", {m: f"{sils[m]:.3f}" for m in methods})
    rts = bench.groupby("method")["runtime_sec"].mean().to_dict()
    add_row("Mean NVIDIA A100 runtime (s)", {m: f"{rts[m]:.3f}" for m in methods})

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TAB_DIR / "p1_tab2_main_benchmark.tex").write_text("\n".join(lines) + "\n")


def write_p1_tab3_partial_ablation(
    bench: pd.DataFrame, ksens: pd.DataFrame, mod_ab: pd.DataFrame
) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Clean 10-TCGA Component and Orthogonal Separation Ablations (5{,}000 Permutations, $k$-Sweep, and Silhouette)}",
        r"\label{tab:p1_partial_ablation}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Variant & \shortstack{Clean Sig.\\($p_{\mathrm{perm}}{<}0.05$)} & \shortstack{Mean\\$-\log_{10}p_{\mathrm{perm}}$} & \shortstack{Median\\$-\log_{10}p_{\mathrm{perm}}$} & \shortstack{$k$-Sweep\\(/40)} & Mean Silhouette \\",
        r"\midrule",
    ]
    ab_methods = [
        "CL-VSSC (No-DZ PI)",
        "CL-VSSC (DZ-PI)",
        "CL-VSSC (P-only)",
        "CL-VSSC (w/o Feedback)",
        "CL-VSSC (w/o SpecCtrl)",
    ]
    for m in ab_methods:
        b = bench[bench["method"] == m]
        sig_cnt = int((b["perm_p"] < 0.05).sum())
        mn = float(b["neg_log10_perm_p"].mean())
        md = float(b["neg_log10_perm_p"].median())
        sil = float(b["silhouette"].mean())
        k_cnt = f"{int((ksens[ksens['method'] == m]['perm_p'] < 0.05).sum())}/40" if m in set(ksens["method"]) else "---"
        lbl = f"\\textbf{{{DISPLAY_P1[m]}}}" if m == "CL-VSSC (No-DZ PI)" else DISPLAY_P1[m]
        lines.append(f"{lbl} & {sig_cnt}/10 & {mn:.3f} & {md:.3f} & {k_cnt} & {sil:.3f} \\\\")

    wov = mod_ab[mod_ab["config"] == "w/o Var. Sep."]
    lines.append(
        f"w/o Var.\\ Sep. & {int((wov['perm_p'] < 0.05).sum())}/10 & "
        f"{float(wov['neg_log10_perm_p'].mean()):.3f} & {float(wov['neg_log10_perm_p'].median()):.3f} & "
        f"--- & {float(wov['silhouette'].mean()):.3f} \\\\"
    )

    mavs_b = bench[bench["method"] == "OpenLoop_MAVS"]
    k_mavs = f"{int((ksens[ksens['method'] == 'OpenLoop_MAVS']['perm_p'] < 0.05).sum())}/40"
    lines.append(
        f"{DISPLAY_P1['OpenLoop_MAVS']} & {int((mavs_b['perm_p'] < 0.05).sum())}/10 & "
        f"{float(mavs_b['neg_log10_perm_p'].mean()):.3f} & {float(mavs_b['neg_log10_perm_p'].median()):.3f} & "
        f"{k_mavs} & {float(mavs_b['silhouette'].mean()):.3f} \\\\"
    )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TAB_DIR / "p1_tab3_partial_ablation.tex").write_text("\n".join(lines) + "\n")


def write_clinical_bio_table(
    cox: pd.DataFrame, conc: pd.DataFrame, reactome: pd.DataFrame, out_path: Path, model_tag: str, label: str
) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Clinical and Biological Validation: Multivariable Cox PH (Age \& AJCC Stage Adjusted), Subtype Concordance, and BIC Reactome Enrichment}",
        rf"\label{{{label}}}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\multicolumn{6}{c}{\textbf{(a) Multivariable Cox Proportional Hazards Models and cBioPortal Subtype Concordance}} \\",
        r"\midrule",
        r"Cohort ($n$, Events) & Covariate / Subtype Term & HR (95\% CI) & $p$-value & Cox $c$-idx & PanCancer Align \\",
        r"\midrule",
    ]
    bic_conc = conc[conc["cohort"] == "BIC"].iloc[0]
    gbm_conc = conc[conc["cohort"] == "GBM"].iloc[0]
    sel_terms = [
        ("BIC", "age_per10y", "Age (+10 years)", f"PAM50 ($n={int(bic_conc['n_matched'])}$):"),
        ("BIC", "stage_I_IV", "AJCC Stage (I--IV)", f"$\\chi^2={bic_conc['chi2']:.1f}$, $V={bic_conc['cramer_v']:.3f}$"),
        ("BIC", "cluster_1_vs_5", rf"{model_tag} C1 (HER2/Mixed) vs.\ C5", f"Purity $={bic_conc['purity']:.3f}$"),
        ("BIC", "cluster_3_vs_5", rf"{model_tag} C3 (Basal) vs.\ C5", f"NMI $={bic_conc['nmi']:.3f}$, $p=${sci_tex(bic_conc['chi2_p'])}"),
        ("LIHC", "stage_I_IV", "AJCC Stage (I--IV)", "---"),
        ("LIHC", "cluster_4_vs_3", rf"{model_tag} C4 vs.\ C3", "---"),
        ("KIRC", "stage_I_IV", "AJCC Stage (I--IV)", "---"),
        ("KIRC", "cluster_1_vs_4", rf"{model_tag} C1 vs.\ C4", "---"),
        ("GBM", "age_per10y", "Age (+10 years)", f"CNS ($n={int(gbm_conc['n_matched'])}$): $V={gbm_conc['cramer_v']:.3f}$"),
        ("GBM", "cluster_3_vs_4", rf"{model_tag} C3 vs.\ C4 (No Stage)", f"Purity $={gbm_conc['purity']:.3f}$, $p=${sci_tex(gbm_conc['chi2_p'])}"),
    ]
    for coh, term, t_lbl, align_str in sel_terms:
        r = cox[(cox["cohort"] == coh) & (cox["term"] == term)].iloc[0]
        p_s = f"{r['p_value']:.1e}" if r["p_value"] < 0.001 else f"{r['p_value']:.4f}"
        lines.append(
            f"{coh} ($n={int(r['n_cox'])}$, {int(r['events_cox'])} ev.) & {t_lbl} & "
            f"{r['hr']:.2f} ({r['ci95_low']:.2f}--{r['ci95_high']:.2f}) & {p_s} & {r['concordance']:.3f} & {align_str} \\\\"
        )

    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{c}{\textbf{(b) Top Enriched Reactome Pathways from BIC Differential Genes (Kruskal--Wallis $\mathrm{FDR}<0.01$, $2{,}879$ Genes, Top 150)}} \\",
        r"\midrule",
        r"Reactome ID & Pathway Description & Genes & Nominal $p$ & BH FDR & Biological Program \\",
        r"\midrule",
    ])
    prog_map = {
        "R-HSA-9018519": "Luminal / ER axis",
        "R-HSA-8939211": "Estrogen receptor",
        "R-HSA-9006931": "Nuclear signaling",
        "R-HSA-9924644": "Mammary lineage",
        "R-HSA-1251985": "ERBB4 / HER4",
        "R-HSA-9927418": "Luminal differentiation",
    }
    bic_pw = reactome[reactome["cohort"] == "BIC"]
    for st_id, prog in prog_map.items():
        r = bic_pw[bic_pw["stId"] == st_id].iloc[0]
        pw_name = str(r["pathway_name"])
        if len(pw_name) > 42:
            words = pw_name.split()
            mid = len(words) // 2
            pw_name = r"\begin{tabular}{@{}l@{}}" + " ".join(words[:mid]) + r"\\" + " ".join(words[mid:]) + r"\end{tabular}"
        lines.append(
            f"{st_id} & {pw_name} & {int(r['entities_found'])}/{int(r['entities_total'])} & "
            f"{r['p_value']:.2e} & {r['fdr']:.2e} & {prog} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    out_path.write_text("\n".join(lines) + "\n")


def make_p1_fig5_revision_validation(stress: pd.DataFrame, conv: Dict[str, object], sens: pd.DataFrame) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 3.85))

    # (a) Corrupted-modality stress: ARI vs corrupted-view weight suppression
    nc = stress[stress["experiment"] == "noise_corruption"]
    m_order = ["MIVS-CL", "Uniform (w/o FB)", "MIVS-OpenLoop", "MCGC", "NEMO", "SNF"]
    ari_vals = [float(nc[nc["method"] == m]["clean_retention_ari"].mean()) for m in m_order]
    w_vals = [float(nc[nc["method"] == m]["w_target"].mean()) for m in m_order]
    cols_a = ["#0072B2", "#4D4D4D", "#D55E00", "#E69F00", "#CC79A7", "#009E73"]
    x_a = np.arange(len(m_order))
    bars = ax1.bar(x_a, ari_vals, width=0.58, color=cols_a, alpha=0.88)
    for b, av, wv in zip(bars, ari_vals, w_vals):
        lbl = f"{av:.2f}\n(w={wv:.2f})" if np.isfinite(wv) else f"{av:.2f}"
        ax1.text(b.get_x() + b.get_width() / 2, av + 0.015, lbl, ha="center", va="bottom", fontsize=6.0)
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(["MIVS-CL", "Uniform", "OpenLoop", "MCGC", "NEMO", "SNF"], rotation=20, ha="right", fontsize=7.0)
    ax1.set_ylim(0.0, 0.62)
    ax1.set_ylabel("Clean subtype retention (ARI)")
    ax1.set_title(r"(a) Corrupted-Modality Stress ($\sigma=3$, $50\%$ drop)", pad=7)
    ax1.grid(axis="y", alpha=0.20, ls=":")

    # (b) 45-step empirical convergence (relative delta_Z)
    conv_cols = {"AML": "#0072B2", "BIC": "#D55E00", "GBM": "#009E73", "KIRC": "#CC79A7", "LIHC": "#E69F00"}
    for coh, d in conv.items():
        dz = np.asarray(d["delta_z_history"], dtype=float)
        iters = np.arange(1, len(dz) + 1)
        ax2.semilogy(iters, dz, lw=1.7, color=conv_cols.get(coh, "#333333"), label=f"{coh} ({dz[0]:.2f}->{dz[-1]:.3f})")
    ax2.set_xlabel("Closed-loop iteration $t$")
    ax2.set_ylabel(r"Relative subspace step $\|\Delta Z\|_F / \|Z\|_F$")
    ax2.set_title("(b) Empirical Convergence (45 Iterations)", pad=7)
    ax2.grid(alpha=0.22, ls=":")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.2)

    # (c) Hyperparameter sensitivity (10-TCGA median -log10 perm p)
    p_groups = [
        ("tau", r"$\tau$", [0.10, 0.20, 0.40], 0.20),
        ("eta_w", r"$\eta_w$", [0.15, 0.30, 0.50], 0.30),
        ("lambda_Z", r"$\lambda_Z$", [1.0, 2.0, 4.0], 2.0),
        ("gamma_prune", r"$\gamma_{\mathrm{prune}}$", [0.0, 0.14, 0.28], 0.14),
        ("r_shared", r"$r$", [16.0, 24.0, 32.0], 24.0),
    ]
    y_c, vals_c, cols_c, lbls_c, sigs_c = [], [], [], [], []
    idx_c = 0
    for pname, ptex, pvals, pdef in p_groups:
        for pv in pvals:
            sub = sens[(sens["param_name"] == pname) & (np.isclose(sens["param_val"], pv))]
            med_p = float(sub["neg_log10_perm_p"].median())
            sig_c = int((sub["perm_p"] < 0.05).sum())
            is_def = np.isclose(pv, pdef)
            y_c.append(idx_c)
            vals_c.append(med_p)
            cols_c.append("#0072B2" if is_def else "#8DA6C4")
            sigs_c.append(sig_c)
            pv_str = f"{int(pv)}" if pv >= 10 else f"{pv:.2g}"
            lbls_c.append(f"{ptex}={pv_str}" + (" *" if is_def else ""))
            idx_c += 1
    ax3.barh(y_c, vals_c, height=0.68, color=cols_c, alpha=0.90)
    ax3.axvline(1.301, color="#888888", ls="--", lw=0.9)
    for yc, vc, sc in zip(y_c, vals_c, sigs_c):
        ax3.text(vc + 0.03, yc, f"{vc:.2f} ({sc}/10)", va="center", ha="left", fontsize=5.8)
    ax3.set_yticks(y_c)
    ax3.set_yticklabels(lbls_c, fontsize=6.2)
    ax3.invert_yaxis()
    ax3.set_xlim(0.0, 1.82)
    ax3.set_xlabel(r"10-TCGA median $-\log_{10}(p_{\mathrm{perm}})$ (* default)")
    ax3.set_title("(c) Hyperparameter Sensitivity (5,000 Perms)", pad=7)
    ax3.grid(axis="x", alpha=0.20, ls=":")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "p1_fig5_revision_validation.pdf", bbox_inches="tight")
    plt.close(fig)


def write_p1_tab5_incomplete_sota_real(inc10: pd.DataFrame, real_p: pd.DataFrame, leak: pd.DataFrame) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Extended Incomplete Multi-View SOTA Comparison Across All 10 TCGA Cohorts and Real Unaligned Partial Cohorts (5{,}000 Permutations)}",
        r"\label{tab:p1_incomplete_sota}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\multicolumn{6}{c}{\textbf{(a) 10-TCGA Missing-Block Benchmark (ARI / ACC / $-\log_{10}p_{\mathrm{perm}}$ across 10 Cohorts $\times$ 3 Seeds = 30 Runs)}} \\",
        r"\midrule",
        r"Method & 10\% Missing & 30\% Missing & 50\% Missing & \shortstack{Sig.\ Runs\\(10/30/50\%)} & Handling Mode \\",
        r"\midrule",
    ]
    inc_methods = [
        ("MIVS-CL", "Online mask subspace"),
        ("NEMO", "Co-obs. intersection"),
        ("IMSC-AGL", "Masked self-rep. graph"),
        ("GIMC", "Locality diffusion NMF"),
        ("UEAF", "Reverse-proj. inference"),
        ("MIVS-OpenLoop (0-imp)", "Zero imputation"),
        ("SNF (0-imp)", "Zero imputation"),
    ]
    g1 = inc10.assign(sig=(inc10["perm_p"] < 0.05).astype(int)).groupby(["method", "missing_rate"])[
        ["clean_retention_ari", "clean_retention_acc", "neg_log10_perm_p", "sig"]
    ].agg({"clean_retention_ari": "mean", "clean_retention_acc": "mean", "neg_log10_perm_p": "mean", "sig": "sum"})
    for m, mode in inc_methods:
        s10 = f"{g1.loc[(m, 0.1), 'clean_retention_ari']:.3f} / {g1.loc[(m, 0.1), 'clean_retention_acc']:.3f} / {g1.loc[(m, 0.1), 'neg_log10_perm_p']:.3f}"
        s30 = f"{g1.loc[(m, 0.3), 'clean_retention_ari']:.3f} / {g1.loc[(m, 0.3), 'clean_retention_acc']:.3f} / {g1.loc[(m, 0.3), 'neg_log10_perm_p']:.3f}"
        s50 = f"{g1.loc[(m, 0.5), 'clean_retention_ari']:.3f} / {g1.loc[(m, 0.5), 'clean_retention_acc']:.3f} / {g1.loc[(m, 0.5), 'neg_log10_perm_p']:.3f}"
        sg = f"{int(g1.loc[(m, 0.1), 'sig'])} / {int(g1.loc[(m, 0.3), 'sig'])} / {int(g1.loc[(m, 0.5), 'sig'])}"
        lbl = f"\\textbf{{{m}}}" if m == "MIVS-CL" else m
        lines.append(f"{lbl} & {s10} & {s30} & {s50} & {sg} & {mode} \\\\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{c}{\textbf{(b) Real Unaligned Partial TCGA Cohorts ($N_{\mathrm{total}}=4{,}824$ Patients, $1{,}708$ Partially Observed across 10/10 Cohorts)}} \\",
        r"\midrule",
        r"Method & \shortstack{Sig.\ Cohorts\\($p_{\mathrm{perm}}{<}0.05$)} & \shortstack{Mean / Med.\\$-\log_{10}p_{\mathrm{perm}}$} & \shortstack{Mean\\Silhouette} & \shortstack{Mask Leakage\\(NMI / $V$)} & \shortstack{Mean T4\\Time (s)} \\",
        r"\midrule",
    ])
    real_methods = ["MIVS-CL", "NEMO", "IMSC-AGL", "GIMC", "UEAF", "SNF (0-imp)"]
    for m in real_methods:
        sub = real_p[real_p["method"] == m]
        lsub = leak[leak["method"] == m]
        sig_c = int((sub["perm_p"] < 0.05).sum())
        mn = float(sub["neg_log10_perm_p"].mean())
        md = float(sub["neg_log10_perm_p"].median())
        sil = float(sub["silhouette"].mean())
        lnmi = float(lsub["leakage_nmi"].mean())
        lcv = float(lsub["leakage_cramers_v"].mean())
        rt = float(sub["runtime_sec"].mean())
        lbl = f"\\textbf{{{m}}}" if m == "MIVS-CL" else m
        lines.append(f"{lbl} & {sig_c}/10 & {mn:.3f} / {md:.3f} & {sil:.3f} & {lnmi:.3f} / {lcv:.3f} & {rt:.3f} \\\\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (TAB_DIR / "p1_tab5_incomplete_sota_real.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    RES3_DIR = ROOT / "results_v3"
    summary = pd.read_csv(RES2_DIR / "cohort_summary_v2.csv")
    bench = pd.read_csv(RES2_DIR / "tcga_benchmark_v2.csv")
    ksens = pd.read_csv(RES2_DIR / "k_sensitivity_v2.csv")
    partial = pd.read_csv(RES2_DIR / "partial_omics_v2.csv")
    assign = pd.read_csv(RES2_DIR / "survival_assignments_v2.csv")
    pam50 = pd.read_csv(RES2_DIR / "pam50_contingency_v2.csv")
    conc = pd.read_csv(RES2_DIR / "subtype_concordance_v2.csv")
    cox = pd.read_csv(RES2_DIR / "clinical_cox_v2.csv")
    reactome = pd.read_csv(RES2_DIR / "reactome_pathways_v2.csv")
    mod_ab = pd.read_csv(RES2_DIR / "modality_ablation_v2.csv")
    inc10 = pd.read_csv(RES3_DIR / "incomplete_10tcga_v3.csv")
    real_p = pd.read_csv(RES3_DIR / "real_partial_tcga_v3.csv")
    leak = pd.read_csv(RES3_DIR / "real_partial_leakage_v3.csv")
    stress = pd.read_csv(RES3_DIR / "noise_scale_stress_v3.csv")
    conv = json.loads((RES3_DIR / "convergence_v3.json").read_text())
    sens = pd.read_csv(RES3_DIR / "hyperparam_sensitivity_v3.csv")

    make_p1_fig1_framework()
    make_p1_fig2_tcga_benchmark(bench, ksens)
    make_p1_fig3_partial_omics(partial, mod_ab, bench)
    make_clinical_biology_figure(assign, bench, pam50, cox, reactome, FIG_DIR / "p1_fig4_clinical_biology.pdf")
    make_p1_fig5_revision_validation(stress, conv, sens)
    write_p1_tab1_cohorts(summary)
    write_p1_tab2_main_benchmark(bench, ksens)
    write_p1_tab3_partial_ablation(bench, ksens, mod_ab)
    write_clinical_bio_table(cox, conc, reactome, TAB_DIR / "p1_tab4_clinical_bio.tex", "MIVS-CL", "tab:p1_clinical")
    write_p1_tab5_incomplete_sota_real(inc10, real_p, leak)
    print("Generated Paper 1 assets:", len(list(FIG_DIR.glob("*.pdf"))), "figs,", len(list(TAB_DIR.glob("*.tex"))), "tabs")

if __name__ == "__main__":
    main()
