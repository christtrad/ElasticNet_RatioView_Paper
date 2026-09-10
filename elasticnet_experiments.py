"""
Experiments for "An Interpretable Ratio and Log-Ratio View of Elastic Net
Regularization" (El Hajjar & Trad).

Convention (matches scikit-learn's ElasticNet docstring exactly):
    penalty(w) = lambda1 * ||w||_1 + 0.5 * lambda2 * ||w||_2^2
    alpha      = lambda1 + lambda2                 (total penalty, T)
    rho        = lambda1 / (lambda1 + lambda2)      (l1_ratio)
    B          = lambda1 / lambda2 = rho / (1 - rho)
    z          = log(B) = logit(rho)

All randomness is seeded. All numbers printed here are transcribed verbatim
into the manuscript -- nothing in the paper is invented.
"""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.datasets import load_diabetes

FIGDIR = "elasticnet_figures"
RESULTS = {}

# ----------------------------------------------------------------------
# Shared figure style -- serif to match the manuscript body text, muted
# recessive chrome, and a fixed categorical palette validated for color-
# vision-deficiency safety (the Group 1/Group 2 red/blue pair: worst-case
# CVD delta-E 21.6 and normal-vision delta-E 32.3, both well above the
# 8/15 targets; validated with the dataviz skill's validate_palette.js).
# ----------------------------------------------------------------------
plt.rcParams.update(
    {
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3c2b7",
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
        "text.color": "#0b0b0b",
        "axes.labelcolor": "#0b0b0b",
    }
)

COLOR_G1 = "#e34948"  # Group 1 (true beta = +2)
COLOR_G2 = "#2a78d6"  # Group 2 (true beta = -1)
COLOR_NULL = "#898781"  # Group 3 (null) + noise features -- de-emphasized
COLOR_STANDARD = "#898781"  # standard (rho-uniform) tuning grid -- baseline
COLOR_PROPOSED = "#eb6834"  # proposed (z-uniform) tuning grid -- highlighted
GRID_KW = dict(axis="y", color="#e1e0d9", linewidth=0.7, zorder=0)

# ----------------------------------------------------------------------
# Coordinate conversions (the bijection at the heart of the paper)
# ----------------------------------------------------------------------


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(rho):
    return np.log(rho / (1.0 - rho))


def add_rho_axis(ax):
    """Secondary top x-axis translating z back to the standard rho=l1_ratio,
    so the ratio-path figures visibly connect to the software-standard
    parameterization rather than requiring the reader to convert mentally."""
    sec = ax.secondary_xaxis("top", functions=(sigmoid, logit))
    rho_ticks = [0.01, 0.1, 0.5, 0.9, 0.99]
    sec.set_xticks(rho_ticks)
    sec.set_xticklabels([f"{r:g}" for r in rho_ticks])
    sec.set_xlabel(
        r"$\rho$ (standard l1_ratio)", fontsize=8.5, color="#52514e", labelpad=6
    )
    sec.tick_params(labelsize=8, colors="#52514e")
    for spine in sec.spines.values():
        spine.set_color("#c3c2b7")
    return sec


def Tz_to_alpha_rho(T, z):
    return T, sigmoid(z)


def alpha_rho_to_Tz(alpha, rho):
    return alpha, logit(rho)


# ----------------------------------------------------------------------
# Study A: controlled correlated-groups simulation (ratio-path analysis)
# ----------------------------------------------------------------------


def study_a():
    rng = np.random.RandomState(42)
    n = 200
    n_per_group = 5
    n_groups = 3
    n_noise = 15

    # Three correlated blocks built from a shared latent factor per block.
    latents = rng.normal(size=(n, n_groups))
    blocks = []
    for g in range(n_groups):
        block = latents[:, [g]] + 0.35 * rng.normal(size=(n, n_per_group))
        blocks.append(block)
    X_groups = np.hstack(blocks)  # n x 15, within-block corr ~0.85-0.9
    X_noise = rng.normal(size=(n, n_noise))  # independent noise features
    X = np.hstack([X_groups, X_noise])
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    p_groups = n_groups * n_per_group
    p_total = p_groups + n_noise

    # True coefficients: group 1 -> +2 (all members equal), group 2 -> -1
    # (all members equal), group 3 -> 0 (null signal group), noise -> 0.
    beta_true = np.zeros(p_total)
    beta_true[0:5] = 2.0
    beta_true[5:10] = -1.0
    beta_true[10:15] = 0.0

    y = X @ beta_true + rng.normal(scale=1.0, size=n)

    within_group_corr = [
        np.corrcoef(X_groups[:, g * 5 : (g + 1) * 5], rowvar=False)
        for g in range(n_groups)
    ]
    mean_offdiag_corr = [
        (c.sum() - np.trace(c)) / (c.size - c.shape[0]) for c in within_group_corr
    ]
    RESULTS["studyA_mean_within_group_corr"] = mean_offdiag_corr

    # Select T once, at the balanced point z=0 (rho=0.5), via 5-fold CV.
    # This T is then HELD FIXED while z is swept -- isolating the effect
    # of the ratio coordinate from the effect of overall penalty strength.
    enet_cv = ElasticNetCV(
        l1_ratio=0.5,
        alphas=np.logspace(-3, 1, 60),
        cv=5,
        random_state=0,
        max_iter=20000,
    )
    enet_cv.fit(X, y)
    T_fixed = float(enet_cv.alpha_)
    RESULTS["studyA_T_fixed"] = T_fixed

    z_grid = np.linspace(-6, 6, 61)
    coefs = np.zeros((len(z_grid), p_total))
    support_size = np.zeros(len(z_grid), dtype=int)
    group_std = np.zeros((len(z_grid), n_groups))

    for i, z in enumerate(z_grid):
        alpha, rho = Tz_to_alpha_rho(T_fixed, z)
        rho = float(np.clip(rho, 1e-6, 1 - 1e-6))
        m = ElasticNet(alpha=alpha, l1_ratio=rho, max_iter=20000)
        m.fit(X, y)
        coefs[i] = m.coef_
        support_size[i] = int(np.sum(np.abs(m.coef_) > 1e-8))
        for g in range(n_groups):
            group_std[i, g] = np.std(m.coef_[g * 5 : (g + 1) * 5])

    # z* transition: first z at which support size drops to <= 20 (out of 30)
    below = np.where(support_size <= 20)[0]
    z_star_sparsify = float(z_grid[below[0]]) if len(below) else None
    # z* for group1: first z at which within-group std exceeds 0.25*|true beta|=0.5
    g1_thresh = np.where(group_std[:, 0] > 0.5)[0]
    z_star_group1 = float(z_grid[g1_thresh[0]]) if len(g1_thresh) else None
    RESULTS["studyA_z_star_sparsify_support_le_20"] = z_star_sparsify
    RESULTS["studyA_z_star_group1_std_gt_0.5"] = z_star_group1
    RESULTS["studyA_support_size_at_z_-6_0_6"] = [
        int(support_size[0]),
        int(support_size[len(z_grid) // 2]),
        int(support_size[-1]),
    ]
    RESULTS["studyA_group1_std_at_z_-6_0_6"] = [
        float(group_std[0, 0]),
        float(group_std[len(z_grid) // 2, 0]),
        float(group_std[-1, 0]),
    ]
    RESULTS["studyA_group2_std_at_z_-6_0_6"] = [
        float(group_std[0, 1]),
        float(group_std[len(z_grid) // 2, 1]),
        float(group_std[-1, 1]),
    ]
    RESULTS["studyA_group3_std_at_z_-6_0_6"] = [
        float(group_std[0, 2]),
        float(group_std[len(z_grid) // 2, 2]),
        float(group_std[-1, 2]),
    ]
    RESULTS["studyA_group3_null_active_count_at_z_-6_0_6"] = [
        int(np.sum(np.abs(coefs[0, 10:15]) > 1e-8)),
        int(np.sum(np.abs(coefs[len(z_grid) // 2, 10:15]) > 1e-8)),
        int(np.sum(np.abs(coefs[-1, 10:15]) > 1e-8)),
    ]

    # Figure 1: coefficient paths vs z
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.grid(**GRID_KW)
    ax.axvline(0, color="#52514e", lw=0.9, ls=(0, (4, 3)), zorder=1)
    for j in range(10, p_total):
        ax.plot(
            z_grid,
            coefs[:, j],
            color=COLOR_NULL,
            lw=0.8,
            alpha=0.55,
            zorder=2,
            label="Null group + noise ($\\beta=0$)" if j == 10 else None,
        )
    for j in range(5):
        ax.plot(
            z_grid,
            coefs[:, j],
            color=COLOR_G1,
            lw=1.6,
            solid_capstyle="round",
            zorder=3,
            label="Group 1 ($\\beta=2$)" if j == 0 else None,
        )
    for j in range(5, 10):
        ax.plot(
            z_grid,
            coefs[:, j],
            color=COLOR_G2,
            lw=1.6,
            solid_capstyle="round",
            zorder=3,
            label="Group 2 ($\\beta=-1$)" if j == 5 else None,
        )
    ax.set_xlim(z_grid.min(), z_grid.max())
    ax.set_xlabel("$z=\\log(\\lambda_1/\\lambda_2)$")
    ax.set_ylabel("Fitted coefficient")
    add_rho_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]  # Group 1, Group 2, Null+noise -- not draw order
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="center left",
        handlelength=1.6,
        labelspacing=0.4,
    )
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/ratio_path_coefficients.png")
    plt.close(fig)

    # Figure 2: support size and within-group dispersion vs z
    fig, axes = plt.subplots(
        2, 1, figsize=(6.0, 5.2), sharex=True, height_ratios=[1, 1.3]
    )
    for ax_i in axes:
        ax_i.grid(**GRID_KW)
        ax_i.axvspan(z_grid.min(), 0, color=COLOR_G2, alpha=0.05, zorder=0)
        ax_i.axvspan(0, z_grid.max(), color=COLOR_G1, alpha=0.05, zorder=0)
        ax_i.axvline(0, color="#52514e", lw=0.9, ls=(0, (4, 3)), zorder=1)
    axes[0].plot(z_grid, support_size, color="#0b0b0b", lw=1.6, zorder=3)
    axes[0].set_ylabel("Active features (of 30)")
    axes[0].text(
        0.02,
        0.90,
        "ridge-like",
        transform=axes[0].transAxes,
        fontsize=8,
        style="italic",
        color="#52514e",
        va="top",
    )
    axes[0].text(
        0.98,
        0.90,
        "Lasso-like",
        transform=axes[0].transAxes,
        fontsize=8,
        style="italic",
        color="#52514e",
        va="top",
        ha="right",
    )
    add_rho_axis(axes[0])
    axes[1].plot(
        z_grid,
        group_std[:, 0],
        color=COLOR_G1,
        lw=1.6,
        zorder=3,
        label="Group 1 std.",
    )
    axes[1].plot(
        z_grid,
        group_std[:, 1],
        color=COLOR_G2,
        lw=1.6,
        zorder=3,
        label="Group 2 std.",
    )
    axes[1].plot(
        z_grid,
        group_std[:, 2],
        color=COLOR_NULL,
        lw=1.6,
        zorder=3,
        label="Group 3 (null) std.",
    )
    axes[1].set_xlim(z_grid.min(), z_grid.max())
    axes[1].set_xlabel("$z=\\log(\\lambda_1/\\lambda_2)$")
    axes[1].set_ylabel("Within-group coef. std.")
    axes[1].legend(loc="upper left", handlelength=1.6, labelspacing=0.4)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/ratio_path_support_and_grouping.png")
    plt.close(fig)

    print("=== Study A ===")
    print(
        json.dumps(
            {k: v for k, v in RESULTS.items() if k.startswith("studyA")}, indent=2
        )
    )


# ----------------------------------------------------------------------
# Study B: real dataset -- tuning-grid comparison + bijection check
# ----------------------------------------------------------------------


def study_b():
    data = load_diabetes()
    X, y = data.data, data.target
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    feature_names = data.feature_names

    kf = KFold(n_splits=5, shuffle=True, random_state=0)

    N = 7  # grid points per axis, identical for both designs
    T_grid = np.logspace(-2, 1.5, N)
    rho_grid_standard = np.linspace(0.02, 0.98, N)
    z_grid_proposed = np.linspace(-4, 4, N)
    rho_grid_proposed = sigmoid(z_grid_proposed)

    def cv_mse(alpha, rho):
        m = ElasticNet(
            alpha=alpha, l1_ratio=float(np.clip(rho, 1e-6, 1 - 1e-6)), max_iter=20000
        )
        scores = cross_val_score(m, X, y, cv=kf, scoring="neg_mean_squared_error")
        return -scores.mean()

    def support_size(alpha, rho):
        m = ElasticNet(
            alpha=alpha, l1_ratio=float(np.clip(rho, 1e-6, 1 - 1e-6)), max_iter=20000
        )
        m.fit(X, y)
        return int(np.sum(np.abs(m.coef_) > 1e-8))

    best_std = {"mse": np.inf}
    best_prop = {"mse": np.inf}
    support_std_by_T = {}
    support_prop_by_T = {}

    for T in T_grid:
        supp_std = [support_size(T, r) for r in rho_grid_standard]
        supp_prop = [support_size(T, r) for r in rho_grid_proposed]
        support_std_by_T[float(T)] = supp_std
        support_prop_by_T[float(T)] = supp_prop
        for r in rho_grid_standard:
            mse = cv_mse(T, r)
            if mse < best_std["mse"]:
                best_std = {"mse": mse, "alpha": float(T), "rho": float(r)}
        for r in rho_grid_proposed:
            mse = cv_mse(T, r)
            if mse < best_prop["mse"]:
                best_prop = {"mse": mse, "alpha": float(T), "rho": float(r)}

    RESULTS["studyB_best_standard_grid"] = best_std
    RESULTS["studyB_best_proposed_grid"] = best_prop

    # Aggregate coverage over the FULL grid (all N_T x N points), not just
    # the single best-T slice -- avoids drawing conclusions from one row.
    all_supp_std = [s for row in support_std_by_T.values() for s in row]
    all_supp_prop = [s for row in support_prop_by_T.values() for s in row]
    per_T_distinct_std = [len(set(row)) for row in support_std_by_T.values()]
    per_T_distinct_prop = [len(set(row)) for row in support_prop_by_T.values()]
    RESULTS["studyB_fullgrid_distinct_support_sizes_standard"] = len(set(all_supp_std))
    RESULTS["studyB_fullgrid_distinct_support_sizes_proposed"] = len(set(all_supp_prop))
    RESULTS["studyB_fullgrid_support_size_std_standard"] = float(np.std(all_supp_std))
    RESULTS["studyB_fullgrid_support_size_std_proposed"] = float(np.std(all_supp_prop))
    RESULTS["studyB_per_T_distinct_support_sizes_standard"] = per_T_distinct_std
    RESULTS["studyB_per_T_distinct_support_sizes_proposed"] = per_T_distinct_prop
    RESULTS["studyB_mean_per_T_distinct_standard"] = float(np.mean(per_T_distinct_std))
    RESULTS["studyB_mean_per_T_distinct_proposed"] = float(np.mean(per_T_distinct_prop))

    # Coverage metric: at the CV-best T for each design, how many DISTINCT
    # support sizes does the rho-axis sweep actually realize, out of N points?
    T_for_coverage = best_std["alpha"]
    supp_std_at_Tbest = [support_size(T_for_coverage, r) for r in rho_grid_standard]
    supp_prop_at_Tbest = [support_size(T_for_coverage, r) for r in rho_grid_proposed]
    RESULTS["studyB_support_sizes_standard_grid_at_bestT"] = supp_std_at_Tbest
    RESULTS["studyB_support_sizes_proposed_grid_at_bestT"] = supp_prop_at_Tbest
    RESULTS["studyB_distinct_support_sizes_standard"] = len(set(supp_std_at_Tbest))
    RESULTS["studyB_distinct_support_sizes_proposed"] = len(set(supp_prop_at_Tbest))
    RESULTS["studyB_support_size_std_standard"] = float(np.std(supp_std_at_Tbest))
    RESULTS["studyB_support_size_std_proposed"] = float(np.std(supp_prop_at_Tbest))

    # Bijection round-trip check
    alpha_star, rho_star = best_std["alpha"], best_std["rho"]
    T_rt, z_rt = alpha_rho_to_Tz(alpha_star, rho_star)
    alpha_rt, rho_rt = Tz_to_alpha_rho(T_rt, z_rt)
    m1 = ElasticNet(alpha=alpha_star, l1_ratio=rho_star, max_iter=20000).fit(X, y)
    m2 = ElasticNet(alpha=alpha_rt, l1_ratio=rho_rt, max_iter=20000).fit(X, y)
    max_abs_diff = float(np.max(np.abs(m1.coef_ - m2.coef_)))
    RESULTS["studyB_roundtrip_max_abs_coef_diff"] = max_abs_diff
    RESULTS["studyB_roundtrip_alpha_rho_Tz"] = {
        "alpha_star": alpha_star,
        "rho_star": rho_star,
        "T_rt": T_rt,
        "z_rt": z_rt,
        "alpha_rt": alpha_rt,
        "rho_rt": rho_rt,
    }

    # Final coefficient table on the CV-best model
    m_final = ElasticNet(alpha=alpha_star, l1_ratio=rho_star, max_iter=20000).fit(X, y)
    RESULTS["studyB_final_coefs"] = dict(
        zip(feature_names, [float(c) for c in m_final.coef_])
    )
    RESULTS["studyB_final_alpha_rho"] = {"alpha": alpha_star, "rho": rho_star}
    RESULTS["studyB_final_T_z"] = {"T": T_rt, "z": z_rt}

    # Figure 3: support-size coverage comparison at best T
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.grid(**GRID_KW)
    idx = np.arange(1, N + 1)
    # Small symmetric x-offset keeps coincident points (both designs realize
    # the same support size at several grid points) visible side by side
    # instead of one marker silently occluding the other.
    offset = 0.06
    ax.plot(
        idx - offset,
        supp_std_at_Tbest,
        marker="o",
        markersize=6.5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        color=COLOR_STANDARD,
        lw=1.6,
        zorder=2,
        label="Standard grid (uniform $\\rho$)",
    )
    ax.plot(
        idx + offset,
        supp_prop_at_Tbest,
        marker="s",
        markersize=6.5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        color=COLOR_PROPOSED,
        lw=1.6,
        zorder=3,
        label="Proposed grid (uniform $z$)",
    )
    ax.set_xticks(idx)
    ax.set_xlim(0.5, N + 0.5)
    ax.set_xlabel("Grid point index (same $T$, $N=7$ points)")
    ax.set_ylabel("Active features (of 10)")
    ax.legend(loc="lower left", handlelength=1.6, labelspacing=0.4)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/tuning_grid_coverage.png")
    plt.close(fig)

    print("=== Study B ===")
    print(
        json.dumps(
            {k: v for k, v in RESULTS.items() if k.startswith("studyB")}, indent=2
        )
    )


if __name__ == "__main__":
    study_a()
    study_b()
    with open("elasticnet_results.json", "w") as f:
        json.dump(RESULTS, f, indent=2)
    print("\nSaved elasticnet_results.json and figures in", FIGDIR)
