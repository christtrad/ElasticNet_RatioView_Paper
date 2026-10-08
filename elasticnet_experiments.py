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
import warnings
import numpy as np
import matplotlib
from scipy import stats
from sklearn.exceptions import ConvergenceWarning

# Study C deliberately trades convergence tightness for replicate count at
# low T (matching Comments_SK/section_velocity_draft.tex's own tol=1e-5,
# max_iter=8000 choice for the exploratory pass); the r=0.98 headline row is
# re-verified at tol=1e-7 separately. Silence the resulting per-fit warnings.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import KFold, RepeatedKFold, cross_val_score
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
COLOR_ARC = "#2a78d6"  # arc-length (u=softplus(z))-uniform tuning grid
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


def make_block_design(
    rng, n, block_size, signal_betas, n_null_blocks, n_noise, r, snr=None, noise_std=1.0
):
    """Standardized design built from correlated blocks of predictors, shared
    by Study A (grouping) and Study C (velocity/grid) so both rest on the
    same generator.

    Each block (signal or null) is sqrt(r)*shared_latent +
    sqrt(1-r)*idiosyncratic noise, giving within-block correlation ~= r
    before standardization. `signal_betas` gives one true coefficient per
    signal block (applied to every member of that block); null blocks and
    the independent noise features have true coefficient 0. If `snr` is
    given, the noise standard deviation is set so that
    Var(X @ beta_true) / Var(noise) = snr; otherwise `noise_std` is used
    directly.
    """
    n_signal_blocks = len(signal_betas)
    n_blocks = n_signal_blocks + n_null_blocks
    latents = rng.normal(size=(n, n_blocks))
    blocks = [
        np.sqrt(r) * latents[:, [g]] + np.sqrt(1 - r) * rng.normal(size=(n, block_size))
        for g in range(n_blocks)
    ]
    X_blocks = np.hstack(blocks)
    X = (
        np.hstack([X_blocks, rng.normal(size=(n, n_noise))])
        if n_noise > 0
        else X_blocks
    )
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    p = X.shape[1]
    beta_true = np.zeros(p)
    for g, b in enumerate(signal_betas):
        beta_true[g * block_size : (g + 1) * block_size] = b

    signal = X @ beta_true
    if snr is not None and np.var(signal) > 0:
        noise_std = float(np.sqrt(np.var(signal) / snr))
    y = signal + rng.normal(scale=noise_std, size=n)
    return X, y, beta_true


def _mean_se(arr, axis=0):
    mean = arr.mean(axis=axis)
    se = arr.std(axis=axis, ddof=1) / np.sqrt(arr.shape[axis])
    return mean, se


# ----------------------------------------------------------------------
# Study A: controlled correlated-groups simulation (ratio-path analysis)
# ----------------------------------------------------------------------


BLOCK = 5
N_GROUPS_SIGNAL = 2
N_NULL_BLOCKS_A = 1
N_NOISE_A = 15
SIGNAL_BETAS_A = [2.0, -1.0]


def _support_and_group_std(X, y, T, z_grid, n_signal_blocks, block, n_null_blocks):
    n_series = n_signal_blocks + n_null_blocks
    support = np.zeros(len(z_grid), dtype=int)
    group_std = np.zeros((len(z_grid), n_series))
    null_active = np.zeros(len(z_grid), dtype=int)
    null_slice = slice(
        block * n_signal_blocks, block * (n_signal_blocks + n_null_blocks)
    )
    for i, z in enumerate(z_grid):
        alpha, rho = Tz_to_alpha_rho(T, z)
        rho = float(np.clip(rho, 1e-6, 1 - 1e-6))
        m = ElasticNet(alpha=alpha, l1_ratio=rho, max_iter=20000)
        m.fit(X, y)
        support[i] = int(np.sum(np.abs(m.coef_) > 1e-8))
        for g in range(n_series):
            group_std[i, g] = np.std(m.coef_[g * block : (g + 1) * block])
        null_active[i] = int(np.sum(np.abs(m.coef_[null_slice]) > 1e-8))
    return support, group_std, null_active


def plot_fig2(mc_summary, Z_GRID, R_VALUES, p_total):
    """Figure 2: Monte Carlo support size and Group-1 dispersion versus z."""
    # Figure 2: MC support size and Group-1 dispersion vs z, one curve
    # per r.
    r_colors = {0.5: "#c9c6b8", 0.7: "#a6a394", 0.9: "#eb6834", 0.99: "#c0392b"}
    fig, axes = plt.subplots(
        2, 1, figsize=(6.2, 5.6), sharex=True, height_ratios=[1, 1.3]
    )
    for ax_i in axes:
        ax_i.grid(**GRID_KW)
        ax_i.axvline(0, color="#52514e", lw=0.9, ls=(0, (4, 3)), zorder=1)
    for r in R_VALUES:
        s = mc_summary[r]
        axes[0].plot(
            Z_GRID,
            s["support_mean"],
            color=r_colors[r],
            lw=1.6,
            zorder=3,
            label=f"$r={r}$",
        )
        axes[0].fill_between(
            Z_GRID,
            np.array(s["support_mean"]) - np.array(s["support_se"]),
            np.array(s["support_mean"]) + np.array(s["support_se"]),
            color=r_colors[r],
            alpha=0.18,
            zorder=2,
            linewidth=0,
        )
    axes[0].set_ylabel(f"Active features (of {p_total})")
    axes[0].legend(
        loc="lower left", handlelength=1.6, labelspacing=0.3, ncol=2, fontsize=7.5
    )
    add_rho_axis(axes[0])
    for r in R_VALUES:
        s = mc_summary[r]
        axes[1].plot(Z_GRID, s["group1_std_mean"], color=r_colors[r], lw=1.6, zorder=3)
        axes[1].fill_between(
            Z_GRID,
            np.array(s["group1_std_mean"]) - np.array(s["group1_std_se"]),
            np.array(s["group1_std_mean"]) + np.array(s["group1_std_se"]),
            color=r_colors[r],
            alpha=0.18,
            zorder=2,
            linewidth=0,
        )
    axes[1].set_xlim(Z_GRID.min(), Z_GRID.max())
    axes[1].set_xlabel("$z=\\log(\\lambda_1/\\lambda_2)$")
    axes[1].set_ylabel("Group 1 within-group\ncoef. std. (mean $\\pm$ SE, 200 reps)")
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/ratio_path_support_and_grouping.png")
    plt.close(fig)


def study_a():
    """Ratio-path and grouping evidence (merges the paper's former Ratio-Path
    Analysis and Grouped-Feature Interpretation sections). Reports: (1) one
    illustrative single-realization coefficient path, (2) a 200-replicate
    Monte Carlo sweep over within-block correlation r, with every quantity
    reported as mean +/- SE, (3) a T-robustness check, and (4) a p>n variant
    of the same grouping design."""
    Z_GRID = np.linspace(-6, 6, 25)
    R_VALUES = [0.5, 0.7, 0.9, 0.99]
    N_REPS = 200

    # ---------------------------------------------------------------
    # Illustrative single realization (r = 0.9, seed 42) for Figure 1.
    # This is illustrative only; all quantitative claims come from the
    # Monte Carlo summary below.
    # ---------------------------------------------------------------
    rng_illus = np.random.RandomState(42)
    X_illus, y_illus, _ = make_block_design(
        rng_illus,
        n=200,
        block_size=BLOCK,
        signal_betas=SIGNAL_BETAS_A,
        n_null_blocks=N_NULL_BLOCKS_A,
        n_noise=N_NOISE_A,
        r=0.9,
        noise_std=1.0,
    )
    p_total = X_illus.shape[1]
    corr_blocks = [
        np.corrcoef(X_illus[:, g * BLOCK : (g + 1) * BLOCK], rowvar=False)
        for g in range(N_GROUPS_SIGNAL + N_NULL_BLOCKS_A)
    ]
    RESULTS["studyA_illustrative_within_group_corr_r0.9"] = [
        float((c.sum() - np.trace(c)) / (c.size - c.shape[0])) for c in corr_blocks
    ]

    enet_cv = ElasticNetCV(
        l1_ratio=0.5,
        alphas=np.logspace(-3, 1, 30),
        cv=5,
        random_state=0,
        max_iter=20000,
    )
    enet_cv.fit(X_illus, y_illus)
    T_illus = float(enet_cv.alpha_)
    RESULTS["studyA_illustrative_T_fixed"] = T_illus

    z_grid_fine = np.linspace(-6, 6, 61)
    coefs = np.zeros((len(z_grid_fine), p_total))
    for i, z in enumerate(z_grid_fine):
        alpha, rho = Tz_to_alpha_rho(T_illus, z)
        rho = float(np.clip(rho, 1e-6, 1 - 1e-6))
        m = ElasticNet(alpha=alpha, l1_ratio=rho, max_iter=20000)
        m.fit(X_illus, y_illus)
        coefs[i] = m.coef_

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.grid(**GRID_KW)
    ax.axvline(0, color="#52514e", lw=0.9, ls=(0, (4, 3)), zorder=1)
    null_start = BLOCK * (N_GROUPS_SIGNAL + N_NULL_BLOCKS_A)
    for j in range(null_start, p_total):
        ax.plot(
            z_grid_fine,
            coefs[:, j],
            color=COLOR_NULL,
            lw=0.8,
            alpha=0.55,
            zorder=2,
            label="Null group + noise ($\\beta=0$)" if j == null_start else None,
        )
    for j in range(BLOCK):
        ax.plot(
            z_grid_fine,
            coefs[:, j],
            color=COLOR_G1,
            lw=1.6,
            solid_capstyle="round",
            zorder=3,
            label="Group 1 ($\\beta=2$)" if j == 0 else None,
        )
    for j in range(BLOCK, 2 * BLOCK):
        ax.plot(
            z_grid_fine,
            coefs[:, j],
            color=COLOR_G2,
            lw=1.6,
            solid_capstyle="round",
            zorder=3,
            label="Group 2 ($\\beta=-1$)" if j == BLOCK else None,
        )
    ax.set_xlim(z_grid_fine.min(), z_grid_fine.max())
    ax.set_xlabel("$z=\\log(\\lambda_1/\\lambda_2)$")
    ax.set_ylabel("Fitted coefficient")
    add_rho_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]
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

    # ---------------------------------------------------------------
    # Monte Carlo: N_REPS replicates x r in R_VALUES.
    # ---------------------------------------------------------------
    mc_support = {r: np.zeros((N_REPS, len(Z_GRID)), dtype=int) for r in R_VALUES}
    mc_group_std = {
        r: np.zeros((N_REPS, len(Z_GRID), N_GROUPS_SIGNAL + N_NULL_BLOCKS_A))
        for r in R_VALUES
    }
    mc_null_active = {r: np.zeros((N_REPS, len(Z_GRID)), dtype=int) for r in R_VALUES}
    mc_T = {r: np.zeros(N_REPS) for r in R_VALUES}

    seed_counter = 1000
    for r in R_VALUES:
        for rep in range(N_REPS):
            rng_rep = np.random.RandomState(seed_counter)
            seed_counter += 1
            X, y, _ = make_block_design(
                rng_rep,
                n=200,
                block_size=BLOCK,
                signal_betas=SIGNAL_BETAS_A,
                n_null_blocks=N_NULL_BLOCKS_A,
                n_noise=N_NOISE_A,
                r=r,
                noise_std=1.0,
            )
            cv = ElasticNetCV(
                l1_ratio=0.5,
                alphas=np.logspace(-3, 1, 30),
                cv=5,
                random_state=0,
                max_iter=20000,
            )
            cv.fit(X, y)
            T = float(cv.alpha_)
            mc_T[r][rep] = T
            support, group_std, null_active = _support_and_group_std(
                X, y, T, Z_GRID, N_GROUPS_SIGNAL, BLOCK, N_NULL_BLOCKS_A
            )
            mc_support[r][rep] = support
            mc_group_std[r][rep] = group_std
            mc_null_active[r][rep] = null_active

    mc_summary = {}
    checkpoint_idx = [0, len(Z_GRID) // 2, len(Z_GRID) - 1]  # z = -6, 0, 6
    checkpoint_table = {}
    for r in R_VALUES:
        supp_mean, supp_se = _mean_se(mc_support[r])
        gstd_mean, gstd_se = _mean_se(mc_group_std[r])
        null_active_mean, null_active_se = _mean_se(mc_null_active[r].astype(float))
        T_mean = float(np.mean(mc_T[r]))
        T_se = float(np.std(mc_T[r], ddof=1) / np.sqrt(N_REPS))
        mc_summary[r] = dict(
            T_mean=T_mean,
            T_se=T_se,
            support_mean=supp_mean.tolist(),
            support_se=supp_se.tolist(),
            group1_std_mean=gstd_mean[:, 0].tolist(),
            group1_std_se=gstd_se[:, 0].tolist(),
            group2_std_mean=gstd_mean[:, 1].tolist(),
            group2_std_se=gstd_se[:, 1].tolist(),
            group3_std_mean=gstd_mean[:, 2].tolist(),
            group3_std_se=gstd_se[:, 2].tolist(),
        )
        checkpoint_table[r] = {
            "z": [float(Z_GRID[i]) for i in checkpoint_idx],
            "support_mean": [float(supp_mean[i]) for i in checkpoint_idx],
            "support_se": [float(supp_se[i]) for i in checkpoint_idx],
            "group1_std_mean": [float(gstd_mean[i, 0]) for i in checkpoint_idx],
            "group1_std_se": [float(gstd_se[i, 0]) for i in checkpoint_idx],
            "group2_std_mean": [float(gstd_mean[i, 1]) for i in checkpoint_idx],
            "group2_std_se": [float(gstd_se[i, 1]) for i in checkpoint_idx],
            "group3_std_mean": [float(gstd_mean[i, 2]) for i in checkpoint_idx],
            "group3_std_se": [float(gstd_se[i, 2]) for i in checkpoint_idx],
            "null_active_mean": [float(null_active_mean[i]) for i in checkpoint_idx],
            "null_active_se": [float(null_active_se[i]) for i in checkpoint_idx],
        }

    RESULTS["studyA_mc_n_reps"] = N_REPS
    RESULTS["studyA_mc_r_values"] = R_VALUES
    RESULTS["studyA_mc_z_grid"] = Z_GRID.tolist()
    RESULTS["studyA_mc_summary_by_r"] = mc_summary
    RESULTS["studyA_mc_checkpoint_table"] = checkpoint_table

    plot_fig2(mc_summary, Z_GRID, R_VALUES, p_total)

    # ---------------------------------------------------------------
    # T-robustness check at r = 0.9: does the pattern survive fixing T
    # away from its CV-selected value?
    # ---------------------------------------------------------------
    T_ref = float(np.median(mc_T[0.9]))
    T_multipliers = [0.5, 1.0, 2.0]
    N_REPS_TROBUST = 50
    t_robust = {}
    for mult in T_multipliers:
        T_test = mult * T_ref
        g1_at_minus6, g1_at_plus6, supp_minus6, supp_plus6 = [], [], [], []
        for rep in range(N_REPS_TROBUST):
            rng_rep = np.random.RandomState(seed_counter)
            seed_counter += 1
            X, y, _ = make_block_design(
                rng_rep,
                n=200,
                block_size=BLOCK,
                signal_betas=SIGNAL_BETAS_A,
                n_null_blocks=N_NULL_BLOCKS_A,
                n_noise=N_NOISE_A,
                r=0.9,
                noise_std=1.0,
            )
            support, group_std, _ = _support_and_group_std(
                X,
                y,
                T_test,
                np.array([-6.0, 6.0]),
                N_GROUPS_SIGNAL,
                BLOCK,
                N_NULL_BLOCKS_A,
            )
            supp_minus6.append(support[0])
            supp_plus6.append(support[1])
            g1_at_minus6.append(group_std[0, 0])
            g1_at_plus6.append(group_std[1, 0])
        t_robust[mult] = dict(
            T=T_test,
            group1_std_minus6_mean=float(np.mean(g1_at_minus6)),
            group1_std_minus6_se=float(
                np.std(g1_at_minus6, ddof=1) / np.sqrt(N_REPS_TROBUST)
            ),
            group1_std_plus6_mean=float(np.mean(g1_at_plus6)),
            group1_std_plus6_se=float(
                np.std(g1_at_plus6, ddof=1) / np.sqrt(N_REPS_TROBUST)
            ),
            support_minus6_mean=float(np.mean(supp_minus6)),
            support_plus6_mean=float(np.mean(supp_plus6)),
        )
    RESULTS["studyA_T_robustness_r0.9"] = {"T_ref": T_ref, "by_multiplier": t_robust}

    # ---------------------------------------------------------------
    # p > n variant of the grouping simulation.
    # ---------------------------------------------------------------
    N_PGTN = 100
    P_PGTN = 300
    BLOCK_PGTN = 10
    N_SIGNAL_BLOCKS_PGTN = 10
    N_NULL_BLOCKS_PGTN = 20
    SIGNAL_BETAS_PGTN = [
        0.5 if i % 2 == 0 else -0.5 for i in range(N_SIGNAL_BLOCKS_PGTN)
    ]
    R_PGTN = 0.9
    N_REPS_PGTN = 50
    Z_GRID_PGTN = np.linspace(-6, 6, 13)

    pgtn_support = np.zeros((N_REPS_PGTN, len(Z_GRID_PGTN)), dtype=int)
    pgtn_signal_std = np.zeros((N_REPS_PGTN, len(Z_GRID_PGTN)))
    pgtn_null_std = np.zeros((N_REPS_PGTN, len(Z_GRID_PGTN)))

    for rep in range(N_REPS_PGTN):
        rng_rep = np.random.RandomState(seed_counter)
        seed_counter += 1
        X, y, _ = make_block_design(
            rng_rep,
            n=N_PGTN,
            block_size=BLOCK_PGTN,
            signal_betas=SIGNAL_BETAS_PGTN,
            n_null_blocks=N_NULL_BLOCKS_PGTN,
            n_noise=0,
            r=R_PGTN,
            snr=2.0,
        )
        cv = ElasticNetCV(
            l1_ratio=0.5,
            alphas=np.logspace(-3, 1, 30),
            cv=5,
            random_state=0,
            max_iter=5000,
            tol=1e-4,
        )
        cv.fit(X, y)
        T = float(cv.alpha_)
        for i, z in enumerate(Z_GRID_PGTN):
            alpha, rho = Tz_to_alpha_rho(T, z)
            rho = float(np.clip(rho, 1e-6, 1 - 1e-6))
            m = ElasticNet(alpha=alpha, l1_ratio=rho, max_iter=5000, tol=1e-4)
            m.fit(X, y)
            pgtn_support[rep, i] = int(np.sum(np.abs(m.coef_) > 1e-8))
            signal_block_stds = [
                np.std(m.coef_[b * BLOCK_PGTN : (b + 1) * BLOCK_PGTN])
                for b in range(N_SIGNAL_BLOCKS_PGTN)
            ]
            null_block_stds = [
                np.std(
                    m.coef_[
                        (N_SIGNAL_BLOCKS_PGTN + b) * BLOCK_PGTN : (
                            N_SIGNAL_BLOCKS_PGTN + b + 1
                        )
                        * BLOCK_PGTN
                    ]
                )
                for b in range(N_NULL_BLOCKS_PGTN)
            ]
            pgtn_signal_std[rep, i] = float(np.mean(signal_block_stds))
            pgtn_null_std[rep, i] = float(np.mean(null_block_stds))

    supp_mean, supp_se = _mean_se(pgtn_support.astype(float))
    sig_mean, sig_se = _mean_se(pgtn_signal_std)
    null_mean, null_se = _mean_se(pgtn_null_std)
    pgtn_checkpoint_idx = [0, len(Z_GRID_PGTN) // 2, len(Z_GRID_PGTN) - 1]
    RESULTS["studyA_pgtn_design"] = dict(
        n=N_PGTN,
        p=P_PGTN,
        block_size=BLOCK_PGTN,
        n_signal_blocks=N_SIGNAL_BLOCKS_PGTN,
        n_null_blocks=N_NULL_BLOCKS_PGTN,
        r=R_PGTN,
        n_reps=N_REPS_PGTN,
    )
    RESULTS["studyA_pgtn_z_grid"] = Z_GRID_PGTN.tolist()
    RESULTS["studyA_pgtn_support_mean"] = supp_mean.tolist()
    RESULTS["studyA_pgtn_support_se"] = supp_se.tolist()
    RESULTS["studyA_pgtn_signal_block_std_mean"] = sig_mean.tolist()
    RESULTS["studyA_pgtn_signal_block_std_se"] = sig_se.tolist()
    RESULTS["studyA_pgtn_null_block_std_mean"] = null_mean.tolist()
    RESULTS["studyA_pgtn_null_block_std_se"] = null_se.tolist()
    RESULTS["studyA_pgtn_checkpoint_table"] = {
        "z": [float(Z_GRID_PGTN[i]) for i in pgtn_checkpoint_idx],
        "support_mean": [float(supp_mean[i]) for i in pgtn_checkpoint_idx],
        "support_se": [float(supp_se[i]) for i in pgtn_checkpoint_idx],
        "signal_block_std_mean": [float(sig_mean[i]) for i in pgtn_checkpoint_idx],
        "signal_block_std_se": [float(sig_se[i]) for i in pgtn_checkpoint_idx],
        "null_block_std_mean": [float(null_mean[i]) for i in pgtn_checkpoint_idx],
        "null_block_std_se": [float(null_se[i]) for i in pgtn_checkpoint_idx],
    }

    fig, axes = plt.subplots(
        2, 1, figsize=(6.2, 5.2), sharex=True, height_ratios=[1, 1.3]
    )
    for ax_i in axes:
        ax_i.grid(**GRID_KW)
        ax_i.axvline(0, color="#52514e", lw=0.9, ls=(0, (4, 3)), zorder=1)
    axes[0].plot(Z_GRID_PGTN, supp_mean, color="#0b0b0b", lw=1.6, zorder=3)
    axes[0].fill_between(
        Z_GRID_PGTN,
        supp_mean - supp_se,
        supp_mean + supp_se,
        color="#0b0b0b",
        alpha=0.15,
        linewidth=0,
    )
    axes[0].set_ylabel(f"Active features (of {P_PGTN})")
    add_rho_axis(axes[0])
    axes[1].plot(
        Z_GRID_PGTN,
        sig_mean,
        color=COLOR_G1,
        lw=1.6,
        zorder=3,
        label="Signal-block mean std.",
    )
    axes[1].fill_between(
        Z_GRID_PGTN,
        sig_mean - sig_se,
        sig_mean + sig_se,
        color=COLOR_G1,
        alpha=0.18,
        linewidth=0,
    )
    axes[1].plot(
        Z_GRID_PGTN,
        null_mean,
        color=COLOR_NULL,
        lw=1.6,
        zorder=3,
        label="Null-block mean std.",
    )
    axes[1].fill_between(
        Z_GRID_PGTN,
        null_mean - null_se,
        null_mean + null_se,
        color=COLOR_NULL,
        alpha=0.18,
        linewidth=0,
    )
    axes[1].set_xlim(Z_GRID_PGTN.min(), Z_GRID_PGTN.max())
    axes[1].set_xlabel("$z=\\log(\\lambda_1/\\lambda_2)$")
    axes[1].set_ylabel("Mean within-block\ncoef. std. (mean $\\pm$ SE, 50 reps)")
    axes[1].legend(loc="upper left", handlelength=1.6, labelspacing=0.4)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/ratio_path_pgtn_grouping.png")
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


# ----------------------------------------------------------------------
# Study C: ratio-path velocity and tuning-grid design (Section "The
# Ratio-Path Velocity and Tuning-Grid Design"). Reproduces, with our own
# seeds and code, the grid-coverage/regret experiment described in
# Comments_SK/section_velocity_draft.tex.
# ----------------------------------------------------------------------

Z_REF_C = np.linspace(-4, 4, 49)
T_GRID_C = np.logspace(-2, 0.5, 5)
K_SIZES_C = [3, 5, 7, 9, 11]
N_REPS_C = 25
CONFIGS_C = [
    dict(
        name="r0.50",
        n=100,
        p=300,
        block_size=10,
        n_signal_blocks=10,
        n_null_blocks=20,
        r=0.50,
    ),
    dict(
        name="r0.90",
        n=100,
        p=300,
        block_size=10,
        n_signal_blocks=10,
        n_null_blocks=20,
        r=0.90,
    ),
    dict(
        name="r0.98",
        n=100,
        p=300,
        block_size=10,
        n_signal_blocks=10,
        n_null_blocks=20,
        r=0.98,
    ),
    dict(
        name="control",
        n=400,
        p=20,
        block_size=5,
        n_signal_blocks=2,
        n_null_blocks=2,
        r=0.10,
    ),
]


def _softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def _inv_softplus(u):
    return np.log(np.expm1(u))


def _fit_point(X, y, alpha, rho, tol=1e-5, max_iter=8000):
    m = ElasticNet(
        alpha=alpha,
        l1_ratio=float(np.clip(rho, 1e-6, 1 - 1e-6)),
        max_iter=max_iter,
        tol=tol,
    )
    m.fit(X, y)
    return m.coef_


def _make_folds(n, n_splits=5, seed=0):
    """Precompute K-fold split indices once per dataset; reused across every
    (T, rho) point evaluated on that dataset to avoid cross_val_score's
    per-call overhead (cloning, scorer lookup, dispatch), which dominates
    runtime at the scale of this experiment."""
    return list(
        KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n))
    )


def _cv_mse(X, y, alpha, rho, folds, tol=1e-5, max_iter=8000):
    rho = float(np.clip(rho, 1e-6, 1 - 1e-6))
    sq_errs = []
    for train_idx, test_idx in folds:
        m = ElasticNet(alpha=alpha, l1_ratio=rho, max_iter=max_iter, tol=tol)
        m.fit(X[train_idx], y[train_idx])
        pred = m.predict(X[test_idx])
        sq_errs.append(np.mean((y[test_idx] - pred) ** 2))
    return float(np.mean(sq_errs))


def _active_gram_eig_and_velocity(X, coef, T, z):
    active = np.abs(coef) > 1e-8
    if active.sum() == 0:
        return np.nan, 0.0, 0.0
    XA = X[:, active]
    n = X.shape[0]
    G_data = XA.T @ XA / n
    mu = float(np.linalg.eigvalsh(G_data).min())
    lam2 = T * sigmoid(-z)
    G = G_data + lam2 * np.eye(int(active.sum()))
    sA = np.sign(coef[active])
    diff = coef[active] - sA
    w = T * sigmoid(z) * sigmoid(-z)
    try:
        Ginv_diff = np.linalg.solve(G, diff)
    except np.linalg.LinAlgError:
        Ginv_diff = np.linalg.lstsq(G, diff, rcond=None)[0]
    speed_z = float(w * np.linalg.norm(Ginv_diff))
    speed_rho = float(T * np.linalg.norm(Ginv_diff))
    return mu, speed_z, speed_rho


def _grid_points(design, k):
    if design == "rho":
        rho_pts = np.linspace(sigmoid(-4.0), sigmoid(4.0), k)
        z_pts = logit(rho_pts)
    elif design == "z":
        z_pts = np.linspace(-4.0, 4.0, k)
        rho_pts = sigmoid(z_pts)
    else:  # arc-length-uniform, u = softplus(z)
        u_pts = np.linspace(_softplus(-4.0), _softplus(4.0), k)
        z_pts = _inv_softplus(u_pts)
        rho_pts = sigmoid(z_pts)
    return z_pts, rho_pts


def _run_config_replicate(
    cfg,
    seed,
    tol=1e-5,
    max_iter=8000,
    designs=("rho", "z", "u"),
    k_sizes=None,
    need_regret=True,
):
    """One Monte Carlo replicate of Study C for one configuration. Returns a
    dict of per-replicate quantities; used both for the main run (tol=1e-5)
    and the tighter-tolerance headline re-run (tol=1e-7, k_sizes=[7],
    need_regret=False, coverage only)."""
    k_sizes = K_SIZES_C if k_sizes is None else k_sizes
    n_signal = cfg["n_signal_blocks"]
    signal_betas = [0.5 if i % 2 == 0 else -0.5 for i in range(n_signal)]
    rng = np.random.RandomState(seed)
    X, y, _ = make_block_design(
        rng,
        n=cfg["n"],
        block_size=cfg["block_size"],
        signal_betas=signal_betas,
        n_null_blocks=cfg["n_null_blocks"],
        n_noise=0,
        r=cfg["r"],
        snr=2.0,
    )

    folds = _make_folds(X.shape[0], n_splits=5, seed=0)
    mse_cache = {}

    def cv_mse_cached(T, rho):
        key = (float(T), round(float(rho), 12))
        if key not in mse_cache:
            mse_cache[key] = _cv_mse(X, y, T, rho, folds, tol=tol, max_iter=max_iter)
        return mse_cache[key]

    coefs_ref, mse_ref = {}, {}
    for T in T_GRID_C:
        coefs = np.zeros((len(Z_REF_C), X.shape[1]))
        mses = np.zeros(len(Z_REF_C))
        for i, z in enumerate(Z_REF_C):
            rho = sigmoid(z)
            coefs[i] = _fit_point(X, y, T, rho, tol=tol, max_iter=max_iter)
            mses[i] = cv_mse_cached(T, rho)
        coefs_ref[T] = coefs
        mse_ref[T] = mses

    best_ref_mse, T_star, z_star_idx = np.inf, T_GRID_C[0], 0
    for T in T_GRID_C:
        idx = int(np.argmin(mse_ref[T]))
        if mse_ref[T][idx] < best_ref_mse:
            best_ref_mse, T_star, z_star_idx = mse_ref[T][idx], T, idx

    coefs_at_Tstar = coefs_ref[T_star]
    seg = np.linalg.norm(np.diff(coefs_at_Tstar, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])

    def arc_pos(z):
        return float(np.interp(z, Z_REF_C, cum))

    out = {"z_star": float(Z_REF_C[z_star_idx]), "T_star": float(T_star)}

    speed = None
    if "r0.98" in cfg["name"] or cfg["name"] == "r0.98":
        mus, sz, sr = [], [], []
        for i, z in enumerate(Z_REF_C):
            mu, vz, vrho = _active_gram_eig_and_velocity(
                X, coefs_at_Tstar[i], T_star, z
            )
            mus.append(mu)
            sz.append(vz)
            sr.append(vrho)
        speed = {"mu": mus, "speed_z": sz, "speed_rho": sr}
    out["speed"] = speed

    coverage_sparse, coverage_ridge, regret = {}, {}, {}
    for design in designs:
        for k in k_sizes:
            z_pts, rho_pts = _grid_points(design, k)
            order = np.argsort(z_pts)
            z_sorted = z_pts[order]
            pos_sorted = np.array([arc_pos(z) for z in z_sorted])
            gaps = np.diff(pos_sorted)
            gap_mid_z = (z_sorted[:-1] + z_sorted[1:]) / 2
            sparse_gaps = gaps[gap_mid_z > 0]
            ridge_gaps = gaps[gap_mid_z <= 0]
            coverage_sparse[(design, k)] = (
                float(sparse_gaps.max()) if len(sparse_gaps) else 0.0
            )
            coverage_ridge[(design, k)] = (
                float(ridge_gaps.max()) if len(ridge_gaps) else 0.0
            )

            if not need_regret:
                continue
            best_grid_mse = np.inf
            for T in T_GRID_C:
                for rho in rho_pts:
                    mse = cv_mse_cached(T, rho)
                    if mse < best_grid_mse:
                        best_grid_mse = mse
            regret[(design, k)] = float((best_grid_mse - best_ref_mse) / best_ref_mse)

    out["coverage_sparse"] = coverage_sparse
    out["coverage_ridge"] = coverage_ridge
    out["regret"] = regret
    return out


def study_c(n_jobs=12):
    from joblib import Parallel, delayed

    speed_records = {"mu": [], "speed_z": [], "speed_rho": []}

    for cfg in CONFIGS_C:
        coverage_sparse = {(d, k): [] for d in ("rho", "z", "u") for k in K_SIZES_C}
        coverage_ridge = {(d, k): [] for d in ("rho", "z", "u") for k in K_SIZES_C}
        regret = {(d, k): [] for d in ("rho", "z", "u") for k in K_SIZES_C}
        z_star_list = []

        base_seed = 5000 + CONFIGS_C.index(cfg) * 10000
        recs = Parallel(n_jobs=n_jobs)(
            delayed(_run_config_replicate)(cfg, base_seed + rep)
            for rep in range(N_REPS_C)
        )
        for rec in recs:
            z_star_list.append(rec["z_star"])
            for key, val in rec["coverage_sparse"].items():
                coverage_sparse[key].append(val)
            for key, val in rec["coverage_ridge"].items():
                coverage_ridge[key].append(val)
            for key, val in rec["regret"].items():
                regret[key].append(val)
            if rec["speed"] is not None:
                speed_records["mu"].append(rec["speed"]["mu"])
                speed_records["speed_z"].append(rec["speed"]["speed_z"])
                speed_records["speed_rho"].append(rec["speed"]["speed_rho"])

        cfg_summary = {"z_star_median": float(np.median(z_star_list))}
        for metric_name, metric in [
            ("coverage_sparse", coverage_sparse),
            ("coverage_ridge", coverage_ridge),
            ("regret", regret),
        ]:
            cfg_summary[metric_name] = {}
            for design in ("rho", "z", "u"):
                cfg_summary[metric_name][design] = {}
                for k in K_SIZES_C:
                    vals = np.array(metric[(design, k)])
                    cfg_summary[metric_name][design][k] = {
                        "mean": float(vals.mean()),
                        "se": float(vals.std(ddof=1) / np.sqrt(len(vals))),
                    }

        k_headline = 7
        cov_rho = np.array(coverage_sparse[("rho", k_headline)])
        cov_z = np.array(coverage_sparse[("z", k_headline)])
        paired_diff = cov_rho - cov_z
        t_stat, t_p = stats.ttest_rel(cov_rho, cov_z)
        cfg_summary["paired_coverage_sparse_k7_rho_minus_z"] = {
            "mean": float(paired_diff.mean()),
            "se": float(paired_diff.std(ddof=1) / np.sqrt(len(paired_diff))),
            "t_stat": float(t_stat),
            "p_value": float(t_p),
        }

        regret_rho = np.array(regret[("rho", k_headline)])
        regret_z = np.array(regret[("z", k_headline)])
        try:
            w_stat, w_p = stats.wilcoxon(regret_rho, regret_z)
        except ValueError:
            w_stat, w_p = np.nan, np.nan
        cfg_summary["wilcoxon_regret_k7_rho_vs_z"] = {
            "stat": float(w_stat),
            "p_value": float(w_p),
        }

        regret_u = np.array(regret[("u", k_headline)])
        try:
            wu_stat, wu_p = stats.wilcoxon(regret_u, regret_z)
        except ValueError:
            wu_stat, wu_p = np.nan, np.nan
        cfg_summary["wilcoxon_regret_k7_u_vs_z"] = {
            "stat": float(wu_stat),
            "p_value": float(wu_p),
        }

        RESULTS[f"studyC_{cfg['name']}"] = cfg_summary
        print(f"=== Study C: config {cfg['name']} done ===")
        print(json.dumps(cfg_summary, indent=2))

    RESULTS["studyC_design"] = dict(
        z_range=[-4, 4],
        k_sizes=K_SIZES_C,
        n_reps=N_REPS_C,
        T_grid=T_GRID_C.tolist(),
        configs=[{k: v for k, v in c.items()} for c in CONFIGS_C],
    )

    mu_arr = np.array(speed_records["mu"])
    sz_arr = np.array(speed_records["speed_z"])
    sr_arr = np.array(speed_records["speed_rho"])
    RESULTS["studyC_r098_median_mu"] = np.nanmedian(mu_arr, axis=0).tolist()
    RESULTS["studyC_r098_median_speed_z"] = np.nanmedian(sz_arr, axis=0).tolist()
    RESULTS["studyC_r098_median_speed_rho"] = np.nanmedian(sr_arr, axis=0).tolist()
    RESULTS["studyC_z_ref"] = Z_REF_C.tolist()

    # ---- Tighter-tolerance re-run of the r=0.98 headline coverage row ----
    cfg_r098 = next(c for c in CONFIGS_C if c["name"] == "r0.98")
    base_seed = 5000 + CONFIGS_C.index(cfg_r098) * 10000
    tight_recs = Parallel(n_jobs=n_jobs)(
        delayed(_run_config_replicate)(
            cfg_r098,
            base_seed + rep,
            tol=1e-7,
            max_iter=20000,
            designs=("rho", "z"),
            k_sizes=[7],
            need_regret=False,
        )
        for rep in range(N_REPS_C)
    )
    cov_rho_tight = np.array([rec["coverage_sparse"][("rho", 7)] for rec in tight_recs])
    cov_z_tight = np.array([rec["coverage_sparse"][("z", 7)] for rec in tight_recs])
    diff_tight = cov_rho_tight - cov_z_tight
    RESULTS["studyC_r098_tol1e-7_paired_coverage_sparse_k7"] = {
        "mean": float(diff_tight.mean()),
        "se": float(diff_tight.std(ddof=1) / np.sqrt(len(diff_tight))),
    }
    print("=== Study C: r=0.98 tol=1e-7 re-run ===")
    print(
        json.dumps(RESULTS["studyC_r098_tol1e-7_paired_coverage_sparse_k7"], indent=2)
    )

    # ---------------------------------------------------------------
    # 6-panel figure.
    # ---------------------------------------------------------------
    Z_REF = Z_REF_C
    design_colors = {"rho": COLOR_STANDARD, "z": COLOR_PROPOSED, "u": COLOR_ARC}
    design_labels = {"rho": "uniform $\\rho$", "z": "uniform $z$", "u": "uniform $u$"}

    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.6))
    for ax in axes.flat:
        ax.grid(**GRID_KW)

    # (a) median path speed at r=0.98, normalized to [0,1] each.
    sz = np.array(RESULTS["studyC_r098_median_speed_z"])
    sr = np.array(RESULTS["studyC_r098_median_speed_rho"])
    axes[0, 0].plot(
        Z_REF,
        sz / sz.max(),
        color=COLOR_PROPOSED,
        lw=1.6,
        label="$\\|d\\hat\\beta/dz\\|$",
    )
    axes[0, 0].plot(
        Z_REF,
        sr / sr.max(),
        color=COLOR_STANDARD,
        lw=1.6,
        label="$\\|d\\hat\\beta/d\\rho\\|$",
    )
    axes[0, 0].set_title("(a) Path speed, $r=0.98$", fontsize=9.5)
    axes[0, 0].set_xlabel("$z$")
    axes[0, 0].set_ylabel("Normalized speed")
    axes[0, 0].legend(fontsize=7.5, handlelength=1.4)

    # (b) smallest active-Gram eigenvalue.
    mu = np.array(RESULTS["studyC_r098_median_mu"])
    axes[0, 1].plot(Z_REF, mu, color="#0b0b0b", lw=1.6)
    axes[0, 1].set_title("(b) Smallest active-Gram eig. $\\mu$, $r=0.98$", fontsize=9.5)
    axes[0, 1].set_xlabel("$z$")
    axes[0, 1].set_ylabel("$\\mu$")

    # (c,d) coverage vs grid size, r=0.98, sparse/ridge halves.
    s98 = RESULTS["studyC_r0.98"]
    for design in ("rho", "z", "u"):
        means = [s98["coverage_sparse"][design][k]["mean"] for k in K_SIZES_C]
        ses = [s98["coverage_sparse"][design][k]["se"] for k in K_SIZES_C]
        axes[0, 2].errorbar(
            K_SIZES_C,
            means,
            yerr=ses,
            color=design_colors[design],
            lw=1.4,
            marker="o",
            markersize=3.5,
            label=design_labels[design],
        )
    axes[0, 2].set_title("(c) Coverage, sparse half ($r=0.98$)", fontsize=9.5)
    axes[0, 2].set_xlabel("grid size $k$")
    axes[0, 2].set_ylabel("max uncovered arc length")
    axes[0, 2].legend(fontsize=7, handlelength=1.2)

    for design in ("rho", "z", "u"):
        means = [s98["coverage_ridge"][design][k]["mean"] for k in K_SIZES_C]
        ses = [s98["coverage_ridge"][design][k]["se"] for k in K_SIZES_C]
        axes[1, 0].errorbar(
            K_SIZES_C,
            means,
            yerr=ses,
            color=design_colors[design],
            lw=1.4,
            marker="o",
            markersize=3.5,
            label=design_labels[design],
        )
    axes[1, 0].set_title("(d) Coverage, ridge half ($r=0.98$)", fontsize=9.5)
    axes[1, 0].set_xlabel("grid size $k$")
    axes[1, 0].set_ylabel("max uncovered arc length")

    # (e) paired coverage advantage (rho - z) at k=7 vs config.
    r_labels = [c["name"] for c in CONFIGS_C]
    r_x = [c["r"] for c in CONFIGS_C]
    paired_means = [
        RESULTS[f"studyC_{name}"]["paired_coverage_sparse_k7_rho_minus_z"]["mean"]
        for name in r_labels
    ]
    paired_ses = [
        RESULTS[f"studyC_{name}"]["paired_coverage_sparse_k7_rho_minus_z"]["se"]
        for name in r_labels
    ]
    axes[1, 1].axhline(0, color="#52514e", lw=0.8, ls=(0, (4, 3)))
    axes[1, 1].errorbar(
        range(len(r_labels)),
        paired_means,
        yerr=paired_ses,
        color=COLOR_PROPOSED,
        lw=0,
        marker="o",
        markersize=6,
        elinewidth=1.4,
        capsize=3,
    )
    axes[1, 1].set_xticks(range(len(r_labels)))
    axes[1, 1].set_xticklabels(
        [
            f"$r={r}$" if name != "control" else "control"
            for name, r in zip(r_labels, r_x)
        ],
        fontsize=7.5,
        rotation=20,
    )
    axes[1, 1].set_title("(e) Paired coverage advantage, $k=7$", fontsize=9.5)
    axes[1, 1].set_ylabel("(uniform $\\rho$) $-$ (uniform $z$)")

    # (f) relative CV regret vs grid size, r=0.98.
    for design in ("rho", "z", "u"):
        means = [s98["regret"][design][k]["mean"] * 100 for k in K_SIZES_C]
        ses = [s98["regret"][design][k]["se"] * 100 for k in K_SIZES_C]
        axes[1, 2].errorbar(
            K_SIZES_C,
            means,
            yerr=ses,
            color=design_colors[design],
            lw=1.4,
            marker="o",
            markersize=3.5,
            label=design_labels[design],
        )
    axes[1, 2].set_title("(f) Relative CV regret ($r=0.98$)", fontsize=9.5)
    axes[1, 2].set_xlabel("grid size $k$")
    axes[1, 2].set_ylabel("regret (\\%)")
    axes[1, 2].legend(fontsize=7, handlelength=1.2)

    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/velocity_grid_experiment.png")
    plt.close(fig)

    print("=== Study C complete ===")


# ----------------------------------------------------------------------
# Study D: broadening the real-data evidence (Section "Tuning Framework
# and Real-Data Evidence"). Three datasets spanning the conditioning
# range -- diabetes (p=10, low collinearity), Communities & Crime
# (p=100, moderate real collinearity), riboflavin (p=4088, n=71, the
# standard high-dimensional collinear benchmark) -- with repeated CV,
# paired tests, and the active-set conditioning diagnostic mu.
# ----------------------------------------------------------------------


def _load_diabetes_for_d():
    data = load_diabetes()
    X, y = data.data, data.target
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


def _load_communities():
    import pandas as pd

    df = pd.read_csv("data_cache/communities_crime.csv")
    y = df["y"].values.astype(float)
    Xdf = df.drop(columns=["y"])
    Xdf = Xdf.fillna(Xdf.mean())
    X = Xdf.values
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


def _load_riboflavin():
    import pandas as pd

    df = pd.read_csv("data_cache/riboflavin.csv")
    y = df["y"].values.astype(float)
    X = df.drop(columns=["y"]).values
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


DATASETS_D = [
    dict(
        name="diabetes",
        loader=_load_diabetes_for_d,
        n_grid=7,
        n_repeats=10,
        T_grid=np.logspace(-2, 1.5, 5),
    ),
    dict(
        name="communities",
        loader=_load_communities,
        n_grid=7,
        n_repeats=10,
        T_grid=np.logspace(-4, -1, 5),
    ),
    dict(
        name="riboflavin",
        loader=_load_riboflavin,
        n_grid=5,
        n_repeats=5,
        T_grid=np.logspace(-2, 0, 5),
    ),
]


def _active_mu(X, coef):
    active = np.abs(coef) > 1e-8
    if active.sum() == 0:
        return None
    XA = X[:, active]
    n = X.shape[0]
    G = XA.T @ XA / n
    return float(np.linalg.eigvalsh(G).min())


def _active_diag(X, coef, T, z):
    """Active-Gram conditioning diagnostics. A Gram matrix is PSD, so a tiny
    negative smallest eigenvalue is rounding error: mu is clipped at zero and
    flagged singular when |A| > n or mu <= 1e-10 * lambda_max. The ratios are
    dimensionless; mu/lambda2 is the quantity that enters Corollary 1 via
    (mu + lambda2)."""
    active = np.abs(coef) > 1e-8
    k = int(active.sum())
    if k == 0:
        return None
    n = X.shape[0]
    XA = X[:, active]
    ev = np.linalg.eigvalsh(XA.T @ XA / n)
    lmax, mu_raw = float(ev.max()), float(ev.min())
    singular = bool(k > n or mu_raw <= 1e-10 * lmax)
    mu = 0.0 if singular else mu_raw
    lam2 = T * float(sigmoid(-z))
    return dict(
        n_active=k,
        lambda_max=lmax,
        mu_raw=mu_raw,
        mu=mu,
        singular=singular,
        condition_number=None if singular else lmax / mu,
        mu_over_lambda_max=mu / lmax,
        mu_over_T=mu / T,
        mu_over_lambda2=mu / lam2,
    )


def _tost(d, n_train, n_test, mse_ref, alpha=0.05):
    """Equivalence test on paired per-fold differences d = standard - proposed.
    Reports the naive paired CI and the Nadeau-Bengio corrected CI (fold
    differences share training data, so the naive SE is anti-conservative).
    TOST at margin delta rejects iff the (1-2*alpha) CI lies inside
    (-delta, delta), so the smallest margin at which parity is declared is
    max(|lo|, |hi|). Margins are relative to the standard design's mean MSE."""
    J = len(d)
    mean, s2 = float(d.mean()), float(d.var(ddof=1))
    out = dict(mean_diff=mean, n_folds=J)
    for label, vf in (
        ("naive", 1.0 / J),
        ("nadeau_bengio", 1.0 / J + n_test / n_train),
    ):
        se = float(np.sqrt(s2 * vf))
        tcrit = float(stats.t.ppf(1 - alpha, J - 1))
        lo, hi = mean - tcrit * se, mean + tcrit * se
        margins = {}
        for rel in (0.01, 0.02, 0.05):
            delta = rel * mse_ref
            p_low = float(1 - stats.t.cdf((mean + delta) / se, J - 1))
            p_up = float(stats.t.cdf((mean - delta) / se, J - 1))
            margins[f"{rel:g}"] = dict(delta=delta, p_tost=max(p_low, p_up))
        out[label] = dict(
            se=se,
            ci90=[float(lo), float(hi)],
            smallest_equiv_margin_rel=float(max(abs(lo), abs(hi)) / mse_ref),
            tost=margins,
        )
    out["shapiro_p"] = float(stats.shapiro(d).pvalue)
    out["wilcoxon_p"] = float(stats.wilcoxon(d).pvalue)
    return out


def _coverage_at_T(X, y, T, z_standard, z_proposed, z_ref):
    """Reference path at fixed T over z_ref, then max uncovered arc length of
    the standard and proposed grids on each half, plus the path's total arc
    length per half and the z beyond which every coefficient is zero."""
    coefs = np.array(
        [
            ElasticNet(
                alpha=T,
                l1_ratio=float(np.clip(sigmoid(z), 1e-6, 1 - 1e-6)),
                max_iter=10000,
            )
            .fit(X, y)
            .coef_
            for z in z_ref
        ]
    )
    seg = np.linalg.norm(np.diff(coefs, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    mid = (z_ref[:-1] + z_ref[1:]) / 2
    nz = np.where((np.abs(coefs) > 1e-8).sum(axis=1) == 0)[0]

    def cov(zg):
        zs = np.sort(zg)
        pos = np.interp(zs, z_ref, cum)
        gaps = np.diff(pos)
        m = (zs[:-1] + zs[1:]) / 2
        return (
            float(gaps[m > 0].max()) if (m > 0).any() else 0.0,
            float(gaps[m <= 0].max()) if (m <= 0).any() else 0.0,
        )

    s_sp, s_ri = cov(z_standard)
    p_sp, p_ri = cov(z_proposed)
    return dict(
        T=float(T),
        arc_total_sparse=float(seg[mid > 0].sum()),
        arc_total_ridge=float(seg[mid <= 0].sum()),
        first_all_zero_z=float(z_ref[nz[0]]) if len(nz) else None,
        standard_sparse=s_sp,
        proposed_sparse=p_sp,
        standard_ridge=s_ri,
        proposed_ridge=p_ri,
    )


# Extra T rows used only for the real-data coverage-versus-T table (the
# cross-validated search grid above is deliberately left unchanged).
EXTRA_COVERAGE_T = {"riboflavin": [10**0.5, 10.0]}


def study_d():
    for spec in DATASETS_D:
        X, y = spec["loader"]()
        n, p = X.shape
        N = spec["n_grid"]
        T_grid = spec["T_grid"]
        rho_standard = np.linspace(0.02, 0.98, N)
        z_proposed = np.linspace(-4, 4, N)
        rho_proposed = sigmoid(z_proposed)

        folds = list(
            RepeatedKFold(
                n_splits=5, n_repeats=spec["n_repeats"], random_state=0
            ).split(np.arange(n))
        )
        n_folds = len(folds)

        def per_fold_mse(alpha, rho):
            rho = float(np.clip(rho, 1e-6, 1 - 1e-6))
            errs = np.zeros(n_folds)
            for i, (tr, te) in enumerate(folds):
                m = ElasticNet(alpha=alpha, l1_ratio=rho, max_iter=10000)
                m.fit(X[tr], y[tr])
                pred = m.predict(X[te])
                errs[i] = np.mean((y[te] - pred) ** 2)
            return errs

        def best_over_grid(rho_grid):
            best_mean, best = np.inf, None
            for T in T_grid:
                for rho in rho_grid:
                    errs = per_fold_mse(T, rho)
                    m = errs.mean()
                    if m < best_mean:
                        best_mean, best = m, (T, rho, errs)
            return best

        T_std, rho_std, errs_std = best_over_grid(rho_standard)
        T_prop, rho_prop, errs_prop = best_over_grid(rho_proposed)

        t_stat, t_p = stats.ttest_rel(errs_std, errs_prop)

        m_std = ElasticNet(alpha=T_std, l1_ratio=rho_std, max_iter=10000).fit(X, y)
        m_prop = ElasticNet(alpha=T_prop, l1_ratio=rho_prop, max_iter=10000).fit(X, y)

        # ---------------------------------------------------------------
        # Real-data coverage: same arc-length metric as Study C, using the
        # shared cross-validated T (T_std == T_prop for all three datasets
        # in this design) to build a fine reference path and measure the
        # max uncovered arc length for each grid, split at z=0.
        # ---------------------------------------------------------------
        Z_REF_D = np.linspace(-4, 4, 49)
        coefs_ref_d = np.array(
            [
                ElasticNet(
                    alpha=T_std,
                    l1_ratio=float(np.clip(sigmoid(z), 1e-6, 1 - 1e-6)),
                    max_iter=10000,
                )
                .fit(X, y)
                .coef_
                for z in Z_REF_D
            ]
        )
        seg_d = np.linalg.norm(np.diff(coefs_ref_d, axis=0), axis=1)
        cum_d = np.concatenate([[0.0], np.cumsum(seg_d)])

        def arc_pos_d(z):
            return float(np.interp(z, Z_REF_D, cum_d))

        def grid_coverage(z_grid_pts):
            order = np.argsort(z_grid_pts)
            z_sorted = z_grid_pts[order]
            pos_sorted = np.array([arc_pos_d(z) for z in z_sorted])
            gaps = np.diff(pos_sorted)
            mid_z = (z_sorted[:-1] + z_sorted[1:]) / 2
            sparse = gaps[mid_z > 0]
            ridge = gaps[mid_z <= 0]
            return (
                float(sparse.max()) if len(sparse) else 0.0,
                float(ridge.max()) if len(ridge) else 0.0,
            )

        z_standard = logit(np.clip(rho_standard, 1e-6, 1 - 1e-6))
        cov_std_sparse, cov_std_ridge = grid_coverage(z_standard)
        cov_prop_sparse, cov_prop_ridge = grid_coverage(z_proposed)

        RESULTS[f"studyD_{spec['name']}"] = dict(
            n=n,
            p=p,
            n_grid=N,
            n_repeats=spec["n_repeats"],
            n_folds=n_folds,
            best_standard=dict(
                T=float(T_std),
                rho=float(rho_std),
                mse_mean=float(errs_std.mean()),
                mse_se=float(errs_std.std(ddof=1) / np.sqrt(n_folds)),
                n_active=int(np.sum(np.abs(m_std.coef_) > 1e-8)),
                mu=_active_mu(X, m_std.coef_),
            ),
            best_proposed=dict(
                T=float(T_prop),
                rho=float(rho_prop),
                z=float(logit(rho_prop)),
                mse_mean=float(errs_prop.mean()),
                mse_se=float(errs_prop.std(ddof=1) / np.sqrt(n_folds)),
                n_active=int(np.sum(np.abs(m_prop.coef_) > 1e-8)),
                mu=_active_mu(X, m_prop.coef_),
            ),
            paired_ttest=dict(
                t_stat=float(t_stat),
                p_value=float(t_p),
                mean_diff=float((errs_std - errs_prop).mean()),
                se_diff=float((errs_std - errs_prop).std(ddof=1) / np.sqrt(n_folds)),
            ),
            coverage=dict(
                T_ref=float(T_std),
                standard_sparse=cov_std_sparse,
                standard_ridge=cov_std_ridge,
                proposed_sparse=cov_prop_sparse,
                proposed_ridge=cov_prop_ridge,
            ),
        )
        res_d = RESULTS[f"studyD_{spec['name']}"]

        # Equivalence (TOST) on the paired per-fold differences; primary
        # margin 2% of the standard design's mean MSE, fixed before running.
        tr0, te0 = folds[0]
        res_d["equivalence"] = _tost(
            errs_std - errs_prop, len(tr0), len(te0), float(errs_std.mean())
        )

        # Dimensionless conditioning diagnostics at each design's best point.
        res_d["diagnostics_standard"] = _active_diag(
            X, m_std.coef_, T_std, float(logit(np.clip(rho_std, 1e-6, 1 - 1e-6)))
        )
        res_d["diagnostics_proposed"] = _active_diag(
            X, m_prop.coef_, T_prop, float(logit(rho_prop))
        )

        # Coverage at every T row of the search grid (plus extra rows for
        # riboflavin), not only at the cross-validated T.
        cov_T_rows = list(T_grid) + EXTRA_COVERAGE_T.get(spec["name"], [])
        res_d["coverage_by_T"] = [
            _coverage_at_T(X, y, Tr, z_standard, z_proposed, Z_REF_D)
            for Tr in cov_T_rows
        ]

        # Is the cross-validated T interior to the T grid? Best CV MSE per T
        # row for each design (extra rows included for riboflavin).
        def best_at_T(Tr, rho_grid):
            return float(min(per_fold_mse(Tr, rho).mean() for rho in rho_grid))

        res_d["cv_mse_by_T"] = [
            dict(
                T=float(Tr),
                standard=best_at_T(Tr, rho_standard),
                proposed=best_at_T(Tr, rho_proposed),
            )
            for Tr in cov_T_rows
        ]
        print(f"=== Study D: {spec['name']} ===")
        print(json.dumps(res_d, indent=2))

    print("=== Study D complete ===")


# ----------------------------------------------------------------------
# Study E: z-indexed stability-selection profile (folded into the
# Ratio-Path and Grouping section as "a figure a practitioner would put
# in a report"). Per-variable subsample selection frequency as a
# function of z, on the same illustrative design (r=0.9, seed 42) used
# for Study A's Figure 1, with T fixed once via CV so the whole sweep
# isolates the effect of z.
# ----------------------------------------------------------------------

N_SUBSAMPLES_E = 100
SUBSAMPLE_FRAC_E = 0.5


def study_e():
    rng = np.random.RandomState(42)
    X, y, _ = make_block_design(
        rng,
        n=200,
        block_size=BLOCK,
        signal_betas=SIGNAL_BETAS_A,
        n_null_blocks=N_NULL_BLOCKS_A,
        n_noise=N_NOISE_A,
        r=0.9,
        noise_std=1.0,
    )
    n, p = X.shape
    n_sub = int(round(n * SUBSAMPLE_FRAC_E))

    enet_cv = ElasticNetCV(
        l1_ratio=0.5,
        alphas=np.logspace(-3, 1, 30),
        cv=5,
        random_state=0,
        max_iter=20000,
    )
    enet_cv.fit(X, y)
    T = float(enet_cv.alpha_)

    g1_slice = slice(0, BLOCK)
    g2_slice = slice(BLOCK, 2 * BLOCK)
    g3_slice = slice(2 * BLOCK, 3 * BLOCK)
    noise_slice = slice(3 * BLOCK, p)

    Z_GRID_E = np.linspace(-6, 6, 25)
    freq = np.zeros((len(Z_GRID_E), p))
    for zi, z in enumerate(Z_GRID_E):
        alpha, rho = Tz_to_alpha_rho(T, z)
        rho = float(np.clip(rho, 1e-6, 1 - 1e-6))
        selected_count = np.zeros(p, dtype=int)
        for b in range(N_SUBSAMPLES_E):
            rng_b = np.random.RandomState(2000 + zi * 1000 + b)
            idx = rng_b.choice(n, size=n_sub, replace=False)
            m = ElasticNet(alpha=alpha, l1_ratio=rho, max_iter=20000)
            m.fit(X[idx], y[idx])
            selected_count += (np.abs(m.coef_) > 1e-8).astype(int)
        freq[zi] = selected_count / N_SUBSAMPLES_E

    g1_mean = freq[:, g1_slice].mean(axis=1)
    g2_mean = freq[:, g2_slice].mean(axis=1)
    g3_mean = freq[:, g3_slice].mean(axis=1)
    noise_mean = freq[:, noise_slice].mean(axis=1)

    RESULTS["studyE_T_fixed"] = T
    RESULTS["studyE_n_subsamples"] = N_SUBSAMPLES_E
    RESULTS["studyE_subsample_size"] = n_sub
    RESULTS["studyE_z_grid"] = Z_GRID_E.tolist()
    RESULTS["studyE_group1_freq_mean"] = g1_mean.tolist()
    RESULTS["studyE_group2_freq_mean"] = g2_mean.tolist()
    RESULTS["studyE_group3_null_freq_mean"] = g3_mean.tolist()
    RESULTS["studyE_noise_freq_mean"] = noise_mean.tolist()

    checkpoint_idx = [0, len(Z_GRID_E) // 2, len(Z_GRID_E) - 1]
    RESULTS["studyE_checkpoint_table"] = {
        "z": [float(Z_GRID_E[i]) for i in checkpoint_idx],
        "group1_freq_mean": [float(g1_mean[i]) for i in checkpoint_idx],
        "group2_freq_mean": [float(g2_mean[i]) for i in checkpoint_idx],
        "group3_null_freq_mean": [float(g3_mean[i]) for i in checkpoint_idx],
        "noise_freq_mean": [float(noise_mean[i]) for i in checkpoint_idx],
    }

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.grid(**GRID_KW)
    ax.axvline(0, color="#52514e", lw=0.9, ls=(0, (4, 3)), zorder=1)
    for j in range(noise_slice.start, p):
        ax.plot(Z_GRID_E, freq[:, j], color=COLOR_NULL, lw=0.6, alpha=0.18, zorder=1.5)
    ax.plot(
        Z_GRID_E,
        g1_mean,
        color=COLOR_G1,
        lw=1.8,
        solid_capstyle="round",
        zorder=3,
        label="Group 1 ($\\beta=2$)",
    )
    ax.plot(
        Z_GRID_E,
        g2_mean,
        color=COLOR_G2,
        lw=1.8,
        solid_capstyle="round",
        zorder=3,
        label="Group 2 ($\\beta=-1$)",
    )
    ax.plot(
        Z_GRID_E,
        g3_mean,
        color=COLOR_NULL,
        lw=1.6,
        ls=(0, (5, 2)),
        zorder=3,
        label="Group 3, null ($\\beta=0$)",
    )
    ax.plot(
        Z_GRID_E,
        noise_mean,
        color=COLOR_NULL,
        lw=1.6,
        zorder=3,
        label="Noise features, mean ($\\beta=0$)",
    )
    ax.set_xlim(Z_GRID_E.min(), Z_GRID_E.max())
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("$z=\\log(\\lambda_1/\\lambda_2)$")
    ax.set_ylabel(f"Selection frequency ({N_SUBSAMPLES_E} subsamples)")
    add_rho_axis(ax)
    ax.legend(loc="center left", handlelength=1.8, labelspacing=0.4)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/stability_selection_profile.png")
    plt.close(fig)

    print("=== Study E ===")
    print(
        json.dumps(
            {k: v for k, v in RESULTS.items() if k.startswith("studyE")}, indent=2
        )
    )


# ----------------------------------------------------------------------
# Study F: verified grouping bound (replaces the least-squares-scaled
# envelope) and a synthetic calibration of the dimensionless conditioning
# diagnostics. Uses exactly Study A's replicates (same seeds, same T).
#
# Bound, in this paper's objective (1/2n)||y-Xb||^2 + l1||b||_1 + (l2/2)||b||^2
# with unit-variance columns: if b_i, b_j are nonzero with the same sign, the
# difference of their stationarity conditions gives
#   l2 (b_i - b_j) = (1/n)(x_i - x_j)^T r,   r = y - Xb - intercept,
# so |b_i - b_j| <= sqrt(2(1 - corr_ij)) * rms(r) / l2 <= sqrt(2(1 - corr_ij))
# * sd(y) / l2, the last step because b=0 is feasible. This is Zou & Hastie's
# Theorem 1 restated for this normalization (their constant is ||y||_1).
# ----------------------------------------------------------------------


def study_f():
    Z_GRID = np.linspace(-6, 6, 25)
    R_VALUES = [0.5, 0.7, 0.9, 0.99]
    N_REPS = 200
    DIAG_Z = [0.0, 3.0]
    groups = [range(0, BLOCK), range(BLOCK, 2 * BLOCK)]
    nz = len(Z_GRID)

    out = {}
    seed_counter = 1000
    for r in R_VALUES:
        ratio_prior = np.full((N_REPS, nz), np.nan)
        ratio_resid = np.full((N_REPS, nz), np.nan)
        d_max = np.full((N_REPS, nz), np.nan)
        b_at = np.full((N_REPS, nz), np.nan)
        diag = {zz: [] for zz in DIAG_Z}
        for rep in range(N_REPS):
            rng_rep = np.random.RandomState(seed_counter)
            seed_counter += 1
            X, y, _ = make_block_design(
                rng_rep,
                n=200,
                block_size=BLOCK,
                signal_betas=SIGNAL_BETAS_A,
                n_null_blocks=N_NULL_BLOCKS_A,
                n_noise=N_NOISE_A,
                r=r,
                noise_std=1.0,
            )
            cv = ElasticNetCV(
                l1_ratio=0.5,
                alphas=np.logspace(-3, 1, 30),
                cv=5,
                random_state=0,
                max_iter=20000,
            )
            cv.fit(X, y)
            T = float(cv.alpha_)
            n = len(y)
            sd_y = float(y.std())
            Cx = X.T @ X / n
            for i, z in enumerate(Z_GRID):
                rho = float(np.clip(sigmoid(z), 1e-6, 1 - 1e-6))
                m = ElasticNet(alpha=T, l1_ratio=rho, max_iter=200000, tol=1e-12)
                m.fit(X, y)
                b = m.coef_
                lam2 = T * (1 - rho)
                rms = float(np.sqrt(np.mean((y - m.predict(X)) ** 2)))
                best_ratio_p = best_ratio_r = -1.0
                best_d = best_b = np.nan
                for grp in groups:
                    idx = [j for j in grp if b[j] != 0.0]
                    for a in range(len(idx)):
                        for c in range(a + 1, len(idx)):
                            ja, jc = idx[a], idx[c]
                            if b[ja] * b[jc] <= 0:
                                continue
                            d = abs(b[ja] - b[jc])
                            fac = np.sqrt(max(2.0 * (1.0 - Cx[ja, jc]), 0.0))
                            bp, br = fac * sd_y / lam2, fac * rms / lam2
                            if d / bp > best_ratio_p:
                                best_ratio_p, best_d, best_b = d / bp, d, bp
                            best_ratio_r = max(best_ratio_r, d / br)
                if best_ratio_p >= 0:
                    ratio_prior[rep, i] = best_ratio_p
                    ratio_resid[rep, i] = best_ratio_r
                    d_max[rep, i] = best_d
                    b_at[rep, i] = best_b
                if float(z) in DIAG_Z:
                    diag[float(z)].append(_active_diag(X, b, T, float(z)))
        out[r] = dict(
            n_pairs_valid_frac=np.mean(~np.isnan(ratio_prior), axis=0).tolist(),
            ratio_prior_max=np.nanmax(ratio_prior, axis=0).tolist(),
            ratio_prior_mean=np.nanmean(ratio_prior, axis=0).tolist(),
            ratio_resid_max=np.nanmax(ratio_resid, axis=0).tolist(),
            d_max_mean=np.nanmean(d_max, axis=0).tolist(),
            bound_at_max_mean=np.nanmean(b_at, axis=0).tolist(),
            violations_prior=int(np.sum(ratio_prior > 1 + 1e-6)),
            violations_resid=int(np.sum(ratio_resid > 1 + 1e-6)),
            diagnostics={
                f"z={zz:g}": dict(
                    n_active_median=float(np.median([d["n_active"] for d in dl])),
                    mu_over_lambda_max_median=float(
                        np.median([d["mu_over_lambda_max"] for d in dl])
                    ),
                    mu_over_T_median=float(np.median([d["mu_over_T"] for d in dl])),
                    condition_number_median=float(
                        np.median(
                            [
                                d["condition_number"]
                                for d in dl
                                if d["condition_number"] is not None
                            ]
                        )
                    ),
                    frac_singular=float(np.mean([d["singular"] for d in dl])),
                )
                for zz, dl in diag.items()
            },
        )
        print(
            f"=== Study F r={r}: violations prior={out[r]['violations_prior']} "
            f"resid={out[r]['violations_resid']}; worst ratio "
            f"{np.nanmax(ratio_prior):.4f} ==="
        )
    RESULTS["studyF_bound_check"] = {str(r): v for r, v in out.items()}
    RESULTS["studyF_z_grid"] = Z_GRID.tolist()

    r_colors = {0.5: "#c9c6b8", 0.7: "#a6a394", 0.9: "#eb6834", 0.99: "#c0392b"}
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 5.6), sharex=True)
    for ax_i in axes:
        ax_i.grid(**GRID_KW)
        ax_i.axvline(0, color="#52514e", lw=0.9, ls=(0, (4, 3)), zorder=1)
    for r in R_VALUES:
        axes[0].plot(
            Z_GRID, out[r]["d_max_mean"], color=r_colors[r], lw=1.6, label=f"$r={r}$"
        )
        axes[0].plot(
            Z_GRID,
            out[r]["bound_at_max_mean"],
            color=r_colors[r],
            lw=1.2,
            ls=(0, (5, 3)),
        )
        axes[1].plot(Z_GRID, out[r]["ratio_prior_max"], color=r_colors[r], lw=1.6)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Largest within-group gap\n(solid) vs bound (dashed)")
    axes[0].legend(loc="upper left", handlelength=1.6, labelspacing=0.3, ncol=2)
    add_rho_axis(axes[0])
    axes[1].axhline(1.0, color="#52514e", lw=1.0)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Worst-case gap/bound ratio\n(max over 200 reps)")
    axes[1].set_xlabel("$z=\\log(\\lambda_1/\\lambda_2)$")
    axes[1].set_xlim(Z_GRID.min(), Z_GRID.max())
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/grouping_bound_check.png")
    plt.close(fig)
    print("=== Study F complete ===")


if __name__ == "__main__":
    import os
    import sys

    ALL = dict(a=study_a, b=study_b, c=study_c, d=study_d, e=study_e, f=study_f)
    chosen = sys.argv[1:] or list(ALL)
    if sys.argv[1:] and os.path.exists("elasticnet_results.json"):
        with open("elasticnet_results.json") as f:
            RESULTS.update(json.load(f))
    for k in chosen:
        ALL[k]()
    RESULTS.pop("studyA_envelope_scale_c", None)
    with open("elasticnet_results.json", "w") as f:
        json.dump(RESULTS, f, indent=2)
    print("\nSaved elasticnet_results.json and figures in", FIGDIR)
