#!/usr/bin/env python3
"""
Self-contained numerical, theoretical, and interval-certification companion script for:
  Higher-order L^p Bernstein inequalities for the Fourier--Bessel operator B_alpha^k.

Reproduces and independently verifies from first principles:
- Theoretical identity checks:
    * Lemma 3.1: closed-form w_{k,j} vs direct Fourier integral, positivity,
      unit mass sum_{j} w_{k,j} = 1, and alternating cancellation sum (-1)^j w_{k,j} = 0.
    * Theorems 3.2 & 3.3: spectral identity M_{alpha,k}(lambda) = (-lambda^2)^k on [0,1].
    * Proposition 6.5: exact closed formula for M_{1/2,1}(2m+1+d), cubic root d_*,
      and exact norm S_{1/2,1} = 3 d_* (2 - d_*) / (1 + d_*).
    * Proposition A.1 & Corollary A.4: F'(1) = 2 - gamma - log(pi) > 0,
      R_*(alpha) > pi/2 for all alpha > -1/2, and the algebraic identity
      ||v(t)||^2 - (31/4) t^4 = (1/4)(t^2 - 6)^2 (4 t^2 + 9).
- Table 1 (tab:RT-all-k), Proposition 6.5, and Figure 1 (single-panel, alpha = 1/2).
- Table 2 (tab:eta-numerics) and Figure 2 (exact two-shift overlap eta_{alpha,1,1}^*(R)).
- Figure 3 (extended delta grid down to 3e-5, O(p^{-1} log p) heuristic reference curve).
- Appendix A 40-digit outward-rounded interval certifications (mpmath.iv):
    * Proposition A.1 threshold alpha_* (where R_*(alpha_*) = pi).
    * Remark A.2 elementary witness (alpha = 1/2, k = 1, R = 2).
    * Table 3 (tab:appendix-gaps) for alpha in {2, 3, 5}, k in {1, 2, 3}.
    * Corollary A.4 (cor:certified-3d): exact Theta_{1/2,1,1} <= 2/sqrt(31), R = 2.4.
    * Remark A.5 (rem:3d-iv-sharpening): dyadic branch-and-bound on [1, 10], R = 2.5.
- Auxiliary checks:
    * Remark 4.4 (rem:choice-m): m = 1 vs m = 2 crossover at k = 5.
    * Proposition 4.6 (prop:far-ceiling): beta_far = 2/3 - 7*zeta(3)/(2*pi^2).
    * Remark 8.4 (rem:positive-gorbachev): L^1_alpha ratio on Gorbachev's extremal.

Exports all three figures in PDF, PNG (300 dpi), and EPS formats to numerics_output/.
"""

import argparse
from decimal import Decimal, ROUND_FLOOR, localcontext
import math
import os
import platform
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import gamma, jv, zeta

try:
    import mpmath as mp
    HAS_MPMATH = True
except ImportError:
    HAS_MPMATH = False

OUTPUT_DIR = "numerics_output"
ZIP_PATH = "numerics_output.zip"
EXPORT_FORMATS = ("pdf", "png", "eps")


# ============================================================================
# 0. Compatibility, export, and outward-rounded formatting helpers
# ============================================================================
def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def _save_fig(fig, stem: str, formats=EXPORT_FORMATS) -> None:
    """Save a Matplotlib figure in all requested formats inside OUTPUT_DIR."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for ext in formats:
        ext = ext.lower().lstrip(".")
        path = os.path.join(OUTPUT_DIR, f"{stem}.{ext}")
        kwargs = {"bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(path, **kwargs)


def _iv_lo(x):
    return mp.mpf(x.a)


def _iv_hi(x):
    return mp.mpf(x.b)


def _mpf_to_decimal_exact(iv_val) -> Decimal:
    """Conservative decimal representation of the lower endpoint of an mp.iv interval."""
    s = mp.nstr(_iv_lo(iv_val), 45)
    return Decimal(s)


def _floor_fixed(iv_val, digits: int) -> str:
    d = _mpf_to_decimal_exact(iv_val)
    q = Decimal(10) ** (-digits)
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_FLOOR
        return f"{d.quantize(q):.{digits}f}"


def _floor_sci_from_decimal(d: Decimal, sig: int) -> str:
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_FLOOR
        exp = d.adjusted()
        mant = d.scaleb(-exp)
        q = Decimal(10) ** (-(sig - 1))
        mant_q = mant.quantize(q)
        return f"{mant_q:.{sig - 1}f}e{exp:+03d}"


def _floor_sci(iv_val, sig: int) -> str:
    return _floor_sci_from_decimal(_mpf_to_decimal_exact(iv_val), sig)


# ============================================================================
# 1. Core special functions and Riesz--Boas weights
# ============================================================================
def Q_alpha_k(alpha: float, k: int) -> float:
    """Universal order-k Bernstein constant Q_{alpha,k} = 4^k k! (alpha+1)_k / (2k)!."""
    poch = 1.0
    for r in range(k):
        poch *= alpha + 1.0 + r
    return (4.0**k) * math.factorial(k) * poch / math.factorial(2 * k)


def w_kj(k: int, j: int) -> float:
    """Closed-form positive Riesz--Boas weight w_{k,j} (Lemma 3.1)."""
    j = abs(j)
    if j == 0:
        return 1.0 / (2 * k + 1)
    total = 0.0
    for r in range(1, k + 1):
        coeff = math.factorial(2 * k) / math.factorial(2 * k - 2 * r + 1)
        total += ((-1) ** (r - 1)) * coeff / ((math.pi * j) ** (2 * r))
    return total


def w_kj_vec(k: int, j_arr: np.ndarray) -> np.ndarray:
    """Vectorized closed-form weight w_{k,j} for integer array j_arr >= 1."""
    j_arr = np.asarray(j_arr, dtype=np.float64)
    total = np.zeros_like(j_arr)
    for r in range(1, k + 1):
        coeff = math.factorial(2 * k) / math.factorial(2 * k - 2 * r + 1)
        total += ((-1.0) ** (r - 1)) * coeff / ((math.pi * j_arr) ** (2 * r))
    return total


def j_alpha(alpha: float, u: np.ndarray) -> np.ndarray:
    """Normalized Bessel function j_alpha(u) = 2^alpha Gamma(alpha+1) u^{-alpha} J_alpha(u)."""
    u = np.asarray(u, dtype=np.float64)
    out = np.ones_like(u)
    nz = u != 0.0
    un = u[nz]
    out[nz] = (2.0**alpha) * gamma(alpha + 1.0) * (un ** (-alpha)) * jv(alpha, un)
    return out


# ============================================================================
# 1b. Independent theoretical identity checks (non-artificial verification)
# ============================================================================
def verify_theoretical_identities():
    """Verify core analytic identities of the paper directly from first principles."""
    print("=== THEORETICAL IDENTITY CHECKS ===")

    # 1. Lemma 3.1: closed-form w_{k,j} vs direct Fourier integral, positivity,
    #    total mass = 1, and alternating cancellation = 0
    max_w_err = 0.0
    js_mass = np.arange(1, 200001)
    for k in [1, 2, 3]:
        for j in range(0, 8):
            integral_val, _ = quad(
                lambda u: ((u / math.pi) ** (2 * k)) * math.cos(j * u) / math.pi,
                0.0,
                math.pi,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            w_num = ((-1) ** j) * integral_val
            w_ana = w_kj(k, j)
            assert w_ana > 0.0, f"Positivity failed for w_{{{k},{j}}}"
            max_w_err = max(max_w_err, abs(w_num - w_ana))

        ws_pos = w_kj_vec(k, js_mass)
        assert np.all(ws_pos > 0.0), f"Positivity failed at large j for k={k}"
        mass_sum = w_kj(k, 0) + 2.0 * float(np.sum(ws_pos))
        alt_sum = w_kj(k, 0) + 2.0 * float(np.sum(((-1.0) ** js_mass) * ws_pos))
        tail_bound = 4.0 * k / (math.pi**2 * len(js_mass))
        assert abs(mass_sum - 1.0) <= tail_bound + 1e-12
        assert abs(alt_sum) <= tail_bound + 1e-12
    print(f"[Lemma 3.1] max |w_{{k,j}}(closed) - w_{{k,j}}(Fourier integral)| = {max_w_err:.2e}")
    assert max_w_err < 1e-12

    # 2. Theorems 3.2 & 3.3: spectral identity M_{alpha,k}(lambda) = (-lambda^2)^k on [0, 1]
    N_check = 50000
    js = np.arange(1, N_check + 1)
    test_lams = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    max_spec_err = 0.0
    for alpha in [0.0, 0.5, 1.5]:
        for k in [1, 2, 3]:
            Q = Q_alpha_k(alpha, k)
            ws = 2.0 * ((-1.0) ** (js - k)) * w_kj_vec(k, js)
            vals = np.full_like(test_lams, ((-1.0) ** k) / (2 * k + 1))
            for start in range(0, N_check, 5000):
                j_sub = js[start : start + 5000][:, None]
                w_sub = ws[start : start + 5000][:, None]
                vals += np.sum(w_sub * j_alpha(alpha, j_sub * math.pi * test_lams[None, :]), axis=0)
            M_vals = Q * vals
            exact_vals = (-(test_lams**2)) ** k
            err = float(np.max(np.abs(M_vals - exact_vals)))
            max_spec_err = max(max_spec_err, err)
            tail_bound = 4.0 * k * Q / (math.pi**2 * N_check)
            assert err <= tail_bound + 1e-12, f"Spectral identity failed at alpha={alpha}, k={k}"
    print(f"[Theorems 3.2-3.3] max |M_{{a,k}}^{{(50000)}}(lam) - (-lam^2)^k| on [0,1] = {max_spec_err:.2e}")

    # 3. Proposition 6.5: closed formula M_{1/2,1}(2m+1+d) vs series and exact norm S_{1/2,1}
    d_star = 2.0 * math.cos(4.0 * math.pi / 9.0)
    poly_res = abs(d_star**3 - 3.0 * d_star + 1.0)
    assert poly_res < 1e-14
    lam_star = 1.0 + d_star
    M_closed_star = -1.0 - d_star * (d_star - 1.0) * (d_star - 2.0) / lam_star
    S_formula = 3.0 * d_star * (2.0 - d_star) / (1.0 + d_star)
    assert abs(abs(M_closed_star) - S_formula) < 1e-14
    ws1 = 2.0 * ((-1.0) ** (js - 1)) * w_kj_vec(1, js)
    M_series_star = 3.0 * (-1.0 / 3.0 + float(np.sum(ws1 * j_alpha(0.5, js * math.pi * lam_star))))
    print(
        f"[Proposition 6.5] |d_*^3 - 3d_* + 1| = {poly_res:.2e}, "
        f"|M_series(lam_*) - M_closed(lam_*)| = {abs(M_series_star - M_closed_star):.2e}"
    )
    assert abs(M_series_star - M_closed_star) < 1e-5

    # 4. Proposition A.1: R_*(alpha) > pi/2 across alpha > -1/2
    for alpha in [-0.499, -0.45, -0.25, 0.0, 0.5, 1.0, 1.386, 2.0, 5.0]:
        Q_a = 2.0 * alpha + 2.0
        A_a = (2.0**alpha * gamma(alpha + 1.0)) ** 2
        R_star = (A_a * Q_a**2) ** (1.0 / Q_a)
        assert R_star > math.pi / 2.0, f"R_*(alpha) <= pi/2 at alpha={alpha}"

    # 5. Corollary A.4 algebraic identity: ||v(t)||^2 - (31/4)u^2 = (1/4)(u-6)^2(4u+9)
    for u in [0.5, 2.0, 6.0, 11.17, 25.0]:
        lhs = (4.0 * u - 9.0) ** 2 + u * (u - 9.0) ** 2 - 7.75 * (u**2)
        rhs = 0.25 * ((u - 6.0) ** 2) * (4.0 * u + 9.0)
        assert abs(lhs - rhs) < 1e-12
    print("[Proposition A.1 & Corollary A.4] R_*(alpha) > pi/2 and 2/sqrt(31) algebraic identity verified.")


# ============================================================================
# 2. Table 1 and Figure 1: Global L^2_alpha multiplier & Riesz--Thorin curves
# ============================================================================
def sample_S_alpha_k(
    alpha: float,
    k: int,
    N: int = 400000,
    N_coarse: int = 1000,
    lam_max: float = 8.0,
    n_lam: int = 4001,
):
    """
    Sample S_{alpha,k} = sup_{lambda >= 0} |M_{alpha,k}(lambda)| using an
    exact-equivalent two-stage candidate filter:
      1. Evaluate N_coarse terms on all n_lam nodes in [0, lam_max].
      2. Retain every node within 2 * err_coarse of the coarse maximum
         (guaranteed to contain the global grid maximizer of the N-term sum).
      3. Accumulate terms N_coarse + 1 .. N only on candidate nodes.
    Matches Section 9 verbatim (N = 400000, coarse pass at N_0 = 1000).
    """
    Q = Q_alpha_k(alpha, k)
    lams = np.linspace(0.0, lam_max, n_lam)
    err_coarse = 4.0 * k * Q / (math.pi**2 * N_coarse)

    val_c = np.full_like(lams, ((-1.0) ** k) / (2 * k + 1))
    js_c = np.arange(1, N_coarse + 1)
    ws_c = 2.0 * ((-1.0) ** (js_c - k)) * w_kj_vec(k, js_c)

    chunk_c = 500
    for start in range(0, N_coarse, chunk_c):
        j_sub = js_c[start : start + chunk_c][:, None]
        w_sub = ws_c[start : start + chunk_c][:, None]
        val_c += np.sum(w_sub * j_alpha(alpha, j_sub * math.pi * lams[None, :]), axis=0)

    abs_c = np.abs(Q * val_c)
    max_c = float(np.max(abs_c))
    cand_idx = np.where(abs_c >= max_c - 2.0 * err_coarse)[0]
    cand_lams = lams[cand_idx]

    val_fine = val_c[cand_idx].copy()
    js_f = np.arange(N_coarse + 1, N + 1)
    ws_f = 2.0 * ((-1.0) ** (js_f - k)) * w_kj_vec(k, js_f)

    chunk_f = 5000
    for start in range(0, len(js_f), chunk_f):
        j_sub = js_f[start : start + chunk_f][:, None]
        w_sub = ws_f[start : start + chunk_f][:, None]
        val_fine += np.sum(w_sub * j_alpha(alpha, j_sub * math.pi * cand_lams[None, :]), axis=0)

    abs_f = np.abs(Q * val_fine)
    best_i = int(np.argmax(abs_f))
    err_fine = 4.0 * k * Q / (math.pi**2 * N)
    return float(abs_f[best_i]), float(cand_lams[best_i]), float(err_fine)


def generate_table1_and_fig1(formats=EXPORT_FORMATS):
    """Reproduce Table 1 (tab:RT-all-k), Proposition 6.5, and single-panel Figure 1."""
    print("\n=== TABLE 1 (tab:RT-all-k): Sampled S_{alpha,k} and Riesz--Thorin estimates ===")
    header = (
        f"{'alpha':>6s} {'k':>3s} {'Q_{a,k}':>9s} {'S_{a,k}':>9s} "
        f"{'RT(4,4/3)':>10s} {'RT(8,8/7)':>10s} {'1-1/Q':>8s} {'tail_err':>10s}"
    )
    print(header)
    print("-" * len(header))

    S_half = {}
    for alpha in [0.0, 0.5, 1.0, 1.5, 2.0]:
        for k in [1, 2, 3]:
            Q = Q_alpha_k(alpha, k)
            S, _, err_N = sample_S_alpha_k(alpha, k, N=400000)
            if alpha == 0.5:
                S_half[k] = S
            rt4 = (S**0.5) * (Q**0.5)
            rt8 = (S**0.25) * (Q**0.75)
            print(
                f"{alpha:6.1f} {k:3d} {Q:9.4f} {S:9.4f} "
                f"{rt4:10.4f} {rt8:10.4f} {1.0 - 1.0 / Q:8.4f} {err_N:10.2e}"
            )

    # Exact analytic formula for (alpha = 1/2, k = 1) (Proposition 6.5)
    d_star = 2.0 * math.cos(4.0 * math.pi / 9.0)
    S_exact_half_1 = 3.0 * d_star * (2.0 - d_star) / (1.0 + d_star)
    print(
        f"\n[Proposition 6.5] Exact d_* = 2 cos(4*pi/9) = {d_star:.9f}, "
        f"S_{{1/2,1}} = {S_exact_half_1:.9f} (sampled: {S_half[1]:.6f})"
    )
    S_half[1] = S_exact_half_1

    # Figure 1 (single panel, alpha = 1/2, k in {1, 2, 3})
    inv_p_right = np.linspace(0.0, 0.5, 200)  # p in [2, infinity]
    inv_p_left = np.linspace(0.5, 1.0, 200)   # p in [1, 2]
    colors = {1: "#1f77b4", 2: "#d95f02", 3: "#1b9e77"}

    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    for k in [1, 2, 3]:
        Q = Q_alpha_k(0.5, k)
        S = S_half[k]
        c = colors[k]

        rt_right = (S ** (2.0 * inv_p_right)) * (Q ** (1.0 - 2.0 * inv_p_right))
        rt_left = (Q ** (2.0 * inv_p_left - 1.0)) * (S ** (2.0 - 2.0 * inv_p_left))

        ax.plot(
            inv_p_left,
            rt_left,
            color=c,
            lw=2.2,
            label=rf"$k={k}$ ($Q_{{1/2,{k}}}={int(Q)}$, $S_{{1/2,{k}}}\approx{S:.3f}$)",
        )
        ax.plot(inv_p_right, rt_right, color=c, lw=2.2)
        ax.axhline(Q, color=c, ls="--", lw=1.0, alpha=0.55)
        ax.plot(0.5, S, marker="s", ms=6.5, color=c, zorder=5)
        ax.plot(0.0, Q, marker="o", ms=6.0, color=c, zorder=5)

    ax.plot(
        0.5,
        1.0,
        marker="*",
        ms=12,
        color="black",
        zorder=6,
        label=r"Exact $c_2^*(1/2,k) = 1$",
    )

    ax.set_xlabel(r"Inverse exponent $1/p$", fontsize=11)
    ax.set_ylabel(r"Sampled Riesz--Thorin estimate for $c_p^*(1/2,k)$", fontsize=11)
    ax.set_title(
        r"Sampled Riesz--Thorin Estimates for $\mathcal{B}_{1/2}^k$ ($d=3$, $k \in \{1,2,3\}$)",
        fontsize=12,
        pad=10,
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.6, 7.6)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(
        [r"$0\ (p=\infty)$", r"$1/4$", r"$1/2\ (p=2)$", r"$3/4$", r"$1\ (p=1)$"]
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=9.2, framealpha=0.95)
    fig.tight_layout()
    _save_fig(fig, "fig1_riesz_thorin_all_k", formats=formats)
    plt.close(fig)


# ============================================================================
# 3. Table 2 and Figure 2: First-order kernel-overlap factor eta_{alpha,1,1}^*(R)
# ============================================================================
def eta_alpha_k1(alpha: float, k: int, R: float, a: float) -> float:
    """
    Two-shift kernel-overlap constant eta_{alpha,k,1}(R,a) from Lemma 4.3
    (exact integration of x/y over [y-a, y+a] = 2a).
    """
    rho = max(a / math.pi + math.pi / (2.0 * R), a / (2.0 * math.pi) + math.pi / R)
    if rho >= 1.0 or a <= 0.0 or a >= R:
        return 0.0
    kappa = gamma(alpha + 1.0) / (math.sqrt(math.pi) * gamma(alpha + 0.5))
    d_val = 1.0 if alpha <= 0.5 else (1.0 - rho**2) ** (alpha - 0.5)
    w_min = min(w_kj(k, 1) / math.pi, w_kj(k, 2) / (2.0 * math.pi))
    return 8.0 * a * kappa * d_val * w_min


def eta_alpha_11_opt(alpha: float, R: float) -> float:
    """Supremum over admissible a > 0 (rho_1(R,a) < 1) of eta_{alpha,1,1}(R,a)."""
    a_max = min(math.pi * (1.0 - math.pi / (2.0 * R)), 2.0 * math.pi * (1.0 - math.pi / R), R)
    if a_max <= 0.0:
        return 0.0
    if alpha <= 0.5:
        return eta_alpha_k1(alpha, 1, R, a_max - 1e-12)
    res = minimize_scalar(
        lambda a: -eta_alpha_k1(alpha, 1, R, a),
        bounds=(1e-10, a_max - 1e-10),
        method="bounded",
    )
    return float(-res.fun)


def generate_table2_and_fig2(formats=EXPORT_FORMATS):
    """Reproduce Table 2 (tab:eta-numerics) and Figure 2."""
    print("\n=== TABLE 2 (tab:eta-numerics): Optimized eta_{alpha,1,1}^*(R) ===")
    print(f"{'alpha':>7s} {'R=2pi':>10s} {'R=4pi':>10s} {'R=8pi':>10s}")
    print("-" * 41)
    for alpha in [-0.25, 0.0, 0.5, 1.0, 1.5, 2.0]:
        vals = [eta_alpha_11_opt(alpha, m * math.pi) for m in (2, 4, 8)]
        print(f"{alpha:7.2f} {vals[0]:10.5f} {vals[1]:10.5f} {vals[2]:10.5f}")

    alphas = np.linspace(-0.49, 2.5, 300)
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    styles = [
        (2, "-", "#1f77b4", r"$R = 2\pi$"),
        (4, "--", "#d95f02", r"$R = 4\pi$"),
        (8, "-.", "#1b9e77", r"$R = 8\pi$"),
    ]
    for mult, ls, col, lbl in styles:
        ys = [eta_alpha_11_opt(float(a), mult * math.pi) for a in alphas]
        ax.plot(alphas, ys, ls=ls, lw=2.2, color=col, label=lbl)

    ax.axvline(0.5, color="gray", ls=":", lw=1.2, label=r"Peak at $\alpha = 1/2$ ($d=3$)")
    ax.set_xlabel(r"Bessel order $\alpha > -1/2$", fontsize=11)
    ax.set_ylabel(r"Optimized overlap constant $\eta_{\alpha,1,1}^*(R)$", fontsize=11)
    ax.set_title(
        r"Two-Shift Geometric Overlap Factor $\eta_{\alpha,1,1}^*(R) = \sup_{a}\,\eta_{\alpha,1,1}(R,a)$",
        fontsize=11.5,
        pad=10,
    )
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.0, 0.105)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)
    fig.tight_layout()
    _save_fig(fig, "fig2_quantitative_eta_alpha", formats=formats)
    plt.close(fig)


# ============================================================================
# 4. Figure 3: Convergence lim_{p -> infinity} c_p^*(1/2, k) = Q_{1/2, k}
# ============================================================================
def sinc_derivs(x: np.ndarray):
    """Exact values and derivatives s^{(m)}(x) (m=0..4) of s(x) = sin(x)/x."""
    x = np.asarray(x, dtype=np.float64)
    s0 = np.ones_like(x)
    s1 = np.zeros_like(x)
    s2 = np.full_like(x, -1.0 / 3.0)
    s3 = np.zeros_like(x)
    s4 = np.full_like(x, 1.0 / 5.0)

    small = np.abs(x) < 1e-2
    if np.any(small):
        xs = x[small]
        x2 = xs * xs
        x3 = x2 * xs
        x4 = x2 * x2
        s0[small] = 1.0 - x2 / 6.0 + x4 / 120.0
        s1[small] = -xs / 3.0 + x3 / 30.0 - (x4 * xs) / 840.0
        s2[small] = -1.0 / 3.0 + x2 / 10.0 - x4 / 168.0
        s3[small] = xs / 5.0 - x3 / 42.0
        s4[small] = 1.0 / 5.0 - x2 / 14.0 + x4 / 216.0

    big = ~small
    if np.any(big):
        xb = x[big]
        sn = np.sin(xb)
        cs = np.cos(xb)
        inv1 = 1.0 / xb
        inv2 = inv1 * inv1
        inv3 = inv2 * inv1
        inv4 = inv2 * inv2
        inv5 = inv4 * inv1
        s0[big] = sn * inv1
        s1[big] = cs * inv1 - sn * inv2
        s2[big] = -sn * inv1 - 2.0 * cs * inv2 + 2.0 * sn * inv3
        s3[big] = -cs * inv1 + 3.0 * sn * inv2 + 6.0 * cs * inv3 - 6.0 * sn * inv4
        s4[big] = sn * inv1 + 4.0 * cs * inv2 - 12.0 * sn * inv3 - 24.0 * cs * inv4 + 24.0 * sn * inv5

    return s0, s1, s2, s3, s4


def eval_f_B1_B2(t: np.ndarray, delta: float, N: int = 4):
    """
    Evaluate f_delta(t) = cos((1-delta)t) * sinc(delta*t/N)^N together with
    B_{1/2} f_delta and B_{1/2}^2 f_delta at alpha = 1/2.
    """
    w = 1.0 - delta
    lam = delta / N
    u = lam * t
    s0, s1, s2, s3, s4 = sinc_derivs(u)

    g0 = s0**N
    g1 = N * lam * (s0 ** (N - 1)) * s1
    g2 = (lam**2) * (N * (N - 1) * (s0 ** (N - 2)) * (s1**2) + N * (s0 ** (N - 1)) * s2)
    g3 = (lam**3) * (
        N * (N - 1) * (N - 2) * (s0 ** (N - 3)) * (s1**3)
        + 3 * N * (N - 1) * (s0 ** (N - 2)) * s1 * s2
        + N * (s0 ** (N - 1)) * s3
    )
    g4 = (lam**4) * (
        N * (N - 1) * (N - 2) * (N - 3) * (s0 ** (N - 4)) * (s1**4)
        + 6 * N * (N - 1) * (N - 2) * (s0 ** (N - 3)) * (s1**2) * s2
        + 3 * N * (N - 1) * (s0 ** (N - 2)) * (s2**2)
        + 4 * N * (N - 1) * (s0 ** (N - 2)) * s1 * s3
        + N * (s0 ** (N - 1)) * s4
    )

    c = np.cos(w * t)
    s = np.sin(w * t)
    f0 = c * g0
    f1 = -w * s * g0 + c * g1
    f2 = -(w**2) * c * g0 - 2.0 * w * s * g1 + c * g2
    f3 = (w**3) * s * g0 - 3.0 * (w**2) * c * g1 - 3.0 * w * s * g2 + c * g3
    f4 = (w**4) * c * g0 + 4.0 * (w**3) * s * g1 - 6.0 * (w**2) * c * g2 - 4.0 * w * s * g3 + c * g4

    B1 = f2 + (2.0 / t) * f1
    B2 = f4 + (4.0 / t) * f3
    return f0, B1, B2


def lp_norm_weighted(v1: np.ndarray, v2: np.ndarray, t1: np.ndarray, t2: np.ndarray, p: float) -> float:
    """Overflow-safe trapezoidal L^p((0, inf), t^2 dt) norm on a two-zone grid."""
    m = max(float(np.max(np.abs(v1))), float(np.max(np.abs(v2))))
    if m == 0.0:
        return 0.0
    s1 = _trapz(((np.abs(v1) / m) ** p) * (t1**2), t1)
    s2 = _trapz(((np.abs(v2) / m) ** p) * (t2**2), t2)
    return m * ((s1 + s2) ** (1.0 / p))


def generate_fig3_limit_p_to_infinity(formats=EXPORT_FORMATS):
    """
    Reproduce Figure 3 (fig3_limit_p_to_infinity.{pdf,png,eps}) with the extended
    delta grid down to 3e-5 and the O(p^{-1} log p) heuristic reference curve.
    """
    N = 4
    deltas = [0.20, 0.08, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 3e-5]
    p_vals = np.array([2**m for m in range(1, 15)], dtype=np.float64)

    t1 = np.linspace(1e-4, 15.0, 15000)
    R1_all = np.zeros((len(deltas), len(p_vals)), dtype=np.float64)
    R2_all = np.zeros((len(deltas), len(p_vals)), dtype=np.float64)

    for di, delta in enumerate(deltas):
        f1, B1_1, B2_1 = eval_f_B1_B2(t1, delta, N=N)
        for pi, p in enumerate(p_vals):
            T_max = min(15.0 * N / delta, max(400.0, 2.0 * math.sqrt(450.0 * N / p) / delta))
            n2 = min(120000, max(2000, int((T_max - 15.0) * 10.0)))
            t2 = np.linspace(15.0, T_max, n2)
            f2, B1_2, B2_2 = eval_f_B1_B2(t2, delta, N=N)

            nf = lp_norm_weighted(f1, f2, t1, t2, p)
            nb1 = lp_norm_weighted(B1_1, B1_2, t1, t2, p)
            nb2 = lp_norm_weighted(B2_1, B2_2, t1, t2, p)
            R1_all[di, pi] = nb1 / nf
            R2_all[di, pi] = nb2 / nf

    env1 = np.max(R1_all, axis=0)
    env2 = np.max(R2_all, axis=0)
    idx_003 = deltas.index(0.03)
    fix1 = R1_all[idx_003]
    fix2 = R2_all[idx_003]

    print("\n=== FIGURE 3: Discrete envelope max_delta R_p(delta) and gaps (alpha=1/2) ===")
    print(f"{'p':>7s} {'env(k=1)':>10s} {'gap(k=1)':>10s} {'env(k=2)':>10s} {'gap(k=2)':>10s}")
    print("-" * 52)
    for p, e1, e2 in zip(p_vals, env1, env2):
        print(f"{int(p):7d} {e1:10.5f} {3.0 - e1:10.5f} {e2:10.5f} {5.0 - e2:10.5f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left panel: convergence toward Q_{1/2,k}
    ax1.semilogx(p_vals, env1, "o-", color="#1f77b4", lw=2.0, ms=4.5, label=r"$k=1$: $\max_\delta R_p(\delta)$")
    ax1.semilogx(p_vals, fix1, "--", color="#1f77b4", lw=1.4, alpha=0.8, label=r"$k=1$: $\delta=0.03$")
    ax1.axhline(3.0, color="#1f77b4", ls=":", lw=1.2, label=r"$Q_{1/2,1} = 3$")

    ax1.semilogx(p_vals, env2, "s-", color="#d95f02", lw=2.0, ms=4.5, label=r"$k=2$: $\max_\delta R_p(\delta)$")
    ax1.semilogx(p_vals, fix2, "--", color="#d95f02", lw=1.4, alpha=0.8, label=r"$k=2$: $\delta=0.03$")
    ax1.axhline(5.0, color="#d95f02", ls=":", lw=1.2, label=r"$Q_{1/2,2} = 5$")

    ax1.set_xlabel(r"Exponent $p$", fontsize=11)
    ax1.set_ylabel(r"Rayleigh quotient $R_p(\delta)$", fontsize=11)
    ax1.set_title(r"Approach to $c_\infty^*(1/2,k) = Q_{1/2,k}$ ($N=4$)", fontsize=11.5, pad=8)
    ax1.set_ylim(0.5, 5.4)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.95, ncol=2)

    # Right panel: log-log decay of the endpoint gap vs O(p^{-1} log p)
    mask = p_vals >= 16.0
    p_sub = p_vals[mask]
    gap1 = 3.0 - env1[mask]
    gap2 = 5.0 - env2[mask]

    ax2.loglog(p_sub, gap1, "o-", color="#1f77b4", lw=2.0, ms=5.0, label=r"$Q_{1/2,1} - \max_\delta R_p(\delta)$")
    ax2.loglog(p_sub, gap2, "s-", color="#d95f02", lw=2.0, ms=5.0, label=r"$Q_{1/2,2} - \max_\delta R_p(\delta)$")

    ref_curve = (
        1.35 * max(gap1[0], gap2[0]) * (np.log(p_sub) / p_sub) / (math.log(p_sub[0]) / p_sub[0])
    )
    ax2.loglog(p_sub, ref_curve, "k--", lw=1.5, label=r"Reference $O(p^{-1}\log p)$")

    ax2.set_xlabel(r"Exponent $p$", fontsize=11)
    ax2.set_ylabel(r"Endpoint gap $Q_{1/2,k} - \max_\delta R_p(\delta)$", fontsize=11)
    ax2.set_title(r"Rate of Approach to $Q_{1/2,k}$ at Large $p$", fontsize=11.5, pad=8)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=9.0, framealpha=0.95)

    fig.tight_layout()
    _save_fig(fig, "fig3_limit_p_to_infinity", formats=formats)
    plt.close(fig)


# ============================================================================
# 5. Appendix A: Certified 40-digit interval-arithmetic bounds (mpmath.iv)
# ============================================================================
def _w_kj_iv(k: int, j: int):
    """Outward-rounded interval evaluation of w_{k,j} for j >= 1."""
    s = mp.iv.mpf(0)
    for r in range(1, k + 1):
        num = mp.iv.mpf(math.factorial(2 * k))
        den = mp.iv.mpf(math.factorial(2 * k - 2 * r + 1))
        s += ((-1) ** (r - 1)) * (num / den) / ((mp.iv.pi * j) ** (2 * r))
    return s


def _certify_elementary_gap_iv(
    alpha_val: int, k_val: int, R_num: int, R_den: int, a_num: int, a_den: int
):
    """Rigorous outward-rounded interval certification for Table 3 (Prop A.1 + Lemma 4.3)."""
    a_iv = mp.iv.mpf(alpha_val)
    Q_iv = 2 * a_iv + 2
    A_iv = (mp.iv.mpf(2) ** a_iv * mp.iv.gamma(a_iv + 1)) ** 2
    R_iv = mp.iv.mpf(R_num) / mp.iv.mpf(R_den)
    a_param = mp.iv.mpf(a_num) / mp.iv.mpf(a_den)

    R_star_iv = (A_iv * Q_iv**2) ** (mp.iv.mpf(1) / Q_iv)
    eps_iv = mp.iv.mpf(1) - (R_iv**Q_iv) / (A_iv * Q_iv**2)

    rho1 = a_param / mp.iv.pi + mp.iv.pi / (2 * R_iv)
    rho2 = a_param / (2 * mp.iv.pi) + mp.iv.pi / R_iv
    rho_iv = mp.iv.mpf([max(rho1.a, rho2.a), max(rho1.b, rho2.b)])
    assert _iv_hi(rho_iv) < 1, f"rho_1 >= 1 at alpha={alpha_val}"

    half_iv = mp.iv.mpf(1) / mp.iv.mpf(2)
    kap_iv = mp.iv.gamma(a_iv + 1) / (mp.iv.sqrt(mp.iv.pi) * mp.iv.gamma(a_iv + half_iv))
    d_iv = (mp.iv.mpf(1) - rho_iv**2) ** (a_iv - half_iv)

    w1_div = _w_kj_iv(k_val, 1) / mp.iv.pi
    w2_div = _w_kj_iv(k_val, 2) / (2 * mp.iv.pi)
    min_w = mp.iv.mpf([min(w1_div.a, w2_div.a), min(w1_div.b, w2_div.b)])

    eta_iv = 8 * a_param * kap_iv * d_iv * min_w
    delta_iv = eta_iv * eps_iv
    return R_star_iv, rho_iv, eps_iv, eta_iv, delta_iv


def _certify_3d_full_overlap_iv(
    label: str, Theta_ub_iv, R_num: int, R_den: int, expected_eps_lb: str, expected_c1_ubs
):
    """Verify 3D radial bounds at alpha = 1/2 via Lemma 4.5(i) (full two-shift overlap)."""
    R_iv = mp.iv.mpf(R_num) / mp.iv.mpf(R_den)
    assert _iv_lo(R_iv) > _iv_hi(mp.iv.pi / 2) and _iv_hi(R_iv) < _iv_lo(3 * mp.iv.pi / 2), (
        "R outside (pi/2, 3*pi/2)"
    )
    R_new_iv = (mp.iv.mpf(9) * mp.iv.pi / (2 * Theta_ub_iv)) ** (mp.iv.mpf(1) / 3)
    eps_3d_iv = mp.iv.mpf(1) - Theta_ub_iv * (R_iv**3) / (mp.iv.mpf(9) * mp.iv.pi / 2)
    assert _iv_lo(eps_3d_iv) >= mp.mpf(expected_eps_lb), (
        f"eps_{{1/2}}({R_num}/{R_den}) lower bound assertion failed"
    )

    overlap_factor = mp.iv.mpf(2) - mp.iv.pi / R_iv
    print(f"\n=== {label} ===")
    print(
        f"R_*^new(1/2) >= {mp.nstr(_iv_lo(R_new_iv), 8)} | "
        f"eps_{{1/2}}({R_num}/{R_den}) >= {_floor_fixed(eps_3d_iv, 6)} >= {expected_eps_lb}"
    )
    for k_val, c1_target in zip([1, 2, 3], expected_c1_ubs):
        w1 = _w_kj_iv(k_val, 1)
        w2_half = _w_kj_iv(k_val, 2) / 2
        min_w = mp.iv.mpf([min(w1.a, w2_half.a), min(w1.b, w2_half.b)])
        delta_3d_iv = 3 * min_w * overlap_factor * eps_3d_iv
        Q_3d = mp.iv.mpf(2 * k_val + 1)
        c1_ub_iv = Q_3d * (mp.iv.mpf(1) - delta_3d_iv)
        assert _iv_hi(c1_ub_iv) <= mp.mpf(c1_target), (
            f"3D upper bound assertion failed at k={k_val}"
        )
        print(
            f"k={k_val}: delta_{{1/2,{k_val}}} >= {_floor_fixed(delta_3d_iv, 6)}  ==>  "
            f"c_1^*(1/2,{k_val}) <= {mp.nstr(_iv_hi(c1_ub_iv), 8)} <= {c1_target}"
        )


def certify_appendix_A_all():
    """Verify Proposition A.1, Remark A.2, Table 3, Corollary A.4, and Remark A.5."""
    if not HAS_MPMATH:
        print("\n[Appendix A] mpmath not installed; skipping interval certification.")
        return

    mp.mp.dps = 50
    mp.iv.dps = 40

    # Proposition A.1: F'(1) = 2 - gamma - log(pi) > 0 and unique alpha_* where R_*(alpha_*) = pi
    F_prime_1 = 2 - mp.euler - mp.log(mp.pi)
    assert F_prime_1 > mp.mpf("0.27805")

    def F_pi(Q):
        return (Q - 2) * mp.log(2) + 2 * mp.log(mp.gamma(Q / 2)) + 2 * mp.log(Q) - Q * mp.log(mp.pi)

    Q_star = mp.findroot(F_pi, 4.7)
    alpha_star = Q_star / 2 - 1
    print(
        f"\n=== PROPOSITION A.1: F'(1) = {mp.nstr(F_prime_1, 8)} > 0 | "
        f"Q_* = {mp.nstr(Q_star, 10)}, alpha_* = {mp.nstr(alpha_star, 10)} ==="
    )

    # Remark A.2: elementary full-overlap witness at alpha = 1/2, k = 1, R = 2
    R2_iv = mp.iv.mpf(2)
    Rs_half_iv = (mp.iv.mpf(9) * mp.iv.pi / 2) ** (mp.iv.mpf(1) / 3)
    eps_half_2 = mp.iv.mpf(1) - mp.iv.mpf(16) / (mp.iv.mpf(9) * mp.iv.pi)
    omega_half_2 = (mp.iv.mpf(3) / (4 * mp.iv.pi**2)) * (R2_iv - mp.iv.pi / 2)
    delta_half_2 = omega_half_2 * eps_half_2
    c1_half_2 = 3 * (mp.iv.mpf(1) - delta_half_2)
    assert _iv_lo(eps_half_2) > mp.mpf("0.4341")
    assert _iv_lo(omega_half_2) > mp.mpf("0.03261")
    assert _iv_lo(delta_half_2) > mp.mpf("0.01415")
    assert _iv_hi(c1_half_2) < mp.mpf("2.9576")
    print(
        f"[Remark A.2] alpha=1/2, k=1, R=2: R_*(1/2)={mp.nstr(_iv_lo(Rs_half_iv), 6)}, "
        f"eps>={_floor_fixed(eps_half_2, 6)}, omega>={_floor_fixed(omega_half_2, 6)}, "
        f"delta>={_floor_fixed(delta_half_2, 6)}, c_1^*<={mp.nstr(_iv_hi(c1_half_2), 6)}"
    )

    # Table 3 (tab:appendix-gaps): rounded downward (consistent with eps_lb * eta_lb)
    print("\n=== TABLE 3 (tab:appendix-gaps): 40-digit certified lower bounds (rounded downward) ===")
    print(
        f"{'alpha':>5s} {'k':>3s} {'R_*(a)':>8s} {'R':>6s} {'a':>6s} "
        f"{'eps_lb >=':>12s} {'eta >=':>14s} {'delta >=':>14s}"
    )
    print("-" * 76)
    witnesses = [
        (2, 349, 100, 24, 100),
        (3, 412, 100, 42, 100),
        (5, 549, 100, 54, 100),
    ]
    for alpha_val, Rn, Rd, an, ad in witnesses:
        for k_val in [1, 2, 3]:
            Rs, _, eps, eta, delt = _certify_elementary_gap_iv(alpha_val, k_val, Rn, Rd, an, ad)
            assert _iv_lo(delt) > 0
            eps_str = _floor_fixed(eps, 6)
            eta_str = _floor_sci(eta, 5)
            with localcontext() as ctx:
                ctx.prec = 120
                prod_dec = Decimal(eps_str) * Decimal(eta_str)
                delt_dec = min(_mpf_to_decimal_exact(delt), prod_dec)
            delt_str = _floor_sci_from_decimal(delt_dec, 5)
            print(
                f"{alpha_val:5d} {k_val:3d} {float(Rs.a):8.3f} {Rn / Rd:6.2f} {an / ad:6.2f} "
                f"{eps_str:>12s} {eta_str:>14s} {delt_str:>14s}"
            )

    # Corollary A.4: Computer-free exact bound Theta_{1/2,1,1} <= 2/sqrt(31), R = 2.4
    Theta_exact_iv = mp.iv.mpf(2) / mp.iv.sqrt(mp.iv.mpf(31))
    assert _iv_hi(Theta_exact_iv) < mp.mpf("0.35922")
    _certify_3d_full_overlap_iv(
        "COROLLARY A.4 (cor:certified-3d): exact Theta <= 2/sqrt(31), R=2.4",
        Theta_exact_iv,
        24,
        10,
        expected_eps_lb="0.648746",
        expected_c1_ubs=["2.89781", "4.71112", "6.59196"],
    )

    # Remark A.5: Critical point t_0 and adaptive dyadic branch-and-bound on [1, 10], R = 2.5
    def h_prime(x):
        return ((4 * x**2 - 9) * mp.sin(x) + x * (9 - x**2) * mp.cos(x)) / (x**4)

    t0 = mp.findroot(h_prime, mp.mpf("3.34"))
    h_t0 = abs(((3 - t0**2) * mp.sin(t0) - 3 * t0 * mp.cos(t0)) / (t0**3))

    def h_iv(x):
        return ((3 - x**2) * mp.iv.sin(x) - 3 * x * mp.iv.cos(x)) / (x**3)

    theta_iv_bound = mp.iv.mpf(306792) / mp.iv.mpf(1000000)
    target = _iv_lo(theta_iv_bound)
    stack = [(n, n + 1, 1) for n in range(1, 10)]
    max_ub = mp.mpf("0")
    n_evals = 0
    while stack:
        lo, hi, den = stack.pop()
        x_iv = mp.iv.mpf([lo, hi]) / mp.iv.mpf(den)
        ub = _iv_hi(abs(h_iv(x_iv)))
        n_evals += 1
        if ub < target:
            if ub > max_ub:
                max_ub = ub
        else:
            mid = lo * 2 + (hi - lo)
            stack.append((lo * 2, mid, den * 2))
            stack.append((mid, hi * 2, den * 2))

    assert max_ub < _iv_lo(theta_iv_bound)
    print(
        f"\n[Remark A.5] Critical point t_0 = {mp.nstr(t0, 9)}, |h(t_0)| = {mp.nstr(h_t0, 9)}"
    )
    print(
        f"[Remark A.5] Certified sup_[1,10] |j_{{3/2}}(t) - j_{{1/2}}(t)| <= "
        f"{mp.nstr(max_ub, 9)} < 0.306792 ({n_evals} interval evaluations)"
    )
    _certify_3d_full_overlap_iv(
        "REMARK A.5 (rem:3d-iv-sharpening): Theta < 0.306792, R=2.5",
        theta_iv_bound,
        25,
        10,
        expected_eps_lb="0.660920",
        expected_c1_ubs=["2.88800", "4.68340", "6.55281"],
    )


# ============================================================================
# 6. Auxiliary checks: Remark 4.4, Proposition 4.6, and Remark 8.4
# ============================================================================
def verify_remark_choice_m():
    """Verify Remark 4.4 (rem:choice-m): crossover from m=1 to m=2 at k=5 for alpha=1/2."""
    print("\n=== REMARK 4.4 (rem:choice-m): Large-R limit sup_a eta_{1/2,k,m}(inf,a) for m=1 vs m=2 ===")
    for k in range(1, 7):
        v1 = 4.0 * min(w_kj(k, 1), 0.5 * w_kj(k, 2))
        v2 = 4.0 * min(w_kj(k, 2), (2.0 / 3.0) * w_kj(k, 3))
        print(f"k={k}: m=1 -> {v1:.6f} | m=2 -> {v2:.6f}")


def verify_far_ceiling():
    """Verify Proposition 4.6 (prop:far-ceiling): beta_far = 2/3 - 7*zeta(3)/(2*pi^2)."""
    beta_far = 2.0 / 3.0 - 7.0 * float(zeta(3)) / (2.0 * math.pi**2)
    print(
        f"\n=== PROPOSITION 4.6 (prop:far-ceiling): beta_far = {beta_far:.6f}, "
        f"3*(1-beta_far) = {3.0 * (1.0 - beta_far):.6f} ==="
    )


def verify_gorbachev_positive_cone():
    """
    Verify Remark 8.4 (rem:positive-gorbachev): exploratory L^1_alpha quotient on
    Gorbachev's extremal f_alpha(t) = t^2 j_{alpha+2}(t/2)^2 at k = 1 using:
      B_alpha(t^2 j_{alpha+2}(t/2)^2) = (4*alpha + 4 - 2*u^2) j_{alpha+2}(u)^2
                                        + (u^4 / (2*(alpha+3)^2)) j_{alpha+3}(u)^2, u = t/2.
    """
    print("\n=== REMARK 8.4 (rem:positive-gorbachev): L^1_alpha ratio on Gorbachev's extremal ===")
    for alpha in [0.0, 0.5, 1.0]:
        ratios = []
        for T in [1000.0, 5000.0, 20000.0]:
            t = np.linspace(1e-6, T, int(T * 50))
            u = t / 2.0
            w = t ** (2.0 * alpha + 1.0)
            j2 = j_alpha(alpha + 2.0, u)
            j3 = j_alpha(alpha + 3.0, u)
            f_val = (t**2) * (j2**2) * w
            Bf_val = (
                np.abs(
                    (4.0 * alpha + 4.0 - 2.0 * u**2) * (j2**2)
                    + (u**4 / (2.0 * (alpha + 3.0) ** 2)) * (j3**2)
                )
                * w
            )
            ratios.append(_trapz(Bf_val, t) / _trapz(f_val, t))
        print(
            f"alpha={alpha:3.1f}: T=1000 -> {ratios[0]:.4f}, "
            f"T=5000 -> {ratios[1]:.4f}, T=20000 -> {ratios[2]:.4f}"
        )


def bundle_outputs():
    """Create a ZIP archive of numerics_output/."""
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(os.listdir(OUTPUT_DIR)):
            full_path = os.path.join(OUTPUT_DIR, fname)
            if os.path.isfile(full_path):
                zf.write(full_path, arcname=os.path.join(OUTPUT_DIR, fname))
    print(f"\nGenerated figures archived in '{ZIP_PATH}'.")


if __name__ == "__main__":
    CREATE_ZIP = False  # Mettre à True dans Colab pour générer numerics_output.zip automatiquement

    parser = argparse.ArgumentParser(
        description="Reproduce tables, figures (PDF/PNG/EPS), and certified bounds for the Fourier--Bessel Bernstein paper."
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Bundle all generated figures into numerics_output.zip",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=list(EXPORT_FORMATS),
        help="Output image formats (default: pdf png eps)",
    )
    args, _ = parser.parse_known_args()

    print(
        f"Environment: Python {platform.python_version()}, NumPy {np.__version__}, "
        f"SciPy {scipy.__version__}, Matplotlib {matplotlib.__version__}, "
        f"mpmath {mp.__version__ if HAS_MPMATH else 'not installed'}"
    )
    verify_theoretical_identities()
    generate_table1_and_fig1(formats=args.formats)
    generate_table2_and_fig2(formats=args.formats)
    generate_fig3_limit_p_to_infinity(formats=args.formats)
    certify_appendix_A_all()
    verify_remark_choice_m()
    verify_far_ceiling()
    verify_gorbachev_positive_cone()
    if args.zip or CREATE_ZIP:
        bundle_outputs()
