#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Higher-Order Fourier-Bessel Bernstein Inequalities: Reproducibility Script

Author: Amara Ammari (ORCID: 0009-0009-3959-2430)
Affiliation: Research Laboratory GAMA (LR21ES10), Faculty of Sciences of Bizerte,
             University of Carthage, Tunisia
Manuscript: Higher-Order Fourier-Bessel Bernstein Inequalities: Positive
            Riesz-Boas Representations and Strict L^1 Improvement

This self-contained Python script reproduces:
1. Theoretical identity checks (Lemma 3.1, Theorems 3.2 & 3.4, Proposition 6.6,
   Proposition A.1, Corollary A.4) and analytical remarks (Remark 4.4,
   Proposition 4.6, Remark 8.4).
2. Table 1 (tab:RT-all-k) and Table 2 (tab:eta-numerics).
3. 40-digit outward-rounded interval certifications (mpmath.iv) for
   Proposition A.1, Remark A.2, Table 3 (tab:appendix-gaps), Corollary A.4,
   and Remark A.5 (adaptive multiprecision dyadic branch-and-bound on [1, 10]).
4. Figures 1-3 exported in .pdf, .png (300 dpi), and .eps together with the
   full verification log (reproducibility_log.txt) inside the output directory
   and bundled into a ZIP archive.
"""

import argparse
import contextlib
import heapq
import math
import os
import sys
import time
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import scipy
import scipy.integrate as integrate
import scipy.optimize as opt
import scipy.special as sp

# NumPy 1.x / 2.x compatibility without eager evaluation of np.trapz
TRAPEZOID = getattr(np, "trapezoid", None) or getattr(np, "trapz")

FIGURE_BASENAMES = (
    "fig1_riesz_thorin_all_k",
    "fig2_quantitative_eta_alpha",
    "fig3_limit_p_to_infinity",
)
FIGURE_FORMATS = ("pdf", "png", "eps")
LOG_FILENAME = "reproducibility_log.txt"


# =============================================================================
# 0. Logging helpers
# =============================================================================

class TeeStream:
    """Duplicate stdout writes to both the console and a UTF-8 log file."""

    def __init__(self, primary, log_file):
        self.primary = primary
        self.log_file = log_file

    def write(self, data: str) -> int:
        self.primary.write(data)
        return self.log_file.write(data)

    def flush(self) -> None:
        self.primary.flush()
        self.log_file.flush()


@contextlib.contextmanager
def log_section(log_path: str, mode: str = "a"):
    """Mirror stdout to `log_path` while preserving live console output."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, mode, encoding="utf-8") as fh:
        tee = TeeStream(sys.stdout, fh)
        with contextlib.redirect_stdout(tee):
            yield


def init_reproducibility_log(log_path: str) -> None:
    """Initialize (truncate) the verification log and record environment versions."""
    with log_section(log_path, mode="w"):
        print(f"Reproducibility log : {log_path}")
        print(
            f"Python {sys.version.split()[0]} | "
            f"NumPy {np.__version__} | SciPy {scipy.__version__} | "
            f"mpmath {mp.__version__} | Matplotlib {matplotlib.__version__}"
        )


# =============================================================================
# 1. Core mathematical helpers
# =============================================================================

def Q_ak(alpha: float, k: int) -> float:
    """Universal Bernstein constant Q_{alpha,k}."""
    return (
        math.sqrt(math.pi)
        * math.gamma(k + alpha + 1.0)
        / (math.gamma(alpha + 1.0) * math.gamma(k + 0.5))
    )


def kappa_alpha(alpha: float) -> float:
    """Poisson integral normalization constant kappa_alpha."""
    return math.gamma(alpha + 1.0) / (math.sqrt(math.pi) * math.gamma(alpha + 0.5))


def w_kj_scalar(k: int, j: int) -> float:
    """Exact Riesz-Boas weight w_{k,j} from closed form (3.5)."""
    if j == 0:
        return 1.0 / (2 * k + 1)
    u = (math.pi * abs(j)) ** 2
    total = 0.0
    for r in range(1, k + 1):
        coeff = ((-1) ** (r - 1)) * math.factorial(2 * k) // math.factorial(2 * k - 2 * r + 1)
        total += coeff / (u ** r)
    return total


def weights_vector(k: int, N: int) -> np.ndarray:
    """Vector of w_{k,j} for j = 1, ..., N using exact closed form (3.5)."""
    j = np.arange(1, N + 1, dtype=np.float64)
    u = (math.pi * j) ** 2
    w = np.zeros_like(u)
    for r in range(1, k + 1):
        coeff = ((-1) ** (r - 1)) * math.factorial(2 * k) / math.factorial(2 * k - 2 * r + 1)
        w += coeff / (u ** r)
    return w


def j_alpha_vec(alpha: float, z: np.ndarray) -> np.ndarray:
    """Normalized Bessel function j_alpha(z) = 2^alpha * Gamma(alpha+1) * z^{-alpha} * J_alpha(z)."""
    out = np.ones_like(z, dtype=np.float64)
    nz = z != 0.0
    zn = z[nz]
    if abs(alpha - 0.5) < 1e-14:
        out[nz] = np.sin(zn) / zn
    elif abs(alpha - 1.5) < 1e-14:
        out[nz] = 3.0 * (np.sin(zn) - zn * np.cos(zn)) / (zn ** 3)
    elif abs(alpha - 0.0) < 1e-14:
        out[nz] = sp.j0(zn)
    elif abs(alpha - 1.0) < 1e-14:
        out[nz] = 2.0 * sp.j1(zn) / zn
    elif abs(alpha - 2.0) < 1e-14:
        out[nz] = 8.0 * (2.0 * sp.j1(zn) / zn - sp.j0(zn)) / (zn ** 2)
    else:
        c = (2.0 ** alpha) * math.gamma(alpha + 1.0)
        out[nz] = c * (zn ** (-alpha)) * sp.jv(alpha, zn)
    return out


def R_star_float(alpha: float) -> float:
    """Elementary Nikolskii critical radius R_*(alpha) = (A_alpha * Q_alpha^2)^(1/Q_alpha)."""
    Q = 2.0 * alpha + 2.0
    A = ((2.0 ** alpha) * math.gamma(alpha + 1.0)) ** 2
    return (A * (Q ** 2)) ** (1.0 / Q)


def exact_S_half_1() -> tuple[float, float, float]:
    """Exact Proposition 6.6 constants: (d_*, lambda_*, S_{1/2,1})."""
    d_star = 2.0 * math.cos(4.0 * math.pi / 9.0)
    lam_star = 1.0 + d_star
    S_val = 3.0 * d_star * (2.0 - d_star) / (1.0 + d_star)
    return d_star, lam_star, S_val


def eval_M_partial(
    alpha: float,
    k: int,
    lam_arr: np.ndarray,
    j_start: int,
    j_end: int,
    w_all: np.ndarray,
    signs_all: np.ndarray,
    chunk: int = 10000,
) -> np.ndarray:
    """Evaluate 2*Q_{alpha,k} * sum_{j=j_start}^{j_end} (-1)^{j-k} w_{k,j} j_alpha(pi*j*lam)."""
    Q = Q_ak(alpha, k)
    res = np.zeros(len(lam_arr), dtype=np.float64)
    for s in range(j_start, j_end + 1, chunk):
        e = min(j_end, s + chunk - 1)
        jc = np.arange(s, e + 1, dtype=np.float64)
        cc = 2.0 * signs_all[s - 1 : e] * w_all[s - 1 : e]
        z = np.outer(lam_arr, math.pi * jc)
        res += j_alpha_vec(alpha, z) @ cc
    return Q * res


# =============================================================================
# 2. Theoretical identity checks & analytical remarks
# =============================================================================

def verify_theoretical_identities() -> None:
    print("=" * 78)
    print("THEORETICAL IDENTITY CHECKS (LEMMA 3.1, THMS 3.2 & 3.4, PROP 6.6, APP A)")
    print("=" * 78)

    # Lemma 3.1
    print("\n[Lemma 3.1] Riesz-Boas weights w_{k,j}: Fourier integral, positivity & sums:")
    for k in (1, 2, 3):
        max_quad_err = 0.0
        for j in range(0, 8):
            val_quad, _ = integrate.quad(
                lambda x, kk=k, jj=j: (x ** (2 * kk)) * math.cos(math.pi * jj * x),
                0.0,
                1.0,
                epsabs=1e-14,
                epsrel=1e-14,
                limit=200,
            )
            w_quad = ((-1) ** j) * val_quad
            max_quad_err = max(max_quad_err, abs(w_kj_scalar(k, j) - w_quad))

        w_vec = weights_vector(k, 10000)
        min_w = float(np.min(w_vec))

        with mp.workdps(50):
            w0 = mp.mpf(1) / (2 * k + 1)
            s_unit = w0
            s_alt = w0
            for r in range(1, k + 1):
                coeff = mp.mpf(
                    ((-1) ** (r - 1)) * math.factorial(2 * k) // math.factorial(2 * k - 2 * r + 1)
                )
                z_term = mp.zeta(2 * r) / (mp.pi ** (2 * r))
                eta_term = (1 - mp.power(2, 1 - 2 * r)) * z_term
                s_unit += 2 * coeff * z_term
                s_alt -= 2 * coeff * eta_term
            err_unit = float(abs(s_unit - 1))
            err_alt = float(abs(s_alt))

        assert min_w > 0.0
        assert max_quad_err < 1e-12
        assert err_unit < 1e-40 and err_alt < 1e-40
        print(
            f"  k={k}: max |w_{{k,j}} - quad| = {max_quad_err:.2e}, "
            f"min w_{{k,j}} = {min_w:.2e} > 0, |sum w - 1| = {err_unit:.1e}, |sum (-1)^j w| = {err_alt:.1e}"
        )

    # Theorems 3.2 & 3.4 (and Proposition 6.3)
    print("\n[Theorems 3.2 & 3.4 / Prop. 6.3] Spectral identity M_{alpha,k}(lambda) = (-lambda^2)^k on [0, 1] (N=50,000):")
    lam_grid = np.linspace(0.0, 1.0, 21)
    N_spec = 50000
    for k in (1, 2, 3):
        w_all = weights_vector(k, N_spec)
        signs_all = np.where(((np.arange(1, N_spec + 1) - k) % 2) == 0, 1.0, -1.0)
        w0 = 1.0 / (2 * k + 1)
        target = (-(lam_grid ** 2)) ** k
        errs = []
        for alpha in (0.0, 0.5, 1.0, 1.5, 2.0):
            Q = Q_ak(alpha, k)
            M_vals = np.full_like(lam_grid, Q * ((-1) ** k) * w0)
            M_vals += eval_M_partial(alpha, k, lam_grid, 1, N_spec, w_all, signs_all)
            errs.append(float(np.max(np.abs(M_vals - target))))
        assert max(errs) < 1e-6
        print(f"  k={k}: max error over alpha in {{0, 0.5, 1, 1.5, 2}} = {max(errs):.3e}")

    # Proposition 6.6 closed form
    print("\n[Proposition 6.6] Exact closed formula M_{1/2,1}(2m+1+d) = -1 - d(1-|d|)(2-|d|)/(2m+1+d):")
    d_star, _, S_exact = exact_S_half_1()
    d_pts = np.array([-0.7, -0.3, 0.0, d_star, 0.6, 1.0])
    lam_pts = np.concatenate([2 * m + 1.0 + d_pts for m in (0, 1, 2)])
    d_rep = np.tile(d_pts, 3)

    w1 = weights_vector(1, N_spec)
    s1 = np.where(((np.arange(1, N_spec + 1) - 1) % 2) == 0, 1.0, -1.0)
    M_num = np.full_like(lam_pts, 3.0 * (-1.0 / 3.0)) + eval_M_partial(0.5, 1, lam_pts, 1, N_spec, w1, s1)
    M_exact = -1.0 - d_rep * (1.0 - np.abs(d_rep)) * (2.0 - np.abs(d_rep)) / lam_pts
    max_prop66_err = float(np.max(np.abs(M_num - M_exact)))
    S_check = abs(-1.0 - d_star * (1.0 - d_star) * (2.0 - d_star) / (1.0 + d_star))
    assert max_prop66_err < 1e-8 and abs(S_check - S_exact) < 1e-14
    print(f"  max |M_num - M_closed| (m=0,1,2; d in [-1,1]) = {max_prop66_err:.3e}")
    print(f"  |M_{{1/2,1}}(1 + d_*)| = {S_check:.12f}  (matches S_{{1/2,1}} to {abs(S_check - S_exact):.1e})")

    # Proposition A.1 & Corollary A.4 algebraic identity
    print("\n[Proposition A.1 & Corollary A.4] Global R_*(alpha) > pi/2 and ||v(t)||^2 identity:")
    alphas_chk = np.concatenate([np.linspace(-0.4999, -0.4, 200), np.linspace(-0.4, 20.0, 2000)])
    R_vals = np.array([R_star_float(float(a)) for a in alphas_chk])
    min_R = float(np.min(R_vals))
    assert min_R > math.pi / 2.0
    print(f"  min_{{alpha in [-0.4999, 20]}} R_*(alpha) = {min_R:.8f} > pi/2 = {math.pi / 2.0:.8f}")

    t_chk = np.linspace(0.0, 10.0, 1001)
    norm_v2 = (4.0 * t_chk**2 - 9.0) ** 2 + (9.0 * t_chk - t_chk**3) ** 2
    lhs_v = norm_v2 - 7.75 * (t_chk**4)
    rhs_v = 0.25 * ((t_chk**2 - 6.0) ** 2) * (4.0 * t_chk**2 + 9.0)
    rel_poly_err = float(np.max(np.abs(lhs_v - rhs_v) / (1.0 + norm_v2)))
    assert rel_poly_err < 1e-14
    print(
        f"  max rel. err. ||v(t)||^2 - (31/4)t^4 == (1/4)(t^2-6)^2(4t^2+9) = {rel_poly_err:.2e}"
    )


def verify_analytical_remarks() -> None:
    print("\n" + "=" * 78)
    print("ANALYTICAL CONSTANTS & REMARKS VERIFICATION")
    print("=" * 78)

    # Remark 4.4
    print("\n[Remark 4.4] Large-R overlap limit 4*min(w_{k,m}, m/(m+1) * w_{k,m+1}) at alpha=1/2:")
    for k in range(1, 7):
        v1 = 4.0 * min(w_kj_scalar(k, 1), 0.5 * w_kj_scalar(k, 2))
        v2 = 4.0 * min(w_kj_scalar(k, 2), (2.0 / 3.0) * w_kj_scalar(k, 3))
        winner = "m=1" if v1 >= v2 else "m=2"
        print(f"  k={k}: m=1 -> {v1:.6f}, m=2 -> {v2:.6f}  (best: {winner})")

    # Proposition 4.6
    beta_far = 2.0 / 3.0 - 7.0 * float(mp.zeta(3)) / (2.0 * math.pi ** 2)
    print("\n[Proposition 4.6] Limiting overlap ceiling at (alpha, k) = (1/2, 1):")
    print(f"  beta_far       = {beta_far:.8f}  (paper: 0.240388)")
    print(f"  3*(1-beta_far) = {3.0 * (1.0 - beta_far):.6f}    (paper: 2.2788)")

    # Proposition 6.6
    d_star, lam_star, S_half_1 = exact_S_half_1()
    print("\n[Proposition 6.6] Exact global L^2_{1/2} multiplier norm:")
    print(f"  d_*       = {d_star:.12f}  (d_*^3 - 3*d_* + 1 = {d_star**3 - 3*d_star + 1:.2e})")
    print(f"  lambda_*  = {lam_star:.12f}")
    print(f"  S_{{1/2,1}} = {S_half_1:.9f}     (paper: 1.278066143)")

    # Remark 8.4
    print("\n[Remark 8.4] Gorbachev extremal f_{1/2}(t) = t^2 * j_{5/2}(t/2)^2 (k=1, dt=0.02):")
    for T in [1000, 5000, 20000]:
        dt = 0.02
        n_steps = int(round((T - 1e-6) / dt))
        t = np.linspace(1e-6, T, n_steps + 1)
        u = 0.5 * t
        j52 = np.where(
            u < 1e-2,
            1.0 - u**2 / 14.0 + u**4 / 504.0 - u**6 / 33264.0,
            15.0 * ((3.0 - u**2) * np.sin(u) - 3.0 * u * np.cos(u)) / (u**5),
        )
        j52_p = np.where(
            u < 1e-2,
            -u / 7.0 + u**3 / 126.0 - u**5 / 5544.0,
            15.0 * ((6.0 * u**2 - 15.0) * np.sin(u) + (15.0 * u - u**3) * np.cos(u)) / (u**6),
        )
        j52_pp = np.where(
            u < 1e-2,
            -1.0 / 7.0 + u**2 / 42.0 - 5.0 * u**4 / 5544.0,
            -j52 - (6.0 / u) * j52_p,
        )
        y = j52
        yp = 0.5 * j52_p
        ypp = 0.25 * j52_pp
        f_val = (t**2) * (y**2)
        Bf_val = 6.0 * y**2 + 12.0 * t * y * yp + 2.0 * (t**2) * (yp**2 + y * ypp)
        w_mu = t**2
        ratio = TRAPEZOID(np.abs(Bf_val) * w_mu, t) / TRAPEZOID(np.abs(f_val) * w_mu, t)
        print(f"  T={T:5d}: ||B_{{1/2}} f||_{{1,1/2}} / ||f||_{{1,1/2}} = {ratio:.6f}  (rounded: {ratio:.4f})")

    # Proposition A.1 & Remark A.2 (float summary)
    f_prime_1 = 2.0 - float(mp.euler) - math.log(math.pi)
    alpha_star = opt.brentq(lambda a: R_star_float(a) - math.pi, 0.5, 3.0)
    eps_12_2 = 1.0 - 16.0 / (9.0 * math.pi)
    om_12_2 = (3.0 / (4.0 * math.pi**2)) * (2.0 - math.pi / 2.0)
    del_12_2 = eps_12_2 * om_12_2
    print("\n[Proposition A.1 & Remark A.2] Elementary Nikolskii radius & alpha=1/2, R=2:")
    print(f"  F'(1)       = {f_prime_1:.6f}  (paper: 0.27805)")
    print(f"  R_*(1/2)    = {R_star_float(0.5):.6f}  (paper: 2.418)")
    print(f"  alpha_*     = {alpha_star:.6f}  (where R_*(alpha_*) = pi; paper: 1.386)")
    print(f"  eps(2)     >= {eps_12_2:.6f}  (paper: > 0.4341)")
    print(f"  om(2)      >= {om_12_2:.6f}  (paper: > 0.03261)")
    print(f"  delta      >= {del_12_2:.6f}  (paper: > 0.01415)")
    print(f"  c1*(1/2,1) <= {3.0 * (1.0 - del_12_2):.6f}  (paper: < 2.9576)")


# =============================================================================
# 3. Table 1: Global multiplier norm S_{alpha,k} & Riesz-Thorin estimates
# =============================================================================

def sample_S_ak(
    alpha: float,
    k: int,
    N: int = 400000,
    N0: int = 1000,
    N1: int = 20000,
    lam_max: float = 8.0,
    n_nodes: int = 4001,
) -> tuple[float, float]:
    """
    Exact-equivalent two-stage candidate filter from a coarse pass at N0 = 1000
    computing max_{lam in grid} |M_{alpha,k}^{(N)}(lam)| on 4001 uniform nodes
    in [0, 8] (Delta lambda = 0.002).
    """
    Q = Q_ak(alpha, k)
    trunc_err = 4.0 * k * Q / (math.pi ** 2 * N)

    if abs(alpha - 0.5) < 1e-14 and k == 1:
        _, _, S_exact = exact_S_half_1()
        return S_exact, trunc_err

    lam = np.linspace(0.0, lam_max, n_nodes)
    w_all = weights_vector(k, N)
    signs_all = np.where(((np.arange(1, N + 1) - k) % 2) == 0, 1.0, -1.0)
    w0 = 1.0 / (2 * k + 1)

    M_cur = np.full(len(lam), Q * ((-1) ** k) * w0, dtype=np.float64)
    M_cur += eval_M_partial(alpha, k, lam, 1, N0, w_all, signs_all)
    delta0 = 2.0 * Q * float(np.sum(w_all[N0:]))
    best_lb0 = float(np.max(np.abs(M_cur))) - delta0
    cand = np.where(np.abs(M_cur) + delta0 >= best_lb0)[0]

    if len(cand) > 15 and N1 < N:
        M_cand = M_cur[cand] + eval_M_partial(alpha, k, lam[cand], N0 + 1, N1, w_all, signs_all)
        delta1 = 2.0 * Q * float(np.sum(w_all[N1:]))
        best_lb1 = float(np.max(np.abs(M_cand))) - delta1
        keep = np.where(np.abs(M_cand) + delta1 >= best_lb1)[0]
        cand = cand[keep]
        M_cand = M_cand[keep]
        M_final = M_cand + eval_M_partial(alpha, k, lam[cand], N1 + 1, N, w_all, signs_all)
    else:
        M_final = M_cur[cand] + eval_M_partial(alpha, k, lam[cand], N0 + 1, N, w_all, signs_all)

    return float(np.max(np.abs(M_final))), trunc_err


def compute_table1() -> dict[tuple[float, int], dict[str, float]]:
    print("\n" + "=" * 78)
    print("TABLE 1: Q_{alpha,k}, sampled S_{alpha,k} (N=400,000), Riesz-Thorin bounds")
    print("=" * 78)
    header = (
        f"{'alpha':>5} {'k':>2} | {'Q_{a,k}':>8} | {'S_{a,k}':>8} | "
        f"{'RT(4,4/3)':>9} | {'RT(8,8/7)':>9} | {'1-1/Q':>7} | {'trunc_ub':>9}"
    )
    print(header)
    print("-" * len(header))

    results = {}
    for alpha in [0.0, 0.5, 1.0, 1.5, 2.0]:
        for k in [1, 2, 3]:
            Q = Q_ak(alpha, k)
            S, err = sample_S_ak(alpha, k)
            rt4 = (S ** 0.5) * (Q ** 0.5)
            rt8 = (S ** 0.25) * (Q ** 0.75)
            ub = 1.0 - 1.0 / Q
            results[(alpha, k)] = {
                "Q": Q,
                "S": S,
                "rt4": rt4,
                "rt8": rt8,
                "ub": ub,
                "err": err,
            }
            print(
                f"{alpha:5.1f} {k:2d} | {Q:8.4f} | {S:8.4f} | "
                f"{rt4:9.4f} | {rt8:9.4f} | {ub:7.4f} | {err:9.2e}"
            )
    return results


# =============================================================================
# 4. Table 2: Optimized first-order two-shift kernel-overlap eta*_{alpha,1,1}(R)
# =============================================================================

def rho_1(R: float, a: float) -> float:
    return max(a / math.pi + math.pi / (2.0 * R), a / (2.0 * math.pi) + math.pi / R)


def eta_star_11(alpha: float, R: float) -> float:
    """Compute eta*_{alpha,1,1}(R) = sup_{a>0, rho_1(R,a)<1} eta_{alpha,1,1}(R,a)."""
    kap = kappa_alpha(alpha)
    a_max = min(math.pi * (1.0 - math.pi / (2.0 * R)), 2.0 * math.pi * (1.0 - math.pi / R))
    if a_max <= 0.0:
        return 0.0
    if alpha <= 0.5:
        return (2.0 * a_max * kap) / (math.pi ** 3)

    def neg_eta(a: float) -> float:
        r = rho_1(R, a)
        if r >= 1.0:
            return 1.0
        return -(2.0 * a * kap / (math.pi ** 3)) * ((1.0 - r * r) ** (alpha - 0.5))

    a_kink = (math.pi ** 2) / R
    pts = [0.0]
    if 0.0 < a_kink < a_max:
        pts.append(a_kink)
    pts.append(a_max)

    best = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        if hi - lo > 1e-12:
            res = opt.minimize_scalar(
                neg_eta,
                bounds=(lo + 1e-14, hi - 1e-14),
                method="bounded",
                options={"xatol": 1e-13},
            )
            best = max(best, -float(res.fun))
    if 0.0 < a_kink < a_max:
        best = max(best, -neg_eta(a_kink))
    return best


def compute_table2() -> None:
    print("\n" + "=" * 78)
    print("TABLE 2: Optimized first-order two-shift overlap eta*_{alpha,1,1}(R)")
    print("=" * 78)
    print(f"{'alpha':>6} | {'R = 2*pi':>10} | {'R = 4*pi':>10} | {'R = 8*pi':>10}")
    print("-" * 47)
    for alpha in [-0.25, 0.0, 0.5, 1.0, 1.5, 2.0]:
        vals = [eta_star_11(alpha, m * math.pi) for m in (2, 4, 8)]
        print(f"{alpha:6.2f} | {vals[0]:10.5f} | {vals[1]:10.5f} | {vals[2]:10.5f}")


# =============================================================================
# 5. Appendix A: 40-digit interval arithmetic (Prop A.1, Rem A.2, Tab 3, Cor A.4, Rem A.5)
# =============================================================================

def to_mpf(x) -> mp.mpf:
    """Convert a zero-width mpmath.iv.mpf endpoint (or scalar) to plain mpmath.mpf."""
    if isinstance(x, mp.iv.mpf):
        if x.a != x.b:
            raise ValueError(f"Expected a zero-width interval endpoint, got [{x.a}, {x.b}].")
        return mp.mpf(x.a)
    return mp.mpf(x)


def _format_scaled_int(n_int: int, decimals: int) -> str:
    """Exact decimal string representation of n_int * 10^(-decimals)."""
    if decimals == 0:
        return str(n_int)
    q, r = divmod(n_int, 10 ** decimals)
    return f"{q}.{r:0{decimals}d}"


def floor_fixed(x, decimals: int) -> mp.mpf:
    """Exact downward rounding of a non-negative value to `decimals` decimal places."""
    with mp.workdps(max(60, mp.iv.dps + decimals + 20)):
        xm = to_mpf(x)
        if xm < 0:
            raise ValueError("floor_fixed expects a non-negative value.")
        scale = mp.mpf(10) ** decimals
        return mp.floor(xm * scale) / scale


def floor_fixed_str(x, decimals: int) -> str:
    """Exact downward-rounded decimal string without float or mp.nstr rounding."""
    with mp.workdps(max(60, mp.iv.dps + decimals + 20)):
        xm = to_mpf(x)
        if xm < 0:
            raise ValueError("floor_fixed_str expects a non-negative value.")
        n_int = int(mp.floor(xm * (mp.mpf(10) ** decimals)))
        return _format_scaled_int(n_int, decimals)


def ceil_fixed(x, decimals: int) -> mp.mpf:
    """Exact upward rounding of a non-negative value to `decimals` decimal places."""
    with mp.workdps(max(60, mp.iv.dps + decimals + 20)):
        xm = to_mpf(x)
        if xm < 0:
            raise ValueError("ceil_fixed expects a non-negative value.")
        scale = mp.mpf(10) ** decimals
        return mp.ceil(xm * scale) / scale


def ceil_fixed_str(x, decimals: int) -> str:
    """Exact upward-rounded decimal string without float or mp.nstr rounding."""
    with mp.workdps(max(60, mp.iv.dps + decimals + 20)):
        xm = to_mpf(x)
        if xm < 0:
            raise ValueError("ceil_fixed_str expects a non-negative value.")
        n_int = int(mp.ceil(xm * (mp.mpf(10) ** decimals)))
        return _format_scaled_int(n_int, decimals)


def floor_sci(x, sig_decimals: int = 4) -> tuple[mp.mpf, str]:
    """Exact downward rounding of a strictly positive value in scientific notation."""
    with mp.workdps(max(60, mp.iv.dps + sig_decimals + 20)):
        xm = to_mpf(x)
        if xm <= 0:
            raise ValueError("floor_sci expects a strictly positive value.")
        ten = mp.mpf(10)
        exp = int(mp.floor(mp.log10(xm)))
        while xm >= ten ** (exp + 1):
            exp += 1
        while xm < ten ** exp:
            exp -= 1
        scale = ten ** (sig_decimals - exp)
        m_int = int(mp.floor(xm * scale))
        if m_int >= 10 ** (sig_decimals + 1):
            exp += 1
            scale = ten ** (sig_decimals - exp)
            m_int = int(mp.floor(xm * scale))
        val = mp.mpf(m_int) / scale
        s = str(m_int)
        mant_str = s if sig_decimals == 0 else f"{s[0]}.{s[1:]}"
        return val, f"{mant_str}e{exp:+03d}"


def iv_w_kj(k: int, j: int) -> mp.iv.mpf:
    """Interval enclosure of exact Riesz-Boas weight w_{k,j} in mpmath.iv."""
    iv = mp.iv
    if j == 0:
        return iv.mpf(1) / iv.mpf(2 * k + 1)
    total = iv.mpf(0)
    pj2 = (iv.pi * iv.mpf(j)) ** 2
    for r in range(1, k + 1):
        coeff = ((-1) ** (r - 1)) * math.factorial(2 * k) // math.factorial(2 * k - 2 * r + 1)
        total += iv.mpf(coeff) / (pj2 ** r)
    return total


def certify_prop_A1_and_remark_A2() -> None:
    print("\n" + "=" * 78)
    print("PROPOSITION A.1 & REMARK A.2: 40-digit interval certification (mpmath.iv)")
    print("=" * 78)
    mp.iv.dps = 40
    iv = mp.iv

    with mp.workdps(60):
        eul_pad = mp.mpf("1e-50")
        euler_iv = iv.mpf([mp.euler - eul_pad, mp.euler + eul_pad])

    f_prime_1_iv = iv.mpf(2) - euler_iv - iv.log(iv.pi)
    assert f_prime_1_iv.a > 0

    def R_star_iv(a_iv: mp.iv.mpf) -> mp.iv.mpf:
        Q = iv.mpf(2) * a_iv + iv.mpf(2)
        log_A = iv.mpf(2) * (a_iv * iv.log(iv.mpf(2)) + iv.log(iv.gamma(a_iv + iv.mpf(1))))
        return iv.exp((log_A + iv.mpf(2) * iv.log(Q)) / Q)

    with mp.workdps(50):
        lo = mp.mpf("1.3")
        hi = mp.mpf("1.5")
        assert R_star_iv(iv.mpf(lo)).b < iv.pi.a
        assert R_star_iv(iv.mpf(hi)).a > iv.pi.b
        for _ in range(90):
            mid = (lo + hi) / 2
            val = R_star_iv(iv.mpf(mid))
            if val.b < iv.pi.a:
                lo = mid
            elif val.a > iv.pi.b:
                hi = mid
            else:
                break

    print("\n[Proposition A.1] Certified F'(1) and threshold alpha_* (R_*(alpha_*) = pi):")
    print(f"  F'(1)   in [{floor_fixed_str(f_prime_1_iv.a, 8)}, {ceil_fixed_str(f_prime_1_iv.b, 8)}] > 0")
    print(f"  alpha_* in [{floor_fixed_str(lo, 8)}, {ceil_fixed_str(hi, 8)}]  (paper: 1.386)")

    eps_iv = iv.mpf(1) - iv.mpf(16) / (iv.mpf(9) * iv.pi)
    om_iv = (iv.mpf(3) / (iv.mpf(4) * iv.pi * iv.pi)) * (iv.mpf(2) - iv.pi / iv.mpf(2))
    del_iv = eps_iv * om_iv
    c1_ub_iv = iv.mpf(3) * (iv.mpf(1) - del_iv)

    print("\n[Remark A.2] Certified elementary witness (alpha = 1/2, k = 1, R = 2):")
    print(f"  eps(2)     >= {floor_fixed_str(eps_iv.a, 6)}   (paper: > 0.4341)")
    print(f"  omega(2)   >= {floor_fixed_str(om_iv.a, 6)}   (paper: > 0.03261)")
    print(f"  delta      >= {floor_fixed_str(del_iv.a, 6)}   (paper: > 0.01415)")
    print(f"  c1*(1/2,1) <= {ceil_fixed_str(c1_ub_iv.b, 5)}    (paper: < 2.9576)")


def certify_table3() -> None:
    print("\n" + "=" * 78)
    print("TABLE 3: 40-digit outward-rounded interval-arithmetic certification (mpmath.iv)")
    print("=" * 78)
    mp.iv.dps = 40
    iv = mp.iv

    witnesses = [
        (2, 349, 100, 24, 100),
        (3, 412, 100, 42, 100),
        (5, 549, 100, 54, 100),
    ]

    header = (
        f"{'alpha':>5} {'k':>2} | {'R*':>6} | {'R':>5} | {'a':>5} | "
        f"{'eps_lb >=':>10} | {'eta_lb >=':>11} | {'delta_lb >=':>11}"
    )
    print(header)
    print("-" * len(header))

    for alpha_int, Rn, Rd, an, ad in witnesses:
        alpha = iv.mpf(alpha_int)
        Q_int = 2 * alpha_int + 2
        Q = iv.mpf(Q_int)
        A = iv.mpf((2 ** alpha_int * math.factorial(alpha_int)) ** 2)
        kap = iv.mpf(4 ** alpha_int * (math.factorial(alpha_int) ** 2)) / (
            iv.pi * iv.mpf(math.factorial(2 * alpha_int))
        )

        R = iv.mpf(Rn) / iv.mpf(Rd)
        a = iv.mpf(an) / iv.mpf(ad)

        R_st = (A * Q * Q) ** (iv.mpf(1) / Q)
        eps_iv = iv.mpf(1) - (R ** Q_int) / (A * Q * Q)

        r1 = a / iv.pi + iv.pi / (iv.mpf(2) * R)
        r2 = a / (iv.mpf(2) * iv.pi) + iv.pi / R
        rho_hi = max(r1.b, r2.b)
        assert rho_hi < 1, f"Inadmissible witness: rho_hi = {rho_hi} >= 1"
        rho = iv.mpf([max(r1.a, r2.a), rho_hi])

        d_al = (iv.mpf(1) - rho * rho) ** (alpha - iv.mpf(1) / iv.mpf(2))

        for k in (1, 2, 3):
            t1 = iv_w_kj(k, 1) / iv.pi
            t2 = iv_w_kj(k, 2) / (iv.mpf(2) * iv.pi)
            min_w = iv.mpf([min(t1.a, t2.a), min(t1.b, t2.b)])

            eta_iv = iv.mpf(8) * a * kap * d_al * min_w
            delta_iv = eta_iv * eps_iv

            eps_disp = floor_fixed(eps_iv.a, 6)
            eps_str = floor_fixed_str(eps_iv.a, 6)
            eta_disp, eta_str = floor_sci(eta_iv.a, 4)
            with mp.workdps(60):
                delta_eff = min(to_mpf(delta_iv.a), eps_disp * eta_disp)
            _, delta_str = floor_sci(delta_eff, 4)

            print(
                f"{alpha_int:5d} {k:2d} | {float(R_st.a):6.3f} | {Rn/Rd:5.2f} | {an/ad:5.2f} | "
                f"{eps_str:>10} | {eta_str:>11} | {delta_str:>11}"
            )


def certify_corollary_A4_and_remark_A5() -> None:
    print("\n" + "=" * 78)
    print("COROLLARY A.4 & REMARK A.5: 3D (alpha = 1/2) spectral-cancellation bounds")
    print("=" * 78)
    mp.iv.dps = 40
    iv = mp.iv

    # Corollary A.4 (R = 2.4)
    theta_an = iv.mpf(2) / iv.sqrt(iv.mpf(31))
    R_new_an = (iv.mpf(9) * iv.pi * iv.sqrt(iv.mpf(31)) / iv.mpf(4)) ** (iv.mpf(1) / iv.mpf(3))
    R_24 = iv.mpf(12) / iv.mpf(5)
    eps_24 = iv.mpf(1) - theta_an * (R_24 ** 3) / (iv.mpf(9) * iv.pi / iv.mpf(2))
    fac_24 = iv.mpf(2) - iv.pi / R_24

    with mp.workdps(50):
        assert to_mpf(eps_24.a) > mp.mpf("0.64874663")
        assert to_mpf(fac_24.a) > mp.mpf("0.69100306")

    print("\n[Corollary A.4] Analytic bound Theta_{1/2,1,1} <= 2/sqrt(31), R = 2.4:")
    print(f"  2/sqrt(31)     <= {ceil_fixed_str(theta_an.b, 5)}  (certified ub: {ceil_fixed_str(theta_an.b, 8)})")
    print(f"  R_new*(1/2)    >= {floor_fixed_str(R_new_an.a, 4)}   (certified lb: {floor_fixed_str(R_new_an.a, 6)})")
    print(f"  eps_{{1/2}}(2.4)>= {floor_fixed_str(eps_24.a, 6)} (certified lb: {floor_fixed_str(eps_24.a, 8)})")
    print(f"  2 - pi/2.4     >= {floor_fixed_str(fac_24.a, 8)}")

    for k in (1, 2, 3):
        t1 = iv_w_kj(k, 1)
        t2 = iv_w_kj(k, 2) / iv.mpf(2)
        Ck = iv.mpf([min(t1.a, t2.a), min(t1.b, t2.b)])
        delta_k = iv.mpf(3) * Ck * fac_24 * eps_24
        Q_k = iv.mpf(2 * k + 1)
        c1_ub = Q_k * (iv.mpf(1) - delta_k)
        assert to_mpf(delta_k.a) > 0 and to_mpf(c1_ub.b) < 2 * k + 1
        print(
            f"  k={k}: delta >= {floor_fixed_str(delta_k.a, 6)}  =>  "
            f"c1*(1/2,{k}) <= {ceil_fixed_str(c1_ub.b, 5)} < {2*k+1} "
            f"(certified ub: {ceil_fixed_str(c1_ub.b, 8)})"
        )

    # Remark A.5: Adaptive multiprecision dyadic branch-and-bound on [1, 10] (R = 2.5)
    print("\n[Remark A.5] Adaptive dyadic branch-and-bound certification on [1, 10], R = 2.5:")

    def eval_h_iv(I: mp.iv.mpf) -> mp.iv.mpf:
        return ((iv.mpf(3) - I * I) * iv.sin(I) - iv.mpf(3) * I * iv.cos(I)) / (I ** 3)

    def abs_bounds(val: mp.iv.mpf) -> tuple[mp.mpf, mp.mpf]:
        a_m = to_mpf(val.a)
        b_m = to_mpf(val.b)
        ub = max(abs(a_m), abs(b_m))
        if a_m > 0:
            lb = a_m
        elif b_m < 0:
            lb = -b_m
        else:
            lb = mp.mpf(0)
        return lb, ub

    subinterval_evals = 0
    midpoint_evals = 0
    heap = []

    with mp.workdps(50):
        bound_0_1 = to_mpf((iv.mpf(1) / iv.mpf(15)).b)
        bound_10_inf = to_mpf((iv.mpf(133) / iv.mpf(1000)).b)
        target_ub = mp.mpf("0.306792")
        best_lb = mp.mpf(0)

        for left in range(1, 10):
            a_pt = mp.mpf(left)
            b_pt = mp.mpf(left + 1)
            val = eval_h_iv(iv.mpf([a_pt, b_pt]))
            subinterval_evals += 1
            lb_i, ub_i = abs_bounds(val)
            if lb_i > best_lb:
                best_lb = lb_i
            heapq.heappush(heap, (-ub_i, a_pt, b_pt))

        while heap:
            neg_ub, a_pt, b_pt = heap[0]
            ub_i = -neg_ub
            if ub_i < target_ub:
                break
            heapq.heappop(heap)
            mid = (a_pt + b_pt) / 2
            val_m = eval_h_iv(iv.mpf(mid))
            midpoint_evals += 1
            lb_m, _ = abs_bounds(val_m)
            if lb_m > best_lb:
                best_lb = lb_m

            for sub_a, sub_b in ((a_pt, mid), (mid, b_pt)):
                val_sub = eval_h_iv(iv.mpf([sub_a, sub_b]))
                subinterval_evals += 1
                lb_s, ub_s = abs_bounds(val_sub)
                if lb_s > best_lb:
                    best_lb = lb_s
                if ub_s >= best_lb:
                    heapq.heappush(heap, (-ub_s, sub_a, sub_b))

        max_heap_ub = max((-item[0] for item in heap), default=best_lb)
        cert_ub = max(max_heap_ub, best_lb, bound_0_1, bound_10_inf)

        total_evals = subinterval_evals + midpoint_evals
        assert cert_ub < target_ub, f"Certification failed: cert_ub = {cert_ub}"

        theta_cert = iv.mpf([0, cert_ub])
        R_new_cert = (iv.mpf(9) * iv.pi / (iv.mpf(2) * iv.mpf(cert_ub))) ** (iv.mpf(1) / iv.mpf(3))
        R_25 = iv.mpf(5) / iv.mpf(2)
        eps_25 = iv.mpf(1) - theta_cert * (R_25 ** 3) / (iv.mpf(9) * iv.pi / iv.mpf(2))
        fac_25 = iv.mpf(2) - iv.pi / R_25

        assert to_mpf(R_new_cert.a) > mp.mpf("3.5851")
        assert to_mpf(eps_25.a) >= mp.mpf("0.660920")

        print(f"  Exterior bounds: [0,1] <= {ceil_fixed_str(bound_0_1, 6)}, [10,inf) <= 0.133")
        print(
            f"  Certified on [1,10]: {floor_fixed_str(best_lb, 8)} <= Theta_{{1/2,1,1}} "
            f"<= {ceil_fixed_str(cert_ub, 8)} < 0.306792"
        )
        print(
            f"  Interval evaluations: {total_evals} total "
            f"({subinterval_evals} subintervals + {midpoint_evals} midpoints)"
        )
        print(f"  R_new*(1/2)    >= {floor_fixed_str(R_new_cert.a, 4)}  (paper: > 3.5851)")
        print(f"  eps_{{1/2}}(2.5)>= {floor_fixed_str(eps_25.a, 6)} (paper: >= 0.660920)")

        certified_targets_R25 = {
            1: ("2.88800", mp.mpf("2.88800")),
            2: ("4.68340", mp.mpf("4.68340")),
            3: ("6.55280", mp.mpf("6.55280")),
        }
        for k in (1, 2, 3):
            t1 = iv_w_kj(k, 1)
            t2 = iv_w_kj(k, 2) / iv.mpf(2)
            Ck = iv.mpf([min(t1.a, t2.a), min(t1.b, t2.b)])
            delta_k = iv.mpf(3) * Ck * fac_25 * eps_25
            Q_k = iv.mpf(2 * k + 1)
            c1_ub = Q_k * (iv.mpf(1) - delta_k)
            target_str, target_val = certified_targets_R25[k]
            assert to_mpf(c1_ub.b) <= target_val, (
                f"Remark A.5 bound failed for k={k}: {c1_ub.b} > {target_val}"
            )
            print(
                f"  k={k}: delta >= {floor_fixed_str(delta_k.a, 6)}  =>  "
                f"c1*(1/2,{k}) <= {ceil_fixed_str(c1_ub.b, 5)} "
                f"(certified ub: {ceil_fixed_str(c1_ub.b, 8)}; target: <= {target_str})"
            )


# =============================================================================
# 6. Figures 1-3 (Section 9) exported in PDF, PNG (300 dpi), and EPS
# =============================================================================

def save_all_formats(fig, out_dir: str, basename: str) -> None:
    """Save figure in PDF, PNG (300 dpi), and EPS formats cleanly (no transparency)."""
    os.makedirs(out_dir, exist_ok=True)
    for ext in FIGURE_FORMATS:
        path = os.path.join(out_dir, f"{basename}.{ext}")
        fig.savefig(path, format=ext, dpi=300, bbox_inches="tight")
        print(f"Saved {path}")


def generate_figure1(table1_res: dict, out_dir: str) -> None:
    """Figure 1 (fig1_riesz_thorin_all_k): Sampled Riesz-Thorin estimates at alpha = 1/2."""
    inv_p_left = np.linspace(0.0, 0.5, 250)
    inv_p_right = np.linspace(0.5, 1.0, 250)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = {1: "#1f77b4", 2: "#d62728", 3: "#2ca02c"}
    light_colors = {1: "#7fb3d5", 2: "#e68a8a", 3: "#82c982"}

    for k in (1, 2, 3):
        Q = table1_res[(0.5, k)]["Q"]
        S = table1_res[(0.5, k)]["S"]
        rt_left = (S ** (2.0 * inv_p_left)) * (Q ** (1.0 - 2.0 * inv_p_left))
        rt_right = (Q ** (2.0 * inv_p_right - 1.0)) * (S ** (2.0 - 2.0 * inv_p_right))
        inv_p = np.concatenate([inv_p_left, inv_p_right])
        rt = np.concatenate([rt_left, rt_right])

        label = rf"$k={k}$ ($Q_{{1/2,{k}}}={int(round(Q))}$, $S_{{1/2,{k}}}\approx {S:.3f}$)"
        ax.plot(inv_p, rt, color=colors[k], lw=2.0, label=label)
        ax.axhline(Q, color=light_colors[k], ls="--", lw=1.0)
        ax.scatter([0.5], [S], color=colors[k], marker="s", s=45, zorder=5)

    ax.scatter(
        [0.5],
        [1.0],
        color="black",
        marker="*",
        s=130,
        zorder=6,
        label=r"Exact $c_2^*(1/2,k) = 1$",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.5, 7.5)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([r"$0\ (p=\infty)$", r"$1/4$", r"$1/2\ (p=2)$", r"$3/4$", r"$1\ (p=1)$"])
    ax.set_xlabel(r"Inverse exponent $1/p$")
    ax.set_ylabel(r"Sampled Riesz--Thorin estimate for $c_p^*(1/2,k)$")
    ax.set_title(r"Sampled Riesz--Thorin Estimates for $\mathcal{B}_{1/2}^k$ ($d=3$, $k \in \{1,2,3\}$)")
    ax.grid(True, ls=":", color="#cccccc")
    ax.legend(loc="upper center", fontsize=8.5, frameon=True, facecolor="white", framealpha=1.0)
    fig.tight_layout()

    save_all_formats(fig, out_dir, "fig1_riesz_thorin_all_k")
    plt.close(fig)


def generate_figure2(out_dir: str) -> None:
    """Figure 2 (fig2_quantitative_eta_alpha): Optimized overlap factor eta*_{alpha,1,1}(R)."""
    alphas = np.concatenate([
        np.linspace(-0.495, 0.49, 120),
        np.array([0.5]),
        np.linspace(0.51, 2.5, 160),
    ])

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    styles = [(2, "#1f77b4", r"$R = 2\pi$"), (4, "#ff7f0e", r"$R = 4\pi$"), (8, "#2ca02c", r"$R = 8\pi$")]

    for mult, col, lbl in styles:
        R = mult * math.pi
        vals = [eta_star_11(float(a), R) for a in alphas]
        ax.plot(alphas, vals, color=col, lw=2.0, label=lbl)

    ax.axvline(0.5, color="#888888", ls="--", lw=1.2)
    ax.annotate(
        "Peak at\n" + r"$\alpha = 1/2\ (d=3)$",
        xy=(0.5, eta_star_11(0.5, 8.0 * math.pi)),
        xytext=(0.82, 0.085),
        arrowprops=dict(arrowstyle="->", color="#666666"),
        fontsize=9,
    )

    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.0, 0.105)
    ax.set_xlabel(r"Bessel order $\alpha > -1/2$")
    ax.set_ylabel(r"Optimized overlap constant $\eta_{\alpha,1,1}^*(R)$")
    ax.set_title(r"Two-Shift Geometric Overlap Factor $\eta_{\alpha,1,1}^*(R) = \sup_a \eta_{\alpha,1,1}(R,a)$")
    ax.grid(True, ls=":", color="#cccccc")
    ax.legend(loc="upper right", fontsize=9, frameon=True, facecolor="white", framealpha=1.0)
    fig.tight_layout()

    save_all_formats(fig, out_dir, "fig2_quantitative_eta_alpha")
    plt.close(fig)


def _sinc_jet(u: np.ndarray) -> list[np.ndarray]:
    """Exact derivatives 0..4 of s(u) = sin(u)/u."""
    small = np.abs(u) < 1e-2
    s0 = np.empty_like(u)
    s1 = np.empty_like(u)
    s2 = np.empty_like(u)
    s3 = np.empty_like(u)
    s4 = np.empty_like(u)

    if np.any(small):
        us = u[small]
        u2 = us * us
        s0[small] = 1.0 - u2 / 6.0 + (u2**2) / 120.0 - (u2**3) / 5040.0 + (u2**4) / 362880.0
        s1[small] = us * (-1.0 / 3.0 + u2 / 30.0 - (u2**2) / 840.0 + (u2**3) / 45360.0)
        s2[small] = -1.0 / 3.0 + u2 / 10.0 - (u2**2) / 168.0 + (u2**3) / 6480.0 - (u2**4) / 443520.0
        s3[small] = us * (1.0 / 5.0 - u2 / 42.0 + (u2**2) / 1080.0 - (u2**3) / 55440.0)
        s4[small] = 1.0 / 5.0 - u2 / 14.0 + (u2**2) / 216.0 - (u2**3) / 7920.0 + (u2**4) / 524160.0

    if np.any(~small):
        ul = u[~small]
        su = np.sin(ul)
        cu = np.cos(ul)
        r0 = su / ul
        r1 = (cu - r0) / ul
        r2 = (-su - 2.0 * r1) / ul
        r3 = (-cu - 3.0 * r2) / ul
        r4 = (su - 4.0 * r3) / ul
        s0[~small], s1[~small], s2[~small], s3[~small], s4[~small] = r0, r1, r2, r3, r4

    return [s0, s1, s2, s3, s4]


def _jet_mul(u: list[np.ndarray], v: list[np.ndarray]) -> list[np.ndarray]:
    """Product rule for 4-jets (derivatives 0..4)."""
    return [
        u[0] * v[0],
        u[1] * v[0] + u[0] * v[1],
        u[2] * v[0] + 2.0 * u[1] * v[1] + u[0] * v[2],
        u[3] * v[0] + 3.0 * u[2] * v[1] + 3.0 * u[1] * v[2] + u[0] * v[3],
        u[4] * v[0] + 4.0 * u[3] * v[1] + 6.0 * u[2] * v[2] + 4.0 * u[1] * v[3] + u[0] * v[4],
    ]


def eval_test_family_314(t: np.ndarray, delta: float, N: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact evaluation of f_delta, B_{1/2} f_delta, and B_{1/2}^2 f_delta."""
    a = delta / N
    sj = _sinc_jet(a * t)
    S_jet = [sj[m] * (a ** m) for m in range(5)]

    P_jet = S_jet
    for _ in range(N - 1):
        P_jet = _jet_mul(P_jet, S_jet)

    w = 1.0 - delta
    cw = np.cos(w * t)
    sw = np.sin(w * t)
    C_jet = [cw, -w * sw, -(w**2) * cw, (w**3) * sw, (w**4) * cw]

    f_jet = _jet_mul(C_jet, P_jet)
    f = f_jet[0]
    B1_f = f_jet[2] + (2.0 / t) * f_jet[1]
    B2_f = f_jet[4] + (4.0 / t) * f_jet[3]
    return f, B1_f, B2_f


def weighted_lp_norm_safe(values: np.ndarray, t: np.ndarray, p: float) -> float:
    """Overflow- and underflow-safe weighted L^p_{1/2} norm via log-sum-exp composite trapezoid."""
    abs_v = np.abs(values)
    if float(np.max(abs_v)) == 0.0:
        return 0.0
    dt = np.diff(t)
    w = np.empty_like(t)
    w[0] = 0.5 * dt[0]
    w[-1] = 0.5 * dt[-1]
    w[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    mu_w = w * (t ** 2)
    mask = abs_v > 0.0
    log_terms = np.log(mu_w[mask]) + p * np.log(abs_v[mask])
    m = float(np.max(log_terms))
    log_int = m + math.log(float(np.sum(np.exp(log_terms - m))))
    return math.exp(log_int / p)


def generate_figure3(out_dir: str, ref_position: str = "above") -> None:
    """Figure 3 (fig3_limit_p_to_infinity): Approach to c_inf^*(1/2, k) = Q_{1/2,k}."""
    N = 4
    p_list = [2 ** m for m in range(1, 15)]  # 2, 4, ..., 16384
    deltas = [0.20, 0.08, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 3e-5]

    R_vals = {1: {d: [] for d in deltas}, 2: {d: [] for d in deltas}}
    t_zone1 = np.linspace(1e-4, 15.0, 15000)

    print("\nComputing Figure 3 test family (3.14) across p in {2..16384}...")
    for p in p_list:
        for d in deltas:
            T_max = min(15.0 * N / d, max(400.0, 2.0 * math.sqrt(450.0 * N / p) / d))
            n2 = min(120000, max(15000, int(round((T_max - 15.0) * 10.0))))
            t_zone2 = np.linspace(15.0, T_max, n2 + 1)[1:]
            t = np.concatenate([t_zone1, t_zone2])

            f, B1_f, B2_f = eval_test_family_314(t, d, N=N)
            nf = weighted_lp_norm_safe(f, t, p)
            nB1 = weighted_lp_norm_safe(B1_f, t, p)
            nB2 = weighted_lp_norm_safe(B2_f, t, p)
            R_vals[1][d].append(nB1 / nf)
            R_vals[2][d].append(nB2 / nf)

    p_arr = np.array(p_list, dtype=np.float64)
    env1 = np.array([max(R_vals[1][d][i] for d in deltas) for i in range(len(p_list))])
    env2 = np.array([max(R_vals[2][d][i] for d in deltas) for i in range(len(p_list))])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    ax1.semilogx(p_arr, env1, "o-", color="#1f77b4", lw=2.0, ms=4, label=r"$k=1:\ \max_\delta R_p(\delta)$")
    ax1.semilogx(p_arr, R_vals[1][0.03], "--", color="#6baed6", lw=1.3, label=r"$k=1:\ \delta=0.03$")
    ax1.axhline(3.0, color="#1f77b4", ls=":", lw=1.2, label=r"$Q_{1/2,1} = 3$")

    ax1.semilogx(p_arr, env2, "s-", color="#d62728", lw=2.0, ms=4, label=r"$k=2:\ \max_\delta R_p(\delta)$")
    ax1.semilogx(p_arr, R_vals[2][0.03], "--", color="#fb6a4a", lw=1.3, label=r"$k=2:\ \delta=0.03$")
    ax1.axhline(5.0, color="#d62728", ls=":", lw=1.2, label=r"$Q_{1/2,2} = 5$")

    ax1.set_xlabel(r"Exponent $p$")
    ax1.set_ylabel(r"Rayleigh quotient $R_p(\delta)$")
    ax1.set_title(r"Approach to $c_\infty^*(1/2,k) = Q_{1/2,k}$ ($N=4$)")
    ax1.grid(True, which="both", ls=":", color="#cccccc")
    ax1.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=1.0)

    mask = p_arr >= 16
    p_hi = p_arr[mask]
    gap1 = 3.0 - env1[mask]
    gap2 = 5.0 - env2[mask]
    ref_raw = np.log(p_hi) / p_hi

    if ref_position == "above":
        ref_curve = ref_raw * (gap2[0] / ref_raw[0]) * 1.4
    elif ref_position == "below":
        ref_curve = ref_raw * (gap1[0] / ref_raw[0]) * 0.6
    else:
        ref_curve = ref_raw * (gap1[0] / ref_raw[0]) * 1.4

    ax2.loglog(p_hi, gap1, "o-", color="#1f77b4", lw=2.0, ms=4, label=r"$Q_{1/2,1} - \max_\delta R_p(\delta)$")
    ax2.loglog(p_hi, gap2, "s-", color="#d62728", lw=2.0, ms=4, label=r"$Q_{1/2,2} - \max_\delta R_p(\delta)$")
    ax2.loglog(p_hi, ref_curve, "k--", lw=1.3, label=r"Reference $O(p^{-1}\log p)$")

    ax2.set_xlabel(r"Exponent $p$")
    ax2.set_ylabel(r"Endpoint gap $Q_{1/2,k} - \max_\delta R_p(\delta)$")
    ax2.set_title(r"Rate of Approach to $Q_{1/2,k}$ at Large $p$")
    ax2.grid(True, which="both", ls=":", color="#cccccc")
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", framealpha=1.0)

    fig.tight_layout()
    save_all_formats(fig, out_dir, "fig3_limit_p_to_infinity")
    plt.close(fig)


# =============================================================================
# 7. Archive bundling & Google Colab download helper
# =============================================================================

def bundle_outputs(
    out_dir: str = "numerics_output",
    zip_name: str = "numerics_output.zip",
    exts: tuple[str, ...] = (".pdf", ".png", ".eps", ".txt"),
    filenames: list[str] | None = None,
) -> str:
    """Create a ZIP archive containing generated figures and verification logs."""
    if not os.path.isdir(out_dir):
        raise FileNotFoundError(f"Directory '{out_dir}' not found.")

    if filenames is not None:
        file_list = sorted(f for f in filenames if os.path.isfile(os.path.join(out_dir, f)))
    else:
        file_list = sorted(f for f in os.listdir(out_dir) if f.endswith(exts))

    if not file_list:
        raise FileNotFoundError(f"No output files found in '{out_dir}'.")

    with zipfile.ZipFile(zip_name, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in file_list:
            zf.write(os.path.join(out_dir, fname), arcname=fname)

    print(f"\nCreated archive '{zip_name}' ({len(file_list)} files):")
    for fname in file_list:
        print(f"  - {fname}")
    return zip_name


def download_in_colab(zip_name: str = "numerics_output.zip") -> None:
    """Trigger browser download automatically when running in Google Colab."""
    try:
        from google.colab import files
        files.download(zip_name)
    except ImportError:
        print(f"(Not running inside Google Colab; archive saved locally at '{zip_name}'.)")


# =============================================================================
# 8. Command-line interface & main entry point
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce numerical checks, 40-digit interval certifications, "
            "Tables 1-3, and Figures 1-3 for Higher-Order Fourier-Bessel "
            "Bernstein Inequalities."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="numerics_output",
        help="Output directory for figures and verification log (default: numerics_output)",
    )
    parser.add_argument(
        "--zip-name",
        type=str,
        default="numerics_output.zip",
        help="Name of the ZIP archive (default: numerics_output.zip)",
    )
    parser.add_argument(
        "--ref-position",
        type=str,
        choices=("above", "below", "between"),
        default="above",
        help="Position of the heuristic reference curve in Figure 3 (default: above)",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Do not generate Figures 1-3 or the ZIP archive",
    )
    parser.add_argument(
        "--skip-table1",
        action="store_true",
        help="Skip the initial Table 1 sampling computation",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not trigger the automatic Google Colab download",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, LOG_FILENAME)
    init_reproducibility_log(log_path)

    table1_res = None

    with log_section(log_path):
        verify_theoretical_identities()
        verify_analytical_remarks()

        if not args.skip_table1:
            table1_res = compute_table1()

        compute_table2()

        certify_prop_A1_and_remark_A2()
        certify_table3()
        certify_corollary_A4_and_remark_A5()

        if not args.skip_figures:
            if table1_res is None:
                table1_res = {}
                for k in (1, 2, 3):
                    Q = Q_ak(0.5, k)
                    S, err = sample_S_ak(0.5, k)
                    table1_res[(0.5, k)] = {"Q": Q, "S": S, "err": err}

            generate_figure1(table1_res, args.out_dir)
            generate_figure2(args.out_dir)
            generate_figure3(args.out_dir, ref_position=args.ref_position)

        elapsed = time.perf_counter() - t0
        print(f"\nTotal runtime: {elapsed:.2f} s")

    if not args.skip_figures:
        expected_files = [
            f"{base}.{ext}" for base in FIGURE_BASENAMES for ext in FIGURE_FORMATS
        ] + [LOG_FILENAME]
        zip_path = bundle_outputs(
            out_dir=args.out_dir,
            zip_name=args.zip_name,
            filenames=expected_files,
        )
        if not args.no_download:
            download_in_colab(zip_path)


if __name__ == "__main__":
    main()