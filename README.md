# Higher-Order Fourier–Bessel Bernstein Inequalities: Reproducibility Code

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amaraammari-gama/higher-order-bessel-bernstein/blob/main/Higher_order_Taylor_Bessel_kernels_reproduce_results.ipynb)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--3959--2430-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0009-3959-2430)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25641304.svg)](https://doi.org/10.5281/zenodo.25641305)

Supplementary code for the manuscript:

> **Amara Ammari**, *Higher-Order Fourier–Bessel Bernstein Inequalities: Positive Riesz–Boas Representations and Strict $L^1$ Improvement*  
> Research Laboratory GAMA (LR21ES10), Faculty of Sciences of Bizerte, University of Carthage, Tunisia  
> ORCID: [0009-0009-3959-2430](https://orcid.org/0009-0009-3959-2430) · Contact: `amara.ammari@fsb.ucar.tn`

This repository contains a self-contained Python implementation for numerical checks, illustrative computations, and selected interval-arithmetic certifications associated with the manuscript.

---

## 1. Mathematical status and scope of the computations

All mathematical results stated in the manuscript are established by analytic arguments in the paper. The Python program is supplementary: it is **not used as a proof** of the theorems, propositions, lemmas, or corollaries.

The program has three distinct roles, which should not be confused.

### 1.1. Numerical consistency checks

The script performs the following checks:

- **Lemma 3.1 (Riesz–Boas weights):** compares the closed formula for $w_{k,j}$ with direct numerical integration for selected values of $k$ and $j$; checks positivity over a finite range of indices; and evaluates the unit-mass and alternating-sum identities using high-precision arithmetic.
- **Theorems 3.2 and 3.4, and Proposition 6.3 (spectral identity):** checks the identity

  $$M_{\alpha,k}(\lambda) = (-\lambda^2)^k, \qquad 0 \le \lambda \le 1,$$

  using a truncated series and a finite grid of spectral parameters. This is a numerical consistency check, not an interval proof of the identity.
- **Remark 4.4 and Proposition 4.6:** evaluates the large-$R$ overlap limits at $\alpha=1/2$ for $k=1,\dots,6$ and checks the limiting overlap ceiling $\beta_{\mathrm{far}}$ and $3(1-\beta_{\mathrm{far}})$ at $(\alpha,k)=(1/2,1)$.
- **Proposition 6.6:** compares the truncated multiplier with the exact closed formula in the case $(\alpha,k)=(1/2,1)$ and checks the corresponding exact norm formula numerically.
- **Proposition A.1 and Corollary A.4:** checks selected constants and algebraic identities used in the analytic arguments.

### 1.2. Certified interval-arithmetic bounds

Selected numerical inequalities are certified using `mpmath.iv` with 40-digit outward-rounded interval arithmetic. These computations include:

- **Proposition A.1:** interval enclosures for the positivity check involving $F'(1)$ and for the threshold $\alpha_*$ defined by $R_*(\alpha_*)=\pi$.
- **Remark A.2:** interval verification of the elementary witness $(\alpha,k,R)=(1/2,1,2)$.
- **Table 3 (Appendix A.1):** certified lower bounds for $\varepsilon_{\alpha,\mathrm{lb}}(R)$, $\eta_{\alpha,k,1}(R,a)$, and $\delta_{\alpha,k}$ at the displayed rational witnesses, for $\alpha\in\{2,3,5\}$ and $k\in\{1,2,3\}$.
- **Corollary A.4:** interval checks of the constants used with the analytic estimate $\Theta_{1/2,1,1}\le 2/\sqrt{31}$ and $R=2.4$. The resulting analytic bounds are

  $$c_1^*(1/2,1)\le 2.89781, \qquad c_1^*(1/2,2)\le 4.71112, \qquad c_1^*(1/2,3)\le 6.59196.$$

- **Remark A.5 (Appendix A.2):** adaptive dyadic branch-and-bound on $[1,10]$, combined with the analytic estimates on the complementary intervals, certifies

  $$\Theta_{1/2,1,1} < 0.306792.$$

  With $R=2.5$, this gives the sharper certified bounds

  $$c_1^*(1/2,1)\le 2.88800, \qquad c_1^*(1/2,2)\le 4.68340, \qquad c_1^*(1/2,3)\le 6.55280.$$

The analytic estimates in Corollary A.4 and the interval-certified sharpening in Remark A.5 are different results and use different radii. The two sets of bounds are therefore reported separately.

### 1.3. Illustrative numerical evaluations

The script also produces numerical tables and figures. These are illustrations and are not used in the proofs.

- **Table 1 and Figure 1:** sampled evaluations of $S_{\alpha,k}$ using a truncated series with $N=400{,}000$ and a grid of 4001 points on $[0,8]$, together with the corresponding Riesz–Thorin curves. The displayed values of $S_{\alpha,k}$ are sampled numerical values; they are **not certified global suprema**. The truncation estimate printed by the program controls the series tail, but it does not remove the finite-grid limitation.
- **Table 2 and Figure 2:** numerical optimization of the two-shift overlap factor $\eta_{\alpha,1,1}^*(R)$ for $R\in\{2\pi,4\pi,8\pi\}$, using scalar optimization. These plots are illustrative, not interval-certified optimization results.
- **Figure 3:** numerical Rayleigh quotients

  $$R_p(\delta) = \frac{\Vert{}\mathcal{B}_{1/2}^k f_\delta\Vert{}_{p,1/2}}{\Vert{}f_\delta\Vert{}_{p,1/2}},$$

  for $k\in\{1,2\}$, $N=4$, $p=2,4,\ldots,16384$, and a finite list of values of $\delta$ down to $3\times 10^{-5}$. The figure displays the maximum over this finite $\delta$-grid for each sampled $p$. The reference curve labelled $O(p^{-1}\log p)$ is a rescaled heuristic guide; it does **not** establish an asymptotic rate.
- **Remark 8.4:** composite-trapezoidal quadrature checks for the ratio associated with Gorbachev's nonnegative extremal

  $$f_{1/2}(t) = t^2 j_{5/2}(t/2)^2,$$

  using mesh size $\Delta t=0.02$ and finite integration cutoffs $T\in\{1000,5000,20000\}$. This is a numerical quadrature check, not an analytic proof.

---

## 2. Repository contents

- `higher_order_taylor_bessel_kernels_reproduce_results.py` — standalone Python script.
- `Higher_order_Taylor_Bessel_kernels_reproduce_results.ipynb` — synchronized Jupyter/Google Colab notebook.
- `README.md` — this file.
- `CITATION.cff` — structured citation metadata.
- `LICENSE` — MIT License.

---

## 3. Requirements

The script is intended for **Python 3.10–3.13**. It uses the following third-party packages:

- `numpy`
- `scipy`
- `matplotlib`
- `mpmath`

Install the dependencies with:

```bash
python -m pip install --upgrade pip
python -m pip install numpy scipy matplotlib mpmath
```

The remaining imports (`argparse`, `contextlib`, `heapq`, `math`, `os`, `sys`, `time`, and `zipfile`) belong to the Python standard library.

---

## 4. Running the program

From the repository root, run:

```bash
python higher_order_taylor_bessel_kernels_reproduce_results.py
```

By default, the program:

1. initializes `numerics_output/reproducibility_log.txt` with the Python and package versions and mirrors all terminal output to this UTF-8 log file;
2. runs the theoretical-identity and analytical-remark consistency checks;
3. computes Table 1 and Table 2 and prints their numerical values to the terminal (and to the log file);
4. runs the interval-arithmetic certifications for Proposition A.1, Remark A.2, Table 3, Corollary A.4, and Remark A.5;
5. generates Figures 1–3 in PDF, PNG (300 dpi), and EPS formats inside `numerics_output/`;
6. bundles the nine figure files and `reproducibility_log.txt` into `numerics_output.zip`;
7. attempts to trigger a browser download of the ZIP archive when run in Google Colab.

The tables are printed to the terminal and recorded in `reproducibility_log.txt`; the script does not export separate CSV files.

### Optional command-line arguments

```text
--out-dir DIRECTORY       Output directory for figures and verification log
                          (default: numerics_output)
--zip-name FILENAME       Name of the ZIP archive (default: numerics_output.zip)
--ref-position POSITION   Position of the heuristic reference curve in Figure 3:
                          above, below, or between (default: above)
--skip-figures            Do not generate Figures 1–3 or the ZIP archive
                          (reproducibility_log.txt is still written to --out-dir)
--skip-table1             Skip the initial Table 1 sampling computation
--no-download             Do not trigger the automatic Google Colab download
```

Examples:

```bash
# Run the checks and certifications without generating figures
python higher_order_taylor_bessel_kernels_reproduce_results.py --skip-figures

# Use a custom output directory and ZIP filename
python higher_order_taylor_bessel_kernels_reproduce_results.py \
  --out-dir results --zip-name results_figures.zip

# Place the heuristic reference curve below the numerical curves in Figure 3
python higher_order_taylor_bessel_kernels_reproduce_results.py --ref-position below

# Run without the automatic Colab download attempt
python higher_order_taylor_bessel_kernels_reproduce_results.py --no-download
```

**Note on `--skip-table1`:** this option skips the initial computation of the full Table 1. If figure generation remains enabled, the program still computes the sampled values for $\alpha=1/2$ and $k=1,2,3$ that are needed to draw Figure 1.

In a Jupyter notebook or Google Colab, the script can also be run from a cell. The automatic download is attempted only when the `google.colab` package is available.

---

## 5. Generated output

With the default settings, the program generates the following ten files in `numerics_output/`:

- `fig1_riesz_thorin_all_k.pdf`, `.png`, and `.eps`;
- `fig2_quantitative_eta_alpha.pdf`, `.png`, and `.eps`;
- `fig3_limit_p_to_infinity.pdf`, `.png`, and `.eps`;
- `reproducibility_log.txt` (complete verification transcript, environment versions, Tables 1–3, interval certifications, and total runtime).

It then creates `numerics_output.zip`, containing these ten files. No CSV or other tabular-data files are generated by the current script.

---

## 6. Reproducibility and interpretation

The interval-arithmetic routines use outward-rounded interval operations through `mpmath.iv`. The certified statements are the specific enclosures and inequalities listed in Section 1.2; they should not be interpreted as certifying every floating-point calculation or every sampled figure in the program.

In particular:

- a finite grid evaluation of a multiplier is not a proof of its global supremum;
- numerical optimization in Table 2 is not a certified global optimization;
- the finite-$p$ plots in Figure 3 are illustrations of a test family, and the reference curve is heuristic;
- finite-cutoff quadrature in Remark 8.4 is a numerical check only.

The analytic proofs of the manuscript remain independent of these computations.

---

## 7. Citation

When using this code, please cite the associated manuscript and archived software release:

> Amara Ammari, *Higher-Order Fourier–Bessel Bernstein Inequalities: Positive Riesz–Boas Representations and Strict $L^1$ Improvement* (manuscript/preprint details to be added).

> Amara Ammari (2026), *Higher-Order Fourier–Bessel Bernstein Inequalities: Reproducibility Code* (v1.0.1), Zenodo, DOI: [10.5281/zenodo.25641304](https://doi.org/10.5281/zenodo.25641305).
