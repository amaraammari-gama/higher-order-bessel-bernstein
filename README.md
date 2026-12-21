# Higher-Order Fourier--Bessel Bernstein Inequalities: Reproducibility Code

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amaraammarifsb-coder/higher-order-bessel-bernstein/blob/main/reproduce_results.ipynb)

Supplementary code for the manuscript:

> **Amara Ammari**, *Higher-Order Fourier--Bessel Bernstein Inequalities: Positive Riesz--Boas Representations and Strict $L^1$ Improvement*  
> Laboratory GAMA (LR21ES10), Faculty of Sciences of Bizerte, University of Carthage, Tunisia  
> Contact: `amara.ammari@fsb.ucar.tn`

---

## Logical Status of the Computations

All theoretical results in the manuscript---including all theorems, propositions, lemmas, corollaries, the exact constants $Q_{\alpha,k}$, $S_{1/2,1}$ (Proposition 6.5), $\beta_{\mathrm{far}}$ (Proposition 4.5), and the explicit three-dimensional $L^1_{1/2}$ deficits of Corollary A.4---are proved **purely analytically without computer assistance**.

This repository provides a self-contained Python implementation that reproduces:
1. **Certified numerical bounds** via 40-digit outward-rounded interval arithmetic (`mpmath.iv`):
   - **Table 3** (Appendix A.1): certified lower bounds on $\varepsilon_{\alpha,\mathrm{lb}}(R)$, $\eta_{\alpha,k,1}(R,a)$, and $\delta_{\alpha,k}$ for $\alpha \in \{2,3,5\}$ and $k \in \{1,2,3\}$.
   - **Remark A.5** (Appendix A.2): adaptive dyadic branch-and-bound enclosure certifying $\Theta_{1/2,1,1} < 0.306792$ and the sharpened three-dimensional bounds $c_1^*(1/2,1) \le 2.99306$, $c_1^*(1/2,2) \le 4.98037$, and $c_1^*(1/2,3) \le 6.97227$.
2. **Illustrative numerical evaluations** (not used in any proof):
   - **Table 1 & Figure 1**: truncated grid evaluations of $S_{\alpha,k}$ ($N = 400\,000$, $4001$ nodes on $[0,8]$) and global Riesz--Thorin curves.
   - **Table 2 & Figure 2**: optimized two-shift geometric overlap factors $\eta_{\alpha,1,1}^*(R)$ for $R \in \{2\pi, 4\pi, 8\pi\}$.
   - **Figure 3**: convergence of $R_p(\delta) = \|\mathcal{B}_{1/2}^k f_\delta\|_{p,1/2}/\|f_\delta\|_{p,1/2}$ toward $Q_{1/2,k}$ as $p \to \infty$ ($k \in \{1,2\}$, $N = 4$).
   - **Remark 8.3**: composite trapezoidal quadrature check on Gorbachev's nonnegative extremal $f_{1/2}(t) = t^2 j_{5/2}(t/2)^2$.

---

## Repository Contents

- `Higher_order_Taylor_Bessel_kernels_reproduce_results.py` --- standalone Python script reproducing all tables, figures, and interval-arithmetic certifications.
- `Higher_order_Taylor_Bessel_kernels_reproduce_results.ipynb` --- Google Colab / Jupyter notebook version.
- `requirements.txt` --- Python package dependencies.
- `LICENSE` --- MIT License.

*(If you kept a different filename when exporting from Google Colab, update the two filenames above and the Colab badge URL accordingly.)*

---

## Requirements and Usage

Tested with Python 3.10+ and the following packages:

```bash
pip install -r requirements.txt
