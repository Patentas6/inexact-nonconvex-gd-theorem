# Exact Worst-Case Convergence & Optimal Learning Rates for Relatively Inexact Weakly Convex Gradient Descent

*Author:* Nikolas Panayiotou (Independent researcher)

Worst-case performance estimation theory (exact and unimprovable for all $N \ge 1$ in dimension $m \ge 2$ on all $\rho = L$ and all 26 `Phase A` / `Phase B-collision` grid points; rigorous 1-step-derived upper bound on the 4 `Phase B-interior` points) for **Relatively Inexact Gradient Descent** over the entire two-parameter class of $L$-smooth, $\rho$-weakly convex functions $f \in \mathcal{F}_{-\rho, L}(\mathbb{R}^m)$ with relative gradient noise $\|\tilde{g}_k - \nabla f(x_k)\| \le \varepsilon \|\nabla f(x_k)\|$, across all $(\rho, \varepsilon) \in [0, L] \times [0, 1)$.

- **Typeset Paper (PDF):** [`inexact_gd_theorems.pdf`](inexact_gd_theorems.pdf) (source: [`inexact_gd_theorems.tex`](inexact_gd_theorems.tex))
- **Unified Proof Document:** [`UNIFIED_THEOREM_PROOF.md`](UNIFIED_THEOREM_PROOF.md)
- **Nonconvex Base Theorem ($\rho = L$):** [`THEOREM_PROOF.md`](THEOREM_PROOF.md)
- **Machine-Checked Verifiers:** [`verify_theorem.py`](verify_theorem.py) and [`verify_unified_theorem.py`](verify_unified_theorem.py)

---

## Plain-English Summary

In quantized neural network training (FP8, FP4/INT4, Top-$k$ gradient compression, low-precision communication), optimizer steps use slightly rounded gradients with relative error at most $\varepsilon$. Textbook gradient descent analysis assumes a conservative step-size ceiling near $\gamma = 1/L$ (normalized $h = \gamma L = 1$) with descent factor $\frac{1 - \varepsilon^2}{2}$.

I prove the **exact worst-case tight constant** across both gradient error $\varepsilon \in [0, 1)$ and weak convexity $\rho \in [0, L]$, bridging exact weakly convex GD ($\varepsilon = 0$, Rotaru–Glineur–Patrinos `arXiv:2406.17506`, Jan 2026) and inexact convex GD ($\rho = 0$, Vernimmen–Glineur `arXiv:2506.17145`, Sept 2025; Zhao `arXiv:2610.00156`, Sept 2026):

- **All-$N$ Tightness (`Upper == Lower`, $m \ge 2$):** An explicit 2D period-2 zigzag construction and global $C^{1,1}$ extension $f_{\text{ext}}(x) \ge f_*$ prove that no sharper worst-case bound can ever exist on all $\rho = L$ ($h \le h_{\text{III}}(\varepsilon)$) and on all 26 `Phase A` / `Phase B-collision` grid points. On the 4 `Phase B-interior` points ($\rho = 0, \varepsilon \in (0, 0.25]$), the 1-step $r_0 > 1$ minimum yields a rigorous valid upper bound (not claimed all-$N$ tight because the $r_0 > 1$ drop is not repeatable per step).
- **Exact Cubic Optimal Learning Rate ($\rho = L$):** The normalized optimal learning rate $h^*(\varepsilon)$ (physical stepsize $h^*(\varepsilon)/L$) follows a closed-form root of $P_\varepsilon(t) = \varepsilon t^3 - 2\sqrt{1-\varepsilon^2}t^2 - 2\varepsilon t + \sqrt{1-\varepsilon^2} = 0$, proving $h^*(\varepsilon) > 1$ strictly for every $\varepsilon \in [0, 1)$.
- **Exact Improvement Over Textbook Bounds:** **1.5396×** at exact FP32 ($\rho = L$, $h^* = 2/\sqrt{3}$), **1.4755×** at FP8 E4M3 ($\varepsilon = 2^{-4}$), **1.3210×** at FP4/INT4 ($\varepsilon = 0.25$), and up to **3.0000×** in smooth near-convex basins ($\rho = 0, \varepsilon = 0$, $h^* = 3/2$).

---

## Selected Verified Table ($\rho/L \in \{1.00, 0.50, 0.25, 0.00\}$)

Full 30-point table (60-digit checks for $\rho=L$ in [`theorem_results.json`](theorem_results.json); full $(\rho, \varepsilon)$ grid in [`unified_results.json`](unified_results.json)):

| $\rho/L$ | Regime | $\varepsilon$ | Optimal $h^*(\varepsilon,\rho)$ | Exact $\Delta^*_{\text{opt}}$ | Textbook $\frac{1-\varepsilon^2}{2}$ | Exact Speedup |
|---:|---|---:|---:|---:|---:|---:|
| `1.00` | FP32 | `0.000000` | `1.15470` | `0.76980` | `0.50000` | **1.5396×** |
| `1.00` | FP8 E4M3 | `0.062500` | `1.13080` | `0.73485` | `0.49805` | **1.4755×** |
| `1.00` | FP4/INT4 | `0.250000` | `1.07539` | `0.61921` | `0.46875` | **1.3210×** |
| `0.50` | FP32 | `0.000000` | `1.25889` | `0.89497` | `0.50000` | **1.7899×** |
| `0.25` | FP32 | `0.000000` | `1.37824` | `1.03958` | `0.50000` | **2.0792×** |
| `0.00` | FP8 E4M3 | `0.062500` | `1.42761` | `1.33333` | `0.49805` | **2.6771×** *(1-step UB)* |
| `0.00` | FP32 | `0.000000` | `1.50000` | `1.50000` | `0.50000` | **3.0000×** |

---

## Reproducing All Symbolic & Numerical Proofs

```bash
pip install -r requirements.txt
python -u verify_theorem.py
python -u verify_unified_theorem.py
```

Both scripts run `SymPy` symbolic identities, high-precision `mpmath` (60 digits in `verify_theorem.py`) calculations, global $r_0 \ge 1$ minimax verification, and $N=20$ explicit 2D zigzag lower-bound witness checks (exiting `0` iff all assertions pass).

---

## Transparency / AI Disclosure

Derivations, symbolic verification harnesses (`SymPy` / `mpmath`), and documentation in this repository were developed with AI assistance and verified end-to-end by deterministic symbolic and high-precision numerical checkers.
