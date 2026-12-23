# Grand Unified Theorem: Exact Worst-Case Convergence & Optimal Learning Rates for Relatively Inexact Gradient Descent over Weakly Convex Functions

*Author:* Nikolas Panayiotou (Independent researcher)  
**Verifier:** [verify_unified_theorem.py](verify_unified_theorem.py) (`SymPy` symbolic proofs + dense vectorized global $r_0 \ge 1$ minimax search + $N=20$ 2D zigzag tightness)  
**Machine-Verified Data:** [unified_results.json](unified_results.json)  
**Base Nonconvex Theorem ($\rho = L$):** [THEOREM_PROOF.md](THEOREM_PROOF.md)

---

## 1. Unified Problem & Exact Bridge Between Known Theorems

Let $f \in \mathcal{F}_{-\rho, L}(\mathbb{R}^m)$ be $L$-smooth and $\rho$-weakly convex ($\rho \in [0, L]$), bounded below by $f_* = \inf f > -\infty$:
$$-\rho I \preceq \nabla^2 f(x) \preceq L I \quad (\text{in the sense of } f(x) + \tfrac{\rho}{2}\|x\|^2 \text{ convex and } (L+\rho)\text{-smooth}).$$
At each iteration, relatively inexact gradient descent takes step
$$x_{k+1} = x_k - \frac{h}{L}\tilde{g}_k, \qquad \|\tilde{g}_k - \nabla f(x_k)\| \le \varepsilon \|\nabla f(x_k)\|, \qquad \varepsilon \in [0, 1).$$

- Setting $\varepsilon = 0$ recovers the exact-gradient hypoconvex theorem of Rotaru–Glineur–Patrinos (`arXiv:2406.17506`, Jan 2026), including $h^*(0, 1) = \frac{2}{\sqrt{3}}$ ($\rho = L$) and $h^*(0, 0) = \frac{3}{2}$ ($\rho = 0$).
- Setting $\rho = 0$ extends the convex inexact analysis of Vernimmen–Glineur (`arXiv:2506.17145`, Sept 2025) / Zhao (`arXiv:2610.00156`, Sept 2026) to gradient-norm convergence across all $N \ge 1$.
- Together, my theorem covers the entire two-parameter plane $(\rho, \varepsilon) \in [0, L] \times [0, 1)$.

---

## 2. Symbolic Foundations (Verified in `SymPy` for All $\rho \in [0, 1],\; L=1$)

1. **Unified Square Completion ($I_{0,1}^{(\rho)} \ge 0$):** From Taylor–Hendrickx–Glineur (2017) Theorem 3.10 with $\mu = -\rho, L = 1$ and step displacement $d = x_0 - x_1$:
   $$I_{0,1}^{(\rho)} = (f_0 - f_1) - \left(\langle g_0, d\rangle - \frac{1}{2}\|d\|^2 + \frac{1}{2(1+\rho)}\|g_1 - (g_0 - d)\|^2\right) \ge 0.$$

2. **Unified Feasibility Ball ($I_{0,1}^{(\rho)} + I_{1,0}^{(\rho)} \ge 0$):** Multiplying by $(1 + \rho)$ isolates the exact Euclidean ball bounding $g_1$ around center $m(d) := g_0 - \frac{1-\rho}{2} d$:
   $$\left\|g_1 - \Big(g_0 - \frac{1-\rho}{2} d\Big)\right\| \le \frac{1+\rho}{2}\|d\|.$$

3. **Exact Regime I Formula ($0 < h \le 1$):** For collinear adversarial shrinking ($d = h(1-\varepsilon) g_0$ with $\|g_0\| = \|g_1\| = 1$), exact radial projection yields:
   $$\Delta_{\text{I}}(h, \varepsilon, \rho) = h(1-\varepsilon) - \frac{\rho}{2(1+\rho)} h^2 (1-\varepsilon)^2.$$
   Note that at $\rho = 0$ (convex) the quadratic penalty vanishes completely ($\Delta_{\text{I}}(h, \varepsilon, 0) = h(1-\varepsilon)$), whereas at $\rho = 1$ (arbitrary smooth nonconvex) it recovers $h(1-\varepsilon) - \frac{1}{4}h^2(1-\varepsilon)^2$.

4. **Exact $N$-Step Tightness & Global $C^{1,1}$ Lower-Bounded Witness:**
   With $h_i = f_i + \frac{\rho}{2}\|x_i\|^2$, $q_i = g_i + \rho x_i$, $\phi_i^*(y) = -h_i + \langle y, x_i\rangle + \frac{1}{2(1+\rho)}\|y - q_i\|^2$, and $\psi(y) = \max_i \phi_i^*(y)$, the extended function $f_{\text{ext}}(x) := \psi^*(x) - \frac{\rho}{2}\|x\|^2 \in \mathcal{F}_{-\rho, 1}(\mathbb{R}^2)$ satisfies **both**:
   - Exact interpolation ($f_{\text{ext}}(x_k) = f_k,\; \nabla f_{\text{ext}}(x_k) = g_k$) via $\phi_m^*(q_m) - \phi_i^*(q_m) \equiv I_{i, m}^{(\rho)} \ge 0$, and
   - Global lower boundedness $f_{\text{ext}}(x) \ge f_*$ everywhere on $\mathbb{R}^2$ via Jensen's inequality on $\frac{\rho}{2}\|z\|^2 \ge \frac{\rho}{2}\|\sum \theta_i z_i\|^2$ for every $\rho \in [0, 1]$.

   Consequently, for every horizon $N \ge 1$, every dimension $m \ge 2$, and every $(h, \varepsilon, \rho)$ where the 1-step worst case is attained at $r_0 = 1$ (all **26** `Phase A` and `Phase B-collision` entries below):
   $$\min_{0 \le k \le N} \|\nabla f(x_k)\|^2 \le \frac{L\big(f(x_0) - f_*\big)}{N\,\Delta^*(h, \varepsilon, \rho) + \tfrac{1}{2}}$$
   is **exact and unimprovable** (`Upper Bound == Lower Bound` via period-2 2D zigzag witness, verified to machine zero $\sim 10^{-15}$). For the **4** `Phase B-interior` entries at $\rho = 0$ with $\varepsilon \in (0, 0.25]$, the inequality remains a **rigorous valid upper bound** derived from the 1-step minimum $\Delta^*(r_0 > 1) < \Delta^*(r_0 = 1)$, but is not claimed tight for all $N$ because a single $r_0 > 1$ step is not directly repeatable per iteration (the 2D $r_0 = 1$ zigzag drops slightly faster per step than $\Delta^*(r_0 > 1)$).

---

## 3. Three Global Optimality Phases & Complete 30-Point $(\rho, \varepsilon)$ Lookup Table

As weak convexity $\rho$ decreases or quantization noise $\varepsilon$ changes, the minimax-optimal normalized learning rate $h^*(\varepsilon, \rho) = \arg\max_h \min_{r_0 \ge 1, e_0, g_1} \Delta$ (actual stepsize $h^*/L$) exhibits three cleanly separated cases:
- **Phase A (Interior $r_0 = 1$ Saddle):** Smooth peak inside the unit-gradient boundary ($r_0 = 1$ optimal at and strictly above $h^*$). All-$N$ zigzag exact ($m \ge 2$).
- **Phase B-collision ($r_0 = 1$ / $r_0 > 1$ Intersection):** Optimal $h^*$ sits at the exact collision between the $r_0 = 1$ zigzag branch and the $r_0 > 1$ branch (at $\rho = 0.10, \varepsilon = 0$ and $\rho = 0.00, \varepsilon = 0$, recovering $h^*(0,0)=3/2$, $\Delta^*=3/2$, **3.0000×** textbook). All-$N$ zigzag exact ($m \ge 2$).
- **Phase B-interior (Strict $r_0 > 1$ Peak):** Optimal $h^*$ maximizes the $r_0 > 1$ branch strictly below the $r_0 = 1$ curve ($\Delta^*(r_0 > 1) < \Delta^*(r_0 = 1)$). Reported $\Delta^*$ gives a rigorous valid 1-step-derived all-$N$ upper bound, **not** an all-$N$-tight zigzag witness.

| $\rho/L$ | Regime | $\varepsilon$ | $h^*(\varepsilon,\rho)$ | $\Delta^*_{\text{opt}}$ | $\Delta_{r_0=1}$ | $r_0^*$ | Textbook | Speedup | Phase | Tightness |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `1.00` | FP32 | `0.000000` | `1.154701` | `0.769800` | `0.769800` | `1.0000` | `0.500000` | **1.5396×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `1.00` | BF16 | `0.003906` | `1.153112` | `0.767670` | `0.767670` | `1.0000` | `0.499992` | **1.5354×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `1.00` | FP8 E4M3 | `0.062500` | `1.130798` | `0.734850` | `0.734850` | `1.0000` | `0.498047` | **1.4755×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `1.00` | FP8 E5M2 | `0.125000` | `1.109842` | `0.698074` | `0.698074` | `1.0000` | `0.492188` | **1.4183×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `1.00` | FP4/INT4 | `0.250000` | `1.075388` | `0.619207` | `0.619207` | `1.0000` | `0.468750` | **1.3210×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `1.00` | Heavy | `0.500000` | `1.029644` | `0.440797` | `0.440797` | `1.0000` | `0.375000` | **1.1755×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.50` | FP32 | `0.000000` | `1.258887` | `0.894969` | `0.894969` | `1.0000` | `0.500000` | **1.7899×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.50` | BF16 | `0.003906` | `1.256214` | `0.891715` | `0.891715` | `1.0000` | `0.499992` | **1.7835×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.50` | FP8 E4M3 | `0.062500` | `1.218670` | `0.842749` | `0.842749` | `1.0000` | `0.498047` | **1.6921×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.50` | FP8 E5M2 | `0.125000` | `1.183431` | `0.790197` | `0.790197` | `1.0000` | `0.492188` | **1.6055×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.50` | FP4/INT4 | `0.250000` | `1.125556` | `0.684079` | `0.684079` | `1.0000` | `0.468750` | **1.4594×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.50` | Heavy | `0.500000` | `1.048947` | `0.467032` | `0.467032` | `1.0000` | `0.375000` | **1.2454×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.25` | FP32 | `0.000000` | `1.378238` | `1.039580` | `1.039580` | `1.0000` | `0.500000` | **2.0792×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.25` | BF16 | `0.003906` | `1.374136` | `1.034788` | `1.034788` | `1.0000` | `0.499992` | **2.0696×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.25` | FP8 E4M3 | `0.062500` | `1.316843` | `0.964135` | `0.964135` | `1.0000` | `0.498047` | **1.9358×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.25` | FP8 E5M2 | `0.125000` | `1.263672` | `0.891150` | `0.891150` | `1.0000` | `0.492188` | **1.8106×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.25` | FP4/INT4 | `0.250000` | `1.177772` | `0.751625` | `0.751625` | `1.0000` | `0.468750` | **1.6035×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.25` | Heavy | `0.500000` | `1.067390` | `0.491837` | `0.491837` | `1.0000` | `0.375000` | **1.3116×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.10` | FP32 | `0.000000` | `1.535654` | `1.242616` | `1.242616` | `1.0000` | `0.500000` | **2.4852×** | Phase B-collision ($r_0=1$ / $r_0>1$) | All-$N$ exact |
| `0.10` | BF16 | `0.003906` | `1.529291` | `1.235004` | `1.235004` | `1.0000` | `0.499992` | **2.4700×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.10` | FP8 E4M3 | `0.062500` | `1.439328` | `1.125983` | `1.125983` | `1.0000` | `0.498047` | **2.2608×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.10` | FP8 E5M2 | `0.125000` | `1.358609` | `1.019286` | `1.019286` | `1.0000` | `0.492188` | **2.0709×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.10` | FP4/INT4 | `0.250000` | `1.233981` | `0.829924` | `0.829924` | `1.0000` | `0.468750` | **1.7705×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.10` | Heavy | `0.500000` | `1.084527` | `0.516583` | `0.516583` | `1.0000` | `0.375000` | **1.3776×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
| `0.00` | FP32 | `0.000000` | `1.500000` | `1.500000` | `1.500000` | `1.0000` | `0.500000` | **3.0000×** | Phase B-collision ($r_0=1$ / $r_0>1$) | All-$N$ exact |
| `0.00` | BF16 | `0.003906` | `1.495187` | `1.488993` | `1.489346` | `1.1527` | `0.499992` | **2.9780×** | Phase B-interior (strict $r_0>1$) | 1-step UB |
| `0.00` | FP8 E4M3 | `0.062500` | `1.427612` | `1.333325` | `1.338387` | `1.1225` | `0.498047` | **2.6771×** | Phase B-interior (strict $r_0>1$) | 1-step UB |
| `0.00` | FP8 E5M2 | `0.125000` | `1.364081` | `1.184577` | `1.193016` | `1.0932` | `0.492188` | **2.4068×** | Phase B-interior (strict $r_0>1$) | 1-step UB |
| `0.00` | FP4/INT4 | `0.250000` | `1.258609` | `0.929897` | `0.932890` | `1.0429` | `0.468750` | **1.9838×** | Phase B-interior (strict $r_0>1$) | 1-step UB |
| `0.00` | Heavy | `0.500000` | `1.099813` | `0.542729` | `0.542729` | `1.0000` | `0.375000` | **1.4473×** | Phase A (interior $r_0=1$ saddle) | All-$N$ exact |
