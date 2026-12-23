# Exact Worst-Case Convergence and Minimax-Optimal Constant Learning Rate of Relatively Inexact Smooth Nonconvex Gradient Descent

*Author:* Nikolas Panayiotou (Independent researcher)  
**Verification Suite:** [verify_theorem.py](verify_theorem.py) (`SymPy` symbolic proofs + 60-digit `mpmath` + global $C^{1,1}$ witness check)  
**Machine-Verified Ledger:** [theorem_results.json](theorem_results.json)

---

## 1. Setup & Scope (Verified Open Gap as of Dec 17, 2026)

Consider the unconstrained smooth nonconvex minimization problem
$$\min_{x \in \mathbb{R}^m} f(x), \qquad f \in \mathcal{F}_{-L, L}(\mathbb{R}^m), \qquad \inf_{x \in \mathbb{R}^m} f(x) = f_* > -\infty,$$
where $\nabla f$ is $L$-Lipschitz continuous ($\|\nabla f(x) - \nabla f(y)\| \le L\|x - y\|$, i.e., $f \in \mathcal{F}_{-L, L}$), solved by **Relatively Inexact Gradient Descent** with normalized constant learning rate $h > 0$ and relative gradient error level $\varepsilon \in [0, 1)$:
$$x_{k+1} = x_k - \frac{h}{L}\tilde{g}_k, \qquad \|\tilde{g}_k - \nabla f(x_k)\| \le \varepsilon \|\nabla f(x_k)\|.$$

This bridges two existing branches of Performance Estimation (PEP) theory:
- Rotaru, Glineur, and Patrinos (`arXiv:2406.17506`, updated Jan 2026): exact smooth nonconvex GD in the exact-gradient case ($\varepsilon = 0$).
- Vernimmen and Glineur (`arXiv:2506.17145`, Sept 2025) and Zhao (`arXiv:2610.00156`, Sept 2026): relatively inexact GD on smooth *convex* functions ($\mu = 0$).

Unlike heuristic optimization benchmarks, every bound proved below is **exact and tight (`Upper Bound == Lower Bound`)** for all horizons $N \ge 1$.

---

## 2. Theorem 1 (Exact Three-Regime 1-Step & $N$-Step Worst-Case Rate)

Without loss of generality, scale $L = 1$ (divide function values by $L$). Define the worst-case normalized single-step progress function for stepsize $h \in (0, \frac{2}{1+\varepsilon})$ and error bound $\varepsilon \in [0, 1)$:
$$\Delta^*(h, \varepsilon) := \inf_{\substack{f \in \mathcal{F}_{-1, 1} \\ \|g_0\| \ge 1,\; \|g_1\| \ge 1 \\ \|e_0\| \le \varepsilon \|g_0\|}} \big(f(x_0) - f(x_1)\big), \qquad x_1 = x_0 - h(g_0 + e_0).$$

1. **Exact Reduction Identity:** By Taylor–Hendrickx–Glineur (2017) Theorem 3.10 ($\mu = -1, L = 1$), setting $d = x_0 - x_1 = h(g_0 + e_0)$, a pair $((x_0, f_0, g_0), (x_1, f_1, g_1))$ is $\mathcal{F}_{-1,1}$-interpolable iff $I_{0,1} \ge 0$ and $I_{1,0} \ge 0$ (whose sum $I_{0,1} + I_{1,0} = \frac{1}{2}(\|d\|^2 - \|g_0 - g_1\|^2) \ge 0$ yields the necessary and sufficient Lipschitz constraint $\|g_0 - g_1\| \le \|d\|$), and the minimum possible drop $f_0 - f_1$ satisfying $I_{0,1} \ge 0$ equals:
   $$f_0 - f_1 = \langle g_0, d\rangle - \frac{1}{2}\|d\|^2 + \frac{1}{4}\|g_1 - (g_0 - d)\|^2.$$

2. **Three Exact Operating Regimes:** For every $\varepsilon \in [0, 1)$, there exists a critical threshold $h_{\text{III}}(\varepsilon) \in (h^*(\varepsilon), \frac{2}{1+\varepsilon})$ (with $h_{\text{III}}(0) = \sqrt{3}$) partitioning constant stepsizes into three exact phases:
   - **Regime I ($0 < h \le 1$):** The worst-case error is **1D collinear adversarial shrinking** ($e_0 = -\varepsilon g_0$, $\|g_0\| = \|g_1\| = 1$), giving the exact closed form:
     $$\Delta_{\text{I}}(h, \varepsilon) = h(1 - \varepsilon) - \frac{1}{4}h^2(1 - \varepsilon)^2, \qquad \Delta^*(1, \varepsilon) = \frac{1}{4}(1 - \varepsilon)(3 + \varepsilon).$$
   - **Regime II ($1 < h \le h_{\text{III}}(\varepsilon)$):** The worst-case occurs at unit gradients $\|g_0\| = \|g_1\| = 1$ with Lipschitz boundary saturation $\|g_0 - g_1\| = \|d\| =: D(\theta)$, reducing **every** worst-case drop to the exact trigonometric law
     $$\Delta_{\text{II}}(h, \varepsilon) = \min_{\theta \in [0, \pi]} \sin(2\alpha(\theta))\,\cos\big(\alpha(\theta) + \phi(\theta)\big),$$
     where $d(\theta) = h(1 + \varepsilon\cos\theta,\; \varepsilon\sin\theta)$, $D(\theta) = \|d(\theta)\|$, $\sin\alpha(\theta) = \frac{D(\theta)}{2}$, and $\phi(\theta) = \operatorname{atan2}(h\varepsilon\sin\theta,\; h(1 + \varepsilon\cos\theta))$.
   - **Regime III ($h_{\text{III}}(\varepsilon) < h < \frac{2}{1+\varepsilon}$):** Generalizes the classical exact-gradient third phase $h \in (\sqrt{3}, 2)$ (where $\Delta(r_0) = \frac{h}{4}(1 + (3 - h^2)r_0^2)$ becomes decreasing in $r_0 = \|g_0\| > 1$). Here $r_0 > 1$ becomes strictly active until $\Delta^*$ hits $0$ at the convergence boundary $h_{\max}(\varepsilon) = \frac{2}{1+\varepsilon}$.

3. **Exact $N$-Step Worst-Case Convergence Guarantee:** For every $h \in (0, h_{\text{III}}(\varepsilon)]$, every $N \ge 1$, every dimension $m \ge 1$, every $f \in \mathcal{F}_{-L, L}(\mathbb{R}^m)$ bounded below by $f_*$, and every adversarial relative error sequence $\|e_k\| \le \varepsilon\|\nabla f(x_k)\|$:
   $$\min_{0 \le k \le N} \|\nabla f(x_k)\|^2 \le \frac{L\big(f(x_0) - f_*\big)}{N\,\Delta^*(h, \varepsilon) + \tfrac{1}{2}},$$
   and this constant is **exact and unimprovable** for every $N \ge 1$ whenever $m \ge 2$ (via the 2D period-2 zigzag witness in Theorem 3).

---

## 3. Theorem 2 (Exact Minimax-Optimal Learning Rate $h^*(\varepsilon)$)

For every $\varepsilon \in [0, 1)$, the single-step and $N$-step worst-case convergence rate $\Delta^*(h, \varepsilon)$ is uniquely maximized over $h \in (0, \frac{2}{1+\varepsilon})$ at the minimax-optimal learning rate $h^*(\varepsilon)$ given by:

1. **Exact Cubic Law:** Let $t^*(\varepsilon) \in \big(0, \frac{1}{\sqrt{2}}\big]$ be the unique root of the cubic polynomial
   $$P_\varepsilon(t) := \varepsilon t^3 - 2\sqrt{1 - \varepsilon^2}\,t^2 - 2\varepsilon t + \sqrt{1 - \varepsilon^2} = 0.$$
   - *Proof of Uniqueness:* $P_\varepsilon(0) = \sqrt{1-\varepsilon^2} > 0$, $P_\varepsilon(1/\sqrt{2}) = -\frac{3\varepsilon}{2\sqrt{2}} \le 0$, and $P'_\varepsilon(t) = 3\varepsilon t^2 - 4\sqrt{1-\varepsilon^2}\,t - 2\varepsilon < 0$ strictly on $(0, 1/\sqrt{2}]$ (since $3\varepsilon t^2 - 2\varepsilon \le -\varepsilon/2 \le 0$ and $-4\sqrt{1-\varepsilon^2}\,t < 0$).

2. **Exact Closed-Form Recovery & Strict Dominance ($h^*(\varepsilon) > 1$):** Set $\alpha^* = \arctan t^*(\varepsilon)$. Then the minimax saddle point occurs at $D^* = 2\sin\alpha^*$, $\phi^* = \arcsin\varepsilon$ (orthogonal step error $\langle e_0, d\rangle = 0$, i.e. $\cos\theta^* = -\varepsilon$), giving:
   $$h^*(\varepsilon) = \frac{D^*}{\sqrt{1 - \varepsilon^2}} = \frac{2\,t^*(\varepsilon)}{\sqrt{(1 - \varepsilon^2)\big(1 + (t^*(\varepsilon))^2\big)}}, \qquad \Delta^*_{\text{opt}}(\varepsilon) = \sin(2\alpha^*)\,\cos(\alpha^* + \arcsin\varepsilon).$$
   - *Algebraic Proof of $h^*(\varepsilon) > 1$:* Evaluating $P_\varepsilon$ at the threshold $t_1 = \sqrt{\frac{1-\varepsilon^2}{3+\varepsilon^2}}$ (where $h = 1$) yields
     $$(3+\varepsilon^2)(1+3\varepsilon^2)^2 - \varepsilon^2(5+3\varepsilon^2)^2 \equiv 3(1-\varepsilon^2)^2 > 0 \qquad \forall\,\varepsilon \in [0, 1).$$
     Since $P_\varepsilon$ is strictly decreasing on $(0, 1/\sqrt{2}]$, $t^*(\varepsilon) > t_1$ and hence $h^*(\varepsilon) > 1$ strictly for every $\varepsilon \in [0, 1)$ (while $h^*(\varepsilon) < h_{\text{III}}(\varepsilon)$ keeps $r_0 = 1$ globally optimal).
   - At $\varepsilon = 0$, the cubic degenerates to $-2t^2 + 1 = 0$, recovering $t^* = \frac{1}{\sqrt{2}}$, $h^*(0) = \frac{2}{\sqrt{3}} \approx 1.154701$, and $\Delta^*_{\text{opt}}(0) = \frac{4}{3\sqrt{3}} \approx 0.769800$ (matching `arXiv:2406.17506`).

---

## 4. Theorem 3 (Exact All-$N$ Tightness & Global $C^{1,1}$ Witness)

For every $h \in (0, h_{\text{III}}(\varepsilon)]$, every $\varepsilon \in [0, 1)$, every dimension $m \ge 2$, and **every finite horizon $N \ge 1$**:

1. **Period-2 2D Zigzag Construction:** Fix unit initial gradient $g_0 = (1, 0)$ and let $(d, g_1)$ be a worst-case 1-step vector pair achieving $\Delta^*(h, \varepsilon)$ with $\|g_1\| = 1$ and rotation angle $\beta = \operatorname{atan2}(g_{1,y}, g_{1,x})$. Construct the $N+1$ iterates in $\mathbb{R}^2$ by alternating reflections about the current direction:
   $$d^{(k)} = R_{\theta_k} \begin{pmatrix} d_x \\ (-1)^k d_y \end{pmatrix}, \qquad x_{k+1} = x_k - d^{(k)}, \qquad g_{k+1} = R_{\theta_{k+1}}\begin{pmatrix} 1 \\ 0 \end{pmatrix}, \qquad f_k = -k\,\Delta^*(h,\varepsilon),$$
   where $\theta_{2m} = 0$, $\theta_{2m+1} = \beta$, and append the global minimizer point $(x_*, f_*, 0) = (x_N - g_N,\; f_N - \frac{1}{2},\; 0)$.
   - Because even iterates advance by a constant 2D drift vector $v_{\text{drift}} = d^{(0)} + d^{(1)}$ ($x_{2m} = -m\,v_{\text{drift}}$), every pairwise interpolation inequality $I_{i,j} \ge 0$ reduces to four quadratic families in $m$ that remain nonnegative for all $N \ge 1$.

2. **Explicit Global Lower-Bounded $C^{1,1}$ Witness ($f_{\text{ext}}(x) \ge f_*$ everywhere on $\mathbb{R}^2$):** Define for each point $i \in \{0, \dots, N, *\}$:
   $$h_i := f_i + \frac{1}{2}\|x_i\|^2, \quad q_i := g_i + x_i, \qquad \phi_i^*(y) := -h_i + \langle y, x_i\rangle + \frac{1}{4}\|y - q_i\|^2,$$
   and $\psi(y) := \max_i \phi_i^*(y)$. Because every $\phi_i^*$ is $\frac{1}{2}$-strongly convex, $\psi$ is $\frac{1}{2}$-strongly convex, so $h_{\text{ext}}(x) := \psi^*(x)$ is convex and $2$-smooth everywhere on $\mathbb{R}^2$. Setting $f_{\text{ext}}(x) := h_{\text{ext}}(x) - \frac{1}{2}\|x\|^2 \in \mathcal{F}_{-1, 1}(\mathbb{R}^2)$:
   - Pairwise interpolation $I_{i,m} \ge 0$ implies $\phi_m^*(q_m) \ge \phi_i^*(q_m)$ for all $i, m$, hence $f_{\text{ext}}(x_k) = f_k$ and $\nabla f_{\text{ext}}(x_k) = g_k$ at every iterate $k \in \{0, \dots, N, *\}$.
   - By epigraph convex-hull duality and Jensen's inequality on $\|\cdot\|^2$:
     $$f_{\text{ext}}(x) - f_* = \inf_{\substack{\theta \ge 0,\; \sum \theta_i = 1 \\ \sum \theta_i z_i = x}} \left[ \sum_i \theta_i\Big(f_i + \langle g_i, z_i - x_i\rangle + \frac{1}{2}\|z_i - x_i\|^2 - f_*\Big) + \frac{1}{2}\Big(\sum_i \theta_i\|z_i\|^2 - \|x\|^2\Big) \right] \ge 0$$
     for **every** $x \in \mathbb{R}^2$, because $\min_z \big(f_i + \langle g_i, z - x_i\rangle + \frac{1}{2}\|z - x_i\|^2\big) = f_i - \frac{1}{2}\|g_i\|^2 \ge f_N - \frac{1}{2} = f_*$.

---

## 5. Practical AI Quantized Training Table (`h*`, `Delta*` 60-Digit Exact; `h_III` Rounded Down to 5 dp)

Comparing the exact minimax-optimal normalized learning rate $h^*(\varepsilon)$ (actual stepsize $\gamma^* = h^*(\varepsilon)/L$) against the classical descent-lemma bound $\Delta_{\text{textbook}}(\varepsilon) = \frac{1 - \varepsilon^2}{2}$ (which peaks at $h = 1$). Values of $h^*(\varepsilon)$ and $\Delta^*_{\text{opt}}$ are verified to 60 digits in `mpmath`; numerical $h_{\text{III}}(\varepsilon)$ bounds are rounded **down** to 5 decimal places so every printed value strictly satisfies $h \le h_{\text{III}}(\varepsilon)$ (Regime II).

| Training / Compression Regime | Relative Error $\varepsilon$ | Optimal $h^*(\varepsilon)$ | Exact Descent $\Delta^*_{\text{opt}}$ | Textbook Bound $\frac{1-\varepsilon^2}{2}$ | Exact Speedup | Phase III $h_{\text{III}}(\varepsilon)$ (floored) | Ceiling $h_{\max}(\varepsilon)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FP32** (Exact) | `0.000000` | `1.154701` | `0.769800` | `0.500000` | **1.5396×** | `1.73205` | `2.00000` |
| **BF16** ($\approx 2^{-8}$) | `0.003906` | `1.153112` | `0.767670` | `0.499992` | **1.5354×** | `1.72568` | `1.99222` |
| **FP8 E4M3** ($\approx 2^{-4}$) | `0.062500` | `1.130798` | `0.734850` | `0.498047` | **1.4755×** | `1.63599` | `1.88235` |
| **FP8 E5M2** ($\approx 2^{-3}$) | `0.125000` | `1.109842` | `0.698074` | `0.492188` | **1.4183×** | `1.55103` | `1.77778` |
| **INT4 / FP4** | `0.250000` | `1.075388` | `0.619207` | `0.468750` | **1.3210×** | `1.40797` | `1.60000` |
| **Aggressive Quant** | `0.300000` | `1.064006` | `0.585716` | `0.455000` | **1.2873×** | `1.35903` | `1.53846` |
| **Heavy Compression** | `0.500000` | `1.029644` | `0.440797` | `0.375000` | **1.1755×** | `1.19971` | `1.33333` |
| **Extreme Noise** | `0.700000` | `1.009731` | `0.278271` | `0.255000` | **1.0913×** | `1.08636` | `1.17647` |
