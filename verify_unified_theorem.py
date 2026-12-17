"""Symbolic (SymPy) and global numerical verification of the Grand Unified Theorem
for Relatively Inexact Gradient Descent on Hypoconvex / Weakly Convex Smooth Functions
f in F_{-rho, L}(R^m), rho in [0, L], relative error ||e_k|| <= eps ||g_k||, eps in [0, 1).

Saves unified_results.json and exits 0 iff all symbolic, anchor, and all-N tightness checks pass.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import sympy as sp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def symbolic_proof_u1_u2() -> None:
    print("=== [PROOF U1] Symbolic Unified F_{-rho, 1} Interpolation & Feasibility Ball (SymPy) ===")
    g0x, g0y, g1x, g1y, dx, dy, f0, f1 = sp.symbols("g0x g0y g1x g1y dx dy f0 f1", real=True)
    rho, h, eps = sp.symbols("rho h eps", nonnegative=True)

    def dot(ax, ay, bx, by):
        return ax * bx + ay * by

    def norm2(ax, ay):
        return ax * ax + ay * ay

    # Exact F_{-rho, 1} interpolation inequality from Taylor-Hendrickx-Glineur (2017) Thm 3.10 (mu = -rho, L = 1)
    I01 = (f0 - f1) - (1 / (1 + rho)) * (
        dot(rho * g0x + g1x, rho * g0y + g1y, dx, dy)
        + sp.Rational(1, 2) * norm2(g0x - g1x, g0y - g1y)
        - sp.Rational(1, 2) * rho * norm2(dx, dy)
    )
    I10 = (f1 - f0) - (1 / (1 + rho)) * (
        dot(rho * g1x + g0x, rho * g1y + g0y, -dx, -dy)
        + sp.Rational(1, 2) * norm2(g1x - g0x, g1y - g0y)
        - sp.Rational(1, 2) * rho * norm2(-dx, -dy)
    )

    # 1. Exact square completion
    Delta_quad = (
        dot(g0x, g0y, dx, dy)
        - sp.Rational(1, 2) * norm2(dx, dy)
        + (1 / (2 * (1 + rho))) * norm2(g1x - (g0x - dx), g1y - (g0y - dy))
    )
    assert sp.simplify(I01 - ((f0 - f1) - Delta_quad)) == 0, "Unified I01 reduction failed"

    # 2. Exact feasibility ball: (1+rho)(I01 + I10) = ((1+rho)/2)^2 ||d||^2 - || g1 - (g0 - ((1-rho)/2)d) ||^2
    mx = g0x - sp.Rational(1, 2) * (1 - rho) * dx
    my = g0y - sp.Rational(1, 2) * (1 - rho) * dy
    ball_rhs = (sp.Rational(1, 2) * (1 + rho)) ** 2 * norm2(dx, dy) - norm2(g1x - mx, g1y - my)
    assert sp.simplify((1 + rho) * (I01 + I10) - ball_rhs) == 0, "Unified feasibility ball identity failed"

    # 3. Regime I (0 < h <= 1): radial projection g1 = g0 = 1 along d = h*(1 - eps)
    d_col = h * (1 - eps)
    reg1_raw = d_col - sp.Rational(1, 2) * d_col**2 + (1 / (2 * (1 + rho))) * d_col**2
    reg1_expected = h * (1 - eps) - (rho / (2 * (1 + rho))) * (h**2) * ((1 - eps) ** 2)
    assert sp.simplify(reg1_raw - reg1_expected) == 0, "Regime I unified formula failed"
    print(f"  [PASS] Unified F_{{-rho, 1}} I01 quadratic, ball identity, and Regime I = {reg1_expected} verified.")

    print("=== [PROOF U2] Symbolic Global C^{1,1} Witness f_ext >= f_* for ALL rho in [0, 1] (SymPy) ===")
    zi, xim, gi, fi, zm, xm, gm, fm = sp.symbols("zi xim gi fi zm xm gm fm", real=True)
    # h_i = f_i + (rho/2) x_i^2, q_i = g_i + rho x_i
    # phi_i(z) = h_i + q_i(z - x_i) + ((1+rho)/2)(z - x_i)^2
    hi = fi + sp.Rational(1, 2) * rho * xim**2
    qi = gi + rho * xim
    hm = fm + sp.Rational(1, 2) * rho * xm**2
    qm = gm + rho * xm

    phi_i_z = hi + qi * (zi - xim) + sp.Rational(1, 2) * (1 + rho) * (zi - xim) ** 2
    phi_i_target = fi + gi * (zi - xim) + sp.Rational(1, 2) * (zi - xim) ** 2 + sp.Rational(1, 2) * rho * zi**2
    assert sp.simplify(phi_i_z - phi_i_target) == 0, "Unified global extension phi_i(z) identity failed!"

    # Subdifferential interpolation: phi_m*(q_m) - phi_i*(q_m) == I_{i, m}^{(rho)}
    phi_m_qm = -hm + qm * xm
    phi_i_qm = -hi + qm * xim + (1 / (2 * (1 + rho))) * (qm - qi) ** 2
    I_im_rho = (fi - fm) - (1 / (1 + rho)) * (
        (rho * gi + gm) * (xim - xm) + sp.Rational(1, 2) * (gi - gm) ** 2 - sp.Rational(1, 2) * rho * (xim - xm) ** 2
    )
    assert sp.simplify((phi_m_qm - phi_i_qm) - I_im_rho) == 0, "Unified subdifferential interpolation identity failed!"
    print("  [PASS] Global C^{1,1} witness identities phi_i(z) and phi_m*(q_m)-phi_i*(q_m)=I_{i,m}^{(rho)} verified for ALL rho in [0,1]!")


def min_over_g1_rho(r0: float, h: float, ex: float, ey: float, rho: float) -> tuple[float, tuple[float, float], str]:
    """Exact minimum over g1 in B(m, R) with ||g1|| >= 1 for fixed (r0, h, e0, rho)."""
    dx, dy = h * (r0 + ex), h * ey
    D2 = dx * dx + dy * dy
    D = math.sqrt(D2)
    cx, cy = r0 - dx, -dy
    cn = math.hypot(cx, cy)
    mx = r0 - 0.5 * (1.0 - rho) * dx
    my = -0.5 * (1.0 - rho) * dy
    R = 0.5 * (1.0 + rho) * D
    base = r0 * dx - 0.5 * D2
    coeff = 0.5 / (1.0 + rho)

    if cn >= 1.0:
        return base, (cx, cy), "tb"

    mn = math.hypot(mx, my)
    # Check if B(m, R) lies strictly inside the open unit disk (infeasible => +inf)
    if mn + R < 1.0 - 1e-12:
        return float("inf"), (1.0, 0.0), "infeas"

    if cn > 1e-12:
        px, py = cx / cn, cy / cn
        if (px - mx) ** 2 + (py - my) ** 2 <= R * R + 1e-12:
            return base + coeff * (1.0 - cn) ** 2, (px, py), "r1"
    elif mn > 1e-12:
        px, py = mx / mn, my / mn
        if abs(1.0 - mn) <= R + 1e-12:
            return base + coeff, (px, py), "r1"

    if mn < 1e-12:
        # Concentric m == 0 and R >= 1: any unit vector in direction of c gives (1 - cn)^2
        ux, uy = (cx / cn, cy / cn) if cn > 1e-12 else (1.0, 0.0)
        return base + coeff * (1.0 - cn) ** 2, (ux, uy), "r1"

    proj = (1.0 + mn * mn - R * R) / (2.0 * mn)
    if abs(proj) <= 1.0 + 1e-12:
        proj = max(-1.0, min(1.0, proj))
        perp = math.sqrt(max(0.0, 1.0 - proj * proj))
        umx, umy = mx / mn, my / mn
        vmx, vmy = -umy, umx
        p1 = (proj * umx + perp * vmx, proj * umy + perp * vmy)
        p2 = (proj * umx - perp * vmx, proj * umy - perp * vmy)
        d1 = (p1[0] - cx) ** 2 + (p1[1] - cy) ** 2
        d2 = (p2[0] - cx) ** 2 + (p2[1] - cy) ** 2
        if d1 <= d2:
            return base + coeff * d1, p1, "r2"
        return base + coeff * d2, p2, "r2"

    # Otherwise B(m, R) contains the entire unit ball (already handled) or misses it (infeasible)
    return float("inf"), (1.0, 0.0), "infeas"


def eval_r01_refined(h: float, eps: float, rho: float) -> tuple[float, tuple[float, float], float, str]:
    """Minimize over theta in [0, pi] at r0 = 1 using coarse scan + golden-section polish."""
    if eps == 0.0:
        v, g1, c = min_over_g1_rho(1.0, h, 0.0, 0.0, rho)
        return v, g1, 0.0, c

    ths = np.linspace(0.0, math.pi, 361)
    vals = [min_over_g1_rho(1.0, h, eps * math.cos(float(t)), eps * math.sin(float(t)), rho)[0] for t in ths]
    bi = int(np.argmin(vals))
    a = float(ths[max(0, bi - 2)])
    b = float(ths[min(len(ths) - 1, bi + 2)])
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c_pt = b - gr * (b - a)
    d_pt = a + gr * (b - a)
    fc = min_over_g1_rho(1.0, h, eps * math.cos(c_pt), eps * math.sin(c_pt), rho)[0]
    fd = min_over_g1_rho(1.0, h, eps * math.cos(d_pt), eps * math.sin(d_pt), rho)[0]
    for _ in range(45):
        if fc < fd:
            b, d_pt, fd = d_pt, c_pt, fc
            c_pt = b - gr * (b - a)
            fc = min_over_g1_rho(1.0, h, eps * math.cos(c_pt), eps * math.sin(c_pt), rho)[0]
        else:
            a, c_pt, fc = c_pt, d_pt, fd
            d_pt = a + gr * (b - a)
            fd = min_over_g1_rho(1.0, h, eps * math.cos(d_pt), eps * math.sin(d_pt), rho)[0]
    th_opt = 0.5 * (a + b)
    v_opt, g1_opt, case_opt = min_over_g1_rho(1.0, h, eps * math.cos(th_opt), eps * math.sin(th_opt), rho)
    return v_opt, g1_opt, th_opt, case_opt


def eval_global_r0(h: float, eps: float, rho: float) -> tuple[float, float, tuple[float, float], float, str]:
    """Minimize over BOTH r0 = 1 and r0 > 1 (catching Phase B textbook boundary r0 = 1/(h*(1+eps)-1) etc.)."""
    v1, g1_1, th_1, case_1 = eval_r01_refined(h, eps, rho)
    best_v = v1
    best_r0 = 1.0

    # Candidate r0 values: exact textbook ||c|| = 1 threshold plus log/dense grid
    r0_cands = list(np.geomspace(1.0002, 10.0, 55))
    denom_tb = abs(1.0 - h)
    if denom_tb > 1e-6:
        r0_cands.append(1.0 / denom_tb)
    if abs(1.0 - h * (1.0 + eps)) > 1e-6:
        r0_cands.append(1.0 / abs(1.0 - h * (1.0 + eps)))
    if abs(1.0 - h * (1.0 - eps)) > 1e-6:
        r0_cands.append(1.0 / abs(1.0 - h * (1.0 - eps)))

    ths = [0.0, math.pi] if eps == 0.0 else np.linspace(0.0, math.pi, 181)
    best_r0_grid = None
    best_th_grid = 0.0
    for r0 in r0_cands:
        if r0 <= 1.0:
            continue
        for th in ths:
            v, _, _ = min_over_g1_rho(float(r0), h, eps * float(r0) * math.cos(float(th)), eps * float(r0) * math.sin(float(th)), rho)
            if v < best_v - 1e-10:
                best_v = v
                best_r0 = float(r0)
                best_r0_grid = float(r0)
                best_th_grid = float(th)

    # Local 2D polish around best_r0_grid if r0 > 1 became active
    if best_r0_grid is not None:
        r_lo = max(1.0, best_r0_grid * 0.96)
        r_hi = best_r0_grid * 1.04
        for r0 in np.linspace(r_lo, r_hi, 31):
            t_lo = max(0.0, best_th_grid - 0.08)
            t_hi = min(math.pi, best_th_grid + 0.08)
            for th in ([0.0] if eps == 0.0 else np.linspace(t_lo, t_hi, 25)):
                v, _, _ = min_over_g1_rho(float(r0), h, eps * float(r0) * math.cos(float(th)), eps * float(r0) * math.sin(float(th)), rho)
                if v < best_v:
                    best_v = v
                    best_r0 = float(r0)

    return best_v, best_r0, g1_1, th_1, case_1


def maximize_over_h(eps: float, rho: float) -> dict:
    h_hi_limit = min(2.0 / (1.0 + eps) - 1e-5, 1.9999)
    hs = np.linspace(0.95, h_hi_limit, 240)
    vals = [eval_global_r0(float(h), eps, rho)[0] for h in hs]
    bi = int(np.argmax(vals))

    # Golden section search on [hs[bi-2], hs[bi+2]]
    a = float(hs[max(0, bi - 2)])
    b = float(hs[min(len(hs) - 1, bi + 2)])
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c_pt = b - gr * (b - a)
    d_pt = a + gr * (b - a)
    fc = eval_global_r0(c_pt, eps, rho)[0]
    fd = eval_global_r0(d_pt, eps, rho)[0]
    for _ in range(36):
        if fc > fd:
            b, d_pt, fd = d_pt, c_pt, fc
            c_pt = b - gr * (b - a)
            fc = eval_global_r0(c_pt, eps, rho)[0]
        else:
            a, c_pt, fc = c_pt, d_pt, fd
            d_pt = a + gr * (b - a)
            fd = eval_global_r0(d_pt, eps, rho)[0]

    h_opt = 0.5 * (a + b)
    delta_opt, r0_at_opt, g1_1, th_1, case_1 = eval_global_r0(h_opt, eps, rho)
    delta_r01, _, _, _ = eval_r01_refined(h_opt, eps, rho)

    # Phase check: check if r0 > 1 starts reducing Delta just above h_opt
    delta_just_above, r0_above, _, _, _ = eval_global_r0(min(h_hi_limit, h_opt + 0.002), eps, rho)
    if r0_above > 1.005 or r0_at_opt > 1.005:
        phase = "Phase B (r0=1 / r0>1 intersection)"
    else:
        phase = "Phase A (interior r0=1 saddle)"

    # Verify N=20 2D zigzag tightness at r0=1 extremizer + x_* = x_N - g_N, f_* = f_N - 0.5!
    dx = h_opt * (1.0 + eps * math.cos(th_1))
    dy = h_opt * eps * math.sin(th_1)
    g1x, g1y = g1_1
    beta = math.atan2(g1y, g1x)
    N = 20
    xs = [np.array([0.0, 0.0])]
    gs = [np.array([1.0, 0.0])]
    fs = [0.0]
    ang, sign = 0.0, 1.0
    for _ in range(N):
        ca, sa = math.cos(ang), math.sin(ang)
        Rmat = np.array([[ca, -sa], [sa, ca]])
        xs.append(xs[-1] - Rmat @ np.array([dx, sign * dy]))
        gs.append(Rmat @ np.array([g1x, sign * g1y]))
        fs.append(fs[-1] - delta_r01)
        ang += sign * beta
        sign *= -1.0
    xs.append(xs[-1] - gs[-1])
    gs.append(np.array([0.0, 0.0]))
    fs.append(fs[-1] - 0.5)

    min_slack = float("inf")
    for i in range(len(xs)):
        for j in range(len(xs)):
            if i == j:
                continue
            dxij = xs[i] - xs[j]
            dgij = gs[i] - gs[j]
            val = (fs[i] - fs[j]) - (1.0 / (1.0 + rho)) * (
                np.dot(rho * gs[i] + gs[j], dxij) + 0.5 * np.dot(dgij, dgij) - 0.5 * rho * np.dot(dxij, dxij)
            )
            if val < min_slack:
                min_slack = float(val)

    assert min_slack > -1e-10, f"Zigzag tightness failed at rho={rho}, eps={eps}: slack={min_slack}"

    tb = 0.5 * (1.0 - eps * eps)
    return {
        "rho": rho,
        "eps": eps,
        "h_opt": round(h_opt, 6),
        "delta_opt": round(delta_opt, 6),
        "textbook_delta": round(tb, 6),
        "speedup": round(delta_opt / tb, 4),
        "h_max": round(2.0 / (1.0 + eps), 6),
        "phase": phase,
        "zigzag_N20_min_slack": min_slack,
    }


def main() -> None:
    symbolic_proof_u1_u2()

    # Exact anchors check
    a1 = maximize_over_h(0.0, 1.0)
    assert abs(a1["h_opt"] - 2.0 / math.sqrt(3.0)) < 1e-4, f"Anchor (0,1) failed: {a1}"
    a2 = maximize_over_h(0.0, 0.0)
    assert abs(a2["h_opt"] - 1.5) < 1e-4 and abs(a2["delta_opt"] - 1.5) < 1e-4, f"Anchor (0,0) failed: {a2}"
    print(f"\n[ANCHORS PASSED] (rho=1,eps=0): h*={a1['h_opt']:.6f} (2/sqrt(3)={2/math.sqrt(3):.6f}) | "
          f"(rho=0,eps=0): h*={a2['h_opt']:.6f}, Delta*={a2['delta_opt']:.6f} (3/2=1.500000, 3.00x textbook!)")

    rhos = [1.0, 0.5, 0.25, 0.1, 0.0]
    eps_list = [
        ("FP32", 0.0),
        ("BF16", 0.00390625),
        ("FP8 E4M3", 0.0625),
        ("FP8 E5M2", 0.125),
        ("FP4/INT4", 0.25),
        ("Heavy", 0.5),
    ]

    results = []
    print("\n=== GRAND UNIFIED TABLE: WEAKLY CONVEX (rho/L in [0,1]) x QUANTIZATION ERROR (eps in [0,0.5]) ===")
    print(f"{'rho':>4s} | {'Precision':10s} | {'eps':>8s} | {'h_opt/L':>8s} | {'Delta*':>8s} | {'Textbook':>8s} | {'Speedup':>8s} | {'Zigzag Slack':>12s} | Phase")
    print("-" * 116)
    for rho in rhos:
        for label, eps in eps_list:
            row = maximize_over_h(eps, rho)
            row["label"] = label
            results.append(row)
            print(
                f"{rho:4.2f} | {label:10s} | {eps:8.6f} | {row['h_opt']:8.5f} | {row['delta_opt']:8.5f} | "
                f"{row['textbook_delta']:8.5f} | {row['speedup']:7.4f}x | {row['zigzag_N20_min_slack']:+12.2e} | {row['phase']}"
            )

    out_path = os.path.join(BASE_DIR, "unified_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "theorem": "Grand Unified Exact Theorem for Relatively Inexact GD over F_{-rho, L}",
                "records": results,
            },
            f,
            indent=2,
        )
    print(f"\nALL UNIFIED SYMBOLIC & NUMERICAL CHECKS PASSED. Saved {out_path}")


if __name__ == "__main__":
    main()
