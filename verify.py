#!/usr/bin/env python3
"""Independent verification suite for PC-1233:
Vector radiative transfer theory incorporating longitudinal near-field channels
in correlated disordered media.

Uses exact symbolic algebra (SymPy), certified arbitrary-precision interval
arithmetic (python-flint Arb; uses ** rather than arb.pow), high-precision
numerical quadrature (mpmath), and deterministic 3D coupled-dipole Maxwell
solves (NumPy). All constants in data/certificates.json are independently
re-derived and checked against tight certified tolerances.
"""
from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import flint
import mpmath
import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parent
mpmath.mp.dps = 50
flint.ctx.dps = 50


def arb_contains_float(iv: flint.arb, target: float, tol: float = 0.0) -> bool:
    t = flint.arb(str(target))
    if tol == 0.0:
        return bool(iv.contains(t))
    return bool(abs(iv - t) <= flint.arb(str(tol)))


def arb_iv_str(iv: flint.arb, digits: int = 14) -> tuple[str, str]:
    lo = float(iv.lower())
    hi = float(iv.upper())
    return (f"{lo:.{digits}g}", f"{hi:.{digits}g}")


# ---------------------------------------------------------------------------
# Pure helper functions (also directly exercised by tamper_test.py)
# ---------------------------------------------------------------------------

def solve_kubo_2x2(GL: complex, GT: complex, u: float) -> tuple[complex, complex, float]:
    """Exact 2x2 (J2, J3) linear system from vTS Eq. (88) for arbitrary GL, GT."""
    R = (GL * np.conj(GT)).real
    I = (GL * np.conj(GT)).imag
    J2D = -2.0 * GL.imag * GT.imag
    J3D = (np.conj(GL) * GT).imag  # = -I
    M = np.array([[1.0 + R * u, I * u], [I * u, 1.0 - R * u]], dtype=np.float64)
    det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
    if abs(det) <= 1e-15 or det <= 0.0:
        raise ValueError(f"Kubo 2x2 denominator non-positive or singular (det={det:.6e}): anti-localization floor violated")
    sol = np.linalg.solve(M, np.array([J2D, J3D], dtype=np.float64))
    return (complex(sol[0]), complex(sol[1]), det)


def baxter_t_root(f: float, tau: float) -> float:
    """Smallest positive root of Baxter's quadratic (Markkanen & Penttila Eq. 15)."""
    if not (0.0 < f < 1.0):
        raise ValueError(f"Volume fraction f={f} out of (0,1)")
    a = f / 12.0
    b = -(tau + f / (1.0 - f))
    c = (1.0 + f / 2.0) / ((1.0 - f) ** 2)
    disc = b * b - 4.0 * a * c
    if disc < -1e-15:
        raise ValueError(f"Baxter PY-SHS quadratic has no real root (disc={disc:.6e}): inside spinodal region")
    disc = max(0.0, disc)
    t = (-b - math.sqrt(disc)) / (2.0 * a)
    # Check thermodynamic compressibility stability A(0) > 0
    A0 = (1.0 + 2.0 * f - t * f * (1.0 - f)) / ((1.0 - f) ** 2)
    if A0 <= 0.0:
        raise ValueError(f"Baxter PY-SHS compressibility unstable (A(0)={A0:.6e} <= 0)")
    return t


def py_shs_structure_factor(f: float, X: float, tau: float) -> float:
    """Closed-form Percus-Yevick sticky-hard-sphere S_M(f, X, tau)."""
    t = baxter_t_root(f, tau)
    if abs(X) < 1e-10:
        A0 = (1.0 + 2.0 * f - t * f * (1.0 - f)) / ((1.0 - f) ** 2)
        return 1.0 / (A0 * A0)
    Sigma = 3.0 * (math.sin(X) / (X ** 3) - math.cos(X) / (X ** 2))
    Psi = math.sin(X) / X
    fac = f / (1.0 - f)
    A = fac * ((1.0 - t * f + 3.0 * fac) * Sigma + (3.0 - t * (1.0 - f)) * Psi) + math.cos(X)
    B = fac * X * Sigma + math.sin(X)
    S = 1.0 / (A * A + B * B)
    if S < 0.0:
        raise ValueError(f"Unphysical negative structure factor S_M={S}")
    return S


def passive_longitudinal_spectral(eps_re: float, eps_im: float, k0: float = 1.0) -> float:
    """Longitudinal spectral function A_L = Im(-1/(k0^2 eps)) = Im(eps)/(k0^2 |eps|^2)."""
    if eps_im < 0.0:
        raise ValueError(f"Active medium violates passivity (Im(eps_L)={eps_im} < 0)")
    denom = (k0 ** 2) * (eps_re ** 2 + eps_im ** 2)
    if denom == 0.0:
        raise ValueError("Lossless ENZ pole: denominator vanishes identically")
    return eps_im / denom


def dyadic_g0_vts(r_vec: np.ndarray, k: float, include_near_field: bool = True) -> np.ndarray:
    """Free-space dyadic Green's tensor in vTS convention (Eq. 111):
    G_0(r) = -e^{ikr}/(4pi r) [ P(kr) Delta_r + Q(kr) rhat rhat ], r != 0.
    If include_near_field=False, keeps only far-field transverse -e^{ikr}/(4pi r) Delta_r.
    """
    r = float(np.linalg.norm(r_vec))
    if r == 0.0:
        raise ValueError("dyadic_g0_vts requires r != 0")
    rhat = r_vec / r
    Qproj = np.outer(rhat, rhat)
    Pproj = np.eye(3) - Qproj
    pref = -np.exp(1j * k * r) / (4.0 * np.pi * r)
    if not include_near_field:
        return pref * Pproj
    x = k * r
    P = 1.0 - 1.0 / (1j * x) - 1.0 / (x * x)
    Q = 2.0 / (1j * x) + 2.0 / (x * x)
    return pref * (P * Pproj + Q * Qproj)


def vts_cubic_residual(sigma_hat: flint.arb, x: flint.arb, q: flint.arb,
                       F: flint.arb, wl_coeff: flint.arb) -> flint.arb:
    """Exact residual hat_sigma - hat_sigma_0(hat_sigma) - hat_sigma_2(hat_sigma)
    from vTS Eqs. (95)-(96)."""
    x2p = x * x + flint.arb("0.25")
    pi = flint.arb.pi()
    c1 = 3 * q / (pi * x * x)
    c2 = 3 * q / (pi * x * x2p)
    c3 = 1 / x2p
    c4 = (3 * q / (2 * pi)) * (flint.arb("1.125") + flint.arb("0.5") * x * x) / (x2p * x2p)
    s0 = 1 / (1 + c1 / sigma_hat + wl_coeff / x)
    s2 = F * c3 / (1 - (c2 / sigma_hat) ** 2) * (1 - c4 / sigma_hat)
    return sigma_hat - s0 - s2


def certify_vts_root(x_val: str, q_val: str, F_val: str, wl_arb: flint.arb,
                     guess: str) -> flint.arb:
    """Certified Arb enclosure (via interval Newton / sign-change bracket) of the
    physical root hat_sigma > c2(x) of vTS Eqs. (95)-(96)."""
    x = flint.arb(x_val)
    q = flint.arb(q_val)
    F = flint.arb(F_val)
    pi = flint.arb.pi()
    c2_f = float(3 * q / (pi * x * (x * x + flint.arb("0.25"))))
    c4_f = float((3 * q / (2 * pi)) * (flint.arb("1.125") + flint.arb("0.5") * x * x) / ((x * x + flint.arb("0.25")) ** 2))
    g = float(guess)
    # Bisection in high-precision mpmath first, then certify sign change in Arb
    def f_mp(s):
        xx = mpmath.mpf(x_val)
        qq = mpmath.mpf(q_val)
        FF = mpmath.mpf(F_val)
        w = mpmath.pi * 69 / 280
        x2p = xx * xx + mpmath.mpf("0.25")
        c1 = 3 * qq / (mpmath.pi * xx * xx)
        cc2 = 3 * qq / (mpmath.pi * xx * x2p)
        c3 = 1 / x2p
        c4 = (3 * qq / (2 * mpmath.pi)) * (mpmath.mpf("1.125") + mpmath.mpf("0.5") * xx * xx) / (x2p * x2p)
        s0 = 1 / (1 + c1 / s + w / xx)
        s2 = FF * c3 / (1 - (cc2 / s) ** 2) * (1 - c4 / s)
        return s - s0 - s2

    # Physical root must satisfy hat_sigma > max(c2, c4) for positive J2 conductivity and finite denom
    lo = max(c2_f + 1e-6, c4_f + 1e-6, g - 0.3)
    hi = g + 0.3
    if float(f_mp(mpmath.mpf(lo))) * float(f_mp(mpmath.mpf(hi))) > 0:
        grid = [max(c2_f, c4_f) + 0.01 * i for i in range(1, 600)]
        found = False
        for a, b in zip(grid[:-1], grid[1:]):
            if f_mp(mpmath.mpf(a)) * f_mp(mpmath.mpf(b)) < 0:
                lo, hi = a, b
                found = True
                break
        if not found:
            raise ValueError(f"Could not bracket root for x={x_val}, q={q_val}")
    root_mp = mpmath.findroot(f_mp, (mpmath.mpf(lo), mpmath.mpf(hi)), solver="anderson")
    r_lo = flint.arb(mpmath.nstr(root_mp - mpmath.mpf("1e-25"), 35))
    r_hi = flint.arb(mpmath.nstr(root_mp + mpmath.mpf("1e-25"), 35))
    f_lo = vts_cubic_residual(r_lo, x, q, F, wl_arb)
    f_hi = vts_cubic_residual(r_hi, x, q, F, wl_arb)
    if not (f_lo < 0 and f_hi > 0):
        raise ValueError(f"Arb sign-change certification failed for x={x_val}, q={q_val}: f_lo={f_lo}, f_hi={f_hi}")
    return r_lo.union(r_hi)


def generate_correlated_positions(rng: np.random.Generator, M: int, R: float,
                                  mode: str, D: float) -> np.ndarray:
    """Generate M scatterers inside a ball of radius R.
    mode='poisson': uncorrelated uniform random points.
    mode='hard_sphere': RSA with strict minimum separation r_ij >= D.
    mode='sticky_pair': M/2 near-contact pairs at separation [1.02 D, 1.08 D],
                        centers placed with inter-pair exclusion >= D.
    """
    pts: list[np.ndarray] = []
    if mode == "poisson":
        while len(pts) < M:
            p = rng.uniform(-R, R, size=3)
            if float(np.dot(p, p)) <= R * R:
                pts.append(p)
        return np.array(pts, dtype=np.float64)
    if mode == "hard_sphere":
        d2 = D * D
        tries = 0
        while len(pts) < M:
            tries += 1
            if tries > 200000:
                raise ValueError("hard_sphere RSA failed to place particles")
            p = rng.uniform(-R, R, size=3)
            if float(np.dot(p, p)) > R * R:
                continue
            if all(float(np.dot(p - q, p - q)) >= d2 for q in pts):
                pts.append(p)
        return np.array(pts, dtype=np.float64)
    if mode == "sticky_pair":
        if M % 2 != 0:
            raise ValueError("sticky_pair requires even M")
        n_pairs = M // 2
        d2 = D * D
        tries = 0
        while len(pts) < M:
            tries += 1
            if tries > 200000:
                raise ValueError("sticky_pair failed to place pairs")
            c = rng.uniform(-R + 0.6 * D, R - 0.6 * D, size=3)
            if float(np.dot(c, c)) > (R - 0.6 * D) ** 2:
                continue
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            sep = D * rng.uniform(1.02, 1.08)
            p1 = c + 0.5 * sep * u
            p2 = c - 0.5 * sep * u
            if all(float(np.dot(p1 - q, p1 - q)) >= d2 and float(np.dot(p2 - q, p2 - q)) >= d2 for q in pts):
                pts.append(p1)
                pts.append(p2)
        return np.array(pts, dtype=np.float64)
    raise ValueError(f"Unknown correlation mode: {mode}")


def solve_coupled_dipoles(pos: np.ndarray, k: float, t_val: complex,
                          include_near_field: bool = True) -> np.ndarray:
    """Solve exact 3M x 3M collective T-matrix (vTS Eq. 102):
    T = t * (I - t * G0_off)^{-1}.
    """
    M = pos.shape[0]
    A = np.eye(3 * M, dtype=np.complex128)
    for i in range(M):
        for j in range(i + 1, M):
            Gij = dyadic_g0_vts(pos[i] - pos[j], k, include_near_field=include_near_field)
            block = -t_val * Gij
            A[3 * i:3 * i + 3, 3 * j:3 * j + 3] = block
            A[3 * j:3 * j + 3, 3 * i:3 * i + 3] = block
    T = t_val * np.linalg.inv(A)
    return T


def verify_lyapunov_relaxation(rho_T: float, rho_L: float, W_TL: float,
                               W_TT: float, W_LL: float) -> dict[str, Any]:
    """Exact matrix exponential check of coupled T-L radiative transfer rate equation
    (generalizing vTS Eq. 24) with symmetric reciprocal rates W_ij = W_ji >= 0.
    """
    if W_TL < 0.0 or rho_T <= 0.0 or rho_L <= 0.0:
        raise ValueError("Positive DOS and non-negative transition rate required")
    # dn_T/dt = rho_L W_TL (n_L - n_T)
    # dn_L/dt = rho_T W_TL (n_T - n_L)
    # Exact decay eigenvalue: lambda = -(rho_T + rho_L) W_TL
    lam = (rho_T + rho_L) * W_TL
    nT0, nL0 = 1.0, 0.0
    n_eq = (rho_T * nT0 + rho_L * nL0) / (rho_T + rho_L)
    E_tot0 = rho_T * nT0 + rho_L * nL0
    dts = np.linspace(0.0, 40.0 / lam, 51)
    F_vals = []
    max_energy_err = 0.0
    max_dF = -1e100
    prev_F = None
    for tt in dts:
        ex = math.exp(-lam * tt)
        nT = n_eq + (nT0 - n_eq) * ex
        nL = n_eq + (nL0 - n_eq) * ex
        E_tot = rho_T * nT + rho_L * nL
        max_energy_err = max(max_energy_err, abs(E_tot - E_tot0))
        F = rho_T * (nT - n_eq) ** 2 + rho_L * (nL - n_eq) ** 2
        if prev_F is not None:
            max_dF = max(max_dF, F - prev_F)
        prev_F = F
        F_vals.append(F)
    # Check exact dissipation rate dF/dt = -2 rho_T rho_L W_TL (n_T - n_L)^2 at t=0
    dF_analytic = -2.0 * rho_T * rho_L * W_TL * (nT0 - nL0) ** 2
    dF_formula = -2.0 * lam * F_vals[0]
    ratio_final = (rho_L * (n_eq + (nL0 - n_eq) * math.exp(-40.0))) / (
        rho_T * (n_eq + (nT0 - n_eq) * math.exp(-40.0))
    )
    return {
        "max_energy_err": max_energy_err,
        "monotone_lyapunov": bool(max_dF <= 1e-18),
        "dF0_err": abs(dF_analytic - dF_formula),
        "equipartition_ratio_err": abs(ratio_final - rho_L / rho_T),
        "final_F": F_vals[-1],
    }


def verify_irreducible_lyapunov(rho: np.ndarray, W: np.ndarray, n0: np.ndarray,
                                require_irreducible: bool = True,
                                t_final: float = 40.0) -> dict[str, Any]:
    """Exact spectral evolution of the discrete symmetric rate equation:
        rho_i dn_i/dt = sum_j rho_i rho_j W_ij (n_j - n_i),
    with explicit BFS irreducibility check on the active-state graph W_ij > 0.
    """
    rho = np.asarray(rho, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    n0 = np.asarray(n0, dtype=np.float64)
    m = rho.shape[0]
    if np.any(rho <= 0.0) or np.any(W < 0.0):
        raise ValueError("Positive DOS and non-negative transition rate required")
    if not np.allclose(W, W.T, atol=1e-14):
        raise ValueError("Transition kernel W must be symmetric (reciprocal)")
    # BFS connectivity on undirected graph of edges W[i,j] > 0 (i != j)
    visited = {0}
    queue = [0]
    while queue:
        cur = queue.pop(0)
        for nxt in range(m):
            if nxt != cur and nxt not in visited and W[cur, nxt] > 0.0:
                visited.add(nxt)
                queue.append(nxt)
    irreducible = (len(visited) == m)
    if require_irreducible and not irreducible:
        raise ValueError(
            f"Transition kernel W is reducible: global equipartition does not hold "
            f"(connected {len(visited)}/{m} states)"
        )
    # Symmetrized generator for u_i = sqrt(rho_i) n_i:
    # du_i/dt = sum_j sqrt(rho_i rho_j) W_ij u_j - (sum_k rho_k W_ik) u_i
    sqrt_r = np.sqrt(rho)
    rates = W @ rho
    Gsym = (np.outer(sqrt_r, sqrt_r) * W) - np.diag(rates)
    evals, evecs = np.linalg.eigh(Gsym)
    u0 = sqrt_r * n0
    c0 = evecs.T @ u0
    n_bar = float(rho @ n0) / float(np.sum(rho))
    E0 = float(rho @ n0)
    # Scale time by smallest nonzero |eigenvalue| so decay is fully resolved
    nz = [abs(ev) for ev in evals if abs(ev) > 1e-12]
    lam_min = min(nz) if nz else 1.0
    ts = np.linspace(0.0, t_final / lam_min, 51)
    max_energy_err = 0.0
    max_dF = -1e100
    prev_F = None
    n_final = n0.copy()
    F_final = 0.0
    for tt in ts:
        ut = evecs @ (c0 * np.exp(evals * tt))
        nt = ut / sqrt_r
        Et = float(rho @ nt)
        max_energy_err = max(max_energy_err, abs(Et - E0))
        Ft = float(np.sum(rho * (nt - n_bar) ** 2))
        if prev_F is not None:
            max_dF = max(max_dF, Ft - prev_F)
        prev_F = Ft
        n_final = nt
        F_final = Ft
    dF0_analytic = 0.0
    for i in range(m):
        for j in range(m):
            dF0_analytic -= rho[i] * rho[j] * W[i, j] * (n0[i] - n0[j]) ** 2
    dF0_gen = float(2.0 * np.sum(rho * (n0 - n_bar) * (((W @ (rho * n0)) - rates * n0) / 1.0)))
    return {
        "irreducible": irreducible,
        "connected_count": len(visited),
        "n_states": m,
        "max_energy_err": max_energy_err,
        "monotone_lyapunov": bool(max_dF <= 1e-13),
        "dF0_err": abs(dF0_analytic - dF0_gen),
        "n_bar": n_bar,
        "n_final": [round(float(v), 8) for v in n_final],
        "final_F": F_final,
    }


def check_baxter_contact_weight(f: float, tau: float, weight_over_D: float) -> float:
    """Verify PY-SHS contact delta weight equals t(f,tau)*D/12 (NOT dilute D/(12*tau))."""
    t = baxter_t_root(f, tau)
    exact_w = t / 12.0
    if abs(weight_over_D - exact_w) > 1e-9:
        raise ValueError(
            f"finite-density Baxter contact weight is t*D/12={exact_w:.8f}, "
            f"not {weight_over_D:.8f} (dilute 1/(12*tau)={1.0/(12.0*tau):.8f} holds only as f->0)"
        )
    return exact_w


def eval_J_src_fd_check(p: float, th: float, k2: complex,
                        sig_fn, h: float = 1e-6) -> dict[str, Any]:
    """Independently compute J^D and J^{delta G}+J^{delta Sigma} via central
    finite differences of G(p +- h*q/2) and Sigma(p +- h*q/2), and compare
    against the exact orthogonal 4D formulas (using Sigma_L - Sigma_T, NOT
    Sigma_L' - Sigma_T', in J2^delta and J3^delta).
    """
    ct, st = math.cos(th), math.sin(th)
    ph = np.array([st, 0.0, ct])
    pvec = p * ph
    qh = np.array([0.0, 0.0, 1.0])
    Qp = np.outer(ph, ph)
    Pp = np.eye(3) - Qp
    sT, sL = sig_fn(p)
    # Scalar radial derivatives via independent central FD on |p|
    sTp_p, sLp_p = sig_fn(p + 0.5 * h)
    sTp_m, sLp_m = sig_fn(p - 0.5 * h)
    dsT = (sTp_p - sTp_m) / h
    dsL = (sLp_p - sLp_m) / h

    def _sig_mat(pv: np.ndarray) -> np.ndarray:
        pm = float(np.linalg.norm(pv))
        u = pv / pm
        Q = np.outer(u, u)
        P = np.eye(3) - Q
        a, b = sig_fn(pm)
        return a * P + b * Q

    def _g_mat(pv: np.ndarray) -> np.ndarray:
        pm = float(np.linalg.norm(pv))
        u = pv / pm
        Q = np.outer(u, u)
        P = np.eye(3) - Q
        a, b = sig_fn(pm)
        return (1.0 / (k2 - pm * pm - a)) * P + (1.0 / (k2 - b)) * Q

    GT = 1.0 / (k2 - p * p - sT)
    GL = 1.0 / (k2 - sL)
    Gm = GT * Pp + GL * Qp

    dG_fd = (_g_mat(pvec + 0.5 * h * qh) - _g_mat(pvec - 0.5 * h * qh)) / h
    dSig_fd = (_sig_mat(pvec + 0.5 * h * qh) - _sig_mat(pvec - 0.5 * h * qh)) / h
    dReG_fd = 0.5 * (dG_fd + dG_fd.conj().T)
    dReSig_fd = 0.5 * (dSig_fd + dSig_fd.conj().T)

    Lmat = p * (2.0 * ct * np.eye(3) - np.outer(ph, qh) - np.outer(qh, ph))
    J_src_fd = Gm @ Lmat @ Gm.conj().T - dReG_fd + Gm @ dReSig_fd @ Gm.conj().T
    Jtot_fd = Gm @ dReSig_fd @ Gm.conj().T - 0.5 * (Gm @ dSig_fd @ Gm + Gm.conj().T @ dSig_fd.conj().T @ Gm.conj().T)

    c0 = p * ct * Pp
    c1 = p * ct * Qp
    c2 = p * (np.outer(ph, qh) + np.outer(qh, ph) - 2.0 * ct * Qp)
    c3 = 1j * p * (np.outer(ph, qh) - np.outer(qh, ph))
    bs = [c0, c1, c2, c3]
    nms = [2.0 * p * p * ct * ct, p * p * ct * ct, 2.0 * p * p * st * st, 2.0 * p * p * st * st]

    In = float((GL * np.conj(GT)).imag)
    JD_ex = np.array([4.0 * GT.imag ** 2, 0.0, -2.0 * GL.imag * GT.imag, -In])
    Jd_ex = np.array([
        2.0 * GT.imag * (GT * dsT).imag / p,
        2.0 * GL.imag * (GL * dsL).imag / p,
        (2.0 * GL.imag * GT.imag * (sL.real - sT.real) + (GL * GT).imag * (sL.imag - sT.imag)) / (p * p),
        In * (sL.real - sT.real) / (p * p),
    ])
    Jtot_proj = np.array([np.trace(b.conj().T @ Jtot_fd).real / nm for b, nm in zip(bs, nms)])
    Jsrc_proj = np.array([np.trace(b.conj().T @ J_src_fd).real / nm for b, nm in zip(bs, nms)])
    return {
        "Jd_fd": Jtot_proj,
        "Jd_ex": Jd_ex,
        "Jsrc_fd": Jsrc_proj,
        "Jsrc_ex": JD_ex + Jd_ex,
        "err_d": float(np.max(np.abs(Jtot_proj - Jd_ex))),
        "err_src": float(np.max(np.abs(Jsrc_proj - (JD_ex + Jd_ex)))),
        "err_fd_d_vec": np.abs(Jtot_proj - Jd_ex),
        "err_fd_src_vec": np.abs(Jsrc_proj - (JD_ex + Jd_ex)),
    }


def check_J_delta_projector(p: float, th: float, k2: complex, sig_fn,
                            j2_candidate: float, j3_candidate: float) -> None:
    """Reject erroneous J2^delta / J3^delta projector terms (e.g., Sigma_L' - Sigma_T'
    instead of Sigma_L - Sigma_T) against the independent finite-difference derivative."""
    res = eval_J_src_fd_check(p, th, k2, sig_fn)
    err2 = abs(j2_candidate - float(res["Jd_fd"][2]))
    err3 = abs(j3_candidate - float(res["Jd_fd"][3]))
    if max(err2, err3) > 1e-6:
        raise ValueError(
            f"J2^delta/J3^delta projector mismatch against FD derivative "
            f"(err2={err2:.3e}, err3={err3:.3e}): requires Sigma_L - Sigma_T, not Sigma_L' - Sigma_T'"
        )


def check_bourret_ward(Bmat: np.ndarray, rhoT: np.ndarray, rhoL: np.ndarray,
                       hats: np.ndarray, GamT: np.ndarray, GamL: np.ndarray) -> float:
    """Verify the exact self-consistent Bourret (SCB) Ward identity linking
    extinction rates Gamma_T, Gamma_L to the microscopic transition kernels W^{ab}.
    """
    N = hats.shape[0]
    max_err = 0.0
    for i in range(N):
        gT_w = 0.0
        gL_w = 0.0
        for j in range(N):
            mu = float(hats[i] @ hats[j])
            wTT = Bmat[i, j] * (1.0 + mu * mu) / 4.0
            wTL = Bmat[i, j] * (1.0 - mu * mu) / 2.0
            wLT = wTL
            wLL = Bmat[i, j] * (mu * mu)
            gT_w += 2.0 * rhoT[j] * wTT + rhoL[j] * wTL
            gL_w += 2.0 * rhoT[j] * wLT + rhoL[j] * wLL
        max_err = max(max_err, abs(GamT[i] - gT_w), abs(GamL[i] - gL_w))
    if max_err > 1e-12:
        raise ValueError(f"Bourret Ward identity violated: max_err={max_err:.3e}")
    return max_err


def baxter_y_contact_check(f: float, tau: float) -> tuple[float, float, float]:
    """Return (t, y_from_quadratic, tau*t) verifying Gazzillo-Giacometti Eq. (e1)
    and showing t*tau = y_PY(D) -> 1 only in the dilute limit f -> 0."""
    t = baxter_t_root(f, tau)
    y_quad = (1.0 + f / 2.0) / ((1.0 - f) ** 2) - (f / (1.0 - f)) * t + (f * t * t) / 12.0
    return (t, y_quad, tau * t)


def py_shs_structure_factor_gg(f: float, K: float, tau: float) -> float:
    """Gazzillo & Giacometti (cond-mat/0312359) Eq. (sfact) with K = p*D = 2*X."""
    t = baxter_t_root(f, tau)
    if abs(K) < 1e-10:
        A0 = (1.0 + 2.0 * f - t * f * (1.0 - f)) / ((1.0 - f) ** 2)
        return 1.0 / (A0 * A0)
    qs = t / 12.0
    a = (1.0 + 2.0 * f) / ((1.0 - f) ** 2) - 12.0 * qs * f / (1.0 - f)
    b = -3.0 * f / (2.0 * (1.0 - f) ** 2) + 6.0 * qs * f / (1.0 - f)
    q0 = -1.0 / (2.0 * (1.0 - f)) + qs
    # Exact closed-form I_n(K) = int_0^1 u^n cos(Ku) du, J_n(K) = int_0^1 u^n sin(Ku) du
    sK, cK = math.sin(K), math.cos(K)
    I0 = sK / K
    J0 = (1.0 - cK) / K
    I1 = sK / K + (cK - 1.0) / (K * K)
    J1 = -cK / K + sK / (K * K)
    I2 = sK / K + 2.0 * cK / (K * K) - 2.0 * sK / (K ** 3)
    J2 = -cK / K + 2.0 * sK / (K * K) + 2.0 * (cK - 1.0) / (K ** 3)
    qc = 0.5 * a * I2 + b * I1 + q0 * I0
    qsn = 0.5 * a * J2 + b * J1 + q0 * J0
    return 1.0 / ((1.0 - 12.0 * f * qc) ** 2 + (12.0 * f * qsn) ** 2)


# ---------------------------------------------------------------------------
# Main verification pipeline
# ---------------------------------------------------------------------------

def run_verification(certs: dict[str, Any], check_manifest: bool = True) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    # === THEOREM 1: Exact P+Q decomposition, passivity, 4D basis, Ward & V-RTE-L ===
    px, py, pz = sp.symbols("px py pz", real=True)
    pvec = sp.Matrix([px, py, pz])
    qvec = sp.Matrix([0, 0, 1])
    p2 = px * px + py * py + pz * pz
    Qproj = pvec * pvec.T / p2
    Pproj = sp.eye(3) - Qproj
    assert (Pproj * Pproj - Pproj).applyfunc(sp.cancel) == sp.zeros(3)
    assert (Qproj * Qproj - Qproj).applyfunc(sp.cancel) == sp.zeros(3)
    assert (Pproj * Qproj).applyfunc(sp.cancel) == sp.zeros(3)
    assert (Pproj + Qproj - sp.eye(3)).applyfunc(sp.cancel) == sp.zeros(3)

    # Exact Dyson inverse in P+Q decomposition (Vynck sign convention)
    kb2, sp_perp, sp_par = sp.symbols("kb2 Sigma_perp Sigma_par")
    Ginv_V = p2 * Pproj - kb2 * sp.eye(3) - sp_perp * Pproj - sp_par * Qproj
    G_V_expected = Pproj / (p2 - kb2 - sp_perp) - Qproj / (kb2 + sp_par)
    assert (Ginv_V * G_V_expected - sp.eye(3)).applyfunc(sp.cancel) == sp.zeros(3)

    # Verify Vynck <-> vTS sign dictionary: G_vTS = -G_V with Sigma_vTS = -Sigma_V
    Ginv_vTS = kb2 * sp.eye(3) - p2 * Pproj - (-sp_perp * Pproj - sp_par * Qproj)
    assert (Ginv_vTS + Ginv_V).applyfunc(sp.cancel) == sp.zeros(3)

    # Passivity & ENZ bound check
    eps_re, eps_im = sp.symbols("eps_re eps_im", real=True)
    k0 = sp.symbols("k0", positive=True)
    G_par_V = -1 / (k0 ** 2 * (eps_re + sp.I * eps_im))
    A_par = sp.simplify(sp.im(G_par_V))
    assert sp.simplify(A_par - eps_im / (k0 ** 2 * (eps_re ** 2 + eps_im ** 2))) == 0
    # Bound: A_par <= 1/(k0^2 eps_im), equality at eps_re = 0
    diff_enz = sp.simplify(1 / (k0 ** 2 * eps_im) - A_par)
    assert sp.simplify(diff_enz - eps_re ** 2 / (k0 ** 2 * eps_im * (eps_re ** 2 + eps_im ** 2))) == 0
    enz_test = passive_longitudinal_spectral(0.0, 0.25, 1.0)
    if abs(enz_test - 4.0) > 1e-15:
        raise ValueError(f"ENZ bound test mismatch: {enz_test}")

    # Far-field longitudinal cancellation: check real-space O(r^-3) cancellation
    # int_0^inf p^2 dp / (2pi^2) [ -phat phat / K0^2 + (1/(K0^2 - p^2) - 1/K0^2) Delta_p ]
    # At r >> |K0|^-1, G_L(r) = (1 - 3 rhat rhat)/(4pi K0^2 r^3) and p=0 contour of G_T gives -(1-3rhat rhat)/(4pi K0^2 r^3)
    def G_full_r_zz(rv: float, Kv: mpmath.mpc) -> mpmath.mpc:
        # Exact analytical free-space / constant-K Green's tensor along r = r zhat:
        # G_zz(r) = -(e^{iKr}/(4pi r)) * Q(Kr), which decays as e^{-Im(K) r}!
        x = Kv * rv
        return -(mpmath.exp(1j * x) / (4 * mpmath.pi * rv)) * (2 / (1j * x) + 2 / (x * x))

    Kv = mpmath.mpc("1.2", "0.15")
    g_far_100 = abs(G_full_r_zz(100.0, Kv))
    g_tail_100 = abs(2 / (4 * mpmath.pi * Kv * Kv * 100.0 ** 3))
    ff_ratio = float(g_far_100 / g_tail_100)
    if ff_ratio > 1e-3:
        raise ValueError(f"Far-field longitudinal cancellation failed: ratio={ff_ratio}")

    # Exact 4D orthogonal parity-even current basis & Frobenius Gram matrix
    # Using unit p-hat = (sin t, 0, cos t), q-hat = (0, 0, 1)
    ct, st = sp.symbols("ct st", real=True)
    ph = sp.Matrix([st, 0, ct])
    qh = sp.Matrix([0, 0, 1])
    Qp = ph * ph.T
    Pp = sp.eye(3) - Qp
    chi0 = ct * Pp
    chi1 = ct * Qp
    chi2_orth = ph * qh.T + qh * ph.T - 2 * ct * Qp
    chi3 = sp.I * (ph * qh.T - qh * ph.T)
    basis = [chi0, chi1, chi2_orth, chi3]
    def red(expr):
        return sp.simplify(sp.expand(expr).subs(st ** 2, 1 - ct ** 2).subs(st ** 4, (1 - ct ** 2) ** 2))

    gram = [[red((basis[i].H * basis[j]).trace()) for j in range(4)] for i in range(4)]
    for i in range(4):
        for j in range(4):
            if i != j and gram[i][j] != 0:
                raise ValueError(f"Orthogonal basis Gram[{i},{j}] = {gram[i][j]} != 0")
    expected_norms = [2 * ct ** 2, ct ** 2, 2 * (1 - ct ** 2), 2 * (1 - ct ** 2)]
    for i in range(4):
        if sp.simplify(gram[i][i] - expected_norms[i]) != 0:
            raise ValueError(f"Orthogonal basis norm[{i}] mismatch: {gram[i][i]}")

    # Check exact Poynting selection rule (1/4)Tr[L(p, qhat) . chi_j]
    L_op = 2 * ct * sp.eye(3) - ph * qh.T - qh * ph.T
    chi2_vts = ph * qh.T + qh * ph.T
    poynt = [red(sp.Rational(1, 4) * (L_op * c).trace())
             for c in [chi0, chi1, chi2_vts, chi3]]
    expected_poynt = [ct ** 2, sp.Integer(0), -(1 - ct ** 2) / 2, sp.Integer(0)]
    if poynt != expected_poynt:
        raise ValueError(f"Poynting selection rule mismatch: {poynt}")
    # Also check orthogonalized chi2_orth (since chi1 gives 0, same Poynting flux!)
    poynt_chi2_orth = red(sp.Rational(1, 4) * (L_op * chi2_orth).trace())
    if sp.simplify(poynt_chi2_orth + (1 - ct ** 2) / 2) != 0:
        raise ValueError(f"Orthogonal chi2 Poynting mismatch: {poynt_chi2_orth}")

    # Angular averages check: <cos^2> = 1/3, <-(1-cos^2)/2> = -1/3 -> sigma = (1/6pi^2) int p^4 (J0 - J2) dp
    th = sp.symbols("th", real=True)
    avg0 = sp.integrate(sp.cos(th) ** 2 * sp.sin(th) / 2, (th, 0, sp.pi))
    avg2 = sp.integrate(-sp.sin(th) ** 2 / 2 * sp.sin(th) / 2, (th, 0, sp.pi))
    if avg0 != sp.Rational(1, 3) or avg2 != -sp.Rational(1, 3):
        raise ValueError(f"Angular average mismatch: {avg0}, {avg2}")

    # Reactive Poynting Im(K) selection rule: only chi3 survives contraction with p_k (phi_ki - phi_ik)
    reac = [red((ph.T * (c - c.T) * qh)[0]) for c in [chi0, chi1, chi2_orth, chi3]]
    reac_simplified = reac
    if reac_simplified[:3] != [0, 0, 0] or sp.simplify(reac_simplified[3] - 2 * sp.I * (1 - ct ** 2)) != 0:
        raise ValueError(f"Reactive Poynting selection mismatch: {reac_simplified}")

    # Check 4-block BSE streaming operator S = 1 x p^2 P - p^2 P x 1 at q=0 (using P=diag(1,1,0), Q=diag(0,0,1))
    # For any matrix X, (S . X) = X (p^2 P) - (p^2 P) X
    Xmat = sp.MatrixSymbol("X", 3, 3).as_explicit()
    P_diag = sp.diag(1, 1, 0)
    S_0 = Xmat * (p2 * P_diag) - (p2 * P_diag) * Xmat
    # TT block (0:2,0:2)=0, LL block (2,2)=0, TL block (0:2,2)=-p^2 X_TL, LT block (2,0:2)=+p^2 X_LT
    if S_0[0, 0] != 0 or S_0[2, 2] != 0 or sp.simplify(S_0[0, 2] + p2 * Xmat[0, 2]) != 0 or sp.simplify(S_0[2, 0] - p2 * Xmat[2, 0]) != 0:
        raise ValueError("4-block BSE streaming operator mismatch")

    # V-RTE-L derivation checks from the full-vector Bethe-Salpeter equation
    # 1. Exact bare streaming identity G0^{-1}(p+q/2) - G0^{-1}(p-q/2) + L_vTS(p,q) = 0 (all orders in q)
    qx_s, qy_s, qz_s = sp.symbols("qx qy qz", real=True)
    qv_sym = sp.Matrix([qx_s, qy_s, qz_s])
    pp_s = pvec + qv_sym / 2
    pm_s = pvec - qv_sym / 2
    G0inv_pp = (k0 ** 2 - pp_s.dot(pp_s)) * sp.eye(3) + pp_s * pp_s.T
    G0inv_pm = (k0 ** 2 - pm_s.dot(pm_s)) * sp.eye(3) + pm_s * pm_s.T
    L_full = 2 * pvec.dot(qv_sym) * sp.eye(3) - pvec * qv_sym.T - qv_sym * pvec.T
    if (G0inv_pp - G0inv_pm + L_full).applyfunc(sp.expand) != sp.zeros(3):
        raise ValueError("Exact bare streaming identity G0inv(p+)-G0inv(p-)+L_vTS failed")

    # 2. Exact Poynting flux K_n = (c0/16pi k) Tr[L(p,e_n) phi] + (c0/32pi k) q_i (phi_{in}-phi_{ni})
    phi_sym = sp.MatrixSymbol("phi", 3, 3).as_explicit()
    def _eps3(i: int, j: int, l: int) -> int:
        if (i, j, l) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            return 1
        if (i, j, l) in ((0, 2, 1), (2, 1, 0), (1, 0, 2)):
            return -1
        return 0
    for n_idx in range(3):
        t1 = sum(_eps3(n_idx, i, j) * _eps3(j, l, m) * pm_s[l] * phi_sym[i, m]
                 for i in range(3) for j in range(3) for l in range(3) for m in range(3))
        t2 = sum(_eps3(n_idx, i, j) * _eps3(j, l, m) * pp_s[l] * phi_sym[m, i]
                 for i in range(3) for j in range(3) for l in range(3) for m in range(3))
        en = sp.Matrix([1 if r == n_idx else 0 for r in range(3)])
        Ln = 2 * pvec.dot(en) * sp.eye(3) - pvec * en.T - en * pvec.T
        kn_rhs = sp.Rational(1, 2) * (Ln * phi_sym).trace() + sp.Rational(1, 4) * sum(
            qv_sym[i] * (phi_sym[i, n_idx] - phi_sym[n_idx, i]) for i in range(3)
        )
        if sp.expand((t1 + t2) / 2 - kn_rhs) != 0:
            raise ValueError(f"Exact Poynting flux derivation mismatch at component {n_idx}")

    # 3. Exact J^D, D_G(p), J^{delta G}+J^{delta Sigma} (INDEPENDENT central finite difference on G and Sigma!),
    #    O(q) TL projector-rotation (LHS and RHS), and 4x4 M(mu)
    rng_bse = np.random.default_rng(123399)
    max_bse_alg_err = 0.0
    max_bse_fd_err = 0.0
    k2_fd = 1.3 + 0.0j
    def _sig_nonlocal(pm: float) -> tuple[complex, complex]:
        # Smooth generic nonlocal self-energies with Sigma_L(p) != Sigma_T(p) and nonzero p-derivatives,
        # also satisfying isotropy Sigma_L(0) = Sigma_T(0) = (0.25 - 0.18j) so (Sigma_L-Sigma_T)/p^2 is finite at p->0!
        sT = (0.25 - 0.18j) * math.exp(-0.12 * pm * pm) + (0.07 - 0.05j) * pm * pm / (1.0 + pm * pm)
        sL = (0.25 - 0.18j) * math.exp(-0.12 * pm * pm) + (0.19 - 0.14j) * pm * pm / (1.0 + 0.7 * pm * pm)
        return (sT, sL)

    for _ in range(12):
        GT_v = rng_bse.normal() + 1j * rng_bse.normal()
        GL_v = rng_bse.normal() + 1j * rng_bse.normal()
        pv_n = float(rng_bse.uniform(0.6, 2.8))
        th_n = float(rng_bse.uniform(0.25, 1.3))
        ct_n, st_n = math.cos(th_n), math.sin(th_n)
        ph_n = np.array([st_n, 0.0, ct_n])
        qh_n = np.array([0.0, 0.0, 1.0])
        Qn = np.outer(ph_n, ph_n)
        Pn = np.eye(3) - Qn
        Gn = GT_v * Pn + GL_v * Qn
        c0n = pv_n * ct_n * Pn
        c1n = pv_n * ct_n * Qn
        c2n = pv_n * (np.outer(ph_n, qh_n) + np.outer(qh_n, ph_n) - 2.0 * ct_n * Qn)
        c3n = 1j * pv_n * (np.outer(ph_n, qh_n) - np.outer(qh_n, ph_n))
        bs_n = [c0n, c1n, c2n, c3n]
        nms_n = [2 * pv_n**2 * ct_n**2, pv_n**2 * ct_n**2, 2 * pv_n**2 * st_n**2, 2 * pv_n**2 * st_n**2]
        # J^D check: J0D = 4(Im GT)^2, J1D_orth = 0, J2D = -2 Im GL Im GT, J3D = -Im(GL GT*)
        Ln_m = pv_n * (2.0 * ct_n * np.eye(3) - np.outer(ph_n, qh_n) - np.outer(qh_n, ph_n))
        JDn = Gn @ Ln_m @ Gn.conj().T - 0.5 * (Gn @ Ln_m @ Gn + Gn.conj().T @ Ln_m @ Gn.conj().T)
        JD_proj = [np.trace(b.conj().T @ JDn).real / nm for b, nm in zip(bs_n, nms_n)]
        JD_exact = [4.0 * GT_v.imag**2, 0.0, -2.0 * GL_v.imag * GT_v.imag, -float((GL_v * np.conj(GT_v)).imag)]
        max_bse_alg_err = max(max_bse_alg_err, float(np.max(np.abs(np.array(JD_proj) - np.array(JD_exact)))))
        # D_G(p) action of G (.) G^H in orthogonal basis
        Rn = float((GL_v * np.conj(GT_v)).real)
        In = float((GL_v * np.conj(GT_v)).imag)
        DG_exact = np.array([
            [abs(GT_v)**2, 0.0, 0.0, 0.0],
            [0.0, abs(GL_v)**2, 0.0, 0.0],
            [0.0, 0.0, Rn, -In],
            [0.0, 0.0, In, Rn],
        ])
        for jb in range(4):
            res_b = Gn @ bs_n[jb] @ Gn.conj().T
            col = [np.trace(b.conj().T @ res_b).real / nm for b, nm in zip(bs_n, nms_n)]
            max_bse_alg_err = max(max_bse_alg_err, float(np.max(np.abs(np.array(col) - DG_exact[:, jb]))))
        # Independent finite-difference check of J^{delta G} + J^{delta Sigma} and TOTAL J^src
        # directly from G(p +- h*q/2) and Sigma(p +- h*q/2)!
        fd_res = eval_J_src_fd_check(pv_n, th_n, k2_fd, _sig_nonlocal, h=1e-6)
        max_bse_fd_err = max(max_bse_fd_err, fd_res["err_d"], fd_res["err_src"])
    if max_bse_alg_err > 1e-12:
        raise ValueError(f"4-block BSE orthogonal basis algebra mismatch: {max_bse_alg_err}")
    if max_bse_fd_err > 1e-6:
        raise ValueError(f"Independent FD check of J^src / J^delta failed: {max_bse_fd_err}")
    # Verify (Sigma_L - Sigma_T)/p^2 remains finite at p->0 by isotropy
    sT0, sL0 = _sig_nonlocal(1e-4)
    if abs((sL0 - sT0) / (1e-4 ** 2)) > 1.0:
        raise ValueError("Isotropy limit (Sigma_L - Sigma_T)/p^2 diverged at p->0")
    # Also verify exact J2^delta / J3^delta match FD at reference point
    fd_ref = eval_J_src_fd_check(1.2, 0.7, k2_fd, _sig_nonlocal, h=1e-6)
    check_J_delta_projector(1.2, 0.7, k2_fd, _sig_nonlocal, float(fd_ref["Jd_ex"][2]), float(fd_ref["Jd_ex"][3]))

    # Exact O(q) projector-rotation TL-coupling terms: BOTH LHS (D_{T<-TL}, D_{L<-TL}) and RHS (G_T^rot, G_L^rot)
    gTr_s, gTi_s, gLr_s, gLi_s, ur_s, ui_s, qx_o = sp.symbols("gTr gTi gLr gLi ur ui qx_o", real=True)
    GTr_s, GTi_s, GLr_s, GLi_s, sr_s, si_s = sp.symbols("GTr GTi GLr GLi sr si", real=True)
    p_o = sp.symbols("p_o", positive=True)
    dQ_o = sp.Matrix([[0, 0, qx_o / (2 * p_o)], [0, 0, 0], [qx_o / (2 * p_o), 0, 0]])
    dGinv_o = ((gLr_s + sp.I * gLi_s) - (gTr_s + sp.I * gTi_s)) * dQ_o
    L_tl_o = sp.Matrix([[0, 0, ur_s + sp.I * ui_s], [0, 0, 0], [ur_s - sp.I * ui_s, 0, 0]])
    K_rot = (dGinv_o * L_tl_o + L_tl_o * dGinv_o.H).applyfunc(lambda e: sp.expand(e / (2 * sp.I)))
    D_TT_rot = sp.simplify(K_rot[0, 0] + K_rot[1, 1])
    D_LL_rot = sp.simplify(K_rot[2, 2])
    if sp.simplify(D_TT_rot - (sp.I * qx_o / (2 * p_o)) * ((gTr_s - gLr_s) * ur_s + (gTi_s - gLi_s) * ui_s)) != 0:
        raise ValueError(f"O(q) LHS D_T<-TL mismatch: {D_TT_rot}")
    if sp.simplify(D_LL_rot - (sp.I * qx_o / (2 * p_o)) * ((gTr_s - gLr_s) * ur_s - (gTi_s - gLi_s) * ui_s)) != 0:
        raise ValueError(f"O(q) LHS D_L<-TL mismatch: {D_LL_rot}")
    rot_sum = sp.simplify(D_TT_rot + D_LL_rot)
    if sp.simplify(rot_sum - (-sp.I * qx_o * ur_s * (gLr_s - gTr_s) / p_o)) != 0:
        raise ValueError(f"O(q) TL projector-rotation sum mismatch: {rot_sum}")
    if sp.simplify(rot_sum.subs({gLr_s: p_o**2, gTr_s: 0}) + sp.I * p_o * qx_o * ur_s) != 0:
        raise ValueError("Bare O(q) TL projector-rotation Poynting limit mismatch")
    # RHS projector rotation moved to LHS: G_alpha^{rot} = -RHS_rot
    dG_o = ((GLr_s + sp.I * GLi_s) - (GTr_s + sp.I * GTi_s)) * dQ_o
    S_tl_o = sp.Matrix([[0, 0, sr_s + sp.I * si_s], [0, 0, 0], [sr_s - sp.I * si_s, 0, 0]])
    G_rot_lhs = (S_tl_o * dG_o.H + dG_o * S_tl_o).applyfunc(lambda e: sp.expand(e / (2 * sp.I)))
    G_TT_rot = sp.simplify(G_rot_lhs[0, 0] + G_rot_lhs[1, 1])
    G_LL_rot = sp.simplify(G_rot_lhs[2, 2])
    if sp.simplify(G_TT_rot + (sp.I * qx_o / (2 * p_o)) * ((GLr_s - GTr_s) * sr_s + (GLi_s - GTi_s) * si_s)) != 0:
        raise ValueError(f"O(q) RHS G_T^rot mismatch: {G_TT_rot}")
    if sp.simplify(G_LL_rot + (sp.I * qx_o / (2 * p_o)) * ((GLr_s - GTr_s) * sr_s - (GLi_s - GTi_s) * si_s)) != 0:
        raise ValueError(f"O(q) RHS G_L^rot mismatch: {G_LL_rot}")

    # Exact 4x4 azimuth-averaged angular scattering matrix M(mu) (theta-independent)
    th_m, al_m = 0.73, 1.12
    ct_m, st_m = math.cos(th_m), math.sin(th_m)
    ph_m = np.array([st_m, 0.0, ct_m])
    qh_m = np.array([0.0, 0.0, 1.0])
    e1_m = np.array([ct_m, 0.0, -st_m])
    e2_m = np.array([0.0, 1.0, 0.0])
    def _b4(u_v: np.ndarray) -> list[np.ndarray]:
        c_v = float(u_v @ qh_m)
        Q_v = np.outer(u_v, u_v)
        P_v = np.eye(3) - Q_v
        return [c_v * P_v, c_v * Q_v, np.outer(u_v, qh_m) + np.outer(qh_m, u_v) - 2.0 * c_v * Q_v,
                1j * (np.outer(u_v, qh_m) - np.outer(qh_m, u_v))]
    B0_m = _b4(ph_m)
    nm_m = [2.0 * ct_m**2, ct_m**2, 2.0 * st_m**2, 2.0 * st_m**2]
    phis_m = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    M_num = np.zeros((4, 4), dtype=np.complex128)
    for pv_a in phis_m:
        up_v = math.sin(al_m) * math.cos(pv_a) * e1_m + math.sin(al_m) * math.sin(pv_a) * e2_m + math.cos(al_m) * ph_m
        Bp_m = _b4(up_v)
        for ia in range(4):
            for ib in range(4):
                M_num[ia, ib] += np.trace(B0_m[ia].conj().T @ Bp_m[ib]) / nm_m[ia]
    M_num /= len(phis_m)
    mu_m = math.cos(al_m)
    M_exact = np.array([
        [0.5 * mu_m * (1.0 + mu_m**2), 0.5 * mu_m * (1.0 - mu_m**2), -mu_m * (1.0 - mu_m**2), 0.0],
        [mu_m * (1.0 - mu_m**2), mu_m**3, 2.0 * mu_m * (1.0 - mu_m**2), 0.0],
        [-0.5 * mu_m * (1.0 - mu_m**2), 0.5 * mu_m * (1.0 - mu_m**2), mu_m**3, 0.0],
        [0.0, 0.0, 0.0, mu_m],
    ])
    M_err = float(np.max(np.abs(M_num - M_exact)))
    if M_err > 1e-13:
        raise ValueError(f"4x4 angular scattering matrix M(mu) mismatch: {M_err}")

    # Exact self-consistent Bourret (SCB) Ward identity on a 6-mode 3D wavevector grid
    N_b = 6
    vecs_b = rng_bse.normal(size=(N_b, 3))
    hats_b = vecs_b / np.linalg.norm(vecs_b, axis=1, keepdims=True)
    Bmat_b = np.array([[0.2 * math.exp(-0.5 * float((vecs_b[i] - vecs_b[j]) @ (vecs_b[i] - vecs_b[j])))
                        for j in range(N_b)] for i in range(N_b)])
    rhoT_b = rng_bse.uniform(0.5, 2.0, size=N_b)
    rhoL_b = rng_bse.uniform(0.1, 0.8, size=N_b)
    GamT_b = np.zeros(N_b)
    GamL_b = np.zeros(N_b)
    for i in range(N_b):
        Pi_b = np.eye(3) - np.outer(hats_b[i], hats_b[i])
        Qi_b = np.outer(hats_b[i], hats_b[i])
        negImS = np.zeros((3, 3))
        for j in range(N_b):
            Pj_b = np.eye(3) - np.outer(hats_b[j], hats_b[j])
            Qj_b = np.outer(hats_b[j], hats_b[j])
            negImS += Bmat_b[i, j] * (rhoT_b[j] * Pj_b + rhoL_b[j] * Qj_b)
        GamT_b[i] = float(np.trace(Pi_b @ negImS) / 2.0)
        GamL_b[i] = float(np.trace(Qi_b @ negImS))
    bourret_ward_err = check_bourret_ward(Bmat_b, rhoT_b, rhoL_b, hats_b, GamT_b, GamL_b)

    # Exact dilute-limit recovery of Vynck Eq. (38)/(40) transverse VRTE
    mu_s = sp.symbols("mu_s", real=True)
    nt02_s = sp.symbols("nt02", positive=True)
    inv_ls_ray = sp.integrate(nt02_s / (32 * sp.pi ** 2) * (1 + mu_s ** 2) * 2 * sp.pi, (mu_s, -1, 1))
    if sp.simplify(inv_ls_ray - nt02_s / (6 * sp.pi)) != 0:
        raise ValueError(f"Dilute Rayleigh VRTE recovery mismatch: {inv_ls_ray}")
    # Check Gamma_{T->L}/Gamma_{T->T} vanishes as n -> 0 at fixed correlation length lc=1
    def _tl_ratio(n_dens: float, lc: float = 1.0, k_w: float = 1.0) -> float:
        t0 = 1.0
        # On-shell transverse rate: n*t0^2/(6pi) (times k_w)
        gam_TT = n_dens * t0 * t0 / (6.0 * math.pi)
        # Longitudinal DOS rho_L ~ Gamma_L / k^4 ~ (n*t0^2/(6pi)) / k^3, integrated over B(p') ~ n*t0^2 exp(-lc^2 p'^2/2)
        gam_L = n_dens * t0 * t0 / (6.0 * math.pi) * k_w
        rho_L_est = gam_L / (k_w ** 4)
        # int d^3p'/(2pi)^3 n*t0^2 exp(-lc^2 p'^2/2) * (1/3) * rho_L
        int_B = n_dens * t0 * t0 / ((2.0 * math.pi) ** 1.5 * lc ** 3)
        gam_TL = int_B * (1.0 / 3.0) * rho_L_est / k_w
        return gam_TL / gam_TT
    dilute_tl_ratio_1e4 = _tl_ratio(1e-4)
    if not (dilute_tl_ratio_1e4 < 1e-5):
        raise ValueError(f"Dilute T->L suppression failed: {dilute_tl_ratio_1e4}")

    # V-RTE-L Lyapunov H-theorem check (Q0=100, kl=5 -> E_L/E_T = 20)
    lyap = verify_lyapunov_relaxation(rho_T=1.0, rho_L=20.0, W_TL=0.3, W_TT=1.0, W_LL=0.5)
    if not (lyap["monotone_lyapunov"] and lyap["max_energy_err"] < 1e-14 and lyap["dF0_err"] < 1e-13 and lyap["equipartition_ratio_err"] < 1e-9):
        raise ValueError(f"Lyapunov H-theorem check failed: {lyap}")

    # Irreducible 4-state (T1, T2, L1, L2) kernel converges to global equipartition E_L/E_T = 10
    rho4 = np.array([1.0, 1.0, 10.0, 10.0])
    n0_4 = np.array([1.0, 0.0, 0.0, 2.0])
    W4_irr = np.array([
        [0.0, 0.5, 0.3, 0.0],
        [0.5, 0.0, 0.0, 0.0],
        [0.3, 0.0, 0.0, 0.2],
        [0.0, 0.0, 0.2, 0.0],
    ])
    lyap_irr = verify_irreducible_lyapunov(rho4, W4_irr, n0_4, require_irreducible=True, t_final=45.0)
    EL_ET_irr = (rho4[2] * lyap_irr["n_final"][2] + rho4[3] * lyap_irr["n_final"][3]) / (
        rho4[0] * lyap_irr["n_final"][0] + rho4[1] * lyap_irr["n_final"][1]
    )
    if not (lyap_irr["irreducible"] and lyap_irr["monotone_lyapunov"] and abs(EL_ET_irr - 10.0) < 1e-6):
        raise ValueError(f"Irreducible 4-state Lyapunov check failed: {lyap_irr}, EL/ET={EL_ET_irr}")

    # Reducible 4-state counterexample: coupling ONLY T1 <-> L1 leaves T2, L2 frozen!
    W4_red = np.zeros((4, 4))
    W4_red[0, 2] = W4_red[2, 0] = 0.3
    lyap_red = verify_irreducible_lyapunov(rho4, W4_red, n0_4, require_irreducible=False, t_final=45.0)
    EL_ET_red = (rho4[2] * lyap_red["n_final"][2] + rho4[3] * lyap_red["n_final"][3]) / (
        rho4[0] * lyap_red["n_final"][0] + rho4[1] * lyap_red["n_final"][1]
    )
    if lyap_red["irreducible"] or lyap_red["final_F"] < 10.0 or abs(EL_ET_red - 230.0) > 1e-4:
        raise ValueError(f"Reducible 4-state counterexample unexpected: {lyap_red}, EL/ET={EL_ET_red}")

    summary["thm1_pq_algebra_ok"] = True
    summary["thm1_ff_cancel_ratio_r100"] = float(f"{ff_ratio:.3e}")
    summary["thm1_gram_diag_ok"] = True
    summary["thm1_poynting_avg_J0_J2"] = [str(avg0), str(avg2)]
    summary["thm1_enz_peak_bound_ok"] = True
    summary["thm1_bse_4block_alg_err"] = float(f"{max_bse_alg_err:.3e}")
    summary["thm1_bse_fd_src_err"] = float(f"{max_bse_fd_err:.3e}")
    summary["thm1_M4x4_err"] = float(f"{M_err:.3e}")
    summary["thm1_bourret_ward_err"] = float(f"{bourret_ward_err:.3e}")
    summary["thm1_dilute_vrte_ok"] = True
    summary["thm1_dilute_tl_ratio_1e4"] = float(f"{dilute_tl_ratio_1e4:.3e}")
    summary["thm1_lyapunov_monotone"] = lyap["monotone_lyapunov"]
    summary["thm1_lyapunov_energy_err"] = float(f"{lyap['max_energy_err']:.3e}")
    summary["thm1_equipartition_ratio_err"] = float(f"{lyap['equipartition_ratio_err']:.3e}")
    summary["thm1_irr4_EL_ET"] = round(EL_ET_irr, 6)
    summary["thm1_red4_frozen_F_EL_ET"] = [round(lyap_red["final_F"], 6), round(EL_ET_red, 6)]

    # === THEOREM 2: UV cancellation, universal C2 positivity, min conductivity, Arb roots ===
    a, b, c, d = sp.symbols("a b c d", real=True)
    t_sym = a + sp.I * b
    id72 = sp.simplify(sp.im(t_sym) ** 2 + sp.Rational(1, 2) * sp.re(t_sym ** 2) - sp.Rational(1, 2) * sp.Abs(t_sym) ** 2)
    if id72 != 0:
        raise ValueError(f"Two-dipole UV cancellation failed: {id72}")
    # Check over detuning sweep delta in [-5, 5] for resonant dipole t = +6pi/(2 delta + i) = -6pi/(-2 delta - i)
    max_uv_res = 0.0
    for delta in np.linspace(-5.0, 5.0, 21):
        tv = 6.0 * math.pi / (2.0 * delta + 1j)
        res = abs(tv.imag ** 2 + 0.5 * (tv ** 2).real - 0.5 * (abs(tv) ** 2)) / (abs(tv) ** 2)
        max_uv_res = max(max_uv_res, res)
    if max_uv_res > 1e-14:
        raise ValueError(f"Detuning UV cancellation residual too large: {max_uv_res}")

    # Optical theorem check on vTS Eq. (10): -Im t = (k0 / 6pi) |t|^2, delta=(w-w0)/gamma
    delta_s = sp.symbols("delta", real=True)
    k0_s = sp.symbols("k0", positive=True)
    t_res = -6 * sp.pi / (k0_s * (-2 * delta_s - sp.I))
    ot_diff = sp.simplify(-sp.im(t_res) - k0_s / (6 * sp.pi) * sp.Abs(t_res) ** 2)
    if ot_diff != 0:
        raise ValueError(f"Optical theorem mismatch: {ot_diff}")

    # Universal C2 positivity for arbitrary GL, GT in C
    GL_s = a + sp.I * b
    GT_s = c + sp.I * d
    R_s = sp.re(GL_s * sp.conjugate(GT_s))
    I_s = sp.im(GL_s * sp.conjugate(GT_s))
    J2D_s = -2 * b * d
    C2_s = sp.expand(I_s ** 2 - J2D_s * R_s)
    if sp.simplify(C2_s - (b ** 2 * (c ** 2 + d ** 2) + d ** 2 * (a ** 2 + b ** 2))) != 0:
        raise ValueError("Universal C2 sum-of-squares identity failed")
    # Also verify K_L = K_T = K reproduces vTS Eq. (90) cleanly via real/imag parts
    ke_s, ell_s, p_s = sp.symbols("ke ell p", positive=True)
    K_s = ke_s + sp.I / (2 * ell_s)
    K2_r = ke_s ** 2 - 1 / (4 * ell_s ** 2)
    K2_i = ke_s / ell_s
    K2_abs_s = ke_s ** 2 + 1 / (4 * ell_s ** 2)
    GL_re, GL_im = K2_r / K2_abs_s ** 2, -K2_i / K2_abs_s ** 2
    GT_den = (K2_r - p_s ** 2) ** 2 + K2_i ** 2
    GT_im = -K2_i / GT_den
    GT_abs2 = 1 / GT_den
    C2_eq_lhs = GL_im ** 2 * GT_abs2 + GT_im ** 2 / K2_abs_s ** 2
    C2_eq_rhs = K2_i ** 2 * (GT_abs2 + K2_abs_s ** 2 * GT_abs2 ** 2) / K2_abs_s ** 4
    if sp.cancel(C2_eq_lhs - C2_eq_rhs) != 0:
        raise ValueError("vTS Eq. (90) specialization mismatch")

    # Verify exact 2x2 Kubo solver vs analytical formula for non-equal KL, KT
    j2_num, j3_num, det_num = solve_kubo_2x2(complex(0.3, 0.4), complex(-0.2, 0.7), 0.5)
    if det_num <= 0.0:
        raise ValueError("Expected positive determinant")

    # Verify exact vTS Eq. (86) contour integral & Eq. (96) c4 integral
    f86 = p_s ** 4 / ((p_s ** 2 - K_s ** 2) * (p_s ** 2 - sp.conjugate(K_s) ** 2)) - 1
    I86 = sp.simplify(sp.I * sp.pi * (sp.residue(f86, p_s, K_s) + sp.residue(f86, p_s, -sp.conjugate(K_s))))
    sig_c86 = sp.simplify(sp.Rational(4, 3) / (2 * sp.pi ** 2) * I86)
    if sp.simplify(sig_c86 - ke_s ** 2 * ell_s / (3 * sp.pi) * (1 - 3 / (4 * (ke_s * ell_s) ** 2))) != 0:
        raise ValueError("vTS Eq. (86) contour integral mismatch")

    f4 = p_s ** 2 / ((p_s ** 2 - K_s ** 2) ** 2 * (p_s ** 2 - sp.conjugate(K_s) ** 2) ** 2)
    I4 = sp.simplify(sp.I * sp.pi * (sp.residue(f4, p_s, K_s) + sp.residue(f4, p_s, -sp.conjugate(K_s))) / (2 * sp.pi ** 2))
    q_s = sp.symbols("q", positive=True)
    K2_abs = ke_s ** 2 + 1 / (4 * ell_s ** 2)
    x_s = ke_s * ell_s
    c4_exact = sp.simplify((3 * q_s / (2 * sp.pi * K2_abs ** 2 * ell_s ** 4)) * (1 + K2_abs ** 2 * I4 / (ell_s / (4 * sp.pi))))
    c4_vts = (3 * q_s / (2 * sp.pi)) * (sp.Rational(9, 8) + x_s ** 2 / 2) / (x_s ** 2 + sp.Rational(1, 4)) ** 2
    if sp.simplify(c4_exact - c4_vts) != 0:
        raise ValueError(f"vTS Eq. (96) c4 exact check failed: {sp.simplify(c4_exact - c4_vts)}")

    # Certified Arb enclosures for Theorem 2 constants
    pi_a = flint.arb.pi()
    wl_a = 69 * pi_a / 280
    mob84_a = (3 / pi_a).sqrt()
    mob86_a = flint.arb(3).sqrt() / 2
    lb_x1_a = 3 / (pi_a * (flint.arb(1) + flint.arb("0.25")))
    lb_x05_a = 6 / pi_a
    lb_x035_a = 3 / pi_a * (flint.arb("0.35") ** 2) / ((flint.arb("0.35") ** 2 + flint.arb("0.25")) ** 3)
    lb_peak_x_a = 1 / (2 * flint.arb(2).sqrt())
    lb_peak_val_a = 64 / (9 * pi_a)

    # Check certificates for Theorem 2
    if not arb_contains_float(wl_a, float(certs["thm2_wl_coeff"]), 1e-12):
        raise ValueError("thm2_wl_coeff mismatch")
    if not arb_contains_float(mob84_a, float(certs["thm2_mob_edge_eq84"]), 1e-12):
        raise ValueError("thm2_mob_edge_eq84 mismatch")
    if not arb_contains_float(mob86_a, float(certs["thm2_mob_edge_eq86"]), 1e-12):
        raise ValueError("thm2_mob_edge_eq86 mismatch")
    if not arb_contains_float(lb_x05_a, float(certs["thm2_min_ke_lstar_x05"]), 1e-12):
        raise ValueError("thm2_min_ke_lstar_x05 mismatch (exact value is 6/pi)")
    if not arb_contains_float(lb_peak_val_a, float(certs["thm2_min_ke_lstar_peak"]), 1e-12):
        raise ValueError("thm2_min_ke_lstar_peak mismatch (exact value is 64/(9pi))")

    # Certify exact cubic roots of vTS Eqs. (95)-(96) with Arb sign-change brackets
    cubic_specs = [
        ("0.5", "1.0", "1.0", "4.33"),
        ("1.0", "1.0", "1.0", "1.18"),
        ("2.0", "1.0", "1.0", "0.81"),
        ("5.0", "1.0", "1.0", "0.87"),
        ("1.0", "0.5", "1.0", "1.16"),
    ]
    cubic_out: dict[str, Any] = {}
    for xv, qv, Fv, gval in cubic_specs:
        key = f"x{xv}_q{qv}"
        enc = certify_vts_root(xv, qv, Fv, wl_a, gval)
        cert_val = float(certs["thm2_cubic_roots"][key])
        if not arb_contains_float(enc, cert_val, 1e-10):
            raise ValueError(f"thm2_cubic_roots[{key}] mismatch: cert={cert_val}, arb={enc}")
        lo_s, hi_s = arb_iv_str(enc, 12)
        cubic_out[key] = {"lo": lo_s, "hi": hi_s}

    # Exact crossing & global minimum of vTS Eq. (99) (F=1)
    def f99(xx):
        w = mpmath.pi * 69 / 280
        return 1 / (1 + w / xx) + 1 / (xx * xx + mpmath.mpf("0.25"))

    x_cross99 = mpmath.findroot(lambda xx: f99(xx) - 1, mpmath.mpf("1.73"))
    x_min99 = mpmath.findroot(lambda xx: mpmath.diff(f99, xx), mpmath.mpf("3.65"))
    val_min99 = f99(x_min99)
    if abs(float(x_cross99) - float(certs["thm2_eq99_cross_x"])) > 1e-9:
        raise ValueError("thm2_eq99_cross_x mismatch")
    if abs(float(x_min99) - float(certs["thm2_eq99_min_x"])) > 1e-9:
        raise ValueError("thm2_eq99_min_x mismatch")
    if abs(float(val_min99) - float(certs["thm2_eq99_min_val"])) > 1e-9:
        raise ValueError("thm2_eq99_min_val mismatch")

    summary["thm2_uv_cancel_max_rel"] = float(f"{max_uv_res:.3e}")
    summary["thm2_C2_universal_sos_ok"] = True
    summary["thm2_c4_residue_exact_ok"] = True
    summary["thm2_wl_coeff_69pi_280"] = round(float(wl_a), 10)
    summary["thm2_mob_edges_84_86"] = [round(float(mob84_a), 10), round(float(mob86_a), 10)]
    summary["thm2_min_lb_q1_x1_05_035"] = [round(float(lb_x1_a), 8), round(float(lb_x05_a), 8), round(float(lb_x035_a), 8)]
    summary["thm2_min_lb_peak_x_val"] = [round(float(lb_peak_x_a), 10), round(float(lb_peak_val_a), 10)]
    summary["thm2_cubic_x1_q1"] = float(certs["thm2_cubic_roots"]["x1.0_q1.0"])
    summary["thm2_cubic_x05_q1"] = float(certs["thm2_cubic_roots"]["x0.5_q1.0"])
    summary["thm2_eq99_cross_x"] = round(float(x_cross99), 8)
    summary["thm2_eq99_min_x_val"] = [round(float(x_min99), 8), round(float(val_min99), 8)]

    # === THEOREM 3: PY sticky-hard-sphere & excluded-volume near-field regularization ===
    # Exact Baxter critical point in Arb
    fc_a = (3 * flint.arb(2).sqrt() - 4) / 2
    tauc_a = (2 - flint.arb(2).sqrt()) / 6
    disc_c = (tauc_a + fc_a / (1 - fc_a)) ** 2 - (fc_a / 3) * (1 + fc_a / 2) / ((1 - fc_a) ** 2)
    t_c = 6 * (tauc_a + fc_a / (1 - fc_a)) / fc_a
    A0_c = (1 + 2 * fc_a - t_c * fc_a * (1 - fc_a)) / ((1 - fc_a) ** 2)
    if not (disc_c.contains(0) and A0_c.contains(0)):
        raise ValueError(f"Baxter critical point certification failed: disc={disc_c}, A0={A0_c}")
    if not arb_contains_float(fc_a, float(certs["thm3_baxter_fc"]), 1e-12):
        raise ValueError("thm3_baxter_fc mismatch")
    if not arb_contains_float(tauc_a, float(certs["thm3_baxter_tauc"]), 1e-12):
        raise ValueError("thm3_baxter_tauc mismatch")

    # Wertheim hard-sphere limit & S_M positivity grid
    min_S = 1e100
    for fv in [0.05, 0.14, 0.25, 0.35]:
        # Check compressibility limit as tau -> inf
        S0_hs = py_shs_structure_factor(fv, 0.0, 1e6)
        S0_w = ((1.0 - fv) ** 4) / ((1.0 + 2.0 * fv) ** 2)
        if abs(S0_hs - S0_w) > 1e-5:
            raise ValueError(f"Wertheim compressibility limit failed at f={fv}: {S0_hs} vs {S0_w}")
        for tauv in [0.2, 1.0, 100.0]:
            for Xv in [0.0, 0.5, 1.5, 3.0, 6.0, 15.0, 50.0]:
                sv = py_shs_structure_factor(fv, Xv, tauv)
                min_S = min(min_S, sv)
        # Large-X limit -> 1
        S_big = py_shs_structure_factor(fv, 500.0, 0.2)
        if abs(S_big - 1.0) > 0.05:
            raise ValueError(f"Large-X limit S_M(500)={S_big} did not approach 1")

    # Exact excluded-volume spherical FT: int_{r<D} G_{0,NF}(r) e^{ip.r} d^3r
    # = (1/k^2)[ -phat phat - (j1(pD)/pD)(I - 3 phat phat) ]
    def j1_mp(u):
        return mpmath.sqrt(mpmath.pi / (2 * u)) * mpmath.besselj(mpmath.mpf("1.5"), u)

    def j2_mp(u):
        if u == 0:
            return mpmath.mpf(0)
        return mpmath.sqrt(mpmath.pi / (2 * u)) * mpmath.besselj(mpmath.mpf("2.5"), u)

    max_excl_err = 0.0
    excl_vals = {}
    for pDv in [0.1, 1.0, 5.0, 20.0]:
        u = mpmath.mpf(str(pDv))
        # Direct integral for zz component: -1/3 - 2 int_0^u j2(t)/t dt
        zz_num = -mpmath.mpf(1) / 3 - 2 * mpmath.quad(lambda tt: (tt / 15 if abs(tt) < mpmath.mpf("1e-8") else j2_mp(tt) / tt), [0, u])
        zz_exact = -1 + 2 * j1_mp(u) / u
        xx_num = -mpmath.mpf(1) / 3 + mpmath.quad(lambda tt: (tt / 15 if abs(tt) < mpmath.mpf("1e-8") else j2_mp(tt) / tt), [0, u])
        xx_exact = -j1_mp(u) / u
        err = float(max(abs(zz_num - zz_exact), abs(xx_num - xx_exact)))
        max_excl_err = max(max_excl_err, err)
        excl_vals[str(pDv)] = [round(float(xx_exact), 8), round(float(zz_exact), 8)]
    if max_excl_err > 1e-30:
        raise ValueError(f"Excluded-volume spherical FT mismatch: {max_excl_err}")
    # Check adhesive delta-shell angular integral identity:
    # (1/2) int_{-1}^1 mu^2 e^{i u mu} dmu = j0(u) - 2 j1(u)/u
    u_test = mpmath.mpf("2.3")
    adh_num = mpmath.quad(lambda mu: mpmath.mpf("0.5") * mu * mu * mpmath.cos(u_test * mu), [-1, 1])
    adh_exact = mpmath.sin(u_test) / u_test - 2 * j1_mp(u_test) / u_test
    adh_err = float(abs(adh_num - adh_exact))
    if adh_err > 1e-30:
        raise ValueError(f"Adhesive angular identity mismatch: {adh_err}")

    # Check exact adhesive contact weight t*D/12 (Baxter root t, NOT dilute D/(12*tau))
    # and verify y_PY(D) = tau*t from Gazzillo-Giacometti Eq. (e1)
    y_contact_err = 0.0
    baxter_ratios = {}
    for fv_c, tauv_c in [(0.14, 0.2), (0.2, 0.3), (0.001, 0.2)]:
        t_r, y_q, tau_t = baxter_y_contact_check(fv_c, tauv_c)
        y_contact_err = max(y_contact_err, abs(y_q - tau_t))
        baxter_ratios[f"f{fv_c}_tau{tauv_c}"] = round(tau_t, 6)
    if y_contact_err > 1e-12:
        raise ValueError(f"Baxter y_PY(D) = tau*t identity mismatch: {y_contact_err}")
    if abs(baxter_ratios["f0.001_tau0.2"] - 1.0) > 1e-3:
        raise ValueError(f"Dilute Baxter limit t*tau -> 1 failed: {baxter_ratios['f0.001_tau0.2']}")
    t_f02 = baxter_t_root(0.2, 0.3)
    check_baxter_contact_weight(0.2, 0.3, t_f02 / 12.0)

    # Verify Markkanen-Penttila S_M(f, X, tau) == Gazzillo-Giacometti S_GG(f, 2X, tau) (X = p*a = p*D/2)
    max_s_mp_gg = 0.0
    for X_t in [0.1, 1.0, 3.0, 6.0, 10.0, 20.0]:
        s_mp_v = py_shs_structure_factor(0.2, X_t, 0.3)
        s_gg_v = py_shs_structure_factor_gg(0.2, 2.0 * X_t, 0.3)
        max_s_mp_gg = max(max_s_mp_gg, abs(s_mp_v - s_gg_v))
    if max_s_mp_gg > 1e-11:
        raise ValueError(f"S_MP(X) vs S_GG(2X) mismatch: {max_s_mp_gg}")

    # Verify finite-density continuous exterior part h_2^{cont}(r) != 0 for r > D
    # and exact contact delta weight t*D/12 via inverse sine transform of S(K=pD) - 1 - FT_core - FT_delta
    Ks_b = np.linspace(1e-4, 300.0, 30000)
    S_b = np.array([py_shs_structure_factor(0.2, float(kv) / 2.0, 0.3) for kv in Ks_b])
    FT_core_b = -24.0 * 0.2 * (np.sin(Ks_b) - Ks_b * np.cos(Ks_b)) / (Ks_b ** 3)
    FT_delta_b = 2.0 * 0.2 * t_f02 * np.sin(Ks_b) / Ks_b
    win_b = np.cos(0.5 * math.pi * Ks_b / Ks_b[-1]) ** 2
    base_b = Ks_b * (S_b - 1.0 - FT_core_b - FT_delta_b) * win_b
    h_cont_05 = float(np.trapezoid(base_b * np.sin(Ks_b * 0.5), Ks_b) / (12.0 * math.pi * 0.2 * 0.5))
    h_cont_135 = float(np.trapezoid(base_b * np.sin(Ks_b * 1.35), Ks_b) / (12.0 * math.pi * 0.2 * 1.35))
    if abs(h_cont_05) > 1e-3 or h_cont_135 > -0.04:
        raise ValueError(f"Unexpected PY-SHS h_cont(r): h(0.5D)={h_cont_05}, h(1.35D)={h_cont_135}")
    # Check asymptotic contact delta weight t*D/12 against S(K) - S_HS(K) at K=300
    s_300 = py_shs_structure_factor(0.2, 150.0, 0.3)
    s_hs_300 = py_shs_structure_factor(0.2, 150.0, 1e8)
    asymp_ratio_t = (s_300 - s_hs_300) * 300.0 / (2.0 * 0.2 * t_f02)
    if abs(asymp_ratio_t - math.sin(300.0)) > 0.03:
        raise ValueError(f"Asymptotic contact delta weight t*D/12 check failed: {asymp_ratio_t} vs {math.sin(300.0)}")

    # Check exact adhesive contact longitudinal scaling at fixed (f, tau), kD=0.02 vs kD=0.04 (scales as (kD)^-2)
    def adh_par_amp(kD: float, f: float = 0.2, tau: float = 0.3) -> float:
        # |G_0^par(D) - G_0^perp(D)| * t(f,tau) * D^3 / 12 (exact finite-density weight tD/12!)
        t_loc = baxter_t_root(f, tau)
        x = kD
        GP = -mpmath.exp(1j * x) / (4 * mpmath.pi) * (1 - 1 / (1j * x) - 1 / (x * x))
        GQ = -mpmath.exp(1j * x) / (4 * mpmath.pi) * (2 / (1j * x) + 2 / (x * x))
        diff_abs = abs(GQ - GP)
        return float(t_loc * diff_abs / 12.0)

    ratio_kD = adh_par_amp(0.02) / adh_par_amp(0.04)
    if not (3.95 < ratio_kD < 4.05):
        raise ValueError(f"Adhesive t*D^3/12 (G_par - G_perp) scaling mismatch: {ratio_kD}")

    summary["thm3_baxter_fc_tauc"] = [round(float(fc_a), 10), round(float(tauc_a), 10)]
    summary["thm3_baxter_y_contact_err"] = float(f"{y_contact_err:.3e}")
    summary["thm3_baxter_t_tau_f014_f02_dilute"] = [
        baxter_ratios["f0.14_tau0.2"], baxter_ratios["f0.2_tau0.3"], baxter_ratios["f0.001_tau0.2"]
    ]
    summary["thm3_s_mp_gg_max_err"] = float(f"{max_s_mp_gg:.3e}")
    summary["thm3_h_cont_05D_135D"] = [round(h_cont_05, 6), round(h_cont_135, 5)]
    summary["thm3_py_shs_min_S"] = round(min_S, 8)
    summary["thm3_excl_ft_max_err"] = float(f"{max_excl_err:.3e}")
    summary["thm3_excl_ft_pD20_xx_zz"] = excl_vals["20.0"]
    summary["thm3_adh_angular_err"] = float(f"{adh_err:.3e}")
    summary["thm3_adh_nearfield_ratio_kD02_04"] = round(ratio_kD, 6)

    # === THEOREM 4: Verbatim audits of 4 published OA arXiv papers ===
    # 4.1 Vynck et al. (2023) arXiv:2106.13892v2
    # Eq.(31) vs Eq.(162) delta argument
    k0v, qv, kp0v = sp.symbols("k0v qv kp0v")
    k_a, kp_a, kap_a, kapp_a = k0v + qv / 2, k0v - qv / 2, kp0v + qv / 2, kp0v - qv / 2
    d_eq31 = sp.simplify(k_a - kap_a - kp_a - kapp_a)
    d_eq162 = sp.simplify(k_a - kp_a - kap_a + kapp_a)
    if d_eq162 != 0 or sp.simplify(d_eq31 - (qv - 2 * kp0v)) != 0:
        raise ValueError("Vynck Eq. (31)/(162) delta audit failed")
    # Eq.(155) dressed Maxwell-Garnett Green tensor exact identity
    emg, eh, k_s, k0_m = sp.symbols("emg eh k k0")
    rho_a = sp.symbols("rho_alpha")
    # Clausius-Mossotti: rho*alpha_0 = 3*(emg - eh)/(emg + 2*eh)
    cm = 3 * (emg - eh) / (emg + 2 * eh)
    kh2 = k0_m ** 2 * eh
    kmg2 = k0_m ** 2 * emg
    # Transverse component of G_h = 1/(k^2 - kh^2), G_MG = 1/(k^2 - kmg^2)
    Gh_T = 1 / (k_s ** 2 - kh2)
    Gmg_T = 1 / (k_s ** 2 - kmg2)
    lhs_155_T = sp.simplify((1 / (1 - cm / 3 - cm * kh2 * Gh_T)) * (Gh_T + 1 / (3 * kh2)))
    rhs_155_T = sp.simplify(((emg + 2 * eh) / (3 * eh)) ** 2 * (Gmg_T + emg / (emg + 2 * eh) / kmg2))
    # Longitudinal component: G_h_L = -1/kh^2, G_MG_L = -1/kmg^2
    lhs_155_L = sp.simplify((1 / (1 - cm / 3 - cm * kh2 * (-1 / kh2))) * (-1 / kh2 + 1 / (3 * kh2)))
    rhs_155_L = sp.simplify(((emg + 2 * eh) / (3 * eh)) ** 2 * (-1 / kmg2 + emg / (emg + 2 * eh) / kmg2))
    if sp.simplify(lhs_155_T - rhs_155_T) != 0 or sp.simplify(lhs_155_L - rhs_155_L) != 0:
        raise ValueError("Vynck Eq. (155) dressed MG Green tensor audit failed")
    # Eq.(40) prefactor check: (1/2 from Tr P=2) * (pi from Im G) * (1/2 from delta(k^2-kr^2)) / (2pi)^3 = 1/(32 pi^2)
    pref_40 = sp.Rational(1, 2) * sp.pi / ((2 * sp.pi) ** 3) * sp.Rational(1, 2)
    if pref_40 != 1 / (32 * sp.pi ** 2):
        raise ValueError("Vynck Eq. (40) prefactor check failed")

    # 4.2 van Tiggelen & Skipetrov (2021) arXiv:2012.11210v2
    # Eq.(93)/(94) at ke*l=0.5, q=1: exact 6/pi vs printed 2.19
    vts_219_err = abs(2.19 - float(lb_x05_a))
    if vts_219_err < 0.25:
        raise ValueError("Expected discrepancy between printed 2.19 and exact 6/pi")
    # Eq.(113) magnetic Green tensor exact sign audit at r = r xhat, col 2 (dipole along z)
    xx_s, yy_s, zz_s = sp.symbols("xx yy zz", real=True)
    kk_s, rr_s = sp.symbols("kk rr", positive=True)
    rrr = sp.sqrt(xx_s ** 2 + yy_s ** 2 + zz_s ** 2)
    gg = sp.exp(sp.I * kk_s * rrr) / (4 * sp.pi * rrr)
    Ez = -(gg + sp.diff(gg, zz_s, zz_s) / kk_s ** 2)
    Ex = -sp.diff(gg, xx_s, zz_s) / kk_s ** 2
    By_exact = sp.simplify(((sp.diff(Ex, zz_s) - sp.diff(Ez, xx_s)) / (sp.I * kk_s)).subs({xx_s: rr_s, yy_s: 0, zz_s: 0}))
    P_kr = 1 - 1 / (sp.I * kk_s * rr_s) - 1 / (kk_s * rr_s) ** 2
    By_vts113 = sp.simplify(-sp.I * (-kk_s / (4 * sp.pi)) * (-1) * sp.exp(sp.I * kk_s * rr_s) * (1 - P_kr))
    if sp.simplify(By_exact + By_vts113) != 0:
        raise ValueError("vTS Eq. (113) sign-flip audit failed")

    # 4.3 Markkanen & Penttila (2023) arXiv:2311.12851v1
    # Check Eq.(6) inverted f against Sec. 3 verbatim Mie mfps (f=0.1, 0.2, 0.3)
    mfp_01, mfp_02, mfp_03 = 2.762, 1.381, 0.921
    inv_f_ratio_2 = abs((mfp_01 / mfp_02) - 2.0)
    inv_f_ratio_3 = abs((mfp_01 / mfp_03) - 3.0)
    if inv_f_ratio_2 > 0.005 or inv_f_ratio_3 > 0.005:
        raise ValueError("Markkanen Sec. 3 1/f scaling check failed")
    # Table 1 carbon at f=0.2: l_SSF=0.46 um, lambda=0.65 um
    carbon_kl_ratio = 0.46 / 0.65
    if not (carbon_kl_ratio < 0.75):
        raise ValueError("Carbon breakdown ratio check failed")

    # 4.4 Wang & Zhao (2018) arXiv:1807.09953v1
    # SM Eq.(2)/(20) trace check vs exact SM Eq.(4)
    u_s, mu_s = sp.symbols("u mu", real=True)
    j0_s = sp.sin(u_s) / u_s
    j1_s = sp.sin(u_s) / u_s ** 2 - sp.cos(u_s) / u_s
    tr_eq2 = sp.simplify(2 * (j1_s / u_s) + (j0_s - j1_s / u_s))
    tr_eq4 = sp.simplify(2 * (j1_s / u_s) + (j0_s - 2 * j1_s / u_s))
    if sp.simplify(tr_eq2 - (j0_s + j1_s / u_s)) != 0 or sp.simplify(tr_eq4 - j0_s) != 0:
        raise ValueError("Wang & Zhao SM Eq. (2)/(4) trace audit failed")
    # SM Eq.(24) Wertheim direct correlation function missing +24*delta*sin(u)/u^5 check
    fv_s = sp.symbols("fv", positive=True)
    al_s = (1 + 2 * fv_s) ** 2 / (1 - fv_s) ** 4
    be_s = -6 * fv_s * (1 + fv_s / 2) ** 2 / (1 - fv_s) ** 4
    de_s = fv_s * al_s / 2
    # Evaluate numerically at small u = 0.05, f = 0.2
    u0 = mpmath.mpf("0.05")
    fv0 = mpmath.mpf("0.2")
    al0 = (1 + 2 * fv0) ** 2 / (1 - fv0) ** 4
    be0 = -6 * fv0 * (1 + fv0 / 2) ** 2 / (1 - fv0) ** 4
    de0 = fv0 * al0 / 2
    C_wz_printed = 24 * fv0 * (
        (al0 + be0 + de0) / u0 ** 2 * mpmath.cos(u0)
        - (al0 + 2 * be0 + 4 * de0) / u0 ** 3 * mpmath.sin(u0)
        - 2 * (be0 + 6 * de0) / u0 ** 4 * mpmath.cos(u0)
        + 2 * be0 / u0 ** 4
        + 24 * de0 / u0 ** 6 * (mpmath.cos(u0) - 1)
    )
    C_wertheim_exact = C_wz_printed + 24 * fv0 * (24 * de0 * mpmath.sin(u0) / u0 ** 5)
    # Note sign convention: exact int n0 c(r) e^{ip.r} d^3r = +C_wertheim_exact -> limit u->0 is 1 - al0
    target_c0 = 1 - al0
    wz_err_u005 = float(abs(C_wz_printed - target_c0))
    ex_err_u005 = float(abs(C_wertheim_exact - target_c0))
    if not (wz_err_u005 > 1e5 and ex_err_u005 < 0.02):
        raise ValueError(f"Wang & Zhao SM Eq. (24) audit unexpected: printed_err={wz_err_u005}, exact_err={ex_err_u005}")

    # Check exact u->0 limit symbolically of C_wertheim_exact
    c_u0_sym = sp.limit(
        24 * fv_s * (
            (al_s + be_s + de_s) / u_s ** 2 * sp.cos(u_s)
            - (al_s + 2 * be_s + 4 * de_s) / u_s ** 3 * sp.sin(u_s)
            - 2 * (be_s + 6 * de_s) / u_s ** 4 * sp.cos(u_s)
            + 2 * be_s / u_s ** 4
            + 24 * de_s * sp.sin(u_s) / u_s ** 5
            + 24 * de_s / u_s ** 6 * (sp.cos(u_s) - 1)
        ),
        u_s,
        0,
    )
    if sp.simplify(c_u0_sym - (1 - al_s)) != 0:
        raise ValueError(f"Exact Wertheim u->0 limit mismatch: {sp.simplify(c_u0_sym)}")

    summary["thm4_vynck_eq31_155_40_ok"] = True
    summary["thm4_vts_eq93_printed_vs_exact"] = [2.19, round(float(lb_x05_a), 6)]
    summary["thm4_vts_eq113_sign_flip_ok"] = True
    summary["thm4_markkanen_eq6_inv_f_err"] = round(max(inv_f_ratio_2, inv_f_ratio_3), 5)
    summary["thm4_markkanen_carbon_l_over_lam"] = round(carbon_kl_ratio, 4)
    summary["thm4_wz_eq2_trace_mismatch_ok"] = True
    summary["thm4_wz_eq24_div_err_u005"] = round(wz_err_u005, 1)
    summary["thm4_wz_eq24_fixed_err_u005"] = round(ex_err_u005, 6)

    # === SECTION 5: Independent 3D Coupled-Dipole Maxwell Verification ===
    # 5(a) Exact 2-dipole optical theorem / Ward identity: -Im T = T^dag (-Im G0) T
    k_sim = 1.0
    delta_sim = -0.25
    t_sim = -6.0 * math.pi / (k_sim * (-2.0 * delta_sim - 1j))
    pos2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.9]], dtype=np.float64)
    T2 = solve_coupled_dipoles(pos2, k_sim, t_sim, include_near_field=True)
    # Build Im G0 matrix (diagonal block Im G0(0) = -k/(6pi) I; off-diag Im G0(r_ij))
    ImG0_2 = np.zeros((6, 6), dtype=np.complex128)
    for i in range(2):
        ImG0_2[3 * i:3 * i + 3, 3 * i:3 * i + 3] = -(k_sim / (6.0 * math.pi)) * np.eye(3)
    G12 = dyadic_g0_vts(pos2[0] - pos2[1], k_sim, include_near_field=True)
    ImG0_2[0:3, 3:6] = G12.imag
    ImG0_2[3:6, 0:3] = G12.imag
    lhs_ot = -(T2 - T2.conj().T) / (2j)
    rhs_ot = T2.conj().T @ (-ImG0_2) @ T2
    ot_2dip_err = float(np.linalg.norm(lhs_ot - rhs_ot) / np.linalg.norm(lhs_ot))
    if ot_2dip_err > 1e-13:
        raise ValueError(f"2-dipole optical theorem Ward identity failed: err={ot_2dip_err}")

    # 5(b) Check far-field-only truncation: algebraically satisfies its OWN fake Im G0_FF
    # identity, YET violates POSITIVITY of -Im G0_FF (negative LDOS / unphysical gain!)
    # and violates the TRUE physical Ward identity against -Im G0_full!
    T2_ff = solve_coupled_dipoles(pos2, k_sim, t_sim, include_near_field=False)
    ImG0_2_ff = np.zeros((6, 6), dtype=np.complex128)
    for i in range(2):
        ImG0_2_ff[3 * i:3 * i + 3, 3 * i:3 * i + 3] = -(k_sim / (6.0 * math.pi)) * np.eye(3)
    G12_ff = dyadic_g0_vts(pos2[0] - pos2[1], k_sim, include_near_field=False)
    ImG0_2_ff[0:3, 3:6] = G12_ff.imag
    ImG0_2_ff[3:6, 0:3] = G12_ff.imag
    lhs_ff = -(T2_ff - T2_ff.conj().T) / (2j)
    rhs_ff_true = T2_ff.conj().T @ (-ImG0_2) @ T2_ff
    ot_2dip_ff_err = float(np.linalg.norm(lhs_ff - rhs_ff_true) / np.linalg.norm(lhs_ff))
    if ot_2dip_ff_err < 0.05:
        raise ValueError(f"Expected far-field-only truncation to violate TRUE 2-dipole Ward identity: {ot_2dip_ff_err}")

    # Check eigenvalues of -Im G0_2 (must be PSD for full G0, vs negative eigenvalue for FF-only!)
    min_eig_full = float(np.min(np.linalg.eigvalsh(-ImG0_2)))
    min_eig_ff = float(np.min(np.linalg.eigvalsh(-ImG0_2_ff)))
    if not (min_eig_full >= -1e-14 and min_eig_ff < -1e-3):
        raise ValueError(f"Unexpected Im G0 positivity: full={min_eig_full}, ff={min_eig_ff}")

    # 5(c) Multi-realization 3D ensemble: M=48 dipoles, n/k^3 = 0.08, D = 1.1/k
    # Compare Poisson vs hard-sphere vs sticky-pair ensembles, full G0 vs FF-only
    M_ens = 48
    n_target = 0.08
    R_ens = ((3.0 * M_ens) / (4.0 * math.pi * n_target)) ** (1.0 / 3.0)
    D_ens = 1.1
    n_real = 6
    delta_ens = -0.5
    t_ens = -6.0 * math.pi / (k_sim * (-2.0 * delta_ens - 1j))

    ens_stats: dict[str, Any] = {}
    for m_idx, mode in enumerate(["poisson", "hard_sphere", "sticky_pair"]):
        rng = np.random.default_rng(123300 + m_idx * 100)
        im_tr_full = []
        im_tr_ff = []
        neg_full = 0
        neg_ff = 0
        for _ in range(n_real):
            pos = generate_correlated_positions(rng, M_ens, R_ens, mode, D_ens)
            Tf = solve_coupled_dipoles(pos, k_sim, t_ens, include_near_field=True)
            Tff = solve_coupled_dipoles(pos, k_sim, t_ens, include_near_field=False)
            for i in range(M_ens):
                v_f = float(np.trace(Tf[3 * i:3 * i + 3, 3 * i:3 * i + 3]).imag)
                v_ff = float(np.trace(Tff[3 * i:3 * i + 3, 3 * i:3 * i + 3]).imag)
                im_tr_full.append(v_f)
                im_tr_ff.append(v_ff)
                if v_f > 1e-12:
                    neg_full += 1
                if v_ff > 1e-12:
                    neg_ff += 1
        mean_im_full = float(np.mean(im_tr_full))
        mean_im_ff = float(np.mean(im_tr_ff))
        # Longitudinal DOLS ratio from vTS Eq. (20), (108): -Im(1/K_L^2) * k^2 = -(n/3k^2) <Im Tr T_mm>
        dols_enh = -(n_target / 3.0) * mean_im_full
        ens_stats[mode] = {
            "mean_im_tr_Tmm_full": round(mean_im_full, 6),
            "mean_im_tr_Tmm_ff": round(mean_im_ff, 6),
            "passivity_viol_full": neg_full,
            "passivity_viol_ff": neg_ff,
            "dols_factor_full": round(dols_enh, 6),
            "n_samples": M_ens * n_real,
        }
        if neg_full != 0:
            raise ValueError(f"Full dyadic G0 violated passivity in mode={mode}: {neg_full}")

    summary["sec5_2dip_ward_err_full"] = float(f"{ot_2dip_err:.3e}")
    summary["sec5_2dip_ward_err_ff"] = round(ot_2dip_ff_err, 6)
    summary["sec5_2dip_min_eig_full"] = round(min_eig_full, 8)
    summary["sec5_2dip_min_eig_ff"] = round(min_eig_ff, 8)
    summary["sec5_isa_im_tr_Tmm"] = round(float(3.0 * t_ens.imag), 6)
    summary["sec5_poisson_im_tr_full"] = ens_stats["poisson"]["mean_im_tr_Tmm_full"]
    summary["sec5_hardsphere_im_tr_full"] = ens_stats["hard_sphere"]["mean_im_tr_Tmm_full"]
    summary["sec5_stickypair_im_tr_full"] = ens_stats["sticky_pair"]["mean_im_tr_Tmm_full"]
    summary["sec5_passivity_viol_full_total"] = sum(v["passivity_viol_full"] for v in ens_stats.values())
    summary["sec5_passivity_viol_ff_total"] = sum(v["passivity_viol_ff"] for v in ens_stats.values())

    # === Verify manifest.json SHA-256 digests (if present) ===
    manifest_path = ROOT / "manifest.json"
    if check_manifest and manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = m["files"]
        ok_count = 0
        for rel, meta in sorted(files.items()):
            p = ROOT / rel
            if not p.exists():
                raise ValueError(f"Manifest file missing: {rel}")
            data = p.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if sha != meta["sha256"]:
                raise ValueError(f"Manifest SHA-256 mismatch for {rel}")
            if len(data) != meta["bytes"]:
                raise ValueError(f"Manifest byte count mismatch for {rel}")
            ok_count += 1
        summary["manifest_sha256_ok"] = f"{ok_count}/{len(files)}"

    return {"summary": summary, "cubic_enclosures": cubic_out, "ensemble": ens_stats, "excl_vals": excl_vals}


def main() -> None:
    certs_path = ROOT / "data" / "certificates.json"
    certs = json.loads(certs_path.read_text(encoding="utf-8"))
    res = run_verification(certs, check_manifest=True)
    summary = res["summary"]
    print("=== PC-1233 VERIFICATION ===")
    print("THEOREM 1 (P+Q, BSE->V-RTE-L Bourret closure, 4D basis, Ward, irreducible Lyapunov): PASS")
    print(f"  ff_cancel_ratio(r=100)={summary['thm1_ff_cancel_ratio_r100']:.3e}, bse_4block_err={summary['thm1_bse_4block_alg_err']:.3e}, bse_fd_err={summary['thm1_bse_fd_src_err']:.3e}, M4x4_err={summary['thm1_M4x4_err']:.3e}, bourret_ward_err={summary['thm1_bourret_ward_err']:.3e}")
    print(f"  dilute_tl_ratio(n=1e-4)={summary['thm1_dilute_tl_ratio_1e4']:.3e}, lyapunov_energy_err={summary['thm1_lyapunov_energy_err']:.3e}, eq_ratio_err={summary['thm1_equipartition_ratio_err']:.3e}")
    print(f"  irr4_EL/ET={summary['thm1_irr4_EL_ET']} vs red4_counterexample(F_inf,EL/ET)={summary['thm1_red4_frozen_F_EL_ET']}")
    print("THEOREM 2 (UV cancel, C2>=0 for distinct GL/GT, vTS Eqs.89-91 floor, Arb roots): PASS")
    print(f"  UV_cancel_max_rel={summary['thm2_uv_cancel_max_rel']:.3e}, 69pi/280={summary['thm2_wl_coeff_69pi_280']}, mob_edges={summary['thm2_mob_edges_84_86']}")
    print(f"  min_lb(q=1, x=1/0.5/0.35)={summary['thm2_min_lb_q1_x1_05_035']}, peak={summary['thm2_min_lb_peak_x_val']}")
    print(f"  eq99_cross_x={summary['thm2_eq99_cross_x']}, eq99_min={summary['thm2_eq99_min_x_val']}")
    for k, v in res["cubic_enclosures"].items():
        print(f"  cubic[{k}] in [{v['lo']}, {v['hi']}]")
    print("THEOREM 3 (PY-SHS Baxter critical point, tD/12 contact + h_cont, excl-vol FT): PASS")
    print(f"  Baxter (f_c, tau_c)={summary['thm3_baxter_fc_tauc']}, t*tau(0.14/0.2/dilute)={summary['thm3_baxter_t_tau_f014_f02_dilute']}, y_err={summary['thm3_baxter_y_contact_err']:.3e}")
    print(f"  S_MP/GG_err={summary['thm3_s_mp_gg_max_err']:.3e}, h_cont(0.5D,1.35D)={summary['thm3_h_cont_05D_135D']}, min_S_grid={summary['thm3_py_shs_min_S']}, excl_ft_err={summary['thm3_excl_ft_max_err']:.3e}")
    print(f"  excl_ft(pD=20)[xx,zz]={summary['thm3_excl_ft_pD20_xx_zz']}, adh_ang_err={summary['thm3_adh_angular_err']:.3e}")
    print("THEOREM 4 (Verbatim audit of 4 OA arXiv papers): PASS")
    print(f"  vTS Eq(93) printed vs exact 6/pi={summary['thm4_vts_eq93_printed_vs_exact']}, Markkanen carbon l/lam={summary['thm4_markkanen_carbon_l_over_lam']}")
    print(f"  Wang&Zhao SM Eq(24) err@u=0.05 printed={summary['thm4_wz_eq24_div_err_u005']} vs fixed={summary['thm4_wz_eq24_fixed_err_u005']}")
    print("SECTION 5 (3D coupled-dipole Maxwell, M=48, 3 correlation ensembles): PASS")
    print(f"  2-dip Ward err full={summary['sec5_2dip_ward_err_full']:.3e} vs FF={summary['sec5_2dip_ward_err_ff']}, min_eig(-Im G0) full={summary['sec5_2dip_min_eig_full']} vs FF={summary['sec5_2dip_min_eig_ff']}")
    for mode, st in res["ensemble"].items():
        print(f"  {mode:12s}: <Im Tr T_mm> full={st['mean_im_tr_Tmm_full']} (viol={st['passivity_viol_full']}/{st['n_samples']}), ff={st['mean_im_tr_Tmm_ff']} (viol={st['passivity_viol_ff']}/{st['n_samples']}), DOLS={st['dols_factor_full']}")
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))
    print("PASS PC-1233 VERIFICATION")


if __name__ == "__main__":
    main()
