# PC-1233 — Vector Radiative Transfer Theory Incorporating Longitudinal Near-Field Channels

Reproducible verification package accompanying a **partial result** for [PC-1233](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1233) (*Vector radiative transfer theory incorporating longitudinal near-field channels in correlated disordered media*).

## Contents

- `proof.md` — Complete mathematical monograph (Theorems 1–4 and Section 5), honest scope statement, verbatim equation/table audit of four directly opened OA arXiv papers, and 2018–2026 literature synthesis (10 directly opened arXiv HTML sources).
- `verify.py` — Independent verification script using `sympy` exact algebra/residues, `python-flint` (Arb) certified interval enclosures (using `**`, avoiding `arb.pow`), 50-dps `mpmath` quadrature, and deterministic `numpy` 3D coupled-dipole Maxwell solves (`M=48`, 6 realizations each across Poisson, hard-sphere, and sticky-pair ensembles).
- `verify.sh` — Single-command deterministic entry point (`PYTHONDONTWRITEBYTECODE=1`, single-thread BLAS).
- `tamper_test.py` — 16/16 adversarial tamper suite asserting both rejection and exact expected error substrings across certificates, passivity, Kubo floor, Baxter spinodal, Lyapunov stability, and manifest SHA-256 checks.
- `data/certificates.json` — Certified constants re-derived independently by `verify.py`.
- `check_output.txt` & `summary.json` — Canonical output and parsed `SUMMARY_JSON` emitted by `verify.sh` (byte-identical across double-run and fresh remote clean-clone replay).
- `log.md` — Research audit trail documenting all verified catches and corrections.
- `manifest.json` — `pc-manifest/1` SHA-256 digests and byte counts for all tracked files (excluding itself).
- `trace/events.jsonl` — Redacted timestamped research trajectory.

## Key Results Verified

1. **Theorem 1 (Exact $\mathbf{P}\oplus\mathbf{Q}$ BSE, passivity, 4D orthogonal basis, V-RTE-L Lyapunov $H$-theorem):** Exact sign dictionary between `arXiv:2106.13892v2` and `arXiv:2012.11210v2`, ENZ longitudinal spectral bound, far-field $O(r^{-3})$ cancellation (`3.703e-5` at $r=100$), diagonal Frobenius Gram matrix for the 4D parity-even current basis, Poynting selection rule $\sigma = \frac{1}{6\pi^2}\int_0^\infty p^4(J_0 - J_2)\,dp$, and monotone Lyapunov decay to $E_L/E_T = N_L/N_T$ (energy err `1.110e-16`, ratio err `3.553e-15`).
2. **Theorem 2 (UV cancellation, universal $C_2 \ge 0$, Arb cubic roots):** Exact two-dipole UV cancellation for all $t\in\mathbb{C}$ (detuning sweep max rel `1.300e-16`), universal sum-of-squares positivity $C_2(p) = (\operatorname{Im} G_L)^2|G_T|^2 + (\operatorname{Im} G_T)^2|G_L|^2 \ge 0$ for arbitrary $K_L(p)\neq K_T(p)$, exact $c_4(x)$ residue proof, spurious-root crossover $x_* = 3.42886\ldots$, and certified Arb enclosures for five physical roots of Eqs. (95)–(96).
3. **Theorem 3 (PY-SHS & excluded-volume regularization):** Exact Baxter critical point $(f_c,\tau_c) = \bigl(\frac{3\sqrt{2}-4}{2}, \frac{2-\sqrt{2}}{6}\bigr)$, exact closed-form spherical-exclusion Fourier transform (`3.746e-35` max error), and exact adhesive delta-shell angular kernel (`1.670e-52` error).
4. **Theorem 4 (Verbatim paper audits):** Verified real equation/table discrepancies in `arXiv:2106.13892v2` (Eq. (31) delta sign), `arXiv:2012.11210v2` (printed `2.19` vs. exact `6/\pi = 1.909859` at $k_e\ell=1/2, q=1$; Eq. (113) overall `-1` sign flip), `arXiv:2311.12851v1` (Eq. (6) inverted $f$; Eq. (8) sign `2a-s`), and `arXiv:1807.09953v1` (SM Eqs. (2)/(20) missing factor `2`; SM Eq. (24) missing $+24\delta\sin u/u^5$ causing error `8,816,325.5` at $u=0.05$, plus $u=4pa$ vs. $2pa$).
5. **Section 5 (3D coupled-dipole Maxwell, 864 dipoles):** Full dyadic $\mathbf{G}_0$ achieves `0/864` passivity violations (2-dipole Ward err `3.139e-16`), whereas far-field transverse-only $\mathbf{G}_0^{\mathrm{FF}}$ exhibits `103/864` negative-LDOS violations (2-dipole Ward err `0.842349`, $\lambda_{\min}(-\operatorname{Im}\mathbf{G}_0^{\mathrm{FF}}) = -0.01620966$). Sticky-pair short-range order amplifies the longitudinal DOLS factor by `+73.3%` over Poisson (`1.282509` vs. `0.740121`).

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 -B tamper_test.py
```

Dependencies: Python 3.13, `sympy`, `mpmath`, `python-flint`, `numpy`.
