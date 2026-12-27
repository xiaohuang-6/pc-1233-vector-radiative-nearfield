# PC-1233 — Vector Radiative Transfer Theory Incorporating Longitudinal Near-Field Channels

Reproducible verification package accompanying a **partial result** for [PC-1233](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1233) (*Vector radiative transfer theory incorporating longitudinal near-field channels in correlated disordered media*).

## Contents

- `proof.md` — Complete mathematical monograph (Theorems 1–4 and Section 5), honest scope statement (restricting the closed transport claim to $q=0$ relaxation, the $O(q)$ linear-response 4-channel current equation, and dilute transverse VRTE), verbatim equation/table audit of four directly opened OA arXiv papers, and 2003–2026 literature synthesis (11 directly opened arXiv sources).
- `verify.py` — Independent verification script using `sympy` exact algebra/residues, `python-flint` (Arb) certified interval enclosures (using `**`, avoiding `arb.pow`), 50-dps `mpmath` quadrature, independent central finite-difference checks of $\mathbf{G}(\mathbf{p}\pm h\mathbf{q}/2)$ and $\boldsymbol{\Sigma}(\mathbf{p}\pm h\mathbf{q}/2)$, and deterministic `numpy` 3D coupled-dipole Maxwell solves (`M=48`, 6 realizations each across Poisson, hard-sphere, and sticky-pair ensembles).
- `verify.sh` — Single-command deterministic entry point (`PYTHONDONTWRITEBYTECODE=1`, single-thread BLAS).
- `tamper_test.py` — 20/20 adversarial tamper suite asserting both rejection and exact expected error substrings across certificates, passivity, Kubo floor, Baxter spinodal, finite-density contact weight `tD/12`, Bourret Ward identity, irreducibility of Lyapunov relaxation, erroneous $\Sigma_L'-\Sigma_T'$ projector derivative in $J_2^\delta/J_3^\delta$, and manifest SHA-256 checks.
- `data/certificates.json` — Certified constants re-derived independently by `verify.py`.
- `check_output.txt` & `summary.json` — Canonical output and parsed `SUMMARY_JSON` emitted by `verify.sh` (byte-identical across double-run and fresh remote clean-clone replay).
- `log.md` — Research audit trail documenting all verified catches and corrections.
- `manifest.json` — `pc-manifest/1` SHA-256 digests and byte counts for all tracked files (excluding itself).
- `trace/events.jsonl` — Redacted timestamped research trajectory.

## Key Results Verified

1. **Theorem 1 (Exact $\mathbf{P}\oplus\mathbf{Q}$ BSE projection, closed $O(q)$ linear-response current equation, $q=0$ irreducible Lyapunov $H$-theorem, dilute transverse VRTE):** Exact sign dictionary between `arXiv:2106.13892v2` and `arXiv:2012.11210v2`, ENZ longitudinal spectral bound, far-field $O(r^{-3})$ cancellation (`3.703e-5` at $r=100$), four-block BSE projection under Bourret closures (C1)–(C4) giving explicit microscopic kernels $W^{\alpha\beta}$, extinction rates/lifetimes $\Gamma_\alpha, \tau_\alpha$ (Bourret Ward err `2.220e-16`), Poynting flux $\mathbf{K}=\mathbf{K}_{TT}+\mathbf{K}_{TL}+\mathbf{K}_{\mathrm{asym}}$, explicit LHS and RHS projector-rotation terms $\mathcal{D}_{\alpha\leftarrow TL}, \mathcal{G}_\alpha^{\mathrm{rot}}, \mathcal{G}_\alpha^{\mathrm{rad}}$ (explicitly noting that general closed spatially inhomogeneous $T$–$L$ radiative transfer equations have **not** been derived), the closed $O(q)$ linear-response 4-channel current equation with corrected $\Sigma_L-\Sigma_T$ in $J_2^\delta, J_3^\delta$ (verified via independent central finite differences of $\mathbf{G}(\mathbf{p}\pm h\mathbf{q}/2)$ and $\boldsymbol{\Sigma}(\mathbf{p}\pm h\mathbf{q}/2)$) and $\theta$-independent $4\times 4$ $\mathbf{M}(\mu)$ (err `3.331e-16`), dilute-limit recovery of Vynck Eqs. (38)/(40) ($T\to L$ ratio `2.116e-6` at $n=10^{-4}$), and monotone $q=0$ Lyapunov decay requiring **irreducibility** of the full kernel ($E_L/E_T \to 10.0$ vs. reducible counterexample frozen at $F_\infty=20.045455$, $E_L/E_T=230$).
2. **Theorem 2 (UV cancellation, $C_2 \ge 0$ for distinct $G_L, G_T$, Arb cubic roots):** Exact two-dipole UV cancellation for all $t\in\mathbb{C}$ (detuning sweep max rel `1.300e-16`); explicitly credits the floor $\sigma > U|G_L(p)G_T(p)|$ (with separate $G_L, G_T$) to **van Tiggelen & Skipetrov (`arXiv:2012.11210v2`, Eqs. (89)–(91))**, adding the sum-of-squares positivity proof $C_2(p) = (\operatorname{Im} G_L)^2|G_T|^2 + (\operatorname{Im} G_T)^2|G_L|^2 \ge 0$ for arbitrary $K_L(p)\neq K_T(p)$, exact $c_4(x)$ residue proof, spurious-root crossover $x_* = 3.42886\ldots$, and certified Arb enclosures for five physical roots of Eqs. (95)–(96).
3. **Theorem 3 (PY-SHS & excluded-volume regularization):** Exact Baxter critical point $(f_c,\tau_c) = \bigl(\frac{3\sqrt{2}-4}{2}, \frac{2-\sqrt{2}}{6}\bigr)$, exact finite-density contact delta weight $tD/12$ (with $t$ solving Baxter's quadratic, $\tau t = y_{\mathrm{PY}}(D)$ err `1.199e-14`; dilute $D/(12\tau)$ only as $f\to 0$), nonzero continuous exterior part $h_2^{\mathrm{cont}}(r)$ for $r>D$ ($h_2^{\mathrm{cont}}(0.5D)=0.000000$, $h_2^{\mathrm{cont}}(1.35D)=-0.06962$), exact cross-check $S_M(f,X,\tau)=S_{\mathrm{GG}}(f,2X,\tau)$ (err `1.332e-15`), exact spherical-exclusion Fourier transform (`3.746e-35` max error), and adhesive delta-shell angular kernel (`1.670e-52` error).
4. **Theorem 4 (Verbatim paper audits):** Verified real equation/table discrepancies in `arXiv:2106.13892v2` (Eq. (31) delta sign), `arXiv:2012.11210v2` (printed `2.19` vs. exact `6/\pi = 1.909859` at $k_e\ell=1/2, q=1$; Eq. (113) overall `-1` sign flip), `arXiv:2311.12851v1` (Eq. (6) inverted $f$; Eq. (8) sign `2a-s`), and `arXiv:1807.09953v1` (SM Eqs. (2)/(20) missing factor `2`; SM Eq. (24) missing $+24\delta\sin u/u^5$ causing error `8,816,325.5` at $u=0.05$, plus $u=4pa$ vs. $2pa$).
5. **Section 5 (3D coupled-dipole Maxwell, 864 dipoles):** Full dyadic $\mathbf{G}_0$ achieves `0/864` passivity violations (2-dipole Ward err `3.139e-16`), whereas far-field transverse-only $\mathbf{G}_0^{\mathrm{FF}}$ exhibits `103/864` negative-LDOS violations (2-dipole Ward err `0.842349`, $\lambda_{\min}(-\operatorname{Im}\mathbf{G}_0^{\mathrm{FF}}) = -0.01620966$). Sticky-pair short-range order amplifies the longitudinal DOLS factor by `+73.3%` over Poisson (`1.282509` vs. `0.740121`).

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
PYTHONDONTWRITEBYTECODE=1 python3 -B tamper_test.py
```

Dependencies: Python 3.13, `sympy`, `mpmath`, `python-flint`, `numpy`.
