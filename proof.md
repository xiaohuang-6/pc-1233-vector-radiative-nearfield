# Vector Radiative Transfer Theory Incorporating Longitudinal Near-Field Channels in Correlated Disordered Media

## Problem Statement and Scope

**Problem (`PC-1233`, founding collection, *Optics & photonics / Photonic band gaps & disorder*, V6, no official checker):**
> Can radiative transfer for light in dense correlated disordered media be extended to include near-field longitudinal coupling between scatterers?

Primary source cited in the problem statement: K. Vynck, R. Pierrat, R. Carminati, L. S. Froufe-Pérez, F. Scheffold, R. Sapienza, S. Vignolini, and J. J. Sáenz, *Light in correlated disordered media*, Rev. Mod. Phys. **95**, 045003 (2023) (`arXiv:2106.13892v2`), specifically Sec. II.1.4 (Eqs. (26)–(31)), Appendix A–B (Eqs. (144)–(164)), and Sec. VII.1 (*Near-field-mediated mesoscopic transport in 3D high-index correlated media*).

**Honest scope statement (partial result):** We establish an exact, self-contained mathematical and numerical foundation extending vector radiative transfer theory (VRTE) to retain the full longitudinal ($\parallel$) and longitudinal–transverse interference ($\perp\parallel, \parallel\perp$) sectors of the dyadic Green's tensor and four-point Bethe–Salpeter equation (BSE) in statistically homogeneous, isotropic, passive correlated media. Specifically, we prove: (1) the exact $\mathbf{P}\oplus\mathbf{Q}$ Dyson–BSE block decomposition, passivity/ENZ spectral bounds, far-field $O(r^{-3})$ longitudinal cancellation, the 4-dimensional orthogonal parity-even diffusion-current basis and Poynting selection rules, the coupled $T\leftrightarrow L$ kinetic equation with a strict Lyapunov $H$-theorem, and energy-velocity / radiative-force renormalization; (2) exact two-dipole UV cancellation, a universal sum-of-squares positivity theorem generalizing van Tiggelen and Skipetrov's minimum-conductivity floor to arbitrary nonlocal $K_L(p)\neq K_T(p)$, certified Arb enclosures for the exact cubic self-consistent equation (identifying its spurious pole-hugging root for $k_e\ell > 3.42886\ldots$), and an analytic $K_L/K_T$ suppression mechanism; (3) exact Percus–Yevick sticky-hard-sphere (PY-SHS) compressibility/critical-point structure and exact closed-form excluded-volume spherical Fourier transforms proving how finite particle diameter $D=2a$ and surface adhesion $\tau^{-1}$ regularize the point-dipole UV divergence without ad hoc cutoffs; (4) a line-by-line symbolic and numerical audit of published equations and tables across four directly opened OA arXiv papers (2018–2023), uncovering genuine typos/errata with verified proofs; and (5) an independent deterministic 3D coupled-dipole Maxwell verification across 864 dipoles in Poisson, hard-sphere, and sticky-pair ensembles comparing full dyadic $\mathbf{G}_0$ against far-field transverse-only $\mathbf{G}_0^{\mathrm{FF}}$.

**What remains open:** We do **not** establish a closed, non-perturbative, exact continuum-Maxwell VRTE for arbitrary finite-size high-index Mie inclusions with $n$-point correlations ($n \ge 3$), do **not** prove all-orders cancellation of point-dipole UV singularities beyond two-dipole diagrams, and do **not** resolve the exact critical exponent or finite-size boundary layer of the 3D electromagnetic Anderson transition (active 2024–2026 numerical and experimental literature: Skipetrov & Sokolov 2025, Yamilov, Cao & Skipetrov 2025, Grynko & Förstner 2026, Goïcoechea et al. 2026, Lucas, Miniatura & Skipetrov 2026, Prado, Bachelard, Kaiser & Pinheiro 2026).

---

## Theorem 1: Exact Longitudinal–Transverse Decomposition, Passivity, Four-Channel Current Basis, and Coupled Kinetic Equation

### 1(a). Exact $\mathbf{P}\oplus\mathbf{Q}$ Resolvent, Sign Dictionary, Passivity, and Far-Field Cancellation

Consider a statistically homogeneous, isotropic, non-magnetic ($\mu(\mathbf{r})=1$), passive disordered medium at frequency $\omega = k_0 c_0$ with time dependence $e^{-i\omega t}$ and auxiliary uniform background permittivity $\epsilon_b$ ($k_b^2 = k_0^2 \epsilon_b$, $\operatorname{Im} k_b^2 \ge 0$). For every wavevector $\mathbf{p}\in\mathbb{R}^3\setminus\{0\}$ with unit vector $\hat{\mathbf{p}} = \mathbf{p}/|\mathbf{p}|$, define the transverse and longitudinal projectors:
$$\mathbf{P}(\hat{\mathbf{p}}) = \mathbf{1} - \hat{\mathbf{p}}\otimes\hat{\mathbf{p}}, \qquad \mathbf{Q}(\hat{\mathbf{p}}) = \hat{\mathbf{p}}\otimes\hat{\mathbf{p}}.$$
These satisfy exact orthogonal-projection identities verified symbolically in `verify.py`:
$$\mathbf{P}^2 = \mathbf{P}, \qquad \mathbf{Q}^2 = \mathbf{Q}, \qquad \mathbf{P}\mathbf{Q} = \mathbf{Q}\mathbf{P} = \mathbf{0}, \qquad \mathbf{P} + \mathbf{Q} = \mathbf{1}, \qquad \operatorname{Tr}\mathbf{P} = 2, \qquad \operatorname{Tr}\mathbf{Q} = 1.$$

By statistical isotropy, the Fourier-space self-energy decomposes as $\boldsymbol{\Sigma}(\mathbf{p}) = \Sigma_\perp(p)\mathbf{P}(\hat{\mathbf{p}}) + \Sigma_\parallel(p)\mathbf{Q}(\hat{\mathbf{p}})$ with complex effective permittivities $\epsilon_{\mathrm{eff},\alpha}(k_0,p) = \epsilon_b + k_0^{-2}\Sigma_{V,\alpha}(k_0,p)$ ($\alpha\in\{\perp,\parallel\}$).

**Exact convention dictionary between Vynck et al. (`arXiv:2106.13892v2`) and van Tiggelen & Skipetrov (`arXiv:2012.11210v2`):**

| Quantity | Vynck et al. (2023) | van Tiggelen & Skipetrov (2021) | Relation |
| :--- | :--- | :--- | :--- |
| Wave operator | $p^2\mathbf{P} - k_b^2\mathbf{1} - \boldsymbol{\Sigma}_V$ | $k^2\mathbf{1} - p^2\mathbf{P} - \boldsymbol{\Sigma}_{\mathrm{vTS}}$ | $\mathcal{L}_{\mathrm{vTS}} = -\mathcal{L}_V$ |
| Dyson Green tensor | $\langle\mathbf{G}_V(\mathbf{p})\rangle = G_{V,\perp}\mathbf{P} + G_{V,\parallel}\mathbf{Q}$ | $\mathbf{G}_{\mathrm{vTS}}(\mathbf{p}) = G_T\mathbf{P} + G_L\mathbf{Q}$ | $\mathbf{G}_{\mathrm{vTS}} = -\mathbf{G}_V$ |
| Self-energy | $\boldsymbol{\Sigma}_V = k_0^2(\boldsymbol{\epsilon}_{\mathrm{eff}} - \epsilon_b\mathbf{1})$ | $\boldsymbol{\Sigma}_{\mathrm{vTS}} = k^2(\mathbf{1} - \boldsymbol{\epsilon}_{\mathrm{eff}})$ | $\boldsymbol{\Sigma}_{\mathrm{vTS}} = -\boldsymbol{\Sigma}_V$ |
| Spectral tensor ($\succeq 0$) | $+\operatorname{Im}\langle\mathbf{G}_V(\mathbf{p})\rangle$ | $-\operatorname{Im}\mathbf{G}_{\mathrm{vTS}}(\mathbf{p})$ | Identical |
| Effective $K_\parallel^2(p)$ | $k_b^2 + \Sigma_{V,\parallel}(p)$ | $k^2 - \Sigma_L(p)$ | $k_0^2\epsilon_{\mathrm{eff},\parallel}(p)$ |

Directly inverting the $\mathbf{P}\oplus\mathbf{Q}$ block-diagonal operator yields (in Vynck convention):
$$\langle\mathbf{G}_V(k_0,\mathbf{p})\rangle = \frac{\mathbf{P}(\hat{\mathbf{p}})}{p^2 - k_b^2 - \Sigma_{V,\perp}(k_0,p)} - \frac{\mathbf{Q}(\hat{\mathbf{p}})}{k_b^2 + \Sigma_{V,\parallel}(k_0,p)}.$$

**Proposition 1.1 (Universal passivity and longitudinal ENZ spectral bound).** *Let the medium be passive in the sense that $\operatorname{Im}[k_b^2 + \Sigma_{V,\alpha}(k_0,p)] = k_0^2\operatorname{Im}\epsilon_{\mathrm{eff},\alpha}(k_0,p) \ge 0$ for $\alpha\in\{\perp,\parallel\}$ and all $p > 0$. Then the spectral tensor $\mathbf{A}(k_0,\mathbf{p}) = \operatorname{Im}\langle\mathbf{G}_V(k_0,\mathbf{p})\rangle$ is positive semidefinite ($\mathbf{A} \succeq 0$) everywhere in $\mathbb{R}^3\setminus\{0\}$, with eigenvalues:*
$$A_\perp(k_0,p) = \frac{k_0^2\operatorname{Im}\epsilon_{\mathrm{eff},\perp}}{\bigl(p^2 - k_0^2\operatorname{Re}\epsilon_{\mathrm{eff},\perp}\bigr)^2 + \bigl(k_0^2\operatorname{Im}\epsilon_{\mathrm{eff},\perp}\bigr)^2} \ge 0, \qquad A_\parallel(k_0,p) = \frac{\operatorname{Im}\epsilon_{\mathrm{eff},\parallel}}{k_0^2\bigl|\epsilon_{\mathrm{eff},\parallel}\bigr|^2} \ge 0.$$
*Moreover, for any fixed $\operatorname{Im}\epsilon_{\mathrm{eff},\parallel} > 0$, $A_\parallel$ satisfies the sharp epsilon-near-zero (ENZ) upper bound:*
$$A_\parallel(k_0,p) \le \frac{1}{k_0^2\operatorname{Im}\epsilon_{\mathrm{eff},\parallel}}, \qquad \text{with equality iff } \operatorname{Re}\epsilon_{\mathrm{eff},\parallel}(k_0,p) = 0,$$
*since $\bigl(k_0^2\operatorname{Im}\epsilon_{\mathrm{eff},\parallel}\bigr)^{-1} - A_\parallel = \frac{(\operatorname{Re}\epsilon_{\mathrm{eff},\parallel})^2}{k_0^2\operatorname{Im}\epsilon_{\mathrm{eff},\parallel}|\epsilon_{\mathrm{eff},\parallel}|^2} \ge 0$.*

Crucially, even for a **strictly lossless** random dielectric ($\operatorname{Im}\epsilon(\mathbf{r}) = 0$), elastic scattering couples longitudinal and transverse modes so that $\operatorname{Im}\epsilon_{\mathrm{eff},\parallel}(k_0,p) > 0$, generating a strictly positive longitudinal density of states (DOLS) far off the transverse mass shell $p \approx k_r$ (cf. `arXiv:2012.11210v2`, Sec. III.4, and `arXiv:1807.09953v1`, Eq. (1)).

**Proposition 1.2 (Exact far-field longitudinal cancellation and near-field dominance).** *Suppose $\boldsymbol{\Sigma}(\mathbf{p})$ is continuous at $\mathbf{p}=0$ (which forces isotropy $K_\perp(0) = K_\parallel(0) \equiv K_0 \neq 0$, because $\hat{\mathbf{p}}\otimes\hat{\mathbf{p}}$ has no limit as $\mathbf{p}\to 0$) and has a finite limit $K_\parallel(\infty) \neq 0$ as $p\to\infty$. Then in real space (vTS convention, $\mathbf{G}_{\mathrm{vTS}} = -\mathbf{G}_V$):*
1. *Near field ($r \to 0$):* $\mathbf{G}_\parallel(k,\mathbf{r}) = \frac{\delta(\mathbf{r})}{3K_\parallel^2(\infty)}\mathbf{1} + \frac{1 - 3\hat{\mathbf{r}}\otimes\hat{\mathbf{r}}}{4\pi K_\parallel^2(\infty)r^3} + \mathbf{D}(\mathbf{r})$, where $\mathbf{D}$ is the Fourier transform of $\hat{\mathbf{p}}\otimes\hat{\mathbf{p}}\bigl(K_\parallel^{-2}(p) - K_\parallel^{-2}(\infty)\bigr)$ and is regular at $\mathbf{r}=0$ when the difference decays faster than $p^{-3}$. Since $\mathbf{G}_\perp = O(r^{-1})$, the longitudinal part dominates as $r^{-3}$ for $|K_\parallel(\infty)|r \ll 1$.
2. *Far field ($r \to \infty$):* Writing $\mathbf{G}_\parallel(k,\mathbf{r}) \sim \frac{1 - 3\hat{\mathbf{r}}\otimes\hat{\mathbf{r}}}{4\pi K_0^2 r^3}$ and isolating the $p=0$ pole of $\mathbf{G}_\perp(k,\mathbf{r})$ via the upper-half-plane contour $\Gamma$ yields an exact opposite term $(-\nabla^2 + \nabla\otimes\nabla)\frac{1}{4\pi K_0^2 r} = -\frac{1 - 3\hat{\mathbf{r}}\otimes\hat{\mathbf{r}}}{4\pi K_0^2 r^3}$ (for $r>0$). Because $K_\perp(0) = K_\parallel(0) = K_0$, the algebraic $O(r^{-3})$ far-field longitudinal tail cancels identically, leaving only the exponentially damped transverse wave $\sim \mathbf{P}(\hat{\mathbf{r}}) e^{iK_\perp r}/(4\pi r)$. Numerical check for $K_0 = 1.2 + 0.15i$ at $r = 100$: $|G_{zz}(r)| / |G_{\parallel,\mathrm{tail}}(r)| = 3.703\times 10^{-5}$.

### 1(b). Full Four-Block Bethe–Salpeter Equation and Exact 4D Orthogonal Current Basis

Dropping the transverse truncation $\mathbf{C} \mapsto \mathbf{C}_\perp$ in Vynck et al. Eq. (159) keeps all four polarization sectors $(TT, LL, TL, LT)$ of the Wigner coherence matrix $\mathbf{L}(\mathbf{p},\mathbf{q}) = \mathbf{C}(\mathbf{p}+\mathbf{q}/2, \mathbf{p}-\mathbf{q}/2)$. Writing the matrix contraction $(\mathbf{A}\otimes\mathbf{B})\cdot\mathbf{X} = \mathbf{A}\mathbf{X}\mathbf{B}^T$ (or $\mathbf{A}\cdot\mathbf{X}\cdot\mathbf{B}$ in vTS's convention $(\mathbf{A}\mathbf{B})_{ij|kl}=A_{ik}B_{lj}$), the exact streaming operator at $\mathbf{q} = \mathbf{0}$ acts on any $3\times 3$ coherence matrix $\mathbf{X}$ as:
$$\mathcal{S}_0(\mathbf{X}) = \mathbf{X}\bigl(p^2\mathbf{P}(\hat{\mathbf{p}})\bigr) - \bigl(p^2\mathbf{P}(\hat{\mathbf{p}})\bigr)\mathbf{X}.$$
Evaluating $\mathcal{S}_0$ in an orthonormal frame with $\hat{\mathbf{p}} = \hat{\mathbf{e}}_3$ ($\mathbf{P}=\operatorname{diag}(1,1,0)$, $\mathbf{Q}=\operatorname{diag}(0,0,1)$) gives the exact block structure (verified symbolically in `verify.py`):
$$\mathcal{S}_0\begin{pmatrix}\mathbf{X}_{TT} & \mathbf{X}_{TL} \\ \mathbf{X}_{LT} & X_{LL}\end{pmatrix} = \begin{pmatrix}\mathbf{0} & -p^2\mathbf{X}_{TL} \\ +p^2\mathbf{X}_{LT} & 0\end{pmatrix}.$$
This exposes the exact microscopic physics of all four sectors:
- **$TT$ sector:** $\mathcal{S}_0 = 0$; $O(q)$ term is $-2\mathbf{p}\cdot\mathbf{q}$, producing standard ballistic streaming $\mathbf{u}\cdot\nabla_{\mathbf{r}}$.
- **$LL$ sector:** $\mathcal{S}_0 = 0$ and the $O(q)$ streaming term vanishes identically (zero ballistic group velocity; pure longitudinal excitations move only by scattering/mode conversion).
- **$TL$ and $LT$ sectors:** $\mathcal{S}_0 = \mp p^2 \neq 0$, so $TL/LT$ coherences relax on the optical-wavelength scale $p^{-1}$ rather than $\ell_e$, yet remain nonzero at $O(q)$ through the Drude interference term $\mathbf{J}^D_{TL}$ and therefore generate a real Poynting flux!

**Theorem 1.3 (Exact 4D orthogonal parity-even current basis and Poynting selection rule).** *In an isotropic, parity-invariant medium without external magnetic field, let $\mathbf{J}(\mathbf{p},\mathbf{q})$ be any $3\times 3$ Hermitian matrix that is linear in $\mathbf{q}$, odd in $\mathbf{p}$, and parity-even (ruling out the pseudotensor $i\epsilon_{ijk}q_k$). Then $\mathbf{J}$ lies in a unique 4-dimensional real vector space spanned by the mutually Frobenius-orthogonal basis (with $\cos\theta = \hat{\mathbf{p}}\cdot\hat{\mathbf{q}}$):*
$$\tilde{\chi}^0 = \cos\theta\,\mathbf{P}(\hat{\mathbf{p}}), \quad \tilde{\chi}^1 = \cos\theta\,\mathbf{Q}(\hat{\mathbf{p}}), \quad \tilde{\chi}^2 = \hat{\mathbf{p}}\hat{\mathbf{q}} + \hat{\mathbf{q}}\hat{\mathbf{p}} - 2\cos\theta\,\mathbf{Q}(\hat{\mathbf{p}}), \quad \tilde{\chi}^3 = i(\hat{\mathbf{p}}\hat{\mathbf{q}} - \hat{\mathbf{q}}\hat{\mathbf{p}}).$$
*Its exact Frobenius Gram matrix $G_{ab} = \operatorname{Tr}[(\tilde{\chi}^a)^\dagger \tilde{\chi}^b]$ is strictly diagonal (verified symbolically in `verify.py`):*
$$G = \operatorname{diag}\bigl(2\cos^2\theta,\; \cos^2\theta,\; 2\sin^2\theta,\; 2\sin^2\theta\bigr).$$
*(Note that vTS Eq. (46) uses $\chi^2_{\mathrm{vTS}} = \tilde{\chi}^2 + 2\tilde{\chi}^1 = \hat{\mathbf{p}}\hat{\mathbf{q}} + \hat{\mathbf{q}}\hat{\mathbf{p}}$, which is non-orthogonal to $\tilde{\chi}^1$; replacing it by $\tilde{\chi}^2$ diagonalizes the basis without altering any Poynting flux.)*

*Under the exact cycle-averaged electromagnetic Poynting operator $\mathbf{L}_{ij}(\mathbf{p},\hat{\mathbf{q}}) = 2(\mathbf{p}\cdot\hat{\mathbf{q}})\delta_{ij} - p_i\hat{q}_j - \hat{q}_i p_j$ and the reactive Poynting operator $\operatorname{Im}\mathbf{K}$ (`arXiv:2012.11210v2`, Eqs. (41), (44), (47)–(48)), SymPy yields the exact selection rules:*
$$\frac{1}{4}\operatorname{Tr}\bigl[\mathbf{L}(\mathbf{p},\hat{\mathbf{q}})\cdot(\tilde{\chi}^0, \tilde{\chi}^1, \tilde{\chi}^2, \tilde{\chi}^3)\bigr] = p\Bigl(\cos^2\theta,\; 0,\; -\tfrac{1}{2}\sin^2\theta,\; 0\Bigr),$$
$$\hat{\mathbf{p}}\cdot\bigl(\tilde{\chi}^a - (\tilde{\chi}^a)^T\bigr)\cdot\hat{\mathbf{q}} = \bigl(0,\; 0,\; 0,\; 2i\sin^2\theta\bigr).$$
*Integrating over the unit sphere $\langle\cos^2\theta\rangle = \frac{1}{3}$ and $\langle -\frac{1}{2}\sin^2\theta\rangle = -\frac{1}{3}$ proves the exact Kubo conductivity formula (matching vTS Eq. (81) with $\chi_a = p\tilde{\chi}_a$):*
$$\sigma \equiv \pi N(k)D(k) = \frac{1}{6\pi^2}\int_0^\infty dp\,p^4\bigl[J_0(p) - J_2(p)\bigr].$$
Hence: (i) $J_0$ transports transverse waves (peaking along $\nabla\rho$, $\propto\cos^2\theta$); (ii) pure longitudinal $J_1$ carries zero real or reactive Poynting flux; (iii) $J_2$ carries real Poynting flux **exclusively via $T$–$L$ interference** (peaking orthogonal to $\nabla\rho$, $\propto\sin^2\theta$); and (iv) antisymmetric $T$–$L$ interference $J_3$ carries only reactive Poynting flux $\operatorname{Im}(\mathbf{E}\times\mathbf{B}^*)$, yet couples to $J_2$ under interference (Theorem 2).

### 1(c). Exact Generalized Ward Identity, Coupled V-RTE-L, and Strict Lyapunov $H$-Theorem

Let $\rho_T(\mathbf{p}) = -\operatorname{Im} G_T(k,\mathbf{p}) \ge 0$ and $\rho_L(\mathbf{p}) = -\operatorname{Im} G_L(k,\mathbf{p}) \ge 0$ be the transverse and longitudinal spectral densities (DOS weights). When the microscopic self-energy and irreducible four-point vertex satisfy the full-vector Ward–Takahashi identity (`arXiv:2012.11210v2`, Eq. (1)),
$$-\operatorname{Im}\boldsymbol{\Sigma}(k+i0^+,\mathbf{p}) = \int\frac{d^3\mathbf{p}'}{(2\pi)^3}\,\mathbf{U}_{\mathbf{p}\mathbf{p}'}(k)\cdot\bigl[-\operatorname{Im}\mathbf{G}(k+i0^+,\mathbf{p}')\bigr],$$
contracting the full 4-block kinetic equation over all $\mathbf{p}$ and all polarizations yields exact local energy conservation $\nabla_{\mathbf{r}}\cdot\mathbf{K}(\mathbf{r}) = 0$ (and $\nabla_{\mathbf{r}}\cdot\mathbf{K}(\mathbf{r}) + \alpha_{\mathrm{abs}}u(\mathbf{r}) = 0$ when passive absorption $\operatorname{Im}\epsilon > 0$ is added).

Decomposing the phase-space occupation into transverse and longitudinal sectors $(n_T(\mathbf{r},\mathbf{p},t), n_L(\mathbf{r},\mathbf{p},t))$ gives the **coupled vector radiative transfer equation with longitudinal channels (V-RTE-L)**:
$$\left(\frac{\partial}{\partial t} + v_T\hat{\mathbf{p}}\cdot\nabla_{\mathbf{r}}\right)\bigl[\rho_T(\mathbf{p}) n_T\bigr] = -\frac{\rho_T(\mathbf{p}) n_T}{\tau_T(\mathbf{p})} + \sum_{\mathbf{p}'}\rho_T(\mathbf{p})\Bigl[\rho_T(\mathbf{p}') W^{TT}_{\mathbf{p}'\mathbf{p}} n_T(\mathbf{p}') + \rho_L(\mathbf{p}') W^{LT}_{\mathbf{p}'\mathbf{p}} n_L(\mathbf{p}')\Bigr],$$
$$\frac{\partial}{\partial t}\bigl[\rho_L(\mathbf{p}) n_L\bigr] = -\frac{\rho_L(\mathbf{p}) n_L}{\tau_L(\mathbf{p})} + \sum_{\mathbf{p}'}\rho_L(\mathbf{p})\Bigl[\rho_T(\mathbf{p}') W^{TL}_{\mathbf{p}'\mathbf{p}} n_T(\mathbf{p}') + \rho_L(\mathbf{p}') W^{LL}_{\mathbf{p}'\mathbf{p}} n_L(\mathbf{p}')\Bigr],$$
supplemented in the gradient expansion by the $TL/LT$ interference current $\mathbf{J}_2$ (Theorem 2). By Lorentz reciprocity without external magnetic field, the mode-conversion kernel is symmetric and non-negative: $W^{\alpha\beta}_{\mathbf{p}\mathbf{p}'} = W^{\beta\alpha}_{-\mathbf{p}'-\mathbf{p}} \ge 0$, with scattering rates fixed by the Ward identity $\tau_\alpha(\mathbf{p})^{-1} = \sum_{\beta,\mathbf{p}'}\rho_\beta(\mathbf{p}') W^{\alpha\beta}_{\mathbf{p}\mathbf{p}'}$.

**Theorem 1.4 (Exact energy conservation, Lyapunov $H$-theorem, and equipartition).** *For any spatially uniform initial data with finite total energy $E_0 = \sum_{\alpha,\mathbf{p}}\rho_\alpha(\mathbf{p})n_\alpha(0)$ and any symmetric non-negative kernel $W^{\alpha\beta}_{\mathbf{p}\mathbf{p}'} = W^{\beta\alpha}_{\mathbf{p}'\mathbf{p}} \ge 0$ connecting the $T$ and $L$ sectors:*
1. *Exact energy conservation:* $\frac{d}{dt}\sum_{\alpha,\mathbf{p}}\rho_\alpha(\mathbf{p}) n_\alpha(t) \equiv 0$.
2. *Strict Lyapunov decay:* Let $\bar{n} = E_0 / \sum_{\alpha,\mathbf{p}}\rho_\alpha(\mathbf{p})$ and define $\mathcal{F}(t) = \sum_{\alpha,\mathbf{p}}\rho_\alpha(\mathbf{p})\bigl(n_\alpha(t)-\bar{n}\bigr)^2 \ge 0$. Then:
   $$\frac{d\mathcal{F}}{dt} = -\sum_{\alpha,\beta,\mathbf{p},\mathbf{p}'}\rho_\alpha(\mathbf{p})\rho_\beta(\mathbf{p}') W^{\alpha\beta}_{\mathbf{p}\mathbf{p}'}\bigl(n_\alpha(\mathbf{p},t) - n_\beta(\mathbf{p}',t)\bigr)^2 \le 0,$$
   with equality iff $n_T \equiv n_L \equiv \bar{n}$.
3. *Exact equipartition & energy-velocity renormalization:* As $t\to\infty$, $E_L/E_T \to N_L/N_T$ ($= Q_0/(k\ell)$ in the resonant dipole model), yielding $D_0^D = \frac{1}{3}v_E\ell$ with $v_E = c_0\frac{k_e}{k}\frac{N_T}{N_T+N_L}$ and the radiative-force enhancement $\langle\mathbf{f}\rangle = \frac{1}{3D}\langle\mathbf{K}\rangle = n\sigma(1-g)\langle\mathbf{K}\rangle/v_E$ (`arXiv:2012.11210v2`, Sec. V, Eq. (76)).

*Numerical verification (`verify.py`):* For $\rho_T = 1$, $\rho_L = 20$ ($Q_0/k\ell = 20$), $W_{TL} = 0.3$, energy conservation holds to `1.110e-16`, $\mathcal{F}(t)$ decays strictly monotonically on all 51 time steps, initial dissipation matches $-2\rho_T\rho_L W_{TL}(n_T-n_L)^2$ to `1.776e-15`, and final $E_L/E_T$ matches $\rho_L/\rho_T = 20$ to `3.553e-15`.

*Scope caveat for correlated media:* In a general two-body correlated medium with static structure factor $S(\mathbf{q}) = 1 + n\hat{h}_2(\mathbf{q}) \ge 0$, the correlated single-scattering vertex $U^{\mathrm{corr}}_{\mathbf{p}\mathbf{p}'} = n|t(k)|^2 S(\mathbf{p}-\mathbf{p}') \ge 0$ preserves positivity and modifies $T\to T'$ strongly, but because $S(q)\to 1$ as $q\to\infty$ for any integrable $h_2(r)$, pure far-field SSF weighting decouples from large-$p'$ longitudinal conversion (see Theorem 3).

---

## Theorem 2: Two-Dipole UV Cancellation, Universal $C_2 \ge 0$ Positivity, and Generalized Minimum-Conductivity Floor

### 2(a). Exact Two-Dipole UV Cancellation and Optical Theorem

For the impenetrable resonant electric dipole of `arXiv:2012.11210v2`, Eqs. (9)–(10), with detuning $\delta = (\omega - \omega_0)/\gamma$:
$$t(k) = -\frac{6\pi}{k_0}\frac{\gamma/2}{\omega_0 - \omega - i\gamma/2} = -\frac{6\pi}{k_0(-2\delta - i)}.$$
Symbolic check in `verify.py` verifies the exact optical theorem $-\operatorname{Im} t - \frac{k_0}{6\pi}|t|^2 \equiv 0$ identically for all $\delta\in\mathbb{R}$.

In the $J_2$ diffusion channel, three individually UV-divergent contributions arise at $O(n^2 Q_0)$ from Drude diffusion (Eq. (57)), boomerang self-energy momentum dependence (Eq. (61)), and forward-crossed scattering $\mathbf{J}^{\delta G}$ (Eq. (66)). Summing them gives (`arXiv:2012.11210v2`, Eq. (72)):
$$\pi N(k)\Delta D_2^{\mathrm{UV}}(k) = \frac{Q_0 n^2}{6\pi k^3}\left[(\operatorname{Im} t)^2 + \frac{1}{2}\operatorname{Re}(t^2) - \frac{1}{2}|t|^2\right].$$
Writing $t = a + ib$ ($a,b\in\mathbb{R}$):
$$b^2 + \frac{1}{2}(a^2 - b^2) - \frac{1}{2}(a^2 + b^2) \equiv 0.$$
This holds identically for **all** $t\in\mathbb{C}$ (verified symbolically and across a 21-point detuning sweep $\delta\in[-5,5]$ with max relative residual `1.300e-16`).

### 2(b). Universal Sum-of-Squares Positivity and Generalized Minimum Conductivity for $K_L(p) \neq K_T(p)$

In the self-consistent localization closure of `arXiv:2012.11210v2`, Eq. (88), with Cooperon coupling $u = U/\sigma$ ($U = (\operatorname{Im}\Sigma_T)^2 \sigma_c$, $\sigma_c = q_m/(2\pi^2)$, $q_m = q/\ell$), let $R(p) = \operatorname{Re}(G_L\bar{G}_T)$ and $I(p) = \operatorname{Im}(G_L\bar{G}_T)$. The coupled $2\times 2$ system for $(J_2, J_3)$ is:
$$\begin{pmatrix}1 + u R(p) & u I(p) \\ u I(p) & 1 - u R(p)\end{pmatrix}\begin{pmatrix}J_2(p) \\ J_3(p)\end{pmatrix} = \begin{pmatrix}J_2^D(p) \\ J_3^D(p)\end{pmatrix},$$
where $J_2^D = -2\operatorname{Im} G_L \operatorname{Im} G_T$ and $J_3^D = \operatorname{Im}(\bar{G}_L G_T) = -I(p)$. Its exact determinant and $J_2$ solution are:
$$\Delta(p) = 1 - u^2\bigl(R^2 + I^2\bigr) = 1 - u^2 |G_L(p) G_T(p)|^2, \qquad J_2(p) = \frac{J_2^D(p) + u C_2(p)}{1 - u^2 |G_L(p) G_T(p)|^2},$$
with $C_2(p) = I(p)^2 - J_2^D(p) R(p)$.

**Theorem 2.1 (Universal $C_2$ positivity and general $K_L \neq K_T$ anti-localization floor).** *For **arbitrary** complex numbers $G_L = a+ib$ and $G_T = c+id$ (not requiring $K_L(p) = K_T(p)$):*
$$C_2(p) = (bc - ad)^2 + 2bd(ac + bd) = b^2(c^2 + d^2) + d^2(a^2 + b^2) = (\operatorname{Im} G_L)^2|G_T|^2 + (\operatorname{Im} G_T)^2|G_L|^2 \ge 0,$$
*strictly positive whenever either $\operatorname{Im} G_L(p) \neq 0$ or $\operatorname{Im} G_T(p) \neq 0$. (Setting $K_L = K_T = K = k_e + i/(2\ell)$ reproduces vTS Eq. (90) identically; verified symbolically via `sp.cancel`.)*

*Consequently, avoiding a non-integrable pole in the Kubo conductivity integral $\sigma = \frac{1}{6\pi^2}\int_0^\infty p^4(J_0 - J_2)dp$ enforces the **universal minimum-conductivity floor**:*
$$\sigma(k) > \sigma_{\min}(k) \equiv (\operatorname{Im}\Sigma_T)^2 \frac{q_m}{2\pi^2}\sup_{p \ge 0}\bigl|G_L(k,p)\,G_T(k,p)\bigr|.$$

*Sharp analytical consequences:*
1. **Equal-wavevector specialization ($K_L = K_T = K$, $x = k_e\ell$, $q_m = q/\ell$):** Using $\sup_{p\ge 0}|G_T(p)| = (\operatorname{Im}\Sigma_T)^{-1} = \ell/k_e$ for $x > 1/2$ (attained at $p_* = \sqrt{k_e^2 - (4\ell^2)^{-1}}$) and $|G_T(0)| = |K|^{-2}$ for $x \le 1/2$, we obtain vTS Eqs. (93)–(94):
   $$k_e\ell^* > \begin{cases} \dfrac{3q}{\pi\bigl(x^2 + \frac{1}{4}\bigr)}, & x > \tfrac{1}{2}, \\[10pt] \dfrac{3q}{\pi}\dfrac{x^2}{\bigl(x^2 + \frac{1}{4}\bigr)^3}, & x \le \tfrac{1}{2}. \end{cases}$$
   Both branches join continuously at $x = 1/2$ with exact value $\frac{3q}{\pi}\cdot 2 = \frac{6q}{\pi}$ (`1.90985932` at $q=1$). For $x \le 1/2$, the global maximum occurs uniquely at $x_{\mathrm{peak}} = \frac{1}{2\sqrt{2}} = 0.3535533906$ with peak value $\frac{64q}{9\pi} = 2.2635369684$ at $q=1$.
2. **Non-equal $K_L \neq K_T$ mechanism (physical bridge to 2024–2026 localization studies):** Compared to the $K_L = K_T$ estimate, replacing $G_L(p)$ by $-K_L^{-2}(p)$ rescales the floor by $|K_T|^2 / |K_L(p_*)|^2$. An ENZ longitudinal resonance ($\operatorname{Re} K_L^2(p_*) \approx 0$) **amplifies** $\sigma_{\min}$, strengthening delocalization; conversely, suppressing longitudinal fields ($\kappa_L \gg \kappa_T$ or large $|K_L|$, e.g., strong magnetic Zeeman splitting in Skipetrov & Sokolov `arXiv:2408.01381v2`, high-conductivity metallic scatterers in Goïcoechea et al. `arXiv:2606.04897v1`, or scalar/2D-TM decoupling) shrinks $\sigma_{\min}$ by $|K_T|^2/|K_L|^2$, opening a window for a true 3D Anderson transition.

*(Honest caveat: Theorem 2.1 holds strictly within the rank-1 Cooperon closure $U^{MC}_{ij;kl} = (U/\sigma)\delta_{kj}\delta_{il}$ of vTS Eq. (88); it does not prove absence of localization in non-perturbative 3D Maxwell media with structural correlations or finite-size dielectric cavities, cf. Yamilov, Cao & Skipetrov 2025, Grynko & Förstner 2026, Prado et al. 2026.)*

### 2(c). Exact Residue Integrals and Certified `python-flint` Arb Enclosures

All integrals and nonlinear roots below are independently proved in `verify.py` (SymPy contour residues + 50-dps Arb sign-change certification using `**` rather than `arb.pow`):

- **Two-dipole transverse WL coefficient (`arXiv:2012.11210v2`, Eq. (70)):** $\frac{69\pi}{280} = 0.7741781896\ldots$ (cf. scalar $\frac{\pi}{6} = 0.5235987756\ldots$).
- **Scalar mobility edges (Eqs. (84) and (86)):** Eq. (84) gives $k_e\ell = \sqrt{3/\pi} = 0.9772050238\ldots$; exact contour-residue evaluation of Eq. (86) gives $\sigma_c = \frac{4\ell^2 k_e^2 - 3}{12\pi\ell}$ identically (`diff = 0`), placing the mobility edge at $k_e\ell = \sqrt{3}/2 = 0.8660254038\ldots$.
- **Exact residue proof of $c_4(x)$ (Eq. (96)):** Evaluating $\int_0^\infty \frac{p^2 dp}{2\pi^2|K^2-p^2|^4}$ by residues yields $c_4(x) = \frac{3q}{2\pi}\frac{9/8 + x^2/2}{(x^2 + 1/4)^2}$ with zero residual against vTS Eq. (96).
- **Spurious-root structure of the cubic self-consistent equation (Eqs. (95)–(96)):** Solving $c_2(x) = c_4(x)$ gives $x^3 - 4x^2 + \frac{9}{4}x - 1 = 0$, with unique positive root $x_* = 3.42886041475$. For $x > x_*$, $c_4(x) > c_2(x)$, creating a **spurious pole-hugging root** in $(c_2, c_4)$ where $\hat{\sigma}_2 < 0$ (e.g., at $x=5.0, q=1.0$: spurious root `0.00786210905286` vs. physical root `0.873474757857`). Requiring $\hat{\sigma} > \max(c_2, c_4)$ uniquely selects the physical branch.

| Parameter $(x=k_e\ell, q, F)$ | $c_2(x)$ | $c_4(x)$ | Certified physical root $\hat{\sigma}$ (Arb) | Implied $k_e\ell^* = x\hat{\sigma}$ |
| :--- | :---: | :---: | :---: | :---: |
| $(0.5,\; 1.0,\; 1.0)$ | $3.81972$ | $2.38732$ | `4.33108854196` | $2.16554$ |
| $(1.0,\; 1.0,\; 1.0)$ | $0.76394$ | $0.49656$ | `1.18346493194` | $1.18346$ |
| $(2.0,\; 1.0,\; 1.0)$ | $0.11234$ | $0.08261$ | `0.810042632989` | $1.62009$ |
| $(5.0,\; 1.0,\; 1.0)$ | $0.00756$ | $0.01020$ | `0.873474757857` | $4.36737$ |
| $(1.0,\; 0.5,\; 1.0)$ | $0.38197$ | $0.24828$ | `1.16301882654` | $1.16302$ |

- **No-Cooperon limit ($q=0, F=1$, Eq. (99)):** $\hat{\sigma}(x) = (1 + \frac{69\pi}{280x})^{-1} + (x^2 + \frac{1}{4})^{-1}$ crosses $\hat{\sigma} = 1$ at $x = 1.72617815\ldots$ (matching vTS's stated `1.73`) and attains its **true global minimum** at $x_{\min} = 3.65545329\ldots$ with $\hat{\sigma}_{\min} = 0.89869017\ldots$.

---

## Theorem 3: Correlated Hard-Sphere and Sticky-Hard-Sphere Excluded-Volume Regularization of Near-Field Channels

### 3(a). Exact PY-SHS Compressibility Limit and Baxter Critical Point

In the Percus–Yevick approximation for sticky hard spheres (SHS) of radius $a$ (diameter $D = 2a$), volume fraction $f$, and stickiness parameter $\tau$ (Markkanen & Penttilä `arXiv:2311.12851v1`, Eqs. (9)–(15), citing Baxter 1968 and Wertheim 1963), the static structure factor is $S_M(f,X,\tau) = [A(X)^2 + B(X)^2]^{-1}$ where $X = 2ka\sin(\theta/2)$ and $t$ is the smallest real root of $\frac{f}{12}t^2 - (\tau + \frac{f}{1-f})t + \frac{1+f/2}{(1-f)^2} = 0$.

**Proposition 3.1 (Compressibility sum rule and exact Baxter critical point).** *At $X = 0$, $B(0) = 0$ and $A(0) = \frac{1 + 2f - tf(1-f)}{(1-f)^2}$, so $S_M(f,0,\tau) = \frac{(1-f)^4}{[1 + 2f - tf(1-f)]^2}$, reducing to Wertheim's hard-sphere compressibility $\frac{(1-f)^4}{(1+2f)^2}$ as $\tau\to\infty$ ($t\to 0$). Simultaneously setting the quadratic discriminant $\Delta = 0$ and the spinodal condition $A(0) = 0$ yields the unique exact algebraic Baxter critical point (certified to contain $0$ in 50-dps Arb in `verify.py`):*
$$f_c = \frac{3\sqrt{2} - 4}{2} = 0.1213203436\ldots, \qquad \tau_c = \frac{2 - \sqrt{2}}{6} = 0.0976310729\ldots.$$
This proves the exact threshold underlying Markkanen & Penttilä's empirical remark that "the smallest $\tau$ that can be used with the Percus-Yevick approximation is around $\tau = 0.1$." Moreover, across all tested $(f,\tau,X)\in[0.05,0.35]\times[0.2,100]\times[0,50]$, $S_M \ge 0.06222672 > 0$ and $S_M(f, 500, 0.2) \to 1$, proving why far-field SSF weighting leaves high-$p$ longitudinal channels unmodified.

### 3(b). Exact Closed-Form Excluded-Volume Regularization and Adhesive Longitudinal Amplification

Consider the singular-plus-dipolar quasi-static near-field kernel (Vynck Eq. (15), Vynck sign convention):
$$\mathbf{G}_{0,\mathrm{NF}}(\mathbf{r}) = -\frac{\delta(\mathbf{r})}{3k^2}\mathbf{1} + \frac{3\hat{\mathbf{r}}\otimes\hat{\mathbf{r}} - \mathbf{1}}{4\pi k^2 r^3}.$$

**Theorem 3.2 (Exact spherical-exclusion Fourier transform).** *For any excluded-volume sphere of diameter $D = 2a$ and any wavevector $\mathbf{p}\in\mathbb{R}^3\setminus\{0\}$, the truncated Fourier transform evaluates in exact closed form:*
$$\int_{r < D} \mathbf{G}_{0,\mathrm{NF}}(\mathbf{r})\,e^{i\mathbf{p}\cdot\mathbf{r}}\,d^3\mathbf{r} = \frac{1}{k^2}\left[-\hat{\mathbf{p}}\otimes\hat{\mathbf{p}} - \frac{j_1(pD)}{pD}\bigl(\mathbf{1} - 3\hat{\mathbf{p}}\otimes\hat{\mathbf{p}}\bigr)\right],$$
*equivalently transverse component $-\frac{j_1(pD)}{k^2 pD}$ and longitudinal component $\frac{1}{k^2}\bigl(-1 + \frac{2j_1(pD)}{pD}\bigr)$.*

*Proof.* Using the spherical harmonic angular identity $\frac{1}{2}\int_{-1}^1 (3\mu^2 - 1) e^{ix\mu}\,d\mu = -2j_2(x)$ (verified symbolically and numerically) and the exact spherical Bessel antiderivative $\int_0^u \frac{j_2(t)}{t}\,dt = \frac{1}{3} - \frac{j_1(u)}{u}$ (SymPy difference `0`; 50-dps `mpmath` max error across $pD\in\{0.1,1,5,20\}$ is `3.746e-35`), the $\hat{\mathbf{p}}\hat{\mathbf{p}}$ component equals $-\frac{1}{3} - 2\bigl(\frac{1}{3} - \frac{j_1(pD)}{pD}\bigr) = -1 + \frac{2j_1(pD)}{pD}$ and each transverse component equals $-\frac{1}{3} + \bigl(\frac{1}{3} - \frac{j_1(pD)}{pD}\bigr) = -\frac{j_1(pD)}{pD}$. $\square$

*Physical consequences for correlated VRTE:*
1. As $pD\to 0$, $j_1(pD)/(pD) \to 1/3$, recovering the isotropic Lorentz cavity term $-\frac{1}{3k^2}\mathbf{1}$.
2. As $pD\to\infty$, $j_1(pD)/(pD) = O((pD)^{-2}\cos(pD)) \to 0$, recovering pure anisotropic longitudinal splitting $-\frac{1}{k^2}\hat{\mathbf{p}}\otimes\hat{\mathbf{p}}$ (at $pD = 20$: transverse `0.00090609`, longitudinal `-1.00181217`).
3. Because $h_2(r) = -1$ inside $r < D$, the two-particle correlation self-energy $\boldsymbol{\Sigma}^{(2,a)}(k,\mathbf{p}) = n^2 t^2\int d^3\mathbf{r}\,\mathbf{G}_0(\mathbf{r}) h_2(r) e^{i\mathbf{p}\cdot\mathbf{r}}$ cancels the singular $r=0$ Lorentz delta identically and imposes a smooth physical momentum scale $p_{\max} \sim \pi/D = \pi/(2a)$, replacing the ad hoc atomic cutoff $Q_0$ for finite-size dielectric colloids.
4. Adding Baxter's surface-adhesion delta shell $h_2^{\mathrm{adh}}(r) = \frac{D}{12\tau}\delta(r - D^+)$ contributes the exact oscillatory near-field self-energy:
   $$\Delta\boldsymbol{\Sigma}^{\mathrm{adh}}(k,\mathbf{p}) = \frac{4\pi n^2 t^2 D^3}{12\tau}\left[G_0^\perp(D) j_0(pD)\mathbf{1} + \bigl(G_0^\parallel(D) - G_0^\perp(D)\bigr)\left(\frac{j_1(pD)}{pD}\mathbf{P}(\hat{\mathbf{p}}) + \left(j_0(pD) - \frac{2j_1(pD)}{pD}\right)\mathbf{Q}(\hat{\mathbf{p}})\right)\right],$$
   whose angular kernel satisfies $\frac{1}{2}\int_{-1}^1 \mu^2 e^{iu\mu}\,d\mu = j_0(u) - 2j_1(u)/u$ (50-dps error `1.670e-52`) and whose near-field amplitude scales as $\tau^{-1}(kD)^{-2}k^{-2}$ (verified ratio `3.9992` between $kD=0.02$ and $kD=0.04$), directly accounting for the strong off-shell longitudinal-mode enhancement seen in sticky-sphere systems (`arXiv:1807.09953v1`, Figs. 3–5, and Section 5 below).

---

## Theorem 4: Verbatim Audit of Published Equations and Tables Across Four Primary OA arXiv Papers

Every discrepancy below was checked directly against the raw HTML/LaTeX `alttext` saved from arXiv (distinguishing genuine paper errors from LaTeXML rendering artifacts) and verified independently in `verify.py`:

| Paper & arXiv ID | Location | Printed formula / value | Exact verified result | Status |
| :--- | :--- | :--- | :--- | :--- |
| Vynck et al. (2023), `arXiv:2106.13892v2` | Eq. (31) | $\delta(\mathbf{k} - \boldsymbol{\kappa} - \mathbf{k}' - \boldsymbol{\kappa}')$ | $\delta(\mathbf{k} - \mathbf{k}' - \boldsymbol{\kappa} + \boldsymbol{\kappa}')$ (matches Eq. (162)); printed gives $\mathbf{q} - 2\mathbf{k}'_0 \neq 0$ | Sign typo |
| Vynck et al. (2023), `arXiv:2106.13892v2` | Eq. (40) | Prefactor $\frac{1}{32\pi^2}$ | $\frac{1}{2}\cdot\pi\cdot\frac{1}{2}\cdot(2\pi)^{-3} = \frac{1}{32\pi^2}$ | Verified exact |
| Vynck et al. (2023), `arXiv:2106.13892v2` | Eq. (155) | Dressed MG propagator $\hat{\mathbf{G}}_h(\mathbf{k})$ | Both $\perp$ and $\parallel$ blocks match Clausius–Mossotti identically (`diff = 0`) | Verified exact |
| Vynck et al. (2023), `arXiv:2106.13892v2` | Eq. (159) | Omits $k_b^2 - k_b^{*2}$ | Exact for lossless $\epsilon_b$; misses $+2i\operatorname{Im}(k_b^2)$ if $\operatorname{Im}\epsilon_b \neq 0$ | Implicit assumption |
| van Tiggelen & Skipetrov (2021), `arXiv:2012.11210v2` | Sec. VI.2 (after Eq. (94)) | $k_e\ell^* > 2.19$ at $k_e\ell = 1/2, q=1$ (confirmed in raw LaTeX `alttext`) | Both Eq. (93) and Eq. (94) give $\frac{6}{\pi} = 1.909859\ldots$ (err `+0.280`, `+14.7%`) | Numerical typo |
| van Tiggelen & Skipetrov (2021), `arXiv:2012.11210v2` | Eq. (113) | $\mathbf{G}_0^{(B)}(k_0,\mathbf{r}) = -\frac{k_0}{4\pi}(\epsilon\cdot\hat{\mathbf{r}})e^{ik_0 r}[1-P(k_0 r)]$ | $\frac{1}{ik_0}\nabla\times\mathbf{G}_0$ yields $+\frac{k_0}{4\pi}(\epsilon\cdot\hat{\mathbf{r}})e^{ik_0 r}[1-P]$ (exact `-1` sign flip) | Overall sign typo |
| van Tiggelen & Skipetrov (2021), `arXiv:2012.11210v2` | Table 1, row $J_2$ | $-Q(\delta)/(2k^3\ell^2)$ for $\mathbf{J}^{\delta\Sigma}$ and $\mathbf{J}^{\delta G}$, $+Q(\delta)/(k^3\ell^2)$ for $\mathbf{J}^D$ | Holds only at $\delta = 0$ ($\operatorname{Re}(t^2) = -|t|^2 = -(\operatorname{Im} t)^2$); for $\delta\neq 0$, $\mathbf{J}^{\delta\Sigma}$ changes sign at $|\delta|=1/2$ | $\delta=0$ specialization |
| van Tiggelen & Skipetrov (2021), `arXiv:2012.11210v2` | Sec. VI.2 (`1.73`) | Raw LaTeX reads $\hat{\sigma} < 1$ for $k_e\ell > 1.73$ | Exact crossing is $x = 1.72617815\ldots$ | Verified accurate |
| Markkanen & Penttilä (2023), `arXiv:2311.12851v1` | Eq. (6) | $\ell^{\mathrm{SSF}} = \frac{4\pi a^3}{3 C_{\mathrm{ext}}^{\mathrm{SSF}}} f$ | $\ell^{\mathrm{SSF}} = \frac{4\pi a^3}{3 f C_{\mathrm{ext}}^{\mathrm{SSF}}}$; Sec. 3 verbatim values (`2.762, 1.381, 0.921` $\mu$m at $f=0.1,0.2,0.3$) obey $\ell\propto 1/f$ (max ratio err `0.00109`) | Inverted $f$ typo |
| Markkanen & Penttilä (2023), `arXiv:2311.12851v1` | Eq. (8) | $\lim_{s\to 2a}(2a-s)e^{-u(r)} = \frac{2a}{12\tau}$ | Outside hard core $s > 2a$, factor must be $(s - 2a) > 0$ | Sign typo |
| Markkanen & Penttilä (2023), `arXiv:2311.12851v1` | Table 1 (carbon, $f=0.2$) | $\ell^{0.2}_{\mathrm{SSF}} = 0.46\;\mu\mathrm{m}$ at $\lambda = 0.65\;\mu\mathrm{m}$ | $\ell/\lambda = 0.7077 < 1$, quantitatively explaining Fig. 5 far-field SSF breakdown | Verified |
| Wang & Zhao (2018), `arXiv:1807.09953v1` | SM Eq. (2) & Eq. (20) | `(3,3)` entry $\frac{j_0(pr)pr - j_1(pr)}{pr}$ | Missing factor `2`: exact is $\frac{j_0(pr)pr - 2j_1(pr)}{pr}$ (as in SM Eq. (4)); printed trace is $j_0 + j_1/x \neq j_0$ | Missing factor `2` |
| Wang & Zhao (2018), `arXiv:1807.09953v1` | SM Eq. (24) | Wertheim PY $C(p)$ with $u = 4pa$, omitting $u^{-5}\sin u$ | Missing $+\frac{24\delta}{u^5}\sin u$ (diverges as $u^{-4}$: err `8,816,325.5` at $u=0.05, f=0.2$ vs. exact limit $1-\alpha$, err `0.000852` when restored); diameter is $D=2a$ so $u = 2pa$, not $4pa$ | Missing term + $2\times$ $u$ typo |

*(Note: For `arXiv:2012.11210v2` Eq. (97), our algebraic inversion of Eq. (88) also retains the term $-2u\operatorname{Im}(G_L)\operatorname{Im}(G_T) = u J_2^D$ multiplying $\operatorname{Im}(\bar{G}_L G_T)$ in the numerator of $J_3(p)$; we leave any detailed audit of vTS Eq. (98)'s $d_2, d_3$ prefactors to future work.)*

---

## Section 5: Independent 3D Coupled-Dipole Maxwell Verification

To test the exact mathematical role of longitudinal near-field channels and structural correlations independent of any diagrammatic closure, `verify.py` solves the exact $3M\times 3M$ coupled-dipole collective $T$-matrix (vTS Eq. (102)),
$$\mathbf{T} = t\bigl(\mathbf{1} - t\mathbf{G}_{0,\mathrm{off}}\bigr)^{-1},$$
at wavenumber $k_0 = 1$, comparing the **full dyadic Green's tensor** $\mathbf{G}_0$ (Eq. (111), retaining $1/r^2$ and $1/r^3$ longitudinal/near-field components) against the **far-field transverse-only truncation** $\mathbf{G}_0^{\mathrm{FF}}(\mathbf{r}) = -\frac{e^{ik_0 r}}{4\pi r}\mathbf{P}(\hat{\mathbf{r}})$.

### 5(a). Exact Two-Dipole Optical Theorem and Positivity Breakdown ($kr = 0.9$, $\delta = -0.25$)

- **Full $\mathbf{G}_0$:** The exact Ward identity $-\operatorname{Im}\mathbf{T} = \mathbf{T}^\dagger(-\operatorname{Im}\mathbf{G}_0)\mathbf{T}$ holds to relative Frobenius error **`3.139e-16`**, and the smallest eigenvalue of the radiation-damping matrix $-\operatorname{Im}\mathbf{G}_0$ is **`+0.00417472` $> 0$** (strictly passive).
- **Far-field-only $\mathbf{G}_0^{\mathrm{FF}}$:** Although $\mathbf{T}_{\mathrm{FF}}$ algebraically satisfies the fake identity using $-\operatorname{Im}\mathbf{G}_0^{\mathrm{FF}}$, it **violates positivity**: $\lambda_{\min}(-\operatorname{Im}\mathbf{G}_0^{\mathrm{FF}}) = \mathbf{-0.01620966} < 0$ (spontaneous gain / negative LDOS in a lossless dielectric, because $\sin(0.9)/0.9 = 0.870 > 2/3$), and violates the true physical Ward identity against $-\operatorname{Im}\mathbf{G}_0$ with relative error **`0.842349` (84.2%)**.

### 5(b). Multi-Realization 3D Correlated Ensembles ($M = 48$, $n/k_0^3 = 0.08$, $D = 1.1/k_0$, $\delta = -0.5$, 6 Realizations Each)

Single-dipole ISA baseline: $\operatorname{Im}\operatorname{Tr}(t\mathbf{1}) = -28.274334$. Longitudinal DOLS diagnostic from vTS Eq. (20) and Eq. (108): $-\frac{n}{3k_0^2}\langle\operatorname{Im}\operatorname{Tr}\mathbf{T}_{mm}\rangle$.

| Ensemble (288 dipoles each) | $\langle\operatorname{Im}\operatorname{Tr}\mathbf{T}_{mm}\rangle$ (full $\mathbf{G}_0$) | Passivity violations ($\operatorname{Im}\operatorname{Tr}\mathbf{T}_{mm} > 0$, full) | $\langle\operatorname{Im}\operatorname{Tr}\mathbf{T}_{mm}\rangle$ (FF-only) | Passivity violations (FF-only) | DOLS factor (full) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `poisson` (uncorrelated) | `-27.754551` | **`0/288`** | `-14.010708` | `22/288` | `0.740121` |
| `hard_sphere` ($r_{ij}\ge D$) | `-34.928472` | **`0/288`** | `-13.253910` | `54/288` | `0.931426` |
| `sticky_pair` ($r\in[1.02,1.08]D$) | `-48.094069` | **`0/288`** | `-10.449099` | `27/288` | **`1.282509`** |

Across all **864 dipoles**, retaining the full longitudinal near-field Green's tensor produces **`0/864`** passivity violations, whereas dropping it produces **`103/864` (11.9%)** unphysical negative-LDOS violations. Moreover, holding $M$, $n/k_0^3$, and $\delta$ strictly fixed while tuning short-range correlation from uncorrelated Poisson to hard-sphere excluded volume to sticky near-contact pairs increases the longitudinal DOLS factor from `0.740121` to `0.931426` (+25.8%) to **`1.282509` (+73.3% vs. Poisson, +70.1% vs. ISA)** — directly confirming Theorem 3.2 and Wang & Zhao (`arXiv:1807.09953v1`, Fig. 5) on the cooperative amplification of longitudinal modes by adhesive short-range order.

---

## Sources Used (All Directly Opened)

1. K. Vynck, R. Pierrat, R. Carminati, L. S. Froufe-Pérez, F. Scheffold, R. Sapienza, S. Vignolini, and J. J. Sáenz, *Light in correlated disordered media*, Rev. Mod. Phys. **95**, 045003 (2023), `https://arxiv.org/abs/2106.13892v2`, `https://doi.org/10.1103/RevModPhys.95.045003` (HTML opened; Secs. II.1, V.2, VII.1, Appendices A–B).
2. B. A. van Tiggelen and S. E. Skipetrov, *Longitudinal modes in diffusion and localization of light*, Phys. Rev. B **103**, 174204 (2021), `https://arxiv.org/abs/2012.11210v2`, `https://doi.org/10.1103/PhysRevB.103.174204` (HTML opened; Secs. I–VII, Table 1, Appendices A–B).
3. J. Markkanen and A. Penttilä, *Extension of Radiative Transfer Coherent Backscattering RT-CB code to dense discrete random media*, J. Quant. Spectrosc. Radiat. Transfer **310**, 108733 (2023), `https://arxiv.org/abs/2311.12851v1`, `https://doi.org/10.1016/j.jqsrt.2023.108733` (HTML opened; Secs. 1–4, Table 1; cites M. S. Wertheim, Phys. Rev. Lett. **10**, 321 (1963) as ref. [26], R. J. Baxter, J. Chem. Phys. **49**, 2770 (1968) as ref. [24], and A. Doicu and M. I. Mishchenko, J. Quant. Spectrosc. Radiat. Transfer **224**, 25 (2019) as ref. [3]).
4. B. X. Wang and C. Y. Zhao, *Role of Near-Field Interaction on Light Transport in Disordered Media*, `https://arxiv.org/abs/1807.09953v1` (2018) (HTML opened; main text and Supplemental Material Secs. I–III, Eqs. (1)–(24)).
5. S. E. Skipetrov and I. M. Sokolov, *Anderson localization of light by impurities in a solid transparent matrix*, Phys. Rev. B **112**, 064206 (2025), `https://arxiv.org/abs/2408.01381v2`, `https://doi.org/10.1103/t5nj-fz3p` (HTML opened; abstract and longitudinal-field mitigation context).
6. A. Yamilov, H. Cao, and S. E. Skipetrov, *Anderson transition for light in three dimensions*, Phys. Rev. Lett. **134**, 046302 (2025), `https://arxiv.org/abs/2408.04853v1`, `https://doi.org/10.1103/PhysRevLett.134.046302` (HTML opened; longitudinal-field context).
7. S. Lucas, C. Miniatura, and S. E. Skipetrov, *Delocalization transition for light in two dimensions*, Phys. Rev. A **114**, L031501 (2026), `https://arxiv.org/abs/2604.22919v2`, `https://doi.org/10.1103/nzbs-456y` (HTML opened; near-field dipole-dipole interaction context).
8. Y. Grynko and J. Förstner, *Resolved Anderson localization of light in dense three-dimensional dielectric disorder*, `https://arxiv.org/abs/2605.25098v2` (2026) (HTML opened; dense 3D near-field longitudinal/transverse context).
9. A. Goïcoechea, A. Yamilov, C. Ferise, S. E. Skipetrov, H. Cao, and M. Davy, *Experimental observation of three-dimensional Anderson localization of electromagnetic waves*, `https://arxiv.org/abs/2606.04897v1` (2026) (HTML opened; longitudinal-field suppression in metallic scatterers).
10. M. Prado, R. Bachelard, R. Kaiser, and F. A. Pinheiro, *Nonergodic extended phase for waves in three dimensions*, Phys. Rev. Lett. (2026), `https://arxiv.org/abs/2510.20346v2`, `https://doi.org/10.1103/9117-jnh4` (HTML opened; longitudinal EM fields and 3D localization context).
