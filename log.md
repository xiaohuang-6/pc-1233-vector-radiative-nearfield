# Research and Verification Log — PC-1233

Chronological record of literature checks, algebraic catches, and verifier refinements (all local paths redacted).

1. **Preflight & duplicate check:** Read `PC-1233` (`PC-001233`) from the live Physics Commons index (citing `arXiv:2106.13892`). Confirmed zero prior solution submissions by `xiaohuang-6` or others on `OpenRSI-Foundation/physics-commons` (`--state all`; issue #1233 is an unrelated solution review of PC-90026).
2. **Primary source retrieval & bibliographic verification:**
   - Directly opened full arXiv HTML for 10 papers spanning 2018–2026: `arXiv:2106.13892v2`, `arXiv:2012.11210v2`, `arXiv:2311.12851v1`, `arXiv:1807.09953v1`, `arXiv:2408.01381v2`, `arXiv:2408.04853v1`, `arXiv:2510.20346v2`, `arXiv:2604.22919v2`, `arXiv:2605.25098v2`, and `arXiv:2606.04897v1`.
   - **Caught memory error on journal volume via OpenAlex API:** Markkanen & Penttilä (2023) is *J. Quant. Spectrosc. Radiat. Transfer* **310**, 108733 (2023), **not** volume 311.
   - **Caught arXiv API HTTP 429:** Switched immediately to OpenAlex API + polite spaced HTML downloads (no retries/bypasses).
3. **LaTeXML artifact vs. genuine paper typo checks:**
   - **False alarm avoided (`arXiv:2012.11210v2`, `1.73`):** Stripped HTML initially made `\hat{\sigma} < 1 for k_e\ell > 1.73` look truncated. Inspected raw HTML `alttext` and verified the exact crossing `1.72617815...`, confirming the paper statement is accurate.
   - **Confirmed genuine typo (`arXiv:2012.11210v2`, `2.19`):** Raw HTML `alttext` explicitly reads `k_e\ell^* > 2.19` at `k_e\ell = 1/2, q=1`, whereas both Eq. (93) and Eq. (94) evaluate continuously to `6/\pi = 1.909859...`.
   - **Confirmed genuine sign flip (`arXiv:2012.11210v2`, Eq. (113)):** Direct 3D curl of Eq. (111) proved an exact `-1` overall sign flip in Eq. (113).
   - **Confirmed `c_4(x)` exactness (`arXiv:2012.11210v2`, Eq. (96)):** Initial hand estimate compared against on-shell `|G_T|^2`, giving a mismatch; exact contour-residue evaluation of $\int_0^\infty p^2 |G_T|^4\,dp$ matched Eq. (96) with zero residual.
   - **Caught genuine Wang & Zhao SM Eq. (24) sign/missing-term error (`arXiv:1807.09953v1`):** Exact symbolic integration of Wertheim's direct correlation function showed SM Eq. (24) omits `+24\delta\sin u / u^5` (causing an `O(u^{-4})` blow-up of `8,816,325.5` at `u=0.05, f=0.2` vs. exact `0.000852` when restored) and sets `u = 4pa` rather than `u = 2pa`.
4. **Verifier bugs caught during development:**
   - **Spurious cubic root at `x = 5.0, q = 1.0`:** Naive scanning from `c_2` found the unphysical negative-$\hat{\sigma}_2$ pole-hugging root `0.00786210905286` instead of the physical branch `0.873474757857`; added `s > max(c_2, c_4)` guard and documented the exact crossover `x_* = 3.42886041475`.
   - **Optical theorem sign in `t_res`:** Initial script used `-6*pi/(k0*(2*delta+i))`, failing the exact optical theorem check; corrected to `-6*pi/(k0*(-2*delta-i))` matching Eq. (10).
   - **SymPy `ell**2` typo in `c4_exact` check:** Fixed to `ell**4`, achieving exact zero difference.
   - **`mpmath.quad` endpoint cancellation at `50 dps`:** `j_2(t)/t` using `sin`/`cos` suffered catastrophic cancellation near `t=0`; replaced with `besselj(2.5, t)` plus small-`t` Taylor guard `t/15`, achieving `3.746e-35` max error.
   - **2-dipole far-field-only optical theorem subtlety:** Discovered that `T_FF` algebraically satisfies its *own* fake `-Im G0_FF` identity (`1.78e-16`) because `G0_FF` is complex-symmetric; what actually fails is **positivity** (`min_eig(-Im G0_FF) = -0.01620966 < 0`, unphysical gain) and the **true physical Ward identity** against `-Im G0_full` (`0.842349` error). Updated `verify.py` to test both.
   - **`sp.cancel` acceleration:** Replaced slow `sp.simplify(Matrix)` and `sp.Abs(K)` calls with rational `sp.cancel` and explicit real/imag parts.
5. **Final verification & privacy gates:** Executed double-run `verify.sh` + `16/16` tamper suite + fresh remote `clean-clone` byte-identical replay, built `manifest.json` (`pc-manifest/1`), redacted `trace/events.jsonl`, and confirmed `PYC_COUNT=0`, `LEAK_HITS=0`, balanced math delimiters, exact 18 issue headers, HTTP 200 on all pinned GitHub URLs.
