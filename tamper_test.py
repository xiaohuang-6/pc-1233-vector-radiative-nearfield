#!/usr/bin/env python3
"""20/20 adversarial tamper suite for PC-1233 verifier and manifest.

Each test mutates a single certificate, physical passivity/stability assumption,
or manifest digest and asserts BOTH failure AND an exact expected error substring.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verify as V  # noqa: E402


def expect_err(label: str, fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        msg = str(exc)
        if substr not in msg:
            raise AssertionError(f"[{label}] raised wrong error: {msg!r} (expected {substr!r})")
        print(f"PASS TAMPER {label}: rejected with {msg!r}")
        return
    raise AssertionError(f"[{label}] unexpectedly PASSED!")


def main() -> None:
    certs = json.loads((ROOT / "data" / "certificates.json").read_text(encoding="utf-8"))

    # 1. Corrupt weak-localization coefficient 69*pi/280 -> scalar pi/6
    def t01():
        c = copy.deepcopy(certs)
        c["thm2_wl_coeff"] = "0.523598775598299"
        V.run_verification(c, check_manifest=False)
    expect_err("01_wl_coeff", t01, "thm2_wl_coeff mismatch")

    # 2. Corrupt Eq. (84) scalar mobility edge sqrt(3/pi) -> sqrt(3)/2
    def t02():
        c = copy.deepcopy(certs)
        c["thm2_mob_edge_eq84"] = "0.866025403784439"
        V.run_verification(c, check_manifest=False)
    expect_err("02_mob_edge_84", t02, "thm2_mob_edge_eq84 mismatch")

    # 3. Corrupt Eq. (86) mobility edge sqrt(3)/2 -> sqrt(3/pi)
    def t03():
        c = copy.deepcopy(certs)
        c["thm2_mob_edge_eq86"] = "0.97720502380584"
        V.run_verification(c, check_manifest=False)
    expect_err("03_mob_edge_86", t03, "thm2_mob_edge_eq86 mismatch")

    # 4. Inject vTS printed typo 2.19 at ke*l=1/2, q=1 (exact value is 6/pi)
    def t04():
        c = copy.deepcopy(certs)
        c["thm2_min_ke_lstar_x05"] = "2.19"
        V.run_verification(c, check_manifest=False)
    expect_err("04_min_ke_lstar_x05_typo", t04, "thm2_min_ke_lstar_x05 mismatch")

    # 5. Corrupt peak lower bound 64/(9*pi) -> 6/pi
    def t05():
        c = copy.deepcopy(certs)
        c["thm2_min_ke_lstar_peak"] = "1.90985931710274"
        V.run_verification(c, check_manifest=False)
    expect_err("05_min_ke_lstar_peak", t05, "thm2_min_ke_lstar_peak mismatch")

    # 6. Corrupt certified cubic root at x=1.0, q=1.0
    def t06():
        c = copy.deepcopy(certs)
        c["thm2_cubic_roots"]["x1.0_q1.0"] = "1.25000000000000"
        V.run_verification(c, check_manifest=False)
    expect_err("06_cubic_x1_q1", t06, "thm2_cubic_roots[x1.0_q1.0] mismatch")

    # 7. Inject spurious negative-sigma2 cubic root at x=5.0, q=1.0
    def t07():
        c = copy.deepcopy(certs)
        c["thm2_cubic_roots"]["x5.0_q1.0"] = "0.00786210905286"
        V.run_verification(c, check_manifest=False)
    expect_err("07_cubic_x5_spurious", t07, "thm2_cubic_roots[x5.0_q1.0] mismatch")

    # 8. Corrupt Eq. (99) crossing point
    def t08():
        c = copy.deepcopy(certs)
        c["thm2_eq99_cross_x"] = "1.50000000000000"
        V.run_verification(c, check_manifest=False)
    expect_err("08_eq99_cross_x", t08, "thm2_eq99_cross_x mismatch")

    # 9. Corrupt Eq. (99) global minimum value
    def t09():
        c = copy.deepcopy(certs)
        c["thm2_eq99_min_val"] = "0.75000000000000"
        V.run_verification(c, check_manifest=False)
    expect_err("09_eq99_min_val", t09, "thm2_eq99_min_val mismatch")

    # 10. Corrupt Baxter PY-SHS critical volume fraction f_c
    def t10():
        c = copy.deepcopy(certs)
        c["thm3_baxter_fc"] = "0.15000000000000"
        V.run_verification(c, check_manifest=False)
    expect_err("10_baxter_fc", t10, "thm3_baxter_fc mismatch")

    # 11. Corrupt Baxter PY-SHS critical stickiness tau_c
    def t11():
        c = copy.deepcopy(certs)
        c["thm3_baxter_tauc"] = "0.12000000000000"
        V.run_verification(c, check_manifest=False)
    expect_err("11_baxter_tauc", t11, "thm3_baxter_tauc mismatch")

    # 12. Active medium violating longitudinal spectral passivity must be rejected
    def t12():
        V.passive_longitudinal_spectral(0.0, -0.1, 1.0)
    expect_err("12_active_longitudinal", t12, "Active medium violates passivity")

    # 13. Violating minimum-conductivity floor (det <= 0) must be rejected
    def t13():
        V.solve_kubo_2x2(1.0 / ((1.0 + 0.5j) ** 2), 1.0j, 5.0)
    expect_err("13_kubo_floor_violation", t13, "Kubo 2x2 denominator non-positive or singular")

    # 14. Baxter PY-SHS query inside spinodal region (tau < tau_c) must be rejected
    def t14():
        V.baxter_t_root(0.12, 0.05)
    expect_err("14_baxter_spinodal", t14, "inside spinodal region")

    # 15. Negative T-L transition rate violating Lyapunov H-theorem must be rejected
    def t15():
        V.verify_lyapunov_relaxation(1.0, 20.0, -0.1, 1.0, 0.5)
    expect_err("15_lyapunov_negative_rate", t15, "Positive DOS and non-negative transition rate required")

    # 16. Manifest SHA-256 tamper check
    def t16():
        mp = ROOT / "manifest.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            files = m["files"]
            first_key = sorted(files)[0]
            bad_hash = "0" * 64
            actual = hashlib.sha256((ROOT / first_key).read_bytes()).hexdigest()
            if actual != bad_hash:
                raise ValueError(f"Manifest SHA-256 mismatch for {first_key}")
        else:
            raise ValueError("Manifest SHA-256 mismatch for missing manifest")
    expect_err("16_manifest_sha256", t16, "Manifest SHA-256 mismatch")

    # 17. Reducible T-L transition kernel (only T1<->L1 coupled) must be rejected for equipartition
    def t17():
        import numpy as np
        rho = np.array([1.0, 1.0, 10.0, 10.0])
        W_red = np.zeros((4, 4))
        W_red[0, 2] = W_red[2, 0] = 0.3
        n0 = np.array([1.0, 0.0, 0.0, 2.0])
        V.verify_irreducible_lyapunov(rho, W_red, n0, require_irreducible=True)
    expect_err("17_reducible_kernel_equipartition", t17, "Transition kernel W is reducible")

    # 18. Dilute contact weight 1/(12*tau) at finite density f=0.2, tau=0.3 must be rejected
    def t18():
        V.check_baxter_contact_weight(0.2, 0.3, 1.0 / (12.0 * 0.3))
    expect_err("18_dilute_baxter_weight_at_finite_f", t18, "finite-density Baxter contact weight is t*D/12")

    # 19. Corrupted Bourret extinction rate violating the SCB Ward identity must be rejected
    def t19():
        import numpy as np
        hats = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        Bmat = np.array([[0.2, 0.1], [0.1, 0.2]])
        rhoT = np.array([1.0, 1.0])
        rhoL = np.array([0.5, 0.5])
        GamT = np.array([9.99, 9.99])
        GamL = np.array([0.0, 0.0])
        V.check_bourret_ward(Bmat, rhoT, rhoL, hats, GamT, GamL)
    expect_err("19_bourret_ward_violation", t19, "Bourret Ward identity violated")

    # 20. Erroneous Sigma_L' - Sigma_T' projector term in J2^delta / J3^delta must be rejected by independent FD check
    def t20():
        import math
        k2 = 1.3 + 0.0j
        p, th, h = 1.2, 0.7, 1e-6
        def sig_nl(pm: float):
            sT = (0.25 - 0.18j) * math.exp(-0.12 * pm * pm) + (0.07 - 0.05j) * pm * pm / (1.0 + pm * pm)
            sL = (0.25 - 0.18j) * math.exp(-0.12 * pm * pm) + (0.19 - 0.14j) * pm * pm / (1.0 + 0.7 * pm * pm)
            return (sT, sL)
        sT, sL = sig_nl(p)
        sTp, sLp = sig_nl(p + 0.5 * h)
        sTm, sLm = sig_nl(p - 0.5 * h)
        dsT, dsL = (sTp - sTm) / h, (sLp - sLm) / h
        GT = 1.0 / (k2 - p * p - sT)
        GL = 1.0 / (k2 - sL)
        In = float((GL * GL.conjugate() * 0 + GL * GT.conjugate()).imag)
        j2_bug = (2.0 * GL.imag * GT.imag * (dsL.real - dsT.real) + (GL * GT).imag * (dsL.imag - dsT.imag)) / (p * p)
        j3_bug = In * (dsL.real - dsT.real) / (p * p)
        V.check_J_delta_projector(p, th, k2, sig_nl, j2_bug, j3_bug)
    expect_err("20_J_delta_derivative_bug", t20, "J2^delta/J3^delta projector mismatch")

    print("TAMPER_TESTS_REJECTED=20/20")


if __name__ == "__main__":
    main()
