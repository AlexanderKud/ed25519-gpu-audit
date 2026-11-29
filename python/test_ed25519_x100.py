#!/usr/bin/env python3
"""
test_ed25519_x100.py — 20-Case Zero-Knowledge Verification Suite for Ed25519 Hypotheses X1-X100.
"""

import hashlib
import os
import secrets
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed
import ed25519_auto_audit as ea
import ed25519_x100_solvers as x100
import test_ed25519_advanced as t_adv

ED_L = ed.ED_L


def run_x100_tests():
    t_start = time.perf_counter()
    passed = 0
    total = 0

    def _ok(name: str, detail: str, dt: float):
        nonlocal passed, total
        passed += 1
        total += 1
        print(f"  [PASS {passed:02d}] {name:<34s} | {dt*1000:7.1f} ms | {detail}")

    print("================================================================================")
    print(" Ed25519 X1-X100 Solvers — 20-Case Zero-Knowledge Verification Suite")
    print("================================================================================")

    # 1. Clean control (0 false positives across all X100 solvers & info-theory checks)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(80)]
    d_cl = t_adv._make_dataset(a_mod, rs, include_pubkey=True)
    assert x100.check_x100_direct_and_point_solvers_ed(d_cl, ea.verify_ed25519_key) == (None, [])
    assert x100.check_x100_algebraic_prngs_ed(d_cl, ea.verify_ed25519_key) is None
    assert not x100.check_x100_info_theory_audit_ed(d_cl)["anomaly"]
    _ok("01_X100_CLEAN_CONTROL", "0 false positives across all X100 checks", time.perf_counter() - t0)

    # 2. X4/X21: Double-Skip Fault R_i = [2]R_j + B
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(25)]
    rs[14] = (2 * rs[3] + 1) % ED_L
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("02_X4_X21_DOUBLE_SKIP_FAULT", hit[1], time.perf_counter() - t0)

    # 3. X22: Difference triad R_k = R_i - R_j
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(25)]
    rs[19] = (rs[5] - rs[11]) % ED_L
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("03_X22_DIFFERENCE_TRIAD", hit[1], time.perf_counter() - t0)

    # 4. X23: Octupled nonce R_j = [8]R_i
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(25)]
    rs[17] = (8 * rs[4]) % ED_L
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("04_X23_OCTUPLED_NONCE", hit[1], time.perf_counter() - t0)

    # 5. X26/X27: Decimal 10^9 offset on adjacent pair
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(20)]
    rs[9] = (rs[8] + 10**9) % ED_L
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("05_X26_DECIMAL_10P9_OFFSET", hit[1], time.perf_counter() - t0)

    # 6. X28/X30: R_i = A + B (1-sig recovery!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(10)]
    rs[4] = (a_mod + 1) % ED_L
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs, include_pubkey=True), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("06_X30_NONCE_R_EQ_A_PLUS_B", hit[1], time.perf_counter() - t0)

    # 7. X33: Chained nonce r_i = S_{i-1} (1-sig recovery!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    A_b = ed.encode_point(ed.point_mul(a_mod, ed.ED_B))
    r0 = secrets.randbelow(ED_L - 1) + 1
    R0 = ed.encode_point(ed.point_mul(r0, ed.ED_B))
    h0 = ed.ed25519_challenge(R0, A_b, b"m0")
    s0 = (r0 + h0 * a_mod) % ED_L
    rs = [r0, s0] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    d_ch = t_adv._make_dataset(a_mod, rs, override_h=[h0] + [None] * 9)
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(d_ch, ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("07_X33_NONCE_FROM_PREV_S", hit[1], time.perf_counter() - t0)

    # 8. X34: Secretless SHA512(pubkey) nonce (1-sig recovery!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    A_b = ed.encode_point(ed.point_mul(a_mod, ed.ED_B))
    r_pub = int.from_bytes(hashlib.sha512(A_b).digest(), "little") % ED_L
    rs = [r_pub] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(7)]
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs, include_pubkey=True), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("08_X34_SECRETLESS_SHA512_PUB", hit[1], time.perf_counter() - t0)

    # 9. X35: Secretless SHA256(msg) nonce (1-sig recovery!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    msgs = [f"secretless_msg_{i}".encode() for i in range(8)]
    rs = [int.from_bytes(hashlib.sha256(m).digest(), "little") % ED_L for m in msgs]
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs, msgs=msgs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("09_X35_SECRETLESS_SHA256_MSG", hit[1], time.perf_counter() - t0)

    # 10. X19: Midpoint recurrence r_{i+2} = (r_{i+1} + r_i)/2
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    inv2 = pow(2, -1, ED_L)
    rs = [secrets.randbelow(ED_L - 1) + 1, secrets.randbelow(ED_L - 1) + 1]
    for _ in range(8):
        rs.append(((rs[-1] + rs[-2]) * inv2) % ED_L)
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("10_X19_MIDPOINT_RECURRENCE", res[1], time.perf_counter() - t0)

    # 11. X20: Chained affine S_{i-1} (r_i = alpha * S_{i-1} + beta)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    A_b = ed.encode_point(ed.point_mul(a_mod, ed.ED_B))
    al, be = secrets.randbelow(ED_L - 2) + 2, secrets.randbelow(ED_L - 1) + 1
    rs, hs = [], []
    r_cur = secrets.randbelow(ED_L - 1) + 1
    for i in range(8):
        Rb = ed.encode_point(ed.point_mul(r_cur, ed.ED_B))
        hv = ed.ed25519_challenge(Rb, A_b, f"x20_{i}".encode())
        sv = (r_cur + hv * a_mod) % ED_L
        rs.append(r_cur)
        hs.append(hv)
        r_cur = (al * sv + be) % ED_L
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs, override_h=hs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("11_X20_CHAINED_AFFINE_S", res[1], time.perf_counter() - t0)

    # 12. X16: Sequential inverse r_{i+1} = r_i^-1 mod L
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    r0 = secrets.randbelow(ED_L - 2) + 2
    rs = [r0, pow(r0, -1, ED_L)] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(6)]
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("12_X16_SEQUENTIAL_INVERSE", res[1], time.perf_counter() - t0)

    # 13. X17: Sum of squares r_{i+2} = r_{i+1}^2 + r_i^2
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1, secrets.randbelow(ED_L - 1) + 1]
    for _ in range(6):
        rs.append((rs[-1] * rs[-1] + rs[-2] * rs[-2]) % ED_L)
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("13_X17_SUM_OF_SQUARES_PRNG", res[1], time.perf_counter() - t0)

    # 14. X18: Product PRNG r_{i+2} = r_{i+1} * r_i
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 2) + 2, secrets.randbelow(ED_L - 2) + 2]
    for _ in range(6):
        rs.append((rs[-1] * rs[-2]) % ED_L)
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("14_X18_PRODUCT_PRNG", res[1], time.perf_counter() - t0)

    # 15. X12: Cubic LCG r_{i+1} = alpha * r_i^3 + beta mod L
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    al, be = secrets.randbelow(ED_L - 2) + 2, secrets.randbelow(ED_L - 1) + 1
    rs = [secrets.randbelow(ED_L - 2) + 2]
    for _ in range(7):
        rs.append((al * pow(rs[-1], 3, ED_L) + be) % ED_L)
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("15_X12_CUBIC_LCG_PRNG", res[1], time.perf_counter() - t0)

    # 16. X11: 3rd-order homogeneous linear recurrence
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    c1, c2, c3 = [secrets.randbelow(ED_L - 2) + 2 for _ in range(3)]
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(3)]
    for _ in range(7):
        rs.append((c1 * rs[-1] + c2 * rs[-2] + c3 * rs[-3]) % ED_L)
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("16_X11_LINEAR_REC_ORD3", res[1], time.perf_counter() - t0)

    # 17. X98: Balanced sum nonce pool (sum(r_i) == 0 mod L)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(19)]
    rs.append((-sum(rs)) % ED_L)
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("17_X98_BALANCED_SUM_POOL", hit[1], time.perf_counter() - t0)

    # 18. X95: Weak clamped key a = 2^254 + 8*k (k = 654321 < 2^20) via BSGS on A!
    t0 = time.perf_counter()
    a_weak = ((1 << 254) + 8 * 654321) % ED_L
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_weak, rs, include_pubkey=True), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_weak
    _ok("18_X95_WEAK_CLAMPED_KEY_BSGS", hit[1], time.perf_counter() - t0)

    # 19. X100: RFC 8032 known test vector key
    t0 = time.perf_counter()
    sd = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    a_rfc = ed.clamp_scalar(int.from_bytes(hashlib.sha512(sd).digest()[:32], "little")) % ED_L
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_rfc, rs, include_pubkey=True), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_rfc
    _ok("19_X100_RFC8032_TEST_KEY", hit[1], time.perf_counter() - t0)

    # 20. X70 + X71 + X78 + X79 + X80: Info-theory audit catches monotonic / quantized / compressible S
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(80)]
    d_bad = t_adv._make_dataset(a_mod, rs)
    # Inject quantized monotonic S (triggers X70, X71, X78, X79!)
    d_bad["S_list"] = [(1000 + i * 256) for i in range(80)]
    inf = x100.check_x100_info_theory_audit_ed(d_bad)
    assert inf["anomaly"] and len(inf["flags"]) >= 3, f"X70-X80 failed: {inf}"
    _ok("20_X70_X80_INFO_THEORY_AUDIT", " | ".join(inf["flags"]), time.perf_counter() - t0)

    print("================================================================================")
    print(f" ALL {passed}/{total} ZERO-KNOWLEDGE X1-X100 TESTS PASSED in {time.perf_counter()-t_start:.2f}s!")
    print("================================================================================")


if __name__ == "__main__":
    run_x100_tests()
