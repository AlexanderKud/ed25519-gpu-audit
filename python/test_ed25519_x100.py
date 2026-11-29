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
    print(" Ed25519 X1-X100 & Y1-Y100 Solvers — 37-Case Zero-Knowledge Verification Suite")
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

    # 21. X13: Shifted square PRNG r_{i+1} = (r_i + c)^2 mod L
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    c_sh = secrets.randbelow(ED_L - 2) + 2
    rs = [secrets.randbelow(ED_L - 2) + 2]
    for _ in range(7):
        rs.append(pow((rs[-1] + c_sh) % ED_L, 2, ED_L))
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"X13 failed: {res}"
    _ok("21_X13_SHIFTED_SQUARE_PRNG", res[1], time.perf_counter() - t0)

    # 22. X15: Shift-Lehmer PRNG r_{i+1} = 2^23 * r_i + beta mod L
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    be = secrets.randbelow(ED_L - 1) + 1
    rs = [secrets.randbelow(ED_L - 1) + 1]
    for _ in range(7):
        rs.append(((rs[-1] << 23) + be) % ED_L)
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"X15 failed: {res}"
    _ok("22_X15_SHIFT_LEHMER_PRNG", res[1], time.perf_counter() - t0)

    # 23. Y51: Cubic counter drift r_i = c0 + c1*i + c2*i^2 + c3*i^3 mod L
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    c0, c1, c2, c3 = [secrets.randbelow(ED_L - 1) + 1 for _ in range(4)]
    rs = [(c0 + c1 * i + c2 * i * i + c3 * i * i * i) % ED_L for i in range(10)]
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"Y51 failed: {res}"
    _ok("23_Y51_CUBIC_COUNTER_DRIFT", res[1], time.perf_counter() - t0)

    # 24. Y52: Degree-5 polynomial counter drift Delta^6 r_i == 0
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    cs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(6)]
    rs = [sum(cs[p] * (i ** p) for p in range(6)) % ED_L for i in range(12)]
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"Y52 failed: {res}"
    _ok("24_Y52_POLY_DEG5_COUNTER", res[1], time.perf_counter() - t0)

    # 25. X25: Symmetric triad R_i + R_k = [2]R_j
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(25)]
    rs[15] = (2 * rs[7] - rs[2]) % ED_L
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod, f"X25 failed: {hit}"
    _ok("25_X25_SYMMETRIC_TRIAD", hit[1], time.perf_counter() - t0)

    # 26. X24: Linear combo R_k = [2]R_i + R_j
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(25)]
    rs[18] = (2 * rs[4] + rs[9]) % ED_L
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod, f"X24 failed: {hit}"
    _ok("26_X24_LINEAR_COMBO_2RI_RJ", hit[1], time.perf_counter() - t0)

    # 27. Y44: Order-2 Torsion Shift R_j = R_i + T_2 (y_j = p - y_i, R_j != R_i -> defeats normal reuse!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(12)]
    rs[8] = rs[2]
    d_y44 = t_adv._make_dataset(a_mod, rs)
    # Shift R_8 by T_2 = (0, -1): y' = p - y, sign bit flipped -> R_8 != R_2!
    r8_int = d_y44["R_int_list"][8]
    y8 = r8_int & ((1 << 255) - 1)
    sgn8 = (r8_int >> 255) ^ 1
    y8_t2 = (ed.ED_P - y8) % ed.ED_P
    r8_t2_int = y8_t2 | (sgn8 << 255)
    d_y44["R_int_list"][8] = r8_t2_int
    d_y44["R_hex_list"][8] = r8_t2_int.to_bytes(32, "little").hex()
    d_y44["duplicates"] = []  # Normal reuse sees 0 duplicates!
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(d_y44, ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod, f"Y44 failed: {hit}"
    _ok("27_Y44_TORSION2_SHIFTED_REUSE", hit[1], time.perf_counter() - t0)

    # 28. X45/X46/X47: Related pubkeys across multi-wallet folder (A2=-A1, A3=[2]A1, A4=A1+B)
    t0 = time.perf_counter()
    _, a1 = t_adv._rand_clamped()
    a2, a3, a4 = (-a1) % ED_L, (2 * a1) % ED_L, (a1 + 1) % ED_L
    rs_s = [secrets.randbelow(ED_L - 1) + 1 for _ in range(6)]
    rels = x100.find_related_pubkeys_ed({
        "w1": t_adv._make_dataset(a1, rs_s, include_pubkey=True),
        "w2": t_adv._make_dataset(a2, rs_s, include_pubkey=True),
        "w3": t_adv._make_dataset(a3, rs_s, include_pubkey=True),
        "w4": t_adv._make_dataset(a4, rs_s, include_pubkey=True),
    })
    assert len(rels) >= 3, f"X45-X47 failed: {rels}"
    _ok("28_X45_X47_RELATED_PUBKEYS", f"{len(rels)} algebraic key relations found", time.perf_counter() - t0)

    # 29. Y82: SRAM Cold-Boot / Rowhammer asymmetric bit decay (bit 77 biased 85% -> 1)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(120)]
    d_dec = t_adv._make_dataset(a_mod, rs)
    for idx_b in range(102):  # 85% of rows have bit 77 forced to 1 (not 100% stuck!)
        d_dec["S_list"][idx_b] |= (1 << 77)
    inf_dec = x100.check_x100_info_theory_audit_ed(d_dec)
    assert inf_dec["anomaly"] and any("Y82_BIT_DECAY_BIAS" in fl for fl in inf_dec["flags"]), f"Y82 failed: {inf_dec}"
    _ok("29_Y82_SRAM_BIT_DECAY_BIAS", [f for f in inf_dec["flags"] if "Y82" in f][0], time.perf_counter() - t0)

    # 30. X73 + Y61: Wald-Wolfowitz Runs + Hurst Exponent on persistent trending S
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(100)]
    d_tr = t_adv._make_dataset(a_mod, rs)
    # First 50 in lower half, next 50 in upper half (1 run -> huge Runs Z & Hurst H > 0.85!)
    d_tr["S_list"] = [secrets.randbelow(ED_L >> 1) for _ in range(50)] + [(ED_L >> 1) + secrets.randbelow(ED_L >> 1) for _ in range(50)]
    inf_tr = x100.check_x100_info_theory_audit_ed(d_tr)
    assert any("X73_" in f for f in inf_tr["flags"]) and any("Y61_" in f for f in inf_tr["flags"]), f"X73/Y61 failed: {inf_tr}"
    _ok("30_X73_RUNS_Y61_HURST", " | ".join(f for f in inf_tr["flags"] if f.startswith(("X73", "Y61"))), time.perf_counter() - t0)

    # 31. Y45: General E[8] Torsion-4/8 Coset Nonce Reuse ([8]R_i == [8]R_j with R_i != R_j!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(12)]
    rs[9] = rs[3]
    d_y45 = t_adv._make_dataset(a_mod, rs)
    # Construct exact order-4 torsion point T_4 = (sqrt(-1) mod p, 0) in extended coords (I, 0, 1, 0)
    I_sq = pow(2, (ed.ED_P - 1) // 4, ed.ED_P)
    T4_pt = (I_sq, 0, 1, 0)
    R9_pt = ed.decode_point(bytes.fromhex(d_y45["R_hex_list"][9]))
    R9_shifted = ed.encode_point(ed.point_add(R9_pt, T4_pt))
    assert R9_shifted.hex() != d_y45["R_hex_list"][3]
    d_y45["R_hex_list"][9] = R9_shifted.hex()
    d_y45["R_int_list"][9] = int.from_bytes(R9_shifted, "little")
    d_y45["duplicates"] = []
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(d_y45, ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod, f"Y45 failed: {hit}"
    _ok("31_Y45_TORSION8_COSET_REUSE", hit[1], time.perf_counter() - t0)

    # 32. X5/X8: 4-bit wNAF Add-Skip / Sign-Flip Fault (r_7 = r_6 + 13 * 2^147)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(16)]
    rs[7] = (rs[6] + (13 << 147)) % ED_L
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod, f"X5/X8 failed: {hit}"
    _ok("32_X5_X8_WNAF4_FAULT", hit[1], time.perf_counter() - t0)

    # 33. X14: Quadratic-Inversive PRNG r_{i+1} = alpha * r_i^-2 + beta mod L (deg 5 poly!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    al, be = secrets.randbelow(ED_L - 2) + 2, secrets.randbelow(ED_L - 1) + 1
    rs = [secrets.randbelow(ED_L - 2) + 2]
    for _ in range(7):
        inv_sq = pow((rs[-1] * rs[-1]) % ED_L, -1, ED_L)
        rs.append((al * inv_sq + be) % ED_L)
    res = x100.check_x100_algebraic_prngs_ed(t_adv._make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"X14 failed: {res}"
    _ok("33_X14_QUADRATIC_INVERSIVE", res[1], time.perf_counter() - t0)

    # 34. X36: BLAKE2b(0^32 || M) zero-prefix nonce (1-sig recovery!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    msgs = [f"b2b_msg_{i}".encode() for i in range(8)]
    rs = [int.from_bytes(hashlib.blake2b(b"\x00" * 32 + m).digest(), "little") % ED_L for m in msgs]
    hit, _ = x100.check_x100_direct_and_point_solvers_ed(t_adv._make_dataset(a_mod, rs, msgs=msgs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod, f"X36 failed: {hit}"
    _ok("34_X36_BLAKE2B_ZERO_PREFIX", hit[1], time.perf_counter() - t0)

    # 35. X37 + X39: Wrong challenge order H(M||R||A) & Big-Endian h warnings
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    A_b = ed.encode_point(ed.point_mul(a_mod, ed.ED_B))
    msgs = [f"ord_m_{i}".encode() for i in range(8)]
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    r0_b = ed.encode_point(ed.point_mul(rs[0], ed.ED_B))
    h_ord = int.from_bytes(hashlib.sha512(msgs[0] + r0_b + A_b).digest(), "little") % ED_L
    _, w_ord = x100.check_x100_direct_and_point_solvers_ed(
        t_adv._make_dataset(a_mod, rs, msgs=msgs, override_h=[h_ord] + [None] * 7, include_pubkey=True), ea.verify_ed25519_key
    )
    h_be = int.from_bytes(hashlib.sha512(r0_b + A_b + msgs[0]).digest(), "big") % ED_L
    _, w_be = x100.check_x100_direct_and_point_solvers_ed(
        t_adv._make_dataset(a_mod, rs, msgs=msgs, override_h=[h_be] + [None] * 7, include_pubkey=True), ea.verify_ed25519_key
    )
    assert any("X37_" in w for w in w_ord) and any("X39_" in w for w in w_be), f"X37/X39 failed: {w_ord}, {w_be}"
    _ok("35_X37_ORDER_X39_BE_CHALLENGE", f"{w_ord[0]} | {w_be[0]}", time.perf_counter() - t0)

    # 36. Y96: Pubkey torsion-8 audit (A' = A + T_8)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    d_pk = t_adv._make_dataset(a_mod, rs, include_pubkey=True)
    A_pt = ed.decode_point(bytes.fromhex(d_pk["pubkey_hex"]))
    A_tor = ed.encode_point(ed.point_add(A_pt, T4_pt))
    d_pk["pubkey_hex"] = A_tor.hex()
    _, w_pk = x100.check_x100_direct_and_point_solvers_ed(d_pk, ea.verify_ed25519_key)
    assert "Y96_PUBKEY_A_HAS_TORSION8" in w_pk, f"Y96 failed: {w_pk}"
    _ok("36_Y96_PUBKEY_TORSION8_AUDIT", w_pk[0], time.perf_counter() - t0)

    # 37. X72 + X75: Markov nibble transition chi2 + Longest bit run (>=34)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(80)]
    d_mk = t_adv._make_dataset(a_mod, rs)
    # Inject 48-bit zero run + structured repeating nibble pattern 0x5A
    d_mk["S_list"] = [((int.from_bytes(b"\x5a" * 31, "little")) ^ (i << 80)) % ED_L for i in range(80)]
    d_mk["S_list"][3] &= ~(((1 << 48) - 1) << 20)
    inf_mk = x100.check_x100_info_theory_audit_ed(d_mk)
    assert any("X72_" in f for f in inf_mk["flags"]) and any("X75_" in f for f in inf_mk["flags"]), f"X72/X75 failed: {inf_mk}"
    _ok("37_X72_MARKOV_X75_LONGEST_RUN", " | ".join(f for f in inf_mk["flags"] if f.startswith(("X72", "X75"))), time.perf_counter() - t0)

    print("================================================================================")
    print(f" ALL {passed}/{total} ZERO-KNOWLEDGE X1-X100 & Y1-Y100 TESTS PASSED in {time.perf_counter()-t_start:.2f}s!")
    print("================================================================================")


if __name__ == "__main__":
    run_x100_tests()
