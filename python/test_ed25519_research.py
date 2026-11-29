#!/usr/bin/env python3
"""
test_ed25519_research.py — 12-Case Zero-Knowledge Verification Suite for `ed25519_research_complete.py`.
"""

import hashlib
import math
import os
import secrets
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed
import ed25519_auto_audit as ea
import ed25519_research_complete as rc
import test_ed25519_advanced as t_adv

ED_L = ed.ED_L


def run_research_tests():
    t_start = time.perf_counter()
    passed = 0
    total = 0

    def _ok(name: str, detail: str, dt: float):
        nonlocal passed, total
        passed += 1
        total += 1
        print(f"  [PASS {passed:02d}] {name:<34s} | {dt*1000:7.1f} ms | {detail}")

    print("================================================================================")
    print(" Ed25519 Research-Complete Solvers — 12-Case Zero-Knowledge Verification Suite")
    print("================================================================================")

    # 1. Clean Control (0 FP across all research detectors!)
    t0 = time.perf_counter()
    _, a_cl = t_adv._rand_clamped()
    rs_cl = [secrets.randbelow(ED_L - 1) + 1 for _ in range(120)]
    slots_cl = sorted(300_000_000 + secrets.randbelow(50_000) for _ in range(120))
    d_cl = t_adv._make_dataset(a_cl, rs_cl)
    assert not rc.check_montgomery_twist_legendre_ed(d_cl)["anomaly"]
    assert not rc.check_advanced_spectral_stats_ed(d_cl, slots=slots_cl)["anomaly"]
    assert rc.solve_asymmetric_range_hnp_ed(d_cl["t_list"][:30], d_cl["u_list"][:30], d_cl, ea.verify_ed25519_key, bits_list=(16,)) is None
    _ok("01_RESEARCH_CLEAN_CONTROL", "0 false positives across all research detectors", time.perf_counter() - t0)

    # 2. X52: Asymmetric Unknown-Center Range HNP (r_i in [0.37*L, 0.37*L + L/2^12])
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    r_center = int(0.37 * ED_L)
    rs = [(r_center + secrets.randbelow(ED_L >> 12)) % ED_L for _ in range(36)]
    d = t_adv._make_dataset(a_mod, rs)
    res = rc.solve_asymmetric_range_hnp_ed(d["t_list"], d["u_list"], d, ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"X52 failed: {res}"
    _ok("02_X52_ASYMMETRIC_RANGE_HNP", res[1], time.perf_counter() - t0)

    # 3. X51: Two-Window Split-MidBit HNP (8b zeros at MSB + 8b zeros at bit shift 64)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    mask_mid = ~(((1 << 8) - 1) << (252 - 64 - 8))
    rs = [(secrets.randbelow((ED_L >> 8) - 1) + 1) & mask_mid for _ in range(26)]
    d = t_adv._make_dataset(a_mod, rs)
    res = rc.solve_split_midbit_hnp_ed(d["t_list"], d["u_list"], d, ea.verify_ed25519_key, mid_shift=64, bits_per_win=8)
    assert res is not None and res[0] == a_mod, f"X51 failed: {res}"
    _ok("03_X51_SPLIT_MSB_MIDBIT_HNP", res[1], time.perf_counter() - t0)

    # 4. X55: Outlier-Trimming LLL (3 random 252b outliers hidden among 38 12b-MSB sigs!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow((ED_L >> 12) - 1) + 1 for _ in range(38)]
    for oi in (3, 15, 29):
        rs[oi] = secrets.randbelow(ED_L - 1) + 1
    d = t_adv._make_dataset(a_mod, rs)
    res = rc.solve_outlier_trim_lll_ed(d["t_list"], d["u_list"], d, ea.verify_ed25519_key, bits=12)
    assert res is not None and res[0] == a_mod, f"X55 failed: {res}"
    _ok("04_X55_OUTLIER_TRIM_LLL", res[1], time.perf_counter() - t0)

    # 5. X54 + N47: Progressive BKZ (10->18->24->30) + Rerandomization on 6-bit MSB leak
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow((ED_L >> 6) - 1) + 1 for _ in range(56)]
    d = t_adv._make_dataset(a_mod, rs)
    res = rc.solve_progressive_bkz_ed(d["t_list"], d["u_list"], d, ea.verify_ed25519_key, bits=6)
    assert res is not None and res[0] == a_mod, f"X54/N47 failed: {res}"
    _ok("05_X54_N47_PROGRESSIVE_BKZ", res[1], time.perf_counter() - t0)

    # 6. X41 + X42: Cross-Key Fault Graph (1-bit fault + small offset between 2 wallets -> both keys solved!)
    t0 = time.perf_counter()
    _, a1 = t_adv._rand_clamped()
    _, a2 = t_adv._rand_clamped()
    rx, ry = secrets.randbelow(ED_L - 1) + 1, secrets.randbelow(ED_L - 1) + 1
    rs1 = [rx, ry] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    rs2 = [(rx + (1 << 144)) % ED_L, (ry - 73) % ED_L] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    rec = rc.check_cross_key_fault_graph_ed({"wA": t_adv._make_dataset(a1, rs1), "wB": t_adv._make_dataset(a2, rs2)}, ea.verify_ed25519_key)
    assert rec["wA"][0] == a1 and rec["wB"][0] == a2, f"X41/X42 failed: {rec}"
    _ok("06_X41_X42_CROSS_KEY_FAULT", rec["wA"][1], time.perf_counter() - t0)

    # 7. Y14 + Y15: Partially-Deterministic Nonce on Repeated Message (r_j = r_i + 321456)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    msgs = [f"m_{i}".encode() for i in range(12)]
    msgs[9] = msgs[2]
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(12)]
    rs[9] = (rs[2] + 321456) % ED_L
    res = rc.check_partially_det_repeated_msg_ed(t_adv._make_dataset(a_mod, rs, msgs=msgs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"Y14/Y15 failed: {res}"
    _ok("07_Y14_Y15_PARTIALLY_DET_MSG", res[1], time.perf_counter() - t0)

    # 8. Y33: Weak Unix-Timestamp Seed (SHA256(str(1735689642)), 1-sig recovery!)
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    ts_true = 1735689642
    r0 = int.from_bytes(hashlib.sha256(str(ts_true).encode()).digest(), "little") % ED_L
    rs = [r0] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(7)]
    res = rc.check_weak_timestamp_seed_ed(t_adv._make_dataset(a_mod, rs), center_ts=1735689600, verify_fn=ea.verify_ed25519_key, radius=100)
    assert res is not None and res[0] == a_mod, f"Y33 failed: {res}"
    _ok("08_Y33_WEAK_TIMESTAMP_SEED", res[1], time.perf_counter() - t0)

    # 9. Y46: Montgomery u-coordinate Legendre Twist Detection
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(12)]
    d_tw = t_adv._make_dataset(a_mod, rs)
    # Find a non-curve y whose Montgomery u lies on the quadratic twist
    y_bad = 2
    while ed.decode_point(y_bad.to_bytes(32, "little")) is not None:
        y_bad += 1
    d_tw["R_int_list"][3] = y_bad
    leg = rc.check_montgomery_twist_legendre_ed(d_tw)
    assert leg["anomaly"] and leg["twist_cnt"] == 1, f"Y46 failed: {leg}"
    _ok("09_Y46_MONTGOMERY_TWIST_DETECT", f"twist_cnt={leg['twist_cnt']}/{leg['checked']}", time.perf_counter() - t0)

    # 10. X74: NIST SP 800-22 DFT Test on periodic bit-pattern S
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    d_dft = t_adv._make_dataset(a_mod, [secrets.randbelow(ED_L - 1) + 1 for _ in range(80)])
    d_dft["S_list"] = [int.from_bytes(b"\xaa" * 31, "little") ^ i for i in range(80)]
    sp = rc.check_advanced_spectral_stats_ed(d_dft)
    assert any("X74_" in f for f in sp["flags"]), f"X74 failed: {sp}"
    _ok("10_X74_NIST_SP800_22_DFT", [f for f in sp["flags"] if "X74" in f][0], time.perf_counter() - t0)

    # 11. Y67 + X69: Spectral Entropy + Rao's Spacing Test on clustered sinusoidal S
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    d_sin = t_adv._make_dataset(a_mod, [secrets.randbelow(ED_L - 1) + 1 for _ in range(128)])
    d_sin["S_list"] = [int((0.5 + 0.12 * math.sin(2.0 * math.pi * i / 8.0)) * ED_L) for i in range(128)]
    sp = rc.check_advanced_spectral_stats_ed(d_sin)
    assert any("Y67_" in f for f in sp["flags"]) and any("X69_" in f for f in sp["flags"]), f"Y67/X69 failed: {sp}"
    _ok("11_Y67_SPEC_ENT_X69_RAO", " | ".join(f for f in sp["flags"] if f.startswith(("Y67", "X69"))), time.perf_counter() - t0)

    # 12. X61: Lomb-Scargle Periodogram on uneven `slots` with periodic modulation
    t0 = time.perf_counter()
    _, a_mod = t_adv._rand_clamped()
    slots = []
    cur_s = 300_000_000
    for _ in range(120):
        cur_s += secrets.randbelow(17) + 1
        slots.append(cur_s)
    d_ls = t_adv._make_dataset(a_mod, [secrets.randbelow(ED_L - 1) + 1 for _ in range(120)])
    # Periodic signal in uneven slot time (period = 100 slots)
    d_ls["S_list"] = [int((0.5 + 0.35 * math.sin(2.0 * math.pi * (sl - slots[0]) / 100.0)) * ED_L) for sl in slots]
    sp = rc.check_advanced_spectral_stats_ed(d_ls, slots=slots)
    assert any("X61_" in f for f in sp["flags"]), f"X61 failed: {sp}"
    _ok("12_X61_LOMB_SCARGLE_SLOTS", [f for f in sp["flags"] if "X61" in f][0], time.perf_counter() - t0)

    print("================================================================================")
    print(f" ALL {passed}/{total} ZERO-KNOWLEDGE RESEARCH-COMPLETE TESTS PASSED in {time.perf_counter()-t_start:.2f}s!")
    print("================================================================================")


if __name__ == "__main__":
    run_research_tests()
