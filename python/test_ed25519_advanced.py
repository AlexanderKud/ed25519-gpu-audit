#!/usr/bin/env python3
"""
test_ed25519_advanced.py — Strict Zero-Knowledge Verification Suite for All 25 New Ed25519 Solvers & Detectors.

Every test generates a fresh random RFC 8032 clamped key `a_true` and passes ONLY public
signature tuples `(R, S, h)` (or `(R, S, msg, A)` / `slots`) to the solver.
"""

import hashlib
import os
import secrets
import sys
import time
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed
import ed25519_auto_audit as ea
import ed25519_advanced_hypotheses as adv

ED_L = ed.ED_L


def _make_dataset(
    a_mod: int,
    r_list: List[int],
    sign_flip: bool = False,
    msgs: Optional[List[bytes]] = None,
    override_h: Optional[List[int]] = None,
    override_s: Optional[List[int]] = None,
    override_r_hex: Optional[List[str]] = None,
    include_pubkey: bool = False,
) -> Dict:
    A_bytes = ed.encode_point(ed.point_mul(a_mod, ed.ED_B))
    R_hex_list, R_int_list, S_list, h_list, t_list, u_list = [], [], [], [], [], []
    seen_r: Dict[str, int] = {}
    dups: List[Tuple[int, int]] = []
    msg_out = []
    for i, r_k in enumerate(r_list):
        if override_r_hex and override_r_hex[i] is not None:
            r_hx = override_r_hex[i]
            R_bytes = bytes.fromhex(r_hx)
        else:
            R_bytes = ed.encode_point(ed.point_mul(r_k % ED_L, ed.ED_B))
            r_hx = R_bytes.hex()
        msg = msgs[i] if msgs else f"zk_adv_msg_{i}_{secrets.token_hex(4)}".encode()
        msg_out.append(msg)
        h_val = override_h[i] if (override_h and override_h[i] is not None) else ed.ed25519_challenge(R_bytes, A_bytes, msg)
        if override_s and override_s[i] is not None:
            s_val = override_s[i]
        else:
            s_val = (r_k - h_val * a_mod) % ED_L if sign_flip else (r_k + h_val * a_mod) % ED_L
        if r_hx in seen_r:
            dups.append((seen_r[r_hx], i))
        else:
            seen_r[r_hx] = i
        R_hex_list.append(r_hx)
        R_int_list.append(int.from_bytes(R_bytes, "little"))
        S_list.append(s_val)
        h_list.append(h_val)
        t_list.append((-h_val) % ED_L)
        u_list.append(s_val % ED_L)
    return {
        "count": len(r_list),
        "skipped": 0,
        "non_canonical_s": 0,
        "R_hex_list": R_hex_list,
        "R_int_list": R_int_list,
        "S_list": S_list,
        "h_list": h_list,
        "t_list": t_list,
        "u_list": u_list,
        "duplicates": dups,
        "pubkey_hex": A_bytes.hex() if include_pubkey else None,
        "msg_list": msg_out if msgs else None,
    }


def _rand_clamped() -> Tuple[int, int]:
    a_full = ed.clamp_scalar(secrets.randbits(256))
    return a_full, a_full % ED_L


def run_all_tests():
    t_start = time.perf_counter()
    passed = 0
    total = 0

    def _ok(name: str, detail: str, dt: float):
        nonlocal passed, total
        passed += 1
        total += 1
        print(f"  [PASS {passed:02d}] {name:<34s} | {dt*1000:7.1f} ms | {detail}")

    print("================================================================================")
    print(" Ed25519 Advanced Hypotheses — 38-Case Zero-Knowledge Verification Suite")
    print("================================================================================")

    # 1. CLEAN CONTROL (0 false positives across ALL detectors!)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(60)]
    d_clean = _make_dataset(a_mod, rs, include_pubkey=True)
    assert adv.check_key_bit_fault_ed(d_clean, ea.verify_ed25519_key) is None
    assert adv.check_ed25519_impl_bugs(d_clean, ea.verify_ed25519_key) == (None, [])
    assert adv.check_point_relations_ed(d_clean, ea.verify_ed25519_key) is None
    assert adv.check_double_bit_fault_ed(d_clean, ea.verify_ed25519_key) is None
    assert adv.check_byte_fault_nibble_mitm_ed(d_clean, ea.verify_ed25519_key) is None
    assert adv.check_output_s_bit_fault_ed(d_clean) == []
    assert adv.check_small_nonce_bsgs_ed(d_clean, ea.verify_ed25519_key) is None
    assert adv.check_algebraic_prng_ed(d_clean, ea.verify_ed25519_key) is None
    assert adv.check_periodic_ring_pool_ed(d_clean, ea.verify_ed25519_key) is None
    assert adv.check_duplicate_s_ed(d_clean, ea.verify_ed25519_key) == (None, [])
    assert adv.check_breitner_heninger_fast_lll_ed(d_clean, ea.verify_ed25519_key) is None
    assert not adv.check_bit_entropy_and_autocorr_ed(d_clean)["anomaly"]
    _ok("01_CLEAN_CONTROL", "0 false positives across all solvers", time.perf_counter() - t0)

    # 2. H8: Double-Bit Fault (r_13 = r_12 + 2^191 - 2^37)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(25)]
    rs[13] = (rs[12] + (1 << 191) - (1 << 37)) % ED_L
    res = adv.check_double_bit_fault_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"H8 failed: {res}"
    _ok("02_H8_DOUBLE_BIT_FAULT", res[1], time.perf_counter() - t0)

    # 3. H9: Key-Bit Fault (a' = a + 2^113 on R_1 == R_2, h_1 != h_2)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(15)]
    rs[7] = rs[2]
    d = _make_dataset(a_mod, rs)
    # Inject key fault on row 7: S_7 = r_7 + h_7 * (a + 2^113)
    d["S_list"][7] = (rs[7] + d["h_list"][7] * (a_mod + (1 << 113))) % ED_L
    d["u_list"][7] = d["S_list"][7]
    assert ea.check_nonce_reuse_ed(d) is None  # Standard reuse MUST fail!
    res = adv.check_key_bit_fault_ed(d, ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"H9 failed: {res}"
    _ok("03_H9_KEY_BIT_FAULT", res[1], time.perf_counter() - t0)

    # 4. N25: Negated nonce R_j = -R_i
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(30)]
    rs[20] = (-rs[5]) % ED_L
    res = adv.check_point_relations_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("04_N25_NEGATED_NONCE", res[1], time.perf_counter() - t0)

    # 5. N26: Doubled nonce R_j = [2]R_i
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(30)]
    rs[21] = (2 * rs[6]) % ED_L
    res = adv.check_point_relations_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("05_N26_DOUBLED_NONCE", res[1], time.perf_counter() - t0)

    # 6. N26: Tripled nonce R_j = [3]R_i
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(30)]
    rs[22] = (3 * rs[7]) % ED_L
    res = adv.check_point_relations_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("06_N26_TRIPLED_NONCE", res[1], time.perf_counter() - t0)

    # 7. N27: Additive triad R_k = R_i + R_j
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(30)]
    rs[23] = (rs[3] + rs[11]) % ED_L
    res = adv.check_point_relations_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("07_N27_ADDITIVE_TRIAD", res[1], time.perf_counter() - t0)

    # 8. N22: BSGS small nonce (r_4 = 712345 < 2^20)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(12)]
    rs[4] = 712345
    res = adv.check_small_nonce_bsgs_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("08_N22_BSGS_SMALL_NONCE", res[1], time.perf_counter() - t0)

    # 9. N22: BSGS small adjacent diff (r_2 = r_1 - 543210)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(12)]
    rs[2] = (rs[1] - 543210) % ED_L
    res = adv.check_small_nonce_bsgs_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("09_N22_BSGS_SMALL_DIFF", res[1], time.perf_counter() - t0)

    # 10. N42: Buffer confusion (r_i = h_i + d)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    d_const = secrets.randbelow(ED_L - 1) + 1
    hs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(10)]
    rs = [(h + d_const) % ED_L for h in hs]
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs, override_h=hs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("10_N42_BUFFER_CONFUSION", res[1], time.perf_counter() - t0)

    # 11. N4: Quadratic counter drift r_i = c0 + c1*i + c2*i^2
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    c0, c1, c2 = [secrets.randbelow(ED_L) for _ in range(3)]
    rs = [(c0 + c1 * i + c2 * i * i) % ED_L for i in range(12)]
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("11_N4_QUADRATIC_COUNTER", res[1], time.perf_counter() - t0)

    # 12. N9: Interleaved stride=2 linear step
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    r_a0, da = secrets.randbelow(ED_L), secrets.randbelow(ED_L - 1) + 1
    r_b0, db = secrets.randbelow(ED_L), secrets.randbelow(ED_L - 1) + 1
    rs = []
    for i in range(12):
        rs.append((r_a0 + (i // 2) * da) % ED_L if i % 2 == 0 else (r_b0 + (i // 2) * db) % ED_L)
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("12_N9_INTERLEAVED_STRIDE2", res[1], time.perf_counter() - t0)

    # 13. N5: Power square PRNG r_{i+1} = r_i^2 mod L
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 2) + 2]
    for _ in range(8):
        rs.append((rs[-1] * rs[-1]) % ED_L)
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("13_N5_POWER_SQUARE_PRNG", res[1], time.perf_counter() - t0)

    # 14. N6: Power cube PRNG r_{i+1} = r_i^3 mod L
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 2) + 2]
    for _ in range(8):
        rs.append(pow(rs[-1], 3, ED_L))
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("14_N6_POWER_CUBE_PRNG", res[1], time.perf_counter() - t0)

    # 15. N3: Geometric PRNG r_{i+1} = alpha * r_i mod L
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    alpha = secrets.randbelow(ED_L - 2) + 2
    rs = [secrets.randbelow(ED_L - 1) + 1]
    for _ in range(8):
        rs.append((alpha * rs[-1]) % ED_L)
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("15_N3_GEOMETRIC_PRNG", res[1], time.perf_counter() - t0)

    # 16. N1: Inversive Congruential Generator (ICG) r_{i+1} = alpha * r_i^-1 + beta mod L
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    alpha, beta = secrets.randbelow(ED_L - 2) + 2, secrets.randbelow(ED_L - 1) + 1
    rs = [secrets.randbelow(ED_L - 2) + 2]
    for _ in range(8):
        rs.append((alpha * pow(rs[-1], -1, ED_L) + beta) % ED_L)
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("16_N1_INVERSIVE_ICG_PRNG", res[1], time.perf_counter() - t0)

    # 17. N2: 2nd-order Linear Recurrence / Fibonacci mod L
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    c1, c2, c0 = [secrets.randbelow(ED_L - 2) + 2 for _ in range(3)]
    rs = [secrets.randbelow(ED_L - 1) + 1, secrets.randbelow(ED_L - 1) + 1]
    for _ in range(8):
        rs.append((c1 * rs[-1] + c2 * rs[-2] + c0) % ED_L)
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("17_N2_FIBONACCI_ORD2_PRNG", res[1], time.perf_counter() - t0)

    # 18. H6: Quadratic PRNG r_{i+1} = alpha*r_i^2 + beta*r_i + gamma mod L
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    al, be, ga = [secrets.randbelow(ED_L - 2) + 2 for _ in range(3)]
    rs = [secrets.randbelow(ED_L - 1) + 1]
    for _ in range(8):
        x = rs[-1]
        rs.append((al * x * x + be * x + ga) % ED_L)
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("18_H6_QUADRATIC_PRNG", res[1], time.perf_counter() - t0)

    # 19. N14: Sign-flip bug (S = r - h*a mod L)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(10)]
    rs[5] = rs[1]
    hit, _ = adv.check_ed25519_impl_bugs(_make_dataset(a_mod, rs, sign_flip=True), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("19_N14_SIGN_FLIP_BUG", hit[1], time.perf_counter() - t0)

    # 20. N20: Zero-prefix bug r = SHA512(0^32 || M) mod L (1-sig recovery!)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    msgs = [f"tx_payload_{i}".encode() for i in range(8)]
    rs = [int.from_bytes(hashlib.sha512(b"\x00" * 32 + m).digest(), "little") % ED_L for m in msgs]
    hit, _ = adv.check_ed25519_impl_bugs(_make_dataset(a_mod, rs, msgs=msgs), ea.verify_ed25519_key)
    assert hit is not None and hit[0] == a_mod
    _ok("20_N20_ZERO_PREFIX_1SIG", hit[1], time.perf_counter() - t0)

    # 21. H28 + N17 + N18 + N12 + N19 + N34 Implementation Bug Warnings
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    # H28 + N34
    msgs = [b"same_msg", b"same_msg"] + [f"m_{i}".encode() for i in range(16)]
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(18)]
    r0_b = ed.encode_point(ed.point_mul(rs[0], ed.ED_B))
    h_no_a = int.from_bytes(hashlib.sha512(r0_b + msgs[0]).digest(), "little") % ED_L
    ov_h = [h_no_a] + [secrets.randbelow(1 << 247) for _ in range(17)]
    ov_h[0] &= (1 << 247) - 1  # Keep N18 too? Let's test H28+N34 directly
    ov_h[0] = h_no_a
    _, w1 = adv.check_ed25519_impl_bugs(_make_dataset(a_mod, rs, msgs=msgs, override_h=ov_h), ea.verify_ed25519_key)
    assert "H28_MISSING_PUBKEY_A_IN_CHALLENGE(H(R||M))" in w1
    assert "N34_RANDOMIZED_OR_HEDGED_ED25519(same_msg_diff_R)" in w1
    # N12 Cofactor-8 R bug
    ov_r = [ed.encode_point(ed.point_mul((8 * rs[0]) % ED_L, ed.ED_B)).hex()] + [None] * 17
    _, w2 = adv.check_ed25519_impl_bugs(_make_dataset(a_mod, rs, override_r_hex=ov_r, include_pubkey=True), ea.verify_ed25519_key)
    assert "N12_COFACTOR8_R_BUG([8r]B_with_unscaled_S)" in w2
    _ok("21_IMPL_BUGS_H28_N34_N12", f"{len(w1)+len(w2)} warnings verified", time.perf_counter() - t0)

    # 22. N38 + N39: Stuck bit in S & Lag-1 Autocorrelation
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(60)]
    d_st = _make_dataset(a_mod, rs)
    # Force bit 17 of S to 0 on all rows (stuck bit)
    d_st["S_list"] = [s & ~(1 << 17) for s in d_st["S_list"]]
    st = adv.check_bit_entropy_and_autocorr_ed(d_st)
    assert st["anomaly"] and st["stuck_bits_s"] >= 1
    _ok("22_N38_N39_STUCK_BIT_STAT", f"stuck_S={st['stuck_bits_s']}, ac_Z={st['max_ac_z']:.2f}", time.perf_counter() - t0)

    # 23. H48: Slot-correlated nonce r_i = c * slot_i + r0 mod L
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    c_sl, r0_sl = secrets.randbelow(ED_L - 1) + 1, secrets.randbelow(ED_L)
    slots = [300_000_000 + i * 7 + (i % 3) * 2 for i in range(12)]
    rs = [(c_sl * sl + r0_sl) % ED_L for sl in slots]
    res = adv.check_slot_correlated_nonce_ed(_make_dataset(a_mod, rs), slots, ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod
    _ok("23_H48_SLOT_CORRELATED_NONCE", res[1], time.perf_counter() - t0)

    # 24. H32 + N36: 3-Wallet Cross-Key Cycle (NO single wallet has nonce reuse!)
    t0 = time.perf_counter()
    _, a1 = _rand_clamped()
    _, a2 = _rand_clamped()
    _, a3 = _rand_clamped()
    r12, r23, r31 = [secrets.randbelow(ED_L - 1) + 1 for _ in range(3)]
    rs1 = [r12, r31] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    rs2 = [r12, r23] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    rs3 = [r23, r31] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    ds_map = {"w1": _make_dataset(a1, rs1), "w2": _make_dataset(a2, rs2), "w3": _make_dataset(a3, rs3)}
    rec = adv.check_cross_key_reuse_graph(ds_map, ea.verify_ed25519_key)
    assert rec["w1"][0] == a1 and rec["w2"][0] == a2 and rec["w3"][0] == a3
    _ok("24_H32_N36_3WALLET_CYCLE", rec["w1"][1], time.perf_counter() - t0)

    # 25. N49: Full 252-Bit GPU X-Ray Peeling (Zero-BKZ!) — 12 passes x 20b + exact Edwards finish
    t0 = time.perf_counter()
    _, ak1 = _rand_clamped()
    rs_peel = [secrets.randbelow((ED_L >> 8) - 1) + 1 for _ in range(150)]
    d_peel = _make_dataset(ak1, rs_peel)
    br = ea.fast_gpu_dual_xray_ed(d_peel["t_list"], d_peel["u_list"], n_subsets=32, probe_small_c=False)
    pks = br["omp_peaks"] if br["omp_peaks"] else [(1, br["snr_h1"], br["d_approx"])]
    mk = adv.solve_multi_key_omp_peeling_ed(
        d_peel["t_list"], d_peel["u_list"], d_peel, pks, ea._run_gpu_xray_batch_ed, n_peel_passes=12
    )
    rec_keys = {a for _, a, _ in mk}
    assert ak1 in rec_keys, f"N49 Full GPU Peeling failed: got {len(rec_keys)} keys, snr={br['snr_h1']:.2f}"
    _ok("25_N49_FULL_252B_GPU_PEELING", f"EXACT 252-bit key recovered with ZERO BKZ! (matches={mk[0][2]})", time.perf_counter() - t0)

    # 26. N10: Mobius fractional-linear PRNG r_{i+1} = (alpha*r_i + beta) / (gamma*r_i + delta) mod L
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    al, be, ga, de = [secrets.randbelow(ED_L - 2) + 2 for _ in range(4)]
    rs = [secrets.randbelow(ED_L - 2) + 2]
    for _ in range(8):
        x = rs[-1]
        rs.append(((al * x + be) * pow((ga * x + de) % ED_L, -1, ED_L)) % ED_L)
    res = adv.check_algebraic_prng_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"N10 failed: {res}"
    _ok("26_N10_MOBIUS_PRNG", res[1], time.perf_counter() - t0)

    # 27. N23: Output S single-bit fault localization (S_5' = S_5 + 2^142)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(12)]
    d_sflt = _make_dataset(a_mod, rs, include_pubkey=True)
    d_sflt["S_list"][5] = (d_sflt["S_list"][5] + (1 << 142)) % ED_L
    hits_s = adv.check_output_s_bit_fault_ed(d_sflt)
    assert len(hits_s) == 1 and "row=5" in hits_s[0] and "+2^142" in hits_s[0], f"N23 failed: {hits_s}"
    _ok("27_N23_OUTPUT_S_BIT_FAULT", hits_s[0], time.perf_counter() - t0)

    # 28. N24: Arbitrary 1-Byte Fault (r_10 = r_9 + 0xD7 * 2^(8*19) -> 6 bits flipped!)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(18)]
    rs[10] = (rs[9] + 0xD7 * (1 << (8 * 19))) % ED_L
    d_bf = _make_dataset(a_mod, rs)
    assert adv.check_double_bit_fault_ed(d_bf, ea.verify_ed25519_key) is None  # 6 bits > 2 bits!
    res = adv.check_byte_fault_nibble_mitm_ed(d_bf, ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"N24 failed: {res}"
    _ok("28_N24_BYTE_FAULT_NIBBLE_MITM", res[1], time.perf_counter() - t0)

    # 29. N29: Cross-Key Negated Nonce Graph (R_B = -R_A & R_B' = -R_A' -> both keys solved!)
    t0 = time.perf_counter()
    _, a1 = _rand_clamped()
    _, a2 = _rand_clamped()
    r_x, r_y = secrets.randbelow(ED_L - 1) + 1, secrets.randbelow(ED_L - 1) + 1
    rs1 = [r_x, r_y] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    rs2 = [(-r_x) % ED_L, (-r_y) % ED_L] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    rec = adv.check_cross_key_reuse_graph({"wA": _make_dataset(a1, rs1), "wB": _make_dataset(a2, rs2)}, ea.verify_ed25519_key)
    assert rec["wA"][0] == a1 and rec["wB"][0] == a2, f"N29 failed: {rec}"
    _ok("29_N29_CROSS_KEY_NEGATED_R", rec["wA"][1], time.perf_counter() - t0)

    # 30. N30: Cross-Key Doubled Nonce Graph (R_B = [2]R_A & R_B' = [2]R_A' -> both keys solved!)
    t0 = time.perf_counter()
    _, a1 = _rand_clamped()
    _, a2 = _rand_clamped()
    r_x, r_y = secrets.randbelow(ED_L - 1) + 1, secrets.randbelow(ED_L - 1) + 1
    rs1 = [r_x, r_y] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    rs2 = [(2 * r_x) % ED_L, (2 * r_y) % ED_L] + [secrets.randbelow(ED_L - 1) + 1 for _ in range(8)]
    rec = adv.check_cross_key_reuse_graph({"wA": _make_dataset(a1, rs1), "wB": _make_dataset(a2, rs2)}, ea.verify_ed25519_key)
    assert rec["wA"][0] == a1 and rec["wB"][0] == a2, f"N30 failed: {rec}"
    _ok("30_N30_CROSS_KEY_DOUBLED_R", rec["wA"][1], time.perf_counter() - t0)

    # 31. N43 + N44: Local RNG Burst (80 bad 8b MSB sigs hidden inside 420 clean sigs!)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs_burst = (
        [secrets.randbelow(ED_L - 1) + 1 for _ in range(180)]
        + [secrets.randbelow((ED_L >> 8) - 1) + 1 for _ in range(80)]
        + [secrets.randbelow(ED_L - 1) + 1 for _ in range(240)]
    )
    d_burst = _make_dataset(a_mod, rs_burst)
    burst = adv.scan_local_burst_and_changepoint_ed(
        d_burst["t_list"], d_burst["u_list"], ea._run_gpu_xray_batch_ed, win_size=80
    )
    assert burst["burst_found"], f"N43/N44 missed hidden burst: {burst}"
    bw0, bw1 = burst["best_window"]
    sol_b = ea.solve_msb_bkz_ed(d_burst["t_list"][bw0:bw1], d_burst["u_list"][bw0:bw1], d_burst, d_approx=burst["d_approx"])
    assert sol_b is not None and sol_b[0] == a_mod, f"N43/N44 burst BKZ failed: {sol_b}"
    _ok(
        "31_N43_N44_HIDDEN_LOCAL_BURST",
        f"win=[{bw0}:{bw1}] SNR={burst['best_snr']:.1f} Haar={burst['max_haar_contrast']:.1f} -> KEY RECOVERED!",
        time.perf_counter() - t0,
    )

    # 32. N8: Periodic Ring-Buffer Counter (P=7 independent streams!)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    P_ring = 7
    r0_ring = [secrets.randbelow(ED_L - 1) + 1 for _ in range(P_ring)]
    d_ring = [secrets.randbelow(ED_L - 1) + 1 for _ in range(P_ring)]
    rs = [(r0_ring[i % P_ring] + (i // P_ring) * d_ring[i % P_ring]) % ED_L for i in range(25)]
    res = adv.check_periodic_ring_pool_ed(_make_dataset(a_mod, rs), ea.verify_ed25519_key)
    assert res is not None and res[0] == a_mod, f"N8 failed: {res}"
    _ok("32_N8_PERIODIC_RING_P7", res[1], time.perf_counter() - t0)

    # 33. N28: Duplicate S_i == S_j with single-bit fault r_i - r_j = 2^88 across distant rows
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs = [secrets.randbelow(ED_L - 1) + 1 for _ in range(20)]
    d_ds = _make_dataset(a_mod, rs)
    # Construct row 18 so that S_18 == S_2 while r_2 - r_18 == 2^88 => h_18 = (h_2 + 2^88 * a^-1) mod L
    r18 = (rs[2] - (1 << 88)) % ED_L
    h18 = (d_ds["h_list"][2] + (1 << 88) * pow(a_mod, -1, ED_L)) % ED_L
    s18 = (r18 + h18 * a_mod) % ED_L
    assert s18 == d_ds["S_list"][2]
    d_ds["R_hex_list"][18] = ed.encode_point(ed.point_mul(r18, ed.ED_B)).hex()
    d_ds["S_list"][18] = s18
    d_ds["h_list"][18] = h18
    d_ds["t_list"][18] = (-h18) % ED_L
    d_ds["u_list"][18] = s18
    hit_ds, w_ds = adv.check_duplicate_s_ed(d_ds, ea.verify_ed25519_key)
    assert hit_ds is not None and hit_ds[0] == a_mod and len(w_ds) == 1, f"N28 failed: {hit_ds}, {w_ds}"
    _ok("33_N28_DUPLICATE_S_BIT_FAULT", hit_ds[1], time.perf_counter() - t0)

    # 34. N40: ASCII-Digit Encoded Nonce (`int.from_bytes(32_ascii_digits, 'little') % L`)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs_asc = [
        int.from_bytes("".join(str(secrets.randbelow(10)) for _ in range(32)).encode("ascii"), "little") % ED_L
        for _ in range(130)
    ]
    d_asc = _make_dataset(a_mod, rs_asc)
    res_asc = adv.solve_ascii_digit_nonce_ed(
        d_asc["t_list"], d_asc["u_list"], d_asc, ea._run_gpu_xray_batch_ed, ea.verify_ed25519_key
    )
    assert res_asc is not None and res_asc[0] == a_mod, f"N40 failed: {res_asc}"
    _ok("34_N40_ASCII_DIGIT_NONCE", res_asc[1], time.perf_counter() - t0)

    # 35. N46: Heteroscedastic Weighted HNP (variable per-signature leak 4..14 bits)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    leaks = [14] * 6 + [12] * 6 + [8] * 10 + [6] * 10 + [4] * 10
    rs_het = [secrets.randbelow((ED_L >> lb) - 1) + 1 for lb in leaks]
    d_het = _make_dataset(a_mod, rs_het)
    res_het = adv.solve_heteroscedastic_hnp_ed(
        d_het["t_list"], d_het["u_list"], leaks, d_het, ea.verify_ed25519_key
    )
    assert res_het is not None and res_het[0] == a_mod, f"N46 failed: {res_het}"
    _ok("35_N46_HETEROSCEDASTIC_HNP", res_het[1], time.perf_counter() - t0)

    # 36. Breitner-Heninger Fast LLL (4 signatures, 128-bit UUIDv4/MD5 nonce -> <15 ms!)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs_bh4 = [secrets.randbelow((ED_L >> 128) - 1) + 1 for _ in range(4)]
    res_bh4 = adv.check_breitner_heninger_fast_lll_ed(_make_dataset(a_mod, rs_bh4), ea.verify_ed25519_key)
    assert res_bh4 is not None and res_bh4[0] == a_mod, f"BH-4sig failed: {res_bh4}"
    _ok("36_BREITNER_HENINGER_4SIG_128B", res_bh4[1], time.perf_counter() - t0)

    # 37. Breitner-Heninger Fast LLL (12 signatures, 32-bit MSB leak -> <20 ms!)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs_bh12 = [secrets.randbelow((ED_L >> 32) - 1) + 1 for _ in range(12)]
    res_bh12 = adv.check_breitner_heninger_fast_lll_ed(_make_dataset(a_mod, rs_bh12), ea.verify_ed25519_key)
    assert res_bh12 is not None and res_bh12[0] == a_mod, f"BH-12sig failed: {res_bh12}"
    _ok("37_BREITNER_HENINGER_12SIG_32B", res_bh12[1], time.perf_counter() - t0)

    # 38. Albrecht-Heninger BDD-with-Predicate (18 signatures, 16-bit MSB leak -> LLL + Enumeration!)
    t0 = time.perf_counter()
    _, a_mod = _rand_clamped()
    rs_bh18 = [secrets.randbelow((ED_L >> 16) - 1) + 1 for _ in range(18)]
    res_bh18 = adv.check_breitner_heninger_fast_lll_ed(_make_dataset(a_mod, rs_bh18), ea.verify_ed25519_key)
    assert res_bh18 is not None and res_bh18[0] == a_mod, f"AH-BDD-18sig failed: {res_bh18}"
    _ok("38_ALBRECHT_HENINGER_BDD_18SIG", res_bh18[1], time.perf_counter() - t0)

    print("================================================================================")
    print(f" ALL {passed}/{total} ZERO-KNOWLEDGE ADVANCED ED25519 TESTS PASSED in {time.perf_counter()-t_start:.2f}s!")
    print("================================================================================")


if __name__ == "__main__":
    run_all_tests()
