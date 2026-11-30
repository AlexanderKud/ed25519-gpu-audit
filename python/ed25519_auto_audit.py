#!/usr/bin/env python3
"""
ed25519_auto_audit.py — Automated Zero-Knowledge GPU & Topological Auditor for Ed25519 (RFC 8032).

Linear HNP equation for Ed25519 (subgroup order L = 2^252 + 27742317777372353535851937790883648493):
    r_i = S_i + (-h_i) * a  (mod L)

Clamped RFC 8032 private scalar note:
    RFC 8032 clamping fixes 5 bits of the PRIVATE KEY `a` (3 LSB == 0, bit 254 == 1, bit 255 == 0):
    a = 2^254 + 8*a'. It does NOT leak bits of the ephemeral nonce `r_i` on clean RFC 8032
    signatures, but once any nonce bias/leak is present, recovering `a mod L` uniquely determines
    the exact 255-bit clamped scalar `a` (checking a_mod_L + k*L for k in 0..4 with a % 8 == 0
    and [a]B == A).

Capabilities:
  - Same-key Nonce Reuse (R_1 == R_2 -> instant O(1) recovery)
  - Linear Step (r_{i+1} = r_i + Delta) recovery
  - Interdisciplinary Geo/Topo/Chaos scan (~60 ms: Optimal Transport W1/Kuiper, Takens RQA/D2, TDA T^2)
  - Native C++ POSIX fork-pool `fast_dual_gen` (mod L, GNR pruning) + GPU 2^23 cuFFT X-Ray:
      * HARPS CCF masks (HARM_SUM / CCF_DEEP / CCF_EVEN)
      * Adaptive Neyman-Pearson DEEP_MF (c = 0.00642)
      * K=4 Compressed Sensing OMP (separates mixed multi-key files)
      * Horne 1986 2D window stack + 16-shift 256-bit BIT_STACK tomography
      * Isolated --ultra-xray (BKZ-28), --dead-zone (4.5b MSB), --insane-xray (BKZ-36),
        --lsb (C=2..64: 5b LSB & Split MSB+LSB), --full-bits, --all-scans
  - Closed-loop Zero-Knowledge key recovery (verifies [r_i]B == R_i on Ed25519!).
"""

import argparse
import math
import os
import secrets
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

from fpylll import BKZ, IntegerMatrix, LLL

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed
import ed25519_advanced_hypotheses as adv
import ed25519_x100_solvers as x100
import ed25519_research_complete as res_comp
import toroidal_topo_chaos as ttc

ED_L = ed.ED_L


def append_hit_log(out_path: str, csv_path: str, method: str, details: str) -> None:
    if not out_path:
        return
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] HIT | file={csv_path} | {method}\n")
        for ln in details.splitlines():
            f.write(f"    {ln}\n")
        f.write("\n")


def lift_clamped_scalar(a_mod_l: int) -> Tuple[int, bool]:
    """
    Given `a mod L`, check if any lift `a = a_mod_l + k*L` (k in 0..4) satisfies RFC 8032 clamping
    (bit 254 == 1, bit 255 == 0, a % 8 == 0). Returns (a_best, is_clamped).
    """
    a_mod_l %= ED_L
    for k in range(8):
        cand = a_mod_l + k * ED_L
        if (cand >> 255) == 0 and ((cand >> 254) & 1) == 1 and (cand & 7) == 0:
            return cand, True
    return a_mod_l, False


def verify_ed25519_key(a_cand: int, data: Dict, min_check: int = 4) -> bool:
    """Strict Zero-Knowledge Ed25519 verification: check [r_i]B == R_i on independent rows."""
    a_mod = a_cand % ED_L
    if a_mod == 0:
        return False
    if data.get("pubkey_hex"):
        if ed.scalar_to_pubkey_hex(a_mod) != data["pubkey_hex"]:
            return False
    n = data["count"]
    step = max(1, n // min_check)
    checked = 0
    matched = 0
    for i in range(0, n, step):
        r_i = (data["S_list"][i] - data["h_list"][i] * a_mod) % ED_L
        if ed.encode_point(ed.point_mul(r_i, ed.ED_B)).hex() == data["R_hex_list"][i]:
            matched += 1
        checked += 1
        if checked >= min_check:
            break
    return checked >= 2 and matched == checked


_FAULT_TABLE_CACHE: Optional[Dict[bytes, Tuple[int, str]]] = None


def _get_fault_delta_table() -> Dict[bytes, Tuple[int, str]]:
    """
    Precompute Edwards point table for O(1) Single-Bit Fault (+/- 2^b, b=0..251)
    and Small-Step Offset (+/- 1..128) detection via R_j - R_i lookup!
    """
    global _FAULT_TABLE_CACHE
    if _FAULT_TABLE_CACHE is not None:
        return _FAULT_TABLE_CACHE
    tbl: Dict[bytes, Tuple[int, str]] = {}
    # 1. Single-bit flips +/- 2^b (b = 0..251) via 252 fast doublings (~15 ms total!)
    P = ed.ED_B
    for b in range(252):
        delta_pos = (1 << b) % ED_L
        delta_neg = (ED_L - delta_pos) % ED_L
        tbl[ed.encode_point(P)] = (delta_pos, f"SINGLE_BIT_FAULT(+2^{b})")
        tbl[ed.encode_point(ed.point_neg(P))] = (delta_neg, f"SINGLE_BIT_FAULT(-2^{b})")
        P = ed.point_add(P, P)
    # 2. Small integer offsets +/- 1..128
    Q = ed.ED_B
    for step in range(1, 129):
        enc_p = ed.encode_point(Q)
        enc_n = ed.encode_point(ed.point_neg(Q))
        if enc_p not in tbl:
            tbl[enc_p] = (step, f"SMALL_DIFF(+{step})")
        if enc_n not in tbl:
            tbl[enc_n] = ((ED_L - step) % ED_L, f"SMALL_DIFF(-{step})")
        Q = ed.point_add(Q, ed.ED_B)
    _FAULT_TABLE_CACHE = tbl
    return tbl


def check_low_order_and_torsion_ed(data: Dict) -> Tuple[Optional[int], Dict]:
    """
    Ed25519-exclusive Cofactor-8 / Torsion, Non-Canonical S >= L & Non-Canonical R (ZIP-215) Auditor:
      - If ANY signature has low-order R in E[8] ([8]R == ID => r == 0 mod L),
        instantly recovers private key a = S * h^-1 mod L from THAT 1 SINGLE SIGNATURE!
      - Also reports non-canonical S >= L (malleability), non-canonical R (y >= p = 2^255-19),
        and cofactor-8 torsion contamination.
    """
    n = data["count"]
    check_n = min(n, 64)
    torsion_cnt = 0
    invalid_r_cnt = 0
    non_canonical_r_cnt = 0
    for i in range(check_n):
        try:
            rb = bytes.fromhex(data["R_hex_list"][i].zfill(64))
        except Exception:
            invalid_r_cnt += 1
            continue
        if len(rb) == 32:
            y_raw = int.from_bytes(rb, "little") & ((1 << 255) - 1)
            if y_raw >= ed.ED_P:
                non_canonical_r_cnt += 1
        pt = ed.decode_point(rb)
        if pt is None:
            invalid_r_cnt += 1
            continue
        is_low8, has_t8 = ed.point_has_torsion8(pt)
        if is_low8:
            # r == 0 (mod L) => S = h * a (mod L) => 1-SIGNATURE INSTANT KEY RECOVERY!
            h_i, s_i = data["h_list"][i], data["S_list"][i]
            if h_i != 0:
                a_cand = (s_i * pow(h_i, -1, ED_L)) % ED_L
                if verify_ed25519_key(a_cand, data, 4):
                    return a_cand, {
                        "low_order_r": True,
                        "torsion_cnt": torsion_cnt + 1,
                        "non_canonical_s": data.get("non_canonical_s", 0),
                        "non_canonical_r": non_canonical_r_cnt,
                    }
        if has_t8:
            torsion_cnt += 1
    info = {
        "low_order_r": False,
        "torsion_cnt": torsion_cnt,
        "invalid_r_cnt": invalid_r_cnt,
        "non_canonical_s": data.get("non_canonical_s", 0),
        "non_canonical_r": non_canonical_r_cnt,
    }
    return None, info


def check_fault_or_small_diff_ed(data: Dict, max_pair_n: int = 50) -> Optional[Tuple[int, str]]:
    """
    Ed25519-exclusive O(1) Hash-Lookup Single-Bit Fault (+/- 2^b) & Small-Offset (+/- 1..128) Solver:
    Checks all adjacent pairs (i, i+1) AND all pairs among the first `max_pair_n` signatures
    using R_j - R_i lookup in precomputed Edwards point table!
    """
    n = data["count"]
    if n < 2:
        return None
    tbl = _get_fault_delta_table()
    # Decode points once
    dec_n = min(n, max(max_pair_n, 150))
    pts: List[Optional[Tuple[int, int, int, int]]] = []
    for i in range(dec_n):
        try:
            pts.append(ed.decode_point(bytes.fromhex(data["R_hex_list"][i].zfill(64))))
        except Exception:
            pts.append(None)

    def _test_pair(i: int, j: int) -> Optional[Tuple[int, str]]:
        pi, pj = pts[i], pts[j]
        if pi is None or pj is None:
            return None
        diff_pt = ed.point_add(pj, ed.point_neg(pi))
        enc = ed.encode_point(diff_pt)
        if enc not in tbl:
            return None
        delta, label = tbl[enc]
        dh = (data["h_list"][j] - data["h_list"][i]) % ED_L
        if dh == 0:
            return None
        a_cand = ((data["S_list"][j] - data["S_list"][i] - delta) * pow(dh, -1, ED_L)) % ED_L
        if verify_ed25519_key(a_cand, data, 4):
            return a_cand, f"ED25519_{label} (rows {i},{j})"
        return None

    # 1. All adjacent pairs across up to 150 rows
    for i in range(dec_n - 1):
        res = _test_pair(i, i + 1)
        if res is not None:
            return res

    # 2. All pairs (i, j) within first max_pair_n rows
    lim = min(dec_n, max_pair_n)
    for i in range(lim):
        for j in range(i + 2, lim):
            res = _test_pair(i, j)
            if res is not None:
                return res
    return None


def check_nonce_reuse_ed(data: Dict) -> Optional[int]:
    """Instant O(1) recovery from repeated R_i == R_j with h_i != h_j."""
    for i1, i2 in data["duplicates"]:
        h1, s1 = data["h_list"][i1], data["S_list"][i1]
        h2, s2 = data["h_list"][i2], data["S_list"][i2]
        dh = (h1 - h2) % ED_L
        if dh == 0:
            continue
        a_cand = ((s1 - s2) * pow(dh, -1, ED_L)) % ED_L
        if verify_ed25519_key(a_cand, data, 4):
            return a_cand
    return None


def _tonelli_shanks_mod_l(n_val: int) -> Optional[int]:
    """Exact square root mod prime ED_L (ED_L mod 4 == 1) via Tonelli-Shanks."""
    n = n_val % ED_L
    if n == 0:
        return 0
    if pow(n, (ED_L - 1) // 2, ED_L) != 1:
        return None
    q = ED_L - 1
    s = 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (ED_L - 1) // 2, ED_L) != ED_L - 1:
        z += 1
    m = s
    c = pow(z, q, ED_L)
    t = pow(n, q, ED_L)
    r = pow(n, (q + 1) // 2, ED_L)
    while t != 1:
        i = 1
        tt = (t * t) % ED_L
        while tt != 1:
            tt = (tt * tt) % ED_L
            i += 1
        b = pow(c, 1 << (m - i - 1), ED_L)
        m = i
        c = (b * b) % ED_L
        t = (t * c) % ED_L
        r = (r * b) % ED_L
    return r


def check_linear_or_lcg_ed(data: Dict) -> Optional[Tuple[str, int, str]]:
    """
    Detect BOTH constant linear step (r_{i+1} = r_i + Delta) AND arbitrary 252-bit Affine LCG
    (r_{i+1} = alpha * r_i + beta mod L) via exact quadratic + Tonelli-Shanks mod L!
    """
    n = data["count"]
    if n < 4:
        return None
    S, H = data["S_list"], data["h_list"]
    t_l, u_l = data["t_list"], data["u_list"]

    # 1. Constant linear step: r_{i+2} - 2*r_{i+1} + r_i == 0 (mod L)
    for i in range(min(n - 2, 40)):
        num = (S[i + 2] - 2 * S[i + 1] + S[i]) % ED_L
        den = (H[i + 2] - 2 * H[i + 1] + H[i]) % ED_L
        if den == 0:
            continue
        a_cand = (num * pow(den, -1, ED_L)) % ED_L
        if verify_ed25519_key(a_cand, data, 4):
            delta = ((S[i + 1] - H[i + 1] * a_cand) - (S[i] - H[i] * a_cand)) % ED_L
            return "ED25519_LINEAR_STEP", a_cand, f"Delta=0x{delta:x}"

    # 2. General Affine LCG: r_{i+1} = alpha*r_i + beta (mod L)
    #    Let d_i = r_{i+1} - r_i = du_i + dt_i * a. Then d_{i+1}^2 == d_i * d_{i+2} (mod L),
    #    which is a quadratic A*a^2 + B*a + C == 0 (mod L)!
    for i in range(min(n - 3, 25)):
        dt0, du0 = (t_l[i + 1] - t_l[i]) % ED_L, (u_l[i + 1] - u_l[i]) % ED_L
        dt1, du1 = (t_l[i + 2] - t_l[i + 1]) % ED_L, (u_l[i + 2] - u_l[i + 1]) % ED_L
        dt2, du2 = (t_l[i + 3] - t_l[i + 2]) % ED_L, (u_l[i + 3] - u_l[i + 2]) % ED_L
        A = (dt1 * dt1 - dt0 * dt2) % ED_L
        B = (2 * dt1 * du1 - dt0 * du2 - dt2 * du0) % ED_L
        C = (du1 * du1 - du0 * du2) % ED_L
        cands = []
        if A == 0:
            if B != 0:
                cands.append(((-C) * pow(B, -1, ED_L)) % ED_L)
        else:
            disc = (B * B - 4 * A * C) % ED_L
            rt = _tonelli_shanks_mod_l(disc)
            if rt is not None:
                inv2A = pow((2 * A) % ED_L, -1, ED_L)
                cands.append(((-B + rt) * inv2A) % ED_L)
                cands.append(((-B - rt) * inv2A) % ED_L)
        for a_cand in cands:
            if verify_ed25519_key(a_cand, data, 4):
                r0 = (u_l[i] + t_l[i] * a_cand) % ED_L
                r1 = (u_l[i + 1] + t_l[i + 1] * a_cand) % ED_L
                r2 = (u_l[i + 2] + t_l[i + 2] * a_cand) % ED_L
                dr0 = (r1 - r0) % ED_L
                alpha = ((r2 - r1) * pow(dr0, -1, ED_L)) % ED_L if dr0 != 0 else 1
                beta = (r1 - alpha * r0) % ED_L
                return "ED25519_LCG_AFFINE", a_cand, f"alpha=0x{alpha:x}, beta=0x{beta:x}"
    return None


def build_ed25519_c_catalog(extra_c: Optional[List[int]] = None) -> List[Tuple[str, int]]:
    """Catalog of C-Divisors for Ed25519 (powers of 2, decimal, timestamps, repeating-word, L-smooth)."""
    cat = [
        ("2^60", 1 << 60),
        ("2^56", 1 << 56),
        ("2^48", 1 << 48),
        ("2^40", 1 << 40),
        ("2^32", 1 << 32),
        ("2^28", 1 << 28),
        ("2^24", 1 << 24),
        ("2^20", 1 << 20),
        ("rep128_2p128p1", (1 << 128) + 1),
        ("rep64_quad", sum(1 << (64 * k) for k in range(4))),
        ("rep32_oct", sum(1 << (32 * k) for k in range(8))),
        ("dec_1e12", 10**12),
        ("dec_1e9", 10**9),
        ("day_ms_86400000", 86400000),
        ("pow60_4", 60**4),
        ("dec_1e6", 10**6),
    ]
    for c in (extra_c or []):
        if c >= 2 and all(v != c for _, v in cat):
            cat.insert(0, (f"custom_{c}", c))
    return cat


def check_h41_near_cdiv_ed(data: Dict, noise_bits: int = 16) -> Optional[Tuple[int, str, int]]:
    """
    H41 Near-C-Divisor (<=16b jitter: r_i = C*q_i + r0 + eps_i, |eps_i| < 2^16) for large C >= 2^40!
    """
    n = data["count"]
    if n < 18:
        return None
    t_l, u_l = data["t_list"][:30], data["u_list"][:30]
    ta, ua = t_l[0], u_l[0]
    B_err = 1 << (noise_bits + 2)
    for name, C in (("2^60", 1 << 60), ("2^48", 1 << 48), ("2^40", 1 << 40), ("dec_1e12", 10**12)):
        c_bits = math.log2(C)
        eff_bits = c_bits - (noise_bits + 1)
        if eff_bits < 18:
            continue
        m = min(len(t_l) - 1, max(12, int(math.ceil(252.0 / eff_bits)) + 6))
        invC = pow(C, -1, ED_L)
        S_e = max(16, int(C // B_err))
        dim = m + 2
        M = IntegerMatrix(dim, dim)
        for j in range(m):
            dt = ((t_l[j + 1] - ta) * invC) % ED_L
            du = ((u_l[j + 1] - ua) * invC) % ED_L
            M[j, j] = ED_L * S_e
            M[m, j] = dt * S_e
            M[m + 1, j] = du * S_e
        M[m, m] = 1
        W_t = ED_L // 2
        M[m + 1, m + 1] = W_t
        LLL.reduction(M)
        hit = adv.bdd_predicate_search_ed(M, m, 1, W_t, 0, data, verify_ed25519_key, mode="unclamped")
        if hit is not None:
            return hit, name, C
    return None


def irls_huber_msb_ed(t_list: List[int], u_list: List[int], data: Dict, n_restarts: int = 30) -> Optional[Tuple[int, int]]:
    """
    Robust IRLS-Huber / RANSAC-BKZ MSB solver for Ed25519 with 20-35% random 252-bit outliers!
    """
    import random
    rng = random.Random(25519)
    n = len(t_list)
    for bits in (16, 12, 8):
        B_bound = ED_L >> bits
        center = B_bound // 2
        S_e = max(16, int(ED_L // max(1, B_bound)))
        sub_m = min(n, max(18, int(math.ceil(252.0 / bits)) + 6))
        if n < sub_m:
            continue
        for _ in range(n_restarts):
            idx = rng.sample(range(n), sub_m)
            dim = sub_m + 2
            M = IntegerMatrix(dim, dim)
            for i, si in enumerate(idx):
                M[i, i] = ED_L * S_e
                M[sub_m, i] = t_list[si] * S_e
                M[sub_m + 1, i] = ((u_list[si] - center) % ED_L) * S_e
            M[sub_m, sub_m] = 1
            W_t = ED_L // 2
            M[sub_m + 1, sub_m + 1] = W_t
            LLL.reduction(M)
            hit = adv.bdd_predicate_search_ed(
                M, sub_m, 1, W_t, 0, data, verify_ed25519_key, mode="unclamped", enable_enum=False
            )
            if hit is not None:
                return hit, bits
    return None


def run_gpu_ransac_cdiv_ed(
    csv_path: str, data: Dict, draws_per_c: int = 15000, extra_c: Optional[List[int]] = None
) -> Optional[Tuple[int, str, int]]:
    """Sweep Ed25519 C-Divisor catalog using GPU Batched RANSAC-LLL (`build/ed25519_ransac_lll_gpu`)."""
    gpu_bin = os.path.join(REPO_ROOT, "build", "ed25519_ransac_lll_gpu")
    if not os.path.isfile(gpu_bin):
        return None
    cat = build_ed25519_c_catalog(extra_c)
    for name, c_val in cat:
        if c_val >= (1 << 64):
            # >64-bit repeating-word divisors (rep128/rep64/rep32): instant 4-row CPU LLL!
            t_l, u_l = data["t_list"][:12], data["u_list"][:12]
            if len(t_l) < 5:
                continue
            ta, ua = t_l[0], u_l[0]
            invC = pow(c_val, -1, ED_L)
            m = min(len(t_l) - 1, 6)
            M = IntegerMatrix(m + 2, m + 2)
            for j in range(m):
                M[j, j] = ED_L
                M[m, j] = ((t_l[j + 1] - ta) * invC) % ED_L
                M[m + 1, j] = ((u_l[j + 1] - ua) * invC) % ED_L
            M[m, m] = 1
            W_t = ED_L // 2
            M[m + 1, m + 1] = W_t
            LLL.reduction(M)
            hit = adv.bdd_predicate_search_ed(M, m, 1, W_t, 0, data, verify_ed25519_key, mode="unclamped")
            if hit is not None:
                r0_e = ((u_l[0] + t_l[0] * hit) % ED_L) % c_val
                return hit, name, r0_e
            continue

        c_bits = math.log2(c_val)
        eff_draws = draws_per_c if c_bits <= 26.0 else max(2000, draws_per_c // 3)
        cmd = [gpu_bin, "--file", csv_path, "--C", str(c_val), "--draws", str(eff_draws)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if "SOLVED" in proc.stdout:
            r0_parsed = None
            a_cand = None
            for ln in proc.stdout.splitlines():
                if "d_key" in ln and "0x" in ln:
                    a_cand = int(ln.split("0x")[1].split()[0], 16) % ED_L
                elif ln.strip().startswith("r0") and ":" in ln:
                    try:
                        r0_parsed = int(ln.split(":")[1].strip().split()[0])
                    except Exception:
                        pass
            if a_cand is not None and verify_ed25519_key(a_cand, data, 4):
                if r0_parsed is None:
                    r0_parsed = ((data["u_list"][0] + data["t_list"][0] * a_cand) % ED_L) % c_val
                return a_cand, name, r0_parsed
    return None


def _run_gpu_xray_batch_ed(
    probes: List[Tuple],
    horne_prefixes: Optional[List[str]] = None,
) -> Dict[str, Dict]:
    """Batched C++ fast_dual_gen (mod L) + GPU 2^23 cuFFT X-Ray (HARPS CCF, DEEP_MF, K=4 OMP, Horne)."""
    fast_gen_bin = os.path.join(REPO_ROOT, "build", "fast_dual_gen")
    xray_bin = os.path.join(REPO_ROOT, "build", "gpu_dual_xray")
    tmp_files = []
    cmd_args = []
    out: Dict[str, Dict] = {}

    def _empty(np_cnt: int = 0) -> Dict:
        return {
            "h_snrs": {}, "sub_bins": {},
            "hs_snr": 0.0, "hs_sub": 0.0,
            "ccf_deep_snr": 0.0, "ccf_deep_sub": 0.0,
            "ccf_even_snr": 0.0, "ccf_even_sub": 0.0,
            "dmf_snr": 0.0, "dmf_sub": 0.0,
            "clean_res_snr": 0.0, "clean_res_sub": 0.0,
            "omp_peaks": [],
            "n_pairs": np_cnt,
        }

    spec_f = tempfile.NamedTemporaryFile("w", suffix=".spec", delete=False)
    tmp_files.append(spec_f.name)
    tag_bins = []
    for idx_p, pt in enumerate(probes):
        tag, t_l, u_l, n_sub, max_h, bkz_b = pt[:6]
        max_loops = pt[6] if len(pt) > 6 else 1
        m_ov = pt[7] if len(pt) > 7 else 0
        m_def = 115 if bkz_b >= 28 else (110 if bkz_b >= 20 else 100)
        m = min(m_ov if m_ov > 0 else m_def, len(t_l))
        out[tag] = _empty(0)
        if m < 60:
            continue
        w_bits = 15 if bkz_b >= 20 else (14 if m >= 95 else 12)
        bf = tempfile.NamedTemporaryFile("wb", suffix=".bin", delete=False)
        bf.close()
        tmp_files.append(bf.name)
        seed_p = 255190 + idx_p * 10000
        spec_f.write(f"PROBE {tag} {len(t_l)} {m} {w_bits} {bkz_b} {max_loops} {n_sub} {seed_p} {bf.name}\n")
        for tv, uv in zip(t_l, u_l):
            spec_f.write(f"{tv:x} {uv:x}\n")
        tag_bins.append((tag, bf.name, max_h))
    spec_f.close()

    if tag_bins and os.path.isfile(fast_gen_bin):
        gen_proc = subprocess.run([fast_gen_bin, spec_f.name], capture_output=True, text=True)
        for ln in gen_proc.stdout.splitlines():
            if ln.startswith("DONE "):
                toks = ln.split()
                if len(toks) >= 3 and toks[1] in out:
                    out[toks[1]]["n_pairs"] = int(toks[2])
        for tag, bpath, max_h in tag_bins:
            if out[tag]["n_pairs"] >= 48:
                cmd_args.append(f"{tag}:{bpath}:{max_h}")

    if not cmd_args or not os.path.isfile(xray_bin):
        for p in tmp_files:
            if os.path.exists(p):
                os.remove(p)
        return out

    gpu_cmd = [xray_bin, "--multi"]
    for hp in (horne_prefixes or []):
        if hp:
            gpu_cmd += ["--horne-prefix", hp]
    gpu_cmd += cmd_args

    try:
        proc = subprocess.run(gpu_cmd, capture_output=True, text=True)
    finally:
        for p in tmp_files:
            if os.path.exists(p):
                os.remove(p)

    cur_tag = None
    for ln in proc.stdout.splitlines():
        if ln.startswith("PROBE "):
            cur_tag = ln.split()[1]
        elif ln.startswith("HORNE_STACK "):
            h_rec = {"prefix": "", "windows": 0, "snr": 0.0, "sub_bin": 0.0}
            for tok in ln.split()[1:]:
                if tok.startswith("PREFIX="):
                    h_rec["prefix"] = tok.split("=")[1]
                elif tok.startswith("WINDOWS="):
                    h_rec["windows"] = int(tok.split("=")[1])
                elif tok.startswith("SNR="):
                    h_rec["snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    h_rec["sub_bin"] = float(tok.split("=")[1])
            out[f"_HORNE_{h_rec['prefix']}"] = h_rec
        elif cur_tag and ln.startswith("HARM "):
            toks = ln.split()
            h_i = int(toks[1])
            out[cur_tag]["h_snrs"][h_i] = float(toks[2].split("=")[1])
            for tok in toks[3:]:
                if tok.startswith("SUB_BIN="):
                    out[cur_tag]["sub_bins"][h_i] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("PATCH_H "):
            toks = ln.split()
            h_i = int(toks[1])
            out[cur_tag].setdefault("spec_patches", {})[h_i] = [float(x) for x in toks[2:35]]
        elif cur_tag and ln.startswith("CAND_BIN "):
            toks = ln.split()
            c_id = int(toks[1])
            c_bin = int(toks[2].split("=")[1])
            c_snr = float(toks[3].split("=")[1])
            out[cur_tag].setdefault("cand_bins", {})[c_id] = (c_bin, c_snr)
        elif cur_tag and ln.startswith("PATCH_C "):
            toks = ln.split()
            c_id, h_i = int(toks[1]), int(toks[2])
            out[cur_tag].setdefault("cand_patches", {}).setdefault(c_id, {})[h_i] = [float(x) for x in toks[3:36]]
        elif cur_tag and ln.startswith("HARM_SUM "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["hs_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["hs_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("CCF_DEEP "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["ccf_deep_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["ccf_deep_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("CCF_EVEN "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["ccf_even_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["ccf_even_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("DEEP_MF "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["dmf_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["dmf_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("CLEAN_RES "):
            for tok in ln.split()[1:]:
                if tok.startswith("SNR="):
                    out[cur_tag]["clean_res_snr"] = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    out[cur_tag]["clean_res_sub"] = float(tok.split("=")[1])
        elif cur_tag and ln.startswith("OMP_PEAK "):
            toks = ln.split()
            pk_id = int(toks[1])
            pk_snr, pk_sub = 0.0, 0.0
            for tok in toks[2:]:
                if tok.startswith("SNR="):
                    pk_snr = float(tok.split("=")[1])
                elif tok.startswith("SUB_BIN="):
                    pk_sub = float(tok.split("=")[1])
            out[cur_tag]["omp_peaks"].append((pk_id, pk_snr, pk_sub))
    return out


def fast_gpu_dual_xray_ed(
    t_list: List[int],
    u_list: List[int],
    n_subsets: int = 48,
    probe_small_c: bool = True,
    ultra_xray: bool = False,
    dead_zone: bool = False,
    insane_xray: bool = False,
    lsb_scan: bool = False,
    full_bits: bool = False,
) -> Dict:
    """Full Ed25519 (mod L) GPU Dual-Lattice X-Ray with HARPS CCF, DEEP_MF, K=4 OMP, Horne, LSB & Full-Bits."""
    t0 = time.perf_counter()
    THRESH = 5.4
    HS_THRESH = 4.25
    CCF_DEEP_THRESH = 5.15
    CCF_EVEN_THRESH = 4.65
    HORNE_THRESH = 3.90
    BIT_STACK_THRESH = 2.65
    n = len(t_list)

    if insane_xray:
        prim_beta, prim_loops, prim_subs, prim_m = 36, 2, 64, min(115, n)
    elif dead_zone or (ultra_xray and n >= 1000):
        prim_beta, prim_loops = 28, 2
        prim_subs = min(384, max(256, n // 4))
        prim_m = min(115, n)
    elif ultra_xray:
        prim_beta, prim_loops, prim_subs, prim_m = 28, 1, 64, min(110, n)
    else:
        prim_beta, prim_loops, prim_subs, prim_m = 20, 1, n_subsets, min(110, n)

    prim = _run_gpu_xray_batch_ed([("PRIMARY", t_list, u_list, prim_subs, 8, prim_beta, prim_loops, prim_m)])["PRIMARY"]
    h_snrs, sub_bins, n_pairs = prim["h_snrs"], prim["sub_bins"], prim["n_pairs"]
    hs_snr, hs_sub = prim["hs_snr"], prim["hs_sub"]
    ccf_deep_snr, ccf_deep_sub = prim["ccf_deep_snr"], prim["ccf_deep_sub"]
    ccf_even_snr, ccf_even_sub = prim["ccf_even_snr"], prim["ccf_even_sub"]
    dmf_snr, dmf_sub = prim["dmf_snr"], prim["dmf_sub"]
    clean_res_snr, clean_res_sub = prim["clean_res_snr"], prim["clean_res_sub"]
    omp_peaks = prim.get("omp_peaks", [])
    horne_snr, horne_sub = 0.0, 0.0
    bit_stack_snr, bit_stack_sub = 0.0, 0.0

    if not h_snrs:
        return {"verdict": "CLEAN", "snr_h1": 0.0, "hs_snr": 0.0, "ccf_deep_snr": 0.0, "ccf_even_snr": 0.0,
                "dmf_snr": 0.0, "clean_res_snr": 0.0, "omp_peaks": [], "horne_snr": 0.0, "bit_stack_snr": 0.0,
                "suspect": False, "best_h": (1, 0.0), "best_div": ("NONE", 0.0), "ext_mode": None, "ext_snr": 0.0,
                "n_pairs": n_pairs, "sub_bin": 0.0, "d_approx": 0, "win_slice": (0, n),
                "elapsed_s": time.perf_counter() - t0}

    snr_h1 = h_snrs.get(1, 0.0)
    best_h = max(h_snrs, key=lambda k: h_snrs[k])
    best_snr = h_snrs[best_h]
    sub_bin = sub_bins.get(best_h, 0.0)
    win_slice = (0, n)
    best_div_name, best_div_snr, best_div_bin = "NONE", 0.0, 0.0
    ext_mode, ext_snr, ext_bin = None, 0.0, 0.0

    primary_hit = (
        (best_snr >= THRESH) or (hs_snr >= HS_THRESH)
        or (ccf_deep_snr >= CCF_DEEP_THRESH) or (ccf_even_snr >= CCF_EVEN_THRESH)
        or (dmf_snr >= THRESH)
    )
    if not primary_hit:
        sec_probes = []
        tag_meta = {}
        if n > 250:
            w_len = 150
            starts = sorted({0, (n - w_len) // 3, (2 * (n - w_len)) // 3, n - w_len})
            for wi, st in enumerate(starts):
                wt, wu = t_list[st : st + w_len], u_list[st : st + w_len]
                t_msb = f"WIN_MSB_{wi}"
                sec_probes.append((t_msb, wt, wu, 16, 2, 0))
                tag_meta[t_msb] = ("WIN_MSB", (st, st + w_len))
        if probe_small_c:
            for d_name, c_val in (("C=64(2^6..2^19)", 64), ("C=1000(dec)", 1000)):
                inv_c = pow(c_val, -1, ED_L)
                tag = f"CDIV_{c_val}"
                sec_probes.append((tag, [(t * inv_c) % ED_L for t in t_list], [(u * inv_c) % ED_L for u in u_list], 14, 1, 0))
                tag_meta[tag] = ("CDIV", d_name)
        if lsb_scan:
            lsb_beta = 28 if (ultra_xray or dead_zone) else 20
            lsb_subs = 40 if (ultra_xray or dead_zone) else 32
            for c_val in (2, 4, 8, 16, 32, 64):
                inv_c = pow(c_val, -1, ED_L)
                tag = f"LSB_C{c_val}"
                sec_probes.append((tag, [(t * inv_c) % ED_L for t in t_list], [(u * inv_c) % ED_L for u in u_list], lsb_subs, 1, lsb_beta))
                tag_meta[tag] = ("CDIV", f"LSB_C={c_val}")
        if n >= 80:
            if full_bits:
                for sh in range(0, 252, 16):
                    mul_s = 1 << sh
                    tag = f"MIDBIT_SHIFT{sh}"
                    t_sh = t_list if sh == 0 else [(t * mul_s) % ED_L for t in t_list]
                    u_sh = u_list if sh == 0 else [(u * mul_s) % ED_L for u in u_list]
                    sec_probes.append((tag, t_sh, u_sh, 24, 1, 20))
                    tag_meta[tag] = ("EXT", tag)
            else:
                for sh in (32, 64, 96):
                    mul_s = 1 << sh
                    tag = f"MIDBIT_SHIFT{sh}"
                    sec_probes.append((tag, [(t * mul_s) % ED_L for t in t_list], [(u * mul_s) % ED_L for u in u_list], 12, 1, 0))
                    tag_meta[tag] = ("EXT", tag)
            sec_probes.append(("DRIFT_LAG1", [(t_list[i + 1] - t_list[i]) % ED_L for i in range(n - 1)],
                               [(u_list[i + 1] - u_list[i]) % ED_L for i in range(n - 1)], 12, 1, 0))
            tag_meta["DRIFT_LAG1"] = ("EXT", "DRIFT_LAG1")
            sec_probes.append(("DIFF2_NOISY_STEP", [(t_list[i + 2] - 2 * t_list[i + 1] + t_list[i]) % ED_L for i in range(n - 2)],
                               [(u_list[i + 2] - 2 * u_list[i + 1] + u_list[i]) % ED_L for i in range(n - 2)], 12, 1, 0))
            tag_meta["DIFF2_NOISY_STEP"] = ("EXT", "DIFF2_NOISY_STEP")

        h_prefs = []
        if n > 250:
            h_prefs.append("WIN_MSB_")
        if full_bits and n >= 80:
            h_prefs.append("MIDBIT_SHIFT")
        sec_res = _run_gpu_xray_batch_ed(sec_probes, horne_prefixes=h_prefs)
        if "_HORNE_WIN_MSB_" in sec_res:
            horne_snr = sec_res["_HORNE_WIN_MSB_"]["snr"]
            horne_sub = sec_res["_HORNE_WIN_MSB_"]["sub_bin"]
        if "_HORNE_MIDBIT_SHIFT" in sec_res:
            bit_stack_snr = sec_res["_HORNE_MIDBIT_SHIFT"]["snr"]
            bit_stack_sub = sec_res["_HORNE_MIDBIT_SHIFT"]["sub_bin"]
        for tag, r in sec_res.items():
            if tag.startswith("_HORNE_"):
                continue
            kind, info = tag_meta[tag]
            s1 = r["h_snrs"].get(1, 0.0)
            if kind == "WIN_MSB" and s1 >= THRESH and s1 > snr_h1:
                snr_h1 = s1; best_h, best_snr = 1, s1; sub_bin = r["sub_bins"].get(1, 0.0); win_slice = info
            elif kind == "CDIV" and s1 > best_div_snr:
                best_div_snr = s1; best_div_name = info; best_div_bin = r["sub_bins"].get(1, 0.0)
            elif kind == "EXT" and s1 >= THRESH and s1 > ext_snr:
                ext_snr = s1; ext_mode = info; ext_bin = r["sub_bins"].get(1, 0.0)

    dt = time.perf_counter() - t0
    eff_bin = sub_bin
    msb_hit = (
        (snr_h1 >= THRESH) or (hs_snr >= HS_THRESH)
        or (ccf_deep_snr >= CCF_DEEP_THRESH) or (dmf_snr >= THRESH)
        or (horne_snr >= HORNE_THRESH)
    )
    if ext_mode is not None:
        verdict = f"EXT_{ext_mode}"
        eff_bin = ext_bin
    elif best_div_snr >= THRESH and best_div_snr > best_snr * 1.15:
        verdict = f"MODULAR_{best_div_name}"
        eff_bin = best_div_bin
    elif ((best_h >= 2 and best_snr >= THRESH) or ccf_even_snr >= CCF_EVEN_THRESH) and snr_h1 < THRESH and dmf_snr < THRESH:
        h_nc = 2 if (ccf_even_snr >= CCF_EVEN_THRESH and best_snr < THRESH) else best_h
        verdict = f"NONCONVEX_{h_nc}MODAL (h={h_nc})"
        if ccf_even_snr >= CCF_EVEN_THRESH and best_snr < THRESH:
            eff_bin = ccf_even_sub
            best_h = 2
    elif msb_hit:
        verdict = "MSB_LEAK"
        if dmf_snr >= THRESH and dmf_snr >= snr_h1:
            eff_bin = dmf_sub
        elif ccf_deep_snr >= CCF_DEEP_THRESH and snr_h1 < THRESH:
            eff_bin = ccf_deep_sub
        elif hs_snr >= HS_THRESH and snr_h1 < THRESH:
            eff_bin = hs_sub
        elif horne_snr >= HORNE_THRESH and snr_h1 < THRESH:
            eff_bin = horne_sub
    elif bit_stack_snr >= BIT_STACK_THRESH:
        verdict = "DISTRIBUTED_252B_LEAK"
        eff_bin = bit_stack_sub
    else:
        verdict = "CLEAN"

    suspect = (verdict == "CLEAN") and (
        hs_snr >= 3.4 or snr_h1 >= 4.2 or dmf_snr >= 4.2 or ccf_deep_snr >= 4.2 or bit_stack_snr >= 2.25
    )
    d_approx = int(round((eff_bin / float(1 << 23)) * float(ED_L))) % ED_L
    return {
        "verdict": verdict, "snr_h1": snr_h1, "hs_snr": hs_snr,
        "ccf_deep_snr": ccf_deep_snr, "ccf_even_snr": ccf_even_snr,
        "dmf_snr": dmf_snr, "clean_res_snr": clean_res_snr,
        "omp_peaks": [(i, s, int(round((sb / float(1 << 23)) * float(ED_L))) % ED_L) for i, s, sb in omp_peaks],
        "horne_snr": horne_snr, "bit_stack_snr": bit_stack_snr, "suspect": suspect,
        "best_h": (best_h, best_snr), "best_div": (best_div_name, best_div_snr),
        "ext_mode": ext_mode, "ext_snr": ext_snr, "n_pairs": n_pairs,
        "sub_bin": eff_bin, "d_approx": d_approx, "win_slice": win_slice, "elapsed_s": dt,
        "h_snrs": h_snrs, "spec_patches": prim.get("spec_patches", {}),
        "cand_bins": prim.get("cand_bins", {}), "cand_patches": prim.get("cand_patches", {}),
    }


def iterative_xray_peel_ed(
    t_list: List[int], u_list: List[int], d_init: int, n_extra_passes: int = 2, C_div: int = 1
) -> Tuple[int, int]:
    """Iterative 2^23 GPU X-Ray bit-peeling on Ed25519 (+20 exact bits per pass)."""
    invC = pow(C_div, -1, ED_L) if C_div > 1 else 1
    inv2_20 = pow(1 << 20, -1, ED_L)
    d_acc = d_init % ED_L
    known_bits = 20
    scale_inv = inv2_20
    for _ in range(n_extra_passes):
        t_cur = [((t * invC) % ED_L * scale_inv) % ED_L for t in t_list]
        u_cur = [(((u + t * d_acc) % ED_L) * invC) % ED_L for t, u in zip(t_list, u_list)]
        res = _run_gpu_xray_batch_ed([("PEEL", t_cur, u_cur, 32, 1, 20)])["PEEL"]
        snr = res["h_snrs"].get(1, 0.0)
        sub_bin = res["sub_bins"].get(1, 0.0)
        if snr < 5.0:
            break
        frac = sub_bin / float(1 << 23)
        if frac > 0.5:
            frac -= 1.0
        d_step = int(round(frac * float(ED_L))) >> known_bits
        d_acc = (d_acc + d_step) % ED_L
        known_bits += 20
        scale_inv = (scale_inv * inv2_20) % ED_L
    return d_acc, known_bits


def solve_msb_bkz_ed(t_list: List[int], u_list: List[int], data: Dict, d_approx: int = 0) -> Optional[Tuple[int, int]]:
    """
    Closed-loop shifted BKZ-24 solver for Ed25519 MSB leaks.
      - When d_approx > 0: uses iterative 2^23 GPU X-Ray bit peeling (+20b/pass).
      - When d_approx == 0 (direct small-sample mode): first embeds RFC 8032 clamped-scalar
        structure a = 3*2^253 + 8*delta (|delta| <= 2^250, exact 1-bit entropy reduction
        relative to 252-bit L), with automatic fallback to unclamped a mod L (BIP32-Ed25519).
    """
    n = len(t_list)
    use_n = min(n, 90)
    sub_t, sub_u = t_list[:use_n], u_list[:use_n]
    known_bits = 20 if d_approx > 0 else 0
    if d_approx > 0 and n >= 100:
        d_approx, known_bits = iterative_xray_peel_ed(t_list, u_list, d_approx, n_extra_passes=2, C_div=1)

    # Modes: when d_approx == 0, try clamped 251-bit parameterization first, then unclamped 252-bit
    modes = ["clamped", "unclamped"] if d_approx == 0 else ["shifted"]
    CLAMP_CENTER = (1 << 254) + (1 << 253)  # 3 * 2^253

    for mode in modes:
        if mode == "clamped":
            rem_bits = 251.0
            W_d = 2  # |delta| <= 2^250 => |delta * W_d| <= 2^251 ~= L/2
        elif mode == "unclamped":
            rem_bits = 252.0
            W_d = 1
        else:
            rem_bits = max(128.0, 252.0 - known_bits + 2.0)
            W_d = (1 << max(1, known_bits - 2)) if known_bits > 0 else 1

        for bits in (16, 12, 8, 6, 5):
            B_bound = ED_L >> bits
            center = B_bound // 2
            S_e = max(16, int(ED_L // max(1, B_bound)))
            m_use = min(use_n, max(18, int(math.ceil(rem_bits / bits)) + 8))
            if m_use < 15:
                continue
            dim = m_use + 2
            M = IntegerMatrix(dim, dim)
            for i in range(m_use):
                if mode == "clamped":
                    t_eff = (8 * sub_t[i]) % ED_L
                    u_sh = (sub_u[i] + sub_t[i] * CLAMP_CENTER) % ED_L
                else:
                    t_eff = sub_t[i]
                    u_sh = (sub_u[i] + sub_t[i] * d_approx) % ED_L
                M[i, i] = ED_L * S_e
                M[m_use, i] = t_eff * S_e
                M[m_use + 1, i] = ((u_sh - center) % ED_L) * S_e
            M[m_use, m_use] = W_d
            W_t = ED_L // 2
            M[m_use + 1, m_use + 1] = W_t
            LLL.reduction(M)
            BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
            # Albrecht-Heninger (EUROCRYPT 2021) BDD-with-Predicate (basis + pairwise + fpylll.Enumeration)
            hit = adv.bdd_predicate_search_ed(M, m_use, W_d, W_t, d_approx, data, verify_ed25519_key, mode=mode)
            if hit is not None:
                return hit, bits
    return None


def solve_small_cdiv_ed(t_list: List[int], u_list: List[int], data: Dict, d_approx: int = 0, hint_c: int = 64) -> Optional[Tuple[int, int, int]]:
    """Closed-loop solver for Ed25519 pure LSB (C=32, 64, ...) & Split MSB+LSB (C=2, 4, 8, 16) with unknown r0."""
    n = len(t_list)
    use_n = min(n, 90)
    sub_t, sub_u = t_list[:use_n], u_list[:use_n]
    known_bits = 20 if d_approx > 0 else 0
    if d_approx > 0 and n >= 100:
        n_peel = 3 if hint_c == 32 else 2
        d_approx, known_bits = iterative_xray_peel_ed(t_list, u_list, d_approx, n_extra_passes=n_peel, C_div=hint_c)
    W_d = (1 << max(1, known_bits - 2)) if known_bits > 0 else 1
    rem_bits = max(120.0, 252.0 - known_bits + 2.0)
    ta, ua = sub_t[0], sub_u[0]

    c_list = [hint_c] if hint_c in (2, 4, 8, 16, 32) else []
    c_list += [c for c in (4096, 1000, 256, 64, 32) if c not in c_list]

    for C in c_list:
        invC = pow(C, -1, ED_L)
        eff_list = (4, 5) if C == 32 else ((8, 6, 5) if C <= 16 else (int(round(math.log2(C))),))
        for eff_bits in eff_list:
            S_eff = 1 << eff_bits
            m_diff = min(use_n - 1, max(16, int(math.ceil(rem_bits / float(eff_bits))) + 10))
            if m_diff < 12:
                continue
            dim = m_diff + 2
            M = IntegerMatrix(dim, dim)
            for j in range(m_diff):
                dt = ((sub_t[j + 1] - ta) * invC) % ED_L
                du_raw = (sub_u[j + 1] - ua) % ED_L
                if d_approx > 0:
                    du_raw = (du_raw + (sub_t[j + 1] - ta) * d_approx) % ED_L
                du = (du_raw * invC) % ED_L
                M[j, j] = ED_L * S_eff
                M[m_diff, j] = dt * S_eff
                M[m_diff + 1, j] = du * S_eff
            M[m_diff, m_diff] = W_d
            W_t = ED_L // 2
            M[m_diff + 1, m_diff + 1] = W_t
            LLL.reduction(M)
            BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
            hit = adv.bdd_predicate_search_ed(M, m_diff, W_d, W_t, d_approx, data, verify_ed25519_key, mode="shifted")
            if hit is not None:
                r0_est = ((sub_u[0] + sub_t[0] * hit) % ED_L) % C
                return hit, C, r0_est
    return None


def run_ed25519_audit(
    csv_path: str,
    out_log: str = "ed25519_audit_hits.txt",
    suspects_log: str = "ed25519_audit_suspects.txt",
    deep_dual: bool = True,
    ultra_xray: bool = False,
    dead_zone: bool = False,
    insane_xray: bool = False,
    lsb_scan: bool = False,
    full_bits: bool = False,
    ascii_scan: bool = False,
) -> Optional[int]:
    print("================================================================================")
    print(f" Ed25519 Zero-Knowledge GPU Audit: {csv_path}")
    print("================================================================================")

    def _report_hit(a_mod: int, method: str, extra: str = "") -> int:
        a_full, is_cl = lift_clamped_scalar(a_mod)
        pub = ed.scalar_to_pubkey_hex(a_mod)
        x25519_pub = ed.ed25519_pubkey_to_x25519_hex(pub)
        det = (
            f"a_mod_L       : 0x{a_mod:064x}\n"
            f"a_clamped     : 0x{a_full:064x} (RFC8032_clamped={is_cl})\n"
            f"pubkey_Ed25519: {pub}\n"
            f"pubkey_X25519 : {x25519_pub}\n"
            f"Method        : {method}" + (f"\n{extra}" if extra else "")
        )
        print(f"\n  >>> [HIT {method}] Ed25519 PRIVATE SCALAR RECOVERED!")
        for ln in det.splitlines():
            print("     ", ln)
        append_hit_log(out_log, csv_path, method, det)
        return a_mod

    # Million-Scale Streaming Selector for large files (>= 10 MB, i.e. 50k - 2M+ rows)
    curated_tmp_csv = None
    work_csv_path = csv_path
    try:
        fsize_mb = os.path.getsize(csv_path) / (1024.0 * 1024.0)
        if fsize_mb >= 10.0:
            import million_scale_selector as mss
            import tempfile
            print(f"[0/3] Large file detected ({fsize_mb:.1f} MB) -> running Million-Scale Streaming Selector...")
            sel_holder: Dict = {}
            ms_hit = mss.solve_million_scale_file(
                csv_path, verify_ed25519_key, _run_gpu_xray_batch_ed,
                modulus=ED_L, curve="ed25519",
                deep_45bit=(dead_zone or ultra_xray),
                verbose=True, sel_out=sel_holder,
            )
            if ms_hit is not None:
                return _report_hit(ms_hit[0], f"ED25519_{ms_hit[1]}")
            if sel_holder.get("count", 0) > 40_000:
                fd_t, curated_tmp_csv = tempfile.mkstemp(prefix="ed25519_curated_", suffix=".csv")
                os.close(fd_t)
                n_exp = mss.export_selected_subset_csv(csv_path, sel_holder, curated_tmp_csv, max_total=30_000)
                print(f"[0/3] Curated {n_exp:,} highest-priority signatures out of {sel_holder['count']:,} for deep audit.")
                work_csv_path = curated_tmp_csv
    except Exception as _ms_exc:
        print(f"  [MILLION-SELECTOR WARNING] {_ms_exc}")

    data = ed.load_ed25519_file(work_csv_path)
    if curated_tmp_csv and os.path.exists(curated_tmp_csv):
        try:
            os.remove(curated_tmp_csv)
        except OSError:
            pass
    n = data["count"]
    print(f"[1/3] Loaded {n} valid unique Ed25519 signatures (skipped {data['skipped']}).")
    if n < 4:
        print("ERROR: Too few signatures (need >= 4).")
        return None

    # Step 1.5: Ed25519-Exclusive Instant Checks (Low-Order R in E[8], Torsion-8/Malleability,
    #           Nonce Reuse, Single-Bit Fault +/-2^b, & Linear Step / Affine LCG)
    a_low8, tor_info = check_low_order_and_torsion_ed(data)
    if a_low8 is not None:
        return _report_hit(a_low8, "ED25519_LOW_ORDER_R_E8_1SIG")
    if tor_info["torsion_cnt"] > 0 or tor_info["non_canonical_s"] > 0 or tor_info.get("non_canonical_r", 0) > 0:
        print(
            f"  [ED25519 STRUCTURAL WARNING] torsion8_R={tor_info['torsion_cnt']}, "
            f"non_canonical_S={tor_info['non_canonical_s']}, non_canonical_R={tor_info.get('non_canonical_r', 0)}"
        )

    a_nr = check_nonce_reuse_ed(data)
    if a_nr is not None:
        return _report_hit(a_nr, "ED25519_NONCE_REUSE")

    # H9: Key-Bit Fault (a' = a +/- 2^b on same-nonce pair)
    kf_res = adv.check_key_bit_fault_ed(data, verify_ed25519_key)
    if kf_res is not None:
        return _report_hit(kf_res[0], kf_res[1])

    # N12/N14/N17-N20/H28/N34: Ed25519 Implementation Bug Audit + N23 Output S Bit-Fault + N28 Duplicate S
    impl_hit, impl_warns = adv.check_ed25519_impl_bugs(data, verify_ed25519_key)
    s_flt_warns = adv.check_output_s_bit_fault_ed(data)
    dup_s_hit, dup_s_warns = adv.check_duplicate_s_ed(data, verify_ed25519_key)
    impl_warns = impl_warns + s_flt_warns + dup_s_warns
    if impl_warns:
        print("  [ED25519 IMPL WARNINGS] " + " | ".join(impl_warns))
    if impl_hit is not None:
        return _report_hit(impl_hit[0], impl_hit[1])
    if dup_s_hit is not None:
        return _report_hit(dup_s_hit[0], dup_s_hit[1])

    # N25/N26/N27: Edwards Point Relations (R_j = -R_i, [2]R_i, [3]R_i, R_i + R_j)
    pr_res = adv.check_point_relations_ed(data, verify_ed25519_key)
    if pr_res is not None:
        return _report_hit(pr_res[0], pr_res[1])

    flt_res = check_fault_or_small_diff_ed(data)
    if flt_res is not None:
        return _report_hit(flt_res[0], flt_res[1])

    # H8: Double-Bit Fault (r_j = r_i +/- 2^b1 +/- 2^b2) via MitM + Batch Inversion
    dbf_res = adv.check_double_bit_fault_ed(data, verify_ed25519_key)
    if dbf_res is not None:
        return _report_hit(dbf_res[0], dbf_res[1])

    # N24: Arbitrary 1-Byte Fault (r_j = r_i +/- v*2^(8k)) via Nibble MitM
    bf_res = adv.check_byte_fault_nibble_mitm_ed(data, verify_ed25519_key)
    if bf_res is not None:
        return _report_hit(bf_res[0], bf_res[1])

    # N22: BSGS 20-bit Small Nonce & Small Adjacent Diff
    bsgs_res = adv.check_small_nonce_bsgs_ed(data, verify_ed25519_key)
    if bsgs_res is not None:
        return _report_hit(bsgs_res[0], bsgs_res[1])

    lcg_res = check_linear_or_lcg_ed(data)
    if lcg_res is not None:
        return _report_hit(lcg_res[1], lcg_res[0], lcg_res[2])

    # H6/N1/N2/N3/N4/N5/N6/N9/N10/N42: Algebraic PRNGs (Cantor-Zassenhaus mod L) + N8 Periodic Ring Pool
    alg_res = adv.check_algebraic_prng_ed(data, verify_ed25519_key)
    if alg_res is not None:
        return _report_hit(alg_res[0], alg_res[1])
    per_res = adv.check_periodic_ring_pool_ed(data, verify_ed25519_key)
    if per_res is not None:
        return _report_hit(per_res[0], per_res[1])

    # H48: Slot / Timestamp linearly correlated nonce (auto-runs if CSV/JSONL has `slot`/`timestamp`)
    if data.get("slot_list"):
        sl_res = adv.check_slot_correlated_nonce_ed(data, data["slot_list"], verify_ed25519_key)
        if sl_res is not None:
            return _report_hit(sl_res[0], sl_res[1])

    # X1-X100: Extended Direct, Point-Relation, Chained-Nonce, Weak-Key & Algebraic PRNG Solvers
    x_hit, x_warns = x100.check_x100_direct_and_point_solvers_ed(data, verify_ed25519_key)
    if x_warns:
        print("  [ED25519 X100 WARNINGS] " + " | ".join(x_warns))
    if x_hit is not None:
        return _report_hit(x_hit[0], x_hit[1])

    x_alg = x100.check_x100_algebraic_prngs_ed(data, verify_ed25519_key)
    if x_alg is not None:
        return _report_hit(x_alg[0], x_alg[1])

    x_info = x100.check_x100_info_theory_audit_ed(data)
    if x_info["anomaly"]:
        msg_xi = " | ".join(x_info["flags"])
        print(f"  [ED25519 INFO-THEORY ALERT X70-X80] {msg_xi}")
        append_hit_log(suspects_log, csv_path, "ED25519_INFO_X70_X80", msg_xi)

    # Y14/Y15 (partially-det repeated msg), Y46 (Montgomery twist Legendre) & X74/Y67/X69/X61 spectral stats
    pdet = res_comp.check_partially_det_repeated_msg_ed(data, verify_ed25519_key)
    if pdet is not None:
        return _report_hit(pdet[0], pdet[1])
    leg_res = res_comp.check_montgomery_twist_legendre_ed(data)
    if leg_res["anomaly"]:
        print(f"  [Y46 MONTGOMERY TWIST ALERT] twist_points={leg_res['twist_cnt']}/{leg_res['checked']}")
    sp_res = res_comp.check_advanced_spectral_stats_ed(data, slots=data.get("slot_list"))
    dyn_res = res_comp.check_final_dynamics_and_cepstrum_ed(data, slots=data.get("slot_list"))
    all_sp_flags = sp_res["flags"] + dyn_res["flags"]
    if all_sp_flags:
        msg_sp = " | ".join(all_sp_flags)
        print(f"  [ED25519 SPECTRAL/DYN ALERT] {msg_sp}")
        append_hit_log(suspects_log, csv_path, "ED25519_SPECTRAL_DYN_STATS", msg_sp)

    # Breitner-Heninger (2019) Fast LLL + Albrecht-Heninger (2021) BDD-with-Predicate Pre-Filter (4..24 sigs, <15 ms!)
    bh_res = adv.check_breitner_heninger_fast_lll_ed(data, verify_ed25519_key)
    if bh_res is not None:
        return _report_hit(bh_res[0], bh_res[1])

    # Full-File Small-m LLL RANSAC across ALL n rows (catches 5-15% shuffled >=80b/128b leaks in 20k+ files)
    if n >= 20:
        try:
            import lattice_inlier_net as lin
            ff_hit = lin.full_file_small_m_ransac_hnp(
                data["t_list"], data["u_list"], data, verify_ed25519_key,
                modulus=ED_L, max_trials_m3=2500, max_trials_m4=8000,
            )
            if ff_hit is not None:
                return _report_hit(ff_hit[0], f"ED25519_{ff_hit[1]}")
        except Exception:
            pass

    # Neural Lattice-Reduced Inlier Scorer: separates useful signatures from 15-30% outliers!
    if 24 <= n <= 240:
        try:
            import lattice_inlier_net as lin
            nl_hit = lin.neural_filter_and_solve_hnp(
                data["t_list"], data["u_list"], data, verify_ed25519_key,
                lambda M, m_eq, Wd, Wt, da, dat, vf: adv.bdd_predicate_search_ed(M, m_eq, Wd, Wt, da, dat, vf, mode="unclamped"),
                modulus=ED_L, bits_list=(24, 16), n_subsets=48,
            )
            if nl_hit is not None:
                return _report_hit(nl_hit[0], f"ED25519_{nl_hit[1]}")
        except Exception:
            pass

    # N38/N39: Fast O(n) Bitwise Entropy / Stuck Bits & Lag-1..8 Autocorrelation
    stat_res = adv.check_bit_entropy_and_autocorr_ed(data)
    if stat_res["anomaly"]:
        msg_st = f"stuck_R={stat_res['stuck_bits_r']}, stuck_S={stat_res['stuck_bits_s']}, ac_Z={stat_res['max_ac_z']:.2f}(lag={stat_res['best_lag']})"
        print(f"  [ED25519 STAT ALERT N38/N39] {msg_st}")
        append_hit_log(suspects_log, csv_path, "ED25519_STAT_N38_N39", msg_st)

    # Step 2: Interdisciplinary Geo/Topo/Chaos (~60 ms)
    geo = ttc.run_interdisciplinary_scan(data["R_int_list"], data["S_list"], data["t_list"], data["u_list"])
    if geo["anomaly"]:
        flags = []
        if geo["ot"]["anomaly"]:
            flags.append(f"OT({geo['ot']['best_channel']},Z={geo['ot']['max_z']:.2f})")
        if geo["rqa"]["anomaly"]:
            flags.append(f"RQA(DET={geo['rqa']['det']:.3f},D2={geo['rqa']['d2']:.2f})")
        if geo["tda"]["anomaly"]:
            flags.append(f"TDA({geo['tda']['best_plane']},Z={geo['tda']['max_z']:.2f})")
        print(f"[2/3] Geo/Topo/Chaos ALERT ({geo['elapsed_s']*1000:.1f}ms): " + " | ".join(flags))
        append_hit_log(suspects_log, csv_path, "ED25519_GEO_TOPO_CHAOS", " | ".join(flags))
    else:
        print(f"[2/3] Geo/Topo/Chaos (OT+RQA+TDA): clean ({geo['elapsed_s']*1000:.1f}ms | "
              f"OT={geo['ot']['max_z']:.2f}σ, RQA={geo['rqa']['z_rqa']:.2f}σ/D2={geo['rqa']['d2']:.2f}, TDA={geo['tda']['max_z']:.2f}σ).")

    # Step 2.5: Unsupervised 20D Structural Window Clustering & Regime-Shift Assistant (n >= 256)
    if n >= 256:
        try:
            import structure_assistant as sa
            sa_w = sa.analyze_intra_file_windows(data, window_size=128, step_size=128)
            if sa_w["n_anomalies"] > 0:
                top_w = max(sa_w["items"], key=lambda z: z["anomaly_score"])
                sa_msg = (
                    f"anomalous_windows={sa_w['n_anomalies']}/{len(sa_w['items'])}, "
                    f"shifts={len(sa_w.get('regime_shifts', []))}, "
                    f"top={top_w['label']} (score={top_w['anomaly_score']:.2f}: {', '.join(top_w['top_drivers'])})"
                )
                print(f"  [STRUCTURE ASSISTANT ALERT] {sa_msg}")
                append_hit_log(suspects_log, csv_path, "ED25519_STRUCTURE_WINDOW_ANOMALY", sa_msg)
        except Exception:
            pass

    # Step 3: Native C++ fast_dual_gen (mod L) + GPU 2^23 cuFFT X-Ray
    if (deep_dual or ultra_xray or dead_zone or insane_xray or lsb_scan or full_bits) and n >= 60:
        br = fast_gpu_dual_xray_ed(
            data["t_list"], data["u_list"],
            ultra_xray=ultra_xray, dead_zone=dead_zone, insane_xray=insane_xray,
            lsb_scan=lsb_scan, full_bits=full_bits,
        )
        bh_k, bh_snr = br["best_h"]
        bd_name, bd_snr = br["best_div"]
        ext_info = f", ext={br['ext_mode']}({br['ext_snr']:.2f})" if br.get("ext_mode") else ""
        bstack_info = f", bit252={br['bit_stack_snr']:.2f}" if br.get("bit_stack_snr", 0.0) > 0.0 else ""
        print(f"[3/3] Ed25519 GPU X-Ray ({br['elapsed_s']:.2f}s, {br['n_pairs']} pairs): "
              f"verdict={br['verdict']} | h1={br['snr_h1']:.2f}, hs={br['hs_snr']:.2f}, dmf={br['dmf_snr']:.2f}, "
              f"ccf_d={br['ccf_deep_snr']:.2f}, ccf_e={br['ccf_even_snr']:.2f}{bstack_info}, "
              f"best_h=h{bh_k}({bh_snr:.2f}), best_C={bd_name}({bd_snr:.2f}){ext_info}")
        for pk_id, pk_snr, pk_d in br.get("omp_peaks", []):
            print(f"  >>> [OMP PEAK #{pk_id}] SNR={pk_snr:.2f} | a_approx=0x{pk_d:064x}")

        if br["verdict"] != "CLEAN":
            w0, w1 = br["win_slice"]
            sl_t, sl_u = data["t_list"][w0:w1], data["u_list"][w0:w1]
            v = br["verdict"]
            if v == "MSB_LEAK":
                res = solve_msb_bkz_ed(sl_t, sl_u, data, d_approx=br["d_approx"])
                if res is not None:
                    return _report_hit(res[0], f"ED25519_XRAY_MSB_{res[1]}b")
                # Fallback to robust IRLS-Huber if 20-35% random outliers broke clean BKZ!
                ih = irls_huber_msb_ed(sl_t, sl_u, data, n_restarts=30)
                if ih is not None:
                    return _report_hit(ih[0], f"ED25519_IRLS_HUBER_MSB_{ih[1]}b")
                # H31 + N49: Mixed Multi-Key OMP Full GPU X-Ray Peeling (recovers all K<=4 keys!)
                omp_pks = br.get("omp_peaks") or [(1, br["snr_h1"], br["d_approx"])]
                mk_res = adv.solve_multi_key_omp_peeling_ed(
                    sl_t, sl_u, data, omp_pks, _run_gpu_xray_batch_ed, n_peel_passes=12, C_div=1
                )
                if mk_res:
                    first_a = mk_res[0][1]
                    for pk_id, a_mk, n_m in mk_res:
                        _report_hit(a_mk, f"ED25519_H31_N49_MULTI_KEY_OMP_PEAK{pk_id}", f"Matched sigs: {n_m}")
                    return first_a
            elif v.startswith("MODULAR_"):
                hc = int(v.split("LSB_C=")[1].split()[0]) if "LSB_C=" in v else (1000 if "1000" in v else 64)
                res = solve_small_cdiv_ed(sl_t, sl_u, data, d_approx=br["d_approx"], hint_c=hc)
                if res is not None:
                    return _report_hit(res[0], f"ED25519_XRAY_LSB_C={res[1]}", f"Remainder : r0 = {res[2]} (mod {res[1]})")
            elif v.startswith("EXT_"):
                em = br["ext_mode"]
                if em.startswith("MIDBIT_SHIFT"):
                    sh = int(em.replace("MIDBIT_SHIFT", ""))
                    mul_s = 1 << sh
                    et, eu = [(t * mul_s) % ED_L for t in sl_t], [(u * mul_s) % ED_L for u in sl_u]
                elif em == "DRIFT_LAG1":
                    et = [(sl_t[i + 1] - sl_t[i]) % ED_L for i in range(len(sl_t) - 1)]
                    eu = [(sl_u[i + 1] - sl_u[i]) % ED_L for i in range(len(sl_u) - 1)]
                else:  # DIFF2_NOISY_STEP (H78)
                    et = [(sl_t[i + 2] - 2 * sl_t[i + 1] + sl_t[i]) % ED_L for i in range(len(sl_t) - 2)]
                    eu = [(sl_u[i + 2] - 2 * sl_u[i + 1] + sl_u[i]) % ED_L for i in range(len(sl_u) - 2)]
                res = solve_msb_bkz_ed(et, eu, data, d_approx=br["d_approx"])
                if res is not None:
                    return _report_hit(res[0], f"ED25519_XRAY_{v}")
            elif v.startswith("NONCONVEX_"):
                h_mul = bh_k
                for branch in range(h_mul):
                    frac_b = ((br["sub_bin"] / float(1 << 23)) + float(branch)) / float(h_mul)
                    d_ap_b = int(round(frac_b * float(ED_L))) % ED_L
                    res = solve_msb_bkz_ed([(t * h_mul) % ED_L for t in sl_t], [(u * h_mul) % ED_L for u in sl_u], data, d_approx=d_ap_b)
                    if res is not None:
                        return _report_hit(res[0], f"ED25519_XRAY_NONCONVEX_H{h_mul}")
        elif br.get("suspect"):
            # 1D-CNN Top-4 Multi-Peak Spectral Pattern Detector + Prefix Peeling on grey-zone spectra
            if br.get("cand_patches") or br.get("spec_patches"):
                try:
                    import spectral_cnn as scnn
                    cnn = scnn.get_pretrained_spectral_cnn()
                    c_patches = br.get("cand_patches") or {0: br["spec_patches"]}
                    c_bins = br.get("cand_bins") or {0: (int(round(br.get("sub_bin", 0.0))), br["snr_h1"])}
                    for cid in sorted(c_patches.keys()):
                        c_bin, c_snr = c_bins.get(cid, (int(round(br.get("sub_bin", 0.0))), br["snr_h1"]))
                        h_s_c = dict(br.get("h_snrs", {}))
                        h_s_c[1] = c_snr
                        cnn_p = cnn.predict(
                            c_patches[cid], h_s_c,
                            br.get("dmf_snr", 0.0), br.get("ccf_deep_snr", 0.0), br.get("ccf_even_snr", 0.0),
                            prob_thresh=0.90,
                        )
                        if cnn_p["signal"]:
                            d_cand0 = int(round((float(c_bin) / float(1 << 23)) * float(ED_L))) % ED_L
                            print(
                                f"  [1D-CNN TOP-{cid+1} SPECTRAL PATTERN] class={cnn_p['pred_class']} P(sig)={cnn_p['p_signal']:.3f} "
                                f"(cand#{cid} snr={c_snr:.2f}) -> Prefix Peeling + BKZ!"
                            )
                            d_peel, kb_peel = iterative_xray_peel_ed(data["t_list"], data["u_list"], d_cand0, n_extra_passes=1)
                            res_cn = solve_msb_bkz_ed(data["t_list"], data["u_list"], data, d_approx=d_peel)
                            if res_cn is not None:
                                return _report_hit(res_cn[0], f"ED25519_1D_CNN_TOP{cid+1}_{cnn_p['pred_class']}_{kb_peel}b")
                            append_hit_log(
                                suspects_log, csv_path, f"ED25519_1D_CNN_TOP{cid+1}_{cnn_p['pred_class']}",
                                f"P(sig)={cnn_p['p_signal']:.3f}, cand_snr={c_snr:.2f}, d_prefix=0x{d_peel:064x}",
                            )
                            break
                except Exception:
                    pass
            # X63: Even/Odd Split-Half Spectral Cross-Coherence confirmation for grey-zone suspects!
            if n >= 130:
                x63 = adv.check_x63_even_odd_coherence_ed(data["t_list"], data["u_list"], _run_gpu_xray_batch_ed)
                if x63["coherent"]:
                    print(
                        f"  [X63 EVEN/ODD COHERENT HIT!] even={x63['even_snr']:.2f}, odd={x63['odd_snr']:.2f}, "
                        f"bin_diff={x63['bin_diff']:.1f}/2^23 -> escalating to BKZ!"
                    )
                    res_c = solve_msb_bkz_ed(data["t_list"], data["u_list"], data, d_approx=x63["d_approx"])
                    if res_c is not None:
                        return _report_hit(res_c[0], f"ED25519_X63_COHERENT_MSB_{res_c[1]}b")
            append_hit_log(suspects_log, csv_path, "ED25519_GREY_ZONE_SUSPECT", f"h1={br['snr_h1']:.2f}, hs={br['hs_snr']:.2f}")
        elif n >= 140:
            # 3-Pass Iterative Neural Pruning ("Centrifuge") -> GPU 2^23 cuFFT + 1D-CNN (dual-scale 20b & 16b!)
            try:
                import lattice_inlier_net as lin
                for est_b in (20, 16):
                    pr3 = lin.iterative_neural_prune_and_fft_xray(
                        data["t_list"], data["u_list"], _run_gpu_xray_batch_ed, modulus=ED_L, est_bits=est_b
                    )
                    if pr3["found"]:
                        print(
                            f"  [3-PASS NEURAL PRUNING ({est_b}b) -> FFT HIT!] {pr3['cnn_class']} SNR={pr3['snr']:.2f} "
                            f"quals={pr3['pass_quals']} ({pr3['elapsed_s']:.2f}s) -> BKZ!"
                        )
                        ci = pr3["clean_indices"]
                        res_pr = solve_msb_bkz_ed([data["t_list"][i] for i in ci], [data["u_list"][i] for i in ci], data, d_approx=pr3["d_approx"])
                        if res_pr is not None:
                            return _report_hit(res_pr[0], f"ED25519_3PASS_NEURAL_PRUNE_{est_b}b_{res_pr[1]}b")
                        append_hit_log(
                            suspects_log, csv_path, f"ED25519_3PASS_NEURAL_PRUNE_{est_b}b_{pr3['cnn_class']}",
                            f"SNR={pr3['snr']:.2f}, quals={pr3['pass_quals']}, d_approx=0x{pr3['d_approx']:064x}",
                        )
                        break

                # Fast Neural C-Divisor Sieve + 3-Pass Centrifuge for Ed25519
                cd_hit = lin.sieve_and_prune_cdivisors_hnp(
                    data["t_list"], data["u_list"], data, verify_ed25519_key,
                    lambda M, m_eq, Wd, Wt, da, dat, vf: adv.bdd_predicate_search_ed(M, m_eq, Wd, Wt, da, dat, vf, mode="unclamped"),
                    xray_batch_fn=_run_gpu_xray_batch_ed, modulus=ED_L,
                )
                if cd_hit is not None:
                    return _report_hit(cd_hit[0], f"ED25519_{cd_hit[3]}")
            except Exception:
                pass
            # X64: Cross-Window Coherent Bin-Stacking (RAW + Intra-Window DIFF across K=4..6 windows)
            if n >= 320:
                cw = adv.check_cross_window_bin_stacking_ed(data["t_list"], data["u_list"], _run_gpu_xray_batch_ed)
                if cw["coherent"]:
                    print(
                        f"  [X64 CROSS-WINDOW COHERENT HIT!] mode={cw['mode']} | {cw['agree_count']}/{cw['n_windows']} windows agreed "
                        f"| mean_SNR={cw['mean_snr']:.2f} | combined={cw['combined_snr']:.2f} -> escalating to BKZ!"
                    )
                    if cw["mode"] == "DIFF":
                        dt_all = [(data["t_list"][i + 1] - data["t_list"][i]) % ED_L for i in range(n - 1)]
                        du_all = [(data["u_list"][i + 1] - data["u_list"][i]) % ED_L for i in range(n - 1)]
                        res_cw = solve_msb_bkz_ed(dt_all, du_all, data, d_approx=cw["d_approx"])
                    else:
                        res_cw = solve_msb_bkz_ed(data["t_list"], data["u_list"], data, d_approx=cw["d_approx"])
                    if res_cw is not None:
                        return _report_hit(res_cw[0], f"ED25519_X64_CROSS_WINDOW_{cw['mode']}_{res_cw[1]}b")
                    append_hit_log(
                        suspects_log, csv_path, f"ED25519_X64_CROSS_WINDOW_{cw['mode']}",
                        f"agree={cw['agree_count']}/{cw['n_windows']}, mean_snr={cw['mean_snr']:.2f}, d_approx=0x{cw['d_approx']:064x}",
                    )
            # N43 + N44: Sliding-Window Haar Wavelet + CUSUM Local RNG Burst Scanner
            burst = adv.scan_local_burst_and_changepoint_ed(data["t_list"], data["u_list"], _run_gpu_xray_batch_ed)
            if burst["burst_found"]:
                bw0, bw1 = burst["best_window"]
                print(
                    f"  [N43/N44 LOCAL BURST HIT] window=[{bw0}:{bw1}] | SNR={burst['best_snr']:.2f} "
                    f"| Haar={burst['max_haar_contrast']:.2f} | CUSUM_win={burst['cusum_peak_idx']}"
                )
                res_b = solve_msb_bkz_ed(data["t_list"][bw0:bw1], data["u_list"][bw0:bw1], data, d_approx=burst["d_approx"])
                if res_b is not None:
                    return _report_hit(res_b[0], f"ED25519_N43_N44_LOCAL_BURST_MSB_{res_b[1]}b", f"Window: [{bw0}:{bw1}]")
        if ascii_scan and n >= 60:
            asc_res = adv.solve_ascii_digit_nonce_ed(
                data["t_list"], data["u_list"], data, _run_gpu_xray_batch_ed, verify_ed25519_key
            )
            if asc_res is not None:
                return _report_hit(asc_res[0], asc_res[1])
    elif 15 <= n < 60:
        # Small-sample fallback: direct RFC 8032 clamped-scalar BKZ-24 (251-bit target, +1b gain over mod L)
        t_sm = time.perf_counter()
        res = solve_msb_bkz_ed(data["t_list"], data["u_list"], data, d_approx=0)
        if res is not None:
            return _report_hit(res[0], f"ED25519_CLAMPED_DIRECT_BKZ_MSB_{res[1]}b")
        print(f"[3/3] Small-sample Clamped Direct BKZ-24 ({n} sigs, {time.perf_counter()-t_sm:.2f}s): clean.")
    print("[RESULT] Signatures appear clean.")
    return None


def run_self_test():
    import csv
    print("=== ED25519 ZERO-KNOWLEDGE SELF-TEST SUITE (RFC 8032 CLAMPED KEYS) ===")

    def _gen_csv(mode: str, n_sigs: int = 150) -> Tuple[str, int]:
        a_true = ed.clamp_scalar(secrets.randbits(256))
        a_mod = a_true % ED_L
        A_bytes = ed.encode_point(ed.point_mul(a_mod, ed.ED_B))
        tf = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
        w = csv.writer(tf)
        w.writerow(["R", "S", "h"])
        r_reuse = secrets.randbelow(ED_L - 1) + 1
        for i in range(n_sigs):
            if mode == "clean":
                r_k = secrets.randbelow(ED_L - 1) + 1
            elif mode == "reuse":
                r_k = r_reuse if i in (10, 77) else (secrets.randbelow(ED_L - 1) + 1)
            elif mode == "msb6":
                r_k = secrets.randbelow((ED_L >> 6) - 1) + 1
            elif mode == "msb8_small":
                r_k = secrets.randbelow((ED_L >> 8) - 1) + 1
            elif mode == "split33":
                r_k = (secrets.randbelow((ED_L >> 6) - 1) + 1) * 8 + 5
            elif mode == "lsb5":
                r_k = (secrets.randbelow((ED_L // 32) - 2) + 1) * 32 + 19
            R_bytes = ed.encode_point(ed.point_mul(r_k, ed.ED_B))
            msg = f"zk_ed25519_msg_{i}".encode()
            h_val = ed.ed25519_challenge(R_bytes, A_bytes, msg)
            S_val = (r_k + h_val * a_mod) % ED_L
            w.writerow([R_bytes.hex(), hex(S_val), hex(h_val)])
        tf.close()
        return tf.name, a_true

    cases = [
        ("CLEAN_CONTROL",           "clean",      150, dict(deep_dual=True)),
        ("NONCE_REUSE",             "reuse",      150, dict(deep_dual=False)),
        ("SMALL_CLAMPED_MSB8_38",   "msb8_small",  38, dict(deep_dual=True)),
        ("MSB_6BIT",                "msb6",       150, dict(deep_dual=True)),
        ("SPLIT_3MSB_3LSB",         "split33",    150, dict(deep_dual=True, lsb_scan=True)),
        ("PURE_5LSB_C32",           "lsb5",       150, dict(deep_dual=True, ultra_xray=True, lsb_scan=True)),
    ]
    for label, mode, n_sigs, kw in cases:
        path, a_true = _gen_csv(mode, n_sigs=n_sigs)
        try:
            a_rec = run_ed25519_audit(path, out_log="", suspects_log="", **kw)
            if mode == "clean":
                assert a_rec is None, f"{label} false positive!"
                print(f"  [PASS] {label}: 0 false alarms!")
            else:
                assert a_rec is not None, f"{label} failed to recover key!"
                a_lifted, is_cl = lift_clamped_scalar(a_rec)
                assert a_lifted == a_true and is_cl, f"{label} scalar mismatch!"
                print(f"  [PASS] {label}: EXACT RFC 8032 CLAMPED SCALAR RECOVERED (a % 8 == 0)!")
        finally:
            if os.path.exists(path):
                os.remove(path)
    print("\nALL 6 ED25519 ZERO-KNOWLEDGE SELF-TESTS PASSED 100%!")


def main():
    ap = argparse.ArgumentParser(description="Ed25519 Zero-Knowledge GPU & Topological Auditor")
    ap.add_argument("target", nargs="?", help="Input Ed25519 CSV/TXT/JSONL file")
    ap.add_argument("--out", type=str, default="ed25519_audit_hits.txt")
    ap.add_argument("--suspects", type=str, default="ed25519_audit_suspects.txt")
    ap.add_argument("--deep-dual", action="store_true", default=True)
    ap.add_argument("--ultra-xray", action="store_true")
    ap.add_argument("--dead-zone", action="store_true")
    ap.add_argument("--insane-xray", action="store_true")
    ap.add_argument("--lsb", action="store_true")
    ap.add_argument("--full-bits", action="store_true")
    ap.add_argument("--ascii", action="store_true", help="Enable N40 8-shift Horne ASCII-digit nonce scan")
    ap.add_argument("--all-scans", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test or not args.target:
        run_self_test()
        return
    if args.all_scans:
        args.ultra_xray = args.lsb = args.full_bits = args.ascii = True
    run_ed25519_audit(
        args.target, out_log=args.out, suspects_log=args.suspects,
        deep_dual=args.deep_dual, ultra_xray=args.ultra_xray, dead_zone=args.dead_zone,
        insane_xray=args.insane_xray, lsb_scan=args.lsb, full_bits=args.full_bits,
        ascii_scan=args.ascii,
    )


if __name__ == "__main__":
    main()
