#!/usr/bin/env python3
"""
ed25519_research_complete.py — Final Research-Grade Ed25519 Solvers & Statistical Detectors.

Completes all remaining mathematically verifiable research hypotheses from N1-N50, X1-X100, Y1-Y100:
  - X52 : Asymmetric unknown-interval HNP (r_i in [center - Delta, center + Delta]) via difference elimination
  - X51 : Two-window Split-MidBit HNP (MSB + Mid-Bit joint lattice)
  - X55 : Iterative Outlier-Trimming LLL + Albrecht-Heninger BDD-with-Predicate (10-20% outliers)
  - X54/N47: Progressive BKZ (10 -> 18 -> 24 -> 30) with randomized basis rerandomization
  - X41/X42: Cross-key 1-bit & small-offset fault graph edges (R_B - R_A = [+/- 2^b or +/- delta]B)
  - X61 : Lomb-Scargle periodogram on uneven `slot` / `timestamp` series
  - X74/Y67/X69: NIST SP 800-22 DFT test, Spectral Shannon Entropy, Rao's Spacing Test on S^1
  - Y46 : Montgomery u-coordinate Legendre quadratic-residue twist validation
  - Y14/Y15: Partially-deterministic nonce (r = H(prefix||M) + small_rand/XOR) on repeated messages M_i == M_j
  - Y33 : Weak Unix-timestamp PRNG seed check around a target timestamp (+/- window)
"""

import hashlib
import math
import os
import random
import sys
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed
import ed25519_advanced_hypotheses as adv

ED_L = ed.ED_L
ED_P = ed.ED_P


# ==============================================================================
# 1. X52 (Asymmetric Unknown-Center HNP), X51 (Split Mid-Bit), X55 (Outlier Trim), X54/N47 (Progressive BKZ)
# ==============================================================================

def solve_asymmetric_range_hnp_ed(
    t_list: List[int],
    u_list: List[int],
    data: Dict,
    verify_fn: Callable[[int, Dict, int], bool],
    bits_list: Tuple[int, ...] = (16, 12, 8),
) -> Optional[Tuple[int, str]]:
    """
    X52: Asymmetric Unknown-Interval HNP (`r_i in [r_center - Delta, r_center + Delta]`, unknown r_center!).
    Subtracting row 0 eliminates `r_center` completely: `r_i - r_0 in [-2*Delta, 2*Delta]` centered at 0!
    """
    from fpylll import BKZ, IntegerMatrix, LLL

    n = len(t_list)
    if n < 18:
        return None
    t0, u0 = t_list[0], u_list[0]
    for bits in bits_list:
        eff_bits = max(4, bits - 1)  # difference doubles width -> -1 bit
        m_use = min(n - 1, max(18, int(math.ceil(252.0 / float(eff_bits))) + 8))
        if n - 1 < 16:
            continue
        S_e = 1 << eff_bits
        W_t = ED_L // 2
        dim = m_use + 2
        M = IntegerMatrix(dim, dim)
        for j in range(m_use):
            dt = (t_list[j + 1] - t0) % ED_L
            du = (u_list[j + 1] - u0) % ED_L
            M[j, j] = ED_L * S_e
            M[m_use, j] = dt * S_e
            M[m_use + 1, j] = du * S_e
        M[m_use, m_use] = 1
        M[m_use + 1, m_use + 1] = W_t
        LLL.reduction(M)
        if eff_bits <= 10:
            BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
        hit = adv.bdd_predicate_search_ed(M, m_use, 1, W_t, 0, data, verify_fn, mode="unclamped")
        if hit is not None:
            return hit, f"X52_ASYMMETRIC_RANGE_HNP(width~{bits}b, m={m_use})"
    return None


def solve_split_midbit_hnp_ed(
    t_list: List[int],
    u_list: List[int],
    data: Dict,
    verify_fn: Callable[[int, Dict, int], bool],
    mid_shift: int = 64,
    bits_per_win: int = 8,
) -> Optional[Tuple[int, str]]:
    """
    X51: Two-Window Split-MidBit HNP (zeros at MSB AND at bit shift `mid_shift`!).
    Combines BOTH windows into a single joint lattice: 2*bits_per_win bits of info per signature!
    """
    from fpylll import BKZ, IntegerMatrix, LLL

    n = len(t_list)
    if n < 14:
        return None
    n_sigs = min(n, max(14, int(math.ceil(252.0 / float(2 * bits_per_win))) + 6))
    mul_s = 1 << mid_shift
    B_bound = ED_L >> bits_per_win
    center = B_bound >> 1
    S_e = 1 << bits_per_win
    W_t = ED_L // 2

    eq_t: List[int] = []
    eq_u: List[int] = []
    for i in range(n_sigs):
        eq_t.append(t_list[i])
        eq_u.append((u_list[i] - center) % ED_L)
        eq_t.append((t_list[i] * mul_s) % ED_L)
        eq_u.append(((u_list[i] * mul_s) - center) % ED_L)

    m_eq = len(eq_t)
    dim = m_eq + 2
    M = IntegerMatrix(dim, dim)
    for r in range(m_eq):
        M[r, r] = ED_L * S_e
        M[m_eq, r] = eq_t[r] * S_e
        M[m_eq + 1, r] = eq_u[r] * S_e
    M[m_eq, m_eq] = 1
    M[m_eq + 1, m_eq + 1] = W_t
    LLL.reduction(M)
    BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
    hit = adv.bdd_predicate_search_ed(M, m_eq, 1, W_t, 0, data, verify_fn, mode="unclamped")
    if hit is not None:
        return hit, f"X51_SPLIT_MSB_MIDBIT(shift={mid_shift}, {bits_per_win}+{bits_per_win}b)"
    return None


def solve_outlier_trim_lll_ed(
    t_list: List[int],
    u_list: List[int],
    data: Dict,
    verify_fn: Callable[[int, Dict, int], bool],
    bits: int = 12,
    n_trials: int = 120,
) -> Optional[Tuple[int, str]]:
    """
    X55: Outlier-Trimming LLL + Albrecht-Heninger BDD-with-Predicate for 10-20% random outliers
    in small datasets (n = 25..60) where full-set LLL fails.
    """
    from fpylll import IntegerMatrix, LLL

    n = len(t_list)
    m_sub = min(n - 2, max(16, int(math.ceil(252.0 / float(bits))) + 2))
    if n < m_sub + 2:
        return None
    rng = random.Random(2551955)
    B_bound = ED_L >> bits
    center = B_bound >> 1
    S_e = 1 << bits
    W_t = ED_L // 2
    for tr in range(n_trials):
        idx = rng.sample(range(n), m_sub)
        dim = m_sub + 2
        M = IntegerMatrix(dim, dim)
        for r, si in enumerate(idx):
            M[r, r] = ED_L * S_e
            M[m_sub, r] = t_list[si] * S_e
            M[m_sub + 1, r] = ((u_list[si] - center) % ED_L) * S_e
        M[m_sub, m_sub] = 1
        M[m_sub + 1, m_sub + 1] = W_t
        LLL.reduction(M)
        hit = adv.bdd_predicate_search_ed(M, m_sub, 1, W_t, 0, data, verify_fn, mode="unclamped", enable_enum=False)
        if hit is not None:
            return hit, f"X55_OUTLIER_TRIM_LLL({bits}b, trial={tr+1})"
    return None


def solve_progressive_bkz_ed(
    t_list: List[int],
    u_list: List[int],
    data: Dict,
    verify_fn: Callable[[int, Dict, int], bool],
    bits: int = 6,
    n_rerand: int = 2,
) -> Optional[Tuple[int, str]]:
    """
    X54 + N47: Progressive BKZ (10 -> 18 -> 24 -> 30) with Randomized Row Rerandomization
    and Albrecht-Heninger BDD-with-Predicate!
    """
    from fpylll import BKZ, IntegerMatrix, LLL

    n = len(t_list)
    m_use = min(n, max(24, int(math.ceil(252.0 / float(bits))) + 10))
    if n < m_use:
        return None
    rng = random.Random(2551954)
    B_bound = ED_L >> bits
    center = B_bound >> 1
    S_e = 1 << bits
    W_t = ED_L // 2
    indices = list(range(n))
    for rr in range(n_rerand):
        sel = indices[:m_use] if rr == 0 else rng.sample(indices, m_use)
        dim = m_use + 2
        M = IntegerMatrix(dim, dim)
        for r, si in enumerate(sel):
            M[r, r] = ED_L * S_e
            M[m_use, r] = t_list[si] * S_e
            M[m_use + 1, r] = ((u_list[si] - center) % ED_L) * S_e
        M[m_use, m_use] = 1
        M[m_use + 1, m_use + 1] = W_t
        LLL.reduction(M)
        for beta in (10, 18, 24, 30):
            BKZ.reduction(M, BKZ.Param(block_size=beta, max_loops=2, float_type="ld"))
            hit = adv.bdd_predicate_search_ed(M, m_use, 1, W_t, 0, data, verify_fn, mode="unclamped")
            if hit is not None:
                return hit, f"X54_N47_PROGRESSIVE_BKZ(beta={beta}, rerand={rr})"
    return None


# ==============================================================================
# 2. X41/X42 (Cross-Key Fault Graph), Y14/Y15 (Partially-Det Repeated Msg), Y33 (Weak Timestamp Seed), Y46 (Legendre)
# ==============================================================================

def check_cross_key_fault_graph_ed(
    datasets: Dict[str, Dict], verify_fn: Callable[[int, Dict, int], bool], max_per_wallet: int = 24
) -> Dict[str, Tuple[int, str]]:
    """
    X41 + X42: Cross-Key 1-Bit Fault (R_B - R_A = [+/- 2^b]B) & Small-Offset (|Delta| <= 128) Graph Solver!
    2 fault-linked pairs between wallets A & B give a 2x2 system mod L that solves BOTH keys in O(1)!
    """
    _, pow2_tbl = adv._get_pow2_points_and_table()
    # Build small +/- 1..128 table
    small_pts = []
    small_meta = []
    Q = ed.ED_B
    for step in range(1, 129):
        small_pts.append(Q)
        small_meta.append((step, f"+{step}"))
        small_pts.append(ed.point_neg(Q))
        small_meta.append(((ED_L - step) % ED_L, f"-{step}"))
        Q = ed.point_add(Q, ed.ED_B)
    flt_tbl = dict(pow2_tbl)
    for enc, m in zip(adv.batch_encode_points(small_pts), small_meta):
        if enc not in flt_tbl:
            flt_tbl[enc] = m

    wids = sorted(datasets.keys())
    if len(wids) < 2:
        return {}
    # Decode up to max_per_wallet points per wallet
    dec: Dict[str, List[Tuple[int, Tuple[int, int, int, int]]]] = {}
    for w in wids:
        lst = []
        for idx, rhx in enumerate(datasets[w]["R_hex_list"][:max_per_wallet]):
            pt = ed.decode_point(bytes.fromhex(rhx.zfill(64)))
            if pt is not None:
                lst.append((idx, pt))
        dec[w] = lst

    recovered: Dict[str, Tuple[int, str]] = {}
    for wi in range(len(wids)):
        for wj in range(wi + 1, len(wids)):
            wa, wb = wids[wi], wids[wj]
            eqs: List[Tuple[int, int, int, str]] = []  # (hA, -hB, S_A - S_B + delta, lbl)
            diff_pts = []
            diff_ij = []
            for ia, pa in dec[wa]:
                for ib, pb in dec[wb]:
                    diff_pts.append(ed.point_add(pb, ed.point_neg(pa)))
                    diff_ij.append((ia, ib))
            if not diff_pts:
                continue
            for (ia, ib), enc in zip(diff_ij, adv.batch_encode_points(diff_pts)):
                if enc in flt_tbl:
                    delta, lbl = flt_tbl[enc]
                    # r_B - r_A = delta => (S_B - h_B*a_B) - (S_A - h_A*a_A) = delta
                    # => h_A*a_A - h_B*a_B = S_A - S_B + delta (mod L)
                    ha, sa = datasets[wa]["h_list"][ia], datasets[wa]["S_list"][ia]
                    hb, sb = datasets[wb]["h_list"][ib], datasets[wb]["S_list"][ib]
                    eqs.append((ha % ED_L, (-hb) % ED_L, (sa - sb + delta) % ED_L, lbl))
                    if len(eqs) >= 2:
                        break
            if len(eqs) >= 2:
                A_m = [[e[0], e[1]] for e in eqs[:2]]
                b_v = [e[2] for e in eqs[:2]]
                sol = adv._gauss_solve_mod_l(A_m, b_v)
                if sol is not None:
                    a_a, a_b = sol
                    if verify_fn(a_a, datasets[wa], 4) and verify_fn(a_b, datasets[wb], 4):
                        tag = f"X41_X42_CROSS_KEY_FAULT({eqs[0][3]},{eqs[1][3]})"
                        recovered[wa] = (a_a, tag)
                        recovered[wb] = (a_b, tag)
    return recovered


def check_partially_det_repeated_msg_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """
    Y14 + Y15: Partially-Deterministic Nonce (`r = H(prefix||M) + rand_20b` or `XOR small_counter`).
    When the SAME message M_i == M_j appears with different R_i != R_j, runs targeted 20-bit BSGS
    & 1-bit fault check specifically on R_j - R_i!
    """
    msgs = data.get("msg_list")
    if not msgs or len(msgs) != data["count"]:
        return None
    seen: Dict[bytes, int] = {}
    pairs: List[Tuple[int, int]] = []
    for j, m_b in enumerate(msgs):
        if m_b in seen:
            i = seen[m_b]
            if data["R_hex_list"][i] != data["R_hex_list"][j]:
                pairs.append((i, j))
        else:
            seen[m_b] = j
    if not pairs:
        return None

    _, bsgs_tbl, giant_neg = adv._get_bsgs_table(20)
    m_step = 1 << 10
    for i, j in pairs[:8]:
        pi = ed.decode_point(bytes.fromhex(data["R_hex_list"][i].zfill(64)))
        pj = ed.decode_point(bytes.fromhex(data["R_hex_list"][j].zfill(64)))
        if pi is None or pj is None:
            continue
        diff_p = ed.point_add(pj, ed.point_neg(pi))
        for sgn, target_pt in ((1, diff_p), (-1, ed.point_neg(diff_p))):
            cur = target_pt
            g_pts = []
            for _ in range(m_step):
                g_pts.append(cur)
                cur = ed.point_add(cur, giant_neg)
            for g, enc in enumerate(adv.batch_encode_points(g_pts)):
                if enc in bsgs_tbl:
                    delta = (sgn * (g * m_step + bsgs_tbl[enc])) % ED_L
                    dh = (data["h_list"][j] - data["h_list"][i]) % ED_L
                    if dh != 0:
                        a_c = ((data["S_list"][j] - data["S_list"][i] - delta) * pow(dh, -1, ED_L)) % ED_L
                        if verify_fn(a_c, data, 4):
                            return a_c, f"Y14_Y15_PARTIALLY_DET_SAME_MSG(rows {i},{j}, diff={sgn*(g*m_step+bsgs_tbl[enc])})"
    return None


def check_weak_timestamp_seed_ed(
    data: Dict, center_ts: int, verify_fn: Callable[[int, Dict, int], bool], radius: int = 300
) -> Optional[Tuple[int, str]]:
    """
    Y33: Weak Unix-timestamp PRNG seed (`r = SHA256/SHA512(str(ts)) mod L` within `center_ts +/- radius`).
    Recovers private key from 1 signature!
    """
    r0_hx = data["R_hex_list"][0].zfill(64)
    s0, h0 = data["S_list"][0], data["h_list"][0]
    if h0 == 0:
        return None
    inv_h0 = pow(h0, -1, ED_L)
    for ts in range(center_ts - radius, center_ts + radius + 1):
        tb = str(ts).encode("ascii")
        for h_fn, h_name in ((hashlib.sha256, "SHA256"), (hashlib.sha512, "SHA512")):
            r_cand = int.from_bytes(h_fn(tb).digest(), "little") % ED_L
            if ed.encode_point(ed.point_mul(r_cand, ed.ED_B)).hex() == r0_hx:
                a_c = ((s0 - r_cand) * inv_h0) % ED_L
                if verify_fn(a_c, data, 4):
                    return a_c, f"Y33_WEAK_TIMESTAMP_SEED({h_name}({ts}))"
    return None


def check_montgomery_twist_legendre_ed(data: Dict, max_check: int = 64) -> Dict:
    """
    Y46: Birational Montgomery u-coordinate Legendre Quadratic-Residue Twist Validation:
    Maps y -> u = (1 + y) * (1 - y)^-1 mod p and checks Legendre(u^3 + 486662*u^2 + u, p) == 1.
    Any valid Ed25519 curve point has u on Curve25519 (never on the quadratic twist!).
    """
    A_MONT = 486662
    exp_leg = (ED_P - 1) // 2
    mask255 = (1 << 255) - 1
    checked = 0
    twist_cnt = 0
    for r_iv in data["R_int_list"][:max_check]:
        y = r_iv & mask255
        if y >= ED_P or y == 1:
            continue
        u = ((1 + y) * pow((1 - y) % ED_P, ED_P - 2, ED_P)) % ED_P
        rhs = (pow(u, 3, ED_P) + A_MONT * u * u + u) % ED_P
        if rhs != 0 and pow(rhs, exp_leg, ED_P) != 1:
            twist_cnt += 1
        checked += 1
    return {"checked": checked, "twist_cnt": twist_cnt, "anomaly": twist_cnt > 0}


# ==============================================================================
# 3. X74 (NIST SP 800-22 DFT), Y67 (Spectral Entropy), X69 (Rao's Spacing), X61 (Lomb-Scargle)
# ==============================================================================

def check_advanced_spectral_stats_ed(data: Dict, slots: Optional[List[int]] = None) -> Dict:
    """
    Completes remaining spectral/statistical RNG tests (< 5 ms via numpy):
      - X74: NIST SP 800-22 Discrete Fourier Transform (Spectral) Test on lower-31-byte bit stream of S
      - Y67: Normalized Spectral Shannon Entropy of S_i / L
      - X69: Rao's Spacing Test on circular S_i / L in [0, 1)
      - X61: Lomb-Scargle Periodogram on (slot_i, S_i / L) when `slots` is provided
    """
    n = data["count"]
    out = {
        "anomaly": False,
        "flags": [],
        "nist_dft_z": 0.0,
        "spec_entropy": 1.0,
        "rao_u": 132.9,
        "lomb_scargle_max": 0.0,
    }
    if n < 64:
        return out
    S = data["S_list"]
    inv_l = 1.0 / float(ED_L)
    xs = np.array([float(sv) * inv_l for sv in S[:1024]], dtype=np.float64)

    # X74: NIST SP 800-22 DFT Test on lower 31 bytes (248 unbiased bits/sig) of first 64 sigs = 15,872 bits
    raw_b = np.frombuffer(b"".join(sv.to_bytes(32, "little")[:31] for sv in S[:64]), dtype=np.uint8)
    bits_pm1 = np.unpackbits(raw_b).astype(np.float64) * 2.0 - 1.0
    n_bits = len(bits_pm1)
    mags = np.abs(np.fft.rfft(bits_pm1))[1 : n_bits // 2]
    thresh = math.sqrt(math.log(1.0 / 0.05) * n_bits)
    n0 = 0.95 * (n_bits / 2.0)
    n1 = float(np.sum(mags < thresh))
    d_nist = abs(n1 - n0) / math.sqrt(n_bits * 0.95 * 0.05 / 4.0)
    out["nist_dft_z"] = d_nist
    if d_nist >= 4.5:
        out["flags"].append(f"X74_NIST_DFT_FAIL(Z={d_nist:.2f})")

    # Y67: Spectral Shannon Entropy of zero-mean S_i / L
    xc = xs - np.mean(xs)
    psd = np.abs(np.fft.rfft(xc))[1:] ** 2
    psd_sum = float(np.sum(psd))
    if psd_sum > 0 and len(psd) > 4:
        p = psd / psd_sum
        p = p[p > 0]
        se = float(-np.sum(p * np.log2(p)) / math.log2(len(psd)))
        out["spec_entropy"] = se
        if se < 0.72:
            out["flags"].append(f"Y67_LOW_SPECTRAL_ENTROPY(H={se:.3f})")

    # X69: Rao's Spacing Test U (in degrees; uniform null mean = 360/e ~= 132.44 deg, std ~= 67.8/sqrt(n))
    u_sort = np.sort(xs[:500])
    m_r = len(u_sort)
    spacings = np.empty(m_r, dtype=np.float64)
    spacings[:-1] = u_sort[1:] - u_sort[:-1]
    spacings[-1] = (1.0 - u_sort[-1]) + u_sort[0]
    u_deg = 180.0 * float(np.sum(np.abs(spacings - 1.0 / m_r)))
    rao_z = (u_deg - 132.44) / (67.8 / math.sqrt(float(m_r)))
    out["rao_u"] = u_deg
    if rao_z >= 4.5:
        out["flags"].append(f"X69_RAO_SPACING_CLUSTER(U={u_deg:.1f}deg, Z={rao_z:.2f})")

    # X61: Lomb-Scargle Periodogram on uneven `slots` (if present)
    if slots and len(slots) >= 64:
        ts = np.array(slots[:512], dtype=np.float64)
        ts = ts - ts[0]
        ys = xs[: len(ts)] - np.mean(xs[: len(ts)])
        var_y = float(np.var(ys))
        span = float(ts[-1] - ts[0])
        if var_y > 0 and span > 0:
            # Test 128 angular frequencies across [2*pi/span, pi*len(ts)/span]
            omegas = np.linspace(2.0 * math.pi / span, math.pi * len(ts) / span, 128)
            max_p = 0.0
            for om in omegas:
                tau = 0.5 * math.atan2(float(np.sum(np.sin(2.0 * om * ts))), float(np.sum(np.cos(2.0 * om * ts)))) / om
                ct = np.cos(om * (ts - tau))
                st = np.sin(om * (ts - tau))
                c2 = float(np.sum(ct * ct))
                s2 = float(np.sum(st * st))
                p_val = 0.5 * (
                    ((float(np.dot(ys, ct)) ** 2) / c2 if c2 > 1e-12 else 0.0)
                    + ((float(np.dot(ys, st)) ** 2) / s2 if s2 > 1e-12 else 0.0)
                ) / var_y
                if p_val > max_p:
                    max_p = p_val
            out["lomb_scargle_max"] = max_p
            # Exponential null P(max > z) <= M * exp(-z); for M=128, z=16 => p < 1.5e-5
            if max_p >= 16.0:
                out["flags"].append(f"X61_LOMB_SCARGLE_PERIODIC(P={max_p:.1f})")

    if out["flags"]:
        out["anomaly"] = True
    return out

# ==============================================================================
# 4. Final 7 Items: N31 (Pubkey Merge), X43 (3-Wallet Additive), X68 (Cepstrum),
#    X76/X77 (MI & Top-16b), Y62 (Rosenstein Lyapunov), Y80 (Slot Bot Clustering)
# ==============================================================================

def merge_same_pubkey_datasets_ed(file_cache: Dict[str, Dict]) -> Dict[str, Dict]:
    """
    N31: Merge multiple CSVs sharing the exact same Ed25519 `pubkey_hex` into unified pools
    so fragmented small files combine to exceed X-Ray / BKZ thresholds!
    """
    by_pub: Dict[str, List[str]] = {}
    for fp, d in file_cache.items():
        ph = (d.get("pubkey_hex") or "").lower()
        if len(ph) == 64:
            by_pub.setdefault(ph, []).append(fp)
    merged_out: Dict[str, Dict] = {}
    for ph, fps in by_pub.items():
        if len(fps) < 2:
            continue
        R_hex, R_int, S_l, h_l, t_l, u_l = [], [], [], [], [], []
        seen = set()
        for fp in fps:
            d = file_cache[fp]
            for i in range(d["count"]):
                key = (d["R_hex_list"][i], d["S_list"][i], d["h_list"][i])
                if key not in seen:
                    seen.add(key)
                    R_hex.append(d["R_hex_list"][i])
                    R_int.append(d["R_int_list"][i])
                    S_l.append(d["S_list"][i])
                    h_l.append(d["h_list"][i])
                    t_l.append(d["t_list"][i])
                    u_l.append(d["u_list"][i])
        seen_r: Dict[str, int] = {}
        dups: List[Tuple[int, int]] = []
        for idx, rh in enumerate(R_hex):
            if rh in seen_r:
                dups.append((seen_r[rh], idx))
            else:
                seen_r[rh] = idx
        merged_out[f"MERGED_{ph[:12]}({len(fps)}files)"] = {
            "R_hex_list": R_hex, "R_int_list": R_int, "S_list": S_l, "h_list": h_l,
            "t_list": t_l, "u_list": u_l, "pubkey_hex": ph, "duplicates": dups,
            "non_canonical_s": 0, "count": len(S_l), "skipped": 0, "source_files": fps,
        }
    return merged_out


def check_cross_key_additive_triads_ed(
    datasets: Dict[str, Dict], max_per_wallet: int = 20
) -> List[Tuple[str, str, str, Tuple[int, int, int]]]:
    """
    X43: Detect cross-key additive point relations R_C = R_A + R_B across 3 distinct wallets!
    Returns list of (wA, wB, wC, (iA, iB, iC)), each yielding linear equation:
      h_A*a_A + h_B*a_B - h_C*a_C == S_A + S_B - S_C (mod L).
    """
    r_index: Dict[str, List[Tuple[str, int]]] = {}
    dec: Dict[str, List[Tuple[int, Tuple[int, int, int, int]]]] = {}
    for w, d in datasets.items():
        lst = []
        for idx, rhx in enumerate(d["R_hex_list"]):
            rh_n = rhx.zfill(64)
            r_index.setdefault(rh_n, []).append((w, idx))
            if idx < max_per_wallet:
                pt = ed.decode_point(bytes.fromhex(rh_n))
                if pt is not None:
                    lst.append((idx, pt))
        dec[w] = lst

    wids = sorted(datasets.keys())
    hits: List[Tuple[str, str, str, Tuple[int, int, int]]] = []
    if len(wids) < 3:
        return hits
    for wi in range(len(wids)):
        for wj in range(wi + 1, len(wids)):
            wa, wb = wids[wi], wids[wj]
            sum_pts = []
            meta = []
            for ia, pa in dec[wa]:
                for ib, pb in dec[wb]:
                    sum_pts.append(ed.point_add(pa, pb))
                    meta.append((ia, ib))
            if not sum_pts:
                continue
            for (ia, ib), enc in zip(meta, adv.batch_encode_points(sum_pts)):
                occs = r_index.get(enc.hex())
                if occs:
                    for wc, ic in occs:
                        if wc != wa and wc != wb:
                            hits.append((wa, wb, wc, (ia, ib, ic)))
    return hits


def check_final_dynamics_and_cepstrum_ed(data: Dict, slots: Optional[List[int]] = None) -> Dict:
    """
    Completes the final 4 statistical/dynamical checks (< 5 ms):
      - X68: Cepstral echo analysis (`IFFT(log(|FFT(S)|^2 + eps))`)
      - X76: Binned Mutual Information I(S_i; h_i) (16x16 contingency table)
      - X77: Top-16-bit uniformity chi2 of S_i / L (16 bins)
      - Y62: Largest Lyapunov Exponent proxy (Rosenstein 1D delay divergence on S_i / L)
      - Y80: Bot vs Manual wallet slot-interval clustering (CV of Delta_slot)
    """
    n = data["count"]
    out = {
        "anomaly": False,
        "flags": [],
        "cepstrum_z": 0.0,
        "mi_sh": 0.0,
        "top16_chi2": 0.0,
        "lyapunov_div": 0.0,
        "slot_bot_cv": None,
    }
    if n < 64:
        return out
    S, H = data["S_list"], data["h_list"]
    inv_l = 1.0 / float(ED_L)
    xs = np.array([float(sv) * inv_l for sv in S[:1024]], dtype=np.float64)
    hs = np.array([float(hv) * inv_l for hv in H[:1024]], dtype=np.float64)
    m = len(xs)

    # X77: Top-16-bit (16-bin) uniformity chi2 of S_i / L (df=15; >=42.0 is p < 2e-4)
    bins_s = np.clip((xs * 16.0).astype(np.int64), 0, 15)
    cnts = np.bincount(bins_s, minlength=16).astype(np.float64)
    exp_b = m / 16.0
    chi2_16 = float(np.sum((cnts - exp_b) ** 2 / exp_b))
    out["top16_chi2"] = chi2_16
    if chi2_16 >= 44.0:
        out["flags"].append(f"X77_TOP_BITS_NONUNIFORM(chi2={chi2_16:.1f})")

    # X76: Mutual Information I(S_i; h_i) on 8x8 bins (64 cells; 2*m*MI ~ chi2_49; >=95 is p < 1e-4)
    b_s8 = np.clip((xs * 8.0).astype(np.int64), 0, 7)
    b_h8 = np.clip((hs * 8.0).astype(np.int64), 0, 7)
    joint = np.bincount(b_s8 * 8 + b_h8, minlength=64).reshape(8, 8).astype(np.float64)
    px = np.sum(joint, axis=1, keepdims=True) / m
    py = np.sum(joint, axis=0, keepdims=True) / m
    pxy = joint / m
    mask = pxy > 0
    mi = float(np.sum(pxy[mask] * np.log(pxy[mask] / (px @ py)[mask])))
    g_stat = 2.0 * m * mi
    out["mi_sh"] = mi
    if g_stat >= 98.0:
        out["flags"].append(f"X76_MUTUAL_INFO_SH(G={g_stat:.1f})")

    # X68: Real Cepstrum peak Z-score on zero-mean S_i / L
    xc = xs - np.mean(xs)
    log_pow = np.log(np.abs(np.fft.rfft(xc)) ** 2 + 1e-12)
    cep = np.abs(np.fft.irfft(log_pow))[2 : len(log_pow) // 2]
    if len(cep) >= 16:
        c_med = float(np.median(cep))
        c_mad = float(np.median(np.abs(cep - c_med))) * 1.4826 + 1e-12
        cz = float((np.max(cep) - c_med) / c_mad)
        out["cepstrum_z"] = cz
        if cz >= 8.5:
            out["flags"].append(f"X68_CEPSTRUM_ECHO(Z={cz:.1f})")

    # Y62: Rosenstein 1D delay divergence ratio (clean random ~1.0; deterministic low-dim chaos << 0.45)
    m_ly = min(m, 256)
    if m_ly >= 64:
        emb = np.column_stack([xs[: m_ly - 2], xs[1 : m_ly - 1], xs[2:m_ly]])
        # Find nearest neighbor (excluding |i-j| <= 3) and compare dist at step +3 (no shared coords!)
        ratios = []
        for i in range(len(emb) - 4):
            dists = np.sum((emb[:-4] - emb[i]) ** 2, axis=1)
            dists[max(0, i - 3) : min(len(dists), i + 4)] = 1e9
            j = int(np.argmin(dists))
            d0 = math.sqrt(float(dists[j]))
            d3 = math.sqrt(float(np.sum((emb[i + 3] - emb[j + 3]) ** 2)))
            if d0 > 1e-9:
                ratios.append(d3 / d0)
        if ratios:
            med_r = float(np.median(ratios))
            out["lyapunov_div"] = med_r
            # On 3D uniform cube, step+3 is independent => d3/d0 ~ 3.5-4.5; low-dim deterministic < 2.15!
            if med_r < 2.15:
                out["flags"].append(f"Y62_LOW_DIM_CHAOS_LYAPUNOV(ratio={med_r:.2f})")

    # Y80: Bot vs Manual slot-interval regularity (Coefficient of Variation of Delta_slot)
    if slots and len(slots) >= 20:
        ds = np.diff(np.array(slots[:500], dtype=np.float64))
        ds = ds[ds > 0]
        if len(ds) >= 15:
            mu_d = float(np.mean(ds))
            cv = float(np.std(ds) / mu_d) if mu_d > 0 else 1.0
            out["slot_bot_cv"] = cv
            if cv < 0.08:
                out["flags"].append(f"Y80_BOT_REGULAR_SLOTS(CV={cv:.3f})")

    if out["flags"]:
        out["anomaly"] = True
    return out


def check_cross_file_slot_diff_graph_ed(
    datasets: Dict[str, Dict],
    verify_fn: Callable[[int, Dict, int], bool],
    max_slot_gap: int = 5,
    max_pairs_checked: int = 12000,
) -> Dict[str, Tuple[int, str]]:
    """
    Cross-File Slot-Aligned Difference Graph (MEV Bot Farm Scanner):
    For wallets with `slot_list` (from `solana_sig_parser.py --with-slot`), indexes all
    signatures by Solana slot and checks cross-wallet pairs ONLY within `|slot_B - slot_A| <= max_slot_gap`.
    Detects shared counter / PRNG offset `R_B - R_A = [delta]B` (delta in +/-1..256 or +/-2^b)
    across thousands of signatures in O(nearby_slot_pairs), solving BOTH keys from 2 links via 2x2 mod L!
    """
    slot_wallets = {w: d for w, d in datasets.items() if d.get("slot_list") and d["count"] >= 2}
    if len(slot_wallets) < 2:
        return {}

    # Build fast lookup table for delta in +/-1..256 and +/-2^b
    _, pow2_tbl = adv._get_pow2_points_and_table()
    small_pts = []
    small_meta = []
    Q = ed.ED_B
    for step in range(1, 257):
        small_pts.append(Q)
        small_meta.append((step, f"+{step}"))
        small_pts.append(ed.point_neg(Q))
        small_meta.append(((ED_L - step) % ED_L, f"-{step}"))
        Q = ed.point_add(Q, ed.ED_B)
    diff_tbl = dict(pow2_tbl)
    for enc, m in zip(adv.batch_encode_points(small_pts), small_meta):
        if enc not in diff_tbl:
            diff_tbl[enc] = m

    # Index by slot -> list of (wallet_id, row_idx)
    slot_idx: Dict[int, List[Tuple[str, int]]] = {}
    for w, d in slot_wallets.items():
        for i, sl in enumerate(d["slot_list"]):
            if sl and sl > 0:
                slot_idx.setdefault(int(sl), []).append((w, i))
    if not slot_idx:
        return {}

    pt_cache: Dict[Tuple[str, int], Optional[Tuple[int, int, int, int]]] = {}

    def _get_pt(w: str, idx: int):
        key = (w, idx)
        if key not in pt_cache:
            pt_cache[key] = ed.decode_point(bytes.fromhex(slot_wallets[w]["R_hex_list"][idx].zfill(64)))
        return pt_cache[key]

    # Collect nearby cross-wallet pairs (|slot_B - slot_A| <= max_slot_gap)
    sorted_slots = sorted(slot_idx.keys())
    pair_batch = []
    seen_pairs = set()
    for si, sl_a in enumerate(sorted_slots):
        entries_a = slot_idx[sl_a]
        for sj in range(si, len(sorted_slots)):
            sl_b = sorted_slots[sj]
            if sl_b - sl_a > max_slot_gap:
                break
            entries_b = slot_idx[sl_b]
            for wa, ia in entries_a:
                for wb, ib in entries_b:
                    if wa == wb:
                        continue
                    # Canonical ordering wa < wb
                    if wa > wb:
                        wa2, ia2, wb2, ib2 = wb, ib, wa, ia
                    else:
                        wa2, ia2, wb2, ib2 = wa, ia, wb, ib
                    pk = (wa2, ia2, wb2, ib2)
                    if pk in seen_pairs:
                        continue
                    seen_pairs.add(pk)
                    pa, pb = _get_pt(wa2, ia2), _get_pt(wb2, ib2)
                    if pa is not None and pb is not None:
                        pair_batch.append((wa2, ia2, wb2, ib2, ed.point_add(pb, ed.point_neg(pa))))
                    if len(pair_batch) >= max_pairs_checked:
                        break
                if len(pair_batch) >= max_pairs_checked:
                    break
            if len(pair_batch) >= max_pairs_checked:
                break
        if len(pair_batch) >= max_pairs_checked:
            break

    if not pair_batch:
        return {}

    # Batch-encode all (R_B - R_A) points in one fast Montgomery inversion!
    encs = adv.batch_encode_points([x[4] for x in pair_batch])
    links_by_pair: Dict[Tuple[str, str], List[Tuple[int, int, int, str]]] = {}
    for (wa, ia, wb, ib, _), enc in zip(pair_batch, encs):
        hit = diff_tbl.get(enc)
        if hit is not None:
            delta_mod, lbl = hit
            links_by_pair.setdefault((wa, wb), []).append((ia, ib, delta_mod, lbl))

    solved: Dict[str, Tuple[int, str]] = {}
    for (wa, wb), links in links_by_pair.items():
        if len(links) < 2:
            continue
        da_d, db_d = slot_wallets[wa], slot_wallets[wb]
        (ia1, ib1, d1, l1), (ia2, ib2, d2, l2) = links[0], links[1]
        # r_B - r_A = delta  =>  (S_B - h_B*a_B) - (S_A - h_A*a_A) = delta
        # => h_A*a_A - h_B*a_B = delta + S_A - S_B (mod L)
        A1, B1 = da_d["h_list"][ia1] % ED_L, (-db_d["h_list"][ib1]) % ED_L
        R1 = (d1 + da_d["S_list"][ia1] - db_d["S_list"][ib1]) % ED_L
        A2, B2 = da_d["h_list"][ia2] % ED_L, (-db_d["h_list"][ib2]) % ED_L
        R2 = (d2 + da_d["S_list"][ia2] - db_d["S_list"][ib2]) % ED_L
        det = (A1 * B2 - B1 * A2) % ED_L
        if det == 0:
            continue
        inv_det = pow(det, -1, ED_L)
        aa = ((R1 * B2 - B1 * R2) * inv_det) % ED_L
        ab = ((A1 * R2 - R1 * A2) * inv_det) % ED_L
        if verify_fn(aa, da_d, 4) and verify_fn(ab, db_d, 4):
            tag = f"CROSS_FILE_SLOT_DIFF({l1},{l2})"
            solved[wa] = (aa, tag)
            solved[wb] = (ab, tag)
    return solved
