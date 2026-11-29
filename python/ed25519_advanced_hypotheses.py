#!/usr/bin/env python3
"""
ed25519_advanced_hypotheses.py — Zero-Knowledge Solvers & Detectors for New Ed25519 Hypotheses.

Implements mathematically verified algebraic, fault-injection, point-relation,
implementation-bug, cross-key graph, statistical, and full-peeling multi-key solvers:
  - H6  : Quadratic PRNG (r_{i+1} = a*r_i^2 + b*r_i + c mod L) via 4x4 poly det + Cantor-Zassenhaus
  - H8  : Double-Bit Fault (r_j = r_i +/- 2^b1 +/- 2^b2) via MitM + Montgomery batch inversion
  - H9  : Key-Bit Fault (a' = a +/- 2^b with R_i == R_j, h_i != h_j)
  - H28 : Missing pubkey A in challenge h = H(R || M)
  - H31/N49 : Closed-loop Multi-Key OMP Full GPU X-Ray Peeling (recovers K<=4 mixed keys)
  - H32/N36 : Cross-Key Nonce Reuse Graph (R_A == R_B across K wallets -> O(K^3) Gauss mod L)
  - H48 : Slot / Timestamp linearly correlated nonce (r_i = c * slot_i + r0 mod L)
  - N1  : Inversive Congruential Generator (ICG: r_{i+1} = alpha * r_i^-1 + beta mod L)
  - N2  : 2nd-order Linear Recurrence / Fibonacci mod L (r_{i+2} = c1*r_{i+1} + c2*r_i + c0)
  - N3  : Geometric / Multiplicative Progression (r_{i+1} = alpha * r_i mod L, 3 sigs)
  - N4  : Quadratic Counter Drift (r_i = c0 + c1*i + c2*i^2 mod L, 3rd difference == 0)
  - N5/N6: Power PRNGs (r_{i+1} = r_i^2 mod L, r_{i+1} = r_i^3 mod L, 2 sigs)
  - N9  : Interleaved multi-stream PRNG (stride=2 LCG / linear step)
  - N12 : Cofactor-8 bug in R ([8*r]B with S = r + h*a)
  - N14 : Sign-flip bug (S = r - h*a mod L)
  - N17/N18/N19/N20/N34: SHA-256 challenge, 31-byte h, Big-Endian S, zero-prefix r=H(0^32||M), hedged/random detection
  - N22 : Baby-Step Giant-Step small nonce / small diff (|r_i| < 2^20 or |r_j - r_i| < 2^20)
  - N25/N26/N27: Edwards point relations (R_j == -R_i, R_j == [2]R_i, R_j == [3]R_i, R_k == R_i + R_j)
  - N38/N39: Bitwise Shannon entropy / stuck-bit & lag-1..8 autocorrelation audit
  - N42 : Buffer confusion (r_i = c*h_i + d mod L for small c)
"""

import hashlib
import math
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed

ED_L = ed.ED_L
ED_P = ed.ED_P


# ==============================================================================
# 1. Finite-Field Polynomial Arithmetic & Cantor-Zassenhaus Root Finder mod ED_L
# ==============================================================================

def _poly_trim(p: List[int]) -> List[int]:
    p = [c % ED_L for c in p]
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _poly_add(a: List[int], b: List[int]) -> List[int]:
    n = max(len(a), len(b))
    res = [0] * n
    for i in range(len(a)):
        res[i] = (res[i] + a[i]) % ED_L
    for i in range(len(b)):
        res[i] = (res[i] + b[i]) % ED_L
    return _poly_trim(res)


def _poly_sub(a: List[int], b: List[int]) -> List[int]:
    n = max(len(a), len(b))
    res = [0] * n
    for i in range(len(a)):
        res[i] = (res[i] + a[i]) % ED_L
    for i in range(len(b)):
        res[i] = (res[i] - b[i]) % ED_L
    return _poly_trim(res)


def _poly_mul(a: List[int], b: List[int]) -> List[int]:
    if (len(a) == 1 and a[0] == 0) or (len(b) == 1 and b[0] == 0):
        return [0]
    res = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca:
            for j, cb in enumerate(b):
                if cb:
                    res[i + j] = (res[i + j] + ca * cb) % ED_L
    return _poly_trim(res)


def _poly_divmod(a: List[int], b: List[int]) -> Tuple[List[int], List[int]]:
    a = _poly_trim(a)
    b = _poly_trim(b)
    db = len(b) - 1
    if len(a) - 1 < db:
        return [0], a
    inv_lb = pow(b[-1], -1, ED_L)
    rem = list(a)
    q = [0] * (len(a) - db)
    while len(rem) - 1 >= db and not (len(rem) == 1 and rem[0] == 0):
        deg_diff = len(rem) - 1 - db
        coef = (rem[-1] * inv_lb) % ED_L
        q[deg_diff] = coef
        for i in range(db + 1):
            rem[deg_diff + i] = (rem[deg_diff + i] - coef * b[i]) % ED_L
        rem = _poly_trim(rem)
    return _poly_trim(q), rem


def _poly_mod(a: List[int], m: List[int]) -> List[int]:
    return _poly_divmod(a, m)[1]


def _poly_gcd(a: List[int], b: List[int]) -> List[int]:
    a, b = _poly_trim(a), _poly_trim(b)
    while not (len(b) == 1 and b[0] == 0):
        a, b = b, _poly_mod(a, b)
    if a[-1] != 0:
        inv = pow(a[-1], -1, ED_L)
        a = [(c * inv) % ED_L for c in a]
    return a


def _poly_powmod(base: List[int], exp: int, mod: List[int]) -> List[int]:
    res = [1]
    b = _poly_mod(base, mod)
    e = exp
    while e > 0:
        if e & 1:
            res = _poly_mod(_poly_mul(res, b), mod)
        b = _poly_mod(_poly_mul(b, b), mod)
        e >>= 1
    return res


def find_poly_roots_mod_l(poly: List[int]) -> List[int]:
    """Find all distinct roots in F_L of univariate polynomial poly(x) = sum poly[i]*x^i (deg <= 12)."""
    f = _poly_trim(poly)
    deg = len(f) - 1
    if deg <= 0:
        return []
    inv_lc = pow(f[-1], -1, ED_L)
    f = [(c * inv_lc) % ED_L for c in f]
    if deg == 1:
        return [(-f[0]) % ED_L]

    roots: List[int] = []
    if f[0] == 0:
        roots.append(0)
        while len(f) > 1 and f[0] == 0:
            f = f[1:]
    if len(f) - 1 <= 0:
        return roots
    if len(f) - 1 == 1:
        roots.append((-f[0]) % ED_L)
        return sorted(set(roots))

    # g = gcd(f(x), x^L - x) contains all linear factors over F_L
    x_pow_l = _poly_powmod([0, 1], ED_L, f)
    g = _poly_gcd(f, _poly_sub(x_pow_l, [0, 1]))

    def _split(h: List[int], seed: int = 1):
        dh = len(h) - 1
        if dh == 0:
            return
        if dh == 1:
            roots.append((-h[0]) % ED_L)
            return
        a_shift = seed
        while True:
            # gcd(h(x), (x + a)^((L-1)/2) - 1)
            t = _poly_powmod([a_shift % ED_L, 1], (ED_L - 1) // 2, h)
            d = _poly_gcd(h, _poly_sub(t, [1]))
            dd = len(d) - 1
            if 0 < dd < dh:
                q, _ = _poly_divmod(h, d)
                _split(d, a_shift + 7)
                _split(q, a_shift + 13)
                return
            a_shift += 1

    _split(g, 1)
    return sorted(set(roots))


def _poly_det(mat: List[List[List[int]]]) -> List[int]:
    """Exact determinant of small (<=4x4) matrix of polynomials over F_L."""
    n = len(mat)
    if n == 1:
        return mat[0][0]
    if n == 2:
        return _poly_sub(_poly_mul(mat[0][0], mat[1][1]), _poly_mul(mat[0][1], mat[1][0]))
    res = [0]
    for col in range(n):
        elem = mat[0][col]
        if len(elem) == 1 and elem[0] == 0:
            continue
        sub = [[mat[r][c] for c in range(n) if c != col] for r in range(1, n)]
        term = _poly_mul(elem, _poly_det(sub))
        res = _poly_add(res, term) if (col % 2 == 0) else _poly_sub(res, term)
    return res


# ==============================================================================
# 2. Montgomery Batch Inversion & Fast Point Encoding
# ==============================================================================

def batch_invert_mod_p(vals: List[int]) -> List[int]:
    """Montgomery's trick: invert N elements mod ED_P using 1 modular inverse + 3N muls."""
    n = len(vals)
    if n == 0:
        return []
    pref = [1] * n
    acc = 1
    for i, v in enumerate(vals):
        pref[i] = acc
        acc = (acc * (v if v != 0 else 1)) % ED_P
    inv_all = pow(acc, ED_P - 2, ED_P)
    out = [0] * n
    for i in range(n - 1, -1, -1):
        v = vals[i]
        if v == 0:
            out[i] = 0
        else:
            out[i] = (inv_all * pref[i]) % ED_P
            inv_all = (inv_all * v) % ED_P
    return out


def batch_encode_points(pts: List[Tuple[int, int, int, int]]) -> List[bytes]:
    """Fast batch compression of N extended Edwards points using 1 mod inverse."""
    zs = [pt[2] for pt in pts]
    invs = batch_invert_mod_p(zs)
    out: List[bytes] = []
    for (X, Y, _Z, _T), zinv in zip(pts, invs):
        x = (X * zinv) % ED_P
        y = (Y * zinv) % ED_P
        out.append((y | ((x & 1) << 255)).to_bytes(32, "little"))
    return out


# ==============================================================================
# 3. H8 (Double-Bit Fault), H9 (Key-Bit Fault), N22 (BSGS), N25/N26/N27 (Relations)
# ==============================================================================

_POW2_PTS_CACHE: Optional[Tuple[List[Tuple[Tuple[int, int, int, int], int, str]], Dict[bytes, Tuple[int, str]]]] = None


def _get_pow2_points_and_table():
    global _POW2_PTS_CACHE
    if _POW2_PTS_CACHE is not None:
        return _POW2_PTS_CACHE
    pts_list = []
    tbl: Dict[bytes, Tuple[int, str]] = {}
    P = ed.ED_B
    for b in range(252):
        d_pos = (1 << b) % ED_L
        d_neg = (ED_L - d_pos) % ED_L
        negP = ed.point_neg(P)
        pts_list.append((P, d_pos, f"+2^{b}"))
        pts_list.append((negP, d_neg, f"-2^{b}"))
        P = ed.point_add(P, P)
    encs = batch_encode_points([x[0] for x in pts_list])
    for enc, (_pt, d_val, lbl) in zip(encs, pts_list):
        tbl[enc] = (d_val, lbl)
    _POW2_PTS_CACHE = (pts_list, tbl)
    return _POW2_PTS_CACHE


def check_double_bit_fault_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool], max_adj: int = 35
) -> Optional[Tuple[int, str]]:
    """
    H8: Double-Bit Fault (r_j = r_i +/- 2^b1 +/- 2^b2) via Meet-in-the-Middle + Batch Inversion.
    Checks adjacent pairs (i, i+1) in ~1.5 ms per pair!
    """
    n = data["count"]
    if n < 2:
        return None
    pts_list, tbl = _get_pow2_points_and_table()
    lim = min(n, max_adj + 1)
    dec_pts = []
    for i in range(lim):
        try:
            dec_pts.append(ed.decode_point(bytes.fromhex(data["R_hex_list"][i].zfill(64))))
        except Exception:
            dec_pts.append(None)

    for i in range(lim - 1):
        pi, pj = dec_pts[i], dec_pts[i + 1]
        if pi is None or pj is None:
            continue
        D = ed.point_add(pj, ed.point_neg(pi))
        # Compute D - P1 for all 504 single-bit points P1 using 1 batch inversion!
        cands_pts = [ed.point_add(D, ed.point_neg(p1)) for (p1, _d1, _l1) in pts_list]
        encs = batch_encode_points(cands_pts)
        for enc, (_p1, d1, l1) in zip(encs, pts_list):
            if enc in tbl:
                d2, l2 = tbl[enc]
                delta = (d1 + d2) % ED_L
                dh = (data["h_list"][i + 1] - data["h_list"][i]) % ED_L
                if dh == 0:
                    continue
                a_cand = ((data["S_list"][i + 1] - data["S_list"][i] - delta) * pow(dh, -1, ED_L)) % ED_L
                if verify_fn(a_cand, data, 4):
                    return a_cand, f"H8_DOUBLE_BIT_FAULT({l1}{l2}, rows {i},{i+1})"
    return None


def check_key_bit_fault_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """
    H9: Single-Bit Key Fault (a' = a +/- 2^b) on same-nonce pair (R_i == R_j, h_i != h_j).
    Standard nonce reuse fails because S_j = r + h_j*(a +/- 2^b).
    """
    for i1, i2 in data.get("duplicates", []):
        h1, s1 = data["h_list"][i1], data["S_list"][i1]
        h2, s2 = data["h_list"][i2], data["S_list"][i2]
        dh = (h2 - h1) % ED_L
        if dh == 0:
            continue
        inv_dh = pow(dh, -1, ED_L)
        for b in range(252):
            shift = 1 << b
            for sgn, lbl in ((1, "+"), (-1, "-")):
                # Case A: fault occurred on row i2 -> S2 - S1 = (h2 - h1)*a + sgn*h2*2^b
                a_cand = ((s2 - s1 - sgn * h2 * shift) * inv_dh) % ED_L
                if verify_fn(a_cand, data, 4):
                    return a_cand, f"H9_KEY_BIT_FAULT(a{lbl}2^{b}, rows {i1},{i2})"
                # Case B: fault occurred on row i1 -> S2 - S1 = (h2 - h1)*a - sgn*h1*2^b
                a_cand2 = ((s2 - s1 + sgn * h1 * shift) * inv_dh) % ED_L
                if verify_fn(a_cand2, data, 4):
                    return a_cand2, f"H9_KEY_BIT_FAULT(a{lbl}2^{b}, rows {i1},{i2})"
    return None


def check_point_relations_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool], max_n: int = 120
) -> Optional[Tuple[int, str]]:
    """
    N25/N26/N27: Instant O(1) Edwards Point-Relation Solvers:
      - N25: Negated nonce (R_j == -R_i => r_j == -r_i mod L)
      - N26: Scaled nonce  (R_j == [2]R_i or [3]R_i => r_j == c*r_i mod L)
      - N27: Additive triad (R_k == R_i + R_j => r_k == r_i + r_j mod L)
    """
    n = min(data["count"], max_n)
    if n < 2:
        return None
    R_hex = [h.zfill(64) for h in data["R_hex_list"][:n]]
    hex_to_idx: Dict[str, int] = {}
    for idx, hx in enumerate(R_hex):
        if hx not in hex_to_idx:
            hex_to_idx[hx] = idx

    # Decode points once
    pts = []
    for hx in R_hex:
        try:
            pts.append(ed.decode_point(bytes.fromhex(hx)))
        except Exception:
            pts.append(None)

    S, H = data["S_list"], data["h_list"]

    # N25: R_j == -R_i (same y, flipped sign bit of x -> instant O(1) hex check!)
    for i, hx in enumerate(R_hex):
        b = bytearray.fromhex(hx)
        b[31] ^= 0x80
        neg_hx = bytes(b).hex()
        j = hex_to_idx.get(neg_hx)
        if j is not None and j != i:
            hs = (H[i] + H[j]) % ED_L
            if hs != 0:
                a_cand = ((S[i] + S[j]) * pow(hs, -1, ED_L)) % ED_L
                if verify_fn(a_cand, data, 4):
                    return a_cand, f"N25_NEGATED_NONCE(R_{j}=-R_{i})"

    # N26: R_j == [2]R_i and [3]R_i (using batch inversion!)
    valid_i = [i for i in range(n) if pts[i] is not None]
    dbl_pts = [ed.point_add(pts[i], pts[i]) for i in valid_i]
    dbl_hex = [b.hex() for b in batch_encode_points(dbl_pts)]
    for idx_v, hx2 in enumerate(dbl_hex):
        i = valid_i[idx_v]
        j = hex_to_idx.get(hx2)
        if j is not None and j != i:
            dh = (H[j] - 2 * H[i]) % ED_L
            if dh != 0:
                a_cand = ((S[j] - 2 * S[i]) * pow(dh, -1, ED_L)) % ED_L
                if verify_fn(a_cand, data, 4):
                    return a_cand, f"N26_DOUBLED_NONCE(R_{j}=[2]R_{i})"

    tri_pts = [ed.point_add(dbl_pts[idx_v], pts[valid_i[idx_v]]) for idx_v in range(len(valid_i))]
    tri_hex = [b.hex() for b in batch_encode_points(tri_pts)]
    for idx_v, hx3 in enumerate(tri_hex):
        i = valid_i[idx_v]
        j = hex_to_idx.get(hx3)
        if j is not None and j != i:
            dh = (H[j] - 3 * H[i]) % ED_L
            if dh != 0:
                a_cand = ((S[j] - 3 * S[i]) * pow(dh, -1, ED_L)) % ED_L
                if verify_fn(a_cand, data, 4):
                    return a_cand, f"N26_TRIPLED_NONCE(R_{j}=[3]R_{i})"

    # N27: Additive triad R_k == R_i + R_j (for first 35 points: ~595 sums, 1 batch invert!)
    lim_t = min(len(valid_i), 35)
    pair_ij = []
    sum_pts = []
    for a_idx in range(lim_t):
        i = valid_i[a_idx]
        for b_idx in range(a_idx + 1, lim_t):
            j = valid_i[b_idx]
            pair_ij.append((i, j))
            sum_pts.append(ed.point_add(pts[i], pts[j]))
    if sum_pts:
        sum_hex = [b.hex() for b in batch_encode_points(sum_pts)]
        for (i, j), hxk in zip(pair_ij, sum_hex):
            k = hex_to_idx.get(hxk)
            if k is not None and k != i and k != j:
                dh = (H[k] - H[i] - H[j]) % ED_L
                if dh != 0:
                    a_cand = ((S[k] - S[i] - S[j]) * pow(dh, -1, ED_L)) % ED_L
                    if verify_fn(a_cand, data, 4):
                        return a_cand, f"N27_ADDITIVE_TRIAD(R_{k}=R_{i}+R_{j})"
    return None


_BSGS_CACHE: Optional[Tuple[int, Dict[bytes, int], Tuple[int, int, int, int]]] = None


def _get_bsgs_table(bits: int = 20):
    """Precompute Baby-Step table of size 2^(bits/2) for 20-bit BSGS (~1024 points, ~6 ms)."""
    global _BSGS_CACHE
    if _BSGS_CACHE is not None and _BSGS_CACHE[0] == bits:
        return _BSGS_CACHE
    m = 1 << (bits // 2)
    pts = []
    cur = ed.ED_ID
    for j in range(m):
        pts.append(cur)
        cur = ed.point_add(cur, ed.ED_B)
    encs = batch_encode_points(pts)
    tbl = {enc: j for j, enc in enumerate(encs)}
    giant_neg = ed.point_neg(cur)  # -[m]B
    _BSGS_CACHE = (bits, tbl, giant_neg)
    return _BSGS_CACHE


def check_small_nonce_bsgs_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool], bits: int = 20, max_check: int = 16
) -> Optional[Tuple[int, str]]:
    """
    N22: Baby-Step Giant-Step for small nonces (0 < r_i < 2^20) or small adjacent diffs (|r_{i+1}-r_i| < 2^20).
    """
    n = data["count"]
    if n < 2:
        return None
    _, tbl, giant_neg = _get_bsgs_table(bits)
    m = 1 << (bits // 2)
    lim = min(n, max_check)
    pts = []
    for i in range(lim):
        try:
            pts.append(ed.decode_point(bytes.fromhex(data["R_hex_list"][i].zfill(64))))
        except Exception:
            pts.append(None)

    def _dlog_small(target_pt) -> Optional[int]:
        cur = target_pt
        g_pts = []
        for g in range(m):
            g_pts.append(cur)
            cur = ed.point_add(cur, giant_neg)
        for g, enc in enumerate(batch_encode_points(g_pts)):
            if enc in tbl:
                return g * m + tbl[enc]
        return None

    # 1. Direct small nonce r_i < 2^bits (1-sig recovery!)
    for i in range(lim):
        if pts[i] is None:
            continue
        r_val = _dlog_small(pts[i])
        if r_val is not None and data["h_list"][i] != 0:
            a_cand = ((data["S_list"][i] - r_val) * pow(data["h_list"][i], -1, ED_L)) % ED_L
            if verify_fn(a_cand, data, 4):
                return a_cand, f"N22_BSGS_SMALL_NONCE(r_{i}={r_val})"

    # 2. Small adjacent difference |r_{i+1} - r_i| < 2^bits (first 6 pairs)
    for i in range(min(lim - 1, 6)):
        if pts[i] is None or pts[i + 1] is None:
            continue
        diff_p = ed.point_add(pts[i + 1], ed.point_neg(pts[i]))
        for sgn, pt_test in ((1, diff_p), (-1, ed.point_neg(diff_p))):
            d_val = _dlog_small(pt_test)
            if d_val is not None:
                delta = (sgn * d_val) % ED_L
                dh = (data["h_list"][i + 1] - data["h_list"][i]) % ED_L
                if dh != 0:
                    a_cand = ((data["S_list"][i + 1] - data["S_list"][i] - delta) * pow(dh, -1, ED_L)) % ED_L
                    if verify_fn(a_cand, data, 4):
                        return a_cand, f"N22_BSGS_SMALL_DIFF(r_{i+1}-r_{i}={sgn*d_val})"
    return None


# ==============================================================================
# 4. Algebraic PRNG Solvers (H6, N1, N2, N3, N4, N5, N6, N9, N42)
# ==============================================================================

def check_algebraic_prng_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """
    Unified Algebraic PRNG Solver via Exact Univariate Polynomial Resultants + Cantor-Zassenhaus mod L:
      - N5/N6: Power PRNG (r_{i+1} = r_i^2 or r_i^3 mod L, 2 sigs)
      - N3   : Geometric progression (r_{i+1} = alpha * r_i mod L, 3 sigs)
      - N4   : Quadratic counter drift (r_i = c0 + c1*i + c2*i^2 => Delta^3 r_i == 0, 4 sigs)
      - N1   : Inversive Congruential Generator (r_{i+1} = alpha * r_i^-1 + beta mod L, 4 sigs)
      - N2   : 2nd-order Linear Recurrence / Fibonacci (r_{i+2} = c1*r_{i+1} + c2*r_i + c0, 5 sigs)
      - H6   : Quadratic PRNG (r_{i+1} = alpha*r_i^2 + beta*r_i + gamma mod L, 5 sigs)
      - N9   : Interleaved 2-stream Linear Step (stride=2)
      - N42  : Buffer confusion (r_i = c*h_i + d mod L for small c in {-2,-1,1,2})
    """
    n = data["count"]
    if n < 3:
        return None
    t_l, u_l = data["t_list"], data["u_list"]
    S, H = data["S_list"], data["h_list"]

    def _r_poly(idx: int) -> List[int]:
        return [u_l[idx] % ED_L, t_l[idx] % ED_L]  # r_idx(a) = u + t*a

    def _test_roots(poly: List[int], label: str) -> Optional[Tuple[int, str]]:
        for a_cand in find_poly_roots_mod_l(poly):
            if verify_fn(a_cand, data, 4):
                return a_cand, label
        return None

    # N42: r_i = c*h_i + d (mod L) -> S_i = (a + c)*h_i + d => (S1-S0)/(h1-h0) = a + c
    for i in range(min(n - 1, 10)):
        dh = (H[i + 1] - H[i]) % ED_L
        if dh == 0:
            continue
        slope = ((S[i + 1] - S[i]) * pow(dh, -1, ED_L)) % ED_L
        for c_val in (-2, -1, 1, 2):
            a_cand = (slope - c_val) % ED_L
            if verify_fn(a_cand, data, 4):
                return a_cand, f"N42_BUFFER_CONFUSION(r={c_val}*h+d)"

    # N4: Quadratic counter drift Delta^3 r_i == 0 (4 sigs, O(1))
    for i in range(min(n - 3, 20)):
        num = (S[i + 3] - 3 * S[i + 2] + 3 * S[i + 1] - S[i]) % ED_L
        den = (H[i + 3] - 3 * H[i + 2] + 3 * H[i + 1] - H[i]) % ED_L
        if den != 0:
            a_cand = (num * pow(den, -1, ED_L)) % ED_L
            if verify_fn(a_cand, data, 4):
                return a_cand, f"N4_QUADRATIC_COUNTER_DRIFT(row {i})"

    # N9: Interleaved stride=2 constant linear step (r_{i+4} - 2*r_{i+2} + r_i == 0)
    for i in range(min(n - 4, 20)):
        num = (S[i + 4] - 2 * S[i + 2] + S[i]) % ED_L
        den = (H[i + 4] - 2 * H[i + 2] + H[i]) % ED_L
        if den != 0:
            a_cand = (num * pow(den, -1, ED_L)) % ED_L
            if verify_fn(a_cand, data, 4):
                return a_cand, f"N9_INTERLEAVED_STRIDE2_LINEAR(row {i})"

    # N5 & N6: Power PRNGs r_{i+1} = r_i^2 and r_{i+1} = r_i^3 (2 sigs)
    for i in range(min(n - 1, 10)):
        r0, r1 = _r_poly(i), _r_poly(i + 1)
        r0_sq = _poly_mul(r0, r0)
        res = _test_roots(_poly_sub(r0_sq, r1), f"N5_POWER_SQUARE_PRNG(row {i})")
        if res is not None:
            return res
        r0_cu = _poly_mul(r0_sq, r0)
        res = _test_roots(_poly_sub(r0_cu, r1), f"N6_POWER_CUBE_PRNG(row {i})")
        if res is not None:
            return res

    # N3: Geometric progression r_{i+1} = alpha * r_i (3 sigs: r1^2 - r0*r2 == 0)
    for i in range(min(n - 2, 12)):
        r0, r1, r2 = _r_poly(i), _r_poly(i + 1), _r_poly(i + 2)
        poly = _poly_sub(_poly_mul(r1, r1), _poly_mul(r0, r2))
        res = _test_roots(poly, f"N3_GEOMETRIC_PRNG(row {i})")
        if res is not None:
            return res

    # N1: Inversive Congruential Generator r_{i+1} = alpha * r_i^-1 + beta (4 sigs)
    # Multiply by r_i: r_i * r_{i+1} - beta * r_i - alpha == 0
    # Eliminate (alpha, beta) across i, i+1, i+2 => 3x3 det([r_k*r_{k+1}, r_k, 1]) == 0 (deg <= 3!)
    for i in range(min(n - 3, 8)):
        rs = [_r_poly(i + k) for k in range(4)]
        mat = [
            [_poly_mul(rs[0], rs[1]), rs[0], [1]],
            [_poly_mul(rs[1], rs[2]), rs[1], [1]],
            [_poly_mul(rs[2], rs[3]), rs[2], [1]],
        ]
        res = _test_roots(_poly_det(mat), f"N1_INVERSIVE_ICG_PRNG(row {i})")
        if res is not None:
            return res

    # N2: 2nd-order Linear Recurrence / Fibonacci mod L: r_{k+2} = c1*r_{k+1} + c2*r_k + c0 (6 sigs -> 4x4 det, deg <= 3)
    for i in range(min(n - 5, 6)):
        rs = [_r_poly(i + k) for k in range(6)]
        mat = [
            [rs[2], rs[1], rs[0], [1]],
            [rs[3], rs[2], rs[1], [1]],
            [rs[4], rs[3], rs[2], [1]],
            [rs[5], rs[4], rs[3], [1]],
        ]
        res = _test_roots(_poly_det(mat), f"N2_LINEAR_RECURRENCE_ORD2(row {i})")
        if res is not None:
            return res

    # H6: Quadratic PRNG r_{k+1} = alpha*r_k^2 + beta*r_k + gamma (5 sigs -> 4x4 det, deg <= 4)
    for i in range(min(n - 4, 6)):
        rs = [_r_poly(i + k) for k in range(5)]
        mat = [
            [_poly_mul(rs[0], rs[0]), rs[0], [1], rs[1]],
            [_poly_mul(rs[1], rs[1]), rs[1], [1], rs[2]],
            [_poly_mul(rs[2], rs[2]), rs[2], [1], rs[3]],
            [_poly_mul(rs[3], rs[3]), rs[3], [1], rs[4]],
        ]
        res = _test_roots(_poly_det(mat), f"H6_QUADRATIC_PRNG(row {i})")
        if res is not None:
            return res

    # N10: Mobius fractional-linear PRNG r_{k+1} = (alpha*r_k + beta) / (gamma*r_k + delta) (5 sigs -> 4x4 det, deg <= 4)
    # gamma*r_k*r_{k+1} + delta*r_{k+1} - alpha*r_k - beta == 0
    for i in range(min(n - 4, 6)):
        rs = [_r_poly(i + k) for k in range(5)]
        mat = [
            [_poly_mul(rs[0], rs[1]), rs[1], rs[0], [1]],
            [_poly_mul(rs[1], rs[2]), rs[2], rs[1], [1]],
            [_poly_mul(rs[2], rs[3]), rs[3], rs[2], [1]],
            [_poly_mul(rs[3], rs[4]), rs[4], rs[3], [1]],
        ]
        res = _test_roots(_poly_det(mat), f"N10_MOBIUS_PRNG(row {i})")
        if res is not None:
            return res

    return None


# ==============================================================================
# 5. Implementation Bugs & Structural Diagnostics (H28, N12, N14, N17-N20, N34, N38, N39)
# ==============================================================================

def check_ed25519_impl_bugs(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Tuple[Optional[Tuple[int, str]], List[str]]:
    """
    Audits Ed25519 implementation flaws:
      - N14 : Sign-flip bug (S = r - h*a mod L) via negated nonce reuse check
      - N20 : Zero-prefix bug (r = SHA512(0^32 || msg) mod L -> 1-sig instant recovery!)
      - H28 : Missing pubkey A in challenge (h == SHA512(R || M) % L)
      - N17 : SHA-256 instead of SHA-512 challenge (h == SHA256(R || A || M) % L)
      - N12 : Cofactor-8 bug in R ([8*S]B == R + [8*h]A while [S]B != R + [h]A)
      - N18 : 31-byte truncated challenge h (< 2^248 across all rows)
      - N19 : Big-Endian S encoding
      - N34 : Randomized/hedged Ed25519 vs deterministic RFC 8032 (same msg -> different R)
    """
    warnings: List[str] = []
    n = data["count"]
    if n < 2:
        return None, warnings

    # N18: 31-byte truncated challenge h (prob < 2^(-4*n) for clean)
    if n >= 16 and max(data["h_list"]) < (1 << 248):
        warnings.append("N18_TRUNCATED_31B_CHALLENGE_H")

    # N14: Sign-flip S = r - h*a mod L on duplicate R
    for i1, i2 in data.get("duplicates", []):
        h1, s1 = data["h_list"][i1], data["S_list"][i1]
        h2, s2 = data["h_list"][i2], data["S_list"][i2]
        dh = (h2 - h1) % ED_L
        if dh != 0:
            a_neg = ((s1 - s2) * pow(dh, -1, ED_L)) % ED_L
            # Verify under flipped sign: r_i = S_i + h_i * a_neg
            ok = True
            for k in range(min(n, 4)):
                r_k = (data["S_list"][k] + data["h_list"][k] * a_neg) % ED_L
                if ed.encode_point(ed.point_mul(r_k, ed.ED_B)).hex() != data["R_hex_list"][k]:
                    ok = False
                    break
            if ok:
                return (a_neg, "N14_SIGN_FLIP_BUG(S=r-h*a)"), warnings

    # Checks requiring raw messages / pubkey (if present in data)
    msgs = data.get("msg_list")
    pub_hex = data.get("pubkey_hex")
    if msgs and len(msgs) == n:
        # N34: Same message signed with different R -> randomized/hedged Ed25519
        seen_msg: Dict[bytes, str] = {}
        for i in range(min(n, 500)):
            m_b = msgs[i]
            r_hx = data["R_hex_list"][i]
            if m_b in seen_msg and seen_msg[m_b] != r_hx:
                warnings.append("N34_RANDOMIZED_OR_HEDGED_ED25519(same_msg_diff_R)")
                break
            seen_msg[m_b] = r_hx

        # N20: Zero-prefix bug r = SHA512(0^32 || msg) mod L -> 1-sig instant recovery!
        zero32 = b"\x00" * 32
        for i in range(min(n, 16)):
            r_cand = int.from_bytes(hashlib.sha512(zero32 + msgs[i]).digest(), "little") % ED_L
            if ed.encode_point(ed.point_mul(r_cand, ed.ED_B)).hex() == data["R_hex_list"][i]:
                if data["h_list"][i] != 0:
                    a_cand = ((data["S_list"][i] - r_cand) * pow(data["h_list"][i], -1, ED_L)) % ED_L
                    if verify_fn(a_cand, data, 4):
                        return (a_cand, f"N20_ZERO_PREFIX_BUG(row {i})"), warnings

        # H28 & N17: Challenge hash bugs
        r0 = bytes.fromhex(data["R_hex_list"][0].zfill(64))
        h0 = data["h_list"][0]
        h_no_a = int.from_bytes(hashlib.sha512(r0 + msgs[0]).digest(), "little") % ED_L
        if h0 == h_no_a:
            warnings.append("H28_MISSING_PUBKEY_A_IN_CHALLENGE(H(R||M))")
        if pub_hex:
            pub_b = bytes.fromhex(pub_hex)
            h_sha256 = int.from_bytes(hashlib.sha256(r0 + pub_b + msgs[0]).digest(), "little") % ED_L
            if h0 == h_sha256:
                warnings.append("N17_SHA256_CHALLENGE_INSTEAD_OF_SHA512")

    # N12 & N19: Cofactor-8 bug in R / Big-Endian S (requires pubkey_hex)
    if pub_hex:
        A_pt = ed.decode_point(bytes.fromhex(pub_hex))
        R0_pt = ed.decode_point(bytes.fromhex(data["R_hex_list"][0].zfill(64)))
        if A_pt is not None and R0_pt is not None:
            s0, h0 = data["S_list"][0], data["h_list"][0]
            lhs = ed.point_mul(s0, ed.ED_B)
            rhs = ed.point_add(R0_pt, ed.point_mul(h0, A_pt))
            if ed.encode_point(lhs) != ed.encode_point(rhs):
                # N12: Check [8*S]B == R + [8*h]A
                lhs8 = ed.point_mul((8 * s0) % ED_L, ed.ED_B)
                rhs8 = ed.point_add(R0_pt, ed.point_mul((8 * h0) % ED_L, A_pt))
                if ed.encode_point(lhs8) == ed.encode_point(rhs8):
                    warnings.append("N12_COFACTOR8_R_BUG([8r]B_with_unscaled_S)")
                # N19: Check Big-Endian S
                s0_be = int.from_bytes(s0.to_bytes(32, "little"), "big") % ED_L
                if ed.encode_point(ed.point_mul(s0_be, ed.ED_B)) == ed.encode_point(rhs):
                    warnings.append("N19_BIG_ENDIAN_S_ENCODING")

    return None, warnings


def check_bit_entropy_and_autocorr_ed(data: Dict) -> Dict:
    """
    N38 + N39: Fast O(n) Bitwise Stuck-Bit / Entropy & Lag-1..8 Autocorrelation Audit on R and S.
    Flags stuck bits (always 0 or always 1 across n >= 40 sigs) or |autocorr| > 4.5 / sqrt(n).
    """
    n = data["count"]
    out = {"anomaly": False, "stuck_bits_r": 0, "stuck_bits_s": 0, "max_ac_z": 0.0, "best_lag": 0}
    if n < 40:
        return out
    r_ints = data["R_int_list"]
    s_ints = data["S_list"]
    # N38: Stuck bits (check bits 0..251 of S and 0..254 of R_y)
    or_r = 0
    and_r = (1 << 255) - 1
    or_s = 0
    and_s = (1 << 252) - 1
    for rv, sv in zip(r_ints, s_ints):
        or_r |= rv
        and_r &= rv
        or_s |= sv
        and_s &= sv
    stuck_r = bin((~or_r & ((1 << 255) - 1)) | and_r).count("1")
    stuck_s = bin((~or_s & ((1 << 252) - 1)) | and_s).count("1")
    out["stuck_bits_r"] = stuck_r
    out["stuck_bits_s"] = stuck_s

    # N39: Lag-1..8 autocorrelation on normalized S_i / L
    inv_l = 1.0 / float(ED_L)
    xs = [float(sv) * inv_l - 0.5 for sv in s_ints]
    var = sum(x * x for x in xs)
    if var > 0:
        sqrt_n = math.sqrt(float(n))
        for lag in range(1, min(9, n // 4)):
            cov = sum(xs[i] * xs[i + lag] for i in range(n - lag))
            ac_z = abs(cov / var) * sqrt_n
            if ac_z > out["max_ac_z"]:
                out["max_ac_z"] = ac_z
                out["best_lag"] = lag

    if stuck_r > 0 or stuck_s > 0 or out["max_ac_z"] >= 4.5:
        out["anomaly"] = True
    return out


# ==============================================================================
# 6. H48: Slot / Timestamp Correlated Nonce Solver
# ==============================================================================

def check_slot_correlated_nonce_ed(
    data: Dict, slots: List[int], verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """
    H48: Exact linear slot/timestamp nonce correlation (r_i = c * slot_i + r0 mod L).
    3 signatures with distinct slot deltas eliminate c and solve for a in O(1)!
    """
    n = min(data["count"], len(slots))
    if n < 3:
        return None
    S, H = data["S_list"], data["h_list"]
    for i in range(min(n - 2, 20)):
        ds0 = (slots[i + 1] - slots[i]) % ED_L
        ds1 = (slots[i + 2] - slots[i + 1]) % ED_L
        if ds0 == 0 or ds1 == 0:
            continue
        # (S1 - S0 - (H1 - H0)*a) * ds1 == (S2 - S1 - (H2 - H1)*a) * ds0 (mod L)
        lhs_s = (S[i + 1] - S[i]) * ds1 - (S[i + 2] - S[i + 1]) * ds0
        lhs_h = (H[i + 1] - H[i]) * ds1 - (H[i + 2] - H[i + 1]) * ds0
        lhs_h %= ED_L
        if lhs_h == 0:
            continue
        a_cand = (lhs_s * pow(lhs_h, -1, ED_L)) % ED_L
        if verify_fn(a_cand, data, 4):
            c_est = (((S[i + 1] - H[i + 1] * a_cand) - (S[i] - H[i] * a_cand)) * pow(ds0, -1, ED_L)) % ED_L
            return a_cand, f"H48_SLOT_CORRELATED_NONCE(c=0x{c_est:x})"
    return None


# ==============================================================================
# 7. H32 & N36: Cross-Key Nonce Reuse Graph Solver (Multi-Wallet Batch Audit)
# ==============================================================================

def _gauss_solve_mod_l(A: List[List[int]], b: List[int]) -> Optional[List[int]]:
    """Exact Gaussian elimination over F_L for m equations in k unknowns (m >= k)."""
    m = len(A)
    k = len(A[0])
    M = [row[:] + [b[r] % ED_L] for r, row in enumerate(A)]
    piv_row = 0
    piv_cols: List[int] = []
    for col in range(k):
        sel = None
        for r in range(piv_row, m):
            if M[r][col] % ED_L != 0:
                sel = r
                break
        if sel is None:
            continue
        M[piv_row], M[sel] = M[sel], M[piv_row]
        inv = pow(M[piv_row][col], -1, ED_L)
        M[piv_row] = [(v * inv) % ED_L for v in M[piv_row]]
        for r in range(m):
            if r != piv_row and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [(M[r][c] - fac * M[piv_row][c]) % ED_L for c in range(k + 1)]
        piv_cols.append(col)
        piv_row += 1
        if piv_row == k:
            break
    if len(piv_cols) < k:
        return None
    # Check consistency of extra rows
    for r in range(k, m):
        if M[r][k] % ED_L != 0:
            return None
    return [M[i][k] % ED_L for i in range(k)]


def check_cross_key_reuse_graph(
    datasets: Dict[str, Dict], verify_fn: Callable[[int, Dict, int], bool]
) -> Dict[str, Tuple[int, str]]:
    """
    H32 + N29 + N30 + N36: Generalized Cross-Key Nonce Relation Graph Solver across K wallets.
      - Finds all cross-wallet relations:
          * H32/N36: R_A == R_B     =>  h_A*a_A - h_B*a_B == S_A - S_B   (mod L)
          * N29    : R_B == -R_A    =>  h_A*a_A + h_B*a_B == S_A + S_B   (mod L)
          * N30    : R_B == [2]R_A  =>  2*h_A*a_A - h_B*a_B == 2*S_A - S_B (mod L)
      - Any connected component with >= |V| independent equations is solved simultaneously
        in O(|V|^3) via exact Gaussian elimination mod L!
    """
    # Index R_hex -> list of (wallet_id, row_idx)
    r_index: Dict[str, List[Tuple[str, int]]] = {}
    for wid, data in datasets.items():
        for idx, rhx in enumerate(data["R_hex_list"]):
            r_index.setdefault(rhx.zfill(64), []).append((wid, idx))

    # Each edge: (w0, c0_h, w1, c1_h, rhs, kind) representing c0_h*a_w0 + c1_h*a_w1 == rhs (mod L)
    edges: List[Tuple[str, int, str, int, int, str]] = []
    adj: Dict[str, List[int]] = {}
    seen_edge_keys = set()

    def _add_edge(w0: str, i0: int, w1: str, i1: int, mul0: int, mul1: int, kind: str):
        if w0 == w1:
            return
        ek = (min(w0, w1), max(w0, w1), i0 if w0 < w1 else i1, i1 if w0 < w1 else i0, kind)
        if ek in seen_edge_keys:
            return
        seen_edge_keys.add(ek)
        d0, d1 = datasets[w0], datasets[w1]
        c0 = (mul0 * d0["h_list"][i0]) % ED_L
        c1 = (mul1 * d1["h_list"][i1]) % ED_L
        rhs = (mul0 * d0["S_list"][i0] + mul1 * d1["S_list"][i1]) % ED_L
        eid = len(edges)
        edges.append((w0, c0, w1, c1, rhs, kind))
        adj.setdefault(w0, []).append(eid)
        adj.setdefault(w1, []).append(eid)

    # 1. H32/N36: Exact R_A == R_B
    for rhx, occs in r_index.items():
        if len(occs) >= 2:
            w0, i0 = occs[0]
            for w1, i1 in occs[1:]:
                _add_edge(w0, i0, w1, i1, 1, -1, "EQ")

    # 2. N29: Negated R_B == -R_A (O(1) sign-bit flip lookup!)
    for rhx, occs in r_index.items():
        b = bytearray.fromhex(rhx)
        b[31] ^= 0x80
        neg_hx = bytes(b).hex()
        if neg_hx in r_index and rhx < neg_hx:
            w0, i0 = occs[0]
            for w1, i1 in r_index[neg_hx]:
                _add_edge(w0, i0, w1, i1, 1, 1, "NEG")

    # 3. N30: Doubled R_B == [2]R_A (batch inversion on first 200 unique R per wallet!)
    dbl_meta: List[Tuple[str, int]] = []
    dbl_pts = []
    for wid, data in datasets.items():
        for idx, rhx in enumerate(data["R_hex_list"][:200]):
            try:
                pt = ed.decode_point(bytes.fromhex(rhx.zfill(64)))
            except Exception:
                pt = None
            if pt is not None:
                dbl_meta.append((wid, idx))
                dbl_pts.append(ed.point_add(pt, pt))
    if dbl_pts:
        for (w0, i0), enc2 in zip(dbl_meta, batch_encode_points(dbl_pts)):
            hx2 = enc2.hex()
            if hx2 in r_index:
                for w1, i1 in r_index[hx2]:
                    _add_edge(w0, i0, w1, i1, 2, -1, "DBL")

    if not edges:
        return {}

    # Connected components of wallets
    visited = set()
    recovered: Dict[str, Tuple[int, str]] = {}
    for start_w in list(adj.keys()):
        if start_w in visited:
            continue
        comp_w: List[str] = []
        comp_e = set()
        stack = [start_w]
        visited.add(start_w)
        while stack:
            u = stack.pop()
            comp_w.append(u)
            for eid in adj.get(u, []):
                comp_e.add(eid)
                w0, _, w1, _, _, _ = edges[eid]
                nxt = w1 if w0 == u else w0
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        k = len(comp_w)
        if len(comp_e) < k:
            continue
        w_to_col = {w: idx for idx, w in enumerate(comp_w)}
        A_mat: List[List[int]] = []
        b_vec: List[int] = []
        kinds = set()
        for eid in sorted(comp_e):
            w0, c0, w1, c1, rhs, kind = edges[eid]
            kinds.add(kind)
            row = [0] * k
            row[w_to_col[w0]] = c0
            row[w_to_col[w1]] = c1
            A_mat.append(row)
            b_vec.append(rhs)
        sol = _gauss_solve_mod_l(A_mat, b_vec)
        if sol is not None:
            k_str = "+".join(sorted(kinds))
            for w, a_cand in zip(comp_w, sol):
                if verify_fn(a_cand, datasets[w], 4):
                    tag = "H32_CROSS_KEY_NONCE_REUSE" if (k == 2 and kinds == {"EQ"}) else f"N29_N30_N36_CROSS_KEY_GRAPH_K{k}"
                    recovered[w] = (a_cand, f"{tag}(edges={k_str}, comp={k}, eqs={len(comp_e)})")
    return recovered


# ==============================================================================
# 8. H31 + N49: Closed-Loop Multi-Key OMP Full GPU X-Ray Peeling Solver
# ==============================================================================

def solve_multi_key_omp_peeling_ed(
    t_list: List[int],
    u_list: List[int],
    data: Dict,
    omp_peaks: List[Tuple[int, float, int]],
    xray_batch_fn: Callable,
    n_peel_passes: int = 12,
    C_div: int = 1,
) -> List[Tuple[int, int, int]]:
    """
    H31 + N49: Full 240+ bit GPU X-Ray Peeling (with zero BKZ!) for single-key or
    multi-block/key-rotation Ed25519 datasets!
      - Each peak gives ~20 top bits of one key `a_m`.
      - 12 passes of 2^23 GPU cuFFT peeling extract +20 exact bits per pass -> ~240+ bits!
      - Final <=14 remaining bits are finished in <10 ms by exact Edwards point check!
      - Returns list of (peak_id, a_recovered_mod_L, n_matched_sigs).
    """
    invC = pow(C_div, -1, ED_L) if C_div > 1 else 1
    inv2_20 = pow(1 << 20, -1, ED_L)
    results: List[Tuple[int, int, int]] = []
    seen_keys = set()

    n_tot = len(t_list)
    sample_n = min(data["count"], 60)

    for pk_id, pk_snr, d_init in omp_peaks:
        if pk_snr < 5.0:
            continue
        d_acc = d_init % ED_L
        known_bits = 20
        scale_inv = inv2_20
        for _ in range(n_peel_passes):
            if known_bits >= 244:
                break
            t_cur = [((t * invC) % ED_L * scale_inv) % ED_L for t in t_list]
            u_cur = [(((u + t * d_acc) % ED_L) * invC) % ED_L for t, u in zip(t_list, u_list)]
            res = xray_batch_fn([("PEEL", t_cur, u_cur, 24, 1, 20)])["PEEL"]
            snr = res["h_snrs"].get(1, 0.0)
            sub_bin = res["sub_bins"].get(1, 0.0)
            if snr < 4.8:
                break
            frac = sub_bin / float(1 << 23)
            if frac > 0.5:
                frac -= 1.0
            d_step = int(round(frac * float(ED_L))) >> known_bits
            d_acc = (d_acc + d_step) % ED_L
            known_bits += 20
            scale_inv = (scale_inv * inv2_20) % ED_L

        if known_bits < 236:
            continue
        # Finish remaining <=16 bits via fast incremental Edwards step on matching row
        rem_radius = min(1 << max(4, 253 - known_bits), 16384)
        found_a = None
        probe_rows = list(range(0, min(data["count"], 8)))
        if n_tot > 16:
            probe_rows += [n_tot // 2, n_tot - 1]
        for probe_row in probe_rows:
            s_i, h_i, r_hx = data["S_list"][probe_row], data["h_list"][probe_row], data["R_hex_list"][probe_row]
            r_base = (s_i - h_i * d_acc) % ED_L
            step_pt = ed.point_mul((-h_i) % ED_L, ed.ED_B)
            step_neg = ed.point_neg(step_pt)
            base_pt = ed.point_mul(r_base, ed.ED_B)
            if ed.encode_point(base_pt).hex() == r_hx:
                found_a = d_acc % ED_L
                break
            cur_p = base_pt
            cur_n = base_pt
            chunk = 256
            for off0 in range(1, rem_radius + 1, chunk):
                sz = min(chunk, rem_radius - off0 + 1)
                pts_chk = []
                offs_chk = []
                for k in range(sz):
                    cur_p = ed.point_add(cur_p, step_pt)
                    cur_n = ed.point_add(cur_n, step_neg)
                    pts_chk.append(cur_p)
                    offs_chk.append(off0 + k)
                    pts_chk.append(cur_n)
                    offs_chk.append(-(off0 + k))
                encs = batch_encode_points(pts_chk)
                for enc, delta in zip(encs, offs_chk):
                    if enc.hex() == r_hx:
                        cand = (d_acc + delta) % ED_L
                        hits = 0
                        step_s = max(1, data["count"] // sample_n)
                        for row_k in range(0, data["count"], step_s):
                            rk = (data["S_list"][row_k] - data["h_list"][row_k] * cand) % ED_L
                            if ed.encode_point(ed.point_mul(rk, ed.ED_B)).hex() == data["R_hex_list"][row_k]:
                                hits += 1
                                if hits >= 2:
                                    break
                        if hits >= 2:
                            found_a = cand
                            break
                if found_a is not None:
                    break
            if found_a is not None:
                break

        if found_a is not None and found_a not in seen_keys:
            seen_keys.add(found_a)
            matched = 0
            step_s = max(1, data["count"] // sample_n)
            for row_k in range(0, data["count"], step_s):
                rk = (data["S_list"][row_k] - data["h_list"][row_k] * found_a) % ED_L
                if ed.encode_point(ed.point_mul(rk, ed.ED_B)).hex() == data["R_hex_list"][row_k]:
                    matched += 1
            results.append((pk_id, found_a, matched))
    return results


# ==============================================================================
# 9. N23 (Output S Bit-Fault), N24 (Arbitrary Byte-Fault Nibble MitM),
#    and N43/N44 (Sliding-Window Haar Wavelet + CUSUM Local RNG Burst Detector)
# ==============================================================================

def check_output_s_bit_fault_ed(data: Dict, max_check: int = 32) -> List[str]:
    """
    N23: Detect single-bit flip in output scalar S_i (S_i' = S_i +/- 2^b).
    Requires pubkey_hex. Checks [S_i]B - (R_i + [h_i]A) in { [+/- 2^b]B }.
    """
    pub_hex = data.get("pubkey_hex")
    if not pub_hex:
        return []
    A_pt = ed.decode_point(bytes.fromhex(pub_hex))
    if A_pt is None:
        return []
    _, pow2_tbl = _get_pow2_points_and_table()
    hits: List[str] = []
    lim = min(data["count"], max_check)
    for i in range(lim):
        R_pt = ed.decode_point(bytes.fromhex(data["R_hex_list"][i].zfill(64)))
        if R_pt is None:
            continue
        lhs = ed.point_mul(data["S_list"][i], ed.ED_B)
        rhs = ed.point_add(R_pt, ed.point_mul(data["h_list"][i], A_pt))
        if ed.encode_point(lhs) != ed.encode_point(rhs):
            diff = ed.point_add(lhs, ed.point_neg(rhs))
            enc = ed.encode_point(diff)
            if enc in pow2_tbl:
                _, lbl = pow2_tbl[enc]
                hits.append(f"N23_OUTPUT_S_BIT_FAULT(row={i}, delta={lbl})")
    return hits


_NIBBLE_MITM_CACHE: Optional[Tuple[List[Tuple[Tuple[int, int, int, int], int, int, int]], Dict[bytes, Tuple[int, int, int]]]] = None


def _get_nibble_mitm_tables():
    """
    Precompute Nibble Meet-in-the-Middle tables for N24 Arbitrary 1-Byte Fault:
      r_j - r_i = +/- (hi*16 + lo) * 2^(8*k), k in 0..30, hi in 0..15, lo in 0..15.
    hi_list: 31 * 31 = 961 points (+/- hi * 16 * 2^(8k), plus 0)
    lo_tbl : 31 * 31 = 961 entries (+/- lo * 2^(8k), plus 0)
    """
    global _NIBBLE_MITM_CACHE
    if _NIBBLE_MITM_CACHE is not None:
        return _NIBBLE_MITM_CACHE
    hi_list = []
    lo_pts = []
    lo_meta = []
    # Base point B_k = [2^(8*k)]B for k = 0..30
    B_k = ed.ED_B
    for k in range(31):
        shift_k = 1 << (8 * k)
        # lo in 0..15
        cur_lo = ed.ED_ID
        for lo in range(16):
            if lo == 0:
                lo_pts.append(ed.ED_ID)
                lo_meta.append((0, k, 0))
            else:
                d_val = (lo * shift_k) % ED_L
                lo_pts.append(cur_lo)
                lo_meta.append((d_val, k, lo))
                lo_pts.append(ed.point_neg(cur_lo))
                lo_meta.append(((ED_L - d_val) % ED_L, k, -lo))
            cur_lo = ed.point_add(cur_lo, B_k)
        # hi in 1..15 (step = [16 * 2^(8*k)]B = cur_lo right after loop!)
        step_hi = cur_lo
        cur_hi = step_hi
        for hi in range(1, 16):
            d_hi = (hi * 16 * shift_k) % ED_L
            hi_list.append((cur_hi, d_hi, k, hi))
            hi_list.append((ed.point_neg(cur_hi), (ED_L - d_hi) % ED_L, k, -hi))
            cur_hi = ed.point_add(cur_hi, step_hi)
        # Advance B_k by 2^8 = 256 -> step_hi * 16 = cur_hi!
        B_k = cur_hi
    lo_encs = batch_encode_points(lo_pts)
    lo_tbl: Dict[bytes, Tuple[int, int, int]] = {}
    for enc, meta in zip(lo_encs, lo_meta):
        if enc not in lo_tbl:
            lo_tbl[enc] = meta
    _NIBBLE_MITM_CACHE = (hi_list, lo_tbl)
    return _NIBBLE_MITM_CACHE


def check_byte_fault_nibble_mitm_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool], max_adj: int = 20
) -> Optional[Tuple[int, str]]:
    """
    N24: Arbitrary 1-Byte Fault (r_j = r_i +/- v * 2^(8*k) for ANY v in 1..255, k in 0..30).
    Uses Nibble MitM (hi*16 + lo) + 1 Montgomery batch inversion per adjacent pair (~4 ms/pair)!
    """
    n = data["count"]
    if n < 2:
        return None
    hi_list, lo_tbl = _get_nibble_mitm_tables()
    lim = min(n, max_adj + 1)
    pts = []
    for i in range(lim):
        try:
            pts.append(ed.decode_point(bytes.fromhex(data["R_hex_list"][i].zfill(64))))
        except Exception:
            pts.append(None)

    for i in range(lim - 1):
        pi, pj = pts[i], pts[i + 1]
        if pi is None or pj is None:
            continue
        D = ed.point_add(pj, ed.point_neg(pi))
        # Check pure low-nibble fault first (hi == 0)
        enc_d = ed.encode_point(D)
        if enc_d in lo_tbl:
            d_lo, k_lo, lo_v = lo_tbl[enc_d]
            if d_lo != 0:
                dh = (data["h_list"][i + 1] - data["h_list"][i]) % ED_L
                if dh != 0:
                    a_cand = ((data["S_list"][i + 1] - data["S_list"][i] - d_lo) * pow(dh, -1, ED_L)) % ED_L
                    if verify_fn(a_cand, data, 4):
                        return a_cand, f"N24_BYTE_FAULT(byte={k_lo}, delta={lo_v:+d}, rows {i},{i+1})"
        # Check D - P_hi in lo_tbl with same byte index k_hi == k_lo (or lo == 0)
        cands_pts = [ed.point_add(D, ed.point_neg(p_hi)) for (p_hi, _d, _k, _h) in hi_list]
        for enc, (_p_hi, d_hi, k_hi, hi_v) in zip(batch_encode_points(cands_pts), hi_list):
            if enc in lo_tbl:
                d_lo, k_lo, lo_v = lo_tbl[enc]
                if lo_v != 0 and k_lo != k_hi:
                    continue
                delta = (d_hi + d_lo) % ED_L
                dh = (data["h_list"][i + 1] - data["h_list"][i]) % ED_L
                if dh == 0:
                    continue
                a_cand = ((data["S_list"][i + 1] - data["S_list"][i] - delta) * pow(dh, -1, ED_L)) % ED_L
                if verify_fn(a_cand, data, 4):
                    byte_val = hi_v * 16 + lo_v
                    return a_cand, f"N24_BYTE_FAULT(byte={k_hi}, delta={byte_val:+d}, rows {i},{i+1})"
    return None


def scan_local_burst_and_changepoint_ed(
    t_list: List[int],
    u_list: List[int],
    xray_batch_fn: Callable,
    win_size: int = 80,
    snr_thresh: float = 5.4,
) -> Dict:
    """
    N43 + N44: Sliding-Window GPU X-Ray + Haar Wavelet Contrast + CUSUM Change-Point Detector.
    Detects localized RNG failure bursts (e.g., 70-100 bad sigs hidden inside 1,000+ clean sigs!)
    in ONE batched `--multi` GPU call and returns the exact burst slice `[w0:w1]` + `d_approx`!
    """
    n = len(t_list)
    out = {
        "burst_found": False,
        "best_window": (0, n),
        "best_snr": 0.0,
        "d_approx": 0,
        "max_haar_contrast": 0.0,
        "cusum_peak_idx": -1,
        "window_snrs": [],
    }
    if n < win_size + 40:
        return out

    step = max(20, min(win_size // 4, (n - win_size) // 16))
    starts = list(range(0, n - win_size + 1, step))
    if starts[-1] != n - win_size:
        starts.append(n - win_size)

    probes = []
    meta = {}
    for wi, st in enumerate(starts):
        tag = f"BURST_W{wi}"
        wt, wu = t_list[st : st + win_size], u_list[st : st + win_size]
        probes.append((tag, wt, wu, 16, 1, 20, 1, min(75, win_size)))
        meta[tag] = (wi, st, st + win_size)

    res_map = xray_batch_fn(probes)
    snrs = [0.0] * len(starts)
    best_snr = 0.0
    best_win = (0, n)
    best_sub = 0.0
    for tag, (wi, st, en) in meta.items():
        r = res_map.get(tag, {})
        s1 = max(r.get("h_snrs", {}).get(1, 0.0), r.get("dmf_snr", 0.0))
        snrs[wi] = s1
        if s1 > best_snr:
            best_snr = s1
            best_win = (st, en)
            best_sub = r.get("sub_bins", {}).get(1, 0.0) if r.get("h_snrs", {}).get(1, 0.0) >= r.get("dmf_snr", 0.0) else r.get("dmf_sub", 0.0)

    # N43: Haar wavelet contrast |Z[w+1] - Z[w]|
    max_haar = max((abs(snrs[i + 1] - snrs[i]) for i in range(len(snrs) - 1)), default=0.0)

    # N44: CUSUM change-point accumulation above clean baseline (mu0 = 4.2)
    cusum = 0.0
    max_cusum = 0.0
    cp_idx = -1
    for i, sv in enumerate(snrs):
        cusum = max(0.0, cusum + (sv - 4.2))
        if cusum > max_cusum:
            max_cusum = cusum
            cp_idx = i

    out["window_snrs"] = [(starts[i], starts[i] + win_size, snrs[i]) for i in range(len(starts))]
    out["best_snr"] = best_snr
    out["best_window"] = best_win
    out["max_haar_contrast"] = max_haar
    out["cusum_peak_idx"] = cp_idx
    if best_snr >= snr_thresh:
        out["burst_found"] = True
        out["d_approx"] = int(round((best_sub / float(1 << 23)) * float(ED_L))) % ED_L
    return out


# ==============================================================================
# 10. N8 (Periodic Ring-Pool P=3..32), N28 (Duplicate S), N40 (ASCII-Digit Nonce),
#     and N46 (Heteroscedastic Weighted HNP Lattice)
# ==============================================================================

def check_periodic_ring_pool_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool], max_period: int = 32
) -> Optional[Tuple[int, str]]:
    """
    N8: Periodic / Ring-Buffer Multi-Stream Counter (r_{i+2P} - 2*r_{i+P} + r_i == 0 mod L)
    for arbitrary period P in 3..max_period! Solves in O(1) per period (~1 ms total).
    """
    n = data["count"]
    S, H = data["S_list"], data["h_list"]
    for P in range(3, min(max_period + 1, (n - 1) // 2 + 1)):
        for i in range(min(n - 2 * P, 8)):
            num = (S[i + 2 * P] - 2 * S[i + P] + S[i]) % ED_L
            den = (H[i + 2 * P] - 2 * H[i + P] + H[i]) % ED_L
            if den != 0:
                a_cand = (num * pow(den, -1, ED_L)) % ED_L
                if verify_fn(a_cand, data, 4):
                    return a_cand, f"N8_PERIODIC_RING_COUNTER(P={P}, row={i})"
    return None


def check_duplicate_s_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Tuple[Optional[Tuple[int, str]], List[str]]:
    """
    N28: Detect repeated S_i == S_j across distinct R_i != R_j.
    Checks if r_i - r_j = +/- 2^b (single-bit fault) or |r_i - r_j| < 2^20 (BSGS) on that pair,
    and emits a structural warning even if the diff is large (clean prob ~ n^2 / 2^253).
    """
    seen_s: Dict[int, int] = {}
    warns: List[str] = []
    _, pow2_tbl = _get_pow2_points_and_table()
    for j, sv in enumerate(data["S_list"]):
        if sv in seen_s:
            i = seen_s[sv]
            if data["R_hex_list"][i] != data["R_hex_list"][j]:
                warns.append(f"N28_DUPLICATE_S_COLLISION(rows {i},{j})")
                # Check if R_i - R_j is a single-bit fault!
                pi = ed.decode_point(bytes.fromhex(data["R_hex_list"][i].zfill(64)))
                pj = ed.decode_point(bytes.fromhex(data["R_hex_list"][j].zfill(64)))
                if pi is not None and pj is not None:
                    diff_pt = ed.point_add(pi, ed.point_neg(pj))
                    enc = ed.encode_point(diff_pt)
                    if enc in pow2_tbl:
                        delta, lbl = pow2_tbl[enc]
                        dh = (data["h_list"][j] - data["h_list"][i]) % ED_L
                        if dh != 0:
                            a_cand = (delta * pow(dh, -1, ED_L)) % ED_L
                            if verify_fn(a_cand, data, 4):
                                return (a_cand, f"N28_DUPLICATE_S_BIT_FAULT({lbl}, rows {i},{j})"), warns
        else:
            seen_s[sv] = j
    return None, warns


def solve_ascii_digit_nonce_ed(
    t_list: List[int],
    u_list: List[int],
    data: Dict,
    xray_batch_fn: Callable,
    verify_fn: Callable[[int, Dict, int], bool],
) -> Optional[Tuple[int, str]]:
    """
    N40: ASCII-Digit Encoded Nonce Detector & Solver (`r = int.from_bytes(32_ascii_digits, 'little') % L`).
    Since L = 2^252 + c (c < 2^125), every shift 2^(4 + 8k) mod L (k = 0..7) places ASCII byte
    (30 - k) ('0'..'9' = 0x30..0x39, width 4.825 bits!) at the top of [0, L)!
    Uses 8-shift Horne 1986 coherent stack on GPU (nails ~24 exact top bits!) + 2-shift joint BKZ-24!
    """
    from fpylll import BKZ, IntegerMatrix, LLL

    n = len(t_list)
    if n < 60:
        return None
    center_ascii = int((52.7 / 256.0) * ED_L)
    probes = []
    for k in range(8):
        mul = 1 << (4 + 8 * k)
        probes.append((
            f"N40_SH_{k}",
            [(t * mul) % ED_L for t in t_list],
            [((u * mul) - center_ascii) % ED_L for u in u_list],
            48, 1, 28, 1, min(115, n),
        ))
    res = xray_batch_fn(probes, horne_prefixes=["N40_SH_"])
    h_rec = res.get("_HORNE_N40_SH_", {})
    h_snr = h_rec.get("snr", 0.0)
    if h_snr < 2.65:  # 8-window Horne clean floor is ~1.9
        return None
    d_approx = int(round((h_rec.get("sub_bin", 0.0) / float(1 << 23)) * float(ED_L))) % ED_L

    # 2-shift joint shifted BKZ-24 (shifts 2^4 & 2^12 on 32 sigs => 64 eqs x 4.825b = 309b vs ~232b remaining!)
    n_s = min(n, 32)
    eq_t: List[int] = []
    eq_u: List[int] = []
    for sh_b in (4, 12):
        mul = 1 << sh_b
        for i in range(n_s):
            ts = (t_list[i] * mul) % ED_L
            us = ((u_list[i] * mul) - center_ascii + ts * d_approx) % ED_L
            eq_t.append(ts)
            eq_u.append(us)
    m_use = len(eq_t)
    W_d = 1 << 18
    B_bound = int((10.0 / 256.0) * ED_L)
    S_e = max(16, int(ED_L // max(1, B_bound)))
    dim = m_use + 2
    M = IntegerMatrix(dim, dim)
    for i in range(m_use):
        M[i, i] = ED_L * S_e
        M[m_use, i] = eq_t[i] * S_e
        M[m_use + 1, i] = eq_u[i] * S_e
    M[m_use, m_use] = W_d
    W_t = ED_L // 2
    M[m_use + 1, m_use + 1] = W_t
    LLL.reduction(M)
    BKZ.reduction(M, BKZ.Param(block_size=24, max_loops=2, float_type="ld"))
    hit = bdd_predicate_search_ed(M, m_use, W_d, W_t, d_approx, data, verify_fn, mode="shifted")
    if hit is not None:
        return hit, f"N40_ASCII_DIGIT_NONCE(Horne8_SNR={h_snr:.2f})"
    return None


def solve_heteroscedastic_hnp_ed(
    t_list: List[int],
    u_list: List[int],
    leak_bits: List[int],
    data: Dict,
    verify_fn: Callable[[int, Dict, int], bool],
    block_size: int = 24,
) -> Optional[Tuple[int, str]]:
    """
    N46: Heteroscedastic Weighted HNP Lattice Solver for Variable Per-Signature Leak `leak_bits[i]`.
    Each signature i has individual diagonal weight S_i = 2^(leak_bits[i]) and center c_i = L / 2^(leak_bits[i]+1),
    maximizing total lattice determinant 2^(sum(leak_bits)) when leaks vary (e.g. 4..14 bits per sig).
    """
    from fpylll import BKZ, IntegerMatrix, LLL

    n = min(len(t_list), len(u_list), len(leak_bits))
    if n < 12:
        return None
    # Sort signatures by descending leak_bits to maximize information density
    order = sorted(range(n), key=lambda i: leak_bits[i], reverse=True)
    sel = []
    acc_bits = 0
    for idx in order:
        if leak_bits[idx] <= 0:
            continue
        sel.append(idx)
        acc_bits += leak_bits[idx]
        if acc_bits >= 285 and len(sel) >= 16:
            break
    if acc_bits < 252 or len(sel) < 12:
        return None

    m = len(sel)
    dim = m + 2
    M = IntegerMatrix(dim, dim)
    for r_idx, si in enumerate(sel):
        lb = leak_bits[si]
        B_i = ED_L >> lb
        c_i = B_i >> 1
        S_i = 1 << lb
        M[r_idx, r_idx] = ED_L * S_i
        M[m, r_idx] = t_list[si] * S_i
        M[m + 1, r_idx] = ((u_list[si] - c_i) % ED_L) * S_i
    M[m, m] = 1
    W_t = ED_L // 2
    M[m + 1, m + 1] = W_t
    LLL.reduction(M)
    BKZ.reduction(M, BKZ.Param(block_size=block_size, max_loops=2, float_type="ld"))
    hit = bdd_predicate_search_ed(M, m, 1, W_t, 0, data, verify_fn, mode="unclamped")
    if hit is not None:
        return hit, f"N46_HETEROSCEDASTIC_HNP(m={m}, sum_bits={acc_bits})"
    return None


# ==============================================================================
# 11. Albrecht-Heninger (EUROCRYPT 2021) BDD-with-Predicate &
#     Breitner-Heninger (2019) Fast LLL Pre-Filter (4..24 signatures)
# ==============================================================================

def bdd_predicate_search_ed(
    M,
    m_eq: int,
    W_d: int,
    W_t: int,
    d_approx: int,
    data: Dict,
    verify_fn: Callable[[int, Dict, int], bool],
    mode: str = "shifted",
    max_enum: int = 256,
    enable_enum: bool = True,
) -> Optional[int]:
    """
    Albrecht-Heninger (EUROCRYPT 2021) Bounded Distance Decoding with Cryptographic Predicate:
    Extracts candidate secret scalars from a reduced Kannan lattice basis M (dim = m_eq + 2)
    even when the target vector is NOT the shortest vector (breaking the Lattice Barrier!):
      1. Direct basis rows M[r] with |M[r, m_eq+1]| == W_t
      2. Pairwise short-vector combinations v_i +/- v_j (top 14 rows)
      3. Bounded fpylll.Enumeration over the shortest sub-basis (up to `max_enum` short vectors)
         filtered by |w| == W_t and verified by exact Edwards predicate [r_i]B == R_i!
    """
    CLAMP_CENTER = (1 << 254) + (1 << 253)
    dim = M.nrows
    checked_cands = set()

    def _check_wd(comb_w: int, comb_d: int) -> Optional[int]:
        if abs(comb_w) != W_t:
            return None
        sgn = 1 if comb_w > 0 else -1
        d_delta = sgn * (comb_d // W_d)
        if mode == "clamped":
            a_cand = (CLAMP_CENTER + 8 * d_delta) % ED_L
        else:
            a_cand = (d_approx + d_delta) % ED_L
        if a_cand in checked_cands or a_cand == 0:
            return None
        checked_cands.add(a_cand)
        if verify_fn(a_cand, data, 4):
            return a_cand
        return None

    # Level 1: Direct basis rows
    for r in range(dim):
        hit = _check_wd(int(M[r, m_eq + 1]), int(M[r, m_eq]))
        if hit is not None:
            return hit

    # Level 2: Pairwise combinations v_i +/- v_j among top 14 rows
    top_r = min(14, dim)
    row_w = [int(M[r, m_eq + 1]) for r in range(top_r)]
    row_d = [int(M[r, m_eq]) for r in range(top_r)]
    for i in range(top_r):
        for j in range(i + 1, top_r):
            for cw, cd in ((row_w[i] + row_w[j], row_d[i] + row_d[j]), (row_w[i] - row_w[j], row_d[i] - row_d[j])):
                hit = _check_wd(cw, cd)
                if hit is not None:
                    return hit

    # Level 3: Albrecht-Heninger BDD-with-Predicate via fpylll.Enumeration on top sub-basis
    if not enable_enum or dim < 4:
        return None
    try:
        from fpylll import Enumeration, EvaluatorStrategy, GSO

        gso = GSO.Mat(M, float_type="ld")
        gso.update_gso()
        # Enumerate on the shortest sub-basis (up to 22 vectors) with bounded radius (~1.5x expected target norm^2)
        enum_dim = min(dim, 22)
        target_norm2 = (m_eq / 12.0 + 2.5) * (float(W_t) ** 2)
        r00 = float(gso.get_r(0, 0))
        max_dist = min(target_norm2 * 1.6, r00 * 3.2) if r00 > 0 else target_norm2
        if max_dist <= 0:
            return None
        enum = Enumeration(gso, nr_solutions=max_enum, strategy=EvaluatorStrategy.BEST_N_SOLUTIONS)
        sols = enum.enumerate(0, enum_dim, max_dist, 0)
        for _dist, coeffs in sols:
            cw = 0
            cd = 0
            for idx_c, c_val in enumerate(coeffs):
                ci = int(round(c_val))
                if ci != 0:
                    cw += ci * int(M[idx_c, m_eq + 1])
                    cd += ci * int(M[idx_c, m_eq])
            hit = _check_wd(cw, cd)
            if hit is not None:
                return hit
    except Exception:
        pass
    return None


def check_breitner_heninger_fast_lll_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """
    Breitner-Heninger (2019) 'Biased Nonce Sense' Fast LLL + BDD-with-Predicate Pre-Filter:
    Runs in <15 ms BEFORE heavy GPU X-Ray and works even on tiny files (4 <= n < 60)!
    Recovers keys with large MSB leaks (128b, 96b, 64b, 48b, 32b, 24b, 16b) from as few as 4-20 sigs!
    """
    from fpylll import IntegerMatrix, LLL

    n = data["count"]
    if n < 4:
        return None
    t_l, u_l = data["t_list"], data["u_list"]
    CLAMP_CENTER = (1 << 254) + (1 << 253)

    for bits in (128, 96, 64, 48, 32, 24, 16):
        m_need = max(4, int(math.ceil(252.0 / float(bits))) + 2)
        if n < m_need:
            continue
        m_use = min(n, m_need + 2)
        B_bound = ED_L >> bits
        center = B_bound >> 1
        S_e = max(16, int(ED_L // max(1, B_bound)))
        W_t = ED_L // 2

        for mode, W_d in (("clamped", 2), ("unclamped", 1)):
            dim = m_use + 2
            M = IntegerMatrix(dim, dim)
            for i in range(m_use):
                if mode == "clamped":
                    t_eff = (8 * t_l[i]) % ED_L
                    u_eff = (u_l[i] + t_l[i] * CLAMP_CENTER) % ED_L
                else:
                    t_eff = t_l[i]
                    u_eff = u_l[i]
                M[i, i] = ED_L * S_e
                M[m_use, i] = t_eff * S_e
                M[m_use + 1, i] = ((u_eff - center) % ED_L) * S_e
            M[m_use, m_use] = W_d
            M[m_use + 1, m_use + 1] = W_t
            LLL.reduction(M)
            hit = bdd_predicate_search_ed(
                M, m_use, W_d, W_t, 0, data, verify_fn,
                mode=mode, max_enum=128, enable_enum=(m_use <= 22),
            )
            if hit is not None:
                return hit, f"BREITNER_HENINGER_FAST_LLL_MSB_{bits}b(m={m_use}, {mode})"
            # X59: Exact HKZ reduction (BKZ with block_size=dim) for small dimensions dim <= 16 (~15 ms)
            if dim <= 16:
                from fpylll import BKZ
                BKZ.reduction(M, BKZ.Param(block_size=dim, max_loops=1, float_type="ld"))
                hit = bdd_predicate_search_ed(
                    M, m_use, W_d, W_t, 0, data, verify_fn,
                    mode=mode, max_enum=128, enable_enum=True,
                )
                if hit is not None:
                    return hit, f"X59_HKZ_EXACT_SVP_MSB_{bits}b(m={m_use}, {mode})"
    return None


# ==============================================================================
# 12. X63 (Even/Odd Split-Half Spectral Cross-Coherence)
# ==============================================================================

def check_x63_even_odd_coherence_ed(
    t_list: List[int],
    u_list: List[int],
    xray_batch_fn: Callable,
    bin_tol: int = 128,
) -> Dict:
    """
    X63: Even/Odd Split-Half Spectral Cross-Coherence for Grey-Zone Confirmation!
    Splits signatures into independent even [0::2] and odd [1::2] halves and runs ONE batched
    `--multi` GPU X-Ray call. If both halves peak at the SAME bin (within +/- bin_tol out of 2^23,
    random coincidence probability = 2*bin_tol / 2^23 ~= 3e-5!), confirms a TRUE key leak
    even when single-pass SNR sits in the grey zone (4.2..5.4)!
    """
    n = len(t_list)
    out = {
        "coherent": False,
        "even_snr": 0.0,
        "odd_snr": 0.0,
        "bin_diff": 1 << 23,
        "d_approx": 0,
    }
    if n < 130:
        return out
    te, ue = t_list[0::2], u_list[0::2]
    to, uo = t_list[1::2], u_list[1::2]
    m_half = min(110, len(te), len(to))
    res = xray_batch_fn([
        ("X63_EVEN", te, ue, 32, 1, 20, 1, m_half),
        ("X63_ODD", to, uo, 32, 1, 20, 1, m_half),
    ])
    re_r, ro_r = res.get("X63_EVEN", {}), res.get("X63_ODD", {})
    se = max(re_r.get("h_snrs", {}).get(1, 0.0), re_r.get("dmf_snr", 0.0))
    so = max(ro_r.get("h_snrs", {}).get(1, 0.0), ro_r.get("dmf_snr", 0.0))
    be = re_r.get("sub_bins", {}).get(1, 0.0)
    bo = ro_r.get("sub_bins", {}).get(1, 0.0)
    fft_n = float(1 << 23)
    diff = abs(be - bo)
    diff = min(diff, fft_n - diff)
    out["even_snr"] = se
    out["odd_snr"] = so
    out["bin_diff"] = diff
    if se >= 4.0 and so >= 4.0 and diff <= float(bin_tol):
        out["coherent"] = True
        # Circular mean of the two sub-bins
        avg_b = (be + bo) * 0.5 if abs(be - bo) < fft_n * 0.5 else (((be + bo + fft_n) * 0.5) % fft_n)
        out["d_approx"] = int(round((avg_b / fft_n) * float(ED_L))) % ED_L
    return out


def check_cross_window_bin_stacking_ed(
    t_list: List[int],
    u_list: List[int],
    xray_batch_fn: Callable,
    n_windows: int = 6,
    bin_tol: int = 96,
    min_win_snr: float = 3.5,
    min_agree: int = 3,
) -> Dict:
    """
    X64: Cross-Window Coherent Bin-Stacking (RAW + Intra-Window DIFF) across K non-overlapping windows!
    Detects weak stationary leaks (below single-pass 5.4 sigma) AND drifting-center leaks
    (different unknown nonce center c_m per window, eliminated by intra-window differences).
    False positive probability for >=3 windows agreeing within +/-96 bins out of 2^23:
      C(6,3) * (192 / 2^23)^2 ~= 1.05e-8 (effectively 0 FP on clean RFC 8032 signatures).
    """
    n = len(t_list)
    out = {
        "coherent": False,
        "mode": "",
        "agree_count": 0,
        "n_windows": 0,
        "mean_snr": 0.0,
        "combined_snr": 0.0,
        "d_approx": 0,
        "windows_used": [],
    }
    if n < 320:
        return out
    k_win = max(4, min(n_windows, n // 80))
    win_len = n // k_win
    out["n_windows"] = k_win

    probes = []
    for wi in range(k_win):
        st = wi * win_len
        en = st + win_len
        wt, wu = t_list[st:en], u_list[st:en]
        m_w = min(90, max(75, len(wt) - 4))
        probes.append((f"CW_RAW_{wi}", wt, wu, 20, 1, 20, 1, m_w))
        dt = [(wt[j + 1] - wt[j]) % ED_L for j in range(len(wt) - 1)]
        du = [(wu[j + 1] - wu[j]) % ED_L for j in range(len(wu) - 1)]
        probes.append((f"CW_DIFF_{wi}", dt, du, 20, 1, 20, 1, min(90, max(75, len(dt) - 4))))

    rmap = xray_batch_fn(probes)
    fft_n = float(1 << 23)

    best_hit = None
    for mode in ("RAW", "DIFF"):
        pts = []  # (win_idx, snr, sub_bin)
        for wi in range(k_win):
            r = rmap.get(f"CW_{mode}_{wi}", {})
            sh1 = float(r.get("h_snrs", {}).get(1, 0.0))
            sdmf = float(r.get("dmf_snr", 0.0))
            if sh1 >= sdmf:
                snr_w = sh1
                bin_w = float(r.get("sub_bins", {}).get(1, 0.0))
            else:
                snr_w = sdmf
                bin_w = float(r.get("dmf_sub", 0.0))
            if snr_w >= min_win_snr:
                pts.append((wi, snr_w, bin_w))

        # Find largest cluster of windows agreeing within +/- bin_tol (mod 2^23)
        for i in range(len(pts)):
            b0 = pts[i][2]
            cluster = []
            for wi, sw, bw in pts:
                diff = abs(bw - b0)
                if min(diff, fft_n - diff) <= float(bin_tol):
                    cluster.append((wi, sw, bw))
            if len(cluster) >= min_agree:
                comb = math.sqrt(sum(sw * sw for _, sw, _ in cluster))
                mean_s = sum(sw for _, sw, _ in cluster) / float(len(cluster))
                # Circular mean of cluster sub-bins weighted by SNR
                sx = sum(sw * math.cos(2.0 * math.pi * bw / fft_n) for _, sw, bw in cluster)
                sy = sum(sw * math.sin(2.0 * math.pi * bw / fft_n) for _, sw, bw in cluster)
                ang = math.atan2(sy, sx)
                if ang < 0.0:
                    ang += 2.0 * math.pi
                avg_b = (ang / (2.0 * math.pi)) * fft_n
                d_ap = int(round((avg_b / fft_n) * float(ED_L))) % ED_L
                cand = (len(cluster), comb, mode, mean_s, d_ap, [wi for wi, _, _ in cluster])
                if best_hit is None or (cand[0], cand[1]) > (best_hit[0], best_hit[1]):
                    best_hit = cand

    if best_hit is not None:
        agree_c, comb, mode, mean_s, d_ap, w_used = best_hit
        out.update({
            "coherent": True,
            "mode": mode,
            "agree_count": agree_c,
            "mean_snr": mean_s,
            "combined_snr": comb,
            "d_approx": d_ap,
            "windows_used": w_used,
        })
    return out
