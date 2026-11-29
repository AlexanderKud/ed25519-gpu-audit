#!/usr/bin/env python3
"""
ed25519_x100_solvers.py — Zero-Knowledge Solvers & Detectors for Ed25519 Hypotheses X1-X100.

Implements 28+ new mathematically verified solvers & statistical detectors:
  - X11/X12/X16/X17/X18/X19/X20: 3rd-order recurrence, cubic LCG, sequential inverse r_{i+1}=r_i^-1,
                                  sum-of-squares, product, midpoint, affine-chained S_{i-1} PRNGs
  - X4/X21/X22/X23/X26/X27/X28/X29/X30: Double-skip R_i=[2]R_j+B, difference triad R_k=R_i-R_j,
                                  [4]R_i/[8]R_i, decimal 10^k & time-constant offsets, R=+/-A, R=+/-B, R=A+/-B
  - X31/X32/X33/X34/X35: Chained nonce from previous h_{i-1}, R_{y,i-1}, S_{i-1}; secretless SHA512/SHA256(A or M)
  - X70/X71/X78/X79/X80: Bandt-Pompe Permutation Entropy, zlib compressibility, KS-test, diff-GCD, 64b half-collision
  - X93/X94/X95/X97/X98/X100: Zero key, small unclamped/clamped key BSGS, zero-S alert, balanced-sum pool, RFC 8032 test keys
"""

import hashlib
import math
import os
import sys
import zlib
from typing import Callable, Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed
import ed25519_advanced_hypotheses as adv

ED_L = ed.ED_L

# RFC 8032 Section 7.1 official test vector seeds -> clamped scalars (X100)
_RFC8032_TEST_SEEDS = [
    bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60"),
    bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb"),
    bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7"),
    b"\x00" * 32,
    b"\x01" * 32,
    b"\xff" * 32,
]

_RFC8032_KEY_CACHE: Optional[Dict[str, Tuple[int, str]]] = None
_DEC_TIME_TBL_CACHE: Optional[Dict[bytes, Tuple[int, str]]] = None
_WNAF4_TBL_CACHE: Optional[Dict[bytes, Tuple[int, str]]] = None


def _get_wnaf4_fault_table() -> Dict[bytes, Tuple[int, str]]:
    """
    X5 + X8: Precompute 4-bit wNAF Add-Skip / Sign-Flip table (+/- d * 2^b for d in {3,5,7,9,11,13,15}, b in 0..247).
    3,472 Edwards points generated via fast doublings + 1 Montgomery batch inversion (~25 ms once, O(1) lookup!).
    """
    global _WNAF4_TBL_CACHE
    if _WNAF4_TBL_CACHE is not None:
        return _WNAF4_TBL_CACHE
    pts = []
    meta = []
    for d in (3, 5, 7, 9, 11, 13, 15):
        P = ed.point_mul(d, ed.ED_B)
        for b in range(248):
            val = (d << b) % ED_L
            pts.append(P)
            meta.append((val, f"+{d}*2^{b}"))
            pts.append(ed.point_neg(P))
            meta.append(((ED_L - val) % ED_L, f"-{d}*2^{b}"))
            P = ed.point_add(P, P)
    tbl: Dict[bytes, Tuple[int, str]] = {}
    for enc, m in zip(adv.batch_encode_points(pts), meta):
        if enc not in tbl:
            tbl[enc] = m
    _WNAF4_TBL_CACHE = tbl
    return tbl


def _get_rfc8032_key_dict() -> Dict[str, Tuple[int, str]]:
    global _RFC8032_KEY_CACHE
    if _RFC8032_KEY_CACHE is not None:
        return _RFC8032_KEY_CACHE
    tbl: Dict[str, Tuple[int, str]] = {}
    for idx, sd in enumerate(_RFC8032_TEST_SEEDS):
        h = hashlib.sha512(sd).digest()
        a_cl = ed.clamp_scalar(int.from_bytes(h[:32], "little"))
        a_mod = a_cl % ED_L
        pub = ed.scalar_to_pubkey_hex(a_mod)
        tbl[pub] = (a_mod, f"X100_KNOWN_TEST_VECTOR_KEY(#{idx})")
    _RFC8032_KEY_CACHE = tbl
    return tbl


def _get_decimal_and_time_offset_table() -> Dict[bytes, Tuple[int, str]]:
    """Precompute Edwards points for +/- 10^k (k=1..18) and time constants (+/- 60, 3600, 86400)."""
    global _DEC_TIME_TBL_CACHE
    if _DEC_TIME_TBL_CACHE is not None:
        return _DEC_TIME_TBL_CACHE
    vals: List[Tuple[int, str]] = [(10**k, f"10^{k}") for k in range(1, 19)]
    vals += [(60, "60s"), (3600, "3600s"), (86400, "86400s"), (604800, "7d")]
    pts = []
    meta = []
    for v, lbl in vals:
        P = ed.point_mul(v % ED_L, ed.ED_B)
        pts.append(P)
        meta.append((v % ED_L, f"+{lbl}"))
        pts.append(ed.point_neg(P))
        meta.append(((ED_L - (v % ED_L)) % ED_L, f"-{lbl}"))
    tbl: Dict[bytes, Tuple[int, str]] = {}
    for enc, m in zip(adv.batch_encode_points(pts), meta):
        tbl[enc] = m
    _DEC_TIME_TBL_CACHE = tbl
    return tbl


# ==============================================================================
# 1. X11, X12, X16, X17, X18, X19, X20: Extended Algebraic PRNGs mod L
# ==============================================================================

def check_x100_algebraic_prngs_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Optional[Tuple[int, str]]:
    """
    Extended Algebraic PRNG Solvers over F_L:
      - X19: Midpoint recurrence   r_{i+2} = (r_{i+1} + r_i) / 2 (3 sigs, O(1))
      - X16: Sequential inverse    r_{i+1} = r_i^-1              (2 sigs, deg 2)
      - X17: Sum of squares        r_{i+2} = r_{i+1}^2 + r_i^2   (3 sigs, deg 2)
      - X18: Product of prev two   r_{i+2} = r_{i+1} * r_i       (3 sigs, deg 2)
      - X20: Chained affine S_{i-1} r_i = alpha*S_{i-1} + beta   (3 sigs, O(1) linear!)
      - X12: Cubic LCG             r_{i+1} = alpha*r_i^3 + beta  (4 sigs, 3x3 poly det)
      - X11: 3rd-order recurrence  r_{i+3} = c1*r_{i+2}+c2*r_{i+1}+c3*r_i (7 sigs, 4x4 poly det)
    """
    n = data["count"]
    if n < 2:
        return None
    t_l, u_l = data["t_list"], data["u_list"]
    S, H = data["S_list"], data["h_list"]

    def _r_poly(idx: int) -> List[int]:
        return [u_l[idx] % ED_L, t_l[idx] % ED_L]

    def _test_roots(poly: List[int], label: str) -> Optional[Tuple[int, str]]:
        for a_cand in adv.find_poly_roots_mod_l(poly):
            if verify_fn(a_cand, data, 4):
                return a_cand, label
        return None

    # X19: r_{i+2} = (r_{i+1} + r_i)/2 => 2*r_{i+2} - r_{i+1} - r_i == 0
    for i in range(min(n - 2, 16)):
        num = (2 * S[i + 2] - S[i + 1] - S[i]) % ED_L
        den = (2 * H[i + 2] - H[i + 1] - H[i]) % ED_L
        if den != 0:
            a_cand = (num * pow(den, -1, ED_L)) % ED_L
            if verify_fn(a_cand, data, 4):
                return a_cand, f"X19_MIDPOINT_RECURRENCE(row {i})"

    # Y51 & Y52: Higher-order polynomial counter drift deg d=3,4,5 (Delta^(d+1) r_i == 0, O(1)!)
    for deg, coeffs_bin in (
        (3, (1, -4, 6, -4, 1)),
        (4, (1, -5, 10, -10, 5, -1)),
        (5, (1, -6, 15, -20, 15, -6, 1)),
    ):
        need = deg + 2
        for i in range(min(n - need + 1, 10)):
            num = sum(c * S[i + j] for j, c in enumerate(coeffs_bin)) % ED_L
            den = sum(c * H[i + j] for j, c in enumerate(coeffs_bin)) % ED_L
            if den != 0:
                a_cand = (num * pow(den, -1, ED_L)) % ED_L
                if verify_fn(a_cand, data, 4):
                    tag = "Y51_CUBIC_COUNTER_DRIFT" if deg == 3 else f"Y52_POLY_DEG{deg}_COUNTER_DRIFT"
                    return a_cand, f"{tag}(row {i})"

    # X15: Shift-Lehmer PRNG r_{i+1} = 2^k * r_i + beta (mod L) for k in 1..64 (3 sigs, O(1))
    for i in range(min(n - 2, 2)):
        ds10, ds21 = (S[i + 1] - S[i]) % ED_L, (S[i + 2] - S[i + 1]) % ED_L
        dh10, dh21 = (H[i + 1] - H[i]) % ED_L, (H[i + 2] - H[i + 1]) % ED_L
        for k_sh in range(1, 65):
            p2 = 1 << k_sh
            den = (dh21 - p2 * dh10) % ED_L
            if den != 0:
                a_cand = ((ds21 - p2 * ds10) * pow(den, -1, ED_L)) % ED_L
                if verify_fn(a_cand, data, 4):
                    return a_cand, f"X15_SHIFT_LEHMER_PRNG(k={k_sh}, row {i})"

    # X13: Shifted square PRNG r_{i+1} = (r_i + c)^2 (3 sigs -> deg <= 4 poly + Cantor-Zassenhaus)
    for i in range(min(n - 2, 6)):
        r0, r1, r2 = _r_poly(i), _r_poly(i + 1), _r_poly(i + 2)
        dr = adv._poly_sub(r1, r0)
        lhs = adv._poly_mul([4], adv._poly_mul(adv._poly_mul(dr, dr), r1))
        # inner = r2 - r1^2 - r1 + 2*r0*r1 - r0^2
        inner = adv._poly_sub(r2, adv._poly_mul(r1, r1))
        inner = adv._poly_sub(inner, r1)
        inner = adv._poly_add(inner, adv._poly_mul([2], adv._poly_mul(r0, r1)))
        inner = adv._poly_sub(inner, adv._poly_mul(r0, r0))
        rhs = adv._poly_mul(inner, inner)
        res = _test_roots(adv._poly_sub(lhs, rhs), f"X13_SHIFTED_SQUARE_PRNG(row {i})")
        if res is not None:
            return res

    # X20: r_i = alpha*S_{i-1} + beta (mod L) => (r2-r1)*(S1-S0) == (r3-r2)*(S2-S1) (linear in a!)
    for i in range(min(n - 3, 12)):
        ds0 = (S[i + 1] - S[i]) % ED_L
        ds1 = (S[i + 2] - S[i + 1]) % ED_L
        if ds0 == 0 or ds1 == 0:
            continue
        # (S2 - S1 - (H2 - H1)*a)*ds1 == (S3 - S2 - (H3 - H2)*a)*ds0
        lhs_s = (S[i + 2] - S[i + 1]) * ds1 - (S[i + 3] - S[i + 2]) * ds0
        lhs_h = ((H[i + 2] - H[i + 1]) * ds1 - (H[i + 3] - H[i + 2]) * ds0) % ED_L
        if lhs_h != 0:
            a_cand = (lhs_s * pow(lhs_h, -1, ED_L)) % ED_L
            if verify_fn(a_cand, data, 4):
                return a_cand, f"X20_CHAINED_AFFINE_S(row {i})"

    # X16: r_i * r_{i+1} == 1 (mod L) (2 sigs)
    for i in range(min(n - 1, 10)):
        poly = adv._poly_sub(adv._poly_mul(_r_poly(i), _r_poly(i + 1)), [1])
        res = _test_roots(poly, f"X16_SEQUENTIAL_INVERSE_NONCE(row {i})")
        if res is not None:
            return res

    # X17 & X18: r_{i+2} = r_{i+1}^2 + r_i^2 and r_{i+2} = r_{i+1} * r_i (3 sigs)
    for i in range(min(n - 2, 10)):
        r0, r1, r2 = _r_poly(i), _r_poly(i + 1), _r_poly(i + 2)
        p_sq = adv._poly_sub(adv._poly_add(adv._poly_mul(r1, r1), adv._poly_mul(r0, r0)), r2)
        res = _test_roots(p_sq, f"X17_SUM_OF_SQUARES_PRNG(row {i})")
        if res is not None:
            return res
        p_pr = adv._poly_sub(adv._poly_mul(r1, r0), r2)
        res = _test_roots(p_pr, f"X18_PRODUCT_PRNG(row {i})")
        if res is not None:
            return res

    # X12: Cubic LCG r_{i+1} = alpha*r_i^3 + beta (4 sigs -> 3x3 poly det([r_k^3, 1, r_{k+1}]), deg <= 4)
    for i in range(min(n - 3, 6)):
        rs = [_r_poly(i + k) for k in range(4)]
        cubes = [adv._poly_mul(adv._poly_mul(r, r), r) for r in rs[:3]]
        mat = [
            [cubes[0], [1], rs[1]],
            [cubes[1], [1], rs[2]],
            [cubes[2], [1], rs[3]],
        ]
        res = _test_roots(adv._poly_det(mat), f"X12_CUBIC_LCG_PRNG(row {i})")
        if res is not None:
            return res

    # X11: Homogeneous 3rd-order linear recurrence r_{k+3} = c1*r_{k+2} + c2*r_{k+1} + c3*r_k (7 sigs -> 4x4 det, deg <= 4)
    for i in range(min(n - 6, 4)):
        rs = [_r_poly(i + k) for k in range(7)]
        mat = [
            [rs[3], rs[2], rs[1], rs[0]],
            [rs[4], rs[3], rs[2], rs[1]],
            [rs[5], rs[4], rs[3], rs[2]],
            [rs[6], rs[5], rs[4], rs[3]],
        ]
        res = _test_roots(adv._poly_det(mat), f"X11_LINEAR_RECURRENCE_ORD3(row {i})")
        if res is not None:
            return res

    # X14: Quadratic-Inversive PRNG r_{i+1} = alpha * r_i^-2 + beta (mod L) (4 sigs -> 3x3 det, deg <= 5)
    for i in range(min(n - 3, 4)):
        rs = [_r_poly(i + k) for k in range(4)]
        sq = [adv._poly_mul(r, r) for r in rs[:3]]
        mat = [
            [adv._poly_mul(sq[0], rs[1]), sq[0], [1]],
            [adv._poly_mul(sq[1], rs[2]), sq[1], [1]],
            [adv._poly_mul(sq[2], rs[3]), sq[2], [1]],
        ]
        res = _test_roots(adv._poly_det(mat), f"X14_QUADRATIC_INVERSIVE_PRNG(row {i})")
        if res is not None:
            return res

    return None


# ==============================================================================
# 2. X4, X21-X35, X93-X98, X100: Direct 1-Sig, Point-Relation & Key-Weakness Solvers
# ==============================================================================

def check_x100_direct_and_point_solvers_ed(
    data: Dict, verify_fn: Callable[[int, Dict, int], bool]
) -> Tuple[Optional[Tuple[int, str]], List[str]]:
    """
    Fast O(1) / Batch-Inversion X1-X100 Solvers:
      - X93 : Zero private key a == 0 mod L (S_i == r_i => [S_i]B == R_i)
      - X97 : Zero S_i == 0 structural warning
      - X98 : Balanced nonce pool (sum(r_i) == 0 mod L => sum(S_i) == sum(h_i)*a)
      - X100: RFC 8032 / known test-vector key lookup
      - X28/X29/X30: R_i == +/-A, R_i == +/-B, R_i == A +/- B (1-sig recovery!)
      - X31/X32/X33: Chained nonce r_i == h_{i-1}, R_{y,i-1}, S_{i-1} (1-sig recovery!)
      - X34/X35: Secretless hash nonce r_i == SHA512/SHA256(A) or SHA512/SHA256(M_i) (1-sig recovery!)
      - X4/X21/X22/X23/X26/X27: Double-skip [2]R_j+B, diff triad R_k=R_i-R_j, [4]R_i/[8]R_i, 10^k & time offsets
      - X94/X95: Weak small key a < 2^20 or clamped a = 2^254 + 8*k (k < 2^20) via BSGS on A!
    """
    warns: List[str] = []
    n = data["count"]
    if n < 2:
        return None, warns
    S, H = data["S_list"], data["h_list"]
    R_hex = [rh.zfill(64) for rh in data["R_hex_list"]]
    pub_hex = data.get("pubkey_hex")

    # X97: Zero scalar S_i == 0
    if any(sv == 0 for sv in S):
        warns.append("X97_ZERO_SCALAR_S_DETECTED")

    # X40: Duplicate challenge h_i == h_j across distinct R_i != R_j
    seen_h: Dict[int, int] = {}
    for j, hv in enumerate(H):
        if hv in seen_h:
            i0 = seen_h[hv]
            if R_hex[i0] != R_hex[j]:
                warns.append(f"X40_DUPLICATE_CHALLENGE_H(rows {i0},{j})")
                break
        else:
            seen_h[hv] = j

    # Y44: Order-2 torsion shift R_j = R_i + T_2 (y_j == p - y_i => r_j == r_i mod L despite R_j != R_i!)
    mask255 = (1 << 255) - 1
    y_to_idx: Dict[int, int] = {}
    for j, r_iv in enumerate(data["R_int_list"]):
        yj = r_iv & mask255
        comp_y = (ed.ED_P - yj) % ed.ED_P
        if comp_y in y_to_idx:
            i0 = y_to_idx[comp_y]
            dh = (H[i0] - H[j]) % ED_L
            if dh != 0:
                a_c = ((S[i0] - S[j]) * pow(dh, -1, ED_L)) % ED_L
                if verify_fn(a_c, data, 4):
                    return (a_c, f"Y44_TORSION2_SHIFTED_NONCE_REUSE(rows {i0},{j})"), warns
        if yj not in y_to_idx:
            y_to_idx[yj] = j

    # X93: Zero key a == 0 mod L -> [S_0]B == R_0 and [S_1]B == R_1
    if ed.encode_point(ed.point_mul(S[0], ed.ED_B)).hex() == R_hex[0]:
        if ed.encode_point(ed.point_mul(S[1], ed.ED_B)).hex() == R_hex[1]:
            return (0, "X93_ZERO_PRIVATE_KEY(a=0)"), warns

    # X98: Balanced nonce pool sum(r_i) == 0 mod L
    sum_h = sum(H) % ED_L
    if sum_h != 0:
        a_bal = (sum(S) * pow(sum_h, -1, ED_L)) % ED_L
        if verify_fn(a_bal, data, 4):
            return (a_bal, f"X98_BALANCED_SUM_NONCE_POOL(n={n})"), warns

    # X100: RFC 8032 known test vector keys
    if pub_hex:
        known_tbl = _get_rfc8032_key_dict()
        if pub_hex.lower() in known_tbl:
            a_k, lbl_k = known_tbl[pub_hex.lower()]
            if verify_fn(a_k, data, 4):
                return (a_k, lbl_k), warns

    # X29: R_i == B or -B (r_i == +/- 1 -> 1-sig recovery!)
    b_pos_hx = ed.encode_point(ed.ED_B).hex()
    b_neg_hx = ed.encode_point(ed.point_neg(ed.ED_B)).hex()
    for i in range(min(n, 64)):
        if R_hex[i] == b_pos_hx and H[i] != 0:
            a_c = ((S[i] - 1) * pow(H[i], -1, ED_L)) % ED_L
            if verify_fn(a_c, data, 4):
                return (a_c, f"X29_BASEPOINT_NONCE_R=B(row {i})"), warns
        elif R_hex[i] == b_neg_hx and H[i] != 0:
            a_c = ((S[i] + 1) * pow(H[i], -1, ED_L)) % ED_L
            if verify_fn(a_c, data, 4):
                return (a_c, f"X29_BASEPOINT_NONCE_R=-B(row {i})"), warns

    # X28 & X30: R_i == +/- A, R_i == A +/- B (1-sig recovery when pubkey_hex is known!)
    if pub_hex:
        A_pt = ed.decode_point(bytes.fromhex(pub_hex))
        if A_pt is not None:
            a_pos_hx = pub_hex.lower()
            a_neg_hx = ed.encode_point(ed.point_neg(A_pt)).hex()
            apb_hx = ed.encode_point(ed.point_add(A_pt, ed.ED_B)).hex()
            amb_hx = ed.encode_point(ed.point_add(A_pt, ed.point_neg(ed.ED_B))).hex()
            for i in range(min(n, 64)):
                rh = R_hex[i]
                if rh == a_pos_hx and (H[i] + 1) % ED_L != 0:
                    a_c = (S[i] * pow((H[i] + 1) % ED_L, -1, ED_L)) % ED_L
                    if verify_fn(a_c, data, 4):
                        return (a_c, f"X28_NONCE_EQUALS_KEY_R=A(row {i})"), warns
                elif rh == a_neg_hx and (H[i] - 1) % ED_L != 0:
                    a_c = (S[i] * pow((H[i] - 1) % ED_L, -1, ED_L)) % ED_L
                    if verify_fn(a_c, data, 4):
                        return (a_c, f"X28_NONCE_EQUALS_NEG_KEY_R=-A(row {i})"), warns
                elif rh == apb_hx and (H[i] + 1) % ED_L != 0:
                    a_c = ((S[i] - 1) * pow((H[i] + 1) % ED_L, -1, ED_L)) % ED_L
                    if verify_fn(a_c, data, 4):
                        return (a_c, f"X30_NONCE_R=A+B(row {i})"), warns
                elif rh == amb_hx and (H[i] + 1) % ED_L != 0:
                    a_c = ((S[i] + 1) * pow((H[i] + 1) % ED_L, -1, ED_L)) % ED_L
                    if verify_fn(a_c, data, 4):
                        return (a_c, f"X30_NONCE_R=A-B(row {i})"), warns

    # X31 / X32 / X33: Chained nonce from previous h_{i-1}, R_{y,i-1}, S_{i-1} (check first 12 transitions)
    for i in range(1, min(n, 13)):
        if H[i] == 0:
            continue
        inv_hi = pow(H[i], -1, ED_L)
        r_prev_y = data["R_int_list"][i - 1] % ED_L
        for r_guess, lbl in (
            (S[i - 1] % ED_L, f"X33_NONCE_FROM_PREV_S(row {i})"),
            (H[i - 1] % ED_L, f"X31_NONCE_FROM_PREV_H(row {i})"),
            (r_prev_y, f"X32_NONCE_FROM_PREV_RY(row {i})"),
        ):
            a_c = ((S[i] - r_guess) * inv_hi) % ED_L
            if verify_fn(a_c, data, 4):
                return (a_c, lbl), warns

    # X34, X35, X36, X37, X39: Secretless hash nonces, BLAKE2b/SHA256 zero-prefix & challenge order/endianness bugs
    if pub_hex:
        pub_b = bytes.fromhex(pub_hex)
        # Y96: Pubkey subgroup / torsion audit ([8]A != O and [L]A == O)
        A_sub = ed.decode_point(pub_b)
        if A_sub is not None:
            is_low8_a, has_t8_a = ed.point_has_torsion8(A_sub)
            if is_low8_a:
                warns.append("Y96_LOW_ORDER_PUBKEY_A_IN_E8")
            elif has_t8_a:
                warns.append("Y96_PUBKEY_A_HAS_TORSION8")
        for h_fn, h_name in ((hashlib.sha512, "SHA512"), (hashlib.sha256, "SHA256")):
            r_g = int.from_bytes(h_fn(pub_b).digest(), "little") % ED_L
            if ed.encode_point(ed.point_mul(r_g, ed.ED_B)).hex() == R_hex[0] and H[0] != 0:
                a_c = ((S[0] - r_g) * pow(H[0], -1, ED_L)) % ED_L
                if verify_fn(a_c, data, 4):
                    return (a_c, f"X34_SECRETLESS_{h_name}_PUBKEY_NONCE"), warns

    msgs = data.get("msg_list")
    if msgs and len(msgs) == n:
        zero32 = b"\x00" * 32
        for i in range(min(n, 8)):
            if H[i] == 0:
                continue
            for r_g, lbl_h in (
                (int.from_bytes(hashlib.sha512(msgs[i]).digest(), "little") % ED_L, f"X35_SECRETLESS_SHA512_MSG_NONCE(row {i})"),
                (int.from_bytes(hashlib.sha256(msgs[i]).digest(), "little") % ED_L, f"X35_SECRETLESS_SHA256_MSG_NONCE(row {i})"),
                (int.from_bytes(hashlib.blake2b(zero32 + msgs[i]).digest(), "little") % ED_L, f"X36_BLAKE2B_ZERO_PREFIX_NONCE(row {i})"),
                (int.from_bytes(hashlib.sha256(zero32 + msgs[i]).digest(), "little") % ED_L, f"X36_SHA256_ZERO_PREFIX_NONCE(row {i})"),
            ):
                if ed.encode_point(ed.point_mul(r_g, ed.ED_B)).hex() == R_hex[i]:
                    a_c = ((S[i] - r_g) * pow(H[i], -1, ED_L)) % ED_L
                    if verify_fn(a_c, data, 4):
                        return (a_c, lbl_h), warns
        # X37 & X39: Wrong challenge argument order H(M||R||A) / H(A||R||M) or Big-Endian h
        if pub_hex:
            r0_b = bytes.fromhex(R_hex[0])
            a0_b = bytes.fromhex(pub_hex)
            m0_b = msgs[0]
            if H[0] == int.from_bytes(hashlib.sha512(m0_b + r0_b + a0_b).digest(), "little") % ED_L:
                warns.append("X37_CHALLENGE_ORDER_BUG(H(M||R||A))")
            elif H[0] == int.from_bytes(hashlib.sha512(a0_b + r0_b + m0_b).digest(), "little") % ED_L:
                warns.append("X37_CHALLENGE_ORDER_BUG(H(A||R||M))")
            if H[0] == int.from_bytes(hashlib.sha512(r0_b + a0_b + m0_b).digest(), "big") % ED_L:
                warns.append("X39_BIG_ENDIAN_CHALLENGE_H")

    # X4/X21 ([2]R_j + B), X23 ([4]R_i, [8]R_i), X22 (R_k = R_i - R_j), X26/X27 (10^k & time offsets)
    lim = min(n, 80)
    hex_to_idx: Dict[str, int] = {}
    for idx in range(lim):
        if R_hex[idx] not in hex_to_idx:
            hex_to_idx[R_hex[idx]] = idx
    pts = []
    for idx in range(lim):
        try:
            pts.append(ed.decode_point(bytes.fromhex(R_hex[idx])))
        except Exception:
            pts.append(None)
    valid_i = [i for i in range(lim) if pts[i] is not None]

    if valid_i:
        # X4/X21: R_i = [2]R_j + B (double-skip fault!)
        dbl_pts = [ed.point_add(pts[i], pts[i]) for i in valid_i]
        dbl_p1 = [ed.point_add(p, ed.ED_B) for p in dbl_pts]
        for idx_v, enc in enumerate(adv.batch_encode_points(dbl_p1)):
            j = valid_i[idx_v]
            i_hit = hex_to_idx.get(enc.hex())
            if i_hit is not None and i_hit != j:
                dh = (H[i_hit] - 2 * H[j]) % ED_L
                if dh != 0:
                    a_c = ((S[i_hit] - 2 * S[j] - 1) * pow(dh, -1, ED_L)) % ED_L
                    if verify_fn(a_c, data, 4):
                        return (a_c, f"X4_X21_DOUBLE_SKIP_FAULT(R_{i_hit}=[2]R_{j}+B)"), warns

        # X23: [4]R_i and [8]R_i
        quad_pts = [ed.point_add(p, p) for p in dbl_pts]
        for idx_v, enc in enumerate(adv.batch_encode_points(quad_pts)):
            i = valid_i[idx_v]
            j_hit = hex_to_idx.get(enc.hex())
            if j_hit is not None and j_hit != i:
                dh = (H[j_hit] - 4 * H[i]) % ED_L
                if dh != 0:
                    a_c = ((S[j_hit] - 4 * S[i]) * pow(dh, -1, ED_L)) % ED_L
                    if verify_fn(a_c, data, 4):
                        return (a_c, f"X23_QUADRUPLED_NONCE(R_{j_hit}=[4]R_{i})"), warns

        oct_pts = [ed.point_add(p, p) for p in quad_pts]
        oct_encs = adv.batch_encode_points(oct_pts)
        # Y45: General E[8] torsion-shifted nonce reuse ([8]R_i == [8]R_j with R_i != R_j => r_i == r_j mod L!)
        seen_oct: Dict[bytes, int] = {}
        for idx_v, enc in enumerate(oct_encs):
            i = valid_i[idx_v]
            if enc in seen_oct:
                i0 = seen_oct[enc]
                if R_hex[i0] != R_hex[i]:
                    dh = (H[i0] - H[i]) % ED_L
                    if dh != 0:
                        a_c = ((S[i0] - S[i]) * pow(dh, -1, ED_L)) % ED_L
                        # Verify on independent non-torsion rows (since row i or i0 carries torsion T_8!)
                        ok_cnt = 0
                        for rk_idx in range(n):
                            if rk_idx in (i0, i):
                                continue
                            rk = (S[rk_idx] - H[rk_idx] * a_c) % ED_L
                            if ed.encode_point(ed.point_mul(rk, ed.ED_B)).hex() == R_hex[rk_idx]:
                                ok_cnt += 1
                                if ok_cnt >= 3:
                                    return (a_c, f"Y45_TORSION8_COSET_NONCE_REUSE(rows {i0},{i})"), warns
            else:
                seen_oct[enc] = i
            j_hit = hex_to_idx.get(enc.hex())
            if j_hit is not None and j_hit != i:
                dh = (H[j_hit] - 8 * H[i]) % ED_L
                if dh != 0:
                    a_c = ((S[j_hit] - 8 * S[i]) * pow(dh, -1, ED_L)) % ED_L
                    if verify_fn(a_c, data, 4):
                        return (a_c, f"X23_OCTUPLED_NONCE(R_{j_hit}=[8]R_{i})"), warns

        # X26/X27: Decimal 10^k & time-constant offsets + X5/X8 wNAF-4 Add-Skip/Sign-Flip Fault on adjacent pairs
        dec_tbl = _get_decimal_and_time_offset_table()
        wnaf_tbl = _get_wnaf4_fault_table()
        adj_diffs = []
        adj_idx = []
        for idx_v in range(len(valid_i) - 1):
            i0, i1 = valid_i[idx_v], valid_i[idx_v + 1]
            if i1 == i0 + 1:
                adj_diffs.append(ed.point_add(pts[i1], ed.point_neg(pts[i0])))
                adj_idx.append((i0, i1))
        if adj_diffs:
            for (i0, i1), enc in zip(adj_idx, adv.batch_encode_points(adj_diffs)):
                hit_tbl = dec_tbl.get(enc) or wnaf_tbl.get(enc)
                if hit_tbl is not None:
                    delta, lbl = hit_tbl
                    dh = (H[i1] - H[i0]) % ED_L
                    if dh != 0:
                        a_c = ((S[i1] - S[i0] - delta) * pow(dh, -1, ED_L)) % ED_L
                        if verify_fn(a_c, data, 4):
                            tag = "X5_X8_WNAF4_FAULT" if "*2^" in lbl else "X26_X27_DECIMAL_TIME_OFFSET"
                            return (a_c, f"{tag}({lbl}, rows {i0},{i1})"), warns

        # X22: Difference triad R_k = R_i - R_j & X25: Symmetric triad R_i + R_k = [2]R_j (first 32 points)
        dbl_hex_map = {enc.hex(): valid_i[idx_v] for idx_v, enc in enumerate(adv.batch_encode_points(dbl_pts))}
        lim_t = min(len(valid_i), 32)
        diff_pts = []
        diff_ij = []
        sum_pts_s = []
        sum_ij_s = []
        for a_idx in range(lim_t):
            i = valid_i[a_idx]
            for b_idx in range(lim_t):
                if a_idx == b_idx:
                    continue
                j = valid_i[b_idx]
                diff_pts.append(ed.point_add(pts[i], ed.point_neg(pts[j])))
                diff_ij.append((i, j))
                if b_idx > a_idx:
                    sum_pts_s.append(ed.point_add(pts[i], pts[j]))
                    sum_ij_s.append((i, j))
        if diff_pts:
            for (i, j), enc in zip(diff_ij, adv.batch_encode_points(diff_pts)):
                k = hex_to_idx.get(enc.hex())
                if k is not None and k != i and k != j:
                    dh = (H[k] - H[i] + H[j]) % ED_L
                    if dh != 0:
                        a_c = ((S[k] - S[i] + S[j]) * pow(dh, -1, ED_L)) % ED_L
                        if verify_fn(a_c, data, 4):
                            return (a_c, f"X22_DIFFERENCE_TRIAD(R_{k}=R_{i}-R_{j})"), warns
        if sum_pts_s:
            for (i, k), enc in zip(sum_ij_s, adv.batch_encode_points(sum_pts_s)):
                j_mid = dbl_hex_map.get(enc.hex())
                if j_mid is not None and j_mid != i and j_mid != k:
                    dh = (H[i] + H[k] - 2 * H[j_mid]) % ED_L
                    if dh != 0:
                        a_c = ((S[i] + S[k] - 2 * S[j_mid]) * pow(dh, -1, ED_L)) % ED_L
                        if verify_fn(a_c, data, 4):
                            return (a_c, f"X25_SYMMETRIC_TRIAD(R_{i}+R_{k}=[2]R_{j_mid})"), warns

        # X24: Linear combo [2]R_i + R_j = R_k (first 22 points)
        lim_24 = min(len(valid_i), 22)
        c24_pts = []
        c24_ij = []
        for a_idx in range(lim_24):
            i = valid_i[a_idx]
            p2i = dbl_pts[a_idx]
            for b_idx in range(lim_24):
                if a_idx == b_idx:
                    continue
                j = valid_i[b_idx]
                c24_pts.append(ed.point_add(p2i, pts[j]))
                c24_ij.append((i, j))
        if c24_pts:
            for (i, j), enc in zip(c24_ij, adv.batch_encode_points(c24_pts)):
                k = hex_to_idx.get(enc.hex())
                if k is not None and k != i and k != j:
                    dh = (H[k] - 2 * H[i] - H[j]) % ED_L
                    if dh != 0:
                        a_c = ((S[k] - 2 * S[i] - S[j]) * pow(dh, -1, ED_L)) % ED_L
                        if verify_fn(a_c, data, 4):
                            return (a_c, f"X24_LINEAR_COMBO(R_{k}=[2]R_{i}+R_{j})"), warns

    # X94 & X95: Weak small key a < 2^20 or clamped a = 2^254 + 8*k (k < 2^20) via BSGS on A!
    if pub_hex:
        A_pt = ed.decode_point(bytes.fromhex(pub_hex))
        if A_pt is not None:
            _, bsgs_tbl, giant_neg = adv._get_bsgs_table(20)
            m_step = 1 << 10

            def _bsgs_pt(target_pt) -> Optional[int]:
                cur = target_pt
                g_pts = []
                for _ in range(m_step):
                    g_pts.append(cur)
                    cur = ed.point_add(cur, giant_neg)
                for g, enc in enumerate(adv.batch_encode_points(g_pts)):
                    if enc in bsgs_tbl:
                        return g * m_step + bsgs_tbl[enc]
                return None

            # X94: Unclamped small key a < 2^20
            k_sm = _bsgs_pt(A_pt)
            if k_sm is not None and k_sm > 0 and verify_fn(k_sm, data, 4):
                return (k_sm, f"X94_WEAK_SMALL_KEY_BSGS(a={k_sm})"), warns

            # X95: Clamped small-offset key a = 2^254 + 8*k => [k]B = [8^-1](A - [2^254]B)
            p254 = ed.point_mul((1 << 254) % ED_L, ed.ED_B)
            inv8 = pow(8, -1, ED_L)
            shifted_A = ed.point_mul(inv8, ed.point_add(A_pt, ed.point_neg(p254)))
            k_cl = _bsgs_pt(shifted_A)
            if k_cl is not None:
                a_cl = ((1 << 254) + 8 * k_cl) % ED_L
                if verify_fn(a_cl, data, 4):
                    return (a_cl, f"X95_WEAK_CLAMPED_KEY_BSGS(k={k_cl})"), warns

    return None, warns


# ==============================================================================
# 3. X70, X71, X78, X79, X80: Information-Theoretic & Statistical RNG Audit (< 2 ms)
# ==============================================================================

def check_x100_info_theory_audit_ed(data: Dict) -> Dict:
    """
    Fast O(n) Information-Theoretic & Statistical RNG Diagnostics:
      - X70: Bandt-Pompe Permutation Entropy (order m=4, 24 patterns) on S_i
      - X71: zlib compressibility ratio on raw R + S byte stream
      - X78: Kolmogorov-Smirnov D_n*sqrt(n) uniformity test on S_i / L
      - X79: Difference GCD gcd(S_1 - S_0, S_2 - S_1, ...) > 1
      - X80: 64-bit half-word collision among R_y coordinates
    """
    n = data["count"]
    out = {
        "anomaly": False,
        "flags": [],
        "perm_entropy": 1.0,
        "zlib_ratio": 1.0,
        "ks_stat": 0.0,
        "diff_gcd": 1,
        "half_r_collisions": 0,
    }
    if n < 30:
        return out
    S = data["S_list"]
    R_int = data["R_int_list"]

    # X79: Difference GCD
    g = 0
    for i in range(min(n - 1, 200)):
        g = math.gcd(g, abs(S[i + 1] - S[i]))
        if g == 1:
            break
    out["diff_gcd"] = g
    if g > 1:
        out["flags"].append(f"X79_DIFF_GCD({g})")

    # X80: 64-bit low/high word collisions in R_y (prob ~ n^2 / 2^65 ~ 0 for n < 10^6)
    seen_lo = set()
    half_cols = 0
    mask64 = (1 << 64) - 1
    for rv in R_int[:2000]:
        lo = rv & mask64
        if lo in seen_lo:
            half_cols += 1
        else:
            seen_lo.add(lo)
    out["half_r_collisions"] = half_cols
    if half_cols > 0:
        out["flags"].append(f"X80_64B_HALF_R_COLLISION({half_cols})")

    # X78: Kolmogorov-Smirnov test on S_i / L vs U(0, 1) (critical value at p=1e-4 is ~2.23)
    inv_l = 1.0 / float(ED_L)
    u_sorted = sorted(float(sv) * inv_l for sv in S[:2000])
    m_ks = len(u_sorted)
    d_max = 0.0
    for i, u in enumerate(u_sorted):
        d1 = abs((i + 1) / float(m_ks) - u)
        d2 = abs(u - i / float(m_ks))
        if d1 > d_max:
            d_max = d1
        if d2 > d_max:
            d_max = d2
    ks_z = d_max * math.sqrt(float(m_ks))
    out["ks_stat"] = ks_z
    if ks_z >= 2.30:
        out["flags"].append(f"X78_KS_NONUNIFORM(Z={ks_z:.2f})")

    # X70: Bandt-Pompe Permutation Entropy (order m=4 -> 24 ordinal patterns, normalized to [0, 1])
    if n >= 60:
        counts: Dict[Tuple[int, ...], int] = {}
        tot_p = 0
        for i in range(min(n - 3, 2000)):
            w = S[i : i + 4]
            pat = tuple(sorted(range(4), key=lambda k: w[k]))
            counts[pat] = counts.get(pat, 0) + 1
            tot_p += 1
        ent = -sum((c / tot_p) * math.log2(c / tot_p) for c in counts.values())
        norm_ent = ent / math.log2(24.0)
        out["perm_entropy"] = norm_ent
        if norm_ent < 0.78:
            out["flags"].append(f"X70_LOW_PERM_ENTROPY(H={norm_ent:.3f})")

    # X71: zlib compressibility on raw S bytes (clean random >= 1.00; low entropy < 0.90)
    raw_bytes = b"".join(sv.to_bytes(32, "little") for sv in S[:256])
    comp = zlib.compress(raw_bytes, level=6)
    ratio = len(comp) / float(len(raw_bytes))
    out["zlib_ratio"] = ratio
    if ratio < 0.92:
        out["flags"].append(f"X71_COMPRESSIBLE_S(ratio={ratio:.3f})")

    # X73: Wald-Wolfowitz Runs Test on sign of S_i - L/2 (Z >= 4.2 flags strong trend/clustering)
    half_l = ED_L >> 1
    signs = [1 if sv >= half_l else 0 for sv in S[:2000]]
    n1 = sum(signs)
    n0 = len(signs) - n1
    if n0 > 10 and n1 > 10:
        runs = 1 + sum(1 for i in range(len(signs) - 1) if signs[i] != signs[i + 1])
        exp_r = 1.0 + (2.0 * n0 * n1) / float(n0 + n1)
        var_r = (2.0 * n0 * n1 * (2.0 * n0 * n1 - n0 - n1)) / (float(n0 + n1) ** 2 * float(n0 + n1 - 1))
        if var_r > 0:
            z_runs = abs(runs - exp_r) / math.sqrt(var_r)
            out["runs_z"] = z_runs
            if z_runs >= 4.2:
                out["flags"].append(f"X73_WALD_WOLFOWITZ_RUNS(Z={z_runs:.2f})")

    # Y61: Hurst Exponent H (R/S analysis on S_i / L; clean ~0.50; >0.82 or <0.18 flags persistence)
    if n >= 64:
        xs = [float(sv) * inv_l for sv in S[:1024]]
        m_h = len(xs)
        mu = sum(xs) / float(m_h)
        cum = 0.0
        mn_c, mx_c = 0.0, 0.0
        var_h = 0.0
        for x in xs:
            dx = x - mu
            var_h += dx * dx
            cum += dx
            if cum < mn_c:
                mn_c = cum
            if cum > mx_c:
                mx_c = cum
        std_h = math.sqrt(var_h / float(m_h))
        if std_h > 0 and (mx_c - mn_c) > 0:
            rs_val = (mx_c - mn_c) / std_h
            hurst = math.log(rs_val) / math.log(float(m_h))
            out["hurst"] = hurst
            if hurst >= 0.78 or hurst <= 0.22:
                out["flags"].append(f"Y61_HURST_EXPONENT(H={hurst:.3f})")

    # Y82: Per-bit Binomial Z-test (SRAM Cold-Boot / Rowhammer asymmetric bit decay across 252 bits of S)
    if n >= 60:
        m_b = min(n, 2000)
        bit_cnts = [0] * 252
        for sv in S[:m_b]:
            v = sv
            b_idx = 0
            while v:
                lsb = v & -v
                pos = lsb.bit_length() - 1
                if pos < 252:
                    bit_cnts[pos] += 1
                v ^= lsb
        half_m = 0.5 * m_b
        std_b = math.sqrt(0.25 * m_b)
        max_bz = 0.0
        max_bp = -1
        for pos, cnt in enumerate(bit_cnts):
            bz = abs(cnt - half_m) / std_b
            if bz > max_bz:
                max_bz = bz
                max_bp = pos
        out["max_bit_z"] = max_bz
        if max_bz >= 4.8:  # Bonferroni-safe across 252 bits (p < 4e-4)
            out["flags"].append(f"Y82_BIT_DECAY_BIAS(bit={max_bp}, Z={max_bz:.2f})")

    # X75: Longest Run of Identical Bits in S stream (expected ~14-16 for 20k bits; >=34 is p < 1e-6)
    max_run = 0
    cur_run = 0
    prev_b = -1
    for sv in S[:80]:
        for bit_i in range(252):
            b = (sv >> bit_i) & 1
            if b == prev_b:
                cur_run += 1
                if cur_run > max_run:
                    max_run = cur_run
            else:
                prev_b = b
                cur_run = 1
    out["longest_bit_run"] = max_run
    if max_run >= 34:
        out["flags"].append(f"X75_LONGEST_BIT_RUN(len={max_run})")

    # X72: 16x16 Nibble Markov Transition Chi-Squared test on S bytes (df=240; clean ~240 +/- 22; >=360 is >5.5 sigma!)
    if n >= 60:
        trans = [0] * 256
        tot_tr = 0
        prev_nib = -1
        for sv in S[:256]:
            # Use only the lower 31 bytes (bits 0..247); byte 31's high nibble is always 0 since S < L < 2^253!
            for by in sv.to_bytes(32, "little")[:31]:
                n_lo = by & 0x0F
                n_hi = by >> 4
                if prev_nib >= 0:
                    trans[(prev_nib << 4) | n_lo] += 1
                    tot_tr += 1
                trans[(n_lo << 4) | n_hi] += 1
                tot_tr += 1
                prev_nib = n_hi
        if tot_tr >= 2000:
            exp_c = tot_tr / 256.0
            chi2 = sum(((c - exp_c) ** 2) / exp_c for c in trans)
            out["markov_chi2"] = chi2
            if chi2 >= 380.0:
                out["flags"].append(f"X72_MARKOV_NIBBLE_CHI2({chi2:.1f})")

    if out["flags"]:
        out["anomaly"] = True
    return out


def find_related_pubkeys_ed(datasets: Dict[str, Dict]) -> List[Tuple[str, str, str]]:
    """
    X45/X46/X47: Detect algebraic relationships between public keys across a multi-wallet folder:
      - X46: A_2 == -A_1        (a_2 == -a_1 mod L)
      - X47: A_2 == [2]A_1      (a_2 == 2*a_1 mod L)
      - X45: A_2 == A_1 +/- B   (a_2 == a_1 +/- 1 mod L)
    """
    pub_to_w: Dict[str, str] = {}
    pts_w: List[Tuple[str, Tuple[int, int, int, int]]] = []
    for wid, d in datasets.items():
        ph = (d.get("pubkey_hex") or "").lower()
        if len(ph) == 64:
            pub_to_w[ph] = wid
            pt = ed.decode_point(bytes.fromhex(ph))
            if pt is not None:
                pts_w.append((wid, pt))
    if len(pts_w) < 2:
        return []

    rels: List[Tuple[str, str, str]] = []
    seen_pairs = set()

    def _add(w1: str, w2: str, kind: str):
        if w1 == w2:
            return
        k = (min(w1, w2), max(w1, w2), kind)
        if k not in seen_pairs:
            seen_pairs.add(k)
            rels.append((w1, w2, kind))

    neg_pts = [ed.point_neg(p) for _, p in pts_w]
    dbl_pts = [ed.point_add(p, p) for _, p in pts_w]
    p1_pts = [ed.point_add(p, ed.ED_B) for _, p in pts_w]
    m1_pts = [ed.point_add(p, ed.point_neg(ed.ED_B)) for _, p in pts_w]

    for (w1, _), enc in zip(pts_w, adv.batch_encode_points(neg_pts)):
        w2 = pub_to_w.get(enc.hex())
        if w2:
            _add(w1, w2, "X46_NEGATED_PUBKEY(a2=-a1)")
    for (w1, _), enc in zip(pts_w, adv.batch_encode_points(dbl_pts)):
        w2 = pub_to_w.get(enc.hex())
        if w2:
            _add(w1, w2, "X47_DOUBLED_PUBKEY(a2=2*a1)")
    for (w1, _), enc in zip(pts_w, adv.batch_encode_points(p1_pts)):
        w2 = pub_to_w.get(enc.hex())
        if w2:
            _add(w1, w2, "X45_SHIFTED_PUBKEY(a2=a1+1)")
    for (w1, _), enc in zip(pts_w, adv.batch_encode_points(m1_pts)):
        w2 = pub_to_w.get(enc.hex())
        if w2:
            _add(w1, w2, "X45_SHIFTED_PUBKEY(a2=a1-1)")
    return rels
