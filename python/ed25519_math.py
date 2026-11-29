#!/usr/bin/env python3
"""
ed25519_math.py — Pure-Python RFC 8032 Ed25519 Twisted Edwards Arithmetic,
Clamping Helpers, and Flexible (R, S, h) / (R, S, msg, A) Signature Loader.

Signing equation (RFC 8032):
    R = [r]B
    h = SHA512(R || A || M) mod L
    S = (r + h * a) mod L

Linear HNP form (NO modular inverse s^-1 needed!):
    r_i = S_i + (-h_i) * a  (mod L)     =>  u_i = S_i,  t_i = (-h_i) mod L

Clamped RFC 8032 private scalar (5 known bits of `a`: 3 LSB == 0, bit 254 == 1, bit 255 == 0):
    a = 2^254 + 8 * a'   (a' in [0, 2^251))
    r_i = (S_i - 2^254 * h_i) + (-8 * h_i) * a'  (mod L)
"""

import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

ED_P = (1 << 255) - 19
ED_L = (1 << 252) + 27742317777372353535851937790883648493
ED_D = (-121665 * pow(121666, -1, ED_P)) % ED_P
ED_K = (2 * ED_D) % ED_P

# Standard Ed25519 base point B = (Bx, By)
_BY = (4 * pow(5, -1, ED_P)) % ED_P
_XX = ((_BY * _BY - 1) * pow(ED_D * _BY * _BY + 1, -1, ED_P)) % ED_P
_BX = pow(_XX, (ED_P + 3) // 8, ED_P)
if (_BX * _BX - _XX) % ED_P != 0:
    _BX = (_BX * pow(2, (ED_P - 1) // 4, ED_P)) % ED_P
if _BX & 1:
    _BX = ED_P - _BX

ED_B = (_BX, _BY, 1, (_BX * _BY) % ED_P)
ED_ID = (0, 1, 1, 0)


def point_add(P: Tuple[int, int, int, int], Q: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Extended twisted Edwards unified addition (a = -1)."""
    X1, Y1, Z1, T1 = P
    X2, Y2, Z2, T2 = Q
    A = ((Y1 - X1) * (Y2 - X2)) % ED_P
    B = ((Y1 + X1) * (Y2 + X2)) % ED_P
    C = (T1 * ED_K * T2) % ED_P
    D = (2 * Z1 * Z2) % ED_P
    E = (B - A) % ED_P
    F = (D - C) % ED_P
    G = (D + C) % ED_P
    H = (B + A) % ED_P
    return ((E * F) % ED_P, (G * H) % ED_P, (F * G) % ED_P, (E * H) % ED_P)


def point_mul(k: int, P: Tuple[int, int, int, int] = ED_B, reduce_mod_l: bool = True) -> Tuple[int, int, int, int]:
    """Scalar multiplication [k]P on Ed25519. Pass reduce_mod_l=False for cofactor/torsion checks ([L]P)."""
    if reduce_mod_l:
        k = k % ED_L
    Q = ED_ID
    R = P
    while k > 0:
        if k & 1:
            Q = point_add(Q, R)
        R = point_add(R, R)
        k >>= 1
    return Q


def encode_point(P: Tuple[int, int, int, int]) -> bytes:
    """RFC 8032 32-byte little-endian point encoding."""
    X, Y, Z, _ = P
    zi = pow(Z, -1, ED_P)
    x = (X * zi) % ED_P
    y = (Y * zi) % ED_P
    val = y | ((x & 1) << 255)
    return val.to_bytes(32, "little")


def point_neg(P: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Negation on twisted Edwards curve: -(X, Y, Z, T) = (-X, Y, Z, -T)."""
    X, Y, Z, T = P
    return ((ED_P - X) % ED_P, Y, Z, (ED_P - T) % ED_P)


def decode_point(enc: bytes) -> Optional[Tuple[int, int, int, int]]:
    """
    Exact RFC 8032 32-byte point decompression to extended coordinates (X, Y, 1, X*Y).
    Returns None if y >= p or point is not on the curve.
    """
    if len(enc) != 32:
        return None
    val = int.from_bytes(enc, "little")
    x_sign = (val >> 255) & 1
    y = val & ((1 << 255) - 1)
    if y >= ED_P:
        return None
    u = (y * y - 1) % ED_P
    v = (ED_D * y * y + 1) % ED_P
    # x = sqrt(u / v) mod p (p == 5 mod 8)
    v3 = pow(v, 3, ED_P)
    v7 = pow(v, 7, ED_P)
    x = (u * v3 * pow((u * v7) % ED_P, (ED_P - 5) // 8, ED_P)) % ED_P
    vx2 = (v * x * x) % ED_P
    if vx2 != u:
        if vx2 == (ED_P - u) % ED_P:
            x = (x * pow(2, (ED_P - 1) // 4, ED_P)) % ED_P
        else:
            return None
    if x == 0 and x_sign == 1:
        return None
    if (x & 1) != x_sign:
        x = ED_P - x
    return (x, y, 1, (x * y) % ED_P)


def is_identity(P: Tuple[int, int, int, int]) -> bool:
    """Check if P == (0, 1) in projective coordinates (X == 0 and Y == Z)."""
    X, Y, Z, _ = P
    return (X % ED_P) == 0 and ((Y - Z) % ED_P) == 0


def point_has_torsion8(P: Tuple[int, int, int, int]) -> Tuple[bool, bool]:
    """
    Returns (is_low_order_E8, has_torsion_component):
      - is_low_order_E8: [8]P == ID (point lies purely in the 8-element torsion subgroup!)
      - has_torsion_component: [L]P != ID (point contains a non-trivial cofactor-8 component!)
    """
    P2 = point_add(P, P)
    P4 = point_add(P2, P2)
    P8 = point_add(P4, P4)
    if is_identity(P8):
        return True, (not is_identity(P))
    # For valid curve points, [L]P == ID iff P is in the prime-order subgroup (MUST NOT reduce L mod L!)
    PL = point_mul(ED_L, P, reduce_mod_l=False)
    return False, (not is_identity(PL))


def ed25519_pubkey_to_x25519_hex(A_hex: str) -> str:
    """Birational map from Ed25519 pubkey A to X25519 Montgomery u = (1+y)/(1-y) mod p."""
    try:
        enc = bytes.fromhex(A_hex.removeprefix("0x").zfill(64))
        y = int.from_bytes(enc, "little") & ((1 << 255) - 1)
        if y >= ED_P or y == 1:
            return ""
        u = ((1 + y) * pow((1 - y) % ED_P, -1, ED_P)) % ED_P
        return u.to_bytes(32, "little").hex()
    except Exception:
        return ""


def scalar_to_pubkey_hex(a: int) -> str:
    return encode_point(point_mul(a % ED_L, ED_B)).hex()


def clamp_scalar(a_raw: int) -> int:
    """Apply RFC 8032 private scalar clamping (3 LSB = 0, bit 254 = 1, bit 255 = 0)."""
    a = a_raw & ((1 << 254) - 1)
    a &= ~7
    a |= (1 << 254)
    return a


def ed25519_challenge(R_bytes: bytes, A_bytes: bytes, msg: bytes) -> int:
    """RFC 8032 h = SHA512(R || A || M) mod L (little-endian)."""
    digest = hashlib.sha512(R_bytes + A_bytes + msg).digest()
    return int.from_bytes(digest, "little") % ED_L


def _parse_int_or_hex(tok: str) -> Optional[int]:
    s = tok.strip()
    if not s:
        return None
    try:
        if s.lower().startswith("0x"):
            return int(s, 16)
        if any(c in "abcdefABCDEF" for c in s) or len(s) >= 60:
            return int(s, 16)
        return int(s, 10)
    except ValueError:
        return None


def load_ed25519_file(path: str) -> Dict:
    """
    Load Ed25519 signatures from CSV / TXT / JSONL.
    Supported column formats:
      1. 3 columns: R_hex, S, h         (precomputed challenge h mod L)
      2. 4 columns: R_hex, S, msg_hex, pubkey_hex  (computes RFC 8032 h = SHA512(R||A||M) mod L)
    Returns dict with:
      R_hex_list, R_int_list, S_list, h_list, t_list, u_list,
      t_clamped, u_clamped, pubkey_hex, duplicates, count, skipped.
    """
    R_hex_list: List[str] = []
    R_int_list: List[int] = []
    S_list: List[int] = []
    h_list: List[int] = []
    t_list: List[int] = []
    u_list: List[int] = []
    t_clamped: List[int] = []
    u_clamped: List[int] = []
    slot_list: List[Optional[int]] = []
    pubkey_hex = ""
    non_canonical_s = 0
    skipped = 0
    csv_has_h_slot = False

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            r_tok = s_tok = h_tok = m_tok = a_tok = slot_tok = None
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                    r_tok = str(obj.get("R", obj.get("r", "")))
                    s_tok = str(obj.get("S", obj.get("s", "")))
                    if "h" in obj or "H" in obj:
                        h_tok = str(obj.get("h", obj.get("H", "")))
                    else:
                        m_tok = str(obj.get("msg", obj.get("m", "")))
                        a_tok = str(obj.get("A", obj.get("pubkey", "")))
                    if "slot" in obj or "timestamp" in obj:
                        slot_tok = str(obj.get("slot", obj.get("timestamp", "")))
                except Exception:
                    skipped += 1
                    continue
            else:
                parts = [p.strip() for p in line.replace(";", ",").replace("\t", ",").split(",") if p.strip()]
                if len(parts) < 3:
                    parts = line.split()
                if len(parts) < 3:
                    skipped += 1
                    continue
                low0 = [p.lower() for p in parts]
                if low0[0] == "r" and low0[1] == "s":
                    if len(low0) >= 4 and low0[2] == "h" and low0[3] in ("slot", "timestamp", "ts"):
                        csv_has_h_slot = True
                    skipped += 1
                    continue
                r_tok, s_tok = parts[0], parts[1]
                if len(parts) == 3:
                    h_tok = parts[2]
                elif len(parts) == 4 and (csv_has_h_slot or parts[3].isdigit()):
                    h_tok = parts[2]
                    slot_tok = parts[3]
                elif len(parts) >= 5:
                    m_tok, a_tok, slot_tok = parts[2], parts[3], parts[4]
                else:
                    m_tok, a_tok = parts[2], parts[3]

            r_hex_clean = r_tok.lower().removeprefix("0x")
            s_val = _parse_int_or_hex(s_tok)
            if s_val is None or s_val < 0:
                skipped += 1
                continue
            if s_val >= ED_L:
                non_canonical_s += 1
                s_val %= ED_L

            if h_tok is not None:
                h_val = _parse_int_or_hex(h_tok)
                if h_val is None:
                    skipped += 1
                    continue
                h_val %= ED_L
                if len(r_hex_clean) == 64 and all(c in "0123456789abcdef" for c in r_hex_clean):
                    r_norm_hex = r_hex_clean
                    r_int = int.from_bytes(bytes.fromhex(r_norm_hex), "little")
                else:
                    r_int = _parse_int_or_hex(r_tok)
                    if r_int is None:
                        skipped += 1
                        continue
                    r_norm_hex = f"{r_int:064x}"
            else:
                try:
                    r_bytes = bytes.fromhex(r_hex_clean.zfill(64))
                    a_clean = a_tok.lower().removeprefix("0x").zfill(64)
                    a_bytes = bytes.fromhex(a_clean)
                    m_clean = m_tok.lower().removeprefix("0x")
                    m_bytes = bytes.fromhex(m_clean) if (len(m_clean) % 2 == 0 and all(c in "0123456789abcdef" for c in m_clean)) else m_tok.encode("utf-8")
                    h_val = ed25519_challenge(r_bytes, a_bytes, m_bytes)
                    r_int = int.from_bytes(r_bytes, "little")
                    r_norm_hex = r_bytes.hex()
                    if not pubkey_hex:
                        pubkey_hex = a_bytes.hex()
                except Exception:
                    skipped += 1
                    continue

            if h_val == 0:
                skipped += 1
                continue

            # Standard linear HNP: r_i = S_i + (-h_i) * a (mod L)
            t_i = (ED_L - h_val) % ED_L
            u_i = s_val % ED_L
            # Clamped 5-bit-reduced form: a = 2^254 + 8*a' => r_i = (S_i - 2^254*h_i) + (-8*h_i)*a' (mod L)
            tc_i = (ED_L - (8 * h_val) % ED_L) % ED_L
            uc_i = (s_val - ((1 << 254) * h_val)) % ED_L

            R_hex_list.append(r_norm_hex)
            R_int_list.append(r_int)
            S_list.append(s_val)
            h_list.append(h_val)
            t_list.append(t_i)
            u_list.append(u_i)
            t_clamped.append(tc_i)
            u_clamped.append(uc_i)
            slot_list.append(_parse_int_or_hex(slot_tok) if slot_tok is not None else None)

    # Deduplicate exact (R_hex, S, h) rows & detect same-R nonce reuse
    seen_rsh = set()
    keep = []
    for i in range(len(S_list)):
        key = (R_hex_list[i], S_list[i], h_list[i])
        if key not in seen_rsh:
            seen_rsh.add(key)
            keep.append(i)
    if len(keep) < len(S_list):
        R_hex_list = [R_hex_list[i] for i in keep]
        R_int_list = [R_int_list[i] for i in keep]
        S_list = [S_list[i] for i in keep]
        h_list = [h_list[i] for i in keep]
        t_list = [t_list[i] for i in keep]
        u_list = [u_list[i] for i in keep]
        t_clamped = [t_clamped[i] for i in keep]
        u_clamped = [u_clamped[i] for i in keep]
        slot_list = [slot_list[i] for i in keep]

    seen_r: Dict[str, int] = {}
    dups: List[Tuple[int, int]] = []
    for i, rh in enumerate(R_hex_list):
        if rh in seen_r:
            dups.append((seen_r[rh], i))
        else:
            seen_r[rh] = i

    clean_slots = [x for x in slot_list if x is not None]
    return {
        "R_hex_list": R_hex_list,
        "R_int_list": R_int_list,
        "S_list": S_list,
        "h_list": h_list,
        "t_list": t_list,
        "u_list": u_list,
        "t_clamped": t_clamped,
        "u_clamped": u_clamped,
        "slot_list": clean_slots if len(clean_slots) == len(S_list) and len(S_list) > 0 else None,
        "pubkey_hex": pubkey_hex,
        "non_canonical_s": non_canonical_s,
        "duplicates": dups,
        "count": len(S_list),
        "skipped": skipped,
    }
