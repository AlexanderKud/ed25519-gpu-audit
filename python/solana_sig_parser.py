#!/usr/bin/env python3
"""
solana_sig_parser.py — Zero-Dependency Solana Ed25519 Transaction Signature Parser
(Supports Legacy & Versioned v0 Transactions, Offline Dumps, and Solana JSON-RPC).

Extracts exact RFC 8032 tuples `(R, S, h)` ready for `ed25519_auto_audit.py` and `auto_pipeline.py`:
    R = sig[0:32]  (32-byte compressed Edwards point)
    S = int.from_bytes(sig[32:64], "little")
    h = SHA512(R || A || message_bytes) mod L

Modes:
  1. Offline base64 / JSONL transaction file:
       python3 python/solana_sig_parser.py --file txs.txt --out-dir ./sol_sigs
  2. Live Solana JSON-RPC by address:
       python3 python/solana_sig_parser.py --rpc https://api.mainnet-beta.solana.com --address <BASE58_PUBKEY> --limit 200 --out addr.csv
  3. Live Solana JSON-RPC by block slot (groups signatures per signer into --out-dir):
       python3 python/solana_sig_parser.py --rpc https://api.mainnet-beta.solana.com --slot 300000000 --out-dir ./slot_sigs
  4. Built-in synthetic Legacy + v0 self-test:
       python3 python/solana_sig_parser.py --self-test
"""

import argparse
import base64
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed

ED_L = ed.ED_L
B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
B58_MAP = {c: i for i, c in enumerate(B58_ALPHABET)}


def b58encode(data: bytes) -> str:
    n = int.from_bytes(data, "big")
    chars = []
    while n > 0:
        n, rem = divmod(n, 58)
        chars.append(B58_ALPHABET[rem])
    pad = 0
    for b in data:
        if b == 0:
            pad += 1
        else:
            break
    return ("1" * pad) + "".join(reversed(chars))


def b58decode(s: str) -> bytes:
    n = 0
    for ch in s.strip():
        n = n * 58 + B58_MAP[ch]
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big") if n > 0 else b""
    pad = 0
    for ch in s.strip():
        if ch == "1":
            pad += 1
        else:
            break
    return (b"\x00" * pad) + raw


def read_compact_u16(buf: bytes, offset: int) -> Tuple[int, int]:
    """Decode Solana compact-u16 length prefix."""
    val = 0
    shift = 0
    for _ in range(3):
        if offset >= len(buf):
            raise ValueError("Truncated compact-u16")
        b = buf[offset]
        offset += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, offset
        shift += 7
    raise ValueError("Invalid compact-u16 encoding")


def encode_compact_u16(val: int) -> bytes:
    """Encode integer as Solana compact-u16 (used in self-test)."""
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val == 0:
            out.append(b)
            break
        out.append(b | 0x80)
    return bytes(out)


def parse_solana_raw_tx(raw_tx: bytes, verify: bool = False) -> List[Dict]:
    """
    Parse a raw serialized Solana transaction (Legacy or Versioned v0) into a list of
    Ed25519 signature dicts: {pubkey_b58, pubkey_hex, R_hex, S_int, h_int, valid}.
    """
    if len(raw_tx) < 68:
        return []
    num_sigs, off = read_compact_u16(raw_tx, 0)
    if num_sigs == 0 or off + num_sigs * 64 >= len(raw_tx):
        return []

    sigs = [raw_tx[off + i * 64 : off + (i + 1) * 64] for i in range(num_sigs)]
    msg_start = off + num_sigs * 64
    message_bytes = raw_tx[msg_start:]
    if len(message_bytes) < 4:
        return []

    # Parse message header to extract signer public keys A_0 .. A_{num_sigs-1}
    m_off = 0
    if message_bytes[0] & 0x80:
        # Versioned transaction (e.g. v0 = 0x80)
        m_off = 1
    if m_off + 3 >= len(message_bytes):
        return []
    num_req_sigs = message_bytes[m_off]
    m_off += 3  # skip (num_required_signatures, num_readonly_signed, num_readonly_unsigned)

    num_keys, m_off = read_compact_u16(message_bytes, m_off)
    if num_keys < num_sigs or m_off + num_keys * 32 > len(message_bytes):
        return []

    out = []
    for i in range(min(num_sigs, num_req_sigs)):
        sig = sigs[i]
        # Skip all-zero placeholder signatures
        if sig == b"\x00" * 64:
            continue
        A_bytes = message_bytes[m_off + i * 32 : m_off + (i + 1) * 32]
        R_bytes = sig[:32]
        S_int = int.from_bytes(sig[32:64], "little")
        h_int = ed.ed25519_challenge(R_bytes, A_bytes, message_bytes)

        is_valid = True
        if verify:
            pt_R = ed.decode_point(R_bytes)
            pt_A = ed.decode_point(A_bytes)
            if pt_R is None or pt_A is None:
                is_valid = False
            else:
                lhs = ed.encode_point(ed.point_mul(S_int % ED_L, ed.ED_B))
                rhs = ed.encode_point(ed.point_add(pt_R, ed.point_mul(h_int, pt_A)))
                is_valid = (lhs == rhs)

        out.append({
            "pubkey_b58": b58encode(A_bytes),
            "pubkey_hex": A_bytes.hex(),
            "R_hex": R_bytes.hex(),
            "S_int": S_int,
            "h_int": h_int,
            "valid": is_valid,
        })
    return out


def rpc_call(
    rpc_url: str,
    method: str,
    params: list,
    timeout: float = 20.0,
    max_retries: int = 6,
    base_backoff: float = 1.0,
) -> Optional[dict]:
    """Polite Solana JSON-RPC call with HTTP 429 / 5xx exponential backoff and Retry-After support."""
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            rpc_url, data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "ed25519-gpu-audit/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "error" in data:
                err_obj = data["error"]
                code = err_obj.get("code", 0) if isinstance(err_obj, dict) else 0
                msg_s = str(err_obj).lower()
                if code in (429, -32005, -32029) or "too many" in msg_s or "rate" in msg_s:
                    if attempt < max_retries:
                        wait_s = min(30.0, base_backoff * (2.0 ** attempt))
                        print(f"  [429/RATE-LIMIT] {method} retry {attempt + 1}/{max_retries} in {wait_s:.1f}s...")
                        time.sleep(wait_s)
                        continue
                raise RuntimeError(f"RPC error ({method}): {err_obj}")
            return data.get("result")
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 502, 503, 504) and attempt < max_retries:
                ra = e.headers.get("Retry-After") if e.headers else None
                try:
                    wait_s = float(ra) if ra else (base_backoff * (2.0 ** attempt))
                except ValueError:
                    wait_s = base_backoff * (2.0 ** attempt)
                wait_s = max(0.5, min(60.0, wait_s))
                print(f"  [HTTP {e.code}] {method} retry {attempt + 1}/{max_retries} in {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            if attempt < max_retries:
                wait_s = min(30.0, base_backoff * (2.0 ** attempt))
                print(f"  [NET ERR] {method} retry {attempt + 1}/{max_retries} in {wait_s:.1f}s ({e})...")
                time.sleep(wait_s)
                continue
            raise
    if last_err:
        raise last_err
    return None


def write_grouped_csvs(
    records: List[Dict], out_file: str = "", out_dir: str = "", filter_pubkey: str = ""
) -> Tuple[int, int]:
    """Write extracted (R, S, h) rows to a single CSV or grouped per-signer CSVs in out_dir."""
    if filter_pubkey:
        records = [r for r in records if r["pubkey_b58"] == filter_pubkey or r["pubkey_hex"] == filter_pubkey.lower()]

    if out_file:
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        with open(out_file, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["R", "S", "h"])
            for r in records:
                w.writerow([r["R_hex"], hex(r["S_int"]), hex(r["h_int"])])
        return len(records), 1 if records else 0

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        grouped: Dict[str, List[Dict]] = {}
        for r in records:
            grouped.setdefault(r["pubkey_b58"], []).append(r)
        for pk, rows in grouped.items():
            fp = os.path.join(out_dir, f"{pk}.csv")
            write_header = not os.path.exists(fp)
            with open(fp, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["R", "S", "h"])
                for r in rows:
                    w.writerow([r["R_hex"], hex(r["S_int"]), hex(r["h_int"])])
        return len(records), len(grouped)
    return len(records), 0


def parse_offline_file(path: str, verify: bool = False) -> List[Dict]:
    """Parse offline file of base64 raw transactions or JSON-RPC getTransaction/getBlock JSONL."""
    records: List[Dict] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            b64_list = []
            if s.startswith("{"):
                try:
                    obj = json.loads(s)
                    if "transaction" in obj and isinstance(obj["transaction"], list):
                        b64_list.append(obj["transaction"][0])
                    elif "transactions" in obj and isinstance(obj["transactions"], list):
                        for tx_entry in obj["transactions"]:
                            tx_field = tx_entry.get("transaction", tx_entry)
                            if isinstance(tx_field, list) and tx_field:
                                b64_list.append(tx_field[0])
                    elif "result" in obj and isinstance(obj["result"], dict):
                        res = obj["result"]
                        if "transaction" in res and isinstance(res["transaction"], list):
                            b64_list.append(res["transaction"][0])
                except Exception:
                    continue
            else:
                b64_list.append(s)

            for b64_tx in b64_list:
                try:
                    raw = base64.b64decode(b64_tx)
                    records.extend(parse_solana_raw_tx(raw, verify=verify))
                except Exception:
                    continue
    return records


def fetch_address_sigs_rpc(
    rpc_url: str,
    address: str,
    limit: int = 200,
    delay_s: float = 0.25,
    verify: bool = False,
    max_retries: int = 6,
    all_signers: bool = False,
) -> List[Dict]:
    """Fetch up to `limit` transactions for `address` via Solana JSON-RPC and extract (R, S, h)."""
    sig_infos = []
    before = None
    while len(sig_infos) < limit:
        batch_lim = min(1000, limit - len(sig_infos))
        cfg = {"limit": batch_lim}
        if before:
            cfg["before"] = before
        res = rpc_call(rpc_url, "getSignaturesForAddress", [address, cfg], max_retries=max_retries)
        if not res:
            break
        sig_infos.extend(res)
        before = res[-1]["signature"]
        if len(res) < batch_lim:
            break
        time.sleep(delay_s)

    print(f"[RPC] Fetched {len(sig_infos)} transaction signatures for {address}. Downloading raw txs...")
    records: List[Dict] = []
    total_parsed = 0
    for idx, info in enumerate(sig_infos, 1):
        tx_sig = info["signature"]
        try:
            tx_res = rpc_call(
                rpc_url, "getTransaction",
                [tx_sig, {"encoding": "base64", "maxSupportedTransactionVersion": 1}],
                max_retries=max_retries,
            )
            if tx_res and isinstance(tx_res.get("transaction"), list):
                raw = base64.b64decode(tx_res["transaction"][0])
                recs = parse_solana_raw_tx(raw, verify=verify)
                total_parsed += len(recs)
                if all_signers:
                    records.extend(recs)
                else:
                    records.extend(r for r in recs if r["pubkey_b58"] == address)
        except Exception as e:
            print(f"  [WARN] tx {tx_sig[:12]}... skipped: {e}")
        if idx % 25 == 0 or idx == len(sig_infos):
            print(f"  [PROGRESS] {idx}/{len(sig_infos)} txs -> {len(records)} matched (total parsed signers: {total_parsed})")
        time.sleep(delay_s)
    if total_parsed > 0 and len(records) == 0 and not all_signers:
        print(f"  [INFO] Parsed {total_parsed} valid signer(s), but 0 were signed by {address} "
              f"(likely incoming-only txs, PDA, or program account; use --all-signers to keep all signers).")
    return records


def fetch_slot_sigs_rpc(rpc_url: str, slot: int, verify: bool = False, max_retries: int = 6) -> List[Dict]:
    """Fetch all transactions in a Solana block slot and extract every signer's (R, S, h)."""
    blk = rpc_call(
        rpc_url, "getBlock",
        [slot, {"encoding": "base64", "transactionDetails": "full", "rewards": False, "maxSupportedTransactionVersion": 1}],
        max_retries=max_retries,
    )
    if not blk or not blk.get("transactions"):
        return []
    records: List[Dict] = []
    for tx_entry in blk["transactions"]:
        tx_field = tx_entry.get("transaction")
        if isinstance(tx_field, list) and tx_field:
            try:
                raw = base64.b64decode(tx_field[0])
                records.extend(parse_solana_raw_tx(raw, verify=verify))
            except Exception:
                continue
    return records


def run_self_test():
    import secrets
    print("=== SOLANA ED25519 TRANSACTION PARSER SELF-TEST (LEGACY + VERSIONED v0) ===")
    a_true = ed.clamp_scalar(secrets.randbits(256))
    a_mod = a_true % ED_L
    A_bytes = ed.encode_point(ed.point_mul(a_mod, ed.ED_B))
    A_b58 = b58encode(A_bytes)

    for tx_type in ("LEGACY", "VERSIONED_V0"):
        prefix = b"\x80" if tx_type == "VERSIONED_V0" else b""
        # Build minimal valid Solana message: [version?] + header(1,0,1) + compact(2 keys) + A + sys_prog + blockhash + 0 instrs
        header = bytes([1, 0, 1])
        keys = encode_compact_u16(2) + A_bytes + (b"\x00" * 32)
        blockhash = secrets.token_bytes(32)
        instrs = encode_compact_u16(0)
        alt = encode_compact_u16(0) if tx_type == "VERSIONED_V0" else b""
        msg_bytes = prefix + header + keys + blockhash + instrs + alt

        # Sign msg_bytes with RFC 8032 Ed25519
        r_k = secrets.randbelow(ED_L - 1) + 1
        R_bytes = ed.encode_point(ed.point_mul(r_k, ed.ED_B))
        h_true = ed.ed25519_challenge(R_bytes, A_bytes, msg_bytes)
        S_true = (r_k + h_true * a_mod) % ED_L
        sig_64 = R_bytes + S_true.to_bytes(32, "little")

        raw_tx = encode_compact_u16(1) + sig_64 + msg_bytes
        parsed = parse_solana_raw_tx(raw_tx, verify=True)
        assert len(parsed) == 1, f"{tx_type}: expected 1 sig"
        rec = parsed[0]
        assert rec["valid"], f"{tx_type}: signature verification failed!"
        assert rec["pubkey_b58"] == A_b58
        assert rec["R_hex"] == R_bytes.hex()
        assert rec["S_int"] == S_true
        assert rec["h_int"] == h_true
        # Double-check HNP equation: r_k == S - h*a (mod L)
        assert (rec["S_int"] - rec["h_int"] * a_mod) % ED_L == r_k
        print(f"  [PASS] {tx_type}: signer={A_b58[:16]}... | [S]B == R+[h]A verified | HNP exact!")

    print("ALL SOLANA PARSER SELF-TESTS PASSED 100%!")


def _load_env_rpc() -> str:
    """Load HELIUS_RPC or SOLANA_RPC_URL from environment or local gitignored .env file."""
    for key in ("HELIUS_RPC", "SOLANA_RPC_URL"):
        v = os.environ.get(key, "").strip()
        if v:
            return v
    env_path = os.path.join(os.path.dirname(SCRIPT_DIR), ".env")
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                ln = raw.strip()
                if not ln or ln.startswith("#") or "=" not in ln:
                    continue
                k, v = ln.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k in ("HELIUS_RPC", "SOLANA_RPC_URL") and v:
                    if v.startswith("wss://"):
                        v = "https://" + v[6:]
                    return v
    return ""


def main():
    ap = argparse.ArgumentParser(description="Solana Ed25519 Transaction Signature Parser (Legacy & v0)")
    ap.add_argument("--file", type=str, default="", help="Offline file of base64 txs or JSON-RPC JSONL")
    ap.add_argument("--rpc", type=str, default="", help="Solana JSON-RPC URL (default: auto-loads HELIUS_RPC from .env/env)")
    ap.add_argument("--address", type=str, default="", help="Base58 Solana signer pubkey to fetch/filter")
    ap.add_argument("--slot", type=int, default=-1, help="Solana block slot number to parse via getBlock")
    ap.add_argument("--limit", type=int, default=200, help="Max transactions to fetch for --address (default: 200)")
    ap.add_argument("--delay", type=float, default=0.25, help="Delay between RPC requests in seconds (default: 0.25)")
    ap.add_argument("--retries", type=int, default=6, help="Max retries with exponential backoff on HTTP 429/5xx (default: 6)")
    ap.add_argument("--out", type=str, default="", help="Output single CSV path (R,S,h)")
    ap.add_argument("--out-dir", type=str, default="", help="Output directory for per-signer CSVs")
    ap.add_argument("--verify", action="store_true", help="Cryptographically verify every parsed signature ([S]B == R+[h]A)")
    ap.add_argument("--all-signers", action="store_true", help="Keep signatures of ALL signers in fetched txs (not only --address)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic Legacy & Versioned v0 self-test")
    args = ap.parse_args()

    if args.self_test or (not args.file and not args.rpc and not args.address and args.slot < 0):
        run_self_test()
        return

    if not args.rpc and not args.file:
        args.rpc = _load_env_rpc()
        if args.rpc:
            print("[ENV] Loaded RPC URL from environment / .env")

    records: List[Dict] = []
    if args.file:
        records = parse_offline_file(args.file, verify=args.verify)
    elif args.rpc and args.address:
        records = fetch_address_sigs_rpc(
            args.rpc, args.address, limit=args.limit, delay_s=args.delay,
            verify=args.verify, max_retries=args.retries, all_signers=args.all_signers,
        )
    elif args.rpc and args.slot >= 0:
        records = fetch_slot_sigs_rpc(args.rpc, args.slot, verify=args.verify, max_retries=args.retries)
    else:
        print("ERROR: Specify --file, or --rpc with --address / --slot, or --self-test.")
        sys.exit(1)

    if args.verify:
        bad = sum(1 for r in records if not r["valid"])
        if bad:
            print(f"[WARN] Filtered out {bad} invalid signatures.")
        records = [r for r in records if r["valid"]]

    out_f = args.out
    out_d = args.out_dir
    if not out_f and not out_d:
        out_f = f"{args.address}.csv" if args.address else "solana_sigs.csv"

    n_rows, n_files = write_grouped_csvs(records, out_file=out_f, out_dir=out_d, filter_pubkey=args.address if args.file else "")
    dest = os.path.abspath(out_f if out_f else out_d)
    print(f"[DONE] Extracted {n_rows} Ed25519 (R, S, h) signatures across {n_files} file(s) -> {dest}")


if __name__ == "__main__":
    main()
