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
    Parse a raw serialized Solana transaction (Legacy, Versioned v0, or Versioned v1 / SIMD-0385)
    into a list of Ed25519 signature dicts: {pubkey_b58, pubkey_hex, R_hex, S_int, h_int, valid}.
    """
    if len(raw_tx) < 68:
        return []

    # Solana Transaction v1 (SIMD-0385, live on Mainnet Sep 2026):
    #   byte 0     : 0x81 version marker
    #   byte 1     : num_required_signatures
    #   byte 2     : num_readonly_signed_accounts
    #   byte 3     : num_readonly_unsigned_accounts
    #   bytes 4..7 : config_mask (u32 LE)
    #   bytes 8..39: lifetime_specifier (32-byte blockhash)
    #   byte 40    : num_instructions
    #   byte 41    : num_addresses
    #   bytes 42.. : inline 32-byte account keys (first num_req_sigs are signers)
    #   tail       : num_req_sigs * 64-byte Ed25519 signatures (message = raw_tx[:-num_req_sigs*64])
    if raw_tx[0] == 0x81:
        num_req_sigs = raw_tx[1]
        if num_req_sigs == 0 or len(raw_tx) < 42 + num_req_sigs * 96:
            return []
        num_keys = raw_tx[41]
        msg_end = len(raw_tx) - num_req_sigs * 64
        if num_keys < num_req_sigs or 42 + num_keys * 32 > msg_end:
            return []
        message_bytes = raw_tx[:msg_end]
        sigs = [raw_tx[msg_end + i * 64 : msg_end + (i + 1) * 64] for i in range(num_req_sigs)]
        keys_offset = 42
        num_sigs = num_req_sigs
    else:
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
        keys_offset = m_off

    out = []
    for i in range(min(num_sigs, num_req_sigs)):
        sig = sigs[i]
        # Skip all-zero placeholder signatures
        if sig == b"\x00" * 64:
            continue
        A_bytes = message_bytes[keys_offset + i * 32 : keys_offset + (i + 1) * 32]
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
                exp_wait = base_backoff * (2.0 ** attempt)
                try:
                    wait_s = max(float(ra), exp_wait) if ra else exp_wait
                except ValueError:
                    wait_s = exp_wait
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
    records: List[Dict],
    out_file: str = "",
    out_dir: str = "",
    filter_pubkey: str = "",
    with_slot: bool = False,
) -> Tuple[int, int]:
    """Write extracted (R, S, h[, slot]) rows to a single CSV or grouped per-signer CSVs in out_dir."""
    if filter_pubkey:
        records = [r for r in records if r["pubkey_b58"] == filter_pubkey or r["pubkey_hex"] == filter_pubkey.lower()]

    header = ["R", "S", "h", "slot"] if with_slot else ["R", "S", "h"]

    def _fmt_row(r: Dict) -> List[str]:
        base = [r["R_hex"], hex(r["S_int"]), hex(r["h_int"])]
        if with_slot:
            base.append(str(r.get("slot", 0)))
        return base

    if out_file:
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        with open(out_file, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for r in records:
                w.writerow(_fmt_row(r))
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
                    w.writerow(header)
                for r in rows:
                    w.writerow(_fmt_row(r))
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


def rpc_batch_call(
    rpc_url: str,
    calls: List[Tuple[str, list]],
    timeout: float = 30.0,
    max_retries: int = 6,
    base_backoff: float = 1.0,
) -> List[Optional[dict]]:
    """Send a JSON-RPC batch of calls in ONE HTTP request with 429/5xx backoff."""
    if not calls:
        return []
    if len(calls) == 1:
        return [rpc_call(rpc_url, calls[0][0], calls[0][1], timeout=timeout, max_retries=max_retries, base_backoff=base_backoff)]
    payload_arr = [
        {"jsonrpc": "2.0", "id": i, "method": m, "params": p}
        for i, (m, p) in enumerate(calls)
    ]
    payload = json.dumps(payload_arr).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            rpc_url, data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "ed25519-gpu-audit/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
            if isinstance(raw_resp, list):
                results: List[Optional[dict]] = [None] * len(calls)
                rate_limited = False
                for item in raw_resp:
                    idx = item.get("id")
                    if not isinstance(idx, int) or not (0 <= idx < len(calls)):
                        continue
                    if "error" in item:
                        err_s = str(item["error"]).lower()
                        if "429" in err_s or "rate" in err_s or "too many" in err_s:
                            rate_limited = True
                    else:
                        results[idx] = item.get("result")
                if rate_limited and attempt < max_retries:
                    wait_s = min(30.0, base_backoff * (2.0 ** attempt))
                    print(f"  [BATCH 429] retry {attempt + 1}/{max_retries} in {wait_s:.1f}s...")
                    time.sleep(wait_s)
                    continue
                return results
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                # Helius Free / public RPCs reject batches > RPS limit -> immediately fall back to single calls!
                print(f"  [BATCH HTTP 429] Batch exceeds RPC rate limit -> falling back to single calls...")
                break
            if e.code in (502, 503, 504) and attempt < max_retries:
                wait_s = max(0.5, min(60.0, base_backoff * (2.0 ** attempt)))
                print(f"  [BATCH HTTP {e.code}] retry {attempt + 1}/{max_retries} in {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue
            break
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < max_retries:
                wait_s = min(30.0, base_backoff * (2.0 ** attempt))
                time.sleep(wait_s)
                continue
            break
    # Fallback to individual calls if batching is rejected by RPC
    out: List[Optional[dict]] = []
    for m, p in calls:
        try:
            out.append(rpc_call(rpc_url, m, p, timeout=timeout, max_retries=max_retries, base_backoff=base_backoff))
        except Exception:
            out.append(None)
    return out


def stream_address_sigs_rpc(
    rpc_url: str,
    address: str,
    out_file: str = "",
    out_dir: str = "",
    limit: int = 0,
    chunk_size: int = 100,
    batch_size: int = 20,
    delay_s: float = 0.15,
    verify: bool = False,
    max_retries: int = 6,
    all_signers: bool = False,
    no_resume: bool = False,
    with_slot: bool = False,
) -> Tuple[int, int]:
    """
    Streaming, chunked, crash-safe Solana address downloader:
      - Fetches `chunk_size` tx signatures at a time (never hangs on large --limit!).
      - Downloads raw transactions in JSON-RPC batches of `batch_size`.
      - Immediately appends & flushes parsed (R, S, h) rows to disk after EVERY chunk.
      - Saves resume cursor (`<dest>.cursor.json`) so Ctrl+C / restart resumes seamlessly.
      - `limit == 0` means download ALL available history until exhausted.
    """
    dest_base = out_file if out_file else os.path.join(out_dir, f"{address}.cursor")
    cursor_path = dest_base + ".cursor.json"
    before = None
    total_txs = 0
    total_saved = 0
    total_parsed = 0

    if not no_resume and os.path.isfile(cursor_path):
        try:
            with open(cursor_path, "r", encoding="utf-8") as cf:
                c_obj = json.load(cf)
            before = c_obj.get("before")
            total_txs = int(c_obj.get("total_txs", 0))
            total_saved = int(c_obj.get("total_saved", 0))
            print(f"[RESUME] Continuing from cursor {str(before)[:16]}... (already fetched {total_txs} txs, saved {total_saved} sigs)")
        except Exception:
            before = None

    if out_file:
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        if not os.path.exists(out_file) or no_resume:
            with open(out_file, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["R", "S", "h", "slot"] if with_slot else ["R", "S", "h"])

    lim_str = "ALL" if limit <= 0 else str(limit)
    print(f"[STREAM] Downloading {address} | limit={lim_str} | chunk={chunk_size} | batch={batch_size} | delay={delay_s}s")

    while limit <= 0 or total_txs < limit:
        page_lim = chunk_size if limit <= 0 else min(chunk_size, limit - total_txs)
        cfg = {"limit": min(1000, page_lim)}
        if before:
            cfg["before"] = before
        sig_infos = rpc_call(rpc_url, "getSignaturesForAddress", [address, cfg], max_retries=max_retries)
        if not sig_infos:
            print("[STREAM] Reached end of transaction history.")
            break

        chunk_records: List[Dict] = []
        tx_sigs = [info["signature"] for info in sig_infos]
        for b_start in range(0, len(tx_sigs), max(1, batch_size)):
            b_sigs = tx_sigs[b_start : b_start + max(1, batch_size)]
            calls = [
                ("getTransaction", [ts, {"encoding": "base64", "maxSupportedTransactionVersion": 1}])
                for ts in b_sigs
            ]
            res_list = rpc_batch_call(rpc_url, calls, max_retries=max_retries)
            for tx_res in res_list:
                if tx_res and isinstance(tx_res.get("transaction"), list):
                    try:
                        tx_slot = tx_res.get("slot", 0)
                        raw = base64.b64decode(tx_res["transaction"][0])
                        recs = parse_solana_raw_tx(raw, verify=verify)
                        if verify:
                            recs = [r for r in recs if r["valid"]]
                        for r in recs:
                            r["slot"] = tx_slot
                        total_parsed += len(recs)
                        if all_signers:
                            chunk_records.extend(recs)
                        else:
                            chunk_records.extend(r for r in recs if r["pubkey_b58"] == address)
                    except Exception:
                        continue
            if delay_s > 0:
                time.sleep(delay_s)

        # Immediately flush this chunk to disk!
        if chunk_records:
            if out_file:
                with open(out_file, "a", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    for r in chunk_records:
                        row_v = [r["R_hex"], hex(r["S_int"]), hex(r["h_int"])]
                        if with_slot:
                            row_v.append(str(r.get("slot", 0)))
                        w.writerow(row_v)
            elif out_dir:
                write_grouped_csvs(chunk_records, out_dir=out_dir, with_slot=with_slot)

        total_txs += len(sig_infos)
        total_saved += len(chunk_records)
        before = sig_infos[-1]["signature"]

        # Save crash-safe resume cursor after every chunk
        with open(cursor_path + ".tmp", "w", encoding="utf-8") as cf:
            json.dump({"before": before, "total_txs": total_txs, "total_saved": total_saved}, cf)
        os.replace(cursor_path + ".tmp", cursor_path)

        print(f"  [CHUNK SAVED] txs={total_txs} (+{len(sig_infos)}) | saved_sigs={total_saved} (+{len(chunk_records)}) | total_parsed={total_parsed}", flush=True)
        if len(sig_infos) < cfg["limit"]:
            print("[STREAM] Reached end of transaction history.")
            break

    if total_parsed > 0 and total_saved == 0 and not all_signers:
        print(f"  [INFO] Parsed {total_parsed} valid signer(s), but 0 were signed by {address} "
              f"(likely incoming-only txs, PDA, or program account; use --all-signers --out-dir ./sol_sigs).")
    return total_saved, total_txs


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
    print("=== SOLANA ED25519 TRANSACTION PARSER SELF-TEST (LEGACY + VERSIONED v0 + VERSIONED v1) ===")
    a_true = ed.clamp_scalar(secrets.randbits(256))
    a_mod = a_true % ED_L
    A_bytes = ed.encode_point(ed.point_mul(a_mod, ed.ED_B))
    A_b58 = b58encode(A_bytes)

    for tx_type in ("LEGACY", "VERSIONED_V0", "VERSIONED_V1"):
        blockhash = secrets.token_bytes(32)
        if tx_type == "VERSIONED_V1":
            # SIMD-0385 v1 layout: 0x81 | header(1,0,1) | config_mask(4B) | blockhash(32B) | n_ix(0) | n_keys(2) | keys | tail sigs
            msg_bytes = bytes([0x81, 1, 0, 1]) + (b"\x00" * 4) + blockhash + bytes([0, 2]) + A_bytes + (b"\x00" * 32)
        else:
            prefix = b"\x80" if tx_type == "VERSIONED_V0" else b""
            header = bytes([1, 0, 1])
            keys = encode_compact_u16(2) + A_bytes + (b"\x00" * 32)
            instrs = encode_compact_u16(0)
            alt = encode_compact_u16(0) if tx_type == "VERSIONED_V0" else b""
            msg_bytes = prefix + header + keys + blockhash + instrs + alt

        # Sign msg_bytes with RFC 8032 Ed25519
        r_k = secrets.randbelow(ED_L - 1) + 1
        R_bytes = ed.encode_point(ed.point_mul(r_k, ed.ED_B))
        h_true = ed.ed25519_challenge(R_bytes, A_bytes, msg_bytes)
        S_true = (r_k + h_true * a_mod) % ED_L
        sig_64 = R_bytes + S_true.to_bytes(32, "little")

        raw_tx = (msg_bytes + sig_64) if tx_type == "VERSIONED_V1" else (encode_compact_u16(1) + sig_64 + msg_bytes)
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
    ap.add_argument("--limit", type=int, default=0, help="Max transactions to fetch for --address (0 = ALL history in chunks)")
    ap.add_argument("--chunk-size", type=int, default=50, help="Transactions per saved chunk (default: 50)")
    ap.add_argument("--batch-size", type=int, default=1, help="getTransaction calls per JSON-RPC HTTP batch (default: 1 for Helius Free / public RPC)")
    ap.add_argument("--delay", type=float, default=0.12, help="Delay between RPC requests in seconds (default: 0.12 ~8 req/s)")
    ap.add_argument("--retries", type=int, default=6, help="Max retries with exponential backoff on HTTP 429/5xx (default: 6)")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing .cursor.json and start from newest tx")
    ap.add_argument("--out", type=str, default="", help="Output single CSV path (R,S,h)")
    ap.add_argument("--out-dir", type=str, default="", help="Output directory for per-signer CSVs")
    ap.add_argument("--verify", action="store_true", help="Cryptographically verify every parsed signature ([S]B == R+[h]A)")
    ap.add_argument("--all-signers", action="store_true", help="Keep signatures of ALL signers in fetched txs (not only --address)")
    ap.add_argument("--with-slot", action="store_true", help="Include 4th CSV column `slot` (enables H48 slot-correlation audit)")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic Legacy & Versioned v0 self-test")
    args = ap.parse_args()

    if args.self_test or (not args.file and not args.rpc and not args.address and args.slot < 0):
        run_self_test()
        return

    if not args.rpc and not args.file:
        args.rpc = _load_env_rpc()
        if args.rpc:
            print("[ENV] Loaded RPC URL from environment / .env")

    if args.rpc and args.address and not args.file:
        out_f = args.out
        out_d = args.out_dir
        if not out_f and not out_d:
            if args.all_signers:
                out_d = f"sol_sigs_{args.address[:8]}"
            else:
                out_f = f"{args.address}.csv"
        n_saved, n_txs = stream_address_sigs_rpc(
            args.rpc, args.address, out_file=out_f, out_dir=out_d,
            limit=args.limit, chunk_size=args.chunk_size, batch_size=args.batch_size,
            delay_s=args.delay, verify=args.verify, max_retries=args.retries,
            all_signers=args.all_signers, no_resume=args.no_resume, with_slot=args.with_slot,
        )
        dest = os.path.abspath(out_f if out_f else out_d)
        print(f"[DONE] Streamed {n_txs} txs -> saved {n_saved} Ed25519 (R, S, h) signatures -> {dest}")
        return

    records: List[Dict] = []
    if args.file:
        records = parse_offline_file(args.file, verify=args.verify)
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
