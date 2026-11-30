#!/usr/bin/env python3
"""
auto_pipeline.py — Fire-and-Forget Resumable Multi-Echelon Cross-File Audit Pipeline for Ed25519.

Features:
  - Resumable JSON checkpointing (`ed25519_pipeline_state.json`)
  - Echelon 0: Cross-Key Nonce Reuse (2-pair exact R_A == R_B across files) + Dynamic Recovered
               Nonce Cascade (`known_r_pool`: even 1 shared R unlocks another file in O(1)!)
  - Echelon 1: Same-Key Nonce Reuse + Linear Step + Interdisciplinary Geo/Topo/Chaos (OT + RQA + TDA)
  - Echelon 2: Adaptive Native C++ `fast_dual_gen` (mod L) + GPU 2^23 cuFFT X-Ray (HARPS CCF,
               DEEP_MF, K=4 OMP, Horne stack, auto --dead-zone >=1k sigs, learned --lsb/--full-bits)
  - Echelon 3: Deep Escalation (BKZ-36 --insane-xray + --lsb + --full-bits on suspects & remaining files)
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed
import ed25519_auto_audit as ea
import ed25519_advanced_hypotheses as adv
import ed25519_x100_solvers as x100
import ed25519_research_complete as res_comp
import html_report as hrep
import toroidal_topo_chaos as ttc

ED_L = ed.ED_L


def harvest_nonces_ed(fpath: str, a_mod: int, data: Dict, known_r_pool: Dict[str, Tuple[int, str]]) -> int:
    added = 0
    bn = os.path.basename(fpath)
    for rh, s, h in zip(data["R_hex_list"], data["S_list"], data["h_list"]):
        if rh not in known_r_pool:
            r_k = (s - h * a_mod) % ED_L
            known_r_pool[rh] = (r_k, bn)
            added += 1
    return added


def try_unlock_ed(data: Dict, known_r_pool: Dict[str, Tuple[int, str]]) -> Optional[Tuple[int, str]]:
    if not known_r_pool:
        return None
    for rh, s, h in zip(data["R_hex_list"], data["S_list"], data["h_list"]):
        if rh in known_r_pool and h != 0:
            r_k, src = known_r_pool[rh]
            a_cand = ((s - r_k) * pow(h, -1, ED_L)) % ED_L
            if ea.verify_ed25519_key(a_cand, data, 4):
                return a_cand, f"CROSS_FILE_CASCADE (R harvested from {src})"
    return None


def cross_file_2pair_scan_ed(file_cache: Dict[str, Dict]) -> List[Tuple[str, int, str]]:
    """H32 + N36: Generalized Cross-Key Nonce Reuse Graph (handles 2-key pairs & K-key cycles mod L)."""
    rec = adv.check_cross_key_reuse_graph(file_cache, ea.verify_ed25519_key)
    return [(fp, a, m) for fp, (a, m) in rec.items()]


def save_state(path: str, state: Dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description="Ed25519 Fire-and-Forget Resumable Multi-Echelon Pipeline")
    ap.add_argument("target", help="Directory of Ed25519 CSV/TXT/JSONL files (or single file)")
    ap.add_argument("--state", type=str, default="ed25519_pipeline_state.json")
    ap.add_argument("--hits", type=str, default="ed25519_pipeline_hits.txt")
    ap.add_argument("--report", type=str, default="ed25519_pipeline_report.txt")
    ap.add_argument("--html", type=str, default="ed25519_pipeline_report.html", help="Standalone offline HTML dashboard output path")
    ap.add_argument("--thorough", action="store_true", help="Enable --lsb and --full-bits already in Echelon 2")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if os.path.isdir(args.target):
        files = sorted(
            os.path.join(args.target, fn)
            for fn in os.listdir(args.target)
            if os.path.isfile(os.path.join(args.target, fn))
            and fn.lower().endswith((".csv", ".txt", ".jsonl"))
        )
    elif os.path.isfile(args.target):
        files = [args.target]
    else:
        print(f"ERROR: Target not found: {args.target}")
        sys.exit(1)

    if not args.no_resume and os.path.isfile(args.state):
        with open(args.state, "r", encoding="utf-8") as f:
            state = json.load(f)
    else:
        state = {
            "solved": {}, "e1_done": [], "e2_done": [], "e3_done": [],
            "suspects": {}, "knowledge": {"lsb": False, "full_bits": False},
        }

    file_cache: Dict[str, Dict] = {}
    for fp in files:
        d = ed.load_ed25519_file(fp)
        if d["count"] >= 5:
            file_cache[fp] = d
    ordered = sorted(file_cache.keys(), key=lambda f: file_cache[f]["count"])
    print(f"=== ED25519 AUTO-PIPELINE: {len(ordered)} files | thorough={args.thorough} ===")

    known_r_pool: Dict[str, Tuple[int, str]] = {}
    for fp, inf in state["solved"].items():
        if fp in file_cache:
            harvest_nonces_ed(fp, int(inf["a_mod_hex"], 16), file_cache[fp], known_r_pool)

    def record_hit(fp: str, a_mod: int, method: str, defect: Optional[Dict] = None) -> None:
        if fp in state["solved"]:
            return
        a_full, is_cl = ea.lift_clamped_scalar(a_mod)
        pub = ed.scalar_to_pubkey_hex(a_mod)
        state["solved"][fp] = {
            "a_mod_hex": f"0x{a_mod:064x}",
            "a_clamped_hex": f"0x{a_full:064x}",
            "clamped": is_cl, "pubkey": pub, "method": method,
        }
        det = f"a_mod_L   : 0x{a_mod:064x}\na_clamped : 0x{a_full:064x} (clamped={is_cl})\npubkey_A  : {pub}\nMethod    : {method}"
        ea.append_hit_log(args.hits, fp, method, det)
        print(f"  >>> [SOLVED] {os.path.basename(fp)} | {method} | pub={pub[:16]}...")
        harvest_nonces_ed(fp, a_mod, file_cache[fp], known_r_pool)
        # Cascade unlock any remaining file sharing even 1 R!
        changed = True
        while changed:
            changed = False
            for ofp in ordered:
                if ofp in state["solved"]:
                    continue
                unlk = try_unlock_ed(file_cache[ofp], known_r_pool)
                if unlk is not None:
                    a_o, m_o = unlk
                    af_o, cl_o = ea.lift_clamped_scalar(a_o)
                    pub_o = ed.scalar_to_pubkey_hex(a_o)
                    state["solved"][ofp] = {
                        "a_mod_hex": f"0x{a_o:064x}", "a_clamped_hex": f"0x{af_o:064x}",
                        "clamped": cl_o, "pubkey": pub_o, "method": m_o,
                    }
                    ea.append_hit_log(args.hits, ofp, m_o, f"a_clamped : 0x{af_o:064x}\npubkey_A  : {pub_o}")
                    print(f"  >>> [CASCADE UNLOCK!] {os.path.basename(ofp)} | {m_o}")
                    harvest_nonces_ed(ofp, a_o, file_cache[ofp], known_r_pool)
                    changed = True
        if defect:
            if defect.get("lsb"):
                state["knowledge"]["lsb"] = True
            if defect.get("full_bits"):
                state["knowledge"]["full_bits"] = True
        save_state(args.state, state)

    # Echelon 0: N31 pubkey merge, X45-X47 related pubkeys, H32/N29/N30/N36 reuse graph, X41/X42 cross-key faults & X43 triads
    for mk, md in res_comp.merge_same_pubkey_datasets_ed(file_cache).items():
        print(f"  [E0 N31 MERGED PUBKEY] {mk} -> {md['count']} combined sigs from {len(md['source_files'])} files")
    for w1, w2, kind in x100.find_related_pubkeys_ed(file_cache):
        print(f"  [E0 RELATED PUBKEYS] {os.path.basename(w1)} <-> {os.path.basename(w2)} | {kind}")
    for wa, wb, wc, idxs in res_comp.check_cross_key_additive_triads_ed(file_cache):
        print(f"  [E0 X43 CROSS-KEY TRIAD] R_{os.path.basename(wc)}[{idxs[2]}] = R_{os.path.basename(wa)}[{idxs[0]}] + R_{os.path.basename(wb)}[{idxs[1]}]")
    for fp, a_k, m_s in cross_file_2pair_scan_ed(file_cache):
        record_hit(fp, a_k, m_s)
    for fp, (a_k, m_s) in res_comp.check_cross_key_fault_graph_ed(file_cache, ea.verify_ed25519_key).items():
        record_hit(fp, a_k, m_s)
    for fp, (a_k, m_s) in res_comp.check_cross_file_slot_diff_graph_ed(file_cache, ea.verify_ed25519_key).items():
        record_hit(fp, a_k, m_s)

    # Echelon 1: Nonce reuse, Linear step, Geo/Topo/Chaos
    e1_set: Set[str] = set(state["e1_done"])
    for fp in ordered:
        if fp in state["solved"] or fp in e1_set:
            continue
        d = file_cache[fp]
        a_low8, tor_info = ea.check_low_order_and_torsion_ed(d)
        if a_low8 is not None:
            record_hit(fp, a_low8, "E1_ED25519_LOW_ORDER_R_E8_1SIG")
        else:
            a_nr = ea.check_nonce_reuse_ed(d)
            if a_nr is not None:
                record_hit(fp, a_nr, "E1_ED25519_NONCE_REUSE")
            else:
                flt = ea.check_fault_or_small_diff_ed(d)
                if flt is not None:
                    record_hit(fp, flt[0], f"E1_{flt[1]}")
                else:
                    lcg = ea.check_linear_or_lcg_ed(d)
                    if lcg is not None:
                        record_hit(fp, lcg[1], f"E1_{lcg[0]}")
                    else:
                        geo = ttc.run_interdisciplinary_scan(d["R_int_list"], d["S_list"], d["t_list"], d["u_list"])
                        if geo["anomaly"] or tor_info["torsion_cnt"] > 0 or tor_info["non_canonical_s"] > 0:
                            state["suspects"][fp] = {"geo": geo["anomaly"], "torsion": tor_info["torsion_cnt"], "n": d["count"]}
        e1_set.add(fp)
        state["e1_done"] = sorted(e1_set)
        save_state(args.state, state)

    # Echelon 1.5: Unsupervised 20D Structural Clustering & Multivariate Anomaly Triage
    try:
        import structure_assistant as sa

        unsolved_elig = [fp for fp in ordered if fp not in state["solved"] and file_cache[fp]["count"] >= 64]
        sa_res = None
        if len(unsolved_elig) >= 2:
            sa_res = sa.analyze_directory_files(unsolved_elig)
            print(f"  [E1.5 STRUCTURE ASSISTANT] files={len(sa_res['items'])} | clusters={sa_res['n_clusters']} | anomalies={sa_res['n_anomalies']}")
            for it in sa_res["items"]:
                if it["is_anomaly"]:
                    fp_a = it["path"]
                    state["suspects"].setdefault(fp_a, {"n": it["count"]})
                    state["suspects"][fp_a]["struct_score"] = round(it["anomaly_score"], 2)
                    state["suspects"][fp_a]["struct_cluster"] = it["cluster"]
                    state["suspects"][fp_a]["struct_drivers"] = ", ".join(it["top_drivers"])
                    print(f"  >>> [E1.5 STRUCT ANOMALY] {it['label']} (score={it['anomaly_score']:.2f}, CL#{it['cluster']}): {', '.join(it['top_drivers'])}")
        elif len(unsolved_elig) == 1 and file_cache[unsolved_elig[0]]["count"] >= 256:
            fp_one = unsolved_elig[0]
            sa_res = sa.analyze_intra_file_windows(file_cache[fp_one], window_size=128, step_size=128)
            print(f"  [E1.5 STRUCTURE ASSISTANT] windows={len(sa_res['items'])} | clusters={sa_res['n_clusters']} | anomalies={sa_res['n_anomalies']} | shifts={len(sa_res.get('regime_shifts', []))}")
            if sa_res["n_anomalies"] > 0:
                top_w = max(sa_res["items"], key=lambda z: z["anomaly_score"])
                state["suspects"].setdefault(fp_one, {"n": file_cache[fp_one]["count"]})
                state["suspects"][fp_one]["struct_win_anoms"] = sa_res["n_anomalies"]
                state["suspects"][fp_one]["struct_top_win"] = f"{top_w['label']} (score={top_w['anomaly_score']:.2f}: {', '.join(top_w['top_drivers'])})"
                print(f"  >>> [E1.5 STRUCT WINDOW ANOMALY] {os.path.basename(fp_one)}: {sa_res['n_anomalies']} anomalous window(s)")
        if sa_res is not None and args.html:
            cl_html = os.path.splitext(args.html)[0] + "_clusters.html"
            out_cl = sa.generate_structure_html_report(cl_html, sa_res)
            print(f"  [E1.5 STRUCTURE ASSISTANT] Saved 2D PCA Cluster Map -> {out_cl}")
        save_state(args.state, state)
    except Exception:
        pass

    # Echelon 2 & 3: Adaptive GPU X-Ray
    e2_set: Set[str] = set(state["e2_done"])
    for fp in ordered:
        if fp in state["solved"] or fp in e2_set:
            continue
        d = file_cache[fp]
        if d["count"] >= 60:
            kb = state["knowledge"]
            br = ea.fast_gpu_dual_xray_ed(
                d["t_list"], d["u_list"],
                ultra_xray=True,
                lsb_scan=(args.thorough or kb["lsb"]),
                full_bits=(args.thorough or kb["full_bits"]),
            )
            if br["verdict"] != "CLEAN":
                w0, w1 = br["win_slice"]
                sl_t, sl_u = d["t_list"][w0:w1], d["u_list"][w0:w1]
                v = br["verdict"]
                if v == "MSB_LEAK":
                    sol = ea.solve_msb_bkz_ed(sl_t, sl_u, d, d_approx=br["d_approx"])
                    if sol:
                        record_hit(fp, sol[0], f"E2_XRAY_MSB_{sol[1]}b")
                elif v.startswith("MODULAR_"):
                    hc = int(v.split("LSB_C=")[1].split()[0]) if "LSB_C=" in v else 64
                    sol = ea.solve_small_cdiv_ed(sl_t, sl_u, d, d_approx=br["d_approx"], hint_c=hc)
                    if sol:
                        record_hit(fp, sol[0], f"E2_XRAY_LSB_C={sol[1]}_r0={sol[2]}", {"lsb": True})
                elif v.startswith("EXT_MIDBIT_SHIFT"):
                    sh = int(v.replace("EXT_MIDBIT_SHIFT", ""))
                    mul_s = 1 << sh
                    sol = ea.solve_msb_bkz_ed([(t * mul_s) % ED_L for t in sl_t], [(u * mul_s) % ED_L for u in sl_u], d, d_approx=br["d_approx"])
                    if sol:
                        record_hit(fp, sol[0], f"E2_XRAY_{v}", {"full_bits": True})
            elif br.get("suspect"):
                state["suspects"][fp] = {"h1": br["snr_h1"], "hs": br["hs_snr"], "n": d["count"]}
        e2_set.add(fp)
        state["e2_done"] = sorted(e2_set)
        save_state(args.state, state)

    e3_set: Set[str] = set(state["e3_done"])
    for fp in ordered:
        if fp in state["solved"] or fp in e3_set:
            continue
        d = file_cache[fp]
        is_susp = fp in state["suspects"]
        if d["count"] >= 60 and (is_susp or not args.thorough):
            br3 = ea.fast_gpu_dual_xray_ed(
                d["t_list"], d["u_list"],
                ultra_xray=True, dead_zone=(d["count"] >= 1000),
                insane_xray=(is_susp and d["count"] < 1000),
                lsb_scan=True, full_bits=True,
            )
            if br3["verdict"] != "CLEAN":
                w0, w1 = br3["win_slice"]
                sl_t, sl_u = d["t_list"][w0:w1], d["u_list"][w0:w1]
                v = br3["verdict"]
                if v == "MSB_LEAK":
                    sol = ea.solve_msb_bkz_ed(sl_t, sl_u, d, d_approx=br3["d_approx"])
                    if sol:
                        record_hit(fp, sol[0], f"E3_XRAY_MSB_{sol[1]}b")
                elif v.startswith("MODULAR_"):
                    hc = int(v.split("LSB_C=")[1].split()[0]) if "LSB_C=" in v else 64
                    sol = ea.solve_small_cdiv_ed(sl_t, sl_u, d, d_approx=br3["d_approx"], hint_c=hc)
                    if sol:
                        record_hit(fp, sol[0], f"E3_XRAY_LSB_C={sol[1]}_r0={sol[2]}", {"lsb": True})
        # 3B: GPU Batched RANSAC-LLL C-Divisor sweep (2^20..2^60, dec, rep128/64/32)
        if fp not in state["solved"]:
            g_res = ea.run_gpu_ransac_cdiv_ed(fp, d, draws_per_c=15000)
            if g_res is not None:
                record_hit(fp, g_res[0], f"E3_GPU_RANSAC_CDIV_{g_res[1]}_r0={g_res[2]}")
        e3_set.add(fp)
        state["e3_done"] = sorted(e3_set)
        save_state(args.state, state)

    dt = time.perf_counter() - t0
    rep_lines = [
        "================================================================================",
        f" ED25519 AUTO-PIPELINE REPORT ({dt:.2f}s) | Solved: {len(state['solved'])}/{len(ordered)}",
        "================================================================================",
    ]
    for fp in ordered:
        bn = os.path.basename(fp)
        if fp in state["solved"]:
            inf = state["solved"][fp]
            rep_lines.append(f" [SOLVED] {bn:28s} | {inf['method']}")
            rep_lines.append(f"          a_clamped : {inf['a_clamped_hex']} (clamped={inf['clamped']})")
            rep_lines.append(f"          pubkey_A  : {inf['pubkey']}")
        else:
            tag = "WAGNER_3BIT_ELIGIBLE" if file_cache[fp]["count"] >= 50000 else "CLEAN "
            rep_lines.append(f" [{tag}] {bn:28s} ({file_cache[fp]['count']} sigs)")
    w_eligible = [fp for fp in ordered if fp not in state["solved"] and file_cache[fp]["count"] >= 50000]
    if w_eligible:
        w_bin = os.path.join(os.path.dirname(SCRIPT_DIR), "build", "ed25519_wagner_3bit_v4")
        rep_lines.append(f"\n[ECHELON 4 — 3.0-BIT ED25519 WAGNER QUEUE (>=50k sigs): `{w_bin}`]:")
        for fp in w_eligible:
            rep_lines.append(f"  {fp}")
    txt = "\n".join(rep_lines) + "\n"
    with open(args.report, "w", encoding="utf-8") as rf:
        rf.write(txt)
    if args.html:
        hpath = hrep.generate_html_report(args.html, state, file_cache, elapsed_s=dt)
        print(f"[HTML DASHBOARD] Saved self-contained report -> {hpath}")
    print("\n" + txt)


if __name__ == "__main__":
    main()
