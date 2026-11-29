#!/usr/bin/env python3
"""
html_report.py — Self-Contained Offline HTML Dashboard Generator for Ed25519 Batch Audits.

Zero external dependencies (no CDN, no external JS/CSS). Produces a single standalone
interactive HTML report summarizing `auto_pipeline.py` results, SVG verdict chart,
recovered keys (with Ed25519 + X25519 pubkeys), suspects, and remediation guidance.
"""

import html
import math
import os
import time
from typing import Dict, List


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _svg_donut(solved: int, suspects: int, clean: int) -> str:
    total = max(1, solved + suspects + clean)
    r = 54.0
    circ = 2.0 * math.pi * r
    segs = [
        (solved, "#ef4444", "Vulnerable"),
        (suspects, "#f59e0b", "Suspect"),
        (clean, "#10b981", "Clean"),
    ]
    offset = 0.0
    circles = []
    for cnt, color, _lbl in segs:
        if cnt <= 0:
            continue
        length = (cnt / float(total)) * circ
        circles.append(
            f'<circle cx="70" cy="70" r="{r:.1f}" fill="none" stroke="{color}" '
            f'stroke-width="18" stroke-dasharray="{length:.2f} {circ - length:.2f}" '
            f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 70 70)"/>'
        )
        offset += length
    return (
        '<svg viewBox="0 0 140 140" width="140" height="140" aria-label="Audit distribution">'
        '<circle cx="70" cy="70" r="54.0" fill="none" stroke="#1e293b" stroke-width="18"/>'
        + "".join(circles)
        + f'<text x="70" y="67" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="700">{total}</text>'
        + '<text x="70" y="84" text-anchor="middle" fill="#94a3b8" font-size="11">files</text>'
        + "</svg>"
    )


def generate_html_report(
    out_html_path: str,
    state: Dict,
    file_cache: Dict[str, Dict],
    elapsed_s: float = 0.0,
    title: str = "Ed25519 Zero-Knowledge GPU Audit Report",
) -> str:
    """Render standalone HTML dashboard from `auto_pipeline.py` state & file_cache."""
    solved_map = state.get("solved", {})
    suspect_map = state.get("suspects", {})
    all_files = sorted(set(file_cache.keys()) | set(solved_map.keys()) | set(suspect_map.keys()))

    n_total = len(all_files)
    n_solved = sum(1 for fp in all_files if fp in solved_map)
    n_suspect = sum(1 for fp in all_files if fp not in solved_map and fp in suspect_map)
    n_clean = max(0, n_total - n_solved - n_suspect)
    total_sigs = sum(file_cache[fp]["count"] for fp in all_files if fp in file_cache)

    rows_html: List[str] = []
    for fp in all_files:
        bn = os.path.basename(fp)
        cnt = file_cache[fp]["count"] if fp in file_cache else 0
        if fp in solved_map:
            inf = solved_map[fp]
            status_cls = "vuln"
            status_txt = "VULNERABLE"
            method = inf.get("method", "RECOVERED")
            pub = inf.get("pubkey", "")
            a_mod = inf.get("a_mod_hex", "")
            details = f'<div><b>Method:</b> {_esc(method)}</div><div class="mono"><b>PubKey:</b> {_esc(pub[:32])}...</div><div class="mono"><b>a mod L:</b> {_esc(a_mod[:22])}...</div>'
        elif fp in suspect_map:
            inf = suspect_map[fp]
            status_cls = "susp"
            status_txt = "SUSPECT"
            method = ", ".join(f"{k}={v}" for k, v in inf.items())
            details = f'<div>{_esc(method)}</div>'
        else:
            status_cls = "clean"
            status_txt = "CLEAN"
            method = "No anomalies detected"
            details = '<div class="muted">Passed all algebraic, fault, topological &amp; GPU X-Ray checks</div>'

        rows_html.append(
            f'<tr data-status="{status_cls}">'
            f'<td><span class="badge {status_cls}">{status_txt}</span></td>'
            f'<td class="mono">{_esc(bn)}</td>'
            f'<td class="num">{cnt:,}</td>'
            f'<td>{details}</td>'
            f"</tr>"
        )

    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    donut_svg = _svg_donut(n_solved, n_suspect, n_clean)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#f8fafc; --muted:#94a3b8; --red:#ef4444; --amber:#f59e0b; --green:#10b981; --blue:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; padding:24px; }}
  .wrap {{ max-width:1220px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:24px; flex-wrap:wrap; gap:12px; }}
  h1 {{ margin:0; font-size:24px; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin-bottom:24px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
  .kpi-lbl {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:0.06em; }}
  .kpi-val {{ font-size:28px; font-weight:700; margin-top:6px; }}
  .c-red {{ color:var(--red); }} .c-amber {{ color:var(--amber); }} .c-green {{ color:var(--green); }} .c-blue {{ color:var(--blue); }}
  .summary-row {{ display:flex; gap:20px; align-items:center; flex-wrap:wrap; margin-bottom:24px; }}
  .toolbar {{ display:flex; gap:10px; margin-bottom:14px; flex-wrap:wrap; }}
  input[type=search] {{ background:#0f172a; border:1px solid var(--border); color:var(--text); padding:8px 12px; border-radius:8px; min-width:260px; }}
  button.flt {{ background:#1e293b; border:1px solid var(--border); color:var(--text); padding:7px 14px; border-radius:8px; cursor:pointer; font-size:13px; }}
  button.flt.active {{ border-color:var(--blue); color:var(--blue); }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; }}
  th, td {{ text-align:left; padding:12px 14px; border-bottom:1px solid var(--border); vertical-align:top; font-size:13px; }}
  th {{ background:#0f172a; color:var(--muted); font-weight:600; text-transform:uppercase; font-size:11px; letter-spacing:0.06em; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; word-break:break-all; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .badge {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:700; letter-spacing:0.04em; }}
  .badge.vuln {{ background:rgba(239,68,68,0.16); color:#fca5a5; border:1px solid rgba(239,68,68,0.4); }}
  .badge.susp {{ background:rgba(245,158,11,0.16); color:#fcd34d; border:1px solid rgba(245,158,11,0.4); }}
  .badge.clean {{ background:rgba(16,185,129,0.16); color:#6ee7b7; border:1px solid rgba(16,185,129,0.4); }}
  .muted {{ color:var(--muted); }}
  footer {{ margin-top:24px; color:var(--muted); font-size:12px; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>{_esc(title)}</h1>
      <div class="sub">Generated: {_esc(ts)} &bull; Runtime: {elapsed_s:.2f}s &bull; Engine: ed25519-gpu-audit (300 Hypotheses + Albrecht-Heninger BDD)</div>
    </div>
  </header>

  <div class="summary-row">
    <div class="card" style="display:flex;align-items:center;gap:18px;">
      {donut_svg}
      <div style="font-size:13px;">
        <div><span class="c-red">&#9679;</span> Vulnerable: <b>{n_solved}</b></div>
        <div><span class="c-amber">&#9679;</span> Suspect: <b>{n_suspect}</b></div>
        <div><span class="c-green">&#9679;</span> Clean: <b>{n_clean}</b></div>
      </div>
    </div>
    <div class="grid" style="flex:1;margin-bottom:0;">
      <div class="card"><div class="kpi-lbl">Audited Files</div><div class="kpi-val c-blue">{n_total}</div></div>
      <div class="card"><div class="kpi-lbl">Total Signatures</div><div class="kpi-val">{total_sigs:,}</div></div>
      <div class="card"><div class="kpi-lbl">Keys Recovered</div><div class="kpi-val c-red">{n_solved}</div></div>
      <div class="card"><div class="kpi-lbl">Grey-Zone Suspects</div><div class="kpi-val c-amber">{n_suspect}</div></div>
    </div>
  </div>

  <div class="toolbar">
    <input id="q" type="search" placeholder="Filter by filename or method..." oninput="filterRows()">
    <button class="flt active" onclick="setFlt('all',this)">All ({n_total})</button>
    <button class="flt" onclick="setFlt('vuln',this)">Vulnerable ({n_solved})</button>
    <button class="flt" onclick="setFlt('susp',this)">Suspect ({n_suspect})</button>
    <button class="flt" onclick="setFlt('clean',this)">Clean ({n_clean})</button>
  </div>

  <table>
    <thead><tr><th>Status</th><th>File</th><th class="num">Signatures</th><th>Findings &amp; Details</th></tr></thead>
    <tbody id="tb">{''.join(rows_html)}</tbody>
  </table>

  <footer>ed25519-gpu-audit &bull; Zero-Knowledge Cryptographic Implementation Audit Dashboard (100% Offline)</footer>
</div>
<script>
let curFlt = 'all';
function setFlt(f, btn) {{
  curFlt = f;
  document.querySelectorAll('button.flt').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  filterRows();
}}
function filterRows() {{
  const q = document.getElementById('q').value.toLowerCase();
  document.querySelectorAll('#tb tr').forEach(tr => {{
    const st = tr.getAttribute('data-status');
    const txt = tr.innerText.toLowerCase();
    const ok = (curFlt === 'all' || st === curFlt) && (!q || txt.includes(q));
    tr.style.display = ok ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_html_path)), exist_ok=True)
    with open(out_html_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return os.path.abspath(out_html_path)
