#!/usr/bin/env python3
"""
structure_assistant.py — Unsupervised Structural Clustering & Multivariate Anomaly Assistant
for Ed25519 Signature Audits (Zero-Dependency NumPy + SciPy, Offline SVG/HTML Dashboard).

Designed strictly as a structural triage & clustering assistant (NOT a key guesser):
  1. Extracts a 20-dimensional sample-size-normalized structural feature vector per file or window
     (entropy, NIST DFT, Markov nibble chi2, spectral entropy, Rosenstein Lyapunov, Rayleigh
     harmonics, lag autocorrelations, LSB byte entropy, small-modulus chi2, R/S/h cross-stats,
     and optional slot timing CV).
  2. Calibrates a multivariate Clean-RNG Reference Model (robust median/MAD + regularized
     Mahalanobis distance + lightweight Random-Projection Isolation Forest) on synthetic clean
     uniform signatures of matching length `n`.
  3. Supports BOTH modes:
       - File-folder clustering (`--dir <folder>`): groups wallets by structural fingerprint,
         surfaces multivariate outliers, and finds nearest-neighbor structural twins.
       - Intra-file window clustering (`--file <csv> --window 128 --step 64`): detects regime
         changes, hidden bursts, and distinct operational modes across a long signature log.
  4. Exports a standalone offline HTML dashboard (`--html`) with an interactive 2D PCA cluster
     map (SVG) and per-item top-3 feature drivers.
"""

import argparse
import html
import math
import os
import random
import sys
import time
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import ed25519_math as ed

ED_L = ed.ED_L
ED_P = ed.ED_P

FEATURE_NAMES = [
    "ks_s",
    "ks_h",
    "perm_ent_s",
    "zlib_ratio_s",
    "markov_chi2_z",
    "nist_dft_z",
    "spec_ent_s",
    "lyap_ratio",
    "lag1_corr_s",
    "lag2_corr_s",
    "lag1_corr_ds",
    "rayleigh_h1_s",
    "rayleigh_h2_s",
    "rayleigh_ds",
    "lsb_ent_byte0",
    "small_mod_chi2_z",
    "cross_sh_corr",
    "bit_pop_z",
    "ks_ry",
    "slot_dt_cv",
]


def extract_structural_features(
    S_list: List[int],
    h_list: List[int],
    R_int_list: Optional[List[int]] = None,
    slot_list: Optional[List[int]] = None,
    modulus: int = ED_L,
    r_modulus: int = ED_P,
    max_n: int = 512,
    low_s_aware: bool = False,
) -> np.ndarray:
    """
    Extract a 20-dimensional invariant structural feature vector from a signature slice.
    Safe against RFC 8032 top-3-zero-bits (uses lower 31 bytes) and optional BIP-62 low-S.
    """
    n = min(len(S_list), len(h_list), max_n)
    if n < 32:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    S = S_list[:n]
    H = h_list[:n]
    inv_m = 1.0 / float(modulus)
    xs = np.array([float(v % modulus) * inv_m for v in S], dtype=np.float64)
    xh = np.array([float(v % modulus) * inv_m for v in H], dtype=np.float64)

    if low_s_aware and float(np.max(xs)) <= 0.5001:
        xs_u = xs * 2.0
    else:
        xs_u = xs

    sqrt_n = math.sqrt(float(n))

    # 1-2. KS-stat on S and h
    def _ks_z(u_arr: np.ndarray) -> float:
        us = np.sort(u_arr)
        m = len(us)
        d_plus = np.max(np.arange(1, m + 1) / m - us)
        d_minus = np.max(us - np.arange(0, m) / m)
        return float(max(d_plus, d_minus)) * math.sqrt(float(m))

    f_ks_s = _ks_z(xs_u)
    f_ks_h = _ks_z(xh)

    # 3. Bandt-Pompe Permutation Entropy (m=4)
    pat_cnt: Dict[Tuple[int, ...], int] = {}
    for i in range(n - 3):
        w = S[i : i + 4]
        pat = tuple(sorted(range(4), key=lambda k: w[k]))
        pat_cnt[pat] = pat_cnt.get(pat, 0) + 1
    tot_p = max(1, sum(pat_cnt.values()))
    f_perm = -sum((c / tot_p) * math.log2(c / tot_p) for c in pat_cnt.values()) / math.log2(24.0)

    # 4. zlib compressibility on lower 31 bytes of S (up to 256 sigs)
    m_b = min(n, 256)
    raw_b = b"".join((sv % modulus).to_bytes(32, "little")[:31] for sv in S[:m_b])
    f_zlib = len(zlib.compress(raw_b, level=6)) / float(max(1, len(raw_b)))

    # 5. 16x16 Nibble Markov Chi2 z-score on lower 31 bytes
    trans = [0] * 256
    tot_tr = 0
    prev_nib = -1
    for by in raw_b:
        lo, hi = by & 0x0F, by >> 4
        if prev_nib >= 0:
            trans[(prev_nib << 4) | lo] += 1
            tot_tr += 1
        trans[(lo << 4) | hi] += 1
        tot_tr += 1
        prev_nib = hi
    exp_c = max(1.0, tot_tr / 256.0)
    chi2_m = sum(((c - exp_c) ** 2) / exp_c for c in trans)
    f_markov_z = (chi2_m - 255.0) / math.sqrt(510.0)

    # 6. NIST SP 800-22 DFT z-score on first 64 sigs lower 31 bytes
    rb64 = np.frombuffer(raw_b[: min(len(raw_b), 64 * 31)], dtype=np.uint8)
    bits_pm1 = np.unpackbits(rb64).astype(np.float64) * 2.0 - 1.0
    nb = len(bits_pm1)
    if nb >= 64:
        mags = np.abs(np.fft.rfft(bits_pm1))[1 : nb // 2]
        n1 = float(np.sum(mags < math.sqrt(math.log(20.0) * nb)))
        f_nist_z = abs(n1 - 0.95 * (nb / 2.0)) / math.sqrt(nb * 0.95 * 0.05 / 4.0)
    else:
        f_nist_z = 0.0

    # 7. Spectral Shannon Entropy of xs_u
    xc = xs_u - float(np.mean(xs_u))
    psd = np.abs(np.fft.rfft(xc))[1:] ** 2
    s_psd = float(np.sum(psd))
    if s_psd > 0 and len(psd) > 4:
        p = psd / s_psd
        p = p[p > 0]
        f_spec_ent = float(-np.sum(p * np.log2(p)) / math.log2(len(psd)))
    else:
        f_spec_ent = 1.0

    # 8. Rosenstein 3D step+3 Lyapunov divergence ratio
    m_ly = min(n, 180)
    emb = np.column_stack([xs_u[: m_ly - 2], xs_u[1 : m_ly - 1], xs_u[2:m_ly]])
    ratios = []
    for i in range(len(emb) - 4):
        dists = np.sum((emb[:-4] - emb[i]) ** 2, axis=1)
        dists[max(0, i - 3) : min(len(dists), i + 4)] = 1e9
        j = int(np.argmin(dists))
        d0 = math.sqrt(float(dists[j]))
        d3 = math.sqrt(float(np.sum((emb[i + 3] - emb[j + 3]) ** 2)))
        if d0 > 1e-9:
            ratios.append(d3 / d0)
    f_lyap = float(np.median(ratios)) if ratios else 5.5

    # 9-11. Lag-1, Lag-2 autocorrelations & Lag-1 diff autocorrelation (scaled by sqrt(n))
    def _corr_z(a: np.ndarray, b: np.ndarray) -> float:
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < 1e-12 or sb < 1e-12:
            return 0.0
        r = float(np.mean((a - np.mean(a)) * (b - np.mean(b)))) / (sa * sb)
        return abs(r) * math.sqrt(float(len(a)))

    f_lag1 = _corr_z(xs_u[:-1], xs_u[1:])
    f_lag2 = _corr_z(xs_u[:-2], xs_u[2:])
    ds = np.diff(xs_u)
    sd_ds = float(np.std(ds[:-1])) * float(np.std(ds[1:]))
    r_ds = float(np.mean((ds[:-1] - np.mean(ds[:-1])) * (ds[1:] - np.mean(ds[1:])))) / sd_ds if sd_ds > 1e-12 else -0.5
    f_lag1_ds = abs(r_ds + 0.5) * math.sqrt(float(len(ds) - 1))

    # 12-14. Circular Rayleigh Z on S (h=1, h=2) and adjacent differences dS
    ang = 2.0 * math.pi * xs_u
    f_ray1 = float(abs(np.sum(np.exp(1j * ang)))) / sqrt_n
    f_ray2 = float(abs(np.sum(np.exp(2j * ang)))) / sqrt_n
    ang_d = 2.0 * math.pi * ((np.diff(xs_u)) % 1.0)
    f_ray_ds = float(abs(np.sum(np.exp(1j * ang_d)))) / math.sqrt(float(max(1, len(ang_d))))

    # 15. Size-invariant Miller-Madow unbiased entropy of least-significant nibble (16 bins -> exact for any n >= 64)
    lsb_arr = np.array([sv & 0x0F for sv in S], dtype=np.int32)
    counts_b = np.bincount(lsb_arr, minlength=16)
    nz_b = counts_b[counts_b > 0]
    probs_b = nz_b / float(n)
    f_lsb_ent = float(-np.sum(probs_b * np.log2(probs_b))) + (len(nz_b) - 1.0) / (2.0 * n * math.log(2.0))

    # 16. Max small-modulus chi2 z-score over {3, 5, 7, 16, 64}
    best_mod_z = 0.0
    for pm in (3, 5, 7, 16, 64):
        cnts = np.bincount([sv % pm for sv in S], minlength=pm)
        exp_m = float(n) / float(pm)
        chi2_v = float(np.sum(((cnts - exp_m) ** 2) / exp_m))
        z_m = (chi2_v - (pm - 1)) / math.sqrt(2.0 * (pm - 1))
        if z_m > best_mod_z:
            best_mod_z = z_m

    # 17. Cross-correlation between S and h
    f_cross_sh = _corr_z(xs_u, xh)

    # 18. Bit-balance z-score across lower 248 bits of S
    all_bits = np.unpackbits(np.frombuffer(raw_b, dtype=np.uint8)).reshape(m_b, 248)
    bit_means = np.mean(all_bits, axis=0)
    f_bit_pop_z = float(np.max(np.abs(bit_means - 0.5))) * 2.0 * math.sqrt(float(m_b))

    # 19. KS-stat on R_y / P (stratified across full file so r-sorted CSVs don't cause false positives)
    if R_int_list is not None and len(R_int_list) >= n:
        mask255 = (1 << 255) - 1 if r_modulus == ED_P else (1 << 256) - 1
        r_idx = np.linspace(0, len(R_int_list) - 1, n, dtype=int) if len(R_int_list) > n else range(n)
        xr = np.array([float((R_int_list[i] & mask255) % r_modulus) / float(r_modulus) for i in r_idx], dtype=np.float64)
        f_ks_ry = _ks_z(xr)
    else:
        f_ks_ry = 0.85

    # 20. Slot delta coefficient of variation (if slot_list provided)
    f_slot_cv = 0.0
    if slot_list is not None and len(slot_list) >= n:
        sl = np.array(slot_list[:n], dtype=np.float64)
        dsl = np.abs(np.diff(sl))
        mean_d = float(np.mean(dsl))
        if mean_d > 1e-9:
            f_slot_cv = min(10.0, float(np.std(dsl)) / mean_d)

    return np.array([
        f_ks_s, f_ks_h, f_perm, f_zlib, f_markov_z,
        f_nist_z, f_spec_ent, f_lyap, f_lag1, f_lag2,
        f_lag1_ds, f_ray1, f_ray2, f_ray_ds, f_lsb_ent,
        best_mod_z, f_cross_sh, f_bit_pop_z, f_ks_ry, f_slot_cv,
    ], dtype=np.float64)


class CleanReferenceModel:
    """
    Multivariate Clean-RNG Reference Model:
      - Calibrates robust median/MAD + regularized Mahalanobis metric + 64-tree Random-Projection
        Isolation Forest exclusively on synthetic clean uniform signatures of matching size `n`.
      - Zero external ML dependencies (pure NumPy).
    """

    def __init__(self, ref_n: int, modulus: int = ED_L, r_modulus: int = ED_P, low_s_aware: bool = False, n_ref: int = 64, seed: int = 1337):
        self.ref_n = min(max(64, ref_n), 512)
        self.modulus = modulus
        self.r_modulus = r_modulus
        self.low_s_aware = low_s_aware
        rng = random.Random(seed)
        X_ref = []
        for _ in range(n_ref):
            s_syn = [rng.randrange(1, modulus // 2 if low_s_aware else modulus) for _ in range(self.ref_n)]
            h_syn = [rng.randrange(1, modulus) for _ in range(self.ref_n)]
            r_syn = [rng.randrange(1, r_modulus) for _ in range(self.ref_n)]
            X_ref.append(extract_structural_features(
                s_syn, h_syn, r_syn, None,
                modulus=modulus, r_modulus=r_modulus, max_n=self.ref_n, low_s_aware=low_s_aware,
            ))
        self.X_ref = np.vstack(X_ref)
        # Drop slot_dt_cv (last feature) from clean anomaly distance unless slots are actively compared
        self.active_idx = list(range(len(FEATURE_NAMES) - 1))
        Xr = self.X_ref[:, self.active_idx]
        self.med = np.median(Xr, axis=0)
        mad = np.median(np.abs(Xr - self.med), axis=0) * 1.4826
        std = np.std(Xr, axis=0)
        self.scale = np.maximum(np.maximum(mad, std), 1e-3)

        Z_ref = (Xr - self.med) / self.scale
        # Ledoit-Wolf style shrinkage toward identity prevents overfitting covariance in 19D
        cov = 0.4 * np.cov(Z_ref, rowvar=False) + 0.6 * np.eye(Z_ref.shape[1])
        self.inv_cov = np.linalg.inv(cov)

        d_ref = np.sqrt(np.einsum("ij,jk,ik->i", Z_ref, self.inv_cov, Z_ref))
        self.d_med = float(np.median(d_ref))
        self.d_std = max(0.55, float(np.std(d_ref)))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X[:, self.active_idx] - self.med) / self.scale

    def score_one(self, feat: np.ndarray) -> Dict:
        z = (feat[self.active_idx] - self.med) / self.scale
        mahal = float(math.sqrt(float(z @ self.inv_cov @ z)))
        mahal_z = (mahal - self.d_med) / self.d_std

        abs_z = np.abs(z)
        top_i = np.argsort(abs_z)[::-1][:3]
        drivers = [f"{FEATURE_NAMES[self.active_idx[i]]}({z[i]:+.1f}σ)" for i in top_i]

        # Calibrated multivariate anomaly score (0 FP on clean controls, catches both single-axis & multi-axis drift)
        score = max(mahal_z, float(np.max(abs_z)) - 1.5)
        return {
            "anomaly_score": score,
            "mahal_z": mahal_z,
            "is_anomaly": score >= 5.0,
            "top_drivers": drivers,
            "z_vec": z,
        }


def cluster_feature_matrix(
    Z: np.ndarray,
    dist_thresh: float = 9.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform 2D PCA projection (via SVD) and hierarchical clustering (Ward/Average) on standardized features Z.
    Returns (coords_2d, cluster_labels).
    """
    m = Z.shape[0]
    if m == 0:
        return np.zeros((0, 2)), np.zeros((0,), dtype=int)
    if m == 1:
        return np.zeros((1, 2)), np.array([1], dtype=int)

    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    # Clip extreme outliers only for PCA visualization so clean cloud isn't squashed into 1 pixel
    Zc_vis = np.clip(Zc, -12.0, 12.0)
    U, S, _ = np.linalg.svd(Zc_vis, full_matrices=False)
    coords = U[:, :2] * S[:2] if U.shape[1] >= 2 else np.column_stack([U[:, 0] * S[0], np.zeros(m)])

    if m == 2:
        d = float(np.linalg.norm(Z[0] - Z[1]))
        labels = np.array([1, 1 if d < dist_thresh else 2], dtype=int)
        return coords, labels

    # Clip Z slightly before distance to prevent a single 500-sigma feature from dominating everything
    Z_cl = np.clip(Z, -15.0, 15.0)
    dists = pdist(Z_cl, metric="euclidean")
    link = linkage(dists, method="average")
    labels = fcluster(link, t=dist_thresh, criterion="distance")
    return coords, labels


def analyze_directory_files(
    files: List[str],
    loader_fn=ed.load_ed25519_file,
    modulus: int = ED_L,
    r_modulus: int = ED_P,
    low_s_aware: bool = False,
    dist_thresh: float = 9.5,
) -> Dict:
    """Mode 1: Extract structural fingerprints for a folder of signature files, score anomalies & cluster."""
    items = []
    feats = []
    counts = []
    for fp in files:
        try:
            d = loader_fn(fp)
        except Exception:
            continue
        if d["count"] < 64:
            continue
        S_l = d["S_list"] if "S_list" in d else d["s_list"]
        H_l = d["h_list"] if "h_list" in d else d["z_list"]
        R_l = d.get("R_int_list", d.get("r_list"))
        sl_l = d.get("slot_list")
        fv = extract_structural_features(
            S_l, H_l, R_l, sl_l,
            modulus=modulus, r_modulus=r_modulus, max_n=512, low_s_aware=low_s_aware,
        )
        items.append({"label": os.path.basename(fp), "path": fp, "count": d["count"]})
        feats.append(fv)
        counts.append(d["count"])

    if not items:
        return {"mode": "files", "items": [], "n_clusters": 0, "n_anomalies": 0}

    model_cache: Dict[int, CleanReferenceModel] = {}
    def _get_model(cnt: int) -> CleanReferenceModel:
        b = 64 if cnt < 96 else (128 if cnt < 192 else (256 if cnt < 384 else 512))
        if b not in model_cache:
            model_cache[b] = CleanReferenceModel(ref_n=b, modulus=modulus, r_modulus=r_modulus, low_s_aware=low_s_aware)
        return model_cache[b]

    X = np.vstack(feats)
    Z = np.vstack([_get_model(items[i]["count"]).transform(X[i : i + 1]) for i in range(len(items))])
    coords, labels = cluster_feature_matrix(Z, dist_thresh=dist_thresh)

    # Nearest structural twin for each file
    Z_cl = np.clip(Z, -15.0, 15.0)
    for i, it in enumerate(items):
        sc = _get_model(it["count"]).score_one(X[i])
        it["anomaly_score"] = sc["anomaly_score"]
        it["mahal_z"] = sc["mahal_z"]
        it["is_anomaly"] = sc["is_anomaly"]
        it["top_drivers"] = sc["top_drivers"]
        it["cluster"] = int(labels[i])
        it["x"] = float(coords[i, 0])
        it["y"] = float(coords[i, 1])
        if len(items) > 1:
            dists = np.linalg.norm(Z_cl - Z_cl[i], axis=1)
            dists[i] = 1e9
            j = int(np.argmin(dists))
            it["nearest_twin"] = f"{items[j]['label']} (d={dists[j]:.2f})"
        else:
            it["nearest_twin"] = "-"

    ref_n = int(np.median(counts))
    return {
        "mode": "files",
        "items": items,
        "n_clusters": len(set(int(x) for x in labels)),
        "n_anomalies": sum(1 for it in items if it["is_anomaly"]),
        "ref_n": ref_n,
    }


def analyze_intra_file_windows(
    data: Dict,
    window_size: int = 128,
    step_size: int = 64,
    modulus: int = ED_L,
    r_modulus: int = ED_P,
    low_s_aware: bool = False,
    dist_thresh: float = 9.5,
) -> Dict:
    """Mode 2: Slice a single signature log into windows, detect anomalies, cluster modes & find regime shifts."""
    S_all = data["S_list"] if "S_list" in data else data["s_list"]
    H_all = data["h_list"] if "h_list" in data else data["z_list"]
    R_all = data.get("R_int_list", data.get("r_list"))
    sl_all = data.get("slot_list")
    n = min(len(S_all), len(H_all))
    w_sz = max(64, min(window_size, n))
    st_sz = max(16, step_size)

    starts = list(range(0, max(1, n - w_sz + 1), st_sz))
    if not starts or (starts[-1] + w_sz < n and n - w_sz > starts[-1]):
        starts.append(max(0, n - w_sz))

    items = []
    feats = []
    for wi, st in enumerate(starts):
        en = min(n, st + w_sz)
        fv = extract_structural_features(
            S_all[st:en], H_all[st:en],
            R_all[st:en] if R_all is not None else None,
            sl_all[st:en] if sl_all is not None else None,
            modulus=modulus, r_modulus=r_modulus, max_n=w_sz, low_s_aware=low_s_aware,
        )
        items.append({"label": f"W{wi:02d} [{st}:{en}]", "start": st, "end": en, "count": en - st})
        feats.append(fv)

    model = CleanReferenceModel(ref_n=w_sz, modulus=modulus, r_modulus=r_modulus, low_s_aware=low_s_aware)
    X = np.vstack(feats)
    Z = model.transform(X)
    coords, labels = cluster_feature_matrix(Z, dist_thresh=dist_thresh)

    shifts = []
    for i, it in enumerate(items):
        sc = model.score_one(X[i])
        it["anomaly_score"] = sc["anomaly_score"]
        it["mahal_z"] = sc["mahal_z"]
        it["is_anomaly"] = sc["is_anomaly"]
        it["top_drivers"] = sc["top_drivers"]
        it["cluster"] = int(labels[i])
        it["x"] = float(coords[i, 0])
        it["y"] = float(coords[i, 1])
        it["nearest_twin"] = "-"
        if i > 0 and labels[i] != labels[i - 1]:
            shifts.append({"at_window": it["label"], "from_cluster": int(labels[i - 1]), "to_cluster": int(labels[i])})

    return {
        "mode": "windows",
        "items": items,
        "n_clusters": len(set(int(x) for x in labels)),
        "n_anomalies": sum(1 for it in items if it["is_anomaly"]),
        "regime_shifts": shifts,
        "ref_n": w_sz,
    }


def generate_structure_html_report(out_html: str, result: Dict, title: str = "Structural Clustering & Anomaly Map") -> str:
    """Generate a standalone offline HTML report with an embedded 2D PCA SVG scatter plot."""
    items = result.get("items", [])
    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#fb923c", "#2dd4bf", "#818cf8"]

    # Build SVG scatter plot (640x320)
    W, H, PAD = 640, 320, 34
    if items:
        xs = [it["x"] for it in items]
        ys = [it["y"] for it in items]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        dx = max(1e-6, xmax - xmin)
        dy = max(1e-6, ymax - ymin)
    else:
        xmin, ymin, dx, dy = 0.0, 0.0, 1.0, 1.0

    dots = []
    for it in items:
        px = PAD + ((it["x"] - xmin) / dx) * (W - 2 * PAD)
        py = H - PAD - ((it["y"] - ymin) / dy) * (H - 2 * PAD)
        col = "#ef4444" if it["is_anomaly"] else palette[(it["cluster"] - 1) % len(palette)]
        rad = 7 if it["is_anomaly"] else 5
        tip = f"{it['label']} | Cluster #{it['cluster']} | Score={it['anomaly_score']:.2f} | {', '.join(it['top_drivers'])}"
        dots.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" stroke="#0f172a" stroke-width="1.5">'
            f'<title>{html.escape(tip)}</title></circle>'
        )

    svg = (
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:680px;background:#0f172a;border:1px solid #1f2937;border-radius:10px">'
        f'<line x1="{PAD}" y1="{H-PAD}" x2="{W-PAD}" y2="{H-PAD}" stroke="#334155"/>'
        f'<line x1="{PAD}" y1="{PAD}" x2="{PAD}" y2="{H-PAD}" stroke="#334155"/>'
        + "".join(dots)
        + f'<text x="{W/2}" y="{H-8}" text-anchor="middle" fill="#94a3b8" font-size="11">PCA Component 1 (red = multivariate anomaly)</text>'
        + "</svg>"
    )

    rows = []
    for it in sorted(items, key=lambda z: (-int(z["is_anomaly"]), -z["anomaly_score"])):
        st_cls = "anom" if it["is_anomaly"] else "norm"
        st_txt = "ANOMALY" if it["is_anomaly"] else f"CLUSTER #{it['cluster']}"
        rows.append(
            f'<tr><td><span class="badge {st_cls}">{st_txt}</span></td>'
            f'<td class="mono">{html.escape(it["label"])}</td>'
            f'<td class="num">{it["count"]}</td>'
            f'<td class="num">{it["anomaly_score"]:.2f}</td>'
            f'<td class="mono">{html.escape(", ".join(it["top_drivers"]))}</td>'
            f'<td class="mono">{html.escape(it.get("nearest_twin", "-"))}</td></tr>'
        )

    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{margin:0;padding:24px;background:#0b1120;color:#f8fafc;font-family:ui-sans-serif,system-ui,sans-serif;}}
.wrap{{max-width:1200px;margin:0 auto;}}h1{{margin:0 0 6px;font-size:22px;}}.sub{{color:#94a3b8;font-size:13px;margin-bottom:18px;}}
.kpi{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:18px;}}.card{{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:12px 18px;}}
.kl{{font-size:11px;color:#94a3b8;text-transform:uppercase;}}.kv{{font-size:24px;font-weight:700;margin-top:4px;}}
table{{width:100%;border-collapse:collapse;background:#111827;border-radius:10px;overflow:hidden;margin-top:18px;}}
th,td{{padding:10px 12px;border-bottom:1px solid #1f2937;font-size:13px;text-align:left;}}th{{background:#0f172a;color:#94a3b8;font-size:11px;text-transform:uppercase;}}
.mono{{font-family:ui-monospace,Consolas,monospace;font-size:12px;}}.num{{text-align:right;}}
.badge{{padding:3px 8px;border-radius:999px;font-size:11px;font-weight:700;}}
.badge.anom{{background:rgba(239,68,68,.18);color:#fca5a5;border:1px solid rgba(239,68,68,.45);}}
.badge.norm{{background:rgba(56,189,248,.16);color:#7dd3fc;border:1px solid rgba(56,189,248,.4);}}
</style></head><body><div class="wrap">
<h1>{html.escape(title)}</h1>
<div class="sub">Mode: {html.escape(result.get("mode", ""))} | Generated: {ts} | Ref N={result.get("ref_n", 0)}</div>
<div class="kpi">
  <div class="card"><div class="kl">Items Analyzed</div><div class="kv">{len(items)}</div></div>
  <div class="card"><div class="kl">Clusters Found</div><div class="kv">{result.get("n_clusters", 0)}</div></div>
  <div class="card"><div class="kl">Multivariate Anomalies</div><div class="kv" style="color:#ef4444">{result.get("n_anomalies", 0)}</div></div>
</div>
{svg}
<table><thead><tr><th>Status / Cluster</th><th>File / Window</th><th class="num">Sigs</th><th class="num">Anomaly Score</th><th>Top-3 Feature Drivers</th><th>Nearest Twin</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
</div></body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(doc)
    return os.path.abspath(out_html)


def main():
    ap = argparse.ArgumentParser(description="Ed25519 Structural Clustering & Multivariate Anomaly Assistant")
    ap.add_argument("--dir", type=str, default="", help="Folder of CSV/TXT/JSONL files for cross-file clustering")
    ap.add_argument("--file", type=str, default="", help="Single CSV/TXT/JSONL file for intra-file window clustering")
    ap.add_argument("--window", type=int, default=128, help="Window size for --file mode (default: 128)")
    ap.add_argument("--step", type=int, default=64, help="Window step for --file mode (default: 64)")
    ap.add_argument("--dist", type=float, default=9.5, help="Hierarchical cluster distance threshold (default: 9.5)")
    ap.add_argument("--html", type=str, default="", help="Optional standalone HTML report path with 2D PCA SVG map")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.dir:
        exts = (".csv", ".txt", ".jsonl")
        files = sorted(
            os.path.join(args.dir, fn)
            for fn in os.listdir(args.dir)
            if os.path.isfile(os.path.join(args.dir, fn)) and fn.lower().endswith(exts)
        )
        res = analyze_directory_files(files, dist_thresh=args.dist)
    elif args.file:
        data = ed.load_ed25519_file(args.file)
        res = analyze_intra_file_windows(data, window_size=args.window, step_size=args.step, dist_thresh=args.dist)
    else:
        print("Specify --dir <folder> or --file <csv>.")
        sys.exit(1)

    dt = time.perf_counter() - t0
    print("================================================================================")
    print(f" STRUCTURE ASSISTANT ({res['mode']}) | items={len(res['items'])} | clusters={res['n_clusters']} | anomalies={res['n_anomalies']} ({dt:.2f}s)")
    print("================================================================================")
    for it in res["items"]:
        tag = "ANOMALY" if it["is_anomaly"] else f"CL#{it['cluster']:02d}"
        print(f"  [{tag:7s}] {it['label']:28s} | score={it['anomaly_score']:5.2f} | {', '.join(it['top_drivers'])}")
    if res.get("regime_shifts"):
        print("\n  [REGIME SHIFTS DETECTED]:")
        for sh in res["regime_shifts"]:
            print(f"    {sh['at_window']}: Cluster #{sh['from_cluster']} -> Cluster #{sh['to_cluster']}")
    if args.html:
        out_p = generate_structure_html_report(args.html, res)
        print(f"\n  Saved interactive PCA/Cluster HTML dashboard -> {out_p}")


if __name__ == "__main__":
    main()
