# `ed25519-gpu-audit`

**Zero-Knowledge GPU, Lattice, Topological & Fault-Injection Side-Channel Audit Suite for Ed25519 (RFC 8032)**

> **All benchmarks and self-tests run strictly on synthetic Zero-Knowledge test data.**

## Mathematical Formulation (Ed25519 vs ECDSA)

In RFC 8032 Ed25519 (subgroup order $L = 2^{252} + 27742317777372353535851937790883648493$):
$$R_i = [r_i]B, \qquad h_i = \text{SHA512}(R_i \parallel A \parallel M_i) \bmod L, \qquad S_i = (r_i + h_i \cdot a) \bmod L$$
which is directly **linear** in $a$ (no $s^{-1}$ inversion):
$$r_i \equiv S_i + (-h_i) \cdot a \pmod L$$

### Note on RFC 8032 Clamping (5 Known Bits of Private Scalar `a`)
RFC 8032 clamps the **private scalar** $a$ (`a &= ~7; a |= 2^254; a &= ~(2^255)`), fixing **3 LSB bits (`a % 8 == 0`) + 2 MSB bits** of `a`, **not** of the ephemeral nonce $r_i$. On clean RFC 8032 signatures (uniform $r_i \bmod L$), clamping does not weaken Ed25519. When any nonce bias/leak/fault exists in $r_i$, our solvers recover `a mod L`, lift it uniquely to the exact 255-bit RFC 8032 clamped scalar `a` (`k in 0..7` with `a % 8 == 0`), verify `[r_i]B == R_i`, and export **both** `pubkey_Ed25519` and `pubkey_X25519`.

## Engines & Ed25519-Exclusive Capabilities

- **Ed25519-Exclusive Instant Checks:**
  - **O(1) Hash-Lookup Single-Bit Fault (`±2^b`, `b=0..251`) & Small-Offset (`±1..128`) Solver** via precomputed Edwards point table (`0.086 s` exact key recovery!).
  - **Low-Order `R in E[8]` 1-Signature Key Recovery** (`[8]R == ID => r == 0 mod L => a = S * h^-1 mod L`).
  - **Cofactor-8 Torsion & Non-Canonical `S >= L` Malleability Auditor** (`[L]R != ID`, `S >= L`).
  - **Birational Ed25519 → X25519 Montgomery Pubkey Export**.
- **Algebraic & Robust Solvers:** Same-key & Cross-Key Nonce Reuse, Constant Linear Step, Full 252-bit **Affine LCG** (Tonelli–Shanks mod $L$), **`IRLS-Huber`** (`20–35%` outliers), **`H78`** (`DIFF2_NOISY_STEP`).
- **Interdisciplinary Geo/Topo/Chaos (`python/toroidal_topo_chaos.py`, `~60 ms`):** Optimal Transport (`W_1` / Kuiper $V_n$), Chaos (`Takens T^3` + `RQA` + $D_2$), `TDA` on $\mathbb{T}^2$ ($H_0$ MST + $\beta_1$ void), Factor-Graph Belief Propagation.
- **4 Compiled CUDA / C++ Engines (`make -j2 all`):**
  1. `build/gpu_dual_xray` — `2^{23}` cuFFT + HARPS CCF (`SHARP/DEEP/EVEN`) + `DEEP_MF` + `K=4` Compressed Sensing OMP + Multi-Horne `HORNE_STACK` & `BIT_STACK`.
  2. `build/fast_dual_gen` — Native C++17 POSIX fork-pool `libfplll` with GNR pruning (mod $L$).
  3. `build/ed25519_ransac_lll_gpu` — GPU Batched Weighted/Sliding-Window RANSAC-LLL (`2,661 LLL/s`, `0–50%` outliers, `C >= 2^20`).
  4. `build/ed25519_wagner_3bit_v4` — 5-Bucket NVMe Streaming 3.0-bit Wagner 8-sum + 16 TB virtual FP16 cuFFT (mod $L$).

## Build & Usage

```bash
cd ed25519-gpu-audit
make -j2 all

# Built-in 5-case Zero-Knowledge Self-Test (Clean, Nonce Reuse, 6b MSB, 3b+3b Split, 5b LSB):
python3 python/ed25519_auto_audit.py --self-test

# GPU RANSAC-LLL Self-Test (0-50% outliers, C=2^20, unknown r0):
./build/ed25519_ransac_lll_gpu --self-test 15000

# Single-file deep audit:
python3 python/ed25519_auto_audit.py data.csv --all-scans --out hits.txt

# Fire-and-Forget Resumable Cross-File Pipeline (with --thorough):
python3 python/auto_pipeline.py /path/to/folder --thorough --hits hits.txt --report report.txt

# Solana Transaction Signature Parser (Legacy & Versioned v0 -> (R, S, h) CSV):
python3 python/solana_sig_parser.py --self-test
python3 python/solana_sig_parser.py --file raw_txs.txt --out-dir ./sol_sigs --verify
python3 python/solana_sig_parser.py --rpc https://api.mainnet-beta.solana.com --address <BASE58_PUBKEY> --limit 200 --out addr.csv --verify
python3 python/solana_sig_parser.py --rpc https://api.mainnet-beta.solana.com --slot 300000000 --out-dir ./slot_sigs
```
