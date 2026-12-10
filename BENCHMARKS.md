# `stream-block-nca` — Hardware Benchmarks, Numerical Parity & Multi-LLM Results

![Block-NCA Optimizer Breakthrough Summary](assets/fig15_block_nca_optimizer_breakthrough.png)

All measurements below were collected on a single **AMD Radeon RX 6600 (8 GiB VRAM, RDNA2, 224 GB/s theoretical HBM/VRAM bandwidth)**.

---

## Part I — Standalone Triton + Rust `StreamBlockNCA-Zero(k2)` Engine (Zero PyTorch)

Directly measured via `benches/gpu_bench.rs`, `benches/bench_rx6600.py`, `tests/gpu_parity_test.rs`, and `tests/test_python_api.py` using non-zero pseudo-random tensors (`HSA_OVERRIDE_GFX_VERSION=10.3.0`, Triton 3.2.0 AOT `.hsaco`, `0` VGPR/SGPR spills, `k = 2` Lazy Block-NCA).

### 1.1 Single Matrix Microbenchmarks

| Workload | Shape | Dtype | Rust Avg (ms/step) | NCA / Cached (ms) | Python FFI (ms) | Alg. BW (GB/s) | 3x-RW Equiv (GB/s) | Optimizer State | Bytes / Param |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 MLP | `768 × 3072` | FP16 | `0.181` | `0.198 / 0.151` | `0.177` | `117.4` | `78.3` | `43,032 B` | `0.01824` |
| GPT-2 MLP | `768 × 3072` | FP32 | `0.100` | `0.127 / 0.081` | `0.101` | `424.4`* | `282.9`* | `43,032 B` | `0.01824` |
| EXAONE-1.2B MLP | `2048 × 8192` | FP16 | `1.082` | `1.248 / 0.922` | `1.083` | `139.6` | `93.0` | `237,592 B` | `0.01416` |
| EXAONE-1.2B MLP | `2048 × 8192` | FP32 | **`1.501`** | `1.707 / 1.295` | `1.513` | **`201.2`** | `134.1` | `237,592 B` | `0.01416` |

*\*`768 × 3072` FP32 working set fits inside RX 6600's 32 MiB Infinity Cache. `2048 × 8192` FP32 (`201.2 GB/s`) achieves **89.8%** of RX 6600's 224 GB/s peak VRAM bandwidth.*

### 1.2 Full Model Optimizer Step Benchmarks

| Model Workload | Dtype | Rust Latency (ms/step) | Python FFI (ms/step) | Speedup vs PyTorch BlockNCA (`64.70 ms`) | Speedup vs PyTorch AdamW (`39.74 ms`) | Optimizer State | Bytes / Param | Live VRAM Usage |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **12L 85M** (`84.9M`, 48 `Core2D` mats) | **FP16** | **`6.864`** | **`6.869`** | **`9.43×`** | **`5.79×`** | `1.513 MiB` | `0.01868` | — |
| **12L 85M** (`84.9M`, 48 `Core2D` mats) | **FP32** | **`5.949`** | **`6.001`** | **`10.88×`** | **`6.68×`** | `1.513 MiB` | `0.01868` | — |
| **30L EXAONE-1.2B** (`1.28B`, 272 tensors) | **FP16** | **`89.59`** *(body `77.74` + 102k embed `11.88`)* | — | — | — | **`16.94 MiB`** *(vs AdamW `14.30 GiB` = **`864×` smaller**)* | **`0.01389`** | **`2.79 / 7.98 GiB`** *(weights `2.38` + 1 stream grad `0.39`)* |

- Scratch arena for full `1.28B` streaming step: **`0.90 MiB`** (`0` per-step dynamic allocations).

### 1.3 Numerical Parity, Sub-ULP Stochastic Rounding & Stability

| Test Suite | Scope | Measured Result |
|---|---|---|
| **Core2D FP32 10-step CPU-GPU Parity** | `256×512`, `768×3072`, odd `130×195` (`loss_scale=16`) | `max \|ΔW\| <= 1.34e-7`, `max_state_diff <= 5.66e-7` |
| **FP16 Sub-ULP Stochastic Rounding** | 200 steps @ `lr=2e-5` (`< 0.021 ULP`) | `drift_fp16 = 0.004011` vs `drift_fp32 = 0.004005` (**`0.137%` rel err**, **`100.00%` bit-exact** vs CPU Philox SR) |
| **FP16 Subnormal SR Bit-Parity** | 4,096 subnormal edge cases | **`4096 / 4096` (`100.00%`) bit-exact** |
| **BF16 Sub-ULP Stochastic Rounding** | 200 steps @ `lr=2e-4` (`< 0.026 ULP`) | `drift_bf16 = 0.039974` vs `drift_bf32 = 0.039995` (**`0.051%` rel err**) |
| **6-Layer Inter-Layer Depth Chain** | Asymmetric gradient spike/lag across 6 layers | Lagging L2 boosted (`gain=1.449`), spiking L3 dampened (`gain=0.690`), strict `\|gamma\| <= 0.50` |
| **Huge Embed2D & Vector1D** | `32768×256` parity + `102400×2048` FP16 live step | `max \|ΔW\| = 1.49e-8`; 210M embed state = `417,816 B` (`0.00199 B/param`); Vector1D zero-WD verified |
| **Atomic NaN / ±Inf Guard** | `NaN`, `+Inf`, `-Inf` across Core2D, Embed2D, Vector1D | `0 B` weight/state corruption (CPU sync-free), clean recovery on next step |
| **100-Step Streaming Leak Check** | `2048×8192` FP16 `step_param_and_free` × 100 | `baseline_free = 7906.0 MiB -> final_free = 7906.0 MiB` (**`0 B` VRAM leaked**) |
| **Python FFI Parity & Protocols** | `HipBuffer` / raw `int` / CAI / DLPack / `numpy` | `max \|ΔW\| = 3.58e-7`, 55-step streaming **`0 B` leaked**, zero `torch` in `sys.modules` |

---

## Part II — Multi-LLM Convergence & Memory Scaling Benchmarks (4 Models on Single 8 GiB GPU)

Raw JSON records are preserved under [`benchmarks/results/`](benchmarks/results/). All baselines (`AdamW-SR`, `Adafactor-Zero`, `Muon-Decoupled`) share identical FP16 stochastic rounding and disjoint train/val splits on a reasoning/math/code corpus (`train_pool.json`).

### 2.1 `openai-community/gpt2` (124M, 120 steps, init `val_loss = 2.97228`)

| Optimizer | Best Val Loss | Optimizer State | Peak VRAM (GiB) | Wall Time (s) | Source JSON |
|---|---:|---:|---:|---:|---|
| **`BlockNCA2-int8-polar3`** | **`1.92862`** | `126.85 MB` (`7.85×` < AdamW) | `3.081` | `75.18` | [`gen2_gpt2.json`](benchmarks/results/gen2_gpt2.json) |
| `Ablation-int8-polar3-NoNCA` | `1.93361` | `126.85 MB` | `3.084` | `75.11` | [`gen3_gpt2.json`](benchmarks/results/gen3_gpt2.json) |
| `Muon-Decoupled` | `1.94098` | `652.63 MB` | `3.566` | `72.28` | [`gen2_gpt2.json`](benchmarks/results/gen2_gpt2.json) |
| **`SubPolar32-NCA(k4)`** | **`1.94278`** | `21.88 MB` (`45.5×` < AdamW) | `2.968` | **`54.55`** | [`idea1_subpolar_gpt2_qwen3.json`](benchmarks/results/idea1_subpolar_gpt2_qwen3.json) |
| `AdamW` | `1.95512` | `995.52 MB` | `3.898` | `47.23` | [`gen1_gpt2.json`](benchmarks/results/gen1_gpt2.json) |
| **`BlockNCA2-zero-diag`** | **`1.95698`** | **`2.69 MB`** (`370×` < AdamW) | **`2.955`** | `50.83` | [`gen2_gpt2.json`](benchmarks/results/gen2_gpt2.json) |
| `Adafactor-Zero` | `1.96551` | `1.29 MB` | `2.955` | `47.52` | [`gen1_gpt2.json`](benchmarks/results/gen1_gpt2.json) |

### 2.2 `Qwen/Qwen3-0.6B` (596M Full-Param FP16, 60 steps, init `1.8954`)

| Optimizer | Best Val Loss | Optimizer State | Peak VRAM (GiB) | Wall Time (s) | Source JSON |
|---|---:|---:|---:|---:|---|
| `AdamW-SR` (`4,768 MB` state) | **CUDA OOM** | — | > 8.0 | — | [`qwen3_06b_showdown.json`](benchmarks/results/qwen3_06b_showdown.json) |
| `Muon-SR` (`3,007 MB` state) | **CUDA OOM** | — | > 8.0 | — | [`qwen3_06b_showdown.json`](benchmarks/results/qwen3_06b_showdown.json) |
| **`BlockNCA-Sub16(diag)`** | **`1.19611`** | `48.76 MB` | `3.065` | `117.91` | [`qwen3_06b_final_win.json`](benchmarks/results/qwen3_06b_final_win.json) |
| **`BlockNCA-Zero(k4)`** | **`1.19687`** | **`8.82 MB`** | **`3.034`** | **`107.83`** | [`idea1_subpolar_gpt2_qwen3.json`](benchmarks/results/idea1_subpolar_gpt2_qwen3.json) |
| `SubPolar16-NCA(k4)` | `1.19701` | `49.19 MB` | `3.068` | `120.66` | [`idea1_subpolar_gpt2_qwen3.json`](benchmarks/results/idea1_subpolar_gpt2_qwen3.json) |
| `Adafactor-Zero` | `1.19829` | `3.40 MB` | `3.022` | `102.96` | [`qwen3_06b_final_win.json`](benchmarks/results/qwen3_06b_final_win.json) |
| `BlockNCA-Polar(int8)` | `1.21285` | `602.83 MB` | `3.600` | `196.42` | [`qwen3_06b_final_win.json`](benchmarks/results/qwen3_06b_final_win.json) |

### 2.3 `LGAI-EXAONE/EXAONE-4.0-1.2B` (1.28B Full-Param FP16, 40 steps = 40,960 tokens, init `3.1805`)

| Optimizer & Mode | Best Val Loss | Optimizer State | Peak VRAM (GiB) | Wall Time (s) | End-to-End Speed | Source JSON |
|---|---:|---:|---:|---:|---|---|
| `AdamW-SR` (`10.2 GB` state) | **CUDA OOM** | — | > 8.0 | — | — | [`exaone_12b_fullparam.json`](benchmarks/results/exaone_12b_fullparam.json) |
| **`BlockNCA-Zero(diag)`** (`B=1, ga=4, ckpt=ON`) | **`1.27075`** | `16.75 MB` | `5.821` | `162.04` | — | [`exaone_12b_fullparam.json`](benchmarks/results/exaone_12b_fullparam.json) |
| `BlockNCA-Sub16(diag)` (`B=1, ga=4, ckpt=ON`) | `1.27924` | `77.70 MB` | `5.878` | `169.55` | — | [`exaone_12b_fullparam.json`](benchmarks/results/exaone_12b_fullparam.json) |
| **`StreamSubPolar16-NCA(k2,rc)`** (`B=4, ckpt=OFF`) | **`1.28243`** | `78.74 MB` | `7.439` | `136.28` | `300.6 tok/s` (`1.15×` to Adaf) | [`step4_finale.json`](benchmarks/results/step4_finale.json) |
| **`StreamBlockNCA-Zero(k2,rc)`** (`B=4, ckpt=OFF`) | **`1.28331`** | **`17.79 MB`** (`575×` < AdamW) | `7.382` | **`104.43`** | **`392.2 tok/s`** (**`1.48×` wall speedup** to Adaf @ `101.65s`) | [`idea12_stream_exaone12b_rmsclip.json`](benchmarks/results/idea12_stream_exaone12b_rmsclip.json) |
| `Adafactor-Zero` (`B=1, ga=4, ckpt=ON`) | `1.28659` | `4.74 MB` | `5.810` | `149.23` | `~274 tok/s` | [`exaone_12b_fullparam.json`](benchmarks/results/exaone_12b_fullparam.json) |

### 2.4 `Qwen/Qwen3.5-4B` (4.0B Hybrid — Top 8/32 Full-Rank = `892.5M` trainable & Top 16/32 = `1.785B` capacity)

| Experiment / Optimizer | Best Val Loss | Optimizer State | Peak VRAM (GiB) | Wall Time / Step | Source JSON |
|---|---:|---:|---:|---:|---|
| Top 8/32 (`892.5M`) `AdamW-SR` | **CUDA OOM** | — | > 8.0 | — | [`qwen35_4b_fullrank.json`](benchmarks/results/qwen35_4b_fullrank.json) |
| Top 8/32 (`892.5M`) **`BlockNCA-Sub16(diag)`** | **`1.18494`** | `44.00 MB` | `3.841` | `338.48s` | [`qwen35_4b_fullrank.json`](benchmarks/results/qwen35_4b_fullrank.json) |
| Top 8/32 (`892.5M`) **`BlockNCA-Zero(diag)`** | **`1.18495`** | **`13.52 MB`** | **`3.724`** | `332.35s` | [`qwen35_4b_fullrank.json`](benchmarks/results/qwen35_4b_fullrank.json) |
| Top 8/32 (`892.5M`) `Adafactor-Zero` | `1.18540` | `2.40 MB` | `3.614` | `321.87s` | [`qwen35_4b_fullrank.json`](benchmarks/results/qwen35_4b_fullrank.json) |
| Top 8/32 (`892.5M`) `BlockNCA-Polar(int8)` | `1.19424` | `900.41 MB` | `5.069` | `552.67s` | [`qwen35_4b_fullrank.json`](benchmarks/results/qwen35_4b_fullrank.json) |
| Top 8/32 (`892.5M`) `Muon-Decoupled-SR` | `1.24528` | `3,574.94 MB` | `7.210` | `617.99s` | [`qwen35_4b_fullrank.json`](benchmarks/results/qwen35_4b_fullrank.json) |
| **Top 16/32 (`1.785B` full-rank!) `StreamBlockNCA-Zero`** | **`finite=True`** | **`28.80 MB`** | **`3.900`** *(AdamW needs `~21.5 GiB`)* | `2,639 ms/step` | [`step4_finale.json`](benchmarks/results/step4_finale.json) |

---

## Reproduce Part I (Standalone Hardware Suite)

```bash
# 1. Pure-Rust RX 6600 benchmark
HSA_OVERRIDE_GFX_VERSION=10.3.0 cargo run --release --manifest-path benches/Cargo.toml

# 2. Zero-PyTorch Python FFI benchmark
HSA_OVERRIDE_GFX_VERSION=10.3.0 PYTHONPATH=./python python benches/bench_rx6600.py

# 3. GPU-vs-CPU parity & leak suite (run sequentially so free VRAM check is isolated)
HSA_OVERRIDE_GFX_VERSION=10.3.0 cargo test --release --manifest-path tests/Cargo.toml -- --test-threads=1 --nocapture

# 4. Python API & protocol suite
HSA_OVERRIDE_GFX_VERSION=10.3.0 PYTHONPATH=./python python tests/test_python_api.py
```
