# `stream-block-nca` — Verified Hardware Benchmarks & Numerical Parity

All measurements below were collected directly on a single **AMD Radeon RX 6600 (8 GiB VRAM, RDNA2, 224 GB/s theoretical HBM/VRAM bandwidth)** with **zero PyTorch** anywhere in the benchmark process (`benches/gpu_bench.rs`, `benches/bench_rx6600.py`, `tests/gpu_parity_test.rs`, `tests/test_python_api.py`), using non-zero pseudo-random tensors.

---

## 1. Standalone GPU Throughput, Bandwidth & Memory Footprint

**Environment**: `HSA_OVERRIDE_GFX_VERSION=10.3.0`, Triton 3.2.0 AOT `.hsaco` (`0` VGPR/SGPR spills) + pure Rust HIP (`sbn-hip` / `sbn-ffi`), `k = 2` Lazy Block-NCA (`50%` NCA steps + `50%` cached steps).

### Single Matrix Microbenchmarks

| Workload | Shape | Dtype | Rust Avg (ms/step) | NCA / Cached (ms) | Python FFI (ms) | Alg. BW (GB/s) | 3x-RW Equiv (GB/s) | Optimizer State | Bytes / Param |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 MLP | `768 × 3072` | FP16 | `0.181` | `0.198 / 0.151` | `0.177` | `117.4` | `78.3` | `43,032 B` | `0.01824` |
| GPT-2 MLP | `768 × 3072` | FP32 | `0.100` | `0.127 / 0.081` | `0.101` | `424.4`* | `282.9`* | `43,032 B` | `0.01824` |
| EXAONE-1.2B MLP | `2048 × 8192` | FP16 | `1.082` | `1.248 / 0.922` | `1.083` | `139.6` | `93.0` | `237,592 B` | `0.01416` |
| EXAONE-1.2B MLP | `2048 × 8192` | FP32 | **`1.501`** | `1.707 / 1.295` | `1.513` | **`201.2`** | `134.1` | `237,592 B` | `0.01416` |

*\*`768 × 3072` FP32 working set fits inside RX 6600's 32 MiB Infinity Cache. `2048 × 8192` FP32 (`201.2 GB/s`) achieves **89.8%** of RX 6600's 224 GB/s peak VRAM bandwidth.*

### Full Model Optimizer Benchmarks

| Model Workload | Dtype | Rust Latency (ms/step) | Python FFI (ms/step) | Speedup vs PyTorch BlockNCA (`64.70 ms`) | Speedup vs PyTorch AdamW (`39.74 ms`) | Optimizer State | Bytes / Param | Live VRAM Usage |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **12L 85M** (`84.9M`, 48 `Core2D` mats) | **FP16** | **`6.864`** | **`6.869`** | **`9.43×`** | **`5.79×`** | `1.513 MiB` | `0.01868` | — |
| **12L 85M** (`84.9M`, 48 `Core2D` mats) | **FP32** | **`5.949`** | **`6.001`** | **`10.88×`** | **`6.68×`** | `1.513 MiB` | `0.01868` | — |
| **30L EXAONE-1.2B** (`1.28B`, 272 tensors) | **FP16** | **`89.59`** *(body `77.74` + 102k embed `11.88`)* | — | — | — | **`16.94 MiB`** *(vs AdamW `14.30 GiB` = **`864×` smaller**)* | **`0.01389`** | **`2.79 / 7.98 GiB`** *(weights `2.38` + 1 stream grad `0.39`)* |

- Scratch arena for full `1.28B` streaming step: **`0.90 MiB`** (`0` per-step dynamic allocations).

---

## 2. Numerical Parity, Stochastic Rounding & Stability Verification

Verified sequentially via `tests/gpu_parity_test.rs` (`6/6` pass) and `tests/test_python_api.py` (all 5 buffer protocols: `HipBuffer`, raw `int`, `__cuda_array_interface__`, `__dlpack__`, `numpy`):

| Test Suite | Scope | Measured Result |
|---|---|---|
| **Core2D FP32 10-step CPU-GPU Parity** | `256×512`, `768×3072`, odd `130×195` (`loss_scale=16`) | `max |ΔW| <= 1.34e-7`, `max_state_diff <= 5.66e-7` |
| **FP16 Sub-ULP Stochastic Rounding** | 200 steps @ `lr=2e-5` (`< 0.021 ULP`) | `drift_fp16 = 0.004011` vs `drift_fp32 = 0.004005` (**`0.137%` rel err**, **`100.00%` bit-exact** vs CPU Philox SR) |
| **FP16 Subnormal SR Bit-Parity** | 4,096 subnormal edge cases | **`4096 / 4096` (`100.00%`) bit-exact** |
| **BF16 Sub-ULP Stochastic Rounding** | 200 steps @ `lr=2e-4` (`< 0.026 ULP`) | `drift_bf16 = 0.039974` vs `drift_bf32 = 0.039995` (**`0.051%` rel err**) |
| **6-Layer Inter-Layer Depth Chain** | Asymmetric gradient spike/lag across 6 layers | Lagging L2 boosted (`gain=1.449`), spiking L3 dampened (`gain=0.690`), strict `|gamma| <= 0.50` |
| **Huge Embed2D & Vector1D** | `32768×256` parity + `102400×2048` FP16 live step | `max |ΔW| = 1.49e-8`; 210M embed state = `417,816 B` (`0.00199 B/param`); Vector1D zero-WD verified |
| **Atomic NaN / ±Inf Guard** | `NaN`, `+Inf`, `-Inf` across Core2D, Embed2D, Vector1D | `0 B` weight/state corruption (CPU sync-free), clean recovery on next step |
| **100-Step Streaming Leak Check** | `2048×8192` FP16 `step_param_and_free` × 100 | `baseline_free = 7906.0 MiB -> final_free = 7906.0 MiB` (**`0 B` VRAM leaked**) |
| **Python FFI Parity & Protocols** | `HipBuffer` / raw `int` / CAI / DLPack / `numpy` | `max |ΔW| = 3.58e-7`, 55-step streaming **`0 B` leaked**, zero `torch` in `sys.modules` |

---

## Reproduce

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
