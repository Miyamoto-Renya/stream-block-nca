# `stream-block-nca` — StreamBlockNCA-Zero(k2)

A standalone, **zero-PyTorch**, streaming GPU optimizer implementing **StreamBlockNCA-Zero(k2)** from first principles in **Triton 3.2.0 (AOT `.hsaco`)** and **pure Rust + ROCm HIP (`libamdhip64.so`)**.

## Highlights

- **Zero PyTorch / Zero External Rust Crates**: Pure Rust (`sbn-core`, `sbn-hip`, `sbn-ffi`), dynamic `dlopen` of `libamdhip64.so`, and stdlib-`ctypes` Python bindings.
- **Extreme Memory Efficiency (`~0.014 B/param`)**: Factored row/column 2nd moments + `64×64` tiled Block-NCA state — `237.6 KiB` persistent state for a `2048×8192` (`16.78M`) weight matrix (~700× smaller than FP32 AdamW).
- **Minimal-HBM 3-Pass Streaming Architecture**: Update each layer's weights as its gradient finishes backward and immediately free/recycle the gradient buffer. Zero host-device synchronization during `step_param` or `finalize_step`.
- **Lazy Block-NCA (`k = 2`)**: Runs stateless `K = 8` Hutchinson Rademacher sketches (zero probe buffer), residual block log-RMS, and CFL-stable 2D 5-point Neumann spatial + 1D inter-layer depth diffusion-reaction (`alpha_sp + alpha_dep <= 0.5` strictly enforced at config build) every `k` steps, caching `gain_grid` in between.
- **Exact Bit-Level Stochastic Rounding**: Stateless Philox-4x32-10 PRNG + exact normal/subnormal IEEE-754 FP16 and BF16 stochastic rounding eliminate small-LR weight swamping with bit-for-bit parity between CPU (`sbn-core`) and GPU (`triton_kernels`).
- **Atomic On-GPU Non-Finite Guard**: Any `NaN`/`Inf` in `G` skips the parameter update cleanly on GPU without mutating weights or optimizer state and without CPU sync.

## Architecture

```text
stream-block-nca/
├── Cargo.toml                 # Workspace root
├── SPEC.md                    # Locked mathematical & binary ABI contract
├── crates/
│   ├── sbn-core/              # Config (CFL validation), topology, Philox/SR, CPU reference
│   ├── sbn-hip/               # Dynamic libamdhip64.so loader, .hsaco registry, StreamBlockNca API
│   └── sbn-ffi/               # C ABI shared library (libstream_block_nca.so)
├── include/
│   └── stream_block_nca.h     # C header for sbn-ffi
├── triton_kernels/
│   ├── compile.py             # Torch-free Triton 3.2.0 AOT compiler (gfx1030 + gfx1032)
│   └── compiled/              # manifest.json + <arch>/*.hsaco binaries
├── python/stream_block_nca/   # Zero-PyTorch ctypes wrapper (raw ptr / numpy / DLPack / CAI)
├── examples/                  # Rust and zero-PyTorch Python streaming examples
├── tests/                     # GPU-vs-CPU parity, SR unbiasedness, depth coupling, NaN guard
└── benches/                   # AMD RX 6600 latency, HBM bandwidth, and memory benchmarks
```

### Parameter Regimes (Automatic by Shape)

| Regime | Condition | Algorithm | Persistent State |
|---|---|---|---|
| `Core2D` | `min(m, n) >= 64`, `max(m, n) <= 16384` | 3-pass StreamBlockNCA-Zero(k2), `64×64` tiles | `4(m+n) + 48·Br·Bc` B |
| `Embed2D` | `min(m, n) >= 64`, `max(m, n) > 16384` | 3-pass factored Adafactor + decoupled WD + SR | `4(m+n)` B |
| `Vector1D` | `min(m, n) < 64` | Single-launch FP32 AdamW (no WD) + SR | `8·m·n` B |

## Quick Build (AMD ROCm / RX 6600)

```bash
# 1. AOT-compile all 18 Triton kernels for both gfx1030 and gfx1032 (zero PyTorch)
HSA_OVERRIDE_GFX_VERSION=10.3.0 python triton_kernels/compile.py

# 2. Build Rust workspace (sbn-core, sbn-hip, sbn-ffi)
cargo build --release

# 3. Run core CPU unit tests
cargo test -p sbn-core
```

## Quick Usage

### Rust (`sbn-hip` / `sbn-core`)

```rust
use sbn_core::DType;
use sbn_hip::StreamBlockNca;

let mut opt = StreamBlockNca::builder()
    .lr(3.5e-5)
    .nca_every(2)
    .per_param_rms_clip(0.003)
    .build_hip()?;

let h = opt.register_param("model.layers.0.mlp.down_proj.weight", 2048, 8192, DType::Fp16)?;
// As each layer's gradient finishes backward on `stream`:
unsafe { opt.step_param_raw(h, w_dev_ptr, g_dev_ptr, stream)?; }
// End of step (updates 1-step-lagged inter-layer depth Laplacians on GPU, zero sync):
opt.finalize_step(stream)?;
```

### Python (Zero PyTorch)

```python
from stream_block_nca import StreamBlockNca

opt = StreamBlockNca(lr=3.5e-5, nca_every=2, device="hip")
h = opt.register("model.layers.0.mlp.down_proj.weight", shape=(2048, 8192), dtype="fp16")
opt.step_param(h, w_ptr, g_ptr)   # accepts raw int device ptr, numpy array, DLPack, or CAI
opt.finalize_step()
```

## Specification & Benchmarks

![Block-NCA Optimizer Breakthrough Summary](assets/fig15_block_nca_optimizer_breakthrough.png)

- See [SPEC.md](SPEC.md) for the complete mathematical formulation, bit-level Rademacher/Philox/SR definitions, buffer layouts, C-order kernel ABIs, and `manifest.json` schema.
- See [BENCHMARKS.md](BENCHMARKS.md) and [`benchmarks/results/`](benchmarks/results/) for full AMD RX 6600 hardware measurements, parity verification, and 4-LLM training results:
  - **Standalone Kernel Bandwidth (`2048×8192` FP32)**: `1.501 ms/step`, **`201.2 GB/s`** (**89.8%** of RX 6600's 224 GB/s peak bandwidth).
  - **12L `85M` Optimizer Speed**: `5.949 ms` (FP32) / `6.864 ms` (FP16) — **`10.88×` / `9.43×` faster** than PyTorch BlockNCA (`64.70 ms`) and **`6.68×` / `5.79×` faster** than PyTorch AdamW (`39.74 ms`).
  - **30L `1.28B` Live Engine Footprint**: **`89.59 ms/step`**, optimizer state **`16.94 MiB`** (`0.01389 B/param`, **`864×` smaller** than FP32 AdamW), live VRAM **`2.79 / 7.98 GiB`**, `0 B` leak, `0.137%` FP16 SR drift (`100%` bit-exact vs CPU).
  - **Multi-LLM End-to-End Proof (4 Models on 8 GiB RX 6600)**: Outperforms `Adafactor-Zero` on all 4 models (`GPT-2 124M`, `Qwen3-0.6B`, `EXAONE-1.2B`, `Qwen3.5-4B`), delivers **`1.48×` wall-clock speedup** on `EXAONE-1.2B` (`17.79 MB` opt state, `392.2 tok/s`), and scales to **`1.785B` full-rank trainable parameters** (`16/32` layers of `Qwen3.5-4B`) in just **`3.90 GiB` peak VRAM**.
