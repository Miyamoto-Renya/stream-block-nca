# StreamBlockNCA-Zero(k2) — Architecture, Mathematical & Binary ABI Specification

> **Status**: LOCKED (v1.0)
> **Scope**: Authoritative contract shared by `crates/sbn-core`, `triton_kernels/`, `crates/sbn-hip`, `crates/sbn-ffi`, `python/stream_block_nca`, `tests/`, and `benches/`.
> **Hard Rules**: Zero PyTorch anywhere; 100% standalone at `/home/renya/stream-block-nca`; zero host-device synchronization during `step_param` and `finalize_step`.

---

## 1. System Overview & Target Hardware

`StreamBlockNCA-Zero(k2)` is a streaming, ultra-low-memory GPU optimizer built from first principles in **Triton 3.2.0 (AOT `.hsaco`)** and **pure Rust + ROCm HIP (`libamdhip64.so`)**.

- **Target Hardware**: AMD Radeon RX 6600 (RDNA2, wave32, 8 GiB VRAM).
  - Under `HSA_OVERRIDE_GFX_VERSION=10.3.0`, ROCm reports `gcnArchName = gfx1030`.
  - Without the override, RX 6600 natively reports `gcnArchName = gfx1032`.
  - **Requirement**: `triton_kernels/compile.py` MUST compile `.hsaco` binaries for **both** `gfx1030` and `gfx1032` (wave32) and index them by architecture in `triton_kernels/compiled/manifest.json`. `sbn-hip` queries device `gcnArchName`, strips any `:...` suffix (e.g. `:sramecc-:xnack-`), and loads the matching architecture's `.hsaco` modules.
- **Streaming Lifecycle**:
  1. Register parameters once via `register_param(name, rows, cols, dtype)` -> `ParamHandle(slot)`.
  2. During backward, as each parameter's gradient finishes computing, invoke `step_param_raw(handle, w_ptr, g_ptr, stream)` (or `step_param_and_free`). The gradient buffer `G` can be freed/recycled immediately once queued on `stream`.
  3. At the end of the step, invoke `finalize_step(stream)` to update the 1-step-lagged inter-layer 1D Neumann depth Laplacians across module chains on GPU (zero CPU sync).

---

## 2. Data Types, Parameter Classification & Memory Budget

### 2.1 Data Types (`DType`)

| Variant | C ABI (`u32`) | Bytes | Encoding | Writeback |
|---|---|---|---|---|
| `Fp32` | `0` | 4 | IEEE-754 binary32 | Exact FP32 store |
| `Fp16` | `1` | 2 | IEEE-754 binary16 | Bit-level Philox SR (§4.3) |
| `Bf16` | `2` | 2 | IEEE-754 bfloat16 (top 16 bits of FP32) | Bit-level Philox SR (§4.4) |

Weights `W` and gradients `G` for a registered parameter share the same `DType` and are stored **row-major contiguous** with logical shape `(m, n)` (`rows = m`, `cols = n`, stride `(n, 1)`). All internal reduction, moment, NCA, and update arithmetic is performed in **FP32**.

### 2.2 Parameter Classification (`ParamKind`)

Classification is deterministic from `(m, n)`:

| `ParamKind` | Condition | Algorithm | Persistent Per-Param State (bytes) |
|---|---|---|---|
| `Vector1D` | `min(m, n) < 64` | Single-launch exact FP32 AdamW (`wd = 0.0`) + RMS grad clip + Philox SR | `8 * m * n` (`m_buf`, `v_buf` FP32) |
| `Core2D` | `min(m, n) >= 64 && max(m, n) <= 16384` | 3-pass StreamBlockNCA-Zero(k2), `64x64` tiles (`Br = ceil(m/64)`, `Bc = ceil(n/64)`) | `4 * (m + n) + 48 * Br * Bc` |
| `Embed2D` | `min(m, n) >= 64 && max(m, n) > 16384` | 3-pass factored Adafactor (`64x64` tiles, no NCA grid) + decoupled WD + Philox SR | `4 * (m + n)` |

Plus per-slot optimizer-level scalar arrays (6 scalars = `24 bytes` per registered parameter: `param_step`, `layer_e`, `layer_e_init`, `layer_gamma_bar`, `layer_de`, `layer_dg`).

**Exact `Core2D` state breakdown** (for `m = 2048, n = 8192`, `Br = 32, Bc = 128`, `Br*Bc = 4096`):
- `r[m]`: `8,192 B`
- `c[n]`: `32,768 B`
- `u[Br*Bc]`, `rho[Br*Bc]`, `gamma[Br*Bc]`, `gain_grid[Br*Bc]`: `4 * 16,384 = 65,536 B`
- `h_prev[Br*Bc*8]`: `131,072 B`
- Total persistent state: `237,568 B` (`0.01416 B/param` on `16,777,216` params).

---

## 3. Configuration (`Config`) & Strict Validation

| Field | Type | Default | Strict Validation Rule |
|---|---|---|---|
| `lr` | `f32` | `3.5e-5` | finite, `>= 0.0` |
| `weight_decay` | `f32` | `0.01` | finite, `>= 0.0` (ignored / forced `0.0` for `Vector1D`) |
| `beta1` | `f32` | `0.9` | finite, `0.0 <= beta1 < 1.0` |
| `beta2` | `f32` | `0.999` | finite, `0.0 <= beta2 < 1.0` |
| `eps` | `f32` | `1e-16` | finite, `> 0.0` (Adafactor squared-moment floor) |
| `adam_eps` | `f32` | `1e-8` | finite, `> 0.0` (1D AdamW denominator floor) |
| `per_param_rms_clip` | `f32` | `0.003` | finite, `>= 0.0` (`0.0` disables pre-clip, i.e. `clip_s = 1.0`) |
| `rms_clip` | `f32` | `1.0` | finite, `> 0.0` (post-preconditioning update RMS cap) |
| `loss_scale` | `f32` | `1.0` | finite, `> 0.0` (runtime mutable via `set_loss_scale`) |
| `nca_every` | `u32` | `2` | `>= 1` (`k` in `StreamBlockNCA-Zero(k2)`) |
| `beta_u` | `f32` | `0.9` | finite, `0.0 <= beta_u < 1.0` |
| `beta_rho` | `f32` | `0.85` | finite, `0.0 <= beta_rho < 1.0` |
| `beta_e` | `f32` | `0.9` | finite, `0.0 <= beta_e < 1.0` |
| `alpha_sp` | `f32` | `0.20` | finite, `>= 0.0` |
| `alpha_dep` | `f32` | `0.15` | finite, `>= 0.0` |
| **CFL invariant** | — | `0.35 <= 0.5` | **STRICT**: `alpha_sp + alpha_dep <= 0.5` (config build MUST return `Err` if violated!) |
| `nca_decay` | `f32` | `0.08` | finite, `0.0 <= nca_decay < 1.0` |
| `w_rho` | `f32` | `0.45` | finite |
| `w_u` | `f32` | `0.15` | finite |
| `w_depth` | `f32` | `0.25` | finite |
| `hier_var_weight` | `f32` | `0.50` | finite |
| `delta_max` | `f32` | `0.50` | finite, `> 0.0` |
| `gain_log_clamp` | `f32` | `1.5` | finite, `> 0.0` |
| `seed` | `u64` | `0x5342_4E30_2026_0001` | Base seed for stateless Philox SR |

**CFL Stability Proof**: Both the normalized 2D 5-point Neumann spatial Laplacian $\Delta_{\text{sp}}$ and the normalized 1D 3-point Neumann depth Laplacian $\Delta_{\text{dep}}$ have eigenvalues in $[-2, 0]$. The explicit diffusion operator $I + \alpha_{\text{sp}} \Delta_{\text{sp}} + \alpha_{\text{dep}} \Delta_{\text{dep}}$ has eigenvalues in $[1 - 2(\alpha_{\text{sp}} + \alpha_{\text{dep}}), 1]$, which is strictly non-negative and non-oscillatory iff $\alpha_{\text{sp}} + \alpha_{\text{dep}} \le 0.5$.

---

## 4. Exact Stateless Hash, PRNG & Bit-Level Stochastic Rounding

CPU Rust (`sbn-core`) and GPU Triton (`triton_kernels/`) MUST implement these **exact bit-level formulas** so deterministic computations match to FP32 tolerance and stochastic rounding matches **bit-for-bit**.

### 4.1 Parameter Seed (`fnv1a_32`)

Derived once at `register_param(name, ...)` from the UTF-8 bytes of `name`:

```text
h: u32 = 0x811C_9DC5
for byte in name.as_bytes():
    h = (h ^ (byte as u32)).wrapping_mul(0x0100_0193)
param_seed = h
```

### 4.2 Stateless Rademacher Hash (`K = 8` probes, zero probe buffer)

Using the Murmur3 32-bit finalizer (all `u32` wrapping arithmetic):

```text
fn hash_u32(x: u32) -> u32:
    z = x.wrapping_add(0x9E37_79B9)
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B)
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35)
    return z ^ (z >> 16)
```

For any global row index `i` (`0 <= i < m`) and global col index `j` (`0 <= j < n`):
- `hr = hash_u32((i as u32) ^ (param_seed ^ 0x517C_C1B7))`
- `hc = hash_u32((j as u32) ^ (param_seed ^ 0xA2F8_3D65))`
- For probe `q in 0..8`:
  - `xi_q(i)   = 2.0 * (((hr >> q) & 1u32) as f32) - 1.0`  (in `{-1.0, +1.0}`)
  - `zeta_q(j) = 2.0 * (((hc >> q) & 1u32) as f32) - 1.0`  (in `{-1.0, +1.0}`)

Only ONE `hash_u32` evaluation per row and ONE per column generates all 8 independent Rademacher probes in registers.

### 4.3 Stateless Philox-4x32-10 PRNG (Exact Match with Triton 3.2.0 `tl.philox`)

Given `config_seed: u64`, `param_seed: u32`, completed `step_id: u32` (1-indexed: `1, 2, ...`), and linear element index `idx: u64 = (i as u64) * (n as u64) + (j as u64)` (or `idx` for 1D):

- Key split:
  - `k0: u32 = param_seed ^ (config_seed & 0xFFFF_FFFF) as u32`
  - `k1: u32 = step_id ^ ((config_seed >> 32) & 0xFFFF_FFFF) as u32`
  - Equivalently `sr_seed: u64 = (k0 as u64) | ((k1 as u64) << 32)`.
- Counter init:
  - `c0: u32 = (idx & 0xFFFF_FFFF) as u32`
  - `c1: u32 = ((idx >> 32) & 0xFFFF_FFFF) as u32`  (note: `0` whenever `m * n <= 2^32`)
  - `c2: u32 = 0`
  - `c3: u32 = 0`
- Constants:
  - `PHILOX_KEY_A   = 0x9E37_79B9u32`
  - `PHILOX_KEY_B   = 0xBB67_AE85u32`
  - `PHILOX_ROUND_A = 0xD251_1F53u32`
  - `PHILOX_ROUND_B = 0xCD9E_8D57u32`
- 10 rounds (`n_rounds = 10`, identical to Triton 3.2.0 `tl.philox_impl`):

```text
for _ in 0..10:
    p0 = c0
    p2 = c2
    c0 = umulhi_u32(PHILOX_ROUND_B, p2) ^ c1 ^ k0
    c2 = umulhi_u32(PHILOX_ROUND_A, p0) ^ c3 ^ k1
    c1 = PHILOX_ROUND_B.wrapping_mul(p2)
    c3 = PHILOX_ROUND_A.wrapping_mul(p0)
    k0 = k0.wrapping_add(PHILOX_KEY_A)
    k1 = k1.wrapping_add(PHILOX_KEY_B)
return rand_u32 = c0
```

Where `umulhi_u32(a, b) = (((a as u64) * (b as u64)) >> 32) as u32` (maps directly to `tl.math.umulhi` in Triton). When `idx < 2^32` (`c1 == 0`), this is bit-for-bit identical to `tl.randint(sr_seed, c0).to(tl.uint32, bitcast=True)`.

### 4.4 Bit-Level IEEE-754 FP32 -> FP16 Stochastic Rounding (`sr_f32_to_fp16`)

Produces exact unbiased `u16` IEEE-754 binary16 bits across **both** normal and subnormal ranges without hardware rounding drift or overflow to `Inf`:

```text
// 1. Clamp to finite FP16 range [-65504.0, +65504.0]
x_c = clamp(x, -65504.0f32, 65504.0f32)
b   = bitcast_u32(x_c)
ax  = abs(x_c)

// 2. Normal FP16 branch (|x_c| >= 2^-14 = 6.103515625e-5):
//    Add 13 uniform random bits to discarded mantissa bits [12:0],
//    truncate [12:0], and pack directly to FP16 bits.
//    Note: max mag_bits = 0x477F_E000 (65504.0), so + 0x1FFF cannot carry into Inf.
b_norm  = (b + (rand_u32 & 0x1FFFu32)) & 0xFFFF_E000u32
sign16  = ((b_norm >> 16) & 0x8000u32) as u16
exp32   = (b_norm >> 23) & 0xFFu32          // guaranteed in [113, 142]
exp16   = ((exp32 - 112u32) << 10) as u16   // in [1, 30] << 10
mant16  = ((b_norm >> 13) & 0x03FFu32) as u16
bits_normal = sign16 | exp16 | mant16

// 3. Subnormal FP16 branch (|x_c| < 2^-14):
//    Every subnormal is k * 2^-24 (k in 0..1023), and k = 1024 (0x0400) is 2^-14 (first normal!).
s_sub    = ax * 16777216.0f32               // exact * 2^24, in [0.0, 1024.0)
u_sub    = ((rand_u32 & 0x00FF_FFFFu32) as f32) * 5.960464477539063e-8f32 // * 2^-24, in [0, 1)
k_sub    = min(floor(s_sub + u_sub) as u32, 1024u32) as u16
bits_sub = (((b >> 16) & 0x8000u32) as u16) | k_sub

// 4. Select without branching
fp16_bits = select(ax >= 6.103515625e-5f32, bits_normal, bits_sub)
```

### 4.5 Bit-Level IEEE-754 FP32 -> BF16 Stochastic Rounding (`sr_f32_to_bf16`)

Produces exact unbiased `u16` IEEE-754 bfloat16 bits:

```text
// Clamp to BF16 max finite (0x7F7F_0000 = 3.38953139e38f32) so + 0xFFFF cannot carry into Inf
x_c      = clamp(x, -3.3895313892515355e38f32, 3.3895313892515355e38f32)
b        = bitcast_u32(x_c)
rand16   = rand_u32 & 0xFFFFu32
bf16_bits = ((b + rand16) >> 16) as u16
```

*(Note: BF16 -> FP32 load is `bitcast_f32((bf16_bits as u32) << 16)`. FP16 -> FP32 load is standard IEEE-754 binary16 -> binary32 exact widening.)*

---

## 5. Exact Mathematical Algorithm

### 5.1 Atomic Non-Finite Guard Invariant

On **every** parameter update (`Core2D`, `Embed2D`, `Vector1D`):
- Define `inv_loss_scale = 1.0f32 / loss_scale`.
- Unscale every valid element `g_ij = g_raw_ij * inv_loss_scale` in FP32.
- If **any** valid element has `!isfinite(g_ij)` (NaN or +/-Inf), the step is **atomically skipped on GPU with zero CPU sync**:
  - **INVARIANT**: Pass 1 NEVER writes to any persistent per-param state (`r, c, u, rho, gamma, gain_grid, h_prev, param_step, layer_e, layer_e_init, layer_gamma_bar`) or to `W`.
  - Pass 2 checks `nonfinite_flag[0] != 0` FIRST and exits immediately without mutating ANY persistent state or `param_step`.
  - Pass 3 checks `nonfinite_flag[0] != 0` FIRST and exits immediately without mutating `W`.

### 5.2 `Core2D` — 3-Pass StreamBlockNCA-Zero(k2)

Let `BLOCK_M = 64`, `BLOCK_N = 64`, `Br = (m + 63) / 64`, `Bc = (n + 63) / 64`, `num_blocks = Br * Bc`.
For tile `(a, c)` (`0 <= a < Br`, `0 <= c < Bc`), valid element counts are:
- `cnt_r(a) = min(64, m - 64 * a)`
- `cnt_c(c) = min(64, n - 64 * c)`

#### Pass 1 (`sbn_pass1_stats_sketch_{fp32,fp16,bf16}`, grid `(Br, Bc, 1)`)
1. Read `prev_step = param_step[slot]`, compute `next_step = prev_step + 1`:
   - `do_nca = (next_step == 1) || ((next_step - 1) % nca_every == 0)`
   - `has_prev_h = (prev_step > 0)`
2. Load `G` tile `[64a..64a+64, 64c..64c+64]` with mask `i < m && j < n`, other `0.0`, cast to FP32, multiply by `inv_loss_scale` -> `g_tile`.
3. Finite check: if any element in `g_tile` is NaN or Inf (`(g_tile != g_tile) | (abs(g_tile) == inf)`), `atomic_or(nonfinite_ptr, 1)`.
4. Compute `g2_tile = g_tile * g_tile`.
   - `atomic_add(scalars_ptr + 0, sum(g2_tile))` (`grad_sq_sum`)
   - `atomic_add(r_cur_ptr + offs_m, sum(g2_tile, axis=1))` (masked `offs_m < m`)
   - `atomic_add(c_cur_ptr + offs_n, sum(g2_tile, axis=0))` (masked `offs_n < n`)
5. **ONLY if `do_nca`**:
   - Store `g2_blk_ptr[a * Bc + c] = sum(g2_tile) / ((cnt_r(a) * cnt_c(c)) as f32)`.
   - Load `W` tile (masked `i < m && j < n`, other `0.0`, cast to FP32) and `atomic_add(scalars_ptr + 1, sum(w_tile * w_tile))` (`w_sq_sum`).
   - Compute stateless `K = 8` Rademacher sketch (§4.2):
     - For `q in 0..8`:
       - `h_raw[q] = 0.015625f32 * sum_{j}( (sum_{i} xi_q(i) * g_tile[i, j]) * zeta_q(j) )`
   - Unit-normalize `h_raw[0..8]` safely against underflow:
     - `h_max = max_{q=0..7} |h_raw[q]|`
     - If `h_max > 1e-30f32`:
       - `s[q] = h_raw[q] / h_max`
       - `inv_norm = 1.0f32 / sqrt(sum_{q=0..7} s[q] * s[q])`
       - `h_unit[q] = s[q] * inv_norm`
     - Else: `h_unit[q] = 0.0f32`
   - Write `h_cur_ptr[(a * Bc + c) * 8 + q] = h_unit[q]` for `q in 0..8`.
   - Cosine coherence:
     - If `has_prev_h`:
       - `dot = sum_{q=0..7} h_unit[q] * h_prev_ptr[(a * Bc + c) * 8 + q]`
       - `c_blk_ptr[a * Bc + c] = clamp(dot, -1.0f32, 1.0f32)`
     - Else:
       - `c_blk_ptr[a * Bc + c] = 0.0f32`

*(When `do_nca == false`, Pass 1 does NOT read `W` or `h_prev` and does NOT write `g2_blk`, `c_blk`, or `h_cur`!)*

#### Pass 2 (`sbn_pass2_moments_nca`, grid `(1, 1, 1)`)
1. If `nonfinite_ptr[0] != 0`: return immediately.
2. `step = param_step_ptr[slot] + 1`; store `param_step_ptr[slot] = step`.
3. Per-param RMS gradient clip:
   - `grad_sq_sum = scalars_ptr[0]`
   - `g_bar2 = grad_sq_sum / ((m as f32) * (n as f32))`
   - `rms_g = sqrt(max(g_bar2, 0.0f32))`
   - `clip_s = if per_param_rms_clip > 0.0f32 && rms_g > per_param_rms_clip { per_param_rms_clip / rms_g } else { 1.0f32 }`
   - `clip_s2 = clip_s * clip_s`
4. Factored 2nd moments + bias correction:
   - `bc2 = max(1.0f32 - pow(beta2, step as f32), 1e-12f32)`
   - `inv_bc2 = 1.0f32 / bc2`
   - For `i in 0..m`:
     - `r_cur_mean = r_cur_ptr[i] / (n as f32)`
     - `r_new = beta2 * r_ptr[i] + (1.0f32 - beta2) * (clip_s2 * r_cur_mean)`
     - store `r_ptr[i] = r_new`
     - accumulate `r_hat_sum += r_new * inv_bc2`
   - `r_mean = r_hat_sum / (m as f32)`
   - `r_mean_safe = max(r_mean, eps)`
   - For `i in 0..m`:
     - `r_hat_i = r_ptr[i] * inv_bc2`
     - `inv_r_i = 1.0f32 / sqrt(max(r_hat_i / r_mean_safe, eps))`
     - store `inv_r_ptr[i] = inv_r_i`
     - accumulate `row_term_sum += (r_cur_ptr[i] / (n as f32)) * inv_r_i * inv_r_i`
   - For `j in 0..n`:
     - `c_cur_mean = c_cur_ptr[j] / (m as f32)`
     - `c_new = beta2 * c_ptr[j] + (1.0f32 - beta2) * (clip_s2 * c_cur_mean)`
     - store `c_ptr[j] = c_new`
     - `c_hat_j = c_new * inv_bc2`
     - `inv_c_j = 1.0f32 / sqrt(max(c_hat_j, eps))`
     - store `inv_c_ptr[j] = inv_c_j`
     - accumulate `col_term_sum += c_cur_mean * inv_c_j * inv_c_j`
5. Factored zero-extra-pass `rms_u_scale` (rank-1 exact moment estimator):
   - `row_term = row_term_sum / (m as f32)`
   - `col_term = col_term_sum / (n as f32)`
   - `rms_u_sq = if g_bar2 > 1e-30f32 { clip_s2 * (row_term * col_term) / g_bar2 } else { 0.0f32 }`
   - `rms_u = sqrt(max(rms_u_sq, 0.0f32))`
   - `rms_u_scale = if rms_u > rms_clip { rms_clip / rms_u } else { 1.0f32 }`
   - Store `scalars_ptr[2] = clip_s`, `scalars_ptr[3] = rms_u_scale`, `scalars_ptr[4] = r_mean`.
6. Lazy Block-NCA (`do_nca = (step == 1) || ((step - 1) % nca_every == 0)`):
   If `do_nca`:
   - **Layer relative activity `e_t`** (uses unclipped `||g||_F` so spiking layers are never hidden by `per_param_rms_clip`):
     - `g_norm = sqrt(max(grad_sq_sum, 0.0f32))`
     - `w_norm = sqrt(max(scalars_ptr[1], 0.0f32))`
     - `e_cur = clamp(log(max(g_norm, 1e-12f32) / max(w_norm, 1e-12f32)), -12.0f32, 12.0f32)`
     - If `layer_e_init_ptr[slot] == 0`: `e_new = e_cur`, set `layer_e_init_ptr[slot] = 1`
     - Else: `e_new = beta_e * layer_e_ptr[slot] + (1.0f32 - beta_e) * e_cur`
     - Store `layer_e_ptr[slot] = e_new`.
   - **Block-averaged moments `r_blk[0..Br]`, `c_blk_mom[0..Bc]`**:
     - For `a in 0..Br`: `r_blk_ptr[a] = mean_{i in [64a, min(64a+64, m))} (r_ptr[i] * inv_bc2)`
     - For `c in 0..Bc`: `c_blk_mom_ptr[c] = mean_{j in [64c, min(64c+64, n))} (c_ptr[j] * inv_bc2)`
   - **Residual log-RMS EMA `u_t`, coherence EMA `rho_t`, and commit `h_cur -> h_prev`**:
     - For every block `blk = a * Bc + c` (`0 <= a < Br, 0 <= c < Bc`):
       - `expected_var = max((r_blk_ptr[a] * c_blk_mom_ptr[c]) / r_mean_safe, eps)`
       - `ratio = max((clip_s2 * g2_blk_ptr[blk]) / expected_var, 1e-6f32)`
       - `log_rms = clamp(0.5f32 * log(ratio), -4.0f32, 4.0f32)`
       - `u_new = beta_u * u_ptr[blk] + (1.0f32 - beta_u) * log_rms`
       - store `u_ptr[blk] = u_new`; accumulate `u_sum += u_new`
       - `rho_new = beta_rho * rho_ptr[blk] + (1.0f32 - beta_rho) * c_blk_ptr[blk]`
       - store `rho_ptr[blk] = rho_new`
     - Copy `h_cur_ptr[0 .. Br*Bc*8] -> h_prev_ptr[0 .. Br*Bc*8]`.
     - `u_mean = u_sum / ((Br * Bc) as f32)`
   - **Synchronous 2D 5-point Neumann spatial + 1D depth diffusion-reaction**:
     - Read `de_layer = layer_de_ptr[slot]`, `dg_layer = layer_dg_ptr[slot]`.
     - For every block `(a, c)`, `blk = a * Bc + c`:
       - `center = gamma_ptr[blk]`
       - `up     = gamma_ptr[max(a - 1, 0) * Bc + c]`
       - `down   = gamma_ptr[min(a + 1, Br - 1) * Bc + c]`
       - `left   = gamma_ptr[a * Bc + max(c - 1, 0)]`
       - `right  = gamma_ptr[a * Bc + min(c + 1, Bc - 1)]`
       - `lap_sp = 0.25f32 * (up + down + left + right) - center`
       - `du     = u_ptr[blk] - u_mean`
       - `drive  = (1.0f32 - nca_decay) * (center + alpha_sp * lap_sp + alpha_dep * dg_layer) + w_rho * rho_ptr[blk] - w_u * tanh(du) + w_depth * tanh(de_layer)`
       - `gamma_new = delta_max * tanh(drive / delta_max)`
       - store `gamma_tmp_ptr[blk] = gamma_new`
       - `gain = exp(clamp(gamma_new - hier_var_weight * clamp(du, -2.0f32, 2.0f32), -gain_log_clamp, gain_log_clamp))`
       - store `gain_grid_ptr[blk] = gain`
       - accumulate `gamma_sum += gamma_new`
     - Copy `gamma_tmp_ptr[0 .. Br*Bc] -> gamma_ptr[0 .. Br*Bc]`.
     - Store `layer_gamma_bar_ptr[slot] = gamma_sum / ((Br * Bc) as f32)`.

#### Pass 3 (`sbn_pass3_apply_sr_{fp32,fp16,bf16}`, grid `(Br, Bc, 1)`)
1. If `nonfinite_ptr[0] != 0`: return immediately.
2. Read `clip_s = scalars_ptr[2]`, `rms_u_scale = scalars_ptr[3]`, `gain = gain_grid_ptr[a * Bc + c]`, `step_id = param_step_ptr[slot]` (as `u32`).
3. `tile_scale = lr * clip_s * rms_u_scale * gain`, `wd_factor = 1.0f32 - lr * weight_decay`.
4. Load `ir[0..64] = inv_r_ptr[64a..64a+64]`, `ic[0..64] = inv_c_ptr[64c..64c+64]`.
5. Load `G` tile -> FP32 `g = g_raw * inv_loss_scale`; load `W` tile -> FP32 `w`.
6. `w_new = w * wd_factor - (g * ir[:, None] * ic[None, :]) * tile_scale`.
7. Store `w_new` to `w_ptr` (exact FP32 for `Fp32`, `sr_f32_to_fp16` for `Fp16`, `sr_f32_to_bf16` for `Bf16` using Philox-4x32-10 with `idx = (i as u64) * (n as u64) + (j as u64)`).

---

### 5.3 `Embed2D` — 3-Pass Zero-Momentum Factored Adafactor + SR

Identical to `Core2D` WITHOUT the `64x64` NCA grid, `W` norm, Rademacher sketch, or depth coupling (`gain = 1.0`):
1. `sbn_embed_pass1_{fp32,fp16,bf16}` (`grid = (Br, Bc, 1)`): loads `G` once, unscales `g = g_raw * inv_loss_scale`, checks `!isfinite(g)` -> `atomic_or(nonfinite_ptr, 1)`, atomic-adds `scalars_ptr[0]` (`grad_sq_sum`), `r_cur_ptr[i]`, `c_cur_ptr[j]`.
2. `sbn_embed_pass2` (`grid = (1, 1, 1)`): skips if `nonfinite_ptr[0] != 0`; increments `param_step_ptr[slot]`; updates `r, c`, computes `inv_r, inv_c`, `clip_s`, `rms_u_scale` (same exact formulas as `Core2D` steps 2–5).
3. `sbn_embed_apply_{fp32,fp16,bf16}` (`grid = (Br, Bc, 1)`): skips if `nonfinite_ptr[0] != 0`; `tile_scale = lr * clip_s * rms_u_scale`; `wd_factor = 1.0f32 - lr * weight_decay`; `w_new = w * wd_factor - (g * ir[:, None] * ic[None, :]) * tile_scale`; stores with Philox SR for `Fp16`/`Bf16`.

---

### 5.4 `Vector1D` — Single-Launch Exact FP32 AdamW (Zero Weight Decay) + SR

`sbn_adamw_1d_{fp32,fp16,bf16}` (`grid = (1, 1, 1)`, `BLOCK_1D = 1024`, `N = m * n`):
1. **Scan loop** over `0..N` in chunks of `BLOCK_1D`:
   - Load `g = g_raw * inv_loss_scale` (masked `idx < N`, other `0.0`).
   - If any `!isfinite(g)`: set local `any_nonfinite = true`.
   - Accumulate `grad_sq_sum += sum(g * g)`.
2. If `any_nonfinite`: return immediately (zero writes to `m, v, W, param_step`).
3. `rms_g = sqrt(max(grad_sq_sum / (N as f32), 0.0f32))`.
   `clip_s = if per_param_rms_clip > 0.0f32 && rms_g > per_param_rms_clip { per_param_rms_clip / rms_g } else { 1.0f32 }`.
4. `step = param_step_ptr[slot] + 1`; store `param_step_ptr[slot] = step`.
5. `bc1 = max(1.0f32 - pow(beta1, step as f32), 1e-12f32)`, `bc2 = max(1.0f32 - pow(beta2, step as f32), 1e-12f32)`.
6. **Update loop** over `0..N` in chunks of `BLOCK_1D`:
   - `g_c = (g_raw * inv_loss_scale) * clip_s`
   - `m_new = beta1 * m_old + (1.0f32 - beta1) * g_c`
   - `v_new = beta2 * v_old + (1.0f32 - beta2) * (g_c * g_c)`
   - `w_new = w_old - lr * ((m_new / bc1) / (sqrt(v_new / bc2) + adam_eps))`  *(zero weight decay)*
   - Store `m_new`, `v_new`, and `w_new` (exact FP32, or Philox SR with `idx` for `Fp16`/`Bf16`).

---

### 5.5 Depth-Chain Topology Parser & `finalize_step` (`sbn_depth_laplacian`)

#### Topology Parser (canonical implementation in `sbn-core::topology`)
Given a parameter's dot-separated `name` (only `Core2D` parameters join depth chains):
1. Split `name` on `'.'` into segments `seg[0..K]`.
2. **Rule 1 (container + index)**: Scan left-to-right for `seg[i]` in `{"layers", "layer", "h", "blocks", "block", "trf_blocks", "decoder_layers", "encoder_layers", "transformer_layers"}` where `i + 1 < K` and `seg[i + 1]` is non-empty ASCII digits parsing as `usize`.
   - `layer_idx = parse(seg[i + 1])`
   - `group_key` = `name` with segment `i + 1` replaced by `"*"`.
3. **Rule 2 (prefixed token)**: If Rule 1 does not match, scan left-to-right for a segment starting with `"layer"` or `"block"` whose remaining suffix is non-empty ASCII digits.
   - `layer_idx = parse(suffix)`
   - `group_key` = `name` with those digits replaced by `"*"`.
4. **Rule 3 (generic numeric segment)**: If Rules 1–2 do not match and `K >= 2`, scan left-to-right for the first non-empty all-digit segment `seg[i]`.
   - `layer_idx = parse(seg[i])`
   - `group_key` = `name` with segment `i` replaced by `"*"`.
5. Otherwise: unchained (`None`) -> `de = 0.0`, `dg = 0.0`.

Group all `Core2D` parameters by `group_key`, sort each group ascending by `(layer_idx, slot)`. For every group with length `L >= 2`, emit `L` entries into three flat `i32` host/device arrays:
- `slot_cur[k]  = chain[pos]`
- `slot_prev[k] = chain[max(pos - 1, 0)]`
- `slot_next[k] = chain[min(pos + 1, L - 1)]`

#### `sbn_depth_laplacian` (grid `((num_chain_entries + 255) / 256, 1, 1)`, `BLOCK = 256`)
For each `k in 0..num_chain_entries`:
- `cur = slot_cur[k]`, `prev = slot_prev[k]`, `nxt = slot_next[k]`.
- If `layer_e_init[cur] == 0`:
  - `layer_de[cur] = 0.0f32`, `layer_dg[cur] = 0.0f32`
- Else:
  - `e_c = layer_e[cur]`, `g_c = layer_gamma_bar[cur]`
  - `e_l = if layer_e_init[prev] != 0 { layer_e[prev] } else { e_c }`
  - `e_r = if layer_e_init[nxt]  != 0 { layer_e[nxt]  } else { e_c }`
  - `g_l = if layer_e_init[prev] != 0 { layer_gamma_bar[prev] } else { g_c }`
  - `g_r = if layer_e_init[nxt]  != 0 { layer_gamma_bar[nxt]  } else { g_c }`
  - `layer_de[cur] = 0.5f32 * (e_l + e_r) - e_c`
  - `layer_dg[cur] = 0.5f32 * (g_l + g_r) - g_c`

---

## 6. Shared Scratch Arena Layout (Zero Per-Step Allocation)

Because streaming parameter updates run sequentially on a HIP stream, `sbn-hip` allocates ONE reusable scratch arena sized to `max_m`, `max_n`, `max_Br`, `max_Bc` across registered parameters (grown only on `register_param` if a larger parameter is registered):

**Zeroed region** (cleared in ONE `hipMemsetAsync(zero_base, 0, zero_bytes, stream)` before Pass 1 of `Core2D` or `Embed2D`):
- `nonfinite_ptr`: `1 * i32` (4 B, padded to 64 B alignment)
- `scalars_ptr`: `8 * f32` (32 B, padded to 64 B alignment)
- `r_cur_ptr`: `m * f32` (padded to 64 B)
- `c_cur_ptr`: `n * f32` (padded to 64 B)

**Non-zeroed region** (completely overwritten by kernels, NEVER needs memset):
- `inv_r_ptr`: `max_m * f32`
- `inv_c_ptr`: `max_n * f32`
- `g2_blk_ptr`: `max_blocks * f32` (`Core2D` only)
- `c_blk_ptr`: `max_blocks * f32` (`Core2D` only)
- `h_cur_ptr`: `max_blocks * 8 * f32` (`Core2D` only)
- `r_blk_ptr`: `max_Br * f32` (`Core2D` only)
- `c_blk_mom_ptr`: `max_Bc * f32` (`Core2D` only)
- `gamma_tmp_ptr`: `max_blocks * f32` (`Core2D` only)

---

## 7. Exact Kernel Suite & C-Order Binary ABI

Triton 3.2.0 AMDGPU ABI (verified on RX 6600):
- **Zero hidden arguments** (`extra_hidden_args = 0`).
- `hipModuleLaunchKernel` receives `void* params[] = { &arg0, &arg1, ... }` containing **ONLY** the non-constexpr arguments below in exact declaration order.
- `blockDim = (warp_size * num_warps, 1, 1)` with `warp_size = 32`, `sharedMemBytes = entry.shared_mem_bytes`.
- Pointer types (`*fp32`, `*fp16`, `*bf16`, `*i32`) are all 8-byte `hipDeviceptr_t` (`u64` / `*mut c_void`). Scalar types: `i32` (4B), `u32` (4B), `fp32` (4B), `u64` (8B).

### 7.1 Complete Kernel Roster (18 kernels per arch: `gfx1030`, `gfx1032`)

1. `sbn_pass1_stats_sketch_fp32`, `sbn_pass1_stats_sketch_fp16`, `sbn_pass1_stats_sketch_bf16`
   - Grid: `((m + 63) / 64, (n + 63) / 64, 1)`, Constexpr: `BLOCK_M=64, BLOCK_N=64`
   - Args (17):
     0. `g_ptr` (`*dtype`)
     1. `w_ptr` (`*dtype`)
     2. `r_cur_ptr` (`*fp32`)
     3. `c_cur_ptr` (`*fp32`)
     4. `g2_blk_ptr` (`*fp32`)
     5. `c_blk_ptr` (`*fp32`)
     6. `h_prev_ptr` (`*fp32`)
     7. `h_cur_ptr` (`*fp32`)
     8. `scalars_ptr` (`*fp32`)
     9. `nonfinite_ptr` (`*i32`)
     10. `param_step_ptr` (`*i32`)
     11. `slot` (`i32`)
     12. `m` (`i32`)
     13. `n` (`i32`)
     14. `nca_every` (`i32`)
     15. `param_seed` (`u32`)
     16. `inv_loss_scale` (`fp32`)

2. `sbn_pass2_moments_nca`
   - Grid: `(1, 1, 1)`, Constexpr: `CHUNK=256` (or tuned power of 2)
   - Args (45):
     0. `r_ptr` (`*fp32`)
     1. `c_ptr` (`*fp32`)
     2. `u_ptr` (`*fp32`)
     3. `rho_ptr` (`*fp32`)
     4. `gamma_ptr` (`*fp32`)
     5. `gain_grid_ptr` (`*fp32`)
     6. `h_prev_ptr` (`*fp32`)
     7. `r_cur_ptr` (`*fp32`)
     8. `c_cur_ptr` (`*fp32`)
     9. `inv_r_ptr` (`*fp32`)
     10. `inv_c_ptr` (`*fp32`)
     11. `g2_blk_ptr` (`*fp32`)
     12. `c_blk_ptr` (`*fp32`)
     13. `h_cur_ptr` (`*fp32`)
     14. `r_blk_ptr` (`*fp32`)
     15. `c_blk_mom_ptr` (`*fp32`)
     16. `gamma_tmp_ptr` (`*fp32`)
     17. `scalars_ptr` (`*fp32`)
     18. `nonfinite_ptr` (`*i32`)
     19. `param_step_ptr` (`*i32`)
     20. `layer_e_ptr` (`*fp32`)
     21. `layer_e_init_ptr` (`*i32`)
     22. `layer_gamma_bar_ptr` (`*fp32`)
     23. `layer_de_ptr` (`*fp32`)
     24. `layer_dg_ptr` (`*fp32`)
     25. `slot` (`i32`)
     26. `m` (`i32`)
     27. `n` (`i32`)
     28. `nca_every` (`i32`)
     29. `beta2` (`fp32`)
     30. `eps` (`fp32`)
     31. `per_param_rms_clip` (`fp32`)
     32. `rms_clip` (`fp32`)
     33. `beta_u` (`fp32`)
     34. `beta_rho` (`fp32`)
     35. `beta_e` (`fp32`)
     36. `alpha_sp` (`fp32`)
     37. `alpha_dep` (`fp32`)
     38. `nca_decay` (`fp32`)
     39. `w_rho` (`fp32`)
     40. `w_u` (`fp32`)
     41. `w_depth` (`fp32`)
     42. `hier_var_weight` (`fp32`)
     43. `delta_max` (`fp32`)
     44. `gain_log_clamp` (`fp32`)

3. `sbn_pass3_apply_sr_fp32`, `sbn_pass3_apply_sr_fp16`, `sbn_pass3_apply_sr_bf16`
   - Grid: `((m + 63) / 64, (n + 63) / 64, 1)`, Constexpr: `BLOCK_M=64, BLOCK_N=64`
   - Args (16):
     0. `w_ptr` (`*dtype`)
     1. `g_ptr` (`*dtype`)
     2. `inv_r_ptr` (`*fp32`)
     3. `inv_c_ptr` (`*fp32`)
     4. `gain_grid_ptr` (`*fp32`)
     5. `scalars_ptr` (`*fp32`)
     6. `nonfinite_ptr` (`*i32`)
     7. `param_step_ptr` (`*i32`)
     8. `slot` (`i32`)
     9. `m` (`i32`)
     10. `n` (`i32`)
     11. `lr` (`fp32`)
     12. `weight_decay` (`fp32`)
     13. `inv_loss_scale` (`fp32`)
     14. `param_seed` (`u32`)
     15. `config_seed` (`u64`)

4. `sbn_embed_pass1_fp32`, `sbn_embed_pass1_fp16`, `sbn_embed_pass1_bf16`
   - Grid: `((m + 63) / 64, (n + 63) / 64, 1)`, Constexpr: `BLOCK_M=64, BLOCK_N=64`
   - Args (8):
     0. `g_ptr` (`*dtype`)
     1. `r_cur_ptr` (`*fp32`)
     2. `c_cur_ptr` (`*fp32`)
     3. `scalars_ptr` (`*fp32`)
     4. `nonfinite_ptr` (`*i32`)
     5. `m` (`i32`)
     6. `n` (`i32`)
     7. `inv_loss_scale` (`fp32`)

5. `sbn_embed_pass2`
   - Grid: `(1, 1, 1)`, Constexpr: `CHUNK=256` (or tuned power of 2)
   - Args (16):
     0. `r_ptr` (`*fp32`)
     1. `c_ptr` (`*fp32`)
     2. `r_cur_ptr` (`*fp32`)
     3. `c_cur_ptr` (`*fp32`)
     4. `inv_r_ptr` (`*fp32`)
     5. `inv_c_ptr` (`*fp32`)
     6. `scalars_ptr` (`*fp32`)
     7. `nonfinite_ptr` (`*i32`)
     8. `param_step_ptr` (`*i32`)
     9. `slot` (`i32`)
     10. `m` (`i32`)
     11. `n` (`i32`)
     12. `beta2` (`fp32`)
     13. `eps` (`fp32`)
     14. `per_param_rms_clip` (`fp32`)
     15. `rms_clip` (`fp32`)

6. `sbn_embed_apply_fp32`, `sbn_embed_apply_fp16`, `sbn_embed_apply_bf16`
   - Grid: `((m + 63) / 64, (n + 63) / 64, 1)`, Constexpr: `BLOCK_M=64, BLOCK_N=64`
   - Args (15):
     0. `w_ptr` (`*dtype`)
     1. `g_ptr` (`*dtype`)
     2. `inv_r_ptr` (`*fp32`)
     3. `inv_c_ptr` (`*fp32`)
     4. `scalars_ptr` (`*fp32`)
     5. `nonfinite_ptr` (`*i32`)
     6. `param_step_ptr` (`*i32`)
     7. `slot` (`i32`)
     8. `m` (`i32`)
     9. `n` (`i32`)
     10. `lr` (`fp32`)
     11. `weight_decay` (`fp32`)
     12. `inv_loss_scale` (`fp32`)
     13. `param_seed` (`u32`)
     14. `config_seed` (`u64`)

7. `sbn_adamw_1d_fp32`, `sbn_adamw_1d_fp16`, `sbn_adamw_1d_bf16`
   - Grid: `(1, 1, 1)`, Constexpr: `BLOCK_1D=1024`
   - Args (15):
     0. `w_ptr` (`*dtype`)
     1. `g_ptr` (`*dtype`)
     2. `m_ptr` (`*fp32`)
     3. `v_ptr` (`*fp32`)
     4. `param_step_ptr` (`*i32`)
     5. `slot` (`i32`)
     6. `n_elems` (`i32`)
     7. `lr` (`fp32`)
     8. `beta1` (`fp32`)
     9. `beta2` (`fp32`)
     10. `adam_eps` (`fp32`)
     11. `per_param_rms_clip` (`fp32`)
     12. `inv_loss_scale` (`fp32`)
     13. `param_seed` (`u32`)
     14. `config_seed` (`u64`)

8. `sbn_depth_laplacian`
   - Grid: `((num_chain_entries + 255) / 256, 1, 1)`, Constexpr: `BLOCK=256` (skip launch when `num_chain_entries == 0`)
   - Args (9):
     0. `slot_cur_ptr` (`*i32`)
     1. `slot_prev_ptr` (`*i32`)
     2. `slot_next_ptr` (`*i32`)
     3. `layer_e_ptr` (`*fp32`)
     4. `layer_e_init_ptr` (`*i32`)
     5. `layer_gamma_bar_ptr` (`*fp32`)
     6. `layer_de_ptr` (`*fp32`)
     7. `layer_dg_ptr` (`*fp32`)
     8. `num_chain_entries` (`i32`)

---

## 8. `manifest.json` Schema

Emitted by `triton_kernels/compile.py` to `/home/renya/stream-block-nca/triton_kernels/compiled/manifest.json`, with `.hsaco` artifacts at `compiled/<arch>/<kernel_name>.hsaco`:

```json
{
  "schema_version": 1,
  "triton_version": "3.2.0",
  "warp_size": 32,
  "extra_hidden_args": 0,
  "archs": {
    "gfx1030": {
      "sbn_pass1_stats_sketch_fp16": {
        "hsaco": "gfx1030/sbn_pass1_stats_sketch_fp16.hsaco",
        "symbol": "sbn_pass1_stats_sketch_fp16",
        "num_warps": 4,
        "warp_size": 32,
        "shared_mem_bytes": 0,
        "block_m": 64,
        "block_n": 64,
        "extra_hidden_args": 0,
        "args": [
          {"name": "g_ptr", "type": "*fp16"},
          {"name": "w_ptr", "type": "*fp16"}
        ]
      }
    },
    "gfx1032": {
      "...": "..."
    }
  }
}
```

**Notes for `sbn-hip`**:
- `sbn-hip` searches for `compiled/manifest.json` in:
  1. Explicit path from `Config` / builder (`kernel_dir(...)`),
  2. `SBN_KERNEL_DIR` env var,
  3. `<exe_dir>/triton_kernels/compiled`, `<cwd>/triton_kernels/compiled`, and compile-time `CARGO_MANIFEST_DIR/../../triton_kernels/compiled`.
- `sbn-hip` reads the active HIP device's `gcnArchName`, strips any `:...` feature tags, and selects `archs[arch]`.

---

## 9. Parity & Verification Targets

1. **FP32 GPU-vs-CPU Parity**: Over 10 consecutive steps (including `256x512`, `768x3072`, and non-multiple-of-64 `130x195`), GPU `r, c, u, rho, gamma, gain_grid, layer_e, layer_gamma_bar, W` MUST match `sbn-core` CPU reference within `max_abs_diff < 1e-4`.
2. **FP16/BF16 SR Bit-Parity & Unbiasedness**:
   - Philox-4x32-10 + bit-level `sr_f32_to_fp16` / `sr_f32_to_bf16` match CPU `sbn-core` bit-for-bit on identical FP32 inputs.
   - 200 tiny updates (`lr = 2e-5`, `< 0.05` FP16 ULP) exhibit zero swamping and unbiased mean drift matching FP32 reference.
3. **Depth Coupling**: 6-layer chain verifies `Delta_depth e_{t-1}` boosts lagging layers and dampens spiking layers while strictly holding `|gamma[a, c]| <= delta_max`.
4. **Non-Finite Guard**: Injecting `NaN`/`Inf` at any index in `G` leaves `W` and ALL persistent optimizer state (`r, c, u, rho, gamma, gain_grid, h_prev, param_step, layer_e, layer_gamma_bar`) bit-for-bit unchanged with zero CPU sync.
