//! Pure-Rust CPU reference engine for `StreamBlockNCA-Zero(k2)` implementing SPEC.md §5
//! line-for-line for numerical parity verification and CPU execution.

use crate::config::{Config, ConfigError};
use crate::hash::{
    bf16_to_f32, f16_to_f32, philox4x32_10, rademacher_col_bits, rademacher_row_bits,
    rademacher_sign, sr_f32_to_bf16, sr_f32_to_fp16, sr_seed,
};
use crate::topology::Topology;
use crate::types::{
    BLOCK_M, BLOCK_N, DType, PER_SLOT_SCALAR_BYTES, ParamHandle, ParamKind, ParamSpec,
    SKETCH_PROBES,
};

/// Persistent optimizer state for a `Core2D` matrix (`min(m, n) >= 64, max(m, n) <= 16384`).
#[derive(Clone, Debug)]
pub struct Core2DState {
    pub r: Vec<f32>,
    pub c: Vec<f32>,
    pub u: Vec<f32>,
    pub rho: Vec<f32>,
    pub gamma: Vec<f32>,
    pub gain_grid: Vec<f32>,
    /// Layout: `[(a * bc + c) * 8 + q]`.
    pub h_prev: Vec<f32>,
}

/// Persistent optimizer state for an `Embed2D` matrix (`max(m, n) > 16384`).
#[derive(Clone, Debug)]
pub struct Embed2DState {
    pub r: Vec<f32>,
    pub c: Vec<f32>,
}

/// Persistent optimizer state for a `Vector1D` parameter (`min(m, n) < 64`).
#[derive(Clone, Debug)]
pub struct Vector1DState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

/// Per-parameter persistent state enum for [`CpuOptimizer`].
#[derive(Clone, Debug)]
pub enum CpuParamState {
    Core2D(Core2DState),
    Embed2D(Embed2DState),
    Vector1D(Vector1DState),
}

impl CpuParamState {
    /// Access inner [`Core2DState`] if this parameter is `Core2D`.
    pub fn as_core2d(&self) -> Option<&Core2DState> {
        match self {
            CpuParamState::Core2D(s) => Some(s),
            _ => None,
        }
    }

    /// Access inner [`Embed2DState`] if this parameter is `Embed2D`.
    pub fn as_embed2d(&self) -> Option<&Embed2DState> {
        match self {
            CpuParamState::Embed2D(s) => Some(s),
            _ => None,
        }
    }

    /// Access inner [`Vector1DState`] if this parameter is `Vector1D`.
    pub fn as_vector1d(&self) -> Option<&Vector1DState> {
        match self {
            CpuParamState::Vector1D(s) => Some(s),
            _ => None,
        }
    }
}

/// Pure-Rust CPU reference implementation of `StreamBlockNCA-Zero(k2)`.
#[derive(Clone, Debug)]
pub struct CpuOptimizer {
    config: Config,
    specs: Vec<ParamSpec>,
    states: Vec<CpuParamState>,
    param_step: Vec<i32>,
    layer_e: Vec<f32>,
    layer_e_init: Vec<i32>,
    layer_gamma_bar: Vec<f32>,
    layer_de: Vec<f32>,
    layer_dg: Vec<f32>,
    topology: Topology,
    global_step: u64,
}

impl CpuOptimizer {
    /// Create a new CPU optimizer after validating `config` (including strict CFL check).
    pub fn new(config: Config) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self {
            config,
            specs: Vec::new(),
            states: Vec::new(),
            param_step: Vec::new(),
            layer_e: Vec::new(),
            layer_e_init: Vec::new(),
            layer_gamma_bar: Vec::new(),
            layer_de: Vec::new(),
            layer_dg: Vec::new(),
            topology: Topology::new(),
            global_step: 0,
        })
    }

    #[inline]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Update learning rate dynamically (e.g., warmup/cosine schedule).
    pub fn set_lr(&mut self, lr: f32) -> Result<(), ConfigError> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(ConfigError::InvalidParam {
                field: "lr",
                reason: "must be finite and >= 0.0",
            });
        }
        self.config.lr = lr;
        Ok(())
    }

    /// Update dynamic gradient loss scale (`g = g_raw / loss_scale`).
    pub fn set_loss_scale(&mut self, loss_scale: f32) -> Result<(), ConfigError> {
        if !loss_scale.is_finite() || loss_scale <= 0.0 {
            return Err(ConfigError::InvalidParam {
                field: "loss_scale",
                reason: "must be finite and > 0.0",
            });
        }
        self.config.loss_scale = loss_scale;
        Ok(())
    }

    /// Register a parameter and allocate its minimal persistent state.
    pub fn register_param(
        &mut self,
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        dtype: DType,
    ) -> Result<ParamHandle, ConfigError> {
        if rows == 0 || cols == 0 {
            return Err(ConfigError::InvalidParam {
                field: "shape",
                reason: "rows and cols must be > 0",
            });
        }
        let slot = self.specs.len();
        let spec = ParamSpec::new(slot, name, rows, cols, dtype);
        let state = match spec.kind {
            ParamKind::Core2D => {
                let nb = spec.num_blocks();
                CpuParamState::Core2D(Core2DState {
                    r: vec![0.0; rows],
                    c: vec![0.0; cols],
                    u: vec![0.0; nb],
                    rho: vec![0.0; nb],
                    gamma: vec![0.0; nb],
                    gain_grid: vec![1.0; nb],
                    h_prev: vec![0.0; nb * SKETCH_PROBES],
                })
            }
            ParamKind::Embed2D => CpuParamState::Embed2D(Embed2DState {
                r: vec![0.0; rows],
                c: vec![0.0; cols],
            }),
            ParamKind::Vector1D => {
                let n_elems = spec.num_elems();
                CpuParamState::Vector1D(Vector1DState {
                    m: vec![0.0; n_elems],
                    v: vec![0.0; n_elems],
                })
            }
        };

        self.topology.add_param(slot, &spec.name, spec.kind);
        self.specs.push(spec);
        self.states.push(state);
        self.param_step.push(0);
        self.layer_e.push(0.0);
        self.layer_e_init.push(0);
        self.layer_gamma_bar.push(0.0);
        self.layer_de.push(0.0);
        self.layer_dg.push(0.0);

        Ok(ParamHandle(slot))
    }

    #[inline]
    pub fn num_params(&self) -> usize {
        self.specs.len()
    }

    #[inline]
    pub fn param_spec(&self, handle: ParamHandle) -> &ParamSpec {
        &self.specs[handle.slot()]
    }

    #[inline]
    pub fn param_state(&self, handle: ParamHandle) -> &CpuParamState {
        &self.states[handle.slot()]
    }

    #[inline]
    pub fn param_step(&self, handle: ParamHandle) -> i32 {
        self.param_step[handle.slot()]
    }

    #[inline]
    pub fn layer_e(&self, handle: ParamHandle) -> f32 {
        self.layer_e[handle.slot()]
    }

    #[inline]
    pub fn layer_gamma_bar(&self, handle: ParamHandle) -> f32 {
        self.layer_gamma_bar[handle.slot()]
    }

    #[inline]
    pub fn layer_de(&self, handle: ParamHandle) -> f32 {
        self.layer_de[handle.slot()]
    }

    #[inline]
    pub fn layer_dg(&self, handle: ParamHandle) -> f32 {
        self.layer_dg[handle.slot()]
    }

    #[inline]
    pub fn global_step(&self) -> u64 {
        self.global_step
    }

    #[inline]
    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    /// Exact total persistent optimizer state bytes across all registered parameters.
    pub fn state_memory_bytes(&self) -> usize {
        self.specs
            .iter()
            .map(|s| s.persistent_state_bytes() + PER_SLOT_SCALAR_BYTES)
            .sum()
    }

    /// Perform one streaming update on an FP32 parameter.
    /// Returns `true` if applied, or `false` if skipped atomically due to non-finite gradient.
    pub fn step_param_fp32(&mut self, handle: ParamHandle, w: &mut [f32], g: &[f32]) -> bool {
        let spec = &self.specs[handle.slot()];
        assert_eq!(spec.dtype, DType::Fp32, "parameter dtype mismatch (expected Fp32)");
        assert_eq!(w.len(), spec.num_elems(), "weight slice length mismatch");
        assert_eq!(g.len(), spec.num_elems(), "gradient slice length mismatch");
        self.step_impl(handle.slot(), WeightSlice::Fp32(w), GradSlice::Fp32(g))
    }

    /// Perform one streaming update on an FP16 parameter stored as raw IEEE-754 `u16` bits.
    /// Returns `true` if applied, or `false` if skipped atomically due to non-finite gradient.
    pub fn step_param_fp16(&mut self, handle: ParamHandle, w_bits: &mut [u16], g_bits: &[u16]) -> bool {
        let spec = &self.specs[handle.slot()];
        assert_eq!(spec.dtype, DType::Fp16, "parameter dtype mismatch (expected Fp16)");
        assert_eq!(w_bits.len(), spec.num_elems(), "weight slice length mismatch");
        assert_eq!(g_bits.len(), spec.num_elems(), "gradient slice length mismatch");
        self.step_impl(
            handle.slot(),
            WeightSlice::Fp16(w_bits),
            GradSlice::Fp16(g_bits),
        )
    }

    /// Perform one streaming update on a BF16 parameter stored as raw IEEE-754 `u16` bits.
    /// Returns `true` if applied, or `false` if skipped atomically due to non-finite gradient.
    pub fn step_param_bf16(&mut self, handle: ParamHandle, w_bits: &mut [u16], g_bits: &[u16]) -> bool {
        let spec = &self.specs[handle.slot()];
        assert_eq!(spec.dtype, DType::Bf16, "parameter dtype mismatch (expected Bf16)");
        assert_eq!(w_bits.len(), spec.num_elems(), "weight slice length mismatch");
        assert_eq!(g_bits.len(), spec.num_elems(), "gradient slice length mismatch");
        self.step_impl(
            handle.slot(),
            WeightSlice::Bf16(w_bits),
            GradSlice::Bf16(g_bits),
        )
    }

    /// Perform one streaming update on raw native-endian byte slices, dispatching by registered `DType`.
    pub fn step_param_bytes(
        &mut self,
        handle: ParamHandle,
        w_bytes: &mut [u8],
        g_bytes: &[u8],
    ) -> Result<bool, ConfigError> {
        let slot = handle.slot();
        if slot >= self.specs.len() {
            return Err(ConfigError::InvalidParam {
                field: "handle",
                reason: "parameter handle out of range",
            });
        }
        let expected_bytes = self.specs[slot].tensor_bytes();
        if w_bytes.len() != expected_bytes || g_bytes.len() != expected_bytes {
            return Err(ConfigError::InvalidParam {
                field: "buffer_len",
                reason: "byte slice length does not match rows * cols * dtype_bytes",
            });
        }
        let dtype = self.specs[slot].dtype;
        let n_elems = self.specs[slot].num_elems();
        match dtype {
            DType::Fp32 => {
                let mut w_f32: Vec<f32> = w_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let g_f32: Vec<f32> = g_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                debug_assert_eq!(w_f32.len(), n_elems);
                let applied = self.step_param_fp32(handle, &mut w_f32, &g_f32);
                if applied {
                    for (dst, &val) in w_bytes.chunks_exact_mut(4).zip(w_f32.iter()) {
                        dst.copy_from_slice(&val.to_ne_bytes());
                    }
                }
                Ok(applied)
            }
            DType::Fp16 => {
                let mut w_u16: Vec<u16> = w_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                    .collect();
                let g_u16: Vec<u16> = g_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                    .collect();
                let applied = self.step_param_fp16(handle, &mut w_u16, &g_u16);
                if applied {
                    for (dst, &val) in w_bytes.chunks_exact_mut(2).zip(w_u16.iter()) {
                        dst.copy_from_slice(&val.to_ne_bytes());
                    }
                }
                Ok(applied)
            }
            DType::Bf16 => {
                let mut w_u16: Vec<u16> = w_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                    .collect();
                let g_u16: Vec<u16> = g_bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                    .collect();
                let applied = self.step_param_bf16(handle, &mut w_u16, &g_u16);
                if applied {
                    for (dst, &val) in w_bytes.chunks_exact_mut(2).zip(w_u16.iter()) {
                        dst.copy_from_slice(&val.to_ne_bytes());
                    }
                }
                Ok(applied)
            }
        }
    }

    /// Update 1-step-lagged inter-layer 1D Neumann depth Laplacians across module chains
    /// and advance `global_step` (SPEC.md §5.5).
    pub fn finalize_step(&mut self) {
        self.topology.compute_depth_laplacian(
            &self.layer_e,
            &self.layer_e_init,
            &self.layer_gamma_bar,
            &mut self.layer_de,
            &mut self.layer_dg,
        );
        self.global_step += 1;
    }

    fn step_impl(&mut self, slot: usize, w: WeightSlice<'_>, g: GradSlice<'_>) -> bool {
        match self.specs[slot].kind {
            ParamKind::Core2D => self.step_core2d(slot, w, g),
            ParamKind::Embed2D => self.step_embed2d(slot, w, g),
            ParamKind::Vector1D => self.step_vector1d(slot, w, g),
        }
    }

    fn step_core2d(&mut self, slot: usize, mut w: WeightSlice<'_>, g: GradSlice<'_>) -> bool {
        let cfg = self.config.clone();
        let m = self.specs[slot].rows;
        let n = self.specs[slot].cols;
        let br = self.specs[slot].br;
        let bc = self.specs[slot].bc;
        let nb = br * bc;
        let param_seed = self.specs[slot].param_seed;
        let inv_loss_scale = 1.0_f32 / cfg.loss_scale;

        let prev_step = self.param_step[slot];
        let next_step = prev_step + 1;
        let do_nca = (next_step == 1) || ((next_step - 1) % (cfg.nca_every as i32) == 0);
        let has_prev_h = prev_step > 0;

        // ---------------- Pass 1: Stats, Non-Finite Check & Stateless Sketch ----------------
        let mut r_cur = vec![0.0_f32; m];
        let mut c_cur = vec![0.0_f32; n];
        let mut grad_sq_sum = 0.0_f32;

        for i in 0..m {
            let row_off = i * n;
            let mut row_acc = 0.0_f32;
            for j in 0..n {
                let gv = g.read_f32(row_off + j) * inv_loss_scale;
                if !gv.is_finite() {
                    return false; // Atomic skip: ZERO persistent state or W modified!
                }
                let g2 = gv * gv;
                row_acc += g2;
                c_cur[j] += g2;
            }
            r_cur[i] = row_acc;
            grad_sq_sum += row_acc;
        }

        let mut w_sq_sum = 0.0_f32;
        let mut g2_blk = Vec::new();
        let mut c_blk = Vec::new();
        let mut h_cur = Vec::new();

        if do_nca {
            g2_blk.resize(nb, 0.0_f32);
            c_blk.resize(nb, 0.0_f32);
            h_cur.resize(nb * SKETCH_PROBES, 0.0_f32);

            let h_prev = match &self.states[slot] {
                CpuParamState::Core2D(s) => &s.h_prev,
                _ => unreachable!(),
            };

            for a in 0..br {
                let r0 = a * BLOCK_M;
                let r1 = (r0 + BLOCK_M).min(m);
                let cnt_r = r1 - r0;

                let mut hr = [0u32; BLOCK_M];
                for i in r0..r1 {
                    hr[i - r0] = rademacher_row_bits(i as u32, param_seed);
                }

                for c in 0..bc {
                    let c0 = c * BLOCK_N;
                    let c1 = (c0 + BLOCK_N).min(n);
                    let cnt_c = c1 - c0;
                    let blk = a * bc + c;

                    let mut hc = [0u32; BLOCK_N];
                    for j in c0..c1 {
                        hc[j - c0] = rademacher_col_bits(j as u32, param_seed);
                    }

                    let mut blk_g2_sum = 0.0_f32;
                    let mut blk_w2_sum = 0.0_f32;
                    let mut h_raw = [0.0_f32; SKETCH_PROBES];

                    for j in c0..c1 {
                        let col_bits = hc[j - c0];
                        let mut col_row_dots = [0.0_f32; SKETCH_PROBES];
                        for i in r0..r1 {
                            let idx = i * n + j;
                            let gv = g.read_f32(idx) * inv_loss_scale;
                            let wv = w.read_f32(idx);
                            blk_g2_sum += gv * gv;
                            blk_w2_sum += wv * wv;
                            let row_bits = hr[i - r0];
                            for q in 0..SKETCH_PROBES {
                                col_row_dots[q] += rademacher_sign(row_bits, q as u32) * gv;
                            }
                        }
                        for q in 0..SKETCH_PROBES {
                            h_raw[q] += col_row_dots[q] * rademacher_sign(col_bits, q as u32);
                        }
                    }

                    w_sq_sum += blk_w2_sum;
                    g2_blk[blk] = blk_g2_sum / ((cnt_r * cnt_c) as f32);

                    let mut h_max = 0.0_f32;
                    for v in &mut h_raw {
                        *v *= 0.015_625_f32; // 1/64
                        h_max = h_max.max(v.abs());
                    }

                    let mut h_unit = [0.0_f32; SKETCH_PROBES];
                    if h_max > 1e-30_f32 {
                        let mut norm_sq = 0.0_f32;
                        for q in 0..SKETCH_PROBES {
                            let s = h_raw[q] / h_max;
                            h_unit[q] = s;
                            norm_sq += s * s;
                        }
                        let inv_norm = 1.0_f32 / norm_sq.sqrt();
                        for v in &mut h_unit {
                            *v *= inv_norm;
                        }
                    }

                    let h_off = blk * SKETCH_PROBES;
                    h_cur[h_off..h_off + SKETCH_PROBES].copy_from_slice(&h_unit);

                    if has_prev_h {
                        let mut dot = 0.0_f32;
                        for q in 0..SKETCH_PROBES {
                            dot += h_unit[q] * h_prev[h_off + q];
                        }
                        c_blk[blk] = dot.clamp(-1.0_f32, 1.0_f32);
                    } else {
                        c_blk[blk] = 0.0_f32;
                    }
                }
            }
        }

        // ---------------- Pass 2: Moments, Estimator A rms_u & Lazy Block-NCA ----------------
        let step = next_step;
        self.param_step[slot] = step;

        let g_bar2 = grad_sq_sum / ((m as f32) * (n as f32));
        let rms_g = g_bar2.max(0.0_f32).sqrt();
        let clip_s = if cfg.per_param_rms_clip > 0.0_f32 && rms_g > cfg.per_param_rms_clip {
            cfg.per_param_rms_clip / rms_g
        } else {
            1.0_f32
        };
        let clip_s2 = clip_s * clip_s;

        let bc2 = (1.0_f32 - cfg.beta2.powf(step as f32)).max(1e-12_f32);
        let inv_bc2 = 1.0_f32 / bc2;

        let state = match &mut self.states[slot] {
            CpuParamState::Core2D(s) => s,
            _ => unreachable!(),
        };

        let mut r_hat_sum = 0.0_f32;
        for i in 0..m {
            let r_cur_mean = r_cur[i] / (n as f32);
            let r_new = cfg.beta2 * state.r[i] + (1.0_f32 - cfg.beta2) * (clip_s2 * r_cur_mean);
            state.r[i] = r_new;
            r_hat_sum += r_new * inv_bc2;
        }
        let r_mean = r_hat_sum / (m as f32);
        let r_mean_safe = r_mean.max(cfg.eps);

        let mut inv_r = vec![0.0_f32; m];
        let mut row_term_sum = 0.0_f32;
        for i in 0..m {
            let r_hat_i = state.r[i] * inv_bc2;
            let inv_r_i = 1.0_f32 / (r_hat_i / r_mean_safe).max(cfg.eps).sqrt();
            inv_r[i] = inv_r_i;
            row_term_sum += (r_cur[i] / (n as f32)) * inv_r_i * inv_r_i;
        }

        let mut inv_c = vec![0.0_f32; n];
        let mut col_term_sum = 0.0_f32;
        for j in 0..n {
            let c_cur_mean = c_cur[j] / (m as f32);
            let c_new = cfg.beta2 * state.c[j] + (1.0_f32 - cfg.beta2) * (clip_s2 * c_cur_mean);
            state.c[j] = c_new;
            let c_hat_j = c_new * inv_bc2;
            let inv_c_j = 1.0_f32 / c_hat_j.max(cfg.eps).sqrt();
            inv_c[j] = inv_c_j;
            col_term_sum += c_cur_mean * inv_c_j * inv_c_j;
        }

        let row_term = row_term_sum / (m as f32);
        let col_term = col_term_sum / (n as f32);
        let rms_u_sq = if g_bar2 > 1e-30_f32 {
            clip_s2 * (row_term * col_term) / g_bar2
        } else {
            0.0_f32
        };
        let rms_u = rms_u_sq.max(0.0_f32).sqrt();
        let rms_u_scale = if rms_u > cfg.rms_clip {
            cfg.rms_clip / rms_u
        } else {
            1.0_f32
        };

        if do_nca {
            // Layer relative activity e_t (uses unclipped ||g||_F)
            let g_norm = grad_sq_sum.max(0.0_f32).sqrt();
            let w_norm = w_sq_sum.max(0.0_f32).sqrt();
            let e_cur = (g_norm.max(1e-12_f32) / w_norm.max(1e-12_f32))
                .ln()
                .clamp(-12.0_f32, 12.0_f32);
            let e_new = if self.layer_e_init[slot] == 0 {
                self.layer_e_init[slot] = 1;
                e_cur
            } else {
                cfg.beta_e * self.layer_e[slot] + (1.0_f32 - cfg.beta_e) * e_cur
            };
            self.layer_e[slot] = e_new;

            // Block-averaged factored moments
            let mut r_blk = vec![0.0_f32; br];
            for a in 0..br {
                let r0 = a * BLOCK_M;
                let r1 = (r0 + BLOCK_M).min(m);
                let mut sum = 0.0_f32;
                for i in r0..r1 {
                    sum += state.r[i] * inv_bc2;
                }
                r_blk[a] = sum / ((r1 - r0) as f32);
            }

            let mut c_blk_mom = vec![0.0_f32; bc];
            for c in 0..bc {
                let c0 = c * BLOCK_N;
                let c1 = (c0 + BLOCK_N).min(n);
                let mut sum = 0.0_f32;
                for j in c0..c1 {
                    sum += state.c[j] * inv_bc2;
                }
                c_blk_mom[c] = sum / ((c1 - c0) as f32);
            }

            // Update u, rho, and commit h_cur -> h_prev
            let mut u_sum = 0.0_f32;
            for a in 0..br {
                for c in 0..bc {
                    let blk = a * bc + c;
                    let expected_var = ((r_blk[a] * c_blk_mom[c]) / r_mean_safe).max(cfg.eps);
                    let ratio = ((clip_s2 * g2_blk[blk]) / expected_var).max(1e-6_f32);
                    let log_rms = (0.5_f32 * ratio.ln()).clamp(-4.0_f32, 4.0_f32);
                    let u_new = cfg.beta_u * state.u[blk] + (1.0_f32 - cfg.beta_u) * log_rms;
                    state.u[blk] = u_new;
                    u_sum += u_new;
                    state.rho[blk] =
                        cfg.beta_rho * state.rho[blk] + (1.0_f32 - cfg.beta_rho) * c_blk[blk];
                }
            }
            state.h_prev.copy_from_slice(&h_cur);
            let u_mean = u_sum / (nb as f32);

            // Synchronous 2D 5-point Neumann spatial + 1D depth diffusion-reaction
            let de_layer = self.layer_de[slot];
            let dg_layer = self.layer_dg[slot];
            let mut gamma_tmp = vec![0.0_f32; nb];
            let mut gamma_sum = 0.0_f32;

            for a in 0..br {
                let a_up = a.saturating_sub(1);
                let a_dn = (a + 1).min(br - 1);
                for c in 0..bc {
                    let c_lt = c.saturating_sub(1);
                    let c_rt = (c + 1).min(bc - 1);
                    let blk = a * bc + c;

                    let center = state.gamma[blk];
                    let up = state.gamma[a_up * bc + c];
                    let down = state.gamma[a_dn * bc + c];
                    let left = state.gamma[a * bc + c_lt];
                    let right = state.gamma[a * bc + c_rt];
                    let lap_sp = 0.25_f32 * (up + down + left + right) - center;

                    let du = state.u[blk] - u_mean;
                    let drive = (1.0_f32 - cfg.nca_decay)
                        * (center + cfg.alpha_sp * lap_sp + cfg.alpha_dep * dg_layer)
                        + cfg.w_rho * state.rho[blk]
                        - cfg.w_u * du.tanh()
                        + cfg.w_depth * de_layer.tanh();
                    let gamma_new = cfg.delta_max * (drive / cfg.delta_max).tanh();
                    gamma_tmp[blk] = gamma_new;
                    gamma_sum += gamma_new;

                    let log_gain = (gamma_new
                        - cfg.hier_var_weight * du.clamp(-2.0_f32, 2.0_f32))
                    .clamp(-cfg.gain_log_clamp, cfg.gain_log_clamp);
                    state.gain_grid[blk] = log_gain.exp();
                }
            }
            state.gamma.copy_from_slice(&gamma_tmp);
            self.layer_gamma_bar[slot] = gamma_sum / (nb as f32);
        }

        // ---------------- Pass 3: Hierarchical Update, Decoupled WD & Philox SR ----------------
        let wd_factor = 1.0_f32 - cfg.lr * cfg.weight_decay;
        let seed_sr = sr_seed(cfg.seed, param_seed, step as u32);
        let gain_grid = &state.gain_grid;

        for a in 0..br {
            let r0 = a * BLOCK_M;
            let r1 = (r0 + BLOCK_M).min(m);
            for c in 0..bc {
                let c0 = c * BLOCK_N;
                let c1 = (c0 + BLOCK_N).min(n);
                let gain = gain_grid[a * bc + c];
                let tile_scale = cfg.lr * clip_s * rms_u_scale * gain;

                for i in r0..r1 {
                    let ir = inv_r[i];
                    let row_off = i * n;
                    for j in c0..c1 {
                        let idx = row_off + j;
                        let gv = g.read_f32(idx) * inv_loss_scale;
                        let wv = w.read_f32(idx);
                        let w_new = wv * wd_factor - (gv * ir * inv_c[j]) * tile_scale;
                        w.write_sr(idx, w_new, seed_sr);
                    }
                }
            }
        }

        true
    }

    fn step_embed2d(&mut self, slot: usize, mut w: WeightSlice<'_>, g: GradSlice<'_>) -> bool {
        let cfg = self.config.clone();
        let m = self.specs[slot].rows;
        let n = self.specs[slot].cols;
        let param_seed = self.specs[slot].param_seed;
        let inv_loss_scale = 1.0_f32 / cfg.loss_scale;

        // Pass 1: reduction + non-finite guard
        let mut r_cur = vec![0.0_f32; m];
        let mut c_cur = vec![0.0_f32; n];
        let mut grad_sq_sum = 0.0_f32;

        for i in 0..m {
            let row_off = i * n;
            let mut row_acc = 0.0_f32;
            for j in 0..n {
                let gv = g.read_f32(row_off + j) * inv_loss_scale;
                if !gv.is_finite() {
                    return false;
                }
                let g2 = gv * gv;
                row_acc += g2;
                c_cur[j] += g2;
            }
            r_cur[i] = row_acc;
            grad_sq_sum += row_acc;
        }

        // Pass 2: factored Adafactor moments + rms_u_scale
        let step = self.param_step[slot] + 1;
        self.param_step[slot] = step;

        let g_bar2 = grad_sq_sum / ((m as f32) * (n as f32));
        let rms_g = g_bar2.max(0.0_f32).sqrt();
        let clip_s = if cfg.per_param_rms_clip > 0.0_f32 && rms_g > cfg.per_param_rms_clip {
            cfg.per_param_rms_clip / rms_g
        } else {
            1.0_f32
        };
        let clip_s2 = clip_s * clip_s;

        let bc2 = (1.0_f32 - cfg.beta2.powf(step as f32)).max(1e-12_f32);
        let inv_bc2 = 1.0_f32 / bc2;

        let state = match &mut self.states[slot] {
            CpuParamState::Embed2D(s) => s,
            _ => unreachable!(),
        };

        let mut r_hat_sum = 0.0_f32;
        for i in 0..m {
            let r_cur_mean = r_cur[i] / (n as f32);
            let r_new = cfg.beta2 * state.r[i] + (1.0_f32 - cfg.beta2) * (clip_s2 * r_cur_mean);
            state.r[i] = r_new;
            r_hat_sum += r_new * inv_bc2;
        }
        let r_mean = r_hat_sum / (m as f32);
        let r_mean_safe = r_mean.max(cfg.eps);

        let mut inv_r = vec![0.0_f32; m];
        let mut row_term_sum = 0.0_f32;
        for i in 0..m {
            let r_hat_i = state.r[i] * inv_bc2;
            let inv_r_i = 1.0_f32 / (r_hat_i / r_mean_safe).max(cfg.eps).sqrt();
            inv_r[i] = inv_r_i;
            row_term_sum += (r_cur[i] / (n as f32)) * inv_r_i * inv_r_i;
        }

        let mut inv_c = vec![0.0_f32; n];
        let mut col_term_sum = 0.0_f32;
        for j in 0..n {
            let c_cur_mean = c_cur[j] / (m as f32);
            let c_new = cfg.beta2 * state.c[j] + (1.0_f32 - cfg.beta2) * (clip_s2 * c_cur_mean);
            state.c[j] = c_new;
            let c_hat_j = c_new * inv_bc2;
            let inv_c_j = 1.0_f32 / c_hat_j.max(cfg.eps).sqrt();
            inv_c[j] = inv_c_j;
            col_term_sum += c_cur_mean * inv_c_j * inv_c_j;
        }

        let row_term = row_term_sum / (m as f32);
        let col_term = col_term_sum / (n as f32);
        let rms_u_sq = if g_bar2 > 1e-30_f32 {
            clip_s2 * (row_term * col_term) / g_bar2
        } else {
            0.0_f32
        };
        let rms_u = rms_u_sq.max(0.0_f32).sqrt();
        let rms_u_scale = if rms_u > cfg.rms_clip {
            cfg.rms_clip / rms_u
        } else {
            1.0_f32
        };

        // Pass 3: update + decoupled WD + SR
        let tile_scale = cfg.lr * clip_s * rms_u_scale;
        let wd_factor = 1.0_f32 - cfg.lr * cfg.weight_decay;
        let seed_sr = sr_seed(cfg.seed, param_seed, step as u32);

        for i in 0..m {
            let ir = inv_r[i];
            let row_off = i * n;
            for j in 0..n {
                let idx = row_off + j;
                let gv = g.read_f32(idx) * inv_loss_scale;
                let wv = w.read_f32(idx);
                let w_new = wv * wd_factor - (gv * ir * inv_c[j]) * tile_scale;
                w.write_sr(idx, w_new, seed_sr);
            }
        }

        true
    }

    fn step_vector1d(&mut self, slot: usize, mut w: WeightSlice<'_>, g: GradSlice<'_>) -> bool {
        let cfg = self.config.clone();
        let n_elems = self.specs[slot].num_elems();
        let param_seed = self.specs[slot].param_seed;
        let inv_loss_scale = 1.0_f32 / cfg.loss_scale;

        // Whole-vector finite check + RMS norm
        let mut grad_sq_sum = 0.0_f32;
        for idx in 0..n_elems {
            let gv = g.read_f32(idx) * inv_loss_scale;
            if !gv.is_finite() {
                return false;
            }
            grad_sq_sum += gv * gv;
        }

        let rms_g = (grad_sq_sum / (n_elems as f32)).max(0.0_f32).sqrt();
        let clip_s = if cfg.per_param_rms_clip > 0.0_f32 && rms_g > cfg.per_param_rms_clip {
            cfg.per_param_rms_clip / rms_g
        } else {
            1.0_f32
        };

        let step = self.param_step[slot] + 1;
        self.param_step[slot] = step;

        let bc1 = (1.0_f32 - cfg.beta1.powf(step as f32)).max(1e-12_f32);
        let bc2 = (1.0_f32 - cfg.beta2.powf(step as f32)).max(1e-12_f32);
        let seed_sr = sr_seed(cfg.seed, param_seed, step as u32);

        let state = match &mut self.states[slot] {
            CpuParamState::Vector1D(s) => s,
            _ => unreachable!(),
        };

        for idx in 0..n_elems {
            let g_c = (g.read_f32(idx) * inv_loss_scale) * clip_s;
            let m_new = cfg.beta1 * state.m[idx] + (1.0_f32 - cfg.beta1) * g_c;
            let v_new = cfg.beta2 * state.v[idx] + (1.0_f32 - cfg.beta2) * (g_c * g_c);
            state.m[idx] = m_new;
            state.v[idx] = v_new;

            let m_hat = m_new / bc1;
            let v_hat = v_new / bc2;
            let wv = w.read_f32(idx);
            let w_new = wv - cfg.lr * (m_hat / (v_hat.sqrt() + cfg.adam_eps));
            w.write_sr(idx, w_new, seed_sr);
        }

        true
    }
}

enum WeightSlice<'a> {
    Fp32(&'a mut [f32]),
    Fp16(&'a mut [u16]),
    Bf16(&'a mut [u16]),
}

impl WeightSlice<'_> {
    #[inline]
    fn read_f32(&self, idx: usize) -> f32 {
        match self {
            WeightSlice::Fp32(s) => s[idx],
            WeightSlice::Fp16(s) => f16_to_f32(s[idx]),
            WeightSlice::Bf16(s) => bf16_to_f32(s[idx]),
        }
    }

    #[inline]
    fn write_sr(&mut self, idx: usize, val: f32, seed_sr: u64) {
        match self {
            WeightSlice::Fp32(s) => s[idx] = val,
            WeightSlice::Fp16(s) => {
                let rand_u32 = philox4x32_10(seed_sr, idx as u64);
                s[idx] = sr_f32_to_fp16(val, rand_u32);
            }
            WeightSlice::Bf16(s) => {
                let rand_u32 = philox4x32_10(seed_sr, idx as u64);
                s[idx] = sr_f32_to_bf16(val, rand_u32);
            }
        }
    }
}

enum GradSlice<'a> {
    Fp32(&'a [f32]),
    Fp16(&'a [u16]),
    Bf16(&'a [u16]),
}

impl GradSlice<'_> {
    #[inline]
    fn read_f32(&self, idx: usize) -> f32 {
        match self {
            GradSlice::Fp32(s) => s[idx],
            GradSlice::Fp16(s) => f16_to_f32(s[idx]),
            GradSlice::Bf16(s) => bf16_to_f32(s[idx]),
        }
    }
}
