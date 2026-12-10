//! High-level ergonomic `StreamBlockNca` GPU optimizer and builder API.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

use sbn_core::{
    BLOCK_M, BLOCK_N, Config, ConfigBuilder, CpuOptimizer, DType, PER_SLOT_SCALAR_BYTES,
    ParamHandle, ParamKind, ParamSpec, SKETCH_PROBES, Topology,
};

use crate::arena::{ScratchArena, align64};
use crate::device_buf::DeviceBuffer;
use crate::driver::{HipDriver, HipMemcpyKind, HipStream};
use crate::error::SbnHipError;
use crate::registry::KernelRegistry;

#[inline(always)]
fn arg_ptr<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

/// Diagnostic host snapshot of a `Core2D` parameter's persistent GPU state.
#[derive(Clone, Debug)]
pub struct Core2DStateSnapshot {
    pub r: Vec<f32>,
    pub c: Vec<f32>,
    pub u: Vec<f32>,
    pub rho: Vec<f32>,
    pub gamma: Vec<f32>,
    pub gain_grid: Vec<f32>,
    pub h_prev: Vec<f32>,
    pub param_step: i32,
    pub layer_e: f32,
    pub layer_e_init: i32,
    pub layer_gamma_bar: f32,
    pub layer_de: f32,
    pub layer_dg: f32,
}

/// Diagnostic host snapshot of an `Embed2D` parameter's persistent GPU state.
#[derive(Clone, Debug)]
pub struct Embed2DStateSnapshot {
    pub r: Vec<f32>,
    pub c: Vec<f32>,
    pub param_step: i32,
}

/// Diagnostic host snapshot of a `Vector1D` parameter's persistent GPU state.
#[derive(Clone, Debug)]
pub struct Vector1DStateSnapshot {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub param_step: i32,
}

/// Per-layer depth coupling scalars read back from GPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct LayerScalars {
    pub e: f32,
    pub e_init: i32,
    pub gamma_bar: f32,
    pub de: f32,
    pub dg: f32,
}

enum GpuParamState {
    Core2D {
        buf: DeviceBuffer,
        off_r: usize,
        off_c: usize,
        off_u: usize,
        off_rho: usize,
        off_gamma: usize,
        off_gain_grid: usize,
        off_h_prev: usize,
    },
    Embed2D {
        buf: DeviceBuffer,
        off_r: usize,
        off_c: usize,
    },
    Vector1D {
        buf: DeviceBuffer,
        off_m: usize,
        off_v: usize,
    },
}

struct SlotScalarArrays {
    driver: Arc<HipDriver>,
    capacity: usize,
    param_step: DeviceBuffer,
    layer_e: DeviceBuffer,
    layer_e_init: DeviceBuffer,
    layer_gamma_bar: DeviceBuffer,
    layer_de: DeviceBuffer,
    layer_dg: DeviceBuffer,
}

impl SlotScalarArrays {
    fn new(driver: Arc<HipDriver>, initial_cap: usize) -> Result<Self, SbnHipError> {
        let cap = initial_cap.max(16);
        let bytes = cap * 4;
        Ok(Self {
            param_step: DeviceBuffer::alloc_zeroed(Arc::clone(&driver), bytes)?,
            layer_e: DeviceBuffer::alloc_zeroed(Arc::clone(&driver), bytes)?,
            layer_e_init: DeviceBuffer::alloc_zeroed(Arc::clone(&driver), bytes)?,
            layer_gamma_bar: DeviceBuffer::alloc_zeroed(Arc::clone(&driver), bytes)?,
            layer_de: DeviceBuffer::alloc_zeroed(Arc::clone(&driver), bytes)?,
            layer_dg: DeviceBuffer::alloc_zeroed(Arc::clone(&driver), bytes)?,
            capacity: cap,
            driver,
        })
    }

    fn ensure_slot(&mut self, needed: usize, current_len: usize) -> Result<(), SbnHipError> {
        if needed <= self.capacity {
            return Ok(());
        }
        let mut new_cap = self.capacity;
        while new_cap < needed {
            new_cap *= 2;
        }
        let copy_bytes = current_len * 4;
        let new_bytes = new_cap * 4;

        let grow = |old: &DeviceBuffer| -> Result<DeviceBuffer, SbnHipError> {
            let fresh = DeviceBuffer::alloc_zeroed(Arc::clone(&self.driver), new_bytes)?;
            if copy_bytes > 0 {
                unsafe {
                    self.driver.memcpy(
                        fresh.as_ptr(),
                        old.as_ptr(),
                        copy_bytes,
                        HipMemcpyKind::DeviceToDevice,
                    )?;
                }
            }
            Ok(fresh)
        };

        self.param_step = grow(&self.param_step)?;
        self.layer_e = grow(&self.layer_e)?;
        self.layer_e_init = grow(&self.layer_e_init)?;
        self.layer_gamma_bar = grow(&self.layer_gamma_bar)?;
        self.layer_de = grow(&self.layer_de)?;
        self.layer_dg = grow(&self.layer_dg)?;
        self.capacity = new_cap;
        Ok(())
    }
}

struct DepthStencilDevice {
    slot_cur: DeviceBuffer,
    slot_prev: DeviceBuffer,
    slot_next: DeviceBuffer,
    num_entries: usize,
}

/// Fluent builder for [`StreamBlockNca`] (HIP GPU) or [`CpuOptimizer`] (CPU reference).
#[derive(Clone, Debug)]
pub struct StreamBlockNcaBuilder {
    config: ConfigBuilder,
    explicit_config: Option<Config>,
    device_id: i32,
    kernel_dir: Option<PathBuf>,
    hip_lib_path: Option<PathBuf>,
}

impl Default for StreamBlockNcaBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamBlockNcaBuilder {
    pub fn new() -> Self {
        Self {
            config: Config::builder(),
            explicit_config: None,
            device_id: 0,
            kernel_dir: None,
            hip_lib_path: None,
        }
    }

    pub fn config(mut self, cfg: Config) -> Self {
        self.explicit_config = Some(cfg);
        self
    }

    pub fn lr(mut self, v: f32) -> Self {
        self.config = self.config.lr(v);
        self
    }

    pub fn weight_decay(mut self, v: f32) -> Self {
        self.config = self.config.weight_decay(v);
        self
    }

    pub fn beta1(mut self, v: f32) -> Self {
        self.config = self.config.beta1(v);
        self
    }

    pub fn beta2(mut self, v: f32) -> Self {
        self.config = self.config.beta2(v);
        self
    }

    pub fn eps(mut self, v: f32) -> Self {
        self.config = self.config.eps(v);
        self
    }

    pub fn adam_eps(mut self, v: f32) -> Self {
        self.config = self.config.adam_eps(v);
        self
    }

    pub fn per_param_rms_clip(mut self, v: f32) -> Self {
        self.config = self.config.per_param_rms_clip(v);
        self
    }

    pub fn rms_clip(mut self, v: f32) -> Self {
        self.config = self.config.rms_clip(v);
        self
    }

    pub fn loss_scale(mut self, v: f32) -> Self {
        self.config = self.config.loss_scale(v);
        self
    }

    pub fn nca_every(mut self, v: u32) -> Self {
        self.config = self.config.nca_every(v);
        self
    }

    pub fn beta_u(mut self, v: f32) -> Self {
        self.config = self.config.beta_u(v);
        self
    }

    pub fn beta_rho(mut self, v: f32) -> Self {
        self.config = self.config.beta_rho(v);
        self
    }

    pub fn beta_e(mut self, v: f32) -> Self {
        self.config = self.config.beta_e(v);
        self
    }

    pub fn alpha_sp(mut self, v: f32) -> Self {
        self.config = self.config.alpha_sp(v);
        self
    }

    pub fn alpha_dep(mut self, v: f32) -> Self {
        self.config = self.config.alpha_dep(v);
        self
    }

    pub fn nca_decay(mut self, v: f32) -> Self {
        self.config = self.config.nca_decay(v);
        self
    }

    pub fn w_rho(mut self, v: f32) -> Self {
        self.config = self.config.w_rho(v);
        self
    }

    pub fn w_u(mut self, v: f32) -> Self {
        self.config = self.config.w_u(v);
        self
    }

    pub fn w_depth(mut self, v: f32) -> Self {
        self.config = self.config.w_depth(v);
        self
    }

    pub fn hier_var_weight(mut self, v: f32) -> Self {
        self.config = self.config.hier_var_weight(v);
        self
    }

    pub fn delta_max(mut self, v: f32) -> Self {
        self.config = self.config.delta_max(v);
        self
    }

    pub fn gain_log_clamp(mut self, v: f32) -> Self {
        self.config = self.config.gain_log_clamp(v);
        self
    }

    pub fn seed(mut self, v: u64) -> Self {
        self.config = self.config.seed(v);
        self
    }

    /// Select target HIP GPU device index (default: `0`).
    pub fn device(mut self, device_id: i32) -> Self {
        self.device_id = device_id;
        self
    }

    /// Override path to `triton_kernels/compiled/` directory containing `manifest.json`.
    pub fn kernel_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.kernel_dir = Some(path.into());
        self
    }

    /// Override path to `libamdhip64.so`.
    pub fn hip_lib_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.hip_lib_path = Some(path.into());
        self
    }

    fn resolve_config(self) -> Result<(Config, i32, Option<PathBuf>, Option<PathBuf>), SbnHipError> {
        let cfg = match self.explicit_config {
            Some(c) => {
                c.validate()?;
                c
            }
            None => self.config.build()?,
        };
        Ok((cfg, self.device_id, self.kernel_dir, self.hip_lib_path))
    }

    /// Build a ROCm HIP GPU [`StreamBlockNca`] optimizer.
    pub fn build_hip(self) -> Result<StreamBlockNca, SbnHipError> {
        let (cfg, device_id, kernel_dir, hip_lib_path) = self.resolve_config()?;
        StreamBlockNca::with_options(cfg, device_id, kernel_dir, hip_lib_path)
    }

    /// Build a pure-Rust CPU reference [`CpuOptimizer`] delegating to `sbn-core`.
    pub fn build_cpu(self) -> Result<CpuOptimizer, SbnHipError> {
        let (cfg, _, _, _) = self.resolve_config()?;
        Ok(CpuOptimizer::new(cfg)?)
    }
}

/// Streaming `StreamBlockNCA-Zero(k2)` GPU optimizer running AOT Triton `.hsaco` kernels on ROCm HIP.
pub struct StreamBlockNca {
    config: Config,
    device_id: i32,
    driver: Arc<HipDriver>,
    registry: KernelRegistry,
    specs: Vec<ParamSpec>,
    states: Vec<GpuParamState>,
    scalars: SlotScalarArrays,
    arena: ScratchArena,
    topology: Topology,
    depth_stencil: Option<DepthStencilDevice>,
    depth_stencil_dirty: bool,
    global_step: u64,
}

impl StreamBlockNca {
    /// Start constructing a [`StreamBlockNca`] optimizer with the fluent builder API.
    pub fn builder() -> StreamBlockNcaBuilder {
        StreamBlockNcaBuilder::new()
    }

    /// Construct on HIP device `0` with auto-discovered `libamdhip64.so` and `manifest.json`.
    pub fn new(config: Config) -> Result<Self, SbnHipError> {
        Self::with_options(config, 0, None, None)
    }

    /// Construct with explicit HIP device, kernel directory, and HIP shared library overrides.
    pub fn with_options(
        config: Config,
        device_id: i32,
        kernel_dir: Option<PathBuf>,
        hip_lib_path: Option<PathBuf>,
    ) -> Result<Self, SbnHipError> {
        config.validate()?;
        let driver = HipDriver::load_with_path(hip_lib_path.as_deref())?;
        driver.set_device(device_id)?;
        let registry = KernelRegistry::load(Arc::clone(&driver), device_id, kernel_dir.as_deref())?;
        let scalars = SlotScalarArrays::new(Arc::clone(&driver), 64)?;
        let arena = ScratchArena::new(Arc::clone(&driver));

        Ok(Self {
            config,
            device_id,
            driver,
            registry,
            specs: Vec::new(),
            states: Vec::new(),
            scalars,
            arena,
            topology: Topology::new(),
            depth_stencil: None,
            depth_stencil_dirty: false,
            global_step: 0,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn device_arch(&self) -> &str {
        self.registry.arch()
    }

    pub fn driver(&self) -> &Arc<HipDriver> {
        &self.driver
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }

    pub fn param_count(&self) -> usize {
        self.specs.len()
    }

    pub fn param_spec(&self, handle: ParamHandle) -> Option<&ParamSpec> {
        self.specs.get(handle.slot())
    }

    pub fn global_step(&self) -> u64 {
        self.global_step
    }

    pub fn lr(&self) -> f32 {
        self.config.lr
    }

    pub fn set_lr(&mut self, lr: f32) -> Result<(), SbnHipError> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(SbnHipError::InvalidArgument(
                "lr must be finite and >= 0.0".to_string(),
            ));
        }
        self.config.lr = lr;
        Ok(())
    }

    pub fn loss_scale(&self) -> f32 {
        self.config.loss_scale
    }

    pub fn set_loss_scale(&mut self, loss_scale: f32) -> Result<(), SbnHipError> {
        if !loss_scale.is_finite() || loss_scale <= 0.0 {
            return Err(SbnHipError::InvalidArgument(
                "loss_scale must be finite and > 0.0".to_string(),
            ));
        }
        self.config.loss_scale = loss_scale;
        Ok(())
    }

    /// Exact persistent GPU optimizer state bytes across all registered parameters (SPEC.md §2.2).
    pub fn state_memory_bytes(&self) -> usize {
        self.specs
            .iter()
            .map(|s| s.persistent_state_bytes() + PER_SLOT_SCALAR_BYTES)
            .sum()
    }

    /// GPU bytes allocated by the single shared reusable scratch arena (SPEC.md §6).
    pub fn scratch_memory_bytes(&self) -> usize {
        self.arena.allocated_bytes()
    }

    /// Total GPU memory footprint (persistent state + shared scratch arena).
    pub fn total_gpu_memory_bytes(&self) -> usize {
        self.state_memory_bytes() + self.scratch_memory_bytes()
    }

    /// Register a parameter tensor, allocate its compact persistent GPU state, and automatically
    /// parse transformer layer / module group membership for depth-chain NCA.
    pub fn register_param(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        dtype: DType,
    ) -> Result<ParamHandle, SbnHipError> {
        if rows == 0 || cols == 0 {
            return Err(SbnHipError::InvalidArgument(
                "rows and cols must be > 0".to_string(),
            ));
        }
        if rows > i32::MAX as usize || cols > i32::MAX as usize {
            return Err(SbnHipError::InvalidArgument(
                "rows and cols must fit in i32".to_string(),
            ));
        }
        let slot = self.specs.len();
        if slot >= i32::MAX as usize {
            return Err(SbnHipError::InvalidArgument(
                "too many registered parameters".to_string(),
            ));
        }
        let spec = ParamSpec::new(slot, name, rows, cols, dtype);
        if spec.kind == ParamKind::Vector1D && spec.num_elems() > i32::MAX as usize {
            return Err(SbnHipError::InvalidArgument(
                "Vector1D element count must fit in i32".to_string(),
            ));
        }

        self.scalars.ensure_slot(slot + 1, self.specs.len())?;

        let state = match spec.kind {
            ParamKind::Core2D => {
                self.arena.ensure_capacity(rows, cols, true)?;
                let nb = spec.num_blocks();
                let mut off = 0usize;
                let off_r = off;
                off += align64(rows * 4);
                let off_c = off;
                off += align64(cols * 4);
                let off_u = off;
                off += align64(nb * 4);
                let off_rho = off;
                off += align64(nb * 4);
                let off_gamma = off;
                off += align64(nb * 4);
                let off_gain_grid = off;
                off += align64(nb * 4);
                let off_h_prev = off;
                off += align64(nb * SKETCH_PROBES * 4);

                let mut buf = DeviceBuffer::alloc_zeroed(Arc::clone(&self.driver), off)?;
                // Initialize gain_grid to 1.0 (matches CpuOptimizer)
                let ones = vec![1.0_f32; nb];
                buf.copy_subrange_from_host(off_gain_grid, &ones)?;

                GpuParamState::Core2D {
                    buf,
                    off_r,
                    off_c,
                    off_u,
                    off_rho,
                    off_gamma,
                    off_gain_grid,
                    off_h_prev,
                }
            }
            ParamKind::Embed2D => {
                self.arena.ensure_capacity(rows, cols, false)?;
                let off_r = 0usize;
                let off_c = align64(rows * 4);
                let total = off_c + align64(cols * 4);
                let buf = DeviceBuffer::alloc_zeroed(Arc::clone(&self.driver), total)?;
                GpuParamState::Embed2D { buf, off_r, off_c }
            }
            ParamKind::Vector1D => {
                let n_elems = spec.num_elems();
                let off_m = 0usize;
                let off_v = align64(n_elems * 4);
                let total = off_v + align64(n_elems * 4);
                let buf = DeviceBuffer::alloc_zeroed(Arc::clone(&self.driver), total)?;
                GpuParamState::Vector1D { buf, off_m, off_v }
            }
        };

        if self.topology.add_param(slot, &spec.name, spec.kind).is_some() {
            self.depth_stencil_dirty = true;
        }
        self.specs.push(spec);
        self.states.push(state);
        Ok(ParamHandle(slot))
    }

    /// Pre-upload the inter-layer depth-chain stencil table to GPU so `finalize_step(stream)`
    /// performs ZERO host-to-device transfers even on step 1.
    pub fn prepare_topology(&mut self) -> Result<(), SbnHipError> {
        if !self.depth_stencil_dirty {
            return Ok(());
        }
        let table = self.topology.build_stencil_table();
        if table.is_empty() {
            self.depth_stencil = None;
        } else {
            let slot_cur = DeviceBuffer::from_slice(Arc::clone(&self.driver), &table.slot_cur)?;
            let slot_prev = DeviceBuffer::from_slice(Arc::clone(&self.driver), &table.slot_prev)?;
            let slot_next = DeviceBuffer::from_slice(Arc::clone(&self.driver), &table.slot_next)?;
            self.depth_stencil = Some(DepthStencilDevice {
                slot_cur,
                slot_prev,
                slot_next,
                num_entries: table.len(),
            });
        }
        self.depth_stencil_dirty = false;
        Ok(())
    }

    /// Launch a streaming parameter update directly on `stream` with **ZERO host sync**.
    ///
    /// # Safety
    /// `w_ptr` and `g_ptr` must be valid device allocations on this optimizer's HIP device
    /// holding at least `spec.tensor_bytes()` contiguous bytes in `spec.dtype`.
    pub unsafe fn step_param_raw(
        &mut self,
        handle: ParamHandle,
        mut w_ptr: *mut c_void,
        mut g_ptr: *const c_void,
        stream: HipStream,
    ) -> Result<(), SbnHipError> {
        let slot_idx = handle.slot();
        let spec = self
            .specs
            .get(slot_idx)
            .ok_or(SbnHipError::InvalidHandle(slot_idx))?;
        let state = &self.states[slot_idx];

        let mut slot = spec.slot as i32;
        let mut m = spec.rows as i32;
        let mut n = spec.cols as i32;
        let mut inv_loss_scale = 1.0_f32 / self.config.loss_scale;
        let mut param_seed = spec.param_seed;
        let mut config_seed = self.config.seed;
        let mut lr = self.config.lr;
        let mut weight_decay = self.config.weight_decay;

        let mut param_step_ptr = self.scalars.param_step.as_ptr();

        match state {
            GpuParamState::Core2D {
                buf,
                off_r,
                off_c,
                off_u,
                off_rho,
                off_gamma,
                off_gain_grid,
                off_h_prev,
            } => {
                let scratch = self.arena.prepare_step(spec.rows, spec.cols, stream)?;
                let br = spec.rows.div_ceil(BLOCK_M) as u32;
                let bc = spec.cols.div_ceil(BLOCK_N) as u32;

                let mut r_ptr = buf.offset_ptr(*off_r);
                let mut c_ptr = buf.offset_ptr(*off_c);
                let mut u_ptr = buf.offset_ptr(*off_u);
                let mut rho_ptr = buf.offset_ptr(*off_rho);
                let mut gamma_ptr = buf.offset_ptr(*off_gamma);
                let mut gain_grid_ptr = buf.offset_ptr(*off_gain_grid);
                let mut h_prev_ptr = buf.offset_ptr(*off_h_prev);

                let mut r_cur_ptr = scratch.r_cur_ptr;
                let mut c_cur_ptr = scratch.c_cur_ptr;
                let mut inv_r_ptr = scratch.inv_r_ptr;
                let mut inv_c_ptr = scratch.inv_c_ptr;
                let mut g2_blk_ptr = scratch.g2_blk_ptr;
                let mut c_blk_ptr = scratch.c_blk_ptr;
                let mut h_cur_ptr = scratch.h_cur_ptr;
                let mut r_blk_ptr = scratch.r_blk_ptr;
                let mut c_blk_mom_ptr = scratch.c_blk_mom_ptr;
                let mut gamma_tmp_ptr = scratch.gamma_tmp_ptr;
                let mut scalars_ptr = scratch.scalars_ptr;
                let mut nonfinite_ptr = scratch.nonfinite_ptr;

                let mut layer_e_ptr = self.scalars.layer_e.as_ptr();
                let mut layer_e_init_ptr = self.scalars.layer_e_init.as_ptr();
                let mut layer_gamma_bar_ptr = self.scalars.layer_gamma_bar.as_ptr();
                let mut layer_de_ptr = self.scalars.layer_de.as_ptr();
                let mut layer_dg_ptr = self.scalars.layer_dg.as_ptr();

                let mut nca_every = self.config.nca_every as i32;
                let mut beta2 = self.config.beta2;
                let mut eps = self.config.eps;
                let mut per_param_rms_clip = self.config.per_param_rms_clip;
                let mut rms_clip = self.config.rms_clip;
                let mut beta_u = self.config.beta_u;
                let mut beta_rho = self.config.beta_rho;
                let mut beta_e = self.config.beta_e;
                let mut alpha_sp = self.config.alpha_sp;
                let mut alpha_dep = self.config.alpha_dep;
                let mut nca_decay = self.config.nca_decay;
                let mut w_rho = self.config.w_rho;
                let mut w_u = self.config.w_u;
                let mut w_depth = self.config.w_depth;
                let mut hier_var_weight = self.config.hier_var_weight;
                let mut delta_max = self.config.delta_max;
                let mut gain_log_clamp = self.config.gain_log_clamp;

                // Pass 1: 17 args (SPEC.md §7.1 #1)
                let mut p1_args = [
                    arg_ptr(&mut g_ptr),
                    arg_ptr(&mut w_ptr),
                    arg_ptr(&mut r_cur_ptr),
                    arg_ptr(&mut c_cur_ptr),
                    arg_ptr(&mut g2_blk_ptr),
                    arg_ptr(&mut c_blk_ptr),
                    arg_ptr(&mut h_prev_ptr),
                    arg_ptr(&mut h_cur_ptr),
                    arg_ptr(&mut scalars_ptr),
                    arg_ptr(&mut nonfinite_ptr),
                    arg_ptr(&mut param_step_ptr),
                    arg_ptr(&mut slot),
                    arg_ptr(&mut m),
                    arg_ptr(&mut n),
                    arg_ptr(&mut nca_every),
                    arg_ptr(&mut param_seed),
                    arg_ptr(&mut inv_loss_scale),
                ];
                self.registry
                    .pass1_core(spec.dtype)
                    .launch(&self.driver, (br, bc, 1), stream, &mut p1_args)?;

                // Pass 2: 45 args (SPEC.md §7.1 #2)
                let mut p2_args = [
                    arg_ptr(&mut r_ptr),
                    arg_ptr(&mut c_ptr),
                    arg_ptr(&mut u_ptr),
                    arg_ptr(&mut rho_ptr),
                    arg_ptr(&mut gamma_ptr),
                    arg_ptr(&mut gain_grid_ptr),
                    arg_ptr(&mut h_prev_ptr),
                    arg_ptr(&mut r_cur_ptr),
                    arg_ptr(&mut c_cur_ptr),
                    arg_ptr(&mut inv_r_ptr),
                    arg_ptr(&mut inv_c_ptr),
                    arg_ptr(&mut g2_blk_ptr),
                    arg_ptr(&mut c_blk_ptr),
                    arg_ptr(&mut h_cur_ptr),
                    arg_ptr(&mut r_blk_ptr),
                    arg_ptr(&mut c_blk_mom_ptr),
                    arg_ptr(&mut gamma_tmp_ptr),
                    arg_ptr(&mut scalars_ptr),
                    arg_ptr(&mut nonfinite_ptr),
                    arg_ptr(&mut param_step_ptr),
                    arg_ptr(&mut layer_e_ptr),
                    arg_ptr(&mut layer_e_init_ptr),
                    arg_ptr(&mut layer_gamma_bar_ptr),
                    arg_ptr(&mut layer_de_ptr),
                    arg_ptr(&mut layer_dg_ptr),
                    arg_ptr(&mut slot),
                    arg_ptr(&mut m),
                    arg_ptr(&mut n),
                    arg_ptr(&mut nca_every),
                    arg_ptr(&mut beta2),
                    arg_ptr(&mut eps),
                    arg_ptr(&mut per_param_rms_clip),
                    arg_ptr(&mut rms_clip),
                    arg_ptr(&mut beta_u),
                    arg_ptr(&mut beta_rho),
                    arg_ptr(&mut beta_e),
                    arg_ptr(&mut alpha_sp),
                    arg_ptr(&mut alpha_dep),
                    arg_ptr(&mut nca_decay),
                    arg_ptr(&mut w_rho),
                    arg_ptr(&mut w_u),
                    arg_ptr(&mut w_depth),
                    arg_ptr(&mut hier_var_weight),
                    arg_ptr(&mut delta_max),
                    arg_ptr(&mut gain_log_clamp),
                ];
                self.registry
                    .pass2_core()
                    .launch(&self.driver, (1, 1, 1), stream, &mut p2_args)?;

                // Pass 3: 16 args (SPEC.md §7.1 #3)
                let mut p3_args = [
                    arg_ptr(&mut w_ptr),
                    arg_ptr(&mut g_ptr),
                    arg_ptr(&mut inv_r_ptr),
                    arg_ptr(&mut inv_c_ptr),
                    arg_ptr(&mut gain_grid_ptr),
                    arg_ptr(&mut scalars_ptr),
                    arg_ptr(&mut nonfinite_ptr),
                    arg_ptr(&mut param_step_ptr),
                    arg_ptr(&mut slot),
                    arg_ptr(&mut m),
                    arg_ptr(&mut n),
                    arg_ptr(&mut lr),
                    arg_ptr(&mut weight_decay),
                    arg_ptr(&mut inv_loss_scale),
                    arg_ptr(&mut param_seed),
                    arg_ptr(&mut config_seed),
                ];
                self.registry
                    .pass3_core(spec.dtype)
                    .launch(&self.driver, (br, bc, 1), stream, &mut p3_args)?;
            }
            GpuParamState::Embed2D { buf, off_r, off_c } => {
                let scratch = self.arena.prepare_step(spec.rows, spec.cols, stream)?;
                let br = spec.rows.div_ceil(BLOCK_M) as u32;
                let bc = spec.cols.div_ceil(BLOCK_N) as u32;

                let mut r_ptr = buf.offset_ptr(*off_r);
                let mut c_ptr = buf.offset_ptr(*off_c);
                let mut r_cur_ptr = scratch.r_cur_ptr;
                let mut c_cur_ptr = scratch.c_cur_ptr;
                let mut inv_r_ptr = scratch.inv_r_ptr;
                let mut inv_c_ptr = scratch.inv_c_ptr;
                let mut scalars_ptr = scratch.scalars_ptr;
                let mut nonfinite_ptr = scratch.nonfinite_ptr;

                let mut beta2 = self.config.beta2;
                let mut eps = self.config.eps;
                let mut per_param_rms_clip = self.config.per_param_rms_clip;
                let mut rms_clip = self.config.rms_clip;

                // Embed Pass 1: 8 args (SPEC.md §7.1 #4)
                let mut ep1_args = [
                    arg_ptr(&mut g_ptr),
                    arg_ptr(&mut r_cur_ptr),
                    arg_ptr(&mut c_cur_ptr),
                    arg_ptr(&mut scalars_ptr),
                    arg_ptr(&mut nonfinite_ptr),
                    arg_ptr(&mut m),
                    arg_ptr(&mut n),
                    arg_ptr(&mut inv_loss_scale),
                ];
                self.registry
                    .embed_pass1(spec.dtype)
                    .launch(&self.driver, (br, bc, 1), stream, &mut ep1_args)?;

                // Embed Pass 2: 16 args (SPEC.md §7.1 #5)
                let mut ep2_args = [
                    arg_ptr(&mut r_ptr),
                    arg_ptr(&mut c_ptr),
                    arg_ptr(&mut r_cur_ptr),
                    arg_ptr(&mut c_cur_ptr),
                    arg_ptr(&mut inv_r_ptr),
                    arg_ptr(&mut inv_c_ptr),
                    arg_ptr(&mut scalars_ptr),
                    arg_ptr(&mut nonfinite_ptr),
                    arg_ptr(&mut param_step_ptr),
                    arg_ptr(&mut slot),
                    arg_ptr(&mut m),
                    arg_ptr(&mut n),
                    arg_ptr(&mut beta2),
                    arg_ptr(&mut eps),
                    arg_ptr(&mut per_param_rms_clip),
                    arg_ptr(&mut rms_clip),
                ];
                self.registry
                    .embed_pass2()
                    .launch(&self.driver, (1, 1, 1), stream, &mut ep2_args)?;

                // Embed Apply: 15 args (SPEC.md §7.1 #6)
                let mut ep3_args = [
                    arg_ptr(&mut w_ptr),
                    arg_ptr(&mut g_ptr),
                    arg_ptr(&mut inv_r_ptr),
                    arg_ptr(&mut inv_c_ptr),
                    arg_ptr(&mut scalars_ptr),
                    arg_ptr(&mut nonfinite_ptr),
                    arg_ptr(&mut param_step_ptr),
                    arg_ptr(&mut slot),
                    arg_ptr(&mut m),
                    arg_ptr(&mut n),
                    arg_ptr(&mut lr),
                    arg_ptr(&mut weight_decay),
                    arg_ptr(&mut inv_loss_scale),
                    arg_ptr(&mut param_seed),
                    arg_ptr(&mut config_seed),
                ];
                self.registry
                    .embed_apply(spec.dtype)
                    .launch(&self.driver, (br, bc, 1), stream, &mut ep3_args)?;
            }
            GpuParamState::Vector1D { buf, off_m, off_v } => {
                let mut m_ptr = buf.offset_ptr(*off_m);
                let mut v_ptr = buf.offset_ptr(*off_v);
                let mut n_elems = spec.num_elems() as i32;
                let mut beta1 = self.config.beta1;
                let mut beta2 = self.config.beta2;
                let mut adam_eps = self.config.adam_eps;
                let mut per_param_rms_clip = self.config.per_param_rms_clip;

                // Vector1D single launch: 15 args (SPEC.md §7.1 #7)
                let mut v_args = [
                    arg_ptr(&mut w_ptr),
                    arg_ptr(&mut g_ptr),
                    arg_ptr(&mut m_ptr),
                    arg_ptr(&mut v_ptr),
                    arg_ptr(&mut param_step_ptr),
                    arg_ptr(&mut slot),
                    arg_ptr(&mut n_elems),
                    arg_ptr(&mut lr),
                    arg_ptr(&mut beta1),
                    arg_ptr(&mut beta2),
                    arg_ptr(&mut adam_eps),
                    arg_ptr(&mut per_param_rms_clip),
                    arg_ptr(&mut inv_loss_scale),
                    arg_ptr(&mut param_seed),
                    arg_ptr(&mut config_seed),
                ];
                self.registry
                    .adamw_1d(spec.dtype)
                    .launch(&self.driver, (1, 1, 1), stream, &mut v_args)?;
            }
        }

        Ok(())
    }

    /// Safe wrapper around [`Self::step_param_raw`] validating buffer sizes against the registered spec.
    pub fn step_param_bufs(
        &mut self,
        handle: ParamHandle,
        w_buf: &mut DeviceBuffer,
        g_buf: &DeviceBuffer,
        stream: HipStream,
    ) -> Result<(), SbnHipError> {
        let spec = self
            .specs
            .get(handle.slot())
            .ok_or(SbnHipError::InvalidHandle(handle.slot()))?;
        let expected = spec.tensor_bytes();
        if w_buf.len_bytes() < expected || g_buf.len_bytes() < expected {
            return Err(SbnHipError::InvalidArgument(format!(
                "buffer size too small for param `{}`: need {expected} bytes, got w={} g={}",
                spec.name,
                w_buf.len_bytes(),
                g_buf.len_bytes()
            )));
        }
        unsafe { self.step_param_raw(handle, w_buf.as_ptr(), g_buf.as_ptr(), stream) }
    }

    /// Stream parameter update onto `stream` and immediately release/recycle the owned gradient
    /// [`DeviceBuffer`] (using stream-ordered `hipFreeAsync` if allocated async, else `hipFree`).
    ///
    /// # Safety
    /// `w_ptr` must be a valid device allocation on this optimizer's HIP device holding at least
    /// `spec.tensor_bytes()` contiguous bytes.
    pub unsafe fn step_param_and_free(
        &mut self,
        handle: ParamHandle,
        w_ptr: *mut c_void,
        g_buf: DeviceBuffer,
        stream: HipStream,
    ) -> Result<(), SbnHipError> {
        let spec = self
            .specs
            .get(handle.slot())
            .ok_or(SbnHipError::InvalidHandle(handle.slot()))?;
        if g_buf.len_bytes() < spec.tensor_bytes() {
            return Err(SbnHipError::InvalidArgument(format!(
                "gradient buffer too small for `{}`: need {} bytes, got {}",
                spec.name,
                spec.tensor_bytes(),
                g_buf.len_bytes()
            )));
        }
        self.step_param_raw(handle, w_ptr, g_buf.as_ptr(), stream)?;
        g_buf.free_on_stream(stream)
    }

    /// Update the 1-step-lagged inter-layer 1D Neumann depth Laplacian across module chains on
    /// `stream` (ZERO host sync once topology is uploaded) and advance `global_step`.
    pub fn finalize_step(&mut self, stream: HipStream) -> Result<(), SbnHipError> {
        if self.depth_stencil_dirty {
            self.prepare_topology()?;
        }

        if let Some(stencil) = &self.depth_stencil {
            if stencil.num_entries > 0 {
                let mut slot_cur_ptr = stencil.slot_cur.as_ptr();
                let mut slot_prev_ptr = stencil.slot_prev.as_ptr();
                let mut slot_next_ptr = stencil.slot_next.as_ptr();
                let mut layer_e_ptr = self.scalars.layer_e.as_ptr();
                let mut layer_e_init_ptr = self.scalars.layer_e_init.as_ptr();
                let mut layer_gamma_bar_ptr = self.scalars.layer_gamma_bar.as_ptr();
                let mut layer_de_ptr = self.scalars.layer_de.as_ptr();
                let mut layer_dg_ptr = self.scalars.layer_dg.as_ptr();
                let mut num_entries = stencil.num_entries as i32;

                let grid_x = stencil.num_entries.div_ceil(256) as u32;
                let mut args = [
                    arg_ptr(&mut slot_cur_ptr),
                    arg_ptr(&mut slot_prev_ptr),
                    arg_ptr(&mut slot_next_ptr),
                    arg_ptr(&mut layer_e_ptr),
                    arg_ptr(&mut layer_e_init_ptr),
                    arg_ptr(&mut layer_gamma_bar_ptr),
                    arg_ptr(&mut layer_de_ptr),
                    arg_ptr(&mut layer_dg_ptr),
                    arg_ptr(&mut num_entries),
                ];
                unsafe {
                    self.registry.depth_laplacian().launch(
                        &self.driver,
                        (grid_x, 1, 1),
                        stream,
                        &mut args,
                    )?;
                }
            }
        }

        self.global_step += 1;
        Ok(())
    }

    // ---------- Diagnostic Readback Helpers (for parity testing & telemetry) ----------

    pub fn read_param_step(
        &self,
        handle: ParamHandle,
        stream: HipStream,
    ) -> Result<i32, SbnHipError> {
        let slot = handle.slot();
        if slot >= self.specs.len() {
            return Err(SbnHipError::InvalidHandle(slot));
        }
        self.driver.stream_synchronize(stream)?;
        let mut val = [0_i32; 1];
        self.scalars
            .param_step
            .copy_subrange_to_host(slot * 4, &mut val)?;
        Ok(val[0])
    }

    pub fn read_layer_scalars(
        &self,
        handle: ParamHandle,
        stream: HipStream,
    ) -> Result<LayerScalars, SbnHipError> {
        let slot = handle.slot();
        if slot >= self.specs.len() {
            return Err(SbnHipError::InvalidHandle(slot));
        }
        self.driver.stream_synchronize(stream)?;
        let mut e = [0.0_f32; 1];
        let mut e_init = [0_i32; 1];
        let mut gamma_bar = [0.0_f32; 1];
        let mut de = [0.0_f32; 1];
        let mut dg = [0.0_f32; 1];
        self.scalars.layer_e.copy_subrange_to_host(slot * 4, &mut e)?;
        self.scalars
            .layer_e_init
            .copy_subrange_to_host(slot * 4, &mut e_init)?;
        self.scalars
            .layer_gamma_bar
            .copy_subrange_to_host(slot * 4, &mut gamma_bar)?;
        self.scalars
            .layer_de
            .copy_subrange_to_host(slot * 4, &mut de)?;
        self.scalars
            .layer_dg
            .copy_subrange_to_host(slot * 4, &mut dg)?;
        Ok(LayerScalars {
            e: e[0],
            e_init: e_init[0],
            gamma_bar: gamma_bar[0],
            de: de[0],
            dg: dg[0],
        })
    }

    pub fn read_core2d_state(
        &self,
        handle: ParamHandle,
        stream: HipStream,
    ) -> Result<Core2DStateSnapshot, SbnHipError> {
        let slot = handle.slot();
        let spec = self
            .specs
            .get(slot)
            .ok_or(SbnHipError::InvalidHandle(slot))?;
        let GpuParamState::Core2D {
            buf,
            off_r,
            off_c,
            off_u,
            off_rho,
            off_gamma,
            off_gain_grid,
            off_h_prev,
        } = &self.states[slot]
        else {
            return Err(SbnHipError::InvalidArgument(format!(
                "param `{}` is {:?}, not Core2D",
                spec.name, spec.kind
            )));
        };

        self.driver.stream_synchronize(stream)?;
        let nb = spec.num_blocks();
        let mut r = vec![0.0_f32; spec.rows];
        let mut c = vec![0.0_f32; spec.cols];
        let mut u = vec![0.0_f32; nb];
        let mut rho = vec![0.0_f32; nb];
        let mut gamma = vec![0.0_f32; nb];
        let mut gain_grid = vec![0.0_f32; nb];
        let mut h_prev = vec![0.0_f32; nb * SKETCH_PROBES];

        buf.copy_subrange_to_host(*off_r, &mut r)?;
        buf.copy_subrange_to_host(*off_c, &mut c)?;
        buf.copy_subrange_to_host(*off_u, &mut u)?;
        buf.copy_subrange_to_host(*off_rho, &mut rho)?;
        buf.copy_subrange_to_host(*off_gamma, &mut gamma)?;
        buf.copy_subrange_to_host(*off_gain_grid, &mut gain_grid)?;
        buf.copy_subrange_to_host(*off_h_prev, &mut h_prev)?;

        let param_step = self.read_param_step(handle, stream)?;
        let ls = self.read_layer_scalars(handle, stream)?;

        Ok(Core2DStateSnapshot {
            r,
            c,
            u,
            rho,
            gamma,
            gain_grid,
            h_prev,
            param_step,
            layer_e: ls.e,
            layer_e_init: ls.e_init,
            layer_gamma_bar: ls.gamma_bar,
            layer_de: ls.de,
            layer_dg: ls.dg,
        })
    }

    pub fn read_embed2d_state(
        &self,
        handle: ParamHandle,
        stream: HipStream,
    ) -> Result<Embed2DStateSnapshot, SbnHipError> {
        let slot = handle.slot();
        let spec = self
            .specs
            .get(slot)
            .ok_or(SbnHipError::InvalidHandle(slot))?;
        let GpuParamState::Embed2D { buf, off_r, off_c } = &self.states[slot] else {
            return Err(SbnHipError::InvalidArgument(format!(
                "param `{}` is {:?}, not Embed2D",
                spec.name, spec.kind
            )));
        };

        self.driver.stream_synchronize(stream)?;
        let mut r = vec![0.0_f32; spec.rows];
        let mut c = vec![0.0_f32; spec.cols];
        buf.copy_subrange_to_host(*off_r, &mut r)?;
        buf.copy_subrange_to_host(*off_c, &mut c)?;
        let param_step = self.read_param_step(handle, stream)?;

        Ok(Embed2DStateSnapshot { r, c, param_step })
    }

    pub fn read_vector1d_state(
        &self,
        handle: ParamHandle,
        stream: HipStream,
    ) -> Result<Vector1DStateSnapshot, SbnHipError> {
        let slot = handle.slot();
        let spec = self
            .specs
            .get(slot)
            .ok_or(SbnHipError::InvalidHandle(slot))?;
        let GpuParamState::Vector1D { buf, off_m, off_v } = &self.states[slot] else {
            return Err(SbnHipError::InvalidArgument(format!(
                "param `{}` is {:?}, not Vector1D",
                spec.name, spec.kind
            )));
        };

        self.driver.stream_synchronize(stream)?;
        let n_elems = spec.num_elems();
        let mut m = vec![0.0_f32; n_elems];
        let mut v = vec![0.0_f32; n_elems];
        buf.copy_subrange_to_host(*off_m, &mut m)?;
        buf.copy_subrange_to_host(*off_v, &mut v)?;
        let param_step = self.read_param_step(handle, stream)?;

        Ok(Vector1DStateSnapshot { m, v, param_step })
    }
}
