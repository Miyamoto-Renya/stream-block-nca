//! C Foreign Function Interface (`libstream_block_nca.so`) for `StreamBlockNCA-Zero(k2)`.
//!
//! Exposes a clean, panic-safe C ABI matching `include/stream_block_nca.h`, supporting both
//! ROCm HIP GPU execution (`sbn-hip`) and pure-Rust CPU execution (`sbn-core`).

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

use sbn_core::{Config, ConfigError, CpuOptimizer, DType, ParamHandle, ParamKind};
use sbn_hip::{DeviceBuffer, HipDriver, HipMemcpyKind, SbnHipError, StreamBlockNca};

pub const SBN_OK: i32 = 0;
pub const SBN_ERR_NULL_PTR: i32 = -1;
pub const SBN_ERR_INVALID_CONFIG: i32 = -2;
pub const SBN_ERR_CFL_VIOLATION: i32 = -3;
pub const SBN_ERR_INVALID_HANDLE: i32 = -4;
pub const SBN_ERR_INVALID_ARG: i32 = -5;
pub const SBN_ERR_HIP: i32 = -6;
pub const SBN_ERR_MANIFEST: i32 = -7;
pub const SBN_ERR_UNSUPPORTED_ARCH: i32 = -8;
pub const SBN_ERR_INTERNAL: i32 = -99;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn clear_error() {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = CString::new("").unwrap();
    });
}

fn set_error(msg: impl AsRef<str>) {
    let clean = msg.as_ref().replace('\0', " ");
    let cs = CString::new(clean).unwrap_or_else(|_| CString::new("internal error").unwrap());
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cs;
    });
}

fn map_config_err(err: ConfigError) -> i32 {
    set_error(err.to_string());
    match err {
        ConfigError::CflViolation { .. } => SBN_ERR_CFL_VIOLATION,
        ConfigError::InvalidParam { .. } => SBN_ERR_INVALID_CONFIG,
    }
}

fn map_hip_err(err: SbnHipError) -> i32 {
    set_error(err.to_string());
    match err {
        SbnHipError::Config(ce) => match ce {
            ConfigError::CflViolation { .. } => SBN_ERR_CFL_VIOLATION,
            ConfigError::InvalidParam { .. } => SBN_ERR_INVALID_CONFIG,
        },
        SbnHipError::InvalidHandle(_) => SBN_ERR_INVALID_HANDLE,
        SbnHipError::InvalidArgument(_) => SBN_ERR_INVALID_ARG,
        SbnHipError::UnsupportedArch { .. } => SBN_ERR_UNSUPPORTED_ARCH,
        SbnHipError::ManifestNotFound(_)
        | SbnHipError::ManifestParse(_)
        | SbnHipError::KernelNotFound(_)
        | SbnHipError::KernelAbiMismatch { .. } => SBN_ERR_MANIFEST,
        SbnHipError::LibraryLoad(_)
        | SbnHipError::SymbolNotFound(_)
        | SbnHipError::Hip { .. }
        | SbnHipError::Io(_) => SBN_ERR_HIP,
    }
}

fn ffi_guard<F: FnOnce() -> i32>(f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => {
            set_error("panic across FFI boundary");
            SBN_ERR_INTERNAL
        }
    }
}

/// Exact C ABI layout of `struct SbnConfig` (96 bytes, no padding).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SbnConfig {
    pub lr: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub adam_eps: f32,
    pub per_param_rms_clip: f32,
    pub rms_clip: f32,
    pub loss_scale: f32,
    pub nca_every: u32,
    pub beta_u: f32,
    pub beta_rho: f32,
    pub beta_e: f32,
    pub alpha_sp: f32,
    pub alpha_dep: f32,
    pub nca_decay: f32,
    pub w_rho: f32,
    pub w_u: f32,
    pub w_depth: f32,
    pub hier_var_weight: f32,
    pub delta_max: f32,
    pub gain_log_clamp: f32,
    pub seed: u64,
}

impl From<&Config> for SbnConfig {
    fn from(c: &Config) -> Self {
        Self {
            lr: c.lr,
            weight_decay: c.weight_decay,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            adam_eps: c.adam_eps,
            per_param_rms_clip: c.per_param_rms_clip,
            rms_clip: c.rms_clip,
            loss_scale: c.loss_scale,
            nca_every: c.nca_every,
            beta_u: c.beta_u,
            beta_rho: c.beta_rho,
            beta_e: c.beta_e,
            alpha_sp: c.alpha_sp,
            alpha_dep: c.alpha_dep,
            nca_decay: c.nca_decay,
            w_rho: c.w_rho,
            w_u: c.w_u,
            w_depth: c.w_depth,
            hier_var_weight: c.hier_var_weight,
            delta_max: c.delta_max,
            gain_log_clamp: c.gain_log_clamp,
            seed: c.seed,
        }
    }
}

impl From<&SbnConfig> for Config {
    fn from(c: &SbnConfig) -> Self {
        Self {
            lr: c.lr,
            weight_decay: c.weight_decay,
            beta1: c.beta1,
            beta2: c.beta2,
            eps: c.eps,
            adam_eps: c.adam_eps,
            per_param_rms_clip: c.per_param_rms_clip,
            rms_clip: c.rms_clip,
            loss_scale: c.loss_scale,
            nca_every: c.nca_every,
            beta_u: c.beta_u,
            beta_rho: c.beta_rho,
            beta_e: c.beta_e,
            alpha_sp: c.alpha_sp,
            alpha_dep: c.alpha_dep,
            nca_decay: c.nca_decay,
            w_rho: c.w_rho,
            w_u: c.w_u,
            w_depth: c.w_depth,
            hier_var_weight: c.hier_var_weight,
            delta_max: c.delta_max,
            gain_log_clamp: c.gain_log_clamp,
            seed: c.seed,
        }
    }
}

enum Backend {
    Hip(StreamBlockNca),
    Cpu(CpuOptimizer),
}

/// Opaque FFI optimizer handle.
pub struct SbnOptimizer {
    backend: Backend,
}

unsafe fn opt_cstr_to_path(ptr: *const c_char) -> Result<Option<PathBuf>, i32> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = CStr::from_ptr(ptr).to_str().map_err(|_| {
        set_error("path argument is not valid UTF-8");
        SBN_ERR_INVALID_ARG
    })?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(PathBuf::from(s)))
    }
}

#[no_mangle]
pub extern "C" fn sbn_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn sbn_config_default(out: *mut SbnConfig) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            set_error("sbn_config_default: null `out` pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        *out = SbnConfig::from(&Config::default());
        SBN_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_create_hip(
    cfg: *const SbnConfig,
    device_id: i32,
    kernel_dir: *const c_char,
    hip_lib_path: *const c_char,
    out: *mut *mut SbnOptimizer,
) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            set_error("sbn_create_hip: null `out` pointer");
            return SBN_ERR_NULL_PTR;
        }
        *out = ptr::null_mut();
        clear_error();

        let rust_cfg = if cfg.is_null() {
            Config::default()
        } else {
            Config::from(&*cfg)
        };
        let kdir = match opt_cstr_to_path(kernel_dir) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let hlib = match opt_cstr_to_path(hip_lib_path) {
            Ok(v) => v,
            Err(rc) => return rc,
        };

        match StreamBlockNca::with_options(rust_cfg, device_id, kdir, hlib) {
            Ok(opt) => {
                let boxed = Box::new(SbnOptimizer {
                    backend: Backend::Hip(opt),
                });
                *out = Box::into_raw(boxed);
                SBN_OK
            }
            Err(err) => map_hip_err(err),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_create_cpu(
    cfg: *const SbnConfig,
    out: *mut *mut SbnOptimizer,
) -> i32 {
    ffi_guard(|| {
        if out.is_null() {
            set_error("sbn_create_cpu: null `out` pointer");
            return SBN_ERR_NULL_PTR;
        }
        *out = ptr::null_mut();
        clear_error();

        let rust_cfg = if cfg.is_null() {
            Config::default()
        } else {
            Config::from(&*cfg)
        };

        match CpuOptimizer::new(rust_cfg) {
            Ok(opt) => {
                let boxed = Box::new(SbnOptimizer {
                    backend: Backend::Cpu(opt),
                });
                *out = Box::into_raw(boxed);
                SBN_OK
            }
            Err(err) => map_config_err(err),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_destroy(opt: *mut SbnOptimizer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !opt.is_null() {
            drop(Box::from_raw(opt));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn sbn_register_param(
    opt: *mut SbnOptimizer,
    name: *const c_char,
    rows: usize,
    cols: usize,
    dtype: u32,
    out_handle: *mut u32,
) -> i32 {
    ffi_guard(|| {
        if opt.is_null() || name.is_null() || out_handle.is_null() {
            set_error("sbn_register_param: null pointer argument");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();

        let Ok(name_str) = CStr::from_ptr(name).to_str() else {
            set_error("sbn_register_param: parameter name is not valid UTF-8");
            return SBN_ERR_INVALID_ARG;
        };
        let Some(dt) = DType::from_u32(dtype) else {
            set_error(format!("sbn_register_param: invalid dtype code {dtype}"));
            return SBN_ERR_INVALID_ARG;
        };

        let opt = &mut *opt;
        match &mut opt.backend {
            Backend::Hip(hip) => match hip.register_param(name_str, rows, cols, dt) {
                Ok(h) => {
                    *out_handle = h.slot() as u32;
                    SBN_OK
                }
                Err(e) => map_hip_err(e),
            },
            Backend::Cpu(cpu) => match cpu.register_param(name_str, rows, cols, dt) {
                Ok(h) => {
                    *out_handle = h.slot() as u32;
                    SBN_OK
                }
                Err(e) => map_config_err(e),
            },
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_param_kind(
    opt: *const SbnOptimizer,
    handle: u32,
    out_kind: *mut u32,
) -> i32 {
    ffi_guard(|| {
        if opt.is_null() || out_kind.is_null() {
            set_error("sbn_param_kind: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let h = ParamHandle(handle as usize);
        match &(*opt).backend {
            Backend::Hip(hip) => match hip.param_spec(h) {
                Some(spec) => {
                    *out_kind = spec.kind as u32;
                    SBN_OK
                }
                None => {
                    set_error(format!("invalid handle {handle}"));
                    SBN_ERR_INVALID_HANDLE
                }
            },
            Backend::Cpu(cpu) => {
                if (handle as usize) >= cpu.num_params() {
                    set_error(format!("invalid handle {handle}"));
                    return SBN_ERR_INVALID_HANDLE;
                }
                *out_kind = cpu.param_spec(h).kind as u32;
                SBN_OK
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_param_count(opt: *const SbnOptimizer) -> usize {
    if opt.is_null() {
        return 0;
    }
    match &(*opt).backend {
        Backend::Hip(hip) => hip.param_count(),
        Backend::Cpu(cpu) => cpu.num_params(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sbn_state_memory_bytes(opt: *const SbnOptimizer) -> usize {
    if opt.is_null() {
        return 0;
    }
    match &(*opt).backend {
        Backend::Hip(hip) => hip.state_memory_bytes(),
        Backend::Cpu(cpu) => cpu.state_memory_bytes(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sbn_scratch_memory_bytes(opt: *const SbnOptimizer) -> usize {
    if opt.is_null() {
        return 0;
    }
    match &(*opt).backend {
        Backend::Hip(hip) => hip.scratch_memory_bytes(),
        Backend::Cpu(_) => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn sbn_global_step(opt: *const SbnOptimizer) -> u64 {
    if opt.is_null() {
        return 0;
    }
    match &(*opt).backend {
        Backend::Hip(hip) => hip.global_step(),
        Backend::Cpu(cpu) => cpu.global_step(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn sbn_set_lr(opt: *mut SbnOptimizer, lr: f32) -> i32 {
    ffi_guard(|| {
        if opt.is_null() {
            set_error("sbn_set_lr: null optimizer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        match &mut (*opt).backend {
            Backend::Hip(hip) => hip.set_lr(lr).map(|()| SBN_OK).unwrap_or_else(map_hip_err),
            Backend::Cpu(cpu) => cpu
                .set_lr(lr)
                .map(|()| SBN_OK)
                .unwrap_or_else(map_config_err),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_get_lr(opt: *const SbnOptimizer) -> f32 {
    if opt.is_null() {
        return 0.0;
    }
    match &(*opt).backend {
        Backend::Hip(hip) => hip.lr(),
        Backend::Cpu(cpu) => cpu.config().lr,
    }
}

#[no_mangle]
pub unsafe extern "C" fn sbn_set_loss_scale(opt: *mut SbnOptimizer, loss_scale: f32) -> i32 {
    ffi_guard(|| {
        if opt.is_null() {
            set_error("sbn_set_loss_scale: null optimizer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        match &mut (*opt).backend {
            Backend::Hip(hip) => hip
                .set_loss_scale(loss_scale)
                .map(|()| SBN_OK)
                .unwrap_or_else(map_hip_err),
            Backend::Cpu(cpu) => cpu
                .set_loss_scale(loss_scale)
                .map(|()| SBN_OK)
                .unwrap_or_else(map_config_err),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_get_loss_scale(opt: *const SbnOptimizer) -> f32 {
    if opt.is_null() {
        return 0.0;
    }
    match &(*opt).backend {
        Backend::Hip(hip) => hip.loss_scale(),
        Backend::Cpu(cpu) => cpu.config().loss_scale,
    }
}

#[no_mangle]
pub unsafe extern "C" fn sbn_device_arch(
    opt: *const SbnOptimizer,
    buf: *mut c_char,
    buf_len: usize,
) -> i32 {
    ffi_guard(|| {
        if opt.is_null() || buf.is_null() || buf_len == 0 {
            set_error("sbn_device_arch: null pointer or zero buffer length");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let arch = match &(*opt).backend {
            Backend::Hip(hip) => hip.device_arch(),
            Backend::Cpu(_) => "cpu",
        };
        let bytes = arch.as_bytes();
        let copy_len = bytes.len().min(buf_len - 1);
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, copy_len);
        *(buf as *mut u8).add(copy_len) = 0;
        SBN_OK
    })
}

unsafe fn cpu_step_raw_ptrs(
    cpu: &mut CpuOptimizer,
    handle: ParamHandle,
    w_ptr: *mut c_void,
    g_ptr: *const c_void,
) -> i32 {
    let slot = handle.slot();
    if slot >= cpu.num_params() {
        set_error(format!("invalid handle {slot}"));
        return SBN_ERR_INVALID_HANDLE;
    }
    let spec = cpu.param_spec(handle);
    let n_elems = spec.num_elems();
    let dtype = spec.dtype;
    match dtype {
        DType::Fp32 => {
            let w = std::slice::from_raw_parts_mut(w_ptr as *mut f32, n_elems);
            let g = std::slice::from_raw_parts(g_ptr as *const f32, n_elems);
            cpu.step_param_fp32(handle, w, g);
        }
        DType::Fp16 => {
            let w = std::slice::from_raw_parts_mut(w_ptr as *mut u16, n_elems);
            let g = std::slice::from_raw_parts(g_ptr as *const u16, n_elems);
            cpu.step_param_fp16(handle, w, g);
        }
        DType::Bf16 => {
            let w = std::slice::from_raw_parts_mut(w_ptr as *mut u16, n_elems);
            let g = std::slice::from_raw_parts(g_ptr as *const u16, n_elems);
            cpu.step_param_bf16(handle, w, g);
        }
    }
    SBN_OK
}

#[no_mangle]
pub unsafe extern "C" fn sbn_step_param(
    opt: *mut SbnOptimizer,
    handle: u32,
    w_ptr: *mut c_void,
    g_ptr: *const c_void,
    stream: *mut c_void,
) -> i32 {
    ffi_guard(|| {
        if opt.is_null() || w_ptr.is_null() || g_ptr.is_null() {
            set_error("sbn_step_param: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let h = ParamHandle(handle as usize);
        match &mut (*opt).backend {
            Backend::Hip(hip) => hip
                .step_param_raw(h, w_ptr, g_ptr, stream)
                .map(|()| SBN_OK)
                .unwrap_or_else(map_hip_err),
            Backend::Cpu(cpu) => cpu_step_raw_ptrs(cpu, h, w_ptr, g_ptr),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_step_param_and_free(
    opt: *mut SbnOptimizer,
    handle: u32,
    w_ptr: *mut c_void,
    g_dev_ptr: *mut c_void,
    stream: *mut c_void,
) -> i32 {
    ffi_guard(|| {
        if opt.is_null() || w_ptr.is_null() || g_dev_ptr.is_null() {
            set_error("sbn_step_param_and_free: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let h = ParamHandle(handle as usize);
        match &mut (*opt).backend {
            Backend::Hip(hip) => {
                if let Err(e) = hip.step_param_raw(h, w_ptr, g_dev_ptr, stream) {
                    return map_hip_err(e);
                }
                hip.driver()
                    .free(g_dev_ptr)
                    .map(|()| SBN_OK)
                    .unwrap_or_else(map_hip_err)
            }
            Backend::Cpu(_) => {
                set_error("sbn_step_param_and_free is only valid on the HIP backend");
                SBN_ERR_INVALID_ARG
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_step_param_host(
    opt: *mut SbnOptimizer,
    handle: u32,
    w_host_ptr: *mut c_void,
    g_host_ptr: *const c_void,
    stream: *mut c_void,
) -> i32 {
    ffi_guard(|| {
        if opt.is_null() || w_host_ptr.is_null() || g_host_ptr.is_null() {
            set_error("sbn_step_param_host: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let h = ParamHandle(handle as usize);
        match &mut (*opt).backend {
            Backend::Cpu(cpu) => cpu_step_raw_ptrs(cpu, h, w_host_ptr, g_host_ptr),
            Backend::Hip(hip) => {
                let Some(spec) = hip.param_spec(h) else {
                    set_error(format!("invalid handle {handle}"));
                    return SBN_ERR_INVALID_HANDLE;
                };
                let bytes = spec.tensor_bytes();
                let drv = Arc::clone(hip.driver());
                let w_dev = match DeviceBuffer::alloc(Arc::clone(&drv), bytes) {
                    Ok(b) => b,
                    Err(e) => return map_hip_err(e),
                };
                let g_dev = match DeviceBuffer::alloc(Arc::clone(&drv), bytes) {
                    Ok(b) => b,
                    Err(e) => return map_hip_err(e),
                };
                if let Err(e) = drv.memcpy(w_dev.as_ptr(), w_host_ptr, bytes, HipMemcpyKind::HostToDevice) {
                    return map_hip_err(e);
                }
                if let Err(e) = drv.memcpy(g_dev.as_ptr(), g_host_ptr, bytes, HipMemcpyKind::HostToDevice) {
                    return map_hip_err(e);
                }
                if let Err(e) = hip.step_param_raw(h, w_dev.as_ptr(), g_dev.as_ptr(), stream) {
                    return map_hip_err(e);
                }
                if let Err(e) = drv.stream_synchronize(stream) {
                    return map_hip_err(e);
                }
                if let Err(e) = drv.memcpy(w_host_ptr, w_dev.as_ptr(), bytes, HipMemcpyKind::DeviceToHost) {
                    return map_hip_err(e);
                }
                SBN_OK
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_finalize_step(opt: *mut SbnOptimizer, stream: *mut c_void) -> i32 {
    ffi_guard(|| {
        if opt.is_null() {
            set_error("sbn_finalize_step: null optimizer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        match &mut (*opt).backend {
            Backend::Hip(hip) => hip
                .finalize_step(stream)
                .map(|()| SBN_OK)
                .unwrap_or_else(map_hip_err),
            Backend::Cpu(cpu) => {
                cpu.finalize_step();
                SBN_OK
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_read_param_step(
    opt: *const SbnOptimizer,
    handle: u32,
    stream: *mut c_void,
    out_step: *mut i32,
) -> i32 {
    ffi_guard(|| {
        if opt.is_null() || out_step.is_null() {
            set_error("sbn_read_param_step: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let h = ParamHandle(handle as usize);
        match &(*opt).backend {
            Backend::Hip(hip) => match hip.read_param_step(h, stream) {
                Ok(v) => {
                    *out_step = v;
                    SBN_OK
                }
                Err(e) => map_hip_err(e),
            },
            Backend::Cpu(cpu) => {
                if (handle as usize) >= cpu.num_params() {
                    set_error(format!("invalid handle {handle}"));
                    return SBN_ERR_INVALID_HANDLE;
                }
                *out_step = cpu.param_step(h);
                SBN_OK
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_read_layer_scalars(
    opt: *const SbnOptimizer,
    handle: u32,
    stream: *mut c_void,
    out_e: *mut f32,
    out_e_init: *mut i32,
    out_gamma_bar: *mut f32,
    out_de: *mut f32,
    out_dg: *mut f32,
) -> i32 {
    ffi_guard(|| {
        if opt.is_null() {
            set_error("sbn_read_layer_scalars: null optimizer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let h = ParamHandle(handle as usize);
        match &(*opt).backend {
            Backend::Hip(hip) => match hip.read_layer_scalars(h, stream) {
                Ok(ls) => {
                    if !out_e.is_null() {
                        *out_e = ls.e;
                    }
                    if !out_e_init.is_null() {
                        *out_e_init = ls.e_init;
                    }
                    if !out_gamma_bar.is_null() {
                        *out_gamma_bar = ls.gamma_bar;
                    }
                    if !out_de.is_null() {
                        *out_de = ls.de;
                    }
                    if !out_dg.is_null() {
                        *out_dg = ls.dg;
                    }
                    SBN_OK
                }
                Err(e) => map_hip_err(e),
            },
            Backend::Cpu(cpu) => {
                if (handle as usize) >= cpu.num_params() {
                    set_error(format!("invalid handle {handle}"));
                    return SBN_ERR_INVALID_HANDLE;
                }
                if !out_e.is_null() {
                    *out_e = cpu.layer_e(h);
                }
                if !out_e_init.is_null() {
                    *out_e_init = if cpu.param_spec(h).kind == ParamKind::Core2D
                        && cpu.param_step(h) > 0
                    {
                        1
                    } else {
                        0
                    };
                }
                if !out_gamma_bar.is_null() {
                    *out_gamma_bar = cpu.layer_gamma_bar(h);
                }
                if !out_de.is_null() {
                    *out_de = cpu.layer_de(h);
                }
                if !out_dg.is_null() {
                    *out_dg = cpu.layer_dg(h);
                }
                SBN_OK
            }
        }
    })
}

// ---------- Thin HIP Memory, Stream & Event Helpers ----------

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_malloc(bytes: usize, out_ptr: *mut *mut c_void) -> i32 {
    ffi_guard(|| {
        if out_ptr.is_null() {
            set_error("sbn_hip_malloc: null `out_ptr`");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        match drv.malloc(bytes) {
            Ok(p) => {
                *out_ptr = p;
                SBN_OK
            }
            Err(e) => map_hip_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_free(ptr: *mut c_void) -> i32 {
    ffi_guard(|| {
        if ptr.is_null() {
            return SBN_OK;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.free(ptr).map(|()| SBN_OK).unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_memcpy_h2d(
    dst_dev: *mut c_void,
    src_host: *const c_void,
    bytes: usize,
) -> i32 {
    ffi_guard(|| {
        if bytes == 0 {
            return SBN_OK;
        }
        if dst_dev.is_null() || src_host.is_null() {
            set_error("sbn_hip_memcpy_h2d: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.memcpy(dst_dev, src_host, bytes, HipMemcpyKind::HostToDevice)
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_memcpy_d2h(
    dst_host: *mut c_void,
    src_dev: *const c_void,
    bytes: usize,
) -> i32 {
    ffi_guard(|| {
        if bytes == 0 {
            return SBN_OK;
        }
        if dst_host.is_null() || src_dev.is_null() {
            set_error("sbn_hip_memcpy_d2h: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.memcpy(dst_host, src_dev, bytes, HipMemcpyKind::DeviceToHost)
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_memset_zero(dst_dev: *mut c_void, bytes: usize) -> i32 {
    ffi_guard(|| {
        if bytes == 0 {
            return SBN_OK;
        }
        if dst_dev.is_null() {
            set_error("sbn_hip_memset_zero: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.memset(dst_dev, 0, bytes)
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_stream_create(out_stream: *mut *mut c_void) -> i32 {
    ffi_guard(|| {
        if out_stream.is_null() {
            set_error("sbn_hip_stream_create: null `out_stream`");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        match drv.stream_create() {
            Ok(s) => {
                *out_stream = s;
                SBN_OK
            }
            Err(e) => map_hip_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_stream_destroy(stream: *mut c_void) -> i32 {
    ffi_guard(|| {
        if stream.is_null() {
            return SBN_OK;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.stream_destroy(stream)
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_stream_sync(stream: *mut c_void) -> i32 {
    ffi_guard(|| {
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.stream_synchronize(stream)
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub extern "C" fn sbn_hip_device_sync() -> i32 {
    ffi_guard(|| {
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.device_synchronize()
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_mem_info(out_free: *mut usize, out_total: *mut usize) -> i32 {
    ffi_guard(|| {
        if out_free.is_null() || out_total.is_null() {
            set_error("sbn_hip_mem_info: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        match drv.mem_get_info() {
            Ok((free, total)) => {
                *out_free = free;
                *out_total = total;
                SBN_OK
            }
            Err(e) => map_hip_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_event_create(out_event: *mut *mut c_void) -> i32 {
    ffi_guard(|| {
        if out_event.is_null() {
            set_error("sbn_hip_event_create: null `out_event`");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        match drv.event_create() {
            Ok(ev) => {
                *out_event = ev;
                SBN_OK
            }
            Err(e) => map_hip_err(e),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_event_destroy(event: *mut c_void) -> i32 {
    ffi_guard(|| {
        if event.is_null() {
            return SBN_OK;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.event_destroy(event)
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_event_record(event: *mut c_void, stream: *mut c_void) -> i32 {
    ffi_guard(|| {
        if event.is_null() {
            set_error("sbn_hip_event_record: null event");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.event_record(event, stream)
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_event_sync(event: *mut c_void) -> i32 {
    ffi_guard(|| {
        if event.is_null() {
            set_error("sbn_hip_event_sync: null event");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        drv.event_synchronize(event)
            .map(|()| SBN_OK)
            .unwrap_or_else(map_hip_err)
    })
}

#[no_mangle]
pub unsafe extern "C" fn sbn_hip_event_elapsed_ms(
    start_event: *mut c_void,
    stop_event: *mut c_void,
    out_ms: *mut f32,
) -> i32 {
    ffi_guard(|| {
        if start_event.is_null() || stop_event.is_null() || out_ms.is_null() {
            set_error("sbn_hip_event_elapsed_ms: null pointer");
            return SBN_ERR_NULL_PTR;
        }
        clear_error();
        let drv = match HipDriver::load() {
            Ok(d) => d,
            Err(e) => return map_hip_err(e),
        };
        match drv.event_elapsed_time(start_event, stop_event) {
            Ok(ms) => {
                *out_ms = ms;
                SBN_OK
            }
            Err(e) => map_hip_err(e),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn config_c_layout_is_96_bytes_and_cfl_enforced() {
        assert_eq!(size_of::<SbnConfig>(), 96);
        unsafe {
            let mut cfg = std::mem::zeroed::<SbnConfig>();
            assert_eq!(sbn_config_default(&mut cfg), SBN_OK);
            cfg.alpha_sp = 0.4;
            cfg.alpha_dep = 0.2;
            let mut opt: *mut SbnOptimizer = ptr::null_mut();
            assert_eq!(sbn_create_cpu(&cfg, &mut opt), SBN_ERR_CFL_VIOLATION);
            assert!(opt.is_null());
            let err = CStr::from_ptr(sbn_last_error()).to_string_lossy();
            assert!(err.contains("CFL"), "unexpected error: {err}");
        }
    }

    #[test]
    fn ffi_hip_and_cpu_roundtrip() {
        unsafe {
            let mut cfg = std::mem::zeroed::<SbnConfig>();
            assert_eq!(sbn_config_default(&mut cfg), SBN_OK);
            cfg.lr = 1e-3;

            let mut hip_opt: *mut SbnOptimizer = ptr::null_mut();
            let mut cpu_opt: *mut SbnOptimizer = ptr::null_mut();
            assert_eq!(
                sbn_create_hip(&cfg, 0, ptr::null(), ptr::null(), &mut hip_opt),
                SBN_OK
            );
            assert_eq!(sbn_create_cpu(&cfg, &mut cpu_opt), SBN_OK);

            let name = CString::new("model.layers.0.mlp.proj.weight").unwrap();
            let mut h_hip = 0u32;
            let mut h_cpu = 0u32;
            assert_eq!(
                sbn_register_param(hip_opt, name.as_ptr(), 64, 64, 0, &mut h_hip),
                SBN_OK
            );
            assert_eq!(
                sbn_register_param(cpu_opt, name.as_ptr(), 64, 64, 0, &mut h_cpu),
                SBN_OK
            );
            assert_eq!(sbn_state_memory_bytes(hip_opt), sbn_state_memory_bytes(cpu_opt));

            let mut w_hip = vec![0.5_f32; 64 * 64];
            let mut w_cpu = w_hip.clone();
            let g = vec![0.01_f32; 64 * 64];

            assert_eq!(
                sbn_step_param_host(
                    hip_opt,
                    h_hip,
                    w_hip.as_mut_ptr() as *mut c_void,
                    g.as_ptr() as *const c_void,
                    ptr::null_mut()
                ),
                SBN_OK
            );
            assert_eq!(
                sbn_step_param(
                    cpu_opt,
                    h_cpu,
                    w_cpu.as_mut_ptr() as *mut c_void,
                    g.as_ptr() as *const c_void,
                    ptr::null_mut()
                ),
                SBN_OK
            );
            assert_eq!(sbn_finalize_step(hip_opt, ptr::null_mut()), SBN_OK);
            assert_eq!(sbn_finalize_step(cpu_opt, ptr::null_mut()), SBN_OK);

            let max_diff = w_hip
                .iter()
                .zip(w_cpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_diff < 1e-5, "FFI HIP vs CPU mismatch: {max_diff}");

            sbn_destroy(hip_opt);
            sbn_destroy(cpu_opt);
        }
    }
}
