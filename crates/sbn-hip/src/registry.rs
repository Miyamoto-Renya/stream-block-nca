//! AOT `.hsaco` kernel module registry loaded from `triton_kernels/compiled/manifest.json`.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sbn_core::DType;

use crate::driver::{HipDriver, HipFunction, HipModule, HipStream};
use crate::error::SbnHipError;
use crate::json::{parse_json, JsonValue};

/// Metadata and HIP handle for a single compiled AOT Triton kernel.
pub struct LoadedKernel {
    pub name: String,
    pub symbol: String,
    pub module: HipModule,
    pub function: HipFunction,
    pub block_x: u32,
    pub shared_mem_bytes: u32,
    pub block_m: u32,
    pub block_n: u32,
    pub expected_args: usize,
}

unsafe impl Send for LoadedKernel {}
unsafe impl Sync for LoadedKernel {}

impl LoadedKernel {
    #[inline]
    pub unsafe fn launch(
        &self,
        driver: &HipDriver,
        grid: (u32, u32, u32),
        stream: HipStream,
        params: &mut [*mut c_void],
    ) -> Result<(), SbnHipError> {
        debug_assert_eq!(params.len(), self.expected_args);
        driver.module_launch_kernel(
            self.function,
            grid,
            (self.block_x, 1, 1),
            self.shared_mem_bytes,
            stream,
            params,
        )
    }
}

/// Complete typed registry of all 18 `StreamBlockNCA-Zero(k2)` GPU kernels for the active arch.
pub struct KernelRegistry {
    driver: Arc<HipDriver>,
    arch: String,
    kernel_dir: PathBuf,
    // Core2D
    pass1_core_fp32: LoadedKernel,
    pass1_core_fp16: LoadedKernel,
    pass1_core_bf16: LoadedKernel,
    pass2_core: LoadedKernel,
    pass3_core_fp32: LoadedKernel,
    pass3_core_fp16: LoadedKernel,
    pass3_core_bf16: LoadedKernel,
    // Embed2D
    embed_pass1_fp32: LoadedKernel,
    embed_pass1_fp16: LoadedKernel,
    embed_pass1_bf16: LoadedKernel,
    embed_pass2: LoadedKernel,
    embed_apply_fp32: LoadedKernel,
    embed_apply_fp16: LoadedKernel,
    embed_apply_bf16: LoadedKernel,
    // Vector1D
    adamw_1d_fp32: LoadedKernel,
    adamw_1d_fp16: LoadedKernel,
    adamw_1d_bf16: LoadedKernel,
    // Depth Laplacian
    depth_laplacian: LoadedKernel,
}

unsafe impl Send for KernelRegistry {}
unsafe impl Sync for KernelRegistry {}

/// Search order per SPEC.md §8.
pub fn locate_kernel_dir(explicit: Option<&Path>) -> Result<PathBuf, SbnHipError> {
    let mut searched = Vec::new();
    let mut candidates = Vec::new();

    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    } else {
        if let Ok(env_dir) = std::env::var("SBN_KERNEL_DIR") {
            if !env_dir.is_empty() {
                candidates.push(PathBuf::from(env_dir));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                candidates.push(exe_dir.join("triton_kernels/compiled"));
                if let Some(parent) = exe_dir.parent() {
                    candidates.push(parent.join("triton_kernels/compiled"));
                    if let Some(gp) = parent.parent() {
                        candidates.push(gp.join("triton_kernels/compiled"));
                    }
                }
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("triton_kernels/compiled"));
        }
        candidates.push(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../triton_kernels/compiled"),
        );
    }

    for dir in candidates {
        let manifest = dir.join("manifest.json");
        searched.push(manifest.to_string_lossy().into_owned());
        if manifest.is_file() {
            return Ok(dir);
        }
    }
    Err(SbnHipError::ManifestNotFound(searched))
}

fn load_one_kernel(
    driver: &HipDriver,
    kernel_dir: &Path,
    arch_obj: &JsonValue,
    default_warp_size: u32,
    default_hidden_args: u32,
    kernel_name: &str,
    expected_args: usize,
) -> Result<LoadedKernel, SbnHipError> {
    let entry = arch_obj
        .get(kernel_name)
        .ok_or_else(|| SbnHipError::KernelNotFound(kernel_name.to_string()))?;

    let hsaco_rel = entry
        .get("hsaco")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            SbnHipError::ManifestParse(format!("kernel `{kernel_name}` missing string `hsaco`"))
        })?;
    let symbol = entry
        .get("symbol")
        .and_then(|v| v.as_str())
        .unwrap_or(kernel_name);
    let num_warps = entry
        .get("num_warps")
        .and_then(|v| v.as_u32())
        .ok_or_else(|| {
            SbnHipError::ManifestParse(format!("kernel `{kernel_name}` missing `num_warps`"))
        })?;
    let warp_size = entry
        .get("warp_size")
        .and_then(|v| v.as_u32())
        .unwrap_or(default_warp_size);
    let shared_mem_bytes = entry
        .get("shared_mem_bytes")
        .and_then(|v| v.as_u32())
        .unwrap_or(0);
    let block_m = entry
        .get("block_m")
        .and_then(|v| v.as_u32())
        .unwrap_or(64);
    let block_n = entry
        .get("block_n")
        .and_then(|v| v.as_u32())
        .unwrap_or(64);
    let hidden_args = entry
        .get("extra_hidden_args")
        .and_then(|v| v.as_u32())
        .unwrap_or(default_hidden_args);

    if hidden_args != 0 {
        return Err(SbnHipError::KernelAbiMismatch {
            kernel: kernel_name.to_string(),
            detail: format!("expected extra_hidden_args == 0, got {hidden_args}"),
        });
    }

    if let Some(args) = entry.get("args").and_then(|v| v.as_array()) {
        if args.len() != expected_args {
            return Err(SbnHipError::KernelAbiMismatch {
                kernel: kernel_name.to_string(),
                detail: format!(
                    "manifest declares {} args, SPEC.md requires {expected_args}",
                    args.len()
                ),
            });
        }
    }

    let hsaco_path = kernel_dir.join(hsaco_rel);
    let image = std::fs::read(&hsaco_path).map_err(|e| {
        SbnHipError::ManifestParse(format!(
            "failed to read `{}` for kernel `{kernel_name}`: {e}",
            hsaco_path.display()
        ))
    })?;

    let module = driver.module_load_data(&image)?;
    let function = match driver.module_get_function(module, symbol) {
        Ok(f) => f,
        Err(e) => {
            unsafe {
                let _ = driver.module_unload(module);
            }
            return Err(e);
        }
    };

    Ok(LoadedKernel {
        name: kernel_name.to_string(),
        symbol: symbol.to_string(),
        module,
        function,
        block_x: warp_size * num_warps,
        shared_mem_bytes,
        block_m,
        block_n,
        expected_args,
    })
}

impl KernelRegistry {
    /// Load all 18 AOT kernels matching `device_id`'s `gcnArchName`.
    pub fn load(
        driver: Arc<HipDriver>,
        device_id: i32,
        explicit_kernel_dir: Option<&Path>,
    ) -> Result<Self, SbnHipError> {
        let kernel_dir = locate_kernel_dir(explicit_kernel_dir)?;
        let manifest_path = kernel_dir.join("manifest.json");
        let manifest_text = std::fs::read_to_string(&manifest_path)?;
        let root = parse_json(&manifest_text).map_err(SbnHipError::ManifestParse)?;

        let schema_version = root
            .get("schema_version")
            .and_then(|v| v.as_u32())
            .ok_or_else(|| SbnHipError::ManifestParse("missing `schema_version`".to_string()))?;
        if schema_version != 1 {
            return Err(SbnHipError::ManifestParse(format!(
                "unsupported manifest schema_version {schema_version} (expected 1)"
            )));
        }

        let default_warp_size = root
            .get("warp_size")
            .and_then(|v| v.as_u32())
            .unwrap_or(32);
        let default_hidden_args = root
            .get("extra_hidden_args")
            .and_then(|v| v.as_u32())
            .unwrap_or(0);

        let archs = root
            .get("archs")
            .ok_or_else(|| SbnHipError::ManifestParse("missing `archs` object".to_string()))?;
        let available: Vec<String> = archs
            .as_object()
            .ok_or_else(|| SbnHipError::ManifestParse("`archs` is not an object".to_string()))?
            .iter()
            .map(|(k, _)| k.clone())
            .collect();

        let arch = driver.device_gcn_arch(device_id)?;
        let arch_obj = archs
            .get(&arch)
            .ok_or_else(|| SbnHipError::UnsupportedArch {
                arch: arch.clone(),
                available,
            })?;

        let mut loaded_modules: Vec<HipModule> = Vec::with_capacity(18);
        let mut load = |name: &str, expected_args: usize| -> Result<LoadedKernel, SbnHipError> {
            match load_one_kernel(
                &driver,
                &kernel_dir,
                arch_obj,
                default_warp_size,
                default_hidden_args,
                name,
                expected_args,
            ) {
                Ok(k) => {
                    loaded_modules.push(k.module);
                    Ok(k)
                }
                Err(e) => {
                    for m in loaded_modules.drain(..) {
                        unsafe {
                            let _ = driver.module_unload(m);
                        }
                    }
                    Err(e)
                }
            }
        };

        // Load all 18 SPEC.md §7.1 kernels with strict argument-count verification.
        let pass1_core_fp32 = load("sbn_pass1_stats_sketch_fp32", 17)?;
        let pass1_core_fp16 = load("sbn_pass1_stats_sketch_fp16", 17)?;
        let pass1_core_bf16 = load("sbn_pass1_stats_sketch_bf16", 17)?;
        let pass2_core = load("sbn_pass2_moments_nca", 45)?;
        let pass3_core_fp32 = load("sbn_pass3_apply_sr_fp32", 16)?;
        let pass3_core_fp16 = load("sbn_pass3_apply_sr_fp16", 16)?;
        let pass3_core_bf16 = load("sbn_pass3_apply_sr_bf16", 16)?;
        let embed_pass1_fp32 = load("sbn_embed_pass1_fp32", 8)?;
        let embed_pass1_fp16 = load("sbn_embed_pass1_fp16", 8)?;
        let embed_pass1_bf16 = load("sbn_embed_pass1_bf16", 8)?;
        let embed_pass2 = load("sbn_embed_pass2", 16)?;
        let embed_apply_fp32 = load("sbn_embed_apply_fp32", 15)?;
        let embed_apply_fp16 = load("sbn_embed_apply_fp16", 15)?;
        let embed_apply_bf16 = load("sbn_embed_apply_bf16", 15)?;
        let adamw_1d_fp32 = load("sbn_adamw_1d_fp32", 15)?;
        let adamw_1d_fp16 = load("sbn_adamw_1d_fp16", 15)?;
        let adamw_1d_bf16 = load("sbn_adamw_1d_bf16", 15)?;
        let depth_laplacian = load("sbn_depth_laplacian", 9)?;

        Ok(Self {
            driver,
            arch,
            kernel_dir,
            pass1_core_fp32,
            pass1_core_fp16,
            pass1_core_bf16,
            pass2_core,
            pass3_core_fp32,
            pass3_core_fp16,
            pass3_core_bf16,
            embed_pass1_fp32,
            embed_pass1_fp16,
            embed_pass1_bf16,
            embed_pass2,
            embed_apply_fp32,
            embed_apply_fp16,
            embed_apply_bf16,
            adamw_1d_fp32,
            adamw_1d_fp16,
            adamw_1d_bf16,
            depth_laplacian,
        })
    }

    pub fn arch(&self) -> &str {
        &self.arch
    }

    pub fn kernel_dir(&self) -> &Path {
        &self.kernel_dir
    }

    #[inline]
    pub fn pass1_core(&self, dtype: DType) -> &LoadedKernel {
        match dtype {
            DType::Fp32 => &self.pass1_core_fp32,
            DType::Fp16 => &self.pass1_core_fp16,
            DType::Bf16 => &self.pass1_core_bf16,
        }
    }

    #[inline]
    pub fn pass2_core(&self) -> &LoadedKernel {
        &self.pass2_core
    }

    #[inline]
    pub fn pass3_core(&self, dtype: DType) -> &LoadedKernel {
        match dtype {
            DType::Fp32 => &self.pass3_core_fp32,
            DType::Fp16 => &self.pass3_core_fp16,
            DType::Bf16 => &self.pass3_core_bf16,
        }
    }

    #[inline]
    pub fn embed_pass1(&self, dtype: DType) -> &LoadedKernel {
        match dtype {
            DType::Fp32 => &self.embed_pass1_fp32,
            DType::Fp16 => &self.embed_pass1_fp16,
            DType::Bf16 => &self.embed_pass1_bf16,
        }
    }

    #[inline]
    pub fn embed_pass2(&self) -> &LoadedKernel {
        &self.embed_pass2
    }

    #[inline]
    pub fn embed_apply(&self, dtype: DType) -> &LoadedKernel {
        match dtype {
            DType::Fp32 => &self.embed_apply_fp32,
            DType::Fp16 => &self.embed_apply_fp16,
            DType::Bf16 => &self.embed_apply_bf16,
        }
    }

    #[inline]
    pub fn adamw_1d(&self, dtype: DType) -> &LoadedKernel {
        match dtype {
            DType::Fp32 => &self.adamw_1d_fp32,
            DType::Fp16 => &self.adamw_1d_fp16,
            DType::Bf16 => &self.adamw_1d_bf16,
        }
    }

    #[inline]
    pub fn depth_laplacian(&self) -> &LoadedKernel {
        &self.depth_laplacian
    }
}

impl Drop for KernelRegistry {
    fn drop(&mut self) {
        let modules = [
            self.pass1_core_fp32.module,
            self.pass1_core_fp16.module,
            self.pass1_core_bf16.module,
            self.pass2_core.module,
            self.pass3_core_fp32.module,
            self.pass3_core_fp16.module,
            self.pass3_core_bf16.module,
            self.embed_pass1_fp32.module,
            self.embed_pass1_fp16.module,
            self.embed_pass1_bf16.module,
            self.embed_pass2.module,
            self.embed_apply_fp32.module,
            self.embed_apply_fp16.module,
            self.embed_apply_bf16.module,
            self.adamw_1d_fp32.module,
            self.adamw_1d_fp16.module,
            self.adamw_1d_bf16.module,
            self.depth_laplacian.module,
        ];
        for m in modules {
            unsafe {
                let _ = self.driver.module_unload(m);
            }
        }
    }
}
