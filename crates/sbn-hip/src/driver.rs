//! Zero-external-dependency dynamic loader for AMD ROCm HIP (`libamdhip64.so`).

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, OnceLock};

use crate::error::SbnHipError;

pub type HipErrorT = c_int;
pub type HipDeviceT = c_int;
pub type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;

pub const HIP_SUCCESS: HipErrorT = 0;
pub const HIP_STREAM_DEFAULT: HipStream = ptr::null_mut();

/// Matches ROCm `enum hipMemcpyKind` in `hip/driver_types.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HipMemcpyKind {
    HostToHost = 0,
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
    Default = 4,
}

// Linux libdl constants (glibc x86_64/aarch64)
const RTLD_LAZY: c_int = 0x00001;
const RTLD_NOLOAD: c_int = 0x00004;
const RTLD_LOCAL: c_int = 0x00000;

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type FnHipInit = unsafe extern "C" fn(c_uint) -> HipErrorT;
type FnHipDeviceGet = unsafe extern "C" fn(*mut HipDeviceT, c_int) -> HipErrorT;
type FnHipSetDevice = unsafe extern "C" fn(c_int) -> HipErrorT;
type FnHipGetDevice = unsafe extern "C" fn(*mut c_int) -> HipErrorT;
type FnHipDeviceSynchronize = unsafe extern "C" fn() -> HipErrorT;
type FnHipMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> HipErrorT;
type FnHipFree = unsafe extern "C" fn(*mut c_void) -> HipErrorT;
type FnHipMallocAsync = unsafe extern "C" fn(*mut *mut c_void, usize, HipStream) -> HipErrorT;
type FnHipFreeAsync = unsafe extern "C" fn(*mut c_void, HipStream) -> HipErrorT;
type FnHipMemset = unsafe extern "C" fn(*mut c_void, c_int, usize) -> HipErrorT;
type FnHipMemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> HipErrorT;
type FnHipMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipErrorT;
type FnHipMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> HipErrorT;
type FnHipMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> HipErrorT;
type FnHipStreamCreate = unsafe extern "C" fn(*mut HipStream) -> HipErrorT;
type FnHipStreamDestroy = unsafe extern "C" fn(HipStream) -> HipErrorT;
type FnHipStreamSynchronize = unsafe extern "C" fn(HipStream) -> HipErrorT;
type FnHipEventCreate = unsafe extern "C" fn(*mut HipEvent) -> HipErrorT;
type FnHipEventDestroy = unsafe extern "C" fn(HipEvent) -> HipErrorT;
type FnHipEventRecord = unsafe extern "C" fn(HipEvent, HipStream) -> HipErrorT;
type FnHipEventSynchronize = unsafe extern "C" fn(HipEvent) -> HipErrorT;
type FnHipEventElapsedTime = unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> HipErrorT;
type FnHipModuleLoadData = unsafe extern "C" fn(*mut HipModule, *const c_void) -> HipErrorT;
type FnHipModuleUnload = unsafe extern "C" fn(HipModule) -> HipErrorT;
type FnHipModuleGetFunction =
    unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipErrorT;
type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    HipFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    HipStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipErrorT;
type FnHipGetErrorString = unsafe extern "C" fn(HipErrorT) -> *const c_char;
type FnHipGetDeviceProperties = unsafe extern "C" fn(*mut c_void, c_int) -> HipErrorT;
type FnHipDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, HipDeviceT) -> HipErrorT;

/// Dynamically loaded ROCm HIP runtime symbol table.
///
/// The underlying `dlopen` handle is intentionally never `dlclose`d because ROCm CLR/HSA
/// registers process-lifetime threads and destructors inside `libamdhip64.so`.
pub struct HipDriver {
    lib_path: String,
    hip_init: FnHipInit,
    hip_device_get: FnHipDeviceGet,
    hip_set_device: FnHipSetDevice,
    hip_get_device: FnHipGetDevice,
    hip_device_synchronize: FnHipDeviceSynchronize,
    hip_malloc: FnHipMalloc,
    hip_free: FnHipFree,
    hip_malloc_async: Option<FnHipMallocAsync>,
    hip_free_async: Option<FnHipFreeAsync>,
    hip_memset: FnHipMemset,
    hip_memset_async: FnHipMemsetAsync,
    hip_memcpy: FnHipMemcpy,
    hip_memcpy_async: FnHipMemcpyAsync,
    hip_mem_get_info: FnHipMemGetInfo,
    hip_stream_create: FnHipStreamCreate,
    hip_stream_destroy: FnHipStreamDestroy,
    hip_stream_synchronize: FnHipStreamSynchronize,
    hip_event_create: FnHipEventCreate,
    hip_event_destroy: FnHipEventDestroy,
    hip_event_record: FnHipEventRecord,
    hip_event_synchronize: FnHipEventSynchronize,
    hip_event_elapsed_time: FnHipEventElapsedTime,
    hip_module_load_data: FnHipModuleLoadData,
    hip_module_unload: FnHipModuleUnload,
    hip_module_get_function: FnHipModuleGetFunction,
    hip_module_launch_kernel: FnHipModuleLaunchKernel,
    hip_get_error_string: FnHipGetErrorString,
    hip_get_device_properties_r0600: Option<FnHipGetDeviceProperties>,
    hip_get_device_properties_r0000: Option<FnHipGetDeviceProperties>,
    hip_device_get_name: Option<FnHipDeviceGetName>,
}

// All fields are immutable C function pointers + String; HIP runtime API is thread-safe.
unsafe impl Send for HipDriver {}
unsafe impl Sync for HipDriver {}

static DEFAULT_DRIVER: OnceLock<Arc<HipDriver>> = OnceLock::new();

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T, SbnHipError> {
    let cname = CString::new(name)
        .map_err(|_| SbnHipError::SymbolNotFound(format!("invalid symbol name `{name}`")))?;
    let _ = dlerror();
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        let err = dlerror();
        let detail = if err.is_null() {
            name.to_string()
        } else {
            format!("{name} ({})", CStr::from_ptr(err).to_string_lossy())
        };
        return Err(SbnHipError::SymbolNotFound(detail));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

unsafe fn load_opt_sym<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let _ = dlerror();
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

fn candidate_hip_paths(explicit: Option<&Path>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(p) = explicit {
        out.push(p.to_string_lossy().into_owned());
        return out;
    }
    if let Ok(env_path) = std::env::var("SBN_HIP_LIB") {
        if !env_path.is_empty() {
            out.push(env_path);
        }
    }
    out.push("/opt/rocm/core-10.1/lib/libamdhip64.so".to_string());
    out.push("/opt/rocm/lib/libamdhip64.so".to_string());
    out.push("libamdhip64.so".to_string());
    if let Ok(conda) = std::env::var("CONDA_PREFIX") {
        for py in ["python3.12", "python3.11", "python3.10", "python3.13"] {
            let p = PathBuf::from(&conda)
                .join("lib")
                .join(py)
                .join("site-packages/triton/backends/amd/lib/libamdhip64.so");
            if p.exists() {
                out.push(p.to_string_lossy().into_owned());
            }
        }
    }
    out.push(
        "/home/renya/.miniconda3/envs/bench_env/lib/python3.12/site-packages/triton/backends/amd/lib/libamdhip64.so"
            .to_string(),
    );
    out
}

fn open_hip_library(explicit: Option<&Path>) -> Result<(*mut c_void, String), SbnHipError> {
    unsafe {
        // If no explicit override is set, prefer an already-mmapped libamdhip64.so in this process.
        if explicit.is_none() && std::env::var("SBN_HIP_LIB").map(|v| v.is_empty()).unwrap_or(true) {
            let cname = CString::new("libamdhip64.so").unwrap();
            let h = dlopen(cname.as_ptr(), RTLD_LAZY | RTLD_NOLOAD);
            if !h.is_null() {
                return Ok((h, "libamdhip64.so (already loaded)".to_string()));
            }
        }

        let candidates = candidate_hip_paths(explicit);
        let mut errors = Vec::new();
        for path in &candidates {
            let Ok(cname) = CString::new(path.as_str()) else {
                continue;
            };
            let _ = dlerror();
            let h = dlopen(cname.as_ptr(), RTLD_LAZY | RTLD_LOCAL);
            if !h.is_null() {
                return Ok((h, path.clone()));
            }
            let err = dlerror();
            let reason = if err.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(err).to_string_lossy().into_owned()
            };
            errors.push(format!("{path}: {reason}"));
        }
        Err(SbnHipError::LibraryLoad(format!(
            "failed to load libamdhip64.so; attempted: {}",
            errors.join("; ")
        )))
    }
}

impl HipDriver {
    /// Load (or reuse cached) default ROCm HIP driver library and call `hipInit(0)`.
    pub fn load() -> Result<Arc<Self>, SbnHipError> {
        if let Some(drv) = DEFAULT_DRIVER.get() {
            return Ok(Arc::clone(drv));
        }
        let drv = Arc::new(Self::load_uncached(None)?);
        let _ = DEFAULT_DRIVER.set(Arc::clone(&drv));
        Ok(DEFAULT_DRIVER.get().map(Arc::clone).unwrap_or(drv))
    }

    /// Load ROCm HIP driver from an explicit path (or default search if `None`).
    pub fn load_with_path(path: Option<&Path>) -> Result<Arc<Self>, SbnHipError> {
        match path {
            None => Self::load(),
            Some(p) => Ok(Arc::new(Self::load_uncached(Some(p))?)),
        }
    }

    fn load_uncached(explicit: Option<&Path>) -> Result<Self, SbnHipError> {
        let (handle, lib_path) = open_hip_library(explicit)?;
        let drv = unsafe {
            Self {
                lib_path,
                hip_init: load_sym(handle, "hipInit")?,
                hip_device_get: load_sym(handle, "hipDeviceGet")?,
                hip_set_device: load_sym(handle, "hipSetDevice")?,
                hip_get_device: load_sym(handle, "hipGetDevice")?,
                hip_device_synchronize: load_sym(handle, "hipDeviceSynchronize")?,
                hip_malloc: load_sym(handle, "hipMalloc")?,
                hip_free: load_sym(handle, "hipFree")?,
                hip_malloc_async: load_opt_sym(handle, "hipMallocAsync"),
                hip_free_async: load_opt_sym(handle, "hipFreeAsync"),
                hip_memset: load_sym(handle, "hipMemset")?,
                hip_memset_async: load_sym(handle, "hipMemsetAsync")?,
                hip_memcpy: load_sym(handle, "hipMemcpy")?,
                hip_memcpy_async: load_sym(handle, "hipMemcpyAsync")?,
                hip_mem_get_info: load_sym(handle, "hipMemGetInfo")?,
                hip_stream_create: load_sym(handle, "hipStreamCreate")?,
                hip_stream_destroy: load_sym(handle, "hipStreamDestroy")?,
                hip_stream_synchronize: load_sym(handle, "hipStreamSynchronize")?,
                hip_event_create: load_sym(handle, "hipEventCreate")?,
                hip_event_destroy: load_sym(handle, "hipEventDestroy")?,
                hip_event_record: load_sym(handle, "hipEventRecord")?,
                hip_event_synchronize: load_sym(handle, "hipEventSynchronize")?,
                hip_event_elapsed_time: load_sym(handle, "hipEventElapsedTime")?,
                hip_module_load_data: load_sym(handle, "hipModuleLoadData")?,
                hip_module_unload: load_sym(handle, "hipModuleUnload")?,
                hip_module_get_function: load_sym(handle, "hipModuleGetFunction")?,
                hip_module_launch_kernel: load_sym(handle, "hipModuleLaunchKernel")?,
                hip_get_error_string: load_sym(handle, "hipGetErrorString")?,
                hip_get_device_properties_r0600: load_opt_sym(
                    handle,
                    "hipGetDevicePropertiesR0600",
                ),
                hip_get_device_properties_r0000: load_opt_sym(
                    handle,
                    "hipGetDevicePropertiesR0000",
                ),
                hip_device_get_name: load_opt_sym(handle, "hipDeviceGetName"),
            }
        };
        drv.init()?;
        Ok(drv)
    }

    pub fn lib_path(&self) -> &str {
        &self.lib_path
    }

    #[inline]
    pub fn error_string(&self, code: HipErrorT) -> String {
        unsafe {
            let p = (self.hip_get_error_string)(code);
            if p.is_null() {
                format!("HIP error code {code}")
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    #[inline]
    pub fn check(&self, api: &'static str, code: HipErrorT) -> Result<(), SbnHipError> {
        if code == HIP_SUCCESS {
            Ok(())
        } else {
            Err(SbnHipError::Hip {
                api,
                code,
                message: self.error_string(code),
            })
        }
    }

    pub fn init(&self) -> Result<(), SbnHipError> {
        let rc = unsafe { (self.hip_init)(0) };
        self.check("hipInit", rc)
    }

    pub fn device_get(&self, ordinal: i32) -> Result<HipDeviceT, SbnHipError> {
        let mut dev: HipDeviceT = 0;
        let rc = unsafe { (self.hip_device_get)(&mut dev, ordinal) };
        self.check("hipDeviceGet", rc)?;
        Ok(dev)
    }

    pub fn set_device(&self, device_id: i32) -> Result<(), SbnHipError> {
        let rc = unsafe { (self.hip_set_device)(device_id) };
        self.check("hipSetDevice", rc)
    }

    pub fn get_device(&self) -> Result<i32, SbnHipError> {
        let mut dev: c_int = 0;
        let rc = unsafe { (self.hip_get_device)(&mut dev) };
        self.check("hipGetDevice", rc)?;
        Ok(dev)
    }

    pub fn device_synchronize(&self) -> Result<(), SbnHipError> {
        let rc = unsafe { (self.hip_device_synchronize)() };
        self.check("hipDeviceSynchronize", rc)
    }

    pub fn device_name(&self, device_id: i32) -> Result<String, SbnHipError> {
        if let Some(f) = self.hip_device_get_name {
            let dev = self.device_get(device_id)?;
            let mut buf = [0u8; 256];
            let rc = unsafe { f(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev) };
            self.check("hipDeviceGetName", rc)?;
            let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            return Ok(String::from_utf8_lossy(&buf[..nul]).into_owned());
        }
        Ok(format!("HIP device {device_id}"))
    }

    /// Queries the active ROCm `gcnArchName` for `device_id` and strips `:sramecc...` / `:xnack...`
    /// feature tags (e.g. `gfx1030:sramecc-:xnack-` -> `gfx1030`).
    pub fn device_gcn_arch(&self, device_id: i32) -> Result<String, SbnHipError> {
        // Verified offsets on ROCm HIP headers & runtime:
        // - hipDeviceProp_tR0600::gcnArchName is at byte offset 1160 (256-byte C string).
        // - hipDeviceProp_tR0000::gcnArchName is at byte offset 396 (256-byte C string).
        const R0600_OFFSET: usize = 1160;
        const R0000_OFFSET: usize = 396;

        fn extract_cstr_at(buf: &[u8], offset: usize) -> Option<String> {
            let slice = buf.get(offset..offset + 256)?;
            let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            let raw = std::str::from_utf8(&slice[..nul]).ok()?;
            if raw.starts_with("gfx") {
                Some(raw.split(':').next().unwrap_or(raw).to_string())
            } else {
                None
            }
        }

        fn scan_for_gfx(buf: &[u8]) -> Option<String> {
            for i in 0..buf.len().saturating_sub(4) {
                if &buf[i..i + 3] == b"gfx" && buf[i + 3].is_ascii_digit() {
                    let tail = &buf[i..buf.len().min(i + 256)];
                    let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                    if let Ok(raw) = std::str::from_utf8(&tail[..nul]) {
                        return Some(raw.split(':').next().unwrap_or(raw).to_string());
                    }
                }
            }
            None
        }

        let mut buf = vec![0u8; 4096];
        if let Some(f) = self.hip_get_device_properties_r0600 {
            let rc = unsafe { f(buf.as_mut_ptr() as *mut c_void, device_id) };
            self.check("hipGetDevicePropertiesR0600", rc)?;
            if let Some(arch) = extract_cstr_at(&buf, R0600_OFFSET).or_else(|| scan_for_gfx(&buf)) {
                return Ok(arch);
            }
        }
        if let Some(f) = self.hip_get_device_properties_r0000 {
            buf.fill(0);
            let rc = unsafe { f(buf.as_mut_ptr() as *mut c_void, device_id) };
            self.check("hipGetDevicePropertiesR0000", rc)?;
            if let Some(arch) = extract_cstr_at(&buf, R0000_OFFSET).or_else(|| scan_for_gfx(&buf)) {
                return Ok(arch);
            }
        }
        Err(SbnHipError::InvalidArgument(format!(
            "failed to query gcnArchName for HIP device {device_id}"
        )))
    }

    pub fn malloc(&self, bytes: usize) -> Result<*mut c_void, SbnHipError> {
        if bytes == 0 {
            return Ok(ptr::null_mut());
        }
        let mut ptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.hip_malloc)(&mut ptr, bytes) };
        self.check("hipMalloc", rc)?;
        Ok(ptr)
    }

    pub unsafe fn free(&self, ptr: *mut c_void) -> Result<(), SbnHipError> {
        if ptr.is_null() {
            return Ok(());
        }
        let rc = (self.hip_free)(ptr);
        self.check("hipFree", rc)
    }

    pub fn supports_async_alloc(&self) -> bool {
        self.hip_malloc_async.is_some() && self.hip_free_async.is_some()
    }

    pub fn malloc_async(&self, bytes: usize, stream: HipStream) -> Result<(*mut c_void, bool), SbnHipError> {
        if bytes == 0 {
            return Ok((ptr::null_mut(), false));
        }
        if let Some(f) = self.hip_malloc_async {
            let mut ptr: *mut c_void = ptr::null_mut();
            let rc = unsafe { f(&mut ptr, bytes, stream) };
            if rc == HIP_SUCCESS {
                return Ok((ptr, true));
            }
        }
        Ok((self.malloc(bytes)?, false))
    }

    pub unsafe fn free_async(&self, ptr: *mut c_void, stream: HipStream) -> Result<(), SbnHipError> {
        if ptr.is_null() {
            return Ok(());
        }
        if let Some(f) = self.hip_free_async {
            let rc = f(ptr, stream);
            return self.check("hipFreeAsync", rc);
        }
        self.free(ptr)
    }

    pub unsafe fn memset(&self, dst: *mut c_void, value: i32, bytes: usize) -> Result<(), SbnHipError> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = (self.hip_memset)(dst, value, bytes);
        self.check("hipMemset", rc)
    }

    #[inline]
    pub unsafe fn memset_async(
        &self,
        dst: *mut c_void,
        value: i32,
        bytes: usize,
        stream: HipStream,
    ) -> Result<(), SbnHipError> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = (self.hip_memset_async)(dst, value, bytes, stream);
        self.check("hipMemsetAsync", rc)
    }

    pub unsafe fn memcpy(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: HipMemcpyKind,
    ) -> Result<(), SbnHipError> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = (self.hip_memcpy)(dst, src, bytes, kind as c_int);
        self.check("hipMemcpy", rc)
    }

    #[inline]
    pub unsafe fn memcpy_async(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: HipMemcpyKind,
        stream: HipStream,
    ) -> Result<(), SbnHipError> {
        if bytes == 0 {
            return Ok(());
        }
        let rc = (self.hip_memcpy_async)(dst, src, bytes, kind as c_int, stream);
        self.check("hipMemcpyAsync", rc)
    }

    pub fn mem_get_info(&self) -> Result<(usize, usize), SbnHipError> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        let rc = unsafe { (self.hip_mem_get_info)(&mut free, &mut total) };
        self.check("hipMemGetInfo", rc)?;
        Ok((free, total))
    }

    pub fn stream_create(&self) -> Result<HipStream, SbnHipError> {
        let mut stream: HipStream = ptr::null_mut();
        let rc = unsafe { (self.hip_stream_create)(&mut stream) };
        self.check("hipStreamCreate", rc)?;
        Ok(stream)
    }

    pub unsafe fn stream_destroy(&self, stream: HipStream) -> Result<(), SbnHipError> {
        if stream.is_null() {
            return Ok(());
        }
        let rc = (self.hip_stream_destroy)(stream);
        self.check("hipStreamDestroy", rc)
    }

    pub fn stream_synchronize(&self, stream: HipStream) -> Result<(), SbnHipError> {
        let rc = unsafe { (self.hip_stream_synchronize)(stream) };
        self.check("hipStreamSynchronize", rc)
    }

    pub fn event_create(&self) -> Result<HipEvent, SbnHipError> {
        let mut ev: HipEvent = ptr::null_mut();
        let rc = unsafe { (self.hip_event_create)(&mut ev) };
        self.check("hipEventCreate", rc)?;
        Ok(ev)
    }

    pub unsafe fn event_destroy(&self, event: HipEvent) -> Result<(), SbnHipError> {
        if event.is_null() {
            return Ok(());
        }
        let rc = (self.hip_event_destroy)(event);
        self.check("hipEventDestroy", rc)
    }

    pub fn event_record(&self, event: HipEvent, stream: HipStream) -> Result<(), SbnHipError> {
        let rc = unsafe { (self.hip_event_record)(event, stream) };
        self.check("hipEventRecord", rc)
    }

    pub fn event_synchronize(&self, event: HipEvent) -> Result<(), SbnHipError> {
        let rc = unsafe { (self.hip_event_synchronize)(event) };
        self.check("hipEventSynchronize", rc)
    }

    pub fn event_elapsed_time(&self, start: HipEvent, stop: HipEvent) -> Result<f32, SbnHipError> {
        let mut ms: f32 = 0.0;
        let rc = unsafe { (self.hip_event_elapsed_time)(&mut ms, start, stop) };
        self.check("hipEventElapsedTime", rc)?;
        Ok(ms)
    }

    pub fn module_load_data(&self, image: &[u8]) -> Result<HipModule, SbnHipError> {
        let mut module: HipModule = ptr::null_mut();
        let rc = unsafe { (self.hip_module_load_data)(&mut module, image.as_ptr() as *const c_void) };
        self.check("hipModuleLoadData", rc)?;
        Ok(module)
    }

    pub unsafe fn module_unload(&self, module: HipModule) -> Result<(), SbnHipError> {
        if module.is_null() {
            return Ok(());
        }
        let rc = (self.hip_module_unload)(module);
        self.check("hipModuleUnload", rc)
    }

    pub fn module_get_function(
        &self,
        module: HipModule,
        symbol: &str,
    ) -> Result<HipFunction, SbnHipError> {
        let cname = CString::new(symbol)
            .map_err(|_| SbnHipError::InvalidArgument(format!("invalid kernel symbol `{symbol}`")))?;
        let mut func: HipFunction = ptr::null_mut();
        let rc = unsafe { (self.hip_module_get_function)(&mut func, module, cname.as_ptr()) };
        self.check("hipModuleGetFunction", rc)?;
        Ok(func)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn module_launch_kernel(
        &self,
        func: HipFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: HipStream,
        params: &mut [*mut c_void],
    ) -> Result<(), SbnHipError> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let rc = (self.hip_module_launch_kernel)(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            shared_mem_bytes,
            stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        self.check("hipModuleLaunchKernel", rc)
    }
}
