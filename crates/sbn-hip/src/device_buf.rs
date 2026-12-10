//! Safe RAII wrappers around HIP device buffers, streams, and timing events.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use crate::driver::{HipDriver, HipEvent, HipMemcpyKind, HipStream};
use crate::error::SbnHipError;

/// RAII wrapper for a device-memory allocation on a ROCm HIP GPU.
pub struct DeviceBuffer {
    driver: Arc<HipDriver>,
    ptr: *mut c_void,
    bytes: usize,
    is_async_alloc: bool,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Allocate `bytes` of uninitialized device memory via `hipMalloc`.
    pub fn alloc(driver: Arc<HipDriver>, bytes: usize) -> Result<Self, SbnHipError> {
        let ptr = driver.malloc(bytes)?;
        Ok(Self {
            driver,
            ptr,
            bytes,
            is_async_alloc: false,
        })
    }

    /// Allocate `bytes` of zero-initialized device memory.
    pub fn alloc_zeroed(driver: Arc<HipDriver>, bytes: usize) -> Result<Self, SbnHipError> {
        let buf = Self::alloc(driver, bytes)?;
        if bytes > 0 {
            unsafe {
                buf.driver.memset(buf.ptr, 0, bytes)?;
            }
        }
        Ok(buf)
    }

    /// Allocate `bytes` via stream-ordered `hipMallocAsync` (falling back to `hipMalloc`).
    pub fn alloc_async(
        driver: Arc<HipDriver>,
        bytes: usize,
        stream: HipStream,
    ) -> Result<Self, SbnHipError> {
        let (ptr, is_async_alloc) = driver.malloc_async(bytes, stream)?;
        Ok(Self {
            driver,
            ptr,
            bytes,
            is_async_alloc,
        })
    }

    /// Allocate and upload a typed slice from host memory.
    pub fn from_slice<T: Copy>(driver: Arc<HipDriver>, data: &[T]) -> Result<Self, SbnHipError> {
        let bytes = std::mem::size_of_val(data);
        let mut buf = Self::alloc(driver, bytes)?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    /// Raw device pointer (`*mut c_void`).
    #[inline]
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Raw device pointer as `u64` address.
    #[inline]
    pub fn as_device_addr(&self) -> u64 {
        self.ptr as usize as u64
    }

    /// Byte pointer offset by `offset_bytes` within this allocation.
    #[inline]
    pub fn offset_ptr(&self, offset_bytes: usize) -> *mut c_void {
        debug_assert!(offset_bytes <= self.bytes);
        if self.ptr.is_null() {
            ptr::null_mut()
        } else {
            unsafe { (self.ptr as *mut u8).add(offset_bytes) as *mut c_void }
        }
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    #[inline]
    pub fn is_async_alloc(&self) -> bool {
        self.is_async_alloc
    }

    /// Synchronously copy host slice into this device buffer.
    pub fn copy_from_host<T: Copy>(&mut self, src: &[T]) -> Result<(), SbnHipError> {
        let bytes = std::mem::size_of_val(src);
        if bytes > self.bytes {
            return Err(SbnHipError::InvalidArgument(format!(
                "copy_from_host size {bytes} exceeds buffer capacity {}",
                self.bytes
            )));
        }
        unsafe {
            self.driver.memcpy(
                self.ptr,
                src.as_ptr() as *const c_void,
                bytes,
                HipMemcpyKind::HostToDevice,
            )
        }
    }

    /// Synchronously copy device buffer contents into host slice.
    pub fn copy_to_host<T: Copy>(&self, dst: &mut [T]) -> Result<(), SbnHipError> {
        let bytes = std::mem::size_of_val(dst);
        if bytes > self.bytes {
            return Err(SbnHipError::InvalidArgument(format!(
                "copy_to_host size {bytes} exceeds buffer capacity {}",
                self.bytes
            )));
        }
        unsafe {
            self.driver.memcpy(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                bytes,
                HipMemcpyKind::DeviceToHost,
            )
        }
    }

    /// Synchronously copy device buffer into a newly allocated host `Vec<T>`.
    pub fn to_vec<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>, SbnHipError> {
        let mut out = vec![T::default(); count];
        self.copy_to_host(&mut out)?;
        Ok(out)
    }

    /// Synchronously copy a byte sub-range of this buffer into host slice.
    pub fn copy_subrange_to_host<T: Copy>(
        &self,
        offset_bytes: usize,
        dst: &mut [T],
    ) -> Result<(), SbnHipError> {
        let bytes = std::mem::size_of_val(dst);
        if offset_bytes.saturating_add(bytes) > self.bytes {
            return Err(SbnHipError::InvalidArgument(format!(
                "copy_subrange_to_host [{offset_bytes}..+{bytes}] exceeds capacity {}",
                self.bytes
            )));
        }
        unsafe {
            self.driver.memcpy(
                dst.as_mut_ptr() as *mut c_void,
                self.offset_ptr(offset_bytes),
                bytes,
                HipMemcpyKind::DeviceToHost,
            )
        }
    }

    /// Synchronously copy a host slice into a byte sub-range of this buffer.
    pub fn copy_subrange_from_host<T: Copy>(
        &mut self,
        offset_bytes: usize,
        src: &[T],
    ) -> Result<(), SbnHipError> {
        let bytes = std::mem::size_of_val(src);
        if offset_bytes.saturating_add(bytes) > self.bytes {
            return Err(SbnHipError::InvalidArgument(format!(
                "copy_subrange_from_host [{offset_bytes}..+{bytes}] exceeds capacity {}",
                self.bytes
            )));
        }
        unsafe {
            self.driver.memcpy(
                self.offset_ptr(offset_bytes),
                src.as_ptr() as *const c_void,
                bytes,
                HipMemcpyKind::HostToDevice,
            )
        }
    }

    /// Asynchronously zero `bytes` starting at byte 0 on `stream`.
    pub fn memset_zero_async(&self, bytes: usize, stream: HipStream) -> Result<(), SbnHipError> {
        if bytes > self.bytes {
            return Err(SbnHipError::InvalidArgument(format!(
                "memset_zero_async size {bytes} exceeds buffer capacity {}",
                self.bytes
            )));
        }
        unsafe { self.driver.memset_async(self.ptr, 0, bytes, stream) }
    }

    /// Release device memory on `stream` if stream-ordered (`hipFreeAsync`), else `hipFree`.
    pub fn free_on_stream(mut self, stream: HipStream) -> Result<(), SbnHipError> {
        if !self.ptr.is_null() {
            let p = self.ptr;
            self.ptr = ptr::null_mut();
            self.bytes = 0;
            unsafe {
                if self.is_async_alloc {
                    self.driver.free_async(p, stream)?;
                } else {
                    self.driver.free(p)?;
                }
            }
        }
        Ok(())
    }

    /// Relinquish ownership and return raw device pointer.
    pub fn into_raw(mut self) -> *mut c_void {
        let p = self.ptr;
        self.ptr = ptr::null_mut();
        self.bytes = 0;
        p
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = self.driver.free(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// RAII wrapper for a HIP stream (`hipStream_t`).
pub struct HipStreamHandle {
    driver: Arc<HipDriver>,
    stream: HipStream,
}

unsafe impl Send for HipStreamHandle {}
unsafe impl Sync for HipStreamHandle {}

impl HipStreamHandle {
    pub fn create(driver: Arc<HipDriver>) -> Result<Self, SbnHipError> {
        let stream = driver.stream_create()?;
        Ok(Self { driver, stream })
    }

    #[inline]
    pub fn raw(&self) -> HipStream {
        self.stream
    }

    pub fn synchronize(&self) -> Result<(), SbnHipError> {
        self.driver.stream_synchronize(self.stream)
    }
}

impl Drop for HipStreamHandle {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                let _ = self.driver.stream_destroy(self.stream);
            }
            self.stream = ptr::null_mut();
        }
    }
}

/// RAII wrapper for a HIP event (`hipEvent_t`) for accurate GPU timing.
pub struct HipEventHandle {
    driver: Arc<HipDriver>,
    event: HipEvent,
}

unsafe impl Send for HipEventHandle {}
unsafe impl Sync for HipEventHandle {}

impl HipEventHandle {
    pub fn create(driver: Arc<HipDriver>) -> Result<Self, SbnHipError> {
        let event = driver.event_create()?;
        Ok(Self { driver, event })
    }

    #[inline]
    pub fn raw(&self) -> HipEvent {
        self.event
    }

    pub fn record(&self, stream: HipStream) -> Result<(), SbnHipError> {
        self.driver.event_record(self.event, stream)
    }

    pub fn synchronize(&self) -> Result<(), SbnHipError> {
        self.driver.event_synchronize(self.event)
    }

    pub fn elapsed_ms_since(&self, start: &HipEventHandle) -> Result<f32, SbnHipError> {
        self.driver.event_elapsed_time(start.event, self.event)
    }
}

impl Drop for HipEventHandle {
    fn drop(&mut self) {
        if !self.event.is_null() {
            unsafe {
                let _ = self.driver.event_destroy(self.event);
            }
            self.event = ptr::null_mut();
        }
    }
}
