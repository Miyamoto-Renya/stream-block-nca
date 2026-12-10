//! Single reusable GPU scratch arena matching SPEC.md §6 (zero per-step allocations).

use std::ffi::c_void;
use std::sync::Arc;

use crate::device_buf::DeviceBuffer;
use crate::driver::{HipDriver, HipStream};
use crate::error::SbnHipError;

#[inline]
pub const fn align64(n: usize) -> usize {
    (n + 63) & !63
}

/// Resolved scratch pointers for a single `Core2D` or `Embed2D` parameter update.
#[derive(Clone, Copy)]
pub struct ScratchView {
    pub nonfinite_ptr: *mut c_void,
    pub scalars_ptr: *mut c_void,
    pub r_cur_ptr: *mut c_void,
    pub c_cur_ptr: *mut c_void,
    pub zero_bytes: usize,
    pub inv_r_ptr: *mut c_void,
    pub inv_c_ptr: *mut c_void,
    pub g2_blk_ptr: *mut c_void,
    pub c_blk_ptr: *mut c_void,
    pub h_cur_ptr: *mut c_void,
    pub r_blk_ptr: *mut c_void,
    pub c_blk_mom_ptr: *mut c_void,
    pub gamma_tmp_ptr: *mut c_void,
}

/// Reusable GPU scratch arena shared across all registered parameters on a stream.
///
/// Consists of exactly two device allocations:
/// 1. `zero_buf`: contiguous region cleared with ONE `hipMemsetAsync(0, zero_bytes, stream)`
///    before Pass 1 of `Core2D` / `Embed2D`, dynamically sized to the current param's `(m, n)`.
/// 2. `work_buf`: non-zeroed scratch sub-buffers overwritten by kernels on every step.
pub struct ScratchArena {
    driver: Arc<HipDriver>,
    max_m: usize,
    max_n: usize,
    max_br: usize,
    max_bc: usize,
    max_blocks: usize,
    zero_buf: Option<DeviceBuffer>,
    work_buf: Option<DeviceBuffer>,
    // Precomputed byte offsets inside work_buf
    off_inv_r: usize,
    off_inv_c: usize,
    off_g2_blk: usize,
    off_c_blk: usize,
    off_h_cur: usize,
    off_r_blk: usize,
    off_c_blk_mom: usize,
    off_gamma_tmp: usize,
}

impl ScratchArena {
    pub fn new(driver: Arc<HipDriver>) -> Self {
        Self {
            driver,
            max_m: 0,
            max_n: 0,
            max_br: 0,
            max_bc: 0,
            max_blocks: 0,
            zero_buf: None,
            work_buf: None,
            off_inv_r: 0,
            off_inv_c: 0,
            off_g2_blk: 0,
            off_c_blk: 0,
            off_h_cur: 0,
            off_r_blk: 0,
            off_c_blk_mom: 0,
            off_gamma_tmp: 0,
        }
    }

    /// Ensure the arena has enough capacity for a `Core2D` or `Embed2D` parameter.
    pub fn ensure_capacity(
        &mut self,
        m: usize,
        n: usize,
        is_core2d: bool,
    ) -> Result<(), SbnHipError> {
        let br = if is_core2d { m.div_ceil(64) } else { 0 };
        let bc = if is_core2d { n.div_ceil(64) } else { 0 };
        let blocks = br * bc;

        let new_max_m = self.max_m.max(m);
        let new_max_n = self.max_n.max(n);
        let new_max_br = self.max_br.max(br);
        let new_max_bc = self.max_bc.max(bc);
        let new_max_blocks = self.max_blocks.max(blocks);

        let need_zero_grow = self.zero_buf.is_none()
            || new_max_m > self.max_m
            || new_max_n > self.max_n;
        let need_work_grow = self.work_buf.is_none()
            || new_max_m > self.max_m
            || new_max_n > self.max_n
            || new_max_br > self.max_br
            || new_max_bc > self.max_bc
            || new_max_blocks > self.max_blocks;

        self.max_m = new_max_m;
        self.max_n = new_max_n;
        self.max_br = new_max_br;
        self.max_bc = new_max_bc;
        self.max_blocks = new_max_blocks;

        if need_zero_grow {
            // nonfinite (64B) + scalars (64B) + r_cur (align64(max_m*4)) + c_cur (align64(max_n*4))
            let total_zero = 128 + align64(self.max_m * 4) + align64(self.max_n * 4);
            self.zero_buf = Some(DeviceBuffer::alloc(Arc::clone(&self.driver), total_zero)?);
        }

        if need_work_grow {
            let mut off = 0usize;
            self.off_inv_r = off;
            off += align64(self.max_m * 4);
            self.off_inv_c = off;
            off += align64(self.max_n * 4);
            self.off_g2_blk = off;
            off += align64(self.max_blocks * 4);
            self.off_c_blk = off;
            off += align64(self.max_blocks * 4);
            self.off_h_cur = off;
            off += align64(self.max_blocks * 8 * 4);
            self.off_r_blk = off;
            off += align64(self.max_br * 4);
            self.off_c_blk_mom = off;
            off += align64(self.max_bc * 4);
            self.off_gamma_tmp = off;
            off += align64(self.max_blocks * 4);

            self.work_buf = Some(DeviceBuffer::alloc(Arc::clone(&self.driver), off.max(64))?);
        }

        Ok(())
    }

    /// Prepare scratch pointers and issue a single `hipMemsetAsync` covering ONLY this param's
    /// `(nonfinite, scalars, r_cur[0..m], c_cur[0..n])` zeroed region.
    #[inline]
    pub fn prepare_step(
        &self,
        m: usize,
        n: usize,
        stream: HipStream,
    ) -> Result<ScratchView, SbnHipError> {
        let zero_buf = self
            .zero_buf
            .as_ref()
            .ok_or_else(|| SbnHipError::InvalidArgument("scratch arena not initialized".into()))?;
        let work_buf = self
            .work_buf
            .as_ref()
            .ok_or_else(|| SbnHipError::InvalidArgument("scratch arena not initialized".into()))?;

        let off_r_cur = 128usize;
        let off_c_cur = off_r_cur + align64(m * 4);
        let zero_bytes = off_c_cur + align64(n * 4);

        zero_buf.memset_zero_async(zero_bytes, stream)?;

        Ok(ScratchView {
            nonfinite_ptr: zero_buf.offset_ptr(0),
            scalars_ptr: zero_buf.offset_ptr(64),
            r_cur_ptr: zero_buf.offset_ptr(off_r_cur),
            c_cur_ptr: zero_buf.offset_ptr(off_c_cur),
            zero_bytes,
            inv_r_ptr: work_buf.offset_ptr(self.off_inv_r),
            inv_c_ptr: work_buf.offset_ptr(self.off_inv_c),
            g2_blk_ptr: work_buf.offset_ptr(self.off_g2_blk),
            c_blk_ptr: work_buf.offset_ptr(self.off_c_blk),
            h_cur_ptr: work_buf.offset_ptr(self.off_h_cur),
            r_blk_ptr: work_buf.offset_ptr(self.off_r_blk),
            c_blk_mom_ptr: work_buf.offset_ptr(self.off_c_blk_mom),
            gamma_tmp_ptr: work_buf.offset_ptr(self.off_gamma_tmp),
        })
    }

    /// Total GPU bytes currently reserved by the shared scratch arena.
    pub fn allocated_bytes(&self) -> usize {
        self.zero_buf.as_ref().map_or(0, |b| b.len_bytes())
            + self.work_buf.as_ref().map_or(0, |b| b.len_bytes())
    }
}
