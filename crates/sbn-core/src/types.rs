//! Fundamental data types, parameter classification, and memory-footprint telemetry
//! for `StreamBlockNCA-Zero(k2)`.

use crate::hash::fnv1a_32;

/// Tile height for `Core2D` and `Embed2D` block tiling.
pub const BLOCK_M: usize = 64;

/// Tile width for `Core2D` and `Embed2D` block tiling.
pub const BLOCK_N: usize = 64;

/// Number of stateless Rademacher Hutchinson sketch probes per 64x64 block.
pub const SKETCH_PROBES: usize = 8;

/// Minimum matrix dimension (`min(m, n)`) required for 2D factored optimization.
pub const CORE_MIN_DIM: usize = 64;

/// Maximum matrix dimension (`max(m, n)`) for `Core2D` (larger matrices use `Embed2D`).
pub const CORE_MAX_DIM: usize = 16_384;

/// Per-slot optimizer-level scalar metadata footprint in bytes:
/// `param_step(i32) + layer_e(f32) + layer_e_init(i32) + layer_gamma_bar(f32) + layer_de(f32) + layer_dg(f32)`.
pub const PER_SLOT_SCALAR_BYTES: usize = 6 * 4;

/// Element storage data type for weight (`W`) and gradient (`G`) tensors.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    /// IEEE-754 binary32 (4 bytes/element).
    Fp32 = 0,
    /// IEEE-754 binary16 (2 bytes/element, bit-level Philox SR on writeback).
    Fp16 = 1,
    /// IEEE-754 bfloat16 (2 bytes/element, bit-level Philox SR on writeback).
    Bf16 = 2,
}

impl DType {
    /// Size in bytes of a single element of this dtype.
    #[inline]
    pub const fn element_bytes(self) -> usize {
        match self {
            DType::Fp32 => 4,
            DType::Fp16 | DType::Bf16 => 2,
        }
    }

    /// Parse from C ABI `u32` discriminant.
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(DType::Fp32),
            1 => Some(DType::Fp16),
            2 => Some(DType::Bf16),
            _ => None,
        }
    }

    /// Parse from string name (`"fp32"`, `"float32"`, `"f32"`, `"fp16"`, `"float16"`, `"f16"`, `"bf16"`, `"bfloat16"`).
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "float32" | "f32" => Some(DType::Fp32),
            "fp16" | "float16" | "f16" => Some(DType::Fp16),
            "bf16" | "bfloat16" => Some(DType::Bf16),
            _ => None,
        }
    }

    /// Kernel name suffix (`"fp32"`, `"fp16"`, `"bf16"`).
    #[inline]
    pub const fn kernel_suffix(self) -> &'static str {
        match self {
            DType::Fp32 => "fp32",
            DType::Fp16 => "fp16",
            DType::Bf16 => "bf16",
        }
    }
}

/// Optimization regime determined automatically from tensor shape `(rows, cols)`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParamKind {
    /// `min(rows, cols) < 64`: compact exact FP32 AdamW (zero weight decay) + SR.
    Vector1D = 0,
    /// `min(rows, cols) >= 64 && max(rows, cols) <= 16384`: StreamBlockNCA-Zero(k2).
    Core2D = 1,
    /// `min(rows, cols) >= 64 && max(rows, cols) > 16384`: zero-momentum factored Adafactor + SR.
    Embed2D = 2,
}

impl ParamKind {
    /// Classify a tensor of shape `(rows, cols)` according to SPEC.md §2.2.
    #[inline]
    pub const fn classify(rows: usize, cols: usize) -> Self {
        let min_d = if rows < cols { rows } else { cols };
        let max_d = if rows > cols { rows } else { cols };
        if min_d < CORE_MIN_DIM {
            ParamKind::Vector1D
        } else if max_d <= CORE_MAX_DIM {
            ParamKind::Core2D
        } else {
            ParamKind::Embed2D
        }
    }
}

/// Opaque handle identifying a registered parameter inside an optimizer instance.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ParamHandle(pub usize);

impl ParamHandle {
    /// Zero-based slot index.
    #[inline]
    pub const fn slot(self) -> usize {
        self.0
    }

    /// Zero-based slot index as `i32` for GPU kernel argument passing.
    #[inline]
    pub const fn slot_i32(self) -> i32 {
        self.0 as i32
    }
}

/// Static metadata for a registered parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamSpec {
    pub slot: usize,
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    pub kind: ParamKind,
    pub param_seed: u32,
    /// Number of 64-row tiles (`ceil(rows / 64)`).
    pub br: usize,
    /// Number of 64-col tiles (`ceil(cols / 64)`).
    pub bc: usize,
}

impl ParamSpec {
    /// Construct metadata for a parameter registered at `slot`.
    pub fn new(slot: usize, name: impl Into<String>, rows: usize, cols: usize, dtype: DType) -> Self {
        let name = name.into();
        let kind = ParamKind::classify(rows, cols);
        let param_seed = fnv1a_32(name.as_bytes());
        let br = rows.div_ceil(BLOCK_M);
        let bc = cols.div_ceil(BLOCK_N);
        Self {
            slot,
            name,
            rows,
            cols,
            dtype,
            kind,
            param_seed,
            br,
            bc,
        }
    }

    /// Total scalar elements (`rows * cols`).
    #[inline]
    pub const fn num_elems(&self) -> usize {
        self.rows * self.cols
    }

    /// Total `64x64` blocks (`br * bc`).
    #[inline]
    pub const fn num_blocks(&self) -> usize {
        self.br * self.bc
    }

    /// Exact byte size of weight/gradient buffer (`rows * cols * dtype.element_bytes()`).
    #[inline]
    pub const fn tensor_bytes(&self) -> usize {
        self.num_elems() * self.dtype.element_bytes()
    }

    /// Exact persistent per-parameter optimizer state bytes (excluding shared scratch arena).
    ///
    /// - `Vector1D`: `8 * m * n` (`m_buf`, `v_buf` in FP32)
    /// - `Core2D`: `4 * (m + n) + 48 * br * bc` (`r`, `c`, `u`, `rho`, `gamma`, `gain_grid`, `h_prev[8]`)
    /// - `Embed2D`: `4 * (m + n)` (`r`, `c`)
    #[inline]
    pub const fn persistent_state_bytes(&self) -> usize {
        match self.kind {
            ParamKind::Vector1D => 8 * self.num_elems(),
            ParamKind::Core2D => 4 * (self.rows + self.cols) + 48 * self.num_blocks(),
            ParamKind::Embed2D => 4 * (self.rows + self.cols),
        }
    }
}
