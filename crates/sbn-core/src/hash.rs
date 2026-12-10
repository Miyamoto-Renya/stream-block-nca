//! Stateless hashing, Rademacher probes, Triton-exact Philox-4x32-10 PRNG,
//! and bit-level IEEE-754 FP16/BF16 stochastic rounding (SPEC.md §4).

const PHILOX_KEY_A: u32 = 0x9E37_79B9;
const PHILOX_KEY_B: u32 = 0xBB67_AE85;
const PHILOX_ROUND_A: u32 = 0xD251_1F53;
const PHILOX_ROUND_B: u32 = 0xCD9E_8D57;

const RADEMACHER_ROW_SALT: u32 = 0x517C_C1B7;
const RADEMACHER_COL_SALT: u32 = 0xA2F8_3D65;

/// Minimum positive normal IEEE-754 binary16 value (`2^-14`).
const FP16_MIN_NORMAL: f32 = 6.103_515_625e-5_f32;
/// Maximum finite IEEE-754 binary16 value.
const FP16_MAX_FINITE: f32 = 65_504.0_f32;
/// `2^24` (exact subnormal FP16 quantization scale).
const TWO_POW_24: f32 = 16_777_216.0_f32;
/// `2^-24` (exact subnormal FP16 ULP).
const TWO_POW_NEG_24: f32 = 5.960_464_477_539_063e-8_f32;
/// Maximum finite IEEE-754 bfloat16 value (`0x7F7F_0000`).
const BF16_MAX_FINITE: f32 = f32::from_bits(0x7F7F_0000);

/// Deterministic FNV-1a 32-bit hash used to derive `param_seed` from parameter name (SPEC.md §4.1).
#[inline]
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Murmur3 32-bit finalizer for stateless Rademacher probe generation (SPEC.md §4.2).
#[inline]
pub const fn rademacher_hash_u32(x: u32) -> u32 {
    let mut z = x.wrapping_add(0x9E37_79B9);
    z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
    z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
    z ^ (z >> 16)
}

/// Generate the 32-bit Rademacher bit word for global row `row` (bits `0..8` are probes `q = 0..8`).
#[inline]
pub const fn rademacher_row_bits(row: u32, param_seed: u32) -> u32 {
    rademacher_hash_u32(row ^ (param_seed ^ RADEMACHER_ROW_SALT))
}

/// Generate the 32-bit Rademacher bit word for global column `col` (bits `0..8` are probes `q = 0..8`).
#[inline]
pub const fn rademacher_col_bits(col: u32, param_seed: u32) -> u32 {
    rademacher_hash_u32(col ^ (param_seed ^ RADEMACHER_COL_SALT))
}

/// Extract Rademacher sign `{-1.0, +1.0}` for probe `q in 0..8` from a hash bit word.
#[inline]
pub fn rademacher_sign(bits: u32, q: u32) -> f32 {
    2.0_f32 * (((bits >> q) & 1) as f32) - 1.0_f32
}

/// Derive the 64-bit Philox stochastic-rounding seed for `(config_seed, param_seed, step_id)` (SPEC.md §4.3).
#[inline]
pub const fn sr_seed(config_seed: u64, param_seed: u32, step_id: u32) -> u64 {
    let k0 = param_seed ^ (config_seed as u32);
    let k1 = step_id ^ ((config_seed >> 32) as u32);
    (k0 as u64) | ((k1 as u64) << 32)
}

#[inline]
const fn umulhi_u32(a: u32, b: u32) -> u32 {
    (((a as u64) * (b as u64)) >> 32) as u32
}

/// Stateless Philox-4x32-10 PRNG matching Triton 3.2.0 `tl.philox_impl` bit-for-bit (SPEC.md §4.3).
///
/// When `offset < 2^32`, returns the exact same `u32` bits as `tl.randint(seed, offset_u32)`.
#[inline]
pub const fn philox4x32_10(seed: u64, offset: u64) -> u32 {
    let mut k0 = seed as u32;
    let mut k1 = (seed >> 32) as u32;
    let mut c0 = offset as u32;
    let mut c1 = (offset >> 32) as u32;
    let mut c2: u32 = 0;
    let mut c3: u32 = 0;

    let mut round = 0;
    while round < 10 {
        let p0 = c0;
        let p2 = c2;
        c0 = umulhi_u32(PHILOX_ROUND_B, p2) ^ c1 ^ k0;
        c2 = umulhi_u32(PHILOX_ROUND_A, p0) ^ c3 ^ k1;
        c1 = PHILOX_ROUND_B.wrapping_mul(p2);
        c3 = PHILOX_ROUND_A.wrapping_mul(p0);
        k0 = k0.wrapping_add(PHILOX_KEY_A);
        k1 = k1.wrapping_add(PHILOX_KEY_B);
        round += 1;
    }
    c0
}

/// Exact IEEE-754 binary16 -> binary32 widening conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * TWO_POW_NEG_24;
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

/// Deterministic IEEE-754 round-to-nearest-even FP32 -> FP16 conversion (helper for test/init data).
#[inline]
pub fn f32_to_f16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    let sign16 = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign16 | 0x7C00; // Inf
        } else {
            return sign16 | 0x7E00 | ((mant >> 13) as u16); // qNaN
        }
    }

    let ax = x.abs();
    if ax >= 65_520.0_f32 {
        return sign16 | 0x7C00; // Overflow to Inf
    }
    if ax < FP16_MIN_NORMAL {
        let s = ax * TWO_POW_24;
        let k = round_ties_to_even_nonneg(s).min(1024) as u16;
        return sign16 | k;
    }

    // Normal range: round at bit 13 with round-to-nearest-even.
    let lsb = (b >> 13) & 1;
    let b_rounded = b.wrapping_add(0x0FFF + lsb);
    let exp16 = (((b_rounded >> 23) & 0xFF) - 112) << 10;
    let mant16 = (b_rounded >> 13) & 0x03FF;
    sign16 | (exp16 as u16) | (mant16 as u16)
}

#[inline]
fn round_ties_to_even_nonneg(x: f32) -> u32 {
    let fl = x.floor();
    let frac = x - fl;
    let base = fl as u32;
    if frac > 0.5_f32 {
        base + 1
    } else if frac < 0.5_f32 {
        base
    } else if (base & 1) == 1 {
        base + 1
    } else {
        base
    }
}

/// Exact IEEE-754 bfloat16 -> binary32 widening conversion.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Deterministic IEEE-754 round-to-nearest-even FP32 -> BF16 conversion.
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) as u16) | 0x0040;
    }
    let lsb = (b >> 16) & 1;
    (b.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Bit-level unbiased IEEE-754 FP32 -> FP16 stochastic rounding (SPEC.md §4.4).
///
/// Exact unbiased expectation across both normal (`|x| >= 2^-14`) and subnormal (`|x| < 2^-14`)
/// regimes, with zero overflow to `Inf`. Matches GPU Triton implementation bit-for-bit.
#[inline]
pub fn sr_f32_to_fp16(x: f32, rand_u32: u32) -> u16 {
    if x.is_nan() {
        return 0x7E00;
    }
    let x_c = x.clamp(-FP16_MAX_FINITE, FP16_MAX_FINITE);
    let b = x_c.to_bits();
    let ax = x_c.abs();

    if ax >= FP16_MIN_NORMAL {
        let b_norm = b.wrapping_add(rand_u32 & 0x1FFF) & 0xFFFF_E000;
        let sign16 = ((b_norm >> 16) & 0x8000) as u16;
        let exp32 = (b_norm >> 23) & 0xFF;
        let exp16 = ((exp32 - 112) << 10) as u16;
        let mant16 = ((b_norm >> 13) & 0x03FF) as u16;
        sign16 | exp16 | mant16
    } else {
        let s_sub = ax * TWO_POW_24;
        let u_sub = ((rand_u32 & 0x00FF_FFFF) as f32) * TWO_POW_NEG_24;
        let k_sub = ((s_sub + u_sub).floor() as u32).min(1024) as u16;
        let sign16 = ((b >> 16) & 0x8000) as u16;
        sign16 | k_sub
    }
}

/// Bit-level unbiased IEEE-754 FP32 -> BF16 stochastic rounding (SPEC.md §4.5).
///
/// Matches GPU Triton implementation bit-for-bit.
#[inline]
pub fn sr_f32_to_bf16(x: f32, rand_u32: u32) -> u16 {
    if x.is_nan() {
        return 0x7FC0;
    }
    let x_c = x.clamp(-BF16_MAX_FINITE, BF16_MAX_FINITE);
    let b = x_c.to_bits();
    (b.wrapping_add(rand_u32 & 0xFFFF) >> 16) as u16
}
