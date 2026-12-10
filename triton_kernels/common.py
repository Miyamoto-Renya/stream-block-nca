"""Shared bit-exact stateless hash, Philox-4x32-10 PRNG, and IEEE-754 SR helpers.

Implements SPEC.md §4 (exact bit-for-bit match with Rust sbn-core):
- hash_u32: Murmur3 32-bit finalizer for stateless K=8 Rademacher probes
- philox4x32_10: 10-round Philox-4x32 PRNG using tl.math.umulhi
- sr_f32_to_fp16: bit-level normal + subnormal unbiased FP16 stochastic rounding
- sr_f32_to_bf16: bit-level unbiased BF16 stochastic rounding
- is_nonfinite_f32: IEEE-754 exponent bit check (immune to fast-math)

ZERO PyTorch imports anywhere.
"""

import triton
import triton.language as tl


@triton.jit
def is_nonfinite_f32(x):
    """Return boolean mask True iff x is NaN or +/-Inf (exponent == 0xFF)."""
    exp_mask = tl.cast(0x7F800000, tl.uint32)
    bits = x.to(tl.uint32, bitcast=True)
    return (bits & exp_mask) == exp_mask


@triton.jit
def hash_u32(x):
    """Murmur3 32-bit finalizer (SPEC.md §4.2), strict wrapping u32 arithmetic."""
    z = x.to(tl.uint32) + tl.cast(0x9E3779B9, tl.uint32)
    z = (z ^ (z >> tl.cast(16, tl.uint32))) * tl.cast(0x85EBCA6B, tl.uint32)
    z = (z ^ (z >> tl.cast(13, tl.uint32))) * tl.cast(0xC2B2AE35, tl.uint32)
    z = z ^ (z >> tl.cast(16, tl.uint32))
    return z


@triton.jit
def philox4x32_10(idx_u64, param_seed, step_id, config_seed):
    """Exact 10-round Philox-4x32 PRNG matching SPEC.md §4.3 bit-for-bit.

    Args:
        idx_u64: u64 tensor of linear element indices (i * n + j or 1D idx)
        param_seed: u32 scalar (FNV-1a hash of parameter name)
        step_id: u32 scalar (1-indexed completed step id)
        config_seed: u64 scalar
    Returns:
        u32 tensor of uniform random 32-bit unsigned integers (c0 after 10 rounds)
    """
    mask32 = tl.cast(0xFFFFFFFF, tl.uint64)
    k0 = param_seed.to(tl.uint32) ^ (config_seed.to(tl.uint64) & mask32).to(tl.uint32)
    k1 = step_id.to(tl.uint32) ^ ((config_seed.to(tl.uint64) >> tl.cast(32, tl.uint64)) & mask32).to(tl.uint32)

    c0 = (idx_u64 & mask32).to(tl.uint32)
    c1 = ((idx_u64 >> tl.cast(32, tl.uint64)) & mask32).to(tl.uint32)
    c2 = tl.zeros_like(c0)
    c3 = tl.zeros_like(c0)

    key_a = tl.cast(0x9E3779B9, tl.uint32)
    key_b = tl.cast(0xBB67AE85, tl.uint32)
    round_a = tl.full(c0.shape, 0xD2511F53, tl.uint32)
    round_b = tl.full(c0.shape, 0xCD9E8D57, tl.uint32)

    for _ in tl.static_range(10):
        p0 = c0
        p2 = c2
        c0 = tl.math.umulhi(round_b, p2) ^ c1 ^ k0
        c2 = tl.math.umulhi(round_a, p0) ^ c3 ^ k1
        c1 = round_b * p2
        c3 = round_a * p0
        k0 = k0 + key_a
        k1 = k1 + key_b

    return c0


@triton.jit
def sr_f32_to_fp16(x, rand_u32):
    """Exact bit-level IEEE-754 FP32 -> FP16 stochastic rounding (SPEC.md §4.4)."""
    x_c = tl.clamp(x, -65504.0, 65504.0)
    b = x_c.to(tl.uint32, bitcast=True)
    ax = tl.abs(x_c)

    # Normal FP16 branch (|x_c| >= 2^-14 = 6.103515625e-5)
    b_norm = (b + (rand_u32 & tl.cast(0x1FFF, tl.uint32))) & tl.cast(0xFFFFE000, tl.uint32)
    sign16 = ((b_norm >> tl.cast(16, tl.uint32)) & tl.cast(0x8000, tl.uint32)).to(tl.uint16)
    exp32 = (b_norm >> tl.cast(23, tl.uint32)) & tl.cast(0xFF, tl.uint32)
    exp16 = ((exp32 - tl.cast(112, tl.uint32)) << tl.cast(10, tl.uint32)).to(tl.uint16)
    mant16 = ((b_norm >> tl.cast(13, tl.uint32)) & tl.cast(0x03FF, tl.uint32)).to(tl.uint16)
    bits_normal = sign16 | exp16 | mant16

    # Subnormal FP16 branch (|x_c| < 2^-14)
    # Clamp scaled magnitude BEFORE floor/uint32 cast so unselected normal lanes never overflow fptoui.
    s_sub = tl.minimum(ax, 6.103515625e-5) * 16777216.0
    u_sub = (rand_u32 & tl.cast(0x00FFFFFF, tl.uint32)).to(tl.float32) * 5.960464477539063e-8
    k_sub = tl.minimum(tl.math.floor(s_sub + u_sub), 1024.0).to(tl.uint32).to(tl.uint16)
    bits_sub = (((b >> tl.cast(16, tl.uint32)) & tl.cast(0x8000, tl.uint32)).to(tl.uint16)) | k_sub

    fp16_bits = tl.where(ax >= 6.103515625e-5, bits_normal, bits_sub)
    return fp16_bits.to(tl.float16, bitcast=True)


@triton.jit
def sr_f32_to_bf16(x, rand_u32):
    """Exact bit-level IEEE-754 FP32 -> BF16 stochastic rounding (SPEC.md §4.5)."""
    # 0x7F7F0000 = 3.3895313892515355e38f32 (max finite BF16)
    x_c = tl.clamp(x, -3.3895313892515355e38, 3.3895313892515355e38)
    b = x_c.to(tl.uint32, bitcast=True)
    rand16 = rand_u32 & tl.cast(0xFFFF, tl.uint32)
    bf16_bits = ((b + rand16) >> tl.cast(16, tl.uint32)).to(tl.uint16)
    return bf16_bits.to(tl.bfloat16, bitcast=True)


@triton.jit
def store_param_with_sr(
    w_ptr,
    ptr_offs,
    w_new_f32,
    mask,
    idx_u64,
    param_seed,
    step_id,
    config_seed,
    DTYPE_CODE: tl.constexpr,
):
    """Store FP32 updated weight to W with exact FP32 or Philox SR for FP16/BF16."""
    if DTYPE_CODE == 0:
        tl.store(w_ptr + ptr_offs, w_new_f32, mask=mask)
    elif DTYPE_CODE == 1:
        rnd = philox4x32_10(idx_u64, param_seed, step_id, config_seed)
        tl.store(w_ptr + ptr_offs, sr_f32_to_fp16(w_new_f32, rnd), mask=mask)
    else:
        rnd = philox4x32_10(idx_u64, param_seed, step_id, config_seed)
        tl.store(w_ptr + ptr_offs, sr_f32_to_bf16(w_new_f32, rnd), mask=mask)
