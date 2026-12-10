"""Vector1D Single-Launch Exact FP32 AdamW (zero WD) + Philox SR kernels (SPEC.md §5.4, §7.1).

Kernels exported (exact AMDHSA symbol names):
- sbn_adamw_1d_fp32 / _fp16 / _bf16

ZERO PyTorch imports anywhere.
"""

import triton
import triton.language as tl
from triton.language.extra.hip import libdevice

from .common import is_nonfinite_f32, store_param_with_sr


@triton.jit
def _adamw_1d_impl(
    w_ptr,
    g_ptr,
    m_ptr,
    v_ptr,
    param_step_ptr,
    slot,
    n_elems,
    lr,
    beta1,
    beta2,
    adam_eps,
    per_param_rms_clip,
    inv_loss_scale,
    param_seed,
    config_seed,
    DTYPE_CODE: tl.constexpr,
    BLOCK_1D: tl.constexpr,
):
    blk_offs = tl.arange(0, BLOCK_1D)

    # 1. Scan pass: finite check + grad_sq_sum
    bad_count = 0
    grad_sq_sum = 0.0
    for base in range(0, n_elems, BLOCK_1D):
        offs = base + blk_offs
        mask = offs < n_elems
        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = g_raw * inv_loss_scale
        bad_count += tl.sum(is_nonfinite_f32(g).to(tl.int32))
        grad_sq_sum += tl.sum(g * g)

    # 2. Only mutate state and weights if every gradient element is finite
    if bad_count == 0:
        rms_g = tl.sqrt(tl.maximum(grad_sq_sum / n_elems.to(tl.float32), 0.0))
        need_clip = (per_param_rms_clip > 0.0) & (rms_g > per_param_rms_clip)
        clip_s = tl.where(need_clip, per_param_rms_clip / tl.maximum(rms_g, 1e-30), 1.0)

        step = tl.load(param_step_ptr + slot) + 1
        tl.store(param_step_ptr + slot, step)

        step_f = step.to(tl.float32)
        bc1 = tl.maximum(1.0 - libdevice.pow(beta1, step_f), 1e-12)
        bc2 = tl.maximum(1.0 - libdevice.pow(beta2, step_f), 1e-12)
        inv_bc1 = 1.0 / bc1
        inv_bc2 = 1.0 / bc2
        one_minus_b1 = 1.0 - beta1
        one_minus_b2 = 1.0 - beta2
        step_id = step.to(tl.uint32)

        # 3. Update pass (zero weight decay)
        for base in range(0, n_elems, BLOCK_1D):
            offs = base + blk_offs
            mask = offs < n_elems
            g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            g_c = (g_raw * inv_loss_scale) * clip_s

            m_old = tl.load(m_ptr + offs, mask=mask, other=0.0)
            v_old = tl.load(v_ptr + offs, mask=mask, other=0.0)
            m_new = beta1 * m_old + one_minus_b1 * g_c
            v_new = beta2 * v_old + one_minus_b2 * (g_c * g_c)

            tl.store(m_ptr + offs, m_new, mask=mask)
            tl.store(v_ptr + offs, v_new, mask=mask)

            w_old = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            denom = tl.sqrt(tl.maximum(v_new * inv_bc2, 0.0)) + adam_eps
            w_new = w_old - lr * ((m_new * inv_bc1) / denom)

            idx_u64 = offs.to(tl.uint64)
            store_param_with_sr(
                w_ptr, offs, w_new, mask,
                idx_u64, param_seed, step_id, config_seed,
                DTYPE_CODE=DTYPE_CODE,
            )


@triton.jit
def sbn_adamw_1d_fp32(
    w_ptr, g_ptr, m_ptr, v_ptr, param_step_ptr, slot, n_elems,
    lr, beta1, beta2, adam_eps, per_param_rms_clip, inv_loss_scale,
    param_seed, config_seed,
    BLOCK_1D: tl.constexpr,
):
    _adamw_1d_impl(
        w_ptr, g_ptr, m_ptr, v_ptr, param_step_ptr, slot, n_elems,
        lr, beta1, beta2, adam_eps, per_param_rms_clip, inv_loss_scale,
        param_seed, config_seed,
        DTYPE_CODE=0, BLOCK_1D=BLOCK_1D,
    )


@triton.jit
def sbn_adamw_1d_fp16(
    w_ptr, g_ptr, m_ptr, v_ptr, param_step_ptr, slot, n_elems,
    lr, beta1, beta2, adam_eps, per_param_rms_clip, inv_loss_scale,
    param_seed, config_seed,
    BLOCK_1D: tl.constexpr,
):
    _adamw_1d_impl(
        w_ptr, g_ptr, m_ptr, v_ptr, param_step_ptr, slot, n_elems,
        lr, beta1, beta2, adam_eps, per_param_rms_clip, inv_loss_scale,
        param_seed, config_seed,
        DTYPE_CODE=1, BLOCK_1D=BLOCK_1D,
    )


@triton.jit
def sbn_adamw_1d_bf16(
    w_ptr, g_ptr, m_ptr, v_ptr, param_step_ptr, slot, n_elems,
    lr, beta1, beta2, adam_eps, per_param_rms_clip, inv_loss_scale,
    param_seed, config_seed,
    BLOCK_1D: tl.constexpr,
):
    _adamw_1d_impl(
        w_ptr, g_ptr, m_ptr, v_ptr, param_step_ptr, slot, n_elems,
        lr, beta1, beta2, adam_eps, per_param_rms_clip, inv_loss_scale,
        param_seed, config_seed,
        DTYPE_CODE=2, BLOCK_1D=BLOCK_1D,
    )
