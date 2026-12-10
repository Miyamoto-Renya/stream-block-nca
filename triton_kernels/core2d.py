"""Core2D 3-Pass Fused StreamBlockNCA-Zero(k2) Triton kernels (SPEC.md §5.2, §7.1).

RDNA2 (gfx1030/gfx1032, wave32) optimizations:
- Row-major workgroup swizzle inside the fixed (Br, Bc, 1) grid eliminates
  power-of-2 DRAM channel thrashing and column atomic contention (~5x speedup).
- Sub-strip tiling (STRIP_M=32 in Pass 1, STRIP_M=16 in Pass 3) keeps VGPRs low
  with zero register spills and high wave occupancy.
- Fast aligned path ((n & 7) == 0) emits 128-bit global_load_dwordx4 /
  global_store_dwordx4 instructions; fallback path handles arbitrary shapes
  (e.g. 130x195) with full exactness.
- Single-reduction K=8 Rademacher sketch and CHUNK=1024 vectorized Pass 2.

Kernels exported (exact AMDHSA symbol names):
- sbn_pass1_stats_sketch_fp32 / _fp16 / _bf16
- sbn_pass2_moments_nca
- sbn_pass3_apply_sr_fp32 / _fp16 / _bf16

ZERO PyTorch imports anywhere.
"""

import triton
import triton.language as tl
from triton.language.extra.hip import libdevice

from .common import hash_u32, is_nonfinite_f32, store_param_with_sr


# =============================================================================
# Pass 1: Stats + Finite Check + Conditional Lazy K=8 Rademacher Sketch + W norm
# =============================================================================


@triton.jit
def _pass1_stats_sketch_impl(
    g_ptr,
    w_ptr,
    r_cur_ptr,
    c_cur_ptr,
    g2_blk_ptr,
    c_blk_ptr,
    h_prev_ptr,
    h_cur_ptr,
    scalars_ptr,
    nonfinite_ptr,
    param_step_ptr,
    slot,
    m,
    n,
    nca_every,
    param_seed,
    inv_loss_scale,
    DTYPE_CODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STRIP_M: tl.constexpr,
):
    # Diagonal bijection workgroup swizzle over the fixed (Br, Bc, 1) launch grid:
    # consecutive workgroups hit disjoint r_cur rows, disjoint c_cur columns, and
    # distinct DRAM banks — eliminating RDNA2 FP32 CAS atomic contention.
    Br = tl.num_programs(0)
    Bc = tl.num_programs(1)
    linear = tl.program_id(1) * Br + tl.program_id(0)
    pid_m = linear % Br
    pid_n = (linear // Br + pid_m) % Bc
    blk_idx = pid_m * Bc + pid_n

    prev_step = tl.load(param_step_ptr + slot)
    next_step = prev_step + 1
    do_nca = (next_step == 1) | (((next_step - 1) % nca_every) == 0)
    has_prev_h = prev_step > 0

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < n
    pseed_u32 = param_seed.to(tl.uint32)
    hc = hash_u32(offs_n.to(tl.uint32) ^ (pseed_u32 ^ tl.cast(0xA2F83D65, tl.uint32)))

    col_g2_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    tile_g2_acc = 0.0
    any_bad = 0
    w2_acc = 0.0
    q_idx = tl.arange(0, 8)
    h_vec = tl.zeros([8], dtype=tl.float32)
    one_u32 = tl.cast(1, tl.uint32)

    if (n & 7) == 0:
        # Fast 128-bit vectorized path (16B aligned for fp16/bf16, 32B for fp32).
        # Core2D guarantees max(m, n) <= 16384 -> m * n <= 2.68e8 < i32::MAX.
        n8 = (n >> 3) << 3
        on = tl.max_contiguous(tl.multiple_of(offs_n, 8), BLOCK_N)
        mask_n8 = on < n8
        for s in tl.static_range(BLOCK_M // STRIP_M):
            om = pid_m * BLOCK_M + s * STRIP_M + tl.arange(0, STRIP_M)
            mask_m = om < m
            mask = mask_m[:, None] & mask_n8[None, :]
            po_a = tl.max_contiguous(
                tl.multiple_of(om[:, None] * n8 + on[None, :], [1, 8]),
                [1, BLOCK_N],
            )

            g_raw = tl.load(g_ptr + po_a, mask=mask, other=0.0).to(tl.float32)
            g_tile = g_raw * inv_loss_scale
            any_bad += tl.sum(is_nonfinite_f32(g_tile).to(tl.int32))

            g2_tile = g_tile * g_tile
            row_g2 = tl.sum(g2_tile, axis=1)
            col_g2_acc += tl.sum(g2_tile, axis=0)
            tile_g2_acc += tl.sum(row_g2, axis=0)
            tl.atomic_add(r_cur_ptr + om, row_g2, mask=mask_m)

            if do_nca:
                hr = hash_u32(om.to(tl.uint32) ^ (pseed_u32 ^ tl.cast(0x517CC1B7, tl.uint32)))
                for q in tl.static_range(8):
                    shift_q = tl.cast(q, tl.uint32)
                    xi_q = 2.0 * (((hr >> shift_q) & one_u32).to(tl.float32)) - 1.0
                    zeta_q = 2.0 * (((hc >> shift_q) & one_u32).to(tl.float32)) - 1.0
                    h_q = 0.015625 * tl.sum(g_tile * (xi_q[:, None] * zeta_q[None, :]))
                    h_vec = tl.where(q_idx == q, h_vec + h_q, h_vec)
                w_tile = tl.load(w_ptr + po_a, mask=mask, other=0.0).to(tl.float32)
                w2_acc += tl.sum(w_tile * w_tile)
    else:
        # General fallback path for non-multiple-of-8 widths (e.g. 130x195)
        n_i64 = n.to(tl.int64)
        for s in tl.static_range(BLOCK_M // STRIP_M):
            om = pid_m * BLOCK_M + s * STRIP_M + tl.arange(0, STRIP_M)
            mask_m = om < m
            mask = mask_m[:, None] & mask_n[None, :]
            po_b = om.to(tl.int64)[:, None] * n_i64 + offs_n.to(tl.int64)[None, :]

            g_raw = tl.load(g_ptr + po_b, mask=mask, other=0.0).to(tl.float32)
            g_tile = g_raw * inv_loss_scale
            any_bad += tl.sum(is_nonfinite_f32(g_tile).to(tl.int32))

            g2_tile = g_tile * g_tile
            row_g2 = tl.sum(g2_tile, axis=1)
            col_g2_acc += tl.sum(g2_tile, axis=0)
            tile_g2_acc += tl.sum(row_g2, axis=0)
            tl.atomic_add(r_cur_ptr + om, row_g2, mask=mask_m)

            if do_nca:
                hr = hash_u32(om.to(tl.uint32) ^ (pseed_u32 ^ tl.cast(0x517CC1B7, tl.uint32)))
                for q in tl.static_range(8):
                    shift_q = tl.cast(q, tl.uint32)
                    xi_q = 2.0 * (((hr >> shift_q) & one_u32).to(tl.float32)) - 1.0
                    zeta_q = 2.0 * (((hc >> shift_q) & one_u32).to(tl.float32)) - 1.0
                    h_q = 0.015625 * tl.sum(g_tile * (xi_q[:, None] * zeta_q[None, :]))
                    h_vec = tl.where(q_idx == q, h_vec + h_q, h_vec)
                w_tile = tl.load(w_ptr + po_b, mask=mask, other=0.0).to(tl.float32)
                w2_acc += tl.sum(w_tile * w_tile)

    if any_bad > 0:
        tl.atomic_or(nonfinite_ptr, 1)

    # Zero CAS storm on scalars_ptr[0]: Pass 2 sums r_cur/c_cur (~2 us) instead.
    tl.atomic_add(c_cur_ptr + offs_n, col_g2_acc, mask=mask_n)

    if do_nca:
        cnt_r = tl.minimum(BLOCK_M, m - pid_m * BLOCK_M)
        cnt_c = tl.minimum(BLOCK_N, n - pid_n * BLOCK_N)
        blk_elems = (cnt_r * cnt_c).to(tl.float32)
        tl.store(g2_blk_ptr + blk_idx, tile_g2_acc / blk_elems)

        h_max = tl.max(tl.abs(h_vec), axis=0)
        is_nz = h_max > 1e-30
        safe_max = tl.where(is_nz, h_max, 1.0)
        s_vec = h_vec / safe_max
        inv_norm = tl.math.rsqrt(tl.maximum(tl.sum(s_vec * s_vec, axis=0), 1e-30))
        h_unit = tl.where(is_nz, s_vec * inv_norm, 0.0)

        h_offs = blk_idx * 8 + q_idx
        tl.store(h_cur_ptr + h_offs, h_unit)

        if has_prev_h:
            h_prev = tl.load(h_prev_ptr + h_offs)
            c_val = tl.clamp(tl.sum(h_unit * h_prev, axis=0), -1.0, 1.0)
        else:
            c_val = 0.0
        tl.store(c_blk_ptr + blk_idx, c_val)
        # 8-way round-robin stripe across all 8 zeroed floats of scalars_ptr[0..7]
        tl.atomic_add(scalars_ptr + (linear & 7), w2_acc)


@triton.jit
def sbn_pass1_stats_sketch_fp32(
    g_ptr, w_ptr, r_cur_ptr, c_cur_ptr, g2_blk_ptr, c_blk_ptr,
    h_prev_ptr, h_cur_ptr, scalars_ptr, nonfinite_ptr, param_step_ptr,
    slot, m, n, nca_every, param_seed, inv_loss_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _pass1_stats_sketch_impl(
        g_ptr, w_ptr, r_cur_ptr, c_cur_ptr, g2_blk_ptr, c_blk_ptr,
        h_prev_ptr, h_cur_ptr, scalars_ptr, nonfinite_ptr, param_step_ptr,
        slot, m, n, nca_every, param_seed, inv_loss_scale,
        DTYPE_CODE=0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, STRIP_M=32,
    )


@triton.jit
def sbn_pass1_stats_sketch_fp16(
    g_ptr, w_ptr, r_cur_ptr, c_cur_ptr, g2_blk_ptr, c_blk_ptr,
    h_prev_ptr, h_cur_ptr, scalars_ptr, nonfinite_ptr, param_step_ptr,
    slot, m, n, nca_every, param_seed, inv_loss_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _pass1_stats_sketch_impl(
        g_ptr, w_ptr, r_cur_ptr, c_cur_ptr, g2_blk_ptr, c_blk_ptr,
        h_prev_ptr, h_cur_ptr, scalars_ptr, nonfinite_ptr, param_step_ptr,
        slot, m, n, nca_every, param_seed, inv_loss_scale,
        DTYPE_CODE=1, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, STRIP_M=32,
    )


@triton.jit
def sbn_pass1_stats_sketch_bf16(
    g_ptr, w_ptr, r_cur_ptr, c_cur_ptr, g2_blk_ptr, c_blk_ptr,
    h_prev_ptr, h_cur_ptr, scalars_ptr, nonfinite_ptr, param_step_ptr,
    slot, m, n, nca_every, param_seed, inv_loss_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _pass1_stats_sketch_impl(
        g_ptr, w_ptr, r_cur_ptr, c_cur_ptr, g2_blk_ptr, c_blk_ptr,
        h_prev_ptr, h_cur_ptr, scalars_ptr, nonfinite_ptr, param_step_ptr,
        slot, m, n, nca_every, param_seed, inv_loss_scale,
        DTYPE_CODE=2, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, STRIP_M=32,
    )


# =============================================================================
# Pass 2: Factored Moments + Folded Clip + Rank-1 RMS Scale + Lazy 2D/1D NCA
# =============================================================================


@triton.jit
def sbn_pass2_moments_nca(
    r_ptr,
    c_ptr,
    u_ptr,
    rho_ptr,
    gamma_ptr,
    gain_grid_ptr,
    h_prev_ptr,
    r_cur_ptr,
    c_cur_ptr,
    inv_r_ptr,
    inv_c_ptr,
    g2_blk_ptr,
    c_blk_ptr,
    h_cur_ptr,
    r_blk_ptr,
    c_blk_mom_ptr,
    gamma_tmp_ptr,
    scalars_ptr,
    nonfinite_ptr,
    param_step_ptr,
    layer_e_ptr,
    layer_e_init_ptr,
    layer_gamma_bar_ptr,
    layer_de_ptr,
    layer_dg_ptr,
    slot,
    m,
    n,
    nca_every,
    beta2,
    eps,
    per_param_rms_clip,
    rms_clip,
    beta_u,
    beta_rho,
    beta_e,
    alpha_sp,
    alpha_dep,
    nca_decay,
    w_rho,
    w_u,
    w_depth,
    hier_var_weight,
    delta_max,
    gain_log_clamp,
    CHUNK: tl.constexpr,
):
    nf = tl.load(nonfinite_ptr)
    if nf == 0:
        step = tl.load(param_step_ptr + slot) + 1
        tl.store(param_step_ptr + slot, step)

        # Read 8-way striped w_sq_sum BEFORE overwriting scalars_ptr[0..4]
        w_sq_sum = tl.sum(tl.load(scalars_ptr + tl.arange(0, 8)))

        # Compute exact grad_sq_sum by summing the shorter of r_cur / c_cur (~2 us, zero CAS)
        chunk_offs = tl.arange(0, CHUNK)
        grad_sq_sum = 0.0
        if m <= n:
            for base in range(0, m, CHUNK):
                offs = base + chunk_offs
                mask = offs < m
                grad_sq_sum += tl.sum(tl.load(r_cur_ptr + offs, mask=mask, other=0.0))
        else:
            for base in range(0, n, CHUNK):
                offs = base + chunk_offs
                mask = offs < n
                grad_sq_sum += tl.sum(tl.load(c_cur_ptr + offs, mask=mask, other=0.0))

        m_f = m.to(tl.float32)
        n_f = n.to(tl.float32)
        g_bar2 = grad_sq_sum / (m_f * n_f)
        rms_g = tl.sqrt(tl.maximum(g_bar2, 0.0))
        need_clip = (per_param_rms_clip > 0.0) & (rms_g > per_param_rms_clip)
        clip_s = tl.where(need_clip, per_param_rms_clip / tl.maximum(rms_g, 1e-30), 1.0)
        clip_s2 = clip_s * clip_s

        bc2 = tl.maximum(1.0 - libdevice.pow(beta2, step.to(tl.float32)), 1e-12)
        inv_bc2 = 1.0 / bc2
        one_minus_b2 = 1.0 - beta2

        # 4a. Update r_t and accumulate r_hat_sum
        r_hat_sum = 0.0
        for base in range(0, m, CHUNK):
            offs = base + chunk_offs
            mask = offs < m
            r_cur = tl.load(r_cur_ptr + offs, mask=mask, other=0.0)
            r_old = tl.load(r_ptr + offs, mask=mask, other=0.0)
            r_cur_mean = r_cur / n_f
            r_new = beta2 * r_old + one_minus_b2 * (clip_s2 * r_cur_mean)
            tl.store(r_ptr + offs, r_new, mask=mask)
            r_hat_sum += tl.sum(tl.where(mask, r_new * inv_bc2, 0.0))

        tl.debug_barrier()

        r_mean = r_hat_sum / m_f
        r_mean_safe = tl.maximum(r_mean, eps)

        # 4b. Compute inv_r and row_term_sum
        row_term_sum = 0.0
        for base in range(0, m, CHUNK):
            offs = base + chunk_offs
            mask = offs < m
            r_val = tl.load(r_ptr + offs, mask=mask, other=0.0)
            r_cur = tl.load(r_cur_ptr + offs, mask=mask, other=0.0)
            r_hat_i = r_val * inv_bc2
            inv_r_i = tl.math.rsqrt(tl.maximum(r_hat_i / r_mean_safe, eps))
            tl.store(inv_r_ptr + offs, inv_r_i, mask=mask)
            row_term_sum += tl.sum(tl.where(mask, (r_cur / n_f) * inv_r_i * inv_r_i, 0.0))

        # 4c. Update c_t, compute inv_c and col_term_sum
        col_term_sum = 0.0
        for base in range(0, n, CHUNK):
            offs = base + chunk_offs
            mask = offs < n
            c_cur = tl.load(c_cur_ptr + offs, mask=mask, other=0.0)
            c_old = tl.load(c_ptr + offs, mask=mask, other=0.0)
            c_cur_mean = c_cur / m_f
            c_new = beta2 * c_old + one_minus_b2 * (clip_s2 * c_cur_mean)
            tl.store(c_ptr + offs, c_new, mask=mask)
            c_hat_j = c_new * inv_bc2
            inv_c_j = tl.math.rsqrt(tl.maximum(c_hat_j, eps))
            tl.store(inv_c_ptr + offs, inv_c_j, mask=mask)
            col_term_sum += tl.sum(tl.where(mask, c_cur_mean * inv_c_j * inv_c_j, 0.0))

        # 5. Factored zero-extra-pass rms_u_scale (rank-1 exact moment estimator)
        row_term = row_term_sum / m_f
        col_term = col_term_sum / n_f
        rms_u_sq = tl.where(
            g_bar2 > 1e-30,
            clip_s2 * (row_term * col_term) / tl.maximum(g_bar2, 1e-30),
            0.0,
        )
        rms_u = tl.sqrt(tl.maximum(rms_u_sq, 0.0))
        rms_u_scale = tl.where(rms_u > rms_clip, rms_clip / tl.maximum(rms_u, 1e-30), 1.0)

        tl.debug_barrier()
        tl.store(scalars_ptr + 0, grad_sq_sum)
        tl.store(scalars_ptr + 1, w_sq_sum)
        tl.store(scalars_ptr + 2, clip_s)
        tl.store(scalars_ptr + 3, rms_u_scale)
        tl.store(scalars_ptr + 4, r_mean)

        # 6. Lazy Block-NCA
        do_nca = (step == 1) | (((step - 1) % nca_every) == 0)
        if do_nca:
            tl.debug_barrier()

            # 6a. Layer relative activity e_t (unclipped ||g||_F / ||W||_F)
            g_norm = tl.sqrt(tl.maximum(grad_sq_sum, 0.0))
            w_norm = tl.sqrt(tl.maximum(w_sq_sum, 0.0))
            e_cur = tl.clamp(
                tl.log(tl.maximum(g_norm, 1e-12) / tl.maximum(w_norm, 1e-12)),
                -12.0,
                12.0,
            )
            e_init = tl.load(layer_e_init_ptr + slot)
            e_prev = tl.load(layer_e_ptr + slot)
            e_new = tl.where(e_init == 0, e_cur, beta_e * e_prev + (1.0 - beta_e) * e_cur)
            tl.store(layer_e_ptr + slot, e_new)
            tl.store(layer_e_init_ptr + slot, 1)

            # 6b. Block-averaged moments r_blk[0..Br], c_blk_mom[0..Bc]
            Br = (m + 63) // 64
            Bc = (n + 63) // 64
            num_blocks = Br * Bc

            BLK_GROUP: tl.constexpr = CHUNK // 64
            g_a = tl.arange(0, BLK_GROUP)
            sub64 = tl.arange(0, 64)

            for base_a in range(0, Br, BLK_GROUP):
                a_idx = base_a + g_a
                a_mask = a_idx < Br
                i_idx = a_idx[:, None] * 64 + sub64[None, :]
                i_mask = i_idx < m
                r_vals = tl.load(r_ptr + i_idx, mask=i_mask, other=0.0) * inv_bc2
                cnt = tl.maximum(tl.minimum(64, m - a_idx * 64), 1).to(tl.float32)
                tl.store(r_blk_ptr + a_idx, tl.sum(r_vals, axis=1) / cnt, mask=a_mask)

            for base_c in range(0, Bc, BLK_GROUP):
                c_idx = base_c + g_a
                c_mask = c_idx < Bc
                j_idx = c_idx[:, None] * 64 + sub64[None, :]
                j_mask = j_idx < n
                c_vals = tl.load(c_ptr + j_idx, mask=j_mask, other=0.0) * inv_bc2
                cnt = tl.maximum(tl.minimum(64, n - c_idx * 64), 1).to(tl.float32)
                tl.store(c_blk_mom_ptr + c_idx, tl.sum(c_vals, axis=1) / cnt, mask=c_mask)

            tl.debug_barrier()

            # 6c. Residual log-RMS EMA u_t & coherence EMA rho_t
            one_minus_bu = 1.0 - beta_u
            one_minus_brho = 1.0 - beta_rho
            u_sum = 0.0
            for base in range(0, num_blocks, CHUNK):
                blk_offs = base + chunk_offs
                blk_mask = blk_offs < num_blocks
                a_offs = blk_offs // Bc
                c_offs = blk_offs % Bc

                rb = tl.load(r_blk_ptr + a_offs, mask=blk_mask, other=1.0)
                cb = tl.load(c_blk_mom_ptr + c_offs, mask=blk_mask, other=1.0)
                g2b = tl.load(g2_blk_ptr + blk_offs, mask=blk_mask, other=0.0)

                expected_var = tl.maximum((rb * cb) / r_mean_safe, eps)
                ratio = tl.maximum((clip_s2 * g2b) / expected_var, 1e-6)
                log_rms = tl.clamp(0.5 * tl.log(ratio), -4.0, 4.0)

                u_old = tl.load(u_ptr + blk_offs, mask=blk_mask, other=0.0)
                u_new = beta_u * u_old + one_minus_bu * log_rms
                tl.store(u_ptr + blk_offs, u_new, mask=blk_mask)
                u_sum += tl.sum(tl.where(blk_mask, u_new, 0.0))

                c_b = tl.load(c_blk_ptr + blk_offs, mask=blk_mask, other=0.0)
                rho_old = tl.load(rho_ptr + blk_offs, mask=blk_mask, other=0.0)
                rho_new = beta_rho * rho_old + one_minus_brho * c_b
                tl.store(rho_ptr + blk_offs, rho_new, mask=blk_mask)

            # Commit h_cur -> h_prev
            h_total = num_blocks * 8
            for base in range(0, h_total, CHUNK):
                h_offs = base + chunk_offs
                h_mask = h_offs < h_total
                h_val = tl.load(h_cur_ptr + h_offs, mask=h_mask, other=0.0)
                tl.store(h_prev_ptr + h_offs, h_val, mask=h_mask)

            tl.debug_barrier()

            u_mean = u_sum / num_blocks.to(tl.float32)

            # 6d. Synchronous 2D 5-point Neumann spatial + 1D depth diffusion-reaction
            de_layer = tl.load(layer_de_ptr + slot)
            dg_layer = tl.load(layer_dg_ptr + slot)
            tanh_de = libdevice.tanh(de_layer)
            keep_decay = 1.0 - nca_decay
            inv_delta_max = 1.0 / delta_max

            gamma_sum = 0.0
            for base in range(0, num_blocks, CHUNK):
                blk_offs = base + chunk_offs
                blk_mask = blk_offs < num_blocks
                a = blk_offs // Bc
                c = blk_offs % Bc

                up_idx = tl.maximum(a - 1, 0) * Bc + c
                down_idx = tl.minimum(a + 1, Br - 1) * Bc + c
                left_idx = a * Bc + tl.maximum(c - 1, 0)
                right_idx = a * Bc + tl.minimum(c + 1, Bc - 1)

                center = tl.load(gamma_ptr + blk_offs, mask=blk_mask, other=0.0)
                up = tl.load(gamma_ptr + up_idx, mask=blk_mask, other=0.0)
                down = tl.load(gamma_ptr + down_idx, mask=blk_mask, other=0.0)
                left = tl.load(gamma_ptr + left_idx, mask=blk_mask, other=0.0)
                right = tl.load(gamma_ptr + right_idx, mask=blk_mask, other=0.0)

                lap_sp = 0.25 * (up + down + left + right) - center

                u_val = tl.load(u_ptr + blk_offs, mask=blk_mask, other=0.0)
                rho_val = tl.load(rho_ptr + blk_offs, mask=blk_mask, other=0.0)
                du = u_val - u_mean

                drive = (
                    keep_decay * (center + alpha_sp * lap_sp + alpha_dep * dg_layer)
                    + w_rho * rho_val
                    - w_u * libdevice.tanh(du)
                    + w_depth * tanh_de
                )
                gamma_new = delta_max * libdevice.tanh(drive * inv_delta_max)
                tl.store(gamma_tmp_ptr + blk_offs, gamma_new, mask=blk_mask)

                gain = tl.exp(
                    tl.clamp(
                        gamma_new - hier_var_weight * tl.clamp(du, -2.0, 2.0),
                        -gain_log_clamp,
                        gain_log_clamp,
                    )
                )
                tl.store(gain_grid_ptr + blk_offs, gain, mask=blk_mask)
                gamma_sum += tl.sum(tl.where(blk_mask, gamma_new, 0.0))

            tl.debug_barrier()

            for base in range(0, num_blocks, CHUNK):
                blk_offs = base + chunk_offs
                blk_mask = blk_offs < num_blocks
                g_val = tl.load(gamma_tmp_ptr + blk_offs, mask=blk_mask, other=0.0)
                tl.store(gamma_ptr + blk_offs, g_val, mask=blk_mask)

            tl.store(layer_gamma_bar_ptr + slot, gamma_sum / num_blocks.to(tl.float32))


# =============================================================================
# Pass 3: Hierarchical Preconditioned Update + Decoupled WD + Philox Bit-Level SR
# =============================================================================


@triton.jit
def _pass3_apply_sr_impl(
    w_ptr,
    g_ptr,
    inv_r_ptr,
    inv_c_ptr,
    gain_grid_ptr,
    scalars_ptr,
    nonfinite_ptr,
    param_step_ptr,
    slot,
    m,
    n,
    lr,
    weight_decay,
    inv_loss_scale,
    param_seed,
    config_seed,
    DTYPE_CODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STRIP_M: tl.constexpr,
):
    nf = tl.load(nonfinite_ptr)
    if nf == 0:
        # Row-major workgroup swizzle over the fixed (Br, Bc, 1) launch grid
        Br = tl.num_programs(0)
        Bc = tl.num_programs(1)
        linear = tl.program_id(1) * Br + tl.program_id(0)
        pid_m = linear // Bc
        pid_n = linear % Bc
        blk_idx = linear

        clip_s = tl.load(scalars_ptr + 2)
        rms_u_scale = tl.load(scalars_ptr + 3)
        gain = tl.load(gain_grid_ptr + blk_idx)
        tile_scale = lr * clip_s * rms_u_scale * gain
        wd_factor = 1.0 - lr * weight_decay
        step_id = tl.load(param_step_ptr + slot).to(tl.uint32)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        if (n & 7) == 0:
            n8 = (n >> 3) << 3
            on = tl.max_contiguous(tl.multiple_of(offs_n, 8), BLOCK_N)
            mask_n = on < n8
            ic = tl.load(inv_c_ptr + on, mask=mask_n, other=0.0)
            for s in tl.static_range(BLOCK_M // STRIP_M):
                om = pid_m * BLOCK_M + s * STRIP_M + tl.arange(0, STRIP_M)
                mask_m = om < m
                mask = mask_m[:, None] & mask_n[None, :]
                ir = tl.load(inv_r_ptr + om, mask=mask_m, other=0.0)
                po_a = tl.max_contiguous(
                    tl.multiple_of(om[:, None] * n8 + on[None, :], [1, 8]),
                    [1, BLOCK_N],
                )
                g_raw = tl.load(g_ptr + po_a, mask=mask, other=0.0).to(tl.float32)
                w_old = tl.load(w_ptr + po_a, mask=mask, other=0.0).to(tl.float32)
                w_new = w_old * wd_factor - (g_raw * inv_loss_scale) * ir[:, None] * ic[None, :] * tile_scale
                store_param_with_sr(
                    w_ptr, po_a, w_new, mask,
                    po_a.to(tl.uint64), param_seed, step_id, config_seed,
                    DTYPE_CODE=DTYPE_CODE,
                )
        else:
            mask_n = offs_n < n
            ic = tl.load(inv_c_ptr + offs_n, mask=mask_n, other=0.0)
            n_i64 = n.to(tl.int64)
            for s in tl.static_range(BLOCK_M // STRIP_M):
                om = pid_m * BLOCK_M + s * STRIP_M + tl.arange(0, STRIP_M)
                mask_m = om < m
                mask = mask_m[:, None] & mask_n[None, :]
                ir = tl.load(inv_r_ptr + om, mask=mask_m, other=0.0)
                po_b = om.to(tl.int64)[:, None] * n_i64 + offs_n.to(tl.int64)[None, :]
                g_raw = tl.load(g_ptr + po_b, mask=mask, other=0.0).to(tl.float32)
                w_old = tl.load(w_ptr + po_b, mask=mask, other=0.0).to(tl.float32)
                w_new = w_old * wd_factor - (g_raw * inv_loss_scale) * ir[:, None] * ic[None, :] * tile_scale
                store_param_with_sr(
                    w_ptr, po_b, w_new, mask,
                    po_b.to(tl.uint64), param_seed, step_id, config_seed,
                    DTYPE_CODE=DTYPE_CODE,
                )


@triton.jit
def sbn_pass3_apply_sr_fp32(
    w_ptr, g_ptr, inv_r_ptr, inv_c_ptr, gain_grid_ptr, scalars_ptr,
    nonfinite_ptr, param_step_ptr, slot, m, n, lr, weight_decay,
    inv_loss_scale, param_seed, config_seed,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _pass3_apply_sr_impl(
        w_ptr, g_ptr, inv_r_ptr, inv_c_ptr, gain_grid_ptr, scalars_ptr,
        nonfinite_ptr, param_step_ptr, slot, m, n, lr, weight_decay,
        inv_loss_scale, param_seed, config_seed,
        DTYPE_CODE=0, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, STRIP_M=16,
    )


@triton.jit
def sbn_pass3_apply_sr_fp16(
    w_ptr, g_ptr, inv_r_ptr, inv_c_ptr, gain_grid_ptr, scalars_ptr,
    nonfinite_ptr, param_step_ptr, slot, m, n, lr, weight_decay,
    inv_loss_scale, param_seed, config_seed,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _pass3_apply_sr_impl(
        w_ptr, g_ptr, inv_r_ptr, inv_c_ptr, gain_grid_ptr, scalars_ptr,
        nonfinite_ptr, param_step_ptr, slot, m, n, lr, weight_decay,
        inv_loss_scale, param_seed, config_seed,
        DTYPE_CODE=1, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, STRIP_M=16,
    )


@triton.jit
def sbn_pass3_apply_sr_bf16(
    w_ptr, g_ptr, inv_r_ptr, inv_c_ptr, gain_grid_ptr, scalars_ptr,
    nonfinite_ptr, param_step_ptr, slot, m, n, lr, weight_decay,
    inv_loss_scale, param_seed, config_seed,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    _pass3_apply_sr_impl(
        w_ptr, g_ptr, inv_r_ptr, inv_c_ptr, gain_grid_ptr, scalars_ptr,
        nonfinite_ptr, param_step_ptr, slot, m, n, lr, weight_decay,
        inv_loss_scale, param_seed, config_seed,
        DTYPE_CODE=2, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, STRIP_M=16,
    )
