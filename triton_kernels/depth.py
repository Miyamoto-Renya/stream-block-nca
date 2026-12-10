"""1D Inter-Layer Neumann Depth Laplacian kernel for zero-sync finalize_step (SPEC.md §5.5, §7.1).

Kernel exported (exact AMDHSA symbol name):
- sbn_depth_laplacian

ZERO PyTorch imports anywhere.
"""

import triton
import triton.language as tl


@triton.jit
def sbn_depth_laplacian(
    slot_cur_ptr,
    slot_prev_ptr,
    slot_next_ptr,
    layer_e_ptr,
    layer_e_init_ptr,
    layer_gamma_bar_ptr,
    layer_de_ptr,
    layer_dg_ptr,
    num_chain_entries,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_chain_entries

    cur = tl.load(slot_cur_ptr + offs, mask=mask, other=0)
    prev = tl.load(slot_prev_ptr + offs, mask=mask, other=0)
    nxt = tl.load(slot_next_ptr + offs, mask=mask, other=0)

    init_c = tl.load(layer_e_init_ptr + cur, mask=mask, other=0)
    init_l = tl.load(layer_e_init_ptr + prev, mask=mask, other=0)
    init_r = tl.load(layer_e_init_ptr + nxt, mask=mask, other=0)

    e_c = tl.load(layer_e_ptr + cur, mask=mask, other=0.0)
    e_l_raw = tl.load(layer_e_ptr + prev, mask=mask, other=0.0)
    e_r_raw = tl.load(layer_e_ptr + nxt, mask=mask, other=0.0)

    g_c = tl.load(layer_gamma_bar_ptr + cur, mask=mask, other=0.0)
    g_l_raw = tl.load(layer_gamma_bar_ptr + prev, mask=mask, other=0.0)
    g_r_raw = tl.load(layer_gamma_bar_ptr + nxt, mask=mask, other=0.0)

    e_l = tl.where(init_l != 0, e_l_raw, e_c)
    e_r = tl.where(init_r != 0, e_r_raw, e_c)
    g_l = tl.where(init_l != 0, g_l_raw, g_c)
    g_r = tl.where(init_r != 0, g_r_raw, g_c)

    de = tl.where(init_c != 0, 0.5 * (e_l + e_r) - e_c, 0.0)
    dg = tl.where(init_c != 0, 0.5 * (g_l + g_r) - g_c, 0.0)

    tl.store(layer_de_ptr + cur, de, mask=mask)
    tl.store(layer_dg_ptr + cur, dg, mask=mask)
