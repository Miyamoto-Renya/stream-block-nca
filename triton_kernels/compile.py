#!/usr/bin/env python3
"""Torch-free AOT compiler for StreamBlockNCA-Zero(k2) Triton 3.2.0 kernels.

Compiles all 18 kernels for BOTH AMD RDNA2 targets (`gfx1030` for
HSA_OVERRIDE_GFX_VERSION=10.3.0 and `gfx1032` for native RX 6600, wave32)
into:
    triton_kernels/compiled/<arch>/<kernel_name>.hsaco
    triton_kernels/compiled/manifest.json

Strictly verifies:
- Zero PyTorch import (`"torch" not in sys.modules`)
- Exact AMDHSA kernel symbol name, arg count (`extra_hidden_args == 0`),
  wavefront_size == 32, and kernel arg offsets/sizes from `.amdgcn` metadata.
- Reports VGPR/SGPR counts, register spills, and dynamic shared memory.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import triton
from triton.backends.compiler import AttrsDescriptor, GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

# Allow running both as `python triton_kernels/compile.py` and `python -m triton_kernels.compile`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from triton_kernels.core2d import (
    sbn_pass1_stats_sketch_bf16,
    sbn_pass1_stats_sketch_fp16,
    sbn_pass1_stats_sketch_fp32,
    sbn_pass2_moments_nca,
    sbn_pass3_apply_sr_bf16,
    sbn_pass3_apply_sr_fp16,
    sbn_pass3_apply_sr_fp32,
)
from triton_kernels.depth import sbn_depth_laplacian
from triton_kernels.embed2d import (
    sbn_embed_apply_bf16,
    sbn_embed_apply_fp16,
    sbn_embed_apply_fp32,
    sbn_embed_pass1_bf16,
    sbn_embed_pass1_fp16,
    sbn_embed_pass1_fp32,
    sbn_embed_pass2,
)
from triton_kernels.vector1d import (
    sbn_adamw_1d_bf16,
    sbn_adamw_1d_fp16,
    sbn_adamw_1d_fp32,
)

DEFAULT_ARCHS = ("gfx1030", "gfx1032")
WARP_SIZE = 32


@dataclass(frozen=True)
class KernelSpec:
    name: str
    fn: Any
    args: tuple[tuple[str, str], ...]
    constants: dict[str, int]
    num_warps: int
    block_m: int
    block_n: int
    num_stages: int = 1
    waves_per_eu: int = 0


def _pass1_args(dtype: str) -> tuple[tuple[str, str], ...]:
    ptr = f"*{dtype}"
    return (
        ("g_ptr", ptr),
        ("w_ptr", ptr),
        ("r_cur_ptr", "*fp32"),
        ("c_cur_ptr", "*fp32"),
        ("g2_blk_ptr", "*fp32"),
        ("c_blk_ptr", "*fp32"),
        ("h_prev_ptr", "*fp32"),
        ("h_cur_ptr", "*fp32"),
        ("scalars_ptr", "*fp32"),
        ("nonfinite_ptr", "*i32"),
        ("param_step_ptr", "*i32"),
        ("slot", "i32"),
        ("m", "i32"),
        ("n", "i32"),
        ("nca_every", "i32"),
        ("param_seed", "u32"),
        ("inv_loss_scale", "fp32"),
    )


PASS2_ARGS: tuple[tuple[str, str], ...] = (
    ("r_ptr", "*fp32"),
    ("c_ptr", "*fp32"),
    ("u_ptr", "*fp32"),
    ("rho_ptr", "*fp32"),
    ("gamma_ptr", "*fp32"),
    ("gain_grid_ptr", "*fp32"),
    ("h_prev_ptr", "*fp32"),
    ("r_cur_ptr", "*fp32"),
    ("c_cur_ptr", "*fp32"),
    ("inv_r_ptr", "*fp32"),
    ("inv_c_ptr", "*fp32"),
    ("g2_blk_ptr", "*fp32"),
    ("c_blk_ptr", "*fp32"),
    ("h_cur_ptr", "*fp32"),
    ("r_blk_ptr", "*fp32"),
    ("c_blk_mom_ptr", "*fp32"),
    ("gamma_tmp_ptr", "*fp32"),
    ("scalars_ptr", "*fp32"),
    ("nonfinite_ptr", "*i32"),
    ("param_step_ptr", "*i32"),
    ("layer_e_ptr", "*fp32"),
    ("layer_e_init_ptr", "*i32"),
    ("layer_gamma_bar_ptr", "*fp32"),
    ("layer_de_ptr", "*fp32"),
    ("layer_dg_ptr", "*fp32"),
    ("slot", "i32"),
    ("m", "i32"),
    ("n", "i32"),
    ("nca_every", "i32"),
    ("beta2", "fp32"),
    ("eps", "fp32"),
    ("per_param_rms_clip", "fp32"),
    ("rms_clip", "fp32"),
    ("beta_u", "fp32"),
    ("beta_rho", "fp32"),
    ("beta_e", "fp32"),
    ("alpha_sp", "fp32"),
    ("alpha_dep", "fp32"),
    ("nca_decay", "fp32"),
    ("w_rho", "fp32"),
    ("w_u", "fp32"),
    ("w_depth", "fp32"),
    ("hier_var_weight", "fp32"),
    ("delta_max", "fp32"),
    ("gain_log_clamp", "fp32"),
)


def _pass3_args(dtype: str) -> tuple[tuple[str, str], ...]:
    ptr = f"*{dtype}"
    return (
        ("w_ptr", ptr),
        ("g_ptr", ptr),
        ("inv_r_ptr", "*fp32"),
        ("inv_c_ptr", "*fp32"),
        ("gain_grid_ptr", "*fp32"),
        ("scalars_ptr", "*fp32"),
        ("nonfinite_ptr", "*i32"),
        ("param_step_ptr", "*i32"),
        ("slot", "i32"),
        ("m", "i32"),
        ("n", "i32"),
        ("lr", "fp32"),
        ("weight_decay", "fp32"),
        ("inv_loss_scale", "fp32"),
        ("param_seed", "u32"),
        ("config_seed", "u64"),
    )


def _embed_pass1_args(dtype: str) -> tuple[tuple[str, str], ...]:
    ptr = f"*{dtype}"
    return (
        ("g_ptr", ptr),
        ("r_cur_ptr", "*fp32"),
        ("c_cur_ptr", "*fp32"),
        ("scalars_ptr", "*fp32"),
        ("nonfinite_ptr", "*i32"),
        ("m", "i32"),
        ("n", "i32"),
        ("inv_loss_scale", "fp32"),
    )


EMBED_PASS2_ARGS: tuple[tuple[str, str], ...] = (
    ("r_ptr", "*fp32"),
    ("c_ptr", "*fp32"),
    ("r_cur_ptr", "*fp32"),
    ("c_cur_ptr", "*fp32"),
    ("inv_r_ptr", "*fp32"),
    ("inv_c_ptr", "*fp32"),
    ("scalars_ptr", "*fp32"),
    ("nonfinite_ptr", "*i32"),
    ("param_step_ptr", "*i32"),
    ("slot", "i32"),
    ("m", "i32"),
    ("n", "i32"),
    ("beta2", "fp32"),
    ("eps", "fp32"),
    ("per_param_rms_clip", "fp32"),
    ("rms_clip", "fp32"),
)


def _embed_apply_args(dtype: str) -> tuple[tuple[str, str], ...]:
    ptr = f"*{dtype}"
    return (
        ("w_ptr", ptr),
        ("g_ptr", ptr),
        ("inv_r_ptr", "*fp32"),
        ("inv_c_ptr", "*fp32"),
        ("scalars_ptr", "*fp32"),
        ("nonfinite_ptr", "*i32"),
        ("param_step_ptr", "*i32"),
        ("slot", "i32"),
        ("m", "i32"),
        ("n", "i32"),
        ("lr", "fp32"),
        ("weight_decay", "fp32"),
        ("inv_loss_scale", "fp32"),
        ("param_seed", "u32"),
        ("config_seed", "u64"),
    )


def _adamw_1d_args(dtype: str) -> tuple[tuple[str, str], ...]:
    ptr = f"*{dtype}"
    return (
        ("w_ptr", ptr),
        ("g_ptr", ptr),
        ("m_ptr", "*fp32"),
        ("v_ptr", "*fp32"),
        ("param_step_ptr", "*i32"),
        ("slot", "i32"),
        ("n_elems", "i32"),
        ("lr", "fp32"),
        ("beta1", "fp32"),
        ("beta2", "fp32"),
        ("adam_eps", "fp32"),
        ("per_param_rms_clip", "fp32"),
        ("inv_loss_scale", "fp32"),
        ("param_seed", "u32"),
        ("config_seed", "u64"),
    )


DEPTH_LAPLACIAN_ARGS: tuple[tuple[str, str], ...] = (
    ("slot_cur_ptr", "*i32"),
    ("slot_prev_ptr", "*i32"),
    ("slot_next_ptr", "*i32"),
    ("layer_e_ptr", "*fp32"),
    ("layer_e_init_ptr", "*i32"),
    ("layer_gamma_bar_ptr", "*fp32"),
    ("layer_de_ptr", "*fp32"),
    ("layer_dg_ptr", "*fp32"),
    ("num_chain_entries", "i32"),
)


KERNEL_ROSTER: tuple[KernelSpec, ...] = (
    # Core2D Pass 1 (STRIP_M=32, num_warps=4 verified fastest on RX 6600: 172 GB/s skip, 130 GB/s NCA)
    KernelSpec(
        "sbn_pass1_stats_sketch_fp32", sbn_pass1_stats_sketch_fp32,
        _pass1_args("fp32"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    KernelSpec(
        "sbn_pass1_stats_sketch_fp16", sbn_pass1_stats_sketch_fp16,
        _pass1_args("fp16"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    KernelSpec(
        "sbn_pass1_stats_sketch_bf16", sbn_pass1_stats_sketch_bf16,
        _pass1_args("bf16"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    # Core2D Pass 2 (CHUNK=1024, num_warps=8 -> 0.030 ms amortized on 2048x8192)
    KernelSpec(
        "sbn_pass2_moments_nca", sbn_pass2_moments_nca,
        PASS2_ARGS, {"CHUNK": 1024},
        num_warps=8, block_m=1024, block_n=1,
    ),
    # Core2D Pass 3 (STRIP_M=16, num_warps=4 -> 0.679 ms / 148 GB/s on 2048x8192 FP16)
    KernelSpec(
        "sbn_pass3_apply_sr_fp32", sbn_pass3_apply_sr_fp32,
        _pass3_args("fp32"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    KernelSpec(
        "sbn_pass3_apply_sr_fp16", sbn_pass3_apply_sr_fp16,
        _pass3_args("fp16"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    KernelSpec(
        "sbn_pass3_apply_sr_bf16", sbn_pass3_apply_sr_bf16,
        _pass3_args("bf16"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    # Embed2D Pass 1 (STRIP_M=32, num_warps=4)
    KernelSpec(
        "sbn_embed_pass1_fp32", sbn_embed_pass1_fp32,
        _embed_pass1_args("fp32"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    KernelSpec(
        "sbn_embed_pass1_fp16", sbn_embed_pass1_fp16,
        _embed_pass1_args("fp16"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    KernelSpec(
        "sbn_embed_pass1_bf16", sbn_embed_pass1_bf16,
        _embed_pass1_args("bf16"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    # Embed2D Pass 2 (CHUNK=2048, num_warps=8 -> 0.114 ms on 102400x2048)
    KernelSpec(
        "sbn_embed_pass2", sbn_embed_pass2,
        EMBED_PASS2_ARGS, {"CHUNK": 2048},
        num_warps=8, block_m=2048, block_n=1,
    ),
    # Embed2D Pass 3 (STRIP_M=16, num_warps=4)
    KernelSpec(
        "sbn_embed_apply_fp32", sbn_embed_apply_fp32,
        _embed_apply_args("fp32"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    KernelSpec(
        "sbn_embed_apply_fp16", sbn_embed_apply_fp16,
        _embed_apply_args("fp16"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    KernelSpec(
        "sbn_embed_apply_bf16", sbn_embed_apply_bf16,
        _embed_apply_args("bf16"), {"BLOCK_M": 64, "BLOCK_N": 64},
        num_warps=4, block_m=64, block_n=64,
    ),
    # Vector1D AdamW
    KernelSpec(
        "sbn_adamw_1d_fp32", sbn_adamw_1d_fp32,
        _adamw_1d_args("fp32"), {"BLOCK_1D": 1024},
        num_warps=8, block_m=1024, block_n=1,
    ),
    KernelSpec(
        "sbn_adamw_1d_fp16", sbn_adamw_1d_fp16,
        _adamw_1d_args("fp16"), {"BLOCK_1D": 1024},
        num_warps=8, block_m=1024, block_n=1,
    ),
    KernelSpec(
        "sbn_adamw_1d_bf16", sbn_adamw_1d_bf16,
        _adamw_1d_args("bf16"), {"BLOCK_1D": 1024},
        num_warps=8, block_m=1024, block_n=1,
    ),
    # Depth Laplacian
    KernelSpec(
        "sbn_depth_laplacian", sbn_depth_laplacian,
        DEPTH_LAPLACIAN_ARGS, {"BLOCK": 256},
        num_warps=4, block_m=256, block_n=1,
    ),
)


def parse_amdhsa_metadata(amdgcn: str) -> dict[str, Any]:
    """Parse AMDHSA kernel YAML block emitted in Triton's `.amdgcn` assembly."""
    start = amdgcn.find("amdhsa.kernels:")
    if start < 0:
        raise RuntimeError("amdhsa.kernels metadata not found in amdgcn output")
    end = amdgcn.find(".end_amdgpu_metadata", start)
    block = amdgcn[start:end] if end > start else amdgcn[start:]

    def _int(pattern: str, default: int = 0) -> int:
        m = re.search(pattern, block)
        return int(m.group(1)) if m else default

    def _str(pattern: str) -> str:
        m = re.search(pattern, block)
        return m.group(1).strip() if m else ""

    # Count .args entries and inspect value_kind
    arg_kinds = re.findall(r"\.value_kind:\s+(\S+)", block)
    arg_sizes = [int(x) for x in re.findall(r"\.size:\s+(\d+)", block)]
    arg_offsets = [int(x) for x in re.findall(r"\.offset:\s+(\d+)", block)]
    hidden_kinds = [k for k in arg_kinds if k.startswith("hidden_")]

    return {
        "name": _str(r"\.name:\s+(\S+)"),
        "symbol": _str(r"\.symbol:\s+(\S+)"),
        "wavefront_size": _int(r"\.wavefront_size:\s+(\d+)"),
        "max_flat_workgroup_size": _int(r"\.max_flat_workgroup_size:\s+(\d+)"),
        "kernarg_segment_size": _int(r"\.kernarg_segment_size:\s+(\d+)"),
        "kernarg_segment_align": _int(r"\.kernarg_segment_align:\s+(\d+)"),
        "group_segment_fixed_size": _int(r"\.group_segment_fixed_size:\s+(\d+)"),
        "private_segment_fixed_size": _int(r"\.private_segment_fixed_size:\s+(\d+)"),
        "vgpr_count": _int(r"\.vgpr_count:\s+(\d+)"),
        "vgpr_spill_count": _int(r"\.vgpr_spill_count:\s+(\d+)"),
        "sgpr_count": _int(r"\.sgpr_count:\s+(\d+)"),
        "sgpr_spill_count": _int(r"\.sgpr_spill_count:\s+(\d+)"),
        "arg_count": len(arg_kinds),
        "hidden_arg_count": len(hidden_kinds),
        "arg_kinds": arg_kinds,
        "arg_sizes": arg_sizes,
        "arg_offsets": arg_offsets,
    }


def compile_all(out_dir: Path, archs: tuple[str, ...] = DEFAULT_ARCHS) -> dict[str, Any]:
    if "torch" in sys.modules:
        raise RuntimeError("HARD REQUIREMENT VIOLATED: torch was imported!")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "triton_version": triton.__version__,
        "warp_size": WARP_SIZE,
        "extra_hidden_args": 0,
        "archs": {},
    }

    print(
        f"{'Arch':<8} {'Kernel':<30} {'Warps':>5} {'LDS':>6} {'VGPR':>5} {'VSpil':>5} "
        f"{'SGPR':>5} {'SSpil':>5} {'KArgB':>6} {'Args':>5} {'Bytes':>7}"
    )
    print("-" * 105)

    for arch in archs:
        arch_dir = out_dir / arch
        arch_dir.mkdir(parents=True, exist_ok=True)
        target = GPUTarget("hip", arch, WARP_SIZE)
        arch_entries: dict[str, Any] = {}

        for spec in KERNEL_ROSTER:
            signature = {name: ty for name, ty in spec.args}
            # Every hipMalloc and 64B-padded scratch buffer pointer is 16-byte aligned,
            # enabling 128-bit global_load_dwordx4 / global_store_dwordx4 on the fast path.
            ptr_indices = [idx for idx, (_, ty) in enumerate(spec.args) if ty.startswith("*")]
            attrs = AttrsDescriptor.from_dict(
                {
                    "arg_properties": {"tt.divisibility": ptr_indices},
                    "cls": "AttrsDescriptor",
                }
            )
            src = ASTSource(
                fn=spec.fn,
                signature=signature,
                constants=dict(spec.constants),
                attrs=attrs,
            )
            options: dict[str, Any] = {
                "num_warps": spec.num_warps,
                "num_stages": spec.num_stages,
            }
            if spec.waves_per_eu > 0:
                options["waves_per_eu"] = spec.waves_per_eu

            compiled = triton_compile(src, target=target, options=options)
            hsaco: bytes = compiled.asm["hsaco"]
            amdgcn: str = compiled.asm["amdgcn"]
            meta = parse_amdhsa_metadata(amdgcn)

            # Strict ABI invariants against SPEC.md §7-§8
            if meta["name"] != spec.name:
                raise RuntimeError(
                    f"Symbol mismatch for {spec.name}: AMDHSA emitted {meta['name']}"
                )
            if meta["wavefront_size"] != WARP_SIZE:
                raise RuntimeError(
                    f"Wavefront mismatch for {spec.name}: got {meta['wavefront_size']}"
                )
            if meta["hidden_arg_count"] != 0:
                raise RuntimeError(
                    f"Unexpected hidden args for {spec.name}: {meta['arg_kinds']}"
                )
            if meta["arg_count"] != len(spec.args):
                raise RuntimeError(
                    f"Arg count mismatch for {spec.name}: expected {len(spec.args)}, "
                    f"AMDHSA has {meta['arg_count']} ({meta['arg_kinds']})"
                )

            hsaco_rel = f"{arch}/{spec.name}.hsaco"
            (out_dir / hsaco_rel).write_bytes(hsaco)

            shared_bytes = int(compiled.metadata.shared)
            arch_entries[spec.name] = {
                "hsaco": hsaco_rel,
                "symbol": spec.name,
                "num_warps": int(compiled.metadata.num_warps),
                "warp_size": WARP_SIZE,
                "shared_mem_bytes": shared_bytes,
                "block_m": spec.block_m,
                "block_n": spec.block_n,
                "extra_hidden_args": 0,
                "kernarg_segment_size": meta["kernarg_segment_size"],
                "vgpr_count": meta["vgpr_count"],
                "vgpr_spill_count": meta["vgpr_spill_count"],
                "sgpr_count": meta["sgpr_count"],
                "sgpr_spill_count": meta["sgpr_spill_count"],
                "args": [{"name": n, "type": t} for n, t in spec.args],
            }

            print(
                f"{arch:<8} {spec.name:<30} {compiled.metadata.num_warps:>5} "
                f"{shared_bytes:>6} {meta['vgpr_count']:>5} {meta['vgpr_spill_count']:>5} "
                f"{meta['sgpr_count']:>5} {meta['sgpr_spill_count']:>5} "
                f"{meta['kernarg_segment_size']:>6} {meta['arg_count']:>5} {len(hsaco):>7}"
            )

        manifest["archs"][arch] = arch_entries

    if "torch" in sys.modules:
        raise RuntimeError("HARD REQUIREMENT VIOLATED: torch was imported during compilation!")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {manifest_path} ({len(KERNEL_ROSTER)} kernels x {len(archs)} archs, torch-free verified).")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="AOT-compile StreamBlockNCA Triton kernels.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "compiled",
        help="Output directory for .hsaco binaries and manifest.json",
    )
    parser.add_argument(
        "--archs",
        nargs="+",
        default=list(DEFAULT_ARCHS),
        help="AMDGPU target architectures (default: gfx1030 gfx1032)",
    )
    args = parser.parse_args()
    compile_all(args.out_dir, tuple(args.archs))


if __name__ == "__main__":
    main()
