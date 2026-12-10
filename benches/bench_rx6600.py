#!/usr/bin/env python3
"""
Zero-PyTorch Python FFI Benchmark on AMD RX 6600 verifying negligible ctypes overhead
relative to the pure-Rust HIP benchmark (`benches/gpu_bench.rs`).

Run:
  HSA_OVERRIDE_GFX_VERSION=10.3.0 PYTHONPATH=/home/renya/stream-block-nca/python \
    /home/renya/.miniconda3/envs/bench_env/bin/python /home/renya/stream-block-nca/benches/bench_rx6600.py
"""

from __future__ import annotations

import sys
from pathlib import Path

assert "torch" not in sys.modules

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import numpy as np

from stream_block_nca import HipBuffer, HipEvent, HipStream, StreamBlockNca, hip_mem_info


def bench_single(label: str, m: int, n: int, dtype: str, warmup: int = 10, iters: int = 40) -> None:
    np_dt = np.float16 if dtype == "fp16" else np.float32
    rng = np.random.default_rng(42)
    w_arr = (rng.standard_normal((m, n), dtype=np.float32) * 0.25).astype(np_dt)
    g_arr = (rng.standard_normal((m, n), dtype=np.float32) * 0.01).astype(np_dt)

    with StreamBlockNca(lr=3.5e-5, weight_decay=0.01, nca_every=2, device="hip") as opt:
        h = opt.register("model.layers.0.mlp.down_proj.weight", shape=(m, n), dtype=dtype)
        w_buf = HipBuffer.from_numpy(w_arr)
        g_buf = HipBuffer.from_numpy(g_arr)
        ev0, ev1 = HipEvent(), HipEvent()
        with HipStream() as stream:
            for _ in range(warmup):
                opt.step_param(h, w_buf, g_buf, stream=stream)
                opt.finalize_step(stream=stream)
            stream.synchronize()

            ev0.record(stream)
            for _ in range(iters):
                opt.step_param(h, w_buf, g_buf, stream=stream)
                opt.finalize_step(stream=stream)
            ev1.record(stream)
            ev1.synchronize()
            avg_ms = ev1.elapsed_ms_since(ev0) / iters

        tensor_bytes = w_arr.nbytes
        alg_bw = (4.5 * tensor_bytes) / (avg_ms * 1e-3) / 1e9
        state_b = opt.state_memory_bytes()
        bpp = state_b / (m * n)
        print(
            f"[Python FFI] {label:<18} {m}x{n:<5} ({dtype.upper()}) | "
            f"{avg_ms:6.3f} ms/step | BW={alg_bw:6.1f} GB/s | state={state_b:>7} B ({bpp:.5} B/p)"
        )
        ev0.close()
        ev1.close()
        w_buf.free()
        g_buf.free()


def bench_85m_python(dtype: str = "fp16", warmup: int = 6, iters: int = 20) -> None:
    np_dt = np.float16 if dtype == "fp16" else np.float32
    layer_specs = [
        ("attn.c_attn.weight", 2304, 768),
        ("attn.c_proj.weight", 768, 768),
        ("mlp.c_fc.weight", 3072, 768),
        ("mlp.c_proj.weight", 768, 3072),
    ]
    rng = np.random.default_rng(7)
    base_pat = (rng.standard_normal((3072, 768), dtype=np.float32) * 0.1).astype(np_dt)
    g_pat = (rng.standard_normal((3072, 768), dtype=np.float32) * 0.01).astype(np_dt)

    with StreamBlockNca(lr=3.5e-5, weight_decay=0.01, nca_every=2, device="hip") as opt:
        handles = []
        w_bufs = []
        total_params = 0
        total_bytes = 0
        for layer in range(12):
            for suffix, r, c in layer_specs:
                h = opt.register(f"transformer.h.{layer}.{suffix}", shape=(r, c), dtype=dtype)
                arr = np.ascontiguousarray(base_pat.ravel()[: r * c].reshape(r, c))
                wb = HipBuffer.from_numpy(arr)
                handles.append(h)
                w_bufs.append(wb)
                total_params += r * c
                total_bytes += arr.nbytes

        g_buf = HipBuffer.from_numpy(g_pat)
        ev0, ev1 = HipEvent(), HipEvent()
        with HipStream() as stream:
            for _ in range(warmup):
                for h, wb in zip(handles, w_bufs):
                    opt.step_param(h, wb.ptr, g_buf.ptr, stream=stream)
                opt.finalize_step(stream=stream)
            stream.synchronize()

            ev0.record(stream)
            for _ in range(iters):
                for h, wb in zip(handles, w_bufs):
                    opt.step_param(h, wb.ptr, g_buf.ptr, stream=stream)
                opt.finalize_step(stream=stream)
            ev1.record(stream)
            ev1.synchronize()
            avg_ms = ev1.elapsed_ms_since(ev0) / iters

        alg_bw = (4.5 * total_bytes) / (avg_ms * 1e-3) / 1e9
        state_b = opt.state_memory_bytes()
        print(
            f"[Python FFI] 12L 85M (48 mats, {dtype.upper()}) | {avg_ms:6.3f} ms/step | "
            f"vs PyTorch BlockNCA (64.70ms): {64.70 / avg_ms:.2f}x | "
            f"vs PyTorch AdamW (39.74ms): {39.74 / avg_ms:.2f}x | "
            f"BW={alg_bw:5.1f} GB/s | state={state_b / (1024*1024):.3f} MiB"
        )
        ev0.close()
        ev1.close()
        g_buf.free()
        for wb in w_bufs:
            wb.free()


def main() -> None:
    free_b, total_b = hip_mem_info()
    print(f"Python FFI RX 6600 Benchmark (ZERO PyTorch) | VRAM: {free_b/1e9:.2f} / {total_b/1e9:.2f} GB")
    bench_single("GPT-2 MLP", 768, 3072, "fp16")
    bench_single("GPT-2 MLP", 768, 3072, "fp32")
    bench_single("EXAONE-1.2B MLP", 2048, 8192, "fp16")
    bench_single("EXAONE-1.2B MLP", 2048, 8192, "fp32")
    bench_85m_python("fp16")
    bench_85m_python("fp32")
    assert "torch" not in sys.modules, "PyTorch was somehow imported!"


if __name__ == "__main__":
    main()
