#!/usr/bin/env python3
"""
Easy zero-PyTorch Python usage example for StreamBlockNCA-Zero(k2).

Run on RX 6600 with:
    PYTHONPATH=python HSA_OVERRIDE_GFX_VERSION=10.3.0 \
        /home/renya/.miniconda3/envs/bench_env/bin/python examples/easy_usage.py
"""

from __future__ import annotations

import sys
import numpy as np

from stream_block_nca import HipBuffer, HipStream, StreamBlockNca


def main() -> None:
    assert "torch" not in sys.modules, "PyTorch must never be imported!"

    # 1. Create the streaming GPU optimizer on AMD ROCm HIP
    opt = StreamBlockNca(lr=3.5e-5, nca_every=2, per_param_rms_clip=0.003, device="hip")
    print(f"StreamBlockNca initialized on device={opt.device} (arch={opt.device_arch})")

    # 2. Register a realistic 2048x8192 FP16 MLP projection + 1D norm
    mlp_h = opt.register("model.layers.0.mlp.down_proj.weight", shape=(2048, 8192), dtype="fp16")
    norm_h = opt.register("model.layers.0.post_attention_layernorm.weight", shape=(2048,), dtype="fp32")

    n_mlp = 2048 * 8192
    state_bytes = opt.state_memory_bytes()
    print(
        f"Registered 2 params ({opt.param_kind(mlp_h)}, {opt.param_kind(norm_h)}) | "
        f"persistent state = {state_bytes:,} B ({state_bytes / n_mlp:.5f} B/param on 2048x8192)"
    )

    # 3. Allocate GPU buffers directly via zero-PyTorch HipBuffer (or pass raw int ptrs / numpy)
    rng = np.random.default_rng(42)
    w_mlp = HipBuffer.from_numpy((rng.standard_normal((2048, 8192)) * 0.02).astype(np.float16))
    w_norm = HipBuffer.from_numpy(np.ones((2048,), dtype=np.float32))

    with HipStream() as stream:
        for step in range(4):
            g_mlp = HipBuffer.from_numpy(
                (rng.standard_normal((2048, 8192)) * 0.005).astype(np.float16)
            )
            g_norm = HipBuffer.from_numpy(
                (rng.standard_normal((2048,)) * 0.002).astype(np.float32)
            )

            # Zero-sync streaming step + immediate gradient release
            opt.step_param_and_free(mlp_h, w_mlp, g_mlp, stream=stream)
            opt.step_param_and_free(norm_h, w_norm, g_norm, stream=stream)
            opt.finalize_step(stream=stream)

        stream.synchronize()

    w_mlp_out = w_mlp.to_numpy()
    w_norm_out = w_norm.to_numpy()
    print(
        f"Completed {opt.global_step} GPU steps | "
        f"mlp finite={bool(np.isfinite(w_mlp_out).all())} | "
        f"norm[0]={float(w_norm_out[0]):.6f}"
    )

    # 4. Also demonstrate direct numpy convenience on CPU backend
    cpu_opt = StreamBlockNca(lr=1e-3, nca_every=2, device="cpu")
    h_cpu = cpu_opt.register("model.layers.0.mlp.proj.weight", shape=(64, 64), dtype="fp32")
    w_np = np.ones((64, 64), dtype=np.float32)
    g_np = np.full((64, 64), 0.01, dtype=np.float32)
    cpu_opt.step_param(h_cpu, w_np, g_np)
    cpu_opt.finalize_step()
    print(f"CPU numpy convenience step OK | w_np[0,0]={float(w_np[0, 0]):.6f}")

    assert "torch" not in sys.modules, "PyTorch must never be imported!"
    opt.close()
    cpu_opt.close()


if __name__ == "__main__":
    main()
