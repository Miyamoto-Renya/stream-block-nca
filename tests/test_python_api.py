#!/usr/bin/env python3
"""
Comprehensive zero-PyTorch end-to-end verification tests for the Python API
of StreamBlockNCA-Zero(k2).

Run:
  HSA_OVERRIDE_GFX_VERSION=10.3.0 PYTHONPATH=/home/renya/stream-block-nca/python \
    /home/renya/.miniconda3/envs/bench_env/bin/python /home/renya/stream-block-nca/tests/test_python_api.py
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

# Hard requirement check BEFORE importing stream_block_nca
assert "torch" not in sys.modules, "PyTorch must not be loaded!"

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import numpy as np

from stream_block_nca import (
    HipBuffer,
    HipEvent,
    HipStream,
    SbnError,
    StreamBlockNca,
    hip_device_sync,
    hip_mem_info,
)

assert "torch" not in sys.modules, "Importing stream_block_nca pulled in PyTorch!"


class _CustomCudaArrayWrapper:
    """Minimal __cuda_array_interface__ producer (simulates CuPy/Numba without extra deps)."""

    def __init__(self, buf: HipBuffer, typestr: str = "<f4") -> None:
        self._buf = buf
        self.__cuda_array_interface__ = {
            "shape": buf.shape,
            "typestr": typestr,
            "data": (buf.ptr, False),
            "version": 3,
        }


# Minimal pure-ctypes DLPack producer for testing StreamBlockNca's __dlpack__ consumer
class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER_FN),
]

_PYCAPSULE_NEW = ctypes.pythonapi.PyCapsule_New
_PYCAPSULE_NEW.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_PYCAPSULE_NEW.restype = ctypes.py_object


class _CustomDLPackProducer:
    """Pure-ctypes ROCm DLPack tensor producer (kDLROCM=10) tracking deleter invocation."""

    def __init__(self, buf: HipBuffer) -> None:
        self._buf = buf
        self.deleter_calls = 0
        self._alive = []

    def __dlpack__(self):
        shape_arr = (ctypes.c_int64 * len(self._buf.shape))(*self._buf.shape)
        managed = _DLManagedTensor()
        managed.dl_tensor.data = ctypes.c_void_p(self._buf.ptr)
        managed.dl_tensor.device = _DLDevice(10, 0)  # kDLROCM = 10
        managed.dl_tensor.ndim = len(self._buf.shape)
        managed.dl_tensor.dtype = _DLDataType(2, 32, 1)  # float32
        managed.dl_tensor.shape = shape_arr
        managed.dl_tensor.strides = None
        managed.dl_tensor.byte_offset = 0

        def _deleter(_ptr):
            self.deleter_calls += 1

        cb = _DELETER_FN(_deleter)
        managed.deleter = cb
        self._alive.append((shape_arr, managed, cb))
        return _PYCAPSULE_NEW(ctypes.addressof(managed), b"dltensor", None)


def test_cfl_enforcement_and_properties() -> None:
    # Strict CFL violation must raise SbnError on both HIP and CPU
    for dev in ("hip", "cpu"):
        try:
            StreamBlockNca(alpha_sp=0.35, alpha_dep=0.20, device=dev)
            raise AssertionError(f"Expected ValueError/SbnError for CFL violation on {dev}")
        except (ValueError, SbnError) as e:
            assert "CFL" in str(e) or "cfl" in str(e).lower(), f"unexpected error msg: {e}"

    with StreamBlockNca(lr=3.5e-5, nca_every=2, device="hip") as opt:
        assert opt.device == "hip"
        assert opt.device_arch.startswith("gfx"), f"unexpected arch: {opt.device_arch}"
        assert abs(opt.lr - 3.5e-5) < 1e-9
        opt.lr = 1.25e-4
        assert abs(opt.lr - 1.25e-4) < 1e-9
        assert abs(opt.loss_scale - 1.0) < 1e-9
        opt.loss_scale = 256.0
        assert abs(opt.loss_scale - 256.0) < 1e-6

        h_core = opt.register("model.layers.0.mlp.down_proj.weight", shape=(2048, 8192), dtype="fp16")
        h_emb = opt.register("model.embed_tokens.weight", shape=(32768, 256), dtype="fp16")
        h_vec = opt.register("model.layers.0.input_layernorm.weight", shape=(2048,), dtype="fp32")
        assert opt.param_kind(h_core) == "core2d"
        assert opt.param_kind(h_emb) == "embed2d"
        assert opt.param_kind(h_vec) == "vector1d"
        assert opt.param_count == 3
        assert opt.state_memory_bytes() > 0
        assert opt.scratch_memory_bytes() > 0
    print("[PASS] Python CFL enforcement, properties, and param classification")


def test_hip_vs_cpu_parity_and_all_input_protocols() -> None:
    rng = np.random.default_rng(12345)
    m, n = 130, 195  # non-multiple-of-64 edge case

    w0 = rng.standard_normal((m, n), dtype=np.float32) * 0.25
    grads = [rng.standard_normal((m, n), dtype=np.float32) * 0.02 for _ in range(6)]

    # Reference CPU run
    w_cpu = w0.copy()
    with StreamBlockNca(lr=8e-4, weight_decay=0.01, nca_every=2, device="cpu") as opt_cpu:
        h_cpu = opt_cpu.register("model.layers.0.mlp.w", shape=(m, n), dtype="fp32")
        for g in grads:
            opt_cpu.step_param(h_cpu, w_cpu, g)
            opt_cpu.finalize_step()
        cpu_scalars = opt_cpu.read_layer_scalars(h_cpu)
        cpu_step = opt_cpu.read_param_step(h_cpu)

    # HIP run exercising ALL 5 input protocols across the 6 steps!
    w_hip_buf = HipBuffer.from_numpy(w0)
    with StreamBlockNca(lr=8e-4, weight_decay=0.01, nca_every=2, device="hip") as opt_hip:
        h_hip = opt_hip.register("model.layers.0.mlp.w", shape=(m, n), dtype="fp32")
        with HipStream() as stream:
            # Step 1: HipBuffer
            g0 = HipBuffer.from_numpy(grads[0])
            opt_hip.step_param(h_hip, w_hip_buf, g0, stream=stream)
            opt_hip.finalize_step(stream=stream)

            # Step 2: raw int pointers
            g1 = HipBuffer.from_numpy(grads[1])
            opt_hip.step_param(h_hip, w_hip_buf.data_ptr(), g1.data_ptr(), stream=stream)
            opt_hip.finalize_step(stream=stream)

            # Step 3: __cuda_array_interface__
            g2 = HipBuffer.from_numpy(grads[2])
            opt_hip.step_param(
                h_hip,
                _CustomCudaArrayWrapper(w_hip_buf, "<f4"),
                _CustomCudaArrayWrapper(g2, "<f4"),
                stream=stream,
            )
            opt_hip.finalize_step(stream=stream)

            # Step 4: pure-ctypes __dlpack__ producer
            g3 = HipBuffer.from_numpy(grads[3])
            dl_w = _CustomDLPackProducer(w_hip_buf)
            dl_g = _CustomDLPackProducer(g3)
            opt_hip.step_param(h_hip, dl_w, dl_g, stream=stream)
            opt_hip.finalize_step(stream=stream)
            assert dl_w.deleter_calls == 1 and dl_g.deleter_calls == 1, "DLPack deleter not invoked"

            # Step 5: host numpy.ndarray auto-staged onto HIP!
            stream.synchronize()
            w_host_tmp = w_hip_buf.to_numpy()
            opt_hip.step_param(h_hip, w_host_tmp, grads[4], stream=stream)
            opt_hip.finalize_step(stream=stream)
            w_hip_buf.copy_from_numpy(w_host_tmp)

            # Step 6: step_param_and_free with HipBuffer
            g5 = HipBuffer.from_numpy(grads[5])
            opt_hip.step_param_and_free(h_hip, w_hip_buf, g5, stream=stream)
            opt_hip.finalize_step(stream=stream)
            stream.synchronize()

            hip_scalars = opt_hip.read_layer_scalars(h_hip, stream=stream)
            hip_step = opt_hip.read_param_step(h_hip, stream=stream)
            w_hip_out = w_hip_buf.to_numpy()

    w_hip_buf.free()

    diff_w = float(np.max(np.abs(w_hip_out - w_cpu)))
    diff_e = abs(hip_scalars["e"] - cpu_scalars["e"])
    diff_gb = abs(hip_scalars["gamma_bar"] - cpu_scalars["gamma_bar"])
    assert hip_step == cpu_step == 6
    assert diff_w < 1e-4, f"Python HIP vs CPU W mismatch: {diff_w}"
    assert diff_e < 1e-4, f"Python HIP vs CPU layer_e mismatch: {diff_e}"
    assert diff_gb < 1e-4, f"Python HIP vs CPU gamma_bar mismatch: {diff_gb}"
    print(
        f"[PASS] Python HIP-vs-CPU 6-step parity across all 5 protocols (HipBuffer/int/CAI/DLPack/numpy): max_W_diff={diff_w:.2e}"
    )


def test_python_depth_chain_and_nan_guard() -> None:
    rng = np.random.default_rng(2026)
    m, n = 128, 128
    scales = [0.01, 0.01, 0.0005, 0.20, 0.01, 0.01]

    with StreamBlockNca(lr=5e-4, nca_every=1, device="hip") as opt:
        handles = [
            opt.register(f"model.layers.{i}.mlp.down_proj.weight", shape=(m, n), dtype="fp32")
            for i in range(6)
        ]
        w_bufs = [
            HipBuffer.from_numpy(rng.standard_normal((m, n), dtype=np.float32) * 0.25)
            for _ in range(6)
        ]
        with HipStream() as stream:
            for _ in range(6):
                for i in range(6):
                    g_buf = HipBuffer.from_numpy(
                        rng.standard_normal((m, n), dtype=np.float32) * scales[i]
                    )
                    opt.step_param_and_free(handles[i], w_bufs[i], g_buf, stream=stream)
                opt.finalize_step(stream=stream)
            stream.synchronize()

            scalars = [opt.read_layer_scalars(h, stream=stream) for h in handles]
            assert scalars[2]["de"] > 1.0, f"lagging layer 2 de={scalars[2]['de']}"
            assert scalars[3]["de"] < -1.0, f"spiking layer 3 de={scalars[3]['de']}"
            assert scalars[2]["gamma_bar"] > scalars[3]["gamma_bar"]

            # Inject NaN into layer 0 and verify atomic skip
            w0_before = w_bufs[0].to_numpy()
            step_before = opt.read_param_step(handles[0], stream=stream)
            g_nan = rng.standard_normal((m, n), dtype=np.float32) * 0.01
            g_nan[77, 88] = np.nan
            g_nan_buf = HipBuffer.from_numpy(g_nan)
            opt.step_param(handles[0], w_bufs[0], g_nan_buf, stream=stream)
            stream.synchronize()
            g_nan_buf.free()

            w0_after = w_bufs[0].to_numpy()
            step_after = opt.read_param_step(handles[0], stream=stream)
            assert step_after == step_before
            assert np.array_equal(w0_after, w0_before), "NaN corrupted weights via Python API!"

        for b in w_bufs:
            b.free()
    print("[PASS] Python 6-layer depth coupling + atomic NaN guard verified")


def test_python_streaming_zero_vram_leak_and_events() -> None:
    m, n = 1024, 2048
    with StreamBlockNca(lr=3.5e-5, nca_every=2, device="hip") as opt:
        h = opt.register("model.layers.0.mlp.w", shape=(m, n), dtype="fp16")
        w_buf = HipBuffer((m, n), dtype="fp16", zero=True)
        ev0, ev1 = HipEvent(), HipEvent()
        with HipStream() as stream:
            baseline_free = 0
            ev0.record(stream)
            for step in range(55):
                g_buf = HipBuffer((m, n), dtype="fp16", zero=True)
                opt.step_param_and_free(h, w_buf, g_buf, stream=stream)
                if step == 4:
                    stream.synchronize()
                    baseline_free, _ = hip_mem_info()
            ev1.record(stream)
            ev1.synchronize()
            elapsed_ms = ev1.elapsed_ms_since(ev0)
            final_free, total = hip_mem_info()
            assert opt.read_param_step(h, stream=stream) == 55
        ev0.close()
        ev1.close()
        w_buf.free()
    hip_device_sync()

    leaked = max(0, baseline_free - final_free)
    assert elapsed_ms > 0.0
    assert leaked <= 2 * 1024 * 1024, f"Python streaming VRAM leak: {leaked} bytes"
    print(
        f"[PASS] Python 55-step streaming step_param_and_free: {elapsed_ms:.2f} ms, VRAM leaked={leaked} B (total={total / 1e9:.2f} GB)"
    )


def test_easy_usage_example_subprocess() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    # Run examples/easy_usage.py in a fresh interpreter and assert zero torch imported
    check_code = (
        "import runpy, sys; "
        f"runpy.run_path({str(REPO_ROOT / 'examples' / 'easy_usage.py')!r}, run_name='__main__'); "
        "assert 'torch' not in sys.modules, 'easy_usage.py imported torch!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"easy_usage.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    print("[PASS] examples/easy_usage.py ran cleanly with ZERO torch in sys.modules")


def main() -> None:
    test_cfl_enforcement_and_properties()
    test_hip_vs_cpu_parity_and_all_input_protocols()
    test_python_depth_chain_and_nan_guard()
    test_python_streaming_zero_vram_leak_and_events()
    test_easy_usage_example_subprocess()
    assert "torch" not in sys.modules, "PyTorch appeared in sys.modules during tests!"
    print("\nALL PYTHON API VERIFICATION TESTS PASSED (ZERO PYTORCH CONFIRMED)!")


if __name__ == "__main__":
    main()
