"""
StreamBlockNCA-Zero(k2) — Zero-PyTorch Python interface.

Backed directly by `libstream_block_nca.so` (pure Rust + AOT Triton `.hsaco` on ROCm HIP)
using only Python's standard library `ctypes` (with optional `numpy` host/device convenience).
"""

from __future__ import annotations

import ctypes
from typing import Any, Optional, Tuple, Union

from ._ffi import (
    KIND_NAMES,
    SBN_DTYPE_BF16,
    SBN_DTYPE_FP16,
    SBN_DTYPE_FP32,
    SbnConfig,
    SbnError,
    check_status,
    load_lib,
)

__all__ = [
    "StreamBlockNca",
    "HipBuffer",
    "HipStream",
    "HipEvent",
    "SbnError",
    "hip_mem_info",
    "hip_device_sync",
    "DTYPE_FP32",
    "DTYPE_FP16",
    "DTYPE_BF16",
]

DTYPE_FP32 = SBN_DTYPE_FP32
DTYPE_FP16 = SBN_DTYPE_FP16
DTYPE_BF16 = SBN_DTYPE_BF16

_DTYPE_TO_CODE = {
    "fp32": SBN_DTYPE_FP32,
    "float32": SBN_DTYPE_FP32,
    "f32": SBN_DTYPE_FP32,
    "fp16": SBN_DTYPE_FP16,
    "float16": SBN_DTYPE_FP16,
    "f16": SBN_DTYPE_FP16,
    "bf16": SBN_DTYPE_BF16,
    "bfloat16": SBN_DTYPE_BF16,
}

_DTYPE_ELEMENT_BYTES = {
    SBN_DTYPE_FP32: 4,
    SBN_DTYPE_FP16: 2,
    SBN_DTYPE_BF16: 2,
}

_DTYPE_TYPESTR = {
    SBN_DTYPE_FP32: "<f4",
    SBN_DTYPE_FP16: "<f2",
    SBN_DTYPE_BF16: "<u2",
}


def _parse_dtype(dtype: Union[str, int, Any]) -> int:
    if isinstance(dtype, int):
        if dtype in _DTYPE_ELEMENT_BYTES:
            return dtype
        raise ValueError(f"unsupported dtype code: {dtype}")
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in _DTYPE_TO_CODE:
            return _DTYPE_TO_CODE[key]
        raise ValueError(f"unsupported dtype string: {dtype!r} (expected fp32, fp16, or bf16)")
    # Support numpy dtype objects (e.g. np.float32, np.dtype('float16')) without requiring numpy
    name = getattr(dtype, "name", None) or getattr(dtype, "__name__", None)
    if isinstance(name, str) and name.lower() in _DTYPE_TO_CODE:
        return _DTYPE_TO_CODE[name.lower()]
    raise ValueError(f"unsupported dtype: {dtype!r}")


def _normalize_shape(shape: Tuple[int, ...]) -> Tuple[int, int]:
    if isinstance(shape, int):
        return (1, int(shape))
    dims = tuple(int(d) for d in shape)
    if len(dims) == 1:
        return (1, dims[0])
    if len(dims) == 2:
        return (dims[0], dims[1])
    raise ValueError(f"expected 1D or 2D shape, got {shape!r}")


# ---------- Minimal DLPack capsule support (pure ctypes, zero external deps) ----------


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

_PYCAPSULE_GET_POINTER = ctypes.pythonapi.PyCapsule_GetPointer
_PYCAPSULE_GET_POINTER.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PYCAPSULE_GET_POINTER.restype = ctypes.c_void_p

_PYCAPSULE_SET_NAME = ctypes.pythonapi.PyCapsule_SetName
_PYCAPSULE_SET_NAME.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PYCAPSULE_SET_NAME.restype = ctypes.c_int

_KDL_CPU = 1
_KDL_CUDA = 2
_KDL_ROCM = 10


class _DLPackLease:
    """Keeps a borrowed DLPack managed tensor alive for the duration of a call."""

    def __init__(self, obj: Any):
        cap = obj.__dlpack__()
        raw_ptr = _PYCAPSULE_GET_POINTER(cap, b"dltensor")
        if not raw_ptr:
            raise ValueError("invalid DLPack capsule")
        # Claim ownership so Python's capsule destructor does not double-free
        _PYCAPSULE_SET_NAME(cap, b"used_dltensor")
        self._managed_ptr = ctypes.cast(raw_ptr, ctypes.POINTER(_DLManagedTensor))
        t = self._managed_ptr.contents.dl_tensor
        self.ptr = int(t.data or 0) + int(t.byte_offset)
        self.is_gpu = t.device.device_type in (_KDL_ROCM, _KDL_CUDA)
        self.is_cpu = t.device.device_type == _KDL_CPU

    def release(self) -> None:
        if self._managed_ptr:
            deleter = self._managed_ptr.contents.deleter
            if deleter:
                deleter(self._managed_ptr)
            self._managed_ptr = None

    def __enter__(self) -> "_DLPackLease":
        return self

    def __exit__(self, *args: Any) -> None:
        self.release()


def _is_c_contiguous(shape: Tuple[int, ...], strides: Optional[Tuple[int, ...]], itemsize: int) -> bool:
    if strides is None:
        return True
    expected = []
    acc = itemsize
    for dim in reversed(shape):
        expected.append(acc)
        acc *= dim
    expected.reverse()
    return tuple(strides) == tuple(expected)


def _extract_array_ptr(obj: Any) -> Tuple[int, bool, Optional[_DLPackLease]]:
    """
    Resolve an array/buffer/pointer argument into `(address, is_device_ptr, optional_lease)`.

    Supports:
    - `int` (raw device pointer on HIP, or raw host address on CPU)
    - `HipBuffer`
    - `__cuda_array_interface__` objects (CuPy, Numba, custom GPU buffers)
    - `__dlpack__` producers (pure ctypes DLPack consumer, zero PyTorch)
    - `numpy.ndarray` / `__array_interface__` host arrays
    """
    if isinstance(obj, int):
        return (obj, True, None)
    if isinstance(obj, HipBuffer):
        return (obj.ptr, True, None)

    cai = getattr(obj, "__cuda_array_interface__", None)
    if isinstance(cai, dict) and "data" in cai:
        itemsize = int(cai["typestr"][2:])
        if not _is_c_contiguous(cai["shape"], cai.get("strides"), itemsize):
            raise ValueError("__cuda_array_interface__ array must be C-contiguous")
        return (int(cai["data"][0]), True, None)

    ai = getattr(obj, "__array_interface__", None)
    if isinstance(ai, dict) and "data" in ai:
        itemsize = int(ai["typestr"][2:])
        if not _is_c_contiguous(ai["shape"], ai.get("strides"), itemsize):
            raise ValueError("host numpy array must be C-contiguous (use np.ascontiguousarray)")
        return (int(ai["data"][0]), False, None)

    if hasattr(obj, "__dlpack__"):
        lease = _DLPackLease(obj)
        return (lease.ptr, lease.is_gpu, lease)

    if hasattr(obj, "data_ptr") and callable(obj.data_ptr):
        return (int(obj.data_ptr()), True, None)

    raise TypeError(
        f"unsupported tensor/pointer type {type(obj).__name__}; expected int pointer, "
        "HipBuffer, numpy.ndarray, __cuda_array_interface__, or __dlpack__ object"
    )


def _stream_ptr(stream: Union[int, "HipStream", None]) -> int:
    if stream is None:
        return 0
    if isinstance(stream, HipStream):
        return stream.ptr
    return int(stream)


# ---------- Zero-PyTorch HIP GPU Buffer / Stream / Event Helpers ----------


def hip_mem_info() -> Tuple[int, int]:
    """Return `(free_bytes, total_bytes)` on the active HIP GPU."""
    lib = load_lib()
    free_b = ctypes.c_size_t(0)
    total_b = ctypes.c_size_t(0)
    check_status(lib, lib.sbn_hip_mem_info(ctypes.byref(free_b), ctypes.byref(total_b)))
    return (int(free_b.value), int(total_b.value))


def hip_device_sync() -> None:
    """Synchronize the active HIP device."""
    lib = load_lib()
    check_status(lib, lib.sbn_hip_device_sync())


class HipStream:
    """RAII wrapper around a ROCm `hipStream_t` (zero PyTorch)."""

    def __init__(self) -> None:
        self._lib = load_lib()
        raw = ctypes.c_void_p(0)
        check_status(self._lib, self._lib.sbn_hip_stream_create(ctypes.byref(raw)))
        self._ptr = int(raw.value or 0)

    @property
    def ptr(self) -> int:
        return self._ptr

    def synchronize(self) -> None:
        if self._ptr:
            check_status(self._lib, self._lib.sbn_hip_stream_sync(ctypes.c_void_p(self._ptr)))

    def close(self) -> None:
        if self._ptr:
            ptr, self._ptr = self._ptr, 0
            self._lib.sbn_hip_stream_destroy(ctypes.c_void_p(ptr))

    def __enter__(self) -> "HipStream":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class HipEvent:
    """RAII wrapper around a ROCm `hipEvent_t` for accurate GPU timing."""

    def __init__(self) -> None:
        self._lib = load_lib()
        raw = ctypes.c_void_p(0)
        check_status(self._lib, self._lib.sbn_hip_event_create(ctypes.byref(raw)))
        self._ptr = int(raw.value or 0)

    @property
    def ptr(self) -> int:
        return self._ptr

    def record(self, stream: Union[int, HipStream, None] = None) -> None:
        check_status(
            self._lib,
            self._lib.sbn_hip_event_record(
                ctypes.c_void_p(self._ptr), ctypes.c_void_p(_stream_ptr(stream))
            ),
        )

    def synchronize(self) -> None:
        check_status(self._lib, self._lib.sbn_hip_event_sync(ctypes.c_void_p(self._ptr)))

    def elapsed_ms_since(self, start: "HipEvent") -> float:
        ms = ctypes.c_float(0.0)
        check_status(
            self._lib,
            self._lib.sbn_hip_event_elapsed_ms(
                ctypes.c_void_p(start._ptr), ctypes.c_void_p(self._ptr), ctypes.byref(ms)
            ),
        )
        return float(ms.value)

    def close(self) -> None:
        if self._ptr:
            ptr, self._ptr = self._ptr, 0
            self._lib.sbn_hip_event_destroy(ctypes.c_void_p(ptr))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class HipBuffer:
    """
    Zero-PyTorch RAII GPU device buffer exposing `__cuda_array_interface__` and `.data_ptr()`.

    Makes it effortless to allocate, upload, step, time, and read back GPU tensors directly
    from `numpy` without ever importing PyTorch or CuPy.
    """

    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: Union[str, int, Any] = "fp32",
        *,
        zero: bool = False,
    ) -> None:
        self._lib = load_lib()
        self.shape = tuple(int(d) for d in (shape if isinstance(shape, tuple) else (shape,)))
        self.dtype_code = _parse_dtype(dtype)
        n_elems = 1
        for d in self.shape:
            n_elems *= d
        self.nbytes = n_elems * _DTYPE_ELEMENT_BYTES[self.dtype_code]
        raw = ctypes.c_void_p(0)
        check_status(self._lib, self._lib.sbn_hip_malloc(self.nbytes, ctypes.byref(raw)))
        self._ptr = int(raw.value or 0)
        if zero and self.nbytes > 0:
            check_status(self._lib, self._lib.sbn_hip_memset_zero(ctypes.c_void_p(self._ptr), self.nbytes))

    @classmethod
    def from_numpy(cls, arr: Any, dtype: Optional[Union[str, int]] = None) -> "HipBuffer":
        """Allocate a GPU `HipBuffer` and copy a C-contiguous `numpy.ndarray` to the GPU."""
        import numpy as np

        arr_c = np.ascontiguousarray(arr)
        if dtype is None:
            if arr_c.dtype == np.float32:
                dtype_code = SBN_DTYPE_FP32
            elif arr_c.dtype == np.float16:
                dtype_code = SBN_DTYPE_FP16
            elif arr_c.dtype == np.uint16:
                dtype_code = SBN_DTYPE_BF16
            else:
                raise ValueError(f"unsupported numpy dtype {arr_c.dtype}; pass fp32, fp16, or bf16/uint16")
        else:
            dtype_code = _parse_dtype(dtype)
        buf = cls(arr_c.shape, dtype_code)
        buf.copy_from_numpy(arr_c)
        return buf

    @property
    def ptr(self) -> int:
        if not self._ptr and self.nbytes > 0:
            raise RuntimeError("HipBuffer has already been freed")
        return self._ptr

    def data_ptr(self) -> int:
        return self.ptr

    @property
    def __cuda_array_interface__(self) -> dict:
        return {
            "shape": self.shape,
            "typestr": _DTYPE_TYPESTR[self.dtype_code],
            "data": (self.ptr, False),
            "version": 3,
        }

    def copy_from_numpy(self, arr: Any) -> None:
        import numpy as np

        arr_c = np.ascontiguousarray(arr)
        if arr_c.nbytes != self.nbytes:
            raise ValueError(f"numpy array byte size {arr_c.nbytes} != HipBuffer size {self.nbytes}")
        check_status(
            self._lib,
            self._lib.sbn_hip_memcpy_h2d(
                ctypes.c_void_p(self.ptr), ctypes.c_void_p(arr_c.ctypes.data), self.nbytes
            ),
        )

    def to_numpy(self) -> Any:
        import numpy as np

        np_dtype = {
            SBN_DTYPE_FP32: np.float32,
            SBN_DTYPE_FP16: np.float16,
            SBN_DTYPE_BF16: np.uint16,
        }[self.dtype_code]
        out = np.empty(self.shape, dtype=np_dtype)
        check_status(
            self._lib,
            self._lib.sbn_hip_memcpy_d2h(
                ctypes.c_void_p(out.ctypes.data), ctypes.c_void_p(self.ptr), self.nbytes
            ),
        )
        return out

    def _mark_consumed(self) -> int:
        ptr = self.ptr
        self._ptr = 0
        self.nbytes = 0
        return ptr

    def free(self) -> None:
        if self._ptr:
            ptr, self._ptr = self._ptr, 0
            self._lib.sbn_hip_free(ctypes.c_void_p(ptr))

    def __enter__(self) -> "HipBuffer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.free()

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass


# ---------- Main StreamBlockNca Optimizer Class ----------


class StreamBlockNca:
    """
    Ultra-low-memory streaming GPU/CPU optimizer implementing `StreamBlockNCA-Zero(k2)`.

    Example:
        ```python
        from stream_block_nca import StreamBlockNca

        opt = StreamBlockNca(lr=3.5e-5, nca_every=2, device="hip")
        h = opt.register("model.layers.0.mlp.down_proj.weight", shape=(2048, 8192), dtype="fp16")
        opt.step_param(h, w_ptr, g_ptr)
        opt.finalize_step()
        ```
    """

    def __init__(
        self,
        *,
        lr: float = 3.5e-5,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-16,
        adam_eps: float = 1e-8,
        per_param_rms_clip: float = 0.003,
        rms_clip: float = 1.0,
        loss_scale: float = 1.0,
        nca_every: int = 2,
        beta_u: float = 0.9,
        beta_rho: float = 0.85,
        beta_e: float = 0.9,
        alpha_sp: float = 0.20,
        alpha_dep: float = 0.15,
        nca_decay: float = 0.08,
        w_rho: float = 0.45,
        w_u: float = 0.15,
        w_depth: float = 0.25,
        hier_var_weight: float = 0.50,
        delta_max: float = 0.50,
        gain_log_clamp: float = 1.5,
        seed: int = 0x5342_4E30_2026_0001,
        device: str = "hip",
        device_id: int = 0,
        kernel_dir: Optional[str] = None,
        hip_lib_path: Optional[str] = None,
    ) -> None:
        self._lib = load_lib()
        self._handle = ctypes.c_void_p(0)
        dev_spec = device.strip().lower()
        if ":" in dev_spec:
            dev_kind, idx_str = dev_spec.split(":", 1)
            device_id = int(idx_str)
            self._device = dev_kind
        else:
            self._device = dev_spec

        cfg = SbnConfig()
        check_status(self._lib, self._lib.sbn_config_default(ctypes.byref(cfg)))
        cfg.lr = float(lr)
        cfg.weight_decay = float(weight_decay)
        cfg.beta1 = float(beta1)
        cfg.beta2 = float(beta2)
        cfg.eps = float(eps)
        cfg.adam_eps = float(adam_eps)
        cfg.per_param_rms_clip = float(per_param_rms_clip)
        cfg.rms_clip = float(rms_clip)
        cfg.loss_scale = float(loss_scale)
        cfg.nca_every = int(nca_every)
        cfg.beta_u = float(beta_u)
        cfg.beta_rho = float(beta_rho)
        cfg.beta_e = float(beta_e)
        cfg.alpha_sp = float(alpha_sp)
        cfg.alpha_dep = float(alpha_dep)
        cfg.nca_decay = float(nca_decay)
        cfg.w_rho = float(w_rho)
        cfg.w_u = float(w_u)
        cfg.w_depth = float(w_depth)
        cfg.hier_var_weight = float(hier_var_weight)
        cfg.delta_max = float(delta_max)
        cfg.gain_log_clamp = float(gain_log_clamp)
        cfg.seed = int(seed)

        if self._device in ("hip", "rocm", "gpu"):
            self._device = "hip"
            kdir_b = kernel_dir.encode("utf-8") if kernel_dir else None
            hlib_b = hip_lib_path.encode("utf-8") if hip_lib_path else None
            rc = self._lib.sbn_create_hip(
                ctypes.byref(cfg),
                int(device_id),
                kdir_b,
                hlib_b,
                ctypes.byref(self._handle),
            )
            check_status(self._lib, rc)
        elif self._device == "cpu":
            rc = self._lib.sbn_create_cpu(ctypes.byref(cfg), ctypes.byref(self._handle))
            check_status(self._lib, rc)
        else:
            raise ValueError(f"unsupported device {device!r}; expected 'hip' or 'cpu'")

    def _require_open(self) -> ctypes.c_void_p:
        if not self._handle or not self._handle.value:
            raise RuntimeError("StreamBlockNca optimizer has been closed")
        return self._handle

    def register(
        self,
        name: str,
        shape: Tuple[int, ...],
        dtype: Union[str, int, Any] = "fp32",
    ) -> int:
        """Register a parameter tensor and return its integer `ParamHandle`."""
        rows, cols = _normalize_shape(shape)
        dtype_code = _parse_dtype(dtype)
        out_handle = ctypes.c_uint32(0)
        rc = self._lib.sbn_register_param(
            self._require_open(),
            name.encode("utf-8"),
            rows,
            cols,
            dtype_code,
            ctypes.byref(out_handle),
        )
        check_status(self._lib, rc)
        return int(out_handle.value)

    register_param = register

    def param_kind(self, handle: int) -> str:
        """Return the classified regime (`'core2d'`, `'embed2d'`, or `'vector1d'`)."""
        out_kind = ctypes.c_uint32(0)
        rc = self._lib.sbn_param_kind(
            self._require_open(), int(handle), ctypes.byref(out_kind)
        )
        check_status(self._lib, rc)
        return KIND_NAMES[int(out_kind.value)]

    def step_param(
        self,
        handle: int,
        w: Any,
        g: Any,
        stream: Union[int, HipStream, None] = None,
    ) -> None:
        """
        Execute a streaming parameter update.

        Accepts raw `int` pointers, `HipBuffer`, `numpy.ndarray`, `__cuda_array_interface__`,
        or `__dlpack__` objects.
        - On `device="hip"` with device pointers/buffers: ZERO host sync!
        - On `device="hip"` with host `numpy.ndarray`: automatically stages to GPU and copies
          the updated weights back into `w` in-place.
        - On `device="cpu"` with `numpy.ndarray`: updates `w` in-place using `sbn-core`.
        """
        w_addr, w_is_dev, w_lease = _extract_array_ptr(w)
        g_addr, g_is_dev, g_lease = _extract_array_ptr(g)
        try:
            st = ctypes.c_void_p(_stream_ptr(stream))
            if self._device == "hip":
                if w_is_dev and g_is_dev:
                    rc = self._lib.sbn_step_param(
                        self._require_open(),
                        int(handle),
                        ctypes.c_void_p(w_addr),
                        ctypes.c_void_p(g_addr),
                        st,
                    )
                elif (not w_is_dev) and (not g_is_dev):
                    rc = self._lib.sbn_step_param_host(
                        self._require_open(),
                        int(handle),
                        ctypes.c_void_p(w_addr),
                        ctypes.c_void_p(g_addr),
                        st,
                    )
                else:
                    raise TypeError(
                        "w and g must both reside on GPU (HipBuffer/int/__cuda_array_interface__) "
                        "or both reside on host (numpy.ndarray)"
                    )
            else:
                rc = self._lib.sbn_step_param(
                    self._require_open(),
                    int(handle),
                    ctypes.c_void_p(w_addr),
                    ctypes.c_void_p(g_addr),
                    st,
                )
            check_status(self._lib, rc)
        finally:
            if w_lease is not None:
                w_lease.release()
            if g_lease is not None:
                g_lease.release()

    def step_param_and_free(
        self,
        handle: int,
        w: Any,
        g_buf: Union[HipBuffer, int],
        stream: Union[int, HipStream, None] = None,
    ) -> None:
        """
        HIP backend: enqueue the parameter update on `stream` and immediately free `g_buf`.
        """
        w_addr, w_is_dev, w_lease = _extract_array_ptr(w)
        if not w_is_dev:
            if w_lease is not None:
                w_lease.release()
            raise TypeError("w must be a GPU device pointer or HipBuffer")
        try:
            if isinstance(g_buf, HipBuffer):
                g_addr = g_buf._mark_consumed()
            elif isinstance(g_buf, int):
                g_addr = g_buf
            else:
                raise TypeError("g_buf must be a HipBuffer or raw int device pointer")
            rc = self._lib.sbn_step_param_and_free(
                self._require_open(),
                int(handle),
                ctypes.c_void_p(w_addr),
                ctypes.c_void_p(g_addr),
                ctypes.c_void_p(_stream_ptr(stream)),
            )
            check_status(self._lib, rc)
        finally:
            if w_lease is not None:
                w_lease.release()

    def finalize_step(self, stream: Union[int, HipStream, None] = None) -> None:
        """Update inter-layer 1D Neumann depth Laplacians across module chains and advance step."""
        rc = self._lib.sbn_finalize_step(
            self._require_open(), ctypes.c_void_p(_stream_ptr(stream))
        )
        check_status(self._lib, rc)

    def state_memory_bytes(self) -> int:
        """Exact persistent optimizer state bytes (SPEC.md §2.2)."""
        return int(self._lib.sbn_state_memory_bytes(self._require_open()))

    def scratch_memory_bytes(self) -> int:
        """Reusable GPU scratch arena bytes (0 on CPU)."""
        return int(self._lib.sbn_scratch_memory_bytes(self._require_open()))

    @property
    def param_count(self) -> int:
        return int(self._lib.sbn_param_count(self._require_open()))

    @property
    def global_step(self) -> int:
        return int(self._lib.sbn_global_step(self._require_open()))

    @property
    def lr(self) -> float:
        return float(self._lib.sbn_get_lr(self._require_open()))

    @lr.setter
    def lr(self, value: float) -> None:
        check_status(self._lib, self._lib.sbn_set_lr(self._require_open(), float(value)))

    @property
    def loss_scale(self) -> float:
        return float(self._lib.sbn_get_loss_scale(self._require_open()))

    @loss_scale.setter
    def loss_scale(self, value: float) -> None:
        check_status(
            self._lib, self._lib.sbn_set_loss_scale(self._require_open(), float(value))
        )

    @property
    def device(self) -> str:
        return self._device

    @property
    def device_arch(self) -> str:
        buf = ctypes.create_string_buffer(64)
        check_status(self._lib, self._lib.sbn_device_arch(self._require_open(), buf, 64))
        return buf.value.decode("utf-8")

    def read_param_step(
        self, handle: int, stream: Union[int, HipStream, None] = None
    ) -> int:
        """Read completed step count for `handle` (syncs `stream` on HIP)."""
        out = ctypes.c_int32(0)
        rc = self._lib.sbn_read_param_step(
            self._require_open(),
            int(handle),
            ctypes.c_void_p(_stream_ptr(stream)),
            ctypes.byref(out),
        )
        check_status(self._lib, rc)
        return int(out.value)

    def read_layer_scalars(
        self, handle: int, stream: Union[int, HipStream, None] = None
    ) -> dict:
        """Read per-layer depth coupling scalars (`e`, `e_init`, `gamma_bar`, `de`, `dg`)."""
        e = ctypes.c_float(0.0)
        e_init = ctypes.c_int32(0)
        gamma_bar = ctypes.c_float(0.0)
        de = ctypes.c_float(0.0)
        dg = ctypes.c_float(0.0)
        rc = self._lib.sbn_read_layer_scalars(
            self._require_open(),
            int(handle),
            ctypes.c_void_p(_stream_ptr(stream)),
            ctypes.byref(e),
            ctypes.byref(e_init),
            ctypes.byref(gamma_bar),
            ctypes.byref(de),
            ctypes.byref(dg),
        )
        check_status(self._lib, rc)
        return {
            "e": float(e.value),
            "e_init": int(e_init.value),
            "gamma_bar": float(gamma_bar.value),
            "de": float(de.value),
            "dg": float(dg.value),
        }

    def close(self) -> None:
        if self._handle and self._handle.value:
            h = self._handle
            self._handle = ctypes.c_void_p(0)
            self._lib.sbn_destroy(h)

    def __enter__(self) -> "StreamBlockNca":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
