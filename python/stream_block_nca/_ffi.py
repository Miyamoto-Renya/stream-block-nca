"""Pure-stdlib ctypes bindings for `libstream_block_nca.so` (ZERO PyTorch)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

SBN_OK = 0
SBN_ERR_NULL_PTR = -1
SBN_ERR_INVALID_CONFIG = -2
SBN_ERR_CFL_VIOLATION = -3
SBN_ERR_INVALID_HANDLE = -4
SBN_ERR_INVALID_ARG = -5
SBN_ERR_HIP = -6
SBN_ERR_MANIFEST = -7
SBN_ERR_UNSUPPORTED_ARCH = -8
SBN_ERR_INTERNAL = -99

SBN_DTYPE_FP32 = 0
SBN_DTYPE_FP16 = 1
SBN_DTYPE_BF16 = 2

SBN_KIND_VECTOR1D = 0
SBN_KIND_CORE2D = 1
SBN_KIND_EMBED2D = 2

KIND_NAMES = {
    SBN_KIND_VECTOR1D: "vector1d",
    SBN_KIND_CORE2D: "core2d",
    SBN_KIND_EMBED2D: "embed2d",
}


class SbnConfig(ctypes.Structure):
    """Exact C ABI layout of `struct SbnConfig` (96 bytes, zero padding)."""

    _fields_ = [
        ("lr", ctypes.c_float),
        ("weight_decay", ctypes.c_float),
        ("beta1", ctypes.c_float),
        ("beta2", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("adam_eps", ctypes.c_float),
        ("per_param_rms_clip", ctypes.c_float),
        ("rms_clip", ctypes.c_float),
        ("loss_scale", ctypes.c_float),
        ("nca_every", ctypes.c_uint32),
        ("beta_u", ctypes.c_float),
        ("beta_rho", ctypes.c_float),
        ("beta_e", ctypes.c_float),
        ("alpha_sp", ctypes.c_float),
        ("alpha_dep", ctypes.c_float),
        ("nca_decay", ctypes.c_float),
        ("w_rho", ctypes.c_float),
        ("w_u", ctypes.c_float),
        ("w_depth", ctypes.c_float),
        ("hier_var_weight", ctypes.c_float),
        ("delta_max", ctypes.c_float),
        ("gain_log_clamp", ctypes.c_float),
        ("seed", ctypes.c_uint64),
    ]


class SbnError(RuntimeError):
    """Error raised by the native `libstream_block_nca.so` runtime."""

    def __init__(self, code: int, message: str):
        self.code = code
        super().__init__(f"[sbn error {code}] {message}")


_LIB: Optional[ctypes.CDLL] = None


def _candidate_lib_paths() -> list[str]:
    paths: list[str] = []
    env_lib = os.environ.get("SBN_FFI_LIB")
    if env_lib:
        paths.append(env_lib)

    pkg_dir = Path(__file__).resolve().parent
    # python/stream_block_nca -> repo root
    repo_root = pkg_dir.parent.parent
    paths.append(str(repo_root / "target" / "release" / "libstream_block_nca.so"))
    paths.append(str(repo_root / "target" / "debug" / "libstream_block_nca.so"))
    paths.append(str(pkg_dir / "libstream_block_nca.so"))
    paths.append("libstream_block_nca.so")
    return paths


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_size_t = ctypes.c_size_t
    c_int32 = ctypes.c_int32
    c_uint32 = ctypes.c_uint32
    c_uint64 = ctypes.c_uint64
    c_float = ctypes.c_float
    p_cfg = ctypes.POINTER(SbnConfig)

    lib.sbn_last_error.argtypes = []
    lib.sbn_last_error.restype = c_char_p

    lib.sbn_config_default.argtypes = [p_cfg]
    lib.sbn_config_default.restype = c_int32

    lib.sbn_create_hip.argtypes = [
        p_cfg,
        c_int32,
        c_char_p,
        c_char_p,
        ctypes.POINTER(c_void_p),
    ]
    lib.sbn_create_hip.restype = c_int32

    lib.sbn_create_cpu.argtypes = [p_cfg, ctypes.POINTER(c_void_p)]
    lib.sbn_create_cpu.restype = c_int32

    lib.sbn_destroy.argtypes = [c_void_p]
    lib.sbn_destroy.restype = None

    lib.sbn_register_param.argtypes = [
        c_void_p,
        c_char_p,
        c_size_t,
        c_size_t,
        c_uint32,
        ctypes.POINTER(c_uint32),
    ]
    lib.sbn_register_param.restype = c_int32

    lib.sbn_param_kind.argtypes = [c_void_p, c_uint32, ctypes.POINTER(c_uint32)]
    lib.sbn_param_kind.restype = c_int32

    lib.sbn_param_count.argtypes = [c_void_p]
    lib.sbn_param_count.restype = c_size_t

    lib.sbn_state_memory_bytes.argtypes = [c_void_p]
    lib.sbn_state_memory_bytes.restype = c_size_t

    lib.sbn_scratch_memory_bytes.argtypes = [c_void_p]
    lib.sbn_scratch_memory_bytes.restype = c_size_t

    lib.sbn_global_step.argtypes = [c_void_p]
    lib.sbn_global_step.restype = c_uint64

    lib.sbn_set_lr.argtypes = [c_void_p, c_float]
    lib.sbn_set_lr.restype = c_int32

    lib.sbn_get_lr.argtypes = [c_void_p]
    lib.sbn_get_lr.restype = c_float

    lib.sbn_set_loss_scale.argtypes = [c_void_p, c_float]
    lib.sbn_set_loss_scale.restype = c_int32

    lib.sbn_get_loss_scale.argtypes = [c_void_p]
    lib.sbn_get_loss_scale.restype = c_float

    lib.sbn_device_arch.argtypes = [c_void_p, ctypes.c_char_p, c_size_t]
    lib.sbn_device_arch.restype = c_int32

    lib.sbn_step_param.argtypes = [c_void_p, c_uint32, c_void_p, c_void_p, c_void_p]
    lib.sbn_step_param.restype = c_int32

    lib.sbn_step_param_and_free.argtypes = [c_void_p, c_uint32, c_void_p, c_void_p, c_void_p]
    lib.sbn_step_param_and_free.restype = c_int32

    lib.sbn_step_param_host.argtypes = [c_void_p, c_uint32, c_void_p, c_void_p, c_void_p]
    lib.sbn_step_param_host.restype = c_int32

    lib.sbn_finalize_step.argtypes = [c_void_p, c_void_p]
    lib.sbn_finalize_step.restype = c_int32

    lib.sbn_read_param_step.argtypes = [
        c_void_p,
        c_uint32,
        c_void_p,
        ctypes.POINTER(c_int32),
    ]
    lib.sbn_read_param_step.restype = c_int32

    lib.sbn_read_layer_scalars.argtypes = [
        c_void_p,
        c_uint32,
        c_void_p,
        ctypes.POINTER(c_float),
        ctypes.POINTER(c_int32),
        ctypes.POINTER(c_float),
        ctypes.POINTER(c_float),
        ctypes.POINTER(c_float),
    ]
    lib.sbn_read_layer_scalars.restype = c_int32

    # HIP helpers
    lib.sbn_hip_malloc.argtypes = [c_size_t, ctypes.POINTER(c_void_p)]
    lib.sbn_hip_malloc.restype = c_int32

    lib.sbn_hip_free.argtypes = [c_void_p]
    lib.sbn_hip_free.restype = c_int32

    lib.sbn_hip_memcpy_h2d.argtypes = [c_void_p, c_void_p, c_size_t]
    lib.sbn_hip_memcpy_h2d.restype = c_int32

    lib.sbn_hip_memcpy_d2h.argtypes = [c_void_p, c_void_p, c_size_t]
    lib.sbn_hip_memcpy_d2h.restype = c_int32

    lib.sbn_hip_memset_zero.argtypes = [c_void_p, c_size_t]
    lib.sbn_hip_memset_zero.restype = c_int32

    lib.sbn_hip_stream_create.argtypes = [ctypes.POINTER(c_void_p)]
    lib.sbn_hip_stream_create.restype = c_int32

    lib.sbn_hip_stream_destroy.argtypes = [c_void_p]
    lib.sbn_hip_stream_destroy.restype = c_int32

    lib.sbn_hip_stream_sync.argtypes = [c_void_p]
    lib.sbn_hip_stream_sync.restype = c_int32

    lib.sbn_hip_device_sync.argtypes = []
    lib.sbn_hip_device_sync.restype = c_int32

    lib.sbn_hip_mem_info.argtypes = [ctypes.POINTER(c_size_t), ctypes.POINTER(c_size_t)]
    lib.sbn_hip_mem_info.restype = c_int32

    lib.sbn_hip_event_create.argtypes = [ctypes.POINTER(c_void_p)]
    lib.sbn_hip_event_create.restype = c_int32

    lib.sbn_hip_event_destroy.argtypes = [c_void_p]
    lib.sbn_hip_event_destroy.restype = c_int32

    lib.sbn_hip_event_record.argtypes = [c_void_p, c_void_p]
    lib.sbn_hip_event_record.restype = c_int32

    lib.sbn_hip_event_sync.argtypes = [c_void_p]
    lib.sbn_hip_event_sync.restype = c_int32

    lib.sbn_hip_event_elapsed_ms.argtypes = [c_void_p, c_void_p, ctypes.POINTER(c_float)]
    lib.sbn_hip_event_elapsed_ms.restype = c_int32


def load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    errors: list[str] = []
    for path in _candidate_lib_paths():
        try:
            lib = ctypes.CDLL(path)
            _bind_signatures(lib)
            _LIB = lib
            return lib
        except OSError as exc:
            errors.append(f"{path}: {exc}")
    raise RuntimeError(
        "Failed to load libstream_block_nca.so (build with `cargo build --release` first). "
        f"Searched: {'; '.join(errors)}"
    )


def check_status(lib: ctypes.CDLL, rc: int) -> None:
    if rc != SBN_OK:
        raw = lib.sbn_last_error()
        msg = raw.decode("utf-8", errors="replace") if raw else f"error code {rc}"
        if rc in (SBN_ERR_INVALID_CONFIG, SBN_ERR_CFL_VIOLATION, SBN_ERR_INVALID_ARG):
            raise ValueError(msg)
        raise SbnError(rc, msg)
