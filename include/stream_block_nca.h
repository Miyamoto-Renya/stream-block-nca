/*
 * StreamBlockNCA-Zero(k2) — C Foreign Function Interface
 *
 * Pure Rust + ROCm HIP streaming GPU optimizer (zero PyTorch).
 * Matches SPEC.md v1.0.
 */

#ifndef STREAM_BLOCK_NCA_H
#define STREAM_BLOCK_NCA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status / error codes */
typedef int32_t sbn_status_t;

#define SBN_OK                     0
#define SBN_ERR_NULL_PTR          -1
#define SBN_ERR_INVALID_CONFIG    -2
#define SBN_ERR_CFL_VIOLATION     -3
#define SBN_ERR_INVALID_HANDLE    -4
#define SBN_ERR_INVALID_ARG       -5
#define SBN_ERR_HIP               -6
#define SBN_ERR_MANIFEST          -7
#define SBN_ERR_UNSUPPORTED_ARCH  -8
#define SBN_ERR_INTERNAL         -99

/* Element storage data types (SPEC.md §2.1) */
#define SBN_DTYPE_FP32 0u
#define SBN_DTYPE_FP16 1u
#define SBN_DTYPE_BF16 2u

/* Parameter regimes (SPEC.md §2.2) */
#define SBN_KIND_VECTOR1D 0u
#define SBN_KIND_CORE2D   1u
#define SBN_KIND_EMBED2D  2u

/* Opaque optimizer handle (supports either HIP GPU or CPU reference backend) */
typedef struct SbnOptimizer SbnOptimizer;

/* Validated hyperparameter configuration (SPEC.md §3, exact C layout: 96 bytes, no padding) */
typedef struct SbnConfig {
    float    lr;
    float    weight_decay;
    float    beta1;
    float    beta2;
    float    eps;
    float    adam_eps;
    float    per_param_rms_clip;
    float    rms_clip;
    float    loss_scale;
    uint32_t nca_every;
    float    beta_u;
    float    beta_rho;
    float    beta_e;
    float    alpha_sp;
    float    alpha_dep;
    float    nca_decay;
    float    w_rho;
    float    w_u;
    float    w_depth;
    float    hier_var_weight;
    float    delta_max;
    float    gain_log_clamp;
    uint64_t seed;
} SbnConfig;

/* Thread-local last error message (never NULL; empty string if none). */
const char* sbn_last_error(void);

/* Populate `out` with SPEC.md §3 defaults. */
sbn_status_t sbn_config_default(SbnConfig* out);

/* Create a ROCm HIP GPU optimizer. `kernel_dir` and `hip_lib_path` may be NULL for auto-discovery. */
sbn_status_t sbn_create_hip(
    const SbnConfig* cfg,
    int32_t device_id,
    const char* kernel_dir,
    const char* hip_lib_path,
    SbnOptimizer** out
);

/* Create a pure-Rust CPU reference optimizer (delegating to `sbn-core`). */
sbn_status_t sbn_create_cpu(
    const SbnConfig* cfg,
    SbnOptimizer** out
);

/* Destroy an optimizer handle and free all associated GPU/CPU state. Safe to pass NULL. */
void sbn_destroy(SbnOptimizer* opt);

/* Register a parameter tensor of logical shape `(rows, cols)` and `dtype` (`SBN_DTYPE_*`). */
sbn_status_t sbn_register_param(
    SbnOptimizer* opt,
    const char* name,
    size_t rows,
    size_t cols,
    uint32_t dtype,
    uint32_t* out_handle
);

/* Query the automatically classified regime (`SBN_KIND_*`) for a registered handle. */
sbn_status_t sbn_param_kind(
    const SbnOptimizer* opt,
    uint32_t handle,
    uint32_t* out_kind
);

/* Number of registered parameters. */
size_t sbn_param_count(const SbnOptimizer* opt);

/* Exact persistent optimizer state bytes (SPEC.md §2.2, excluding shared scratch arena). */
size_t sbn_state_memory_bytes(const SbnOptimizer* opt);

/* Shared reusable GPU scratch arena bytes (0 on CPU backend). */
size_t sbn_scratch_memory_bytes(const SbnOptimizer* opt);

/* Number of completed `finalize_step` calls. */
uint64_t sbn_global_step(const SbnOptimizer* opt);

/* Get/set learning rate at runtime. */
sbn_status_t sbn_set_lr(SbnOptimizer* opt, float lr);
float sbn_get_lr(const SbnOptimizer* opt);

/* Get/set dynamic loss scale at runtime. */
sbn_status_t sbn_set_loss_scale(SbnOptimizer* opt, float loss_scale);
float sbn_get_loss_scale(const SbnOptimizer* opt);

/* Write null-terminated device arch (`"gfx1030"`, `"gfx1032"`, or `"cpu"`) into `buf`. */
sbn_status_t sbn_device_arch(
    const SbnOptimizer* opt,
    char* buf,
    size_t buf_len
);

/*
 * Streaming per-parameter update (ZERO host sync on HIP backend).
 * - HIP backend: `w_ptr` and `g_ptr` are device pointers (`hipDeviceptr_t`), `stream` is `hipStream_t` (NULL = default).
 * - CPU backend: `w_ptr` and `g_ptr` are host pointers (`float*` or `uint16_t*`), `stream` is ignored.
 */
sbn_status_t sbn_step_param(
    SbnOptimizer* opt,
    uint32_t handle,
    void* w_ptr,
    const void* g_ptr,
    void* stream
);

/*
 * HIP backend only: enqueue `sbn_step_param` on `stream` and immediately release `g_dev_ptr` via `hipFree`.
 */
sbn_status_t sbn_step_param_and_free(
    SbnOptimizer* opt,
    uint32_t handle,
    void* w_ptr,
    void* g_dev_ptr,
    void* stream
);

/*
 * Convenience host-buffer step: on CPU acts identically to `sbn_step_param`; on HIP stages
 * host `w_host_ptr` & `g_host_ptr` to GPU, executes the fused kernels on `stream`, syncs,
 * and copies updated weights back into `w_host_ptr`.
 */
sbn_status_t sbn_step_param_host(
    SbnOptimizer* opt,
    uint32_t handle,
    void* w_host_ptr,
    const void* g_host_ptr,
    void* stream
);

/*
 * End-of-step inter-layer 1D Neumann depth Laplacian update (ZERO host sync on HIP after first upload).
 */
sbn_status_t sbn_finalize_step(
    SbnOptimizer* opt,
    void* stream
);

/* Diagnostic readback of per-parameter completed step counter (syncs `stream` on HIP). */
sbn_status_t sbn_read_param_step(
    const SbnOptimizer* opt,
    uint32_t handle,
    void* stream,
    int32_t* out_step
);

/* Diagnostic readback of per-layer depth scalars (syncs `stream` on HIP). Any output pointer may be NULL. */
sbn_status_t sbn_read_layer_scalars(
    const SbnOptimizer* opt,
    uint32_t handle,
    void* stream,
    float* out_e,
    int32_t* out_e_init,
    float* out_gamma_bar,
    float* out_de,
    float* out_dg
);

/* ---------- Minimal HIP Device Memory, Stream & Timing Helpers (Zero-PyTorch C/Python) ---------- */

sbn_status_t sbn_hip_malloc(size_t bytes, void** out_ptr);
sbn_status_t sbn_hip_free(void* ptr);
sbn_status_t sbn_hip_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes);
sbn_status_t sbn_hip_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes);
sbn_status_t sbn_hip_memset_zero(void* dst_dev, size_t bytes);
sbn_status_t sbn_hip_stream_create(void** out_stream);
sbn_status_t sbn_hip_stream_destroy(void* stream);
sbn_status_t sbn_hip_stream_sync(void* stream);
sbn_status_t sbn_hip_device_sync(void);
sbn_status_t sbn_hip_mem_info(size_t* out_free, size_t* out_total);
sbn_status_t sbn_hip_event_create(void** out_event);
sbn_status_t sbn_hip_event_destroy(void* event);
sbn_status_t sbn_hip_event_record(void* event, void* stream);
sbn_status_t sbn_hip_event_sync(void* event);
sbn_status_t sbn_hip_event_elapsed_ms(void* start_event, void* stop_event, float* out_ms);

#ifdef __cplusplus
}
#endif

#endif /* STREAM_BLOCK_NCA_H */
