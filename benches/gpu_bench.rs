//! Real AMD RX 6600 GPU Performance Benchmark for StreamBlockNCA-Zero(k2) (ZERO PyTorch).
//!
//! Measures exact HIP event latency (ms/step), NCA vs cached step breakdown, effective HBM
//! bandwidth (GB/s), persistent optimizer state memory (bytes & B/param), and live VRAM usage on:
//!   1. Single 768x3072 (GPT-2 MLP, FP16 & FP32)
//!   2. Single 2048x8192 (EXAONE-1.2B MLP, FP16 & FP32)
//!   3. Full synthetic 12-layer 85M model (48 Core2D matrices, FP16 & FP32) vs PyTorch baselines
//!   4. Full synthetic 30-layer EXAONE-1.2B (1.28B params, 272 tensors, FP16) live on 8 GiB RX 6600!
//!
//! Run:
//!   HSA_OVERRIDE_GFX_VERSION=10.3.0 cargo run --release --manifest-path benches/Cargo.toml

use std::sync::Arc;
use std::time::Instant;

use sbn_core::{Config, DType, f32_to_f16_rne, philox4x32_10};
use sbn_hip::{DeviceBuffer, HipEventHandle, HipStreamHandle, StreamBlockNca};

const PYTORCH_BLOCK_NCA_85M_MS: f64 = 64.70;
const PYTORCH_ADAMW_85M_MS: f64 = 39.74;

/// Fill a GPU buffer with realistic non-zero pseudo-random finite values (avoids zero-buffer artifacts).
fn fill_device_nonzero(
    buf: &mut DeviceBuffer,
    dtype: DType,
    seed: u64,
    scale: f32,
) {
    let chunk_bytes = (4 * 1024 * 1024).min(buf.len_bytes()).max(64);
    match dtype {
        DType::Fp32 => {
            let n = chunk_bytes / 4;
            let pat: Vec<f32> = (0..n)
                .map(|i| {
                    let r = philox4x32_10(seed, i as u64);
                    (((r >> 8) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0) * scale
                })
                .collect();
            let mut off = 0usize;
            while off < buf.len_bytes() {
                let rem_elems = (buf.len_bytes() - off) / 4;
                let take = rem_elems.min(pat.len());
                buf.copy_subrange_from_host(off, &pat[..take]).unwrap();
                off += take * 4;
            }
        }
        DType::Fp16 => {
            let n = chunk_bytes / 2;
            let pat: Vec<u16> = (0..n)
                .map(|i| {
                    let r = philox4x32_10(seed, i as u64);
                    let v = (((r >> 8) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0) * scale;
                    f32_to_f16_rne(v)
                })
                .collect();
            let mut off = 0usize;
            while off < buf.len_bytes() {
                let rem_elems = (buf.len_bytes() - off) / 2;
                let take = rem_elems.min(pat.len());
                buf.copy_subrange_from_host(off, &pat[..take]).unwrap();
                off += take * 2;
            }
        }
        DType::Bf16 => unreachable!(),
    }
}

fn bench_single_matrix(label: &str, m: usize, n: usize, dtype: DType, warmup: usize, iters: usize) {
    let cfg = Config::builder()
        .lr(3.5e-5)
        .weight_decay(0.01)
        .nca_every(2)
        .per_param_rms_clip(0.003)
        .build()
        .unwrap();

    let mut opt = StreamBlockNca::new(cfg).unwrap();
    let drv = Arc::clone(opt.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();
    let ev_start = HipEventHandle::create(Arc::clone(&drv)).unwrap();
    let ev_stop = HipEventHandle::create(Arc::clone(&drv)).unwrap();

    let h = opt
        .register_param("model.layers.0.mlp.down_proj.weight", m, n, dtype)
        .unwrap();
    opt.prepare_topology().unwrap();

    let n_elems = m * n;
    let tensor_bytes = n_elems * dtype.element_bytes();
    let mut w_buf = DeviceBuffer::alloc(Arc::clone(&drv), tensor_bytes).unwrap();
    let mut g_buf = DeviceBuffer::alloc(Arc::clone(&drv), tensor_bytes).unwrap();
    fill_device_nonzero(&mut w_buf, dtype, 101, 0.25);
    fill_device_nonzero(&mut g_buf, dtype, 202, 0.01);

    // Warmup (even number so we enter timed loop at a clean k=2 cycle boundary: next step is NCA!)
    let warmup_even = warmup + (warmup % 2);
    for _ in 0..warmup_even {
        opt.step_param_bufs(h, &mut w_buf, &g_buf, stream.raw()).unwrap();
        opt.finalize_step(stream.raw()).unwrap();
    }
    stream.synchronize().unwrap();

    // Measure average across `iters` (must be even for exact 50/50 NCA/cached k=2 cycle)
    let iters_even = iters + (iters % 2);
    ev_start.record(stream.raw()).unwrap();
    for _ in 0..iters_even {
        opt.step_param_bufs(h, &mut w_buf, &g_buf, stream.raw()).unwrap();
        opt.finalize_step(stream.raw()).unwrap();
    }
    ev_stop.record(stream.raw()).unwrap();
    ev_stop.synchronize().unwrap();
    let total_ms = ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64;
    let avg_ms = total_ms / iters_even as f64;

    // Separate NCA vs cached step breakdown (alternating pairs)
    let mut nca_sum = 0.0_f64;
    let mut cached_sum = 0.0_f64;
    let pairs = 10;
    for _ in 0..pairs {
        // Next step is odd -> do_nca = true
        ev_start.record(stream.raw()).unwrap();
        opt.step_param_bufs(h, &mut w_buf, &g_buf, stream.raw()).unwrap();
        ev_stop.record(stream.raw()).unwrap();
        ev_stop.synchronize().unwrap();
        nca_sum += ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64;

        // Next step is even -> do_nca = false (cached gain_grid)
        ev_start.record(stream.raw()).unwrap();
        opt.step_param_bufs(h, &mut w_buf, &g_buf, stream.raw()).unwrap();
        ev_stop.record(stream.raw()).unwrap();
        ev_stop.synchronize().unwrap();
        cached_sum += ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64;
    }
    let nca_ms = nca_sum / pairs as f64;
    let cached_ms = cached_sum / pairs as f64;

    // Effective HBM bandwidth:
    // - Algorithmic 3-pass traffic: Pass1 reads G (+ W on do_nca), Pass3 reads G, reads W, writes W
    //   => cached = 4 * tensor_bytes, NCA = 5 * tensor_bytes, k=2 avg = 4.5 * tensor_bytes
    // - 3x minimal RW equivalent (read W + read G + write W) for AdamW comparison
    let alg_bw_gbs = (4.5 * tensor_bytes as f64) / (avg_ms * 1e-3) / 1e9;
    let eq3_bw_gbs = (3.0 * tensor_bytes as f64) / (avg_ms * 1e-3) / 1e9;
    let state_b = opt.state_memory_bytes();
    let bpp = state_b as f64 / n_elems as f64;

    println!(
        "{label:<26} | {m}x{n:<5} ({:>4}) | avg={avg_ms:6.3} ms (nca={nca_ms:6.3} ms, cached={cached_ms:6.3} ms) | BW={alg_bw_gbs:6.1} GB/s (3x-eq={eq3_bw_gbs:5.1}) | state={state_b:>7} B ({bpp:.5} B/p)",
        dtype.kernel_suffix().to_uppercase(),
    );
}

fn bench_85m_12layer(dtype: DType) {
    let cfg = Config::builder()
        .lr(3.5e-5)
        .weight_decay(0.01)
        .nca_every(2)
        .per_param_rms_clip(0.003)
        .build()
        .unwrap();

    let mut opt = StreamBlockNca::new(cfg).unwrap();
    let drv = Arc::clone(opt.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();
    let ev_start = HipEventHandle::create(Arc::clone(&drv)).unwrap();
    let ev_stop = HipEventHandle::create(Arc::clone(&drv)).unwrap();

    // Exact 12-layer 85M GPT-2 core model: 48 matrices = 84,934,656 params
    let layer_specs = [
        ("attn.c_attn.weight", 2304usize, 768usize),
        ("attn.c_proj.weight", 768, 768),
        ("mlp.c_fc.weight", 3072, 768),
        ("mlp.c_proj.weight", 768, 3072),
    ];

    let mut handles = Vec::with_capacity(48);
    let mut w_bufs = Vec::with_capacity(48);
    let mut total_params = 0usize;
    let mut total_tensor_bytes = 0usize;
    let mut max_tensor_bytes = 0usize;

    for layer in 0..12 {
        for &(suffix, r, c) in &layer_specs {
            let name = format!("transformer.h.{layer}.{suffix}");
            let h = opt.register_param(&name, r, c, dtype).unwrap();
            let tb = r * c * dtype.element_bytes();
            let mut wb = DeviceBuffer::alloc(Arc::clone(&drv), tb).unwrap();
            fill_device_nonzero(&mut wb, dtype, 1000 + handles.len() as u64, 0.15);
            handles.push(h);
            w_bufs.push(wb);
            total_params += r * c;
            total_tensor_bytes += tb;
            max_tensor_bytes = max_tensor_bytes.max(tb);
        }
    }
    opt.prepare_topology().unwrap();

    // Streaming grad buffer (1 reusable buffer sized to largest layer grad, modeling zero-overhead streaming backward)
    let mut g_stream_buf = DeviceBuffer::alloc(Arc::clone(&drv), max_tensor_bytes).unwrap();
    fill_device_nonzero(&mut g_stream_buf, dtype, 9999, 0.01);

    // Warmup 6 steps (3 full k=2 cycles)
    for _ in 0..6 {
        for (h, wb) in handles.iter().zip(w_bufs.iter_mut()) {
            unsafe {
                opt.step_param_raw(*h, wb.as_ptr(), g_stream_buf.as_ptr(), stream.raw())
                    .unwrap();
            }
        }
        opt.finalize_step(stream.raw()).unwrap();
    }
    stream.synchronize().unwrap();

    let iters = 20;
    let t0 = Instant::now();
    ev_start.record(stream.raw()).unwrap();
    for _ in 0..iters {
        for (h, wb) in handles.iter().zip(w_bufs.iter_mut()) {
            unsafe {
                opt.step_param_raw(*h, wb.as_ptr(), g_stream_buf.as_ptr(), stream.raw())
                    .unwrap();
            }
        }
        opt.finalize_step(stream.raw()).unwrap();
    }
    ev_stop.record(stream.raw()).unwrap();
    ev_stop.synchronize().unwrap();
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let gpu_ms = ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64 / iters as f64;

    let alg_bw = (4.5 * total_tensor_bytes as f64) / (gpu_ms * 1e-3) / 1e9;
    let eq3_bw = (3.0 * total_tensor_bytes as f64) / (gpu_ms * 1e-3) / 1e9;
    let state_b = opt.state_memory_bytes();
    let scratch_b = opt.scratch_memory_bytes();
    let bpp = state_b as f64 / total_params as f64;
    let speedup_vs_pt_nca = PYTORCH_BLOCK_NCA_85M_MS / gpu_ms;
    let speedup_vs_pt_adamw = PYTORCH_ADAMW_85M_MS / gpu_ms;

    println!(
        "\n--- Full 12-Layer 85M Model (48 Core2D matrices, {} params, {}) ---",
        total_params,
        dtype.kernel_suffix().to_uppercase()
    );
    println!(
        "  Step latency      : {gpu_ms:.3} ms/step (GPU events) | {wall_ms:.3} ms/step (host wall)"
    );
    println!(
        "  Speedup vs baselines: {speedup_vs_pt_nca:.2}x faster than PyTorch BlockNCA-zero-diag (64.70 ms) | {speedup_vs_pt_adamw:.2}x vs PyTorch AdamW (39.74 ms)"
    );
    println!(
        "  Effective HBM BW  : {alg_bw:.1} GB/s (4.5x algorithmic traffic) | {eq3_bw:.1} GB/s (3x-RW equivalent)"
    );
    println!(
        "  Optimizer State   : {:.3} MiB ({state_b} B = {bpp:.5} B/param) | Scratch Arena: {:.3} MiB",
        state_b as f64 / (1024.0 * 1024.0),
        scratch_b as f64 / (1024.0 * 1024.0),
    );
}

fn bench_exaone_1_2b_fp16() {
    let cfg = Config::builder()
        .lr(3.5e-5)
        .weight_decay(0.01)
        .nca_every(2)
        .per_param_rms_clip(0.003)
        .build()
        .unwrap();

    let mut opt = StreamBlockNca::new(cfg).unwrap();
    let drv = Arc::clone(opt.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();
    let ev_start = HipEventHandle::create(Arc::clone(&drv)).unwrap();
    let ev_stop = HipEventHandle::create(Arc::clone(&drv)).unwrap();

    let (free_before, total_vram) = drv.mem_get_info().unwrap();

    // Exact 30-layer EXAONE-1.2B architecture (1.28B params total, ALL resident on 8 GiB RX 6600!):
    // - 30 layers x (q: 2048x2048, k: 512x2048, v: 512x2048, o: 2048x2048, gate: 4096x2048, up: 4096x2048, down: 2048x4096) = 210 Core2D (1.070B)
    // - 1 tied embed_tokens.weight (102400x2048) = 1 Embed2D (209.7M)
    // - 61 RMSNorm weights (1x2048) = 61 Vector1D (124.9K)
    // Grand Total = 272 params, 1,279,387,648 (1.28B) params!
    let layer_core_specs = [
        ("self_attn.q_proj.weight", 2048usize, 2048usize),
        ("self_attn.k_proj.weight", 512, 2048),
        ("self_attn.v_proj.weight", 512, 2048),
        ("self_attn.o_proj.weight", 2048, 2048),
        ("mlp.gate_proj.weight", 4096, 2048),
        ("mlp.up_proj.weight", 4096, 2048),
        ("mlp.down_proj.weight", 2048, 4096),
    ];

    let mut body_handles = Vec::with_capacity(271);
    let mut body_w_bufs = Vec::with_capacity(271);
    let mut body_params = 0usize;
    let mut body_bytes = 0usize;
    let mut body_core_bytes = 0usize;
    let mut body_1d_bytes = 0usize;

    // Reusable 16 MiB FP16 non-zero pattern on host for fast initialization
    let pat_elems = 8 * 1024 * 1024;
    let pat_w: Vec<u16> = (0..pat_elems)
        .map(|i| {
            let r = philox4x32_10(0xE12B, i as u64);
            f32_to_f16_rne((((r >> 8) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0) * 0.1)
        })
        .collect();
    let pat_g: Vec<u16> = (0..pat_elems)
        .map(|i| {
            let r = philox4x32_10(0x612B, i as u64);
            f32_to_f16_rne((((r >> 8) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0) * 0.01)
        })
        .collect();

    let copy_pat = |buf: &mut DeviceBuffer, pat: &[u16]| {
        let mut off = 0usize;
        while off < buf.len_bytes() {
            let rem = (buf.len_bytes() - off) / 2;
            let take = rem.min(pat.len());
            buf.copy_subrange_from_host(off, &pat[..take]).unwrap();
            off += take * 2;
        }
    };

    for layer in 0..30 {
        for &(suffix, r, c) in &layer_core_specs {
            let name = format!("model.layers.{layer}.{suffix}");
            let h = opt.register_param(&name, r, c, DType::Fp16).unwrap();
            let tb = r * c * 2;
            let mut wb = DeviceBuffer::alloc(Arc::clone(&drv), tb).unwrap();
            copy_pat(&mut wb, &pat_w);
            body_handles.push(h);
            body_w_bufs.push(wb);
            body_params += r * c;
            body_bytes += tb;
            body_core_bytes += tb;
        }
        for &norm_name in &["input_layernorm.weight", "post_attention_layernorm.weight"] {
            let name = format!("model.layers.{layer}.{norm_name}");
            let h = opt.register_param(&name, 1, 2048, DType::Fp16).unwrap();
            let tb = 2048 * 2;
            let mut wb = DeviceBuffer::alloc(Arc::clone(&drv), tb).unwrap();
            copy_pat(&mut wb, &pat_w);
            body_handles.push(h);
            body_w_bufs.push(wb);
            body_params += 2048;
            body_bytes += tb;
            body_1d_bytes += tb;
        }
    }
    // Final RMSNorm
    {
        let h = opt.register_param("model.norm.weight", 1, 2048, DType::Fp16).unwrap();
        let tb = 2048 * 2;
        let mut wb = DeviceBuffer::alloc(Arc::clone(&drv), tb).unwrap();
        copy_pat(&mut wb, &pat_w);
        body_handles.push(h);
        body_w_bufs.push(wb);
        body_params += 2048;
        body_bytes += tb;
        body_1d_bytes += tb;
    }

    // Tied Huge-Vocab Embedding (102400 x 2048 = 209,715,200 params, 419.4 MiB FP16)
    let (em, en) = (102400usize, 2048usize);
    let h_embed = opt
        .register_param("model.embed_tokens.weight", em, en, DType::Fp16)
        .unwrap();
    let embed_bytes = em * en * 2;
    let mut w_embed = DeviceBuffer::alloc(Arc::clone(&drv), embed_bytes).unwrap();
    copy_pat(&mut w_embed, &pat_w);

    opt.prepare_topology().unwrap();

    // Single reusable streaming gradient buffer sized to largest tensor (419.4 MiB for embed)
    let mut g_stream = DeviceBuffer::alloc(Arc::clone(&drv), embed_bytes).unwrap();
    copy_pat(&mut g_stream, &pat_g);

    let (free_after, _) = drv.mem_get_info().unwrap();
    let vram_used_gib = free_before.saturating_sub(free_after) as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_vram_gib = total_vram as f64 / (1024.0 * 1024.0 * 1024.0);

    let total_params = body_params + em * en;
    let total_weight_bytes = body_bytes + embed_bytes;

    // Warmup 4 steps (2 full k=2 cycles)
    for _ in 0..4 {
        for (h, wb) in body_handles.iter().zip(body_w_bufs.iter_mut()) {
            unsafe {
                opt.step_param_raw(*h, wb.as_ptr(), g_stream.as_ptr(), stream.raw()).unwrap();
            }
        }
        unsafe {
            opt.step_param_raw(h_embed, w_embed.as_ptr(), g_stream.as_ptr(), stream.raw()).unwrap();
        }
        opt.finalize_step(stream.raw()).unwrap();
    }
    stream.synchronize().unwrap();

    // 1. Time full 1.28B EXAONE-1.2B step (all 272 tensors + finalize_step)
    let iters = 10;
    let t0 = Instant::now();
    ev_start.record(stream.raw()).unwrap();
    for _ in 0..iters {
        for (h, wb) in body_handles.iter().zip(body_w_bufs.iter_mut()) {
            unsafe {
                opt.step_param_raw(*h, wb.as_ptr(), g_stream.as_ptr(), stream.raw()).unwrap();
            }
        }
        unsafe {
            opt.step_param_raw(h_embed, w_embed.as_ptr(), g_stream.as_ptr(), stream.raw()).unwrap();
        }
        opt.finalize_step(stream.raw()).unwrap();
    }
    ev_stop.record(stream.raw()).unwrap();
    ev_stop.synchronize().unwrap();
    let wall_full_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let gpu_full_ms = ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64 / iters as f64;

    // 2. Also time 30-layer body alone (210 Core2D + 61 Vector1D = 1.07B) & embed alone (209.7M)
    ev_start.record(stream.raw()).unwrap();
    for _ in 0..iters {
        for (h, wb) in body_handles.iter().zip(body_w_bufs.iter_mut()) {
            unsafe {
                opt.step_param_raw(*h, wb.as_ptr(), g_stream.as_ptr(), stream.raw()).unwrap();
            }
        }
        opt.finalize_step(stream.raw()).unwrap();
    }
    ev_stop.record(stream.raw()).unwrap();
    ev_stop.synchronize().unwrap();
    let gpu_body_ms = ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64 / iters as f64;

    ev_start.record(stream.raw()).unwrap();
    for _ in 0..iters {
        unsafe {
            opt.step_param_raw(h_embed, w_embed.as_ptr(), g_stream.as_ptr(), stream.raw()).unwrap();
        }
    }
    ev_stop.record(stream.raw()).unwrap();
    ev_stop.synchronize().unwrap();
    let gpu_embed_ms = ev_stop.elapsed_ms_since(&ev_start).unwrap() as f64 / iters as f64;

    // Algorithmic HBM traffic for full 1.28B:
    // - Core2D: 4.5 * body_core_bytes (k=2 avg)
    // - Embed2D: 4.0 * embed_bytes (Pass1 reads G, Pass3 reads G, reads W, writes W)
    // - Vector1D: 4.0 * body_1d_bytes (scan G, update reads G/W, writes W)
    let alg_bytes = 4.5 * body_core_bytes as f64 + 4.0 * embed_bytes as f64 + 4.0 * body_1d_bytes as f64;
    let alg_bw = alg_bytes / (gpu_full_ms * 1e-3) / 1e9;
    let eq3_bw = (3.0 * total_weight_bytes as f64) / (gpu_full_ms * 1e-3) / 1e9;
    let state_b = opt.state_memory_bytes();
    let scratch_b = opt.scratch_memory_bytes();
    let bpp = state_b as f64 / total_params as f64;
    let adamw_state_gib = (total_params as f64 * 12.0) / (1024.0 * 1024.0 * 1024.0); // FP32 master+m+v = 12 B/param

    println!(
        "\n--- Full 30-Layer EXAONE-1.2B (1.28B params: {total_params} params, 272 tensors, FP16 LIVE on RX 6600!) ---"
    );
    println!(
        "  Full 1.28B step   : {gpu_full_ms:.2} ms/step (GPU events) | {wall_full_ms:.2} ms/step (host wall)"
    );
    println!(
        "    - 30L body 1.07B: {gpu_body_ms:.2} ms/step | Embed 102400x2048 (210M): {gpu_embed_ms:.2} ms/step"
    );
    println!(
        "  Effective HBM BW  : {alg_bw:.1} GB/s (algorithmic traffic) | {eq3_bw:.1} GB/s (3x-RW equivalent)"
    );
    println!(
        "  Optimizer State   : {:.2} MiB ({state_b} B = {bpp:.5} B/param) vs AdamW FP32 state: {adamw_state_gib:.2} GiB ({:.0}x smaller!)",
        state_b as f64 / (1024.0 * 1024.0),
        (total_params as f64 * 12.0) / state_b as f64,
    );
    println!(
        "  Scratch Arena     : {:.2} MiB | Live VRAM delta: {vram_used_gib:.2} GiB / {total_vram_gib:.2} GiB (weights={:.2} GiB + 1 stream grad={:.2} GiB)",
        scratch_b as f64 / (1024.0 * 1024.0),
        total_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        embed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
}

fn main() {
    let probe = StreamBlockNca::builder().build_hip().expect("HIP init failed");
    let dev_name = probe.driver().device_name(0).unwrap_or_else(|_| "unknown".into());
    let (free_b, total_b) = probe.driver().mem_get_info().unwrap();
    println!("==========================================================================================");
    println!("StreamBlockNCA-Zero(k2) — AMD RX 6600 Pure-Rust HIP + AOT Triton Benchmark (ZERO PyTorch)");
    println!(
        "Device: {dev_name} | Arch: {} | VRAM: {:.2} GiB free / {:.2} GiB total",
        probe.device_arch(),
        free_b as f64 / (1024.0 * 1024.0 * 1024.0),
        total_b as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    println!("==========================================================================================\n");
    drop(probe);

    println!("--- Single Matrix Benchmarks (k=2, 40 timed steps after warmup) ---");
    bench_single_matrix("GPT-2 MLP", 768, 3072, DType::Fp16, 10, 40);
    bench_single_matrix("GPT-2 MLP", 768, 3072, DType::Fp32, 10, 40);
    bench_single_matrix("EXAONE-1.2B MLP", 2048, 8192, DType::Fp16, 10, 40);
    bench_single_matrix("EXAONE-1.2B MLP", 2048, 8192, DType::Fp32, 10, 40);

    bench_85m_12layer(DType::Fp16);
    bench_85m_12layer(DType::Fp32);

    bench_exaone_1_2b_fp16();
}
