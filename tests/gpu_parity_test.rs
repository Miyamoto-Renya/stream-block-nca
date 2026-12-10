//! Comprehensive hostile GPU-vs-CPU parity, SR unbiasedness, depth-coupling, NaN guard,
//! huge-embedding, 1D AdamW, and streaming VRAM leak verification tests for StreamBlockNCA-Zero(k2).
//!
//! Run on AMD RX 6600:
//!   HSA_OVERRIDE_GFX_VERSION=10.3.0 cargo test --manifest-path tests/Cargo.toml --release -- --nocapture

use std::sync::Arc;

use sbn_core::{
    Config, ConfigError, CpuOptimizer, DType, PER_SLOT_SCALAR_BYTES, ParamKind, bf16_to_f32,
    f16_to_f32, f32_to_bf16_rne, f32_to_f16_rne, philox4x32_10,
};
use sbn_hip::{DeviceBuffer, HipStreamHandle, SbnHipError, StreamBlockNca};

fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let r = philox4x32_10(seed, i as u64);
            let u = ((r >> 8) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "slice length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

/// Core2D FP32 10-step parity helper verifying exact k=2 lazy NCA refresh,
/// all persistent tensors (r, c, u, rho, gamma, gain_grid, h_prev, layer_e, layer_gamma_bar),
/// and updated weights W against `sbn-core` CPU reference within < 1e-4.
fn run_core2d_10step_parity(rows: usize, cols: usize, loss_scale: f32, tag: &str) {
    let cfg = Config::builder()
        .lr(8e-4)
        .weight_decay(0.01)
        .nca_every(2)
        .per_param_rms_clip(0.003)
        .loss_scale(loss_scale)
        .build()
        .expect("valid config");

    let mut cpu = CpuOptimizer::new(cfg.clone()).unwrap();
    let mut gpu = StreamBlockNca::new(cfg).unwrap();
    let drv = Arc::clone(gpu.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();

    let name = format!("model.layers.0.mlp.{tag}.weight");
    let ch = cpu.register_param(&name, rows, cols, DType::Fp32).unwrap();
    let gh = gpu.register_param(&name, rows, cols, DType::Fp32).unwrap();
    assert_eq!(gpu.param_spec(gh).unwrap().kind, ParamKind::Core2D);
    assert_eq!(gpu.state_memory_bytes(), cpu.state_memory_bytes());

    let n_elems = rows * cols;
    let mut w_cpu = det_f32(n_elems, 0x1111 + rows as u64, 0.2);
    let mut w_gpu = DeviceBuffer::from_slice(Arc::clone(&drv), &w_cpu).unwrap();
    let mut g_gpu = DeviceBuffer::alloc(Arc::clone(&drv), n_elems * 4).unwrap();

    let mut prev_gpu_u: Vec<f32> = Vec::new();
    let mut prev_gpu_rho: Vec<f32> = Vec::new();
    let mut prev_gpu_gamma: Vec<f32> = Vec::new();
    let mut prev_gpu_gain: Vec<f32> = Vec::new();
    let mut prev_gpu_h: Vec<f32> = Vec::new();
    let mut prev_gpu_e = 0.0_f32;
    let mut prev_gpu_gbar = 0.0_f32;

    let mut worst_w = 0.0_f32;
    let mut worst_state = 0.0_f32;

    for step_idx in 1..=10 {
        // Vary gradient structure & scale across steps (including spatially structured blocks)
        let mut g_host = det_f32(n_elems, 0xA000 + step_idx as u64 * 97 + cols as u64, 0.015 * loss_scale);
        // Inject spatial heterogeneity across quadrants so block residual log-RMS `u_t` is strongly non-uniform
        for i in 0..rows {
            let row_mult = if i < rows / 2 { 2.5_f32 } else { 0.35_f32 };
            let row_off = i * cols;
            for j in 0..cols {
                let col_mult = if j < cols / 2 { 0.5_f32 } else { 1.8_f32 };
                g_host[row_off + j] *= row_mult * col_mult;
            }
        }
        // On step 5, dynamically adjust lr and loss_scale to exercise runtime setters
        if step_idx == 5 {
            cpu.set_lr(5e-4).unwrap();
            gpu.set_lr(5e-4).unwrap();
            let new_ls = loss_scale * 2.0;
            cpu.set_loss_scale(new_ls).unwrap();
            gpu.set_loss_scale(new_ls).unwrap();
            for v in &mut g_host {
                *v *= 2.0;
            }
        }

        g_gpu.copy_from_host(&g_host).unwrap();
        assert!(cpu.step_param_fp32(ch, &mut w_cpu, &g_host));
        gpu.step_param_bufs(gh, &mut w_gpu, &g_gpu, stream.raw()).unwrap();
        cpu.finalize_step();
        gpu.finalize_step(stream.raw()).unwrap();
        stream.synchronize().unwrap();

        let gs = gpu.read_core2d_state(gh, stream.raw()).unwrap();
        let cs = cpu.param_state(ch).as_core2d().unwrap();
        let w_out: Vec<f32> = w_gpu.to_vec(n_elems).unwrap();

        assert_eq!(gs.param_step, step_idx, "{tag} step {step_idx}: param_step mismatch");
        assert_eq!(gs.param_step, cpu.param_step(ch));

        let dw = max_abs_diff(&w_out, &w_cpu);
        let dr = max_abs_diff(&gs.r, &cs.r);
        let dc = max_abs_diff(&gs.c, &cs.c);
        let du = max_abs_diff(&gs.u, &cs.u);
        let drho = max_abs_diff(&gs.rho, &cs.rho);
        let dgam = max_abs_diff(&gs.gamma, &cs.gamma);
        let dgain = max_abs_diff(&gs.gain_grid, &cs.gain_grid);
        let dh = max_abs_diff(&gs.h_prev, &cs.h_prev);
        let de = (gs.layer_e - cpu.layer_e(ch)).abs();
        let dgb = (gs.layer_gamma_bar - cpu.layer_gamma_bar(ch)).abs();

        worst_w = worst_w.max(dw);
        worst_state = worst_state.max(dr).max(dc).max(du).max(drho).max(dgam).max(dgain).max(dh).max(de).max(dgb);

        assert!(dw < 1e-4, "{tag} step {step_idx}: W diff={dw}");
        assert!(dr < 1e-4, "{tag} step {step_idx}: r diff={dr}");
        assert!(dc < 1e-4, "{tag} step {step_idx}: c diff={dc}");
        assert!(du < 1e-4, "{tag} step {step_idx}: u diff={du}");
        assert!(drho < 1e-4, "{tag} step {step_idx}: rho diff={drho}");
        assert!(dgam < 1e-4, "{tag} step {step_idx}: gamma diff={dgam}");
        assert!(dgain < 1e-4, "{tag} step {step_idx}: gain_grid diff={dgain}");
        assert!(dh < 1e-4, "{tag} step {step_idx}: h_prev diff={dh}");
        assert!(de < 1e-4, "{tag} step {step_idx}: layer_e diff={de}");
        assert!(dgb < 1e-4, "{tag} step {step_idx}: layer_gamma_bar diff={dgb}");

        // Verify strict k=2 lazy NCA cadence!
        // Steps 1, 3, 5, 7, 9 refresh NCA; steps 2, 4, 6, 8, 10 MUST keep NCA buffers bit-for-bit cached.
        let do_nca = (step_idx == 1) || ((step_idx - 1) % 2 == 0);
        if !do_nca {
            assert_eq!(gs.u, prev_gpu_u, "{tag} step {step_idx}: u must stay cached on non-NCA step");
            assert_eq!(gs.rho, prev_gpu_rho, "{tag} step {step_idx}: rho must stay cached on non-NCA step");
            assert_eq!(gs.gamma, prev_gpu_gamma, "{tag} step {step_idx}: gamma must stay cached on non-NCA step");
            assert_eq!(gs.gain_grid, prev_gpu_gain, "{tag} step {step_idx}: gain_grid must stay cached on non-NCA step");
            assert_eq!(gs.h_prev, prev_gpu_h, "{tag} step {step_idx}: h_prev must stay cached on non-NCA step");
            assert_eq!(gs.layer_e.to_bits(), prev_gpu_e.to_bits(), "{tag} step {step_idx}: layer_e must stay cached");
            assert_eq!(gs.layer_gamma_bar.to_bits(), prev_gpu_gbar.to_bits(), "{tag} step {step_idx}: layer_gamma_bar must stay cached");
        } else if step_idx == 3 {
            // By step 3 (second NCA refresh), h_prev from step 1 existed -> rho must be non-zero!
            let max_rho = gs.rho.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            assert!(max_rho > 1e-4, "{tag} step 3: expected non-zero coherence rho, got {max_rho}");
            assert_ne!(gs.gain_grid, prev_gpu_gain, "{tag} step 3: gain_grid should refresh on NCA step");
        }

        // Strict CFL bound on every single block
        for &gval in &gs.gamma {
            assert!(gval.abs() <= 0.50 + 1e-6, "{tag} step {step_idx}: |gamma|={gval} exceeds delta_max");
        }

        prev_gpu_u = gs.u;
        prev_gpu_rho = gs.rho;
        prev_gpu_gamma = gs.gamma;
        prev_gpu_gain = gs.gain_grid;
        prev_gpu_h = gs.h_prev;
        prev_gpu_e = gs.layer_e;
        prev_gpu_gbar = gs.layer_gamma_bar;
    }

    println!(
        "[PASS] Core2D FP32 10-step parity ({rows}x{cols}, loss_scale={loss_scale}): max_W_diff={worst_w:.2e}, max_state_diff={worst_state:.2e}"
    );
}

#[test]
fn test_core2d_fp32_10step_parity_all_shapes() {
    run_core2d_10step_parity(256, 512, 1.0, "shape_256x512");
    run_core2d_10step_parity(768, 3072, 1.0, "gpt2_mlp_768x3072");
    run_core2d_10step_parity(130, 195, 16.0, "non_mult64_130x195");
}

#[test]
fn test_fp16_and_bf16_stochastic_rounding_unbiasedness_200_steps() {
    // 1. FP16 SR unbiasedness over 200 tiny updates (lr = 2e-5 << 1 FP16 ULP at 1.0 = 9.765625e-4!)
    //    Deterministic round-to-nearest would swamp 100% of updates and remain stuck at 1.000000.
    let (m, n) = (256, 256);
    let n_elems = m * n;
    let steps = 200;

    let cfg = Config::builder()
        .lr(2e-5)
        .weight_decay(0.0)
        .per_param_rms_clip(0.0) // disable pre-clip so effective step is exactly lr * 1.0 = 2e-5
        .rms_clip(1.0)
        .nca_every(2)
        .w_rho(0.0)
        .w_u(0.0)
        .w_depth(0.0)
        .hier_var_weight(0.0)
        .build()
        .unwrap();

    let mut gpu_fp16 = StreamBlockNca::new(cfg.clone()).unwrap();
    let mut gpu_fp32 = StreamBlockNca::new(cfg.clone()).unwrap();
    let mut cpu_fp16 = CpuOptimizer::new(cfg).unwrap();

    let drv = Arc::clone(gpu_fp16.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();

    let h16 = gpu_fp16.register_param("sr_fp16_unbiased", m, n, DType::Fp16).unwrap();
    let h32 = gpu_fp32.register_param("sr_fp16_unbiased", m, n, DType::Fp32).unwrap();
    let hc16 = cpu_fp16.register_param("sr_fp16_unbiased", m, n, DType::Fp16).unwrap();

    let one_f16 = f32_to_f16_rne(1.0);
    let mut w_cpu_f16 = vec![one_f16; n_elems];
    let g_f16_host = vec![one_f16; n_elems];
    let w_f32_init = vec![1.0_f32; n_elems];
    let g_f32_host = vec![1.0_f32; n_elems];

    let mut w16_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &w_cpu_f16).unwrap();
    let g16_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &g_f16_host).unwrap();
    let mut w32_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &w_f32_init).unwrap();
    let g32_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &g_f32_host).unwrap();

    for _ in 0..steps {
        gpu_fp16.step_param_bufs(h16, &mut w16_dev, &g16_dev, stream.raw()).unwrap();
        gpu_fp32.step_param_bufs(h32, &mut w32_dev, &g32_dev, stream.raw()).unwrap();
        cpu_fp16.step_param_fp16(hc16, &mut w_cpu_f16, &g_f16_host);
    }
    stream.synchronize().unwrap();

    let w16_out: Vec<u16> = w16_dev.to_vec(n_elems).unwrap();
    let w32_out: Vec<f32> = w32_dev.to_vec(n_elems).unwrap();

    let mean_fp16: f64 = w16_out.iter().map(|&b| f16_to_f32(b) as f64).sum::<f64>() / n_elems as f64;
    let mean_cpu_fp16: f64 = w_cpu_f16.iter().map(|&b| f16_to_f32(b) as f64).sum::<f64>() / n_elems as f64;
    let mean_fp32: f64 = w32_out.iter().map(|&x| x as f64).sum::<f64>() / n_elems as f64;

    let drift_fp16 = 1.0 - mean_fp16;
    let drift_fp32 = 1.0 - mean_fp32;
    let rel_err = (drift_fp16 - drift_fp32).abs() / drift_fp32.abs();
    let bit_exact_200 = w16_out.iter().zip(w_cpu_f16.iter()).filter(|(a, b)| a == b).count();
    let bit_exact_pct = 100.0 * (bit_exact_200 as f64) / (n_elems as f64);

    println!(
        "[PASS] FP16 SR 200 steps (lr=2e-5, <0.021 ULP): drift_fp16={drift_fp16:.6}, drift_fp32={drift_fp32:.6}, rel_err={:.3}%, cpu_fp16={:.6}, 200-step_bit_exact={bit_exact_pct:.2}%",
        rel_err * 100.0,
        1.0 - mean_cpu_fp16,
    );

    assert!(drift_fp16 > 0.0035, "FP16 SR swamped! drift={drift_fp16}");
    assert!(
        (mean_fp16 - mean_fp32).abs() < 1e-4,
        "FP16 SR mean drift biased: mean_fp16={mean_fp16} vs mean_fp32={mean_fp32}"
    );
    assert!(rel_err < 0.02, "FP16 SR relative drift error too large: {rel_err}");

    // 2. Also test FP16 subnormal SR regime (|w| ~ 1e-5 < 2^-14 = 6.1035e-5) bit-parity vs CPU
    let cfg_sub = Config::builder()
        .lr(1e-6)
        .weight_decay(0.0)
        .per_param_rms_clip(0.0)
        .nca_every(2)
        .build()
        .unwrap();
    let mut gpu_sub = StreamBlockNca::new(cfg_sub.clone()).unwrap();
    let mut cpu_sub = CpuOptimizer::new(cfg_sub).unwrap();
    let hs_g = gpu_sub.register_param("sr_subnormal", 64, 64, DType::Fp16).unwrap();
    let hs_c = cpu_sub.register_param("sr_subnormal", 64, 64, DType::Fp16).unwrap();
    let mut w_sub_c: Vec<u16> = det_f32(4096, 777, 4e-5).iter().map(|&x| f32_to_f16_rne(x)).collect();
    let g_sub_c: Vec<u16> = det_f32(4096, 778, 1e-2).iter().map(|&x| f32_to_f16_rne(x)).collect();
    let mut w_sub_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &w_sub_c).unwrap();
    let g_sub_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &g_sub_c).unwrap();
    gpu_sub.step_param_bufs(hs_g, &mut w_sub_dev, &g_sub_dev, stream.raw()).unwrap();
    cpu_sub.step_param_fp16(hs_c, &mut w_sub_c, &g_sub_c);
    stream.synchronize().unwrap();
    let w_sub_out: Vec<u16> = w_sub_dev.to_vec(4096).unwrap();
    let sub_exact = w_sub_out.iter().zip(w_sub_c.iter()).filter(|(a, b)| a == b).count();
    let sub_pct = 100.0 * sub_exact as f64 / 4096.0;
    println!("[PASS] FP16 subnormal SR bit-parity: {sub_exact}/4096 ({sub_pct:.2}%)");
    assert!(sub_pct > 99.0, "subnormal SR parity too low: {sub_pct}%");

    // 3. BF16 SR unbiasedness over 200 tiny updates (lr = 2e-4 << 1 BF16 ULP at 1.0 = 7.8125e-3!)
    let cfg_bf16 = Config::builder()
        .lr(2e-4)
        .weight_decay(0.0)
        .per_param_rms_clip(0.0)
        .rms_clip(1.0)
        .nca_every(2)
        .w_rho(0.0)
        .w_u(0.0)
        .w_depth(0.0)
        .hier_var_weight(0.0)
        .build()
        .unwrap();
    let mut gpu_bf16 = StreamBlockNca::new(cfg_bf16.clone()).unwrap();
    let mut gpu_bf32 = StreamBlockNca::new(cfg_bf16).unwrap();
    let hbf = gpu_bf16.register_param("sr_bf16_unbiased", m, n, DType::Bf16).unwrap();
    let h32b = gpu_bf32.register_param("sr_bf16_unbiased", m, n, DType::Fp32).unwrap();
    let one_bf16 = f32_to_bf16_rne(1.0);
    let mut wbf_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &vec![one_bf16; n_elems]).unwrap();
    let gbf_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &vec![one_bf16; n_elems]).unwrap();
    let mut w32b_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &w_f32_init).unwrap();
    for _ in 0..steps {
        gpu_bf16.step_param_bufs(hbf, &mut wbf_dev, &gbf_dev, stream.raw()).unwrap();
        gpu_bf32.step_param_bufs(h32b, &mut w32b_dev, &g32_dev, stream.raw()).unwrap();
    }
    stream.synchronize().unwrap();
    let wbf_out: Vec<u16> = wbf_dev.to_vec(n_elems).unwrap();
    let w32b_out: Vec<f32> = w32b_dev.to_vec(n_elems).unwrap();
    let mean_bf16: f64 = wbf_out.iter().map(|&b| bf16_to_f32(b) as f64).sum::<f64>() / n_elems as f64;
    let mean_bf32: f64 = w32b_out.iter().map(|&x| x as f64).sum::<f64>() / n_elems as f64;
    let drift_bf16 = 1.0 - mean_bf16;
    let drift_bf32 = 1.0 - mean_bf32;
    let rel_err_bf = (drift_bf16 - drift_bf32).abs() / drift_bf32.abs();
    println!(
        "[PASS] BF16 SR 200 steps (lr=2e-4, <0.026 ULP): drift_bf16={drift_bf16:.6}, drift_bf32={drift_bf32:.6}, rel_err={:.3}%",
        rel_err_bf * 100.0
    );
    assert!(drift_bf16 > 0.035, "BF16 SR swamped! drift={drift_bf16}");
    assert!(rel_err_bf < 0.03, "BF16 SR relative drift error too large: {rel_err_bf}");
}

#[test]
fn test_cross_layer_depth_coupling_6_layer_chain_and_cfl_bounds() {
    // 1. Strict CFL rejection on both GPU and CPU builders
    let cfl_err = StreamBlockNca::builder()
        .alpha_sp(0.30)
        .alpha_dep(0.21)
        .build_hip();
    assert!(matches!(
        cfl_err,
        Err(SbnHipError::Config(ConfigError::CflViolation { .. }))
    ));

    // 2. 6-layer chain with lagging layer 2 and spiking layer 3
    let delta_max = 0.50_f32;
    let cfg = Config::builder()
        .lr(5e-4)
        .weight_decay(0.01)
        .nca_every(1) // refresh every step to verify continuous depth diffusion-reaction
        .per_param_rms_clip(0.003)
        .alpha_sp(0.20)
        .alpha_dep(0.15)
        .w_depth(0.30)
        .delta_max(delta_max)
        .build()
        .unwrap();

    let mut cpu = CpuOptimizer::new(cfg.clone()).unwrap();
    let mut gpu = StreamBlockNca::new(cfg).unwrap();
    let drv = Arc::clone(gpu.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();

    let (m, n) = (128, 128);
    let n_elems = m * n;
    let num_layers = 6;
    let mut c_handles = Vec::new();
    let mut g_handles = Vec::new();
    let mut w_cpu = Vec::new();
    let mut w_gpu = Vec::new();

    for l in 0..num_layers {
        let name = format!("model.layers.{l}.mlp.down_proj.weight");
        c_handles.push(cpu.register_param(&name, m, n, DType::Fp32).unwrap());
        g_handles.push(gpu.register_param(&name, m, n, DType::Fp32).unwrap());
        // Identical initial weight norm across layers so relative activity e_l tracks grad norm directly
        let w0 = det_f32(n_elems, 2000 + l as u64, 0.25);
        w_gpu.push(DeviceBuffer::from_slice(Arc::clone(&drv), &w0).unwrap());
        w_cpu.push(w0);
    }
    assert_eq!(gpu.topology().chains().len(), 1);
    assert_eq!(gpu.topology().chains()[0].slots.len(), 6);

    // Layer 2 lags (tiny grad), Layer 3 spikes (huge grad), others normal
    let layer_grad_scales = [0.01_f32, 0.01, 0.0005, 0.20, 0.01, 0.01];

    for step in 0..8 {
        for l in 0..num_layers {
            let g = det_f32(n_elems, 3000 + step * 31 + l as u64, layer_grad_scales[l]);
            let g_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &g).unwrap();
            assert!(cpu.step_param_fp32(c_handles[l], &mut w_cpu[l], &g));
            gpu.step_param_bufs(g_handles[l], &mut w_gpu[l], &g_dev, stream.raw()).unwrap();
        }
        cpu.finalize_step();
        gpu.finalize_step(stream.raw()).unwrap();
    }
    stream.synchronize().unwrap();

    let mut gammas_bar = Vec::new();
    let mut gains_mean = Vec::new();
    let mut des = Vec::new();

    for l in 0..num_layers {
        let gs = gpu.read_core2d_state(g_handles[l], stream.raw()).unwrap();
        let cs = cpu.param_state(c_handles[l]).as_core2d().unwrap();
        let w_out: Vec<f32> = w_gpu[l].to_vec(n_elems).unwrap();

        assert!(max_abs_diff(&w_out, &w_cpu[l]) < 1e-4, "layer {l} W mismatch");
        assert!(max_abs_diff(&gs.gamma, &cs.gamma) < 1e-4, "layer {l} gamma mismatch");
        assert!(max_abs_diff(&gs.gain_grid, &cs.gain_grid) < 1e-4, "layer {l} gain mismatch");
        assert!((gs.layer_e - cpu.layer_e(c_handles[l])).abs() < 1e-4, "layer {l} e mismatch");
        assert!((gs.layer_de - cpu.layer_de(c_handles[l])).abs() < 1e-4, "layer {l} de mismatch");
        assert!((gs.layer_dg - cpu.layer_dg(c_handles[l])).abs() < 1e-4, "layer {l} dg mismatch");

        for &gv in &gs.gamma {
            assert!(
                gv.abs() <= delta_max + 1e-6,
                "CFL bound violated at layer {l}: |gamma|={gv} > {delta_max}"
            );
        }

        let mean_gain = gs.gain_grid.iter().sum::<f32>() / gs.gain_grid.len() as f32;
        gammas_bar.push(gs.layer_gamma_bar);
        gains_mean.push(mean_gain);
        des.push(gs.layer_de);
    }

    println!(
        "[PASS] 6-layer depth coupling:\n  de        = {:?}\n  gamma_bar = {:?}\n  mean_gain = {:?}",
        des, gammas_bar, gains_mean
    );

    // Lagging layer 2 MUST have positive de (neighbors much more active than layer 2) -> boosted gamma & gain!
    assert!(des[2] > 1.0, "lagging layer 2 should have strong positive de, got {}", des[2]);
    // Spiking layer 3 MUST have negative de (neighbors less active than layer 3) -> dampened gamma & gain!
    assert!(des[3] < -1.0, "spiking layer 3 should have strong negative de, got {}", des[3]);
    assert!(
        gammas_bar[2] > gammas_bar[0] && gammas_bar[2] > gammas_bar[3],
        "lagging layer 2 gamma_bar ({}) should exceed baseline ({}) and spiking layer 3 ({})",
        gammas_bar[2],
        gammas_bar[0],
        gammas_bar[3]
    );
    assert!(
        gammas_bar[3] < gammas_bar[5] && gains_mean[2] > gains_mean[3],
        "spiking layer 3 should be dampened relative to lagging layer 2"
    );

    // Neumann conservation check: sum of interior + boundary Laplacian across the chain == 0!
    let de_sum: f32 = des.iter().sum();
    assert!(de_sum.abs() < 1e-4, "1D Neumann Laplacian should conserve sum=0, got {de_sum}");
}

#[test]
fn test_nonfinite_nan_and_inf_guard_all_kinds_and_recovery() {
    let cfg = Config::builder()
        .lr(1e-3)
        .weight_decay(0.01)
        .nca_every(2)
        .build()
        .unwrap();

    let mut cpu = CpuOptimizer::new(cfg.clone()).unwrap();
    let mut gpu = StreamBlockNca::new(cfg).unwrap();
    let drv = Arc::clone(gpu.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();

    // Register Core2D (FP32 & FP16), Embed2D (FP32), Vector1D (FP32)
    let c_core = cpu.register_param("model.layers.0.mlp.w", 128, 192, DType::Fp32).unwrap();
    let g_core = gpu.register_param("model.layers.0.mlp.w", 128, 192, DType::Fp32).unwrap();

    let c_core16 = cpu.register_param("model.layers.0.attn.w16", 64, 128, DType::Fp16).unwrap();
    let g_core16 = gpu.register_param("model.layers.0.attn.w16", 64, 128, DType::Fp16).unwrap();

    let c_emb = cpu.register_param("embed.weight", 16448, 64, DType::Fp32).unwrap();
    let g_emb = gpu.register_param("embed.weight", 16448, 64, DType::Fp32).unwrap();

    let c_vec = cpu.register_param("norm.weight", 1, 1536, DType::Fp32).unwrap();
    let g_vec = gpu.register_param("norm.weight", 1, 1536, DType::Fp32).unwrap();

    // 1. Run 2 clean warmup steps on all 4 params so persistent state is non-trivial
    let mut w_core_c = det_f32(128 * 192, 1, 0.2);
    let mut w_core_g = DeviceBuffer::from_slice(Arc::clone(&drv), &w_core_c).unwrap();
    let mut w_c16_c: Vec<u16> = det_f32(64 * 128, 2, 0.2).iter().map(|&x| f32_to_f16_rne(x)).collect();
    let mut w_c16_g = DeviceBuffer::from_slice(Arc::clone(&drv), &w_c16_c).unwrap();
    let mut w_emb_c = det_f32(16448 * 64, 3, 0.1);
    let mut w_emb_g = DeviceBuffer::from_slice(Arc::clone(&drv), &w_emb_c).unwrap();
    let mut w_vec_c = det_f32(1536, 4, 1.0);
    let mut w_vec_g = DeviceBuffer::from_slice(Arc::clone(&drv), &w_vec_c).unwrap();

    for s in 0..2 {
        let g1 = det_f32(128 * 192, 10 + s, 0.01);
        let g1_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g1).unwrap();
        assert!(cpu.step_param_fp32(c_core, &mut w_core_c, &g1));
        gpu.step_param_bufs(g_core, &mut w_core_g, &g1_d, stream.raw()).unwrap();

        let g2: Vec<u16> = det_f32(64 * 128, 20 + s, 0.01).iter().map(|&x| f32_to_f16_rne(x)).collect();
        let g2_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g2).unwrap();
        assert!(cpu.step_param_fp16(c_core16, &mut w_c16_c, &g2));
        gpu.step_param_bufs(g_core16, &mut w_c16_g, &g2_d, stream.raw()).unwrap();

        let g3 = det_f32(16448 * 64, 30 + s, 0.01);
        let g3_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g3).unwrap();
        assert!(cpu.step_param_fp32(c_emb, &mut w_emb_c, &g3));
        gpu.step_param_bufs(g_emb, &mut w_emb_g, &g3_d, stream.raw()).unwrap();

        let g4 = det_f32(1536, 40 + s, 0.01);
        let g4_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g4).unwrap();
        assert!(cpu.step_param_fp32(c_vec, &mut w_vec_c, &g4));
        gpu.step_param_bufs(g_vec, &mut w_vec_g, &g4_d, stream.raw()).unwrap();
    }
    stream.synchronize().unwrap();

    // Snapshot GPU weights & ALL persistent states after step 2
    let snap_w_core: Vec<f32> = w_core_g.to_vec(128 * 192).unwrap();
    let snap_s_core = gpu.read_core2d_state(g_core, stream.raw()).unwrap();
    let snap_w_c16: Vec<u16> = w_c16_g.to_vec(64 * 128).unwrap();
    let snap_s_c16 = gpu.read_core2d_state(g_core16, stream.raw()).unwrap();
    let snap_w_emb: Vec<f32> = w_emb_g.to_vec(16448 * 64).unwrap();
    let snap_s_emb = gpu.read_embed2d_state(g_emb, stream.raw()).unwrap();
    let snap_w_vec: Vec<f32> = w_vec_g.to_vec(1536).unwrap();
    let snap_s_vec = gpu.read_vector1d_state(g_vec, stream.raw()).unwrap();

    // 2. Inject NaN, +Inf, -Inf, FP16 NaN/Inf across all 4 params WITHOUT host sync in between!
    for &bad_val in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut g1 = det_f32(128 * 192, 100, 0.02);
        g1[128 * 100 + 177] = bad_val;
        let g1_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g1).unwrap();
        assert!(!cpu.step_param_fp32(c_core, &mut w_core_c, &g1));
        gpu.step_param_bufs(g_core, &mut w_core_g, &g1_d, stream.raw()).unwrap();

        let mut g3 = det_f32(16448 * 64, 300, 0.02);
        g3[16447 * 64 + 63] = bad_val;
        let g3_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g3).unwrap();
        assert!(!cpu.step_param_fp32(c_emb, &mut w_emb_c, &g3));
        gpu.step_param_bufs(g_emb, &mut w_emb_g, &g3_d, stream.raw()).unwrap();

        let mut g4 = det_f32(1536, 400, 0.02);
        g4[1535] = bad_val; // in second BLOCK_1D chunk!
        let g4_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g4).unwrap();
        assert!(!cpu.step_param_fp32(c_vec, &mut w_vec_c, &g4));
        gpu.step_param_bufs(g_vec, &mut w_vec_g, &g4_d, stream.raw()).unwrap();
    }
    for &bad_f16 in &[0x7E00_u16, 0x7C00_u16, 0xFC00_u16] {
        let mut g2: Vec<u16> = det_f32(64 * 128, 200, 0.02).iter().map(|&x| f32_to_f16_rne(x)).collect();
        g2[4097] = bad_f16;
        let g2_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g2).unwrap();
        assert!(!cpu.step_param_fp16(c_core16, &mut w_c16_c, &g2));
        gpu.step_param_bufs(g_core16, &mut w_c16_g, &g2_d, stream.raw()).unwrap();
    }
    stream.synchronize().unwrap();

    // Verify BIT-FOR-BIT zero corruption of W and ALL persistent state!
    let after_w_core: Vec<f32> = w_core_g.to_vec(128 * 192).unwrap();
    let after_s_core = gpu.read_core2d_state(g_core, stream.raw()).unwrap();
    assert_eq!(after_w_core, snap_w_core, "Core2D W corrupted by NaN/Inf!");
    assert_eq!(after_s_core.param_step, 2);
    assert_eq!(after_s_core.r, snap_s_core.r);
    assert_eq!(after_s_core.c, snap_s_core.c);
    assert_eq!(after_s_core.u, snap_s_core.u);
    assert_eq!(after_s_core.rho, snap_s_core.rho);
    assert_eq!(after_s_core.gamma, snap_s_core.gamma);
    assert_eq!(after_s_core.gain_grid, snap_s_core.gain_grid);
    assert_eq!(after_s_core.h_prev, snap_s_core.h_prev);
    assert_eq!(after_s_core.layer_e.to_bits(), snap_s_core.layer_e.to_bits());
    assert_eq!(after_s_core.layer_gamma_bar.to_bits(), snap_s_core.layer_gamma_bar.to_bits());

    let after_w_c16: Vec<u16> = w_c16_g.to_vec(64 * 128).unwrap();
    let after_s_c16 = gpu.read_core2d_state(g_core16, stream.raw()).unwrap();
    assert_eq!(after_w_c16, snap_w_c16, "Core2D FP16 W corrupted by NaN/Inf!");
    assert_eq!(after_s_c16.param_step, 2);
    assert_eq!(after_s_c16.gain_grid, snap_s_c16.gain_grid);

    let after_w_emb: Vec<f32> = w_emb_g.to_vec(16448 * 64).unwrap();
    let after_s_emb = gpu.read_embed2d_state(g_emb, stream.raw()).unwrap();
    assert_eq!(after_w_emb, snap_w_emb, "Embed2D W corrupted by NaN/Inf!");
    assert_eq!(after_s_emb.param_step, 2);
    assert_eq!(after_s_emb.r, snap_s_emb.r);
    assert_eq!(after_s_emb.c, snap_s_emb.c);

    let after_w_vec: Vec<f32> = w_vec_g.to_vec(1536).unwrap();
    let after_s_vec = gpu.read_vector1d_state(g_vec, stream.raw()).unwrap();
    assert_eq!(after_w_vec, snap_w_vec, "Vector1D W corrupted by NaN/Inf!");
    assert_eq!(after_s_vec.param_step, 2);
    assert_eq!(after_s_vec.m, snap_s_vec.m);
    assert_eq!(after_s_vec.v, snap_s_vec.v);

    // 3. Recovery step: clean gradient after skipped NaN steps must succeed and match CPU!
    let g1_clean = det_f32(128 * 192, 999, 0.01);
    let g1_clean_d = DeviceBuffer::from_slice(Arc::clone(&drv), &g1_clean).unwrap();
    assert!(cpu.step_param_fp32(c_core, &mut w_core_c, &g1_clean));
    gpu.step_param_bufs(g_core, &mut w_core_g, &g1_clean_d, stream.raw()).unwrap();
    stream.synchronize().unwrap();
    let rec_w: Vec<f32> = w_core_g.to_vec(128 * 192).unwrap();
    assert_eq!(gpu.read_param_step(g_core, stream.raw()).unwrap(), 3);
    assert!(max_abs_diff(&rec_w, &w_core_c) < 1e-4, "post-NaN recovery parity failed");

    println!("[PASS] Atomic NaN/+Inf/-Inf guard + recovery verified across Core2D(FP32/FP16), Embed2D, Vector1D");
}

#[test]
fn test_huge_vocab_embedding_and_1d_layernorm_bias() {
    // 1. Huge-Vocab Embedding: 32768 x 256 (FP32) multi-step GPU-vs-CPU parity
    let cfg = Config::builder()
        .lr(5e-4)
        .weight_decay(0.05)
        .per_param_rms_clip(0.003)
        .build()
        .unwrap();
    let mut cpu = CpuOptimizer::new(cfg.clone()).unwrap();
    let mut gpu = StreamBlockNca::new(cfg.clone()).unwrap();
    let drv = Arc::clone(gpu.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();

    let (em, en) = (32768, 256);
    let ch_e = cpu.register_param("model.embed_tokens.weight", em, en, DType::Fp32).unwrap();
    let gh_e = gpu.register_param("model.embed_tokens.weight", em, en, DType::Fp32).unwrap();
    assert_eq!(gpu.param_spec(gh_e).unwrap().kind, ParamKind::Embed2D);
    assert_eq!(
        gpu.state_memory_bytes(),
        4 * (em + en) + PER_SLOT_SCALAR_BYTES,
        "Embed2D state must have ZERO 64x64 NCA grid overhead"
    );

    let mut w_e_cpu = det_f32(em * en, 5001, 0.05);
    let mut w_e_gpu = DeviceBuffer::from_slice(Arc::clone(&drv), &w_e_cpu).unwrap();
    let mut g_e_gpu = DeviceBuffer::alloc(Arc::clone(&drv), em * en * 4).unwrap();

    for step in 0..3 {
        let g = det_f32(em * en, 5100 + step, 0.01);
        g_e_gpu.copy_from_host(&g).unwrap();
        assert!(cpu.step_param_fp32(ch_e, &mut w_e_cpu, &g));
        gpu.step_param_bufs(gh_e, &mut w_e_gpu, &g_e_gpu, stream.raw()).unwrap();
    }
    stream.synchronize().unwrap();

    let w_e_out: Vec<f32> = w_e_gpu.to_vec(em * en).unwrap();
    let es_gpu = gpu.read_embed2d_state(gh_e, stream.raw()).unwrap();
    let es_cpu = cpu.param_state(ch_e).as_embed2d().unwrap();
    let diff_ew = max_abs_diff(&w_e_out, &w_e_cpu);
    let diff_er = max_abs_diff(&es_gpu.r, &es_cpu.r);
    let diff_ec = max_abs_diff(&es_gpu.c, &es_cpu.c);
    assert!(diff_ew < 1e-4, "Embed2D 32768x256 W diff={diff_ew}");
    assert!(diff_er < 1e-5, "Embed2D 32768x256 r diff={diff_er}");
    assert!(diff_ec < 1e-5, "Embed2D 32768x256 c diff={diff_ec}");

    // 2. EXAONE-1.2B scale Huge-Vocab Embedding: 102400 x 2048 FP16 live on RX 6600!
    {
        let mut gpu_big = StreamBlockNca::new(cfg.clone()).unwrap();
        let (bm, bn) = (102400, 2048);
        let h_big = gpu_big
            .register_param("model.embed_tokens.weight", bm, bn, DType::Fp16)
            .unwrap();
        assert_eq!(gpu_big.param_spec(h_big).unwrap().kind, ParamKind::Embed2D);
        let expected_state = 4 * (bm + bn) + PER_SLOT_SCALAR_BYTES;
        assert_eq!(gpu_big.state_memory_bytes(), expected_state);

        let nbytes = bm * bn * 2; // 419.4 MB
        let mut w_big = DeviceBuffer::alloc_zeroed(Arc::clone(&drv), nbytes).unwrap();
        let g_big = DeviceBuffer::alloc_zeroed(Arc::clone(&drv), nbytes).unwrap();
        gpu_big.step_param_bufs(h_big, &mut w_big, &g_big, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(gpu_big.read_param_step(h_big, stream.raw()).unwrap(), 1);
        println!(
            "[PASS] Embed2D 102400x2048 FP16 live GPU step succeeded (state={} B = {:.5} B/param)",
            expected_state,
            expected_state as f64 / (bm * bn) as f64
        );
    }

    // 3. Vector1D LayerNorm & Bias (shapes crossing BLOCK_1D=1024 boundary, all 3 dtypes + ZERO weight decay check!)
    let cfg_wd = Config::builder()
        .lr(1e-2)
        .weight_decay(0.5) // deliberately huge WD: Vector1D MUST ignore weight_decay!
        .per_param_rms_clip(0.003)
        .build()
        .unwrap();
    let mut cpu_1d = CpuOptimizer::new(cfg_wd.clone()).unwrap();
    let mut gpu_1d = StreamBlockNca::new(cfg_wd).unwrap();

    // Check zero-grad leaves Vector1D weight untouched despite weight_decay=0.5!
    let ch_zero = cpu_1d.register_param("ln.zero_wd_check", 1, 2048, DType::Fp32).unwrap();
    let gh_zero = gpu_1d.register_param("ln.zero_wd_check", 1, 2048, DType::Fp32).unwrap();
    let w_ones = vec![1.5_f32; 2048];
    let g_zeros = vec![0.0_f32; 2048];
    let mut w_ones_cpu = w_ones.clone();
    let mut w_ones_gpu = DeviceBuffer::from_slice(Arc::clone(&drv), &w_ones).unwrap();
    let g_zeros_gpu = DeviceBuffer::from_slice(Arc::clone(&drv), &g_zeros).unwrap();
    cpu_1d.step_param_fp32(ch_zero, &mut w_ones_cpu, &g_zeros);
    gpu_1d.step_param_bufs(gh_zero, &mut w_ones_gpu, &g_zeros_gpu, stream.raw()).unwrap();
    stream.synchronize().unwrap();
    let w_ones_out: Vec<f32> = w_ones_gpu.to_vec(2048).unwrap();
    assert_eq!(w_ones_out, w_ones, "Vector1D MUST NOT apply weight decay!");
    assert_eq!(w_ones_cpu, w_ones);

    // Multi-step parity across (1, 1025), (768, 1), and (32, 128) in FP32, FP16, BF16
    for &(r, c, dt, label) in &[
        (1usize, 1025usize, DType::Fp32, "ln_1025_fp32"),
        (768, 1, DType::Fp32, "bias_768_fp32"),
        (32, 128, DType::Fp32, "small2d_32x128_fp32"),
        (1, 2048, DType::Fp16, "ln_2048_fp16"),
        (1, 2048, DType::Bf16, "ln_2048_bf16"),
    ] {
        let ch = cpu_1d.register_param(label, r, c, dt).unwrap();
        let gh = gpu_1d.register_param(label, r, c, dt).unwrap();
        assert_eq!(gpu_1d.param_spec(gh).unwrap().kind, ParamKind::Vector1D);
        let n_el = r * c;
        match dt {
            DType::Fp32 => {
                let mut wc = det_f32(n_el, 6000 + n_el as u64, 1.0);
                let mut wg = DeviceBuffer::from_slice(Arc::clone(&drv), &wc).unwrap();
                for s in 0..5 {
                    let g = det_f32(n_el, 6100 + s * 13 + n_el as u64, 0.02);
                    let gd = DeviceBuffer::from_slice(Arc::clone(&drv), &g).unwrap();
                    cpu_1d.step_param_fp32(ch, &mut wc, &g);
                    gpu_1d.step_param_bufs(gh, &mut wg, &gd, stream.raw()).unwrap();
                }
                stream.synchronize().unwrap();
                let wo: Vec<f32> = wg.to_vec(n_el).unwrap();
                let vs_g = gpu_1d.read_vector1d_state(gh, stream.raw()).unwrap();
                let vs_c = cpu_1d.param_state(ch).as_vector1d().unwrap();
                assert!(max_abs_diff(&wo, &wc) < 1e-5, "{label} W mismatch");
                assert!(max_abs_diff(&vs_g.m, &vs_c.m) < 1e-6, "{label} m mismatch");
                assert!(max_abs_diff(&vs_g.v, &vs_c.v) < 1e-6, "{label} v mismatch");
            }
            DType::Fp16 | DType::Bf16 => {
                let mut wc: Vec<u16> = det_f32(n_el, 6200, 1.0)
                    .iter()
                    .map(|&x| if dt == DType::Fp16 { f32_to_f16_rne(x) } else { f32_to_bf16_rne(x) })
                    .collect();
                let mut wg = DeviceBuffer::from_slice(Arc::clone(&drv), &wc).unwrap();
                for s in 0..3 {
                    let g: Vec<u16> = det_f32(n_el, 6300 + s, 0.02)
                        .iter()
                        .map(|&x| if dt == DType::Fp16 { f32_to_f16_rne(x) } else { f32_to_bf16_rne(x) })
                        .collect();
                    let gd = DeviceBuffer::from_slice(Arc::clone(&drv), &g).unwrap();
                    if dt == DType::Fp16 {
                        cpu_1d.step_param_fp16(ch, &mut wc, &g);
                    } else {
                        cpu_1d.step_param_bf16(ch, &mut wc, &g);
                    }
                    gpu_1d.step_param_bufs(gh, &mut wg, &gd, stream.raw()).unwrap();
                }
                stream.synchronize().unwrap();
                let wo: Vec<u16> = wg.to_vec(n_el).unwrap();
                let exact = wo.iter().zip(wc.iter()).filter(|(a, b)| a == b).count();
                assert!(
                    exact as f64 / n_el as f64 > 0.99,
                    "{label} bit-exact SR matches too low: {exact}/{n_el}"
                );
            }
        }
    }

    println!(
        "[PASS] Huge Embed2D (32768x256 parity diff_W={diff_ew:.2e}, 102400x2048 live) + Vector1D (zero WD + FP32/FP16/BF16 parity)"
    );
}

#[test]
fn test_streaming_state_memory_and_zero_vram_leak_100_steps() {
    let cfg = Config::builder()
        .lr(3.5e-5)
        .weight_decay(0.01)
        .nca_every(2)
        .build()
        .unwrap();

    let mut gpu = StreamBlockNca::new(cfg).unwrap();
    let drv = Arc::clone(gpu.driver());
    let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();

    let (m, n) = (2048, 8192);
    let n_elems = m * n;
    let h = gpu
        .register_param("model.layers.0.mlp.down_proj.weight", m, n, DType::Fp16)
        .unwrap();

    // Verify exact state_memory_bytes() ~0.013–0.022 B/param on 2048x8192
    let state_bytes = gpu.state_memory_bytes();
    let expected_state = 4 * (m + n) + 48 * (m / 64) * (n / 64) + PER_SLOT_SCALAR_BYTES;
    assert_eq!(state_bytes, expected_state);
    let bpp = state_bytes as f64 / n_elems as f64;
    assert!(
        (0.013..=0.022).contains(&bpp),
        "expected 0.013..0.022 B/param on 2048x8192, got {bpp:.6} ({state_bytes} B)"
    );

    let initial_scratch = gpu.scratch_memory_bytes();
    let tensor_bytes = n_elems * 2; // 33.55 MiB FP16
    let w_buf = DeviceBuffer::alloc_zeroed(Arc::clone(&drv), tensor_bytes).unwrap();

    // Warm up allocator for 5 steps, then record baseline free VRAM
    let mut baseline_free = 0usize;
    let mut total_vram = 0usize;

    for step in 0..105 {
        let g_buf = DeviceBuffer::alloc_async(Arc::clone(&drv), tensor_bytes, stream.raw()).unwrap();
        g_buf.memset_zero_async(tensor_bytes, stream.raw()).unwrap();
        unsafe {
            gpu.step_param_and_free(h, w_buf.as_ptr(), g_buf, stream.raw()).unwrap();
        }
        gpu.finalize_step(stream.raw()).unwrap();

        if step == 4 {
            stream.synchronize().unwrap();
            let (free, total) = drv.mem_get_info().unwrap();
            baseline_free = free;
            total_vram = total;
        }
    }
    stream.synchronize().unwrap();
    let (final_free, _) = drv.mem_get_info().unwrap();
    let leaked_bytes = baseline_free.saturating_sub(final_free);

    assert_eq!(gpu.read_param_step(h, stream.raw()).unwrap(), 105);
    assert_eq!(
        gpu.scratch_memory_bytes(),
        initial_scratch,
        "scratch arena must never grow during stepping"
    );
    // Allow at most 2 MiB driver pool rounding slack; 100 * 33.55 MiB = 3.35 GiB would leak if freeing failed!
    assert!(
        leaked_bytes <= 2 * 1024 * 1024,
        "VRAM leak detected over 100 steps: baseline_free={baseline_free}, final_free={final_free}, leaked={leaked_bytes} B"
    );

    println!(
        "[PASS] 2048x8192 FP16 streaming: state={state_bytes} B ({bpp:.5} B/param), scratch={initial_scratch} B, VRAM baseline_free={:.1} MiB -> final_free={:.1} MiB / {:.1} MiB (leaked={} B)",
        baseline_free as f64 / (1024.0 * 1024.0),
        final_free as f64 / (1024.0 * 1024.0),
        total_vram as f64 / (1024.0 * 1024.0),
        leaked_bytes
    );
}
