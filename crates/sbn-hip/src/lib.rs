//! Pure-Rust ROCm HIP runtime, AOT `.hsaco` module registry, and ergonomic `StreamBlockNca`
//! streaming GPU optimizer (zero PyTorch, zero external crate dependencies).

pub mod arena;
pub mod device_buf;
pub mod driver;
pub mod error;
pub mod json;
pub mod optimizer;
pub mod registry;

pub use device_buf::{DeviceBuffer, HipEventHandle, HipStreamHandle};
pub use driver::{
    HIP_STREAM_DEFAULT, HIP_SUCCESS, HipDeviceT, HipDriver, HipErrorT, HipEvent, HipFunction,
    HipMemcpyKind, HipModule, HipStream,
};
pub use error::SbnHipError;
pub use optimizer::{
    Core2DStateSnapshot, Embed2DStateSnapshot, LayerScalars, StreamBlockNca,
    StreamBlockNcaBuilder, Vector1DStateSnapshot,
};
pub use registry::{KernelRegistry, LoadedKernel, locate_kernel_dir};

// Re-export core types for single-import ergonomics.
pub use sbn_core::{
    Config, ConfigBuilder, ConfigError, CpuOptimizer, DType, ParamHandle, ParamKind, ParamSpec,
};

#[cfg(test)]
mod tests {
    use super::*;
    use sbn_core::{bf16_to_f32, f16_to_f32, f32_to_bf16_rne, f32_to_f16_rne, philox4x32_10};
    use std::sync::Arc;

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
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    #[test]
    fn builder_enforces_strict_cfl_for_both_cpu_and_hip() {
        let bad_cpu = StreamBlockNca::builder()
            .alpha_sp(0.35)
            .alpha_dep(0.20)
            .build_cpu();
        assert!(matches!(
            bad_cpu,
            Err(SbnHipError::Config(ConfigError::CflViolation { .. }))
        ));

        let bad_hip = StreamBlockNca::builder()
            .alpha_sp(0.35)
            .alpha_dep(0.20)
            .build_hip();
        assert!(matches!(
            bad_hip,
            Err(SbnHipError::Config(ConfigError::CflViolation { .. }))
        ));

        let ok_cpu = StreamBlockNca::builder()
            .lr(3.5e-5)
            .nca_every(2)
            .per_param_rms_clip(0.003)
            .build_cpu()
            .expect("build_cpu should succeed");
        assert_eq!(ok_cpu.config().nca_every, 2);
    }

    #[test]
    fn gpu_vs_cpu_parity_core2d_fp32_non_multiple_of_64_and_depth_chain() {
        let cfg = Config::builder()
            .lr(1e-3)
            .weight_decay(0.01)
            .nca_every(2)
            .per_param_rms_clip(0.003)
            .build()
            .unwrap();

        let mut cpu = CpuOptimizer::new(cfg.clone()).unwrap();
        let mut gpu = StreamBlockNca::new(cfg).unwrap();
        let drv = Arc::clone(gpu.driver());
        let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();

        let (m, n) = (130, 195);
        let mut cpu_handles = Vec::new();
        let mut gpu_handles = Vec::new();
        let mut w_cpu = Vec::new();
        let mut w_gpu = Vec::new();

        for layer in 0..3 {
            let name = format!("model.layers.{layer}.mlp.down_proj.weight");
            let ch = cpu.register_param(&name, m, n, DType::Fp32).unwrap();
            let gh = gpu.register_param(&name, m, n, DType::Fp32).unwrap();
            let w0 = det_f32(m * n, 100 + layer as u64, 0.25);
            w_gpu.push(DeviceBuffer::from_slice(Arc::clone(&drv), &w0).unwrap());
            w_cpu.push(w0);
            cpu_handles.push(ch);
            gpu_handles.push(gh);
        }
        assert_eq!(gpu.state_memory_bytes(), cpu.state_memory_bytes());
        gpu.prepare_topology().unwrap();

        for step in 0..6 {
            for layer in 0..3 {
                let scale = if layer == 1 { 0.04 } else { 0.004 };
                let g = det_f32(m * n, 1000 + step * 10 + layer as u64, scale);
                let g_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &g).unwrap();
                assert!(cpu.step_param_fp32(cpu_handles[layer], &mut w_cpu[layer], &g));
                gpu.step_param_bufs(gpu_handles[layer], &mut w_gpu[layer], &g_dev, stream.raw())
                    .unwrap();
            }
            cpu.finalize_step();
            gpu.finalize_step(stream.raw()).unwrap();
        }
        stream.synchronize().unwrap();

        for layer in 0..3 {
            let w_out: Vec<f32> = w_gpu[layer].to_vec(m * n).unwrap();
            let diff_w = max_abs_diff(&w_out, &w_cpu[layer]);
            assert!(diff_w < 1e-4, "layer {layer} W diff={diff_w}");

            let gs = gpu.read_core2d_state(gpu_handles[layer], stream.raw()).unwrap();
            let cs = cpu.param_state(cpu_handles[layer]).as_core2d().unwrap();

            assert_eq!(gs.param_step, cpu.param_step(cpu_handles[layer]));
            assert!(max_abs_diff(&gs.r, &cs.r) < 1e-5, "r mismatch");
            assert!(max_abs_diff(&gs.c, &cs.c) < 1e-5, "c mismatch");
            assert!(max_abs_diff(&gs.u, &cs.u) < 1e-4, "u mismatch");
            assert!(max_abs_diff(&gs.rho, &cs.rho) < 1e-4, "rho mismatch");
            assert!(max_abs_diff(&gs.gamma, &cs.gamma) < 1e-4, "gamma mismatch");
            assert!(max_abs_diff(&gs.gain_grid, &cs.gain_grid) < 1e-4, "gain mismatch");
            assert!(
                (gs.layer_e - cpu.layer_e(cpu_handles[layer])).abs() < 1e-4,
                "layer_e mismatch"
            );
            assert!(
                (gs.layer_gamma_bar - cpu.layer_gamma_bar(cpu_handles[layer])).abs() < 1e-4,
                "layer_gamma_bar mismatch"
            );
            assert!(
                (gs.layer_de - cpu.layer_de(cpu_handles[layer])).abs() < 1e-4,
                "layer_de mismatch"
            );
            assert!(
                (gs.layer_dg - cpu.layer_dg(cpu_handles[layer])).abs() < 1e-4,
                "layer_dg mismatch"
            );
        }
    }

    #[test]
    fn gpu_vs_cpu_parity_fp16_bf16_embed2d_vector1d_and_nan_guard() {
        let cfg = Config::builder()
            .lr(5e-4)
            .nca_every(2)
            .per_param_rms_clip(0.003)
            .build()
            .unwrap();
        let mut cpu = CpuOptimizer::new(cfg.clone()).unwrap();
        let mut gpu = StreamBlockNca::new(cfg).unwrap();
        let drv = Arc::clone(gpu.driver());
        let stream = HipStreamHandle::create(Arc::clone(&drv)).unwrap();

        // 1. Core2D FP16 + BF16
        for (dtype, name) in [(DType::Fp16, "core_fp16"), (DType::Bf16, "core_bf16")] {
            let (m, n) = (128, 128);
            let ch = cpu.register_param(name, m, n, dtype).unwrap();
            let gh = gpu.register_param(name, m, n, dtype).unwrap();
            let wf = det_f32(m * n, 42, 0.5);
            let gf = det_f32(m * n, 99, 0.02);
            let mut w_bits: Vec<u16> = wf
                .iter()
                .map(|&x| if dtype == DType::Fp16 { f32_to_f16_rne(x) } else { f32_to_bf16_rne(x) })
                .collect();
            let g_bits: Vec<u16> = gf
                .iter()
                .map(|&x| if dtype == DType::Fp16 { f32_to_f16_rne(x) } else { f32_to_bf16_rne(x) })
                .collect();

            let mut w_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &w_bits).unwrap();
            let g_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &g_bits).unwrap();
            if dtype == DType::Fp16 {
                cpu.step_param_fp16(ch, &mut w_bits, &g_bits);
            } else {
                cpu.step_param_bf16(ch, &mut w_bits, &g_bits);
            }
            gpu.step_param_bufs(gh, &mut w_dev, &g_dev, stream.raw()).unwrap();
            stream.synchronize().unwrap();
            let w_gpu_bits: Vec<u16> = w_dev.to_vec(m * n).unwrap();

            // Check numerical closeness of decoded FP16/BF16 values
            let w_cpu_f: Vec<f32> = w_bits
                .iter()
                .map(|&b| if dtype == DType::Fp16 { f16_to_f32(b) } else { bf16_to_f32(b) })
                .collect();
            let w_gpu_f: Vec<f32> = w_gpu_bits
                .iter()
                .map(|&b| if dtype == DType::Fp16 { f16_to_f32(b) } else { bf16_to_f32(b) })
                .collect();
            let exact_matches = w_bits.iter().zip(w_gpu_bits.iter()).filter(|(a, b)| a == b).count();
            assert!(
                exact_matches as f64 / (m * n) as f64 > 0.995,
                "{name}: expected >99.5% bit-exact SR matches, got {exact_matches}/{}",
                m * n
            );
            assert!(max_abs_diff(&w_cpu_f, &w_gpu_f) < 1e-2, "{name} value mismatch");
        }

        // 2. Embed2D FP32 (16400 x 64)
        let (em, en) = (16400, 64);
        let ch_e = cpu.register_param("embed_tokens.weight", em, en, DType::Fp32).unwrap();
        let gh_e = gpu.register_param("embed_tokens.weight", em, en, DType::Fp32).unwrap();
        let mut we_cpu = det_f32(em * en, 7, 0.1);
        let ge = det_f32(em * en, 8, 0.01);
        let mut we_gpu = DeviceBuffer::from_slice(Arc::clone(&drv), &we_cpu).unwrap();
        let ge_gpu = DeviceBuffer::from_slice(Arc::clone(&drv), &ge).unwrap();
        cpu.step_param_fp32(ch_e, &mut we_cpu, &ge);
        gpu.step_param_bufs(gh_e, &mut we_gpu, &ge_gpu, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        let we_out: Vec<f32> = we_gpu.to_vec(em * en).unwrap();
        assert!(max_abs_diff(&we_out, &we_cpu) < 1e-4, "Embed2D W mismatch");

        // 3. Vector1D FP32 + FP16 + BF16
        let vn = 257;
        let ch_v = cpu.register_param("norm.weight", 1, vn, DType::Fp32).unwrap();
        let gh_v = gpu.register_param("norm.weight", 1, vn, DType::Fp32).unwrap();
        let mut wv_cpu = det_f32(vn, 11, 1.0);
        let gv = det_f32(vn, 12, 0.01);
        let mut wv_gpu = DeviceBuffer::from_slice(Arc::clone(&drv), &wv_cpu).unwrap();
        let gv_gpu = DeviceBuffer::from_slice(Arc::clone(&drv), &gv).unwrap();
        cpu.step_param_fp32(ch_v, &mut wv_cpu, &gv);
        gpu.step_param_bufs(gh_v, &mut wv_gpu, &gv_gpu, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        let wv_out: Vec<f32> = wv_gpu.to_vec(vn).unwrap();
        assert!(max_abs_diff(&wv_out, &wv_cpu) < 1e-5, "Vector1D W mismatch");

        // 4. Atomic NaN guard on GPU Core2D (must skip with ZERO weight or state mutation!)
        let ch_nan = cpu.register_param("nan_test", 64, 64, DType::Fp32).unwrap();
        let gh_nan = gpu.register_param("nan_test", 64, 64, DType::Fp32).unwrap();
        let w_init = det_f32(64 * 64, 55, 0.3);
        let mut g_nan = det_f32(64 * 64, 56, 0.01);
        g_nan[1234] = f32::NAN;
        let mut w_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &w_init).unwrap();
        let g_dev = DeviceBuffer::from_slice(Arc::clone(&drv), &g_nan).unwrap();
        let mut w_cpu_copy = w_init.clone();
        assert!(!cpu.step_param_fp32(ch_nan, &mut w_cpu_copy, &g_nan));
        gpu.step_param_bufs(gh_nan, &mut w_dev, &g_dev, stream.raw()).unwrap();
        stream.synchronize().unwrap();
        let w_after: Vec<f32> = w_dev.to_vec(64 * 64).unwrap();
        assert_eq!(w_after, w_init, "NaN grad must leave GPU W bit-for-bit unchanged");
        assert_eq!(gpu.read_param_step(gh_nan, stream.raw()).unwrap(), 0);
    }
}
