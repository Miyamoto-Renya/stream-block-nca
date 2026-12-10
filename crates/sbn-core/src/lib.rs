//! Core specification, configuration, topology, stateless hashing/SR, and CPU reference engine
//! for `StreamBlockNCA-Zero(k2)` (zero external dependencies).

pub mod config;
pub mod cpu;
pub mod hash;
pub mod topology;
pub mod types;

pub use config::{Config, ConfigBuilder, ConfigError, DEFAULT_SEED};
pub use cpu::{Core2DState, CpuOptimizer, CpuParamState, Embed2DState, Vector1DState};
pub use hash::{
    bf16_to_f32, f16_to_f32, f32_to_bf16_rne, f32_to_f16_rne, fnv1a_32, philox4x32_10,
    rademacher_col_bits, rademacher_hash_u32, rademacher_row_bits, rademacher_sign,
    sr_f32_to_bf16, sr_f32_to_fp16, sr_seed,
};
pub use topology::{DepthChain, DepthStencilTable, ParsedLayer, Topology, parse_layer_key};
pub use types::{
    BLOCK_M, BLOCK_N, CORE_MAX_DIM, CORE_MIN_DIM, DType, PER_SLOT_SCALAR_BYTES, ParamHandle,
    ParamKind, ParamSpec, SKETCH_PROBES,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let r = philox4x32_10(seed, i as u64);
                // Uniform in [-1.0, 1.0]
                let u = ((r >> 8) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    #[test]
    fn config_strict_cfl_enforcement() {
        let ok = Config::builder().alpha_sp(0.25).alpha_dep(0.25).build();
        assert!(ok.is_ok(), "alpha_sp + alpha_dep == 0.5 must be accepted");

        let bad = Config::builder().alpha_sp(0.30).alpha_dep(0.21).build();
        assert!(matches!(bad, Err(ConfigError::CflViolation { .. })));

        let bad_neg = Config::builder().alpha_sp(-0.1).build();
        assert!(matches!(bad_neg, Err(ConfigError::InvalidParam { field: "alpha_sp", .. })));

        let bad_nca = Config::builder().nca_every(0).build();
        assert!(matches!(bad_nca, Err(ConfigError::InvalidParam { field: "nca_every", .. })));

        let def = Config::default();
        assert!(def.validate().is_ok());
        assert!((def.alpha_sp - 0.20).abs() < 1e-7);
        assert!((def.alpha_dep - 0.15).abs() < 1e-7);
        assert_eq!(def.nca_every, 2);
    }

    #[test]
    fn param_classification_and_state_memory() {
        assert_eq!(ParamKind::classify(2048, 1), ParamKind::Vector1D);
        assert_eq!(ParamKind::classify(1, 768), ParamKind::Vector1D);
        assert_eq!(ParamKind::classify(32, 256), ParamKind::Vector1D);
        assert_eq!(ParamKind::classify(64, 64), ParamKind::Core2D);
        assert_eq!(ParamKind::classify(130, 195), ParamKind::Core2D);
        assert_eq!(ParamKind::classify(2048, 8192), ParamKind::Core2D);
        assert_eq!(ParamKind::classify(16384, 16384), ParamKind::Core2D);
        assert_eq!(ParamKind::classify(32768, 256), ParamKind::Embed2D);
        assert_eq!(ParamKind::classify(102400, 2048), ParamKind::Embed2D);

        let spec = ParamSpec::new(0, "model.layers.0.mlp.down_proj.weight", 2048, 8192, DType::Fp16);
        assert_eq!(spec.br, 32);
        assert_eq!(spec.bc, 128);
        assert_eq!(spec.persistent_state_bytes(), 237_568);
        let bpp = spec.persistent_state_bytes() as f64 / spec.num_elems() as f64;
        assert!(bpp > 0.013 && bpp < 0.022, "unexpected bytes/param: {bpp}");
    }

    #[test]
    fn topology_parser_and_neumann_laplacian() {
        let p1 = parse_layer_key("model.layers.0.mlp.down_proj.weight").unwrap();
        assert_eq!(p1.layer_idx, 0);
        assert_eq!(p1.group_key, "model.layers.*.mlp.down_proj.weight");

        let p2 = parse_layer_key("transformer.h.11.mlp.c_fc.weight").unwrap();
        assert_eq!(p2.layer_idx, 11);
        assert_eq!(p2.group_key, "transformer.h.*.mlp.c_fc.weight");

        let p3 = parse_layer_key("encoder.block3.attn.weight").unwrap();
        assert_eq!(p3.layer_idx, 3);
        assert_eq!(p3.group_key, "encoder.block*.attn.weight");

        assert!(parse_layer_key("lm_head.weight").is_none());

        let mut topo = Topology::new();
        for l in 0..4 {
            topo.add_param(l, &format!("model.layers.{l}.mlp.down_proj.weight"), ParamKind::Core2D);
        }
        // Vector1D must not enter depth chain
        topo.add_param(4, "model.layers.0.input_layernorm.weight", ParamKind::Vector1D);

        let chains = topo.chains();
        assert_eq!(chains.len(), 1);
        assert_eq!(chains[0].slots, vec![0, 1, 2, 3]);

        let tbl = topo.build_stencil_table();
        assert_eq!(tbl.slot_cur, vec![0, 1, 2, 3]);
        assert_eq!(tbl.slot_prev, vec![0, 0, 1, 2]);
        assert_eq!(tbl.slot_next, vec![1, 2, 3, 3]);

        // Verify exact Neumann boundary + zero-sum conservation
        let e = [1.0_f32, 2.0, 5.0, 2.0, 99.0];
        let e_init = [1_i32, 1, 1, 1, 0];
        let gbar = [0.1_f32, 0.2, 0.4, 0.1, 0.0];
        let mut de = [0.0_f32; 5];
        let mut dg = [0.0_f32; 5];
        topo.compute_depth_laplacian(&e, &e_init, &gbar, &mut de, &mut dg);

        assert!((de[0] - 0.5).abs() < 1e-6);   // 0.5*(1+2) - 1 = +0.5
        assert!((de[1] - 1.0).abs() < 1e-6);   // 0.5*(1+5) - 2 = +1.0
        assert!((de[2] - (-3.0)).abs() < 1e-6); // 0.5*(2+2) - 5 = -3.0 (spiking dampened!)
        assert!((de[3] - 1.5).abs() < 1e-6);   // 0.5*(5+2) - 2 = +1.5
        assert_eq!(de[4], 0.0);
        // Discrete Neumann conservation: sum(de) == 0!
        let sum_de: f32 = de[0..4].iter().sum();
        assert!(sum_de.abs() < 1e-6, "Neumann Laplacian must conserve mass, got {sum_de}");
    }

    #[test]
    fn fp16_bf16_roundtrip_and_sr_unbiasedness() {
        // Exact roundtrips
        for &v in &[0.0_f32, -0.0, 1.0, -1.0, 0.5, 65504.0, -65504.0, 6.103515625e-5, 5.960464477539063e-8] {
            let h = f32_to_f16_rne(v);
            assert_eq!(f16_to_f32(h).to_bits(), v.to_bits(), "f16 roundtrip failed for {v}");
        }
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7E00).is_nan());

        // FP16 SR unbiasedness in normal range: 1.0 - 2e-5 (way below 1 FP16 ULP = 4.88e-4!)
        let target = 1.0_f32 - 2.0e-5_f32;
        let n_trials = 65_536usize;
        let mut sum = 0.0_f64;
        for i in 0..n_trials {
            let r = philox4x32_10(0x1234_5678_9ABC_DEF0, i as u64);
            let bits = sr_f32_to_fp16(target, r);
            sum += f16_to_f32(bits) as f64;
        }
        let mean = sum / n_trials as f64;
        assert!(
            (mean - target as f64).abs() < 5e-6,
            "FP16 normal SR biased: mean={mean}, target={target}"
        );

        // FP16 SR unbiasedness in subnormal range (below min FP16 subnormal 5.96e-8!)
        let tiny = -1.5e-8_f32;
        let mut sum_sub = 0.0_f64;
        for i in 0..n_trials {
            let r = philox4x32_10(0xCAFE_BABE_1111_2222, i as u64);
            let bits = sr_f32_to_fp16(tiny, r);
            sum_sub += f16_to_f32(bits) as f64;
        }
        let mean_sub = sum_sub / n_trials as f64;
        assert!(
            (mean_sub - tiny as f64).abs() < 1e-9,
            "FP16 subnormal SR biased: mean={mean_sub}, target={tiny}"
        );

        // BF16 SR unbiasedness: 1.0 + 1e-4 (below 1 BF16 ULP = 7.8125e-3!)
        let target_bf = 1.0_f32 + 1.0e-4_f32;
        let mut sum_bf = 0.0_f64;
        for i in 0..n_trials {
            let r = philox4x32_10(0xDEAD_BEEF_0000_0042, i as u64);
            let bits = sr_f32_to_bf16(target_bf, r);
            sum_bf += bf16_to_f32(bits) as f64;
        }
        let mean_bf = sum_bf / n_trials as f64;
        assert!(
            (mean_bf - target_bf as f64).abs() < 5e-5,
            "BF16 SR biased: mean={mean_bf}, target={target_bf}"
        );

        // Overflow safety at max finite values
        let max_fp16 = sr_f32_to_fp16(1e10_f32, u32::MAX);
        assert_eq!(max_fp16, 0x7BFF); // 65504.0, never Inf!
        let max_bf16 = sr_f32_to_bf16(f32::MAX, u32::MAX);
        assert_eq!(max_bf16, 0x7F7F); // max finite BF16, never Inf!
    }

    #[test]
    fn core2d_k2_lazy_nca_and_non_multiple_of_64() {
        let cfg = Config::builder().lr(1e-3).nca_every(2).build().unwrap();
        let mut opt = CpuOptimizer::new(cfg).unwrap();
        let h = opt.register_param("model.layers.0.mlp.w", 130, 195, DType::Fp32).unwrap();

        let mut w = det_vec(130 * 195, 1, 0.1);
        let g1 = det_vec(130 * 195, 2, 0.01);
        let g2 = det_vec(130 * 195, 3, 0.01);
        let g3 = det_vec(130 * 195, 4, 0.01);

        // Step 1: do_nca = true
        assert!(opt.step_param_fp32(h, &mut w, &g1));
        opt.finalize_step();
        let gain_s1 = opt.param_state(h).as_core2d().unwrap().gain_grid.clone();
        let gamma_s1 = opt.param_state(h).as_core2d().unwrap().gamma.clone();
        let e_s1 = opt.layer_e(h);
        assert!(w.iter().all(|v| v.is_finite()));
        assert!(gamma_s1.iter().all(|v| v.abs() <= 0.50 + 1e-6));

        // Step 2: do_nca = false (k=2) -> gain_grid, gamma, e_layer MUST stay cached!
        assert!(opt.step_param_fp32(h, &mut w, &g2));
        opt.finalize_step();
        let gain_s2 = opt.param_state(h).as_core2d().unwrap().gain_grid.clone();
        let gamma_s2 = opt.param_state(h).as_core2d().unwrap().gamma.clone();
        assert_eq!(gain_s1, gain_s2, "gain_grid must be cached on step 2 (k=2)");
        assert_eq!(gamma_s1, gamma_s2, "gamma must be cached on step 2 (k=2)");
        assert_eq!(e_s1, opt.layer_e(h), "layer_e must be cached on step 2 (k=2)");

        // Step 3: do_nca = true -> gain_grid & gamma refresh!
        assert!(opt.step_param_fp32(h, &mut w, &g3));
        opt.finalize_step();
        let gamma_s3 = opt.param_state(h).as_core2d().unwrap().gamma.clone();
        assert_ne!(gamma_s2, gamma_s3, "gamma must refresh on step 3 (k=2)");
        assert!(gamma_s3.iter().all(|v| v.abs() <= 0.50 + 1e-6));
    }

    #[test]
    fn depth_coupling_6_layer_boosts_lagging_dampens_spiking() {
        let cfg = Config::builder()
            .lr(1e-4)
            .nca_every(1)
            .delta_max(0.50)
            .build()
            .unwrap();
        let mut opt = CpuOptimizer::new(cfg).unwrap();

        let n_layers = 6usize;
        let handles: Vec<ParamHandle> = (0..n_layers)
            .map(|l| {
                opt.register_param(
                    format!("model.layers.{l}.mlp.down_proj.weight"),
                    64,
                    64,
                    DType::Fp32,
                )
                .unwrap()
            })
            .collect();

        let mut ws: Vec<Vec<f32>> = (0..n_layers)
            .map(|l| det_vec(64 * 64, 100 + l as u64, 0.5))
            .collect();
        let base_g = det_vec(64 * 64, 999, 0.002);

        // Layer 1 lags (0.05x grad), Layer 4 spikes (20x grad), others normal (1.0x grad)
        let scales = [1.0_f32, 0.05, 1.0, 1.0, 20.0, 1.0];

        for _step in 0..8 {
            for l in 0..n_layers {
                let g: Vec<f32> = base_g.iter().map(|&v| v * scales[l]).collect();
                assert!(opt.step_param_fp32(handles[l], &mut ws[l], &g));
            }
            opt.finalize_step();
        }

        // Verify strict CFL bound |gamma| <= delta_max everywhere
        for &h in &handles {
            let st = opt.param_state(h).as_core2d().unwrap();
            assert!(st.gamma.iter().all(|&g| g.abs() <= 0.50 + 1e-6));
        }

        // Lagging layer (1) must have positive de and higher gamma_bar than spiking layer (4)!
        assert!(opt.layer_de(handles[1]) > 0.0, "lagging layer de should be positive");
        assert!(opt.layer_de(handles[4]) < 0.0, "spiking layer de should be negative");
        assert!(
            opt.layer_gamma_bar(handles[1]) > opt.layer_gamma_bar(handles[2]),
            "lagging layer should be boosted relative to normal layer"
        );
        assert!(
            opt.layer_gamma_bar(handles[4]) < opt.layer_gamma_bar(handles[3]),
            "spiking layer should be dampened relative to normal layer"
        );
    }

    #[test]
    fn nan_inf_guard_skips_atomically_across_all_kinds() {
        let cfg = Config::builder().lr(1e-3).build().unwrap();
        let mut opt = CpuOptimizer::new(cfg).unwrap();

        let h_core = opt.register_param("model.layers.0.w", 64, 64, DType::Fp32).unwrap();
        let h_embed = opt.register_param("embed.weight", 16385, 64, DType::Fp32).unwrap();
        let h_vec = opt.register_param("norm.weight", 128, 1, DType::Fp32).unwrap();

        let mut w_core = det_vec(64 * 64, 10, 0.2);
        let w_core_orig = w_core.clone();
        let mut g_core = det_vec(64 * 64, 11, 0.01);
        g_core[4095] = f32::NAN;
        assert!(!opt.step_param_fp32(h_core, &mut w_core, &g_core));
        assert_eq!(w_core, w_core_orig);
        assert_eq!(opt.param_step(h_core), 0);
        assert!(opt.param_state(h_core).as_core2d().unwrap().r.iter().all(|&x| x == 0.0));

        let mut w_emb = det_vec(16385 * 64, 12, 0.2);
        let w_emb_orig = w_emb.clone();
        let mut g_emb = det_vec(16385 * 64, 13, 0.01);
        g_emb[1000] = f32::INFINITY;
        assert!(!opt.step_param_fp32(h_embed, &mut w_emb, &g_emb));
        assert_eq!(w_emb, w_emb_orig);
        assert_eq!(opt.param_step(h_embed), 0);

        let mut w_vec = det_vec(128, 14, 1.0);
        let w_vec_orig = w_vec.clone();
        let mut g_vec = det_vec(128, 15, 0.01);
        g_vec[127] = f32::NEG_INFINITY;
        assert!(!opt.step_param_fp32(h_vec, &mut w_vec, &g_vec));
        assert_eq!(w_vec, w_vec_orig);
        assert_eq!(opt.param_step(h_vec), 0);
    }

    #[test]
    fn fp16_200_tiny_updates_zero_swamping() {
        // 200 tiny updates at lr = 2e-5 (strictly below 1 FP16 ULP at W=1.0)
        let cfg = Config::builder()
            .lr(2.0e-5)
            .weight_decay(0.0)
            .per_param_rms_clip(0.0)
            .nca_every(2)
            .build()
            .unwrap();
        let mut opt_f16 = CpuOptimizer::new(cfg.clone()).unwrap();
        let mut opt_f32 = CpuOptimizer::new(cfg).unwrap();

        let h16 = opt_f16.register_param("test.sr", 64, 64, DType::Fp16).unwrap();
        let h32 = opt_f32.register_param("test.sr", 64, 64, DType::Fp32).unwrap();

        let mut w16 = vec![f32_to_f16_rne(1.0); 64 * 64];
        let mut w32 = vec![1.0_f32; 64 * 64];
        let g16 = vec![f32_to_f16_rne(0.01); 64 * 64];
        let g32 = vec![f16_to_f32(f32_to_f16_rne(0.01)); 64 * 64];

        for _ in 0..200 {
            assert!(opt_f16.step_param_fp16(h16, &mut w16, &g16));
            assert!(opt_f32.step_param_fp32(h32, &mut w32, &g32));
            opt_f16.finalize_step();
            opt_f32.finalize_step();
        }

        let mean16: f64 = w16.iter().map(|&b| f16_to_f32(b) as f64).sum::<f64>() / (64.0 * 64.0);
        let mean32: f64 = w32.iter().map(|&v| v as f64).sum::<f64>() / (64.0 * 64.0);
        let drift16 = 1.0 - mean16;
        let drift32 = 1.0 - mean32;
        assert!(drift16 > 0.003, "FP16 SR swamped! drift16={drift16}");
        assert!(
            (drift16 - drift32).abs() / drift32 < 0.05,
            "FP16 SR mean drift diverged from FP32: drift16={drift16}, drift32={drift32}"
        );
    }

    #[test]
    fn vector1d_and_embed2d_progress() {
        let cfg = Config::builder().lr(1e-2).weight_decay(0.01).build().unwrap();
        let mut opt = CpuOptimizer::new(cfg).unwrap();

        // Vector1D: zero weight decay check when g == 0
        let h_v = opt.register_param("ln.weight", 64, 1, DType::Fp32).unwrap();
        let mut w_v = vec![1.0_f32; 64];
        let g_zero = vec![0.0_f32; 64];
        assert!(opt.step_param_fp32(h_v, &mut w_v, &g_zero));
        assert!(w_v.iter().all(|&x| (x - 1.0).abs() < 1e-7), "Vector1D must have zero weight decay");

        // Vector1D nonzero grad descends
        let g_pos = vec![0.001_f32; 64];
        assert!(opt.step_param_fp32(h_v, &mut w_v, &g_pos));
        assert!(w_v.iter().all(|&x| x < 1.0), "Vector1D should descend with positive gradient");

        // Embed2D descends + applies decoupled WD
        let h_e = opt.register_param("wte.weight", 16385, 64, DType::Fp32).unwrap();
        let mut w_e = vec![1.0_f32; 16385 * 64];
        let g_e = vec![0.001_f32; 16385 * 64];
        assert!(opt.step_param_fp32(h_e, &mut w_e, &g_e));
        assert!(w_e.iter().all(|&x| x.is_finite() && x < 1.0));
    }

    #[test]
    fn step_param_bytes_dispatches_all_dtypes() {
        let cfg = Config::builder().lr(1e-3).build().unwrap();
        let mut opt = CpuOptimizer::new(cfg).unwrap();
        let h = opt.register_param("bias", 16, 1, DType::Bf16).unwrap();

        let mut w_bytes: Vec<u8> = (0..16)
            .flat_map(|_| f32_to_bf16_rne(1.0).to_ne_bytes())
            .collect();
        let g_bytes: Vec<u8> = (0..16)
            .flat_map(|_| f32_to_bf16_rne(0.002).to_ne_bytes())
            .collect();
        assert!(opt.step_param_bytes(h, &mut w_bytes, &g_bytes).unwrap());
        assert_eq!(opt.param_step(h), 1);
    }

    #[test]
    fn philox_golden_vectors_match_triton_3_2_rx6600() {
        // Golden vectors verified directly against Triton 3.2.0 tl.randint on AMD RX 6600 (gfx1030)
        let seed = 0x5342_4E30_2026_0001_u64;
        let expected: [u32; 8] = [
            0x9f4f_7ca8,
            0x4031_7de2,
            0x1d8b_f831,
            0x6f9b_588a,
            0xc132_8df5,
            0x050f_88ca,
            0xe816_93df,
            0x2596_f959,
        ];
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(
                philox4x32_10(seed, i as u64),
                exp,
                "Philox mismatch at offset {i}"
            );
        }
    }

    #[test]
    fn loss_scale_exact_unscaling_and_zero_grad_safety() {
        // Power-of-2 loss scale must yield bit-exact identical updates to unscaled grads
        let cfg1 = Config::builder().lr(1e-3).loss_scale(1.0).build().unwrap();
        let cfg2 = Config::builder().lr(1e-3).loss_scale(256.0).build().unwrap();
        let mut opt1 = CpuOptimizer::new(cfg1).unwrap();
        let mut opt2 = CpuOptimizer::new(cfg2).unwrap();

        let h1 = opt1.register_param("model.layers.0.w", 64, 128, DType::Fp32).unwrap();
        let h2 = opt2.register_param("model.layers.0.w", 64, 128, DType::Fp32).unwrap();

        let mut w1 = det_vec(64 * 128, 77, 0.25);
        let mut w2 = w1.clone();
        let g1 = det_vec(64 * 128, 88, 0.004);
        let g2: Vec<f32> = g1.iter().map(|&v| v * 256.0).collect();

        assert!(opt1.step_param_fp32(h1, &mut w1, &g1));
        assert!(opt2.step_param_fp32(h2, &mut w2, &g2));
        for (a, b) in w1.iter().zip(w2.iter()) {
            assert!((a - b).abs() < 1e-6, "loss_scale mismatch: {a} vs {b}");
        }

        // All-zero weights & all-zero gradients must stay completely finite (zero NaN/Inf)
        let mut opt_z = CpuOptimizer::new(Config::default()).unwrap();
        let hz = opt_z.register_param("zero.w", 64, 64, DType::Fp32).unwrap();
        let mut wz = vec![0.0_f32; 64 * 64];
        let gz = vec![0.0_f32; 64 * 64];
        assert!(opt_z.step_param_fp32(hz, &mut wz, &gz));
        opt_z.finalize_step();
        assert!(wz.iter().all(|v| v.is_finite() && *v == 0.0));
        let st = opt_z.param_state(hz).as_core2d().unwrap();
        assert!(st.gain_grid.iter().all(|v| v.is_finite()));
        assert!(st.gamma.iter().all(|v| v.is_finite()));

        // Dynamic mutators reject invalid values
        assert!(opt_z.set_lr(-1.0).is_err());
        assert!(opt_z.set_lr(f32::NAN).is_err());
        assert!(opt_z.set_loss_scale(0.0).is_err());
        assert!(opt_z.set_loss_scale(-1.0).is_err());
        assert!(opt_z.set_lr(1e-4).is_ok());
        assert!(opt_z.set_loss_scale(1024.0).is_ok());
    }
}
