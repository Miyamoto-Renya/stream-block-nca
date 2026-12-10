//! Minimal end-to-end Rust streaming example for `StreamBlockNCA-Zero(k2)` on AMD ROCm HIP.
//!
//! Run on RX 6600 with:
//! ```bash
//! HSA_OVERRIDE_GFX_VERSION=10.3.0 cargo run --release -p sbn-hip --example basic_stream
//! ```

use std::sync::Arc;

use sbn_hip::{DeviceBuffer, DType, HipStreamHandle, SbnHipError, StreamBlockNca};

fn main() -> Result<(), SbnHipError> {
    let mut opt = StreamBlockNca::builder()
        .lr(3.5e-5)
        .nca_every(2)
        .per_param_rms_clip(0.003)
        .build_hip()?;

    println!(
        "Initialized StreamBlockNca on HIP arch `{}` (lib: {})",
        opt.device_arch(),
        opt.driver().lib_path()
    );

    // Register a 4-layer transformer MLP chain + a 1D LayerNorm vector.
    let rows = 256;
    let cols = 512;
    let mut handles = Vec::new();
    let mut weights = Vec::new();
    let drv = Arc::clone(opt.driver());

    for layer in 0..4 {
        let name = format!("model.layers.{layer}.mlp.down_proj.weight");
        let h = opt.register_param(&name, rows, cols, DType::Fp32)?;
        let init_w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 31 + layer * 17) % 1000) as f32 * 1e-3) - 0.5)
            .collect();
        let w_buf = DeviceBuffer::from_slice(Arc::clone(&drv), &init_w)?;
        handles.push(h);
        weights.push(w_buf);
    }

    let norm_h = opt.register_param("model.norm.weight", 1, cols, DType::Fp32)?;
    let norm_w = DeviceBuffer::from_slice(Arc::clone(&drv), &vec![1.0_f32; cols])?;

    println!(
        "Registered {} params | persistent state = {} bytes | scratch arena = {} bytes",
        opt.param_count(),
        opt.state_memory_bytes(),
        opt.scratch_memory_bytes()
    );

    let stream = HipStreamHandle::create(Arc::clone(&drv))?;
    opt.prepare_topology()?;

    // Run 4 streaming optimizer steps, freeing each layer's gradient immediately after queuing.
    for step in 0..4 {
        for (layer, (&h, w_buf)) in handles.iter().zip(weights.iter_mut()).enumerate() {
            let scale = if layer == 2 { 0.05 } else { 0.005 };
            let grad: Vec<f32> = (0..rows * cols)
                .map(|i| scale * (((i + step * 13) % 97) as f32 / 97.0 - 0.5))
                .collect();
            let g_buf = DeviceBuffer::from_slice(Arc::clone(&drv), &grad)?;
            unsafe {
                opt.step_param_and_free(h, w_buf.as_ptr(), g_buf, stream.raw())?;
            }
        }

        let norm_g = DeviceBuffer::from_slice(Arc::clone(&drv), &vec![0.002_f32; cols])?;
        unsafe {
            opt.step_param_and_free(norm_h, norm_w.as_ptr(), norm_g, stream.raw())?;
        }

        opt.finalize_step(stream.raw())?;
    }

    stream.synchronize()?;

    println!("Completed {} global steps!", opt.global_step());
    for (layer, &h) in handles.iter().enumerate() {
        let ls = opt.read_layer_scalars(h, stream.raw())?;
        println!(
            "  layer {layer}: e={:+.4}, gamma_bar={:+.5}, de={:+.5}, dg={:+.5}",
            ls.e, ls.gamma_bar, ls.de, ls.dg
        );
    }

    let updated_norm: Vec<f32> = norm_w.to_vec(cols)?;
    println!("  model.norm.weight[0..4] = {:?}", &updated_norm[..4]);

    Ok(())
}
