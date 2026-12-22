//! Checks every GPU hash against the CPU: `cargo run --release --example gpu_test`
use verushash::gpu::{devices, Clmul, GpuConfig, GpuMiner};

fn main() {
    let lanes = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(4096);
    println!("devices: {:?}", devices().unwrap_or_default());
    for workgroup in [64, 256, 512] {
        for (clmul, cache_squares, fast_rem) in [
            (Clmul::Mul, true, true),
            (Clmul::Mul, false, true),
            (Clmul::Mul, true, false),
            (Clmul::Shift, true, true),
        ] {
            let mut gpu = GpuMiner::new(GpuConfig {
                lanes, workgroup, clmul, cache_squares, fast_rem, ..Default::default()
            }).unwrap();
            for v2_3 in [false, true] {
                match gpu.self_test(v2_3, 12) {
                    Ok(n) => println!(
                        "wg={workgroup} {clmul:?} sq={cache_squares} rem={fast_rem} v2.{}: {n} hashes match",
                        if v2_3 { 3 } else { 2 }
                    ),
                    Err(e) => {
                        println!(
                            "wg={workgroup} {clmul:?} sq={cache_squares} rem={fast_rem} v2.{}: FAIL: {e}",
                            if v2_3 { 3 } else { 2 }
                        );
                        std::process::exit(1);
                    }
                }
            }
        }
    }
}