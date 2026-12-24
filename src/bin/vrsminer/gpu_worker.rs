//! Drives the Vulkan backend for the miner.

use std::time::{Duration, Instant};

use verushash::gpu::{devices, Clmul, GpuBatch, GpuConfig, GpuMiner};
use verushash::verushash::PreparedJob;

pub const GPU_WORKER_ID: u16 = 0xffff;
const BATCH_TARGET: Duration = Duration::from_millis(350);

pub struct Gpu {
    miner: GpuMiner,
    dispatches: u32,
    last_submit: Option<Instant>,
}

unsafe impl Send for Gpu {}

impl Gpu {
    pub fn open(cfg: GpuConfig) -> Result<Self, String> {
        let mut miner = GpuMiner::new(cfg)?;
        println!(
            "[gpu] {} | lanes={} wg={} clmul={:?} sq={} rem={} | {}",
            miner.name(), miner.lanes(), cfg.workgroup, cfg.clmul,
            squares_name(cfg.cache_squares), rem_name(cfg.fast_rem), miner.stats(),
        );
        for v2_3 in [false, true] { miner.self_test(v2_3, 2)?; }
        println!("[gpu] self-test passed");
        Ok(Self { miner, dispatches: 1, last_submit: None })
    }

    pub fn flush(&mut self) -> Result<Vec<GpuBatch>, String> { self.last_submit = None; self.miner.flush() }
    pub fn set_job(&mut self, job: &PreparedJob, prefix: &[u8; 7]) -> Result<bool, String> { self.last_submit = None; self.miner.set_job(job, prefix) }

    #[allow(dead_code)]
    pub fn mine(&mut self, nonce: u64, target_top64: u64) -> Result<GpuBatch, String> {
        let start = Instant::now();
        let batch = self.miner.mine(nonce, self.dispatches, target_top64)?;
        self.adapt(batch.hashes, start.elapsed());
        Ok(batch)
    }

    pub fn mine_pipelined(&mut self, nonce: u64, target_top64: u64) -> Result<(u64, Option<GpuBatch>), String> {
        let queued = self.dispatches as u64 * self.miner.lanes() as u64;
        let prev = self.miner.mine_pipelined(nonce, self.dispatches, target_top64)?;
        let done_at = Instant::now();
        if let (Some(ref b), Some(t0)) = (&prev, self.last_submit) {
            self.adapt(b.hashes, done_at.duration_since(t0));
        }
        self.last_submit = Some(done_at);
        Ok((queued, prev))
    }

    fn adapt(&mut self, hashes: u64, elapsed: Duration) {
        if hashes != 0 {
            let rate = hashes as f64 / elapsed.as_secs_f64().max(1e-6);
            let want = (rate * BATCH_TARGET.as_secs_f64() / self.miner.lanes() as f64).round() as u32;
            self.dispatches = want.clamp(1, 4096);
        }
    }

    pub fn warn_if_overflowed(batch: &GpuBatch) {
        if batch.overflowed { eprintln!("[gpu] candidate buffer overflowed; some were dropped"); }
    }
}

pub fn list() {
    match devices() {
        Ok(list) => { for (i, name) in list.iter().enumerate() { println!("{i}: {name}"); } }
        Err(e) => eprintln!("{e}"),
    }
}

fn measure(cfg: GpuConfig, job: &PreparedJob, v2_3: bool, print_stats: bool) -> Result<f64, String> {
    let mut gpu = GpuMiner::new(cfg)?;
    if print_stats { println!("[gpu] {} | {}", gpu.name(), gpu.stats()); }
    if gpu.lanes() < cfg.lanes / cfg.workgroup * cfg.workgroup {
        return Err(format!("this GPU caps lanes at {}", gpu.lanes()));
    }
    gpu.self_test(v2_3, 2)?;
    let mut gpu = Gpu { miner: gpu, dispatches: 1, last_submit: None };
    gpu.set_job(job, &[0; 7])?;
    let mut nonce = 0u64;
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_secs(2) {
        let (queued, _) = gpu.mine_pipelined(nonce, 0)?;
        nonce += queued;
    }
    gpu.flush()?;
    let start = Instant::now();
    let mut done = 0u64;
    while start.elapsed() < Duration::from_secs(4) {
        let (queued, prev) = gpu.mine_pipelined(nonce, 0)?;
        nonce += queued;
        if let Some(b) = prev { done += b.hashes; }
    }
    for b in gpu.flush()? { done += b.hashes; }
    Ok(done as f64 / start.elapsed().as_secs_f64() / 1e6)
}

fn rem_name(fast: bool) -> &'static str { if fast { "fast" } else { "loop" } }
fn squares_name(cache: bool) -> &'static str { if cache { "cache" } else { "recompute" } }

pub fn tune(base: GpuConfig, job: &PreparedJob, v2_3: bool) {
    let mut best: Option<(f64, GpuConfig)> = None;
    let mut last_tag = String::new();
    let mut run = |cfg: GpuConfig, tag: &str, best: &mut Option<(f64, GpuConfig)>| {
        let show = tag != last_tag;
        if show { last_tag = tag.to_string(); }
        let label = format!(
            "lanes={:<6} wg={:<3} sq={:<9} rem={:<4}",
            cfg.lanes, cfg.workgroup, squares_name(cfg.cache_squares), rem_name(cfg.fast_rem)
        );
        match measure(cfg, job, v2_3, show) {
            Ok(rate) => {
                println!("{label} {rate:8.3} MH/s");
                if best.map_or(true, |(r, _)| rate > r) { *best = Some((rate, cfg)); }
            }
            Err(e) => println!("{label} skipped: {e}"),
        }
    };
    println!("Close games and other GPU apps. This takes a few minutes.");
    for (wg, tag) in [(256, "wg256_c"), (512, "wg512_c")] {
        for lanes in [65536, 131072, 196608, 262144] {
            run(GpuConfig { workgroup: wg, clmul: Clmul::Mul, cache_squares: true, lanes, ..base }, tag, &mut best);
        }
    }
    for (wg, tag) in [(256, "wg256_r"), (512, "wg512_r")] {
        for lanes in [65536, 131072, 196608] {
            run(GpuConfig { workgroup: wg, clmul: Clmul::Mul, cache_squares: false, lanes, ..base }, tag, &mut best);
        }
    }
    if let Some((_, cfg)) = best {
        run(GpuConfig { fast_rem: false, ..cfg }, "rem_loop", &mut best);
    }
    match best {
        Some((rate, c)) => println!(
            "\nBest: {rate:.3} MH/s with --gpu-lanes {} --gpu-clmul {} --gpu-workgroup {} --gpu-squares {} --gpu-rem {}",
            c.lanes, if c.clmul == Clmul::Mul { "mul" } else { "shift" },
            c.workgroup, squares_name(c.cache_squares), rem_name(c.fast_rem)
        ),
        None => println!("No configuration worked."),
    }
}