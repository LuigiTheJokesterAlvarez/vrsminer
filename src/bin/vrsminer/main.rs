#[cfg(feature = "gpu")]
mod gpu_worker;
mod stratum;

use std::env;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use stratum::{ShareSubmission, ShareSubmitter, StratumClient, StratumEvent, StratumJob};
use verushash::hash2b2;
use verushash::verushash::{
    JobScratch, PreparedJob, LANES, SOLUTION_VERUSHHASH_V2_2, SOLUTION_VERUSHHASH_V2_3,
};
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::terminal;
use std::io::IsTerminal;

struct RawModeGuard {
    active: bool,
}

impl RawModeGuard {
    fn enable_if_tty() -> Self {
        let active = std::io::stdin().is_terminal() && terminal::enable_raw_mode().is_ok();
        Self { active }
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = terminal::disable_raw_mode();
        }
    }
}

#[inline]
fn meets_target(hash_le: &[u8; 32], target_le: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if hash_le[i] < target_le[i] {
            return true;
        }
        if hash_le[i] > target_le[i] {
            return false;
        }
    }
    true
}

#[inline(always)]
fn meets_target_fast(hash_le: &[u8; 32], target_top64: u64, target_le: &[u8; 32]) -> bool {
    let h_top = u64::from_le_bytes(hash_le[24..32].try_into().unwrap());
    if h_top < target_top64 {
        return true;
    }
    if h_top > target_top64 {
        return false;
    }
    meets_target(hash_le, target_le)
}

fn target_from_nbits(nbits: u32) -> [u8; 32] {
    let mut target = [0u8; 32];
    let exponent = (nbits >> 24) as usize;
    let mantissa = nbits & 0x007f_ffff;
    if (nbits & 0x0080_0000) != 0 || mantissa == 0 {
        return target;
    }
    let m_bytes = mantissa.to_le_bytes();
    if exponent <= 3 {
        let shifted = mantissa >> (8 * (3 - exponent));
        let s_bytes = shifted.to_le_bytes();
        target[..exponent].copy_from_slice(&s_bytes[..exponent]);
    } else {
        let base = exponent - 3;
        for i in 0..3 {
            if base + i < 32 {
                target[base + i] = m_bytes[i];
            }
        }
    }
    target
}

fn format_reversed_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in bytes.iter().rev() {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

struct Config {
    threads: usize,
    v2_3: bool,
    nbits: u32,
    seconds: u64,
    pool: Option<String>,
    user: String,
    pass: String,
    #[cfg(feature = "gpu")]
    gpu: bool,
    #[cfg(feature = "gpu")]
    gpu_tune: bool,
    #[cfg(feature = "gpu")]
    gpu_cfg: verushash::gpu::GpuConfig,
}

fn parse_args() -> Config {
    let default_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut cfg = Config {
        threads: default_threads,
        v2_3: true,
        nbits: 0x1e00_ffff,
        seconds: 10,
        pool: None,
        user: String::new(),
        pass: "x".into(),
        #[cfg(feature = "gpu")]
        gpu: false,
        #[cfg(feature = "gpu")]
        gpu_tune: false,
        #[cfg(feature = "gpu")]
        gpu_cfg: Default::default(),
    };

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" | "-t" if i + 1 < args.len() => {
                cfg.threads = args[i + 1].parse().expect("invalid --threads");
                i += 2;
            }
            "--version" if i + 1 < args.len() => {
                cfg.v2_3 = match args[i + 1].as_str() {
                    "2.2" => false,
                    "2.3" => true,
                    other => panic!("unsupported --version {other}"),
                };
                i += 2;
            }
            "--bits" if i + 1 < args.len() => {
                let s = args[i + 1].trim_start_matches("0x");
                cfg.nbits = u32::from_str_radix(s, 16).expect("invalid --bits");
                i += 2;
            }
            "--seconds" | "-s" if i + 1 < args.len() => {
                cfg.seconds = args[i + 1].parse().expect("invalid --seconds");
                i += 2;
            }
            "--pool" | "-o" if i + 1 < args.len() => {
                cfg.pool = Some(args[i + 1].clone());
                i += 2;
            }
            "--user" | "-u" if i + 1 < args.len() => {
                cfg.user = args[i + 1].clone();
                i += 2;
            }
            "--pass" | "-p" if i + 1 < args.len() => {
                cfg.pass = args[i + 1].clone();
                i += 2;
            }
            #[cfg(feature = "gpu")]
            "--gpu" => {
                cfg.gpu = true;
                i += 1;
            }
            #[cfg(feature = "gpu")]
            "--gpu-tune" => {
                cfg.gpu_tune = true;
                i += 1;
            }
            #[cfg(feature = "gpu")]
            "--gpu-list" => {
                gpu_worker::list();
                std::process::exit(0);
            }
            #[cfg(feature = "gpu")]
            "--gpu-device" if i + 1 < args.len() => {
                cfg.gpu_cfg.device = Some(args[i + 1].parse().expect("invalid --gpu-device"));
                i += 2;
            }
            #[cfg(feature = "gpu")]
            "--gpu-lanes" if i + 1 < args.len() => {
                cfg.gpu_cfg.lanes = args[i + 1].parse().expect("invalid --gpu-lanes");
                i += 2;
            }
            #[cfg(feature = "gpu")]
            "--gpu-workgroup" if i + 1 < args.len() => {
                cfg.gpu_cfg.workgroup = args[i + 1].parse().expect("invalid --gpu-workgroup");
                i += 2;
            }
            #[cfg(feature = "gpu")]
            "--gpu-squares" if i + 1 < args.len() => {
                cfg.gpu_cfg.cache_squares = match args[i + 1].as_str() {
                    "cache" => true,
                    "recompute" => false,
                    other => panic!("unsupported --gpu-squares {other}"),
                };
                i += 2;
            }
            #[cfg(feature = "gpu")]
            "--gpu-rem" if i + 1 < args.len() => {
                cfg.gpu_cfg.fast_rem = match args[i + 1].as_str() {
                    "fast" => true,
                    "loop" => false,
                    other => panic!("unsupported --gpu-rem {other}"),
                };
                i += 2;
            }
            #[cfg(feature = "gpu")]
            "--gpu-clmul" if i + 1 < args.len() => {
                cfg.gpu_cfg.clmul = match args[i + 1].as_str() {
                    "mul" => verushash::gpu::Clmul::Mul,
                    "shift" => verushash::gpu::Clmul::Shift,
                    other => panic!("unsupported --gpu-clmul {other}"),
                };
                i += 2;
            }
            _ => {
                eprintln!(
                    "Usage:\n  Benchmark: vrsminer [--threads N] [--version 2.2|2.3] [--bits HEX] [--seconds N]\n  Pool:      vrsminer --pool stratum+tcp://na.luckpool.net:3956 --user R_ADDR.worker [--pass x] [--threads N]\n  GPU:       --gpu (add the GPU; --threads 0 for GPU only)\n             --gpu-tune | --gpu-list | --gpu-device N | --gpu-lanes N\n             --gpu-clmul mul|shift | --gpu-workgroup N\n             --gpu-squares cache|recompute | --gpu-rem fast|loop"
                );
                std::process::exit(1);
            }
        }
    }
    cfg
}

fn run_benchmark(cfg: &Config) {
    let sol_ver = if cfg.v2_3 {
        SOLUTION_VERUSHHASH_V2_3
    } else {
        SOLUTION_VERUSHHASH_V2_2
    };
    let mut template = [0u8; 1487];
    template[0..4].copy_from_slice(&4u32.to_le_bytes());
    template[104..108].copy_from_slice(&cfg.nbits.to_le_bytes());
    template[140..143].copy_from_slice(&[0xfd, 0x40, 0x05]);
    template[143..147].copy_from_slice(&sol_ver.to_le_bytes());

    let job = Arc::new(PreparedJob::new(&template));
    let target = target_from_nbits(cfg.nbits);
    let target_top64 = u64::from_le_bytes(target[24..32].try_into().unwrap());

    #[cfg(feature = "gpu")]
    if cfg.gpu_tune {
        gpu_worker::tune(cfg.gpu_cfg, &job, cfg.v2_3);
        return;
    }

    println!(
        "VerusHash {} Benchmark (PreparedJob midstate + CLHash key) | threads={} | duration={}s",
        if cfg.v2_3 { "2.3" } else { "2.2" },
        cfg.threads,
        cfg.seconds
    );

    let stop = Arc::new(AtomicBool::new(false));
    let total_hashes = Arc::new(AtomicU64::new(0));
    let total_shares = Arc::new(AtomicU64::new(0));
    // Stays zero without a GPU.
    let gpu_hashes = Arc::new(AtomicU64::new(0));

    // Opened before the CPU threads start so its setup is not timed.
    #[cfg(feature = "gpu")]
    let gpu_prefix = {
        let mut p = [0u8; 7];
        p[5..7].copy_from_slice(&gpu_worker::GPU_WORKER_ID.to_le_bytes());
        p
    };
    #[cfg(feature = "gpu")]
    let gpu = cfg.gpu.then(|| {
        let mut gpu = open_gpu(cfg);
        if let Err(e) = gpu.set_job(&job, &gpu_prefix) {
            eprintln!("[gpu] {e}");
            std::process::exit(1);
        }
        gpu
    });

    let mut handles = Vec::with_capacity(cfg.threads);
    for tid in 0..cfg.threads {
        let stop = Arc::clone(&stop);
        let total_hashes = Arc::clone(&total_hashes);
        let total_shares = Arc::clone(&total_shares);
        let job = Arc::clone(&job);

        handles.push(thread::spawn(move || {
            let mut scratch = std::array::from_fn::<_, LANES, _>(|_| JobScratch::from_job(&job));
            let mut prefix7 = [0u8; 7];
            prefix7[5..7].copy_from_slice(&(tid as u16).to_le_bytes());
            let mut nonce: u64 = 0;

            while !stop.load(Ordering::Relaxed) {
                for _ in 0..4096 / LANES {
                    let nonces: [u64; LANES] = std::array::from_fn(|l| nonce.wrapping_add(l as u64));
                    nonce = nonce.wrapping_add(LANES as u64);
                    let tops = job.hash_tails_nonces_top64(&prefix7, nonces, &mut scratch);
                    for (l, &h_top) in tops.iter().enumerate() {
                        if h_top <= target_top64 {
                            let hash = job.hash_tail15(&make_tail(&prefix7, nonces[l]), &mut scratch[0]);
                            if meets_target_fast(&hash, target_top64, &target) {
                                total_shares.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                total_hashes.fetch_add((4096 / LANES * LANES) as u64, Ordering::Relaxed);
            }
        }));
    }

    #[cfg(feature = "gpu")]
    if let Some(mut gpu) = gpu {
        let stop = Arc::clone(&stop);
        let gpu_hashes = Arc::clone(&gpu_hashes);
        let total_shares = Arc::clone(&total_shares);
        let job = Arc::clone(&job);
        handles.push(thread::spawn(move || {
            let mut scratch = JobScratch::from_job(&job);
            let mut nonce = 0u64;
            let mut handle_batch = |b: verushash::gpu::GpuBatch| {
                gpu_worker::Gpu::warn_if_overflowed(&b);
                for n in b.candidates {
                    let hash = job.hash_tail15(&make_tail(&gpu_prefix, n), &mut scratch);
                    if meets_target_fast(&hash, target_top64, &target) {
                        total_shares.fetch_add(1, Ordering::Relaxed);
                    }
                }
                gpu_hashes.fetch_add(b.hashes, Ordering::Relaxed);
            };
            while !stop.load(Ordering::Relaxed) {
                let (queued, prev) = match gpu.mine_pipelined(nonce, target_top64) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("[gpu] stopped: {e}");
                        return;
                    }
                };
                nonce = nonce.wrapping_add(queued);
                if let Some(b) = prev {
                    handle_batch(b);
                }
            }
            if let Ok(rest) = gpu.flush() {
                for b in rest {
                    handle_batch(b);
                }
            }
        }));
    }

    let start = Instant::now();
    let mut last_hashes = 0u64;
    let mut last_gpu = 0u64;
    let mut last_tick = start;
    while start.elapsed() < Duration::from_secs(cfg.seconds) {
        thread::sleep(Duration::from_secs(1));
        let now = Instant::now();
        let dt = now.duration_since(last_tick).as_secs_f64();
        let cur = total_hashes.load(Ordering::Relaxed);
        let shares = total_shares.load(Ordering::Relaxed);
        let gpu = gpu_hashes.load(Ordering::Relaxed);
        let cpu_rate = (cur - last_hashes) as f64 / dt / 1_000_000.0;
        let gpu_rate = (gpu - last_gpu) as f64 / dt / 1_000_000.0;
        println!(
            "Hashrate: {:.2} MH/s (CPU {cpu_rate:.2} + GPU {gpu_rate:.2}) | total={} | hits={}",
            cpu_rate + gpu_rate,
            cur + gpu,
            shares
        );
        last_hashes = cur;
        last_gpu = gpu;
        last_tick = now;
    }

    stop.store(true, Ordering::Relaxed);
    for h in handles {
        let _ = h.join();
    }
    let elapsed = start.elapsed().as_secs_f64();
    let final_hashes = total_hashes.load(Ordering::Relaxed) + gpu_hashes.load(Ordering::Relaxed);
    println!(
        "Average: {:.2} MH/s ({} hashes in {:.2}s)",
        final_hashes as f64 / elapsed / 1_000_000.0,
        final_hashes,
        elapsed
    );
}

fn cleared_for_hashing(template: &[u8; 1487]) -> [u8; 1487] {
    let mut cleared = *template;
    let sol_ver = u32::from_le_bytes(cleared[143..147].try_into().unwrap());
    if sol_ver > 6 && cleared[148] > 0 {
        cleared[4..100].fill(0);
        cleared[104..140].fill(0);
        cleared[151..215].fill(0);
    }
    cleared
}

struct ActiveJob {
    epoch: u64,
    stratum: Arc<StratumJob>,
    prepared: Arc<PreparedJob>,
}

/// Re-hashes a candidate from the full template and submits it if it holds.
fn submit_if_valid(job: &StratumJob, tail15: &[u8; 15], submitter: &ShareSubmitter, who: &str) {
    let mut full = cleared_for_hashing(&job.template);
    full[1472..1487].copy_from_slice(tail15);
    let verified = hash2b2(&full);
    if !meets_target(&verified, &job.target_le) {
        return;
    }
    let extranonce2 = vec![0u8; 32 - job.extranonce1.len()];
    let mut solution_1344: [u8; 1344] = job.template[143..1487].try_into().unwrap();
    solution_1344[1329..1344].copy_from_slice(tail15);
    println!(
        "[{who}] submitting share job={} hash={}",
        job.job_id,
        format_reversed_hex(&verified)
    );
    submitter.submit(ShareSubmission {
        job_id: job.job_id.clone(),
        ntime_hex: job.ntime_hex.clone(),
        extranonce2,
        solution_1344,
    });
}

#[cfg(feature = "gpu")]
fn open_gpu(cfg: &Config) -> gpu_worker::Gpu {
    gpu_worker::Gpu::open(cfg.gpu_cfg).unwrap_or_else(|e| {
        eprintln!("[gpu] {e}");
        std::process::exit(1);
    })
}

fn make_tail(prefix: &[u8; 7], nonce: u64) -> [u8; 15] {
    let mut tail = [0u8; 15];
    tail[..7].copy_from_slice(prefix);
    tail[7..].copy_from_slice(&nonce.to_le_bytes());
    tail
}

#[cfg(feature = "gpu")]
fn gpu_pool_worker(
    mut gpu: gpu_worker::Gpu,
    active_job: Arc<Mutex<Option<ActiveJob>>>,
    job_epoch: Arc<AtomicU64>,
    total_hashes: Arc<AtomicU64>,
    submitter: ShareSubmitter,
) {
    let mut local_epoch = 0u64;
    let mut current: Option<(Arc<StratumJob>, [u8; 7], u64)> = None;
    let mut job_ready = false;
    // Never reset, so resent work is not submitted twice.
    let mut nonce = 0u64;
    loop {
        let latest = job_epoch.load(Ordering::Acquire);
        if latest != local_epoch {
            if let Some((ref stratum, ref prefix, _)) = current {
                match gpu.flush() {
                    Ok(batches) => {
                        for b in batches {
                            gpu_worker::Gpu::warn_if_overflowed(&b);
                            for n in b.candidates {
                                submit_if_valid(stratum, &make_tail(prefix, n), &submitter, "gpu");
                            }
                            total_hashes.fetch_add(b.hashes, Ordering::Relaxed);
                        }
                    }
                    Err(e) => {
                        eprintln!("[gpu] stopped: {e}");
                        return;
                    }
                }
            }
            let next = active_job
                .lock()
                .unwrap()
                .as_ref()
                .map(|aj| (aj.epoch, Arc::clone(&aj.stratum), Arc::clone(&aj.prepared)));
            if let Some((epoch, stratum, prepared)) = next {
                local_epoch = epoch;
                let mut prefix: [u8; 7] = stratum.template[1472..1479].try_into().unwrap();
                prefix[5..7].copy_from_slice(&gpu_worker::GPU_WORKER_ID.to_le_bytes());
                match gpu.set_job(&prepared, &prefix) {
                    Ok(ready) => job_ready = ready,
                    Err(e) => {
                        eprintln!("[gpu] stopped: {e}");
                        return;
                    }
                }
                let top = u64::from_le_bytes(stratum.target_le[24..32].try_into().unwrap());
                current = Some((stratum, prefix, top));
            }
            continue;
        }
        let Some((ref stratum, ref prefix, top)) = current else {
            thread::sleep(Duration::from_millis(20));
            continue;
        };
        if !job_ready {
            // Job rejected: wait for the next one.
            thread::sleep(Duration::from_millis(100));
            continue;
        }
        let (queued, prev) = match gpu.mine_pipelined(nonce, top) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[gpu] stopped: {e}");
                return;
            }
        };
        nonce = nonce.wrapping_add(queued);
        if let Some(batch) = prev {
            gpu_worker::Gpu::warn_if_overflowed(&batch);
            for n in batch.candidates {
                submit_if_valid(stratum, &make_tail(prefix, n), &submitter, "gpu");
            }
            total_hashes.fetch_add(batch.hashes, Ordering::Relaxed);
        }
    }
}

fn run_pool(cfg: &Config, pool_url: &str) {
    if cfg.user.is_empty() {
        eprintln!("--user <VRSC_ADDRESS.worker> is required when using --pool");
        std::process::exit(1);
    }

    #[cfg(feature = "gpu")]
    let gpu = cfg.gpu.then(|| open_gpu(cfg));

    let client = StratumClient::connect(pool_url, &cfg.user, &cfg.pass).unwrap_or_else(|e| {
        eprintln!("Connection error: {e}");
        std::process::exit(1);
    });

    let active_job: Arc<Mutex<Option<ActiveJob>>> = Arc::new(Mutex::new(None));
    let job_epoch = Arc::new(AtomicU64::new(0));
    let total_hashes = Arc::new(AtomicU64::new(0));
    let accepted = Arc::new(AtomicU64::new(0));
    let rejected = Arc::new(AtomicU64::new(0));

    
    for tid in 0..cfg.threads {
        let active_job = Arc::clone(&active_job);
        let job_epoch = Arc::clone(&job_epoch);
        let total_hashes = Arc::clone(&total_hashes);
        let submitter = client.submitter.clone();

        thread::spawn(move || {
            let mut local_epoch = 0u64;
            let mut current: Option<ActiveJob> = None;
            let mut scratch: Option<[JobScratch; LANES]> = None;
            let mut prefix7 = [0u8; 7];
            let mut nonce: u64 = 0;
            let mut target_top64 = 0u64;

            loop {
                let latest = job_epoch.load(Ordering::Acquire);
                if latest == 0 {
                    thread::sleep(Duration::from_millis(20));
                    continue;
                }
                if latest != local_epoch {
                    let guard = active_job.lock().unwrap();
                    if let Some(ref aj) = *guard {
                        local_epoch = aj.epoch;
                        let new_prep = Arc::clone(&aj.prepared);
                        let new_stratum = Arc::clone(&aj.stratum);
                        match scratch {
                            Some(ref mut s) => s.iter_mut().for_each(|s| s.sync_job(&new_prep)),
                            None => {
                                scratch = Some(std::array::from_fn(|_| {
                                    JobScratch::from_job(&new_prep)
                                }))
                            }
                        }
                        target_top64 =
                            u64::from_le_bytes(new_stratum.target_le[24..32].try_into().unwrap());
                        prefix7.copy_from_slice(&new_stratum.template[1472..1479]);
                        prefix7[5..7].copy_from_slice(&(tid as u16).to_le_bytes());
                        // `nonce` is deliberately not reset: the pool can resend the
                        // same work (e.g. on set_target), which would resubmit shares.
                        current = Some(ActiveJob {
                            epoch: aj.epoch,
                            stratum: new_stratum,
                            prepared: new_prep,
                        });
                    }
                    continue;
                }

                let Some(ref aj) = current else { continue };
                let Some(ref mut sc) = scratch else { continue };

                for _ in 0..1024 / LANES {
                    let nonces: [u64; LANES] = std::array::from_fn(|l| nonce.wrapping_add(l as u64));
                    nonce = nonce.wrapping_add(LANES as u64);
                    let tops = aj.prepared.hash_tails_nonces_top64(&prefix7, nonces, sc);
                    for (l, &h_top) in tops.iter().enumerate() {
                        if h_top <= target_top64 {
                            submit_if_valid(&aj.stratum, &make_tail(&prefix7, nonces[l]), &submitter, &format!("thread {tid:02}"));
                        }
                    }
                }
                total_hashes.fetch_add((1024 / LANES * LANES) as u64, Ordering::Relaxed);
            }
        });
    }

    #[cfg(feature = "gpu")]
    if let Some(gpu) = gpu {
        let active_job = Arc::clone(&active_job);
        let job_epoch = Arc::clone(&job_epoch);
        let total_hashes = Arc::clone(&total_hashes);
        let submitter = client.submitter.clone();
        thread::spawn(move || {
            gpu_pool_worker(gpu, active_job, job_epoch, total_hashes, submitter)
        });
    }

    let started_at = Instant::now();
    let mut last_hashes = 0u64;
    let mut last_report = started_at;

    let _raw_guard = RawModeGuard::enable_if_tty();
    let eol = if _raw_guard.active { "\r\n" } else { "\n" };
    loop {
        match client.events.recv_timeout(Duration::from_secs(5)) {
            Ok(StratumEvent::NewJob(sjob)) => {
                let sol_ver = u32::from_le_bytes(sjob.template[143..147].try_into().unwrap());
                let hash_tpl = cleared_for_hashing(&sjob.template);
                let prepared = Arc::new(PreparedJob::new(&hash_tpl));
                let next_epoch = job_epoch.load(Ordering::Relaxed) + 1;
                {
                    let mut guard = active_job.lock().unwrap();
                    *guard = Some(ActiveJob {
                        epoch: next_epoch,
                        stratum: sjob.clone(),
                        prepared,
                    });
                }
                job_epoch.store(next_epoch, Ordering::Release);
                println!("[stratum] new job {} (sol_ver={sol_ver})", sjob.job_id);
            }
            Ok(StratumEvent::ShareResult { accepted: ok, reason }) => {
                if ok {
                    let a = accepted.fetch_add(1, Ordering::Relaxed) + 1;
                    println!("[stratum] share ACCEPTED (total accepted={a})");
                } else {
                    let r = rejected.fetch_add(1, Ordering::Relaxed) + 1;
                    println!(
                        "[stratum] share REJECTED ({r}): {}",
                        reason.unwrap_or_default()
                    );
                }
            }
            Ok(StratumEvent::Disconnected(msg)) => {
                if _raw_guard.active {
                    let _ = terminal::disable_raw_mode();
                }
                eprintln!("[stratum] disconnected: {msg}");
                std::process::exit(1);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(_) => break,
        }
        if event::poll(Duration::from_millis(0)).unwrap_or(false) {
            if let Ok(Event::Key(key)) = event::read() {
                if key.kind == KeyEventKind::Press && key.code == KeyCode::Char('s') {
                    let cur = total_hashes.load(Ordering::Relaxed);
                    let elapsed = started_at.elapsed().as_secs_f64();
                    let avg_rate = if elapsed > 1e-6 {
                        cur as f64 / elapsed / 1_000_000.0
                    } else {
                        0.0
                    };
                    print!(
                        "[stats] {avg_rate:.2} MH/S (avg) | {cur} hashes made | accepted shares={} | rejected shares = {}{eol}",
                        accepted.load(Ordering::Relaxed),
                        rejected.load(Ordering::Relaxed)
                    );
                }
            }
        }
    }
}

fn main() {
    let cfg = parse_args();
    if let Some(ref pool) = cfg.pool {
        run_pool(&cfg, pool);
    } else {
        run_benchmark(&cfg);
    }
}