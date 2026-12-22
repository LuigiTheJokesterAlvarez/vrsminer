use std::time::Instant;
use verushash::verushash::{JobScratch, PreparedJob, LANES};
fn main() {
    for ver in [4u32, 9] {
        let mut t = [0u8; 1487];
        t[143..147].copy_from_slice(&ver.to_le_bytes());
        let job = PreparedJob::new(&t);
        let mut sc: [JobScratch; LANES] = std::array::from_fn(|_| JobScratch::from_job(&job));
        let (mut n, mut best, mut acc) = (0u64, f64::MAX, 0u8);
        for _ in 0..600 {
            let s = Instant::now();
            for _ in 0..4096 / LANES {
                let tails: [[u8; 15]; LANES] = std::array::from_fn(|_| {
                    n += 1;
                    let mut x = [0u8; 15];
                    x[7..].copy_from_slice(&n.to_le_bytes());
                    x
                });
                for h in job.hash_tails(&tails, &mut sc) { acc ^= h[31]; }
            }
            best = best.min(s.elapsed().as_secs_f64());
        }
        println!("v{} {:.1} ns/hash  {:.3} MH/s  ({acc})", if ver == 9 {"2.3"} else {"2.2"}, best / 4096.0 * 1e9, 4096.0 / best / 1e6);
    }
}
