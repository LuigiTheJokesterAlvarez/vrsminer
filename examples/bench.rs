use std::time::Instant;
use verushash::verushash::{JobScratch, PreparedJob, LANES};
fn main() {
    for ver in [4u32, 9] {
        let mut t = [0u8; 1487];
        t[143..147].copy_from_slice(&ver.to_le_bytes());
        let job = PreparedJob::new(&t);
        let mut sc: [JobScratch; LANES] = std::array::from_fn(|_| JobScratch::from_job(&job));
        let (mut n, mut best, mut acc) = (0u64, f64::MAX, 0u64);
        let prefix = [1u8, 2, 3, 4, 5, 6, 7];
        let batches = 4096 / LANES;
        let per_iter = batches * LANES;
        for _ in 0..600 {
            let s = Instant::now();
            for _ in 0..batches {
                let nonces: [u64; LANES] = std::array::from_fn(|_| { n += 1; n });
                for top in job.hash_tails_nonces_top64(&prefix, nonces, &mut sc) {
                    acc ^= top;
                }
            }
            best = best.min(s.elapsed().as_secs_f64());
        }
        println!("v{} (LANES={}) {:.1} ns/hash  {:.3} MH/s  ({acc:x})", if ver == 9 {"2.3"} else {"2.2"}, LANES, best / per_iter as f64 * 1e9, per_iter as f64 / best / 1e6);
    }
}