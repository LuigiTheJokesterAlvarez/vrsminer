use verushash::{hash2b2, hash2b3, verushash::{JobScratch, PreparedJob}};
fn main() {
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut r = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let mut d = [0u64; 4];
    let mut fold = |h: [u8; 32]| for i in 0..4 {
        d[i] = d[i].rotate_left(5).wrapping_mul(0x100000001b3) ^ u64::from_le_bytes(h[i*8..i*8+8].try_into().unwrap());
    };
    for n in 0..4000usize {
        let len = if n % 10 == 0 { 1487 } else { r() as usize % 400 };
        let mut b: Vec<u8> = (0..len).map(|_| r() as u8).collect();
        if len >= 149 { b[143..147].copy_from_slice(&[4u32, 8, 9, 10][n % 4].to_le_bytes()); b[148] = 0; }
        fold(hash2b2(&b)); fold(hash2b3(&b));
    }
    for j in 0..200 {
        let mut t = [0u8; 1487];
        for x in t.iter_mut() { *x = r() as u8; }
        t[143..147].copy_from_slice(&[4u32, 9][j % 2].to_le_bytes()); t[148] = 0;
        let job = PreparedJob::new(&t);
        let mut sc = JobScratch::from_job(&job);
        for _ in 0..2000 {
            let mut x = [0u8; 15];
            for y in x.iter_mut() { *y = r() as u8; }
            fold(job.hash_tail15(&x, &mut sc));
        }
    }
    println!("{:016x}{:016x}{:016x}{:016x}", d[0], d[1], d[2], d[3]);
}
