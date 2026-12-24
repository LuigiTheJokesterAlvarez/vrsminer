//! VerusHash 2.2 and 2.3 state loop, key schedule, `PreparedJob`, and `hash2b2` / `hash2b3`.

use crate::blake2b::blake2b_verus_personal;
use crate::clhash::{
    verusclhash, verusclhash_portable, verusclhash_portable_tracked, VERUS_KEY_BLOCKS,
    VERUS_KEY_MASK, VERUS_KEY_SIZE_BYTES,
};
use crate::haraka::{
    haraka256, haraka256_portable, haraka512, haraka512_keyed, haraka512_keyed_portable,
    haraka512_portable, Block128, State64,
};

pub const SOLUTION_VERUSHHASH_V2_2: u32 = 4;
pub const SOLUTION_VERUSHHASH_V2_3: u32 = 9;

#[inline]
fn read_state64_bytes(state: &State64, offset: usize, dst: &mut [u8]) {
    let mut i = 0;
    while i < dst.len() {
        let idx = offset + i;
        dst[i] = state.0[idx >> 4].0[idx & 0x0f];
        i += 1;
    }
}

#[inline]
fn write_state64_bytes(state: &mut State64, offset: usize, src: &[u8]) {
    let mut i = 0;
    while i < src.len() {
        let idx = offset + i;
        state.0[idx >> 4].0[idx & 0x0f] = src[i];
        i += 1;
    }
}

#[inline]
fn fill_extra(state: &mut State64, cur_pos: usize, fill_pattern: &[u8]) {
    let mut pos = cur_pos;
    let mut left = 32 - pos;
    while left > 0 {
        let len = left.min(fill_pattern.len());
        write_state64_bytes(state, 32 + pos, &fill_pattern[..len]);
        pos += len;
        left -= len;
    }
}

fn gen_cl_key(seed_32: &[u8; 32], use_hw: bool) -> [Block128; VERUS_KEY_BLOCKS] {
    let mut key = [Block128::default(); VERUS_KEY_BLOCKS];
    let n256blks = VERUS_KEY_SIZE_BYTES >> 5;
    let mut prev = *seed_32;
    for i in 0..n256blks {
        let next = if use_hw {
            haraka256(&prev)
        } else {
            haraka256_portable(&prev)
        };
        key[i * 2] = Block128(next[0..16].try_into().unwrap());
        key[i * 2 + 1] = Block128(next[16..32].try_into().unwrap());
        prev = next;
    }
    key
}

fn hash_v2b_core(input: &[u8], v2_3: bool, use_hw: bool) -> [u8; 32] {
    let mut buf1 = State64::default();
    let mut buf2 = State64::default();
    let mut cur_is_buf1 = true;
    let mut cur_pos = 0usize;
    let mut pos = 0usize;

    while pos < input.len() {
        let room = 32 - cur_pos;
        let cur_buf = if cur_is_buf1 { &mut buf1 } else { &mut buf2 };

        if input.len() - pos >= room {
            write_state64_bytes(cur_buf, 32 + cur_pos, &input[pos..pos + room]);
            let next_digest = if use_hw {
                haraka512(cur_buf)
            } else {
                haraka512_portable(cur_buf)
            };
            let res_buf = if cur_is_buf1 { &mut buf2 } else { &mut buf1 };
            write_state64_bytes(res_buf, 0, &next_digest);
            cur_is_buf1 = !cur_is_buf1;
            pos += room;
            cur_pos = 0;
        } else {
            write_state64_bytes(cur_buf, 32 + cur_pos, &input[pos..]);
            cur_pos += input.len() - pos;
            pos = input.len();
        }
    }

    let cur_buf = if cur_is_buf1 { &mut buf1 } else { &mut buf2 };

    let first16 = cur_buf.0[0].0;
    fill_extra(cur_buf, cur_pos, &first16);

    let mut seed = [0u8; 32];
    read_state64_bytes(cur_buf, 0, &mut seed);
    let mut key = gen_cl_key(&seed, use_hw);

    let intermediate = if use_hw {
        verusclhash(&mut key, cur_buf, v2_3)
    } else {
        verusclhash_portable(&mut key, cur_buf, v2_3)
    };

    fill_extra(cur_buf, cur_pos, &intermediate.to_le_bytes());

    let key_offset = (intermediate & (VERUS_KEY_MASK >> 4)) as usize;
    if use_hw {
        haraka512_keyed(cur_buf, &key[key_offset..])
    } else {
        haraka512_keyed_portable(cur_buf, &key[key_offset..])
    }
}

fn maybe_clear_pbaas(input: &[u8], sol_ver: u32) -> Result<Option<Vec<u8>>, ()> {
    if sol_ver <= 6 || input.len() < 149 {
        return Ok(None);
    }

    let solution_start = 143;
    let num_pbaas_headers = input[solution_start + 5];
    if num_pbaas_headers == 0 {
        return Ok(None);
    }

    let soln_header_size = 4 + 1 + 1 + 2 + 32 + 32;
    let soln_pbaas_cid_size = 20;
    let soln_pbaas_prehash_sz = 32;
    let prehash_offset = solution_start + soln_header_size + soln_pbaas_cid_size;
    if input.len() < prehash_offset + soln_pbaas_prehash_sz {
        return Err(());
    }

    let mut pre_header = [0u8; 196];
    pre_header[0..32].copy_from_slice(&input[4..36]);
    pre_header[32..64].copy_from_slice(&input[36..68]);
    pre_header[64..96].copy_from_slice(&input[68..100]);
    pre_header[96..128].copy_from_slice(&input[108..140]);
    pre_header[128..132].copy_from_slice(&input[104..108]);
    pre_header[132..196].copy_from_slice(&input[solution_start + 8..solution_start + 72]);

    if pre_header.iter().all(|&b| b == 0) {
        return Ok(None);
    }

    let pre_header_hash = blake2b_verus_personal(&pre_header);
    if pre_header_hash != [0u8; 32]
        && pre_header_hash == input[prehash_offset..prehash_offset + soln_pbaas_prehash_sz]
    {
        let mut cleared = input.to_vec();
        cleared[4..100].fill(0);
        cleared[104..108].fill(0);
        cleared[108..140].fill(0);
        cleared[solution_start + 8..solution_start + 72].fill(0);
        Ok(Some(cleared))
    } else {
        Err(())
    }
}

pub(crate) fn hash2b2_internal(input: &[u8], use_hw: bool) -> [u8; 32] {
    let mut v2_3 = false;
    let mut cleared_buf = None;

    if input.len() >= 147 {
        let sol_ver = u32::from_le_bytes(input[143..147].try_into().unwrap());
        if sol_ver >= SOLUTION_VERUSHHASH_V2_3 {
            v2_3 = true;
        }
        match maybe_clear_pbaas(input, sol_ver) {
            Ok(opt) => cleared_buf = opt,
            Err(()) => return [0xffu8; 32],
        }
    }

    let data = cleared_buf.as_deref().unwrap_or(input);
    hash_v2b_core(data, v2_3, use_hw)
}

#[cfg(test)]
pub(crate) fn hash2b2_portable(input: &[u8]) -> [u8; 32] {
    hash2b2_internal(input, false)
}

#[cfg(test)]
pub(crate) fn hash2b3_portable(input: &[u8]) -> [u8; 32] {
    hash_v2b_core(input, true, false)
}

#[cfg(test)]
pub(crate) fn hash2b2_with_version(input: &[u8], sol_ver: u32, use_hw: bool) -> [u8; 32] {
    hash_v2b_core(input, sol_ver >= SOLUTION_VERUSHHASH_V2_3, use_hw)
}

pub fn hash2b2(input: &[u8]) -> [u8; 32] {
    hash2b2_internal(input, true)
}

pub fn hash2b3(input: &[u8]) -> [u8; 32] {
    hash_v2b_core(input, true, true)
}

/// Hashes computed together by `PreparedJob::hash_tails` / `hash_tails_nonces_top64`.
pub const LANES: usize = 2;

/// Reusable per-thread working copy of the 8,832-byte CLHash key + 64 dirty-slot list.
#[repr(C, align(64))]
pub struct JobScratch {
    work_key: [Block128; VERUS_KEY_BLOCKS],
    dirty: [u16; 64],
}

impl JobScratch {
    pub fn from_job(job: &PreparedJob) -> Self {
        Self {
            work_key: job.base_key,
            dirty: [0u16; 64],
        }
    }

    pub fn sync_job(&mut self, job: &PreparedJob) {
        self.work_key = job.base_key;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct Tail {
    b0: <crate::simd::Native as crate::simd::Simd>::V,
    b1: <crate::simd::Native as crate::simd::Simd>::V,
    t: u128,
    pbuf: [<crate::simd::Native as crate::simd::Simd>::V; 4],
}

/// Precomputed per-job midstate (46 Haraka512 blocks) and 8,832-byte CLHash key (276 Haraka256 rounds)
/// for standard 1,487-byte Verus block templates where the miner rolls bytes `[1472..1487]`.
pub struct PreparedJob {
    midstate: [u8; 32],
    m0_lo: u64,
    m0_hi: u64,
    m1_lo: u64,
    m1_hi: u64,
    r_lo: u64,
    r_hi: u64,
    base_key: [Block128; VERUS_KEY_BLOCKS],
    v2_3: bool,
    rejected_pbaas: bool,
    use_hw: bool,
    use_avx: bool,
}

impl PreparedJob {
    #[cfg(feature = "gpu")]
    pub(crate) fn parts(&self) -> (&[u8; 32], &[Block128; VERUS_KEY_BLOCKS], bool, bool) {
        (&self.midstate, &self.base_key, self.v2_3, self.rejected_pbaas)
    }

    pub fn new(template_1487: &[u8; 1487]) -> Self {
        let sol_ver = u32::from_le_bytes(template_1487[143..147].try_into().unwrap());
        let v2_3 = sol_ver >= SOLUTION_VERUSHHASH_V2_3;

        let mut rejected_pbaas = false;
        let mut cleared_buf = None;
        match maybe_clear_pbaas(template_1487, sol_ver) {
            Ok(opt) => cleared_buf = opt,
            Err(()) => rejected_pbaas = true,
        }

        let data = cleared_buf.as_deref().unwrap_or(template_1487);
        let mut midstate = [0u8; 32];
        let mut state64 = State64::default();
        for b in 0..46 {
            write_state64_bytes(&mut state64, 0, &midstate);
            write_state64_bytes(&mut state64, 32, &data[b * 32..(b + 1) * 32]);
            midstate = haraka512(&state64);
        }

        let base_key = gen_cl_key(&midstate, true);
        let m = u128::from_le_bytes(midstate[0..16].try_into().unwrap());
        let m_hi = u128::from_le_bytes(midstate[16..32].try_into().unwrap());
        let r = m.rotate_right(8);

        Self {
            midstate,
            m0_lo: m as u64,
            m0_hi: (m >> 64) as u64,
            m1_lo: m_hi as u64,
            m1_hi: (m_hi >> 64) as u64,
            r_lo: r as u64,
            r_hi: (r >> 64) as u64,
            base_key,
            v2_3,
            rejected_pbaas,
            use_hw: crate::simd::available(),
            use_avx: crate::simd::has_avx(),
        }
    }

    #[inline(always)]
    fn build_tail_state(&self, tail15: &[u8; 15]) -> State64 {
        let mut s = State64::default();
        s.0[0].0.copy_from_slice(&self.midstate[0..16]);
        s.0[1].0.copy_from_slice(&self.midstate[16..32]);
        s.0[2].0[0..15].copy_from_slice(tail15);
        s.0[2].0[15] = self.midstate[0];
        s.0[3].0[0..15].copy_from_slice(&self.midstate[1..16]);
        s.0[3].0[15] = self.midstate[0];
        s
    }

    #[inline(always)]
    fn apply_intermediate_tail(s: &mut State64, intermediate: u64) {
        let bytes = intermediate.to_le_bytes();
        s.0[2].0[15] = bytes[0];
        s.0[3].0[0..7].copy_from_slice(&bytes[1..8]);
        s.0[3].0[7..15].copy_from_slice(&bytes);
        s.0[3].0[15] = bytes[0];
    }

    #[inline]
    pub fn hash_tail15(&self, tail15: &[u8; 15], scratch: &mut JobScratch) -> [u8; 32] {
        if self.rejected_pbaas {
            return [0xffu8; 32];
        }

        #[cfg(target_arch = "x86_64")]
        if self.use_hw {
            return unsafe {
                if self.use_avx {
                    if self.v2_3 { self.hash_tail15_hw_avx::<true>(tail15, scratch) }
                    else { self.hash_tail15_hw_avx::<false>(tail15, scratch) }
                } else if self.v2_3 {
                    self.hash_tail15_hw_sse::<true>(tail15, scratch)
                } else {
                    self.hash_tail15_hw_sse::<false>(tail15, scratch)
                }
            };
        }

        #[cfg(target_arch = "aarch64")]
        if self.use_hw {
            return unsafe {
                if self.v2_3 { self.hash_tail15_hw_arm::<true>(tail15, scratch) }
                else { self.hash_tail15_hw_arm::<false>(tail15, scratch) }
            };
        }

        self.hash_tail15_portable(tail15, scratch)
    }

    fn hash_tail15_portable(&self, tail15: &[u8; 15], scratch: &mut JobScratch) -> [u8; 32] {
        let mut s = self.build_tail_state(tail15);
        let intermediate = verusclhash_portable_tracked(
            &mut scratch.work_key,
            &s,
            self.v2_3,
            &mut scratch.dirty,
        );
        Self::apply_intermediate_tail(&mut s, intermediate);
        let key_offset = (intermediate & (VERUS_KEY_MASK >> 4)) as usize;
        let out = haraka512_keyed_portable(&s, &scratch.work_key[key_offset..]);
        for &idx in &scratch.dirty {
            scratch.work_key[idx as usize] = self.base_key[idx as usize];
        }
        out
    }

    #[inline(always)]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    unsafe fn load_tail(&self, tail15: &[u8; 15]) -> Tail { unsafe {
        use crate::simd::{Native as N, Simd};

        let mut t = [self.midstate[0]; 16];
        t[..15].copy_from_slice(tail15);
        let t = u128::from_le_bytes(t);

        let b0 = N::set(self.m0_lo, self.m0_hi);
        let b1 = N::set(self.m1_lo, self.m1_hi);
        let b2 = N::set(t as u64, (t >> 64) as u64);
        let b3 = N::set(self.r_lo, self.r_hi);
        Tail {
            b0,
            b1,
            t,
            pbuf: [N::xor(b0, b2), N::xor(b1, b3), b2, b3],
        }
    }}

    #[inline(always)]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    unsafe fn load_tail_nonce(&self, prefix_lo64: u64, nonce: u64) -> Tail { unsafe {
        use crate::simd::{Native as N, Simd};

        let t_lo = prefix_lo64 | (nonce << 56);
        let t_hi = (nonce >> 8) | ((self.midstate[0] as u64) << 56);
        let t = (t_lo as u128) | ((t_hi as u128) << 64);

        let b0 = N::set(self.m0_lo, self.m0_hi);
        let b1 = N::set(self.m1_lo, self.m1_hi);
        let b2 = N::set(t_lo, t_hi);
        let b3 = N::set(self.r_lo, self.r_hi);
        Tail {
            b0,
            b1,
            t,
            pbuf: [N::xor(b0, b2), N::xor(b1, b3), b2, b3],
        }
    }}

    #[inline(always)]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    unsafe fn finish_tail(&self, tail: &Tail, intermediate: u64, scratch: &mut JobScratch) -> [u8; 32] { unsafe {
        use crate::simd::{Native as N, Simd};

        let t = tail.t;
        let t_hi = ((t >> 64) as u64 & 0x00ff_ffff_ffff_ffff) | (intermediate << 56);
        let b2 = N::set(t as u64, t_hi);
        let rot = intermediate.rotate_right(8);
        let b3 = N::set(rot, rot);

        let key_offset = (intermediate & (VERUS_KEY_MASK >> 4)) as usize;
        let out = crate::haraka::hw::haraka512_core::<N>(
            [tail.b0, tail.b1, b2, b3],
            scratch.work_key.as_ptr().add(key_offset),
        );

        for &idx in &scratch.dirty {
            let idx = usize::from(idx);
            *scratch.work_key.get_unchecked_mut(idx) = *self.base_key.get_unchecked(idx);
        }
        out
    }}

    #[inline(always)]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    unsafe fn finish_tails_top64_2(
        &self,
        t: &[Tail; 2],
        inter: [u64; 2],
        scratch: &mut [JobScratch; 2],
    ) -> [u64; 2] { unsafe {
        use crate::simd::{Native as N, Simd};

        let t0 = t[0].t;
        let b2a = N::set(t0 as u64, ((t0 >> 64) as u64 & 0x00ff_ffff_ffff_ffff) | (inter[0] << 56));
        let rot0 = inter[0].rotate_right(8);
        let b3a = N::set(rot0, rot0);

        let t1 = t[1].t;
        let b2b = N::set(t1 as u64, ((t1 >> 64) as u64 & 0x00ff_ffff_ffff_ffff) | (inter[1] << 56));
        let rot1 = inter[1].rotate_right(8);
        let b3b = N::set(rot1, rot1);

        let (s0, s1) = scratch.split_at_mut(1);
        let (s0, s1) = (&mut s0[0], &mut s1[0]);
        let off0 = (inter[0] & (VERUS_KEY_MASK >> 4)) as usize;
        let off1 = (inter[1] & (VERUS_KEY_MASK >> 4)) as usize;
        let out = crate::haraka::hw::haraka512_core_top64_2::<N>(
            [t[0].b0, t[0].b1, b2a, b3a],
            s0.work_key.as_ptr().add(off0),
            [t[1].b0, t[1].b1, b2b, b3b],
            s1.work_key.as_ptr().add(off1),
        );
        for &idx in &s0.dirty {
            let idx = usize::from(idx);
            *s0.work_key.get_unchecked_mut(idx) = *self.base_key.get_unchecked(idx);
        }
        for &idx in &s1.dirty {
            let idx = usize::from(idx);
            *s1.work_key.get_unchecked_mut(idx) = *self.base_key.get_unchecked(idx);
        }
        out
    }}

    #[inline(always)]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[allow(dead_code)]
    unsafe fn finish_tail_top64(&self, tail: &Tail, intermediate: u64, scratch: &mut JobScratch) -> u64 { unsafe {
        use crate::simd::{Native as N, Simd};

        let t = tail.t;
        let t_hi = ((t >> 64) as u64 & 0x00ff_ffff_ffff_ffff) | (intermediate << 56);
        let b2 = N::set(t as u64, t_hi);
        let rot = intermediate.rotate_right(8);
        let b3 = N::set(rot, rot);

        let key_offset = (intermediate & (VERUS_KEY_MASK >> 4)) as usize;
        let top64 = crate::haraka::hw::haraka512_core_top64::<N>(
            [tail.b0, tail.b1, b2, b3],
            scratch.work_key.as_ptr().add(key_offset),
        );

        for &idx in &scratch.dirty {
            let idx = usize::from(idx);
            *scratch.work_key.get_unchecked_mut(idx) = *self.base_key.get_unchecked(idx);
        }
        top64
    }}

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "aes,pclmulqdq,ssse3")]
    unsafe fn hash_tail15_hw_sse<const V23: bool>(
        &self,
        tail15: &[u8; 15],
        scratch: &mut JobScratch,
    ) -> [u8; 32] { unsafe {
        let tail = self.load_tail(tail15);
        let intermediate = crate::clhash::hw::core::<crate::simd::Native, V23, true>(
            scratch.work_key.as_mut_ptr(),
            tail.b0,
            tail.b1,
            tail.pbuf,
            scratch.dirty.as_mut_ptr(),
        );
        self.finish_tail(&tail, intermediate, scratch)
    }}

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,aes,pclmulqdq,ssse3")]
    unsafe fn hash_tail15_hw_avx<const V23: bool>(
        &self,
        tail15: &[u8; 15],
        scratch: &mut JobScratch,
    ) -> [u8; 32] { unsafe {
        let tail = self.load_tail(tail15);
        let intermediate = crate::clhash::hw::core::<crate::simd::Native, V23, true>(
            scratch.work_key.as_mut_ptr(),
            tail.b0,
            tail.b1,
            tail.pbuf,
            scratch.dirty.as_mut_ptr(),
        );
        self.finish_tail(&tail, intermediate, scratch)
    }}

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "aes")]
    unsafe fn hash_tail15_hw_arm<const V23: bool>(
        &self,
        tail15: &[u8; 15],
        scratch: &mut JobScratch,
    ) -> [u8; 32] {
        let tail = self.load_tail(tail15);
        let intermediate = crate::clhash::hw::core::<crate::simd::Native, V23, true>(
            scratch.work_key.as_mut_ptr(),
            tail.b0,
            tail.b1,
            tail.pbuf,
            scratch.dirty.as_mut_ptr(),
        );
        self.finish_tail(&tail, intermediate, scratch)
    }

    /// Hashes `LANES` tails at once; same results as `LANES` `hash_tail15` calls, but faster.
    #[inline]
    pub fn hash_tails(
        &self,
        tails: &[[u8; 15]; LANES],
        scratch: &mut [JobScratch; LANES],
    ) -> [[u8; 32]; LANES] {
        #[cfg(target_arch = "x86_64")]
        if self.use_hw && !self.rejected_pbaas {
            return unsafe {
                if self.use_avx {
                    if self.v2_3 { self.hash_tails_hw_avx::<true>(tails, scratch) }
                    else { self.hash_tails_hw_avx::<false>(tails, scratch) }
                } else if self.v2_3 {
                    self.hash_tails_hw_sse::<true>(tails, scratch)
                } else {
                    self.hash_tails_hw_sse::<false>(tails, scratch)
                }
            };
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_hw && !self.rejected_pbaas {
            return unsafe {
                if self.v2_3 { self.hash_tails_hw_arm::<true>(tails, scratch) }
                else { self.hash_tails_hw_arm::<false>(tails, scratch) }
            };
        }
        std::array::from_fn(|l| self.hash_tail15(&tails[l], &mut scratch[l]))
    }

    /// Mining fast path: builds tails directly from `(prefix7, nonces)` and
    /// computes only the top 64 bits of each digest (`hash[24..32]`).
    #[inline]
    pub fn hash_tails_nonces_top64(
        &self,
        prefix7: &[u8; 7],
        nonces: [u64; LANES],
        scratch: &mut [JobScratch; LANES],
    ) -> [u64; LANES] {
        if self.rejected_pbaas {
            return [u64::MAX; LANES];
        }
        let prefix_lo64 = u64::from_le_bytes([
            prefix7[0], prefix7[1], prefix7[2], prefix7[3], prefix7[4], prefix7[5], prefix7[6], 0,
        ]);

        #[cfg(target_arch = "x86_64")]
        if self.use_hw {
            return unsafe {
                if self.use_avx {
                    if self.v2_3 { self.hash_nonces_top64_avx::<true>(prefix_lo64, nonces, scratch) }
                    else { self.hash_nonces_top64_avx::<false>(prefix_lo64, nonces, scratch) }
                } else if self.v2_3 {
                    self.hash_nonces_top64_sse::<true>(prefix_lo64, nonces, scratch)
                } else {
                    self.hash_nonces_top64_sse::<false>(prefix_lo64, nonces, scratch)
                }
            };
        }
        #[cfg(target_arch = "aarch64")]
        if self.use_hw {
            return unsafe {
                if self.v2_3 { self.hash_nonces_top64_arm::<true>(prefix_lo64, nonces, scratch) }
                else { self.hash_nonces_top64_arm::<false>(prefix_lo64, nonces, scratch) }
            };
        }

        std::array::from_fn(|l| {
            let mut tail = [0u8; 15];
            tail[..7].copy_from_slice(prefix7);
            tail[7..].copy_from_slice(&nonces[l].to_le_bytes());
            let h = self.hash_tail15(&tail, &mut scratch[l]);
            u64::from_le_bytes(h[24..32].try_into().unwrap())
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "aes,pclmulqdq,ssse3")]
    unsafe fn hash_tails_hw_sse<const V23: bool>(
        &self,
        tails: &[[u8; 15]; LANES],
        scratch: &mut [JobScratch; LANES],
    ) -> [[u8; 32]; LANES] { unsafe {
        let t: [Tail; LANES] = std::array::from_fn(|l| self.load_tail(&tails[l]));
        let pbuf = std::array::from_fn(|l| t[l].pbuf);
        let key = std::array::from_fn(|l| scratch[l].work_key.as_mut_ptr());
        let dirty = std::array::from_fn(|l| scratch[l].dirty.as_mut_ptr());
        let inter = crate::clhash::hw::core_lanes::<crate::simd::Native, V23, LANES>(key, t[0].b0, t[0].b1, &pbuf, dirty);
        std::array::from_fn(|l| self.finish_tail(&t[l], inter[l], &mut scratch[l]))
    }}

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,aes,pclmulqdq,ssse3")]
    unsafe fn hash_tails_hw_avx<const V23: bool>(
        &self,
        tails: &[[u8; 15]; LANES],
        scratch: &mut [JobScratch; LANES],
    ) -> [[u8; 32]; LANES] { unsafe {
        let t: [Tail; LANES] = std::array::from_fn(|l| self.load_tail(&tails[l]));
        let pbuf = std::array::from_fn(|l| t[l].pbuf);
        let key = std::array::from_fn(|l| scratch[l].work_key.as_mut_ptr());
        let dirty = std::array::from_fn(|l| scratch[l].dirty.as_mut_ptr());
        let inter = crate::clhash::hw::core_lanes::<crate::simd::Native, V23, LANES>(key, t[0].b0, t[0].b1, &pbuf, dirty);
        std::array::from_fn(|l| self.finish_tail(&t[l], inter[l], &mut scratch[l]))
    }}

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "aes")]
    unsafe fn hash_tails_hw_arm<const V23: bool>(
        &self,
        tails: &[[u8; 15]; LANES],
        scratch: &mut [JobScratch; LANES],
    ) -> [[u8; 32]; LANES] {
        let t: [Tail; LANES] = std::array::from_fn(|l| self.load_tail(&tails[l]));
        let pbuf = std::array::from_fn(|l| t[l].pbuf);
        let key = std::array::from_fn(|l| scratch[l].work_key.as_mut_ptr());
        let dirty = std::array::from_fn(|l| scratch[l].dirty.as_mut_ptr());
        let inter = crate::clhash::hw::core_lanes::<crate::simd::Native, V23, LANES>(key, t[0].b0, t[0].b1, &pbuf, dirty);
        std::array::from_fn(|l| self.finish_tail(&t[l], inter[l], &mut scratch[l]))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "aes,pclmulqdq,ssse3")]
    unsafe fn hash_nonces_top64_sse<const V23: bool>(
        &self,
        prefix_lo64: u64,
        nonces: [u64; LANES],
        scratch: &mut [JobScratch; LANES],
    ) -> [u64; LANES] { unsafe {
        let t: [Tail; LANES] = std::array::from_fn(|l| self.load_tail_nonce(prefix_lo64, nonces[l]));
        let pbuf = std::array::from_fn(|l| t[l].pbuf);
        let key = std::array::from_fn(|l| scratch[l].work_key.as_mut_ptr());
        let dirty = std::array::from_fn(|l| scratch[l].dirty.as_mut_ptr());
        let inter = crate::clhash::hw::core_lanes::<crate::simd::Native, V23, LANES>(key, t[0].b0, t[0].b1, &pbuf, dirty);
        self.finish_tails_top64_2(&t, inter, scratch)
    }}

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,aes,pclmulqdq,ssse3")]
    unsafe fn hash_nonces_top64_avx<const V23: bool>(
        &self,
        prefix_lo64: u64,
        nonces: [u64; LANES],
        scratch: &mut [JobScratch; LANES],
    ) -> [u64; LANES] { unsafe {
        let t: [Tail; LANES] = std::array::from_fn(|l| self.load_tail_nonce(prefix_lo64, nonces[l]));
        let pbuf = std::array::from_fn(|l| t[l].pbuf);
        let key = std::array::from_fn(|l| scratch[l].work_key.as_mut_ptr());
        let dirty = std::array::from_fn(|l| scratch[l].dirty.as_mut_ptr());
        let inter = crate::clhash::hw::core_lanes::<crate::simd::Native, V23, LANES>(key, t[0].b0, t[0].b1, &pbuf, dirty);
        self.finish_tails_top64_2(&t, inter, scratch)
    }}

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "aes")]
    unsafe fn hash_nonces_top64_arm<const V23: bool>(
        &self,
        prefix_lo64: u64,
        nonces: [u64; LANES],
        scratch: &mut [JobScratch; LANES],
    ) -> [u64; LANES] {
        let t: [Tail; LANES] = std::array::from_fn(|l| self.load_tail_nonce(prefix_lo64, nonces[l]));
        let pbuf = std::array::from_fn(|l| t[l].pbuf);
        let key = std::array::from_fn(|l| scratch[l].work_key.as_mut_ptr());
        let dirty = std::array::from_fn(|l| scratch[l].dirty.as_mut_ptr());
        let inter = crate::clhash::hw::core_lanes::<crate::simd::Native, V23, LANES>(key, t[0].b0, t[0].b1, &pbuf, dirty);
        self.finish_tails_top64_2(&t, inter, scratch)
    }
}