//! Verus CLHash (V2.2 and V2.3) over GF(2^64) with x86_64, aarch64, and portable backends.

use crate::haraka::{aesenc_portable, mix2_portable, Block128, State64};

/// Total key buffer size in bytes (`1024 * 8 + 40 * 16 = 8832`).
pub const VERUS_KEY_SIZE_BYTES: usize = 8832;
/// Number of 16-byte blocks in the key buffer (`8832 / 16 = 552`).
pub const VERUS_KEY_BLOCKS: usize = VERUS_KEY_SIZE_BYTES / 16;
/// Byte mask for Verus key addressing (`8192 - 1 = 0x1fff`).
pub const VERUS_KEY_MASK: u64 = 0x1fff;
/// Block-index mask (`VERUS_KEY_MASK >> 4 = 0x1ff`).
const KEY_BLOCK_MASK: usize = (VERUS_KEY_MASK >> 4) as usize;

const REDUCTION_POLY_TABLE: [u8; 16] = [
    0, 27, 54, 45, 108, 119, 90, 65, 216, 195, 238, 245, 180, 175, 130, 153,
];

#[inline]
fn clmul64_portable(a: u64, b: u64) -> (u64, u64) {
    let mut u = [0u64; 16];
    u[0] = 0;
    u[1] = b;
    let mut i = 2usize;
    while i < 16 {
        u[i] = u[i >> 1] << 1;
        u[i + 1] = u[i] ^ b;
        i += 2;
    }

    let mut r0 = u[(a & 0xf) as usize];
    let mut r1 = 0u64;
    let mut shift = 4u32;
    while shift < 64 {
        let tmp = u[((a >> shift) & 0xf) as usize];
        r0 ^= tmp << shift;
        r1 ^= tmp >> (64 - shift);
        shift += 4;
    }

    let mut m = 0xEEEEEEEEEEEEEEEEu64;
    let mut j = 1u32;
    while j < 4 {
        let tmp = (a & m) >> j;
        m &= m << 1;
        let ifmask = 0u64.wrapping_sub((b >> (64 - j)) & 1);
        r1 ^= tmp & ifmask;
        j += 1;
    }
    (r0, r1)
}

#[inline]
fn clmul_0x10_portable(a: Block128, b: Block128) -> Block128 {
    let (r0, r1) = clmul64_portable(a.lo_u64(), b.hi_u64());
    Block128::from_u64x2(r0, r1)
}

#[inline]
fn clmul_0x01_portable(a: Block128, b: Block128) -> Block128 {
    let (r0, r1) = clmul64_portable(a.hi_u64(), b.lo_u64());
    Block128::from_u64x2(r0, r1)
}

#[inline]
fn mulhrs_epi16_portable(a: Block128, b: Block128) -> Block128 {
    let mut out = [0u8; 16];
    let mut i = 0;
    while i < 8 {
        let x = i16::from_le_bytes([a.0[2 * i], a.0[2 * i + 1]]) as i32;
        let y = i16::from_le_bytes([b.0[2 * i], b.0[2 * i + 1]]) as i32;
        let prod = ((x * y) + 0x4000) >> 15;
        let bytes = (prod as i16).to_le_bytes();
        out[2 * i] = bytes[0];
        out[2 * i + 1] = bytes[1];
        i += 1;
    }
    Block128(out)
}

#[inline]
fn cvtsi32_si128(v: u32) -> Block128 {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&v.to_le_bytes());
    Block128(out)
}

#[inline]
fn precomp_reduction64_portable(a: Block128) -> u64 {
    let c = Block128::from_u64x2(0x1b, 0);
    let q2 = clmul_0x01_portable(a, c);
    let mut q3 = [0u8; 16];
    let q2_hi = q2.hi_u64().to_le_bytes();
    for i in 0..8 {
        q3[i] = REDUCTION_POLY_TABLE[(q2_hi[i] & 0x0f) as usize];
    }
    for i in 8..16 {
        q3[i] = REDUCTION_POLY_TABLE[0];
    }
    let q4 = q2.xor(a);
    Block128(q3).xor(q4).lo_u64()
}

#[inline(always)]
fn verusclhash_portable_inner(
    key: &mut [Block128; VERUS_KEY_BLOCKS],
    buf: &State64,
    v2_3: bool,
    mut dirty: Option<&mut [u16; 64]>,
) -> u64 {
    let pbuf_copy: [Block128; 4] = [
        buf.0[0].xor(buf.0[2]),
        buf.0[1].xor(buf.0[3]),
        buf.0[2],
        buf.0[3],
    ];

    let mut acc = key[KEY_BLOCK_MASK + 2];

    for i in 0..32i64 {
        let selector = acc.lo_u64();
        let prand_idx = ((selector >> 5) as usize) & KEY_BLOCK_MASK;
        let prandex_idx = ((selector >> 32) as usize) & KEY_BLOCK_MASK;
        if let Some(ref mut d) = dirty {
            let di = (i as usize) * 2;
            d[di] = prand_idx as u16;
            d[di + 1] = prandex_idx as u16;
        }
        let pbuf_idx = (selector & 3) as usize;
        let pbuf_alt_idx = pbuf_idx ^ 1;

        match selector & 0x1c {
            0x00 => {
                let temp1 = key[prandex_idx];
                let temp2 = pbuf_copy[pbuf_alt_idx];
                let add1 = temp1.xor(temp2);
                acc = clmul_0x10_portable(add1, add1).xor(acc);

                let tempa2 = mulhrs_epi16_portable(acc, temp1).xor(temp1);

                let temp12 = key[prand_idx];
                key[prand_idx] = tempa2;

                let temp22 = pbuf_copy[pbuf_idx];
                let add12 = temp12.xor(temp22);
                acc = clmul_0x10_portable(add12, add12).xor(acc);

                let tempb2 = mulhrs_epi16_portable(acc, temp12).xor(temp12);
                key[prandex_idx] = tempb2;
            }
            0x04 => {
                let temp1 = key[prand_idx];
                let temp2 = pbuf_copy[pbuf_idx];
                let add1 = temp1.xor(temp2);
                acc = clmul_0x10_portable(add1, add1).xor(acc);
                acc = clmul_0x10_portable(temp2, temp2).xor(acc);

                let tempa2 = mulhrs_epi16_portable(acc, temp1).xor(temp1);

                let temp12 = key[prandex_idx];
                key[prandex_idx] = tempa2;

                let temp22 = pbuf_copy[pbuf_alt_idx];
                acc = temp12.xor(temp22).xor(acc);

                let tempb2 = mulhrs_epi16_portable(acc, temp12).xor(temp12);
                key[prand_idx] = tempb2;
            }
            0x08 => {
                let temp1 = key[prandex_idx];
                let temp2 = pbuf_copy[pbuf_idx];
                acc = temp1.xor(temp2).xor(acc);

                let tempa2 = mulhrs_epi16_portable(acc, temp1).xor(temp1);

                let temp12 = key[prand_idx];
                key[prand_idx] = tempa2;

                let temp22 = pbuf_copy[pbuf_alt_idx];
                let add12 = temp12.xor(temp22);
                acc = clmul_0x10_portable(add12, add12).xor(acc);
                acc = clmul_0x10_portable(temp22, temp22).xor(acc);

                let tempb2 = mulhrs_epi16_portable(acc, temp12).xor(temp12);
                key[prandex_idx] = tempb2;
            }
            0x0c => {
                let temp1 = key[prand_idx];
                let temp2 = pbuf_copy[pbuf_alt_idx];
                let divisor = (selector as u32) as i32;

                acc = temp1.xor(temp2).xor(acc);

                let dividend = acc.lo_u64() as i64;
                let rem = (dividend % (divisor as i64)) as i32;
                acc = cvtsi32_si128(rem as u32).xor(acc);

                let tempa2 = mulhrs_epi16_portable(acc, temp1).xor(temp1);

                if (dividend & 1) != 0 {
                    let temp12 = key[prandex_idx];
                    key[prandex_idx] = tempa2;

                    let temp22 = pbuf_copy[pbuf_idx];
                    let add12 = temp12.xor(temp22);
                    acc = clmul_0x10_portable(add12, add12).xor(acc);
                    acc = clmul_0x10_portable(temp22, temp22).xor(acc);

                    let tempb2 = mulhrs_epi16_portable(acc, temp12).xor(temp12);
                    key[prand_idx] = tempb2;
                } else {
                    let tempb3 = key[prandex_idx];
                    key[prandex_idx] = tempa2;
                    key[prand_idx] = tempb3;
                    let tempb4 = pbuf_copy[pbuf_idx];
                    acc = tempb4.xor(acc);
                }
            }
            0x10 => {
                let mut temp1 = pbuf_copy[pbuf_alt_idx];
                let mut temp2 = pbuf_copy[pbuf_idx];

                for round in 0..3 {
                    let base = prand_idx + round * 4;
                    temp1 = aesenc_portable(temp1, key[base]);
                    temp2 = aesenc_portable(temp2, key[base + 1]);
                    temp1 = aesenc_portable(temp1, key[base + 2]);
                    temp2 = aesenc_portable(temp2, key[base + 3]);
                    mix2_portable(&mut temp1, &mut temp2);
                }

                acc = acc.xor(temp1).xor(temp2);

                let tempa1 = key[prand_idx];
                let tempa3 = mulhrs_epi16_portable(acc, tempa1).xor(tempa1);
                let tempa4 = key[prandex_idx];
                key[prandex_idx] = tempa3;
                key[prand_idx] = tempa4;
            }
            0x14 => {
                let mut rounds = selector >> 61;
                let mut rc_idx = prand_idx;
                let mut aes_round = 0usize;

                loop {
                    if (selector & (0x1000_0000u64 << rounds)) != 0 {
                        let onekey = key[rc_idx];
                        rc_idx += 1;
                        let temp2 =
                            pbuf_copy[if (rounds & 1) != 0 { pbuf_idx } else { pbuf_alt_idx }];
                        let add1 = onekey.xor(temp2);
                        acc = clmul_0x10_portable(add1, add1).xor(acc);
                    } else {
                        let mut onekey = key[rc_idx];
                        rc_idx += 1;
                        let mut temp2 =
                            pbuf_copy[if (rounds & 1) != 0 { pbuf_alt_idx } else { pbuf_idx }];
                        let roundidx = rc_idx + (aes_round << 2);
                        aes_round += 1;

                        onekey = aesenc_portable(onekey, key[roundidx]);
                        temp2 = aesenc_portable(temp2, key[roundidx + 1]);
                        onekey = aesenc_portable(onekey, key[roundidx + 2]);
                        temp2 = aesenc_portable(temp2, key[roundidx + 3]);
                        mix2_portable(&mut onekey, &mut temp2);

                        acc = onekey.xor(acc);
                        acc = temp2.xor(acc);
                    }

                    if rounds == 0 {
                        break;
                    }
                    rounds -= 1;
                }

                let tempa1 = key[prand_idx];
                let tempa3 = mulhrs_epi16_portable(acc, tempa1).xor(tempa1);
                let tempa4 = key[prandex_idx];
                key[prandex_idx] = tempa3;
                key[prand_idx] = tempa4;
            }
            0x18 => {
                let mut rounds = selector >> 61;
                let mut rc_idx = prand_idx;
                let mut onekey;

                loop {
                    if (selector & (0x1000_0000u64 << rounds)) != 0 {
                        onekey = key[rc_idx];
                        rc_idx += 1;
                        let temp2 =
                            pbuf_copy[if (rounds & 1) != 0 { pbuf_idx } else { pbuf_alt_idx }];
                        onekey = onekey.xor(temp2);
                        let divisor = (selector as u32) as i32;
                        let dividend = onekey.lo_u64() as i64;
                        let rem = (dividend % (divisor as i64)) as i32;
                        acc = cvtsi32_si128(rem as u32).xor(acc);
                    } else {
                        onekey = key[rc_idx];
                        rc_idx += 1;
                        let temp2 =
                            pbuf_copy[if (rounds & 1) != 0 { pbuf_alt_idx } else { pbuf_idx }];
                        let add1 = onekey.xor(temp2);
                        onekey = clmul_0x10_portable(add1, add1);
                        let clprod2 = mulhrs_epi16_portable(acc, onekey);
                        acc = clprod2.xor(acc);
                    }

                    if rounds == 0 {
                        break;
                    }
                    rounds -= 1;
                }

                let tempa3 = key[prandex_idx];
                let tempa4 = tempa3.xor(acc);
                key[prandex_idx] = onekey;
                key[prand_idx] = tempa4;
            }
            _ => {
                let temp1 = pbuf_copy[pbuf_idx];
                let temp2 = key[prandex_idx];
                let add1 = temp1.xor(temp2);
                acc = clmul_0x10_portable(add1, add1).xor(acc);

                let tempa2 = mulhrs_epi16_portable(acc, temp2).xor(temp2);
                let tempa3 = key[prand_idx];
                key[prand_idx] = tempa2;

                acc = tempa3.xor(acc);
                let temp4 = pbuf_copy[pbuf_alt_idx];
                acc = temp4.xor(acc);
                let tempb2 = mulhrs_epi16_portable(acc, tempa3).xor(tempa3);
                key[prandex_idx] = tempb2;
            }
        }

        if v2_3 {
            let pi = (selector & 3) as usize;
            let p = pbuf_copy[pi];
            let q = pbuf_copy[pi ^ 1];
            let px = pbuf_copy[pi ^ 2];
            let qx = pbuf_copy[pi ^ 3];
            let rcst = Block128::from_u64x2((i + 1) as u64, u64::MAX);

            let addp = p.xor(qx).xor(key[prand_idx].xor(key[prandex_idx]));
            let clp = clmul_0x10_portable(addp, addp);
            let p2 = p.xor(clp).xor(rcst);

            let addq = q.xor(px).xor(p2);
            let clq = clmul_0x10_portable(addq, addq);

            acc = acc.xor(clp.xor(clq).xor(rcst));
        }
    }

    let len_hash = clmul_0x10_portable(
        Block128::from_u64x2(64, 1024),
        Block128::from_u64x2(64, 1024),
    );
    acc = acc.xor(len_hash);
    precomp_reduction64_portable(acc)
}

pub fn verusclhash_portable(
    key: &mut [Block128; VERUS_KEY_BLOCKS],
    buf: &State64,
    v2_3: bool,
) -> u64 {
    verusclhash_portable_inner(key, buf, v2_3, None)
}

pub(crate) fn verusclhash_portable_tracked(
    key: &mut [Block128; VERUS_KEY_BLOCKS],
    buf: &State64,
    v2_3: bool,
    dirty: &mut [u16; 64],
) -> u64 {
    verusclhash_portable_inner(key, buf, v2_3, Some(dirty))
}

/// Hardware CLHash, shared by x86_64 and aarch64.
///
/// All key indices are at most `KEY_BLOCK_MASK + 39 < VERUS_KEY_BLOCKS`
/// (`prand_idx <= 511`; the widest arm reads `prand_idx + 39`), so the
/// unchecked pointer arithmetic stays inside the key buffer.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod hw {
    use super::{Block128, KEY_BLOCK_MASK, REDUCTION_POLY_TABLE, VERUS_KEY_BLOCKS};
    use crate::simd::{Native, Simd};

    #[inline(always)]
    unsafe fn aes2<S: Simd>(s0: &mut S::V, s1: &mut S::V, k: *const Block128) { unsafe {
        *s0 = S::aesenc(*s0, S::load(k));
        *s1 = S::aesenc(*s1, S::load(k.add(1)));
        *s0 = S::aesenc(*s0, S::load(k.add(2)));
        *s1 = S::aesenc(*s1, S::load(k.add(3)));
    }}

    #[inline(always)]
    unsafe fn mix2<S: Simd>(s0: &mut S::V, s1: &mut S::V) { unsafe {
        (*s0, *s1) = (S::unpacklo32(*s0, *s1), S::unpackhi32(*s0, *s1));
    }}

    /// `key` must point to `VERUS_KEY_BLOCKS` blocks. When `TRACK` is set,
    /// `dirty` must point to 64 slots that receive every modified index.
    #[inline(always)]
    pub(crate) unsafe fn core<S: Simd, const V23: bool, const TRACK: bool>(
        key: *mut Block128,
        b0: S::V,
        b1: S::V,
        pbuf_copy: [S::V; 4],
        dirty: *mut u16,
    ) -> u64 { unsafe {
        const { assert!(KEY_BLOCK_MASK + 40 <= VERUS_KEY_BLOCKS) };
        let mut acc = S::load(key.add(KEY_BLOCK_MASK + 2));
        let b0_xor_b1 = S::xor(b0, b1);
        let b01 = [b0, b1];
        let rt = S::xor(pbuf_copy[2], pbuf_copy[3]);

        for i in 0..32u64 {
            step::<S, V23, TRACK>(key, &pbuf_copy, &b01, b0_xor_b1, rt, &mut acc, i, dirty);
        }

        finish::<S>(acc)
    }}

    #[inline(always)]
    unsafe fn finish<S: Simd>(acc: S::V) -> u64 { unsafe {
        // Length hash: clmul(64, 1024) == 1 << 16.
        let acc = S::xor(acc, S::set(1 << 16, 0));
        S::reduce64(acc, &Block128(REDUCTION_POLY_TABLE))
    }}

    #[inline(always)]
    unsafe fn rem_f64_inv(n: i64, ud: i64, inv: f64) -> u32 { unsafe {
        let q0 = ((n as f64) * inv).to_int_unchecked::<i64>();
        let r = n.wrapping_sub(q0.wrapping_mul(ud));
        let s = n >> 63;
        let mut a = (r ^ s).wrapping_sub(s);
        if a < 0 {
            a += ud;
        } else if a >= ud {
            a -= ud;
        }
        ((a ^ s).wrapping_sub(s)) as u32
    }}

    #[inline(always)]
    unsafe fn rem_fast<S: Simd>(n: i64, d: i32) -> u32 { unsafe {
        let ud = (d as i64).abs();
        if ud >= 65536 {
            rem_f64_inv(n, ud, 1.0_f64 / (ud as f64))
        } else {
            S::rem(n, d)
        }
    }}

    /// One of the 32 CLHash iterations.
    #[inline(always)]
    unsafe fn step<S: Simd, const V23: bool, const TRACK: bool>(
        key: *mut Block128,
        pbuf_copy: &[S::V; 4],
        b01: &[S::V; 2],
        b0_xor_b1: S::V,
        rt: S::V,
        state: &mut S::V,
        i: u64,
        dirty: *mut u16,
    ) { unsafe {
        let mut acc = *state;
        let selector = S::low(acc);
        let prand_idx = ((selector >> 5) as usize) & KEY_BLOCK_MASK;
        let prandex_idx = ((selector >> 32) as usize) & KEY_BLOCK_MASK;
        if TRACK {
            let di = (i as usize) * 2;
            *dirty.add(di) = prand_idx as u16;
            *dirty.add(di + 1) = prandex_idx as u16;
        }
        let pbuf_idx = (selector & 3) as usize;
        let pbuf_alt_idx = pbuf_idx ^ 1;

        match selector & 0x1c {
            0x00 => {
                let temp1 = S::load(key.add(prandex_idx));
                let temp2 = *pbuf_copy.get_unchecked(pbuf_alt_idx);
                let add1 = S::xor(temp1, temp2);
                acc = S::xor(S::clmul_self(add1), acc);
                let tempa2 = S::xor(S::mulhrs(acc, temp1), temp1);
                let temp12 = S::load(key.add(prand_idx));
                S::store(key.add(prand_idx), tempa2);
                let temp22 = *pbuf_copy.get_unchecked(pbuf_idx);
                let add12 = S::xor(temp12, temp22);
                acc = S::xor(S::clmul_self(add12), acc);
                let tempb2 = S::xor(S::mulhrs(acc, temp12), temp12);
                S::store(key.add(prandex_idx), tempb2);
            }
            0x04 => {
                let temp1 = S::load(key.add(prand_idx));
                let temp2 = *pbuf_copy.get_unchecked(pbuf_idx);
                let add1 = S::xor(temp1, temp2);
                acc = S::xor(S::clmul_self(add1), acc);
                acc = S::xor(S::clmul_self(temp2), acc);
                let tempa2 = S::xor(S::mulhrs(acc, temp1), temp1);
                let temp12 = S::load(key.add(prandex_idx));
                S::store(key.add(prandex_idx), tempa2);
                let temp22 = *pbuf_copy.get_unchecked(pbuf_alt_idx);
                acc = S::xor(S::xor(temp12, temp22), acc);
                let tempb2 = S::xor(S::mulhrs(acc, temp12), temp12);
                S::store(key.add(prand_idx), tempb2);
            }
            0x08 => {
                let temp1 = S::load(key.add(prandex_idx));
                let temp2 = *pbuf_copy.get_unchecked(pbuf_idx);
                acc = S::xor(S::xor(temp1, temp2), acc);
                let tempa2 = S::xor(S::mulhrs(acc, temp1), temp1);
                let temp12 = S::load(key.add(prand_idx));
                S::store(key.add(prand_idx), tempa2);
                let temp22 = *pbuf_copy.get_unchecked(pbuf_alt_idx);
                let add12 = S::xor(temp12, temp22);
                acc = S::xor(S::clmul_self(add12), acc);
                acc = S::xor(S::clmul_self(temp22), acc);
                let tempb2 = S::xor(S::mulhrs(acc, temp12), temp12);
                S::store(key.add(prandex_idx), tempb2);
            }
            0x0c => {
                let temp1 = S::load(key.add(prand_idx));
                let temp2 = *pbuf_copy.get_unchecked(pbuf_alt_idx);
                let divisor = (selector as u32) as i32;
                acc = S::xor(S::xor(temp1, temp2), acc);
                let dividend = S::low(acc) as i64;
                let modulo = S::set(u64::from(rem_fast::<S>(dividend, divisor)), 0);
                acc = S::xor(modulo, acc);
                let tempa2 = S::xor(S::mulhrs(acc, temp1), temp1);
                let bit = dividend as u64 & 1;
                let temp12 = S::load(key.add(prandex_idx));
                S::store(key.add(prandex_idx), tempa2);
                let temp22 = *pbuf_copy.get_unchecked(pbuf_idx);
                let add12 = S::xor(temp12, temp22);
                let odd = S::xor(S::clmul_self(add12), acc);
                let odd = S::xor(S::clmul_self(temp22), odd);
                let tempb2 = S::xor(S::mulhrs(odd, temp12), temp12);
                S::store(key.add(prand_idx), S::select(bit, tempb2, temp12));
                acc = S::select(bit, odd, S::xor(temp22, acc));
            }
            0x10 => {
                let mut temp1 = *pbuf_copy.get_unchecked(pbuf_alt_idx);
                let mut temp2 = *pbuf_copy.get_unchecked(pbuf_idx);
                aes2::<S>(&mut temp1, &mut temp2, key.add(prand_idx));
                mix2::<S>(&mut temp1, &mut temp2);
                aes2::<S>(&mut temp1, &mut temp2, key.add(prand_idx + 4));
                mix2::<S>(&mut temp1, &mut temp2);
                aes2::<S>(&mut temp1, &mut temp2, key.add(prand_idx + 8));
                mix2::<S>(&mut temp1, &mut temp2);
                acc = S::xor(temp2, S::xor(temp1, acc));
                let tempa1 = S::load(key.add(prand_idx));
                let tempa3 = S::xor(tempa1, S::mulhrs(acc, tempa1));
                let tempa4 = S::load(key.add(prandex_idx));
                S::store(key.add(prandex_idx), tempa3);
                S::store(key.add(prand_idx), tempa4);
            }
            0x14 => {
                let p = [
                    *pbuf_copy.get_unchecked(pbuf_idx),
                    *pbuf_copy.get_unchecked(pbuf_alt_idx),
                ];
                macro_rules! run {
                    ($($r:literal)*) => {{
                        let mut rc = key.add(prand_idx);
                        let mut off = 0usize;
                        $(
                            let bit = (selector >> (28 + $r)) & 1;
                            let onekey = S::load(rc);
                            rc = rc.add(1);
                            let temp2 = p[(($r ^ bit) & 1) as usize];
                            let clm = S::clmul_self(S::xor(onekey, temp2));
                            let (mut a0, mut a1) = (onekey, temp2);
                            aes2::<S>(&mut a0, &mut a1, rc.add(off));
                            off += 4 * (bit ^ 1) as usize;
                            mix2::<S>(&mut a0, &mut a1);
                            acc = S::xor(acc, S::select(bit, clm, S::xor(a0, a1)));
                        )*
                        let _ = (rc, off);
                    }};
                }
                #[allow(unused_assignments)]
                    match selector >> 61 {
                    0 => run!(0u64),
                    1 => run!(1u64 0u64),
                    2 => run!(2u64 1u64 0u64),
                    3 => run!(3u64 2u64 1u64 0u64),
                    4 => run!(4u64 3u64 2u64 1u64 0u64),
                    5 => run!(5u64 4u64 3u64 2u64 1u64 0u64),
                    6 => run!(6u64 5u64 4u64 3u64 2u64 1u64 0u64),
                    _ => run!(7u64 6u64 5u64 4u64 3u64 2u64 1u64 0u64),
                }
                let tempa1 = S::load(key.add(prand_idx));
                let tempa3 = S::xor(tempa1, S::mulhrs(acc, tempa1));
                let tempa4 = S::load(key.add(prandex_idx));
                S::store(key.add(prandex_idx), tempa3);
                S::store(key.add(prand_idx), tempa4);
            }
            0x18 => {
                #[allow(unused_assignments)] let mut onekey = S::set(0, 0);
                let divisor = (selector as u32) as i32;
                let ud = (divisor as i64).abs();
                if ud >= 65536 {
                    let inv = 1.0_f64 / (ud as f64);
                    let p = [
                        *pbuf_copy.get_unchecked(pbuf_idx),
                        *pbuf_copy.get_unchecked(pbuf_alt_idx),
                    ];
                    #[allow(unused_assignments)]
                    macro_rules! run18 {
                        ($($r:literal)*) => {{
                            let mut rc = key.add(prand_idx);
                            $(
                                let bit = (selector >> (28 + $r)) & 1;
                                let k_r = S::load(rc);
                                rc = rc.add(1);
                                let op1 = S::xor(k_r, p[(($r ^ 1) & 1) as usize]);
                                let rem = rem_f64_inv(S::low(op1) as i64, ud, inv);
                                let acc1 = S::xor(acc, S::set(u64::from(rem), 0));
                                let op0 = S::xor(k_r, p[($r & 1) as usize]);
                                let clm = S::clmul_self(op0);
                                let acc0 = S::xor(S::mulhrs(acc, clm), acc);
                                acc = S::select(bit, acc1, acc0);
                                onekey = S::select(bit, op1, clm);
                            )*
                            let _ = rc;
                        }};
                    }
                    #[allow(unused_assignments)]
                    match selector >> 61 {
                        0 => run18!(0u64),
                        1 => run18!(1u64 0u64),
                        2 => run18!(2u64 1u64 0u64),
                        3 => run18!(3u64 2u64 1u64 0u64),
                        4 => run18!(4u64 3u64 2u64 1u64 0u64),
                        5 => run18!(5u64 4u64 3u64 2u64 1u64 0u64),
                        6 => run18!(6u64 5u64 4u64 3u64 2u64 1u64 0u64),
                        _ => run18!(7u64 6u64 5u64 4u64 3u64 2u64 1u64 0u64),
                    }
                } else {
                    let mut rounds = selector >> 61;
                    let mut rc_idx = prand_idx;
                    loop {
                        if (selector & (0x1000_0000u64 << rounds)) != 0 {
                            onekey = S::load(key.add(rc_idx));
                            rc_idx += 1;
                            let temp2 = *pbuf_copy.get_unchecked(if (rounds & 1) != 0 { pbuf_idx } else { pbuf_alt_idx });
                            onekey = S::xor(onekey, temp2);
                            let modulo = S::set(u64::from(S::rem(S::low(onekey) as i64, divisor)), 0);
                            acc = S::xor(modulo, acc);
                        } else {
                            onekey = S::load(key.add(rc_idx));
                            rc_idx += 1;
                            let temp2 = *pbuf_copy.get_unchecked(if (rounds & 1) != 0 { pbuf_alt_idx } else { pbuf_idx });
                            onekey = S::clmul_self(S::xor(onekey, temp2));
                            acc = S::xor(S::mulhrs(acc, onekey), acc);
                        }
                        if rounds == 0 { break; }
                        rounds -= 1;
                    }
                }
                let tempa3 = S::load(key.add(prandex_idx));
                let tempa4 = S::xor(tempa3, acc);
                S::store(key.add(prandex_idx), onekey);
                S::store(key.add(prand_idx), tempa4);
            }
            _ => {
                let temp1 = *pbuf_copy.get_unchecked(pbuf_idx);
                let temp2 = S::load(key.add(prandex_idx));
                let add1 = S::xor(temp1, temp2);
                acc = S::xor(S::clmul_self(add1), acc);
                let tempa2 = S::xor(S::mulhrs(acc, temp2), temp2);
                let tempa3 = S::load(key.add(prand_idx));
                S::store(key.add(prand_idx), tempa2);
                acc = S::xor(tempa3, acc);
                acc = S::xor(*pbuf_copy.get_unchecked(pbuf_alt_idx), acc);
                let tempb2 = S::xor(S::mulhrs(acc, tempa3), tempa3);
                S::store(key.add(prandex_idx), tempb2);
            }
        }

        if V23 {
            let pi = (selector & 3) as usize;
            let pq = S::xor(rt, *b01.get_unchecked((pi ^ (pi >> 1)) & 1));
            let pqx = S::xor(b0_xor_b1, *pbuf_copy.get_unchecked(pi ^ 3));
            let rcst = S::set(i + 1, u64::MAX);
            let addp = S::xor(
                pq,
                S::xor(
                    S::load(key.add(prand_idx)),
                    S::load(key.add(prandex_idx)),
                ),
            );
            let clp = S::clmul_self(addp);
            let x = S::xor(clp, rcst);
            let clq = S::clmul_self(S::xor(pqx, x));
            acc = S::xor(acc, S::xor(x, clq));
        }
        *state = acc;
    }}

    /// `L` independent tracked CLHashes, interleaved so the CPU can overlap them.
    #[inline(always)]
    pub(crate) unsafe fn core_lanes<S: Simd, const V23: bool, const L: usize>(
        key: [*mut Block128; L],
        b0: S::V,
        b1: S::V,
        pbuf: &[[S::V; 4]; L],
        dirty: [*mut u16; L],
    ) -> [u64; L] { unsafe {
        let mut acc: [S::V; L] =
            core::array::from_fn(|l| S::load(key[l].add(KEY_BLOCK_MASK + 2)));
        let b0_xor_b1 = S::xor(b0, b1);
        let b01 = [b0, b1];
        let rt: [S::V; L] = core::array::from_fn(|l| S::xor(pbuf[l][2], pbuf[l][3]));
        for i in 0..32u64 {
            for l in 0..L {
                step::<S, V23, true>(key[l], &pbuf[l], &b01, b0_xor_b1, rt[l], &mut acc[l], i, dirty[l]);
            }
        }
        core::array::from_fn(|l| finish::<S>(acc[l]))
    }}

    #[target_feature(enable = "aes")]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "pclmulqdq,ssse3"))]
    pub(super) unsafe fn untracked<const V23: bool>(
        key: &mut [Block128; VERUS_KEY_BLOCKS],
        buf: &[Block128; 4],
    ) -> u64 { unsafe {
        let b0 = Native::load(&buf[0]);
        let b1 = Native::load(&buf[1]);
        let b2 = Native::load(&buf[2]);
        let b3 = Native::load(&buf[3]);
        let pbuf = [Native::xor(b0, b2), Native::xor(b1, b3), b2, b3];
        core::<Native, V23, false>(key.as_mut_ptr(), b0, b1, pbuf, core::ptr::null_mut())
    }}
}
#[inline]
pub fn verusclhash(key: &mut [Block128; VERUS_KEY_BLOCKS], buf: &State64, v2_3: bool) -> u64 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if crate::simd::available() {
        return unsafe {
            if v2_3 {
                hw::untracked::<true>(key, &buf.0)
            } else {
                hw::untracked::<false>(key, &buf.0)
            }
        };
    }
    verusclhash_portable(key, buf, v2_3)
}
