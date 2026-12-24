//! Minimal SIMD backend shared by the hardware Haraka and CLHash paths.
//!
//! Every method is `#[inline(always)]` and must only be reached through a
//! `#[target_feature]` wrapper, so the intrinsics inline with the right ISA.

use crate::haraka::Block128;

pub(crate) trait Simd {
    type V: Copy;
    unsafe fn load(p: *const Block128) -> Self::V;
    unsafe fn store(p: *mut Block128, v: Self::V);
    unsafe fn set(lo: u64, hi: u64) -> Self::V;
    unsafe fn low(v: Self::V) -> u64;
    unsafe fn xor(a: Self::V, b: Self::V) -> Self::V;
    /// Carry-less multiply of the low half of `v` by its high half.
    unsafe fn clmul_self(v: Self::V) -> Self::V;
    unsafe fn mulhrs(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn aesenc(s: Self::V, rk: Self::V) -> Self::V;
    unsafe fn unpacklo32(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn unpackhi32(a: Self::V, b: Self::V) -> Self::V;
    /// `if take_a { a } else { b }` without a branch. `take_a` must be 0 or 1.
    #[allow(dead_code)]
    unsafe fn select(take_a: u64, a: Self::V, b: Self::V) -> Self::V;
    /// Signed 64-by-32 remainder, truncated to 32 bits.
    ///
    /// Callers guarantee `d != 0 && d != -1`.
    unsafe fn rem(n: i64, d: i32) -> u32;
    /// Final GF(2^64) reduction of the CLHash accumulator.
    unsafe fn reduce64(a: Self::V, table: &Block128) -> u64;
}

#[cfg(target_arch = "x86_64")]
pub(crate) struct Native;

#[cfg(target_arch = "x86_64")]
impl Simd for Native {
    type V = core::arch::x86_64::__m128i;

    #[inline(always)]
    unsafe fn load(p: *const Block128) -> Self::V { unsafe {
        core::arch::x86_64::_mm_load_si128(p.cast())
    }}
    #[inline(always)]
    unsafe fn store(p: *mut Block128, v: Self::V) { unsafe {
        core::arch::x86_64::_mm_store_si128(p.cast(), v)
    }}
    #[inline(always)]
    unsafe fn set(lo: u64, hi: u64) -> Self::V { unsafe {
        core::arch::x86_64::_mm_set_epi64x(hi as i64, lo as i64)
    }}
    #[inline(always)]
    unsafe fn low(v: Self::V) -> u64 { unsafe {
        core::arch::x86_64::_mm_cvtsi128_si64(v) as u64
    }}
    #[inline(always)]
    unsafe fn xor(a: Self::V, b: Self::V) -> Self::V { unsafe {
        core::arch::x86_64::_mm_xor_si128(a, b)
    }}
    #[inline(always)]
    unsafe fn clmul_self(v: Self::V) -> Self::V { unsafe {
        core::arch::x86_64::_mm_clmulepi64_si128::<0x10>(v, v)
    }}
    #[inline(always)]
    unsafe fn mulhrs(a: Self::V, b: Self::V) -> Self::V { unsafe {
        core::arch::x86_64::_mm_mulhrs_epi16(a, b)
    }}
    #[inline(always)]
    unsafe fn aesenc(s: Self::V, rk: Self::V) -> Self::V { unsafe {
        core::arch::x86_64::_mm_aesenc_si128(s, rk)
    }}
    #[inline(always)]
    unsafe fn unpacklo32(a: Self::V, b: Self::V) -> Self::V { unsafe {
        core::arch::x86_64::_mm_unpacklo_epi32(a, b)
    }}
    #[inline(always)]
    unsafe fn unpackhi32(a: Self::V, b: Self::V) -> Self::V { unsafe {
        core::arch::x86_64::_mm_unpackhi_epi32(a, b)
    }}
    #[inline(always)]
    #[allow(dead_code)]
    unsafe fn select(take_a: u64, a: Self::V, b: Self::V) -> Self::V { unsafe {
        use core::arch::x86_64::*;
        let m = _mm_set1_epi64x(0u64.wrapping_sub(take_a) as i64);
        _mm_or_si128(_mm_and_si128(m, a), _mm_andnot_si128(m, b))
    }}
    #[inline(always)]
    unsafe fn rem(n: i64, d: i32) -> u32 { unsafe {
        // Hand-written to drop the zero / overflow checks and the 32-bit
        // bypass probe the compiler emits: the operands here rule out #DE
        // and almost never fit in 32 bits.
        let r: u64;
        core::arch::asm!(
            "cqo",
            "idiv {d}",
            d = in(reg) i64::from(d),
            inout("rax") n => _,
            out("rdx") r,
            options(pure, nomem, nostack),
        );
        r as u32
    }}
    #[inline(always)]
    unsafe fn reduce64(a: Self::V, table: &Block128) -> u64 { unsafe {
        use core::arch::x86_64::*;
        let q2 = _mm_clmulepi64_si128::<0x01>(a, _mm_cvtsi64_si128(0x1b));
        let q3 = _mm_shuffle_epi8(Self::load(table), _mm_srli_si128::<8>(q2));
        Self::low(_mm_xor_si128(q3, _mm_xor_si128(q2, a)))
    }}
}

#[cfg(target_arch = "aarch64")]
pub(crate) struct Native;

#[cfg(target_arch = "aarch64")]
impl Simd for Native {
    type V = core::arch::aarch64::uint8x16_t;

    #[inline(always)]
    unsafe fn load(p: *const Block128) -> Self::V {
        core::arch::aarch64::vld1q_u8(p.cast())
    }
    #[inline(always)]
    unsafe fn store(p: *mut Block128, v: Self::V) {
        core::arch::aarch64::vst1q_u8(p.cast(), v)
    }
    #[inline(always)]
    unsafe fn set(lo: u64, hi: u64) -> Self::V {
        use core::arch::aarch64::*;
        vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(lo), vcreate_u64(hi)))
    }
    #[inline(always)]
    unsafe fn low(v: Self::V) -> u64 {
        use core::arch::aarch64::*;
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(v))
    }
    #[inline(always)]
    unsafe fn xor(a: Self::V, b: Self::V) -> Self::V {
        core::arch::aarch64::veorq_u8(a, b)
    }
    #[inline(always)]
    unsafe fn clmul_self(v: Self::V) -> Self::V {
        use core::arch::aarch64::*;
        let v = vreinterpretq_u64_u8(v);
        core::mem::transmute(vmull_p64(vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)))
    }
    #[inline(always)]
    unsafe fn mulhrs(a: Self::V, b: Self::V) -> Self::V {
        use core::arch::aarch64::*;
        // SQRDMULH differs from PMULHRSW only for -32768 * -32768 (saturates
        // instead of wrapping), so flip exactly those lanes.
        let (a, b) = (vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b));
        let r = vqrdmulhq_s16(a, b);
        let min = vdupq_n_s16(i16::MIN);
        let fix = vandq_u16(vceqq_s16(a, min), vceqq_s16(b, min));
        vreinterpretq_u8_u16(veorq_u16(vreinterpretq_u16_s16(r), fix))
    }
    #[inline(always)]
    unsafe fn aesenc(s: Self::V, rk: Self::V) -> Self::V {
        use core::arch::aarch64::*;
        veorq_u8(vaesmcq_u8(vaeseq_u8(s, vdupq_n_u8(0))), rk)
    }
    #[inline(always)]
    unsafe fn unpacklo32(a: Self::V, b: Self::V) -> Self::V {
        use core::arch::aarch64::*;
        vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)))
    }
    #[inline(always)]
    unsafe fn unpackhi32(a: Self::V, b: Self::V) -> Self::V {
        use core::arch::aarch64::*;
        vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b)))
    }
    #[inline(always)]
    #[allow(dead_code)]
    unsafe fn select(take_a: u64, a: Self::V, b: Self::V) -> Self::V {
        use core::arch::aarch64::*;
        vbslq_u8(vreinterpretq_u8_u64(vdupq_n_u64(0u64.wrapping_sub(take_a))), a, b)
    }
    #[inline(always)]
    unsafe fn rem(n: i64, d: i32) -> u32 {
        n.wrapping_rem(i64::from(d)) as u32
    }
    #[inline(always)]
    unsafe fn reduce64(a: Self::V, table: &Block128) -> u64 {
        use core::arch::aarch64::*;
        let hi = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(a));
        let q2: Self::V = core::mem::transmute(vmull_p64(hi, 0x1b));
        // High half of q2 is below 16 per byte; upper lanes index table[0] == 0.
        let q2_hi = vextq_u8::<8>(q2, vdupq_n_u8(0));
        let q3 = vqtbl1q_u8(Self::load(table), q2_hi);
        Self::low(veorq_u8(q3, veorq_u8(q2, a)))
    }
}

/// True when the running CPU has everything [`Native`] needs.
#[inline]
pub(crate) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("aes")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("ssse3")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("aes")
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        false
    }
}


#[inline]
pub(crate) fn has_avx() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
