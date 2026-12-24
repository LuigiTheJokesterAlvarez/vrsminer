//! Haraka256 and Haraka512 (v2) primitives: hardware AES (x86_64 / aarch64) and portable fallback.

/// 16-byte aligned 128-bit lane block.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Block128(pub [u8; 16]);

impl Block128 {
    #[inline(always)]
    pub const fn new(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    #[inline(always)]
    pub fn from_u64x2(lo: u64, hi: u64) -> Self {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..].copy_from_slice(&hi.to_le_bytes());
        Self(out)
    }

    #[inline(always)]
    pub fn lo_u64(self) -> u64 {
        u64::from_le_bytes([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ])
    }

    #[inline(always)]
    pub fn hi_u64(self) -> u64 {
        u64::from_le_bytes([
            self.0[8], self.0[9], self.0[10], self.0[11], self.0[12], self.0[13], self.0[14],
            self.0[15],
        ])
    }

    #[inline(always)]
    pub fn xor(self, rhs: Self) -> Self {
        let mut out = [0u8; 16];
        let mut i = 0;
        while i < 16 {
            out[i] = self.0[i] ^ rhs.0[i];
            i += 1;
        }
        Self(out)
    }
}

/// 16-byte aligned 64-byte state buffer (`[Block128; 4]`).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default)]
pub struct State64(pub [Block128; 4]);

impl State64 {
    #[inline]
    pub fn from_bytes(bytes: &[u8; 64]) -> Self {
        let mut s = [Block128::default(); 4];
        s[0].0.copy_from_slice(&bytes[0..16]);
        s[1].0.copy_from_slice(&bytes[16..32]);
        s[2].0.copy_from_slice(&bytes[32..48]);
        s[3].0.copy_from_slice(&bytes[48..64]);
        Self(s)
    }
}

/// Standard Haraka v2 40 round constants (matches `rc[40]` in `haraka.c` and `haraka_rc` in `haraka_portable.c`).
pub const HARAKA_RC: [Block128; 40] = [
    Block128([0x9d, 0x7b, 0x81, 0x75, 0xf0, 0xfe, 0xc5, 0xb2, 0x0a, 0xc0, 0x20, 0xe6, 0x4c, 0x70, 0x84, 0x06]),
    Block128([0x17, 0xf7, 0x08, 0x2f, 0xa4, 0x6b, 0x0f, 0x64, 0x6b, 0xa0, 0xf3, 0x88, 0xe1, 0xb4, 0x66, 0x8b]),
    Block128([0x14, 0x91, 0x02, 0x9f, 0x60, 0x9d, 0x02, 0xcf, 0x98, 0x84, 0xf2, 0x53, 0x2d, 0xde, 0x02, 0x34]),
    Block128([0x79, 0x4f, 0x5b, 0xfd, 0xaf, 0xbc, 0xf3, 0xbb, 0x08, 0x4f, 0x7b, 0x2e, 0xe6, 0xea, 0xd6, 0x0e]),
    Block128([0x44, 0x70, 0x39, 0xbe, 0x1c, 0xcd, 0xee, 0x79, 0x8b, 0x44, 0x72, 0x48, 0xcb, 0xb0, 0xcf, 0xcb]),
    Block128([0x7b, 0x05, 0x8a, 0x2b, 0xed, 0x35, 0x53, 0x8d, 0xb7, 0x32, 0x90, 0x6e, 0xee, 0xcd, 0xea, 0x7e]),
    Block128([0x1b, 0xef, 0x4f, 0xda, 0x61, 0x27, 0x41, 0xe2, 0xd0, 0x7c, 0x2e, 0x5e, 0x43, 0x8f, 0xc2, 0x67]),
    Block128([0x3b, 0x0b, 0xc7, 0x1f, 0xe2, 0xfd, 0x5f, 0x67, 0x07, 0xcc, 0xca, 0xaf, 0xb0, 0xd9, 0x24, 0x29]),
    Block128([0xee, 0x65, 0xd4, 0xb9, 0xca, 0x8f, 0xdb, 0xec, 0xe9, 0x7f, 0x86, 0xe6, 0xf1, 0x63, 0x4d, 0xab]),
    Block128([0x33, 0x7e, 0x03, 0xad, 0x4f, 0x40, 0x2a, 0x5b, 0x64, 0xcd, 0xb7, 0xd4, 0x84, 0xbf, 0x30, 0x1c]),
    Block128([0x00, 0x98, 0xf6, 0x8d, 0x2e, 0x8b, 0x02, 0x69, 0xbf, 0x23, 0x17, 0x94, 0xb9, 0x0b, 0xcc, 0xb2]),
    Block128([0x8a, 0x2d, 0x9d, 0x5c, 0xc8, 0x9e, 0xaa, 0x4a, 0x72, 0x55, 0x6f, 0xde, 0xa6, 0x78, 0x04, 0xfa]),
    Block128([0xd4, 0x9f, 0x12, 0x29, 0x2e, 0x4f, 0xfa, 0x0e, 0x12, 0x2a, 0x77, 0x6b, 0x2b, 0x9f, 0xb4, 0xdf]),
    Block128([0xee, 0x12, 0x6a, 0xbb, 0xae, 0x11, 0xd6, 0x32, 0x36, 0xa2, 0x49, 0xf4, 0x44, 0x03, 0xa1, 0x1e]),
    Block128([0xa6, 0xec, 0xa8, 0x9c, 0xc9, 0x00, 0x96, 0x5f, 0x84, 0x00, 0x05, 0x4b, 0x88, 0x49, 0x04, 0xaf]),
    Block128([0xec, 0x93, 0xe5, 0x27, 0xe3, 0xc7, 0xa2, 0x78, 0x4f, 0x9c, 0x19, 0x9d, 0xd8, 0x5e, 0x02, 0x21]),
    Block128([0x73, 0x01, 0xd4, 0x82, 0xcd, 0x2e, 0x28, 0xb9, 0xb7, 0xc9, 0x59, 0xa7, 0xf8, 0xaa, 0x3a, 0xbf]),
    Block128([0x6b, 0x7d, 0x30, 0x10, 0xd9, 0xef, 0xf2, 0x37, 0x17, 0xb0, 0x86, 0x61, 0x0d, 0x70, 0x60, 0x62]),
    Block128([0xc6, 0x9a, 0xfc, 0xf6, 0x53, 0x91, 0xc2, 0x81, 0x43, 0x04, 0x30, 0x21, 0xc2, 0x45, 0xca, 0x5a]),
    Block128([0x3a, 0x94, 0xd1, 0x36, 0xe8, 0x92, 0xaf, 0x2c, 0xbb, 0x68, 0x6b, 0x22, 0x3c, 0x97, 0x23, 0x92]),
    Block128([0xb4, 0x71, 0x10, 0xe5, 0x58, 0xb9, 0xba, 0x6c, 0xeb, 0x86, 0x58, 0x22, 0x38, 0x92, 0xbf, 0xd3]),
    Block128([0x8d, 0x12, 0xe1, 0x24, 0xdd, 0xfd, 0x3d, 0x93, 0x77, 0xc6, 0xf0, 0xae, 0xe5, 0x3c, 0x86, 0xdb]),
    Block128([0xb1, 0x12, 0x22, 0xcb, 0xe3, 0x8d, 0xe4, 0x83, 0x9c, 0xa0, 0xeb, 0xff, 0x68, 0x62, 0x60, 0xbb]),
    Block128([0x7d, 0xf7, 0x2b, 0xc7, 0x4e, 0x1a, 0xb9, 0x2d, 0x9c, 0xd1, 0xe4, 0xe2, 0xdc, 0xd3, 0x4b, 0x73]),
    Block128([0x4e, 0x92, 0xb3, 0x2c, 0xc4, 0x15, 0x14, 0x4b, 0x43, 0x1b, 0x30, 0x61, 0xc3, 0x47, 0xbb, 0x43]),
    Block128([0x99, 0x68, 0xeb, 0x16, 0xdd, 0x31, 0xb2, 0x03, 0xf6, 0xef, 0x07, 0xe7, 0xa8, 0x75, 0xa7, 0xdb]),
    Block128([0x2c, 0x47, 0xca, 0x7e, 0x02, 0x23, 0x5e, 0x8e, 0x77, 0x59, 0x75, 0x3c, 0x4b, 0x61, 0xf3, 0x6d]),
    Block128([0xf9, 0x17, 0x86, 0xb8, 0xb9, 0xe5, 0x1b, 0x6d, 0x77, 0x7d, 0xde, 0xd6, 0x17, 0x5a, 0xa7, 0xcd]),
    Block128([0x5d, 0xee, 0x46, 0xa9, 0x9d, 0x06, 0x6c, 0x9d, 0xaa, 0xe9, 0xa8, 0x6b, 0xf0, 0x43, 0x6b, 0xec]),
    Block128([0xc1, 0x27, 0xf3, 0x3b, 0x59, 0x11, 0x53, 0xa2, 0x2b, 0x33, 0x57, 0xf9, 0x50, 0x69, 0x1e, 0xcb]),
    Block128([0xd9, 0xd0, 0x0e, 0x60, 0x53, 0x03, 0xed, 0xe4, 0x9c, 0x61, 0xda, 0x00, 0x75, 0x0c, 0xee, 0x2c]),
    Block128([0x50, 0xa3, 0xa4, 0x63, 0xbc, 0xba, 0xbb, 0x80, 0xab, 0x0c, 0xe9, 0x96, 0xa1, 0xa5, 0xb1, 0xf0]),
    Block128([0x39, 0xca, 0x8d, 0x93, 0x30, 0xde, 0x0d, 0xab, 0x88, 0x29, 0x96, 0x5e, 0x02, 0xb1, 0x3d, 0xae]),
    Block128([0x42, 0xb4, 0x75, 0x2e, 0xa8, 0xf3, 0x14, 0x88, 0x0b, 0xa4, 0x54, 0xd5, 0x38, 0x8f, 0xbb, 0x17]),
    Block128([0xf6, 0x16, 0x0a, 0x36, 0x79, 0xb7, 0xb6, 0xae, 0xd7, 0x7f, 0x42, 0x5f, 0x5b, 0x8a, 0xbb, 0x34]),
    Block128([0xde, 0xaf, 0xba, 0xff, 0x18, 0x59, 0xce, 0x43, 0x38, 0x54, 0xe5, 0xcb, 0x41, 0x52, 0xf6, 0x26]),
    Block128([0x78, 0xc9, 0x9e, 0x83, 0xf7, 0x9c, 0xca, 0xa2, 0x6a, 0x02, 0xf3, 0xb9, 0x54, 0x9a, 0xe9, 0x4c]),
    Block128([0x35, 0x12, 0x90, 0x22, 0x28, 0x6e, 0xc0, 0x40, 0xbe, 0xf7, 0xdf, 0x1b, 0x1a, 0xa5, 0x51, 0xae]),
    Block128([0xcf, 0x59, 0xa6, 0x48, 0x0f, 0xbc, 0x73, 0xc1, 0x2b, 0xd2, 0x7e, 0xba, 0x3c, 0x61, 0xc1, 0xa0]),
    Block128([0xa1, 0x9d, 0xc5, 0xe9, 0xfd, 0xbd, 0xd6, 0x4a, 0x88, 0x82, 0x28, 0x02, 0x03, 0xcc, 0x6a, 0x75]),
];

const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const fn saes_f2(x: u32) -> u32 {
    (x << 1) ^ (((x >> 7) & 1) * 0x011b)
}

const fn saes_f3(x: u32) -> u32 {
    saes_f2(x) ^ x
}

const fn saes_b2w(b0: u32, b1: u32, b2: u32, b3: u32) -> u32 {
    (b3 << 24) | (b2 << 16) | (b1 << 8) | b0
}

const fn build_saes_table() -> [[u32; 256]; 4] {
    let mut table = [[0u32; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let p = SBOX[i] as u32;
        let f2 = saes_f2(p);
        let f3 = saes_f3(p);
        table[0][i] = saes_b2w(f2, p, p, f3);
        table[1][i] = saes_b2w(f3, f2, p, p);
        table[2][i] = saes_b2w(p, f3, f2, p);
        table[3][i] = saes_b2w(p, p, f3, f2);
        i += 1;
    }
    table
}

pub(crate) const SAES_TABLE: [[u32; 256]; 4] = build_saes_table();

#[inline]
pub fn aesenc_portable(s: Block128, rk: Block128) -> Block128 {
    let mut x0 = u32::from_le_bytes([s.0[0], s.0[1], s.0[2], s.0[3]]);
    let mut x1 = u32::from_le_bytes([s.0[4], s.0[5], s.0[6], s.0[7]]);
    let mut x2 = u32::from_le_bytes([s.0[8], s.0[9], s.0[10], s.0[11]]);
    let mut x3 = u32::from_le_bytes([s.0[12], s.0[13], s.0[14], s.0[15]]);

    let mut y0 = SAES_TABLE[0][(x0 & 0xff) as usize];
    x0 >>= 8;
    let mut y1 = SAES_TABLE[0][(x1 & 0xff) as usize];
    x1 >>= 8;
    let mut y2 = SAES_TABLE[0][(x2 & 0xff) as usize];
    x2 >>= 8;
    let mut y3 = SAES_TABLE[0][(x3 & 0xff) as usize];
    x3 >>= 8;

    y0 ^= SAES_TABLE[1][(x1 & 0xff) as usize];
    x1 >>= 8;
    y1 ^= SAES_TABLE[1][(x2 & 0xff) as usize];
    x2 >>= 8;
    y2 ^= SAES_TABLE[1][(x3 & 0xff) as usize];
    x3 >>= 8;
    y3 ^= SAES_TABLE[1][(x0 & 0xff) as usize];
    x0 >>= 8;

    y0 ^= SAES_TABLE[2][(x2 & 0xff) as usize];
    x2 >>= 8;
    y1 ^= SAES_TABLE[2][(x3 & 0xff) as usize];
    x3 >>= 8;
    y2 ^= SAES_TABLE[2][(x0 & 0xff) as usize];
    x0 >>= 8;
    y3 ^= SAES_TABLE[2][(x1 & 0xff) as usize];
    x1 >>= 8;

    y0 ^= SAES_TABLE[3][x3 as usize];
    y1 ^= SAES_TABLE[3][x0 as usize];
    y2 ^= SAES_TABLE[3][x1 as usize];
    y3 ^= SAES_TABLE[3][x2 as usize];

    let rk0 = u32::from_le_bytes([rk.0[0], rk.0[1], rk.0[2], rk.0[3]]);
    let rk1 = u32::from_le_bytes([rk.0[4], rk.0[5], rk.0[6], rk.0[7]]);
    let rk2 = u32::from_le_bytes([rk.0[8], rk.0[9], rk.0[10], rk.0[11]]);
    let rk3 = u32::from_le_bytes([rk.0[12], rk.0[13], rk.0[14], rk.0[15]]);

    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&(y0 ^ rk0).to_le_bytes());
    out[4..8].copy_from_slice(&(y1 ^ rk1).to_le_bytes());
    out[8..12].copy_from_slice(&(y2 ^ rk2).to_le_bytes());
    out[12..16].copy_from_slice(&(y3 ^ rk3).to_le_bytes());
    Block128(out)
}

#[inline]
pub fn mix2_portable(s0: &mut Block128, s1: &mut Block128) {
    let mut lo = [0u8; 16];
    let mut hi = [0u8; 16];
    lo[0..4].copy_from_slice(&s0.0[0..4]);
    lo[4..8].copy_from_slice(&s1.0[0..4]);
    lo[8..12].copy_from_slice(&s0.0[4..8]);
    lo[12..16].copy_from_slice(&s1.0[4..8]);

    hi[0..4].copy_from_slice(&s0.0[8..12]);
    hi[4..8].copy_from_slice(&s1.0[8..12]);
    hi[8..12].copy_from_slice(&s0.0[12..16]);
    hi[12..16].copy_from_slice(&s1.0[12..16]);

    *s0 = Block128(lo);
    *s1 = Block128(hi);
}

#[inline]
fn unpacklo32(a: Block128, b: Block128) -> Block128 {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a.0[0..4]);
    out[4..8].copy_from_slice(&b.0[0..4]);
    out[8..12].copy_from_slice(&a.0[4..8]);
    out[12..16].copy_from_slice(&b.0[4..8]);
    Block128(out)
}

#[inline]
fn unpackhi32(a: Block128, b: Block128) -> Block128 {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a.0[8..12]);
    out[4..8].copy_from_slice(&b.0[8..12]);
    out[8..12].copy_from_slice(&a.0[12..16]);
    out[12..16].copy_from_slice(&b.0[12..16]);
    Block128(out)
}

#[inline]
fn mix4_portable(s: &mut [Block128; 4]) {
    let tmp = unpacklo32(s[0], s[1]);
    s[0] = unpackhi32(s[0], s[1]);
    s[1] = unpacklo32(s[2], s[3]);
    s[2] = unpackhi32(s[2], s[3]);
    s[3] = unpacklo32(s[0], s[2]);
    s[0] = unpackhi32(s[0], s[2]);
    s[2] = unpackhi32(s[1], tmp);
    s[1] = unpacklo32(s[1], tmp);
}

pub fn haraka256_portable(input: &[u8; 32]) -> [u8; 32] {
    let mut s0 = Block128(input[0..16].try_into().unwrap());
    let mut s1 = Block128(input[16..32].try_into().unwrap());
    let in0 = s0;
    let in1 = s1;

    for r in 0..5 {
        let base = r * 4;
        s0 = aesenc_portable(s0, HARAKA_RC[base]);
        s1 = aesenc_portable(s1, HARAKA_RC[base + 1]);
        s0 = aesenc_portable(s0, HARAKA_RC[base + 2]);
        s1 = aesenc_portable(s1, HARAKA_RC[base + 3]);
        mix2_portable(&mut s0, &mut s1);
    }

    s0 = s0.xor(in0);
    s1 = s1.xor(in1);

    let mut out = [0u8; 32];
    out[0..16].copy_from_slice(&s0.0);
    out[16..32].copy_from_slice(&s1.0);
    out
}

pub fn haraka512_keyed_portable(input: &State64, rc: &[Block128]) -> [u8; 32] {
    let mut s = input.0;

    for r in 0..5 {
        let base = r * 8;
        for j in 0..2 {
            let rci = base + j * 4;
            s[0] = aesenc_portable(s[0], rc[rci]);
            s[1] = aesenc_portable(s[1], rc[rci + 1]);
            s[2] = aesenc_portable(s[2], rc[rci + 2]);
            s[3] = aesenc_portable(s[3], rc[rci + 3]);
        }
        mix4_portable(&mut s);
    }

    for i in 0..4 {
        s[i] = s[i].xor(input.0[i]);
    }

    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&s[0].0[8..16]);
    out[8..16].copy_from_slice(&s[1].0[8..16]);
    out[16..24].copy_from_slice(&s[2].0[0..8]);
    out[24..32].copy_from_slice(&s[3].0[0..8]);
    out
}

#[inline]
pub fn haraka512_portable(input: &State64) -> [u8; 32] {
    haraka512_keyed_portable(input, &HARAKA_RC)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod hw {
    use super::{Block128, HARAKA_RC};
    use crate::simd::{Native, Simd};

    #[inline(always)]
    unsafe fn haraka256_core<S: Simd>(input: &[u8; 32]) -> [u8; 32] { unsafe {
        let in0 = S::load(&Block128(input[0..16].try_into().unwrap()));
        let in1 = S::load(&Block128(input[16..32].try_into().unwrap()));
        let (mut s0, mut s1) = (in0, in1);
        for r in 0..5 {
            let rc = HARAKA_RC.as_ptr().add(r * 4);
            s0 = S::aesenc(s0, S::load(rc));
            s1 = S::aesenc(s1, S::load(rc.add(1)));
            s0 = S::aesenc(s0, S::load(rc.add(2)));
            s1 = S::aesenc(s1, S::load(rc.add(3)));
            (s0, s1) = (S::unpacklo32(s0, s1), S::unpackhi32(s0, s1));
        }
        let mut out = [Block128::default(); 2];
        S::store(&mut out[0], S::xor(s0, in0));
        S::store(&mut out[1], S::xor(s1, in1));
        core::mem::transmute(out)
    }}

    /// `rc` must point to at least 40 round keys.
    #[inline(always)]
    pub(crate) unsafe fn haraka512_core<S: Simd>(input: [S::V; 4], rc: *const Block128) -> [u8; 32] { unsafe {
        let [mut s0, mut s1, mut s2, mut s3] = input;
        for r in 0..5 {
            let k = rc.add(r * 8);
            s0 = S::aesenc(s0, S::load(k));
            s1 = S::aesenc(s1, S::load(k.add(1)));
            s2 = S::aesenc(s2, S::load(k.add(2)));
            s3 = S::aesenc(s3, S::load(k.add(3)));
            s0 = S::aesenc(s0, S::load(k.add(4)));
            s1 = S::aesenc(s1, S::load(k.add(5)));
            s2 = S::aesenc(s2, S::load(k.add(6)));
            s3 = S::aesenc(s3, S::load(k.add(7)));

            let tmp = S::unpacklo32(s0, s1);
            s0 = S::unpackhi32(s0, s1);
            s1 = S::unpacklo32(s2, s3);
            s2 = S::unpackhi32(s2, s3);
            s3 = S::unpacklo32(s0, s2);
            s0 = S::unpackhi32(s0, s2);
            s2 = S::unpackhi32(s1, tmp);
            s1 = S::unpacklo32(s1, tmp);
        }
        let mut b = [Block128::default(); 4];
        S::store(&mut b[0], S::xor(s0, input[0]));
        S::store(&mut b[1], S::xor(s1, input[1]));
        S::store(&mut b[2], S::xor(s2, input[2]));
        S::store(&mut b[3], S::xor(s3, input[3]));

        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&b[0].0[8..16]);
        out[8..16].copy_from_slice(&b[1].0[8..16]);
        out[16..24].copy_from_slice(&b[2].0[0..8]);
        out[24..32].copy_from_slice(&b[3].0[0..8]);
        out
    }}

    /// Computes only the top 64 bits (out[24..32]), skipping dead lanes in round 5.
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) unsafe fn haraka512_core_top64<S: Simd>(input: [S::V; 4], rc: *const Block128) -> u64 { unsafe {
        let [mut s0, mut s1, mut s2, mut s3] = input;
        for r in 0..3 {
            let k = rc.add(r * 8);
            s0 = S::aesenc(s0, S::load(k));
            s1 = S::aesenc(s1, S::load(k.add(1)));
            s2 = S::aesenc(s2, S::load(k.add(2)));
            s3 = S::aesenc(s3, S::load(k.add(3)));
            s0 = S::aesenc(s0, S::load(k.add(4)));
            s1 = S::aesenc(s1, S::load(k.add(5)));
            s2 = S::aesenc(s2, S::load(k.add(6)));
            s3 = S::aesenc(s3, S::load(k.add(7)));

            let tmp = S::unpacklo32(s0, s1);
            s0 = S::unpackhi32(s0, s1);
            s1 = S::unpacklo32(s2, s3);
            s2 = S::unpackhi32(s2, s3);
            s3 = S::unpacklo32(s0, s2);
            s0 = S::unpackhi32(s0, s2);
            s2 = S::unpackhi32(s1, tmp);
            s1 = S::unpacklo32(s1, tmp);
        }
        let k3 = rc.add(24);
        s0 = S::aesenc(s0, S::load(k3));
        s1 = S::aesenc(s1, S::load(k3.add(1)));
        s2 = S::aesenc(s2, S::load(k3.add(2)));
        s3 = S::aesenc(s3, S::load(k3.add(3)));
        s0 = S::aesenc(s0, S::load(k3.add(4)));
        s1 = S::aesenc(s1, S::load(k3.add(5)));
        s2 = S::aesenc(s2, S::load(k3.add(6)));
        s3 = S::aesenc(s3, S::load(k3.add(7)));
        let tmp = S::unpacklo32(s0, s1);
        let hi01 = S::unpackhi32(s0, s1);
        let lo23 = S::unpacklo32(s2, s3);
        let hi23 = S::unpackhi32(s2, s3);
        s0 = S::unpackhi32(hi01, hi23);
        s2 = S::unpackhi32(lo23, tmp);

        let k4 = rc.add(32);
        s0 = S::aesenc(s0, S::load(k4));
        s2 = S::aesenc(s2, S::load(k4.add(2)));
        s0 = S::aesenc(s0, S::load(k4.add(4)));
        s2 = S::aesenc(s2, S::load(k4.add(6)));
        S::low(S::xor(S::unpackhi32(s0, s2), input[3]))
    }}
    /// 2-lane interleaved top64 Haraka512 (hides 4-cycle aesenc latency, especially in round 5).
    #[inline(always)]
    pub(crate) unsafe fn haraka512_core_top64_2<S: Simd>(
        in_a: [S::V; 4],
        rc_a: *const Block128,
        in_b: [S::V; 4],
        rc_b: *const Block128,
    ) -> [u64; 2] { unsafe {
        let [mut s0a, mut s1a, mut s2a, mut s3a] = in_a;
        let [mut s0b, mut s1b, mut s2b, mut s3b] = in_b;
        for r in 0..3 {
            let ka = rc_a.add(r * 8);
            let kb = rc_b.add(r * 8);
            s0a = S::aesenc(s0a, S::load(ka));
            s1a = S::aesenc(s1a, S::load(ka.add(1)));
            s2a = S::aesenc(s2a, S::load(ka.add(2)));
            s3a = S::aesenc(s3a, S::load(ka.add(3)));
            s0b = S::aesenc(s0b, S::load(kb));
            s1b = S::aesenc(s1b, S::load(kb.add(1)));
            s2b = S::aesenc(s2b, S::load(kb.add(2)));
            s3b = S::aesenc(s3b, S::load(kb.add(3)));

            s0a = S::aesenc(s0a, S::load(ka.add(4)));
            s1a = S::aesenc(s1a, S::load(ka.add(5)));
            s2a = S::aesenc(s2a, S::load(ka.add(6)));
            s3a = S::aesenc(s3a, S::load(ka.add(7)));
            s0b = S::aesenc(s0b, S::load(kb.add(4)));
            s1b = S::aesenc(s1b, S::load(kb.add(5)));
            s2b = S::aesenc(s2b, S::load(kb.add(6)));
            s3b = S::aesenc(s3b, S::load(kb.add(7)));

            let tmpa = S::unpacklo32(s0a, s1a);
            s0a = S::unpackhi32(s0a, s1a);
            s1a = S::unpacklo32(s2a, s3a);
            s2a = S::unpackhi32(s2a, s3a);
            s3a = S::unpacklo32(s0a, s2a);
            s0a = S::unpackhi32(s0a, s2a);
            s2a = S::unpackhi32(s1a, tmpa);
            s1a = S::unpacklo32(s1a, tmpa);

            let tmpb = S::unpacklo32(s0b, s1b);
            s0b = S::unpackhi32(s0b, s1b);
            s1b = S::unpacklo32(s2b, s3b);
            s2b = S::unpackhi32(s2b, s3b);
            s3b = S::unpacklo32(s0b, s2b);
            s0b = S::unpackhi32(s0b, s2b);
            s2b = S::unpackhi32(s1b, tmpb);
            s1b = S::unpacklo32(s1b, tmpb);
        }
        let k3a = rc_a.add(24);
        let k3b = rc_b.add(24);
        s0a = S::aesenc(s0a, S::load(k3a));
        s1a = S::aesenc(s1a, S::load(k3a.add(1)));
        s2a = S::aesenc(s2a, S::load(k3a.add(2)));
        s3a = S::aesenc(s3a, S::load(k3a.add(3)));
        s0b = S::aesenc(s0b, S::load(k3b));
        s1b = S::aesenc(s1b, S::load(k3b.add(1)));
        s2b = S::aesenc(s2b, S::load(k3b.add(2)));
        s3b = S::aesenc(s3b, S::load(k3b.add(3)));

        s0a = S::aesenc(s0a, S::load(k3a.add(4)));
        s1a = S::aesenc(s1a, S::load(k3a.add(5)));
        s2a = S::aesenc(s2a, S::load(k3a.add(6)));
        s3a = S::aesenc(s3a, S::load(k3a.add(7)));
        s0b = S::aesenc(s0b, S::load(k3b.add(4)));
        s1b = S::aesenc(s1b, S::load(k3b.add(5)));
        s2b = S::aesenc(s2b, S::load(k3b.add(6)));
        s3b = S::aesenc(s3b, S::load(k3b.add(7)));

        let tmpa = S::unpacklo32(s0a, s1a);
        let hi01a = S::unpackhi32(s0a, s1a);
        let lo23a = S::unpacklo32(s2a, s3a);
        let hi23a = S::unpackhi32(s2a, s3a);
        s0a = S::unpackhi32(hi01a, hi23a);
        s2a = S::unpackhi32(lo23a, tmpa);

        let tmpb = S::unpacklo32(s0b, s1b);
        let hi01b = S::unpackhi32(s0b, s1b);
        let lo23b = S::unpacklo32(s2b, s3b);
        let hi23b = S::unpackhi32(s2b, s3b);
        s0b = S::unpackhi32(hi01b, hi23b);
        s2b = S::unpackhi32(lo23b, tmpb);

        let k4a = rc_a.add(32);
        let k4b = rc_b.add(32);
        s0a = S::aesenc(s0a, S::load(k4a));
        s2a = S::aesenc(s2a, S::load(k4a.add(2)));
        s0b = S::aesenc(s0b, S::load(k4b));
        s2b = S::aesenc(s2b, S::load(k4b.add(2)));
        s0a = S::aesenc(s0a, S::load(k4a.add(4)));
        s2a = S::aesenc(s2a, S::load(k4a.add(6)));
        s0b = S::aesenc(s0b, S::load(k4b.add(4)));
        s2b = S::aesenc(s2b, S::load(k4b.add(6)));
        [
            S::low(S::xor(S::unpackhi32(s0a, s2a), in_a[3])),
            S::low(S::xor(S::unpackhi32(s0b, s2b), in_b[3])),
        ]
    }}
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "aes"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "aes"))]
    pub(super) unsafe fn haraka256(input: &[u8; 32]) -> [u8; 32] { unsafe {
        haraka256_core::<Native>(input)
    }}

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn haraka512_keyed(input: &[Block128; 4], rc: &[Block128]) -> [u8; 32] { unsafe {
        assert!(rc.len() >= 40);
        let v = [
            Native::load(&input[0]),
            Native::load(&input[1]),
            Native::load(&input[2]),
            Native::load(&input[3]),
        ];
        haraka512_core::<Native>(v, rc.as_ptr())
    }}
}

#[inline]
pub fn haraka256(input: &[u8; 32]) -> [u8; 32] {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if crate::simd::available() {
        return unsafe { hw::haraka256(input) };
    }
    haraka256_portable(input)
}

#[inline]
pub fn haraka512_keyed(input: &State64, rc: &[Block128]) -> [u8; 32] {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if crate::simd::available() {
        return unsafe { hw::haraka512_keyed(&input.0, rc) };
    }
    haraka512_keyed_portable(input, rc)
}

#[inline]
pub fn haraka512(input: &State64) -> [u8; 32] {
    haraka512_keyed(input, &HARAKA_RC)
}
