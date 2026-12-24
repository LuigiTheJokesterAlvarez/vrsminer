pub mod clhash;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod haraka;
pub mod verushash;
mod blake2b;
mod simd;

pub use verushash::{hash2b2, hash2b3};

#[cfg(test)]
mod tests {
    use super::*;

    fn to_reversed_hex(bytes: &[u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for &b in bytes.iter().rev() {
            use std::fmt::Write;
            let _ = write!(&mut s, "{:02x}", b);
        }
        s
    }

    fn header_with_version(version: u32) -> Vec<u8> {
        let mut buf = vec![0u8; 320];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((i * 17 + 3) & 0xff) as u8;
        }
        buf[143..147].copy_from_slice(&version.to_le_bytes());
        buf[148] = 0;
        buf
    }

    #[test]
    fn portable_and_native_backends_agree_across_versions() {
        for sol_ver in [4u32, 8u32, 9u32, 10u32] {
            for len in [0usize, 13, 32, 63, 147, 180] {
                let mut buf = vec![0u8; len];
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = ((i * 37 + 11) & 0xff) as u8;
                }
                if buf.len() >= 147 {
                    buf[143..147].copy_from_slice(&sol_ver.to_le_bytes());
                }
                if buf.len() >= 149 {
                    buf[148] = 0;
                }

                let h_native = hash2b2(&buf);
                let h_port = verushash::hash2b2_portable(&buf);
                assert_eq!(h_native, h_port, "mismatch for sol_ver={sol_ver} len={len}");

                let h3_native = hash2b3(&buf);
                let h3_port = verushash::hash2b3_portable(&buf);
                assert_eq!(h3_native, h3_port, "v2.3 mismatch for len={len}");

                if buf.len() >= 147 && sol_ver >= 9 {
                    assert_eq!(h_native, h3_native);
                } else if buf.len() >= 147 && sol_ver < 9 {
                    assert_ne!(h_native, h3_native);
                }
            }
        }
    }

    #[test]
    fn clhash_all_switch_cases_match_portable() {
        for seed in 0u8..64 {
            let mut input = [0u8; 256];
            for (i, b) in input.iter_mut().enumerate() {
                *b = seed.wrapping_mul(17).wrapping_add(i as u8);
            }
            assert_eq!(
                verushash::hash2b2_with_version(&input, 4, true),
                verushash::hash2b2_with_version(&input, 4, false),
                "v2.2 backend mismatch at seed={seed}"
            );
            assert_eq!(
                verushash::hash2b2_with_version(&input, 9, true),
                verushash::hash2b2_with_version(&input, 9, false),
                "v2.3 backend mismatch at seed={seed}"
            );
        }
    }

    #[test]
    fn test_js_v2_2_vector() {
        let version4 = header_with_version(4);
        let hash2b2v4 = hash2b2(&version4);
        let hash2b3v4 = hash2b3(&version4);
        assert_ne!(hash2b2v4, hash2b3v4, "solution version 4 stays on VerusHash 2.2");
        assert_eq!(hash2b2v4, verushash::hash2b2_portable(&version4));
        assert_eq!(
            to_reversed_hex(&hash2b2v4),
            "e330fae848bd2d8e587c098e442d840d6c96ec7242e6b56a7cbad4c464efaf53"
        );
    }

    #[test]
    fn test_js_v2_3_and_pbaas_vectors() {
        let version8 = header_with_version(8);
        let version9 = header_with_version(9);

        let hash2b2v8 = hash2b2(&version8);
        let hash2b3v8 = hash2b3(&version8);
        assert_ne!(hash2b2v8, hash2b3v8, "solution version 8 stays on VerusHash 2.2");

        let hash2b2v9 = hash2b2(&version9);
        let hash2b3v9 = hash2b3(&version9);
        assert_eq!(hash2b2v9, hash2b3v9, "solution version 9 uses VerusHash 2.3");
        assert_eq!(hash2b2v9, verushash::hash2b2_portable(&version9));
        assert_eq!(
            to_reversed_hex(&hash2b2v9),
            "937804a6f3ec9d8d8db6f077db6cdedcc6dd72fce8273079f44117b23f323bfa"
        );

        let mut rejected = header_with_version(9);
        rejected[148] = 1;
        assert_eq!(
            hash2b2(&rejected),
            [0xffu8; 32],
            "unmatched merged-mining header is rejected"
        );

        let mut cleared = header_with_version(9);
        cleared[148] = 1;
        cleared[4..100].fill(0);
        cleared[104..140].fill(0);
        cleared[151..215].fill(0);
        let cleared2b2 = hash2b2(&cleared);
        let cleared2b3 = hash2b3(&cleared);
        assert_eq!(cleared2b2, cleared2b3, "pre-cleared version 9 header uses VerusHash 2.3");
        assert_ne!(cleared2b2, [0xffu8; 32], "pre-cleared version 9 header is hashed");
    }

    #[test]
    fn prepared_job_matches_full_hash() {
        for sol_ver in [4u32, 9u32] {
            let mut template = [0u8; 1487];
            for (i, b) in template.iter_mut().enumerate() {
                *b = ((i * 29 + 5) & 0xff) as u8;
            }
            template[140..143].copy_from_slice(&[0xfd, 0x40, 0x05]);
            template[143..147].copy_from_slice(&sol_ver.to_le_bytes());
            template[148] = 0;

            let job = verushash::PreparedJob::new(&template);
            let mut scratch = verushash::JobScratch::from_job(&job);
            for n in 0u64..8 {
                template[1479..1487].copy_from_slice(&n.to_le_bytes());
                let tail: [u8; 15] = template[1472..1487].try_into().unwrap();
                assert_eq!(job.hash_tail15(&tail, &mut scratch), hash2b2(&template));
                const L: usize = verushash::LANES;
                let tails: [[u8; 15]; L] = std::array::from_fn(|i| {
                    let mut t = tail;
                    t[0] ^= (i as u8).wrapping_mul(0xa5);
                    t
                });
                let expected = tails.map(|t| {
                    let mut full = template;
                    full[1472..].copy_from_slice(&t);
                    hash2b2(&full)
                });
                let mut lanes: [_; L] = std::array::from_fn(|_| verushash::JobScratch::from_job(&job));
                for _ in 0..2 {
                    assert_eq!(job.hash_tails(&tails, &mut lanes), expected);
                }
            }
        }
    }

    fn hex_to_bytes(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn variants(src: &[u8]) -> [(&'static str, Vec<u8>); 4] {
        let rev_all: Vec<u8> = src.iter().copied().rev().collect();
        let rev_words: Vec<u8> = src.chunks_exact(4).rev().flatten().copied().collect();
        let swap_each_word: Vec<u8> = src.chunks_exact(4).flat_map(|c| c.iter().copied().rev()).collect();
        [
            ("raw", src.to_vec()),
            ("rev32", rev_all),
            ("rev_words", rev_words),
            ("swap_u32", swap_each_word),
        ]
    }

    #[test]
    #[ignore = "exploratory probe: no preheader layout matches the captured solution yet"]
    fn luckpool_preheader_probe() {
        let prev = hex_to_bytes("0804387e1346ee53f014588e3951f0348f40ba1f5f705ed55d8c626b340d5236");
        let merkle = hex_to_bytes("46cf6666da9cdc16fb4330172bf598e59d178e588f20cc0033fddfd92be4ada1");
        let sapling = hex_to_bytes("e1c304527399b5aed218188952d2e9570eb761bf4794c3761280d24f9c3dcd67");
        let nbits = hex_to_bytes("3ed3401b");
        let xn1 = hex_to_bytes("5451a634");
        let sol = hex_to_bytes("09000000000304003c94657af97cdcfce8e29cf8f0270ee34e0d104cc097dbbc1ccc7fd0690230aaea85b382524b175d652558f282092e39ff50a0cc4c1802490d8ffc8f7641951e1af5b8015c64d39ab44c60ead8317f9f5a9b6c4caa36b592d9d7c14c1c15c665ab829c6b02a76702f000741ab2160e39b247ce127de43a8e038a909c5df5d6e33160d1b75509e1e95c4c96f93b6e46fa1bca4a2c9f436e7f9302e1220e93e02a3d3c85ee0993fede9d30f024557eb60de2a4f132ba6bc0a8ee39fe5328ddb8ca9460e0189e13b7d38b6a806dbe5c6564ead8717e8cc5320198b65f1c01");

        let mmr = &sol[8..72];
        let targets = [&sol[92..124], &sol[144..176], &sol[196..228]];

        let mut nonces = vec![("zero", vec![0u8; 32])];
        let mut n1 = vec![0u8; 32];
        n1[..4].copy_from_slice(&xn1);
        nonces.push(("xn1_start", n1));
        let mut n2 = vec![0u8; 32];
        n2[28..32].copy_from_slice(&xn1);
        nonces.push(("xn1_end", n2));

        let mut pre = [0u8; 196];
        for (pn, pv) in variants(&prev) {
            pre[0..32].copy_from_slice(&pv);
            for (mn, mv) in variants(&merkle) {
                pre[32..64].copy_from_slice(&mv);
                for (sn, sv) in variants(&sapling) {
                    pre[64..96].copy_from_slice(&sv);
                    for (nn, nv) in &nonces {
                        pre[96..128].copy_from_slice(nv);
                        for (bn, bv) in [
                            ("raw", nbits.clone()),
                            ("rev", nbits.iter().copied().rev().collect()),
                        ] {
                            pre[128..132].copy_from_slice(&bv);
                            for (rn, rv) in [
                                ("raw", mmr.to_vec()),
                                ("swap_each", [&mmr[..32].iter().copied().rev().collect::<Vec<_>>()[..], &mmr[32..].iter().copied().rev().collect::<Vec<_>>()[..]].concat()),
                            ] {
                                pre[132..196].copy_from_slice(&rv);
                                let h = blake2b::blake2b_verus_personal(&pre);
                                for (ti, t) in targets.iter().enumerate() {
                                    if &h[..] == *t {
                                        println!("MATCH! target={ti} prev={pn} merkle={mn} sapling={sn} nonce={nn} nbits={bn} mmr={rn}");
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        panic!("no variant matched");
    }
    #[test]
    fn bisect_haraka_and_v2() {
        let mut in64 = [0u8; 64];
        for i in 0..64 {
            in64[i] = i as u8;
        }
        let h256 = haraka::haraka256(in64[0..32].try_into().unwrap());
        let tv256: [u8; 32] = [
            0x80, 0x27, 0xcc, 0xb8, 0x79, 0x49, 0x77, 0x4b,
            0x78, 0xd0, 0x54, 0x5f, 0xb7, 0x2b, 0xf7, 0x0c,
            0x69, 0x5c, 0x2a, 0x09, 0x23, 0xcb, 0xd4, 0x7b,
            0xba, 0x11, 0x59, 0xef, 0xbf, 0x2b, 0x2c, 0x1c,
        ];
        assert_eq!(h256, tv256, "haraka256 mismatch");

        let h512 = haraka::haraka512(&haraka::State64::from_bytes(&in64));
        let tv512: [u8; 32] = [
            0xbe, 0x7f, 0x72, 0x3b, 0x4e, 0x80, 0xa9, 0x98,
            0x13, 0xb2, 0x92, 0x28, 0x7f, 0x30, 0x6f, 0x62,
            0x5a, 0x6d, 0x57, 0x33, 0x1c, 0xae, 0x5f, 0x34,
            0xdd, 0x92, 0x77, 0xb0, 0x94, 0x5b, 0xe2, 0xaa,
        ];
        assert_eq!(h512, tv512, "haraka512 mismatch");

        let sample = b"Test1234Test1234Test1234Test1234Test1234Test1234Test1234Test1234Test1234Test1234Test1234Test1234";
        let mut state = [0u8; 32];
        let mut buf = haraka::State64::default();
        for chunk in sample.chunks(32) {
            buf.0[0].0.copy_from_slice(&state[0..16]);
            buf.0[1].0.copy_from_slice(&state[16..32]);
            buf.0[2].0.copy_from_slice(&chunk[0..16]);
            buf.0[3].0.copy_from_slice(&chunk[16..32]);
            state = haraka::haraka512(&buf);
        }
        assert_eq!(
            to_reversed_hex(&state),
            "55cec43b110570481f6d565c3a8bb6ed174956494aeebf4c264283791dbd3ded",
            "VerusHash2 mismatch"
        );
        println!("haraka256, haraka512, and VerusHash2 ALL PASSED!");
    }

    #[test]
    fn hardware_backend_is_active() {
        assert!(crate::simd::available());
    }
}
