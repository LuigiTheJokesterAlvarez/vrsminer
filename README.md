# VRS

Standalone Rust implementation of **VerusHash 2.2 and 2.3** with a hardware-accelerated CPU engine, a tuned **Vulkan 1.1 GPU compute backend**, and a zero-SDK Stratum miner (**`vrsminer`**).

- **No Vulkan SDK required to build** — `ash` loads `vulkan-1.dll` / `libvulkan.so` at runtime and embeds the precompiled SPIR-V shader (`shaders/verushash.spv`).
- **Trustless GPU mining** — the GPU only proposes candidate nonces (top 64 bits `<=` target). Every candidate is re-hashed on the CPU from the full block template before submission.
- **Automatic self-test** — on startup, the GPU backend cross-checks both VerusHash 2.2 and 2.3 against the CPU implementation (including lane reuse and 32-bit nonce carries).

---

## Benchmarks

Measured on **VerusHash 2.3** (`--version 2.3`):

| Setup | Sustained Avg | 1s Peak Tick | Notes |
|---|---|---|---|
| **AMD Radeon RX 580 2048SP** (`gfx803`, GPU only) | **6.12 MH/s** | **9.66 MH/s** | Default settings (`lanes=163840`, `wg=256`, `recompute`, `fast`, `mul`) |
| **8 CPU cores** (CPU only) | **13.80 MH/s**| `--threads 8` |
| **RX 580 2048SP + 8 CPU cores** (combined) | **17.75 MH/s** | **21.35 MH/s** | `--gpu --threads 8 --gpu-lanes 131072` (GPU peak tick **9.74 MH/s**) (Currently unchecked in the last commit, this is from the before-last commit) |

Kernel statistics reported on RX 580 2048SP via `VK_KHR_pipeline_executable_properties`:
`VGPR=80`, `SGPR=58`, `LDS=21152 B`, `scratch=0 B` (**3 waves/SIMD**, zero register spills).

*(Default GPU parameters are tuned for Polaris `gfx803`. On RDNA, NVIDIA, or Intel GPUs, run `--gpu-tune` to find the best settings for your card.)*

---

## Quick Start

### Build

```bash
# Default build (CPU + Vulkan GPU)
cargo build --release

# CPU-only build (zero external dependencies)
cargo build --release --no-default-features
```

### Windows (PowerShell)

Requires an up-to-date GPU driver with Vulkan support (no SDK needed).

```powershell
# 1. List detected Vulkan GPUs
.\target\release\vrsminer.exe --gpu-list

# 2. Verify GPU output matches CPU bit-for-bit
cargo run --release --example gpu_test

# 3. (Optional) Tune GPU settings for your card
.\target\release\vrsminer.exe --gpu-tune --version 2.3

# 4. Run a 60s CPU + GPU benchmark
.\target\release\vrsminer.exe --gpu --threads 8 --version 2.3 --seconds 60

# 5. Mine to a pool
.\target\release\vrsminer.exe --gpu --threads 8 --pool stratum+tcp://HOST:PORT --user WALLET.worker
```

### Linux

```bash
./target/release/vrsminer --gpu-list
cargo run --release --example gpu_test
./target/release/vrsminer --gpu --pool stratum+tcp://HOST:PORT --user WALLET.worker
```

*(Note: this zero-dependency Stratum client supports `stratum+tcp://`; TLS/SSL is not built in.)*

---

## CLI Options

### General & Mining

| Option | Short | Description | Default |
|---|---|---|---|
| `--threads N` | `-t` | CPU mining threads (`0` = GPU only) | logical CPU count |
| `--version 2.2\|2.3` | | VerusHash version for benchmarks/tuning | `2.3` |
| `--bits HEX` | | Compact target (`nBits`) for benchmarks | `1e00ffff` |
| `--seconds N` | `-s` | Benchmark duration | `10` |
| `--pool URL` | `-o` | Stratum pool (`stratum+tcp://HOST:PORT`) | benchmark mode |
| `--user ADDR.worker` | `-u` | Wallet address and worker name | *(required for pool)* |
| `--pass PASS` | `-p` | Pool password | `x` |

### GPU (Vulkan)

| Option | Description | Default |
|---|---|---|
| `--gpu` | Enable Vulkan GPU mining alongside CPU threads | off |
| `--gpu-list` | Print detected Vulkan devices and exit | — |
| `--gpu-device N` | Select Vulkan device index | first discrete GPU |
| `--gpu-tune` | Benchmark configs for your GPU (after CPU self-test) | — |
| `--gpu-lanes N` | Concurrent GPU lanes (**2.5 KiB VRAM/lane**) | `163840` |
| `--gpu-workgroup N` | Compute workgroup size | `256` |
| `--gpu-clmul mul\|shift` | Carry-less multiply implementation | `mul` |
| `--gpu-squares cache\|recompute` | Cache or recompute input block products (`p0`/`p2`) | `recompute` |
| `--gpu-rem fast\|loop` | Float-assisted 64-by-32 remainder vs integer loop | `fast` |

---

## Architecture

### CPU Engine
- **Automatic SIMD dispatch** on `x86_64` (`AES-NI`, `PCLMULQDQ`, `SSSE3`, inline `idiv` remainder) and `aarch64` (`AES`, `PMULL`, `NEON`), with a portable fallback.
- **`PreparedJob`** precomputes the 46-block Haraka512 midstate and 8,832-byte (552-block) CLHash key once per job.
- **2-lane interleaved CLHash** (`LANES = 2`) with dirty-slot tracking (restores only the 64 modified blocks per hash instead of copying 8.8 KiB).
- **PBaaS merged-mining validation** via pure-Rust BLAKE2b-256 with `"VerusDefaultHash"` personalization (solution versions `>= 9` route to VerusHash 2.3; versions `< 9` stay on 2.2).

### Vulkan GPU Backend (`src/gpu.rs` & `shaders/verushash.comp`)
- **Copy-on-Write patch table (2.5 KiB/lane)** — instead of keeping a mutable 8.8 KiB key copy per lane in VRAM plus a dirty undo log, the unmodified 552-block job key lives in LDS (`SKEY[552]`, 8.625 KiB) when `workgroup >= 128`, and each lane only stores up to 64 mutations in a 128-slot generation-stamped open-addressed table (`ptag`: 512 B/lane, `pval`: 2,048 B/lane).
  - **3.5× less VRAM** per lane than full key copies.
  - **Zero undo loop** at the end of each hash.
  - **8.6 KiB single DMA upload** per new job (instead of copying the key `lanes` times over PCIe).
- **256-bit SoA bloom filter in LDS** — bank-conflict-free (`8 × 256` uints, 0 VGPRs) using a 3-hash Knuth 16-bit golden-ratio mask (`idx * 40503u`), cutting false-positive VRAM `ptag` reads to ~2.6% during the 32-step CLHash loop and ~12.9% during final Haraka512.
- **Slot reuse (`slot_meta`)** — `key_load_slot` returns the probed position/hit status packed into a single VGPR so `key_store_slot` skips re-probing `ptag` on writes.
- **Persistent batch loop + double-buffered async submits** — each dispatch loops `pc.iters` nonces per lane (amortizing LDS table loads and eliminating inter-dispatch drain barriers), while two command-buffer/fence/result slots overlap GPU execution with CPU verification. Result headers are zeroed directly from the CPU.
- **Compute & register optimizations**:
  - Lean 2-arm CLHash tuned to stay at **80 VGPRs** on Polaris (3 waves/SIMD).
  - Uniform `cl(p1)` and `cl(p3)` precomputed once per workgroup into shared memory; `t` and `r` reconstructed from `(nlo, nhi)` and push constants.
  - Scalar `clmul16` keeping operands `< 2^16` (friendly to full-rate 24-bit multiplies on AMD GCN/RDNA).
  - Float-assisted `rem64` reusing `1.0 / float(d)` for `n.y % d` (eliminates software integer modulus).
  - Single merged `aes_quad` across cases `0x10` / `0x14`.
  - Algebraic V2.3 simplification (`p0 ^ p1 ^ p2 ^ p3 == mid0 ^ mid1`) and dead-lane pruning (`aesenc_yw`, `aesenc_z`) + 4× key-load prefetch in final Haraka512.
- **Built-in pipeline stats** — prints driver-reported VGPRs, SGPRs, LDS bytes, and scratch spill bytes when `VK_KHR_pipeline_executable_properties` is available.

---

## Testing & Modifying the Shader

```bash
# Run unit & vector tests (VerusHash 2.2, 2.3, Haraka, PBaaS, PreparedJob)
cargo test --release

# Cross-check GPU against CPU across workgroup sizes, modes, and V2.2/V2.3
cargo run --release --example gpu_test

# CPU micro-benchmark and cross-backend digest check
cargo run --release --example bench
cargo run --release --example digest
```

To rebuild `shaders/verushash.spv` after editing `shaders/verushash.comp` (requires `glslangValidator` from the Vulkan SDK):

```bash
cd shaders
glslangValidator -V --target-env vulkan1.1 verushash.comp -o verushash.spv
```

---

## Project Layout

```text
├── shaders/
│   ├── verushash.comp      # Vulkan compute kernel (GLSL 450)
│   └── verushash.spv       # Precompiled SPIR-V (no SDK needed to build)
├── src/
│   ├── lib.rs              # Library root & test vectors
│   ├── verushash.rs        # State loop, PreparedJob, PBaaS clearing
│   ├── clhash.rs           # CLHash V2.2/V2.3 (SIMD + portable)
│   ├── haraka.rs           # Haraka256/Haraka512 (AES-NI/ARMv8 + portable)
│   ├── simd.rs             # x86_64 & aarch64 SIMD intrinsics layer
│   ├── blake2b.rs          # BLAKE2b-256 ("VerusDefaultHash")
│   ├── gpu.rs              # Vulkan runtime backend (ash)
│   └── bin/vrsminer/
│       ├── main.rs         # CLI, benchmark, pool orchestration
│       ├── gpu_worker.rs   # Pipelined GPU loop, batch auto-sizing, --gpu-tune
│       └── stratum.rs      # Stratum TCP client
└── examples/
    ├── gpu_test.rs         # GPU vs CPU verification
    ├── bench.rs            # CPU benchmark
    └── digest.rs           # Cross-backend fuzz digest
```

---

## License

Dual-licensed under **MIT** OR **Apache-2.0**.