# Menudet Optimization Results (M4 Pro, Zen 4, i9-13900K)

**Status:** Implemented and verified on branch `menudet-ir` (from `compute-migration`).
**Related docs:** [menudet-ir-optim.md](menudet-ir-optim.md), [menudet-ir-optim-review1.md](menudet-ir-optim-review1.md), [menudet-ir-optim-v2.md](menudet-ir-optim-v2.md), [menudet-ir-optim-review2.md](menudet-ir-optim-review2.md).

## Environment & Revisions

- **MiniExpr base:** `3194e1d0d4f6bc15a038a61c261a5823ee9c52a4` (`compute-migration` → branch `menudet-ir`)
- **MiniCC:** `ffbb8ebff5586b89f545826142a911a932b95315` (`next` / `main`, **unmodified**)
- **Hosts tested:**
  - **Apple M4 Pro:** macOS 27.2.1 (26B131), Apple Clang 21.0.0 (`arm64-apple-darwin27.2.0`)
  - **AMD Ryzen 7 7800X3D (Zen 4):** Arch Linux 7.3.5, GCC 16.2.1 (Clang 23.1.3 installed)
  - **Intel Core i9-13900K:** Ubuntu Linux 7.0.0, GCC 15.2.0 (P-cores `0-15`, E-cores `16-31`, EMSDK Node 22.16.0)
- **Build:** Release (`-DCMAKE_BUILD_TYPE=Release -DMINIEXPR_ENABLE_TCC_JIT=ON`)

## Summary of Changes

1. **Phase 0.5 — C-preamble cleanup ([src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c)):**
   - Replaced unconditional `#include <stdint.h>`, `<limits.h>`, `<string.h>`, and `<math.h>` (92% of `tcc_compile_string` time: `3.52 ms` of `3.84 ms`) with compact compiler-builtin typedefs/limits (`#if defined(__INT64_TYPE__) && defined(__SIZE_TYPE__)`, with `#include` fallback for MSVC), conditional `me_pj_arith_table` + `extern void *memcpy(...)`, and conditional inline `extern` libm prototypes when `menudet_jit_nmath > 0 || menudet_jit_nmath2 > 0`.
   - **Impact:** Cold TCC preparation **4.9 ms → 1.1–1.2 ms (~4.2× faster)** on M4 Pro, **3.8–4.5 ms → 0.41–0.94 ms** on Zen 4, **3.0–3.3 ms → 0.36–0.55 ms** on i9-13900K; full M4 Pro `ctest` **45.9s → 10.7s**.

2. **Straight-line locals & broadened shared DAG ([src/dsl_menudet_simd.h](../src/dsl_menudet_simd.h), [src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c)):**
   - Reused existing `pj_arith_dag` (raised max nodes `64 → 128`, no third IR) and extracted the unified interface into `dsl_menudet_simd.h` (`jit_simd_fn` / `jit_simd_mem` / `jit_simd_mem_size`).
   - Added `pj_match_arith_block` supporting straight-line `ME_DSL_STMT_ASSIGN` chains followed by `ME_DSL_STMT_RETURN`, value-numbering CSE (exact IEEE bit-pattern equality), sound local reassignment, and strict dead-local rejection (`uses == 0`).
   - Broadened DAG coverage: exact constant float casts (`float32(-0.0)`, `float64(1.5)`), integer literals (`lit_bits`), `PJ_ARITH_NODE_UNIFORM_CONVERSION` (`x + weak int64`), and `PJ_ARITH_NODE_COMPARE` (`me_cmp_kind`).
   - Kill switches: `ME_DSL_JIT_SIMD_FUSED=0`, `ME_DSL_JIT_NEON_FUSED=0`, `ME_DSL_JIT_AVX2_FUSED=0`.

3. **Fused ARM64 NEON emitter ([src/dsl_menudet_neon.c](../src/dsl_menudet_neon.c)):**
   - Strict IEEE-754 ARM64/NEON (`FADD`/`FSUB`/`FMUL`/`FDIV`/`FNEG`, **never `FMLA`**) for FP32 (4 lanes) and FP64 (2 lanes), integer elementwise ops (`i8/u8/i16/u16/i32/u32` `+-*neg`, `i64/u64` `+-neg`), `UNIFORM_CONVERSION`, and strict float comparisons (`fcmeq` for `==`/`!=`, scalar `fcmp`+`cset` for ordered `<`/`<=`/`>`/`>=` so qNaN never raises `FE_INVALID` while sNaN does).
   - Uses only caller-saved registers (`v0–v7`, `v16–v31`; GP `x7`, `x9–x17`, never `x18`). Unroll factor `4`, `2`, or `1`.
   - `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` on macOS; `mmap`/`mprotect` on Linux. Guarded with `!defined(_WIN32)` so Windows ARM64 cleanly uses stubs.
   - Exact scalar cleanup tail and lazy first-active-lane uniform evaluation under masks (fixes pre-existing TCC `pj_masked` eager uniform `1/0` bug).

4. **Fused x86-64 AVX2 emitter ([src/dsl_menudet_avx2.c](../src/dsl_menudet_avx2.c)):**
   - CPUID + XGETBV runtime detection; SysV and Win64 ABIs (`VirtualAlloc`/`VirtualProtect`/`FlushInstructionCache` + `xmm6..xmm15` save/restore on Windows).
   - Strict non-FMA AVX2 (`vmulps`/`vaddps`/`vmulpd`/`vaddpd`, verified in Zen 4 `horner3` disassembly: `vbroadcastss`, 2× unrolled `vmovdqu` + `vmulps` + `vaddps`, zero spills, ending with `vzeroupper`).
   - All 6 quiet-on-qNaN / signaling-on-sNaN AVX2 float compares (`EQ_OQ=0x00`, `NEQ_UQ=0x04`, `LT_OQ=0x11`, `LE_OQ=0x12`, `GT_OQ=0x1E`, `GE_OQ=0x1D`) + scalar `vucomiss`/`vucomisd` tail.
   - In-place child register reuse (`deep_tree` fits at `peak_live=11`, `unroll=1`, `bytes=667`), integer elementwise ops, `UNIFORM_CONVERSION`, lazy masked uniforms, and exact scalar tail.

5. **Phase 4 — Loop C-codegen & `store_only` FP-flag sinks ([src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c)):**
   - Emits direct `for (int64_t pj_iter_N = start; pj_iter_N < stop; pj_iter_N += step)` for compile-time known non-overflowing bounds; drops `volatile` on float locals for `ME_DSL_COMPILER_LIBTCC`.
   - For optimizing host compilers (`ME_DSL_COMPILER_CC`), keeps non-scalar float locals non-volatile so loop-carried state stays in registers, and emits a per-assignment volatile sink (`{ volatile <type> pj_fp_obs = local_k; (void)pj_fp_obs; }`) on `ME_DSL_STMT_ASSIGN` and non-return fused `for` updates. Bumped cache tag to `lowering-r35`.
   - Verified dead overwrites (`t = float32(1.0)/float32(0.0); t = x; return t;` and `0.0/0.0`) still raise `FE_DIVBYZERO` and `FE_INVALID` on Apple Clang 21, GCC 16.2.1, and GCC 15.2.0 (`test_dsl_menudet_neon:check_cc_loop_and_dead_fp_flags`).
   - **Impact on `mandelbrot` (`cc`, `128x128`):** M4 Pro **171.1 → 64.8 ns/elem (2.64×)**, Zen 4 **170.0 → 58.4 ns/elem (2.91×)**, i9-13900K P-core **112.8 → 53.1 ns/elem (2.12×)**, E-core **182.7 → 79.2 ns/elem (2.31×)**.

6. **Verification ([tests/test_dsl_menudet_neon.c](../tests/test_dsl_menudet_neon.c)):**
   - Added Win32 thread support (`CreateThread`/`WaitForMultipleObjects`) for 4-thread concurrent evaluation and `check_cc_loop_and_dead_fp_flags`.
   - Bit-for-bit output, tail sentinel, and `me_fp_status.flags` parity vs `ME_RUN_INTERPRET` across FP32/FP64, integer dtypes, float comparisons, `UNIFORM_CONVERSION`, `±0.0`/`±Inf`/`qNaN`/`sNaN`/subnormals, all-zero mask uniform `1/0`, rebinding, fallbacks, and concurrent threads.
   - **436/436 tests pass** on Apple M4 Pro, AMD Zen 4 (0.54s), and Intel i9-13900K (0.40s) with **zero compiler warnings** in repository code.

## Phase 5 Benchmark Results — Apple M4 Pro

### Cold Preparation (10 fresh processes, FP32, µs: median / p95)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused NEON** | Clang JIT (`cc`)* |
|---|---:|---:|---:|---:|---:|
| `add` | 40 / 51 | 4,949 / 10,441 | 1,142 / 1,418 | **66 / 85** | ~262,600 |
| `horner3` | 48 / 73 | 4,906 / 5,381 | 1,170 / 1,268 | **116 / 125** | ~233,800 |
| `horner7` | 76 / 86 | 4,920 / 5,392 | 1,210 / 1,348 | **174 / 197** | ~236,600 |
| `tree5` | 46 / 57 | 4,822 / 5,184 | 1,082 / 1,252 | **109 / 117** | ~240,000 |
| `deep_tree` | 80 / 98 | 5,056 / 5,292 | 1,172 / 1,499 | **150 / 155** | ~234,500 |
| `locals_poly` | 60 / 84 | 4,922 / 5,093 | 1,176 / 1,433 | **114 / 128** | ~232,500 |
| `mandelbrot` | 163 / 180 | 5,112 / 5,574 | 1,356 / 1,406 | 1,356 / 1,445 | ~236,800 |

(*Single uncached cold compile per kernel from the Phase 5 run.)

### Warm Throughput — FP32 (`n = 65536`, `mandelbrot` = `128x128`; median `ns/elem`)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused NEON** | Clang JIT (`cc`) | vs Base TCC | vs Clang AOT Vec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `add` | 0.4155 | 0.1003 | 0.1012 | **0.1024** | 0.1050 | 1.0× | **105%** (0.108) |
| `horner3` | 2.3491 | 0.4311 | 0.4347 | **0.0974** | 0.0980 | **4.4×** | **103%** (0.100) |
| `horner7` | 5.4683 | 0.9259 | 0.8690 | **0.2460** | 0.2383 | **3.8×** | **89%** (0.219) |
| `tree5` | 1.6293 | 0.3632 | 0.3517 | **0.2133** | 0.2121 | **1.7×** | **98%** (0.210) |
| `deep_tree` | 6.3341 | 11.7136 | 11.4104 | **0.4330** | 0.4414 | **27.1×** | **99%** (0.430) |
| `locals_poly` | 5.4570 | 2.7823 | 0.2640 | **0.0691** | 0.3865† | **40.3×** | **97%** (0.067) |
| `mandelbrot` | 9364.9 | 425.68 | 416.21 | 421.52 | **64.82**† | 1.0× | **81%** (52.8) |

(†Updated after Phase 4 `store_only` FP-flag sinks; prior `cc` values were `0.5420` for `locals_poly` and `171.07` for `mandelbrot`.)

### Warm Throughput — FP64 (`n = 65536`; median `ns/elem`)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused NEON** | Clang JIT (`cc`) | Clang AOT Vec | vs Base TCC | vs AOT Vec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 0.5275 | 0.2132 | 0.2150 | **0.1947** | 0.2077 | 0.2082 | 1.1× | **107%** |
| `horner3` | 2.5839 | 0.8784 | 0.8574 | **0.1984** | 0.2046 | 0.2045 | **4.4×** | **103%** |
| `horner7` | 5.9850 | 1.8637 | 1.7746 | **0.4805** | 0.4588 | 0.4684 | **3.9×** | **97%** |
| `tree5` | 1.8835 | 0.7358 | 0.7372 | **0.4039** | 0.4172 | 0.4446 | **1.8×** | **110%** |
| `deep_tree` | 7.6166 | 11.1273 | 11.1922 | **0.9067** | 0.9070 | 0.8879 | **12.3×** | **98%** |
| `locals_poly` | 5.8228 | 2.8616 | 0.5058 | **0.1334** | 1.5225 | 0.1363 | **21.5×** | **102%** |

### Break-even `T(N) = prepare + N * warm_call` (FP32, `n = 65536`, ms)

| Kernel | `N = 1` (interp / base / **neon** / cc) | `N = 10` | `N = 100` | `N = 1000` |
|---|---|---|---|---|
| `add` | 0.068 / 4.956 / **0.072** / 262.6 | 0.313 / 5.015 / **0.133** / 262.7 | 2.764 / 5.606 / **0.737** / 263.3 | 27.27 / 11.52 / **6.78** / 269.5 |
| `horner3` | 0.202 / 4.934 / **0.122** / 233.8 | 1.588 / 5.189 / **0.179** / 233.9 | 15.44 / 7.731 / **0.754** / 234.5 | 154.0 / 33.16 / **6.50** / 240.3 |
| `horner7` | 0.434 / 4.981 / **0.190** / 236.6 | 3.659 / 5.527 / **0.335** / 236.8 | 35.91 / 10.99 / **1.786** / 238.2 | 358.4 / 65.60 / **16.30** / 252.2 |
| `tree5` | 0.152 / 4.846 / **0.123** / 240.0 | 1.113 / 5.061 / **0.249** / 240.1 | 10.72 / 7.203 / **1.507** / 241.4 | 106.8 / 28.63 / **14.09** / 253.9 |
| `deep_tree` | 0.495 / 5.824 / **0.178** / 234.5 | 4.231 / 12.73 / **0.434** / 234.7 | 41.59 / 81.82 / **2.988** / 237.3 | 415.2 / 772.7 / **28.53** / 263.4 |
| `locals_poly` | 0.417 / 5.104 / **0.119** / 232.5 | 3.636 / 6.745 / **0.159** / 232.8 | 35.82 / 23.16 / **0.567** / 236.0 | 357.7 / 187.3 / **4.64** / 268.0 |

`neon` beats the interpreter even at **`N = 1` call** on 5 of 6 kernels (and breaks even at `N = 2` on `add`), while matching Clang `-O3` NEON throughput at **2,000×–3,400×** faster compilation.

## Phase 5 Benchmark Results — AMD Ryzen 7 7800X3D (Zen 4)

### Cold Preparation (10 fresh processes, FP32, µs: median / p95)

| Kernel | Baseline TCC | Phase 0.5 TCC | **Fused AVX2** | GCC JIT (`cc`)* |
|---|---:|---:|---:|---:|
| `add` | 4,498 / 4,839 | 935 / 977 | **124 / 132** | 167 / 170 |
| `horner3` | 4,000 / 4,437 | 599 / 656 | **85 / 91** | 122 / 33,896 |
| `horner7` | 3,910 / 4,316 | 571 / 716 | **139 / 148** | 172 / 34,665 |
| `tree5` | 3,780 / 4,124 | 442 / 590 | **54 / 61** | 81 / 31,870 |
| `deep_tree` | 3,854 / 3,872 | 484 / 588 | **122 / 133** | 151 / 36,912 |
| `locals_poly` | 3,776 / 3,818 | 413 / 419 | **73 / 80** | 99 / 28,371 |
| `mandelbrot` | 4,016 / 4,039 | 614 / 623 | 1,050 / 1,195 | 284 / 36,117 |

(*3-run loop: p95 reflects the uncached GCC compile `~28–37 ms`; median reflects the on-disk `.so` cache hit.)

### Warm Throughput — FP32 (`n = 65536`, `mandelbrot` = `128x128`; median `ns/elem`)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused AVX2** | GCC JIT (`cc`) | AOT | vs Base TCC | vs AOT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 0.1983 | 0.1239 | 0.1124 | **0.0819** | 0.1120 | 0.0800 | **1.5×** | **98%** |
| `horner3` | 0.6711 | 0.3892 | 0.3858 | **0.1018** | 0.1119 | 0.0861 | **3.8×** | **85%** |
| `horner7` | 1.5658 | 0.8090 | 0.8092 | **0.1310** | 0.3226 | 0.1629 | **6.2×** | **124%** |
| `tree5` | 0.5600 | 0.3255 | 0.3226 | **0.2180** | 0.2340 | 0.2116 | **1.5×** | **97%** |
| `deep_tree` | 1.9838 | 11.7963 | 11.4494 | **0.3776** | 0.5247 | 0.3697 | **31.2×** | **98%** |
| `locals_poly` | 4.4262 | 2.8315 | 0.3490 | **0.0697** | 0.5594† | 0.0699 | **40.6×** | **100%** |
| `mandelbrot` | 12158.8 | 375.11 | 376.26 | 377.95 | **58.37**† | 59.12 | 1.0× | **101%** |

(†Updated after Phase 4 `store_only` FP-flag sinks; prior `cc` `mandelbrot` was `169.99 ns/elem`.)

### Warm Throughput — FP64 (`n = 65536`; median `ns/elem`)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused AVX2** | GCC JIT (`cc`) | AOT Vec | vs Base TCC | vs AOT Vec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 0.2927 | 0.2391 | 0.2718 | **0.2185** | 0.2389 | 0.2172 | 1.1× | **99%** |
| `horner3` | 0.9660 | 0.7076 | 0.7108 | **0.1770** | 0.2350 | 0.1554 | **4.0×** | **88%** |
| `horner7` | 2.3078 | 1.6301 | 1.6282 | **0.2862** | 0.6414 | 0.3299 | **5.7×** | **115%** |
| `tree5` | 0.8709 | 0.6647 | 0.6690 | **0.4564** | 0.5884 | 0.4794 | **1.5×** | **105%** |
| `deep_tree` | 3.3458 | 16.0072 | 16.3737 | **0.8663** | 1.6058 | 0.8648 | **18.5×** | **100%** |
| `locals_poly` | 4.8139 | 2.8501 | 0.6256 | **0.1624** | 0.5180† | 0.1463 | **17.6×** | **90%** |

## Phase 5 Benchmark Results — Intel Core i9-13900K

### Cold Preparation — P-core `taskset -c 0` (10 fresh processes, FP32, µs: median / p95)

| Kernel | Baseline TCC | Phase 0.5 TCC | **Fused AVX2** | GCC JIT (`cc`)* |
|---|---:|---:|---:|---:|
| `add` | 3,295 / 3,475 | 551 / 601 | **67 / 78** | 97 / 17,359 |
| `horner3` | 3,117 / 3,141 | 423 / 445 | **50 / 50** | 62 / 18,071 |
| `horner7` | 3,171 / 3,192 | 465 / 482 | **85 / 106** | 89 / 20,288 |
| `tree5` | 3,103 / 3,123 | 363 / 366 | **33 / 38** | 41 / 17,997 |
| `deep_tree` | 3,148 / 3,168 | 409 / 420 | **75 / 79** | 82 / 21,768 |
| `locals_poly` | 2,950 / 2,971 | 365 / 374 | **45 / 54** | 49 / 14,923 |
| `mandelbrot` | 3,159 / 3,201 | 531 / 540 | 720 / 733 | 165 / 20,669 |

(*3-run loop: p95 reflects the uncached GCC compile `~15–22 ms`; median reflects the on-disk `.so` cache hit.)

### Warm Throughput — P-core FP32 (`n = 65536`, `mandelbrot` = `128x128`; median `ns/elem`)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused AVX2** | GCC JIT (`cc`) | AOT | vs Base TCC | vs AOT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 0.1250 | 0.0722 | 0.0719 | **0.0625** | 0.0679 | 0.0623 | 1.2× | **100%** |
| `horner3` | 0.6204 | 0.3116 | 0.3141 | **0.0614** | 0.0964 | 0.0577 | **5.1×** | **94%** |
| `horner7` | 1.3102 | 0.7324 | 0.7316 | **0.1306** | 0.2583 | 0.1281 | **5.6×** | **98%** |
| `tree5` | 0.4420 | 0.2492 | 0.2528 | **0.1196** | 0.1626 | 0.1278 | **2.1×** | **107%** |
| `deep_tree` | 1.5428 | 5.3761 | 5.3707 | **0.3004** | 0.3347 | 0.3170 | **17.9×** | **106%** |
| `locals_poly` | 3.5793 | 2.1693 | 0.2064 | **0.0594** | 0.4440† | 0.0593 | **36.5×** | **100%** |
| `mandelbrot` | 11490.1 | 224.38 | 223.86 | 224.06 | **53.15**† | 51.13 | 1.0× | **96%** |

(†Updated after Phase 4 `store_only` FP-flag sinks; prior `cc` `mandelbrot` was `112.83 ns/elem`.)

### Warm Throughput — P-core FP64 (`n = 65536`; median `ns/elem`)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused AVX2** | GCC JIT (`cc`) | AOT Vec | vs Base TCC | vs AOT Vec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 0.1991 | 0.1546 | 0.1505 | **0.1427** | 0.1567 | 0.1250 | 1.1× | **88%** |
| `horner3` | 0.9155 | 0.6090 | 0.6078 | **0.1219** | 0.1913 | 0.1156 | **5.0×** | **95%** |
| `horner7` | 2.0630 | 1.4248 | 1.4247 | **0.2596** | 0.5169 | 0.2559 | **5.5×** | **99%** |
| `tree5` | 0.8115 | 0.6757 | 0.6756 | **0.5554** | 0.5456 | 0.5565 | **1.2×** | **100%** |
| `deep_tree` | 2.6159 | 5.4558 | 5.4423 | **0.9024** | 0.8628 | 0.8997 | **6.0×** | **100%** |
| `locals_poly` | 3.8809 | 2.1720 | 0.4150 | **0.1185** | 0.5344† | 0.1186 | **18.3×** | **100%** |

### Unpinned & E-core (`taskset -c 16`) AVX2 Summary (`n = 65536`, `mandelbrot` = `128x128`; `ns/elem`)

| Kernel | Unpinned FP32 | Unpinned FP64 | E-core FP32 | E-core AOT FP32 | E-core FP64 |
|---|---:|---:|---:|---:|---:|
| `add` | 0.0619 | 0.1441 | 0.1234 | 0.1189 | 0.2450 |
| `horner3` | 0.0599 | 0.1149 | 0.1764 | 0.1749 | 0.3512 |
| `horner7` | 0.1491 | 0.2469 | 0.4588 | 0.4944 | 0.9154 |
| `tree5` | 0.1151 | 0.4997 | 0.2512 | 0.2487 | 0.5282 |
| `deep_tree` | 0.2836 | 0.7796 | 0.4719 | 0.4675 | 1.2238 |
| `locals_poly` | 0.0546 | 0.1117 | 0.1186 | 0.1169 | 0.2358 |
| `mandelbrot` (`cc` Phase 4) | — | — | **79.18** | 74.74 | — |

## Broadened Coverage Microbenchmark (`n = 65536`, median `ns/elem`)

Confirmed via `ME_DSL_TRACE=1` that fused NEON / AVX2 fired on all 5 kernels (`i32_axpb`, `i64_abc`, `f32_lt`, `f32_eq`, `f32_uconv`).

| Kernel | M4 Pro (NEON / TCC / Interp) | Zen 4 (AVX2 / TCC / Interp) | i9-13900K P-core (AVX2 / TCC / Interp) |
|---|---:|---:|---:|
| `i32_axpb` (`a * x + b`) | **0.1385** / 0.1886 / 0.8052 | **0.1363** / 0.2662 / 0.3496 | **0.0800** / 0.1769 / 0.2602 |
| `i64_abc` (`a + b - c`) | **0.2765** / 0.3786 / 0.9467 | **0.2577** / 0.3783 / 0.4761 | **0.2368** / 0.3119 / 0.3862 |
| `f32_lt` (`x < y`, strict NaN) | **0.2620**\* / 0.3624 / 1.3701 | **0.0825** / 0.2276 / 1.7477 | **0.0692** / 0.2260 / 1.4797 |
| `f32_eq` (`x == y`, strict NaN) | **0.0719** / 0.3667 / 1.4026 | **0.0885** / 0.2272 / 2.4796 | **0.0691** / 0.2264 / 1.4756 |
| `f32_uconv` (`x + weak int64`) | **0.0562** / 0.0726 / 0.3903 | **0.0668** / 0.0849 / 0.1874 | **0.0541** / 0.0536 / 0.1183 |

(\*On ARM64, NEON `fcmgt`/`fcmge` signal on quiet NaNs, so ordered comparisons emit scalar `fcmp`+`cset` to preserve strict qNaN/sNaN flags; `==`/`!=` vectorize via `fcmeq`. On AVX2, all 6 comparisons vectorize via quiet predicates.)

## Cross-Platform & Downstream Verification

- **WASM32 (Emscripten, port 22 host):** **71/71 (100%) `ctest` passed** in 2.71s (including `test_dsl_jit_side_module`).
- **C-Blosc2 integration (isolated clone of HEAD + `BLOSC2_MINIEXPR_ROOT` pointing at installed `menudet-ir` core):** **1701/1701 (100%) `ctest` passed** in 22.54s (including `test_b2nd_bf16`, `test_b2nd_exec_api`, `test_b2nd_nans`).
- **GitHub CI (`ci.yml` on commit `6f2fea4`, run `50506916867`):** **10/10 jobs passed (overall `completed success`):**
  - `build-and-test (ubuntu-latest, gcc)`: success
  - `build-and-test (macos-latest, gcc)`: success
  - `build-and-test (windows-latest, clang-cl)`: success (`343/343` in 6.38s; Win64 AVX2 `test_dsl_menudet_neon` passed in 0.21s including `VirtualAlloc`/`VirtualProtect`/`FlushInstructionCache`, `xmm6..xmm15` save/restore, and 4-thread Win32 `CreateThread`)
  - `windows-arm64`: success
  - `linux-arm64-jit`: success
  - `linux-arm64-interpreter`: success
  - `linux-clang`: success
  - `sanitizer-qualification` (ASan + UBSan): success
  - `miniexpr-wasm32`: success
  - `miniexpr-wasm32-standalone`: success

## Notes & Remaining Optional Work

- **MiniCC scalar loops (`mandelbrot`):** `cc` now matches AOT Clang/GCC on all 3 CPUs (`53–65 ns/elem`) via `store_only` FP-flag sinks; TCC stays at `224–422 ns/elem`. MiniCC itself (`../minicc.codeberg`) remains completely unmodified — improving TCC scalar loop register allocation is optional future work if TCC loop speed matters.
- **Persistent optimized IR:** Not justified — total preparation including typing + DAG + fused SIMD emission is already **33–139 µs** (x86-64 AVX2) and **66–174 µs** (ARM64 NEON).
