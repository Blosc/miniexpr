# Menudet Optimization Results (Apple M4 Pro)

**Status:** Implemented and verified on branch `menudet-ir` (from `compute-migration`).
**Related docs:** [menudet-ir-optim.md](menudet-ir-optim.md), [menudet-ir-optim-review1.md](menudet-ir-optim-review1.md), [menudet-ir-optim-v2.md](menudet-ir-optim-v2.md), [menudet-ir-optim-review2.md](menudet-ir-optim-review2.md).

## Environment & Revisions

- **MiniExpr base:** `3194e1d0d4f6bc15a038a61c261a5823ee9c52a4` (`compute-migration` → branch `menudet-ir`)
- **MiniCC:** `ffbb8ebff5586b89f545826142a911a932b95315` (`next`, **unmodified**)
- **Machine / OS / Compiler:** Apple M4 Pro, macOS 27.2.1 (26B131), Apple Clang 21.0.0 (`arm64-apple-darwin27.2.0`)
- **Build:** Release (`-DCMAKE_BUILD_TYPE=Release -DMINIEXPR_ENABLE_TCC_JIT=ON`), local `FETCHCONTENT_SOURCE_DIR_TINYCC`

## Summary of Changes

1. **Phase 0.5 — C-preamble cleanup ([src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c)):**
   - Replaced unconditional `#include <stdint.h>`, `<limits.h>`, `<string.h>`, and `<math.h>` (which accounted for **92%** of `tcc_compile_string` time: `3.52 ms` of `3.84 ms`) with compact compiler-builtin typedefs/limits (`#if defined(__INT64_TYPE__) && defined(__SIZE_TYPE__)`, with `#include` fallback for MSVC), conditional `me_pj_arith_table` + `extern void *memcpy(...)`, and conditional inline `extern` libm prototypes when `menudet_jit_nmath > 0 || menudet_jit_nmath2 > 0`.
   - Bumped lowering comment revision to `lowering-r34` to invalidate cached artifacts.
   - **Impact:** Cold TCC preparation **4.9 ms → 1.1–1.2 ms (~4.2× faster)** across 10 fresh processes; full `ctest` suite **45.9s → 14.5s**.

2. **Straight-line locals & shared DAG ([src/dsl_menudet_neon.h](../src/dsl_menudet_neon.h), [src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c)):**
   - Extracted the existing `pj_arith_dag` definition into `dsl_menudet_neon.h` (raised max nodes from 64 → 128; no third IR introduced).
   - Added `pj_match_arith_block` supporting straight-line `ME_DSL_STMT_ASSIGN` chains followed by `ME_DSL_STMT_RETURN`, with value-numbering CSE (exact IEEE bit-pattern equality for floating literals), sound local reassignment, and strict dead-local rejection (`uses == 0`).
   - Separated DAG construction from the strip-mined C bridge's 4-temp-slot limit (`pj_arith_assign_temp_slots`).
   - **Impact on C bridge alone (`ME_DSL_JIT_NEON_FUSED=0`):** `locals_poly` **2.78 ns → 0.26 ns (10.5× faster)** FP32, **2.86 ns → 0.51 ns (5.7× faster)** FP64.

3. **Standalone ARM64 NEON fused emitter ([src/dsl_menudet_neon.c](../src/dsl_menudet_neon.c), [src/dsl_eval.c](../src/dsl_eval.c), [src/miniexpr_kernel.c](../src/miniexpr_kernel.c)):**
   - Directly encodes strict IEEE-754 ARM64/NEON (`FADD`/`FSUB`/`FMUL`/`FDIV`/`FNEG`, **never `FMLA`**) from `pj_arith_dag` for FP32 (4 lanes) and FP64 (2 lanes) using only the 24 caller-saved NEON registers (`v0–v7`, `v16–v31`) and up to 10 caller-saved GP pointer registers (`x7`, `x9–x17`; never `x18` or callee-saved regs).
   - Chooses unroll factor `4`, `2`, or `1` from live pressure; hoists exact literal bit patterns, runtime uniform captures, and uniform subtrees; emits an exact scalar cleanup tail for strict `FPSR` flags; evaluates masked calls lazily per active lane (so all-zero masks never raise exceptions on uniform ops like `1/0`).
   - Uses `MAP_JIT` + `pthread_jit_write_protect_np` + `sys_icache_invalidate` on macOS (with `mmap(RW)` → `mprotect(RX)` fallback).
   - Skips `TCCState` and `ME_TCC_LOCK()` entirely when eligible. Kill switch: `ME_DSL_JIT_NEON_FUSED=0`.
   - Fast dispatch path in `dsl_eval.c` uses `fast_inputs[ME_MAX_VARS + 1]` instead of the 10 KB bridge stack array.

4. **Phase 4 — Minimal loop C-codegen cleanup ([src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c)):**
   - Emits direct `for (int64_t pj_iter_N = start; pj_iter_N < stop; pj_iter_N += step)` when bounds are compile-time known non-overflowing integers.
   - Drops `volatile` on float locals for `ME_DSL_COMPILER_LIBTCC` (MiniCC performs no dead-store elimination).

5. **Verification ([tests/test_dsl_menudet_neon.c](../tests/test_dsl_menudet_neon.c)):**
   - Bit-for-bit output, tail sentinel, and `me_fp_status.flags` parity vs `ME_RUN_INTERPRET` for FP32 (lengths `0..1025`, masks `0/1/2`) and FP64 (lengths `0..513`, masks `0/1/2`), local reassignment, `±0.0`/`±Inf`/`sNaN`/subnormals, all-zero mask uniform `1/0`, rebinding unmasked→masked→unmasked, dead-local and `>10`-input fallbacks, and 4-thread concurrent evaluation.
   - **436/436 tests pass** both with NEON ON (default) and `ME_DSL_JIT_NEON_FUSED=0`, **zero compiler warnings**.
   - Note: `check_all_zero_mask_uniform_div0` caught a pre-existing bug in older TCC `pj_masked` (eager `uniform_setup` leaks `FE_DIVBYZERO` under an all-zero mask); the new NEON emitter fixes it via lazy first-active-lane uniform evaluation.

## Phase 5 Benchmark Results (Apple M4 Pro)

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

### Warm Throughput — FP32 (`n = 65536`, `mandelbrot` = `128x128`; median `ns/elem` across 9 batches)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused NEON** | Clang JIT (`cc`) | vs Base TCC | vs Clang AOT Vec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `add` | 0.4155 | 0.1003 | 0.1012 | **0.1024** | 0.1050 | 1.0× | **105%** (0.108) |
| `horner3` | 2.3491 | 0.4311 | 0.4347 | **0.0974** | 0.0980 | **4.4×** | **103%** (0.100) |
| `horner7` | 5.4683 | 0.9259 | 0.8690 | **0.2460** | 0.2383 | **3.8×** | **89%** (0.219) |
| `tree5` | 1.6293 | 0.3632 | 0.3517 | **0.2133** | 0.2121 | **1.7×** | **98%** (0.210) |
| `deep_tree` | 6.3341 | 11.7136 | 11.4104 | **0.4330** | 0.4414 | **27.1×** | **99%** (0.430) |
| `locals_poly` | 5.4570 | 2.7823 | 0.2640 | **0.0691** | 0.5420 | **40.3×** | **97%** (0.067) |
| `mandelbrot` | 9364.9 | 425.68 | 416.21 | 421.52 | 171.07 | 1.0× | 13% (52.8) |

### Warm Throughput — FP64 (`n = 65536`; median `ns/elem` across 9 batches)

| Kernel | Interpreter | Baseline TCC | Phase 0.5 TCC | **Fused NEON** | Clang JIT (`cc`) | Clang AOT Vec | vs Base TCC | vs AOT Vec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 0.5275 | 0.2132 | 0.2150 | **0.1947** | 0.2077 | 0.2082 | 1.1× | **107%** |
| `horner3` | 2.5839 | 0.8784 | 0.8574 | **0.1984** | 0.2046 | 0.2045 | **4.4×** | **103%** |
| `horner7` | 5.9850 | 1.8637 | 1.7746 | **0.4805** | 0.4588 | 0.4684 | **3.9×** | **97%** |
| `tree5` | 1.8835 | 0.7358 | 0.7372 | **0.4039** | 0.4172 | 0.4446 | **1.8×** | **110%** |
| `deep_tree` | 7.6166 | 11.1273 | 11.1922 | **0.9067** | 0.9070 | 0.8879 | **12.3×** | **98%** |
| `locals_poly` | 5.8228 | 2.8616 | 0.5058 | **0.1334** | 1.4842 | 0.1363 | **21.5×** | **102%** |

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

## Remaining Optional Work

- **x86-64 AVX2 backend** mirroring `dsl_menudet_neon.c` (consuming the same `pj_arith_dag`) — test on Zen 4 and i9-13900K.
- **Mandelbrot / general loops:** MiniCC remains 421 ns vs Clang JIT `cc` 171 ns vs AOT Clang 53 ns (primarily `volatile` float locals on `cc`, and scalar register allocation / loop overhead on MiniCC).
- **Linux ARM64 verification** and C-Blosc2 / Python-Blosc2 end-to-end workloads.
- **Persistent optimized IR:** Not justified — total preparation including typing + DAG + NEON emission is already **66–174 µs**.
