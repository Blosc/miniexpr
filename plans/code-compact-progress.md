# Progress Tracker: `miniexpr` Reorganization & Compaction (`code-compact`)

See [`plans/code-compact.md`](code-compact.md) for the full design, target layout, invariants, and multi-session protocol.

## Current Status

- Phases 0–5 and all eight review items are complete on `code-compact`. Session 6 verified `18f8055` on 2026-12-21.
- Since `de0db95`, the stripped shared library shrank **51.2%** and non-table source lines fell **37.4%**. The build met the relative binary reduction goal. The final 39,542 non-table lines and 879.1 KiB of text plus data exceed the original estimates of 32,000–38,000 lines and 450–650 KiB.
- The review restored direct SIMD execution for long expressions. [The 30-run comparison](#post-review-performance) found no material slowdown in the measured workloads.

## Metrics Ledger

All rows use Release builds. The `size` total includes text and data, with BSS reported separately.

| Phase | Commit | `src/` Files | `src/` LOC (total / non-table) | Stripped `libminiexpr.so` (B / KiB) | `size` `.text+.rodata+.data` | `libminiexpr.a` (B) | `ctest` pass/total | `../c-blosc2` status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline (Phase 0) | `de0db95` | 80 | 66,196 / 63,208 | 1,872,784 B (1,828.9 KiB) | 1,865,538 B (1,846,338 text + 19,200 data; bss 7,008) | 2,591,568 B | 436/436 | PASS (4/4 exec/ctor/index) |
| Phase 1 (Drop legacy/classic) | `394edae` | 71 | 49,506 / 46,518 | 1,274,224 B (1,244.4 KiB) | 1,264,647 B (1,248,079 text + 16,568 data; bss 6,720) | 1,813,404 B | 379/379 | PASS (4/4 exec/ctor/index) |
| Phase 2 (SLEEF Option C) | `764dd27` | 67 | 44,295 / 41,307 | 1,186,488 B (1,158.7 KiB) | 1,175,330 B (1,160,474 text + 14,856 data; bss 6,372) | 1,665,250 B | 379/379 | PASS (4/4 exec/ctor/index) |
| Phase 3 (Reorg + dedup) | `3c9c340` | 63 | 43,680 / 40,692 | 1,186,488 B (1,158.7 KiB) | 1,177,147 B (1,162,131 text + 15,016 data; bss 6,352) | 1,673,366 B | 379/379 | PASS (4/4 exec/ctor/index) |
| Phase 4 (Compact Menudet/SIMD) | `aef7964` | 65 | 43,478 / 40,490 | 1,166,200 B (1,138.9 KiB) | 1,155,491 B (1,139,003 text + 16,488 data; bss 6,352) | 1,658,450 B | 379/379 | PASS (4/4 exec/ctor/index) |
| Phase 5 (Visibility + `-Os` + verify) | `6d0094f` | 65 | 43,531 / 40,543 | 917,448 B (895.9 KiB) | 905,983 B (892,615 text + 13,368 data; bss 6,352) | 1,641,610 B | 379/379 | PASS (4/4 exec/ctor/index) |
| Post-review | `18f8055` | 65 | 42,530 / 39,542 | 913,352 B (891.9 KiB) | 900,223 B (886,871 text + 13,352 data, bss 6,352) | 1,627,844 B | 379/379 | PASS (4/4 exec/ctor/index) |

*(Non-table LOC excludes `unicode_case_table.h`, which is 2,988 lines.)*

## Phase & Task Checklists

### Phase 0: Clean Release Baseline & Measurement Harness
- [x] Clean stale root files (`vgcore.34734`, `vgcore.945177`, 0-byte `p2.patch`)
- [x] Configure clean `Release` build (e.g. `build-compact/`)
- [x] Record baseline `size`, stripped `libminiexpr.so`, `libminiexpr.a`, and per-`.o` breakdown
- [x] Run baseline `ctest` and record pass/total
- [x] Verify `../c-blosc2` (`compute-migration`) builds and passes miniexpr/exec tests against baseline

## Baseline Performance Numbers (Phase 0, Release, 3-run median)

### `benchmark_grid_api` (us/call, lower is better)
| Case | Run 1 | Run 2 | Run 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| `full-64x64` | 1.443 | 1.305 | 1.258 | **1.305** |
| `edge-64x64` | 3.306 | 3.125 | 3.100 | **3.125** |
| `edge-8x8` | 0.325 | 0.325 | 0.351 | **0.325** |

### `benchmark_menudet_core` (us/call / MB/s)
| Case | Backend | Checksum | Median us/call | Median MB/s |
| --- | --- | ---: | ---: | ---: |
| `arith_simd_16k` | `jit` | 1.8750 | **3.42** | **114,891.7** |
| `math_fuse_sleef_16k` | `jit` | -0.4335 | **56.59** | **6,948.0** |
| `reduce_fuse_16k` | `jit` | 24576.0156 | **10.34** | **25,359.4** |
| `loop_simd_4k` | `jit` | 4.0625 | **97.68** | **1,006.3** |
| `pairwise_sum_64k` | `core` | -96.0000 | **12.48** | **41,995.3** |
| `formula_interp_16k` | `interp` | -4.7500 | **11.67** | **33,703.7** |

### Top Baseline `.o` Contributors (`build-compact/CMakeFiles/miniexpr.dir/src/`)
| Object | text+rodata (B) | data (B) | bss (B) |
| --- | ---: | ---: | ---: |
| `functions.c.o` | 544,807 | 5,288 | 56 |
| `functions-simd.c.o` | 208,662 | 1,652 | 360 |
| `dsl_menudet_jit.c.o` | 142,950 | 0 | 0 |
| `dsl_menudet_expr.c.o` | 115,203 | 1,472 | 16 |
| `dsl_menudet_avx2.c.o` | 80,921 | 4 | 0 |
| `miniexpr_reduce.c.o` | 78,052 | 0 | 0 |
| `dsl_jit_cgen.c.o` | 75,670 | 568 | 0 |
| `dsl_menudet_avx512.c.o` | 65,841 | 4 | 0 |
| `dsl_compile.c.o` | 60,864 | 0 | 1 |
| `dsl_eval.c.o` | 48,993 | 8 | 12 |
| `dsl_menudet_batch.c.o` | 47,213 | 1,388 | 0 |
| `miniexpr_kernel.c.o` | 41,950 | 312 | 0 |
| `miniexpr.c.o` | 34,637 | 0 | 392 |
| `dsl_parser.c.o` | 30,604 | 208 | 0 |
| `dsl_menudet_math_fuse.c.o` | 28,904 | 0 | 0 |

### Phase 1: Remove Legacy DSL & Old Classic API
- [x] **1A**: Delete `src/dsl_jit_ir.{c,h}`, `src/dsl_jit_cgen.{c,h}`, `src/dsl_jit_bridge_contract.h`, `src/miniexpr_eval_dsl_nd.c`
- [x] **1A**: Strip `ME_DSL_PROFILE_LEGACY` / `jit_ir` / legacy codegen paths from `dsl_compile.c`, `dsl_eval.c`, `dsl_jit_runtime_internal.h`, `dsl_jit_runtime_host.c`, `dsl_jit_runtime_cache.c`, `dsl_jit_backend_cc.c`, `dsl_jit_backend_libtcc.c`, `dsl_jit_backend_wasm32.c`, `dsl_parser.c`, `dsl_config.h`, `dsl_semantic_profile.h`, `dsl_menudet_jit.c`, `miniexpr.c`
- [x] **1B**: Delete `src/miniexpr_eval_nd.c`, `src/miniexpr_eval_reduce.c`, `src/miniexpr_varlen.c`
- [x] **1B**: Strip classic `me_eval`, `private_eval`, `DEFINE_ME_EVAL` (12× `me_eval_<dtype>`), classic `eval_reduction`/`reduce_*`, `eval_bool_expr`, unused classic vec/conv macros from `src/functions.c` and `src/miniexpr.c`
- [x] **1C**: Slim `src/miniexpr.h` to compat subset (`ME_VERSION_STRING`, `me_variable`, `me_jit_options`, `me_validate_menudet[_ex]`, `me_register_wasm_jit_helpers`, `me_version`); verified `me_output_dtype` is a Python `def` in `../python-blosc2/src/blosc2/blosc2_ext.pyx:2047`
- [x] **1D**: Keep all v1.0/Menudet tests; update `tests/menudet-dsl/runner.c` and drop `native_audit_*` from `tests/CMakeLists.txt`
- [x] **1D**: Migrate `test_dsl_menudet_interp.c`, `test_dsl_jit_runtime_cache.c`, `test_dsl_jit_side_module.c`, `test_simd_math.c` (all 37 Menudet ops × f32/f64 × u10/u35); verified `test_dsl_menudet_checked.c`, `test_dsl_menudet_types.c`, `test_dsl_menudet_weak_locals.c`, `test_menudet_power.c`, `test_dsl_jit_libtcc.c`, `test_function_order.c` pass untouched
- [x] **1D**: Retire 55 pure 0.x legacy tests, 20 legacy examples (replaced with `01_formula_kernel.c` and `02_menudet_kernel.c`), and 27 legacy benchmarks (kept `benchmark_grid_api.c` and `benchmark_menudet_core.c`)
- [x] **1D**: Update `CMakeLists.txt` (`MINIEXPR_SOURCES`), rebuild, run `ctest`, verify `../c-blosc2`, record Phase 1 metrics

### Phase 2: Replace `functions-simd.c` with `src/simd/` (SLEEF Option C)
- [x] Create `src/simd/math_ops.def` (single X-macro table of the 37 Menudet math ops)
- [x] Create `src/simd/sleef_dp.c` (123L) and `src/simd/sleef_sp.c` (122L) (single precision per TU, `EXPORT static`, `INLINE inline`, X-macro AVX2/AdvSIMD loops)
- [x] Add per-file flags in `CMakeLists.txt` (`-mavx2 -mfma -fno-fast-math -ffp-contract=off` on x86-64; `-fno-fast-math -ffp-contract=off` on ARM64; MSVC/clang-cl equivalents)
- [x] Create `src/simd/math_dispatch.{h,c}` (dispatch init, Apple Accelerate X-macro wrappers, TLS active dispatch & ULP stack, scalar lane-packing bridge)
- [x] Move `src/sleef-config.h` → `src/simd/sleef-config.h`; delete `src/functions-simd.c`, `src/functions-simd.h`, `src/sleef_compat/`
- [x] Rebuild (zero warnings), run `ctest` (379/379), verify zero exported `Sleef_*` symbols, verify `math_fuse_sleef_16k` **+22% faster** (`56.59` → `46.23 us/call`), verify `../c-blosc2` (4/4), record Phase 2 metrics

### Phase 3: Reorganize `src/` into Subdirectories & Deduplicate Shared Helpers
- [x] Move files into `src/core/`, `src/reduce/`, `src/simd/`, `src/dsl/`, `src/simd_jit/`, `src/jit/`; keep 6 public headers at `src/` root
- [x] Move `src/minctest.h` and `src/dsl_jit_test.h` into `tests/`; update `tests/test_function_order.c`, `tests/test_me_jit_glue_smoke.js`, `tests/CMakeLists.txt`
- [x] Fold `dsl_math_dispatch.h` → `src/simd/math_dispatch.h`, `dsl_semantic_profile.h` → `src/dsl/parser.h`, `dsl_jit_runtime_nonhost.c` → `src/jit/runtime_host.c`
- [x] Split `src/core/ast_parser.c` (3,898L) into `src/core/ast_parser.c` (2,147L) and `src/core/strings.c` (1,767L, owns `unicode_case_table.h`)
- [x] Remove 14 verbatim duplicated `dsl_*` helpers and dead `dsl_i64_*`/`ceil_div64`/`dsl_expr_is_uniform` from `src/core/compile.c` (-435L); share `is_valid_dtype`/`is_function_entry`/`is_variable_entry` in `src/core/builtins.h`
- [x] Unify 3 x86 CPUID implementations into `src/core/x86_features.h` (`ME_X86_AVX2`, `ME_X86_AVX512`, `ME_X86_FMA`)
- [x] Slim `me_dsl_compiled_program` and `me_dsl_jit_cache_meta` in `src/jit/runtime.h` & `src/jit/runtime_cache.c` (bumped `ME_DSL_JIT_META_VERSION` 8 → 9)
- [x] Update `CMakeLists.txt`; clean Release build (zero warnings), 379/379 `ctest` (0.74s), 4/4 `../c-blosc2` (0.17s), benchmarks flat (`grid_api`: `1.321 / 3.097 / 0.332 us`; `menudet_core`: `3.15 / 46.67 / 10.51 / 98.14 / 12.30 / 11.50 us`)

### Phase 4: Compact Menudet C-JIT, Expression Evaluator & Direct SIMD Emitters
- [x] Extract `src/simd_jit/x86_enc.h` and `src/simd_jit/common.c` (out-of-line GP/ModRM/SIB/jump emitters, shared `me_simd_alloc_exec_mem`/`dsl_menudet_free_exec_mem`/`dsl_menudet_simd_free`, `me_simd_dtype_info`, `me_simd_node_uses`, `me_simd_peak_live_inplace`); `avx2.c.o` `81,073 → 63,995 B` (-21.1%), `avx512.c.o` `65,867 → 52,294 B` (-20.6%), `common.c.o` `7,846 B`
- [x] Refactor `src/simd_jit/avx2.c` (-334L), `src/simd_jit/avx512.c` (-217L), and `src/simd_jit/neon.c` (-146L) to use shared helpers
- [x] Compact `src/dsl/menudet_cgen.c` (table-drive `pj_direct_libm_{unary,binary}_name`, `ME_CGEN_NOINLINE` on `pj_block`/`pj_expr_impl`, unify f32/f64 minmax & 8-branch comparison bridges); `151,466 → 147,755 B` text
- [x] Compact `src/dsl/menudet_expr.c` (unify 21-branch c64/c128 `p_complex_math` via enum switch, replace dual `strcmp` chains in `p_math` with single `me_math_op_from_name` + `math_ops.def` X-macro switch); `117,560 → 115,792 B` text
- [x] Audit `src/dsl/menudet_batch.c` (all declared `dsl_menudet_batch_*` entries are wired into the dispatch ops table; zero dead kernels)
- [x] Rebuild (zero warnings), `379/379` `ctest` (0.69s), `4/4` `../c-blosc2` (0.17s), benchmarks flat (`grid_api`: `1.310 / 3.084 / 0.332 us`; `menudet_core`: `3.20 / 46.51 / 10.60 / 98.62 / 12.07 / 11.39 us`), record Phase 4 metrics

### Phase 5: Binary-Size Build Tuning & Full Downstream Verification
- [x] Add `ME_EXPORT` macro in `src/miniexpr_types.h` and annotate all 55 public non-inline API declarations across `miniexpr.h`, `miniexpr_kernel.h`, `miniexpr_grid.h`, and `miniexpr_reduce.h`; compile with `-fvisibility=hidden` on GCC/Clang
- [x] Verify `nm -D --defined-only -g libminiexpr.so` drops from `493` → **`55`** exports (zero non-`me_*` leaks; 100% coverage for `../c-blosc2` and `../python-blosc2`)
- [x] Enable `-ffunction-sections -fdata-sections` + `-Wl,--gc-sections` (Linux) / `-Wl,-dead_strip` (macOS) / `/OPT:REF` (Windows `clang-cl`, keeping `/OPT:NOICF`)
- [x] Apply `-Os` (`/Os`) to cold compile-time/setup/emitter TUs (`MINIEXPR_COLD_SOURCES`), keeping `src/core/kernel.c` and all hot runtime TUs at Release `-O3`
- [x] Link the 7 whitebox internal unit tests against `MINIEXPR_WHITEBOX_LIB` (`miniexpr_static` or private static build) so public-API tests, examples, and benches link hidden-visibility `libminiexpr.so`
- [x] Fix `x86_features.h` (`noinline` `me_detect_x86_simd()` + relaxed atomic cache, removing `__tls_get_addr@plt`) and batch full 128-item leaves in `me_pairwise_sum_update` via `me_pairwise_sum_leaves` + `me_pairwise_sum_append` (**3.27× faster** `pairwise_sum_64k`: `12.48` → `3.82 us/call`)
- [x] Run full `miniexpr` `ctest` (`379/379` PASS in 0.38s), both examples (`01_formula_kernel`, `02_menudet_kernel`), zero `miniexpr` warnings
- [x] Compare three runs of the grid and core benchmarks against Phase 0
- [x] Verify `../c-blosc2` (`compute-migration`) builds and passes `4/4` tests (0.17s) and `../python-blosc2` (`next`) has 0 missing C API symbols
- [x] Record final Phase 5 metrics and benchmark comparison table

## Phase 0 and Phase 5 benchmarks (Release, 3-run median)

### `benchmark_grid_api` (us/call, lower is better)
| Case | Phase 0 Baseline | Phase 5 Final | Change |
| --- | ---: | ---: | ---: |
| `full-64x64` | 1.305 | **1.258** | -3.6% (faster) |
| `edge-64x64` | 3.125 | **3.111** | -0.4% (faster) |
| `edge-8x8` | 0.325 | **0.328** | +0.9% (flat) |

### `benchmark_menudet_core` (us/call / MB/s, identical checksums)
| Case | Backend | Checksum | Phase 0 us/call | Phase 5 us/call | Phase 5 MB/s | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `arith_simd_16k` | `jit` | 1.8750 | 3.42 | **3.07** | **128,266.4** | -10.2% (faster) |
| `math_fuse_sleef_16k` | `jit` | -0.4335 | 56.59 | **46.89** | **8,385.1** | -17.1% (faster) |
| `reduce_fuse_16k` | `jit` | 24576.0156 | 10.34 | **10.60** | **24,737.4** | +2.5% (flat) |
| `loop_simd_4k` | `jit` | 4.0625 | 97.68 | **98.65** | **996.5** | +1.0% (flat) |
| `pairwise_sum_64k` | `core` | -96.0000 | 12.48 | **3.82** | **137,287.5** | **-69.4% (3.27× faster!)** |
| `formula_interp_16k` | `interp` | -4.7500 | 11.67 | **10.80** | **36,405.0** | -7.5% (faster) |

## Post-review checklist

- [x] **1** — `cb6366f` corrected register counting when a SIMD instruction reuses one input and multiple inputs die. A two-register regression test covers the shared estimator.
- [x] **2, 3, 5** — `afa2c10` fixed shared-only test builds, restored [the JavaScript glue](../src/me_jit_glue.js) at the path Python-Blosc2 installs, selected SLEEF flags per macOS target architecture and added Windows benchmark timing.
- [x] **4** — `14d1b35` removed retired CI targets and enabled the full sanitizer suite. Only calls into generated code skip Clang's function type check because JIT code lacks the expected type prefix.
- [x] **6** — `928ad80` strengthened checks for all 37 SLEEF operations, both precisions and both accuracy modes. Cache tests require actual JIT reuse. The [corpus runner](../tests/menudet-dsl/README.md) reports the backend used.
- [x] **7** — `218ff76` updated [the API migration guide](../doc/c-api-1.md), examples and benchmark instructions and marked historical 0.x documentation.
- [x] **8** — `18f8055` removed the unreachable classic optimizer and kept a single parser feeding Menudet type checking. Tests cover inferred bindings, caller input preservation and trailing invalid tokens.

## Post-review performance

Times are median µs/call over 30 timed runs per revision on a Ryzen 7 7800X3D running Linux x86-64. The same GCC Release benchmark executables loaded each library in rotating order, with 15 runs pinned to each of two CPU cores after warm-up. Negative changes mean less time per call.

| Case | Baseline `de0db95` | Phase 5 `6d0094f` | Reviewed `18f8055` | vs baseline | vs Phase 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full-64x64` | 1.2920 | 1.2645 | 1.1785 | -8.8% | -6.8% |
| `edge-64x64` | 3.1310 | 3.0940 | 3.0180 | -3.6% | -2.5% |
| `edge-8x8` | 0.3660 | 0.3310 | 0.3365 | -8.1% | +1.7% |
| `arith_simd_16k` | 2.9900 | 2.9700 | 2.9850 | -0.2% | +0.5% |
| `math_fuse_sleef_16k` | 56.2800 | 47.0650 | 47.4900 | -15.6% | +0.9% |
| `reduce_fuse_16k` | 10.7400 | 10.7300 | 10.7700 | +0.3% | +0.4% |
| `loop_simd_4k` | 101.5300 | 101.6400 | 101.7450 | +0.2% | +0.1% |
| `pairwise_sum_64k` | 12.7950 | 3.8800 | 3.8050 | -70.3% | -1.9% |
| `formula_interp_16k` | 11.2000 | 10.2750 | 9.9800 | -10.9% | -2.9% |
| AVX2, 9 factors | 6.0300 | 54.5650 | 5.4650 | -9.4% | -90.0% |
| AVX-512, 17 factors | 7.8800 | 97.5550 | 7.4000 | -6.1% | -92.4% |

The final two rows are additional probes. Each evaluated the product of `(x + 1.0)` through `(x + 9.0)` or `(x + 17.0)` over 16,384 doubles with `ME_EXEC_AUTO` and 500 calls per run. The nine-factor case used `ME_DSL_JIT_AVX512_FUSED=0`. Phase 5 fell back to the interpreter. Restoring JIT execution made these cases **10.0×** and **13.2×** faster than Phase 5.

The largest measured slowdown was `edge-8x8`. Nine longer runs of one million calls each gave 0.319 µs for Phase 5 and 0.320 µs after review, a difference of 1 ns per call.

All 86,018 results from the six core cases and two probes matched Phase 5 bit for bit. Against Phase 0, only fused SLEEF math differed, with a maximum absolute difference of `4.44e-16`.

## Session Log

### Session 1 — 2026-12-21
- Explored `code-compact` branch (`de0db95`): mapped all 80 files / 66,196 lines in `src/` across 11 subsystems and analyzed the include graph, largest functions, and duplicated helpers.
- Verified downstream API usage in `../c-blosc2` (`compute-migration`) and `../python-blosc2` (`next`): zero calls to Legacy DSL or classic `me_compile`/`me_eval`/`me_eval_nd`/`me_eval_varlen`.
- Audited `functions-simd.c` (5,782L), `LICENSE-SLEEF` (Boost 1.0), and ELF section/symbol sizes from existing `RelWithDebInfo` `build/`.
- Agreed on three major architectural decisions (see below) and authored `plans/code-compact.md` and `plans/code-compact-progress.md`.
- Next step: start **Phase 0** (clean stale root files, create clean `Release` baseline in `build-compact/`, record baseline binary sizes and `ctest` counts).

### Session 3 — 2026-12-21 (Phase 3 complete)
- Reorganized `src/` into 6 subdirectories (`core/`, `reduce/`, `simd/`, `dsl/`, `simd_jit/`, `jit/`) keeping only the 6 public headers at `src/` root; moved `minctest.h` and `dsl_jit_test.h` into `tests/`.
- Folded `dsl_math_dispatch.h`, `dsl_semantic_profile.h`, and `dsl_jit_runtime_nonhost.c` into their owning headers/TUs.
- Split `src/core/ast_parser.c` into `src/core/ast_parser.c` (2,147L) + `src/core/strings.c` (1,767L); unified all 3 x86 CPUID probes into `src/core/x86_features.h` (exposing `ME_X86_AVX2`, `ME_X86_FMA`, `ME_X86_AVX512`).
- Removed dead/duplicate DSL helpers from `src/core/compile.c` (-435L) and slimmed `me_dsl_compiled_program` / `me_dsl_jit_cache_meta` (`ME_DSL_JIT_META_VERSION` 8 → 9).
- Metrics: `63` `src/` files | `43,680` total / `40,692` non-table LOC (`-35.6%` vs baseline) | stripped `.so` `1,186,488 B` (`-36.6%` vs baseline) | zero compiler warnings | `379/379` `ctest` PASS | `4/4` `../c-blosc2` PASS.
- Benchmarks (3-run median): `grid_api` `1.321 / 3.097 / 0.332 us`; `menudet_core` `arith 3.15 / math_fuse 46.67 / reduce_fuse 10.51 / loop 98.14 / pairwise 12.30 / interp 11.50 us`.
- Next step: Phase 4 (compact `simd_jit/`, `menudet_cgen.c`, `menudet_expr.c`, audit `menudet_batch.c`).

### Session 4 — 2026-12-21 (Phase 4 complete)
- Extracted `src/simd_jit/x86_enc.h` and `src/simd_jit/common.c`; refactored `avx2.c` (-334L), `avx512.c` (-217L), and `neon.c` (-146L) to share out-of-line x86-64 GP/ModRM/SIB/jump emitters, exec-mem alloc/free, dtype info, and DAG liveness (`me_simd_peak_live_inplace`).
- Compacted `src/dsl/menudet_cgen.c` (table-driven libm lookup, `ME_CGEN_NOINLINE` on `pj_block`/`pj_expr_impl`, unified f32/f64 minmax and comparison bridges) and `src/dsl/menudet_expr.c` (enum-dispatched `p_complex_math`, X-macro `math_ops.def` switch in `p_math`).
- Audited `src/dsl/menudet_batch.c`: all declared `dsl_menudet_batch_*` kernels are live in its ops table.
- Metrics: `65` `src/` files | `43,478` total / `40,490` non-table LOC (`-35.9%` vs baseline) | stripped `.so` `1,166,200 B` (`-37.7%` vs baseline; `-20,288 B` in Phase 4) | zero warnings | `379/379` `ctest` (0.69s) | `4/4` `../c-blosc2` (0.17s).
- Per-`.o` `.text` wins: `avx2.c.o` `81,073 → 63,995 B` (-21.1%), `avx512.c.o` `65,867 → 52,294 B` (-20.6%), `common.c.o` `7,846 B`, `menudet_cgen.c.o` `151,466 → 147,755 B`, `menudet_expr.c.o` `117,560 → 115,792 B`.
- Next step: Phase 5 (visibility hiding, section GC, selective `-Os` on cold TUs, full downstream verification including `../python-blosc2`).

### Session 5 — 2026-12-21 (Phase 5 complete — all phases done)
- Added `ME_EXPORT` visibility annotations across all 55 public API functions in `miniexpr.h`, `miniexpr_kernel.h`, `miniexpr_grid.h`, and `miniexpr_reduce.h`; enabled `-fvisibility=hidden -ffunction-sections -fdata-sections` + `--gc-sections`/`-dead_strip`/`/OPT:REF` (keeping `/OPT:NOICF` on Windows `clang-cl`) and selective `-Os` on cold compile-time/setup/emitter TUs (keeping `src/core/kernel.c` and all hot runtime TUs at `-O3`).
- Routed the 7 whitebox internal unit tests to `MINIEXPR_WHITEBOX_LIB` so public tests, examples, and benches verify the hidden-visibility `libminiexpr.so` directly.
- Fixed `src/core/x86_features.h` (`noinline` `me_detect_x86_simd()` + relaxed atomic cache, eliminating `__tls_get_addr@plt` and inlined `cpuid` bloat) and batched full 128-element leaves inside `me_pairwise_sum_update` via `me_pairwise_sum_leaves` + `me_pairwise_sum_append` (**3.27× faster** `pairwise_sum_64k`: `12.48` → `3.82 us/call`, bit-exact checksum `-96.0000`).
- **Overall Savings (Baseline `de0db95` → Phase 5 Final)**:
  - `src/` files: `80` → **`65`** (`-18.8%`)
  - `src/` total LOC: `66,196` → **`43,531`** (`-22,665`, **`-34.2%`**)
  - `src/` non-table LOC: `63,208` → **`40,543`** (`-22,665`, **`-35.9%`**)
  - Stripped `libminiexpr.so`: `1,872,784 B` (`1,828.9 KiB`) → **`917,448 B` (`895.9 KiB`)** (`-955,336 B`, **`-51.0%`**)
  - `size` `.text+.data`: `1,865,538 B` → **`905,983 B`** (`-959,555 B`, **`-51.4%`**)
  - `libminiexpr.a`: `2,591,568 B` → **`1,641,610 B`** (`-949,958 B`, **`-36.7%`**)
  - Exported dynamic symbols (`nm -D`): `493` → **`55`** (**`-88.8%`**; zero non-`me_*` leaks)
  - Verification: zero `miniexpr` compiler warnings, `379/379` `ctest` PASS (0.38s), `2/2` examples PASS, `4/4` `../c-blosc2` PASS (0.17s), 100% downstream symbol coverage for `../c-blosc2` and `../python-blosc2`.

### Session 6 — 2026-12-21 (review and validation)

The six review commits removed a net 1,001 lines from `src/` and 4,096 bytes from the stripped library. The set of 55 exported symbols stayed identical to Phase 5.

| Configuration or consumer | Result |
| --- | --- |
| GCC Release (default, AVX-512 fusion disabled, shared-only) | 379/379 each |
| Clang Release with SLEEF, TinyCC disabled | 287/287 |
| Clang Debug with ASan, UBSan, leak detection, SLEEF and TinyCC | 379/379 |
| Clang Release and sanitized Debug with SLEEF and TinyCC disabled | 286 passed in each, one expected SLEEF skip |
| Rebuilt C-Blosc2 against the installed library | 4/4 |
| Examples, installed CMake consumer, JavaScript install path and Node smoke test | Passed |

No miniexpr compiler warnings appeared. TinyCC and C-Blosc2 emitted existing warnings. Native Windows, macOS, ARM and WebAssembly execution and a full Python-Blosc2 wheel build remain unverified.

The optional Python-Blosc2 corpus comparison currently requests `on` and expects `jit=0`. Set `ME_DSL_JIT=0` for that comparison until it accepts the actual backend. All 89 native `on` cases passed with that override.

## Decisions

### Locked Decisions
1. **Drop both Legacy DSL and old classic API** (`me_compile`, `me_compile_nd`, `me_eval`, `me_eval_nd`, `me_eval_varlen`, etc.), keeping only the v1.0 `me_kernel` / `me_grid` / `me_reduce` API plus the small `miniexpr.h` compat subset used by `c-blosc2` 4.0 and `python-blosc2` `next`.
2. **SLEEF Option C**: Replace monolithic `functions-simd.c` + `src/sleef_compat/` with two isolated TUs (`src/simd/sleef_dp.c` and `src/simd/sleef_sp.c`) compiled with per-file target flags and driven by a single X-macro `math_ops.def` table.
3. **Reorganize `src/` into 6 subdirectories** (`core/`, `reduce/`, `simd/`, `dsl/`, `simd_jit/`, `jit/`), keeping public headers at `src/` root and moving `minctest.h` / `dsl_jit_test.h` into `tests/`.

### Questions resolved during implementation
- Python-Blosc2 defines `me_output_dtype` in `blosc2_ext.pyx`.
- The v1.0 examples cover formulas and Menudet. The benchmarks cover grids and core execution.
- All 37 SLEEF operations retain both `u10` and `u35` policies.
- The two legacy patches and two investigation notes remain untracked and unchanged.

## Notable Speedup Examples (Python / `python-blosc2`)

These Python-Blosc2 `next` examples illustrate the three largest gains in the original [C benchmark](../bench/benchmark_menudet_core.c) comparison. The timings cover the C kernels alone and use the three-run medians from Phase 0 and Phase 5. The longer comparison above found a smaller gain for direct arithmetic.

### 1. Streaming Pairwise Sum — **3.27× faster** (`12.48 → 3.82 µs/call`, `-69.4%`)
*Benchmark: `pairwise_sum_64k` (`41.99 → 137.29 GB/s` on 64K `float64` elements)*

```python
import numpy as np
import blosc2

x = blosc2.asarray(np.linspace(-1.5, 1.5, 65_536, dtype=np.float64))

# Uses c-blosc2's streaming me_pairwise_sum_{init,update,finish} path
total = x.sum()
```

**Why it got faster:**
- `me_pairwise_sum_update` in [`src/reduce/pairwise_sum.c`](../src/reduce/pairwise_sum.c#L459) now batches full 128-element leaves (up to 64 leaves at a time) through the AVX2 `me_pairwise_sum_leaves` + `me_pairwise_sum_append` fast path instead of invoking the per-leaf AVX2 helper + `vzeroupper` 512 separate times (bit-for-bit identical IEEE-754 result).
- [`src/core/x86_features.h`](../src/core/x86_features.h#L21-L87) replaced per-call `__thread` TLS lookups (`__tls_get_addr@plt`) and inlined `cpuid` with a `noinline` `me_detect_x86_simd()` + relaxed atomic cache.

### 2. Fused Transcendental Math (SLEEF) — **1.21× faster** (`56.59 → 46.89 µs/call`, `-17.1%`)
*Benchmark: `math_fuse_sleef_16k` (`6.95 → 8.39 GB/s` on 16K `float64` elements)*

```python
import numpy as np
import blosc2

x = blosc2.asarray(np.linspace(-1.5, 1.5, 16_384, dtype=np.float64))
y = blosc2.asarray(np.linspace(-1.0, 1.0, 16_384, dtype=np.float64))

@blosc2.menudet
def math_fuse(x, y):
    return sin(x) * cos(y) + exp(-x * x)

out = math_fuse(x, y)[:]
# Equivalent LazyExpr: blosc2.lazyexpr("sin(x) * cos(y) + exp(-x * x)", {"x": x, "y": y})[:]
```

**Why it got faster:**
- Phase 2 replaced the monolithic `functions-simd.c` with isolated per-precision SLEEF TUs ([`src/simd/sleef_dp.c`](../src/simd/sleef_dp.c), [`src/simd/sleef_sp.c`](../src/simd/sleef_sp.c)) driven by [`src/simd/math_ops.def`](../src/simd/math_ops.def), compiled with `-mavx2 -mfma -fno-fast-math -ffp-contract=off` and `EXPORT static` + `INLINE inline`. This lets the compiler inline the SLEEF kernels directly into each vector loop without cross-function/PLT call overhead inside L1-tiled fused math stages.

### 3. Direct SIMD Arithmetic Kernel — **1.11× faster** (`3.42 → 3.07 µs/call`, `-10.2%`)
*Benchmark: `arith_simd_16k` (`114.89 → 128.27 GB/s` on 16K `float64` elements)*

```python
import numpy as np
import blosc2

x = blosc2.asarray(np.linspace(-1.5, 1.5, 16_384, dtype=np.float64))
y = blosc2.asarray(np.linspace(-1.0, 1.0, 16_384, dtype=np.float64))

@blosc2.menudet
def arith_simd(x, y):
    return (x * 1.5 + y) * (x - y) + 0.25

out = arith_simd(x, y)[:]
# Equivalent LazyExpr: blosc2.lazyexpr("(x * 1.5 + y) * (x - y) + 0.25", {"x": x, "y": y})[:]
```

**How to interpret this result**

Phase 5 reduced dynamic exports from 493 to 55 and kept [`src/core/kernel.c`](../src/core/kernel.c) at `-O3` while compiling cold paths at `-Os`. The 30-run comparison measured 2.990 µs at baseline and 2.985 µs after review. Treat direct arithmetic performance as flat.

*(Honorable mention: #4 was `formula_interp_16k`, `x * 1.5 + y * 2.5` via the formula interpreter, at **1.08× faster** — `11.67 → 10.80 µs/call`, `-7.5%`.)*
