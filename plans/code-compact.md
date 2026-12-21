# Implementation Plan: `miniexpr` Reorganization & Compaction (`code-compact`)

## 1. Header & Goals

- **Branch**: `code-compact` (baseline commit `de0db95`)
- **Downstream targets**:
  - `../c-blosc2` (`compute-migration` branch — c-blosc2 4.0)
  - `../python-blosc2` (`next` branch)
- **Date initiated**: 2026-12-21

### Primary Goals

1. **Simplicity**: Converge on a single language and runtime — **Menudet (0.1/0.2) + formulas** exposed through the v1.0 `me_kernel` / `me_grid` / `me_reduce` APIs — with a clean subdirectory layout under `src/`.
2. **Code compactness**: Target a **~40–50% reduction** in non-table `src/` LOC (from `63,208` lines / `66,196` total across `80` files down to **~32,000–38,000** lines).
3. **Binary-size compactness**: Target a **~50–65% reduction** in stripped `.text + .rodata + .data` (from `~1.3 MB` down to **~450–650 KiB**) with **zero regression in hot-loop runtime performance**.

### Hard Invariants

- **Preserve 100% of the v1.0 public API used by `c-blosc2` (`compute-migration`) and `python-blosc2` (`next`)**:
  - Public installed headers remain at `src/` root (no downstream include-path churn):
    - `src/miniexpr_types.h`
    - `src/miniexpr_kernel.h`
    - `src/miniexpr_grid.h`
    - `src/miniexpr_reduce.h`
    - `src/miniexpr_numpy.h`
    - `src/miniexpr.h` (slimmed compatibility header retaining only `ME_VERSION_STRING`, `me_variable`, `me_jit_options`, `me_validate_menudet`, `me_validate_menudet_ex`, `me_register_wasm_jit_helpers`, `me_version`, and related public enums/structs still referenced by `python-blosc2` / `c-blosc2` or `miniexpr_kernel.h`).
  - **Verified downstream symbol inventory**:
    - `../c-blosc2` (`compute-migration`): 53 `me_*` references across `blosc/` and `include/`, 100% from `miniexpr_kernel.h`, `miniexpr_grid.h`, and `miniexpr_reduce.h` (plus `miniexpr.h` included in `b2nd-exec-api.c` and `miniexpr_types.h`). Zero calls to `me_compile*`, `me_eval`, `me_eval_nd`, `me_eval_varlen`, or Legacy DSL.
      - Kernel/grid: `me_prepare_formula`, `me_prepare_menudet`, `me_describe`, `me_describe_input_count`, `me_describe_input`, `me_eval_block`, `me_eval_block_backend`, `me_kernel_free`, `me_kernel_fp_mode`, `me_kernel_has_jit`, `me_kernel_is_partitionable`, `me_kernel_math_backend`, `me_kernel_sleef_accuracy`, `me_fp_scope_begin`, `me_fp_scope_end`, `me_grid_create`, `me_grid_describe_block`, `me_grid_eval_block`, `me_grid_free`.
      - Reductions/spans/sort: `me_reduce_accumulator_dtype`, `me_reduce_identity`, `me_reduce_store_scalar`, `me_sum_span`, `me_sum_masked_integer_span`, `me_sum_saturating_float_span`, `me_prod_span`, `me_truth_span`, `me_extrema_itemsize`, `me_extrema_span`, `me_argextrema_update`, `me_argextrema_merge`, `me_moments_span`, `me_moments_merge`, `me_moments_finish`, `me_moments_finish_signed`, `me_pairwise_sum_init`, `me_pairwise_sum_update`, `me_pairwise_sum_complex_update`, `me_pairwise_sum_complex_update_as`, `me_pairwise_sum_complex_update_cast`, `me_pairwise_sum_merge`, `me_pairwise_sum_finish`, `me_complex_map_span`, `me_scan_span_ordered`, `me_scan_span_c64_to_c128`, `me_scan_span_c128_to_c64`, `me_order_itemsize`, `me_argsort_refine`, `me_argsort_refine_key`, `me_argsort_refine_text`.
    - `../python-blosc2` (`next`): 21 `me_*` references across `src/`:
      - Kernel: `me_prepare_formula`, `me_prepare_menudet`, `me_describe`, `me_describe_input_count`, `me_describe_input`, `me_eval_block`, `me_kernel_free`, `me_kernel_entry_point`, `me_kernel_execution_kind`, `me_kernel_fp_mode`, `me_kernel_has_jit`, `me_kernel_inferred_dtype`, `me_kernel_is_partitionable`, `me_kernel_math_backend`, `me_kernel_sleef_accuracy`, `me_fp_scope_begin`, `me_fp_scope_end`.
      - Compat/NumPy/WASM: `me_validate_menudet_ex`, `me_register_wasm_jit_helpers`, `me_dtype_from_numpy` (`miniexpr_numpy.h`), `ME_VERSION_STRING`, `me_variable`, `me_jit_options`. (Also `me_output_dtype` in `blosc2_ext.pyx` — verify during Phase 1C whether that is local/Python-side or exported.)
- **Code & portability standards**:
  - K&R braces style (opening brace on the same line, closing brace on its own line) per `AGENTS.md`.
  - C99 compliance (`c_std_99`).
  - Maintain portability across Linux (x86-64/ARM64), macOS (ARM64/x86-64), Windows (`clang-cl`), and Emscripten/WASM32.
  - No new external dependencies.
- **Performance invariants**:
  - Preserve runtime performance on Menudet direct machine-code SIMD (AVX2, AVX-512, NEON), L1-tiled fused math/reduce plans, SLEEF / Apple Accelerate math dispatch, pairwise sum, and JIT backends (`cc`, `libtcc`, `wasm32`).

---

## 2. Verified Baseline Architecture (`de0db95`)

### Repository Totals

| Directory | Files | Lines | Role |
| --- | ---: | ---: | --- |
| `src/` | 80 | 66,196 | Core C library (`63,208` excluding `unicode_case_table.h`) |
| `tests/` | 243 | 35,377 | Unit, conformance, DSL, Menudet, JIT, SIMD, and regression tests |
| `bench/` | 32 | 10,610 | Performance benchmarks and parity profiler |
| `plans/` | 39 | 9,370 | Historical architecture, migration, and optimization notes |
| `doc/` | 31 | 5,299 | Public API specs, DSL/Menudet specs, and user guides |
| `examples/` | 22 | 3,049 | Standalone C usage examples |
| `cmake/` + `CMakeLists.txt` | 5 | 610 | Build options, SLEEF/TinyCC fetching, target & install wiring |

### `src/` Breakdown by Subsystem (80 files, 66,196 lines)

| # | Subsystem | Files | Lines | % of `src/` | Key Files |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | **Public Headers & Types** | 6 | 1,455 | 2.2% | `miniexpr.h` (418), `miniexpr_types.h` (41), `miniexpr_kernel.h` (316), `miniexpr_grid.h` (60), `miniexpr_reduce.h` (457), `miniexpr_numpy.h` (163) |
| 2 | **Classic Expression Engine & ND/Varlen** | 6 | 4,844 | 7.3% | `miniexpr.c` (2,979), `miniexpr_eval_reduce.c` (741), `miniexpr_eval_nd.c` (545), `miniexpr_eval_dsl_nd.c` (396), `miniexpr_varlen.c` (121), `miniexpr_internal.h` (62) |
| 3 | **Builtins, Parser, Vector Eval, Strings & Classic Reductions** | 4 | 13,590 | 20.5% | `functions.c` (10,136), `unicode_case_table.h` (2,988), `me_complex.h` (262), `functions.h` (204) |
| 4 | **SIMD / SLEEF Math Backend** | 10 | 5,970 | 9.0% | `functions-simd.c` (5,782), `functions-simd.h` (137), `sleef-config.h` (9), `sleef_compat/*.h` (42) |
| 5 | **v1.0 Kernel, Grid & Streaming Reductions** | 7 | 3,710 | 5.6% | `miniexpr_reduce.c` (1,247), `miniexpr_kernel.c` (997), `miniexpr_pairwise_sum.c` (787), `dsl_partition_internal.h` (295), `miniexpr_grid.c` (203), `miniexpr_grid_internal.h` (127), `miniexpr_kernel_internal.h` (54) |
| 6 | **Shared DSL Frontend, Compiler & Interpreter** | 14 | 10,579 | 16.0% | `dsl_compile.c` (3,742), `dsl_eval.c` (2,662), `dsl_parser.c` (2,151), `dsl_compare.c` (713), `dsl_compile_support.c` (400), `dsl_math_policy.c` (223), 8 headers (688) |
| 7 | **Legacy DSL JIT (IR + C Codegen)** | 4 | 5,729 | 8.7% | `dsl_jit_cgen.c` (4,408), `dsl_jit_ir.c` (1,146), `dsl_jit_ir.h` (121), `dsl_jit_cgen.h` (54) |
| 8 | **Menudet Typed Semantics, Batch & C-JIT Codegen** | 12 | 9,560 | 14.4% | `dsl_menudet_jit.c` (4,193), `dsl_menudet_expr.c` (3,138), `dsl_menudet_batch.c` (900), `dsl_menudet_types.c` (447), `dsl_menudet_reduce.h` (258), `dsl_menudet.c` (154), `dsl_menudet_batch_complex.c` (47), 5 headers (423) |
| 9 | **Menudet Direct Machine-Code SIMD & Fused Plans** | 6 | 6,588 | 10.0% | `dsl_menudet_avx2.c` (2,079), `dsl_menudet_neon.c` (1,875), `dsl_menudet_avx512.c` (1,589), `dsl_menudet_math_fuse.c` (807), `dsl_menudet_simd.h` (183), `dsl_menudet_x86.h` (55) |
| 10 | **Shared JIT Runtime, Cache & Backends** | 9 | 4,089 | 6.2% | `dsl_jit_backend_wasm32.c` (1,033), `dsl_jit_backend_libtcc.c` (612), `dsl_jit_runtime_host.c` (601), `me_jit_glue.js` (502), `dsl_jit_runtime_cache.c` (400), `dsl_jit_runtime_internal.h` (396), `dsl_jit_backend_cc.c` (381), `dsl_jit_bridge_contract.h` (84), `dsl_jit_runtime_nonhost.c` (80) |
| 11 | **Test Helpers inside `src/`** | 2 | 82 | 0.1% | `minctest.h` (63), `dsl_jit_test.h` (19) |

### Untracked / Stale Root Hygiene Items (Phase 0/1 cleanup)

- `vgcore.34734` (~8.5 MB)
- `vgcore.945177` (~117 MB)
- `p2.patch` (0 bytes)
- *(Note: inspect `p.patch`, `simd-cache-AB-bench.patch`, `PYTHON_BLOSC2_BUG_ANALYSIS.md`, and `plans/simd-cache-issues.md` before touching; only delete clearly stale scratch/core dumps with care.)*

### Test / Example / Bench Surface Classification (at `de0db95`)

- `tests/` (74 `.c` files):
  - **v1.0/Menudet-only (8)**: `test_dsl_menudet_neon.c`, `test_dsl_menudet_validation.c`, `test_grid_api.c`, `test_kernel_api.c`, `test_pairwise_sum_core.c`, `test_reduce_extrema.c`, `test_reduce_moments.c`, `test_scan_span.c`.
  - **Additional non-root suites**: `tests/interop/recipe-v2.c`, `tests/menudet-dsl/runner.c`, `tests/abi/kernel-v1.c`, `tests/test_me_jit_glue_smoke.js`.
  - **Legacy-API callers (66 `.c` files)**: mix of high-value Menudet/JIT/SIMD tests to migrate (`test_dsl_menudet_*`, `test_menudet_power.c`, `test_dsl_jit_runtime_cache.c`, `test_dsl_jit_libtcc.c`, `test_dsl_jit_side_module.c`, `test_simd_math.c`) and pure 0.x legacy tests to retire.
- `examples/` (20 `.c` files): all 20 currently use the legacy `me_compile`/`me_eval` API.
- `bench/` (28 `.c` files): 1 v1.0 (`benchmark_grid_api.c`), 27 legacy.

---

## 3. Target Reorganized `src/` Directory Layout

Public installed headers stay at `src/` root; private implementation modules move into 6 subdirectories; test-only headers move to `tests/`.

```text
src/
├── miniexpr.h                 # Slimmed compat header (ME_VERSION_STRING, me_variable, me_jit_options,
│                              #   me_validate_menudet[_ex], me_register_wasm_jit_helpers, me_version)
├── miniexpr_types.h           # Public dtype enum, version, FP flags
├── miniexpr_kernel.h          # Public v1.0 kernel API
├── miniexpr_grid.h            # Public v1.0 grid API
├── miniexpr_reduce.h          # Public v1.0 streaming reductions API
├── miniexpr_numpy.h           # Public NumPy dtype conversion helper
│
├── core/                      # Expression AST, parser, builtins, strings, kernel & grid APIs
│   ├── ast_parser.c           # Extracted from functions.c + miniexpr.c (parser, AST, builtins)
│   ├── builtins.h             # Builtin registry & AST declarations
│   ├── complex.h              # Moved from me_complex.h
│   ├── strings.c              # Extracted from functions.c (fixed-width string/bytes + me_menudet_string_*)
│   ├── unicode_case_table.h   # Generated Unicode case table (2,988L)
│   ├── kernel.c               # miniexpr_kernel.c (+ partition proofs)
│   ├── grid.c                 # miniexpr_grid.c
│   └── x86_features.h         # Single shared CPUID/AVX2/AVX-512 detection (replaces 3 copies)
│
├── reduce/                    # Streaming & block reductions
│   ├── reduce.c               # miniexpr_reduce.c
│   ├── pairwise_sum.c         # miniexpr_pairwise_sum.c
│   └── menudet_reduce.h       # dsl_menudet_reduce.h
│
├── simd/                      # Math backend (replaces 5.8kL functions-simd.c + sleef_compat/)
│   ├── math_ops.def           # Single X-macro table of the 37 Menudet math ops
│   ├── math_dispatch.h        # me_math_dispatch, policy & TLS accuracy API
│   ├── math_dispatch.c        # Dispatch init, Apple Accelerate X-macro wrappers, scalar bridge
│   ├── sleef_dp.c             # ~60L isolated SLEEF DP TU (-mavx2 -mfma -ffp-contract=off)
│   └── sleef_sp.c             # ~60L isolated SLEEF SP TU (-mavx2 -mfma -ffp-contract=off)
│
├── dsl/                       # Menudet frontend, compiler, interpreter, typed expr & C-JIT
│   ├── parser.h / parser.c    # dsl_parser.{h,c}
│   ├── compare.h / compare.c  # dsl_compare.{h,c} (chained comparisons)
│   ├── compile.h / compile.c  # Slimmed dsl_compile.c + dsl_compile_support.c (Menudet-only)
│   ├── eval.h / eval.c        # Slimmed dsl_eval.c (Menudet-only)
│   ├── config.h               # dsl_config.h
│   ├── math_policy.h / .c     # dsl_math_policy.{h,c}
│   ├── menudet_validate.c     # dsl_menudet.c
│   ├── menudet_types.h / .c   # dsl_menudet_types.{h,c}
│   ├── menudet_fp.h           # dsl_menudet_fp.h
│   ├── menudet_powi.h         # dsl_menudet_powi.h
│   ├── menudet_expr.h / .c    # Compacted dsl_menudet_expr.{h,c}
│   ├── menudet_batch.h / .c   # dsl_menudet_batch.{h,c} (+ batch_complex)
│   └── menudet_cgen.c         # Compacted dsl_menudet_jit.c (DAG/loop match + Menudet C codegen)
│
├── simd_jit/                  # Direct machine-code SIMD emitters & multi-stage fusion
│   ├── simd_jit.h             # dsl_menudet_simd.h + shared alloc_exec_mem + shared DAG liveness
│   ├── x86_enc.h              # Shared x86-64 GP/ModRM/SIB/jump encoder (AVX2 + AVX-512)
│   ├── avx2.c                 # dsl_menudet_avx2.c
│   ├── avx512.c               # dsl_menudet_avx512.c
│   ├── neon.c                 # dsl_menudet_neon.c
│   └── math_fuse.c            # dsl_menudet_math_fuse.c
│
└── jit/                       # Shared JIT runtime, cache & compiler backends
    ├── runtime.h              # Slimmed dsl_jit_runtime_internal.h (no legacy IR fields)
    ├── bridge_contract.h      # dsl_jit_bridge_contract.h
    ├── runtime_host.c         # dsl_jit_runtime_host.c + nonhost.c
    ├── runtime_cache.c        # dsl_jit_runtime_cache.c
    ├── backend_cc.c           # dsl_jit_backend_cc.c
    ├── backend_libtcc.c       # dsl_jit_backend_libtcc.c
    ├── backend_wasm32.c       # dsl_jit_backend_wasm32.c
    └── me_jit_glue.js         # me_jit_glue.js
```

Test-only headers moved out of `src/`:
- `src/minctest.h` → `tests/minctest.h`
- `src/dsl_jit_test.h` → `tests/dsl_jit_test.h`

---

## 4. Phased Execution Plan

Each phase ends with a clean build, passing tests, updated metrics in `plans/code-compact-progress.md`, and a phase-scoped commit.

### Phase 0: Clean Release Baseline & Measurement Harness

- Remove clearly stale root artifacts (`vgcore.34734`, `vgcore.945177`, 0-byte `p2.patch`).
- Configure a clean `Release` build (e.g. `build-compact/`).
- Measure and record exact baseline metrics in `plans/code-compact-progress.md`:
  - `src/` file count, total LOC, and non-table LOC (excluding `unicode_case_table.h`).
  - `size` output (`.text`, `.rodata`, `.data`, `.bss`) and stripped file size of `libminiexpr.so`, plus `libminiexpr.a` size and top `.o` contributors.
  - Baseline `ctest` pass/total count.
  - Confirm `../c-blosc2` (`compute-migration`) builds and passes its miniexpr/exec tests against baseline.

### Phase 1: Remove Legacy DSL & Old Classic API

**Estimated savings**: ~17,000–19,500 LOC, ~360–410 KiB stripped binary.

- **Sub-step 1A — Delete Legacy DSL JIT**:
  - Remove `src/dsl_jit_ir.c`, `src/dsl_jit_ir.h`, `src/dsl_jit_cgen.c`, `src/dsl_jit_cgen.h`, `src/miniexpr_eval_dsl_nd.c`.
  - Strip `ME_DSL_PROFILE_LEGACY`, `jit_ir`, legacy C codegen, and legacy vector-plan branches from `dsl_compile.c`, `dsl_eval.c`, `dsl_jit_runtime_internal.h`, `dsl_jit_runtime_host.c`, `dsl_jit_runtime_cache.c`, `dsl_jit_backend_wasm32.c`, and `miniexpr.c`.
- **Sub-step 1B — Delete Classic ND / Reduce / Varlen & Classic Evaluator**:
  - Remove `src/miniexpr_eval_nd.c`, `src/miniexpr_eval_reduce.c`, `src/miniexpr_varlen.c`.
  - Strip from `src/functions.c` and `src/miniexpr.c`:
    - `me_eval`, `private_eval`, `DEFINE_ME_EVAL` (12× `me_eval_<dtype>`, ~113 KiB `.text`)
    - Classic `eval_reduction` (998L, ~16 KiB `.text`) and per-dtype `reduce_*` helpers
    - Classic `eval_bool_expr` (~13 KiB `.text`)
    - Classic `DEFINE_INT_VEC_OPS`, `DEFINE_COMPARE_OPS`, `DEFINE_VEC_CONVERT` where unused by Menudet
    - Classic `me_compile*`, `me_eval_nd`, `me_nd_valid_nitems`, `me_eval_varlen`, `me_varlen_data_bound`, `me_print`, `me_expr_has_jit_kernel`, `dsl_is_candidate`, `dsl_wrap_expression_as_function`, and `compile_with_jit`
  - **Keep**: AST construction/free/parser, builtin metadata, `private_compile_profile_ex` (used by `me_prepare_formula` and `dsl_compile.c`), and the fixed-width string engine (`me_menudet_string_*`).
- **Sub-step 1C — Slim `src/miniexpr.h`**:
  - Retain only the compatibility subset used by `c-blosc2` / `python-blosc2`: `ME_VERSION_STRING`, `me_variable`, `me_jit_options`, `me_validate_menudet`, `me_validate_menudet_ex`, `me_register_wasm_jit_helpers`, `me_version`, and minimal typedefs/enums needed by `miniexpr_kernel.h` or downstream callers (audit `me_output_dtype` reference in `../python-blosc2/src/blosc2/blosc2_ext.pyx`).
- **Sub-step 1D — Update `tests/`, `examples/`, `bench/`, and `CMakeLists.txt`**:
  - Keep all v1.0 / Menudet tests: `test_kernel_api.c`, `abi/kernel-v1.c`, `test_grid_api.c`, `test_dsl_menudet_neon.c`, `test_dsl_menudet_validation.c`, `test_pairwise_sum_core.c`, `test_reduce_extrema.c`, `test_reduce_moments.c`, `test_scan_span.c`, `interop/recipe-v2.c`, `test_me_jit_glue_smoke.js`.
  - Update `tests/menudet-dsl/runner.c` to drop its legacy `me_compile_nd_jit`/`me_eval` path (and drop the 2 `native_audit_*` legacy tests in `tests/CMakeLists.txt`).
  - Migrate high-value Menudet/JIT/SIMD tests to `me_prepare_menudet` / `me_prepare_formula` / `me_eval_block` (or internal Menudet APIs where explicitly testing internals):
    - `test_dsl_menudet_checked.c`, `test_dsl_menudet_interp.c`, `test_dsl_menudet_types.c`, `test_dsl_menudet_weak_locals.c`, `test_menudet_power.c`
    - `test_dsl_jit_runtime_cache.c`, `test_dsl_jit_libtcc.c`, `test_dsl_jit_side_module.c`
    - `test_simd_math.c`
  - Retire pure 0.x legacy tests (`test_dsl_jit_ir.c`, `test_dsl_jit_codegen.c`, `test_varlen_output.c`, `test_nd.c`, and classic `me_compile`/`me_eval` tests not covering Menudet/v1.0).
  - Retire obsolete 0.x `examples/` and `bench/` targets (keep `benchmark_grid_api.c`; optionally migrate a small set of representative v1.0 examples/benchmarks — see Open Questions in progress doc).
  - Update `CMakeLists.txt` (`MINIEXPR_SOURCES`).

### Phase 2: Replace `functions-simd.c` with `src/simd/` (SLEEF Option C)

**Estimated savings**: ~4,500–5,200 LOC, ~50–75 KiB stripped binary, zero runtime perf loss.

Why Option C (two tiny isolated single-precision/double-precision TUs) over official SLEEF CMake or the current monolith:
- **License**: `LICENSE-SLEEF` is Boost Software License 1.0 — permits embedding, modifying, and redistributing in source or binary form with no copyleft (just retain license notice).
- **Binary size**: avoids SLEEF CMake's multi-ISA build (`SSE2` + `SSE4` + `AVX` + `AVX2` + `AVX2128`) and avoids exporting global `Sleef_*` symbols; compiling one precision per TU with `static` linkage lets the compiler dead-code-eliminate every uncalled SLEEF function before emitting `.o`.
- **Maintainability**: eliminates all 7 `src/sleef_compat/*.h` shims, `src/sleef-config.h`, and all `#define __AVX2__` / `#pragma GCC target` include hacks.
- **Cross-compile simplicity**: zero host codegen tools (`mkrename`, `mkdisp`, `mkalias`).

Tasks:
- Create `src/simd/math_ops.def`: single X-macro table of the 37 Menudet math ops from `dsl_math_dispatch.h` (`ME_MATHOP_ACOS`..`ME_MATHOP_POW`) mapping arity, enum name, libm name, SLEEF u10/u35 names, and Accelerate name.
- Create `src/simd/sleef_dp.c` (~60L) and `src/simd/sleef_sp.c` (~60L): each includes only ONE precision (`src/libm/sleefsimddp.c` or `src/libm/sleefsimdsp.c` + `rempitab.c`) and generates AVX2/AdvSIMD vector loops from `math_ops.def`.
- Configure per-file compiler flags in `CMakeLists.txt` via `set_source_files_properties`:
  - x86-64: `-mavx2 -mfma -ffp-contract=off` (Clang/GCC) or `/arch:AVX2 /fp:precise` (clang-cl).
  - ARM64: `-ffp-contract=off` (Clang/GCC) or `/fp:precise` (clang-cl).
- Create `src/simd/math_dispatch.h` and `src/simd/math_dispatch.c`: `me_math_dispatch_init`, Apple Accelerate X-macro wrappers, TLS active dispatch and ULP accuracy stack, and scalar lane-packing bridge.
- Remove dead classic-only SIMD glue: `vec_*_dispatch`, `vec_*_scalar`, global `vec_*_impl`, `me_init_simd_locked`, `vec_sin_cached`/`vec_cos_cached`, and non-Menudet ops (`exp10`, `sinpi`, `cospi`, `round`, `rint`, `fmax`, `fmin`, `ldexp`, `fma`, `sincos`).
- Delete `src/functions-simd.c`, `src/functions-simd.h`, `src/sleef-config.h`, and `src/sleef_compat/`.

### Phase 3: Reorganize `src/` into Subdirectories & Deduplicate Shared Helpers

**Estimated savings**: ~1,000–1,500 LOC, clean modular boundaries.

- Move all source/header files into `src/core/`, `src/reduce/`, `src/simd/`, `src/dsl/`, `src/simd_jit/`, and `src/jit/` per Section 3.
- Move `src/minctest.h` and `src/dsl_jit_test.h` to `tests/` (update test includes and `tests/CMakeLists.txt`).
- Split remaining `src/functions.c` into `src/core/ast_parser.c` (parser, AST, builtins) and `src/core/strings.c` (fixed-width string/bytes engine + `unicode_case_table.h`).
- Deduplicate shared helpers:
  - Remove/unify the 14 verbatim duplicated helpers between `miniexpr.c` and `dsl_compile.c` (`dsl_validate_cast_intrinsics_usage`, `dsl_collect_var_indices`, `dsl_is_reserved_name`, `dsl_expr_uses_identifier`, cast/dtype helpers).
  - Unify x86 CPUID/AVX2/AVX-512 detection into `src/core/x86_features.h` (replacing copies in `dsl_menudet_x86.h`, `functions-simd.c`, and `miniexpr_pairwise_sum.c`).
  - Unify identifier validation, dtype size/classification, and CSV splitting helpers.
- Slim `me_dsl_compiled_program` in `src/jit/runtime.h` (remove all legacy IR, vector-plan, and unused fields).
- Update `CMakeLists.txt` private include directories (public `src/` include path stays unchanged for downstream consumers).

### Phase 4: Compact Menudet C-JIT, Expression Evaluator & Direct SIMD Emitters

**Estimated savings**: ~3,500–5,500 LOC, ~80–120 KiB stripped binary.

- Extract `src/simd_jit/x86_enc.h` for shared x86-64 GP/ModRM/SIB/jump encoder primitives used by both `src/simd_jit/avx2.c` and `src/simd_jit/avx512.c`.
- Share executable-memory allocation (`alloc_exec_mem` / `free_exec_mem`), DAG use-counting/liveness (`peak_live`), and dtype-info helpers across `avx2.c`, `avx512.c`, and `neon.c` in `src/simd_jit/simd_jit.h`.
- Compact the largest Menudet code-size offenders using table-driven op/math/cast dispatch:
  - `src/dsl/menudet_cgen.c`: `pj_expr_impl` (currently 836L / 29 KiB `.text`) and `pj_prepare_source` (517L / 11 KiB `.text`).
  - `src/dsl/menudet_expr.c`: `p_type` (269L / 9.3 KiB), `p_eval` (312L / 7.8 KiB), and `p_batch_eval` (386L / 12.8 KiB).
  - Audit `src/dsl/menudet_batch.c` for unused strip kernels.

### Phase 5: Binary-Size Build Tuning & Full Downstream Verification

**Estimated additional savings**: ~150–250 KiB stripped binary.

- Introduce explicit `ME_EXPORT` macro and compile library targets with `-fvisibility=hidden` on GCC/Clang (Linux/macOS/WASM). Mark with `ME_EXPORT`:
  1. All public v1.0 & compatibility API functions (`miniexpr_kernel.h`, `miniexpr_grid.h`, `miniexpr_reduce.h`, `miniexpr.h`, `miniexpr_numpy.h`).
  2. All runtime bridge symbols resolved via `dlopen` / `cc` JIT (`dsl_menudet_*` bridge callbacks, `dsl_menudet_batch_*`, `dsl_jit_*` helpers). Verify with `kernel_api_require_jit` and `menudet_dsl_*_cc` tests.
- Enable dead-code section stripping:
  - Linux: `-ffunction-sections -fdata-sections` + `-Wl,--gc-sections`
  - macOS: `-ffunction-sections -fdata-sections` + `-Wl,-dead_strip`
  - Windows (`clang-cl`): `/OPT:REF` (**keep `/OPT:NOICF`** because builtin dispatch compares function-pointer identities)
- Apply `-Os` (or `/Os`) to cold compile-time-only TUs (`src/dsl/parser.c`, `compare.c`, `compile.c`, `menudet_validate.c`, `menudet_cgen.c`, `src/core/kernel.c`, `src/jit/*.c`), keeping hot runtime TUs (`src/simd/*.c`, `src/reduce/*.c`, `src/dsl/menudet_batch.c`, `src/dsl/menudet_expr.c`, `src/dsl/eval.c`, `src/simd_jit/*.c`) at `-O2`/`-O3`.
- Full verification:
  - Run complete `miniexpr` CTest suite (including `cc` JIT, `libtcc` JIT, direct SIMD, fused plans).
  - Run benchmarks (`benchmark_grid_api` and any migrated Menudet/SIMD benches) to confirm zero runtime perf regression.
  - Build and test `../c-blosc2` (`compute-migration`) and `../python-blosc2` (`next`) against the compacted library.
  - Record final before/after LOC and stripped binary sizes in `plans/code-compact-progress.md`.

---

## 5. Known Pitfalls & Guardrails

1. **`cc` JIT symbol resolution**: Linux uses `dsl_jit_cc_promote_self_symbols_global()` for `dlopen`ed compiled kernels. Under `-fvisibility=hidden`, every helper called by generated C bridge code must carry `ME_EXPORT`.
2. **Windows `clang-cl` `/OPT:NOICF`**: Builtin dispatch uses function-pointer addresses as operation identities; ICF must stay disabled unless identities are refactored to enum IDs.
3. **Strict FP compilation flags**: Retain `-fno-fast-math -ffp-contract=off` (or `/fp:precise`) on `menudet_batch.c`, `pairwise_sum.c`, `reduce.c`, `sleef_dp.c`, and `sleef_sp.c`.
4. **Separate structure from semantics**: Never mix numerical/semantic changes with structural compaction or file moves. Keep commits phase-scoped and green at every boundary.
5. **Multi-session handoff protocol**:
   - At the start of each session, read `plans/code-compact.md` and `plans/code-compact-progress.md`.
   - Complete one concrete sub-step or phase.
   - Run relevant builds/tests plus LOC and binary-size measurements.
   - Update `plans/code-compact-progress.md` (metrics ledger, checklists, session log, and any new decisions/blockers) before ending the session.
