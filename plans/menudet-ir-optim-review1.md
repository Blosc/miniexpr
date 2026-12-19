# Review 1: plans/menudet-ir-optim.md

**Reviewed plan:** [menudet-ir-optim.md](menudet-ir-optim.md)
**Date:** 2026-12-19
**Context:** Checked against `miniexpr.codeberg` (`3194e1d`, branch `compute-migration`) and `minicc.codeberg` (`ffbb8ebf`, branch `next`).

Overall, [menudet-ir-optim.md](menudet-ir-optim.md) has strong engineering discipline: separating the three bets, insisting on a no-change baseline and stop-gates, respecting IEEE-754 strictness (flags, NaNs, signed zero, no unsafe hoisting), and using a break-even cost model (`prepare + N * warm_call`) are all the right instincts.

However, checking the plan against the actual code in `miniexpr.codeberg` and `minicc.codeberg` exposes several places where it duplicates existing machinery, targets the wrong starter workload, or commits to an awkward backend boundary.

## 1. The plan overlooks two existing flat-node IR/DAG paths — and `a + b` already bypasses MiniCC's scalar loop

Right now, the codebase **already has** two flat-instruction DAGs for elementwise Menudet expressions:

- **JIT arithmetic bridge** (`pj_arith_dag` in [src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c#L1850-L2400)), **enabled by default** (`ME_DSL_JIT_ARITH_BRIDGE != "0"`). It already builds a 64-node flat DAG with CSE (`pj_cse_equal`), uniform subtree hoisting, and temp-slot liveness allocation, and lowers it to strip-mined calls into host-compiled NEON/AVX2 kernels (`me_pj_arith_table` in [src/dsl_menudet_batch.c](../src/dsl_menudet_batch.c)).
- **Batch interpreter** (`p_batch_program` in [src/dsl_menudet_expr.c](../src/dsl_menudet_expr.c#L2380-L2435)), a 128-node flat IR with CSE, guards/masks, casts, and math dispatch to the exact same `dsl_menudet_batch_*` SIMD kernels — with **zero JIT compilation cost**.

**Why this matters:**

- Section 1's starter kernel (`return a + b` on contiguous FP32/FP64) *already* executes precompiled NEON/AVX2 `dsl_menudet_batch_add_*` under both the interpreter and default MiniCC. A new *scalar* ARM64 direct emitter in MiniCC will likely be **slower** than today's default path on `a + b`.
- Adding a new "lane program" creates a **third** parallel flat DAG alongside `pj_arith_dag` and `p_batch_program` (plus `me_dsl_jit_ir_program` in [src/dsl_jit_ir.h](../src/dsl_jit_ir.h)).

**Suggested improvement:**

- Include `p_batch_program` (interpreter) and `ME_DSL_JIT_ARITH_BRIDGE=0` vs `=1` as explicit baseline arms in Section 0.
- Pick a starter workload where the existing strip-mined batch bridge *actually* loses to Clang: fused compute-bound chains (e.g., Horner polynomials / >4 live temps where strip-mined `pj_tmp` buffers spill L1 bandwidth) and expressions with local variables, mixed types, or loops (like Mandelbrot) that disqualify `pj_arith_dag`.
- Plan to **evolve/unify `pj_arith_dag` (or `p_batch_program`)** rather than introducing a third IR.

## 2. Add a cheap "Phase 0.5" C-preamble cleanup before touching MiniCC

Compare how the two JIT codegens build C source:

- [src/dsl_jit_cgen.c](../src/dsl_jit_cgen.c#L3464-L3472) emits ~10 inline `typedef`s with **zero `#include`s**.
- [src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c#L2984-L3075) prepends `#include <stdint.h>`, `<limits.h>`, `<string.h>`, and `<math.h>` to every generated kernel, plus an unconditional 40-line `typedef struct me_pj_arith_table` and **both** `pj_unmasked` and `pj_masked` bodies (even when the masked body isn't needed or `pj_unmasked` used the arith bridge).

On macOS, opening and preprocessing `<math.h>` + `<string.h>` + `<stdint.h>` from disk inside `tcc_compile_string` can easily dominate MiniCC preparation time. Removing system `#include`s and unused declarations is a tiny, zero-risk control experiment that should happen right after Section 0's timing breakdown — before designing any IR or direct emitter.

## 3. Re-evaluate Section 3: wrapping `arm64-gen.c` is likely the worst of both worlds

Inspecting `../minicc.codeberg/arm64-gen.c` (lines 1–120), MiniCC's code generators are not modular instruction encoders:

- They rely heavily on compiler-wide globals (`USING_GLOBALS`, `vtop`/`SValue`, `cur_text_section`, `ind`) and serialize all compilations behind a process-global mutex (`ME_TCC_LOCK()` in [src/dsl_jit_backend_libtcc.c](../src/dsl_jit_backend_libtcc.c#L40)).
- `arm64-gen.c` only gives the allocator `v0–v7` and has **no NEON/SIMD emission at all** (and `x86_64-gen.c` has no AVX2). So building a private adapter over `arm64-gen.c` still leaves you writing raw vector instruction emitters to hit Section 5's SIMD target ("80% of vectorized Clang").

**Suggested improvement:** Frame Section 3 around a cleaner architectural fork:

- **Option A — Improve general C/loop codegen (if loops like Mandelbrot matter most):** Keep the C path and invest in small MiniCC register-allocation/loop improvements (or C shaping) so *all* kernels — including `for`/`while` loops and branches — benefit.
- **Option B — Tiny standalone JIT emitter for straight-line lane programs (if fused elementwise SIMD matters most):** Emit ARM64/NEON (fixed 32-bit encodings) directly into a W^X executable buffer (using a small shared `MAP_JIT`/`memfd`/icache helper, reusing MiniCC's `tccrun.c` memory logic at most). No `TCCState`, no `SValue` bridge, no `ME_TCC_LOCK()` serialization, sub-10µs compile time, and native NEON/AVX2 from the start.

## 4. Cut (or hard-gate) Bet 3 / Section 4 (Persisted optimized IR)

Section 4 spends ~50 lines specifying a wire format, versioned encoding, and security model for persisting optimized lane programs, even though the math almost certainly works against it here:

- Typing + CSE + constant folding on a ≤64-op straight-line expression in C takes microseconds — likely *less* than ZIP entry I/O + source hashing + validating untrusted IR bytes.
- Section 4's own trust rule (*"Compare regenerated canonical IR or require an explicitly trusted producer"*) negates any front-end savings on untrusted artifacts.
- Machine-code emission / W^X page mapping, not expression optimization, is what dominates preparation time for small kernels.

**Suggested improvement:** Trim Section 4 to a 3-line gate: *only revisit persisted IR if Section 0 proves front-end + portable optimization alone is a major fraction of preparation time (e.g., >30% or >1 ms).*

## 5. Smaller technical & workflow refinements

- **FP mode gate in `libtcc`:** [src/dsl_jit_backend_libtcc.c](../src/dsl_jit_backend_libtcc.c#L479) currently hard-rejects `fp_mode != ME_DSL_FP_STRICT`. Note this explicitly so comparisons involving Clang contraction/FMA don't accidentally hit fallback or mix modes.
- **Strict FP flags on SIMD tails:** In Section 5 ("SIMD maps"), explicitly require a **scalar cleanup tail** (not overlapping/masked vector ops) under strict FP mode, so inactive/duplicate lanes cannot pollute `FE_*` status flags, and keep strict `FMUL`+`FADD` separate from `FMLA`.
- **Two-tier benchmarking:** The Section 0 statistical protocol (30 independent cold-start pairs × 9 warm batches × 10+ array sizes + bootstrap CIs) is great for a final merge decision, but heavy for initial exploration. Splitting it into a **quick diagnostic profile** (1 machine, 3 kernels, phase breakdown + disassembly) to choose the architecture, followed by the full paired CI suite only for candidates worth keeping, will get you to the first real decision much faster.
