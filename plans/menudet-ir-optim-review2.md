# Review 2: plans/menudet-ir-optim-v2.md

**Reviewed plan:** [menudet-ir-optim-v2.md](menudet-ir-optim-v2.md)
**Date:** 2026-12-19
**Context:** Checked against `miniexpr.codeberg` (`3194e1d`, branch `compute-migration`) and `minicc.codeberg` (`ffbb8ebf`, branch `next`).

[menudet-ir-optim-v2.md](menudet-ir-optim-v2.md) is a huge improvement — genuinely close to execution-ready.

What works really well now:

- Grounded in the existing `pj_arith_dag`, `p_batch_program`, and `dsl_menudet_batch.c` paths instead of inventing a third IR.
- Clean sequencing: fast single-machine Phase 0 diagnostic → cheap Phase 0.5 C-preamble cleanup → Phase 1 AOT fused NEON ceiling *before* writing any JIT emitter → clean fork between Phase 2 (standalone NEON emitter) and Phase 4 (general MiniCC work), without committing to both.
- Persisted IR properly demoted to a quantitative gate (`>30%` or `>1 ms`).
- Accurate codebase details (e.g., the `nitems < 32` cutoff in [src/dsl_menudet_expr.c](../src/dsl_menudet_expr.c#L2707) and the `ME_DSL_FP_STRICT` gate).

There are only **four remaining technical nuances** worth tightening (none of which should block starting Phase 0 right now):

## 1. Masked rebinding & per-call dispatch overhead in `src/dsl_eval.c`

In [src/dsl_eval.c](../src/dsl_eval.c#L1621-L1716):

- **No post-call fallback:** Once `program->jit_kernel_fn(...)` is called, any non-zero return is treated as an error (`ME_EVAL_ERR_INVALID_ARG`), not a decline-to-interpreter. Today's MiniCC path handles masked rebinding because the generated C emits *both* `pj_unmasked` and `pj_masked` behind one entry point. In Phase 2, an unmasked-only NEON emitter cannot "decline" from inside `jit_kernel_fn` — the eligibility/mask check has to happen **in `dsl_eval.c` before dispatch** (e.g., a separate fast-path function pointer that falls through to the interpreter or MiniCC when `descriptor->valid_mask != NULL`).
- **Short-call dispatch cost:** Every Menudet JIT call allocates `const void *inputs[ME_MAX_VARS + ME_DSL_MENUDET_JIT_EXTRA]` (~10 KB on the stack) and wraps execution in `dsl_menudet_fp_begin`/`end`. Worth noting under Phase 0's `Execution -> Bind inputs` so short-array (`n = 32`) overhead isn't misattributed to the inner loop.

## 2. Straight-line local variables are a high-ROI win for `pj_arith_dag`

[src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c#L2872-L2875) currently rejects `pj_arith_dag` whenever `p->block.nstmts > 1` or `p->n_locals > 0`. Real user kernels routinely write `t = a * x + b; return t * t + ...`, which today falls all the way back to scalar MiniCC. Supporting straight-line local assignments (simple symbolic substitution into the existing CSE DAG) widens eligibility for **both** the existing arithmetic bridge and any Phase 2 fused emitter with very little code — worth calling out explicitly in Phase 1 or Phase 3 rather than only as a Phase 0 comparison.

## 3. Executable-memory reality check for Phase 2

Phase 2 says *"Reuse established code allocation and cleanup facilities where compatible."* Worth noting upfront that `miniexpr` currently has **no** executable-memory allocator of its own — all of that lives inside `../minicc.codeberg/tccrun.c` (`mprotect` RW→RX + `__clear_cache`), tied to `TCCState`. If Phase 2 moves forward, it will either need a small (~50-line) W^X buffer helper in `miniexpr` (verifying `mprotect` RW→RX vs `MAP_JIT` + `pthread_jit_write_protect_np` on Apple Silicon, including under hardened Python runtimes) or a tiny exported buffer helper from `minicc`.

## 4. One small addition to Phase 0's polynomial/tree sweep

`pj_arith_dag` currently caps temporary buffers at **4 slots** (`free_mask = 0x0F` in [src/dsl_menudet_jit.c](../src/dsl_menudet_jit.c#L2198)). Including one expression tree that trips `too-many-temps` (5+ simultaneous live intermediates) in Phase 0 will show the exact cliff where the existing bridge falls back to scalar MiniCC.

## Bottom line

Don't bother writing a v3 before getting data. Fold these notes in (or keep them as implementation reminders) and go run **Phase 0 + Phase 0.5 + Phase 1** — the measurements will settle every remaining design question.
