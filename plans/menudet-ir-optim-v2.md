# Menudet optimization v2 — faster preparation and fused arithmetic

**Status** — proposed experiment. This revision follows the
[original plan](menudet-ir-optim.md) and [first review](menudet-ir-optim-review1.md).
It supersedes the proposed implementation sequence. Keep both earlier documents
for the rationale and alternatives.

## The first decision

Measure three ordinary Menudet kernels on the M4 Pro. Determine which cost
matters most for the actual workloads and take the smallest profitable step.

| Observation | Next experiment |
|---|---|
| First use is slow, warm execution is competitive | Reduce generated C and measure compiler setup and relocation |
| Chained arithmetic loses throughput as intermediate traffic grows | Test a fused loop against the existing arithmetic bridge |
| Loops with branches lose most of their time in scalar code | Improve generated C, then consider a localized MiniCC change |
| Existing paths are competitive at realistic call counts | Keep them and publish the measurements |

These outcomes can coexist. Prioritize improvements by time saved over a
realistic number of calls. Each phase should leave a working implementation
and a decision to proceed, change direction or stop.

## Working branches and scope

Develop on a new `menudet-ir` branch in each sibling checkout. MiniExpr starts
from `compute-migration` and MiniCC from `next`. Planning references are
MiniExpr `3194e1d` and MiniCC `ffbb8ebf`. Record the actual full revisions,
build settings and local changes when starting. Preserve the existing
checkouts if another task is using them. From the common parent, with clean
checkouts available for development, the initial commands are

```sh
git -C miniexpr.codeberg switch -c menudet-ir compute-migration
# When the first MiniCC experiment is justified
git -C minicc.codeberg switch -c menudet-ir next
```

Resume an existing experiment branch if one is already present. Keep the
baseline builds separate and use local source overrides. Verify the loaded
MiniCC library path and revision. No downstream pin changes, new dependencies
or public backend selection options are needed for the experiment.

- **MiniExpr** owns the first experiments, eligibility, arithmetic semantics,
  code generation, fallback, measurements and any specialized emitter.
- **MiniCC** owns improvements to general C compilation and scalar code
  generation. Change it only after isolating a compiler bottleneck.
- **C-Blosc2 and Python-Blosc2** supply later end-to-end workloads. Keep the
  existing execution API and storage formats intact.

## Start with the two existing execution representations

Read these paths before adding structures or passes.

| Existing implementation | Capabilities to reuse |
|---|---|
| [JIT arithmetic bridge](../src/dsl_menudet_jit.c) | `pj_arith_dag` holds up to 64 nodes. It shares common expressions, identifies uniform work, tracks temporary lifetimes and emits strip-mined calls to host kernels. |
| [Batch interpreter](../src/dsl_menudet_expr.c) | `p_batch_program` supports up to 128 instructions, including guards, conversions and math operations. It avoids native compilation, with its own build and dispatch costs. |
| [Host arithmetic](../src/dsl_menudet_batch.c) | Precompiled arithmetic kernels supply the existing SIMD baseline on supported hosts. |
| [Statement IR](../src/dsl_jit_ir.h) | Existing control-flow representation for its supported profiles. Trace the actual path before attributing costs to it. |
| [Embedded compiler](../src/dsl_jit_backend_libtcc.c) and [runtime](../src/dsl_jit_runtime_host.c) | Strict floating-point admission, compiler lock, in-memory compilation, relocation and process-cache ownership. |
| [System compiler](../src/dsl_jit_backend_cc.c) | External compiler invocation, native shared library and separate disk-cache behavior. |

The arithmetic bridge is enabled by default for eligible native TCC kernels.
It currently requires a single return, no locals and a compatible strict
expression, among other checks. The batch evaluator declines inputs below
32 items and some layouts and masks. Trace both decisions. A requested
backend alone does not identify the inner loop that actually ran.

**Provisional IR decision.** Use the existing arithmetic DAG as the input
to a fusion experiment. Keep the batch interpreter independent. Share an
operation or helper only if the two implementations have identical semantics
and the change removes duplication. Avoid a third DAG, general-purpose SSA,
a new parser and a persistent representation in the first implementation.

## Phase 0 — quick diagnostic on one machine

Begin with one worker, release builds, FP32 and contiguous independent inputs.
Keep the CPU and math policy fixed. Use the existing kernel API and
[math benchmark](../bench/benchmark_dsl_jit_math_kernels.c) as a starting
point. Inspect the [Mandelbrot benchmark](../bench/benchmark_dsl_jit_mandelbrot.c)
for the loop workload. Confirm its language version and execution path.
If it exercises a different DSL profile, keep it as a separate compiler
control and add a supported Menudet loop for the comparison.

### Three kernels

| Kernel | Purpose | What to verify |
|---|---|---|
| `return a + b` | Positive control for dispatch, preparation and memory bandwidth | Eligible batch and JIT paths call existing arithmetic kernels. A short scalar call may follow a different route. |
| Horner polynomial with one array and uniform coefficients | Expose repeated temporary reads and writes in a single eligible return | Start with three stages, then vary depth. Check DAG node count, uniform inputs, temporary slots and observed bridge selection. |
| Mandelbrot or an equivalent bounded loop with an escape condition | Expose branch, register and loop costs outside the arithmetic bridge | Match iteration counts, coordinate generation, dtype and escape policy. Check code generation and fallback. |

For a three-stage polynomial, use `return ((a*x + b)*x + c)*x + d` with
typed, runtime uniform coefficients. Keep one return expression. Verify
the output type and inspect the generated code for accidental constant
folding. Later compare an equivalent expression with explicit locals.
Horner stresses a dependency chain. A separate tree such as
`(a*b+c)*(d+e)` stresses simultaneous live values. Vary these independently.

Start with 32, 1024 and 65536 elements and one larger working set exceeding
the last-level cache for the two arithmetic cases. Use a smaller fixed image
and iteration limit for the branch-heavy case. Compare identical inputs and
outputs across arms. Run a few independent fresh processes and warm batches
to find the dominant costs. Reserve confidence-bound decisions for Phase 5.

### Required comparison arms

1. Typed interpreter, recording whether the batch path actually ran.
2. Embedded MiniCC with `ME_DSL_JIT_ARITH_BRIDGE=1`.
3. Embedded MiniCC with `ME_DSL_JIT_ARITH_BRIDGE=0`.
4. Clang O3 with `-fno-vectorize -fno-slp-vectorize`.
5. Clang O3 with normal vectorization enabled.

Use separate processes and caches per arm. Set `ME_BENCH_COMPILER=tcc`
or `cc` where the driver supports it. Verify the compiler identity,
effective flags and actual dispatch. Record rejected bridge reasons and
unexpected fallback. If both bridge settings take the same route, label
that case as a control. Inspect assembly for actual SIMD instructions.

Run two distinct comparisons. The public Menudet call measures total user
cost with the appropriate generated code for each backend. A standalone
comparison compiles the **same scalar C loop** in MiniCC and Clang with
matching signatures and inputs. It isolates compiler differences from
MiniExpr's helper selection. Inspect the host SIMD helper as well as the
generated caller when the bridge is active.

The embedded backend currently accepts strict FP only. Match rounding,
contraction, exceptional values, math provider and observable flags. Disable
contraction for strict scalar and vector comparisons. Check emitted assembly
and numerical results. If a compiler cannot vectorize while preserving the
required semantics, label that ceiling accurately. Keep any fast-math run
separate and never use it as the correctness reference.

### Attribute first-use and warm costs

Collect exclusive timings where possible and report overlapping phases
as inclusive. Use an uninstrumented end-to-end control.

| Stage | Measurements |
|---|---|
| Menudet preparation | Parse, validate, resolve types, build DAG, generate C and count generated bytes |
| Compiler | Wait for the process-global lock, initialize state, register symbols, compile the string, relocate, bind symbols and release the lock |
| External compiler | Process launch, compilation, file I/O and shared-library loading where separable |
| Execution | Bind inputs, first invocation, repeated bound calls, new binding and process-cache hit |
| Resources | Code bytes, temporary slots, bytes per strip, allocations, process memory and source lines changed |

Separate first-ever library initialization, a new expression in an initialized
process, a repeated expression and repeated execution of a bound handle.
Record a disk-cache hit only for a backend that actually supports one.
Measure lock wait separately from compiler work. Add a concurrent preparation
probe only if real callers contend. Avoid timing each lane or relying on
subtraction of noisy totals.

**First deliverable.** One table of phase times and warm throughput, selected
routes, annotated assembly for the add and polynomial, the cost of each
additional polynomial stage, and a recommendation for the next experiment.
No new IR or native emitter is needed to reach this decision.

## Phase 0.5 — shrink the generated C before changing the compiler

Compare the preamble in [Menudet codegen](../src/dsl_menudet_jit.c) with
[existing compact codegen](../src/dsl_jit_cgen.c). Measure one change at a
time on the three kernels and keep generated source samples outside Git.

1. Count includes, expanded declarations, helper bodies and calls. Measure
   the time spent handling headers in the actual embedded compiler.
2. For a minimal arithmetic kernel, emit only the necessary types and
   declarations. Keep system headers where their types, limits, macros,
   prototypes or semantics are required. Verify widths and calling conventions
   on each target. Avoid substituting guessed host typedefs.
3. Omit unused helper declarations and tables when no generated path refers
   to them. Preserve the full ABI layout of any table accessed by offset.
4. Measure the cost of generating masked and unmasked bodies. A later binding
   may supply a mask. Retain both paths unless a specialization can enforce
   its contract and select a compatible fallback before any output write.
5. Check codegen revision and cache invalidation when generated code or
   binding assumptions change. Exercise both cache misses and hits.

Compare source length, cold preparation, compiler lock duration and warm
execution. Re-run representative math, comparison, mask and mixed-type cases
to catch missing declarations. Treat the speedup as unknown until measured.
If this resolves the observed latency problem, retain the small change and
reassess the case for more compiler work.

## Phase 1 — measure fusion potential using existing code

For each eligible arithmetic expression, report DAG size, strip length,
temporary count, uniform operations and number of host kernel calls. Sweep
chain depth and live-value count independently. Include sizes around the
actual strip boundaries. Current FP32 and FP64 strips are 1024 and 512
elements respectively.

Compare the bridge against a hand-written fused scalar loop and a fused NEON
loop compiled ahead of time, first as benchmark fixtures. Use the same
input layout, strict semantics and output ownership. Include a variant with
the same binding overhead as the bridge to distinguish loop savings from
setup savings. An existing compiler can establish this ceiling before any
machine-code emitter is written.

For `(a*b+c)*(d+e)`, four separate binary FP32 passes would read or write
12 values per element. A fully fused loop can use five input loads and one
output store. That is 48 versus 24 bytes of explicit lane traffic under
those assumptions. These are estimates of load/store work. Cache reuse,
uniform operands and compiler decisions determine actual memory traffic.
Do not infer a 2× speedup or a particular cache miss rate from this model.

**Decision.** If the fused reference cannot materially improve warm time
over the fastest compatible existing route, stop the fusion work. If one
common pattern accounts for the benefit, try one precompiled fused helper
first. If many expression shapes benefit, consider Phase 2. If branch-heavy
kernels dominate, proceed directly to Phase 4.

## Phase 2 — smallest fused NEON prototype

Keep this behind a private experimental switch in MiniExpr. Start with one
known expression shape, contiguous disjoint FP32 arrays, one worker, a single
output and no mask or callbacks. Use `a+b` for correctness and the polynomial
or arithmetic tree for the performance decision. Add FP64 only after FP32
passes. Do not silently override an explicitly selected backend.

### Provisional lowering contract

Consume the validated `pj_arith_dag` in topological order while it is alive.
Use existing node IDs and child references. A conceptual lowering for the
arithmetic tree is shown below. This is a debug listing of the existing
nodes and their uses, with no new serialized instruction format.

```text
inputs     a b c d e     contiguous f32
result     out           contiguous f32
domain     [0, count)    independent elements

v0 = mul(a, b)
v1 = add(v0, c)          last use of v0
v2 = add(d, e)
v3 = mul(v1, v2)         last uses of v1 and v2
store(out, v3)
```

- Start with loads, stores, addition, subtraction and multiplication.
  Admit uniform coefficients only when their typed representation is known.
  Treat runtime scalars as bindings. Add division separately after checking
  exceptional values. Decline all other operations initially.
- Reuse the DAG's use counts where possible. Map live values to a bounded
  set of vector registers and recycle a register only after the final use.
  Existing temporary slots describe strip buffers, so verify their lifetime
  assumptions before reusing them. Decline excess pressure before execution.
  No general register allocator or spill framework in this phase.
- Emit a vector loop with four FP32 lanes and scalar cleanup for the tail.
  Under strict FP use separate multiply and add. Never evaluate padded,
  masked or duplicate lanes. Preserve observable flags, signed zero, NaNs,
  subnormals and the caller's floating-point environment.
- Check count width, pointer ranges, alignment requirements, aliasing,
  layout, capabilities, mask and numerical policy on every binding.
  Handle zero elements without touching input or output. Keep unsupported
  bindings on the existing path. Propagate execution errors without replay.
- Reuse established code allocation and cleanup facilities where compatible.
  Verify executable-memory policy, write-to-execute transitions, instruction
  cache synchronization, ABI preservation, lifetime under concurrent calls
  and cleanup on failure. If this requires a new runtime subsystem, stop and
  compare the precompiled-helper alternative before proceeding.
- Keep generated code process-local. Never import native instructions from
  an artifact. Account for emission, memory setup, binding, caching and
  teardown in the timings. Sub-10 µs preparation is a hypothesis to test.

MiniCC's ARM64 emitter currently depends on compiler state, the value stack
and scalar register conventions. Do not wrap it by default. Compare the
cost of a small independent emitter with any genuinely reusable helpers.
Keep the original C path available throughout. If a prototype requires
substantial duplicate backend machinery, report the cost and stop for review.

## Phase 3 — broaden only the profitable arithmetic subset

1. Extend from a fixed shape to other eligible arithmetic DAGs. Exercise
   repeated subexpressions, constants, runtime uniforms and FP64.
2. Validate real expression coverage and the distribution of compilation
   costs. Include tiny arrays where setup can outweigh vectorization.
3. If justified, implement the same subset for x86-64 AVX2. Check CPU and
   OS support, ABI differences and tails. Measure on Zen 4 and the
   i9-13900K, reporting P-core and mixed-core runs separately.
4. Consider masks, conversions, reductions or bounded loops individually.
   Each needs a demonstrated workload, explicit semantics and a comparison
   against existing optimized paths. Preserve reduction order by default.

Keep the interpreter and WASM routes working. Verify platform fallback
without requiring executable memory or a new compiler. Defer AVX-512, new
WASM emission and broad control-flow support until justified independently.

## Phase 4 — independent MiniCC investigation for general kernels

This work can precede Phase 2 when the baseline favors it. Use a loop with
local variables and a branch-heavy kernel such as Mandelbrot. Examine
generated C alongside ARM64 and x86-64 disassembly. Start with one measured
source of redundant loads, stores, conversions, address calculations or
branch overhead. Check [earlier codegen results](tcc-friendly-codegen.md)
before retrying an optimization.

Try C shaping in MiniExpr first. If identical C exposes a recurring compiler
problem, isolate it in a small standalone MiniCC test. Inspect `tccgen.c`,
`arm64-gen.c` and `x86_64-gen.c`. Prefer one local instruction selection,
register reuse or addressing improvement. Validate unrelated C inputs,
build time, code size and MiniCC's own tests. Keep Menudet-specific
knowledge out of the compiler. Compare all four combinations of original
and modified MiniExpr and MiniCC to attribute gains.

## Phase 5 — qualification for candidates worth keeping

- Run clean Release builds on native macOS ARM64, Linux ARM64 and both
  x86-64 machines. Use comparable Clang flags on each machine. Run the
  relevant MiniExpr and MiniCC suites and existing JIT parity checks.
  Include supported Windows and WASM configurations for portability.
- Cover FP32 and FP64, lengths 0 and 1, lane and strip boundaries plus or
  minus one, odd counts, 31/32/33, cache-resident and streaming sizes.
  Add masks with invalid inactive operands, overlapping views, changes
  between successive bindings, extreme finite values, cancellation,
  infinities, signed zeros, subnormals and NaNs. Check output sentinels,
  result bits where specified, diagnostic flags and actual backend choice.
- Use baseline-versus-baseline controls, then balanced alternating pairs on
  a quiet host. Start with 30 fresh-process pairs and nine warm batches.
  Report medians, cold p95, per-kernel paired ratios and one-sided 95%
  upper bounds from paired resampling. Add pairs for noisy controls.
  Keep all observations. Report failed and inconclusive cases separately.
- Record preparation µs, ns per element, effective GB/s, code size, peak
  memory, accepted fraction, reasons for declining and net source lines
  by repository. Include all retained compiler and runtime machinery.
- After single-worker validation, measure real compressed C-Blosc2 and
  Python-Blosc2 computations using identical data, grids, compression,
  worker allowances and output allocation. Include concurrent compilation
  of independent expressions and reuse of the same kernel across chunks.

### Decision criteria

Evaluate total time as `prepare + N * warm_call`. When a candidate costs
more to prepare but runs faster, the crossing point is the extra preparation
time divided by the saving per call. Check measured totals at 1, 10, 100
and 1000 calls. Report dominance or uncertainty when no reliable positive
crossing exists. Analyze fresh preparation and cache hits separately.

Provisional research targets, subject to baseline calibration:

| Metric | Target |
|---|---|
| Correctness and fallback | All required contracts pass, including rebinding and failed preparation |
| Preparation | At most 20% above current embedded MiniCC, preferably faster |
| Simple scalar and chained arithmetic | 85% and 70% respectively of matched scalar Clang throughput |
| Memory-bound and fused SIMD cases | 90% and 80% respectively of matched vector Clang throughput where achievable |
| Existing fast paths | Flag upper bounds above 5% regression. Calibrate an absolute budget for short calls before comparing candidates |
| Maintenance | Report additional lines, platform-specific code and new assumptions for each independent gain |

A Clang target alone cannot justify a change. Compare against the fastest
compatible existing MiniExpr path and require a practical end-to-end win.
Keep raw timings, generated sources, binaries and profiles outside the
repositories. Publish concise comparisons and reproducible commands.

## Deferred question — persistent optimized IR

Reopen only if typing and portable optimization consume a material share
of preparation, provisionally over 30% or 1 ms, and realistic reuse can
recover ZIP access, validation and binding costs. Measure before designing
a format. Keep [canonical Menudet source](../doc/dsl-spec/artifact-0.1.md)
and existing trust requirements. A content digest alone cannot establish
semantic equivalence. No persistent IR or embedded binary is planned here.

## First review packet

Deliver the Phase 0 table, the preamble experiment, the fused reference
ceiling and a short recommendation for the next investment. Include a
no-change option. Do not implement both a specialized emitter and a
general compiler optimization simply because both appear in this plan.
