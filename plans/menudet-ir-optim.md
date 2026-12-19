# Faster Menudet kernels with a small, optimized IR

**Status** — proposed experiment. The instruction set, ownership boundaries,
performance targets and storage layout below are provisional. No public API,
artifact schema or native ABI changes are implied.

## Question and decision

How close can MiniCC get to Clang's numerical throughput while keeping its
short time to first result? Start with one ordinary Menudet expression on
Apple ARM64. Measure the value of each step independently. If a smaller
change to emitted C achieves the same result, keep that change and stop.

There are three separate bets.

1. An existing typed expression can become a compact, optimizable loop.
2. Lowering that loop directly can save enough C generation, parsing and
   register traffic to justify a second native path.
3. Reusing the **optimized portable loop** on another process or machine
   can save more time than reading, validating and binding it costs.

Each bet has its own comparison. A useful native path can ship without
persistence. A useful portable optimization can stay on the C path.

## Branches and responsibilities

Start development in the sibling Codeberg checkouts. These commands are
for the start of implementation, from their common parent. Check for local
edits and existing branches first. If the branch exists, resume it. Keep
any running migration work on its existing checkout until it is safe to
switch, or use a separate worktree.

```sh
git -C miniexpr.codeberg switch -c menudet-ir compute-migration
git -C minicc.codeberg switch -c menudet-ir next
```

At planning time the bases were MiniExpr `3194e1d` and MiniCC `ffbb8ebf`.
Record the actual full revisions used for every comparison. Keep clean
builds of both bases. Start with MiniExpr alone. Create the MiniCC branch
when backend instrumentation or emission work starts. Keep both changes
independently buildable. Use a local MiniCC source override during development
and check which library is actually loaded. Do not change downstream pins.

| Owner | Work |
|---|---|
| MiniExpr | Benchmark harness, eligibility, typed lowering, portable optimization, binding checks, numerical policy, fallback and optional persistence |
| MiniCC | Measure compiler phases, assess emitter reuse, implement the smallest private target-specific code generation interface that earns its cost |
| C-Blosc2 and Python-Blosc2 | Later integration checks on ordinary array calls. Consider a separate optional TreeStore entry only after a successful persistence trial |

MiniCC should have no dependency on Menudet, its type system or its stored
format. Prefer a private call boundary over a new exported compiler API.
Leave current interpreter, system compiler, TCC and WebAssembly paths usable.
No new compiler dependency is required to consume a kernel.

## 0. Establish the baseline before changing code generation

Read these files first.

- [Earlier TCC experiments](tcc-friendly-codegen.md) record the loop-index
  width improvement and unsuccessful temporary extraction. Preserve the
  former and avoid repeating the latter without new evidence.
- [Statement IR](../src/dsl_jit_ir.h) already represents typed statements,
  blocks and control flow. Some expression fields hold generated C text.
  [Menudet lowering](../src/dsl_menudet_jit.c) consumes typed expressions
  with conversions. Trace the actual path for each workload. Reuse typed
  nodes before C generation and leave existing statement handling alone.
- [TCC backend](../src/dsl_jit_backend_libtcc.c),
  [external compiler](../src/dsl_jit_backend_cc.c) and
  [runtime](../src/dsl_jit_runtime_host.c) separate compilation, cache lookup
  and execution. Check the actual entry signatures, masks, math callbacks,
  count widths and semantic profile. A legacy three-argument entry and
  a typed Menudet entry are distinct contracts.
- Start from [math kernels](../bench/benchmark_dsl_jit_math_kernels.c),
  [index variables](../bench/benchmark_dsl_jit_index_vars.c) and
  [Mandelbrot](../bench/benchmark_dsl_jit_mandelbrot.c). Add a small
  ordinary elementwise workload using the existing kernel API. Verify
  each benchmark reaches the intended Menudet path and record the backend
  actually used. Count unexpected fallback as a failed experiment.

Build matched Release configurations. From MiniExpr, a starting point is

```sh
cmake -S . -B /tmp/menudet-ir-build -DCMAKE_BUILD_TYPE=Release \
  -DMINIEXPR_BUILD_TESTS=ON -DMINIEXPR_BUILD_BENCH=ON \
  -DMINIEXPR_ENABLE_TCC_JIT=ON \
  -DFETCHCONTENT_SOURCE_DIR_TINYCC="$(cd ../minicc.codeberg && pwd)"
cmake --build /tmp/menudet-ir-build --parallel
ctest --test-dir /tmp/menudet-ir-build --output-on-failure
```

Use distinct build and cache directories for each variant. Confirm the
override in the configure log, library path and runtime trace. Use
`ME_BENCH_COMPILER=tcc` and `ME_BENCH_COMPILER=cc` where supported.
Check the resolved external compiler and effective flags. Keep the same
math provider, ABI, alignment, floating-point policy and input buffers.

### Two comparisons answer different questions

1. **Compiler quality.** Capture the same small C loop and compile it with
   current MiniCC, experimental MiniCC and Clang at O0, O1, O2, O3 and
   O3 with `-fno-vectorize -fno-slp-vectorize`. Use matching CPU features
   and contraction settings. Confirm scalar and vector code in disassembly.
   Use identical standalone entry signatures. If backend-specific helpers
   prevent source reuse, isolate the loop body and report the difference.
2. **User cost.** Run the same Menudet source through the interpreter,
   current embedded MiniCC, experimental path and system Clang. Include
   initialization and first binding. Measure the external compiler process,
   file I/O and loader separately when possible. Keep relaxed math in its
   own comparison and never use it as the strict correctness reference.

Measure fresh-process first use, new kernel in an initialized process,
in-process cache hit, fresh-process persistent hit where supported, and
repeated execution of an already bound kernel. MiniCC currently compiles
and relocates in memory. The system compiler's shared-library disk cache
is a different path. Do not count a process-cache hit as compilation.

Time validation and parsing, typing, existing lowering, optional IR passes,
C generation, compiler setup, `tcc_compile_string`, `tcc_relocate`,
symbol binding, first call and steady-state calls. Instrument inside MiniCC
only if the aggregate compile phase matters. Parsing and emission can be
interleaved, so use exclusive samples or counters and avoid double counting.
Measure uninstrumented end-to-end time as a control.

**First decision.** If the generated C already spends most of its time
moving data, try a compute-heavy chain before concluding there is no
opportunity. If setup dominates, test smaller generated declarations,
compiler initialization and cache reuse first. Record a no-change baseline.

## 1. Smallest end-to-end experiment

Use the implicit element loop of a Menudet kernel returning `a + b`.
This avoids introducing general user-loop analysis. Start with homogeneous
FP32, then FP64. Use two contiguous equal-length inputs and a distinct
contiguous output, one worker, no mask, callbacks, indices or reductions.
Start on the M4 Pro. Admit only the signature and numerical policy tested.

1. Match the typed return expression. Check final conversion, iteration
   domain, count range, layout and possible overlap at the layer that
   has the actual buffers. A kernel prepared for one binding must still
   validate a later binding. Delegate uncertain cases to existing execution.
2. Produce a flat list of operations for one lane. Keep the loop implicit.
   Print a deterministic debug listing in the test harness. Validate the
   list and evaluate it against the existing typed interpreter in tests.
   No production IR interpreter is needed for this experiment.
3. Emit the equivalent scalar C loop through existing machinery as a
   control. Compare it with today's generated C. Introduce direct ARM64
   emission for this single loop only after measuring the control.
4. Verify the proposed backend ran. Check result bits, observable floating
   flags and bounds, including an empty input. Measure cold and warm cost.
   Extend to subtraction, multiplication and division one operation at a
   time. Division needs separate exception and policy checks.

Keep the experiment private and opt-in. Unsupported cases must decline
before a write. Preserve explicit backend requirements and diagnostics.
After execution starts, propagate errors without replaying the operation.
Do not change existing cache behavior for ordinary kernels.

## Preliminary IR proposal

Call this a **lane program** in the experiment. It describes the calculation
for one element, repeated across a runtime extent. It is an internal view
of a restricted typed expression. Revisit the design after the first three
kernels. Start in memory, with no serialization code.

| Component | Initial representation |
|---|---|
| Domain | One independent lane per logical element, extent supplied at binding |
| Interface | Ordered input slots, one output, dtype, scalar or contiguous access, semantic profile and floating-point policy |
| Constants | Typed exact bit patterns, introduced when needed. Runtime parameters stay distinct from constants |
| Values | Instruction positions are virtual value IDs. Every operand refers to an earlier value |
| Operations | Input load, scalar parameter, constant, add, subtract, multiply, divide and one final output store |
| Bounds | Checked counts and slot indices. Cap instructions, constants, storage and live values before allocating |
| Derived information | Uses, last use, invariant values and allowed parallel lanes. Recompute cheaply when loading |

The first program needs only two loads, one add and a store. A later
example for `t = a * scale + offset` followed by `return t * t + a * scale`
could look like this after eliminating the repeated multiplication.

```text
domain    elementwise(n)
input     a       contiguous f32
parameter scale   f32
parameter offset  f32
output    out     contiguous f32

%0 = param.f32 scale
%1 = param.f32 offset
%2 = load.f32  a
%3 = mul.f32   %2 %0
%4 = add.f32   %3 %1
%5 = mul.f32   %4 %4
%6 = add.f32   %5 %3
store.f32 out %6
```

The example assumes the typed tree already resolved both scalars to FP32.
Retain all rounding boundaries. A repeated expression may be shared only
when evaluation and diagnostic semantics permit it. The loop template
owns the index, loads the current lane and advances by the element width.
No addresses, physical registers, host function pointers, ISA-specific
instructions, unchecked offsets or arbitrary calls appear in this program.

Start with an ordinary C array of small records. A conceptual record has
an opcode, result type, two operand IDs and an optional slot or immediate
index. Use the existing dtype and operator vocabulary where it fits.
An output store consumes a value and terminates the program. Require
defined inputs, valid operand types, one final store and an exact output
type. No general control-flow graph, phi nodes, parser or allocator
framework. Add a new operation only for a measured kernel that needs it.

## 2. Retain the useful work of optimization

Try each transformation independently. Compare the same program before
and after the transformation with the same backend. Start with arithmetic
chains and a three-term polynomial. Add captured scalar parameters and
exact typed literals. Track how much compilation and execution time each
pass contributes.

| Optimize once, where legal | Decide on the consuming machine |
|---|---|
| Resolve types and explicit conversions | Select instructions and supported CPU features |
| Share repeated pure expressions and loads | Allocate registers, spill or rematerialize |
| Fold exact constants and remove identities proven safe | Choose addressing modes, alignment handling and pointer increments |
| Mark invariants and identify independent iterations | Choose scalar or SIMD width, unrolling and tail strategy |
| Remove unused work without losing observable effects | Bind math helpers and select a compatible calling convention |

Preserve NaNs, signed zero, infinities, exceptions, subnormal handling,
rounding and evaluation order under the active policy. For example,
`x * 0` is unsafe to replace in general. Never hoist potentially trapping
arithmetic out of an empty or masked loop. FMA contraction and reassociation
need explicit permission. Keep strict and relaxed results separate.

Use a linear scan to compute last uses. For tiny expressions, a bounded
local search for a duplicate may beat a hash table. Measure both pass time
and code size before adding infrastructure. Prefer deriving liveness at
load time unless profiling shows that storing it materially helps.

## 3. Direct native lowering

Inspect MiniCC's `arm64-gen.c` and `x86_64-gen.c` with `tccgen.c`,
`tcc.h` and `tccrun.c`. Trace `load`, `store`, `gen_opf`, function
prologue and epilogue, branch patching, register ownership and relocation.
These are internal compiler routines. Establish how much depends on
`SValue`, parser state and global compiler state before designing a bridge.

- First try existing emission helpers behind one private adapter. Measure
  an addition loop with the normal kernel ABI, count guard and return code.
  Reuse existing code allocation, relocation, executable-memory transitions,
  instruction-cache flushes, symbol lifetime and cleanup.
- Let MiniExpr translate the lane operations. MiniCC needs only the target
  operations and their operands. Avoid coupling it to a persisted format.
  If direct reuse would require reconstructing a C parser or a second full
  compiler, compare a small improvement to generated C and reconsider.
- Reuse registers after the final use. Start with a conservative live-value
  limit and decline before emission when pressure exceeds it. Add spills
  only when useful expressions justify them. Check ABI-preserved registers,
  stack alignment, state cleanup, concurrent builds and handle lifetime.
- Compare assembly for reloads, spills, redundant conversions, branches,
  address calculations and loop-invariant work. For a simple add, separate
  loop overhead from the two input loads, arithmetic and output store.
- Benchmark three paths on the same input. Use original generated C,
  optimized lane program through C, and the same program through direct
  emission. Include translation time in every fresh compilation measurement.

Port the scalar path to x86-64 after ARM64 shows value. Test both Zen 4
and the i9-13900K. Compare each machine to its own Clang baseline.
Keep the existing WebAssembly backend as a correctness and portability
control. A new WASM emitter is outside the initial experiment.

## 4. Optional persistence trial

Start only after small arithmetic loops and portable passes are useful.
Measure the in-memory optimized program first, then a standalone sidecar,
then a disposable ZIP-backed TreeStore. No change to the canonical
[Menudet artifact](../doc/dsl-spec/artifact-0.1.md) is required for trials.

Store **the result of portable optimization**, before target selection.
Keep canonical source, signature, captures and numerical policy. An
illustrative optional sibling is `kernels/<name>/optimized.ir`. Keep
local native binaries and compiler caches out of this representation.

- Prototype a versioned encoding with fixed byte order, bounded lengths,
  exact constants and explicit operation/type codes. Never dump a C struct.
  Include IR version, semantic and optimizer revisions, required capabilities
  and a digest over canonical source plus all semantics-affecting inputs.
  Exclude actual addresses, machine-dependent widths and runtime dimensions
  unless explicitly specialized and checked when binding.
- Treat imported bytes as untrusted. Validate lengths and integer arithmetic
  before allocation, then opcodes, types, operands, slot bounds, output and
  work limits. Recheck alignment, overlap, extents and capabilities for
  every binding. Ignore serialized claims about safety or independence.
- A digest detects staleness. It cannot establish that an arbitrary IR
  implements the accompanying source. Default to compiling canonical source
  for untrusted bundles. Compare regenerated canonical IR or require an
  explicitly trusted producer before permitting reuse without regeneration.
  Include the cost of the chosen policy in the timing.
- A missing, stale, malformed or incompatible optional entry must leave a
  valid source artifact executable through the original path. Preserve
  required-backend errors. Reject invalid canonical artifacts normally.
  Reading metadata must never execute a kernel.
- Test ARM64 producer to x86-64 consumer and the reverse. Include previous
  versions, missing sidecars, malformed references, changed constants,
  policy mismatches, empty arrays and a different chunk grid. Compare
  results and diagnostics with a fresh source build on the consumer.

Measure artifact bytes, producer overhead, ZIP read, validation, binding,
lowering, relocation and first execution. Compare source-only, freshly
optimized in-memory IR, imported optimized IR through C and imported IR
through direct emission. If validation or I/O cancels the benefit, keep
the useful in-memory optimization and drop persistence.

## 5. Expand only after the previous step pays for itself

| Increment | First test | Stop or admission condition |
|---|---|---|
| Register reuse | `a*b+c`, Horner polynomial, repeated subexpression | Fewer reloads with correct rounding and low compile cost |
| Portable optimization | Literal and runtime scale, repeated pure arithmetic | Distinct gains over the same unoptimized emitter |
| SIMD maps | FP32 then FP64, NEON then AVX2 | Prove independent lanes and safe tail handling. Keep scalar fallback |
| Reductions | Sum then dot product | Preserve ordered accumulation by default. Separate permissive policies |
| Predicates | Select, then masked arithmetic | Inactive lanes must not read invalid memory or raise exceptions |
| Explicit loops | Small fixed trip counts, then bounded index expressions | Prove bounds and independence. Retain existing handling for uncertain loops |
| Nested loops and stencils | Two-dimensional indexing, neighbor loads | Require measured demand and safe boundary rules |
| Complex workloads | Math calls and Mandelbrot | Use as controls until a small extension has a clear payoff |

Never silently widen the initial language. Compare a Menudet-level change
with a MiniCC-level change independently. No requirement to complete the
later rows if the small subset covers most of the useful work.

## Measurement protocol and acceptance

Start single-threaded on the M4 Pro. Run on a quiet machine. On Intel,
separate P-core and mixed-core results. Record hardware, OS, compiler and
library revisions, flags, CPU capabilities, math policy and cache settings.
Keep generated files, profiles, raw JSON and disassembly outside the repos.

- Use 0, 1, odd sizes, vector-width neighbors, 32, 256, 4096, 65536 and
  1M elements. Add an input set exceeding the machine's last-level cache.
  Report total working-set bytes across all arrays. Include at least one
  compute-bound polynomial alongside the bandwidth-bound addition.
- Check normal and exceptional values, cancellation, subnormals, signed
  zeros and tail sentinels. Compare bits and flags for strict basic
  arithmetic against established typed semantics. Specify tolerances
  before measuring relaxed cases. Test mismatched dtype, masks, strides,
  aliases, unsupported profiles, rebinding and failure before output.
- Consume results outside the timed interval. Calibrate baseline against
  itself, then alternate baseline and candidate in balanced pairs. Start
  with 30 independent pairs and nine warm batches per arm. Use separate
  processes for cold starts. Report medians, p95 cold latency, paired
  ratios and bootstrap confidence intervals. Add pairs when inconclusive.
- Record microseconds per compile phase, ns per element, effective GB/s,
  emitted bytes, allocation volume, peak memory, eligible fraction,
  fallback reason and lines added by repository. Include per-kernel
  results and geometric means. Never combine cold and warm scores.
- After scalar and SIMD checks, run ordinary C-Blosc2 and Python-Blosc2
  workloads with one worker and normal concurrency. Keep data, compression
  parameters, grids and memory limits fixed. Separate kernel throughput
  from decode, scheduling and output cost.

Use the simple cost model `T(N) = prepare + N * warm_call`. For two
backends A and B, report the positive crossing point when it exists as
`(prepare_B - prepare_A) / (warm_A - warm_B)`. Report dominance or
uncertainty when the denominator is zero or indistinguishable from noise.
Use a separate model for cache hits. Include cases with 1, 10, 100 and
1000 calls to check the model against measured totals.

### Initial research targets

- Preserve all required numerical behavior and ordinary fallback paths.
- Keep fresh preparation within 20% of current embedded MiniCC, ideally
  faster. Report whether it remains at least 10 times as fast as an
  external Clang invocation with all process costs visible.
- Aim for 85% of scalar Clang O3 throughput on simple arithmetic and
  70% on chains. Aim for 90% of Clang on bandwidth-bound cases and 80%
  of vectorized Clang for eligible SIMD kernels.
- Treat a 2–5× reduction in preparation time from optimized IR reuse as
  a hypothesis. Require an end-to-end win for realistic short calls
  before proposing a permanent format.
- Flag established fast paths with a paired upper confidence bound above
  5% regression. For very short calls, set an absolute noise budget from
  baseline calibration before comparing changes.

These targets guide experiments. At each checkpoint report the speed
gain, compilation cost, additional source lines, portability limits and
the simplest alternative. Retain a change only when it has a repeatable
benefit worth the maintenance cost.

## First review deliverable

Bring back a timing breakdown, annotated assembly for add and one
polynomial, numerical and fallback test results, and a table comparing
current MiniCC, the smallest C codegen improvement, direct scalar lowering
if justified, and scalar and vector Clang. State which cost dominates.
Recommend one next step or stop. Defer a public backend API, stable IR
encoding, general-purpose optimization framework and downstream package
changes until the measurements justify them.
