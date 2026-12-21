# Menudet 0.1 source conformance

These raw native sources exercise [Menudet 0.1](../../doc/dsl-spec/0.1.md),
not Python authoring and not exported artifacts. The typed interpreter is the
admission and execution baseline. Optional compiler/JIT preferences must fall
back before execution; they are not required-JIT certification.

Each `.txt` fixture contains whitespace-delimited fields:

1. Outcome (`ok`, `ok_exact`, `compile_error`, `eval_error`), input dtype,
   output dtype, element count and input count.
2. Input names in evaluation order.
3. One row per element: input values followed by expected output. Error cases
   use zero output placeholders.

The runner supports up to 4096 lanes, 32 inputs, Boolean, int32/int64 and
float32/float64 transport. Inputs currently share a dtype; the output may differ.
Boolean tokens are 0/1 and integers are parsed exactly, including values above
2**53. Integral outputs compare exactly. Floating comparisons use relative plus
absolute tolerances of 1e-6 (float32) or 1e-12 (float64); `ok_exact` compares
finite values exactly. Signed zero, infinity sign and NaN classification are
checked. This transport subset is not the complete language dtype matrix.

The identity conversion fixtures cover output conversions; arithmetic/cast,
predicate, local, masked control-flow, loop cap and missing-return cases exercise
operand-driven computation followed by final output conversion. Modular strong
integer arithmetic, checked weak/range conversion, mixed signed/unsigned typing,
reductions, fixed strings and ND
coverage also live in the native portable type/interpreter/artifact unit tests.
The historical `audit/` fixtures use the retired full DSL and are excluded.

```sh
build/tests/menudet_dsl_runner tests/menudet-dsl/affine.dsl tests/menudet-dsl/affine.txt off
```

The runner prepares kernels with `me_prepare_menudet`. Policies `off`, `default`
and `on` select `ME_EXEC_INTERPRET`, `ME_EXEC_AUTO` and `ME_EXEC_PREFER_JIT`.
After preparation succeeds, the first output line reports the backend used by
`me_eval_block_backend`. A JIT invocation prints `jit=1`. All other invocations
print `jit=0`, including interpreter fallback.

CTest supplies loop caps and isolated caches. Python can opt into these fixtures
with `MINIEXPR_MENUDET_CORPUS` and `MINIEXPR_MENUDET_RUNNER`. Set `ME_DSL_JIT=0`
for clients that require interpreter output even when requesting `on`.
Local results do not certify other platforms or universal numeric accuracy.
