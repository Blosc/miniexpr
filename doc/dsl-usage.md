# Menudet kernel programming guide

The [complete C example](../examples/02_menudet_kernel.c) prepares a Menudet
function and evaluates it on a block of doubles. For the raw source contract
see [Menudet 0.1](dsl-spec/0.1.md) and [0.2 annotations](dsl-spec/0.2.md).

## Preparing and evaluating kernels

Declare runtime inputs and optional scalar captures in `me_signature`.
Together their names must match the function parameters. Call
`me_prepare_menudet` with the language version and raw source text.
Pass buffers to `me_eval_block` in signature input order. Captures are copied
at preparation and take no runtime buffer slots. Use `me_kernel_free` after
the last block. See [the kernel API](core-api.md) for descriptor details.

For a separate validation pass, include `miniexpr.h` and use
`me_validate_menudet` or `me_validate_menudet_ex`. Neither invokes a compiler.
Host applications handle the [JSON artifact format](dsl-spec/artifact-0.1.md).

## Runtime JIT Controls

Use source pragmas or API policy to control JIT behavior.

### Source pragmas

```python
# me:fp=strict
# me:compiler=tcc
# me:math=sleef
# me:ulp=u35
def kernel(x):
    return sin(x) + cos(x)
```

Supported values:
- `# me:fp=strict|contract|fast`
- `# me:compiler=tcc|cc`
- `# me:math=auto|system|sleef|accelerate`
- `# me:ulp=u10|u35` (SLEEF only; defaults to `u35`)

Only these pragmas are supported. See `doc/menudet-syntax.md` for exact pragma parsing rules.

Math-library selection is independent of floating-point mode. `auto` and
`system` both use the system math library; `auto` is the built-in default.
`scalar` remains an accepted environment-only spelling for forced system scalar
math. Explicit unavailable `sleef`/`accelerate` requests fail during preparation
instead of falling back to another library.

Eligible kernels can fuse arithmetic and accelerated math in a direct SIMD
plan. The interpreter also uses the prepared math backend. The TinyCC backend
supports strict floating point only. Select `cc` for `contract` or `fast`.

### Execution policy

Initialize `me_prepare_options` with `ME_PREPARE_OPTIONS_INITIALIZER`.
The default execution policy is `ME_EXEC_INTERPRET`. Select `ME_EXEC_AUTO` to
try direct SIMD for eligible expressions and prefer JIT for multi-statement
programs or explicit compiler pragmas. `ME_EXEC_PREFER_JIT` permits interpreter
fallback. `ME_EXEC_REQUIRE_JIT` fails preparation when JIT is unavailable.

Source pragmas take precedence over explicit preparation options. Enable
`inherit_environment` to inherit host math defaults. Use `ME_RUN_INTERPRET`
in `me_run_options` to bypass a prepared JIT on one call. To see the backend
used by that call, use `me_eval_block_backend`.

### Diagnostics

- Set `ME_DSL_TRACE=1` to print compile/JIT trace details to stderr.
- With `# me:compiler=cc`, runtime uses `CC` (default `cc`) and also honors `CFLAGS`.

## Practical Patterns

These patterns are usage-oriented. For strict language rules, see `doc/menudet-syntax.md`.

### Temporary variables and inference

Temporaries are inferred from the right-hand side expression.

```python
def kernel(x):
    temp = sin(x) ** 2
    return temp + cos(x) ** 2
```

If a later assignment gives the same local an incompatible dtype, compilation fails.

### Element-wise selection

Use `where(cond, a, b)` for element-wise branching:

```python
def kernel(x):
    return where(x < 0, 0, where(x > 1, 1, x))
```

### Index-aware kernels

Reserved symbols such as `_i0`, `_n0`, `_ndim`, and `_flat_idx` let you write position-aware kernels.

```python
def kernel(x):
    return x * _i0 / _n0
```

### Loops and control flow

`for` and `while` are supported. `while` loops are protected by a runtime iteration cap.

```python
def kernel(n):
    acc = 0
    for i in range(n):
        acc += i
    return acc
```

```python
def kernel(x):
    i = 0
    acc = 0
    while i < x:
        acc += i
        i += 1
    return acc
```

Conditions apply per element. A condition such as `block_any(x > 0)` makes
one decision for the active group.

## More Examples

```python
def poly(a, b, c, d, x):
    t1 = a * x + b
    t2 = t1 * x + c
    return t2 * x + d
```

## Performance Tips

1. Minimize temporaries when possible.
2. Prefer `where()` over branch-heavy logic for SIMD-friendly code paths.
3. Use reductions in stages instead of deeply nested reduction expressions.
4. Keep kernels simple and composable for easier JIT optimization.

## Limitations

For the canonical list, see `doc/menudet-syntax.md`.

Current high-level limits:
- No recursion
- `for` loops use `range(...)`
- Max 8 ND index dimensions (`_i0` to `_i7`)
