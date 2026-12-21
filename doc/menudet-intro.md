# Introduction to Menudet

**Menudet** is a little language for portable computation on arrays and tables.

While **Menudet** defines the portable language specification, syntax, and computational contract, **miniexpr** is its native C runtime implementation and JIT compiler.

---

## Status: Beta (Feature & API Freeze)

Menudet is currently at version **0.1 (beta)**.

Entering beta means that the core language grammar, public C APIs ([`me_validate_menudet()`](../src/miniexpr.h)), artifact formats, and numerical semantics are **frozen** for the 0.1 release line. Ongoing work during the beta period is dedicated to:
- Edge-case testing and numerical validation against NumPy 2.x.
- Performance optimization and vectorization.
- Multi-platform qualification across Linux, macOS, Windows (clang-cl), and WebAssembly (`wasm32`).

Once proven stable across all target environments, Menudet will transition to **1.0 (General Availability)** with long-term backward-compatibility commitments.

---

## What Does "Portable" Mean?

In Menudet, portability is realized across four fundamental dimensions:

### 1. Cross-Platform Numerical Determinism
Menudet defines arithmetic across x86-64, AArch64 and wasm32. Transcendental results may vary with the selected math library.
- Conforms to **NumPy 2.x** numerical promotion and computation rules.
- Eliminates host-compiler and hardware quirks (such as C undefined behaviors and CPU division traps).
- Enforces strict IEEE 754 rules: ties-even rounding for `round()` and `rint()`, deterministic signed zero handling, and defined NaN propagation.

### 2. Storage & Ecosystem Portability (Serialized Artifacts)
Menudet kernels can be serialized into standalone, self-contained JSON computational artifacts (see [doc/dsl-spec/artifact-0.1.md](dsl-spec/artifact-0.1.md)):
- Artifacts package the source code, typed signatures, constant bindings, and execution requirements.
- They can be embedded directly inside compressed data containers (such as **C-Blosc2** and **Python-Blosc2** arrays and tables).
- A kernel authored in Python can be saved inside a Blosc2 container and later evaluated natively in a pure C service, an embedded device, or in a web browser via WebAssembly without needing a Python runtime.

### 3. Backend-Agnostic Execution (Interpreter vs. JIT Parity)
- The **portable native interpreter** is the normative specification of the language.
- JIT compilers (TinyCC, system `cc`, or WASM) are optional acceleration engines that must produce output semantically identical to the interpreter.
- If JIT compilation is unavailable (for example, on locked-down environments that deny executable memory allocations / W^X, or on mobile/WASM sandboxes), Menudet kernels transparently fall back to the interpreter with no changes in results.

### 4. Sandboxing & Safety
The language limits what source programs can express. Hosts still control compiler settings and execution resources.
- No arbitrary pointer dereferencing or unmanaged memory allocation.
- No I/O, networking, or host environment side-effects.
- A configurable iteration cap for `while` loops.

---

## Robust Arithmetic & Defined Edge Cases

In standard C (ISO C99/C11), many common arithmetic edge cases trigger **Undefined Behavior (UB)** or hardware CPU faults (`SIGFPE`). In Menudet, every arithmetic operation is explicitly defined:

### Exact Integer Wrapping
- Signed integer overflow is undefined behavior in C (which permits compilers to optimize away overflow checks).
- Menudet guarantees exact **two's-complement modular arithmetic** across all integer types (`int8`, `int16`, `int32`, `int64` and unsigned types). Overflow wraps cleanly and deterministically.

### Defined Shift Behavior (`<<`, `>>`)
- In C, shift counts that are negative or $\ge$ bit width are UB (and on x86 hardware, the CPU masks shift counts modulo 32/64). Left-shifting negative numbers is also UB in C99.
- Menudet guarantees:
  - Shift counts $< 0$ or $\ge$ width produce `0` (for left shifts) or sign-extended `0` / `-1` (for right shifts).
  - Right shifts on signed negative numbers implement exact mathematical floor division by $2^{\text{count}}$, independent of compiler choices.

### Division-by-Zero & `INT_MIN / -1` Trap Safety
- **True division (`/`)**: Dividing integers with `/` promotes to `float64` (e.g. `5 / 2 == 2.5`), matching Python 3 and NumPy. Division by zero yields IEEE floating-point $\pm\infty$ or $\text{NaN}$ without terminating the process.
- **Floor division (`//`) and remainder (`%`)**: Dividing by zero returns `0`, matching NumPy array evaluation semantics.
- **The `INT_MIN / -1` trap**: In two's complement, `-INT_MIN` overflows positive range and triggers a CPU `SIGFPE` exception on x86. Menudet guards this boundary: `INT_MIN // -1` evaluates safely to `INT_MIN` with remainder `0`.
- **Divisor-sign modulo**: Menudet's `%` operator follows the Python/NumPy divisor-sign convention (e.g., `-5 % 3 == 1`), rather than C's truncation toward zero (which yields `-2`).

---

## Quick Start Example

A Menudet program consists of a single top-level `def` function:

```python
def normalize(x, mean, std):
    """Normalize input array, falling back to zero when variance is negligible."""
    if std > 1e-6:
        return (x - mean) / std
    return 0.0
```

### Preparing the function in C

The [complete C example](../examples/02_menudet_kernel.c) shows the preparation
and evaluation lifecycle. For `normalize`, supply `x` as a runtime input and
capture the two scalar parameters at preparation.

```c
double mean = 20.0, std = 5.0;
me_input_spec input = {"x", ME_FLOAT64, 0};
me_capture captures[] = {
    {{"mean", ME_FLOAT64, 0}, &mean, ME_CAPTURE_TYPED},
    {{"std", ME_FLOAT64, 0}, &std, ME_CAPTURE_TYPED}
};
me_signature sig = ME_SIGNATURE_INITIALIZER;
sig.inputs = &input;
sig.ninputs = 1;
sig.captures = captures;
sig.ncaptures = 2;
```

Pass `&sig` to `me_prepare_menudet` with version `"0.1"` and the source above.
The kernel copies the captures. Only `x` needs a buffer at evaluation.
For input `[10, 20, 30]`, the output is `[-2, 0, 2]`.

See the [programming guide](dsl-usage.md), [syntax reference](menudet-syntax.md),
[0.1 specification](dsl-spec/0.1.md) and [0.2 annotations](dsl-spec/0.2.md).
For serialization in a host application, see the [artifact format](dsl-spec/artifact-0.1.md).
