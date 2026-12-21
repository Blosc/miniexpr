# 1.0 C API boundary and migration

The following headers define the 1.0 embedding surface. Rebuild clients when
moving from 0.x or an earlier alpha.

| Header | Contract |
| --- | --- |
| `miniexpr_types.h` | Explicit dtype numbers 0–15, version macros and FP flags. |
| `miniexpr_kernel.h` | Typed signatures/captures, preparation, describe/eval/free, invocation-local execution policy. |
| `miniexpr_grid.h` | Storage-neutral geometry, block description, padded evaluation and destruction. |
| `miniexpr_reduce.h` | Streaming pairwise sums, reductions, scans and ordering helpers. |
| `miniexpr.h` | Menudet validation, JIT option types, WebAssembly helper registration and version information. |

## Migrating from the classic API

| Removed interface | Current approach |
| --- | --- |
| `me_compile` for expressions | Supply typed inputs in `me_signature` and call `me_prepare_formula`. |
| Full DSL and `me_compile_nd_jit*` | Port the function to Menudet and pass its language version and `me_prepare_options` to `me_prepare_menudet`. |
| `me_eval` | Pass sized buffers and a `me_block` to `me_eval_block`. |
| `me_compile_nd`, `me_eval_nd`, `me_nd_valid_nitems` | Create a separate `me_grid`. Use `me_grid_eval_block` and `me_grid_describe_block`. |
| `me_eval_varlen`, `me_varlen_data_bound` | Use fixed-width strings or bytes and pack variable-length output in the host. |
| `me_get_last_error_message` | Pass a caller-owned `me_error` to preparation and evaluation. |
| `me_free` | Release the handle with `me_kernel_free`. |

Review source semantics during migration. The old callback and closure mechanism
has no equivalent in Menudet. Use Menudet block reductions or the reduction
helpers for explicit groups. Formula preparation rejects reductions and
coordinate context. See the [kernel and grid guide](core-api.md) for details.

## ABI and visibility

`me_status` numbers are fixed at 0 and -1 through -6. Buffer views passed by
value have fixed pointer/size layouts. Extensible descriptors cross the ABI by
pointer, retain fixed minimum prefixes and default absent suffixes. Reserved
bytes must be initialized to zero and may not be reused as future fields.
Current and frozen-caller tests cover these rules on native and WASM32 builds.
Invocation-local interpreter selection and its explicit reserved tail are part
of the v1 `me_run_options` prefix.

The installed headers mark public functions with `ME_EXPORT`. ELF and macOS
builds hide compiler, evaluator and SIMD internals. Internal tests link a static
archive, including a private one in shared-only test builds. Windows retains
`WINDOWS_EXPORT_ALL_SYMBOLS` and `/OPT:NOICF` because builtin dispatch uses
function addresses to distinguish operations.

Source-language versions (0.1/0.2), JSON artifact format 0.1, b2o record versions,
and `ME_KERNEL_API_VERSION` are independent. Standard Blosc2 builds retain the
v1 Menudet JSON reader. The structured v2 fixture subset and its explicit limits
are documented in [recipe interoperability](recipe-interop.md).
