/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#ifndef MINIEXPR_H
#define MINIEXPR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "miniexpr_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Public compatibility header retained for c-blosc2 4.0 / python-blosc2.
 * New embedding code uses miniexpr_kernel.h, miniexpr_grid.h, and
 * miniexpr_reduce.h directly. */

/* Internal eval block size (elements). Compile-time fixed. */
#ifndef ME_EVAL_BLOCK_NITEMS
#define ME_EVAL_BLOCK_NITEMS 4096
#endif

/* Maximum number of variables supported in a single expression. */
#ifndef ME_MAX_VARS
#define ME_MAX_VARS 128
#endif

/* Enable internal eval blocking for large chunks (1 = on, 0 = off). */
#ifndef ME_EVAL_ENABLE_BLOCKING
#define ME_EVAL_ENABLE_BLOCKING 1
#endif

/* Opaque expression node handle. */
typedef struct me_expr me_expr;

enum {
    ME_VARIABLE = 0,

    ME_FUNCTION0 = 8, ME_FUNCTION1, ME_FUNCTION2, ME_FUNCTION3,
    ME_FUNCTION4, ME_FUNCTION5, ME_FUNCTION6, ME_FUNCTION7,

    ME_CLOSURE0 = 16, ME_CLOSURE1, ME_CLOSURE2, ME_CLOSURE3,
    ME_CLOSURE4, ME_CLOSURE5, ME_CLOSURE6, ME_CLOSURE7,

    ME_FLAG_PURE = 32,
    ME_FLAG_FLOAT_MATH = 64
};

/* Variable definition with per-element byte size (required for ME_STRING/ME_BYTES).
 * For numeric types, itemsize can be 0 to use the default dtype size.
 * For function/closure entries (ME_FUNCTION* / ME_CLOSURE*), dtype is the return type. */
typedef struct me_variable {
    const char *name;
    me_dtype dtype;
    const void *address;
    int type;
    void *context;
    size_t itemsize;
} me_variable;

/* Per-compilation JIT settings. Strings are borrowed only for the duration of
 * the call. NULL strings and -1 booleans use environment/built-in defaults.
 * Existing nonempty environment overrides take precedence. */
typedef struct me_jit_options {
    const char *compiler;
    const char *cflags;
    const char *cache_dir;
    int trace;
    int compiler_output;
    const char *math_backend;
} me_jit_options;

/* Menudet 0.1/0.2 kernel profiles, independent of package/JIT versions. */
#define ME_MENUDET_DSL_VERSION "0.1"
#define ME_MENUDET_DSL_ANNOTATED_VERSION "0.2"
#define ME_NUMPY_MENUDET_DSL_VERSION ME_MENUDET_DSL_VERSION
#define ME_MENUDET_DSL_VALIDATION_DESCRIPTOR_VERSION 1

typedef enum {
    ME_MENUDET_SUCCESS = 0,
    ME_MENUDET_ERR_VERSION = -1,
    ME_MENUDET_ERR_SIGNATURE = -2,
    ME_MENUDET_ERR_SOURCE = -3,
    ME_MENUDET_ERR_UNSUPPORTED = -4,
    ME_MENUDET_ERR_OOM = -5
} me_menudet_status;

typedef struct {
    int line;    /* 1-based source location, or 0 for non-source diagnostics. */
    int column;
    char message[256];
} me_menudet_error;

typedef enum {
    ME_MENUDET_CARDINALITY_INFER = 0,
    ME_MENUDET_ELEMENTWISE = 1,
    ME_MENUDET_BLOCK_SCALAR = 2
} me_menudet_cardinality;

typedef struct {
    size_t struct_size;
    unsigned version;
    size_t output_itemsize; /* Exact positive byte width for strings; numeric 0 or dtype width. */
    int ndim;              /* Logical rank, required when source uses reserved ND symbols. */
    me_menudet_cardinality cardinality;
} me_menudet_validation_descriptor;

ME_EXPORT me_menudet_status me_validate_menudet(const char *source, const char *version,
    const me_variable *inputs, int ninputs, me_dtype output_dtype,
    me_menudet_error *error);

ME_EXPORT me_menudet_status me_validate_menudet_ex(const char *source, const char *version,
    const me_variable *inputs, int ninputs, me_dtype output_dtype,
    const me_menudet_validation_descriptor *descriptor, me_menudet_error *error);

/* SIMD precision options for transcendentals. */
typedef enum {
    ME_SIMD_ULP_DEFAULT = 0,
    ME_SIMD_ULP_1 = 1,
    ME_SIMD_ULP_3_5 = 2
} me_simd_ulp_mode;

/* JIT policy for kernel preparation/evaluation. */
typedef enum {
    ME_JIT_DEFAULT = 0,
    ME_JIT_AUTO = 3,
    ME_JIT_ON = 1,
    ME_JIT_OFF = 2
} me_jit_mode;

#ifndef ME_SIMD_ULP_DEFAULT_MODE
#define ME_SIMD_ULP_DEFAULT_MODE ME_SIMD_ULP_3_5
#endif

/* Host-registered wasm32 JIT helpers (for side-module runtimes like Pyodide). */
typedef int (*me_wasm_jit_instantiate_helper)(const unsigned char *wasm_bytes,
                                              int wasm_len,
                                              int bridge_lookup_fn_idx);
typedef void (*me_wasm_jit_free_helper)(int fn_idx);
ME_EXPORT void me_register_wasm_jit_helpers(me_wasm_jit_instantiate_helper instantiate_helper,
                                            me_wasm_jit_free_helper free_helper);

/* Get the library version string (e.g., "1.0.0"). */
ME_EXPORT const char *me_version(void);

#ifdef __cplusplus
}
#endif

#endif /* MINIEXPR_H */
