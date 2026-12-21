/*********************************************************************
  Copyright (c) 2026 Blosc Development Team
  License: BSD 3-Clause (see LICENSE.txt)
**********************************************************************/
#ifndef MINIEXPR_KERNEL_H
#define MINIEXPR_KERNEL_H

#include "miniexpr_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1.0 embedding contract for typed formulas and Menudet kernels. */
#define ME_KERNEL_API_VERSION 1
typedef struct me_kernel me_kernel;

typedef enum {
    ME_SUCCESS = 0,
    ME_ERR_INVALID_ARG = -1,
    ME_ERR_UNSUPPORTED = -2,
    ME_ERR_SOURCE = -3,
    ME_ERR_SIGNATURE = -4,
    ME_ERR_EVAL = -5,
    ME_ERR_OOM = -6
} me_status;

typedef struct {
    me_status status;
    int line;
    int column;
    char message[256];
} me_error;

typedef struct {
    const char *name;
    me_dtype dtype;
    size_t itemsize; /* Numeric: zero or dtype width; strings: exact byte width. */
} me_input_spec;

typedef enum {
    ME_CAPTURE_TYPED = 0,
    ME_CAPTURE_WEAK = 1
} me_capture_category;

typedef struct {
    me_input_spec spec;
    const void *value; /* One native value, copied at preparation. */
    me_capture_category category;
} me_capture;

typedef enum {
    ME_CARDINALITY_INFER = 0,
    ME_ELEMENTWISE = 1,
    ME_BLOCK_SCALAR = 2
} me_cardinality;

typedef enum {
    ME_CAST_UNSAFE = 0,
    ME_CAST_SAME_KIND = 1,
    ME_CAST_SAFE = 2
} me_casting;

typedef struct {
    size_t struct_size;
    const me_input_spec *inputs; /* Runtime buffer slot order. */
    size_t ninputs;
    const me_capture *captures; /* Not runtime slots; source parameters by name. */
    size_t ncaptures;
    me_dtype output_dtype; /* ME_AUTO: infer; Menudet return annotation may constrain. */
    size_t output_itemsize; /* Zero: infer; otherwise assert the resulting width. */
    me_cardinality cardinality;
    int context_ndim;
    me_casting casting;
    bool integer_powers; /* Authored multiply-chain policy for integer exponents. */
    uint8_t reserved[3]; /* Zero-initialize; explicit storage, never ABI padding. */
} me_signature;

#define ME_SIGNATURE_INITIALIZER { sizeof(me_signature), NULL, 0, NULL, 0, \
    ME_AUTO, 0, ME_CARDINALITY_INFER, 0, ME_CAST_UNSAFE, false, {0} }
/* Fixed 1.x baseline prefixes, including explicit reserved storage. Append-only future
 * fields must default when absent; never replace these minima with sizeof.
 * New fields must follow the entire previously released layout, not reuse
 * reserved storage. Each released revision must avoid unnamed tail padding.
 * Unknown input suffixes are ignored and output suffixes are left untouched. */
#define ME_SIGNATURE_V1_SIZE \
    (offsetof(me_signature, reserved) + sizeof(((me_signature *)0)->reserved))

typedef enum {
    ME_EXEC_INTERPRET = 0,
    ME_EXEC_PREFER_JIT = 1,
    ME_EXEC_REQUIRE_JIT = 2,
    ME_EXEC_AUTO = 3
} me_execution_policy;

/* Restrictions on a typed Menudet program, independent of its wire format. */
enum {
    ME_MENUDET_FEATURE_CONTROL_FLOW = 1u << 0,
    ME_MENUDET_FEATURE_BLOCK_REDUCTIONS = 1u << 1,
    ME_MENUDET_FEATURE_FIXED_STRINGS = 1u << 2,
    ME_MENUDET_FEATURE_ND_CONTEXT = 1u << 3,
    ME_MENUDET_FEATURE_FLEXIBLE_MATH = 1u << 4
};

/* DEFAULT preserves the existing preparation contract; explicit selections
 * override environment defaults, but authored source pragmas retain precedence. */
#define ME_KERNEL_PREPARE_POLICY_API 1
typedef enum {
    ME_MATH_DEFAULT = 0,
    ME_MATH_AUTO = 1,
    ME_MATH_SYSTEM = 2,
    ME_MATH_SLEEF = 3,
    ME_MATH_ACCELERATE = 4,
    ME_MATH_SCALAR = 5
} me_math_backend;

typedef enum {
    ME_COMPILER_DEFAULT = 0,
    ME_COMPILER_TCC = 1,
    ME_COMPILER_CC = 2
} me_jit_compiler;

struct me_jit_options;

#define ME_KERNEL_FP_POLICY_API 1
typedef enum {
    ME_FP_DEFAULT = 0,
    ME_FP_STRICT,
    ME_FP_CONTRACT,
    ME_FP_FAST
} me_fp_mode;

typedef enum {
    ME_ACCURACY_DEFAULT = 0,
    ME_ACCURACY_U10,
    ME_ACCURACY_U35
} me_math_accuracy;

typedef struct {
    size_t struct_size;
    me_execution_policy execution;
    bool inherit_environment; /* False: deterministic strict/system defaults. */
    uint8_t reserved[3]; /* Zero-initialize; new fields must follow this storage. */
    uint32_t menudet_forbidden_features; /* Optional; checked before JIT. */
    uint32_t reserved_features;
    me_math_backend math_backend;
    me_jit_compiler jit_compiler;
    const struct me_jit_options *jit_options;
    me_fp_mode fp_mode;
    me_math_accuracy math_accuracy;
} me_prepare_options;

#define ME_PREPARE_OPTIONS_INITIALIZER { sizeof(me_prepare_options), ME_EXEC_INTERPRET, false, {0}, 0, 0, ME_MATH_DEFAULT, ME_COMPILER_DEFAULT, NULL, ME_FP_DEFAULT, ME_ACCURACY_DEFAULT }
#define ME_PREPARE_OPTIONS_V1_SIZE \
    (offsetof(me_prepare_options, reserved) + sizeof(((me_prepare_options *)0)->reserved))
#define ME_PREPARE_OPTIONS_V2_SIZE \
    (offsetof(me_prepare_options, reserved_features) + sizeof(((me_prepare_options *)0)->reserved_features))
#define ME_PREPARE_OPTIONS_V3_SIZE \
    (offsetof(me_prepare_options, jit_compiler) + sizeof(((me_prepare_options *)0)->jit_compiler))
#define ME_PREPARE_OPTIONS_V4_SIZE \
    (offsetof(me_prepare_options, jit_options) + sizeof(((me_prepare_options *)0)->jit_options))
#define ME_PREPARE_OPTIONS_V5_SIZE \
    (offsetof(me_prepare_options, math_accuracy) + sizeof(((me_prepare_options *)0)->math_accuracy))

typedef struct {
    size_t struct_size;
    me_dtype output_dtype;
    size_t output_itemsize;
    me_cardinality cardinality;
    int context_ndim;
} me_kernel_info;

#define ME_KERNEL_INFO_INITIALIZER { sizeof(me_kernel_info), ME_AUTO, 0, \
    ME_CARDINALITY_INFER, 0 }
#define ME_KERNEL_INFO_V1_SIZE (offsetof(me_kernel_info, context_ndim) + sizeof(int))

typedef struct {
    const void *data;
    size_t capacity; /* Accessible bytes from data. */
} me_buffer;

typedef struct {
    void *data;
    size_t capacity;
} me_mut_buffer;

typedef struct {
    size_t struct_size;
    size_t nitems;
    const uint8_t *valid_mask; /* Optional 0/1 byte per lane; no compaction. */
    size_t valid_mask_capacity;
    int ndim;
    const int64_t *logical_shape;
    const int64_t *origin;
    const int64_t *extent;
} me_block;

#define ME_BLOCK_INITIALIZER { sizeof(me_block), 0, NULL, 0, 0, NULL, NULL, NULL }
#define ME_BLOCK_V1_SIZE (offsetof(me_block, extent) + sizeof(const int64_t *))

typedef struct {
    unsigned flags;
    bool supported;
} me_fp_status;

/* Invocation-local host arithmetic scope. Uses the same strict IEEE policy as
 * kernel evaluation; restores caller flags/rounding and nests collectors.
 * Keep the scope and status alive until end; do not copy an active scope.
 * Begin/end on the same thread in LIFO order.
 * On begin failure no scope is active. Reporting may be unavailable (WASM). */
#define ME_FP_SCOPE_API 1
typedef union {
    long double alignment;
    unsigned char opaque[256];
} me_fp_scope;
ME_EXPORT me_status me_fp_scope_begin(me_fp_scope *scope, me_fp_status *status, me_error *error);
ME_EXPORT me_status me_fp_scope_end(me_fp_scope *scope, me_error *error);

typedef enum {
    ME_RUN_PREPARED = 0,
    ME_RUN_INTERPRET = 1
} me_run_execution;

typedef struct {
    size_t struct_size;
    unsigned raise_mask;
    me_fp_status *fp_status; /* Optional invocation-local report. */
    me_run_execution execution; /* Invocation override; never mutates the kernel. */
    uint8_t reserved[4];
} me_run_options;

#define ME_RUN_OPTIONS_INITIALIZER { sizeof(me_run_options), 0, NULL, ME_RUN_PREPARED, {0} }
#define ME_RUN_OPTIONS_V1_SIZE (offsetof(me_run_options, reserved) + sizeof(((me_run_options *)0)->reserved))

/* Source is NUL-terminated. Inputs must have concrete dtypes. Captures and all
 * retained metadata are copied. On failure *out is NULL; error may be NULL.
 * Formulas currently admit elementwise expressions only: reductions are
 * deliberately unsupported until their 1.0 contract is settled. Formula JIT
 * preference never changes syntax or typing; require-JIT reports unsupported.
 * Menudet accepts "0.1" and the annotated "0.2" language.
 * Input annotations require exact dtypes; return annotations convert last. */
ME_EXPORT me_status me_prepare_formula(const char *source, const me_signature *signature,
    const me_prepare_options *options, me_kernel **out, me_error *error);
ME_EXPORT me_status me_prepare_menudet(const char *version, const char *source,
    const me_signature *signature, const me_prepare_options *options,
    me_kernel **out, me_error *error);

/* O(1), allocation-free; reports final output, not intermediate arithmetic.
 * Initialize out with ME_KERNEL_INFO_INITIALIZER. */
ME_EXPORT me_status me_describe(const me_kernel *kernel, me_kernel_info *out);

/* Typed runtime-slot introspection for host planners. Captures are excluded.
 * Input names are not runtime bindings; describe_input returns name=NULL.
 * No allocations, retained pointers or artifact dependency. */
#define ME_KERNEL_INPUT_INFO_API 1
ME_EXPORT me_status me_describe_input_count(const me_kernel *kernel, size_t *count);
ME_EXPORT me_status me_describe_input(const me_kernel *kernel, size_t slot, me_input_spec *out);

/* Prepared availability is not an invocation route: empty blocks and scalar
 * control flow may run no generated code even when this returns true. */
#define ME_KERNEL_BACKEND_INFO_API 1
ME_EXPORT bool me_kernel_has_jit(const me_kernel *kernel);

/* Extended kernel metadata getters without artifact/JSON linkage.
 * Inferred dtype precedes any explicit final output conversion. */
#define ME_KERNEL_METADATA_API 1
ME_EXPORT me_dtype me_kernel_inferred_dtype(const me_kernel *kernel);
ME_EXPORT const char *me_kernel_entry_point(const me_kernel *kernel);
ME_EXPORT const char *me_kernel_execution_kind(const me_kernel *kernel);
ME_EXPORT const char *me_kernel_math_backend(const me_kernel *kernel);
ME_EXPORT const char *me_kernel_sleef_accuracy(const me_kernel *kernel);
ME_EXPORT const char *me_kernel_fp_mode(const me_kernel *kernel);

/* Conservative sufficient proof, not a cardinality/JIT heuristic. False means
 * unproven. Certifies context-free straight-line real arithmetic and bounded
 * floating loop/control-flow programs with proven checked integer counters,
 * without potentially failing conversions; callers still own reducer order
 * and final FP raise policy. Does not certify callback concurrency. */
#define ME_KERNEL_PARTITION_INFO_API 1
ME_EXPORT bool me_kernel_is_partitionable(const me_kernel *kernel);

typedef enum {
    ME_BACKEND_NONE = 0,
    ME_BACKEND_INTERPRETER = 1,
    ME_BACKEND_JIT = 2
} me_execution_backend;

/* Native aligned buffers, disjoint output, synchronous execution. Input slots
 * are in signature order, including unused inputs. Masked outputs retain lane
 * spacing; inactive output values are unspecified. A scalar block always needs
 * one output item, even for nitems=0; empty elementwise calls need none.
 * Independent calls may share a kernel, never invocation buffers or status.
 * FP state is restored; failure does not replay execution. Output on failure
 * is unspecified. No pointer supplied here survives the call.
 * ME_RUN_INTERPRET bypasses a prepared JIT, even after REQUIRE_JIT preparation.
 * NULL options or a zero execution field select ME_RUN_PREPARED. No compilation or replay
 * occurs during evaluation; the interpreter implements the same semantics. */
ME_EXPORT me_status me_eval_block(const me_kernel *kernel, const me_buffer *inputs,
    size_t ninputs, me_mut_buffer output, const me_block *block,
    const me_run_options *options, me_error *error);

/* Same contract as me_eval_block. backend is optional, invocation-local and
 * reset to NONE before validation. It records the route actually entered,
 * including failed evaluations, not the preparation preference. Empty
 * elementwise blocks report NONE. No kernel state is mutated. */
ME_EXPORT me_status me_eval_block_backend(const me_kernel *kernel, const me_buffer *inputs,
    size_t ninputs, me_mut_buffer output, const me_block *block,
    const me_run_options *options, me_execution_backend *backend, me_error *error);

ME_EXPORT void me_kernel_free(me_kernel *kernel); /* NULL-safe; not concurrent with use. */

#ifdef __cplusplus
}
#endif
#endif
