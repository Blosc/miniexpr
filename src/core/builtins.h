/*********************************************************************
Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#ifndef MINIEXPR_FUNCTIONS_H
#define MINIEXPR_FUNCTIONS_H

#include "miniexpr.h"
#include "dsl/config.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef double (*me_fun2)(double, double);


typedef struct state {
    const char* start;
    const char* next;
    int type;

    union {
        double value;
        const double* bound;
        const void* function;
    };

    void* context;
    me_dtype dtype;
    size_t itemsize;
    const uint32_t* str_data;
    size_t str_len;

    const me_variable* lookup;
    int lookup_len;
    uint64_t integer_magnitude;
    float literal_f32;
} state;

/* Internal definition of me_expr (opaque to users). */
enum { ME_CONSTANT = 1, ME_STRING_CONSTANT = 2 };

struct me_expr {
    int type;

    union {
        double value;
        const void* bound;
        const void* function;
    };

    void* output;
    int nitems;
    me_dtype dtype;
    me_dtype input_dtype;
    void* bytecode;
    int ncode;
    void* dsl_program;
    size_t itemsize;
    size_t str_len;
    unsigned int flags;
    uint64_t integer_magnitude;
    float literal_f32;
    void* parameters[1];
};

enum {
    TOK_NULL = ME_CLOSURE7 + 1, TOK_ERROR, TOK_END, TOK_SEP,
    TOK_OPEN, TOK_CLOSE, TOK_NUMBER, TOK_STRING, TOK_VARIABLE, TOK_INFIX,
    TOK_BITWISE, TOK_SHIFT, TOK_COMPARE, TOK_POW,
    TOK_LOGICAL_OR, TOK_LOGICAL_AND, TOK_LOGICAL_NOT
};

enum {
    ME_EXPR_FLAG_OWNS_STRING = 1u << 0,
    ME_EXPR_FLAG_EXPLICIT_DTYPE = 1u << 1,
    ME_EXPR_FLAG_HAS_STRING = 1u << 2,
    ME_EXPR_FLAG_HAS_STRING_VALID = 1u << 3,
    ME_EXPR_FLAG_FLOAT_MATH = 1u << 4,
    ME_EXPR_FLAG_DSL_VALUE_CAST = 1u << 5,
    ME_EXPR_FLAG_DSL_BOOL_CAST = 1u << 6,
    ME_EXPR_FLAG_DSL_STRICT_F32_MATH = 1u << 7,
    ME_EXPR_FLAG_DSL_FLOAT_BOOL_ARITH = 1u << 8,
    ME_EXPR_FLAG_DSL_BOOL_NUMERIC_ARITH = 1u << 9,
    ME_EXPR_FLAG_MENUDET_1 = 1u << 10,
    ME_EXPR_FLAG_WEAK_LITERAL = 1u << 11,
    ME_EXPR_FLAG_INTEGER_LITERAL = 1u << 12,
    ME_EXPR_FLAG_NEGATIVE_LITERAL = 1u << 13,
    ME_EXPR_FLAG_NUMPY_1_1 = 1u << 14,
    ME_EXPR_FLAG_WEAK_SCALAR = 1u << 15,
    /* Uniform external inputs have scalar storage; locals remain per-lane. */
    ME_EXPR_FLAG_UNIFORM_INPUT = 1u << 16,
    ME_EXPR_FLAG_INTEGER_POWERS = 1u << 17
};

/* Synthetic addresses identify inputs by their binding slot. */
int is_synthetic_address(const void* ptr);
extern char synthetic_var_addresses[ME_MAX_VARS];

#define TYPE_MASK(TYPE) ((TYPE)&0x0000001F)
#define IS_PURE(TYPE) (((TYPE) & ME_FLAG_PURE) != 0)
#define IS_FUNCTION(TYPE) (((TYPE) & ME_FUNCTION0) != 0)
#define IS_CLOSURE(TYPE) (((TYPE) & ME_CLOSURE0) != 0)
#define ARITY(TYPE) ( ((TYPE) & (ME_FUNCTION0 | ME_CLOSURE0)) ? ((TYPE) & 0x00000007) : 0 )
#define NEW_EXPR(type, ...) new_expr((type), (const me_expr*[]){__VA_ARGS__})
#define CHECK_NULL(ptr, ...) if ((ptr) == NULL) { __VA_ARGS__; return NULL; }

me_expr* new_expr(const int type, const me_expr* parameters[]);

/* The two string dtypes differ only in code-unit width, so the kernels are
 * shared and parametrised on it.  They never mix in one expression (NumPy
 * raises too), so a tree has a single code unit throughout. */
static inline bool is_string_dtype(me_dtype d) {
    return d == ME_STRING || d == ME_BYTES;
}

static inline size_t dtype_code_unit(me_dtype d) {
    return (d == ME_BYTES) ? 1u : sizeof(uint32_t);
}

static inline bool is_valid_dtype(me_dtype dtype) {
    return dtype >= ME_AUTO && dtype <= ME_BYTES;
}

static inline bool is_function_entry(const me_variable *var) {
    if (!var) {
        return false;
    }
    return IS_FUNCTION(var->type) || IS_CLOSURE(var->type);
}

static inline bool is_variable_entry(const me_variable *var) {
    if (!var) {
        return false;
    }
    if (var->type == 0) {
        return true;
    }
    return TYPE_MASK(var->type) == ME_VARIABLE;
}

/* Identity tags shared between ast_parser.c's builtin table and strings.c. */
double me_str_startswith(double a, double b);
double me_str_endswith(double a, double b);
double me_str_contains(double a, double b);
double me_str_concat(double a, double b);
double me_str_lower(double a);
double me_str_upper(double a);
double me_str_strip(double a);
double me_str_lstrip(double a);
double me_str_rstrip(double a);
double me_str_removeprefix(double a, double b);
double me_str_removesuffix(double a, double b);
double me_str_split_part(double a, double b, double c);
double me_str_replace(double a, double b, double c);
double me_str_substr(double a, double b, double c);

double me_op_logical_and(double a, double b);
double me_op_logical_or(double a, double b);
double me_op_logical_not(double a);
double me_op_logical_xor(double a, double b);
bool is_logical_function(const void* func);
bool is_string_function(const void* func);

/* String-output support (implemented in core/strings.c, where the op tags live). */
bool is_string_returning_function(const void* func);
bool is_string_producing_node(const me_expr* n);
me_dtype string_family_of(const me_expr* n);
bool string_families_mixed(const me_expr* n);
bool retag_string_concat(me_expr* node);
size_t infer_output_itemsize(const me_expr* n);
me_dtype infer_output_type(const me_expr* n);
me_dtype infer_result_type(const me_expr* n);
void me_free_parameters(me_expr* n);

bool is_reduction_node(const me_expr* n);
bool is_comparison_node(const me_expr* n);
const char* me_comparison_operator(const me_expr* n);
/* Internal operator spelling for typed DSL arithmetic lowering, NULL otherwise. */
const char* me_arithmetic_operator(const me_expr* n);
const char* me_menudet_operator(const me_expr* n);
const char* me_menudet_math_name(const me_expr* n);
bool is_float_math_function(const void* func);
size_t dtype_size(me_dtype dtype);
me_dtype reduction_output_dtype(me_dtype dt, const void* func);
double min_reduce(double x);
double max_reduce(double x);
bool me_menudet_string_operation(const me_expr *n);
bool me_menudet_string_validate(me_expr *n);
bool me_menudet_string_execute(const me_expr *n, const void *const *values, void *output);
int me_menudet_eval_string_expr_masked(const me_expr *expr, const void *const *vars, int nvars,
                                       const uint8_t *const *initialized,
                                       int nitems, const uint8_t *mask, size_t stride, void *out);
bool me_is_builtin_function_name(const char* name, size_t len);

typedef enum {
    ME_REDUCE_NONE = 0,
    ME_REDUCE_SUM,
    ME_REDUCE_MEAN,
    ME_REDUCE_PROD,
    ME_REDUCE_MIN,
    ME_REDUCE_MAX,
    ME_REDUCE_ANY,
    ME_REDUCE_ALL
} me_reduce_kind;

me_reduce_kind reduction_kind(const void* func);

typedef enum {
    ME_CMP_NONE = 0,
    ME_CMP_EQ,
    ME_CMP_NE,
    ME_CMP_LT,
    ME_CMP_LE,
    ME_CMP_GT,
    ME_CMP_GE
} me_cmp_kind;


void next_token(state* s);
me_expr* list(state* s);

double imag_wrapper(double x);
double real_wrapper(double x);
double where_scalar(double c, double x, double y);

/* Internal compile/eval status codes and helpers used by kernel/DSL internals. */
typedef enum {
    ME_COMPILE_SUCCESS = 0,
    ME_COMPILE_ERR_OOM = -1,
    ME_COMPILE_ERR_PARSE = -2,
    ME_COMPILE_ERR_INVALID_ARG = -3,
    ME_COMPILE_ERR_VAR_MIXED = -6,
    ME_COMPILE_ERR_VAR_UNSPECIFIED = -7,
    ME_COMPILE_ERR_INVALID_ARG_TYPE = -8
} me_compile_status;

typedef enum {
    ME_EVAL_SUCCESS = 0,
    ME_EVAL_ERR_OOM = -1,
    ME_EVAL_ERR_NULL_EXPR = -2,
    ME_EVAL_ERR_TOO_MANY_VARS = -3,
    ME_EVAL_ERR_VAR_MISMATCH = -4,
    ME_EVAL_ERR_INVALID_ARG = -5
} me_eval_status;

typedef struct {
    bool disable_simd;
    me_simd_ulp_mode simd_ulp_mode;
    me_jit_mode jit_mode;
} me_eval_params;

#define ME_EVAL_PARAMS_DEFAULTS ((me_eval_params){false, ME_SIMD_ULP_DEFAULT, ME_JIT_DEFAULT})

void me_free(me_expr* n);
me_dtype me_get_dtype(const me_expr* expr);
size_t me_get_itemsize(const me_expr* expr);

me_cmp_kind comparison_kind(const void* func);

#endif
