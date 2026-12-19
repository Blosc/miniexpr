/*********************************************************************
  Copyright (c) 2026 Blosc Development Team
  License: BSD 3-Clause (see LICENSE.txt)
**********************************************************************/
#include "dsl_menudet_expr.h"
#include "dsl_menudet_types.h"
#include "dsl_menudet_fp.h"
#include "dsl_menudet_reduce.h"
#include "dsl_menudet_batch.h"
#include "dsl_menudet_powi.h"
#include "dsl_jit_test.h"
#include "dsl_math_dispatch.h"
#include "miniexpr_internal.h"

#include <math.h>
#include <complex.h>
#include "me_complex.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* UCRT does not expose these nonstandard constants by default. */
#ifndef M_LN2
#define M_LN2 0.69314718055994530942
#endif
#ifndef M_LN10
#define M_LN10 2.30258509299404568402
#endif

/* Menudet FP status is observable. In particular, a masked generic product
 * must not speculatively execute the unselected sum arm (inf + -inf). Clang
 * otherwise permits this transformation even without fast-math. GCC's default
 * trapping-math model already protects this path; it does not implement this
 * standard pragma and warns about it under strict warning settings. */
#if defined(__clang__) && !defined(__EMSCRIPTEN__)
#pragma STDC FENV_ACCESS ON
#endif

/* Shared by scalar interpretation and preparation-time JIT callback binding. */
#define P_DIRECT_UNARY(X) \
    X(acos) X(acosh) X(asin) X(asinh) X(atan) X(atanh) X(cbrt) \
    X(cos) X(cosh) X(erf) X(erfc) X(exp) X(exp2) X(expm1) X(lgamma) \
    X(log) X(log10) X(log1p) X(log2) X(sin) X(sinh) X(sqrt) X(tan) X(tanh) \
    X(tgamma) X(fabs) X(ceil) X(floor) X(trunc)
#define P_DIRECT_BINARY(X) X(atan2) X(copysign) X(fdim) X(hypot) X(nextafter) X(remainder) X(fmod)

#ifdef _MSC_VER
static __declspec(thread) unsigned *p_status_collector;
static __declspec(thread) size_t p_batch_calls;
#else
static _Thread_local unsigned *p_status_collector;
static _Thread_local size_t p_batch_calls;
#endif

size_t dsl_menudet_batch_calls_for_tests(void) {
    return p_batch_calls;
}

unsigned *dsl_menudet_status_begin(unsigned *flags) {
    unsigned *previous = p_status_collector;
    p_status_collector = flags;
    return previous;
}

void dsl_menudet_status_end(unsigned *previous) {
    p_status_collector = previous;
}

void dsl_menudet_status_capture(void) {
#ifndef __EMSCRIPTEN__
    if (!p_status_collector) return;
    int raised = fetestexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW | FE_UNDERFLOW);
    *p_status_collector |= (raised & FE_INVALID ? 1u : 0u) | (raised & FE_DIVBYZERO ? 2u : 0u) |
                          (raised & FE_OVERFLOW ? 4u : 0u) | (raised & FE_UNDERFLOW ? 8u : 0u);
#endif
}

void dsl_menudet_status_record(unsigned flags) {
    if (p_status_collector) {
        *p_status_collector |= flags;
    }
}

static bool p_unsigned(me_dtype d) {
    return d == ME_UINT8 || d == ME_UINT16 || d == ME_UINT32 || d == ME_UINT64;
}

static bool p_integer(me_dtype d) {
    return d == ME_INT8 || d == ME_INT16 || d == ME_INT32 || d == ME_INT64 || p_unsigned(d);
}

static bool p_float(me_dtype d) {
    return d == ME_FLOAT32 || d == ME_FLOAT64;
}

bool dsl_menudet_integer_power(const me_expr *node, int64_t *exponent) {
    if (!node || !p_float(node->dtype) || !IS_FUNCTION(node->type) || ARITY(node->type) != 2) return false;
    const char *op=me_menudet_operator(node);
    const char *name=op ? NULL : me_menudet_math_name(node);
    if (!(op && !strcmp(op,"**")) && !(name && !strcmp(name,"pow"))) return false;
    const me_expr *base=node->parameters[0],*power=node->parameters[1];
    if (base->dtype != node->dtype || power->dtype != node->dtype || TYPE_MASK(power->type) != ME_CONSTANT) return false;
    if (power->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
        uint64_t limit=node->dtype == ME_FLOAT32 ? UINT64_C(16777216) : UINT64_C(2147483647);
        if (power->integer_magnitude > limit) return false;
        *exponent=(int64_t)power->integer_magnitude;
        if (power->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) *exponent=-*exponent;
        return true;
    }
    /* Accept 2.0 too, without evaluating a potentially signaling NaN literal. */
    if (power->dtype == ME_FLOAT32) {
        uint32_t bits; memcpy(&bits,&power->literal_f32,sizeof(bits));
        if (bits != UINT32_C(0x40000000)) return false;
    } else {
        uint64_t bits; memcpy(&bits,&power->value,sizeof(bits));
        if (bits != UINT64_C(0x4000000000000000)) return false;
    }
    *exponent=2;
    return true;
}

static bool p_power_chain(const me_expr *node, int64_t *exponent) {
    return dsl_menudet_integer_power(node,exponent) &&
        (*exponent == 2 || (node->flags & ME_EXPR_FLAG_INTEGER_POWERS));
}

static bool p_complex(me_dtype d) {
    return dsl_menudet_is_complex(d);
}

static bool p_numeric(me_dtype d) {
    return dsl_menudet_numeric_promote(d, d) != ME_AUTO;
}

/* Complex values are kept in the C99 complex types already used by me_scalar.
 * Component access goes through the standard functions so a host that lays the
 * two floats out differently still reads and writes the documented ABI. */
static void p_complex_parts(me_dtype dtype, const me_scalar *value, double *real, double *imag) {
    /* C guarantees complex representation as two adjacent real components. */
    if (dtype == ME_COMPLEX64) {
        float parts[2];
        memcpy(parts, &value->c64, sizeof(parts));
        *real = parts[0];
        *imag = parts[1];
    }
    else {
        double parts[2];
        memcpy(parts, &value->c128, sizeof(parts));
        *real = parts[0];
        *imag = parts[1];
    }
}

static void p_complex_set(me_dtype dtype, double real, double imag, me_scalar *value) {
    if (dtype == ME_COMPLEX64) {
        float parts[2] = {(float)real, (float)imag};
        memcpy(&value->c64, parts, sizeof(parts));
    }
    else {
        double parts[2] = {real, imag};
        memcpy(&value->c128, parts, sizeof(parts));
    }
}

static me_dtype p_complex_math_dtype(me_dtype dtype) {
    /* NumPy keeps complex arithmetic in complex; real-valued results are
     * explicit (abs/real/imag) and declare their real component width. */
    if (dsl_menudet_is_complex(dtype)) return dtype;
    return ME_AUTO;
}

/* Declared complex unary contract. Anything outside this set is rejected at
 * type time rather than approximated through the real math path. */
static bool p_complex_unary_math(const char *name) {
    static const char *const supported[] = {
        "sqrt", "exp", "exp2", "expm1", "log", "log1p", "log2", "log10",
        "sin", "cos", "tan", "asin", "acos", "atan",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "conj", "real", "imag", "fabs", "floating_abs", "sign", "square", "rint"
    };
    if (!name) return false;
    for (size_t i = 0; i < sizeof(supported) / sizeof(*supported); i++) {
        if (!strcmp(name, supported[i])) return true;
    }
    return false;
}

static bool p_complex_binary_math(const char *name) {
    return name && (!strcmp(name, "minimum") || !strcmp(name, "maximum") ||
                    !strcmp(name, "fmin") || !strcmp(name, "fmax") ||
                    !strcmp(name, "pow"));
}

static bool p_complex_real_result(const char *name) {
    return name && (!strcmp(name, "real") || !strcmp(name, "imag") ||
                    !strcmp(name, "fabs") || !strcmp(name, "floating_abs"));
}

static bool p_numpy(const me_expr *expr) {
    return (expr->flags & ME_EXPR_FLAG_NUMPY_1_1) != 0;
}

static bool p_weak(const me_expr *expr) {
    return (expr->flags & (ME_EXPR_FLAG_WEAK_LITERAL | ME_EXPR_FLAG_WEAK_SCALAR)) != 0;
}

static bool p_predicate(const char *name) {
    return name && (!strcmp(name, "isfinite") || !strcmp(name, "isinf") ||
                    !strcmp(name, "isnan") || !strcmp(name, "signbit"));
}

static me_dtype p_numpy_math_dtype(me_dtype dtype) {
    if (dtype == ME_BOOL || dtype == ME_INT8 || dtype == ME_UINT8) return ME_AUTO; /* float16 loop */
    if (dtype == ME_INT16 || dtype == ME_UINT16 || dtype == ME_FLOAT32) return ME_FLOAT32;
    return ME_FLOAT64;
}

static me_menudet_numeric_status p_signed_op(const me_expr *n, me_menudet_integer_op op,
                                              int64_t left, int64_t right, int64_t *out) {
    return p_numpy(n) && !(n->flags & ME_EXPR_FLAG_WEAK_SCALAR) ? dsl_numpy_signed_op(n->dtype, op, left, right, out) :
                        dsl_menudet_signed_op(n->dtype, op, left, right, out);
}

static me_menudet_numeric_status p_unsigned_op(const me_expr *n, me_menudet_integer_op op,
                                                uint64_t left, uint64_t right, uint64_t *out) {
    return p_numpy(n) ? dsl_numpy_unsigned_op(n->dtype, op, left, right, out) :
                        dsl_menudet_unsigned_op(n->dtype, op, left, right, out);
}

static bool p_truth(me_dtype d, const me_scalar *v) {
    if (d == ME_BYTES) return v->string && *(const uint8_t *)v->string != 0;
    if (d == ME_STRING) return v->string && *(const uint32_t *)v->string != 0;
    if (d == ME_BOOL) return v->b;
    if (p_complex(d)) {
        double real, imag;
        p_complex_parts(d, v, &real, &imag);
        return real != 0.0 || imag != 0.0;
    }
    if (d == ME_FLOAT32) return v->f32 != 0.0f;
    if (d == ME_FLOAT64) return v->f64 != 0.0;
    if (p_unsigned(d)) return v->u64 != 0;
    return v->i64 != 0;
}

#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((noinline))
#endif
static double p_widen_float(float value) {
    return value;
}

static double p_double(me_dtype d, const me_scalar *v) {
    if (d == ME_BOOL) return v->b ? 1.0 : 0.0;
    /* Do not speculate float32 widening from an inactive union member: arbitrary
     * float64 low bits can encode a signaling float32 NaN and pollute status. */
    if (d == ME_FLOAT32) return p_widen_float(v->f32);
    if (d == ME_FLOAT64) return v->f64;
    if (p_unsigned(d)) return (double)v->u64;
    return (double)v->i64;
}

static me_menudet_numeric_status p_convert(me_dtype from, const me_scalar *v,
                                           me_dtype to, me_scalar *out) {
    if (to == ME_BOOL) {
        out->b = p_truth(from, v);
        return ME_MENUDET_NUMERIC_OK;
    }
    if (p_complex(to)) {
        if (p_complex(from)) {
            double real, imag;
            p_complex_parts(from, v, &real, &imag);
            p_complex_set(to, real, imag, out);
            return ME_MENUDET_NUMERIC_OK;
        }
        p_complex_set(to, from == ME_BOOL ? (v->b ? 1.0 : 0.0) : p_double(from, v), 0.0, out);
        return ME_MENUDET_NUMERIC_OK;
    }
    /* Implicit real/integer conversion from complex is not meaningful; explicit
     * output conversion may discard the imaginary part through p_numpy_convert. */
    if (p_complex(from)) return ME_MENUDET_NUMERIC_TYPE;
    if (p_float(to)) {
        /* Integer -> float32 rounds directly, not through float64. */
        if (to == ME_FLOAT32) {
            if (p_unsigned(from)) out->f32 = (float)v->u64;
            else if (!p_float(from) && from != ME_BOOL) out->f32 = (float)v->i64;
            else out->f32 = (float)p_double(from, v);
        }
        else out->f64 = p_double(from, v);
        return ME_MENUDET_NUMERIC_OK;
    }
    if (p_unsigned(to)) {
        if (p_float(from)) return dsl_menudet_float_to_unsigned(to, p_double(from, v), &out->u64);
        if (p_unsigned(from)) return dsl_menudet_unsigned_to_unsigned(to, v->u64, &out->u64);
        return dsl_menudet_signed_to_unsigned(to, from == ME_BOOL ? (int64_t)v->b : v->i64,
                                               &out->u64);
    }
    if (p_float(from)) return dsl_menudet_float_to_signed(to, p_double(from, v), &out->i64);
    if (p_unsigned(from)) return dsl_menudet_unsigned_to_signed(to, v->u64, &out->i64);
    return dsl_menudet_signed_to_signed(to, from == ME_BOOL ? (int64_t)v->b : v->i64, &out->i64);
}

/* Explicit/output conversion is different from literal construction. Integer
 * narrowing is modular, but unstable nonfinite/out-of-range float casts reject. */
static me_menudet_numeric_status p_numpy_convert(me_dtype from, const me_scalar *v,
                                                  me_dtype to, me_scalar *out) {
    if (p_complex(from) && !p_complex(to) && to != ME_BOOL) {
        /* NumPy astype discards the imaginary part for an allowed real/integer
         * output policy. The manifest's casting gate decides whether this runs. */
        double real, imag;
        p_complex_parts(from, v, &real, &imag);
        (void)imag;
        from = from == ME_COMPLEX64 ? ME_FLOAT32 : ME_FLOAT64;
        me_scalar value = {0};
        if (from == ME_FLOAT32) value.f32 = (float)real;
        else value.f64 = real;
        v = &value;
    }
    if (!p_float(from) && !p_complex(from) && to != ME_BOOL && !p_float(to) && !p_complex(to)) {
        uint64_t raw = from == ME_BOOL ? (uint64_t)v->b : p_unsigned(from) ? v->u64 : (uint64_t)v->i64;
        if (p_unsigned(to)) out->u64 = dsl_numpy_unsigned_bits(to, raw);
        else out->i64 = dsl_numpy_signed_bits(to, raw);
        return ME_MENUDET_NUMERIC_OK;
    }
    return p_convert(from, v, to, out);
}

static bool p_fail(char *reason, size_t cap, const char *message) {
    if (reason && cap) snprintf(reason, cap, "%s", message);
    return false;
}

static bool p_literal_value(const me_expr *n, me_scalar *out) {
    bool negative = (n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) != 0;
    if (n->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
        uint64_t magnitude = n->integer_magnitude;
        if (p_float(n->dtype)) {
            if (n->dtype == ME_FLOAT32) out->f32 = negative ? -(float)magnitude : (float)magnitude;
            else out->f64 = negative ? -(double)magnitude : (double)magnitude;
            return true;
        }
        if (n->dtype == ME_BOOL) {
            if (negative || magnitude > 1) return false;
            out->b = magnitude != 0;
            return true;
        }
        if (!negative) {
            return p_convert(ME_UINT64, &(me_scalar){.u64 = magnitude}, n->dtype, out) == 0;
        }
        if (magnitude > UINT64_C(9223372036854775808)) return false;
        int64_t value = magnitude == UINT64_C(9223372036854775808) ? INT64_MIN : -(int64_t)magnitude;
        return p_convert(ME_INT64, &(me_scalar){.i64 = value}, n->dtype, out) == 0;
    }
    if (n->dtype == ME_FLOAT32) {
        out->f32 = n->literal_f32;
        return p_numpy(n) ? isfinite(n->value) : isfinite(out->f32);
    }
    if (n->dtype == ME_FLOAT64) {
        out->f64 = n->value;
        return isfinite(out->f64);
    }
    /* Contextual floating literals may adopt an integer only if integral. */
    if (trunc(n->value) != n->value) return false;
    return p_convert(ME_FLOAT64, &(me_scalar){.f64 = n->value}, n->dtype, out) == 0;
}

static bool p_context_literal(me_expr *literal, me_dtype context) {
    if (!(literal->flags & ME_EXPR_FLAG_WEAK_LITERAL)) return true;
    if (p_numpy(literal) && !(literal->flags & ME_EXPR_FLAG_INTEGER_LITERAL) && !p_float(context)) {
        literal->dtype = ME_FLOAT64;
        return true;
    }
    if (p_numpy(literal) && context == ME_BOOL) {
        /* Python int/float is higher-kind than bool, regardless of its value. */
        context = literal->flags & ME_EXPR_FLAG_INTEGER_LITERAL ? ME_INT64 : ME_FLOAT64;
    }
    if (!(literal->flags & ME_EXPR_FLAG_INTEGER_LITERAL) &&
        !p_float(context) && trunc(literal->value) != literal->value) return true;
    literal->dtype = context;
    me_scalar value;
    return p_literal_value(literal, &value);
}

static bool p_context_string_literal(me_expr *literal, me_dtype family) {
    if (TYPE_MASK(literal->type) != ME_STRING_CONSTANT) return literal->dtype == family;
    if (family == ME_BYTES) {
        const uint32_t *text = literal->bound;
        for (size_t i = 0; i < literal->str_len; i++) if (text[i] > 127) return false;
    }
    literal->dtype = family;
    literal->itemsize = (literal->str_len ? literal->str_len : 1) * dtype_code_unit(family);
    return true;
}

static bool p_wrap(me_expr **expr, me_dtype to) {
    if ((*expr)->dtype == to) return true;
    me_expr *conv = NEW_EXPR(ME_FUNCTION1 | ME_FLAG_PURE, *expr);
    if (!conv) return false;
    conv->function = NULL;
    conv->input_dtype = (*expr)->dtype;
    conv->dtype = to;
    conv->flags |= ME_EXPR_FLAG_MENUDET_1;
    conv->flags |= (*expr)->flags & ME_EXPR_FLAG_NUMPY_1_1;
    *expr = conv;
    return true;
}

bool dsl_menudet_convert_expr(me_expr **expr, me_dtype dtype) {
    return expr && *expr && p_numeric(dtype) && p_wrap(expr, dtype);
}

bool dsl_menudet_convert_range_expr(me_expr **expr) {
    if (!expr || !*expr) return false;
    if ((*expr)->dtype == ME_INT64) return true;
    if (!p_wrap(expr, ME_INT64)) return false;
    /* Range-bound construction is checked, unlike an explicit strong integer
     * cast. Do not alter operand flags or the arithmetic that computes the bound. */
    (*expr)->flags &= ~ME_EXPR_FLAG_NUMPY_1_1;
    return true;
}

static bool p_type(me_expr **slot, char *reason, size_t cap, int depth) {
    me_expr *n = *slot;
    if (!n || depth > 128) return p_fail(reason, cap, "menudet expression nesting limit exceeded");
    n->flags |= ME_EXPR_FLAG_MENUDET_1;
    n->flags |= ME_EXPR_FLAG_NUMPY_1_1;
    int kind = TYPE_MASK(n->type);
    if (kind == ME_VARIABLE || kind == ME_CONSTANT || kind == ME_STRING_CONSTANT) {
        if (is_string_dtype(n->dtype) || kind == ME_STRING_CONSTANT) {
            if (kind == ME_STRING_CONSTANT) {
                n->dtype = ME_STRING;
                n->itemsize = (n->str_len ? n->str_len : 1) * sizeof(uint32_t);
            }
            return (n->itemsize && n->itemsize <= 1024 * 1024 && n->itemsize % dtype_code_unit(n->dtype) == 0) ||
                p_fail(reason, cap, "invalid fixed-string width");
        }
        return p_numeric(n->dtype) || p_fail(reason, cap, "unsupported menudet operand dtype");
    }
    if (!IS_FUNCTION(n->type) || IS_CLOSURE(n->type)) {
        return p_fail(reason, cap, "strings and external closures are not implemented in the staged 1.0 path");
    }
    const char *op = me_menudet_operator(n);
    const char *math_name = me_menudet_math_name(n);
    if (op && !strcmp(op, "%")) math_name = NULL;
    me_reduce_kind reduce = reduction_kind(n->function);
    me_dtype cast = dsl_menudet_cast_dtype(n);
    if (!op && !math_name && !reduce && cast == ME_AUTO && !me_menudet_string_operation(n)) {
        return p_fail(reason, cap, "operation is not implemented in the staged Menudet 0.1 beta interpreter");
    }
    int arity = ARITY(n->type);
    for (int i = 0; i < arity; i++) {
        if (!p_type((me_expr **)&n->parameters[i], reason, cap, depth + 1)) return false;
    }
    if (op && !strcmp(op, "+") && is_string_dtype(((me_expr *)n->parameters[0])->dtype)) retag_string_concat(n);
    if (me_menudet_string_operation(n)) {
        return me_menudet_string_validate(n) || p_fail(reason, cap, "invalid or unbounded fixed-string operation");
    }
    for (int i = 0; i < arity; i++) {
        const me_expr *arg = n->parameters[i];
        if (is_string_dtype(arg->dtype) && cast != ME_BOOL &&
            !(op && (!strcmp(op, "not") || !strcmp(op, "and") || !strcmp(op, "or") || !strcmp(op, "where")))) {
            return p_fail(reason, cap, "string operand is invalid for this numeric operation");
        }
    }
    if (math_name && arity == 0) {
        n->type = ME_CONSTANT;
        n->dtype = ME_FLOAT64;
        n->value = !strcmp(math_name, "pi") ? 0x1.921fb54442d18p1 : 0x1.5bf0a8b145769p1;
        return true;
    }
    me_expr *a = n->parameters[0];
    if (p_predicate(math_name)) {
        if (p_complex(a->dtype) && !strcmp(math_name, "signbit")) {
            return p_fail(reason, cap, "signbit is not defined for complex operands");
        }
        n->dtype = ME_BOOL;
        return true;
    }
    if (op && arity == 1 && !strcmp(op, "+")) {
        if (a->dtype == ME_BOOL) return p_fail(reason, cap, "Boolean unary plus is unsupported");
        n->parameters[0] = NULL;
        me_free(n);
        *slot = a;
        return true;
    }
    if (reduce) {
        if (is_string_dtype(a->dtype)) return p_fail(reason, cap, "reduce numeric or Boolean lanes, not strings");
        if (contains_reduction(a)) return p_fail(reason, cap, "nested reductions are not supported");
        n->dtype = reduce == ME_REDUCE_ANY || reduce == ME_REDUCE_ALL ? ME_BOOL :
                   reduce == ME_REDUCE_MIN || reduce == ME_REDUCE_MAX ? a->dtype :
                   reduce == ME_REDUCE_MEAN ? (a->dtype == ME_FLOAT32 ? ME_FLOAT32 :
                                               p_complex(a->dtype) ? a->dtype : ME_FLOAT64) :
                   p_float(a->dtype) || p_complex(a->dtype) ? a->dtype :
                   p_unsigned(a->dtype) ? ME_UINT64 : ME_INT64;
        return true;
    }
    /* Fold only a unary source-literal sign, exactly. This is not full-DSL
     * optimization: no arithmetic is executed and no error is suppressed. */
    if (op && arity == 1 && !strcmp(op, "-") && (a->flags & ME_EXPR_FLAG_WEAK_LITERAL)) {
        a->flags ^= ME_EXPR_FLAG_NEGATIVE_LITERAL;
        a->value = -a->value;
        a->literal_f32 = -a->literal_f32;
        n->parameters[0] = NULL;
        me_free(n);
        *slot = a;
        return true;
    }
    if (cast != ME_AUTO) {
        if (is_string_dtype(a->dtype) && cast != ME_BOOL) return p_fail(reason, cap, "explicit string numeric casts are unsupported");
        if (p_complex(a->dtype) && cast != ME_BOOL && !p_complex(cast)) {
            return p_fail(reason, cap, "explicit complex to real or integer cast is unsupported");
        }
        if (!(n->flags & ME_EXPR_FLAG_EXPLICIT_DTYPE) && cast == ME_FLOAT64 && p_weak(a)) {
            n->flags |= ME_EXPR_FLAG_WEAK_SCALAR;
        }
        n->function = NULL;
        n->dtype = cast;
        n->input_dtype = a->dtype;
        return true;
    }
    if (math_name && arity == 1 && p_complex(a->dtype)) {
        if (!p_complex_unary_math(math_name)) {
            return p_fail(reason, cap, "function is not supported for complex operands");
        }
        n->dtype = p_complex_real_result(math_name) ?
            dsl_menudet_complex_component(a->dtype) : a->dtype;
        return p_wrap((me_expr **)&n->parameters[0], a->dtype);
    }
    if (math_name && !strcmp(math_name, "fma")) {
        me_dtype common = ME_AUTO;
        for (int i = 0; i < 3; i++) {
            const me_expr *arg = n->parameters[i];
            if (p_complex(arg->dtype)) return p_fail(reason, cap, "fma is not supported for complex operands");
            if (arg->flags & ME_EXPR_FLAG_WEAK_LITERAL) continue;
            common = common == ME_AUTO ? arg->dtype : dsl_numpy_numeric_promote(common, arg->dtype);
            if (common == ME_AUTO) return p_fail(reason, cap, "unsupported fma operand promotion");
        }
        if (common == ME_AUTO) common = ME_FLOAT64;
        for (int i = 0; i < 3; i++) {
            if (!p_context_literal(n->parameters[i], common)) return p_fail(reason, cap, "fma literal is out of range");
        }
        n->dtype = common == ME_FLOAT32 ? ME_FLOAT32 : ME_FLOAT64;
        for (int i = 0; i < 3; i++) {
            if (!p_wrap((me_expr **)&n->parameters[i], n->dtype)) return false;
        }
        return true;
    }
    if (math_name && !strcmp(math_name, "ldexp")) {
        const me_expr *exponent = n->parameters[1];
        if (p_complex(a->dtype)) return p_fail(reason, cap, "ldexp is not supported for complex operands");
        if (p_float(exponent->dtype)) return p_fail(reason, cap, "ldexp exponent must be integral");
        if (exponent->dtype == ME_UINT64) return p_fail(reason, cap, "ldexp uint64 exponent is unsupported");
        n->dtype = p_numpy_math_dtype(a->dtype);
        if (n->dtype == ME_AUTO) return p_fail(reason, cap, "NumPy ldexp loop requires unsupported float16");
        return p_wrap((me_expr **)&n->parameters[0], n->dtype) &&
               p_wrap((me_expr **)&n->parameters[1], ME_INT64);
    }
    if (math_name && arity == 1) {
        if (!strcmp(math_name, "fac")) {
            if (p_float(a->dtype)) return p_fail(reason, cap, "factorial operand must be integral");
            n->dtype = a->dtype == ME_BOOL ? ME_INT64 : a->dtype;
            return p_wrap((me_expr **)&n->parameters[0], n->dtype);
        }
        bool preserving = !strcmp(math_name, "fabs") || !strcmp(math_name, "ceil") ||
                          !strcmp(math_name, "floor") || !strcmp(math_name, "rint") ||
                          !strcmp(math_name, "round") || !strcmp(math_name, "trunc") ||
                          !strcmp(math_name, "square") || !strcmp(math_name, "sign") ||
                          !strcmp(math_name, "conj") || !strcmp(math_name, "real") ||
                            !strcmp(math_name, "imag");
        if (!strcmp(math_name, "sign") && a->dtype == ME_BOOL) return p_fail(reason, cap, "Boolean sign is unsupported");
        if ((!strcmp(math_name, "square") || !strcmp(math_name, "conj")) && a->dtype == ME_BOOL) {
            n->dtype = ME_INT8;
            return p_wrap((me_expr **)&n->parameters[0], ME_INT8);
        }
        if (!strcmp(math_name, "rint") || !strcmp(math_name, "floating_abs")) preserving = false;
        if (!strcmp(math_name, "round") && a->dtype == ME_BOOL) preserving = false;
        n->dtype = preserving ? a->dtype : p_numpy_math_dtype(a->dtype);
        if (n->dtype == ME_AUTO) return p_fail(reason, cap, "NumPy function loop requires unsupported float16");
        return p_wrap((me_expr **)&n->parameters[0], n->dtype);
    }
    if (!op) op = math_name;
    if (!strcmp(op, "not") || !strcmp(op, "and") || !strcmp(op, "or")) {
        n->dtype = ME_BOOL;
        return true;
    }
    if (arity == 1) {
        if (p_weak(a)) n->flags |= ME_EXPR_FLAG_WEAK_SCALAR;
        if (a->dtype == ME_BOOL && !strcmp(op, "-")) return p_fail(reason, cap, "Boolean negation is unsupported; use logical not");
        n->dtype = a->dtype == ME_BOOL && strcmp(op, "~") ? ME_INT64 : a->dtype;
        if (!strcmp(op, "~") && (p_float(n->dtype) || p_complex(n->dtype))) return p_fail(reason, cap, "bitwise operand must be integral");
        return p_wrap((me_expr **)&n->parameters[0], n->dtype);
    }
    int left_index = op && !strcmp(op, "where") ? 1 : 0;
    a = n->parameters[left_index];
    me_expr *b = n->parameters[left_index + 1];
    if (left_index && is_string_dtype(a->dtype) && is_string_dtype(b->dtype) && a->dtype != b->dtype) {
        if (TYPE_MASK(a->type) == ME_STRING_CONSTANT) {
            if (!p_context_string_literal(a, b->dtype)) return p_fail(reason, cap, "incompatible string literal family");
        }
        else if (TYPE_MASK(b->type) == ME_STRING_CONSTANT) {
            if (!p_context_string_literal(b, a->dtype)) return p_fail(reason, cap, "incompatible string literal family");
        }
    }
    if (left_index && is_string_dtype(a->dtype) && a->dtype == b->dtype) {
        n->dtype = a->dtype;
        n->itemsize = a->itemsize > b->itemsize ? a->itemsize : b->itemsize;
        return true;
    }
    bool weak_a = p_weak(a);
    bool weak_b = p_weak(b);
    me_dtype original_a = a->dtype, original_b = b->dtype;
    bool literal_ok = true;
    if (weak_a && !weak_b && !p_context_literal(a, b->dtype)) {
        if (is_comparison_node(n)) a->dtype = original_a;
        else literal_ok = false;
    }
    if (weak_b && !weak_a && !p_context_literal(b, a->dtype)) {
        if (is_comparison_node(n)) b->dtype = original_b;
        else literal_ok = false;
    }
    if (!literal_ok) {
        return p_fail(reason, cap, "source literal is out of range for its operand context");
    }
    if (is_comparison_node(n) && !p_float(a->dtype) && !p_float(b->dtype) &&
        !p_complex(a->dtype) && !p_complex(b->dtype)) {
        n->dtype = ME_BOOL; /* Mixed int64/uint64 comparison stays exact. */
        return true;
    }
    me_dtype common = dsl_numpy_numeric_promote(a->dtype, b->dtype);
    if (weak_a != weak_b) {
        const me_expr *weak = weak_a ? a : b, *strong = weak_a ? b : a;
        /* A weak scalar can add a complex component without widening a float32 lane. */
        if (p_complex(strong->dtype)) {
            common = strong->dtype;
        } else if (p_complex(weak->dtype)) {
            common = strong->dtype == ME_FLOAT32 ? ME_COMPLEX64 : ME_COMPLEX128;
        } else if (weak->flags & ME_EXPR_FLAG_WEAK_SCALAR) {
            common = p_float(weak->dtype) && !p_float(strong->dtype) ? ME_FLOAT64 :
                     strong->dtype == ME_BOOL && weak->dtype != ME_BOOL ? weak->dtype : strong->dtype;
        }
    }
    if (weak_a && weak_b) n->flags |= ME_EXPR_FLAG_WEAK_SCALAR;
    bool complex_operands = p_complex(a->dtype) || p_complex(b->dtype);
    if (complex_operands) {
        if (math_name && !p_complex_binary_math(math_name)) {
            return p_fail(reason, cap, "function is not supported for complex operands");
        }
        if (!strcmp(op, "//") || !strcmp(op, "%") || !strcmp(op, "<<") || !strcmp(op, ">>") ||
            !strcmp(op, "&") || !strcmp(op, "|") || !strcmp(op, "^")) {
            return p_fail(reason, cap, "operation is not supported for complex operands");
        }
    }
    if (math_name && !complex_operands &&
        (strcmp(math_name, "minimum") && strcmp(math_name, "maximum") &&
        strcmp(math_name, "fmin") && strcmp(math_name, "fmax") && strcmp(math_name, "fmod") && strcmp(math_name, "ncr") && strcmp(math_name, "npr"))) {
        common = p_numpy_math_dtype(common);
        if (common == ME_AUTO) return p_fail(reason, cap, "NumPy function loop requires unsupported float16");
    }
    bool combinatoric = math_name && (!strcmp(math_name, "ncr") || !strcmp(math_name, "npr"));
    if (combinatoric && p_float(common)) return p_fail(reason, cap, "combinatoric operands must be integral");
    if (combinatoric && common == ME_BOOL) common = ME_INT64;
    bool ordered = math_name && (!strcmp(math_name, "minimum") || !strcmp(math_name, "maximum") ||
                                  !strcmp(math_name, "fmin") || !strcmp(math_name, "fmax") || !strcmp(math_name, "fmod"));
    if (math_name && !strcmp(math_name, "fmod") && common == ME_BOOL) common = ME_INT8;
    if (math_name && !combinatoric && common != ME_AUTO && !ordered) {
        if (p_complex(common)) common = p_complex_math_dtype(common);
        else common = common == ME_FLOAT32 ? ME_FLOAT32 : ME_FLOAT64;
    }
    if (!strcmp(op, "&") || !strcmp(op, "|") || !strcmp(op, "^")) {
        if (a->dtype == ME_BOOL && b->dtype == ME_BOOL) common = ME_BOOL;
        if (p_float(common) || p_complex(common)) return p_fail(reason, cap, "bitwise operands must be integral");
    }
    if ((!strcmp(op, "<<") || !strcmp(op, ">>")) && (p_float(common) || p_complex(common) || common == ME_BOOL)) {
        if (common == ME_BOOL) common = ME_INT8;
        else return p_fail(reason, cap, "shift operands require an integral common dtype");
    }
    if (common == ME_BOOL) {
        if (!strcmp(op, "-")) return p_fail(reason, cap, "Boolean subtraction is unsupported");
        if (!strcmp(op, "//") || !strcmp(op, "%") || !strcmp(op, "**")) common = ME_INT8;
    }
    if (!strcmp(op, "/")) {
        if (!p_complex(common)) common = p_float(common) ? common : ME_FLOAT64;
        else if (weak_a == weak_b) common = dsl_menudet_division_dtype(a->dtype, b->dtype);
    }
    if (common == ME_AUTO) return p_fail(reason, cap, "unsupported implicit numeric promotion; use an explicit cast");
    n->input_dtype = common;
    n->dtype = is_comparison_node(n) ? ME_BOOL : common;
    return p_wrap((me_expr **)&n->parameters[left_index], common) &&
           p_wrap((me_expr **)&n->parameters[left_index + 1], common);
}

static bool p_validate_literals(const me_expr *n) {
    if (TYPE_MASK(n->type) == ME_CONSTANT) {
        me_scalar value;
        return p_literal_value(n, &value);
    }
    for (int i = 0; i < ARITY(n->type); i++) {
        if (!p_validate_literals(n->parameters[i])) return false;
    }
    return true;
}

bool dsl_menudet_type_expr_profile(me_expr **expr, me_dtype output_dtype, me_dsl_semantic_profile profile,
                                    char *reason, size_t cap) {
    if (!expr || !*expr) return p_fail(reason, cap, "missing menudet expression");
    if (profile != ME_DSL_PROFILE_MENUDET_0_1) return p_fail(reason, cap, "unsupported typed profile");
    if (!p_type(expr, reason, cap, 0)) return false;
    if (!p_validate_literals(*expr)) return p_fail(reason, cap, "source literal is outside its computation dtype");
    if (output_dtype != ME_AUTO) {
        if (is_string_dtype(output_dtype)) return p_context_string_literal(*expr, output_dtype) || p_fail(reason, cap, "incompatible string output family");
        if (!p_numeric(output_dtype) || is_string_dtype((*expr)->dtype)) return p_fail(reason, cap, "unsupported menudet output dtype");
        if (!p_wrap(expr, output_dtype)) return p_fail(reason, cap, "cannot allocate menudet output conversion");
    }
    return true;
}

/* Independent of the ambient host rounding mode. Preserve signed zero. */
static double p_round_even(double x) {
    if (!isfinite(x) || fabs(x) >= 0x1p52) return x;
    double magnitude = fabs(x), base = floor(magnitude), fraction = magnitude - base;
    if (fraction > 0.5 || (fraction == 0.5 && fmod(base, 2.0) != 0.0)) base += 1.0;
    return copysign(base, x);
}

/* NumPy divmod correction: fmod determines the quotient before rounding.
 * floor(x/y) alone is wrong for e.g. float64 1 // 0.1 and infinite inputs.
 * Each float32 step is performed in float32, never narrowed from a double loop. */
#define P_DIVMOD_IMPL(suffix, type, fmod_fn, floor_fn, copysign_fn) \
static type p_floor_divide##suffix(type x, type y) { \
    if (y == 0) return x / y; \
    type rem = fmod_fn(x, y); \
    type div = (x - rem) / y; \
    /* Ordered correction comparisons on a quiet NaN can spuriously raise \
     * invalid on some compiler paths. Preserve arithmetic diagnostics only. */ \
    if (isnan(div)) return div; \
    if (rem != 0 && ((y < 0) != (rem < 0))) div -= 1; \
    if (div != 0) { \
        type floored = floor_fn(div); \
        if (div - floored > (type)0.5) floored += 1; \
        return floored; \
    } \
    return copysign_fn((type)0, x / y); \
}
P_DIVMOD_IMPL(f, float, fmodf, floorf, copysignf)
P_DIVMOD_IMPL(d, double, fmod, floor, copysign)
#undef P_DIVMOD_IMPL

static uint64_t p_gcd(uint64_t a, uint64_t b) {
    while (b) {
        uint64_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}

static int p_combinatoric(const me_expr *node, const char *name, const me_scalar *a,
                          const me_scalar *b, me_scalar *out) {
    me_scalar n_value, k_value;
    if (p_convert(node->dtype, a, ME_UINT64, &n_value) != 0) return ME_EVAL_ERR_INVALID_ARG;
    uint64_t n = n_value.u64, k = n;
    if (strcmp(name, "fac")) {
        if (p_convert(node->dtype, b, ME_UINT64, &k_value) != 0) return ME_EVAL_ERR_INVALID_ARG;
        k = k_value.u64;
        if (k > n) return ME_EVAL_ERR_INVALID_ARG;
    }
    bool choose = !strcmp(name, "ncr");
    if (choose && k > n - k) k = n - k;
    uint64_t acc = 1;
    for (uint64_t i = 0; i < k; i++) {
        uint64_t numerator = choose ? n - k + i + 1 : n - i;
        if (choose) {
            uint64_t denominator = i + 1;
            uint64_t divisor = p_gcd(acc, denominator);
            acc /= divisor;
            denominator /= divisor;
            numerator /= denominator; /* Remaining factor divides exactly. */
        }
        if (dsl_menudet_unsigned_op(ME_UINT64, ME_MENUDET_MUL, acc, numerator, &acc) != 0 ||
            p_convert(ME_UINT64, &(me_scalar){.u64 = acc}, node->dtype, out) != 0) return ME_EVAL_ERR_INVALID_ARG;
    }
    return p_convert(ME_UINT64, &(me_scalar){.u64 = acc}, node->dtype, out) == 0 ? 0 : ME_EVAL_ERR_INVALID_ARG;
}

/* Shared range reduction for the interpreter and prepared semantic callbacks. */
static double p_sincospi(me_dtype dtype, bool cosine, double x) {
    double reduced = remainder(x, 2.0);
    double magnitude = fabs(reduced), result;
    if (!isfinite(x)) result = NAN;
    else if (cosine && (magnitude == 0.0 || magnitude == 1.0)) result = magnitude == 0.0 ? 1.0 : -1.0;
    else if (cosine && magnitude == 0.5) result = 0.0;
    else if (!cosine && (magnitude == 0.0 || magnitude == 1.0)) result = copysign(0.0, x);
    else if (!cosine && magnitude == 0.5) result = copysign(1.0, reduced);
    else {
        bool use_cosine;
        double fraction, sign = 1.0;
        if (cosine) {
            sign = magnitude > 0.5 ? -1.0 : 1.0;
            fraction = magnitude > 0.5 ? 1.0 - magnitude : magnitude;
            use_cosine = fraction <= 0.25;
            if (!use_cosine) fraction = 0.5 - fraction;
        } else {
            sign = copysign(1.0, reduced);
            fraction = magnitude > 0.5 ? 1.0 - magnitude : magnitude;
            use_cosine = fraction > 0.25;
            if (use_cosine) fraction = 0.5 - fraction;
        }
        if (dtype == ME_FLOAT32) {
            float angle = 0x1.921fb6p1f * (float)fraction;
            result = sign * (use_cosine ? cosf(angle) : sinf(angle));
        } else {
            double angle = 0x1.921fb54442d18p1 * fraction;
            result = sign * (use_cosine ? cos(angle) : sin(angle));
        }
    }
    return result;
}

/* Complex math is interpreter-only. Every operation listed here has an explicit
 * NumPy counterpart; names outside the declared set were rejected at type time. */
static int p_complex_math(me_dtype input_dtype, const me_expr *n, const char *name,
                          const me_scalar *a, const me_scalar *b, me_scalar *out) {
    if (!strcmp(name, "real") || !strcmp(name, "imag")) {
        double real, imag;
        p_complex_parts(input_dtype, a, &real, &imag);
        double value = !strcmp(name, "real") ? real : imag;
        if (n->dtype == ME_FLOAT32) out->f32 = (float)value;
        else out->f64 = value;
        return 0;
    }
    if (!strcmp(name, "fabs") || !strcmp(name, "floating_abs")) {
        double real, imag;
        p_complex_parts(input_dtype, a, &real, &imag);
        double value = hypot(real, imag);
        if (n->dtype == ME_FLOAT32) out->f32 = (float)value;
        else out->f64 = value;
        return 0;
    }
    if (!strcmp(name, "minimum") || !strcmp(name, "maximum") ||
        !strcmp(name, "fmin") || !strcmp(name, "fmax")) {
        bool minimum = !strcmp(name, "minimum") || !strcmp(name, "fmin");
        double ar, ai, br, bi;
        p_complex_parts(n->dtype, a, &ar, &ai);
        p_complex_parts(n->dtype, b, &br, &bi);
        /* NumPy propagates a NaN operand; otherwise compare lexicographically. */
        if (isnan(ar) || isnan(ai)) { *out = *a; return 0; }
        if (isnan(br) || isnan(bi)) { *out = *b; return 0; }
        bool take_a = minimum ? (ar < br || (ar == br && ai <= bi)) :
                                (ar > br || (ar == br && ai >= bi));
        *out = take_a ? *a : *b;
        return 0;
    }
    if (!strcmp(name, "sign")) {
        double real, imag;
        p_complex_parts(n->dtype, a, &real, &imag);
        double magnitude = hypot(real, imag);
        p_complex_set(n->dtype, magnitude == 0.0 ? real : real / magnitude,
                             magnitude == 0.0 ? imag : imag / magnitude, out);
        return 0;
    }
    if (!strcmp(name, "square")) {
        double real, imag;
        p_complex_parts(n->dtype, a, &real, &imag);
        p_complex_set(n->dtype, real * real - imag * imag, 2.0 * real * imag, out);
        return 0;
    }
    if (!strcmp(name, "conj")) {
        double real, imag;
        p_complex_parts(n->dtype, a, &real, &imag);
        p_complex_set(n->dtype, real, -imag, out);
        return 0;
    }
    if (!strcmp(name, "rint")) {
        double real, imag;
        p_complex_parts(n->dtype, a, &real, &imag);
        p_complex_set(n->dtype, rint(real), rint(imag), out);
        return 0;
    }
    if (input_dtype == ME_COMPLEX64) {
        float _Complex z = a->c64;
        if (!strcmp(name, "sqrt")) out->c64 = me_csqrtf(z);
        else if (!strcmp(name, "exp")) out->c64 = me_cexpf(z);
        else if (!strcmp(name, "exp2")) out->c64 = me_cexpf(z * (float)M_LN2);
        else if (!strcmp(name, "expm1")) out->c64 = me_cexpf(z) - 1.0f;
        else if (!strcmp(name, "log")) out->c64 = me_clogf(z);
        else if (!strcmp(name, "log2")) out->c64 = me_clogf(z) / (float)M_LN2;
        else if (!strcmp(name, "log10")) out->c64 = me_clogf(z) / (float)M_LN10;
        else if (!strcmp(name, "log1p")) out->c64 = me_clogf(1.0f + z);
        else if (!strcmp(name, "sin")) out->c64 = me_csinf(z);
        else if (!strcmp(name, "cos")) out->c64 = me_ccosf(z);
        else if (!strcmp(name, "tan")) out->c64 = me_ctanf(z);
        else if (!strcmp(name, "asin")) out->c64 = me_casinf(z);
        else if (!strcmp(name, "acos")) out->c64 = me_cacosf(z);
        else if (!strcmp(name, "atan")) out->c64 = me_catanf(z);
        else if (!strcmp(name, "sinh")) out->c64 = me_csinhf(z);
        else if (!strcmp(name, "cosh")) out->c64 = me_ccoshf(z);
        else if (!strcmp(name, "tanh")) out->c64 = me_ctanhf(z);
        else if (!strcmp(name, "asinh")) out->c64 = me_casinhf(z);
        else if (!strcmp(name, "acosh")) out->c64 = me_cacoshf(z);
        else if (!strcmp(name, "atanh")) out->c64 = me_catanhf(z);
        else if (!strcmp(name, "pow")) out->c64 = me_npy_cpowf(z, b->c64);
        else return ME_EVAL_ERR_INVALID_ARG;
        return 0;
    }
    if (!strcmp(name, "sqrt")) out->c128 = me_csqrt(a->c128);
    else if (!strcmp(name, "exp")) out->c128 = me_cexp(a->c128);
    else if (!strcmp(name, "exp2")) out->c128 = me_cexp(a->c128 * M_LN2);
    else if (!strcmp(name, "expm1")) out->c128 = me_cexp(a->c128) - 1.0;
    else if (!strcmp(name, "log")) out->c128 = me_clog(a->c128);
    else if (!strcmp(name, "log2")) out->c128 = me_clog(a->c128) / M_LN2;
    else if (!strcmp(name, "log10")) out->c128 = me_clog(a->c128) / M_LN10;
    else if (!strcmp(name, "log1p")) out->c128 = me_clog(1.0 + a->c128);
    else if (!strcmp(name, "sin")) out->c128 = me_csin(a->c128);
    else if (!strcmp(name, "cos")) out->c128 = me_ccos(a->c128);
    else if (!strcmp(name, "tan")) out->c128 = me_ctan(a->c128);
    else if (!strcmp(name, "asin")) out->c128 = me_casin(a->c128);
    else if (!strcmp(name, "acos")) out->c128 = me_cacos(a->c128);
    else if (!strcmp(name, "atan")) out->c128 = me_catan(a->c128);
    else if (!strcmp(name, "sinh")) out->c128 = me_csinh(a->c128);
    else if (!strcmp(name, "cosh")) out->c128 = me_ccosh(a->c128);
    else if (!strcmp(name, "tanh")) out->c128 = me_ctanh(a->c128);
    else if (!strcmp(name, "asinh")) out->c128 = me_casinh(a->c128);
    else if (!strcmp(name, "acosh")) out->c128 = me_cacosh(a->c128);
    else if (!strcmp(name, "atanh")) out->c128 = me_catanh(a->c128);
    else if (!strcmp(name, "pow")) out->c128 = me_npy_cpow(a->c128, b->c128);
    else return ME_EVAL_ERR_INVALID_ARG;
    return 0;
}

static int p_math(const me_expr *n, const char *name, const me_scalar *a,
                    const me_scalar *b, me_scalar *out) {
    if (!strcmp(name, "minimum") || !strcmp(name, "maximum") ||
        (p_numpy(n) && (!strcmp(name, "fmin") || !strcmp(name, "fmax")))) {
        bool minimum = !strcmp(name, "minimum") || !strcmp(name, "fmin");
        if (p_float(n->dtype)) {
            double x = p_double(n->dtype, a), y = p_double(n->dtype, b);
            bool propagate = !strcmp(name, "minimum") || !strcmp(name, "maximum");
            if (isnan(x)) *out = propagate ? *a : *b;
            else if (isnan(y)) *out = propagate ? *b : *a;
            else if (x == 0 && y == 0) {
                bool negative = minimum ? signbit(x) || signbit(y) : signbit(x) && signbit(y);
                if (n->dtype == ME_FLOAT32) out->f32 = negative ? -0.0f : 0.0f;
                else out->f64 = negative ? -0.0 : 0.0;
            }
            else *out = (minimum ? x < y : x > y) ? *a : *b; /* ties: second operand */
        }
        else if (n->dtype == ME_BOOL) out->b = minimum ? a->b && b->b : a->b || b->b;
        else if (p_unsigned(n->dtype)) out->u64 = (minimum ? a->u64 < b->u64 : a->u64 > b->u64) ? a->u64 : b->u64;
        else out->i64 = (minimum ? a->i64 < b->i64 : a->i64 > b->i64) ? a->i64 : b->i64;
        return 0;
    }
    if (!strcmp(name, "fac") || !strcmp(name, "ncr") || !strcmp(name, "npr")) return p_combinatoric(n, name, a, b, out);
    if (!strcmp(name, "ldexp")) {
        if (b->i64 < INT_MIN || b->i64 > INT_MAX) return ME_EVAL_ERR_INVALID_ARG;
        if (n->dtype == ME_FLOAT32) out->f32 = ldexpf(a->f32, (int)b->i64);
        else out->f64 = ldexp(a->f64, (int)b->i64);
        return 0;
    }
    if (!p_float(n->dtype)) {
        *out = *a; /* Integer ceil/floor/trunc/round/rint are identities. */
        if (p_numpy(n) && !strcmp(name, "fmod")) {
            if (p_unsigned(n->dtype)) out->u64 = b->u64 ? a->u64 % b->u64 : 0;
            else {
                int bits = (int)(dtype_size(n->dtype) * 8);
                int64_t minimum = bits == 64 ? INT64_MIN : -(INT64_C(1) << (bits - 1));
                out->i64 = !b->i64 || (a->i64 == minimum && b->i64 == -1) ? 0 : a->i64 % b->i64;
            }
            return 0;
        }
        if (n->dtype == ME_BOOL) {
            if (!strcmp(name, "imag")) out->b = false;
            return 0;
        }
        if (!strcmp(name, "square")) {
            me_menudet_numeric_status status = p_unsigned(n->dtype) ?
                p_unsigned_op(n, ME_MENUDET_MUL, a->u64, a->u64, &out->u64) :
                p_signed_op(n, ME_MENUDET_MUL, a->i64, a->i64, &out->i64);
            return status == 0 ? 0 : ME_EVAL_ERR_INVALID_ARG;
        }
        if (!strcmp(name, "imag")) {
            if (p_unsigned(n->dtype)) out->u64 = 0;
            else out->i64 = 0;
        }
        if (!strcmp(name, "sign")) {
            if (p_unsigned(n->dtype)) out->u64 = a->u64 != 0;
            else out->i64 = (a->i64 > 0) - (a->i64 < 0);
        }
        if (!strcmp(name, "fabs") && !p_unsigned(n->dtype) && a->i64 < 0) {
            return p_signed_op(n, ME_MENUDET_SUB, 0, a->i64, &out->i64) == 0 ?
                   0 : ME_EVAL_ERR_INVALID_ARG;
        }
        return 0;
    }
    double x = p_double(n->dtype, a);
    if (!strcmp(name, "logaddexp")) {
        double y = p_double(n->dtype, b);
        if (isnan(x) || isnan(y)) {
            if (n->dtype == ME_FLOAT32) out->f32 = NAN;
            else out->f64 = NAN;
        }
        else if (isinf(x) && x == y) *out = *a;
        else if (n->dtype == ME_FLOAT32) {
            float high = fmaxf(a->f32, b->f32), low = fminf(a->f32, b->f32);
            float difference = low - high;
            float term = log1pf(expf(difference));
            out->f32 = high + term;
        }
        else {
            double high = fmax(x, y), low = fmin(x, y);
            out->f64 = high + log1p(exp(low - high));
        }
        return 0;
    }
    if (!strcmp(name, "square") || !strcmp(name, "sign") || !strcmp(name, "conj") ||
        !strcmp(name, "real") || !strcmp(name, "imag")) {
        if (n->dtype == ME_FLOAT32) {
            out->f32 = !strcmp(name, "square") ? a->f32 * a->f32 : !strcmp(name, "imag") ? 0.0f :
                        !strcmp(name, "sign") && a->f32 != 0.0f && !isnan(a->f32) ? copysignf(1.0f, a->f32) :
                        p_numpy(n) && !strcmp(name, "sign") && a->f32 == 0 ? 0.0f : a->f32;
        }
        else out->f64 = !strcmp(name, "square") ? x * x : !strcmp(name, "imag") ? 0.0 :
                        !strcmp(name, "sign") && x != 0.0 && !isnan(x) ? copysign(1.0, x) :
                        p_numpy(n) && !strcmp(name, "sign") && x == 0 ? 0.0 : x;
        return 0;
    }
    if (!strcmp(name, "sinpi") || !strcmp(name, "cospi")) {
        /* Reduce in units of pi, not radians: multiplication first loses the
         * fractional part of large inputs and gives nonzero integer sinpi. */
        double result = p_sincospi(n->dtype,!strcmp(name,"cospi"),x);
        if (n->dtype == ME_FLOAT32) out->f32 = (float)result;
        else out->f64 = result;
        return 0;
    }
    if (!strcmp(name, "exp10")) {
        if (n->dtype == ME_FLOAT32) {
            out->f32 = powf(10.0f, a->f32);
        }
        else {
            out->f64 = pow(10.0, x);
        }
        return 0;
    }
    if (!strcmp(name, "rint") || (p_numpy(n) && !strcmp(name, "round"))) {
        if (n->dtype == ME_FLOAT32) out->f32 = (float)p_round_even(x);
        else out->f64 = p_round_even(x);
        return 0;
    }
    if (!strcmp(name, "floating_abs")) {
        if (n->dtype == ME_FLOAT32) out->f32 = fabsf(a->f32);
        else out->f64 = fabs(a->f64);
        return 0;
    }
    if (!strcmp(name, "fmin") || !strcmp(name, "fmax")) {
        double y = p_double(n->dtype, b);
        if (isnan(x)) { *out = *b; return 0; }
        if (isnan(y)) { *out = *a; return 0; }
        if (x == 0.0 && y == 0.0) {
            bool negative = !strcmp(name, "fmin") ? signbit(x) || signbit(y) : signbit(x) && signbit(y);
            if (n->dtype == ME_FLOAT32) out->f32 = negative ? -0.0f : 0.0f;
            else out->f64 = negative ? -0.0 : 0.0;
            return 0;
        }
    }
#define P_UNARY(fn) if (!strcmp(name, #fn)) { \
    if (n->dtype == ME_FLOAT32) out->f32 = fn##f(a->f32); \
    else out->f64 = fn(a->f64); return 0; }
    /* Kernel-local accelerated selection. Only direct libm-named operations are
     * redirected; Menudet-defined operations above retain their own identity. */
    {
        const me_math_dispatch *dispatch = me_math_dispatch_current();
        me_math_op op = dispatch && dispatch->accelerated ? me_math_op_from_name(name) : ME_MATHOP_COUNT;
        if (op < ME_MATHOP_COUNT) {
            if (n->dtype == ME_FLOAT32) {
                float result;
                if (me_math_scalar_unary_f32(op, a->f32, &result)) {
                    out->f32 = result;
                    return 0;
                }
            }
            else {
                double result;
                if (me_math_scalar_unary_f64(op, a->f64, &result)) {
                    out->f64 = result;
                    return 0;
                }
            }
        }
    }
    P_DIRECT_UNARY(P_UNARY)
    P_UNARY(round);
#undef P_UNARY
#define P_BINARY(fn) if (!strcmp(name, #fn)) { \
    if (n->dtype == ME_FLOAT32) out->f32 = fn##f(a->f32, b->f32); \
    else out->f64 = fn(a->f64, b->f64); return 0; }
    {
        const me_math_dispatch *dispatch = me_math_dispatch_current();
        me_math_op op = dispatch && dispatch->accelerated ? me_math_op_from_name(name) : ME_MATHOP_COUNT;
        if (op < ME_MATHOP_COUNT) {
            if (n->dtype == ME_FLOAT32) {
                float result;
                if (me_math_scalar_binary_f32(op, a->f32, b->f32, &result)) {
                    out->f32 = result;
                    return 0;
                }
            }
            else {
                double result;
                if (me_math_scalar_binary_f64(op, a->f64, b->f64, &result)) {
                    out->f64 = result;
                    return 0;
                }
            }
        }
    }
    P_DIRECT_BINARY(P_BINARY)
    P_BINARY(fmax); P_BINARY(fmin);
#undef P_BINARY
    return ME_EVAL_ERR_INVALID_ARG;
}

typedef struct p_eval_context p_eval_context;

typedef struct {
    const me_expr *expr;
    int alternative;
    p_eval_context *context;
} p_branch_cache;

typedef struct {
    const me_expr *expr;
    me_scalar value;
} p_reduce_cache;

struct p_eval_context {
    const void *const *vars;
    const uint8_t *const *initialized;
    int nvars;
    int nitems;
    const uint8_t *mask;
    /* Per-expression-evaluation cache. The mask/bindings cannot change while
     * this workspace lives, and nothing is retained on the shared program. */
    p_reduce_cache reductions[64];
    int nreductions;
    p_branch_cache branches[64];
    int nbranches;
    struct p_string_allocation *strings;
    /* Invocation-local metadata cache; compiled trees remain immutable and
     * concurrent evaluations never share mutable dispatch state. */
    struct {
        const me_expr *node;
        const char *op, *math;
    } operations[64];
};

static void p_operation(p_eval_context *ctx, const me_expr *node, const char **op, const char **math) {
    size_t slot = ((uintptr_t)node >> 4) & 63;
    for (int probe=0; probe<8; probe++,slot=(slot+1)&63) {
        if (ctx->operations[slot].node == node) {
            *op=ctx->operations[slot].op;
            *math=ctx->operations[slot].math;
            return;
        }
        if (!ctx->operations[slot].node) {
            *op=me_menudet_operator(node);
            *math=*op ? NULL : me_menudet_math_name(node);
            ctx->operations[slot].node=node;
            ctx->operations[slot].op=*op;
            ctx->operations[slot].math=*math;
            return;
        }
    }
    *op=me_menudet_operator(node);
    *math=*op ? NULL : me_menudet_math_name(node);
}

typedef struct p_string_allocation {
    struct p_string_allocation *next;
    size_t used;
    size_t capacity;
    unsigned char data[];
} p_string_allocation;

static void *p_string_alloc(p_eval_context *ctx, size_t size) {
    /* All expression temporaries live until p_context_free(), including nested
     * reduction/selection contexts. Allocate zeroed slabs rather than one heap
     * object per string per lane; never recycle a live temporary. Pointer-size
     * alignment also keeps UTF-32 scratch aligned on supported hosts. */
    const size_t alignment = sizeof(void *);
    if (size > SIZE_MAX - (alignment - 1)) return NULL;
    size_t padded = (size + alignment - 1) & ~(alignment - 1);
    p_string_allocation *value = ctx->strings;
    if (!value || padded > value->capacity - value->used) {
        size_t capacity = padded > 16384 ? padded : 16384;
        if (capacity > SIZE_MAX - sizeof(*value)) return NULL;
        value = calloc(1, sizeof(*value) + capacity);
        if (!value) return NULL;
        value->capacity = capacity;
        value->next = ctx->strings;
        ctx->strings = value;
    }
    void *result = value->data + value->used;
    value->used += padded;
    return result;
}

static int p_eval(const me_expr *n, p_eval_context *ctx, int item, me_scalar *out);

static void p_context_free(p_eval_context *ctx) {
    while (ctx->strings) {
        p_string_allocation *value = ctx->strings;
        ctx->strings = value->next;
        free(value);
    }
    for (int i = 0; i < ctx->nbranches; i++) {
        p_eval_context *child = ctx->branches[i].context;
        p_context_free(child);
        free((void *)child->mask);
        free(child);
    }
    ctx->nbranches = 0;
}

static int p_eval_branch(const me_expr *node, int alternative, bool selected_truth,
                         p_eval_context *parent, int item, me_scalar *out) {
    const me_expr *branch = node->parameters[alternative];
    if (!contains_reduction(branch)) return p_eval(branch, parent, item, out);
    for (int i = 0; i < parent->nbranches; i++) {
        p_branch_cache *entry = &parent->branches[i];
        if (entry->expr == node && entry->alternative == alternative) return p_eval(branch, entry->context, item, out);
    }
    p_eval_context *child = calloc(1, sizeof(*child));
    uint8_t *mask = calloc(parent->nitems ? (size_t)parent->nitems : 1, 1);
    if (!child || !mask) {
        free(child);
        free(mask);
        return ME_EVAL_ERR_OOM;
    }
    child->vars = parent->vars;
    child->initialized = parent->initialized;
    child->nvars = parent->nvars;
    child->nitems = parent->nitems;
    child->mask = mask;
    const me_expr *condition = node->parameters[0];
    for (int i = 0; i < parent->nitems; i++) {
        if (parent->mask && !parent->mask[i]) continue;
        me_scalar value;
        int rc = p_eval(condition, parent, i, &value);
        if (rc) {
            free(child);
            free(mask);
            return rc;
        }
        mask[i] = p_truth(condition->dtype, &value) == selected_truth;
    }
    if (parent->nbranches < 64) {
        parent->branches[parent->nbranches++] = (p_branch_cache){node, alternative, child};
        return p_eval(branch, child, item, out);
    }
    int rc = p_eval(branch, child, item, out);
    p_context_free(child);
    free(mask);
    free(child);
    return rc;
}

static bool p_all_lanes(const uint8_t *lanes, int count) {
    if (!lanes) return true;
    for (int i = 0; i < count; i++) if (!lanes[i]) return false;
    return true;
}

/* Shared by generic reduction evaluation and the exact-bit JIT step helper. */
static void p_extrema_step(me_dtype dtype, me_scalar *acc, const me_scalar *value,
    bool initialized, bool minimum) {
    if (!initialized) *acc = *value;
    else if (p_complex(dtype)) {
        double ar, ai, vr, vi;
        p_complex_parts(dtype, acc, &ar, &ai);
        p_complex_parts(dtype, value, &vr, &vi);
        if (isnan(vr) || isnan(vi)) *acc = *value;
        else if (!(isnan(ar) || isnan(ai))) {
            bool replace = minimum ? (vr < ar || (vr == ar && vi < ai)) :
                                     (vr > ar || (vr == ar && vi > ai));
            if (replace) *acc = *value;
        }
    }
    else if (p_float(dtype)) {
        double x = p_double(dtype, acc), y = p_double(dtype, value);
        if (isnan(y) || (!isnan(x) && (minimum ? y < x : y > x)) ||
            (!isnan(x) && x == 0.0 && y == 0.0 && (minimum ? signbit(y) : !signbit(y)))) *acc = *value;
    } else if (dtype == ME_BOOL) {
        acc->b = minimum ? acc->b && value->b : acc->b || value->b;
    } else if (p_unsigned(dtype)) {
        if (minimum ? value->u64 < acc->u64 : value->u64 > acc->u64) *acc = *value;
    } else if (minimum ? value->i64 < acc->i64 : value->i64 > acc->i64) *acc = *value;
}

static int p_reduce(const me_expr *n, p_eval_context *ctx, me_scalar *out) {
    me_reduce_kind kind = reduction_kind(n->function);
    const me_expr *arg = n->parameters[0];
    me_dtype acc_dtype = n->dtype;
    if (kind == ME_REDUCE_MEAN) {
        acc_dtype = p_float(arg->dtype) || p_complex(arg->dtype) ? arg->dtype :
                    p_unsigned(arg->dtype) ? ME_UINT64 : ME_INT64;
    }
    /* Plain, fully initialized fully participating inputs need neither expression
     * dispatch nor scalar conversion for every lane. The DSL may supply all-one
     * masks/initialization arrays even for inputs: validate those once. Partial
     * participation, uninitialized locals and computed operands retain p_eval.
     * Uniform captures have only one stored scalar, so must broadcast via p_eval
     * rather than reading nitems contiguous values from that scalar address. */
    bool direct_float = arg->dtype == acc_dtype && p_float(acc_dtype);
    bool direct_integer = !p_float(arg->dtype) && p_numeric(arg->dtype) &&
        acc_dtype == (p_unsigned(arg->dtype) ? ME_UINT64 : ME_INT64);
    bool arithmetic = kind == ME_REDUCE_SUM || kind == ME_REDUCE_PROD ||
        (kind == ME_REDUCE_MEAN && direct_integer);
    bool extrema = kind == ME_REDUCE_MIN || kind == ME_REDUCE_MAX;
    bool logical = kind == ME_REDUCE_ANY || kind == ME_REDUCE_ALL;
    if (((arithmetic && (direct_float || direct_integer)) ||
         (extrema && arg->dtype == acc_dtype && p_numeric(arg->dtype)) ||
         (logical && p_numeric(arg->dtype))) &&
        TYPE_MASK(arg->type) == ME_VARIABLE && !(arg->flags & ME_EXPR_FLAG_UNIFORM_INPUT) &&
        is_synthetic_address(arg->bound) &&
        ctx->nitems > 0 && ctx->vars) {
        int index = (int)((const char *)arg->bound - synthetic_var_addresses);
        if (index >= 0 && index < ctx->nvars && ctx->vars[index] &&
            p_all_lanes(ctx->mask, ctx->nitems) &&
            (!ctx->initialized || ctx->initialized[index] == ctx->mask ||
             p_all_lanes(ctx->initialized[index], ctx->nitems))) {
            *out = (me_scalar){0};
            const void *values = ctx->vars[index];
            size_t count = (size_t)ctx->nitems;
            if (logical) {
                if (dsl_menudet_truth_reduce(arg->dtype, values, count,
                    kind == ME_REDUCE_ALL, kind == ME_REDUCE_ALL, &out->b)) return ME_EVAL_SUCCESS;
            } else if (extrema) {
                uint64_t result;
                if (me_extrema_span(arg->dtype, values, count, 0, false,
                    kind == ME_REDUCE_MIN, &result)) {
                    if (acc_dtype == ME_BOOL) out->b = result != 0;
                    else memcpy(out, &result, sizeof(result));
                    return ME_EVAL_SUCCESS;
                }
            } else if (acc_dtype == ME_FLOAT32) {
                out->f32 = kind == ME_REDUCE_PROD ? dsl_menudet_prod_f32(1.0f, values, count) :
                    dsl_menudet_sum_f32(0.0f, values, count);
                return ME_EVAL_SUCCESS;
            } else if (acc_dtype == ME_FLOAT64) {
                out->f64 = kind == ME_REDUCE_PROD ? dsl_menudet_prod_f64(1.0, values, count) :
                    dsl_menudet_sum_f64(0.0, values, count);
                return ME_EVAL_SUCCESS;
            } else {
                uint64_t sum;
                bool ok = kind == ME_REDUCE_PROD ?
                    dsl_menudet_prod_integer(arg->dtype, values, count, 1, true, &sum) :
                    dsl_menudet_sum_integer(arg->dtype, values, count, 0, true, &sum);
                if (!ok) return ME_EVAL_ERR_INVALID_ARG;
                memcpy(out, &sum, sizeof(sum));
                if (kind == ME_REDUCE_MEAN) {
                    double mean = p_double(acc_dtype, out) / (double)count;
                    *out = (me_scalar){0};
                    out->f64 = mean;
                }
                return ME_EVAL_SUCCESS;
            }
        }
    }
    me_scalar acc = {0};
    bool truth = kind == ME_REDUCE_ALL;
    int count = 0;
    if (kind == ME_REDUCE_PROD) {
        if (acc_dtype == ME_FLOAT32) acc.f32 = 1.0f;
        else if (acc_dtype == ME_FLOAT64) acc.f64 = 1.0;
        else if (p_complex(acc_dtype)) p_complex_set(acc_dtype, 1.0, 0.0, &acc);
        else if (p_unsigned(acc_dtype)) acc.u64 = 1;
        else acc.i64 = 1;
    }
    for (int i = 0; i < ctx->nitems; i++) {
        if (ctx->mask && !ctx->mask[i]) continue;
        me_scalar value, converted;
        int rc = p_eval(arg, ctx, i, &value);
        if (rc) return rc;
        if (kind == ME_REDUCE_ALL || kind == ME_REDUCE_ANY) {
            bool lane = p_truth(arg->dtype, &value);
            truth = kind == ME_REDUCE_ALL ? truth && lane : truth || lane;
            count++;
            continue;
        }
        if (p_convert(arg->dtype, &value, acc_dtype, &converted) != 0) return ME_EVAL_ERR_INVALID_ARG;
        if (kind == ME_REDUCE_MIN || kind == ME_REDUCE_MAX) {
            p_extrema_step(acc_dtype, &acc, &converted, count != 0, kind == ME_REDUCE_MIN);
        }
        else if (acc_dtype == ME_FLOAT32) {
            acc.f32 = kind == ME_REDUCE_PROD ? acc.f32 * converted.f32 : acc.f32 + converted.f32;
        }
        else if (acc_dtype == ME_FLOAT64) {
            acc.f64 = kind == ME_REDUCE_PROD ? acc.f64 * converted.f64 : acc.f64 + converted.f64;
        }
        else if (p_complex(acc_dtype)) {
            double ar, ai, cr, ci;
            p_complex_parts(acc_dtype, &acc, &ar, &ai);
            p_complex_parts(acc_dtype, &converted, &cr, &ci);
            if (kind == ME_REDUCE_PROD) p_complex_set(acc_dtype, ar * cr - ai * ci, ar * ci + ai * cr, &acc);
            else p_complex_set(acc_dtype, ar + cr, ai + ci, &acc);
        }
        else {
            me_menudet_integer_op op = kind == ME_REDUCE_PROD ? ME_MENUDET_MUL : ME_MENUDET_ADD;
            me_menudet_numeric_status status = p_unsigned(acc_dtype) ?
                dsl_menudet_unsigned_op(acc_dtype, op, acc.u64, converted.u64, &acc.u64) :
                dsl_menudet_signed_op(acc_dtype, op, acc.i64, converted.i64, &acc.i64);
            if (status) return ME_EVAL_ERR_INVALID_ARG;
        }
        count++;
    }
    if (kind == ME_REDUCE_ANY || kind == ME_REDUCE_ALL) out->b = truth;
    else if (kind == ME_REDUCE_MEAN) {
        if (n->dtype == ME_FLOAT32) out->f32 = count ? acc.f32 / (float)count : NAN;
        else if (p_complex(n->dtype)) {
            double real, imag;
            p_complex_parts(acc_dtype, &acc, &real, &imag);
            p_complex_set(n->dtype, count ? real / (double)count : NAN,
                                  count ? imag / (double)count : NAN, out);
        }
        else out->f64 = count ? p_double(acc_dtype, &acc) / (double)count : NAN;
    }
    else if (!count && (kind == ME_REDUCE_MIN || kind == ME_REDUCE_MAX)) return ME_EVAL_ERR_INVALID_ARG;
    else *out = acc;
    return 0;
}

/* Classify NaN operands by representation instead of relying on relational
 * operators. Compilers may select signaling compare instructions for `>`/`<`
 * (gcc emits comisd on x86) while vectorized batch loops use quiet compares,
 * which made FE_INVALID depend on code generation. Quiet NaNs never raise and
 * signaling NaNs raise here, matching IEEE comparison semantics on every host. */
static bool p_float_compare(me_cmp_kind kind, double x, double y) {
    const uint64_t magnitude = UINT64_C(0x7fffffffffffffff);
    const uint64_t infinity = UINT64_C(0x7ff0000000000000);
    const uint64_t quiet = UINT64_C(0x0008000000000000);
    uint64_t xb, yb;
    memcpy(&xb, &x, sizeof(xb));
    memcpy(&yb, &y, sizeof(yb));
    bool xnan = (xb & magnitude) > infinity, ynan = (yb & magnitude) > infinity;
    if (xnan || ynan) {
#ifdef FE_INVALID
        if ((xnan && !(xb & quiet)) || (ynan && !(yb & quiet))) (void)feraiseexcept(FE_INVALID);
#endif
        return kind == ME_CMP_NE;
    }
    int cmp = (x > y) - (x < y);
    return kind == ME_CMP_NE ? cmp != 0 : kind == ME_CMP_EQ ? cmp == 0 :
        kind == ME_CMP_LT ? cmp < 0 : kind == ME_CMP_LE ? cmp <= 0 :
        kind == ME_CMP_GT ? cmp > 0 : cmp >= 0;
}

static int p_eval(const me_expr *n, p_eval_context *ctx, int item, me_scalar *out) {
    if (TYPE_MASK(n->type) == ME_STRING_CONSTANT) {
        void *value = p_string_alloc(ctx, n->itemsize);
        if (!value) return ME_EVAL_ERR_OOM;
        if (n->dtype == ME_BYTES) {
            const uint32_t *text = n->bound;
            for (size_t i = 0; i < n->str_len; i++) ((uint8_t *)value)[i] = (uint8_t)text[i];
        }
        else memcpy(value, n->bound, n->str_len * sizeof(uint32_t));
        out->string = value;
        return 0;
    }
    if (TYPE_MASK(n->type) == ME_CONSTANT) {
        return p_literal_value(n, out) ? ME_EVAL_SUCCESS : ME_EVAL_ERR_INVALID_ARG;
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE) {
        if (!is_synthetic_address(n->bound)) return ME_EVAL_ERR_INVALID_ARG;
        int index = (int)((const char *)n->bound - synthetic_var_addresses);
        if (index < 0 || index >= ctx->nvars || !ctx->vars[index]) return ME_EVAL_ERR_VAR_MISMATCH;
        if (ctx->initialized && ctx->initialized[index] && !ctx->initialized[index][item]) return ME_EVAL_ERR_INVALID_ARG;
        size_t lane = n->flags & ME_EXPR_FLAG_UNIFORM_INPUT ? 0 : (size_t)item;
        if (is_string_dtype(n->dtype)) out->string = (const unsigned char *)ctx->vars[index] + lane * n->itemsize;
        else read_scalar((const unsigned char *)ctx->vars[index] + lane * dtype_size(n->dtype), n->dtype, out);
        return ME_EVAL_SUCCESS;
    }
    if (me_menudet_string_operation(n)) {
        const void *values[7] = {0};
        me_scalar args[7];
        double indices[7];
        for (int i = 0; i < ARITY(n->type); i++) {
            const me_expr *arg = n->parameters[i];
            int rc = p_eval(arg, ctx, item, &args[i]);
            if (rc) return rc;
            if (is_string_dtype(arg->dtype)) values[i] = args[i].string;
            else {
                indices[i] = p_double(arg->dtype, &args[i]);
                values[i] = &indices[i];
            }
        }
        if (is_string_dtype(n->dtype)) {
            void *value = p_string_alloc(ctx, n->itemsize);
            if (!value) return ME_EVAL_ERR_OOM;
            if (!me_menudet_string_execute(n, values, value)) return ME_EVAL_ERR_INVALID_ARG;
            out->string = value;
        }
        else if (!me_menudet_string_execute(n, values, &out->b)) return ME_EVAL_ERR_INVALID_ARG;
        return 0;
    }
    if (is_reduction_node(n)) {
        for (int i = 0; i < ctx->nreductions; i++) {
            if (ctx->reductions[i].expr == n) {
                *out = ctx->reductions[i].value;
                return 0;
            }
        }
        int rc = p_reduce(n, ctx, out);
        if (!rc && ctx->nreductions < 64) {
            ctx->reductions[ctx->nreductions++] = (p_reduce_cache){n, *out};
        }
        return rc;
    }
    me_expr *a_node = n->parameters[0];
    me_scalar a, b;
    int rc = p_eval(a_node, ctx, item, &a);
    if (rc) return rc;
    if (!n->function) {
        return (p_numpy(n) && !p_weak(a_node) ? p_numpy_convert(a_node->dtype, &a, n->dtype, out) :
                             p_convert(a_node->dtype, &a, n->dtype, out)) == 0 ? 0 : ME_EVAL_ERR_INVALID_ARG;
    }
    const char *op, *math_name;
    p_operation(ctx,n,&op,&math_name);
    if (p_predicate(math_name)) {
        if (p_complex(a_node->dtype)) {
            double real, imag;
            p_complex_parts(a_node->dtype, &a, &real, &imag);
            out->b = !strcmp(math_name, "isfinite") ? isfinite(real) && isfinite(imag) :
                     !strcmp(math_name, "isnan") ? isnan(real) || isnan(imag) :
                     isinf(real) || isinf(imag);
            return 0;
        }
        double x = p_float(a_node->dtype) ? p_double(a_node->dtype, &a) : 0;
        out->b = !strcmp(math_name, "isfinite") ? !p_float(a_node->dtype) || isfinite(x) :
                 !strcmp(math_name, "isnan") ? isnan(x) : !strcmp(math_name, "isinf") ? isinf(x) :
                 p_float(a_node->dtype) ? signbit(x) != 0 : a_node->dtype != ME_BOOL && !p_unsigned(a_node->dtype) && a.i64 < 0;
        return 0;
    }
    if (p_complex(a_node->dtype) && math_name && ARITY(n->type) == 1) {
        return p_complex_math(a_node->dtype, n, math_name, &a, NULL, out);
    }
    if (math_name && ARITY(n->type) == 1) return p_math(n, math_name, &a, NULL, out);
    if (math_name && !strcmp(math_name, "fma")) {
        me_scalar c;
        rc = p_eval(n->parameters[1], ctx, item, &b);
        if (rc) return rc;
        rc = p_eval(n->parameters[2], ctx, item, &c);
        if (rc) return rc;
        if (n->dtype == ME_FLOAT32) out->f32 = fmaf(a.f32, b.f32, c.f32);
        else out->f64 = fma(a.f64, b.f64, c.f64);
        return 0;
    }
    if (!op) op = math_name;
    if (!op) return ME_EVAL_ERR_INVALID_ARG;
    if (!strcmp(op, "not")) {
        out->b = !p_truth(a_node->dtype, &a);
        return 0;
    }
    if (!strcmp(op, "where")) {
        bool selected = p_truth(a_node->dtype, &a);
        int alternative = selected ? 1 : 2;
        int status = p_eval_branch(n, alternative, selected, ctx, item, out);
        if (!status && is_string_dtype(n->dtype)) {
            const me_expr *chosen = n->parameters[alternative];
            void *value = p_string_alloc(ctx, n->itemsize);
            if (!value) return ME_EVAL_ERR_OOM;
            memcpy(value, out->string, chosen->itemsize);
            out->string = value;
        }
        return status;
    }
    bool logical = !strcmp(op, "and") || !strcmp(op, "or");
    if (logical && ((!strcmp(op, "and") && !p_truth(a_node->dtype, &a)) ||
                    (!strcmp(op, "or") && p_truth(a_node->dtype, &a)))) {
        out->b = !strcmp(op, "or");
        return 0;
    }
    if (ARITY(n->type) == 1) {
        if (p_complex(n->dtype)) {
            if (n->dtype == ME_COMPLEX64) out->c64 = -a.c64;
            else out->c128 = -a.c128;
            return 0;
        }
        if (p_float(n->dtype)) {
            if (n->dtype == ME_FLOAT32) out->f32 = -a.f32;
            else out->f64 = -a.f64;
            return 0;
        }
        if (n->dtype == ME_BOOL) {
            out->b = !a.b;
            return 0;
        }
        me_menudet_numeric_status status;
        if (p_unsigned(n->dtype)) {
            status = p_unsigned_op(n, !strcmp(op, "~") ? ME_MENUDET_XOR : ME_MENUDET_SUB,
                                              !strcmp(op, "~") ? UINT64_MAX >> (64 - 8 * dtype_size(n->dtype)) : 0,
                                              a.u64, &out->u64);
        }
        else status = p_signed_op(n, !strcmp(op, "~") ? ME_MENUDET_XOR : ME_MENUDET_SUB,
                                             !strcmp(op, "~") ? -1 : 0, a.i64, &out->i64);
        return status == 0 ? 0 : ME_EVAL_ERR_INVALID_ARG;
    }
    const me_expr *b_node = n->parameters[1];
    rc = logical ? p_eval_branch(n, 1, !strcmp(op, "and"), ctx, item, &b) : p_eval(b_node, ctx, item, &b);
    if (rc) return rc;
    int64_t power_exponent;
    if (((op[0] == '*' && op[1] == '*') || (math_name && !strcmp(math_name,"pow"))) &&
        p_power_chain(n,&power_exponent)) {
        if (n->dtype == ME_FLOAT32) out->f32=dsl_menudet_powi_f32(a.f32,power_exponent);
        else out->f64=dsl_menudet_powi_f64(a.f64,power_exponent);
        return 0;
    }
    if (math_name) {
        if (p_complex(a_node->dtype)) return p_complex_math(a_node->dtype, n, math_name, &a, &b, out);
        return p_math(n, math_name, &a, &b, out);
    }
    if (logical) {
        out->b = p_truth(b_node->dtype, &b);
        return 0;
    }
    if (is_comparison_node(n)) {
        int cmp = 0;
        bool unordered = false;
        if (p_complex(a_node->dtype)) {
            double ar, ai, br, bi;
            p_complex_parts(a_node->dtype, &a, &ar, &ai);
            p_complex_parts(b_node->dtype, &b, &br, &bi);
            me_cmp_kind kind = comparison_kind(n->function);
            if (kind == ME_CMP_EQ || kind == ME_CMP_NE) {
                /* NumPy complex equality is component-wise, so a NaN component
                 * never compares equal. */
                bool equal = ar == br && ai == bi;
                out->b = kind == ME_CMP_EQ ? equal : !equal;
                return 0;
            }
            /* Ordering is lexicographic on (real, imag); any NaN is unordered. */
            unordered = isnan(ar) || isnan(ai) || isnan(br) || isnan(bi);
            if (!unordered) {
                cmp = ar < br ? -1 : ar > br ? 1 : ai < bi ? -1 : ai > bi ? 1 : 0;
            }
            out->b = !unordered && (kind == ME_CMP_LT ? cmp < 0 : kind == ME_CMP_LE ? cmp <= 0 :
                     kind == ME_CMP_GT ? cmp > 0 : cmp >= 0);
            return 0;
        }
        if (p_float(a_node->dtype)) {
            double x = p_double(a_node->dtype, &a), y = p_double(b_node->dtype, &b);
            out->b = p_float_compare(comparison_kind(n->function), x, y);
            return 0;
        }
        else if (p_unsigned(a_node->dtype) && !p_unsigned(b_node->dtype)) {
            cmp = -dsl_menudet_compare_signed_unsigned(b_node->dtype == ME_BOOL ? (int64_t)b.b : b.i64, a.u64);
        }
        else if (!p_unsigned(a_node->dtype) && p_unsigned(b_node->dtype)) {
            cmp = dsl_menudet_compare_signed_unsigned(a_node->dtype == ME_BOOL ? (int64_t)a.b : a.i64, b.u64);
        }
        else if (p_unsigned(a_node->dtype)) cmp = (a.u64 > b.u64) - (a.u64 < b.u64);
        else {
            int64_t x = a_node->dtype == ME_BOOL ? (int64_t)a.b : a.i64;
            int64_t y = b_node->dtype == ME_BOOL ? (int64_t)b.b : b.i64;
            cmp = (x > y) - (x < y);
        }
        me_cmp_kind kind = comparison_kind(n->function);
        out->b = kind == ME_CMP_NE ? (unordered || cmp != 0) :
                 !unordered && (kind == ME_CMP_EQ ? cmp == 0 : kind == ME_CMP_LT ? cmp < 0 :
                 kind == ME_CMP_LE ? cmp <= 0 : kind == ME_CMP_GT ? cmp > 0 : cmp >= 0);
        return 0;
    }
    if (p_complex(n->dtype)) {
        double ar, ai, br, bi;
        p_complex_parts(n->dtype, &a, &ar, &ai);
        p_complex_parts(n->dtype, &b, &br, &bi);
        double rr = 0.0, ri = 0.0;
        if (!strcmp(op, "+")) { rr = ar + br; ri = ai + bi; }
        else if (!strcmp(op, "-")) { rr = ar - br; ri = ai - bi; }
        else if (!strcmp(op, "*")) { rr = ar * br - ai * bi; ri = ar * bi + ai * br; }
        else if (!strcmp(op, "/")) {
            /* Smith's algorithm avoids avoidable overflow in |b|^2. */
            if (fabs(br) >= fabs(bi)) {
                double ratio = bi / br, denom = br + bi * ratio;
                rr = (ar + ai * ratio) / denom;
                ri = (ai - ar * ratio) / denom;
            }
            else {
                double ratio = br / bi, denom = br * ratio + bi;
                rr = (ar * ratio + ai) / denom;
                ri = (ai * ratio - ar) / denom;
            }
        }
        else if (!strcmp(op, "**")) {
            return p_complex_math(n->dtype, n, "pow", &a, &b, out);
        }
        else return ME_EVAL_ERR_INVALID_ARG;
        p_complex_set(n->dtype, rr, ri, out);
        return 0;
    }
    if (p_float(n->dtype)) {
        if (!strcmp(op, "**")) {
            if (n->dtype == ME_FLOAT32) {
                if (me_math_scalar_binary_f32(ME_MATHOP_POW, a.f32, b.f32, &out->f32)) return 0;
            }
            else if (me_math_scalar_binary_f64(ME_MATHOP_POW, a.f64, b.f64, &out->f64)) return 0;
        }
        if (n->dtype == ME_FLOAT32) {
            float x = a.f32, y = b.f32;
            if (!strcmp(op, "+")) out->f32 = x + y;
            else if (!strcmp(op, "-")) out->f32 = x - y;
            else if (!strcmp(op, "*")) out->f32 = x * y;
            else if (!strcmp(op, "/")) out->f32 = x / y;
            else if (!strcmp(op, "//")) out->f32 = p_numpy(n) ? p_floor_dividef(x, y) : floorf(x / y);
            else if (!strcmp(op, "%")) {
                float rem = fmodf(x, y);
                if (rem != 0.0f && signbit(rem) != signbit(y)) rem += y;
                out->f32 = rem == 0.0f ? copysignf(0.0f, y) : rem;
            }
            else out->f32 = powf(x, y);
        }
        else {
            double x = a.f64, y = b.f64;
            if (!strcmp(op, "+")) out->f64 = x + y;
            else if (!strcmp(op, "-")) out->f64 = x - y;
            else if (!strcmp(op, "*")) out->f64 = x * y;
            else if (!strcmp(op, "/")) out->f64 = x / y;
            else if (!strcmp(op, "//")) out->f64 = p_numpy(n) ? p_floor_divided(x, y) : floor(x / y);
            else if (!strcmp(op, "%")) {
                double rem = fmod(x, y);
                if (rem != 0.0 && signbit(rem) != signbit(y)) rem += y;
                out->f64 = rem == 0.0 ? copysign(0.0, y) : rem;
            }
            else out->f64 = pow(x, y);
        }
        return 0;
    }
    if (n->dtype == ME_BOOL) {
        out->b = !strcmp(op, "&") || !strcmp(op, "*") ? a.b && b.b :
                 !strcmp(op, "|") || !strcmp(op, "+") ? a.b || b.b : a.b != b.b;
        return 0;
    }
    me_menudet_integer_op integer_op;
    if (!strcmp(op, "+")) integer_op = ME_MENUDET_ADD;
    else if (!strcmp(op, "-")) integer_op = ME_MENUDET_SUB;
    else if (!strcmp(op, "*")) integer_op = ME_MENUDET_MUL;
    else if (!strcmp(op, "%")) integer_op = ME_MENUDET_MOD;
    else if (!strcmp(op, "//")) integer_op = ME_MENUDET_FLOORDIV;
    else if (!strcmp(op, "**")) integer_op = ME_MENUDET_POW;
    else if (!strcmp(op, "<<")) integer_op = ME_MENUDET_SHL;
    else if (!strcmp(op, ">>")) integer_op = ME_MENUDET_SHR;
    else if (!strcmp(op, "&")) integer_op = ME_MENUDET_AND;
    else if (!strcmp(op, "|")) integer_op = ME_MENUDET_OR;
    else integer_op = ME_MENUDET_XOR;
    if (!p_numpy(n) && (integer_op == ME_MENUDET_SHL || integer_op == ME_MENUDET_SHR)) {
        me_scalar count;
        if (p_convert(b_node->dtype, &b, ME_INT64, &count) != 0 || count.i64 < 0 ||
            count.i64 >= (int64_t)(8 * dtype_size(n->dtype))) return ME_EVAL_ERR_INVALID_ARG;
        if (p_unsigned(n->dtype)) b.u64 = (uint64_t)count.i64;
        else b.i64 = count.i64;
    }
    me_menudet_numeric_status status = p_unsigned(n->dtype) ?
        p_unsigned_op(n, integer_op, a.u64, b.u64, &out->u64) :
        p_signed_op(n, integer_op, a.i64, b.i64, &out->i64);
    if (status != 0 && !p_unsigned(n->dtype) && integer_op == ME_MENUDET_POW && b.i64 < 0) {
        return ME_DSL_MENUDET_ERR_NEG_INT_POW;
    }
    return status == 0 ? 0 : ME_EVAL_ERR_INVALID_ARG;
}

/* Ordinary libm functions share one preparation-time registry. Float32 callbacks
 * use native float arguments/results: widening an sNaN just to transport it can
 * add exceptions to bit-oriented operations such as copysign. Do not substitute
 * vector math or reinterpret special Menudet rules
 * (rint/round, minimum/maximum/fmin/fmax, sinpi/cospi, etc.) as plain libm calls. */
static bool p_libm_snan_f32(float x) {
    uint32_t bits;
    memcpy(&bits,&x,sizeof(bits));
    return (bits & UINT32_C(0x7fc00000)) == UINT32_C(0x7f800000) &&
        (bits & UINT32_C(0x003fffff)) != 0;
}

static float p_libm_sensitive_f32(const char *name, float x, float y) {
    /* Preserve the installed interpreter's exact sNaN observation and payload
     * handling, including any host-compiler choices about p_math's double x.
     * Indirection prevents specializing a different copy of p_math here. */
    static const me_expr node = {.dtype = ME_FLOAT32,.flags = ME_EXPR_FLAG_NUMPY_1_1};
    me_scalar a = {.f32 = x}, b = {.f32 = y}, result = {0};
    int (*volatile evaluate)(const me_expr *,const char *,const me_scalar *,const me_scalar *,me_scalar *) = p_math;
    evaluate(&node,name,&a,&b,&result);
    return result.f32;
}

static float p_libm_fabs_f32(float x) {
    /* Ordinary fabs and floating_abs have different interpreter paths. Only
     * ordinary fabs needs this rare fallback; normal inputs still call libm. */
    return p_libm_snan_f32(x) ? p_libm_sensitive_f32("fabs",x,0) : fabsf(x);
}

static float p_libm_copysign_f32(float x, float y) {
    /* Do not widen y: a signaling NaN can merely supply its sign bit. */
    return p_libm_snan_f32(x) || p_libm_snan_f32(y) ?
        p_libm_sensitive_f32("copysign",x,y) : copysignf(x,y);
}

static bool p_libm_nan_f32(float x) {
    uint32_t bits;
    memcpy(&bits,&x,sizeof(bits));
    return (bits & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000);
}

static bool p_libm_nan_f64(double x) {
    uint64_t bits;
    memcpy(&bits,&x,sizeof(bits));
    return (bits & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000);
}

static double p_libm_sensitive_f64(const char *name, double x, double y) {
    static const me_expr node = {.dtype = ME_FLOAT64,.flags = ME_EXPR_FLAG_NUMPY_1_1};
    me_scalar a = {.f64 = x}, b = {.f64 = y}, result = {0};
    int (*volatile evaluate)(const me_expr *,const char *,const me_scalar *,const me_scalar *,me_scalar *) = p_math;
    evaluate(&node,name,&a,&b,&result);
    return result.f64;
}

/* These are semantic callbacks, not substitutions with similarly named libm
 * functions. Normal lanes avoid name dispatch; NaN lanes use the authoritative
 * interpreter path before any floating comparison can alter their status. */
#define P_SEMANTIC_UNARY(T,S,NAN_TEST,FALLBACK,POW) \
static T p_semantic_square_##S(T x) { return NAN_TEST(x) ? FALLBACK("square",x,0) : x*x; } \
static T p_semantic_sign_##S(T x) { return NAN_TEST(x) ? FALLBACK("sign",x,0) : x == 0 ? (T)0 : x > 0 ? (T)1 : (T)-1; } \
static T p_semantic_real_##S(T x) { return NAN_TEST(x) ? FALLBACK("real",x,0) : x; } \
static T p_semantic_conj_##S(T x) { return NAN_TEST(x) ? FALLBACK("conj",x,0) : x; } \
static T p_semantic_imag_##S(T x) { return NAN_TEST(x) ? FALLBACK("imag",x,0) : (T)0; } \
static T p_semantic_round_##S(T x) { return NAN_TEST(x) ? FALLBACK("round",x,0) : (T)p_round_even((double)x); } \
static T p_semantic_exp10_##S(T x) { return NAN_TEST(x) ? FALLBACK("exp10",x,0) : POW((T)10,x); }
P_SEMANTIC_UNARY(float,f32,p_libm_nan_f32,p_libm_sensitive_f32,powf)
P_SEMANTIC_UNARY(double,f64,p_libm_nan_f64,p_libm_sensitive_f64,pow)
#undef P_SEMANTIC_UNARY

#define P_MINMAX_CALLBACK(T,S,NAME,MINIMUM,NAN_TEST,FALLBACK) \
static T p_semantic_##NAME##_##S(T x, T y) { \
    if (NAN_TEST(x) || NAN_TEST(y)) return FALLBACK(#NAME,x,y); \
    if (x == 0 && y == 0) { bool negative = MINIMUM ? signbit(x) || signbit(y) : signbit(x) && signbit(y); \
        return negative ? -(T)0.0 : (T)0.0; } \
    return (MINIMUM ? x < y : x > y) ? x : y; }
#define P_MINMAX_PRECISION(T,S,NAN_TEST,FALLBACK) \
    P_MINMAX_CALLBACK(T,S,minimum,true,NAN_TEST,FALLBACK) \
    P_MINMAX_CALLBACK(T,S,maximum,false,NAN_TEST,FALLBACK) \
    P_MINMAX_CALLBACK(T,S,fmin,true,NAN_TEST,FALLBACK) \
    P_MINMAX_CALLBACK(T,S,fmax,false,NAN_TEST,FALLBACK)
P_MINMAX_PRECISION(float,f32,p_libm_nan_f32,p_libm_sensitive_f32)
P_MINMAX_PRECISION(double,f64,p_libm_nan_f64,p_libm_sensitive_f64)
#undef P_MINMAX_PRECISION
#undef P_MINMAX_CALLBACK

#define P_LOGADDEXP_CALLBACK(T,S,NAN_TEST,FALLBACK,MAXIMUM,MINIMUM,LOG1P,EXP) \
static T p_semantic_logaddexp_##S(T x, T y) { \
    if (NAN_TEST(x) || NAN_TEST(y)) return FALLBACK("logaddexp",x,y); \
    if (isinf(x) && x == y) return x; \
    T high = MAXIMUM(x,y), low = MINIMUM(x,y); \
    T difference = low-high; T term = LOG1P(EXP(difference)); return high+term; }
P_LOGADDEXP_CALLBACK(float,f32,p_libm_nan_f32,p_libm_sensitive_f32,fmaxf,fminf,log1pf,expf)
P_LOGADDEXP_CALLBACK(double,f64,p_libm_nan_f64,p_libm_sensitive_f64,fmax,fmin,log1p,exp)
#undef P_LOGADDEXP_CALLBACK

static float p_semantic_sinpi_f32(float x) { return (float)p_sincospi(ME_FLOAT32,false,(double)x); }
static float p_semantic_cospi_f32(float x) { return (float)p_sincospi(ME_FLOAT32,true,(double)x); }
static double p_semantic_sinpi_f64(double x) { return p_sincospi(ME_FLOAT64,false,x); }
static double p_semantic_cospi_f64(double x) { return p_sincospi(ME_FLOAT64,true,x); }

const void *dsl_menudet_resolve_unary_math(const me_expr *node) {
    if (!node || !IS_FUNCTION(node->type) || ARITY(node->type) != 1 ||
        (node->dtype != ME_FLOAT32 && node->dtype != ME_FLOAT64)) return NULL;
    const char *name = me_menudet_math_name(node);
    if (!name) return NULL;
    {
        me_math_op op = me_math_op_from_name(name);
        const me_math_dispatch *dispatch = me_math_dispatch_current();
        if (op < ME_MATHOP_COUNT && dispatch) {
            bool mapped = node->dtype == ME_FLOAT32 ? dispatch->unary_f32[op] != NULL :
                                                     dispatch->unary_f64[op] != NULL;
            /* Per-lane accelerated calls must replay the kernel policy through
             * the generic node bridge, never a bare libm pointer. */
            if (mapped) return NULL;
        }
    }
    if (node->dtype == ME_FLOAT32 && !strcmp(name,"fabs")) return (const void *)p_libm_fabs_f32;
    static const struct {
        const char *name;
        float (*f32)(float);
        double (*f64)(double);
    } functions[] = {
#define P_UNARY_ENTRY(fn) {#fn, fn##f, fn},
        P_DIRECT_UNARY(P_UNARY_ENTRY)
#undef P_UNARY_ENTRY
        {"floating_abs", fabsf, fabs},
        {"square", p_semantic_square_f32, p_semantic_square_f64},
        {"sign", p_semantic_sign_f32, p_semantic_sign_f64},
        {"real", p_semantic_real_f32, p_semantic_real_f64},
        {"conj", p_semantic_conj_f32, p_semantic_conj_f64},
        {"imag", p_semantic_imag_f32, p_semantic_imag_f64},
        {"round", p_semantic_round_f32, p_semantic_round_f64},
        {"rint", p_semantic_round_f32, p_semantic_round_f64},
        {"exp10", p_semantic_exp10_f32, p_semantic_exp10_f64},
        {"sinpi", p_semantic_sinpi_f32, p_semantic_sinpi_f64},
        {"cospi", p_semantic_cospi_f32, p_semantic_cospi_f64},
    };
    for (size_t i = 0; i < sizeof(functions)/sizeof(functions[0]); i++) {
        if (!strcmp(name, functions[i].name)) return node->dtype == ME_FLOAT32 ?
            (const void *)functions[i].f32 : (const void *)functions[i].f64;
    }
    return NULL;
}

const void *dsl_menudet_resolve_binary_math(const me_expr *node) {
    if (!node || !IS_FUNCTION(node->type) || ARITY(node->type) != 2 ||
        (node->dtype != ME_FLOAT32 && node->dtype != ME_FLOAT64)) return NULL;
    /* Operator identity wins over a libm alias: NumPy remainder is floor-mod,
     * not C remainder's nearest-quotient operation. Floating power, unlike
     * divmod, already delegates directly to the matching libm precision. */
    const char *op = me_menudet_operator(node);
    if (op && (!strcmp(op,"%") || !strcmp(op,"//"))) return NULL;
    bool power = op && !strcmp(op,"**");
    const char *name = power ? "pow" : me_menudet_math_name(node);
    if (!name) return NULL;
    {
        me_math_op op = me_math_op_from_name(name);
        const me_math_dispatch *dispatch = me_math_dispatch_current();
        if (op < ME_MATHOP_COUNT && dispatch) {
            bool mapped = node->dtype == ME_FLOAT32 ? dispatch->binary_f32[op] != NULL :
                                                     dispatch->binary_f64[op] != NULL;
            if (mapped) return NULL;
        }
    }
    if (power || !strcmp(name,"pow")) return node->dtype == ME_FLOAT32 ? (const void *)powf : (const void *)pow;
    if (node->dtype == ME_FLOAT32 && !strcmp(name,"copysign")) return (const void *)p_libm_copysign_f32;
    if (!strcmp(name,"ldexp")) return node->dtype == ME_FLOAT32 ? (const void *)ldexpf : (const void *)ldexp;
    static const struct {
        const char *name;
        float (*f32)(float, float);
        double (*f64)(double, double);
    } functions[] = {
#define P_BINARY_ENTRY(fn) {#fn, fn##f, fn},
        P_DIRECT_BINARY(P_BINARY_ENTRY)
#undef P_BINARY_ENTRY
        {"minimum", p_semantic_minimum_f32, p_semantic_minimum_f64},
        {"maximum", p_semantic_maximum_f32, p_semantic_maximum_f64},
        {"fmin", p_semantic_fmin_f32, p_semantic_fmin_f64},
        {"fmax", p_semantic_fmax_f32, p_semantic_fmax_f64},
        {"logaddexp", p_semantic_logaddexp_f32, p_semantic_logaddexp_f64},
    };
    for (size_t i = 0; i < sizeof(functions)/sizeof(functions[0]); i++) {
        if (!strcmp(name, functions[i].name)) return node->dtype == ME_FLOAT32 ?
            (const void *)functions[i].f32 : (const void *)functions[i].f64;
    }
    return NULL;
}

const void *dsl_menudet_resolve_ternary_math(const me_expr *node) {
    if (!node || !IS_FUNCTION(node->type) || ARITY(node->type) != 3 ||
        (node->dtype != ME_FLOAT32 && node->dtype != ME_FLOAT64)) return NULL;
    const char *name = me_menudet_math_name(node);
    return name && !strcmp(name,"fma") ? (node->dtype == ME_FLOAT32 ? (const void *)fmaf : (const void *)fma) : NULL;
}

#define P_PREDICATE_CALLBACK(NAME) \
static bool p_predicate_##NAME##_f64(double x) { return NAME(x) != 0; } \
static bool p_predicate_##NAME##_f32(float x) { double wide=(double)x; return NAME(wide) != 0; }
P_PREDICATE_CALLBACK(isfinite)
P_PREDICATE_CALLBACK(isinf)
P_PREDICATE_CALLBACK(isnan)
P_PREDICATE_CALLBACK(signbit)
#undef P_PREDICATE_CALLBACK

const void *dsl_menudet_resolve_predicate(const me_expr *node) {
    if (!node || !IS_FUNCTION(node->type) || ARITY(node->type) != 1) return NULL;
    const me_expr *arg = node->parameters[0];
    if (!arg || (arg->dtype != ME_FLOAT32 && arg->dtype != ME_FLOAT64)) return NULL;
    const char *name = me_menudet_math_name(node);
    if (!name) return NULL;
#define P_PREDICATE_ENTRY(NAME) if (!strcmp(name,#NAME)) return arg->dtype == ME_FLOAT32 ? \
    (const void *)p_predicate_##NAME##_f32 : (const void *)p_predicate_##NAME##_f64;
    P_PREDICATE_ENTRY(isfinite)
    P_PREDICATE_ENTRY(isinf)
    P_PREDICATE_ENTRY(isnan)
    P_PREDICATE_ENTRY(signbit)
#undef P_PREDICATE_ENTRY
    return NULL;
}
#undef P_DIRECT_UNARY
#undef P_DIRECT_BINARY

/* Private JIT bridges replay the evaluator's scalar routines so the host
 * compiler never has to reproduce promotion, libm choice or exception policy. */
double dsl_menudet_jit_unary_math(const void *node, double x) {
    const me_expr *n = node;
    me_scalar a = {0}, result = {0};
    if (n->dtype == ME_FLOAT32) a.f32 = (float)x;
    else a.f64 = x;
    p_math(n, me_menudet_math_name(n), &a, NULL, &result);
    return n->dtype == ME_FLOAT32 ? (double)result.f32 : result.f64;
}

double dsl_menudet_jit_binary_math(const void *node, double x, double y) {
    const me_expr *n = node;
    /* Probe the operator first: divmod/power are not math names, and the
     * math-name lookup is comparatively expensive for these per-lane calls. */
    const char *op = me_menudet_operator(n);
    bool divmod_pow = op && (!strcmp(op, "//") || !strcmp(op, "%") || !strcmp(op, "**"));
    me_scalar result = {0};
    if (divmod_pow) {
        if (n->dtype == ME_FLOAT32) {
            float xf = (float)x, yf = (float)y;
            if (!strcmp(op, "//")) result.f32 = p_numpy(n) ? p_floor_dividef(xf, yf) : floorf(xf / yf);
            else if (!strcmp(op, "%")) {
                float rem = fmodf(xf, yf);
                if (rem != 0.0f && signbit(rem) != signbit(yf)) rem += yf;
                result.f32 = rem == 0.0f ? copysignf(0.0f, yf) : rem;
            }
            else result.f32 = powf(xf, yf);
        }
        else {
            if (!strcmp(op, "//")) result.f64 = p_numpy(n) ? p_floor_divided(x, y) : floor(x / y);
            else if (!strcmp(op, "%")) {
                double rem = fmod(x, y);
                if (rem != 0.0 && signbit(rem) != signbit(y)) rem += y;
                result.f64 = rem == 0.0 ? copysign(0.0, y) : rem;
            }
            else result.f64 = pow(x, y);
        }
        return n->dtype == ME_FLOAT32 ? (double)result.f32 : result.f64;
    }
    me_scalar a = {0}, b = {0};
    if (n->dtype == ME_FLOAT32) { a.f32 = (float)x; b.f32 = (float)y; }
    else { a.f64 = x; b.f64 = y; }
    p_math(n, me_menudet_math_name(n), &a, &b, &result);
    return n->dtype == ME_FLOAT32 ? (double)result.f32 : result.f64;
}

bool dsl_menudet_jit_predicate(const void *node, double x) {
    const char *name = me_menudet_math_name((const me_expr *)node);
    return !strcmp(name, "isfinite") ? isfinite(x) :
           !strcmp(name, "isnan") ? isnan(x) :
           !strcmp(name, "isinf") ? isinf(x) : signbit(x) != 0;
}

/* Integer remainder/floor-division/shift/bitwise reuse the exact checked
 * modular routines; operands arrive as raw bit patterns. */
uint64_t dsl_menudet_jit_int_op(const void *node, uint64_t a, uint64_t b, int *status) {
    if (*status) return 0;
    const me_expr *n = node;
    const char *op = me_menudet_operator(n);
    bool complement = op && !strcmp(op, "~");
    me_menudet_integer_op iop;
    if (op && !strcmp(op, "+")) iop = ME_MENUDET_ADD;
    else if (op && !strcmp(op, "-")) iop = ME_MENUDET_SUB;
    else if (op && !strcmp(op, "*")) iop = ME_MENUDET_MUL;
    else if (op && !strcmp(op, "%")) iop = ME_MENUDET_MOD;
    else if (op && !strcmp(op, "//")) iop = ME_MENUDET_FLOORDIV;
    else if (op && !strcmp(op, "<<")) iop = ME_MENUDET_SHL;
    else if (op && !strcmp(op, ">>")) iop = ME_MENUDET_SHR;
    else if (op && !strcmp(op, "&")) iop = ME_MENUDET_AND;
    else if (op && !strcmp(op, "|")) iop = ME_MENUDET_OR;
    else if (op && !strcmp(op, "^")) iop = ME_MENUDET_XOR;
    else if (complement) iop = ME_MENUDET_XOR;
    else return 0;
    me_scalar result = {0};
    me_menudet_numeric_status rc;
    if (p_unsigned(n->dtype)) {
        uint64_t right = complement ? (UINT64_MAX >> (64 - 8 * (int)dtype_size(n->dtype))) : b;
        rc = p_unsigned_op(n, iop, a, right, &result.u64);
        if (rc) *status = ME_EVAL_ERR_INVALID_ARG;
        return result.u64;
    }
    int64_t left, right;
    memcpy(&left, &a, sizeof(left));
    memcpy(&right, &b, sizeof(right));
    if (complement) right = -1;
    if (ARITY(n->type) == 1 && op && !strcmp(op, "-")) { right = left; left = 0; }
    rc = p_signed_op(n, iop, left, right, &result.i64);
    if (rc) *status = ME_EVAL_ERR_INVALID_ARG;
    return (uint64_t)result.i64;
}

/* Exact-bit transport for specialized checked-operation helpers. */
static me_scalar p_jit_decode(me_dtype dtype, uint64_t bits) {
    me_scalar value = {0};
    if (dtype == ME_FLOAT32) {
        uint32_t raw = (uint32_t)bits;
        memcpy(&value.f32, &raw, sizeof(raw));
    } else if (dtype == ME_FLOAT64) {
        memcpy(&value.f64, &bits, sizeof(bits));
    } else if (dtype == ME_BOOL) {
        value.b = bits != 0;
    } else if (p_unsigned(dtype)) {
        value.u64 = bits;
    } else {
        memcpy(&value.i64, &bits, sizeof(bits));
    }
    return value;
}

/* Reuse the authoritative conversion routines without reconstructing an
 * expression/context. Strong integer casts stay modular; weak operands and
 * floating inputs retain their checked conversions. */
static uint64_t p_jit_checked_cast(const me_expr *operation, uint64_t bits, int *status) {
    const me_expr *arg = operation->parameters[0];
    me_scalar value = p_jit_decode(arg->dtype, bits), result = {0};
    me_menudet_numeric_status rc = p_numpy(operation) && !p_weak(arg) ?
        p_numpy_convert(arg->dtype, &value, operation->dtype, &result) :
        p_convert(arg->dtype, &value, operation->dtype, &result);
    if (rc) {
        *status = ME_EVAL_ERR_INVALID_ARG;
        return 0;
    }
    return p_unsigned(operation->dtype) ? result.u64 : (uint64_t)result.i64;
}

/* Encode the scalar representation without floating arithmetic. */
static uint64_t p_jit_encode(me_dtype dtype, const me_scalar *value) {
    if (dtype == ME_BOOL) return value->b;
    if (p_unsigned(dtype)) return value->u64;
    uint64_t result = 0;
    if (dtype == ME_FLOAT32) {
        uint32_t raw;
        memcpy(&raw, &value->f32, sizeof(raw));
        result = raw;
    } else if (dtype == ME_FLOAT64) memcpy(&result, &value->f64, sizeof(result));
    else memcpy(&result, &value->i64, sizeof(result));
    return result;
}

/* Plain inputs keep the already optimized reducer, including its masked/NaN
 * fallback. One block-local context is inexpensive; no expression is rebuilt. */
static uint64_t p_jit_direct_reduction(const me_expr *operation, uint64_t values,
    uint64_t mask, uint64_t count, int *status) {
    const me_expr *arg = operation->parameters[0];
    if (count > INT_MAX || TYPE_MASK(arg->type) != ME_VARIABLE || !is_synthetic_address(arg->bound)) {
        *status = ME_EVAL_ERR_INVALID_ARG;
        return 0;
    }
    int index = (int)((const char *)arg->bound - synthetic_var_addresses);
    if (index < 0 || index >= ME_MAX_VARS) {
        *status = ME_EVAL_ERR_INVALID_ARG;
        return 0;
    }
    const void *vars[ME_MAX_VARS] = {0};
    vars[index] = (const void *)(uintptr_t)values;
    p_eval_context context = {.vars = vars, .nvars = index + 1, .nitems = (int)count,
        .mask = (const uint8_t *)(uintptr_t)mask};
    me_scalar result = {0};
    int rc = p_reduce(operation, &context, &result);
    p_context_free(&context);
    if (rc) {
        *status = rc;
        return 0;
    }
    return p_jit_encode(operation->dtype, &result);
}

/* One integer-arithmetic/extrema/truth step with invocation-local state.
 * The map is evaluated by generated code before this call, even when a truth
 * result is already determined. Never reconstruct an expression or skip a lane. */
static uint64_t p_jit_reduction_step(const me_expr *operation, uint64_t accumulator,
    uint64_t bits, bool initialized, int *status) {
    const me_expr *arg = operation->parameters[0];
    me_reduce_kind kind = reduction_kind(operation->function);
    me_scalar value = p_jit_decode(arg->dtype, bits);
    if (kind == ME_REDUCE_ANY || kind == ME_REDUCE_ALL) {
        bool lane = p_truth(arg->dtype, &value);
        return kind == ME_REDUCE_ALL ? accumulator != 0 && lane : accumulator != 0 || lane;
    }
    if (kind == ME_REDUCE_SUM || kind == ME_REDUCE_PROD || kind == ME_REDUCE_MEAN) {
        me_dtype acc_dtype = kind == ME_REDUCE_MEAN ?
            (p_unsigned(arg->dtype) ? ME_UINT64 : ME_INT64) : operation->dtype;
        me_scalar acc = p_jit_decode(acc_dtype, accumulator), converted = {0};
        me_menudet_integer_op op = kind == ME_REDUCE_PROD ? ME_MENUDET_MUL : ME_MENUDET_ADD;
        int rc = p_convert(arg->dtype, &value, acc_dtype, &converted);
        if (!rc) rc = p_unsigned(acc_dtype) ?
            dsl_menudet_unsigned_op(acc_dtype,op,acc.u64,converted.u64,&acc.u64) :
            dsl_menudet_signed_op(acc_dtype,op,acc.i64,converted.i64,&acc.i64);
        if (rc) {
            *status = ME_EVAL_ERR_INVALID_ARG;
            return 0;
        }
        return p_jit_encode(acc_dtype, &acc);
    }
    if (kind != ME_REDUCE_MIN && kind != ME_REDUCE_MAX) {
        *status = ME_EVAL_ERR_INVALID_ARG;
        return 0;
    }
    me_scalar acc = p_jit_decode(operation->dtype, accumulator), converted = {0};
    if (p_convert(arg->dtype, &value, operation->dtype, &converted)) {
        *status = ME_EVAL_ERR_INVALID_ARG;
        return 0;
    }
    p_extrema_step(operation->dtype, &acc, &converted, initialized, kind == ME_REDUCE_MIN);
    return p_jit_encode(operation->dtype, &acc);
}

/* Execute an audited scalar operation or a qualified plain-input reduction. Typed
 * operands arrive as exact bits; replacement variable leaves retain categories
 * so checked weak conversions and modular strong operations stay distinct. */
uint64_t dsl_menudet_jit_checked(const void *node, uint64_t a, uint64_t b, uint64_t c, int *status) {
    if (*status) return 0;
    const me_expr *original = node;
    int arity = ARITY(original->type);
    if (is_reduction_node(original)) {
        /* The high count bit distinguishes a whole-block plain-input request
         * from a per-lane extrema/truth step (whose c is only zero or one). */
        if (c & (UINT64_C(1) << 63)) {
            return p_jit_direct_reduction(original, a, b, c & INT64_MAX, status);
        }
        if (c == (UINT64_C(1) << 62) && reduction_kind(original->function) == ME_REDUCE_MEAN) {
            const me_expr *arg = original->parameters[0];
            me_dtype acc_dtype = p_unsigned(arg->dtype) ? ME_UINT64 : ME_INT64;
            me_scalar acc = p_jit_decode(acc_dtype, a), result = {0};
            result.f64 = b ? p_double(acc_dtype, &acc) / (double)b : NAN;
            return p_jit_encode(original->dtype, &result);
        }
        return p_jit_reduction_step(original, a, b, c != 0, status);
    }
    if (arity < 1 || arity > 3) {
        *status = ME_EVAL_ERR_INVALID_ARG;
        return 0;
    }
    if (arity == 1 && !original->function && original->dtype != ME_BOOL &&
        p_numeric(original->dtype) && !p_float(original->dtype)) {
        return p_jit_checked_cast(original, a, status);
    }
    union { me_expr alignment; unsigned char bytes[sizeof(me_expr) + 2 * sizeof(void *)]; } storage;
    me_expr *operation = (me_expr *)storage.bytes;
    memcpy(operation, original, sizeof(me_expr));
    me_expr leaves[3] = {{0}};
    me_scalar values[3] = {{0}}, typed[3] = {{0}};
    uint64_t bits[] = {a, b, c};
    const void *vars[3];
    for (int j = 0; j < arity; j++) {
        const me_expr *arg = original->parameters[j];
        memcpy(&leaves[j], arg, offsetof(me_expr, parameters));
        leaves[j].type = ME_VARIABLE;
        leaves[j].bound = synthetic_var_addresses + j;
        operation->parameters[j] = &leaves[j];
        if (arg->dtype == ME_FLOAT32) {
            uint32_t raw = (uint32_t)bits[j];
            memcpy(&values[j].f32, &raw, sizeof(raw));
        } else if (arg->dtype == ME_FLOAT64) memcpy(&values[j].f64, &bits[j], sizeof(bits[j]));
        else if (arg->dtype == ME_BOOL) values[j].b = bits[j] != 0;
        else if (p_unsigned(arg->dtype)) values[j].u64 = bits[j];
        else memcpy(&values[j].i64, &bits[j], sizeof(bits[j]));
        write_scalar(&typed[j], arg->dtype, arg->dtype, &values[j]);
        vars[j] = &typed[j];
    }
    p_eval_context context = {.vars = vars, .nvars = arity, .nitems = 1};
    me_scalar result = {0};
    int rc = p_eval(operation, &context, 0, &result);
    p_context_free(&context);
    if (rc) { *status = rc; return 0; }
    uint64_t output = 0;
    if (operation->dtype == ME_FLOAT32) {
        uint32_t raw;
        memcpy(&raw, &result.f32, sizeof(raw));
        output = raw;
    } else if (operation->dtype == ME_FLOAT64) memcpy(&output, &result.f64, sizeof(output));
    else if (operation->dtype == ME_BOOL) output = result.b;
    else if (p_unsigned(operation->dtype)) output = result.u64;
    else memcpy(&output, &result.i64, sizeof(output));
    return output;
}

static bool p_jit_nan_compare(const void *node, double x, double y);

bool dsl_menudet_float_compare(const void *node, double x, double y) {
    /* Execute the exact host comparison path: NaN exception instructions differ
     * between host/JIT compilers even when Boolean values are identical. Only
     * the already-computed operands enter this bridge, not their expression trees. */
    const me_expr *original = node;
    uint64_t xb, yb;
    memcpy(&xb,&x,sizeof(xb)); memcpy(&yb,&y,sizeof(yb));
    if ((xb & UINT64_C(0x7fffffffffffffff)) <= UINT64_C(0x7ff0000000000000) &&
        (yb & UINT64_C(0x7fffffffffffffff)) <= UINT64_C(0x7ff0000000000000)) {
        /* Finite/infinite comparisons cannot raise. Keep the rare NaN path on
         * the exact evaluator instruction sequence; avoid recursive dispatch
         * for ordinary lanes without changing classification/exception policy. */
        int cmp = (x > y) - (x < y);
        me_cmp_kind kind = comparison_kind(original->function);
        return kind == ME_CMP_NE ? cmp != 0 : kind == ME_CMP_EQ ? cmp == 0 :
            kind == ME_CMP_LT ? cmp < 0 : kind == ME_CMP_LE ? cmp <= 0 :
            kind == ME_CMP_GT ? cmp > 0 : cmp >= 0;
    }
    return p_jit_nan_compare(node,x,y);
}

#ifdef _MSC_VER
__declspec(noinline)
#else
__attribute__((noinline))
#endif
static bool p_jit_nan_compare(const void *node, double x, double y) {
    const me_expr *original = node;
    /* Leaves are allocated only through the header, not sizeof(me_expr), whose
     * trailing parameters[1] slot need not exist on a variable/constant. */
    me_expr left = {0}, right = {0};
    memcpy(&left, original->parameters[0], offsetof(me_expr, parameters));
    memcpy(&right, original->parameters[1], offsetof(me_expr, parameters));
    /* p_literal_value intentionally rejects NaNs; use typed variables instead. */
    me_scalar values[2] = {{0},{0}};
    if (left.dtype == ME_FLOAT32) values[0].f32 = (float)x;
    else if (left.dtype == ME_BOOL) values[0].b = x != 0;
    else values[0].f64 = x;
    if (right.dtype == ME_FLOAT32) values[1].f32 = (float)y;
    else if (right.dtype == ME_BOOL) values[1].b = y != 0;
    else values[1].f64 = y;
    const void *vars[2] = {&values[0],&values[1]};
    left.type = right.type = ME_VARIABLE;
    left.bound = synthetic_var_addresses; right.bound = synthetic_var_addresses + 1;
    /* me_expr has trailing operand storage; allocate sufficient stack space. */
    union { me_expr expr; unsigned char bytes[sizeof(me_expr)+2*sizeof(void *)]; } storage;
    memcpy(&storage.expr,original,offsetof(me_expr, parameters));
    storage.expr.parameters[0] = &left; storage.expr.parameters[1] = &right;
    p_eval_context ctx = {.vars=vars,.nvars=2,.nitems=1}; me_scalar result;
    return p_eval(&storage.expr,&ctx,0,&result) == 0 && result.b;
}

/* JIT arithmetic strips end in a typed comparison without a scalar bridge per
 * lane. Classify NaNs by bits first, so the common vector loop cannot introduce
 * different NaN exception instructions. Rare NaN strips replay the exact host
 * comparison bridge, preserving both Boolean results and aggregate FP status. */
#define P_COMPARE_LOOP(OP) \
    for (int i=0; i<count; i++) out[i] = a[i*as] OP b[i*bs];
#define P_COMPARE_BATCH(T,S,U,MASK,INF) \
void dsl_menudet_batch_compare_##S(const void *node, const T *a, int as, \
                                  const T *b, int bs, uint8_t *restrict out, int count) { \
    U nan_bits = 0; \
    for (int i=0; i<count; i++) { \
        U x, y; memcpy(&x,a+i*as,sizeof(x)); memcpy(&y,b+i*bs,sizeof(y)); \
        nan_bits |= ((x & MASK) > INF) | ((y & MASK) > INF); \
    } \
    if (nan_bits) { \
        for (int i=0; i<count; i++) out[i] = dsl_menudet_float_compare(node,a[i*as],b[i*bs]); \
        return; \
    } \
    switch (comparison_kind(((const me_expr *)node)->function)) { \
        case ME_CMP_EQ: P_COMPARE_LOOP(==) break; \
        case ME_CMP_NE: P_COMPARE_LOOP(!=) break; \
        case ME_CMP_LT: P_COMPARE_LOOP(<) break; \
        case ME_CMP_LE: P_COMPARE_LOOP(<=) break; \
        case ME_CMP_GT: P_COMPARE_LOOP(>) break; \
        case ME_CMP_GE: P_COMPARE_LOOP(>=) break; \
        default: break; \
    } \
}
P_COMPARE_BATCH(float,f32,uint32_t,UINT32_C(0x7fffffff),UINT32_C(0x7f800000))
P_COMPARE_BATCH(double,f64,uint64_t,UINT64_C(0x7fffffffffffffff),UINT64_C(0x7ff0000000000000))
#undef P_COMPARE_BATCH
#undef P_COMPARE_LOOP

int dsl_menudet_eval_expr(const me_expr *expr, const void *const *vars, int nvars,
                           const uint8_t *const *initialized,
                           int item, int nitems, const uint8_t *mask, void *out) {
    if (!expr || !out || item < 0 || nitems < 0 || nvars < 0 || (!vars && nvars)) return ME_EVAL_ERR_INVALID_ARG;
    p_eval_context ctx = {.vars = vars, .initialized = initialized, .nvars = nvars, .nitems = nitems, .mask = mask};
    dsl_menudet_fp_state saved;
    if (!dsl_menudet_fp_begin(&saved)) return ME_EVAL_ERR_INVALID_ARG;
    me_scalar value;
    int rc = p_eval(expr, &ctx, item, &value);
    if (!rc) {
        if (is_string_dtype(expr->dtype)) memcpy(out, value.string, expr->itemsize);
        else write_scalar(out, expr->dtype, expr->dtype, &value);
    }
    p_context_free(&ctx);
    if (!dsl_menudet_fp_end(&saved)) return ME_EVAL_ERR_INVALID_ARG;
    return rc;
}

/* Small invocation-local program. Only total numerical operations and lazy
 * floating selections qualify: no checked conversions, reductions or indexed locals.
 * This is interpretation over bounded vectors, not generated/compiled code.
 * Moving across lanes is safe here because the only observable side effects
 * are the union of IEEE flags. Masked/possibly uninitialized lanes stay scalar. */
#define P_BATCH_NODES 128
#define P_BATCH_LANES 256
typedef enum { P_BATCH_LEAF, P_BATCH_CAST, P_BATCH_NEG, P_BATCH_ADD,
    P_BATCH_SUB, P_BATCH_MUL, P_BATCH_DIV, P_BATCH_MATH, P_BATCH_COMPARE,
    P_BATCH_POWER, P_BATCH_POWER_CHAIN, P_BATCH_MASK, P_BATCH_SELECT, P_BATCH_MOD,
    P_BATCH_AND, P_BATCH_OR, P_BATCH_XOR } p_batch_op;
typedef struct {
    const me_expr *expr;
    p_batch_op op;
    int left, right, third, guard;
    bool mask_truth;
    const void *math;
    me_math_op math_op;
    const me_math_dispatch *math_dispatch;
    bool uniform;
    int64_t exponent;
} p_batch_instruction;
typedef struct {
    p_batch_instruction instructions[P_BATCH_NODES];
    int count;
} p_batch_program;
static bool p_batch_same_instruction(const p_batch_instruction *a, const p_batch_instruction *b) {
    if (a->op != b->op || a->uniform != b->uniform ||
        a->guard != b->guard || a->third != b->third || a->mask_truth != b->mask_truth ||
        a->expr->type != b->expr->type || a->expr->dtype != b->expr->dtype ||
        a->expr->flags != b->expr->flags) return false;
    if (a->op == P_BATCH_LEAF) {
        if (TYPE_MASK(a->expr->type) == ME_VARIABLE) return a->expr->bound == b->expr->bound;
        if (TYPE_MASK(a->expr->type) != ME_CONSTANT) return false;
        if (p_float(a->expr->dtype)) {
            return a->expr->dtype == ME_FLOAT32 ?
                memcmp(&a->expr->literal_f32, &b->expr->literal_f32, sizeof(float)) == 0 :
                memcmp(&a->expr->value, &b->expr->value, sizeof(double)) == 0;
        }
        return a->expr->integer_magnitude == b->expr->integer_magnitude;
    }
    return a->left == b->left && a->right == b->right &&
        (a->op != P_BATCH_COMPARE || comparison_kind(a->expr->function) == comparison_kind(b->expr->function)) &&
        a->math == b->math && a->math_op == b->math_op &&
        a->math_dispatch == b->math_dispatch && a->exponent == b->exponent;
}
static int p_batch_append(p_batch_program *program, const p_batch_instruction *instruction) {
    for (int i = 0; i < program->count; i++) {
        if (p_batch_same_instruction(&program->instructions[i], instruction)) return i;
    }
    if (program->count == P_BATCH_NODES) return -1;
    int result = program->count++;
    program->instructions[result] = *instruction;
    return result;
}

/* Integer conversions are lane-local: widening is a plain extension, while
 * narrowing follows the interpreter's modular conversion. Captured integer
 * literals arrive as uniform int64 weak scalars, so narrowing must stay
 * batchable. Float destinations keep the existing bridge; float/integer mixes
 * retain scalar semantics. */
static bool p_batch_integer_conversion(me_dtype from, me_dtype to) {
    return p_integer(from) && p_integer(to);
}

/* Eagerly evaluating an inactive branch is observationally identical only when
 * it cannot raise floating-point exceptions: plain lanes, value-preserving
 * integer conversions, and integer bitwise/arithmetic. Float math keeps the
 * contiguous-run guards so inactive lanes never touch the FP status flags. */
static bool p_batch_eager_safe(const me_expr *n) {
    if (!n) return false;
    int kind = TYPE_MASK(n->type);
    if (kind == ME_VARIABLE || kind == ME_CONSTANT) return true;
    if (!IS_FUNCTION(n->type) || is_reduction_node(n)) return false;
    if (n->dtype != ME_BOOL && !p_integer(n->dtype)) return false;
    if (!n->function) {
        const me_expr *arg = n->parameters[0];
        return ARITY(n->type) == 1 && arg && (arg->dtype == ME_BOOL || p_integer(arg->dtype));
    }
    const char *op = me_menudet_operator(n);
    if (!op) return false;
    int arity = ARITY(n->type);
    bool flag_neutral =
        (arity == 2 && (!strcmp(op,"&") || !strcmp(op,"|") || !strcmp(op,"^") ||
                        !strcmp(op,"+") || !strcmp(op,"-") || !strcmp(op,"*"))) ||
        (arity == 1 && !strcmp(op,"-"));
    if (!flag_neutral) return false;
    for (int i = 0; i < arity; i++) if (!p_batch_eager_safe(n->parameters[i])) return false;
    return true;
}

static int p_batch_build(p_batch_program *program, const me_expr *n,
    p_eval_context *ctx, int depth, int guard) {
    if (!n || depth > 32 || program->count == P_BATCH_NODES || dtype_size(n->dtype) > sizeof(double _Complex)) return -1;
    p_batch_instruction instruction = {.expr=n,.op=P_BATCH_LEAF,.left=-1,.right=-1,
        .third=-1,.guard=guard};
    int kind=TYPE_MASK(n->type);
    if (kind == ME_VARIABLE) {
        instruction.guard = -1; /* Reading/copying leaves has no numerical effects. */
        instruction.uniform=(n->flags & ME_EXPR_FLAG_UNIFORM_INPUT) != 0;
        if (!is_synthetic_address(n->bound) || !p_numeric(n->dtype)) return -1;
        int index=(int)((const char *)n->bound-synthetic_var_addresses);
        if (index < 0 || index >= ctx->nvars || !ctx->vars[index] ||
            (ctx->initialized && ctx->initialized[index] &&
             !p_all_lanes(ctx->initialized[index], ctx->nitems))) return -1;
    } else if (kind == ME_CONSTANT) {
        instruction.guard = -1;
        instruction.uniform=true;
        /* Typed floating literals cannot fail construction. Inspect exponent
         * bits without changing FP status during admission. */
        if (p_complex(n->dtype)) {
            /* Complex numeric literals are contextual real integer literals;
             * captured complex values arrive as uniform variables instead. */
            if (!(n->flags & ME_EXPR_FLAG_INTEGER_LITERAL) ||
                ((n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) &&
                 n->integer_magnitude > UINT64_C(9223372036854775808))) return -1;
        } else if (!p_float(n->dtype)) {
            if (!p_numeric(n->dtype) || n->dtype == ME_BOOL || !(n->flags & ME_EXPR_FLAG_INTEGER_LITERAL)) return -1;
            unsigned bits=(unsigned)dtype_size(n->dtype)*8;
            bool negative=(n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) != 0;
            uint64_t limit=p_unsigned(n->dtype) ? UINT64_MAX >> (64-bits) :
                negative ? UINT64_C(1) << (bits-1) : UINT64_MAX >> (65-bits);
            if ((negative && p_unsigned(n->dtype)) || n->integer_magnitude > limit) return -1;
        } else if (!(n->flags & ME_EXPR_FLAG_INTEGER_LITERAL)) {
            uint64_t bits; memcpy(&bits,&n->value,8);
            if ((bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000)) return -1;
        }
    } else {
        if (!IS_FUNCTION(n->type) || !p_numeric(n->dtype) || is_reduction_node(n)) return -1;
        bool floating=p_float(n->dtype);
        bool is_complex=p_complex(n->dtype);
        bool comparison=is_comparison_node(n);
        int arity=ARITY(n->type);
        const char *selection = me_menudet_operator(n);
        /* Boolean and integral bitwise operators are lane-local. Other boolean
         * results (predicates, reductions) retain scalar evaluation. */
        bool bitwise = arity == 2 && selection &&
            (!strcmp(selection,"&") || !strcmp(selection,"|") || !strcmp(selection,"^"));
        if (!comparison && n->dtype == ME_BOOL && !bitwise) return -1;
        if (!comparison && !floating && !is_complex && (!p_numpy(n) || p_weak(n))) return -1;
        if (arity == 3 && selection && !strcmp(selection, "where")) {
            const me_expr *condition = n->parameters[0];
            const me_expr *yes = n->parameters[1], *no = n->parameters[2];
            if (!floating || condition->dtype != ME_BOOL ||
                yes->dtype != n->dtype || no->dtype != n->dtype) return -1;
            instruction.third = p_batch_build(program, condition, ctx, depth+1, guard);
            if (instruction.third < 0) return -1;
            /* Flag-neutral branches may run on every lane: the select still
             * picks the active one, so inactive lanes cannot be observed. */
            int yes_guard = -1, no_guard = -1;
            if (!p_batch_eager_safe(yes) || !p_batch_eager_safe(no)) {
                p_batch_instruction mask = {.expr=condition,.op=P_BATCH_MASK,
                    .left=instruction.third,.right=guard,.third=-1,.guard=-1,.mask_truth=true};
                yes_guard = p_batch_append(program, &mask);
                mask.mask_truth = false;
                no_guard = p_batch_append(program, &mask);
                if (yes_guard < 0 || no_guard < 0) return -1;
            }
            instruction.left = p_batch_build(program, yes, ctx, depth+1, yes_guard);
            instruction.right = p_batch_build(program, no, ctx, depth+1, no_guard);
            if (instruction.left < 0 || instruction.right < 0) return -1;
            instruction.op = P_BATCH_SELECT;
            return p_batch_append(program, &instruction);
        }
        if (arity < 1 || arity > 2) return -1;
        const me_expr *left=n->parameters[0];
        if (comparison) {
            /* Keep the arithmetic/math subtree batched for boolean outputs too.
             * Mixed integer domains and complex ordering retain scalar semantics. */
            if (arity != 2) return -1;
            me_dtype right = ((const me_expr *)n->parameters[1])->dtype;
            if (!(p_float(left->dtype) && left->dtype == right) &&
                !(p_integer(left->dtype) && p_integer(right) &&
                  (left->dtype != ME_UINT64 || p_unsigned(right)) &&
                  (right != ME_UINT64 || p_unsigned(left->dtype)))) return -1;
            instruction.op=P_BATCH_COMPARE;
        } else if (!n->function && arity == 1 && p_numeric(left->dtype) &&
            (is_complex || (floating && !p_complex(left->dtype)) ||
             p_batch_integer_conversion(left->dtype, n->dtype))) instruction.op=P_BATCH_CAST;
        else {
            const char *op=me_menudet_operator(n);
            const char *name=op ? NULL : me_menudet_math_name(n);
            if (floating && arity == 2 && left->dtype == n->dtype &&
                ((const me_expr *)n->parameters[1])->dtype == n->dtype &&
                ((op && !strcmp(op,"**")) || (name && !strcmp(name,"pow")))) {
                /* Keep strict/libm rounding, but bind power once per tile rather
                 * than rejecting the entire expression to scalar interpretation. */
                instruction.op=P_BATCH_POWER;
                if (p_power_chain(n,&instruction.exponent)) instruction.op=P_BATCH_POWER_CHAIN;
                instruction.math=dsl_menudet_resolve_binary_math(n);
                if (instruction.op == P_BATCH_POWER && !instruction.math) {
                    const me_math_dispatch *dispatch=me_math_dispatch_current();
                    if (!dispatch || !(n->dtype == ME_FLOAT32 ?
                        dispatch->binary_f32[ME_MATHOP_POW] != NULL :
                        dispatch->binary_f64[ME_MATHOP_POW] != NULL)) return -1;
                    instruction.math_dispatch=dispatch;
                    instruction.math_op=ME_MATHOP_POW;
                }
            }
            else if (op && arity == 1 && !strcmp(op,"-") && left->dtype == n->dtype)
                instruction.op=P_BATCH_NEG;
            else if (op && arity == 2 && left->dtype == n->dtype &&
                     ((const me_expr *)n->parameters[1])->dtype == n->dtype) {
                /* Strong NumPy int32 remainder is total, unlike checked integer
                 * division; other remainder domains retain scalar evaluation. */
                instruction.op=!strcmp(op,"+") ? P_BATCH_ADD : !strcmp(op,"-") ? P_BATCH_SUB :
                    !strcmp(op,"*") ? P_BATCH_MUL : !strcmp(op,"/") ? P_BATCH_DIV :
                    !strcmp(op,"%") && n->dtype == ME_INT32 ? P_BATCH_MOD :
                    !strcmp(op,"&") ? P_BATCH_AND : !strcmp(op,"|") ? P_BATCH_OR :
                    !strcmp(op,"^") ? P_BATCH_XOR : P_BATCH_LEAF;
                if (instruction.op == P_BATCH_LEAF || (!floating && instruction.op == P_BATCH_DIV)) return -1;
            } else if (floating && arity == 1 && left->dtype == n->dtype &&
                       (instruction.math=dsl_menudet_resolve_unary_math(n)) != NULL)
                instruction.op=P_BATCH_MATH;
            else if (floating && arity == 1 && left->dtype == n->dtype) {
                const char *name=me_menudet_math_name(n);
                me_math_op op=me_math_op_from_name(name);
                const me_math_dispatch *dispatch=me_math_dispatch_current();
                bool mapped=dispatch && op < ME_MATHOP_COUNT && (n->dtype == ME_FLOAT32 ?
                    dispatch->unary_f32[op] != NULL : dispatch->unary_f64[op] != NULL);
                if (!mapped) return -1;
                instruction.op=P_BATCH_MATH;
                instruction.math_op=op;
                instruction.math_dispatch=dispatch;
            }
            else return -1;
        }
        instruction.left=p_batch_build(program,left,ctx,depth+1,guard);
        if (instruction.left < 0) return -1;
        if (arity == 2) {
            instruction.right=instruction.op == P_BATCH_POWER_CHAIN && instruction.exponent == 2 ?
                instruction.left : p_batch_build(program,n->parameters[1],ctx,depth+1,guard);
            if (instruction.right < 0) return -1;
        }
        if (instruction.op == P_BATCH_POWER_CHAIN && instruction.exponent == 2) instruction.op=P_BATCH_MUL;
        instruction.uniform=program->instructions[instruction.left].uniform &&
            (instruction.right < 0 || program->instructions[instruction.right].uniform);
    }
    return p_batch_append(program, &instruction);
}
static void p_batch_splat(unsigned char *out, const void *value, size_t width, int count) {
    /* Fixed-size bit copies, including signaling NaNs: no scalar conversion,
     * per-lane dispatch or variable-size memcpy call inside the fill loop. */
    switch (width) {
        case 1: for (int i=0; i<count; i++) memcpy(out+i,value,1); break;
        case 2: for (int i=0; i<count; i++) memcpy(out+(size_t)i*2,value,2); break;
        case 4: for (int i=0; i<count; i++) memcpy(out+(size_t)i*4,value,4); break;
        case 8: for (int i=0; i<count; i++) memcpy(out+(size_t)i*8,value,8); break;
        case 16: for (int i=0; i<count; i++) memcpy(out+(size_t)i*16,value,16); break;
        default: break;
    }
}
static bool p_batch_cast(me_dtype from, me_dtype to, const void *source, void *out, int count) {
    if (p_complex(to)) {
#define P_BATCH_COMPLEX_CAST_CASE(D,T,S) \
        case D: if (to == ME_COMPLEX64) dsl_menudet_batch_cast_##S##_c64((const T *)source,out,count); \
            else dsl_menudet_batch_cast_##S##_c128((const T *)source,out,count); return true;
        switch (from) {
            P_BATCH_COMPLEX_CAST_CASE(ME_INT8,int8_t,i8) P_BATCH_COMPLEX_CAST_CASE(ME_UINT8,uint8_t,u8)
            P_BATCH_COMPLEX_CAST_CASE(ME_INT16,int16_t,i16) P_BATCH_COMPLEX_CAST_CASE(ME_UINT16,uint16_t,u16)
            P_BATCH_COMPLEX_CAST_CASE(ME_INT32,int32_t,i32) P_BATCH_COMPLEX_CAST_CASE(ME_UINT32,uint32_t,u32)
            P_BATCH_COMPLEX_CAST_CASE(ME_INT64,int64_t,i64) P_BATCH_COMPLEX_CAST_CASE(ME_UINT64,uint64_t,u64)
            P_BATCH_COMPLEX_CAST_CASE(ME_FLOAT32,float,f32) P_BATCH_COMPLEX_CAST_CASE(ME_FLOAT64,double,f64)
            case ME_COMPLEX64:
                if (to == ME_COMPLEX128) { dsl_menudet_batch_cast_c64_c128(source,out,count); return true; }
                return false;
            case ME_COMPLEX128:
                if (to == ME_COMPLEX64) { dsl_menudet_batch_cast_c128_c64(source,out,count); return true; }
                return false;
            default: return false;
        }
#undef P_BATCH_COMPLEX_CAST_CASE
    }
    /* Identity conversions are bit copies. The typed switch below assumes a
     * floating destination, so an unhandled integer target must decline. */
    if (from == to && p_integer(from)) {
        memmove(out, source, (size_t)count * dtype_size(from));
        return true;
    }
    /* Implicit promotion only inserts value-preserving integer extensions. */
#define P_BATCH_INT_CAST(FROM_D,FROM,FROM_S,TO,TO_S) \
    if (from == FROM_D) { \
        dsl_menudet_batch_cast_##FROM_S##_##TO_S((const FROM *)source,(TO *)out,count); \
        return true; \
    }
    if (to == ME_INT16) {
        P_BATCH_INT_CAST(ME_INT8,int8_t,i8,int16_t,i16)
        P_BATCH_INT_CAST(ME_UINT8,uint8_t,u8,int16_t,i16)
    } else if (to == ME_INT32) {
        P_BATCH_INT_CAST(ME_INT8,int8_t,i8,int32_t,i32)
        P_BATCH_INT_CAST(ME_UINT8,uint8_t,u8,int32_t,i32)
        P_BATCH_INT_CAST(ME_INT16,int16_t,i16,int32_t,i32)
        P_BATCH_INT_CAST(ME_UINT16,uint16_t,u16,int32_t,i32)
    } else if (to == ME_INT64) {
        P_BATCH_INT_CAST(ME_INT8,int8_t,i8,int64_t,i64)
        P_BATCH_INT_CAST(ME_UINT8,uint8_t,u8,int64_t,i64)
        P_BATCH_INT_CAST(ME_INT16,int16_t,i16,int64_t,i64)
        P_BATCH_INT_CAST(ME_UINT16,uint16_t,u16,int64_t,i64)
        P_BATCH_INT_CAST(ME_INT32,int32_t,i32,int64_t,i64)
        P_BATCH_INT_CAST(ME_UINT32,uint32_t,u32,int64_t,i64)
    } else if (to == ME_UINT16) {
        P_BATCH_INT_CAST(ME_UINT8,uint8_t,u8,uint16_t,u16)
    } else if (to == ME_UINT32) {
        P_BATCH_INT_CAST(ME_UINT8,uint8_t,u8,uint32_t,u32)
        P_BATCH_INT_CAST(ME_UINT16,uint16_t,u16,uint32_t,u32)
    } else if (to == ME_UINT64) {
        P_BATCH_INT_CAST(ME_UINT8,uint8_t,u8,uint64_t,u64)
        P_BATCH_INT_CAST(ME_UINT16,uint16_t,u16,uint64_t,u64)
        P_BATCH_INT_CAST(ME_UINT32,uint32_t,u32,uint64_t,u64)
    }
#undef P_BATCH_INT_CAST
    if (!p_float(to)) return false;
#define P_BATCH_CAST_CASE(D,T,S) \
    case D: if (to == ME_FLOAT32) dsl_menudet_batch_cast_##S##_f32((const T *)source,(float *)out,count); \
        else dsl_menudet_batch_cast_##S##_f64((const T *)source,(double *)out,count); return true;
    switch (from) {
        P_BATCH_CAST_CASE(ME_INT8,int8_t,i8) P_BATCH_CAST_CASE(ME_UINT8,uint8_t,u8)
        P_BATCH_CAST_CASE(ME_INT16,int16_t,i16) P_BATCH_CAST_CASE(ME_UINT16,uint16_t,u16)
        P_BATCH_CAST_CASE(ME_INT32,int32_t,i32) P_BATCH_CAST_CASE(ME_UINT32,uint32_t,u32)
        P_BATCH_CAST_CASE(ME_INT64,int64_t,i64) P_BATCH_CAST_CASE(ME_UINT64,uint64_t,u64)
        P_BATCH_CAST_CASE(ME_FLOAT64,double,f64)
        case ME_FLOAT32:
            if (to == ME_FLOAT64) { dsl_menudet_batch_cast_f32_f64(source,out,count); return true; }
            return false; /* Same-width float32 conversion widens to preserve sNaN status. */
        default: return false;
    }
#undef P_BATCH_CAST_CASE
}
static bool p_batch_eval(const me_expr *expr, p_eval_context *ctx, int nitems,
    size_t stride, void *out) {
    if (nitems < 32 || !p_numeric(expr->dtype) || stride != dtype_size(expr->dtype)) return false;
    if (ctx->mask) for (int i=0; i<nitems; i++) if (!ctx->mask[i]) return false;
    p_batch_program program={0};
    int root=p_batch_build(&program,expr,ctx,0,-1);
    if (root < 0 || program.count < 2) return false;
    /* Arbitrarily overlapping buffers and uniform captures aliased to outputs
     * can observe earlier stores. Exact same-width lane-local in-place buffers
     * are safe; all other overlap retains scalar traversal. */
    uintptr_t target=(uintptr_t)out;
    if ((size_t)nitems > (UINTPTR_MAX-target)/stride) return false;
    uintptr_t end=target+(size_t)nitems*stride;
    for (int op=0; op<program.count; op++) {
        const me_expr *n=program.instructions[op].expr;
        if (TYPE_MASK(n->type) != ME_VARIABLE) continue;
        int index=(int)((const char *)n->bound-synthetic_var_addresses);
        uintptr_t base=(uintptr_t)ctx->vars[index];
        size_t width=dtype_size(n->dtype), count=(n->flags & ME_EXPR_FLAG_UNIFORM_INPUT) ? 1 : (size_t)nitems;
        if (count > (UINTPTR_MAX-base)/width) return false;
        if (target < base+count*width && base < end &&
            (base != target || width != stride || (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT))) return false;
    }
    /* Allocation precedes all numerical work. Decline on OOM; no result has
     * been touched and the authoritative scalar path remains available. */
    /* Cache-sized vectors keep the total private workspace below 128 KiB,
     * including the maximum permitted straight-line program. */
    size_t max_width=sizeof(double);
    for (int op=0; op<program.count; op++) {
        size_t width=dtype_size(program.instructions[op].expr->dtype);
        if (width > max_width) max_width=width;
    }
    /* Halve the lanes for complex128 to preserve the existing workspace bound.
     * The union also aligns stack slots for every scalar representation. */
    int tile_lanes=(int)(P_BATCH_LANES*sizeof(double)/max_width);
    int bounded_lanes = (int)((128 * 1024) / ((size_t)program.count * max_width));
    if (tile_lanes > bounded_lanes) tile_lanes = bounded_lanes & ~7;
    size_t slot_bytes=(size_t)tile_lanes*max_width;
    union { me_scalar align; unsigned char bytes[8 * P_BATCH_LANES * sizeof(double)]; } stack_storage;
    unsigned char *storage=program.count <= 8 ? stack_storage.bytes : malloc((size_t)program.count*slot_bytes);
    if (!storage) return false;
    p_batch_calls++;
    int prefill_lanes = nitems < tile_lanes ? nitems : tile_lanes;
    for (int op=0; op<program.count; op++) {
        const p_batch_instruction *instruction=&program.instructions[op];
        if (instruction->op != P_BATCH_LEAF || !instruction->uniform) continue;
        const me_expr *n=instruction->expr;
        unsigned char *destination=storage+(size_t)op*slot_bytes;
        size_t width=dtype_size(n->dtype);
        if (TYPE_MASK(n->type) == ME_VARIABLE) {
            int index=(int)((const char *)n->bound-synthetic_var_addresses);
            p_batch_splat(destination,ctx->vars[index],width,prefill_lanes);
        } else {
            me_scalar value;
            p_literal_value(n,&value); /* Admission proves construction total. */
            write_scalar(destination,n->dtype,n->dtype,&value);
            p_batch_splat(destination,destination,width,prefill_lanes);
        }
    }
    bool uniform_ready[P_BATCH_NODES] = {false};
    for (int begin=0; begin<nitems;) {
        int count=nitems-begin < tile_lanes ? nitems-begin : tile_lanes;
        unsigned char *out_tile=(unsigned char *)out+(size_t)begin*stride;
        const unsigned char *values[P_BATCH_NODES];
        for (int op=0; op<program.count; op++) {
            const p_batch_instruction *instruction=&program.instructions[op];
            const me_expr *n=instruction->expr;
            unsigned char *destination=storage+(size_t)op*slot_bytes;
            values[op]=destination;
            size_t width=dtype_size(n->dtype);
            if (instruction->op == P_BATCH_LEAF) {
                if (TYPE_MASK(n->type) == ME_VARIABLE && !(n->flags & ME_EXPR_FLAG_UNIFORM_INPUT)) {
                    int index=(int)((const char *)n->bound-synthetic_var_addresses);
                    values[op]=(const unsigned char *)ctx->vars[index]+(size_t)begin*width;
                }
                continue;
            }
            if (instruction->op == P_BATCH_MASK) {
                const bool *condition = (const bool *)values[instruction->left];
                const bool *parent = instruction->right < 0 ? NULL : (const bool *)values[instruction->right];
                bool *mask = (bool *)destination;
                for (int i = 0; i < count; i++) {
                    mask[i] = (!parent || parent[i]) && condition[i] == instruction->mask_truth;
                }
                continue;
            }
            /* Execute branch operations only on participating contiguous runs.
             * Eager blending would introduce FP flags from inactive branches.
             * Masks also form part of CSE identity: values are never reused
             * from an unrelated participation domain. */
            const bool *guard = instruction->guard < 0 ? NULL : (const bool *)values[instruction->guard];
            /* A uniform conversion that already ran needs no per-run traversal. */
            if (instruction->op == P_BATCH_CAST && instruction->uniform && uniform_ready[op]) continue;
            int tile_count = count;
            for (int lane = 0; lane < tile_count;) {
                while (lane < tile_count && guard && !guard[lane]) lane++;
                int offset = lane;
                while (lane < tile_count && (!guard || guard[lane])) lane++;
                if (offset == lane) break;
                int count = lane - offset;
                const unsigned char *left = instruction->left < 0 ? NULL : values[instruction->left] +
                    (size_t)offset * dtype_size(program.instructions[instruction->left].expr->dtype);
                const unsigned char *right = instruction->right < 0 ? NULL : values[instruction->right] +
                    (size_t)offset * dtype_size(program.instructions[instruction->right].expr->dtype);
                destination = storage + (size_t)op * slot_bytes + (size_t)offset * width;
                if (op == root && instruction->op >= P_BATCH_NEG && !instruction->uniform &&
                    out_tile + (size_t)offset * stride != left &&
                    out_tile + (size_t)offset * stride != right &&
                    !((instruction->op == P_BATCH_MATH || instruction->op == P_BATCH_POWER) &&
                      instruction->math_dispatch && (count & 7))) {
                    destination = out_tile + (size_t)offset * stride;
                    values[op] = out_tile;
                }
                if (instruction->op == P_BATCH_SELECT) {
                    const bool *condition = (const bool *)values[instruction->third] + offset;
                    /* Element-width selects compile to branchless moves; the
                     * generic path covers strings/complex and exotic widths. */
#define P_BATCH_SELECT_LOOP(T) do { \
    T *d=(T *)destination; const T *l=(const T *)left, *r=(const T *)right; \
    for (int i=0; i<count; i++) d[i]=condition[i] ? l[i] : r[i]; \
} while (0)
                    if (width == 1) P_BATCH_SELECT_LOOP(uint8_t);
                    else if (width == 2) P_BATCH_SELECT_LOOP(uint16_t);
                    else if (width == 4) P_BATCH_SELECT_LOOP(uint32_t);
                    else if (width == 8) P_BATCH_SELECT_LOOP(uint64_t);
                    else for (int i = 0; i < count; i++)
                        memcpy(destination + (size_t)i * width,
                            (condition[i] ? left : right) + (size_t)i * width, width);
#undef P_BATCH_SELECT_LOOP
                    continue;
                }
                if (instruction->op == P_BATCH_CAST) {
                    const me_expr *arg=n->parameters[0];
                    if (instruction->uniform) {
                        /* A uniform conversion is one scalar. Convert it once when
                         * any lane first participates, then fill the whole tile:
                         * a map whose lanes all skip never converts, so strict FP
                         * status flags stay identical to per-run evaluation. */
                        if (uniform_ready[op]) continue;
                        unsigned char *slot = storage + (size_t)op * slot_bytes;
                        me_scalar value,converted;
                        read_scalar(values[instruction->left],arg->dtype,&value);
                        me_menudet_numeric_status status = p_numpy(n) && !p_weak(arg) ?
                            p_numpy_convert(arg->dtype,&value,n->dtype,&converted) :
                            p_convert(arg->dtype,&value,n->dtype,&converted);
                        if (status != ME_MENUDET_NUMERIC_OK) {
                            if (storage != stack_storage.bytes) free(storage);
                            return false;
                        }
                        write_scalar(slot,n->dtype,n->dtype,&converted);
                        p_batch_splat(slot,slot,width,tile_count);
                        uniform_ready[op] = true;
                        continue;
                    }
                    if (p_batch_cast(arg->dtype,n->dtype,left,destination,count)) continue;
                    for (int i=0; i<count; i++) {
                        me_scalar value,converted;
                        read_scalar(left+(size_t)i*dtype_size(arg->dtype),arg->dtype,&value);
                        /* Mirror p_eval: weak scalars take the checked conversion,
                         * strong values follow NumPy's modular semantics. */
                        me_menudet_numeric_status status = p_numpy(n) && !p_weak(arg) ?
                            p_numpy_convert(arg->dtype,&value,n->dtype,&converted) :
                            p_convert(arg->dtype,&value,n->dtype,&converted);
                        if (status != ME_MENUDET_NUMERIC_OK) {
                            if (storage != stack_storage.bytes) free(storage);
                            return false;
                        }
                        write_scalar(destination+(size_t)i*width,n->dtype,n->dtype,&converted);
                    }
                    continue;
                }
                bool left_u = instruction->left >= 0 && program.instructions[instruction->left].uniform;
                bool right_u = instruction->right >= 0 && program.instructions[instruction->right].uniform;
                if (instruction->op == P_BATCH_MOD) {
                    dsl_menudet_batch_mod_i32((const int32_t *)left, (const int32_t *)right,
                        (int32_t *)destination, count);
                    continue;
                }
                if (instruction->op == P_BATCH_POWER_CHAIN) {
                    if (n->dtype == ME_FLOAT32) dsl_menudet_batch_powi_f32((const float *)left,instruction->exponent,(float *)destination,count);
                    else dsl_menudet_batch_powi_f64((const double *)left,instruction->exponent,(double *)destination,count);
                    continue;
                }
                if (instruction->op == P_BATCH_POWER) {
#define P_BATCH_POWER_EXECUTE(T,S) do { \
    const T *a=(const T *)left,*b=(const T *)right; T *d=(T *)destination; \
    if (instruction->math_dispatch) { \
        int lanes=(int)(sizeof(T) == 4 ? 8 : 4); \
        int pad=(count+lanes-1) & ~(lanes-1); \
        T packed_a[P_BATCH_LANES],packed_b[P_BATCH_LANES]; \
        if (pad != count) { \
            memcpy(packed_a,a,(size_t)count*sizeof(T)); \
            memcpy(packed_b,b,(size_t)count*sizeof(T)); \
            for (int i=count; i<pad; i++) { packed_a[i]=a[count-1]; packed_b[i]=b[count-1]; } \
            a=packed_a; b=packed_b; \
        } \
        T packed_out[P_BATCH_LANES]; \
        T *target = guard && pad != count ? packed_out : d; \
        instruction->math_dispatch->binary_##S[instruction->math_op](a,b,target,pad); \
        if (target != d) memcpy(d,target,(size_t)count*sizeof(T)); \
    } else { \
        T (*volatile fn)(T,T)=(T (*)(T,T))instruction->math; \
        for (int i=0; i<count; i++) d[i]=fn(a[i],b[i]); \
    } \
} while (0)
                    if (n->dtype == ME_FLOAT32) P_BATCH_POWER_EXECUTE(float,f32);
                    else P_BATCH_POWER_EXECUTE(double,f64);
#undef P_BATCH_POWER_EXECUTE
                    continue;
                }
                if (instruction->op == P_BATCH_COMPARE) {
                    me_cmp_kind kind=comparison_kind(n->function);
                    me_dtype lhs = ((const me_expr *)n->parameters[0])->dtype;
                    me_dtype rhs = ((const me_expr *)n->parameters[1])->dtype;
                    if (p_integer(lhs)) {
                        bool unsigned_domain = p_unsigned(lhs) && p_unsigned(rhs);
                        me_dtype wide = unsigned_domain ? ME_UINT64 : ME_INT64;
                        uint64_t a[P_BATCH_LANES], b[P_BATCH_LANES];
                        p_batch_cast(lhs, wide, left, a, count);
                        p_batch_cast(rhs, wide, right, b, count);
                        uint8_t *d = destination;
                        uint64_t sign = unsigned_domain ? 0 : UINT64_C(1) << 63;
#define P_INT_COMPARE(OP) for (int j=0; j<count; j++) d[j] = (a[j] ^ sign) OP (b[j] ^ sign);
                        switch (kind) {
                            case ME_CMP_EQ: P_INT_COMPARE(==) break;
                            case ME_CMP_NE: P_INT_COMPARE(!=) break;
                            case ME_CMP_LT: P_INT_COMPARE(<) break;
                            case ME_CMP_LE: P_INT_COMPARE(<=) break;
                            case ME_CMP_GT: P_INT_COMPARE(>) break;
                            case ME_CMP_GE: P_INT_COMPARE(>=) break;
                            default: break;
                        }
#undef P_INT_COMPARE
                        continue;
                    }
                    /* Match p_eval, including float32 widening and unordered NaNs.
                     * Do not replace this with a truth shortcut: both subtrees must
                     * execute even when the predicate is mathematically constant. */
#define P_BATCH_COMPARE_EXECUTE(T) do { \
    const T *a=(const T *)left,*b=(const T *)right; \
    bool *d=(bool *)destination; \
    for (int i=0; i<count; i++) d[i]=p_float_compare(kind,(double)a[i],(double)b[i]); \
} while (0)
                    if (((const me_expr *)n->parameters[0])->dtype == ME_FLOAT32) P_BATCH_COMPARE_EXECUTE(float);
                    else P_BATCH_COMPARE_EXECUTE(double);
#undef P_BATCH_COMPARE_EXECUTE
                    continue;
                }
#define P_BATCH_COMPLEX_EXECUTE(T,S) do { \
    const T *a=(const T *)left,*b=(const T *)right; T *d=(T *)destination; \
    if (instruction->op == P_BATCH_NEG) { \
        dsl_menudet_batch_neg_##S(a,d,count); \
    } else if (left_u && !right_u) { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_sv_##S(*a,b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_sv_##S(*a,b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_sv_##S(*a,b,d,count); break; \
            default: break; \
        } \
    } else if (!left_u && right_u) { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_vs_##S(a,*b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_vs_##S(a,*b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_vs_##S(a,*b,d,count); break; \
            default: break; \
        } \
    } else { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_##S(a,b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_##S(a,b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_##S(a,b,d,count); break; \
            case P_BATCH_NEG: dsl_menudet_batch_neg_##S(a,d,count); break; \
            default: break; \
        } \
    } \
} while (0)
                if (n->dtype == ME_COMPLEX64) {
                    P_BATCH_COMPLEX_EXECUTE(float _Complex,c64);
                    continue;
                }
                if (n->dtype == ME_COMPLEX128) {
                    P_BATCH_COMPLEX_EXECUTE(double _Complex,c128);
                    continue;
                }
#undef P_BATCH_COMPLEX_EXECUTE
#define P_BATCH_EXECUTE(T,S) do { \
    const T *a=(const T *)left,*b=(const T *)right; T *d=(T *)destination; \
    if (left_u && !right_u && instruction->right >= 0) { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_sv_##S(*a,b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_sv_##S(*a,b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_sv_##S(*a,b,d,count); break; \
            case P_BATCH_DIV: dsl_menudet_batch_div_sv_##S(*a,b,d,count); break; \
            default: break; \
        } \
    } else if (!left_u && right_u) { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_vs_##S(a,*b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_vs_##S(a,*b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_vs_##S(a,*b,d,count); break; \
            case P_BATCH_DIV: dsl_menudet_batch_div_vs_##S(a,*b,d,count); break; \
            default: break; \
        } \
    } else { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_##S(a,b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_##S(a,b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_##S(a,b,d,count); break; \
            case P_BATCH_DIV: dsl_menudet_batch_div_##S(a,b,d,count); break; \
            case P_BATCH_NEG: dsl_menudet_batch_neg_##S(a,d,count); break; \
            case P_BATCH_MATH: { \
                 if (instruction->math_dispatch) { \
                     int width = (int)(sizeof(T) == 4 ? 8 : 4); \
                     int pad = (count + width - 1) & ~(width - 1); \
                     T packed_a[P_BATCH_LANES], packed_out[P_BATCH_LANES]; \
                     T *target = guard && pad != count ? packed_out : d; \
                     if (pad != count) { \
                         T *packed = guard ? packed_a : d; \
                         memmove(packed, a, (size_t)count * sizeof(T)); \
                         for (int i = count; i < pad; i++) packed[i] = packed[count - 1]; \
                         a = packed; \
                     } \
                     instruction->math_dispatch->unary_##S[instruction->math_op](a, target, pad); \
                     if (target != d) memcpy(d,target,(size_t)count*sizeof(T)); \
                } else { \
                    T (*volatile fn)(T)=(T (*)(T))instruction->math; \
                    for (int i=0; i<count; i++) d[i]=fn(a[i]); \
                } \
                break; } \
            default: break; \
        } \
    } \
} while (0)
                if (n->dtype == ME_FLOAT32) P_BATCH_EXECUTE(float,f32);
                else if (n->dtype == ME_FLOAT64) P_BATCH_EXECUTE(double,f64);
#undef P_BATCH_EXECUTE
#define P_BATCH_INTEGER(T,S) do { \
    const T *a=(const T *)left,*b=(const T *)right; T *d=(T *)destination; \
    if (left_u && !right_u && instruction->right >= 0) { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_sv_##S(*a,b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_sv_##S(*a,b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_sv_##S(*a,b,d,count); break; \
            case P_BATCH_AND: dsl_menudet_batch_and_sv_##S(*a,b,d,count); break; \
            case P_BATCH_OR: dsl_menudet_batch_or_sv_##S(*a,b,d,count); break; \
            case P_BATCH_XOR: dsl_menudet_batch_xor_sv_##S(*a,b,d,count); break; \
            default: break; \
        } \
    } else if (!left_u && right_u) { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_vs_##S(a,*b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_vs_##S(a,*b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_vs_##S(a,*b,d,count); break; \
            case P_BATCH_AND: dsl_menudet_batch_and_vs_##S(a,*b,d,count); break; \
            case P_BATCH_OR: dsl_menudet_batch_or_vs_##S(a,*b,d,count); break; \
            case P_BATCH_XOR: dsl_menudet_batch_xor_vs_##S(a,*b,d,count); break; \
            default: break; \
        } \
    } else { \
        switch (instruction->op) { \
            case P_BATCH_ADD: dsl_menudet_batch_add_##S(a,b,d,count); break; \
            case P_BATCH_SUB: dsl_menudet_batch_sub_##S(a,b,d,count); break; \
            case P_BATCH_MUL: dsl_menudet_batch_mul_##S(a,b,d,count); break; \
            case P_BATCH_AND: dsl_menudet_batch_and_##S(a,b,d,count); break; \
            case P_BATCH_OR: dsl_menudet_batch_or_##S(a,b,d,count); break; \
            case P_BATCH_XOR: dsl_menudet_batch_xor_##S(a,b,d,count); break; \
            case P_BATCH_NEG: dsl_menudet_batch_neg_##S(a,d,count); break; \
            default: break; \
        } \
    } \
} while (0)
                else if (width == 1) P_BATCH_INTEGER(uint8_t,u8);
                else if (width == 2) P_BATCH_INTEGER(uint16_t,u16);
                else if (width == 4) P_BATCH_INTEGER(uint32_t,u32);
                else P_BATCH_INTEGER(uint64_t,u64);
#undef P_BATCH_INTEGER
            }
        }
        if (values[root] != out_tile) {
            memcpy(out_tile,values[root],(size_t)count*stride);
        }
        begin+=count;
    }
    if (storage != stack_storage.bytes) free(storage);
    return true;
}

int dsl_menudet_eval_expr_masked(const me_expr *expr, const void *const *vars, int nvars,
                                  const uint8_t *const *initialized,
                                  int nitems, const uint8_t *mask, size_t stride, void *out) {
    if (!expr || !out || nitems < 0 || nvars < 0 || (!vars && nvars) ||
        stride < dtype_size(expr->dtype)) return ME_EVAL_ERR_INVALID_ARG;
    int str_rc = me_menudet_eval_string_expr_masked(expr, vars, nvars, initialized, nitems, mask, stride, out);
    if (str_rc <= 0) return str_rc;
    p_eval_context ctx = {.vars = vars, .initialized = initialized, .nvars = nvars, .nitems = nitems, .mask = mask};
    dsl_menudet_fp_state saved;
    if (!dsl_menudet_fp_begin(&saved)) return ME_EVAL_ERR_INVALID_ARG;
    int status = ME_EVAL_SUCCESS;
    if (p_batch_eval(expr,&ctx,nitems,stride,out)) {
        if (!dsl_menudet_fp_end(&saved)) return ME_EVAL_ERR_INVALID_ARG;
        return status;
    }
    if (TYPE_MASK(expr->type) == ME_VARIABLE && is_synthetic_address(expr->bound) &&
        p_numeric(expr->dtype) && stride == dtype_size(expr->dtype) &&
        !(expr->flags & ME_EXPR_FLAG_UNIFORM_INPUT) && p_all_lanes(mask, nitems)) {
        int index = (int)((const char *)expr->bound - synthetic_var_addresses);
        if (index >= 0 && index < nvars && vars[index] &&
            (!initialized || !initialized[index] || p_all_lanes(initialized[index], nitems))) {
            if (out != vars[index] && nitems > 0) {
                memmove(out, vars[index], (size_t)nitems * stride);
            }
            if (!dsl_menudet_fp_end(&saved)) return ME_EVAL_ERR_INVALID_ARG;
            return ME_EVAL_SUCCESS;
        }
    }
    for (int i = 0; i < nitems; i++) {
        if (mask && !mask[i]) continue;
        me_scalar value;
        int rc = p_eval(expr, &ctx, i, &value);
        if (rc) {
            status = rc;
            break;
        }
        if (is_string_dtype(expr->dtype)) {
            if (stride < expr->itemsize) { status = ME_EVAL_ERR_INVALID_ARG; break; }
            memset((unsigned char *)out + (size_t)i * stride, 0, stride);
            memcpy((unsigned char *)out + (size_t)i * stride, value.string, expr->itemsize);
        }
        else write_scalar((unsigned char *)out + (size_t)i * stride, expr->dtype, expr->dtype, &value);
    }
    p_context_free(&ctx);
    if (!dsl_menudet_fp_end(&saved)) return ME_EVAL_ERR_INVALID_ARG;
    return status;
}
