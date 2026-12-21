/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

// Loosely based on https://github.com/CodePlea/tinyexpr. License follows:
// SPDX-License-Identifier: Zlib
/*
 * TINYEXPR - Tiny recursive descent parser and evaluation engine in C
 *
 * Copyright (c) 2015-2020 Lewis Van Winkle
 *
 * http://CodePlea.com
 *
 * This software is provided 'as-is', without any express or implied
 * warranty. In no event will the authors be held liable for any damages
 * arising from the use of this software.
 *
 * Permission is granted to anyone to use this software for any purpose,
 * including commercial applications, and to alter it and redistribute it
 * freely, subject to the following restrictions:
 *
 * 1. The origin of this software must not be misrepresented; you must not
 * claim that you wrote the original software. If you use this software
 * in a product, an acknowledgement in the product documentation would be
 * appreciated but is not required.
 * 2. Altered source versions must be plainly marked as such, and must not be
 * misrepresented as being the original software.
 * 3. This notice may not be removed or altered from any source distribution.
 */

/* COMPILE TIME OPTIONS */

/* Exponentiation associativity:
For a**b**c = (a**b)**c and -a**b = (-a)**b do nothing.
For a**b**c = a**(b**c) and -a**b = -(a**b) uncomment the next line.*/
/* #define ME_POW_FROM_RIGHT */

#include "core/builtins.h"
#include <stdbool.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <ctype.h>
#include <limits.h>
#include <stdint.h>
#include <complex.h>

#ifndef NAN
#define NAN (0.0/0.0)
#endif

#ifndef INFINITY
#define INFINITY (1.0/0.0)
#endif

static double sum_reduce(double x);
static double mean_reduce(double x);
static double prod_reduce(double x);
static double any_reduce(double x);
static double all_reduce(double x);
double min_reduce(double x);
double max_reduce(double x);

me_dtype reduction_output_dtype(me_dtype dt, const void* func) {
    if (func == (void*)any_reduce || func == (void*)all_reduce) {
        return ME_BOOL;
    }
    if (func == (void*)mean_reduce) {
        if (dt == ME_COMPLEX64 || dt == ME_COMPLEX128) {
            return ME_COMPLEX128;
        }
        return ME_FLOAT64;
    }
    if (func == (void*)sum_reduce || func == (void*)prod_reduce) {
        if (dt == ME_BOOL) {
            return ME_INT64;
        }
        if (dt >= ME_UINT8 && dt <= ME_UINT64) {
            return ME_UINT64;
        }
        if (dt >= ME_INT8 && dt <= ME_INT64) {
            return ME_INT64;
        }
    }
    return dt;
}

me_reduce_kind reduction_kind(const void* func) {
    if (func == (void*)sum_reduce) return ME_REDUCE_SUM;
    if (func == (void*)mean_reduce) return ME_REDUCE_MEAN;
    if (func == (void*)prod_reduce) return ME_REDUCE_PROD;
    if (func == (void*)min_reduce) return ME_REDUCE_MIN;
    if (func == (void*)max_reduce) return ME_REDUCE_MAX;
    if (func == (void*)any_reduce) return ME_REDUCE_ANY;
    if (func == (void*)all_reduce) return ME_REDUCE_ALL;
    return ME_REDUCE_NONE;
}

/* Get size of a type in bytes */
size_t dtype_size(me_dtype dtype) {
    switch (dtype) {
    case ME_BOOL: return sizeof(bool);
    case ME_INT8: return sizeof(int8_t);
    case ME_INT16: return sizeof(int16_t);
    case ME_INT32: return sizeof(int32_t);
    case ME_INT64: return sizeof(int64_t);
    case ME_UINT8: return sizeof(uint8_t);
    case ME_UINT16: return sizeof(uint16_t);
    case ME_UINT32: return sizeof(uint32_t);
    case ME_UINT64: return sizeof(uint64_t);
    case ME_FLOAT32: return sizeof(float);
    case ME_FLOAT64: return sizeof(double);
    case ME_COMPLEX64: return sizeof(float _Complex);
    case ME_COMPLEX128: return sizeof(double _Complex);
    case ME_STRING:
    case ME_BYTES: return 0;
    default: return 0;
    }
}

static bool is_reduction_function(const void* func) {
    return func == (void*)sum_reduce || func == (void*)mean_reduce ||
        func == (void*)prod_reduce || func == (void*)min_reduce ||
        func == (void*)max_reduce || func == (void*)any_reduce ||
        func == (void*)all_reduce;
}

bool is_reduction_node(const me_expr* n) {
    return n && IS_FUNCTION(n->type) && ARITY(n->type) == 1 &&
        is_reduction_function(n->function);
}

static bool contains_reduction(const me_expr* n) {
    if (!n) return false;
    if (is_reduction_node(n)) return true;
    if (IS_FUNCTION(n->type) || IS_CLOSURE(n->type)) {
        const int arity = ARITY(n->type);
        for (int i = 0; i < arity; i++) {
            if (contains_reduction((const me_expr*)n->parameters[i])) return true;
        }
    }
    return false;
}

static double pi(void) { return 3.14159265358979323846; }
static double e(void) { return 2.71828182845904523536; }

/* Wrapper for expm1: exp(x) - 1, more accurate for small x */
static double expm1_wrapper(double x) { return expm1(x); }

/* Wrapper for log1p: log(1 + x), more accurate for small x */
static double log1p_wrapper(double x) { return log1p(x); }

/* Wrapper for log2: base-2 logarithm */
static double log2_wrapper(double x) { return log2(x); }

/* Wrapper for exp10: base-10 exponent */
static double exp10_wrapper(double x) { return pow(10.0, x); }

/* Wrapper for sinpi: sin(pi * x) */
static double sinpi_wrapper(double x) { return sin(pi() * x); }

/* Wrapper for cospi: cos(pi * x) */
static double cospi_wrapper(double x) { return cos(pi() * x); }

/* Wrapper for ldexp: x * 2^exp with integer exponent */
static double ldexp_wrapper(double x, double exp) { return ldexp(x, (int)exp); }

/* logaddexp: log(exp(a) + exp(b)), numerically stable */
static double logaddexp(double a, double b) {
    if (a == b) {
        return a + log1p(1.0); // log(2*exp(a)) = a + log(2)
    }
    double max_val = (a > b) ? a : b;
    double min_val = (a > b) ? b : a;
    return max_val + log1p(exp(min_val - max_val));
}

/* Forward declarations for complex operations */
/* (Already declared above) */

/* Wrapper functions for complex operations (for function pointer compatibility) */
/* These are placeholders - actual implementation is in vector functions */
/* These callbacks identify distinct typed operations by address. Keep their
 * bodies distinct even under wasm-opt identical-function folding, without
 * arithmetic that would change signed zeros or NaN payloads. */
static volatile int conj_identity;
static volatile int real_identity;
static double conj_wrapper(double x) { (void)conj_identity; return x; }

double imag_wrapper(double x) {
    (void)x;
    return 0.0;
}

/* Wrapper for round: round to nearest integer */
static double round_wrapper(double x) { return round(x); }

/* sign: returns -1.0, 0.0, or 1.0 based on sign of x */
static double sign(double x) {
    if (isnan(x)) return NAN;
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0;
}

/* square: x * x */
static double square(double x) { return x * x; }

/* Wrapper for trunc: truncate towards zero */
static double trunc_wrapper(double x) { return trunc(x); }

bool is_float_math_function(const void* func) {
    return func == (void*)acos ||
        func == (void*)acosh ||
        func == (void*)asin ||
        func == (void*)asinh ||
        func == (void*)atan ||
        func == (void*)atanh ||
        func == (void*)cbrt ||
        func == (void*)cos ||
        func == (void*)cosh ||
        func == (void*)cospi_wrapper ||
        func == (void*)erf ||
        func == (void*)erfc ||
        func == (void*)exp ||
        func == (void*)exp10_wrapper ||
        func == (void*)exp2 ||
        func == (void*)expm1_wrapper ||
        func == (void*)lgamma ||
        func == (void*)log ||
        func == (void*)log10 ||
        func == (void*)log1p_wrapper ||
        func == (void*)log2_wrapper ||
        func == (void*)sin ||
        func == (void*)sinh ||
        func == (void*)sinpi_wrapper ||
        func == (void*)sqrt ||
        func == (void*)tan ||
        func == (void*)tanh ||
        func == (void*)tgamma;
}

/* Scalar helper for where(), used only in generic slow path */
double where_scalar(double c, double x, double y) {
    return (c != 0.0) ? x : y;
}

double real_wrapper(double x) { (void)real_identity; return x; }


static double fac(double a) {
    /* simplest version of fac */
    if (a < 0.0)
        return NAN;
    if (a > UINT_MAX)
        return INFINITY;
    unsigned int ua = (unsigned int)(a);
    unsigned long int result = 1, i;
    for (i = 1; i <= ua; i++) {
        if (i > ULONG_MAX / result)
            return INFINITY;
        result *= i;
    }
    return (double)result;
}

static double ncr(double n, double r) {
    if (n < 0.0 || r < 0.0 || n < r) return NAN;
    if (n > UINT_MAX || r > UINT_MAX) return INFINITY;
    unsigned long int un = (unsigned int)(n), ur = (unsigned int)(r), i;
    unsigned long int result = 1;
    if (ur > un / 2) ur = un - ur;
    for (i = 1; i <= ur; i++) {
        if (result > ULONG_MAX / (un - ur + i))
            return INFINITY;
        result *= un - ur + i;
        result /= i;
    }
    return result;
}

static double npr(double n, double r) { return ncr(n, r) * fac(r); }

#ifdef _MSC_VER
#pragma function (ceil)
#pragma function (floor)
#endif

/* Distinct identities for Menudet 0.1 beta operations; typed evaluation never
 * dispatches through these double callbacks. */
static double numpy_minimum(double x, double y) { return isnan(x) || x <= y ? x : y; }
static double numpy_maximum(double x, double y) { return isnan(x) || x >= y ? x : y; }
static double numpy_isfinite(double x) { return isfinite(x); }
static double numpy_isinf(double x) { return isinf(x); }
static double numpy_isnan(double x) { return isnan(x); }
static double numpy_signbit(double x) { return signbit(x) != 0; }
static double numpy_fabs(double x) { return fabs(x); }

static const me_variable functions[] = {
    /* must be in alphabetical order */
    /* Format: {name, dtype, address, type, context} */
    {"abs", 0, fabs, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"absolute", 0, fabs, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"acos", 0, acos, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"acosh", 0, acosh, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"all", 0, all_reduce, ME_FUNCTION1, 0},
    {"any", 0, any_reduce, ME_FUNCTION1, 0},
    {"asin", 0, asin, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"asinh", 0, asinh, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"atan", 0, atan, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"atan2", 0, atan2, ME_FUNCTION2 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"atanh", 0, atanh, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"block_all", 0, all_reduce, ME_FUNCTION1, 0},
    {"block_any", 0, any_reduce, ME_FUNCTION1, 0},
    {"block_max", 0, max_reduce, ME_FUNCTION1, 0},
    {"block_mean", 0, mean_reduce, ME_FUNCTION1, 0},
    {"block_min", 0, min_reduce, ME_FUNCTION1, 0},
    {"block_prod", 0, prod_reduce, ME_FUNCTION1, 0},
    {"block_sum", 0, sum_reduce, ME_FUNCTION1, 0},
    {"cbrt", 0, cbrt, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"ceil", 0, ceil, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"conj", 0, conj_wrapper, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"contains", 0, me_str_contains, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"copysign", 0, copysign, ME_FUNCTION2 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"cos", 0, cos, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"cosh", 0, cosh, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"cospi", 0, cospi_wrapper, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"e", 0, e, ME_FUNCTION0 | ME_FLAG_PURE, 0},
    {"endswith", 0, me_str_endswith, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"erf", 0, erf, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"erfc", 0, erfc, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"exp", 0, exp, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"exp10", 0, exp10_wrapper, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"exp2", 0, exp2, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"expm1", 0, expm1_wrapper, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"fabs", 0, numpy_fabs, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"fac", 0, fac, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"fdim", 0, fdim, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"floor", 0, floor, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"fma", 0, fma, ME_FUNCTION3 | ME_FLAG_PURE, 0},
    {"fmax", 0, fmax, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"fmin", 0, fmin, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"fmod", 0, fmod, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"hypot", 0, hypot, ME_FUNCTION2 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"imag", 0, imag_wrapper, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"isfinite", 0, numpy_isfinite, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"isinf", 0, numpy_isinf, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"isnan", 0, numpy_isnan, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"ldexp", 0, ldexp_wrapper, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"lgamma", 0, lgamma, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"ln", 0, log, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"log", 0, log, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"log10", 0, log10, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"log1p", 0, log1p_wrapper, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"log2", 0, log2_wrapper, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"logaddexp", 0, logaddexp, ME_FUNCTION2 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"lower", 0, me_str_lower, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"lstrip", 0, me_str_lstrip, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"max", 0, max_reduce, ME_FUNCTION1, 0},
    {"maximum", 0, numpy_maximum, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"mean", 0, mean_reduce, ME_FUNCTION1, 0},
    {"min", 0, min_reduce, ME_FUNCTION1, 0},
    {"minimum", 0, numpy_minimum, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"ncr", 0, ncr, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"nextafter", 0, nextafter, ME_FUNCTION2 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"npr", 0, npr, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"pi", 0, pi, ME_FUNCTION0 | ME_FLAG_PURE, 0},
    {"pow", 0, pow, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"power", 0, pow, ME_FUNCTION2 | ME_FLAG_PURE, 0},  /* NumPy's spelling of pow */
    {"prod", 0, prod_reduce, ME_FUNCTION1, 0},
    {"real", 0, real_wrapper, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"remainder", 0, remainder, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"removeprefix", 0, me_str_removeprefix, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"removesuffix", 0, me_str_removesuffix, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"replace", 0, me_str_replace, ME_FUNCTION3 | ME_FLAG_PURE, 0},
    {"rint", 0, rint, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"round", 0, round_wrapper, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"rstrip", 0, me_str_rstrip, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"sign", 0, sign, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"signbit", 0, numpy_signbit, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"sin", 0, sin, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"sinh", 0, sinh, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"sinpi", 0, sinpi_wrapper, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"split_part", 0, me_str_split_part, ME_FUNCTION3 | ME_FLAG_PURE, 0},
    {"sqrt", 0, sqrt, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"square", 0, square, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"startswith", 0, me_str_startswith, ME_FUNCTION2 | ME_FLAG_PURE, 0},
    {"strip", 0, me_str_strip, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"substr", 0, me_str_substr, ME_FUNCTION3 | ME_FLAG_PURE, 0},
    {"sum", 0, sum_reduce, ME_FUNCTION1, 0},
    {"tan", 0, tan, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"tanh", 0, tanh, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"tgamma", 0, tgamma, ME_FUNCTION1 | ME_FLAG_PURE | ME_FLAG_FLOAT_MATH, 0},
    {"trunc", 0, trunc_wrapper, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"upper", 0, me_str_upper, ME_FUNCTION1 | ME_FLAG_PURE, 0},
    {"where", 0, where_scalar, ME_FUNCTION3 | ME_FLAG_PURE, 0},
    {0, 0, 0, 0, 0}
};

static const me_variable* find_builtin(const char* name, int len) {
    int imin = 0;
    int imax = sizeof(functions) / sizeof(me_variable) - 2;

    /*Binary search.*/
    while (imax >= imin) {
        const int i = (imin + ((imax - imin) / 2));
        int c = strncmp(name, functions[i].name, len);
        if (!c) c = '\0' - functions[i].name[len];
        if (c == 0) {
            return functions + i;
        }
        else if (c > 0) {
            imin = i + 1;
        }
        else {
            imax = i - 1;
        }
    }

    return 0;
}

/* CRT inline/import aliases can differ from the builtin registration address. */
static bool is_nextafter_function(const void* func) {
    if (func == (void*)nextafter) return true;
    const me_variable* builtin = find_builtin("nextafter", 9);
    return builtin && func == builtin->address;
}

bool me_is_builtin_function_name(const char* name, size_t len) {
    if (!name || len == 0) {
        return false;
    }
    return find_builtin(name, (int)len) != NULL;
}

static const me_variable* find_lookup(const state* s, const char* name, int len) {
    int iters;
    const me_variable* var;
    if (!s->lookup) return 0;

    for (var = s->lookup, iters = s->lookup_len; iters; ++var, --iters) {
        if (strncmp(name, var->name, len) == 0 && var->name[len] == '\0') {
            return var;
        }
    }
    return 0;
}


static double add(double a, double b) { return a + b; }
static double sub(double a, double b) { return a - b; }
static double mul(double a, double b) { return a * b; }
static double divide(double a, double b) { return a / b; }
/* Token identity only in the menudet parser. Checked interpretation never
 * calls this floating implementation for integer operands. */
static double menudet_floordiv(double a, double b) { return floor(a / b); }
static double menudet_modulo(double a, double b) { return fmod(a, b); }
static double negate(double a) { return -a; }
const char* me_arithmetic_operator(const me_expr* n) {
    if (!n || !IS_FUNCTION(n->type)) {
        return NULL;
    }
    if (ARITY(n->type) == 1 && n->function == (void*)negate) {
        return "-";
    }
    if (ARITY(n->type) != 2) {
        return NULL;
    }
    if (n->function == (void*)add) return "+";
    if (n->function == (void*)sub) return "-";
    if (n->function == (void*)mul) return "*";
    if (n->function == (void*)divide) return "/";
    return NULL;
}
static volatile double sum_salt = 0.0;
static volatile double mean_salt = 0.0;
static volatile double prod_salt = 1.0;
static volatile double min_salt = 0.0;
static volatile double max_salt = 0.0;
static volatile double any_salt = 0.0;
static volatile double all_salt = 0.0;
static double sum_reduce(double x) { return x + sum_salt; }
static double mean_reduce(double x) { return x + mean_salt; }
static double prod_reduce(double x) { return x * prod_salt; }
static double any_reduce(double x) { return x + any_salt; }
static double all_reduce(double x) { return x * (1.0 + all_salt); }
double min_reduce(double x) { return x + min_salt; }
double max_reduce(double x) { return x - max_salt; }

static double comma(double a, double b) {
    (void)a;
    return b;
}

/* Bitwise operators (for integer types; bool uses logical semantics) */
static double bit_and(double a, double b) { return (double)((int64_t)a & (int64_t)b); }
static double bit_or(double a, double b) { return (double)((int64_t)a | (int64_t)b); }
static double bit_xor(double a, double b) { return (double)((int64_t)a ^ (int64_t)b); }
static double bit_not(double a) { return (double)(~(int64_t)a); }
static double bit_shl(double a, double b) { return (double)((int64_t)a << (int64_t)b); }
static double bit_shr(double a, double b) { return (double)((int64_t)a >> (int64_t)b); }

/* Comparison operators (return 1.0 for true, 0.0 for false) */
static double cmp_eq(double a, double b) { return a == b ? 1.0 : 0.0; }
static double cmp_ne(double a, double b) { return a != b ? 1.0 : 0.0; }
static double cmp_lt(double a, double b) { return a < b ? 1.0 : 0.0; }
static double cmp_le(double a, double b) { return a <= b ? 1.0 : 0.0; }
static double cmp_gt(double a, double b) { return a > b ? 1.0 : 0.0; }
static double cmp_ge(double a, double b) { return a >= b ? 1.0 : 0.0; }

const char* me_comparison_operator(const me_expr* n) {
    if (!n || !IS_FUNCTION(n->type) || ARITY(n->type) != 2) return NULL;
    if (n->function == (void*)cmp_eq) return "==";
    if (n->function == (void*)cmp_ne) return "!=";
    if (n->function == (void*)cmp_lt) return "<";
    if (n->function == (void*)cmp_le) return "<=";
    if (n->function == (void*)cmp_gt) return ">";
    if (n->function == (void*)cmp_ge) return ">=";
    return NULL;
}

static bool is_comparison_function(const void* func) {
    return func == (void*)cmp_eq || func == (void*)cmp_ne ||
        func == (void*)cmp_lt || func == (void*)cmp_le ||
        func == (void*)cmp_gt || func == (void*)cmp_ge;
}

bool is_comparison_node(const me_expr* n) {
    return n && IS_FUNCTION(n->type) && ARITY(n->type) == 2 &&
        is_comparison_function(n->function);
}

/* Logical operators (for bool type) - short-circuit via OR/AND. An operand
 * is true when it is nonzero, as in Python (0.5 and -0.5 are true, NaN too);
 * (int)a truncated fractions to 0 and is undefined for NaN. */
double me_op_logical_and(double a, double b) { return (a != 0.0) && (b != 0.0) ? 1.0 : 0.0; }
double me_op_logical_or(double a, double b) { return (a != 0.0) || (b != 0.0) ? 1.0 : 0.0; }
double me_op_logical_not(double a) { return a == 0.0 ? 1.0 : 0.0; }
double me_op_logical_xor(double a, double b) { return (a != 0.0) != (b != 0.0) ? 1.0 : 0.0; }

bool is_logical_function(const void* func) {
    return func == (void*)me_op_logical_and || func == (void*)me_op_logical_or ||
        func == (void*)me_op_logical_not || func == (void*)me_op_logical_xor;
}

/* Function addresses identify operations for the typed pass. */
const char* me_menudet_operator(const me_expr* n) {
    /* Ordinary operators must not search the builtin registry on every lane.
     * Only the CRT remainder alias needs the slower registration-address check. */
    if (n && IS_FUNCTION(n->type) && ARITY(n->type) == 1 && n->function == (void *)add) return "+";
    const char *op = me_arithmetic_operator(n);
    if (op) return op;
    if (n && (n->flags & ME_EXPR_FLAG_NUMPY_1_1)) {
        /* Windows CRT inline/import aliases can differ from the registered address.
         * Both spellings must select NumPy modulo, never C's nearest-quotient remainder. */
        const me_variable *builtin = find_builtin("remainder", strlen("remainder"));
        if (n->function == (void *)remainder || (builtin && n->function == builtin->address)) return "%";
    }
    if (!n || !IS_FUNCTION(n->type)) return NULL;
    if (n->function == (void *)bit_and) return "&";
    if (n->function == (void *)bit_or) return "|";
    if (n->function == (void *)bit_xor) return "^";
    if (n->function == (void *)bit_not) return "~";
    if (n->function == (void *)bit_shl) return "<<";
    if (n->function == (void *)bit_shr) return ">>";
    if (n->function == (void *)pow) return "**";
    if (n->function == (void *)menudet_modulo) return "%";
    if (n->function == (void *)menudet_floordiv) return "//";
    if (n->function == (void *)me_op_logical_and) return "and";
    if (n->function == (void *)me_op_logical_or) return "or";
    if (n->function == (void *)me_op_logical_not) return "not";
    if (n->function == (void *)where_scalar) return "where";
    return me_comparison_operator(n);
}

const char* me_menudet_math_name(const me_expr* n) {
    if (n && n->function == (void *)numpy_fabs) return "floating_abs";
    if (n && n->function == (void *)numpy_minimum) return "minimum";
    if (n && n->function == (void *)numpy_maximum) return "maximum";
    if (n && n->function == (void *)numpy_isfinite) return "isfinite";
    if (n && n->function == (void *)numpy_isinf) return "isinf";
    if (n && n->function == (void *)numpy_isnan) return "isnan";
    if (n && n->function == (void *)numpy_signbit) return "signbit";
    if (!n || !IS_FUNCTION(n->type)) return NULL;
#define MENUDET_MATH(fn) if (n->function == (void *)fn) return #fn
    MENUDET_MATH(acos); MENUDET_MATH(acosh); MENUDET_MATH(asin); MENUDET_MATH(asinh);
    MENUDET_MATH(atan); MENUDET_MATH(atanh); MENUDET_MATH(cbrt);
    MENUDET_MATH(cos); MENUDET_MATH(cosh); MENUDET_MATH(erf); MENUDET_MATH(erfc);
    MENUDET_MATH(exp); MENUDET_MATH(exp2); MENUDET_MATH(expm1); MENUDET_MATH(lgamma);
    MENUDET_MATH(log); MENUDET_MATH(log10); MENUDET_MATH(log1p); MENUDET_MATH(log2);
    MENUDET_MATH(sin); MENUDET_MATH(sinh); MENUDET_MATH(sqrt); MENUDET_MATH(tan);
    MENUDET_MATH(tanh); MENUDET_MATH(tgamma); MENUDET_MATH(fabs);
    MENUDET_MATH(ceil); MENUDET_MATH(floor); MENUDET_MATH(rint); MENUDET_MATH(round);
    MENUDET_MATH(trunc); MENUDET_MATH(atan2); MENUDET_MATH(copysign); MENUDET_MATH(fdim);
    MENUDET_MATH(fmax); MENUDET_MATH(fmin); MENUDET_MATH(hypot); MENUDET_MATH(nextafter);
    MENUDET_MATH(remainder); MENUDET_MATH(fmod); MENUDET_MATH(fma);
#undef MENUDET_MATH
    /* Some CRT headers expose libm names through inline/import aliases (notably
     * hypot on Windows). Match the registration address used by tokenization as
     * well as the direct symbol above; a valid builtin must not depend on which
     * spelling the compiler uses for an address expression. */
    const char *builtin_names[] = {"acos", "acosh", "asin", "asinh", "atan", "atanh", "cbrt",
                             "cos", "cosh", "erf", "erfc", "exp", "exp2", "lgamma",
                             "ln", "log10", "sin", "sinh", "sqrt", "tan", "tanh", "tgamma",
                             "ceil", "floor", "rint", "atan2", "copysign", "fdim", "fmax", "fmin",
                             "hypot", "nextafter", "remainder", "fmod", "fma", "abs",
                             "square", "sign", "conj", "real", "imag", "exp10", "sinpi", "cospi",
                             "round", "trunc", "expm1", "log1p", "log2", "ldexp", "logaddexp",
                             "fac", "ncr", "npr", "e", "pi"};
    for (size_t i = 0; i < sizeof(builtin_names) / sizeof(builtin_names[0]); i++) {
        const me_variable *builtin = find_builtin(builtin_names[i], strlen(builtin_names[i]));
        if (builtin && n->function == builtin->address) {
            if (!strcmp(builtin_names[i], "abs")) return "fabs";
            if (!strcmp(builtin_names[i], "ln")) return "log";
            return builtin_names[i];
        }
    }
    return NULL;
}

static bool is_identifier_start(char c) {
    return isalpha((unsigned char)c) || c == '_';
}

static bool is_identifier_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static void skip_whitespace(state* s) {
    while (*s->next && isspace((unsigned char)*s->next)) {
        s->next++;
    }
}

static void read_number_token(state* s) {
    const char* start = s->next;
    s->value = strtod(s->next, (char**)&s->next);
    s->type = TOK_NUMBER;

    // Determine if it is a floating point or integer constant
    bool is_float = false;
    for (const char* p = start; p < s->next; p++) {
        if (*p == '.' || *p == 'e' || *p == 'E') {
            is_float = true;
            break;
        }
    }

    s->dtype = is_float ? ME_FLOAT64 : ME_INT64;
    s->literal_f32 = strtof(start, NULL);
    s->integer_magnitude = 0;
    if (!is_float) {
        for (const char *p = start; p < s->next; p++) {
            if (*p < '0' || *p > '9' ||
                s->integer_magnitude > (UINT64_MAX - (uint64_t)(*p - '0')) / 10) {
                s->type = TOK_ERROR;
                return;
            }
            s->integer_magnitude = s->integer_magnitude * 10 + (uint64_t)(*p - '0');
        }
    }
}

static bool read_hex_codepoint(const char** p, int digits, uint32_t* out) {
    uint32_t value = 0;
    for (int i = 0; i < digits; i++) {
        char c = (*p)[i];
        uint32_t v;
        if (c >= '0' && c <= '9') v = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v = (uint32_t)(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') v = (uint32_t)(10 + c - 'A');
        else return false;
        value = (value << 4) | v;
    }
    *p += digits;
    if (value > 0x10FFFFu || (value >= 0xD800u && value <= 0xDFFFu)) {
        return false;
    }
    *out = value;
    return true;
}

static bool read_utf8_codepoint(const char** p, uint32_t* out) {
    const unsigned char* s = (const unsigned char*)*p;
    if (s[0] < 0x80) {
        *out = s[0];
        (*p)++;
        return true;
    }
    if ((s[0] & 0xE0) == 0xC0) {
        if ((s[1] & 0xC0) != 0x80) return false;
        uint32_t cp = ((uint32_t)(s[0] & 0x1F) << 6) | (uint32_t)(s[1] & 0x3F);
        if (cp < 0x80) return false;
        *out = cp;
        *p += 2;
        return true;
    }
    if ((s[0] & 0xF0) == 0xE0) {
        if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return false;
        uint32_t cp = ((uint32_t)(s[0] & 0x0F) << 12) |
                      ((uint32_t)(s[1] & 0x3F) << 6) |
                      (uint32_t)(s[2] & 0x3F);
        if (cp < 0x800 || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        *out = cp;
        *p += 3;
        return true;
    }
    if ((s[0] & 0xF8) == 0xF0) {
        if ((s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) return false;
        uint32_t cp = ((uint32_t)(s[0] & 0x07) << 18) |
                      ((uint32_t)(s[1] & 0x3F) << 12) |
                      ((uint32_t)(s[2] & 0x3F) << 6) |
                      (uint32_t)(s[3] & 0x3F);
        if (cp < 0x10000 || cp > 0x10FFFFu) return false;
        *out = cp;
        *p += 4;
        return true;
    }
    return false;
}

static void read_string_token(state* s) {
    const char quote = *s->next;
    const char* p = s->next + 1;
    size_t cap = 16;
    size_t len = 0;
    uint32_t* buf = malloc(cap * sizeof(uint32_t));
    if (!buf) {
        s->type = TOK_ERROR;
        return;
    }

    bool closed = false;
    while (*p) {
        if (*p == quote) {
            p++;
            closed = true;
            break;
        }

        uint32_t cp = 0;
        if (*p == '\\') {
            p++;
            if (!*p) {
                free(buf);
                s->type = TOK_ERROR;
                return;
            }
            char esc = *p++;
            switch (esc) {
            case '\\': cp = '\\'; break;
            case '"': cp = '"'; break;
            case '\'': cp = '\''; break;
            case 'n': cp = '\n'; break;
            case 't': cp = '\t'; break;
            case 'u':
                if (!read_hex_codepoint(&p, 4, &cp)) {
                    free(buf);
                    s->type = TOK_ERROR;
                    return;
                }
                break;
            case 'U':
                if (!read_hex_codepoint(&p, 8, &cp)) {
                    free(buf);
                    s->type = TOK_ERROR;
                    return;
                }
                break;
            default:
                free(buf);
                s->type = TOK_ERROR;
                return;
            }
        }
        else {
            if (!read_utf8_codepoint(&p, &cp)) {
                free(buf);
                s->type = TOK_ERROR;
                return;
            }
        }

        if (len + 1 >= cap) {
            size_t next_cap = cap * 2;
            uint32_t* next_buf = realloc(buf, next_cap * sizeof(uint32_t));
            if (!next_buf) {
                free(buf);
                s->type = TOK_ERROR;
                return;
            }
            buf = next_buf;
            cap = next_cap;
        }
        buf[len++] = cp;
    }

    if (!closed) {
        free(buf);
        s->type = TOK_ERROR;
        return;
    }

    buf[len++] = 0;
    s->str_data = buf;
    s->str_len = len - 1;
    s->type = TOK_STRING;
    s->next = p;
}

static void read_identifier_token(state* s) {
    const char* start = s->next;
    while (is_identifier_char(*s->next)) {
        s->next++;
    }

    size_t len = (size_t)(s->next - start);
    if (len == 3 && strncmp(start, "and", len) == 0) {
        s->type = TOK_LOGICAL_AND;
        s->function = me_op_logical_and;
        s->itemsize = 0;
        return;
    }
    if (len == 2 && strncmp(start, "or", len) == 0) {
        s->type = TOK_LOGICAL_OR;
        s->function = me_op_logical_or;
        s->itemsize = 0;
        return;
    }
    if (len == 3 && strncmp(start, "not", len) == 0) {
        s->type = TOK_LOGICAL_NOT;
        s->function = me_op_logical_not;
        s->itemsize = 0;
        return;
    }

    const me_variable* var = find_lookup(s, start, s->next - start);
    bool builtin_binding = var == NULL;
    if (!var) {
        var = find_builtin(start, s->next - start);
    }
    /* Bare reduction names are reserved. Only block_* reductions are valid. */
    if (!var || (builtin_binding && reduction_kind(var->address) &&
                 (len <= 6 || strncmp(start, "block_", 6)))) {
        s->type = TOK_ERROR;
        return;
    }

    switch (TYPE_MASK(var->type)) {
    case ME_VARIABLE:
        s->type = TOK_VARIABLE;
        s->bound = var->address;
        s->dtype = var->dtype;
        s->itemsize = var->itemsize;
        break;

    case ME_CLOSURE0:
    case ME_CLOSURE1:
    case ME_CLOSURE2:
    case ME_CLOSURE3:
    case ME_CLOSURE4:
    case ME_CLOSURE5:
    case ME_CLOSURE6:
    case ME_CLOSURE7:
        s->context = var->context;
    /* Falls through. */
    case ME_FUNCTION0:
    case ME_FUNCTION1:
    case ME_FUNCTION2:
    case ME_FUNCTION3:
    case ME_FUNCTION4:
    case ME_FUNCTION5:
    case ME_FUNCTION6:
    case ME_FUNCTION7:
        /* Pure FUNCTION0 aliases the logical-not token. */
        s->type = TYPE_MASK(var->type) == ME_FUNCTION0 ? ME_FUNCTION0 : var->type;
        s->function = var->address;
        s->dtype = var->dtype;
        s->itemsize = 0;
        break;
    }
}

typedef struct {
    const char* literal;
    int token_type;
    me_fun2 function;
} operator_spec;

static bool handle_multi_char_operator(state* s) {
    static const operator_spec multi_ops[] = {
        {"**", TOK_POW, pow},
        {"&&", TOK_LOGICAL_AND, me_op_logical_and},
        {"||", TOK_LOGICAL_OR, me_op_logical_or},
        {"<<", TOK_SHIFT, bit_shl},
        {">>", TOK_SHIFT, bit_shr},
        {"==", TOK_COMPARE, cmp_eq},
        {"!=", TOK_COMPARE, cmp_ne},
        {"<=", TOK_COMPARE, cmp_le},
        {">=", TOK_COMPARE, cmp_ge},
    };

    for (size_t i = 0; i < sizeof(multi_ops) / sizeof(multi_ops[0]); i++) {
        const operator_spec* op = &multi_ops[i];
        size_t len = strlen(op->literal);
        if (strncmp(s->next, op->literal, len) == 0) {
            s->type = op->token_type;
            s->function = op->function;
            s->next += len;
            return true;
        }
    }
    return false;
}

static void handle_single_char_operator(state* s, char c) {
    s->next++;
    switch (c) {
    case '+': s->type = TOK_INFIX;
        s->function = add;
        break;
    case '-': s->type = TOK_INFIX;
        s->function = sub;
        break;
    case '*': s->type = TOK_INFIX;
        s->function = mul;
        break;
    case '/': s->type = TOK_INFIX;
        s->function = divide;
        if (*s->next == '/') {
            s->next++;
            s->function = menudet_floordiv;
        }
        break;
    case '%': s->type = TOK_INFIX;
        s->function = menudet_modulo;
        break;
    case '&': s->type = TOK_BITWISE;
        s->function = bit_and;
        break;
    case '|': s->type = TOK_BITWISE;
        s->function = bit_or;
        break;
    case '^': s->type = TOK_BITWISE;
        s->function = bit_xor;
        break;
    case '~': s->type = TOK_BITWISE;
        s->function = bit_not;
        break;
    case '!': s->type = TOK_LOGICAL_NOT;
        s->function = me_op_logical_not;
        break;
    case '<': s->type = TOK_COMPARE;
        s->function = cmp_lt;
        break;
    case '>': s->type = TOK_COMPARE;
        s->function = cmp_gt;
        break;
    case '(': s->type = TOK_OPEN;
        break;
    case ')': s->type = TOK_CLOSE;
        break;
    case ',': s->type = TOK_SEP;
        break;
    default: s->type = TOK_ERROR;
        break;
    }
}

static void read_operator_token(state* s) {
    if (handle_multi_char_operator(s)) {
        return;
    }

    if (!*s->next) {
        s->type = TOK_END;
        return;
    }

    handle_single_char_operator(s, *s->next);
}

void next_token(state* s) {
    s->type = TOK_NULL;

    do {
        skip_whitespace(s);

        if (!*s->next) {
            s->type = TOK_END;
            return;
        }

        /* A `b` prefix marks a bytes literal.  The value is stored as UCS4
         * either way (the typed pass rejects non-ASCII against a bytes
         * operand); the prefix exists so `repr(b'x')` from Python round-trips. */
        if ((s->next[0] == 'b' || s->next[0] == 'B') &&
            (s->next[1] == '"' || s->next[1] == '\'')) {
            s->next++;
            read_string_token(s);
        }
        else if (s->next[0] == '"' || s->next[0] == '\'') {
            read_string_token(s);
        }
        else if ((s->next[0] >= '0' && s->next[0] <= '9') || s->next[0] == '.') {
            read_number_token(s);
        }
        else if (is_identifier_start(s->next[0])) {
            read_identifier_token(s);
        }
        else {
            read_operator_token(s);
        }
    }
    while (s->type == TOK_NULL);
}


me_expr* list(state* s);

static me_expr* expr(state* s);

static me_expr* power(state* s);

static me_expr* shift_expr(state* s);

static me_expr* bitwise_and(state* s);

static me_expr* bitwise_xor(state* s);

static me_expr* bitwise_or(state* s);

static me_expr* comparison(state* s);

static me_expr* logical_not_expr(state* s);

static me_expr* logical_and_expr(state* s);

static me_expr* logical_or_expr(state* s);


static me_expr* base(state* s) {
    /* <base>      =    <constant> | <variable> | <function-0> {"(" ")"} | <function-1> <power> | <function-X> "(" <expr> {"," <expr>} ")" | "(" <list> ")" */
    me_expr* ret = NULL;
    int arity;

    switch (s->type) {
    case TOK_NUMBER:
        ret = new_expr(ME_CONSTANT, 0);
        CHECK_NULL(ret);

        ret->value = s->value;
        ret->dtype = s->dtype;
        ret->flags |= ME_EXPR_FLAG_WEAK_LITERAL;
        if (s->dtype == ME_INT64) ret->flags |= ME_EXPR_FLAG_INTEGER_LITERAL;
        ret->integer_magnitude = s->integer_magnitude;
        ret->literal_f32 = s->literal_f32;
        next_token(s);
        break;

    case TOK_STRING:
        ret = new_expr(ME_STRING_CONSTANT, 0);
        CHECK_NULL(ret);

        ret->bound = s->str_data;
        ret->dtype = ME_STRING;
        ret->input_dtype = ME_STRING;
        ret->itemsize = (s->str_len + 1) * sizeof(uint32_t);
        ret->str_len = s->str_len;
        ret->flags |= ME_EXPR_FLAG_OWNS_STRING;
        s->str_data = NULL;
        s->str_len = 0;
        next_token(s);
        break;

    case TOK_VARIABLE:
        ret = new_expr(ME_VARIABLE, 0);
        CHECK_NULL(ret);

        ret->bound = s->bound;
        ret->dtype = s->dtype; // Set the variable's type
        ret->input_dtype = s->dtype;
        ret->itemsize = s->itemsize;
        next_token(s);
        break;

    case TOK_OPEN:
        next_token(s);
        ret = list(s);
        CHECK_NULL(ret);

        if (s->type != TOK_CLOSE) {
            s->type = TOK_ERROR;
        }
        else {
            next_token(s);
        }
        break;

    default:
        break;
    }

    if (ret) {
        return ret;
    }

    if (IS_FUNCTION(s->type) || IS_CLOSURE(s->type)) {
        me_dtype func_dtype = s->dtype;
        switch (TYPE_MASK(s->type)) {
        case ME_FUNCTION0:
        case ME_CLOSURE0:
            ret = new_expr(s->type, 0);
            CHECK_NULL(ret);

            ret->function = s->function;
            if (func_dtype != ME_AUTO) {
                ret->dtype = func_dtype;
                ret->flags |= ME_EXPR_FLAG_EXPLICIT_DTYPE;
            }
            if (IS_CLOSURE(s->type)) ret->parameters[0] = s->context;
            next_token(s);
            if (s->type == TOK_OPEN) {
                next_token(s);
                if (s->type != TOK_CLOSE) {
                    s->type = TOK_ERROR;
                }
                else {
                    next_token(s);
                }
            }
            break;

        case ME_FUNCTION1:
        case ME_CLOSURE1:
            ret = new_expr(s->type, 0);
            CHECK_NULL(ret);

            ret->function = s->function;
            if (s->type & ME_FLAG_FLOAT_MATH) {
                ret->flags |= ME_EXPR_FLAG_FLOAT_MATH;
            }
            if (func_dtype != ME_AUTO) {
                ret->dtype = func_dtype;
                ret->flags |= ME_EXPR_FLAG_EXPLICIT_DTYPE;
            }
            if (IS_CLOSURE(s->type)) ret->parameters[1] = s->context;
            next_token(s);
            ret->parameters[0] = power(s);
            CHECK_NULL(ret->parameters[0], me_free(ret));
            break;

        case ME_FUNCTION2:
        case ME_FUNCTION3:
        case ME_FUNCTION4:
        case ME_FUNCTION5:
        case ME_FUNCTION6:
        case ME_FUNCTION7:
        case ME_CLOSURE2:
        case ME_CLOSURE3:
        case ME_CLOSURE4:
        case ME_CLOSURE5:
        case ME_CLOSURE6:
        case ME_CLOSURE7:
            arity = ARITY(s->type);

            ret = new_expr(s->type, 0);
            CHECK_NULL(ret);

            ret->function = s->function;
            if (s->type & ME_FLAG_FLOAT_MATH) {
                ret->flags |= ME_EXPR_FLAG_FLOAT_MATH;
            }
            if (func_dtype != ME_AUTO) {
                ret->dtype = func_dtype;
                ret->flags |= ME_EXPR_FLAG_EXPLICIT_DTYPE;
            }
            if (IS_CLOSURE(s->type)) ret->parameters[arity] = s->context;
            next_token(s);

            if (s->type != TOK_OPEN) {
                s->type = TOK_ERROR;
            }
            else {
                int i;
                for (i = 0; i < arity; i++) {
                    next_token(s);
                    /* Allow full comparison expressions inside multi-arg function calls. */
                    ret->parameters[i] = comparison(s);
                    CHECK_NULL(ret->parameters[i], me_free(ret));

                    if (s->type != TOK_SEP) {
                        break;
                    }
                }
                if (s->type != TOK_CLOSE || i != arity - 1) {
                    s->type = TOK_ERROR;
                }
                else {
                    next_token(s);
                }
            }

            if (is_string_function(ret->function)) {
                ret->dtype = ME_BOOL;
            }

            break;

        default:
            ret = new_expr(0, 0);
            CHECK_NULL(ret);

            s->type = TOK_ERROR;
            ret->value = NAN;
            break;
        }
        return ret;
    }

    ret = new_expr(0, 0);
    CHECK_NULL(ret);

    s->type = TOK_ERROR;
    ret->value = NAN;
    return ret;
}


static me_expr* power(state* s) {
    /* <power>     =    {("-" | "+" | "~")} <base> */
    if (s->type == TOK_INFIX && (s->function == add || s->function == sub)) {
        me_fun2 t = (me_fun2)s->function;
        next_token(s);
        me_expr* inner = power(s);
        CHECK_NULL(inner);

        me_expr* ret = NEW_EXPR(ME_FUNCTION1 | ME_FLAG_PURE, inner);
        CHECK_NULL(ret, me_free(inner));

        ret->function = t == add ? (void*)add : (void*)negate;
        return ret;
    }

    if (s->type == TOK_BITWISE && s->function == bit_not) {
        next_token(s);
        me_expr* inner = power(s);
        CHECK_NULL(inner);

        me_expr* ret = NEW_EXPR(ME_FUNCTION1 | ME_FLAG_PURE, inner);
        CHECK_NULL(ret, me_free(inner));

        ret->function = bit_not;
        ret->dtype = inner->dtype;
        return ret;
    }

    return base(s);
}

#ifdef ME_POW_FROM_RIGHT
static me_expr* factor(state* s) {
    /* <factor>    =    <power> {"**" <factor>}  (right associative) */
    me_expr* ret = power(s);
    CHECK_NULL(ret);

    if (s->type == TOK_POW) {
        me_fun2 t = s->function;
        next_token(s);
        me_expr* f = factor(s); /* Right associative: recurse */
        CHECK_NULL(f, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, f);
        CHECK_NULL(ret, me_free(f), me_free(prev));

        ret->function = t;
    }

    return ret;
}
#else
static me_expr* factor(state* s) {
    /* <factor>    =    <power> {"**" <power>}  (left associative) */
    me_expr* ret = power(s);
    CHECK_NULL(ret);

    while (s->type == TOK_POW) {
        me_fun2 t = (me_fun2)s->function;
        next_token(s);
        me_expr* f = power(s);
        CHECK_NULL(f, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, f);
        CHECK_NULL(ret, me_free(f), me_free(prev));

        ret->function = (void*)t;
    }

    return ret;
}
#endif


static me_expr* term(state* s) {
    /* <term>      =    <factor> {("*" | "/" | "//" | "%") <factor>} */
    me_expr* ret = factor(s);
    CHECK_NULL(ret);

    while (s->type == TOK_INFIX && (s->function == mul || s->function == divide ||
                                  s->function == menudet_modulo || s->function == menudet_floordiv)) {
        me_fun2 t = (me_fun2)s->function;
        next_token(s);
        me_expr* f = factor(s);
        CHECK_NULL(f, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, f);
        CHECK_NULL(ret, me_free(f), me_free(prev));

        ret->function = (void*)t;
    }

    return ret;
}


static me_expr* expr(state* s) {
    /* <expr>      =    <term> {("+" | "-") <term>} */
    me_expr* ret = term(s);
    CHECK_NULL(ret);

    while (s->type == TOK_INFIX && (s->function == add || s->function == sub)) {
        me_fun2 t = (me_fun2)s->function;
        next_token(s);
        me_expr* te = term(s);
        CHECK_NULL(te, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, te);
        CHECK_NULL(ret, me_free(te), me_free(prev));

        ret->function = (void*)t;
    }

    return ret;
}


static me_expr* shift_expr(state* s) {
    /* <shift_expr> =    <expr> {("<<" | ">>") <expr>} */
    me_expr* ret = expr(s);
    CHECK_NULL(ret);

    while (s->type == TOK_SHIFT) {
        me_fun2 t = (me_fun2)s->function;
        next_token(s);
        me_expr* e = expr(s);
        CHECK_NULL(e, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, e);
        CHECK_NULL(ret, me_free(e), me_free(prev));

        ret->function = (void*)t;
    }

    return ret;
}


static me_expr* bitwise_and(state* s) {
    /* <bitwise_and> =    <shift_expr> {"&" <shift_expr>} */
    me_expr* ret = shift_expr(s);
    CHECK_NULL(ret);

    while (s->type == TOK_BITWISE && s->function == bit_and) {
        next_token(s);
        me_expr* e = shift_expr(s);
        CHECK_NULL(e, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, e);
        CHECK_NULL(ret, me_free(e), me_free(prev));

        ret->function = bit_and;
    }

    return ret;
}


static me_expr* bitwise_xor(state* s) {
    /* <bitwise_xor> =    <bitwise_and> {"^" <bitwise_and>} */
    /* Note: ^ is XOR for integers and logical XOR for bools. Use ** for power */
    me_expr* ret = bitwise_and(s);
    CHECK_NULL(ret);

    while (s->type == TOK_BITWISE && s->function == bit_xor) {
        next_token(s);
        me_expr* e = bitwise_and(s);
        CHECK_NULL(e, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, e);
        CHECK_NULL(ret, me_free(e), me_free(prev));

        ret->function = bit_xor;
    }

    return ret;
}


static me_expr* bitwise_or(state* s) {
    /* <bitwise_or> =    <bitwise_xor> {"|" <bitwise_xor>} */
    me_expr* ret = bitwise_xor(s);
    CHECK_NULL(ret);

    while (s->type == TOK_BITWISE && (s->function == bit_or)) {
        me_fun2 t = (me_fun2)s->function;
        next_token(s);
        me_expr* e = bitwise_xor(s);
        CHECK_NULL(e, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, e);
        CHECK_NULL(ret, me_free(e), me_free(prev));

        ret->function = (void*)t;
    }

    return ret;
}


static me_expr* comparison(state* s) {
    /* <comparison> =    <bitwise_or> {("<" | ">" | "<=" | ">=" | "==" | "!=") <bitwise_or>} */
    me_expr* ret = bitwise_or(s);
    CHECK_NULL(ret);

    while (s->type == TOK_COMPARE) {
        me_fun2 t = (me_fun2)s->function;
        next_token(s);
        me_expr* e = bitwise_or(s);
        CHECK_NULL(e, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, e);
        CHECK_NULL(ret, me_free(e), me_free(prev));

        ret->function = (void*)t;
        /* Comparisons always return bool */
        ret->dtype = ME_BOOL;
    }

    return ret;
}

static me_expr* logical_not_expr(state* s) {
    /* <me_op_logical_not> = ["not" | "!"] <me_op_logical_not> | <comparison> */
    if (s->type == TOK_LOGICAL_NOT) {
        next_token(s);
        me_expr* inner = logical_not_expr(s);
        CHECK_NULL(inner);

        me_expr* ret = NEW_EXPR(ME_FUNCTION1 | ME_FLAG_PURE, inner);
        CHECK_NULL(ret, me_free(inner));

        ret->function = me_op_logical_not;
        ret->dtype = ME_BOOL;
        return ret;
    }

    return comparison(s);
}

static me_expr* logical_and_expr(state* s) {
    /* <me_op_logical_and> = <me_op_logical_not> {("and" | "&&") <me_op_logical_not>} */
    me_expr* ret = logical_not_expr(s);
    CHECK_NULL(ret);

    while (s->type == TOK_LOGICAL_AND) {
        next_token(s);
        me_expr* e = logical_not_expr(s);
        CHECK_NULL(e, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, e);
        CHECK_NULL(ret, me_free(e), me_free(prev));

        ret->function = me_op_logical_and;
        ret->dtype = ME_BOOL;
    }

    return ret;
}

static me_expr* logical_or_expr(state* s) {
    /* <me_op_logical_or> = <me_op_logical_and> {("or" | "||") <me_op_logical_and>} */
    me_expr* ret = logical_and_expr(s);
    CHECK_NULL(ret);

    while (s->type == TOK_LOGICAL_OR) {
        next_token(s);
        me_expr* e = logical_and_expr(s);
        CHECK_NULL(e, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, e);
        CHECK_NULL(ret, me_free(e), me_free(prev));

        ret->function = me_op_logical_or;
        ret->dtype = ME_BOOL;
    }

    return ret;
}

me_expr* list(state* s) {
    /* <list>      =    <me_op_logical_or> {"," <me_op_logical_or>} */
    me_expr* ret = logical_or_expr(s);
    CHECK_NULL(ret);

    while (s->type == TOK_SEP) {
        next_token(s);
        me_expr* e = logical_or_expr(s);
        CHECK_NULL(e, me_free(ret));

        me_expr* prev = ret;
        ret = NEW_EXPR(ME_FUNCTION2 | ME_FLAG_PURE, ret, e);
        CHECK_NULL(ret, me_free(e), me_free(prev));

        ret->function = comma;
    }

    return ret;
}


me_cmp_kind comparison_kind(const void* func) {
    if (func == (void*)cmp_eq) return ME_CMP_EQ;
    if (func == (void*)cmp_ne) return ME_CMP_NE;
    if (func == (void*)cmp_lt) return ME_CMP_LT;
    if (func == (void*)cmp_le) return ME_CMP_LE;
    if (func == (void*)cmp_gt) return ME_CMP_GT;
    if (func == (void*)cmp_ge) return ME_CMP_GE;
    return ME_CMP_NONE;
}
