/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#ifndef MINIEXPR_SIMD_MATH_DISPATCH_H
#define MINIEXPR_SIMD_MATH_DISPATCH_H

#include "core/builtins.h"
#include "dsl/parser.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Direct Menudet/libm operations that may be redirected to an accelerated
 * library. Menudet-defined operations (sinpi/cospi, floor-mod remainder,
 * ties-even rounding, min/max) intentionally stay on their semantic helpers. */
typedef enum {
    ME_MATHOP_ACOS = 0,
    ME_MATHOP_ACOSH,
    ME_MATHOP_ASIN,
    ME_MATHOP_ASINH,
    ME_MATHOP_ATAN,
    ME_MATHOP_ATANH,
    ME_MATHOP_CBRT,
    ME_MATHOP_COS,
    ME_MATHOP_COSH,
    ME_MATHOP_ERF,
    ME_MATHOP_ERFC,
    ME_MATHOP_EXP,
    ME_MATHOP_EXP2,
    ME_MATHOP_EXPM1,
    ME_MATHOP_LGAMMA,
    ME_MATHOP_LOG,
    ME_MATHOP_LOG10,
    ME_MATHOP_LOG1P,
    ME_MATHOP_LOG2,
    ME_MATHOP_SIN,
    ME_MATHOP_SINH,
    ME_MATHOP_SQRT,
    ME_MATHOP_TAN,
    ME_MATHOP_TANH,
    ME_MATHOP_TGAMMA,
    ME_MATHOP_FABS,
    ME_MATHOP_CEIL,
    ME_MATHOP_FLOOR,
    ME_MATHOP_TRUNC,
    ME_MATHOP_ATAN2,
    ME_MATHOP_COPYSIGN,
    ME_MATHOP_FDIM,
    ME_MATHOP_HYPOT,
    ME_MATHOP_NEXTAFTER,
    ME_MATHOP_REMAINDER,
    ME_MATHOP_FMOD,
    ME_MATHOP_POW,
    ME_MATHOP_COUNT
} me_math_op;

typedef void (*me_math_unary_f64)(const double *, double *, int);
typedef void (*me_math_unary_f32)(const float *, float *, int);
typedef void (*me_math_binary_f64)(const double *, const double *, double *, int);
typedef void (*me_math_binary_f32)(const float *, const float *, float *, int);

/* Immutable per-kernel table. A NULL entry means that the operation keeps its
 * system/libm semantics for this backend (documented system fallback). */
typedef struct {
    me_dsl_math_backend backend;
    me_dsl_sleef_ulp ulp;
    bool accelerated;
    me_math_unary_f64 unary_f64[ME_MATHOP_COUNT];
    me_math_unary_f32 unary_f32[ME_MATHOP_COUNT];
    me_math_binary_f64 binary_f64[ME_MATHOP_COUNT];
    me_math_binary_f32 binary_f32[ME_MATHOP_COUNT];
} me_math_dispatch;

me_math_op me_math_op_from_name(const char *name);
bool me_math_dispatch_init(me_math_dispatch *dispatch, me_dsl_math_backend backend,
                           me_dsl_sleef_ulp ulp);
bool me_math_dispatch_has_unary(const me_math_dispatch *dispatch, me_math_op op);
bool me_math_dispatch_has_binary(const me_math_dispatch *dispatch, me_math_op op);

/* Invocation-scoped active policy. The pointer is borrowed and must outlive the
 * evaluation; concurrent threads may select different kernels independently. */
const me_math_dispatch *me_math_dispatch_current(void);
const me_math_dispatch *me_math_dispatch_set(const me_math_dispatch *dispatch);

/* Scalar bridge for interpreter/JIT callbacks. Accelerated backends use bounded
 * lane packing (documented fallback where scalar SLEEF entry points are absent). */
bool me_math_scalar_unary_f32(me_math_op op, float x, float *out);
bool me_math_scalar_unary_f64(me_math_op op, double x, double *out);
bool me_math_scalar_binary_f32(me_math_op op, float x, float y, float *out);
bool me_math_scalar_binary_f64(me_math_op op, double x, double y, double *out);

typedef struct {
    int force_scalar;
    int override_u35;
} me_simd_params_state;

typedef struct {
    int override_u35;
} me_simd_accuracy_state;

void me_simd_params_push(const me_eval_params *params, me_simd_params_state *state);
void me_simd_params_pop(const me_simd_params_state *state);
void me_simd_accuracy_push(me_dsl_sleef_ulp ulp, me_simd_accuracy_state *state);
void me_simd_accuracy_pop(const me_simd_accuracy_state *state);
int me_simd_use_u35_active(void);

/* Internal fill hooks implemented by isolated sleef_dp.c / sleef_sp.c TUs. */
void me_math_dispatch_fill_sleef_dp(me_math_dispatch *dispatch);
void me_math_dispatch_fill_sleef_sp(me_math_dispatch *dispatch);

#ifdef __cplusplus
}
#endif

#endif
