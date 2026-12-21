/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "simd/math_dispatch.h"
#include "simd/math_ops.def"
#include "dsl/config.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER)
#define ME_THREAD_LOCAL __declspec(thread)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define ME_THREAD_LOCAL _Thread_local
#elif defined(__GNUC__)
#define ME_THREAD_LOCAL __thread
#else
#define ME_THREAD_LOCAL
#endif

#include "core/x86_features.h"

#ifndef ME_USE_SLEEF
#define ME_USE_SLEEF 0
#endif

#ifndef ME_USE_ACCELERATE
#define ME_USE_ACCELERATE 0
#endif

#if ME_USE_SLEEF && (defined(__clang__) || defined(__GNUC__)) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64) || \
     defined(__aarch64__) || defined(_M_ARM64))
#define ME_ENABLE_SLEEF_SIMD 1
#else
#define ME_ENABLE_SLEEF_SIMD 0
#endif

#if ME_USE_ACCELERATE && defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

static ME_THREAD_LOCAL int me_simd_force_scalar = 0;
static ME_THREAD_LOCAL int me_simd_use_u35_override = -1;
static ME_THREAD_LOCAL const me_math_dispatch *me_math_dispatch_active = NULL;

static const int me_simd_use_u35_default =
    (ME_SIMD_ULP_DEFAULT_MODE == ME_SIMD_ULP_1) ? 0 : 1;

int me_simd_use_u35_active(void) {
    if (me_simd_use_u35_override >= 0) {
        return me_simd_use_u35_override;
    }
    return me_simd_use_u35_default;
}

void me_simd_params_push(const me_eval_params *params, me_simd_params_state *state) {
    state->force_scalar = me_simd_force_scalar;
    state->override_u35 = me_simd_use_u35_override;

    if (!params) {
        me_simd_force_scalar = 0;
        me_simd_use_u35_override = -1;
        return;
    }

    me_simd_force_scalar = params->disable_simd ? 1 : 0;
    switch (params->simd_ulp_mode) {
    case ME_SIMD_ULP_1:
        me_simd_use_u35_override = 0;
        break;
    case ME_SIMD_ULP_3_5:
        me_simd_use_u35_override = 1;
        break;
    case ME_SIMD_ULP_DEFAULT:
    default:
        me_simd_use_u35_override = -1;
        break;
    }
}

void me_simd_params_pop(const me_simd_params_state *state) {
    me_simd_force_scalar = state->force_scalar;
    me_simd_use_u35_override = state->override_u35;
}

void me_simd_accuracy_push(me_dsl_sleef_ulp ulp, me_simd_accuracy_state *state) {
    if (!state) return;
    state->override_u35 = me_simd_use_u35_override;
    switch (ulp) {
    case ME_DSL_ULP_U10:
        me_simd_use_u35_override = 0;
        break;
    case ME_DSL_ULP_U35:
        me_simd_use_u35_override = 1;
        break;
    case ME_DSL_ULP_OMIT:
    default:
        me_simd_use_u35_override = -1;
        break;
    }
}

void me_simd_accuracy_pop(const me_simd_accuracy_state *state) {
    if (!state) return;
    me_simd_use_u35_override = state->override_u35;
}

const me_math_dispatch *me_math_dispatch_current(void) {
    return me_math_dispatch_active;
}

const me_math_dispatch *me_math_dispatch_set(const me_math_dispatch *dispatch) {
    const me_math_dispatch *previous = me_math_dispatch_active;
    me_math_dispatch_active = dispatch;
    return previous;
}

me_math_op me_math_op_from_name(const char *name) {
    static const struct {
        const char *name;
        me_math_op op;
    } names[] = {
#define ME_NAME_ROW(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) { NAME, ME_MATHOP_##ENUM },
        ME_MATH_UNARY_OPS(ME_NAME_ROW)
        ME_MATH_BINARY_OPS(ME_NAME_ROW)
#undef ME_NAME_ROW
    };
    if (!name) return ME_MATHOP_COUNT;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (!strcmp(name, names[i].name)) return names[i].op;
    }
    return ME_MATHOP_COUNT;
}

bool me_math_dispatch_has_unary(const me_math_dispatch *dispatch, me_math_op op) {
    return dispatch && op >= 0 && op < ME_MATHOP_COUNT &&
        (dispatch->unary_f64[op] || dispatch->unary_f32[op]);
}

bool me_math_dispatch_has_binary(const me_math_dispatch *dispatch, me_math_op op) {
    return dispatch && op >= 0 && op < ME_MATHOP_COUNT &&
        (dispatch->binary_f64[op] || dispatch->binary_f32[op]);
}

#if ME_ENABLE_SLEEF_SIMD && (defined(__aarch64__) || defined(_M_ARM64))
static int me_cpu_supports_advsimd(void) {
    return 1;
}
#endif

#if ME_USE_ACCELERATE && defined(__APPLE__)
#define ME_DEF_VFORCE_U(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) \
    ME_DEF_VFORCE_U_IMPL(ENUM, AD, AF)
#define ME_DEF_VFORCE_U_IMPL(ENUM, AD, AF) \
    ME_CAT(ME_DEF_VFORCE_U_, ME_ACCEL_HAS_##AD)(ENUM, AD, AF)
#define ME_CAT(a, b) ME_CAT2(a, b)
#define ME_CAT2(a, b) a##b
#define ME_DEF_VFORCE_U_ME_ACCEL_HAS_NONE(ENUM, AD, AF)
#define ME_DEF_VFORCE_U_1(ENUM, AD, AF) \
    static void me_accel_f64_##ENUM(const double *a, double *out, int n) { AD(out, a, &n); } \
    static void me_accel_f32_##ENUM(const float *a, float *out, int n) { AF(out, a, &n); }

#define ME_DEF_VFORCE_B(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) \
    ME_DEF_VFORCE_B_IMPL(ENUM, AD, AF)
#define ME_DEF_VFORCE_B_IMPL(ENUM, AD, AF) \
    ME_CAT(ME_DEF_VFORCE_B_, ME_ACCEL_HAS_##AD)(ENUM, AD, AF)
#define ME_DEF_VFORCE_B_ME_ACCEL_HAS_NONE(ENUM, AD, AF)
#define ME_DEF_VFORCE_B_1(ENUM, AD, AF) \
    static void me_accel_f64_##ENUM(const double *a, const double *b, double *out, int n) { \
        if (ME_MATHOP_##ENUM == ME_MATHOP_POW) { \
            for (int i = 0; i < n; i++) { \
                if (a[i] <= 0.0) { \
                    for (int j = 0; j < n; j++) out[j] = pow(a[j], b[j]); \
                    return; \
                } \
            } \
            vvpow(out, b, a, &n); \
            return; \
        } \
        AD(out, a, b, &n); \
    } \
    static void me_accel_f32_##ENUM(const float *a, const float *b, float *out, int n) { \
        if (ME_MATHOP_##ENUM == ME_MATHOP_POW) { \
            for (int i = 0; i < n; i++) { \
                if (a[i] <= 0.0f) { \
                    for (int j = 0; j < n; j++) out[j] = powf(a[j], b[j]); \
                    return; \
                } \
            } \
            vvpowf(out, b, a, &n); \
            return; \
        } \
        AF(out, a, b, &n); \
    }

ME_MATH_UNARY_OPS(ME_DEF_VFORCE_U)
ME_MATH_BINARY_OPS(ME_DEF_VFORCE_B)

static void me_math_dispatch_accelerate(me_math_dispatch *dispatch) {
#define ME_SET_VFORCE_U(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) \
    ME_CAT(ME_SET_VFORCE_U_, ME_ACCEL_HAS_##AD)(ENUM)
#define ME_SET_VFORCE_U_ME_ACCEL_HAS_NONE(ENUM)
#define ME_SET_VFORCE_U_1(ENUM) \
    dispatch->unary_f64[ME_MATHOP_##ENUM] = me_accel_f64_##ENUM; \
    dispatch->unary_f32[ME_MATHOP_##ENUM] = me_accel_f32_##ENUM;
#define ME_SET_VFORCE_B(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) \
    ME_CAT(ME_SET_VFORCE_B_, ME_ACCEL_HAS_##AD)(ENUM)
#define ME_SET_VFORCE_B_ME_ACCEL_HAS_NONE(ENUM)
#define ME_SET_VFORCE_B_1(ENUM) \
    dispatch->binary_f64[ME_MATHOP_##ENUM] = me_accel_f64_##ENUM; \
    dispatch->binary_f32[ME_MATHOP_##ENUM] = me_accel_f32_##ENUM;
    ME_MATH_UNARY_OPS(ME_SET_VFORCE_U)
    ME_MATH_BINARY_OPS(ME_SET_VFORCE_B)
#undef ME_SET_VFORCE_U
#undef ME_SET_VFORCE_U_ME_ACCEL_HAS_NONE
#undef ME_SET_VFORCE_U_1
#undef ME_SET_VFORCE_B
#undef ME_SET_VFORCE_B_ME_ACCEL_HAS_NONE
#undef ME_SET_VFORCE_B_1
}

#undef ME_DEF_VFORCE_U
#undef ME_DEF_VFORCE_U_IMPL
#undef ME_DEF_VFORCE_U_ME_ACCEL_HAS_NONE
#undef ME_DEF_VFORCE_U_1
#undef ME_DEF_VFORCE_B
#undef ME_DEF_VFORCE_B_IMPL
#undef ME_DEF_VFORCE_B_ME_ACCEL_HAS_NONE
#undef ME_DEF_VFORCE_B_1
#undef ME_CAT
#undef ME_CAT2
#endif

bool me_math_dispatch_init(me_math_dispatch *dispatch, me_dsl_math_backend backend,
                           me_dsl_sleef_ulp ulp) {
    if (!dispatch) return false;
    memset(dispatch, 0, sizeof(*dispatch));
    dispatch->backend = backend;
    dispatch->ulp = ulp;
    switch (backend) {
    case ME_DSL_MATH_AUTO:
    case ME_DSL_MATH_SYSTEM:
    case ME_DSL_MATH_SCALAR:
        return true;
    case ME_DSL_MATH_SLEEF:
#if ME_ENABLE_SLEEF_SIMD && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
        if ((me_x86_simd() & (ME_X86_AVX2 | ME_X86_FMA)) == (ME_X86_AVX2 | ME_X86_FMA)) {
            me_math_dispatch_fill_sleef_dp(dispatch);
            me_math_dispatch_fill_sleef_sp(dispatch);
            dispatch->accelerated = true;
            return true;
        }
#elif ME_ENABLE_SLEEF_SIMD && (defined(__aarch64__) || defined(_M_ARM64))
        if (me_cpu_supports_advsimd()) {
            me_math_dispatch_fill_sleef_dp(dispatch);
            me_math_dispatch_fill_sleef_sp(dispatch);
            dispatch->accelerated = true;
            return true;
        }
#endif
        return false;
    case ME_DSL_MATH_ACCELERATE:
#if ME_USE_ACCELERATE && defined(__APPLE__)
        me_math_dispatch_accelerate(dispatch);
        dispatch->accelerated = true;
        return true;
#else
        return false;
#endif
    default:
        return false;
    }
}

#define ME_MATH_PACK_F64 4
#define ME_MATH_PACK_F32 8

bool me_math_scalar_unary_f64(me_math_op op, double x, double *out) {
    const me_math_dispatch *dispatch = me_math_dispatch_active;
    if (!dispatch || !out || op < 0 || op >= ME_MATHOP_COUNT || !dispatch->unary_f64[op]) {
        return false;
    }
    double lanes[ME_MATH_PACK_F64] = {x, x, x, x};
    double result[ME_MATH_PACK_F64];
    dispatch->unary_f64[op](lanes, result, ME_MATH_PACK_F64);
    *out = result[0];
    return true;
}

bool me_math_scalar_unary_f32(me_math_op op, float x, float *out) {
    const me_math_dispatch *dispatch = me_math_dispatch_active;
    if (!dispatch || !out || op < 0 || op >= ME_MATHOP_COUNT || !dispatch->unary_f32[op]) {
        return false;
    }
    float lanes[ME_MATH_PACK_F32] = {x, x, x, x, x, x, x, x};
    float result[ME_MATH_PACK_F32];
    dispatch->unary_f32[op](lanes, result, ME_MATH_PACK_F32);
    *out = result[0];
    return true;
}

bool me_math_scalar_binary_f64(me_math_op op, double x, double y, double *out) {
    const me_math_dispatch *dispatch = me_math_dispatch_active;
    if (!dispatch || !out || op < 0 || op >= ME_MATHOP_COUNT || !dispatch->binary_f64[op]) {
        return false;
    }
    double left[ME_MATH_PACK_F64] = {x, x, x, x};
    double right[ME_MATH_PACK_F64] = {y, y, y, y};
    double result[ME_MATH_PACK_F64];
    dispatch->binary_f64[op](left, right, result, ME_MATH_PACK_F64);
    *out = result[0];
    return true;
}

bool me_math_scalar_binary_f32(me_math_op op, float x, float y, float *out) {
    const me_math_dispatch *dispatch = me_math_dispatch_active;
    if (!dispatch || !out || op < 0 || op >= ME_MATHOP_COUNT || !dispatch->binary_f32[op]) {
        return false;
    }
    float left[ME_MATH_PACK_F32] = {x, x, x, x, x, x, x, x};
    float right[ME_MATH_PACK_F32] = {y, y, y, y, y, y, y, y};
    float result[ME_MATH_PACK_F32];
    dispatch->binary_f32[op](left, right, result, ME_MATH_PACK_F32);
    *out = result[0];
    return true;
}
