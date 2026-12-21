/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "simd/math_dispatch.h"
#include "simd/math_ops.def"

#include <math.h>
#include <stdbool.h>

#ifndef ME_USE_SLEEF
#define ME_USE_SLEEF 0
#endif

#if ME_USE_SLEEF && (defined(__clang__) || defined(__GNUC__)) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64) || \
     defined(__aarch64__) || defined(_M_ARM64))

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#include "src/common/misc.h"
#undef EXPORT
#define EXPORT static
#undef INLINE
#define INLINE inline

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#define ENABLE_AVX2
#define ME_DP_VEC_WIDTH 4
#else
#define ENABLE_ADVSIMD
#define ME_DP_VEC_WIDTH 2
#endif

/* Defines hidden Sleef_rempitabdp and Sleef_rempitabsp once for both DP/SP TUs. */
#include "src/libm/rempitab.c"
#include "src/libm/sleefsimddp.c"

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#define ME_SLEEF_UNARY_DP(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) \
static void me_sleef_dp_##ENUM(const double *a, double *out, int n) { \
    const int use_u35 = me_simd_use_u35_active(); \
    int i = 0; \
    const int limit = n & ~(ME_DP_VEC_WIDTH - 1); \
    for (; i < limit; i += ME_DP_VEC_WIDTH) { \
        vdouble v = vloadu_vd_p(a + i); \
        vdouble r = (SD35 == SD10 || use_u35) ? SD35(v) : SD10(v); \
        vstoreu_v_p_vd(out + i, r); \
    } \
    for (; i < n; i++) { \
        out[i] = LD(a[i]); \
    } \
}

#define ME_SLEEF_BINARY_DP(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) \
static void me_sleef_dp_##ENUM(const double *a, const double *b, double *out, int n) { \
    if (ME_MATHOP_##ENUM == ME_MATHOP_POW) { \
        for (int k = 0; k < n; k++) { \
            if (a[k] <= 0.0) { \
                for (int j = 0; j < n; j++) out[j] = pow(a[j], b[j]); \
                return; \
            } \
        } \
    } \
    const int use_u35 = me_simd_use_u35_active(); \
    int i = 0; \
    const int limit = n & ~(ME_DP_VEC_WIDTH - 1); \
    for (; i < limit; i += ME_DP_VEC_WIDTH) { \
        vdouble va = vloadu_vd_p(a + i); \
        vdouble vb = vloadu_vd_p(b + i); \
        vdouble r = (SD35 == SD10 || use_u35) ? SD35(va, vb) : SD10(va, vb); \
        vstoreu_v_p_vd(out + i, r); \
    } \
    for (; i < n; i++) { \
        out[i] = LD(a[i], b[i]); \
    } \
}

ME_MATH_UNARY_OPS(ME_SLEEF_UNARY_DP)
ME_MATH_BINARY_OPS(ME_SLEEF_BINARY_DP)

void me_math_dispatch_fill_sleef_dp(me_math_dispatch *dispatch) {
#define ME_REG_U(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) \
    dispatch->unary_f64[ME_MATHOP_##ENUM] = me_sleef_dp_##ENUM;
#define ME_REG_B(ENUM, NAME, LD, LF, SD35, SD10, SF35, SF10, AD, AF) \
    dispatch->binary_f64[ME_MATHOP_##ENUM] = me_sleef_dp_##ENUM;
    ME_MATH_UNARY_OPS(ME_REG_U)
    ME_MATH_BINARY_OPS(ME_REG_B)
#ifdef _WIN32
    dispatch->binary_f64[ME_MATHOP_NEXTAFTER] = NULL;
#endif
#undef ME_REG_U
#undef ME_REG_B
}

#undef ME_SLEEF_UNARY_DP
#undef ME_SLEEF_BINARY_DP
#undef ME_DP_VEC_WIDTH

#else
typedef int me_sleef_dp_unused_t;
#endif
