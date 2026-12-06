/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "functions.h"
#include "functions-simd.h"
#include "dsl_config.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static SRWLOCK g_me_simd_init_lock = SRWLOCK_INIT;
#define ME_SIMD_INIT_LOCK() AcquireSRWLockExclusive(&g_me_simd_init_lock)
#define ME_SIMD_INIT_UNLOCK() ReleaseSRWLockExclusive(&g_me_simd_init_lock)
#elif !defined(__EMSCRIPTEN__)
#include <pthread.h>
static pthread_mutex_t g_me_simd_init_lock = PTHREAD_MUTEX_INITIALIZER;
#define ME_SIMD_INIT_LOCK() pthread_mutex_lock(&g_me_simd_init_lock)
#define ME_SIMD_INIT_UNLOCK() pthread_mutex_unlock(&g_me_simd_init_lock)
#else
#define ME_SIMD_INIT_LOCK() ((void)0)
#define ME_SIMD_INIT_UNLOCK() ((void)0)
#endif

#ifndef ME_USE_ACCELERATE
#define ME_USE_ACCELERATE 0
#endif

#if ME_USE_ACCELERATE && defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define IVDEP
#else
#define IVDEP _Pragma("GCC ivdep")
#endif

#if defined(_MSC_VER)
#define ME_THREAD_LOCAL __declspec(thread)
#else
#define ME_THREAD_LOCAL __thread
#endif

static ME_THREAD_LOCAL unsigned long long me_eval_cookie = 0;
static ME_THREAD_LOCAL int me_simd_force_scalar = 0;
static ME_THREAD_LOCAL int me_simd_use_u35_override = -1;
static void me_init_simd(void);

typedef enum {
    ME_SIMD_BACKEND_AUTO = 0,
    ME_SIMD_BACKEND_SYSTEM = 1,
    ME_SIMD_BACKEND_SLEEF = 2,
    ME_SIMD_BACKEND_ACCELERATE = 3,
    ME_SIMD_BACKEND_SCALAR = 4
} me_simd_backend_preference_t;

#ifndef ME_USE_SLEEF
#define ME_USE_SLEEF 1
#endif

#ifndef ME_DSL_TRACE_DEFAULT
#define ME_DSL_TRACE_DEFAULT 0
#endif

#if ME_USE_SLEEF && (defined(__clang__) || defined(__GNUC__)) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64) || defined(__aarch64__) || defined(_M_ARM64))
#define ME_ENABLE_SLEEF_SIMD 1
#else
#define ME_ENABLE_SLEEF_SIMD 0
#endif

#if ME_ENABLE_SLEEF_SIMD
#if defined(__clang__) || defined(__GNUC__)
#define ME_AVX2_TARGET __attribute__((target("avx2,fma")))
#else
#define ME_AVX2_TARGET
#endif
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-pragmas"
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wmacro-redefined"
#pragma clang diagnostic ignored "-Wunused-function"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma GCC diagnostic ignored "-Wshadow"
#endif
/* Limit warning suppression to the SLEEF include block below. */

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif
#ifndef __AVX__
#define ME_SLEEF_UNDEF_AVX
#define __AVX__ 1
#endif
#ifndef __AVX2__
#define ME_SLEEF_UNDEF_AVX2
#define __AVX2__ 1
#endif
#ifndef __FMA__
#define ME_SLEEF_UNDEF_FMA
#define __FMA__ 1
#endif
#define ENABLE_AVX2
#include "src/common/common.c"
#include "src/libm/rempitab.c"
#include "src/libm/sleefsimddp.c"
#include "src/libm/sleefsimdsp.c"
#undef ENABLE_AVX2
#if defined(ME_SLEEF_UNDEF_FMA)
#undef __FMA__
#undef ME_SLEEF_UNDEF_FMA
#endif
#if defined(ME_SLEEF_UNDEF_AVX2)
#undef __AVX2__
#undef ME_SLEEF_UNDEF_AVX2
#endif
#if defined(ME_SLEEF_UNDEF_AVX)
#undef __AVX__
#undef ME_SLEEF_UNDEF_AVX
#endif
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define ENABLE_ADVSIMD
#include "src/libm/rempitab.c"
#include "src/libm/sleefsimddp.c"
#include "src/libm/sleefsimdsp.c"
#undef ENABLE_ADVSIMD
#endif

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#endif

typedef void (*me_vec_unary_f64)(const double* a, double* out, int n);
typedef void (*me_vec_unary_f32)(const float* a, float* out, int n);
typedef void (*me_vec_binary_f64)(const double* a, const double* b, double* out, int n);
typedef void (*me_vec_binary_f32)(const float* a, const float* b, float* out, int n);
typedef void (*me_vec_ternary_f64)(const double* a, const double* b, const double* c, double* out, int n);
typedef void (*me_vec_ternary_f32)(const float* a, const float* b, const float* c, float* out, int n);
typedef void (*me_vec_sincos_f64)(const double* a, double* sin_out, double* cos_out, int n);
typedef void (*me_vec_sincos_f32)(const float* a, float* sin_out, float* cos_out, int n);

static me_simd_backend_preference_t me_simd_backend_preference = ME_SIMD_BACKEND_AUTO;
static int me_simd_backend_preference_initialized = 0;

/* Default to ME_SIMD_ULP_DEFAULT_MODE for SIMD transcendentals. */
static int me_simd_use_u35_default = (ME_SIMD_ULP_DEFAULT_MODE == ME_SIMD_ULP_3_5) ? 1 : 0;
static const double me_pi = 3.14159265358979323846;
static const float me_pif = 3.14159265358979323846f;

typedef struct {
    const void *key;
    int nitems;
    unsigned long long cookie;
    double *sin_buf;
    double *cos_buf;
    int cap;
} me_sincos_cache_f64;

typedef struct {
    const void *key;
    int nitems;
    unsigned long long cookie;
    float *sin_buf;
    float *cos_buf;
    int cap;
} me_sincos_cache_f32;

typedef struct {
    me_sincos_cache_f64 dp;
    me_sincos_cache_f32 sp;
} me_sincos_thread_cache;

/* Keep the fast TLS lookup, but register owned buffers for thread-exit cleanup.
 * Plain compiler TLS does not run a destructor for heap allocations. */
#if !defined(__EMSCRIPTEN__)
static ME_THREAD_LOCAL me_sincos_thread_cache *me_sincos_cache;

static void me_sincos_cache_free(void *value) {
    me_sincos_thread_cache *cache = value;
    if (cache) {
        free(cache->dp.sin_buf);
        free(cache->dp.cos_buf);
        free(cache->sp.sin_buf);
        free(cache->sp.cos_buf);
        free(cache);
    }
}

#if defined(_WIN32)
#include <windows.h>
static DWORD me_sincos_key = FLS_OUT_OF_INDEXES;
static INIT_ONCE me_sincos_once = INIT_ONCE_STATIC_INIT;

static void WINAPI me_sincos_cache_release(PVOID value) {
    me_sincos_cache_free(value);
}

static void me_sincos_cache_exit(void) {
    if (me_sincos_key != FLS_OUT_OF_INDEXES) {
        FlsFree(me_sincos_key);
        me_sincos_key = FLS_OUT_OF_INDEXES;
        me_sincos_cache = NULL;
    }
}

static BOOL CALLBACK me_sincos_cache_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    me_sincos_key = FlsAlloc(me_sincos_cache_release);
    if (me_sincos_key != FLS_OUT_OF_INDEXES) {
        atexit(me_sincos_cache_exit);
    }
    return TRUE;
}
#else
#include <pthread.h>
static pthread_key_t me_sincos_key;
static pthread_once_t me_sincos_once = PTHREAD_ONCE_INIT;
static int me_sincos_key_ready;

static void me_sincos_cache_exit(void) {
    if (me_sincos_key_ready) {
        void *value = pthread_getspecific(me_sincos_key);
        pthread_setspecific(me_sincos_key, NULL);
        me_sincos_cache_free(value);
        pthread_key_delete(me_sincos_key);
        me_sincos_key_ready = 0;
        me_sincos_cache = NULL;
    }
}

#if defined(__GNUC__) || defined(__clang__)
static __attribute__((destructor)) void me_sincos_cache_fini(void) {
    me_sincos_cache_exit();
}
#endif

static void me_sincos_cache_init(void) {
    me_sincos_key_ready = pthread_key_create(&me_sincos_key, me_sincos_cache_free) == 0;
#if !defined(__GNUC__) && !defined(__clang__)
    if (me_sincos_key_ready) {
        atexit(me_sincos_cache_exit);
    }
#endif
}
#endif

static me_sincos_thread_cache *me_sincos_cache_get(void) {
    if (me_sincos_cache) {
        return me_sincos_cache;
    }
#if defined(_WIN32)
    InitOnceExecuteOnce(&me_sincos_once, me_sincos_cache_init, NULL, NULL);
    if (me_sincos_key == FLS_OUT_OF_INDEXES) {
        return NULL;
    }
#else
    pthread_once(&me_sincos_once, me_sincos_cache_init);
    if (!me_sincos_key_ready) {
        return NULL;
    }
#endif
    me_sincos_thread_cache *cache = calloc(1, sizeof(*cache));
    if (!cache) {
        return NULL;
    }
#if defined(_WIN32)
    bool registered = FlsSetValue(me_sincos_key, cache) != 0;
#else
    bool registered = pthread_setspecific(me_sincos_key, cache) == 0;
#endif
    if (!registered) {
        free(cache);
        return NULL;
    }
    me_sincos_cache = cache;
    return cache;
}
#else
static me_sincos_thread_cache *me_sincos_cache_get(void) {
    static ME_THREAD_LOCAL me_sincos_thread_cache cache;
    return &cache;
}
#endif

static int me_simd_use_u35_active(void) {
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

static void vec_sin_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = sin(a[i]);
    }
}

static void vec_cos_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = cos(a[i]);
    }
}

static void vec_sin_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = sinf(a[i]);
    }
}

static void vec_cos_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = cosf(a[i]);
    }
}

static void vec_asin_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = asin(a[i]);
    }
}

static void vec_acos_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = acos(a[i]);
    }
}

static void vec_atan_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = atan(a[i]);
    }
}

static void vec_atan2_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = atan2(a[i], b[i]);
    }
}

static void vec_asin_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = asinf(a[i]);
    }
}

static void vec_acos_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = acosf(a[i]);
    }
}

static void vec_atan_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = atanf(a[i]);
    }
}

static void vec_atan2_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = atan2f(a[i], b[i]);
    }
}

static void vec_tan_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = tan(a[i]);
    }
}

static void vec_tan_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = tanf(a[i]);
    }
}

static void vec_abs_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fabs(a[i]);
    }
}

static void vec_abs_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fabsf(a[i]);
    }
}

static void vec_exp_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = exp(a[i]);
    }
}

static void vec_exp_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = expf(a[i]);
    }
}

static void vec_expm1_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = expm1(a[i]);
    }
}

static void vec_expm1_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = expm1f(a[i]);
    }
}

static void vec_log_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = log(a[i]);
    }
}

static void vec_log_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = logf(a[i]);
    }
}

static void vec_log10_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = log10(a[i]);
    }
}

static void vec_log10_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = log10f(a[i]);
    }
}

static void vec_log1p_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = log1p(a[i]);
    }
}

static void vec_log1p_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = log1pf(a[i]);
    }
}

static void vec_log2_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = log2(a[i]);
    }
}

static void vec_log2_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = log2f(a[i]);
    }
}

static void vec_sqrt_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = sqrt(a[i]);
    }
}

static void vec_sqrt_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = sqrtf(a[i]);
    }
}

static void vec_sinh_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = sinh(a[i]);
    }
}

static void vec_sinh_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = sinhf(a[i]);
    }
}

static void vec_cosh_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = cosh(a[i]);
    }
}

static void vec_cosh_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = coshf(a[i]);
    }
}

static void vec_tanh_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = tanh(a[i]);
    }
}

static void vec_tanh_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = tanhf(a[i]);
    }
}

static void vec_acosh_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = acosh(a[i]);
    }
}

static void vec_acosh_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = acoshf(a[i]);
    }
}

static void vec_asinh_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = asinh(a[i]);
    }
}

static void vec_asinh_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = asinhf(a[i]);
    }
}

static void vec_atanh_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = atanh(a[i]);
    }
}

static void vec_atanh_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = atanhf(a[i]);
    }
}

static void vec_ceil_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = ceil(a[i]);
    }
}

static void vec_ceil_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = ceilf(a[i]);
    }
}

static void vec_floor_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = floor(a[i]);
    }
}

static void vec_floor_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = floorf(a[i]);
    }
}

static void vec_round_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = round(a[i]);
    }
}

static void vec_round_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = roundf(a[i]);
    }
}

static void vec_trunc_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = trunc(a[i]);
    }
}

static void vec_trunc_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = truncf(a[i]);
    }
}

static void vec_exp2_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = exp2(a[i]);
    }
}

static void vec_exp2_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = exp2f(a[i]);
    }
}

static void vec_exp10_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = pow(10.0, a[i]);
    }
}

static void vec_exp10_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = powf(10.0f, a[i]);
    }
}

static void vec_cbrt_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = cbrt(a[i]);
    }
}

static void vec_cbrt_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = cbrtf(a[i]);
    }
}

static void vec_erf_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = erf(a[i]);
    }
}

static void vec_erf_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = erff(a[i]);
    }
}

static void vec_erfc_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = erfc(a[i]);
    }
}

static void vec_erfc_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = erfcf(a[i]);
    }
}

static void vec_sinpi_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = sin(me_pi * a[i]);
    }
}

static void vec_sinpi_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = sinf(me_pif * a[i]);
    }
}

static void vec_cospi_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = cos(me_pi * a[i]);
    }
}

static void vec_cospi_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = cosf(me_pif * a[i]);
    }
}

static void vec_tgamma_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = tgamma(a[i]);
    }
}

static void vec_tgamma_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = tgammaf(a[i]);
    }
}

static void vec_lgamma_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = lgamma(a[i]);
    }
}

static void vec_lgamma_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = lgammaf(a[i]);
    }
}

static void vec_rint_scalar(const double* a, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = rint(a[i]);
    }
}

static void vec_rint_f32_scalar(const float* a, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = rintf(a[i]);
    }
}

static void vec_copysign_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = copysign(a[i], b[i]);
    }
}

static void vec_copysign_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = copysignf(a[i], b[i]);
    }
}

static void vec_fdim_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fdim(a[i], b[i]);
    }
}

static void vec_fdim_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fdimf(a[i], b[i]);
    }
}

static void vec_fmax_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fmax(a[i], b[i]);
    }
}

static void vec_fmax_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fmaxf(a[i], b[i]);
    }
}

static void vec_fmin_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fmin(a[i], b[i]);
    }
}

static void vec_fmin_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fminf(a[i], b[i]);
    }
}

static void vec_fmod_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fmod(a[i], b[i]);
    }
}

static void vec_fmod_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fmodf(a[i], b[i]);
    }
}

static void vec_hypot_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = hypot(a[i], b[i]);
    }
}

static void vec_hypot_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = hypotf(a[i], b[i]);
    }
}

static void vec_ldexp_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = ldexp(a[i], (int)b[i]);
    }
}

static void vec_ldexp_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = ldexpf(a[i], (int)b[i]);
    }
}

static void vec_nextafter_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = nextafter(a[i], b[i]);
    }
}

static void vec_nextafter_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = nextafterf(a[i], b[i]);
    }
}

static void vec_remainder_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = remainder(a[i], b[i]);
    }
}

static void vec_remainder_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = remainderf(a[i], b[i]);
    }
}

static void vec_fma_scalar(const double* a, const double* b, const double* c, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fma(a[i], b[i], c[i]);
    }
}

static void vec_fma_f32_scalar(const float* a, const float* b, const float* c, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = fmaf(a[i], b[i], c[i]);
    }
}

static void vec_pow_scalar(const double* a, const double* b, double* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = pow(a[i], b[i]);
    }
}

static void vec_pow_f32_scalar(const float* a, const float* b, float* out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        out[i] = powf(a[i], b[i]);
    }
}

/* SLEEF and vForce can raise spurious exceptions or omit domain errors on nonpositive bases. */
static inline bool vec_pow_nonpositive(const double* a, const double* b, double* out, int n) {
    for (int i = 0; i < n; i++) {
        if (a[i] <= 0) {
            vec_pow_scalar(a, b, out, n);
            return true;
        }
    }
    return false;
}

static inline bool vec_pow_f32_nonpositive(const float* a, const float* b, float* out, int n) {
    for (int i = 0; i < n; i++) {
        if (a[i] <= 0) {
            vec_pow_f32_scalar(a, b, out, n);
            return true;
        }
    }
    return false;
}

static void vec_sincos_scalar(const double* a, double* sin_out, double* cos_out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        sin_out[i] = sin(a[i]);
        cos_out[i] = cos(a[i]);
    }
}

static void vec_sincos_f32_scalar(const float* a, float* sin_out, float* cos_out, int n) {
    int i;
IVDEP
    for (i = 0; i < n; i++) {
        sin_out[i] = sinf(a[i]);
        cos_out[i] = cosf(a[i]);
    }
}

#if ME_USE_ACCELERATE && defined(__APPLE__)
#define ME_VFORCE_UNARY_F64(name, fn) \
static void name(const double* a, double* out, int n) { \
    fn(out, a, &n); \
}

#define ME_VFORCE_UNARY_F32(name, fn) \
static void name(const float* a, float* out, int n) { \
    fn(out, a, &n); \
}

#define ME_VFORCE_BINARY_F64(name, fn) \
static void name(const double* a, const double* b, double* out, int n) { \
    fn(out, a, b, &n); \
}

#define ME_VFORCE_BINARY_F32(name, fn) \
static void name(const float* a, const float* b, float* out, int n) { \
    fn(out, a, b, &n); \
}

ME_VFORCE_UNARY_F64(vec_sin_accelerate, vvsin)
ME_VFORCE_UNARY_F64(vec_cos_accelerate, vvcos)
ME_VFORCE_UNARY_F64(vec_tan_accelerate, vvtan)
ME_VFORCE_UNARY_F64(vec_asin_accelerate, vvasin)
ME_VFORCE_UNARY_F64(vec_acos_accelerate, vvacos)
ME_VFORCE_UNARY_F64(vec_atan_accelerate, vvatan)
ME_VFORCE_UNARY_F64(vec_abs_accelerate, vvfabs)
ME_VFORCE_UNARY_F64(vec_exp_accelerate, vvexp)
ME_VFORCE_UNARY_F64(vec_expm1_accelerate, vvexpm1)
ME_VFORCE_UNARY_F64(vec_log_accelerate, vvlog)
ME_VFORCE_UNARY_F64(vec_log10_accelerate, vvlog10)
ME_VFORCE_UNARY_F64(vec_log1p_accelerate, vvlog1p)
ME_VFORCE_UNARY_F64(vec_log2_accelerate, vvlog2)
ME_VFORCE_UNARY_F64(vec_sqrt_accelerate, vvsqrt)
ME_VFORCE_UNARY_F64(vec_sinh_accelerate, vvsinh)
ME_VFORCE_UNARY_F64(vec_cosh_accelerate, vvcosh)
ME_VFORCE_UNARY_F64(vec_tanh_accelerate, vvtanh)
ME_VFORCE_UNARY_F64(vec_acosh_accelerate, vvacosh)
ME_VFORCE_UNARY_F64(vec_asinh_accelerate, vvasinh)
ME_VFORCE_UNARY_F64(vec_atanh_accelerate, vvatanh)
ME_VFORCE_UNARY_F64(vec_ceil_accelerate, vvceil)
ME_VFORCE_UNARY_F64(vec_floor_accelerate, vvfloor)
ME_VFORCE_UNARY_F64(vec_cbrt_accelerate, vvcbrt)
ME_VFORCE_UNARY_F64(vec_sinpi_accelerate, vvsinpi)
ME_VFORCE_UNARY_F64(vec_cospi_accelerate, vvcospi)

ME_VFORCE_UNARY_F32(vec_sin_f32_accelerate, vvsinf)
ME_VFORCE_UNARY_F32(vec_cos_f32_accelerate, vvcosf)
ME_VFORCE_UNARY_F32(vec_tan_f32_accelerate, vvtanf)
ME_VFORCE_UNARY_F32(vec_asin_f32_accelerate, vvasinf)
ME_VFORCE_UNARY_F32(vec_acos_f32_accelerate, vvacosf)
ME_VFORCE_UNARY_F32(vec_atan_f32_accelerate, vvatanf)
ME_VFORCE_UNARY_F32(vec_abs_f32_accelerate, vvfabsf)
ME_VFORCE_UNARY_F32(vec_exp_f32_accelerate, vvexpf)
ME_VFORCE_UNARY_F32(vec_expm1_f32_accelerate, vvexpm1f)
ME_VFORCE_UNARY_F32(vec_log_f32_accelerate, vvlogf)
ME_VFORCE_UNARY_F32(vec_log10_f32_accelerate, vvlog10f)
ME_VFORCE_UNARY_F32(vec_log1p_f32_accelerate, vvlog1pf)
ME_VFORCE_UNARY_F32(vec_log2_f32_accelerate, vvlog2f)
ME_VFORCE_UNARY_F32(vec_sqrt_f32_accelerate, vvsqrtf)
ME_VFORCE_UNARY_F32(vec_sinh_f32_accelerate, vvsinhf)
ME_VFORCE_UNARY_F32(vec_cosh_f32_accelerate, vvcoshf)
ME_VFORCE_UNARY_F32(vec_tanh_f32_accelerate, vvtanhf)
ME_VFORCE_UNARY_F32(vec_acosh_f32_accelerate, vvacoshf)
ME_VFORCE_UNARY_F32(vec_asinh_f32_accelerate, vvasinhf)
ME_VFORCE_UNARY_F32(vec_atanh_f32_accelerate, vvatanhf)
ME_VFORCE_UNARY_F32(vec_ceil_f32_accelerate, vvceilf)
ME_VFORCE_UNARY_F32(vec_floor_f32_accelerate, vvfloorf)
ME_VFORCE_UNARY_F32(vec_cbrt_f32_accelerate, vvcbrtf)
ME_VFORCE_UNARY_F32(vec_sinpi_f32_accelerate, vvsinpif)
ME_VFORCE_UNARY_F32(vec_cospi_f32_accelerate, vvcospif)

ME_VFORCE_BINARY_F64(vec_atan2_accelerate, vvatan2)
ME_VFORCE_BINARY_F64(vec_copysign_accelerate, vvcopysign)
ME_VFORCE_BINARY_F64(vec_fmod_accelerate, vvfmod)
ME_VFORCE_BINARY_F64(vec_remainder_accelerate, vvremainder)
ME_VFORCE_BINARY_F64(vec_nextafter_accelerate, vvnextafter)

ME_VFORCE_BINARY_F32(vec_atan2_f32_accelerate, vvatan2f)
ME_VFORCE_BINARY_F32(vec_copysign_f32_accelerate, vvcopysignf)
ME_VFORCE_BINARY_F32(vec_fmod_f32_accelerate, vvfmodf)
ME_VFORCE_BINARY_F32(vec_remainder_f32_accelerate, vvremainderf)
ME_VFORCE_BINARY_F32(vec_nextafter_f32_accelerate, vvnextafterf)

static void vec_pow_accelerate(const double* a, const double* b, double* out, int n) {
    if (vec_pow_nonpositive(a, b, out, n)) return;
    vvpow(out, b, a, &n);
}

static void vec_pow_f32_accelerate(const float* a, const float* b, float* out, int n) {
    if (vec_pow_f32_nonpositive(a, b, out, n)) return;
    vvpowf(out, b, a, &n);
}

static void vec_sincos_accelerate(const double* a, double* sin_out, double* cos_out, int n) {
    vvsincos(sin_out, cos_out, a, &n);
}

static void vec_sincos_f32_accelerate(const float* a, float* sin_out, float* cos_out, int n) {
    vvsincosf(sin_out, cos_out, a, &n);
}

#undef ME_VFORCE_UNARY_F64
#undef ME_VFORCE_UNARY_F32
#undef ME_VFORCE_BINARY_F64
#undef ME_VFORCE_BINARY_F32
#endif

#if ME_ENABLE_SLEEF_SIMD && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
static ME_AVX2_TARGET void vec_sincos_avx2(const double* a, double* sin_out, double* cos_out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble2 r = use_u35 ? xsincos(v) : xsincos_u1(v);
        vstoreu_v_p_vd(sin_out + i, vd2getx_vd_vd2(r));
        vstoreu_v_p_vd(cos_out + i, vd2gety_vd_vd2(r));
    }
    for (; i < n; i++) {
        sin_out[i] = sin(a[i]);
        cos_out[i] = cos(a[i]);
    }
}

static ME_AVX2_TARGET void vec_sincos_f32_avx2(const float* a, float* sin_out, float* cos_out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat2 r = use_u35 ? xsincosf(v) : xsincosf_u1(v);
        vstoreu_v_p_vf(sin_out + i, vf2getx_vf_vf2(r));
        vstoreu_v_p_vf(cos_out + i, vf2gety_vf_vf2(r));
    }
    for (; i < n; i++) {
        sin_out[i] = sinf(a[i]);
        cos_out[i] = cosf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_sin_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xsin(v) : xsin_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sin(a[i]);
    }
}

static ME_AVX2_TARGET void vec_cos_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xcos(v) : xcos_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cos(a[i]);
    }
}

static ME_AVX2_TARGET void vec_sin_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xsinf(v) : xsinf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sinf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_cos_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xcosf(v) : xcosf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cosf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_asin_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xasin(v) : xasin_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = asin(a[i]);
    }
}

static ME_AVX2_TARGET void vec_acos_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xacos(v) : xacos_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = acos(a[i]);
    }
}

static ME_AVX2_TARGET void vec_atan_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xatan(v) : xatan_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atan(a[i]);
    }
}

static ME_AVX2_TARGET void vec_atan2_avx2(const double* a, const double* b, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble vy = vloadu_vd_p(a + i);
        vdouble vx = vloadu_vd_p(b + i);
        vdouble r = use_u35 ? xatan2(vy, vx) : xatan2_u1(vy, vx);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atan2(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_asin_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xasinf(v) : xasinf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = asinf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_acos_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xacosf(v) : xacosf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = acosf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_atan_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xatanf(v) : xatanf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atanf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_atan2_f32_avx2(const float* a, const float* b, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat vy = vloadu_vf_p(a + i);
        vfloat vx = vloadu_vf_p(b + i);
        vfloat r = use_u35 ? xatan2f(vy, vx) : xatan2f_u1(vy, vx);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atan2f(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_tan_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xtan(v) : xtan_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tan(a[i]);
    }
}

static ME_AVX2_TARGET void vec_tan_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xtanf(v) : xtanf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tanf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_abs_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xfabs(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fabs(a[i]);
    }
}

static ME_AVX2_TARGET void vec_abs_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xfabsf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fabsf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_exp_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xexp(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = exp(a[i]);
    }
}

static ME_AVX2_TARGET void vec_exp_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xexpf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = expf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_expm1_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xexpm1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = expm1(a[i]);
    }
}

static ME_AVX2_TARGET void vec_expm1_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xexpm1f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = expm1f(a[i]);
    }
}

static ME_AVX2_TARGET void vec_log_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xlog(v) : xlog_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log(a[i]);
    }
}

static ME_AVX2_TARGET void vec_log_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xlogf(v) : xlogf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = logf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_log10_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xlog10(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log10(a[i]);
    }
}

static ME_AVX2_TARGET void vec_log10_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xlog10f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log10f(a[i]);
    }
}

static ME_AVX2_TARGET void vec_log1p_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xlog1p(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log1p(a[i]);
    }
}

static ME_AVX2_TARGET void vec_log1p_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xlog1pf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log1pf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_log2_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xlog2(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log2(a[i]);
    }
}

static ME_AVX2_TARGET void vec_log2_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xlog2f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log2f(a[i]);
    }
}

static ME_AVX2_TARGET void vec_sqrt_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xsqrt(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sqrt(a[i]);
    }
}

static ME_AVX2_TARGET void vec_sqrt_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xsqrtf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sqrtf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_sinh_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xsinh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sinh(a[i]);
    }
}

static ME_AVX2_TARGET void vec_sinh_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xsinhf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sinhf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_cosh_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xcosh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cosh(a[i]);
    }
}

static ME_AVX2_TARGET void vec_cosh_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xcoshf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = coshf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_tanh_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xtanh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tanh(a[i]);
    }
}

static ME_AVX2_TARGET void vec_tanh_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xtanhf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tanhf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_acosh_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xacosh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = acosh(a[i]);
    }
}

static ME_AVX2_TARGET void vec_acosh_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xacoshf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = acoshf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_asinh_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xasinh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = asinh(a[i]);
    }
}

static ME_AVX2_TARGET void vec_asinh_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xasinhf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = asinhf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_atanh_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xatanh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atanh(a[i]);
    }
}

static ME_AVX2_TARGET void vec_atanh_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xatanhf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atanhf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_ceil_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xceil(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = ceil(a[i]);
    }
}

static ME_AVX2_TARGET void vec_ceil_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xceilf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = ceilf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_floor_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xfloor(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = floor(a[i]);
    }
}

static ME_AVX2_TARGET void vec_floor_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xfloorf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = floorf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_round_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xround(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = round(a[i]);
    }
}

static ME_AVX2_TARGET void vec_round_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xroundf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = roundf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_trunc_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xtrunc(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = trunc(a[i]);
    }
}

static ME_AVX2_TARGET void vec_trunc_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xtruncf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = truncf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_pow_avx2(const double* a, const double* b, double* out, int n) {
    if (vec_pow_nonpositive(a, b, out, n)) return;
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xpow(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = pow(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_pow_f32_avx2(const float* a, const float* b, float* out, int n) {
    if (vec_pow_f32_nonpositive(a, b, out, n)) return;
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xpowf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = powf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_exp2_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xexp2_u35(v) : xexp2(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = exp2(a[i]);
    }
}

static ME_AVX2_TARGET void vec_exp2_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xexp2f_u35(v) : xexp2f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = exp2f(a[i]);
    }
}

static ME_AVX2_TARGET void vec_exp10_avx2(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xexp10_u35(v) : xexp10(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = pow(10.0, a[i]);
    }
}

static ME_AVX2_TARGET void vec_exp10_f32_avx2(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xexp10f_u35(v) : xexp10f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = powf(10.0f, a[i]);
    }
}

static ME_AVX2_TARGET void vec_cbrt_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xcbrt_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cbrt(a[i]);
    }
}

static ME_AVX2_TARGET void vec_cbrt_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xcbrtf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cbrtf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_erf_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xerf_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = erf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_erf_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xerff_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = erff(a[i]);
    }
}

static ME_AVX2_TARGET void vec_erfc_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xerfc_u15(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = erfc(a[i]);
    }
}

static ME_AVX2_TARGET void vec_erfc_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xerfcf_u15(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = erfcf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_sinpi_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xsinpi_u05(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sin(me_pi * a[i]);
    }
}

static ME_AVX2_TARGET void vec_sinpi_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xsinpif_u05(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sinf(me_pif * a[i]);
    }
}

static ME_AVX2_TARGET void vec_cospi_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xcospi_u05(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cos(me_pi * a[i]);
    }
}

static ME_AVX2_TARGET void vec_cospi_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xcospif_u05(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cosf(me_pif * a[i]);
    }
}

static ME_AVX2_TARGET void vec_tgamma_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xtgamma_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tgamma(a[i]);
    }
}

static ME_AVX2_TARGET void vec_tgamma_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xtgammaf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tgammaf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_lgamma_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xlgamma_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = lgamma(a[i]);
    }
}

static ME_AVX2_TARGET void vec_lgamma_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xlgammaf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = lgammaf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_rint_avx2(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xrint(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = rint(a[i]);
    }
}

static ME_AVX2_TARGET void vec_rint_f32_avx2(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xrintf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = rintf(a[i]);
    }
}

static ME_AVX2_TARGET void vec_copysign_avx2(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xcopysign(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = copysign(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_copysign_f32_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xcopysignf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = copysignf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fdim_avx2(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xfdim(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fdim(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fdim_f32_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xfdimf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fdimf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fmax_avx2(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xfmax(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmax(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fmax_f32_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xfmaxf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmaxf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fmin_avx2(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xfmin(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmin(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fmin_f32_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xfminf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fminf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fmod_avx2(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xfmod(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmod(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fmod_f32_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xfmodf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmodf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_hypot_avx2(const double* a, const double* b, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = use_u35 ? xhypot_u35(va, vb) : xhypot_u05(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = hypot(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_hypot_f32_avx2(const float* a, const float* b, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = use_u35 ? xhypotf_u35(va, vb) : xhypotf_u05(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = hypotf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_ldexp_avx2(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble vb_int = xtrunc(vb);
        vint q = vrint_vi_vd(vb_int);
        vdouble r = xldexp(va, q);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = ldexp(a[i], (int)b[i]);
    }
}

static ME_AVX2_TARGET void vec_ldexp_f32_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat vb_int = xtruncf(vb);
        vint2 q = vrint_vi2_vf(vb_int);
        vfloat r = xldexpf(va, q);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = ldexpf(a[i], (int)b[i]);
    }
}

static ME_AVX2_TARGET void vec_nextafter_avx2(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xnextafter(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = nextafter(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_nextafter_f32_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xnextafterf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = nextafterf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_remainder_avx2(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xremainder(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = remainder(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_remainder_f32_avx2(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xremainderf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = remainderf(a[i], b[i]);
    }
}

static ME_AVX2_TARGET void vec_fma_avx2(const double* a, const double* b, const double* c, double* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble vc = vloadu_vd_p(c + i);
        vdouble r = xfma(va, vb, vc);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fma(a[i], b[i], c[i]);
    }
}

static ME_AVX2_TARGET void vec_fma_f32_avx2(const float* a, const float* b, const float* c, float* out, int n) {
    int i = 0;
    const int limit = n & ~7;
    for (; i < limit; i += 8) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat vc = vloadu_vf_p(c + i);
        vfloat r = xfmaf(va, vb, vc);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmaf(a[i], b[i], c[i]);
    }
}
#endif

#if ME_ENABLE_SLEEF_SIMD && (defined(__aarch64__) || defined(_M_ARM64))
static void vec_sincos_advsimd(const double* a, double* sin_out, double* cos_out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble2 r = use_u35 ? xsincos(v) : xsincos_u1(v);
        vstoreu_v_p_vd(sin_out + i, vd2getx_vd_vd2(r));
        vstoreu_v_p_vd(cos_out + i, vd2gety_vd_vd2(r));
    }
    for (; i < n; i++) {
        sin_out[i] = sin(a[i]);
        cos_out[i] = cos(a[i]);
    }
}

static void vec_sincos_f32_advsimd(const float* a, float* sin_out, float* cos_out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat2 r = use_u35 ? xsincosf(v) : xsincosf_u1(v);
        vstoreu_v_p_vf(sin_out + i, vf2getx_vf_vf2(r));
        vstoreu_v_p_vf(cos_out + i, vf2gety_vf_vf2(r));
    }
    for (; i < n; i++) {
        sin_out[i] = sinf(a[i]);
        cos_out[i] = cosf(a[i]);
    }
}

static void vec_sin_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xsin(v) : xsin_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sin(a[i]);
    }
}

static void vec_cos_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xcos(v) : xcos_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cos(a[i]);
    }
}

static void vec_sin_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xsinf(v) : xsinf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sinf(a[i]);
    }
}

static void vec_cos_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xcosf(v) : xcosf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cosf(a[i]);
    }
}

static void vec_asin_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xasin(v) : xasin_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = asin(a[i]);
    }
}

static void vec_acos_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xacos(v) : xacos_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = acos(a[i]);
    }
}

static void vec_atan_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xatan(v) : xatan_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atan(a[i]);
    }
}

static void vec_atan2_advsimd(const double* a, const double* b, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble vy = vloadu_vd_p(a + i);
        vdouble vx = vloadu_vd_p(b + i);
        vdouble r = use_u35 ? xatan2(vy, vx) : xatan2_u1(vy, vx);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atan2(a[i], b[i]);
    }
}

static void vec_asin_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xasinf(v) : xasinf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = asinf(a[i]);
    }
}

static void vec_acos_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xacosf(v) : xacosf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = acosf(a[i]);
    }
}

static void vec_atan_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xatanf(v) : xatanf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atanf(a[i]);
    }
}

static void vec_atan2_f32_advsimd(const float* a, const float* b, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat vy = vloadu_vf_p(a + i);
        vfloat vx = vloadu_vf_p(b + i);
        vfloat r = use_u35 ? xatan2f(vy, vx) : xatan2f_u1(vy, vx);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atan2f(a[i], b[i]);
    }
}

static void vec_tan_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xtan(v) : xtan_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tan(a[i]);
    }
}

static void vec_tan_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xtanf(v) : xtanf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tanf(a[i]);
    }
}

static void vec_abs_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xfabs(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fabs(a[i]);
    }
}

static void vec_abs_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xfabsf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fabsf(a[i]);
    }
}

static void vec_exp_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xexp(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = exp(a[i]);
    }
}

static void vec_exp_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xexpf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = expf(a[i]);
    }
}

static void vec_expm1_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xexpm1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = expm1(a[i]);
    }
}

static void vec_expm1_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xexpm1f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = expm1f(a[i]);
    }
}

static void vec_log_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xlog(v) : xlog_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log(a[i]);
    }
}

static void vec_log_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xlogf(v) : xlogf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = logf(a[i]);
    }
}

static void vec_log10_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xlog10(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log10(a[i]);
    }
}

static void vec_log10_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xlog10f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log10f(a[i]);
    }
}

static void vec_log1p_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xlog1p(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log1p(a[i]);
    }
}

static void vec_log1p_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xlog1pf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log1pf(a[i]);
    }
}

static void vec_log2_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xlog2(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log2(a[i]);
    }
}

static void vec_log2_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xlog2f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = log2f(a[i]);
    }
}

static void vec_sqrt_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xsqrt(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sqrt(a[i]);
    }
}

static void vec_sqrt_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xsqrtf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sqrtf(a[i]);
    }
}

static void vec_sinh_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xsinh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sinh(a[i]);
    }
}

static void vec_sinh_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xsinhf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sinhf(a[i]);
    }
}

static void vec_cosh_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xcosh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cosh(a[i]);
    }
}

static void vec_cosh_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xcoshf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = coshf(a[i]);
    }
}

static void vec_tanh_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xtanh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tanh(a[i]);
    }
}

static void vec_tanh_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xtanhf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tanhf(a[i]);
    }
}

static void vec_acosh_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xacosh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = acosh(a[i]);
    }
}

static void vec_acosh_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xacoshf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = acoshf(a[i]);
    }
}

static void vec_asinh_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xasinh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = asinh(a[i]);
    }
}

static void vec_asinh_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xasinhf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = asinhf(a[i]);
    }
}

static void vec_atanh_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xatanh(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atanh(a[i]);
    }
}

static void vec_atanh_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xatanhf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = atanhf(a[i]);
    }
}

static void vec_ceil_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xceil(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = ceil(a[i]);
    }
}

static void vec_ceil_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xceilf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = ceilf(a[i]);
    }
}

static void vec_floor_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xfloor(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = floor(a[i]);
    }
}

static void vec_floor_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xfloorf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = floorf(a[i]);
    }
}

static void vec_round_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xround(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = round(a[i]);
    }
}

static void vec_round_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xroundf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = roundf(a[i]);
    }
}

static void vec_trunc_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xtrunc(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = trunc(a[i]);
    }
}

static void vec_trunc_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xtruncf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = truncf(a[i]);
    }
}

static void vec_pow_advsimd(const double* a, const double* b, double* out, int n) {
    if (vec_pow_nonpositive(a, b, out, n)) return;
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xpow(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = pow(a[i], b[i]);
    }
}

static void vec_pow_f32_advsimd(const float* a, const float* b, float* out, int n) {
    if (vec_pow_f32_nonpositive(a, b, out, n)) return;
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xpowf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = powf(a[i], b[i]);
    }
}

static void vec_exp2_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xexp2_u35(v) : xexp2(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = exp2(a[i]);
    }
}

static void vec_exp2_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xexp2f_u35(v) : xexp2f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = exp2f(a[i]);
    }
}

static void vec_exp10_advsimd(const double* a, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = use_u35 ? xexp10_u35(v) : xexp10(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = pow(10.0, a[i]);
    }
}

static void vec_exp10_f32_advsimd(const float* a, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = use_u35 ? xexp10f_u35(v) : xexp10f(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = powf(10.0f, a[i]);
    }
}

static void vec_cbrt_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xcbrt_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cbrt(a[i]);
    }
}

static void vec_cbrt_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xcbrtf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cbrtf(a[i]);
    }
}

static void vec_erf_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xerf_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = erf(a[i]);
    }
}

static void vec_erf_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xerff_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = erff(a[i]);
    }
}

static void vec_erfc_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xerfc_u15(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = erfc(a[i]);
    }
}

static void vec_erfc_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xerfcf_u15(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = erfcf(a[i]);
    }
}

static void vec_sinpi_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xsinpi_u05(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sin(me_pi * a[i]);
    }
}

static void vec_sinpi_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xsinpif_u05(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = sinf(me_pif * a[i]);
    }
}

static void vec_cospi_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xcospi_u05(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cos(me_pi * a[i]);
    }
}

static void vec_cospi_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xcospif_u05(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = cosf(me_pif * a[i]);
    }
}

static void vec_tgamma_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xtgamma_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tgamma(a[i]);
    }
}

static void vec_tgamma_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xtgammaf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = tgammaf(a[i]);
    }
}

static void vec_lgamma_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xlgamma_u1(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = lgamma(a[i]);
    }
}

static void vec_lgamma_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xlgammaf_u1(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = lgammaf(a[i]);
    }
}

static void vec_rint_advsimd(const double* a, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble v = vloadu_vd_p(a + i);
        vdouble r = xrint(v);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = rint(a[i]);
    }
}

static void vec_rint_f32_advsimd(const float* a, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat v = vloadu_vf_p(a + i);
        vfloat r = xrintf(v);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = rintf(a[i]);
    }
}

static void vec_copysign_advsimd(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xcopysign(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = copysign(a[i], b[i]);
    }
}

static void vec_copysign_f32_advsimd(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xcopysignf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = copysignf(a[i], b[i]);
    }
}

static void vec_fdim_advsimd(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xfdim(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fdim(a[i], b[i]);
    }
}

static void vec_fdim_f32_advsimd(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xfdimf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fdimf(a[i], b[i]);
    }
}

static void vec_fmax_advsimd(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xfmax(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmax(a[i], b[i]);
    }
}

static void vec_fmax_f32_advsimd(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xfmaxf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmaxf(a[i], b[i]);
    }
}

static void vec_fmin_advsimd(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xfmin(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmin(a[i], b[i]);
    }
}

static void vec_fmin_f32_advsimd(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xfminf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fminf(a[i], b[i]);
    }
}

static void vec_fmod_advsimd(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xfmod(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmod(a[i], b[i]);
    }
}

static void vec_fmod_f32_advsimd(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xfmodf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmodf(a[i], b[i]);
    }
}

static void vec_hypot_advsimd(const double* a, const double* b, double* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = use_u35 ? xhypot_u35(va, vb) : xhypot_u05(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = hypot(a[i], b[i]);
    }
}

static void vec_hypot_f32_advsimd(const float* a, const float* b, float* out, int n) {
    const int use_u35 = me_simd_use_u35_active();
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = use_u35 ? xhypotf_u35(va, vb) : xhypotf_u05(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = hypotf(a[i], b[i]);
    }
}

static void vec_ldexp_advsimd(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble vb_int = xtrunc(vb);
        vint q = vrint_vi_vd(vb_int);
        vdouble r = xldexp(va, q);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = ldexp(a[i], (int)b[i]);
    }
}

static void vec_ldexp_f32_advsimd(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat vb_int = xtruncf(vb);
        vint2 q = vrint_vi2_vf(vb_int);
        vfloat r = xldexpf(va, q);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = ldexpf(a[i], (int)b[i]);
    }
}

static void vec_nextafter_advsimd(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xnextafter(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = nextafter(a[i], b[i]);
    }
}

static void vec_nextafter_f32_advsimd(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xnextafterf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = nextafterf(a[i], b[i]);
    }
}

static void vec_remainder_advsimd(const double* a, const double* b, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble r = xremainder(va, vb);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = remainder(a[i], b[i]);
    }
}

static void vec_remainder_f32_advsimd(const float* a, const float* b, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat r = xremainderf(va, vb);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = remainderf(a[i], b[i]);
    }
}

static void vec_fma_advsimd(const double* a, const double* b, const double* c, double* out, int n) {
    int i = 0;
    const int limit = n & ~1;
    for (; i < limit; i += 2) {
        vdouble va = vloadu_vd_p(a + i);
        vdouble vb = vloadu_vd_p(b + i);
        vdouble vc = vloadu_vd_p(c + i);
        vdouble r = xfma(va, vb, vc);
        vstoreu_v_p_vd(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fma(a[i], b[i], c[i]);
    }
}

static void vec_fma_f32_advsimd(const float* a, const float* b, const float* c, float* out, int n) {
    int i = 0;
    const int limit = n & ~3;
    for (; i < limit; i += 4) {
        vfloat va = vloadu_vf_p(a + i);
        vfloat vb = vloadu_vf_p(b + i);
        vfloat vc = vloadu_vf_p(c + i);
        vfloat r = xfmaf(va, vb, vc);
        vstoreu_v_p_vf(out + i, r);
    }
    for (; i < n; i++) {
        out[i] = fmaf(a[i], b[i], c[i]);
    }
}
#endif

static me_vec_unary_f64 vec_sin_impl = vec_sin_scalar;
static me_vec_unary_f64 vec_cos_impl = vec_cos_scalar;
static me_vec_unary_f64 vec_tan_impl = vec_tan_scalar;
static me_vec_unary_f64 vec_asin_impl = vec_asin_scalar;
static me_vec_unary_f64 vec_acos_impl = vec_acos_scalar;
static me_vec_unary_f64 vec_atan_impl = vec_atan_scalar;
static me_vec_binary_f64 vec_atan2_impl = vec_atan2_scalar;
static me_vec_unary_f64 vec_abs_impl = vec_abs_scalar;
static me_vec_unary_f64 vec_exp_impl = vec_exp_scalar;
static me_vec_unary_f64 vec_expm1_impl = vec_expm1_scalar;
static me_vec_unary_f64 vec_log_impl = vec_log_scalar;
static me_vec_unary_f64 vec_log10_impl = vec_log10_scalar;
static me_vec_unary_f64 vec_log1p_impl = vec_log1p_scalar;
static me_vec_unary_f64 vec_log2_impl = vec_log2_scalar;
static me_vec_unary_f64 vec_sqrt_impl = vec_sqrt_scalar;
static me_vec_unary_f64 vec_sinh_impl = vec_sinh_scalar;
static me_vec_unary_f64 vec_cosh_impl = vec_cosh_scalar;
static me_vec_unary_f64 vec_tanh_impl = vec_tanh_scalar;
static me_vec_unary_f64 vec_acosh_impl = vec_acosh_scalar;
static me_vec_unary_f64 vec_asinh_impl = vec_asinh_scalar;
static me_vec_unary_f64 vec_atanh_impl = vec_atanh_scalar;
static me_vec_unary_f64 vec_ceil_impl = vec_ceil_scalar;
static me_vec_unary_f64 vec_floor_impl = vec_floor_scalar;
static me_vec_unary_f64 vec_round_impl = vec_round_scalar;
static me_vec_unary_f64 vec_trunc_impl = vec_trunc_scalar;
static me_vec_unary_f64 vec_exp2_impl = vec_exp2_scalar;
static me_vec_unary_f64 vec_exp10_impl = vec_exp10_scalar;
static me_vec_unary_f64 vec_cbrt_impl = vec_cbrt_scalar;
static me_vec_unary_f64 vec_erf_impl = vec_erf_scalar;
static me_vec_unary_f64 vec_erfc_impl = vec_erfc_scalar;
static me_vec_unary_f64 vec_sinpi_impl = vec_sinpi_scalar;
static me_vec_unary_f64 vec_cospi_impl = vec_cospi_scalar;
static me_vec_unary_f64 vec_tgamma_impl = vec_tgamma_scalar;
static me_vec_unary_f64 vec_lgamma_impl = vec_lgamma_scalar;
static me_vec_unary_f64 vec_rint_impl = vec_rint_scalar;
static me_vec_binary_f64 vec_pow_impl = vec_pow_scalar;
static me_vec_binary_f64 vec_copysign_impl = vec_copysign_scalar;
static me_vec_binary_f64 vec_fdim_impl = vec_fdim_scalar;
static me_vec_binary_f64 vec_fmax_impl = vec_fmax_scalar;
static me_vec_binary_f64 vec_fmin_impl = vec_fmin_scalar;
static me_vec_binary_f64 vec_fmod_impl = vec_fmod_scalar;
static me_vec_binary_f64 vec_hypot_impl = vec_hypot_scalar;
static me_vec_binary_f64 vec_ldexp_impl = vec_ldexp_scalar;
static me_vec_binary_f64 vec_nextafter_impl = vec_nextafter_scalar;
static me_vec_binary_f64 vec_remainder_impl = vec_remainder_scalar;
static me_vec_ternary_f64 vec_fma_impl = vec_fma_scalar;
static me_vec_unary_f32 vec_sin_f32_impl = vec_sin_f32_scalar;
static me_vec_unary_f32 vec_cos_f32_impl = vec_cos_f32_scalar;
static me_vec_unary_f32 vec_tan_f32_impl = vec_tan_f32_scalar;
static me_vec_unary_f32 vec_asin_f32_impl = vec_asin_f32_scalar;
static me_vec_unary_f32 vec_acos_f32_impl = vec_acos_f32_scalar;
static me_vec_unary_f32 vec_atan_f32_impl = vec_atan_f32_scalar;
static me_vec_binary_f32 vec_atan2_f32_impl = vec_atan2_f32_scalar;
static me_vec_unary_f32 vec_abs_f32_impl = vec_abs_f32_scalar;
static me_vec_unary_f32 vec_exp_f32_impl = vec_exp_f32_scalar;
static me_vec_unary_f32 vec_expm1_f32_impl = vec_expm1_f32_scalar;
static me_vec_unary_f32 vec_log_f32_impl = vec_log_f32_scalar;
static me_vec_unary_f32 vec_log10_f32_impl = vec_log10_f32_scalar;
static me_vec_unary_f32 vec_log1p_f32_impl = vec_log1p_f32_scalar;
static me_vec_unary_f32 vec_log2_f32_impl = vec_log2_f32_scalar;
static me_vec_unary_f32 vec_sqrt_f32_impl = vec_sqrt_f32_scalar;
static me_vec_unary_f32 vec_sinh_f32_impl = vec_sinh_f32_scalar;
static me_vec_unary_f32 vec_cosh_f32_impl = vec_cosh_f32_scalar;
static me_vec_unary_f32 vec_tanh_f32_impl = vec_tanh_f32_scalar;
static me_vec_unary_f32 vec_acosh_f32_impl = vec_acosh_f32_scalar;
static me_vec_unary_f32 vec_asinh_f32_impl = vec_asinh_f32_scalar;
static me_vec_unary_f32 vec_atanh_f32_impl = vec_atanh_f32_scalar;
static me_vec_unary_f32 vec_ceil_f32_impl = vec_ceil_f32_scalar;
static me_vec_unary_f32 vec_floor_f32_impl = vec_floor_f32_scalar;
static me_vec_unary_f32 vec_round_f32_impl = vec_round_f32_scalar;
static me_vec_unary_f32 vec_trunc_f32_impl = vec_trunc_f32_scalar;
static me_vec_unary_f32 vec_exp2_f32_impl = vec_exp2_f32_scalar;
static me_vec_unary_f32 vec_exp10_f32_impl = vec_exp10_f32_scalar;
static me_vec_unary_f32 vec_cbrt_f32_impl = vec_cbrt_f32_scalar;
static me_vec_unary_f32 vec_erf_f32_impl = vec_erf_f32_scalar;
static me_vec_unary_f32 vec_erfc_f32_impl = vec_erfc_f32_scalar;
static me_vec_unary_f32 vec_sinpi_f32_impl = vec_sinpi_f32_scalar;
static me_vec_unary_f32 vec_cospi_f32_impl = vec_cospi_f32_scalar;
static me_vec_unary_f32 vec_tgamma_f32_impl = vec_tgamma_f32_scalar;
static me_vec_unary_f32 vec_lgamma_f32_impl = vec_lgamma_f32_scalar;
static me_vec_unary_f32 vec_rint_f32_impl = vec_rint_f32_scalar;
static me_vec_binary_f32 vec_pow_f32_impl = vec_pow_f32_scalar;
static me_vec_binary_f32 vec_copysign_f32_impl = vec_copysign_f32_scalar;
static me_vec_binary_f32 vec_fdim_f32_impl = vec_fdim_f32_scalar;
static me_vec_binary_f32 vec_fmax_f32_impl = vec_fmax_f32_scalar;
static me_vec_binary_f32 vec_fmin_f32_impl = vec_fmin_f32_scalar;
static me_vec_binary_f32 vec_fmod_f32_impl = vec_fmod_f32_scalar;
static me_vec_binary_f32 vec_hypot_f32_impl = vec_hypot_f32_scalar;
static me_vec_binary_f32 vec_ldexp_f32_impl = vec_ldexp_f32_scalar;
static me_vec_binary_f32 vec_nextafter_f32_impl = vec_nextafter_f32_scalar;
static me_vec_binary_f32 vec_remainder_f32_impl = vec_remainder_f32_scalar;
static me_vec_ternary_f32 vec_fma_f32_impl = vec_fma_f32_scalar;
static me_vec_sincos_f64 vec_sincos_impl = vec_sincos_scalar;
static me_vec_sincos_f32 vec_sincos_f32_impl = vec_sincos_f32_scalar;
static int me_simd_initialized = 0;
static int me_simd_enabled = 1;
static const char *me_simd_backend = "scalar";

static inline int me_simd_load_initialized(void) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&me_simd_initialized, __ATOMIC_ACQUIRE);
#else
    ME_SIMD_INIT_LOCK();
    int value = me_simd_initialized;
    ME_SIMD_INIT_UNLOCK();
    return value;
#endif
}

static inline void me_simd_store_initialized(int value) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(&me_simd_initialized, value, __ATOMIC_RELEASE);
#else
    me_simd_initialized = value;
#endif
}

static void me_set_scalar_backend(void) {
    vec_sin_impl = vec_sin_scalar;
    vec_cos_impl = vec_cos_scalar;
    vec_tan_impl = vec_tan_scalar;
    vec_asin_impl = vec_asin_scalar;
    vec_acos_impl = vec_acos_scalar;
    vec_atan_impl = vec_atan_scalar;
    vec_atan2_impl = vec_atan2_scalar;
    vec_abs_impl = vec_abs_scalar;
    vec_exp_impl = vec_exp_scalar;
    vec_expm1_impl = vec_expm1_scalar;
    vec_log_impl = vec_log_scalar;
    vec_log10_impl = vec_log10_scalar;
    vec_log1p_impl = vec_log1p_scalar;
    vec_log2_impl = vec_log2_scalar;
    vec_sqrt_impl = vec_sqrt_scalar;
    vec_sinh_impl = vec_sinh_scalar;
    vec_cosh_impl = vec_cosh_scalar;
    vec_tanh_impl = vec_tanh_scalar;
    vec_acosh_impl = vec_acosh_scalar;
    vec_asinh_impl = vec_asinh_scalar;
    vec_atanh_impl = vec_atanh_scalar;
    vec_ceil_impl = vec_ceil_scalar;
    vec_floor_impl = vec_floor_scalar;
    vec_round_impl = vec_round_scalar;
    vec_trunc_impl = vec_trunc_scalar;
    vec_exp2_impl = vec_exp2_scalar;
    vec_exp10_impl = vec_exp10_scalar;
    vec_cbrt_impl = vec_cbrt_scalar;
    vec_erf_impl = vec_erf_scalar;
    vec_erfc_impl = vec_erfc_scalar;
    vec_sinpi_impl = vec_sinpi_scalar;
    vec_cospi_impl = vec_cospi_scalar;
    vec_tgamma_impl = vec_tgamma_scalar;
    vec_lgamma_impl = vec_lgamma_scalar;
    vec_rint_impl = vec_rint_scalar;
    vec_pow_impl = vec_pow_scalar;
    vec_copysign_impl = vec_copysign_scalar;
    vec_fdim_impl = vec_fdim_scalar;
    vec_fmax_impl = vec_fmax_scalar;
    vec_fmin_impl = vec_fmin_scalar;
    vec_fmod_impl = vec_fmod_scalar;
    vec_hypot_impl = vec_hypot_scalar;
    vec_ldexp_impl = vec_ldexp_scalar;
    vec_nextafter_impl = vec_nextafter_scalar;
    vec_remainder_impl = vec_remainder_scalar;
    vec_fma_impl = vec_fma_scalar;
    vec_sin_f32_impl = vec_sin_f32_scalar;
    vec_cos_f32_impl = vec_cos_f32_scalar;
    vec_tan_f32_impl = vec_tan_f32_scalar;
    vec_asin_f32_impl = vec_asin_f32_scalar;
    vec_acos_f32_impl = vec_acos_f32_scalar;
    vec_atan_f32_impl = vec_atan_f32_scalar;
    vec_atan2_f32_impl = vec_atan2_f32_scalar;
    vec_abs_f32_impl = vec_abs_f32_scalar;
    vec_exp_f32_impl = vec_exp_f32_scalar;
    vec_expm1_f32_impl = vec_expm1_f32_scalar;
    vec_log_f32_impl = vec_log_f32_scalar;
    vec_log10_f32_impl = vec_log10_f32_scalar;
    vec_log1p_f32_impl = vec_log1p_f32_scalar;
    vec_log2_f32_impl = vec_log2_f32_scalar;
    vec_sqrt_f32_impl = vec_sqrt_f32_scalar;
    vec_sinh_f32_impl = vec_sinh_f32_scalar;
    vec_cosh_f32_impl = vec_cosh_f32_scalar;
    vec_tanh_f32_impl = vec_tanh_f32_scalar;
    vec_acosh_f32_impl = vec_acosh_f32_scalar;
    vec_asinh_f32_impl = vec_asinh_f32_scalar;
    vec_atanh_f32_impl = vec_atanh_f32_scalar;
    vec_ceil_f32_impl = vec_ceil_f32_scalar;
    vec_floor_f32_impl = vec_floor_f32_scalar;
    vec_round_f32_impl = vec_round_f32_scalar;
    vec_trunc_f32_impl = vec_trunc_f32_scalar;
    vec_exp2_f32_impl = vec_exp2_f32_scalar;
    vec_exp10_f32_impl = vec_exp10_f32_scalar;
    vec_cbrt_f32_impl = vec_cbrt_f32_scalar;
    vec_erf_f32_impl = vec_erf_f32_scalar;
    vec_erfc_f32_impl = vec_erfc_f32_scalar;
    vec_sinpi_f32_impl = vec_sinpi_f32_scalar;
    vec_cospi_f32_impl = vec_cospi_f32_scalar;
    vec_tgamma_f32_impl = vec_tgamma_f32_scalar;
    vec_lgamma_f32_impl = vec_lgamma_f32_scalar;
    vec_rint_f32_impl = vec_rint_f32_scalar;
    vec_pow_f32_impl = vec_pow_f32_scalar;
    vec_copysign_f32_impl = vec_copysign_f32_scalar;
    vec_fdim_f32_impl = vec_fdim_f32_scalar;
    vec_fmax_f32_impl = vec_fmax_f32_scalar;
    vec_fmin_f32_impl = vec_fmin_f32_scalar;
    vec_fmod_f32_impl = vec_fmod_f32_scalar;
    vec_hypot_f32_impl = vec_hypot_f32_scalar;
    vec_ldexp_f32_impl = vec_ldexp_f32_scalar;
    vec_nextafter_f32_impl = vec_nextafter_f32_scalar;
    vec_remainder_f32_impl = vec_remainder_f32_scalar;
    vec_fma_f32_impl = vec_fma_f32_scalar;
    vec_sincos_impl = vec_sincos_scalar;
    vec_sincos_f32_impl = vec_sincos_f32_scalar;
}

#if ME_USE_ACCELERATE && defined(__APPLE__)
static void me_set_accelerate_backend(void) {
    me_set_scalar_backend();
    vec_sin_impl = vec_sin_accelerate;
    vec_cos_impl = vec_cos_accelerate;
    vec_tan_impl = vec_tan_accelerate;
    vec_asin_impl = vec_asin_accelerate;
    vec_acos_impl = vec_acos_accelerate;
    vec_atan_impl = vec_atan_accelerate;
    vec_atan2_impl = vec_atan2_accelerate;
    vec_abs_impl = vec_abs_accelerate;
    vec_exp_impl = vec_exp_accelerate;
    vec_expm1_impl = vec_expm1_accelerate;
    vec_log_impl = vec_log_accelerate;
    vec_log10_impl = vec_log10_accelerate;
    vec_log1p_impl = vec_log1p_accelerate;
    vec_log2_impl = vec_log2_accelerate;
    vec_sqrt_impl = vec_sqrt_accelerate;
    vec_sinh_impl = vec_sinh_accelerate;
    vec_cosh_impl = vec_cosh_accelerate;
    vec_tanh_impl = vec_tanh_accelerate;
    vec_acosh_impl = vec_acosh_accelerate;
    vec_asinh_impl = vec_asinh_accelerate;
    vec_atanh_impl = vec_atanh_accelerate;
    vec_ceil_impl = vec_ceil_accelerate;
    vec_floor_impl = vec_floor_accelerate;
    vec_cbrt_impl = vec_cbrt_accelerate;
    vec_sinpi_impl = vec_sinpi_accelerate;
    vec_cospi_impl = vec_cospi_accelerate;
    vec_pow_impl = vec_pow_accelerate;
    vec_copysign_impl = vec_copysign_accelerate;
    vec_fmod_impl = vec_fmod_accelerate;
    vec_nextafter_impl = vec_nextafter_accelerate;
    vec_remainder_impl = vec_remainder_accelerate;
    vec_sin_f32_impl = vec_sin_f32_accelerate;
    vec_cos_f32_impl = vec_cos_f32_accelerate;
    vec_tan_f32_impl = vec_tan_f32_accelerate;
    vec_asin_f32_impl = vec_asin_f32_accelerate;
    vec_acos_f32_impl = vec_acos_f32_accelerate;
    vec_atan_f32_impl = vec_atan_f32_accelerate;
    vec_atan2_f32_impl = vec_atan2_f32_accelerate;
    vec_abs_f32_impl = vec_abs_f32_accelerate;
    vec_exp_f32_impl = vec_exp_f32_accelerate;
    vec_expm1_f32_impl = vec_expm1_f32_accelerate;
    vec_log_f32_impl = vec_log_f32_accelerate;
    vec_log10_f32_impl = vec_log10_f32_accelerate;
    vec_log1p_f32_impl = vec_log1p_f32_accelerate;
    vec_log2_f32_impl = vec_log2_f32_accelerate;
    vec_sqrt_f32_impl = vec_sqrt_f32_accelerate;
    vec_sinh_f32_impl = vec_sinh_f32_accelerate;
    vec_cosh_f32_impl = vec_cosh_f32_accelerate;
    vec_tanh_f32_impl = vec_tanh_f32_accelerate;
    vec_acosh_f32_impl = vec_acosh_f32_accelerate;
    vec_asinh_f32_impl = vec_asinh_f32_accelerate;
    vec_atanh_f32_impl = vec_atanh_f32_accelerate;
    vec_ceil_f32_impl = vec_ceil_f32_accelerate;
    vec_floor_f32_impl = vec_floor_f32_accelerate;
    vec_cbrt_f32_impl = vec_cbrt_f32_accelerate;
    vec_sinpi_f32_impl = vec_sinpi_f32_accelerate;
    vec_cospi_f32_impl = vec_cospi_f32_accelerate;
    vec_pow_f32_impl = vec_pow_f32_accelerate;
    vec_copysign_f32_impl = vec_copysign_f32_accelerate;
    vec_fmod_f32_impl = vec_fmod_f32_accelerate;
    vec_nextafter_f32_impl = vec_nextafter_f32_accelerate;
    vec_remainder_f32_impl = vec_remainder_f32_accelerate;
    vec_sincos_impl = vec_sincos_accelerate;
    vec_sincos_f32_impl = vec_sincos_f32_accelerate;
}
#endif

static void me_init_simd_backend_preference(void) {
    const char *value;

    if (me_simd_backend_preference_initialized) {
        return;
    }
    me_simd_backend_preference_initialized = 1;
    value = getenv("ME_SIMD_MATH_BACKEND");
    if (!value || !value[0]) {
        return;
    }
    if (strcmp(value, "auto") == 0 || strcmp(value, "system") == 0) {
        me_simd_backend_preference = ME_SIMD_BACKEND_SYSTEM;
    } else if (strcmp(value, "sleef") == 0) {
        me_simd_backend_preference = ME_SIMD_BACKEND_SLEEF;
    } else if (strcmp(value, "accelerate") == 0) {
        me_simd_backend_preference = ME_SIMD_BACKEND_ACCELERATE;
    } else if (strcmp(value, "scalar") == 0) {
        me_simd_backend_preference = ME_SIMD_BACKEND_SCALAR;
    } else {
        me_simd_backend_preference = ME_SIMD_BACKEND_SYSTEM;
    }
}

static void me_dsl_trace_simd_init(int use_u35) {
    dsl_tracef("simd init: backend=%s sleef=%s simd=%s ulp=%s",
               me_simd_backend,
#if ME_USE_SLEEF
               "on",
#else
               "off",
#endif
#if ME_ENABLE_SLEEF_SIMD
               "on",
#else
               "off",
#endif
               use_u35 ? "u35" : "u10");
}

void me_sincos_eval_start(void) {
    me_eval_cookie++;
}

void vec_sin_cached(const double* a, double* out, int n) {
    if (!a || !out || n <= 0) {
        return;
    }
    if (me_simd_force_scalar) {
        vec_sin_scalar(a, out, n);
        return;
    }
    me_init_simd();
    me_sincos_thread_cache *owner = me_sincos_cache_get();
    if (!owner) {
        vec_sin_scalar(a, out, n);
        return;
    }
    me_sincos_cache_f64 *cache = &owner->dp;
    if (cache->cookie != me_eval_cookie || cache->key != a || cache->nitems != n) {
        if (cache->cap < n) {
            int new_cap = n;
            double *sin_buf = malloc((size_t)new_cap * sizeof(double));
            double *cos_buf = malloc((size_t)new_cap * sizeof(double));
            if (!sin_buf || !cos_buf) {
                free(sin_buf);
                free(cos_buf);
                vec_sin_scalar(a, out, n);
                return;
            }
            free(cache->sin_buf);
            free(cache->cos_buf);
            cache->sin_buf = sin_buf;
            cache->cos_buf = cos_buf;
            cache->cap = new_cap;
        }
        vec_sincos_impl(a, cache->sin_buf, cache->cos_buf, n);
        cache->cookie = me_eval_cookie;
        cache->key = a;
        cache->nitems = n;
    }
    memcpy(out, cache->sin_buf, (size_t)n * sizeof(double));
}

void vec_cos_cached(const double* a, double* out, int n) {
    if (!a || !out || n <= 0) {
        return;
    }
    if (me_simd_force_scalar) {
        vec_cos_scalar(a, out, n);
        return;
    }
    me_init_simd();
    me_sincos_thread_cache *owner = me_sincos_cache_get();
    if (!owner) {
        vec_cos_scalar(a, out, n);
        return;
    }
    me_sincos_cache_f64 *cache = &owner->dp;
    if (cache->cookie != me_eval_cookie || cache->key != a || cache->nitems != n) {
        if (cache->cap < n) {
            int new_cap = n;
            double *sin_buf = malloc((size_t)new_cap * sizeof(double));
            double *cos_buf = malloc((size_t)new_cap * sizeof(double));
            if (!sin_buf || !cos_buf) {
                free(sin_buf);
                free(cos_buf);
                vec_cos_scalar(a, out, n);
                return;
            }
            free(cache->sin_buf);
            free(cache->cos_buf);
            cache->sin_buf = sin_buf;
            cache->cos_buf = cos_buf;
            cache->cap = new_cap;
        }
        vec_sincos_impl(a, cache->sin_buf, cache->cos_buf, n);
        cache->cookie = me_eval_cookie;
        cache->key = a;
        cache->nitems = n;
    }
    memcpy(out, cache->cos_buf, (size_t)n * sizeof(double));
}

void vec_sin_f32_cached(const float* a, float* out, int n) {
    if (!a || !out || n <= 0) {
        return;
    }
    if (me_simd_force_scalar) {
        vec_sin_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    me_sincos_thread_cache *owner = me_sincos_cache_get();
    if (!owner) {
        vec_sin_f32_scalar(a, out, n);
        return;
    }
    me_sincos_cache_f32 *cache = &owner->sp;
    if (cache->cookie != me_eval_cookie || cache->key != a || cache->nitems != n) {
        if (cache->cap < n) {
            int new_cap = n;
            float *sin_buf = malloc((size_t)new_cap * sizeof(float));
            float *cos_buf = malloc((size_t)new_cap * sizeof(float));
            if (!sin_buf || !cos_buf) {
                free(sin_buf);
                free(cos_buf);
                vec_sin_f32_scalar(a, out, n);
                return;
            }
            free(cache->sin_buf);
            free(cache->cos_buf);
            cache->sin_buf = sin_buf;
            cache->cos_buf = cos_buf;
            cache->cap = new_cap;
        }
        vec_sincos_f32_impl(a, cache->sin_buf, cache->cos_buf, n);
        cache->cookie = me_eval_cookie;
        cache->key = a;
        cache->nitems = n;
    }
    memcpy(out, cache->sin_buf, (size_t)n * sizeof(float));
}

void vec_cos_f32_cached(const float* a, float* out, int n) {
    if (!a || !out || n <= 0) {
        return;
    }
    if (me_simd_force_scalar) {
        vec_cos_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    me_sincos_thread_cache *owner = me_sincos_cache_get();
    if (!owner) {
        vec_cos_f32_scalar(a, out, n);
        return;
    }
    me_sincos_cache_f32 *cache = &owner->sp;
    if (cache->cookie != me_eval_cookie || cache->key != a || cache->nitems != n) {
        if (cache->cap < n) {
            int new_cap = n;
            float *sin_buf = malloc((size_t)new_cap * sizeof(float));
            float *cos_buf = malloc((size_t)new_cap * sizeof(float));
            if (!sin_buf || !cos_buf) {
                free(sin_buf);
                free(cos_buf);
                vec_cos_f32_scalar(a, out, n);
                return;
            }
            free(cache->sin_buf);
            free(cache->cos_buf);
            cache->sin_buf = sin_buf;
            cache->cos_buf = cos_buf;
            cache->cap = new_cap;
        }
        vec_sincos_f32_impl(a, cache->sin_buf, cache->cos_buf, n);
        cache->cookie = me_eval_cookie;
        cache->key = a;
        cache->nitems = n;
    }
    memcpy(out, cache->cos_buf, (size_t)n * sizeof(float));
}

#if ME_ENABLE_SLEEF_SIMD && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
static int me_cpu_supports_avx2(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, 1, 0);
    const int osxsave = (info[2] & (1 << 27)) != 0;
    const int avx = (info[2] & (1 << 28)) != 0;
    const int fma = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) {
        return 0;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6) != 0x6) {
        return 0;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __asm__ __volatile__("cpuid"
                         : "=a"(a), "=b"(b), "=c"(c), "=d"(d)
                         : "a"(1), "c"(0));
    const int osxsave = (c & (1u << 27)) != 0;
    const int avx = (c & (1u << 28)) != 0;
    const int fma = (c & (1u << 12)) != 0;
    if (!osxsave || !avx || !fma) {
        return 0;
    }
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv"
                         : "=a"(xcr0_lo), "=d"(xcr0_hi)
                         : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) {
        return 0;
    }
    __asm__ __volatile__("cpuid"
                         : "=a"(a), "=b"(b), "=c"(c), "=d"(d)
                         : "a"(7), "c"(0));
    return (b & (1u << 5)) != 0;
#else
    return 0;
#endif
#else
    return 0;
#endif
}
#endif

#if ME_ENABLE_SLEEF_SIMD && (defined(__aarch64__) || defined(_M_ARM64))
static int me_cpu_supports_advsimd(void) {
    return 1;
}
#endif

static void me_init_simd_locked(int use_u35) {
    me_init_simd_backend_preference();

    if (!me_simd_enabled || me_simd_backend_preference == ME_SIMD_BACKEND_SCALAR) {
        me_set_scalar_backend();
        me_simd_backend = "scalar";
        return;
    }

    if (me_simd_backend_preference == ME_SIMD_BACKEND_ACCELERATE) {
#if ME_USE_ACCELERATE && defined(__APPLE__)
        me_set_accelerate_backend();
        me_simd_backend = "accelerate";
        return;
#else
        me_set_scalar_backend();
        me_simd_backend = "scalar";
        return;
#endif
    }

    /* Use SLEEF SIMD kernels when the CPU supports them. */
#if ME_ENABLE_SLEEF_SIMD && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
    if (me_simd_backend_preference == ME_SIMD_BACKEND_SLEEF &&
        me_cpu_supports_avx2()) {
        vec_sin_impl = vec_sin_avx2;
        vec_cos_impl = vec_cos_avx2;
        vec_tan_impl = vec_tan_avx2;
        vec_asin_impl = vec_asin_avx2;
        vec_acos_impl = vec_acos_avx2;
        vec_atan_impl = vec_atan_avx2;
        vec_atan2_impl = vec_atan2_avx2;
        vec_abs_impl = vec_abs_avx2;
        vec_exp_impl = vec_exp_avx2;
        vec_expm1_impl = vec_expm1_avx2;
        vec_log_impl = vec_log_avx2;
        vec_log10_impl = vec_log10_avx2;
        vec_log1p_impl = vec_log1p_avx2;
        vec_log2_impl = vec_log2_avx2;
        vec_sqrt_impl = vec_sqrt_avx2;
        vec_sinh_impl = vec_sinh_avx2;
        vec_cosh_impl = vec_cosh_avx2;
        vec_tanh_impl = vec_tanh_avx2;
        vec_acosh_impl = vec_acosh_avx2;
        vec_asinh_impl = vec_asinh_avx2;
        vec_atanh_impl = vec_atanh_avx2;
        vec_ceil_impl = vec_ceil_avx2;
        vec_floor_impl = vec_floor_avx2;
        vec_round_impl = vec_round_avx2;
        vec_trunc_impl = vec_trunc_avx2;
        vec_exp2_impl = vec_exp2_avx2;
        vec_exp10_impl = vec_exp10_avx2;
        vec_cbrt_impl = vec_cbrt_avx2;
        vec_erf_impl = vec_erf_avx2;
        vec_erfc_impl = vec_erfc_avx2;
        vec_sinpi_impl = vec_sinpi_avx2;
        vec_cospi_impl = vec_cospi_avx2;
        vec_tgamma_impl = vec_tgamma_avx2;
        vec_lgamma_impl = vec_lgamma_avx2;
        vec_rint_impl = vec_rint_avx2;
        vec_pow_impl = vec_pow_avx2;
        vec_copysign_impl = vec_copysign_avx2;
        vec_fdim_impl = vec_fdim_avx2;
        vec_fmax_impl = vec_fmax_avx2;
        vec_fmin_impl = vec_fmin_avx2;
        vec_fmod_impl = vec_fmod_avx2;
        vec_hypot_impl = vec_hypot_avx2;
        vec_ldexp_impl = vec_ldexp_avx2;
        vec_nextafter_impl = vec_nextafter_avx2;
#ifdef _WIN32
        /* Windows SIMD nextafter diverges in edge cases; keep scalar for determinism. */
        vec_nextafter_impl = vec_nextafter_scalar;
#endif
        vec_remainder_impl = vec_remainder_avx2;
        vec_fma_impl = vec_fma_avx2;
        vec_sin_f32_impl = vec_sin_f32_avx2;
        vec_cos_f32_impl = vec_cos_f32_avx2;
        vec_tan_f32_impl = vec_tan_f32_avx2;
        vec_asin_f32_impl = vec_asin_f32_avx2;
        vec_acos_f32_impl = vec_acos_f32_avx2;
        vec_atan_f32_impl = vec_atan_f32_avx2;
        vec_atan2_f32_impl = vec_atan2_f32_avx2;
        vec_abs_f32_impl = vec_abs_f32_avx2;
        vec_exp_f32_impl = vec_exp_f32_avx2;
        vec_expm1_f32_impl = vec_expm1_f32_avx2;
        vec_log_f32_impl = vec_log_f32_avx2;
        vec_log10_f32_impl = vec_log10_f32_avx2;
        vec_log1p_f32_impl = vec_log1p_f32_avx2;
        vec_log2_f32_impl = vec_log2_f32_avx2;
        vec_sqrt_f32_impl = vec_sqrt_f32_avx2;
        vec_sinh_f32_impl = vec_sinh_f32_avx2;
        vec_cosh_f32_impl = vec_cosh_f32_avx2;
        vec_tanh_f32_impl = vec_tanh_f32_avx2;
        vec_acosh_f32_impl = vec_acosh_f32_avx2;
        vec_asinh_f32_impl = vec_asinh_f32_avx2;
        vec_atanh_f32_impl = vec_atanh_f32_avx2;
        vec_ceil_f32_impl = vec_ceil_f32_avx2;
        vec_floor_f32_impl = vec_floor_f32_avx2;
        vec_round_f32_impl = vec_round_f32_avx2;
        vec_trunc_f32_impl = vec_trunc_f32_avx2;
        vec_exp2_f32_impl = vec_exp2_f32_avx2;
        vec_exp10_f32_impl = vec_exp10_f32_avx2;
        vec_cbrt_f32_impl = vec_cbrt_f32_avx2;
        vec_erf_f32_impl = vec_erf_f32_avx2;
        vec_erfc_f32_impl = vec_erfc_f32_avx2;
        vec_sinpi_f32_impl = vec_sinpi_f32_avx2;
        vec_cospi_f32_impl = vec_cospi_f32_avx2;
        vec_tgamma_f32_impl = vec_tgamma_f32_avx2;
        vec_lgamma_f32_impl = vec_lgamma_f32_avx2;
        vec_rint_f32_impl = vec_rint_f32_avx2;
        vec_pow_f32_impl = vec_pow_f32_avx2;
        vec_copysign_f32_impl = vec_copysign_f32_avx2;
        vec_fdim_f32_impl = vec_fdim_f32_avx2;
        vec_fmax_f32_impl = vec_fmax_f32_avx2;
        vec_fmin_f32_impl = vec_fmin_f32_avx2;
        vec_fmod_f32_impl = vec_fmod_f32_avx2;
        vec_hypot_f32_impl = vec_hypot_f32_avx2;
        vec_ldexp_f32_impl = vec_ldexp_f32_avx2;
        vec_nextafter_f32_impl = vec_nextafter_f32_avx2;
#ifdef _WIN32
        /* Windows SIMD nextafter diverges in edge cases; keep scalar for determinism. */
        vec_nextafter_f32_impl = vec_nextafter_f32_scalar;
#endif
        vec_remainder_f32_impl = vec_remainder_f32_avx2;
        vec_fma_f32_impl = vec_fma_f32_avx2;
        vec_sincos_impl = vec_sincos_avx2;
        vec_sincos_f32_impl = vec_sincos_f32_avx2;
        me_simd_backend = use_u35 ? "avx2-u35" : "avx2-u10";
        return;
    }
#endif

#if ME_ENABLE_SLEEF_SIMD && (defined(__aarch64__) || defined(_M_ARM64))
    if (me_simd_backend_preference == ME_SIMD_BACKEND_SLEEF &&
        me_cpu_supports_advsimd()) {
        vec_sin_impl = vec_sin_advsimd;
        vec_cos_impl = vec_cos_advsimd;
        vec_tan_impl = vec_tan_advsimd;
        vec_asin_impl = vec_asin_advsimd;
        vec_acos_impl = vec_acos_advsimd;
        vec_atan_impl = vec_atan_advsimd;
        vec_atan2_impl = vec_atan2_advsimd;
        vec_abs_impl = vec_abs_advsimd;
        vec_exp_impl = vec_exp_advsimd;
        vec_expm1_impl = vec_expm1_advsimd;
        vec_log_impl = vec_log_advsimd;
        vec_log10_impl = vec_log10_advsimd;
        vec_log1p_impl = vec_log1p_advsimd;
        vec_log2_impl = vec_log2_advsimd;
        vec_sqrt_impl = vec_sqrt_advsimd;
        vec_sinh_impl = vec_sinh_advsimd;
        vec_cosh_impl = vec_cosh_advsimd;
        vec_tanh_impl = vec_tanh_advsimd;
        vec_acosh_impl = vec_acosh_advsimd;
        vec_asinh_impl = vec_asinh_advsimd;
        vec_atanh_impl = vec_atanh_advsimd;
        vec_ceil_impl = vec_ceil_advsimd;
        vec_floor_impl = vec_floor_advsimd;
        vec_round_impl = vec_round_advsimd;
        vec_trunc_impl = vec_trunc_advsimd;
        vec_exp2_impl = vec_exp2_advsimd;
        vec_exp10_impl = vec_exp10_advsimd;
        vec_cbrt_impl = vec_cbrt_advsimd;
        vec_erf_impl = vec_erf_advsimd;
        vec_erfc_impl = vec_erfc_advsimd;
        vec_sinpi_impl = vec_sinpi_advsimd;
        vec_cospi_impl = vec_cospi_advsimd;
        vec_tgamma_impl = vec_tgamma_advsimd;
        vec_lgamma_impl = vec_lgamma_advsimd;
        vec_rint_impl = vec_rint_advsimd;
        vec_pow_impl = vec_pow_advsimd;
        vec_copysign_impl = vec_copysign_advsimd;
        vec_fdim_impl = vec_fdim_advsimd;
        vec_fmax_impl = vec_fmax_advsimd;
        vec_fmin_impl = vec_fmin_advsimd;
        vec_fmod_impl = vec_fmod_advsimd;
        vec_hypot_impl = vec_hypot_advsimd;
        vec_ldexp_impl = vec_ldexp_advsimd;
        vec_nextafter_impl = vec_nextafter_advsimd;
#ifdef _WIN32
        /* Windows SIMD nextafter diverges in edge cases; keep scalar for determinism. */
        vec_nextafter_impl = vec_nextafter_scalar;
#endif
        vec_remainder_impl = vec_remainder_advsimd;
        vec_fma_impl = vec_fma_advsimd;
        vec_sin_f32_impl = vec_sin_f32_advsimd;
        vec_cos_f32_impl = vec_cos_f32_advsimd;
        vec_tan_f32_impl = vec_tan_f32_advsimd;
        vec_asin_f32_impl = vec_asin_f32_advsimd;
        vec_acos_f32_impl = vec_acos_f32_advsimd;
        vec_atan_f32_impl = vec_atan_f32_advsimd;
        vec_atan2_f32_impl = vec_atan2_f32_advsimd;
        vec_abs_f32_impl = vec_abs_f32_advsimd;
        vec_exp_f32_impl = vec_exp_f32_advsimd;
        vec_expm1_f32_impl = vec_expm1_f32_advsimd;
        vec_log_f32_impl = vec_log_f32_advsimd;
        vec_log10_f32_impl = vec_log10_f32_advsimd;
        vec_log1p_f32_impl = vec_log1p_f32_advsimd;
        vec_log2_f32_impl = vec_log2_f32_advsimd;
        vec_sqrt_f32_impl = vec_sqrt_f32_advsimd;
        vec_sinh_f32_impl = vec_sinh_f32_advsimd;
        vec_cosh_f32_impl = vec_cosh_f32_advsimd;
        vec_tanh_f32_impl = vec_tanh_f32_advsimd;
        vec_acosh_f32_impl = vec_acosh_f32_advsimd;
        vec_asinh_f32_impl = vec_asinh_f32_advsimd;
        vec_atanh_f32_impl = vec_atanh_f32_advsimd;
        vec_ceil_f32_impl = vec_ceil_f32_advsimd;
        vec_floor_f32_impl = vec_floor_f32_advsimd;
        vec_round_f32_impl = vec_round_f32_advsimd;
        vec_trunc_f32_impl = vec_trunc_f32_advsimd;
        vec_exp2_f32_impl = vec_exp2_f32_advsimd;
        vec_exp10_f32_impl = vec_exp10_f32_advsimd;
        vec_cbrt_f32_impl = vec_cbrt_f32_advsimd;
        vec_erf_f32_impl = vec_erf_f32_advsimd;
        vec_erfc_f32_impl = vec_erfc_f32_advsimd;
        vec_sinpi_f32_impl = vec_sinpi_f32_advsimd;
        vec_cospi_f32_impl = vec_cospi_f32_advsimd;
        vec_tgamma_f32_impl = vec_tgamma_f32_advsimd;
        vec_lgamma_f32_impl = vec_lgamma_f32_advsimd;
        vec_rint_f32_impl = vec_rint_f32_advsimd;
        vec_pow_f32_impl = vec_pow_f32_advsimd;
        vec_copysign_f32_impl = vec_copysign_f32_advsimd;
        vec_fdim_f32_impl = vec_fdim_f32_advsimd;
        vec_fmax_f32_impl = vec_fmax_f32_advsimd;
        vec_fmin_f32_impl = vec_fmin_f32_advsimd;
        vec_fmod_f32_impl = vec_fmod_f32_advsimd;
        vec_hypot_f32_impl = vec_hypot_f32_advsimd;
        vec_ldexp_f32_impl = vec_ldexp_f32_advsimd;
        vec_nextafter_f32_impl = vec_nextafter_f32_advsimd;
#ifdef _WIN32
        /* Windows SIMD nextafter diverges in edge cases; keep scalar for determinism. */
        vec_nextafter_f32_impl = vec_nextafter_f32_scalar;
#endif
        vec_remainder_f32_impl = vec_remainder_f32_advsimd;
        vec_fma_f32_impl = vec_fma_f32_advsimd;
        vec_sincos_impl = vec_sincos_advsimd;
        vec_sincos_f32_impl = vec_sincos_f32_advsimd;
        me_simd_backend = use_u35 ? "advsimd-u35" : "advsimd-u10";
        return;
    }
#endif

    if (me_simd_backend_preference == ME_SIMD_BACKEND_ACCELERATE) {
#if ME_USE_ACCELERATE && defined(__APPLE__)
        me_set_accelerate_backend();
        me_simd_backend = "accelerate";
        return;
#endif
    }

    me_set_scalar_backend();
    me_simd_backend = "scalar";
}

static void me_init_simd(void) {
    if (me_simd_load_initialized()) {
        return;
    }
    ME_SIMD_INIT_LOCK();
    if (!me_simd_initialized) {
        const int use_u35 = me_simd_use_u35_active();
        me_init_simd_locked(use_u35);
        me_dsl_trace_simd_init(use_u35);
        me_simd_store_initialized(1);
    }
    ME_SIMD_INIT_UNLOCK();
}

int me_simd_initialized_for_tests(void) {
    return me_simd_load_initialized();
}

void me_simd_reset_for_tests(void) {
    ME_SIMD_INIT_LOCK();
    me_simd_store_initialized(0);
    me_simd_backend_preference = ME_SIMD_BACKEND_AUTO;
    me_simd_backend_preference_initialized = 0;
    me_simd_backend = "scalar";
    ME_SIMD_INIT_UNLOCK();
}

const char *me_simd_backend_for_tests(void) {
    ME_SIMD_INIT_LOCK();
    const char *backend = me_simd_backend;
    ME_SIMD_INIT_UNLOCK();
    return backend;
}

/* ------------------------------------------------------------------------- */
/* Kernel-local immutable math dispatch                                      */
/* ------------------------------------------------------------------------- */

static ME_THREAD_LOCAL const me_math_dispatch *me_math_dispatch_active = NULL;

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
#define ME_MATH_NAME(OP) {#OP, ME_MATHOP_##OP}
        {"acos", ME_MATHOP_ACOS}, {"acosh", ME_MATHOP_ACOSH},
        {"asin", ME_MATHOP_ASIN}, {"asinh", ME_MATHOP_ASINH},
        {"atan", ME_MATHOP_ATAN}, {"atanh", ME_MATHOP_ATANH},
        {"cbrt", ME_MATHOP_CBRT}, {"cos", ME_MATHOP_COS},
        {"cosh", ME_MATHOP_COSH}, {"erf", ME_MATHOP_ERF},
        {"erfc", ME_MATHOP_ERFC}, {"exp", ME_MATHOP_EXP},
        {"exp2", ME_MATHOP_EXP2}, {"expm1", ME_MATHOP_EXPM1},
        {"lgamma", ME_MATHOP_LGAMMA}, {"log", ME_MATHOP_LOG},
        {"log10", ME_MATHOP_LOG10}, {"log1p", ME_MATHOP_LOG1P},
        {"log2", ME_MATHOP_LOG2}, {"sin", ME_MATHOP_SIN},
        {"sinh", ME_MATHOP_SINH}, {"sqrt", ME_MATHOP_SQRT},
        {"tan", ME_MATHOP_TAN}, {"tanh", ME_MATHOP_TANH},
        {"tgamma", ME_MATHOP_TGAMMA}, {"fabs", ME_MATHOP_FABS},
        {"ceil", ME_MATHOP_CEIL}, {"floor", ME_MATHOP_FLOOR},
        {"trunc", ME_MATHOP_TRUNC}, {"atan2", ME_MATHOP_ATAN2},
        {"copysign", ME_MATHOP_COPYSIGN}, {"fdim", ME_MATHOP_FDIM},
        {"hypot", ME_MATHOP_HYPOT}, {"nextafter", ME_MATHOP_NEXTAFTER},
        {"remainder", ME_MATHOP_REMAINDER}, {"fmod", ME_MATHOP_FMOD},
        {"pow", ME_MATHOP_POW},
#undef ME_MATH_NAME
    };
    if (!name) return ME_MATHOP_COUNT;
    for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); i++) {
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

#define ME_ASSIGN_UNARY(FN, OP, base) do { \
    dispatch->unary_f64[ME_MATHOP_##OP] = vec_##base##_##FN; \
    dispatch->unary_f32[ME_MATHOP_##OP] = vec_##base##_f32_##FN; \
} while (0)
#define ME_ASSIGN_BINARY(FN, OP, base) do { \
    dispatch->binary_f64[ME_MATHOP_##OP] = vec_##base##_##FN; \
    dispatch->binary_f32[ME_MATHOP_##OP] = vec_##base##_f32_##FN; \
} while (0)

#if ME_ENABLE_SLEEF_SIMD && (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64))
static void me_math_dispatch_sleef_avx2(me_math_dispatch *dispatch) {
    ME_ASSIGN_UNARY(avx2, ACOS, acos);
    ME_ASSIGN_UNARY(avx2, ACOSH, acosh);
    ME_ASSIGN_UNARY(avx2, ASIN, asin);
    ME_ASSIGN_UNARY(avx2, ASINH, asinh);
    ME_ASSIGN_UNARY(avx2, ATAN, atan);
    ME_ASSIGN_UNARY(avx2, ATANH, atanh);
    ME_ASSIGN_UNARY(avx2, CBRT, cbrt);
    ME_ASSIGN_UNARY(avx2, COS, cos);
    ME_ASSIGN_UNARY(avx2, COSH, cosh);
    ME_ASSIGN_UNARY(avx2, ERF, erf);
    ME_ASSIGN_UNARY(avx2, ERFC, erfc);
    ME_ASSIGN_UNARY(avx2, EXP, exp);
    ME_ASSIGN_UNARY(avx2, EXP2, exp2);
    ME_ASSIGN_UNARY(avx2, EXPM1, expm1);
    ME_ASSIGN_UNARY(avx2, LGAMMA, lgamma);
    ME_ASSIGN_UNARY(avx2, LOG, log);
    ME_ASSIGN_UNARY(avx2, LOG10, log10);
    ME_ASSIGN_UNARY(avx2, LOG1P, log1p);
    ME_ASSIGN_UNARY(avx2, LOG2, log2);
    ME_ASSIGN_UNARY(avx2, SIN, sin);
    ME_ASSIGN_UNARY(avx2, SINH, sinh);
    ME_ASSIGN_UNARY(avx2, SQRT, sqrt);
    ME_ASSIGN_UNARY(avx2, TAN, tan);
    ME_ASSIGN_UNARY(avx2, TANH, tanh);
    ME_ASSIGN_UNARY(avx2, TGAMMA, tgamma);
    ME_ASSIGN_UNARY(avx2, FABS, abs);
    ME_ASSIGN_UNARY(avx2, CEIL, ceil);
    ME_ASSIGN_UNARY(avx2, FLOOR, floor);
    ME_ASSIGN_UNARY(avx2, TRUNC, trunc);
    ME_ASSIGN_BINARY(avx2, ATAN2, atan2);
    ME_ASSIGN_BINARY(avx2, COPYSIGN, copysign);
    ME_ASSIGN_BINARY(avx2, FDIM, fdim);
    ME_ASSIGN_BINARY(avx2, HYPOT, hypot);
    ME_ASSIGN_BINARY(avx2, NEXTAFTER, nextafter);
    ME_ASSIGN_BINARY(avx2, REMAINDER, remainder);
    ME_ASSIGN_BINARY(avx2, FMOD, fmod);
    ME_ASSIGN_BINARY(avx2, POW, pow);
#ifdef _WIN32
    dispatch->binary_f64[ME_MATHOP_NEXTAFTER] = NULL;
    dispatch->binary_f32[ME_MATHOP_NEXTAFTER] = NULL;
#endif
}
#endif

#if ME_ENABLE_SLEEF_SIMD && (defined(__aarch64__) || defined(_M_ARM64))
static void me_math_dispatch_sleef_advsimd(me_math_dispatch *dispatch) {
    ME_ASSIGN_UNARY(advsimd, ACOS, acos);
    ME_ASSIGN_UNARY(advsimd, ACOSH, acosh);
    ME_ASSIGN_UNARY(advsimd, ASIN, asin);
    ME_ASSIGN_UNARY(advsimd, ASINH, asinh);
    ME_ASSIGN_UNARY(advsimd, ATAN, atan);
    ME_ASSIGN_UNARY(advsimd, ATANH, atanh);
    ME_ASSIGN_UNARY(advsimd, CBRT, cbrt);
    ME_ASSIGN_UNARY(advsimd, COS, cos);
    ME_ASSIGN_UNARY(advsimd, COSH, cosh);
    ME_ASSIGN_UNARY(advsimd, ERF, erf);
    ME_ASSIGN_UNARY(advsimd, ERFC, erfc);
    ME_ASSIGN_UNARY(advsimd, EXP, exp);
    ME_ASSIGN_UNARY(advsimd, EXP2, exp2);
    ME_ASSIGN_UNARY(advsimd, EXPM1, expm1);
    ME_ASSIGN_UNARY(advsimd, LGAMMA, lgamma);
    ME_ASSIGN_UNARY(advsimd, LOG, log);
    ME_ASSIGN_UNARY(advsimd, LOG10, log10);
    ME_ASSIGN_UNARY(advsimd, LOG1P, log1p);
    ME_ASSIGN_UNARY(advsimd, LOG2, log2);
    ME_ASSIGN_UNARY(advsimd, SIN, sin);
    ME_ASSIGN_UNARY(advsimd, SINH, sinh);
    ME_ASSIGN_UNARY(advsimd, SQRT, sqrt);
    ME_ASSIGN_UNARY(advsimd, TAN, tan);
    ME_ASSIGN_UNARY(advsimd, TANH, tanh);
    ME_ASSIGN_UNARY(advsimd, TGAMMA, tgamma);
    ME_ASSIGN_UNARY(advsimd, FABS, abs);
    ME_ASSIGN_UNARY(advsimd, CEIL, ceil);
    ME_ASSIGN_UNARY(advsimd, FLOOR, floor);
    ME_ASSIGN_UNARY(advsimd, TRUNC, trunc);
    ME_ASSIGN_BINARY(advsimd, ATAN2, atan2);
    ME_ASSIGN_BINARY(advsimd, COPYSIGN, copysign);
    ME_ASSIGN_BINARY(advsimd, FDIM, fdim);
    ME_ASSIGN_BINARY(advsimd, HYPOT, hypot);
    ME_ASSIGN_BINARY(advsimd, NEXTAFTER, nextafter);
    ME_ASSIGN_BINARY(advsimd, REMAINDER, remainder);
    ME_ASSIGN_BINARY(advsimd, FMOD, fmod);
    ME_ASSIGN_BINARY(advsimd, POW, pow);
#ifdef _WIN32
    dispatch->binary_f64[ME_MATHOP_NEXTAFTER] = NULL;
    dispatch->binary_f32[ME_MATHOP_NEXTAFTER] = NULL;
#endif
}
#endif

#if ME_USE_ACCELERATE && defined(__APPLE__)
static void me_math_dispatch_accelerate(me_math_dispatch *dispatch) {
    ME_ASSIGN_UNARY(accelerate, ACOS, acos);
    ME_ASSIGN_UNARY(accelerate, ACOSH, acosh);
    ME_ASSIGN_UNARY(accelerate, ASIN, asin);
    ME_ASSIGN_UNARY(accelerate, ASINH, asinh);
    ME_ASSIGN_UNARY(accelerate, ATAN, atan);
    ME_ASSIGN_UNARY(accelerate, ATANH, atanh);
    ME_ASSIGN_UNARY(accelerate, CBRT, cbrt);
    ME_ASSIGN_UNARY(accelerate, COS, cos);
    ME_ASSIGN_UNARY(accelerate, COSH, cosh);
    ME_ASSIGN_UNARY(accelerate, EXP, exp);
    ME_ASSIGN_UNARY(accelerate, EXPM1, expm1);
    ME_ASSIGN_UNARY(accelerate, LOG, log);
    ME_ASSIGN_UNARY(accelerate, LOG10, log10);
    ME_ASSIGN_UNARY(accelerate, LOG1P, log1p);
    ME_ASSIGN_UNARY(accelerate, LOG2, log2);
    ME_ASSIGN_UNARY(accelerate, SIN, sin);
    ME_ASSIGN_UNARY(accelerate, SINH, sinh);
    ME_ASSIGN_UNARY(accelerate, SQRT, sqrt);
    ME_ASSIGN_UNARY(accelerate, TAN, tan);
    ME_ASSIGN_UNARY(accelerate, TANH, tanh);
    ME_ASSIGN_UNARY(accelerate, FABS, abs);
    ME_ASSIGN_UNARY(accelerate, CEIL, ceil);
    ME_ASSIGN_UNARY(accelerate, FLOOR, floor);
    ME_ASSIGN_BINARY(accelerate, ATAN2, atan2);
    ME_ASSIGN_BINARY(accelerate, COPYSIGN, copysign);
    ME_ASSIGN_BINARY(accelerate, FMOD, fmod);
    ME_ASSIGN_BINARY(accelerate, REMAINDER, remainder);
    ME_ASSIGN_BINARY(accelerate, NEXTAFTER, nextafter);
    ME_ASSIGN_BINARY(accelerate, POW, pow);
    /* NotImplemented system fallbacks: exp2, erf, erfc, fdim, hypot, lgamma,
     * tgamma and trunc keep their system/libm entries (NULL here). */
}
#endif

#undef ME_ASSIGN_UNARY
#undef ME_ASSIGN_BINARY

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
        if (me_cpu_supports_avx2()) {
            me_math_dispatch_sleef_avx2(dispatch);
            dispatch->accelerated = true;
            return true;
        }
#endif
#if ME_ENABLE_SLEEF_SIMD && (defined(__aarch64__) || defined(_M_ARM64))
        if (me_cpu_supports_advsimd()) {
            me_math_dispatch_sleef_advsimd(dispatch);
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

void vec_sin_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_sin_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_sin_impl(a, out, n);
}

void vec_cos_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_cos_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_cos_impl(a, out, n);
}

void vec_asin_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_asin_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_asin_impl(a, out, n);
}

void vec_acos_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_acos_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_acos_impl(a, out, n);
}

void vec_atan_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_atan_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_atan_impl(a, out, n);
}

void vec_tan_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_tan_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_tan_impl(a, out, n);
}

void vec_atan2_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_atan2_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_atan2_impl(a, b, out, n);
}

void vec_sin_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_sin_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_sin_f32_impl(a, out, n);
}

void vec_cos_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_cos_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_cos_f32_impl(a, out, n);
}

void vec_asin_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_asin_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_asin_f32_impl(a, out, n);
}

void vec_acos_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_acos_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_acos_f32_impl(a, out, n);
}

void vec_atan_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_atan_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_atan_f32_impl(a, out, n);
}

void vec_tan_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_tan_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_tan_f32_impl(a, out, n);
}

void vec_atan2_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_atan2_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_atan2_f32_impl(a, b, out, n);
}

void vec_abs_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_abs_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_abs_impl(a, out, n);
}

void vec_exp_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_exp_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_exp_impl(a, out, n);
}

void vec_expm1_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_expm1_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_expm1_impl(a, out, n);
}

void vec_log_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_log_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_log_impl(a, out, n);
}

void vec_log10_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_log10_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_log10_impl(a, out, n);
}

void vec_log1p_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_log1p_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_log1p_impl(a, out, n);
}

void vec_log2_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_log2_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_log2_impl(a, out, n);
}

void vec_sqrt_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_sqrt_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_sqrt_impl(a, out, n);
}

void vec_sinh_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_sinh_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_sinh_impl(a, out, n);
}

void vec_cosh_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_cosh_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_cosh_impl(a, out, n);
}

void vec_tanh_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_tanh_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_tanh_impl(a, out, n);
}

void vec_acosh_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_acosh_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_acosh_impl(a, out, n);
}

void vec_asinh_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_asinh_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_asinh_impl(a, out, n);
}

void vec_atanh_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_atanh_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_atanh_impl(a, out, n);
}

void vec_ceil_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_ceil_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_ceil_impl(a, out, n);
}

void vec_floor_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_floor_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_floor_impl(a, out, n);
}

void vec_round_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_round_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_round_impl(a, out, n);
}

void vec_trunc_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_trunc_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_trunc_impl(a, out, n);
}

void vec_pow_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_pow_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_pow_impl(a, b, out, n);
}

void vec_exp2_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_exp2_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_exp2_impl(a, out, n);
}

void vec_exp10_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_exp10_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_exp10_impl(a, out, n);
}

void vec_cbrt_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_cbrt_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_cbrt_impl(a, out, n);
}

void vec_erf_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_erf_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_erf_impl(a, out, n);
}

void vec_erfc_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_erfc_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_erfc_impl(a, out, n);
}

void vec_sinpi_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_sinpi_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_sinpi_impl(a, out, n);
}

void vec_cospi_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_cospi_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_cospi_impl(a, out, n);
}

void vec_tgamma_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_tgamma_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_tgamma_impl(a, out, n);
}

void vec_lgamma_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_lgamma_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_lgamma_impl(a, out, n);
}

void vec_rint_dispatch(const double* a, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_rint_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_rint_impl(a, out, n);
}

void vec_copysign_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_copysign_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_copysign_impl(a, b, out, n);
}

void vec_fdim_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_fdim_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_fdim_impl(a, b, out, n);
}

void vec_fmax_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_fmax_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_fmax_impl(a, b, out, n);
}

void vec_fmin_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_fmin_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_fmin_impl(a, b, out, n);
}

void vec_fmod_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_fmod_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_fmod_impl(a, b, out, n);
}

void vec_hypot_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_hypot_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_hypot_impl(a, b, out, n);
}

void vec_ldexp_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_ldexp_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_ldexp_impl(a, b, out, n);
}

void vec_nextafter_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_nextafter_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_nextafter_impl(a, b, out, n);
}

void vec_remainder_dispatch(const double* a, const double* b, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_remainder_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_remainder_impl(a, b, out, n);
}

void vec_fma_dispatch(const double* a, const double* b, const double* c, double* out, int n) {
    if (me_simd_force_scalar) {
        vec_fma_scalar(a, b, c, out, n);
        return;
    }
    me_init_simd();
    vec_fma_impl(a, b, c, out, n);
}

void vec_abs_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_abs_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_abs_f32_impl(a, out, n);
}

void vec_exp_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_exp_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_exp_f32_impl(a, out, n);
}

void vec_expm1_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_expm1_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_expm1_f32_impl(a, out, n);
}

void vec_log_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_log_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_log_f32_impl(a, out, n);
}

void vec_log10_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_log10_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_log10_f32_impl(a, out, n);
}

void vec_log1p_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_log1p_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_log1p_f32_impl(a, out, n);
}

void vec_log2_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_log2_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_log2_f32_impl(a, out, n);
}

void vec_sqrt_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_sqrt_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_sqrt_f32_impl(a, out, n);
}

void vec_sinh_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_sinh_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_sinh_f32_impl(a, out, n);
}

void vec_cosh_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_cosh_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_cosh_f32_impl(a, out, n);
}

void vec_tanh_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_tanh_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_tanh_f32_impl(a, out, n);
}

void vec_acosh_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_acosh_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_acosh_f32_impl(a, out, n);
}

void vec_asinh_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_asinh_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_asinh_f32_impl(a, out, n);
}

void vec_atanh_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_atanh_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_atanh_f32_impl(a, out, n);
}

void vec_ceil_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_ceil_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_ceil_f32_impl(a, out, n);
}

void vec_floor_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_floor_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_floor_f32_impl(a, out, n);
}

void vec_round_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_round_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_round_f32_impl(a, out, n);
}

void vec_trunc_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_trunc_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_trunc_f32_impl(a, out, n);
}

void vec_pow_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_pow_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_pow_f32_impl(a, b, out, n);
}

void vec_exp2_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_exp2_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_exp2_f32_impl(a, out, n);
}

void vec_exp10_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_exp10_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_exp10_f32_impl(a, out, n);
}

void vec_cbrt_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_cbrt_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_cbrt_f32_impl(a, out, n);
}

void vec_erf_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_erf_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_erf_f32_impl(a, out, n);
}

void vec_erfc_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_erfc_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_erfc_f32_impl(a, out, n);
}

void vec_sinpi_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_sinpi_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_sinpi_f32_impl(a, out, n);
}

void vec_cospi_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_cospi_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_cospi_f32_impl(a, out, n);
}

void vec_tgamma_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_tgamma_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_tgamma_f32_impl(a, out, n);
}

void vec_lgamma_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_lgamma_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_lgamma_f32_impl(a, out, n);
}

void vec_rint_f32_dispatch(const float* a, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_rint_f32_scalar(a, out, n);
        return;
    }
    me_init_simd();
    vec_rint_f32_impl(a, out, n);
}

void vec_copysign_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_copysign_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_copysign_f32_impl(a, b, out, n);
}

void vec_fdim_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_fdim_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_fdim_f32_impl(a, b, out, n);
}

void vec_fmax_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_fmax_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_fmax_f32_impl(a, b, out, n);
}

void vec_fmin_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_fmin_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_fmin_f32_impl(a, b, out, n);
}

void vec_fmod_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_fmod_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_fmod_f32_impl(a, b, out, n);
}

void vec_hypot_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_hypot_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_hypot_f32_impl(a, b, out, n);
}

void vec_ldexp_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_ldexp_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_ldexp_f32_impl(a, b, out, n);
}

void vec_nextafter_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_nextafter_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_nextafter_f32_impl(a, b, out, n);
}

void vec_remainder_f32_dispatch(const float* a, const float* b, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_remainder_f32_scalar(a, b, out, n);
        return;
    }
    me_init_simd();
    vec_remainder_f32_impl(a, b, out, n);
}

void vec_fma_f32_dispatch(const float* a, const float* b, const float* c, float* out, int n) {
    if (me_simd_force_scalar) {
        vec_fma_f32_scalar(a, b, c, out, n);
        return;
    }
    me_init_simd();
    vec_fma_f32_impl(a, b, c, out, n);
}
