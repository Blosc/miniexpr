/*********************************************************************
  Copyright (c) 2026 Blosc Development Team
  License: BSD 3-Clause (see LICENSE.txt)
**********************************************************************/
#include "miniexpr_kernel.h"
#include "dsl/math_policy.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *name;
    int arity;
    double a_min, a_max;
    double b_min, b_max;
} math_case;

static const math_case k_cases[] = {
    {"acos", 1, -0.9, 0.9, 0, 0},
    {"acosh", 1, 1.05, 8.0, 0, 0},
    {"asin", 1, -0.9, 0.9, 0, 0},
    {"asinh", 1, -4.0, 4.0, 0, 0},
    {"atan", 1, -4.0, 4.0, 0, 0},
    {"atanh", 1, -0.85, 0.85, 0, 0},
    {"cbrt", 1, -8.0, 8.0, 0, 0},
    {"cos", 1, -6.0, 6.0, 0, 0},
    {"cosh", 1, -4.0, 4.0, 0, 0},
    {"erf", 1, -3.0, 3.0, 0, 0},
    {"erfc", 1, -3.0, 3.0, 0, 0},
    {"exp", 1, -4.0, 4.0, 0, 0},
    {"exp2", 1, -4.0, 4.0, 0, 0},
    {"expm1", 1, -3.0, 3.0, 0, 0},
    {"lgamma", 1, 0.2, 6.0, 0, 0},
    {"log", 1, 0.05, 10.0, 0, 0},
    {"log10", 1, 0.05, 10.0, 0, 0},
    {"log1p", 1, -0.8, 8.0, 0, 0},
    {"log2", 1, 0.05, 10.0, 0, 0},
    {"sin", 1, -6.0, 6.0, 0, 0},
    {"sinh", 1, -4.0, 4.0, 0, 0},
    {"sqrt", 1, 0.0, 16.0, 0, 0},
    {"tan", 1, -1.2, 1.2, 0, 0},
    {"tanh", 1, -4.0, 4.0, 0, 0},
    {"tgamma", 1, 0.2, 5.0, 0, 0},
    {"fabs", 1, -5.0, 5.0, 0, 0},
    {"ceil", 1, -5.0, 5.0, 0, 0},
    {"floor", 1, -5.0, 5.0, 0, 0},
    {"trunc", 1, -5.0, 5.0, 0, 0},
    {"atan2", 2, -4.0, 4.0, -4.0, 4.0},
    {"copysign", 2, -4.0, 4.0, -4.0, 4.0},
    {"fdim", 2, -4.0, 4.0, -4.0, 4.0},
    {"hypot", 2, -4.0, 4.0, -4.0, 4.0},
    {"nextafter", 2, -2.0, 2.0, -2.0, 2.0},
    {"remainder", 2, -4.0, 4.0, 0.5, 3.0},
    {"fmod", 2, -4.0, 4.0, 0.5, 3.0},
    {"pow", 2, 0.2, 4.0, -2.0, 2.0},
};

static int run_one(const math_case *mc, me_dtype dtype, me_math_accuracy accuracy) {
    enum { N = 131 }; /* odd count exercises both SIMD body and scalar tail */
    char source[256];
    if (mc->arity == 1) {
        snprintf(source, sizeof(source),
                 "def k(x):\n    return %s(x)\n", mc->name);
    }
    else {
        snprintf(source, sizeof(source),
                 "def k(x, y):\n    return %s(x, y)\n", mc->name);
    }

    me_input_spec ins[2] = {{"x", dtype, 0}, {"y", dtype, 0}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = ins;
    sig.ninputs = (size_t)mc->arity;
    sig.output_dtype = dtype;

    me_prepare_options ref_opts = ME_PREPARE_OPTIONS_INITIALIZER;
    ref_opts.execution = ME_EXEC_INTERPRET;
    ref_opts.math_backend = ME_MATH_SYSTEM;

    me_prepare_options sleef_opts = ME_PREPARE_OPTIONS_INITIALIZER;
    sleef_opts.execution = ME_EXEC_AUTO;
    sleef_opts.math_backend = ME_MATH_SLEEF;
    sleef_opts.math_accuracy = accuracy;

    me_kernel *ref_k = NULL;
    me_kernel *sleef_k = NULL;
    me_error err = {0};
    if (me_prepare_menudet("0.1", source, &sig, &ref_opts, &ref_k, &err) != ME_SUCCESS) {
        printf("FAIL %s (%s): ref prepare: %s\n", mc->name,
               dtype == ME_FLOAT32 ? "f32" : "f64", err.message);
        return 1;
    }
    if (me_prepare_menudet("0.1", source, &sig, &sleef_opts, &sleef_k, &err) != ME_SUCCESS) {
        printf("FAIL %s (%s): SLEEF prepare: %s\n", mc->name,
               dtype == ME_FLOAT32 ? "f32" : "f64", err.message);
        me_kernel_free(ref_k);
        return 1;
    }
    const char *ulp = accuracy == ME_ACCURACY_U35 ? "u35" : "u10";
    if (strcmp(me_kernel_math_backend(sleef_k), "sleef") || strcmp(me_kernel_sleef_accuracy(sleef_k), ulp)) {
        printf("FAIL %s: expected SLEEF %s\n", mc->name, ulp);
        me_kernel_free(ref_k);
        me_kernel_free(sleef_k);
        return 1;
    }

    double tol = (dtype == ME_FLOAT32)
        ? (accuracy == ME_ACCURACY_U35 ? 1e-5 : 1e-6)
        : (accuracy == ME_ACCURACY_U35 ? 1e-12 : 1e-14);
    if (!strcmp(mc->name, "lgamma") || !strcmp(mc->name, "tgamma") || !strcmp(mc->name, "pow")) {
        tol *= 10.0;
    }

    int failures = 0;
    if (dtype == ME_FLOAT64) {
        double x[N], y[N], out_ref[N], out_sleef[N];
        for (int i = 0; i < N; i++) {
            double t = (double)i / (double)(N - 1);
            x[i] = mc->a_min + t * (mc->a_max - mc->a_min);
            y[i] = mc->b_min + (1.0 - t) * (mc->b_max - mc->b_min);
            if (!strcmp(mc->name, "atan2") && y[i] == 0.0) y[i] = 0.25;
        }
        me_buffer bufs[2] = {{x, sizeof(x)}, {y, sizeof(y)}};
        me_block blk = ME_BLOCK_INITIALIZER;
        blk.nitems = N;
        if (me_eval_block(ref_k, bufs, (size_t)mc->arity,
                          (me_mut_buffer){out_ref, sizeof(out_ref)}, &blk, NULL, &err) != ME_SUCCESS ||
            me_eval_block(sleef_k, bufs, (size_t)mc->arity,
                          (me_mut_buffer){out_sleef, sizeof(out_sleef)}, &blk, NULL, &err) != ME_SUCCESS) {
            printf("FAIL %s (f64): eval failed: %s\n", mc->name, err.message);
            failures = 1;
        }
        else {
            for (int i = 0; i < N; i++) {
                double r = out_ref[i], s = out_sleef[i];
                if (isnan(r) && isnan(s)) continue;
                double diff = fabs(r - s);
                double limit = tol * (1.0 + fabs(r));
                if (!isfinite(s) || diff > limit) {
                    printf("FAIL %s (f64, u%s) [%d]: ref=%.17g sleef=%.17g diff=%.3g > %.3g\n",
                           mc->name, accuracy == ME_ACCURACY_U35 ? "35" : "10",
                           i, r, s, diff, limit);
                    failures = 1;
                    break;
                }
            }
        }
    }
    else {
        float x[N], y[N], out_ref[N], out_sleef[N];
        for (int i = 0; i < N; i++) {
            double t = (double)i / (double)(N - 1);
            x[i] = (float)(mc->a_min + t * (mc->a_max - mc->a_min));
            y[i] = (float)(mc->b_min + (1.0 - t) * (mc->b_max - mc->b_min));
            if (!strcmp(mc->name, "atan2") && y[i] == 0.0f) y[i] = 0.25f;
        }
        me_buffer bufs[2] = {{x, sizeof(x)}, {y, sizeof(y)}};
        me_block blk = ME_BLOCK_INITIALIZER;
        blk.nitems = N;
        if (me_eval_block(ref_k, bufs, (size_t)mc->arity,
                          (me_mut_buffer){out_ref, sizeof(out_ref)}, &blk, NULL, &err) != ME_SUCCESS ||
            me_eval_block(sleef_k, bufs, (size_t)mc->arity,
                          (me_mut_buffer){out_sleef, sizeof(out_sleef)}, &blk, NULL, &err) != ME_SUCCESS) {
            printf("FAIL %s (f32): eval failed: %s\n", mc->name, err.message);
            failures = 1;
        }
        else {
            for (int i = 0; i < N; i++) {
                double r = out_ref[i], s = out_sleef[i];
                if (isnan(r) && isnan(s)) continue;
                double diff = fabs(r - s);
                double limit = tol * (1.0 + fabs(r));
                if (!isfinite(s) || diff > limit) {
                    printf("FAIL %s (f32, u%s) [%d]: ref=%.9g sleef=%.9g diff=%.3g > %.3g\n",
                           mc->name, accuracy == ME_ACCURACY_U35 ? "35" : "10",
                           i, r, s, diff, limit);
                    failures = 1;
                    break;
                }
            }
        }
    }

    me_kernel_free(ref_k);
    me_kernel_free(sleef_k);
    return failures;
}

int main(void) {
    if (!dsl_math_backend_available(ME_DSL_MATH_SLEEF)) {
        printf("SKIP: SLEEF unavailable on this build or CPU\n");
        return 77;
    }
    int failures = 0;
    const size_t ncases = sizeof(k_cases) / sizeof(k_cases[0]);
    for (size_t i = 0; i < ncases; i++) {
        failures |= run_one(&k_cases[i], ME_FLOAT64, ME_ACCURACY_U10);
        failures |= run_one(&k_cases[i], ME_FLOAT64, ME_ACCURACY_U35);
        failures |= run_one(&k_cases[i], ME_FLOAT32, ME_ACCURACY_U10);
        failures |= run_one(&k_cases[i], ME_FLOAT32, ME_ACCURACY_U35);
    }
    if (failures) {
        return 1;
    }
    printf("PASS: all %zu Menudet math ops verified (f32/f64, u10/u35)\n", ncases);
    return 0;
}
