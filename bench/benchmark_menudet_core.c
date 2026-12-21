/*********************************************************************
  Copyright (c) 2026 Blosc Development Team
  License: BSD 3-Clause (see LICENSE.txt)
**********************************************************************/
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#endif

#include "miniexpr_kernel.h"
#include "miniexpr_reduce.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_sec(void) {
#ifdef _WIN32
    LARGE_INTEGER counter, frequency;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static const char *backend_name(me_execution_backend b) {
    switch (b) {
    case ME_BACKEND_NONE:
        return "none";
    case ME_BACKEND_INTERPRETER:
        return "interp";
    case ME_BACKEND_JIT:
        return "jit";
    default:
        return "unknown";
    }
}

static int run_menudet_case(const char *name, const char *source,
                            me_math_backend math_backend,
                            const double *x, const double *y,
                            double *out, size_t nitems, bool is_scalar,
                            int iterations) {
    me_input_spec inputs[] = {
        {"x", ME_FLOAT64, 0},
        {"y", ME_FLOAT64, 0}
    };
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = inputs;
    sig.ninputs = 2;
    sig.output_dtype = ME_FLOAT64;
    sig.cardinality = is_scalar ? ME_BLOCK_SCALAR : ME_ELEMENTWISE;

    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_AUTO;
    opts.math_backend = math_backend;

    me_kernel *kernel = NULL;
    me_error err = {0};
    if (me_prepare_menudet("0.1", source, &sig, &opts, &kernel, &err) != ME_SUCCESS) {
        fprintf(stderr, "%s: prepare failed: %s\n", name, err.message);
        return 1;
    }

    me_buffer bufs[] = {
        {x, nitems * sizeof(double)},
        {y, nitems * sizeof(double)}
    };
    size_t out_n = is_scalar ? 1 : nitems;
    me_mut_buffer out_buf = {out, out_n * sizeof(double)};
    me_block block = ME_BLOCK_INITIALIZER;
    block.nitems = nitems;

    me_execution_backend backend = ME_BACKEND_NONE;
    /* Warmup */
    for (int i = 0; i < 10; i++) {
        if (me_eval_block_backend(kernel, bufs, 2, out_buf, &block, NULL, &backend, &err) != ME_SUCCESS) {
            fprintf(stderr, "%s: warmup failed: %s\n", name, err.message);
            me_kernel_free(kernel);
            return 1;
        }
    }

    double t0 = now_sec();
    double checksum = 0.0;
    for (int i = 0; i < iterations; i++) {
        if (me_eval_block_backend(kernel, bufs, 2, out_buf, &block, NULL, &backend, &err) != ME_SUCCESS) {
            fprintf(stderr, "%s: eval failed: %s\n", name, err.message);
            me_kernel_free(kernel);
            return 1;
        }
        checksum += out[0];
    }
    double dt = now_sec() - t0;
    double us = dt * 1e6 / (double)iterations;
    double mbs = ((double)(2 * nitems + out_n) * sizeof(double) * (double)iterations) / (dt * 1e6);
    printf("%-20s %-7s %8d %10.2f %10.1f %14.4f\n",
           name, backend_name(backend), iterations, us, mbs, checksum / (double)iterations);

    me_kernel_free(kernel);
    return 0;
}

static int run_formula_case(const char *name, const char *source,
                            const double *x, const double *y,
                            double *out, size_t nitems, int iterations) {
    me_input_spec inputs[] = {
        {"x", ME_FLOAT64, 0},
        {"y", ME_FLOAT64, 0}
    };
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = inputs;
    sig.ninputs = 2;
    sig.output_dtype = ME_FLOAT64;

    me_kernel *kernel = NULL;
    me_error err = {0};
    if (me_prepare_formula(source, &sig, NULL, &kernel, &err) != ME_SUCCESS) {
        fprintf(stderr, "%s: prepare failed: %s\n", name, err.message);
        return 1;
    }

    me_buffer bufs[] = {
        {x, nitems * sizeof(double)},
        {y, nitems * sizeof(double)}
    };
    me_mut_buffer out_buf = {out, nitems * sizeof(double)};
    me_block block = ME_BLOCK_INITIALIZER;
    block.nitems = nitems;

    me_execution_backend backend = ME_BACKEND_NONE;
    for (int i = 0; i < 10; i++) {
        if (me_eval_block_backend(kernel, bufs, 2, out_buf, &block, NULL, &backend, &err) != ME_SUCCESS) {
            fprintf(stderr, "%s: warmup failed: %s\n", name, err.message);
            me_kernel_free(kernel);
            return 1;
        }
    }

    double t0 = now_sec();
    double checksum = 0.0;
    for (int i = 0; i < iterations; i++) {
        if (me_eval_block_backend(kernel, bufs, 2, out_buf, &block, NULL, &backend, &err) != ME_SUCCESS) {
            fprintf(stderr, "%s: eval failed: %s\n", name, err.message);
            me_kernel_free(kernel);
            return 1;
        }
        checksum += out[0];
    }
    double dt = now_sec() - t0;
    double us = dt * 1e6 / (double)iterations;
    double mbs = ((double)(3 * nitems) * sizeof(double) * (double)iterations) / (dt * 1e6);
    printf("%-20s %-7s %8d %10.2f %10.1f %14.4f\n",
           name, backend_name(backend), iterations, us, mbs, checksum / (double)iterations);

    me_kernel_free(kernel);
    return 0;
}

static int run_pairwise_case(const char *name, const double *x, size_t nitems, int iterations) {
    double out = 0.0;
    for (int i = 0; i < 10; i++) {
        me_pairwise_sum_state st;
        if (me_pairwise_sum_init(&st, ME_FLOAT64) != ME_PAIRWISE_SUM_SUCCESS ||
            me_pairwise_sum_update(&st, x, nitems) != ME_PAIRWISE_SUM_SUCCESS ||
            me_pairwise_sum_finish(&st, &out) != ME_PAIRWISE_SUM_SUCCESS) {
            fprintf(stderr, "%s: warmup failed\n", name);
            return 1;
        }
    }

    double t0 = now_sec();
    double checksum = 0.0;
    for (int i = 0; i < iterations; i++) {
        me_pairwise_sum_state st;
        if (me_pairwise_sum_init(&st, ME_FLOAT64) != ME_PAIRWISE_SUM_SUCCESS ||
            me_pairwise_sum_update(&st, x, nitems) != ME_PAIRWISE_SUM_SUCCESS ||
            me_pairwise_sum_finish(&st, &out) != ME_PAIRWISE_SUM_SUCCESS) {
            fprintf(stderr, "%s: eval failed\n", name);
            return 1;
        }
        checksum += out;
    }
    double dt = now_sec() - t0;
    double us = dt * 1e6 / (double)iterations;
    double mbs = ((double)nitems * sizeof(double) * (double)iterations) / (dt * 1e6);
    printf("%-20s %-7s %8d %10.2f %10.1f %14.4f\n",
           name, "core", iterations, us, mbs, checksum / (double)iterations);
    return 0;
}

int main(void) {
    const size_t n_large = 65536;
    const size_t n_arith = 16384;
    const size_t n_loop = 4096;

    double *x = malloc(n_large * sizeof(double));
    double *y = malloc(n_large * sizeof(double));
    double *out = malloc(n_large * sizeof(double));
    if (!x || !y || !out) {
        free(x);
        free(y);
        free(out);
        return 1;
    }
    for (size_t i = 0; i < n_large; i++) {
        double t = (double)(i % 1024) / 1024.0;
        x[i] = -1.5 + 3.0 * t;
        y[i] = -1.0 + 2.0 * t;
    }

    const char *src_arith =
        "def f(x, y):\n"
        "    return (x * 1.5 + y) * (x - y) + 0.25\n";
    const char *src_math =
        "def f(x, y):\n"
        "    return sin(x) * cos(y) + exp(-x * x)\n";
    const char *src_reduce =
        "def f(x, y):\n"
        "    return block_sum(x * y + 1.0)\n";
    const char *src_loop =
        "def f(x, y):\n"
        "    zr = 0.0\n"
        "    zi = 0.0\n"
        "    for k in range(32):\n"
        "        if zr * zr + zi * zi > 4.0:\n"
        "            break\n"
        "        nt = zr * zr - zi * zi + x\n"
        "        zi = 2.0 * zr * zi + y\n"
        "        zr = nt\n"
        "    return zr * zr + zi * zi\n";

    printf("%-20s %-7s %8s %10s %10s %14s\n",
           "case", "backend", "iters", "us/call", "MB/s", "checksum");

    int failed = 0;
    failed |= run_menudet_case("arith_simd_16k", src_arith, ME_MATH_DEFAULT, x, y, out, n_arith, false, 4000);
    failed |= run_menudet_case("math_fuse_sleef_16k", src_math, ME_MATH_SLEEF, x, y, out, n_arith, false, 500);
    failed |= run_menudet_case("reduce_fuse_16k", src_reduce, ME_MATH_DEFAULT, x, y, out, n_arith, true, 4000);
    failed |= run_menudet_case("loop_simd_4k", src_loop, ME_MATH_DEFAULT, x, y, out, n_loop, false, 500);
    failed |= run_pairwise_case("pairwise_sum_64k", x, n_large, 2000);
    failed |= run_formula_case("formula_interp_16k", "x * 1.5 + y * 2.5", x, y, out, n_arith, 1000);

    free(x);
    free(y);
    free(out);
    return failed;
}
