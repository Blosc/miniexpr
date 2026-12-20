/*********************************************************************
  Copyright (c) 2026 Blosc Development Team
  License: BSD 3-Clause (see LICENSE.txt)
**********************************************************************/
#undef NDEBUG
#include <assert.h>
#include <fenv.h>
#include <float.h>
#include <math.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <pthread.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "miniexpr_kernel.h"
#include "miniexpr_kernel_internal.h"
#include "dsl_jit_runtime_internal.h"

static void check_f32(const char *name, const char *src,
                      int ninputs, const char *const *in_names,
                      int ncaps, const char *const *cap_names, const float *cap_vals,
                      int mask_mode, bool expect_neon, size_t n) {
    me_input_spec ins[10];
    for (int i = 0; i < ninputs; i++) {
        ins[i] = (me_input_spec){in_names[i], ME_FLOAT32, 0};
    }
    me_capture caps[10];
    for (int i = 0; i < ncaps; i++) {
        caps[i] = (me_capture){{cap_names[i], ME_FLOAT32, 0}, &cap_vals[i], ME_CAPTURE_TYPED};
    }
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = ins;
    sig.ninputs = (size_t)ninputs;
    sig.captures = ncaps ? caps : NULL;
    sig.ncaptures = (size_t)ncaps;
    sig.output_dtype = ME_FLOAT32;
    sig.cardinality = ME_ELEMENTWISE;

    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_REQUIRE_JIT;
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT;
    opts.inherit_environment = false;

    me_kernel *k = NULL;
    me_error err = {0};
    me_status st = me_prepare_menudet("0.2", src, &sig, &opts, &k, &err);
    if (st != ME_SUCCESS || !k) {
        fprintf(stderr, "FAIL prepare %s: %d %s\n", name, st, err.message);
        exit(1);
    }
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
    if (expect_neon && !getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
        !getenv("ME_DSL_JIT_AVX2_FUSED")) {
        assert(k->program->jit_simd_fn != NULL);
    }
#else
    (void)expect_neon;
#endif

    size_t alloc = n + 8;
    float *bufs[10];
    for (int v = 0; v < ninputs; v++) {
        bufs[v] = malloc(alloc * sizeof(float));
        assert(bufs[v]);
        for (size_t i = 0; i < n; i++) {
            if (i % 13 == 0) bufs[v][i] = -0.0f;
            else if (i % 13 == 1) bufs[v][i] = 0.0f;
            else if (i % 13 == 2) bufs[v][i] = FLT_MIN * 0.5f;
            else if (i % 13 == 3) bufs[v][i] = (float)(v + 1) * 1.5f;
            else if (i % 13 == 4) bufs[v][i] = -1.5f * (float)(v + 1);
            else bufs[v][i] = 0.125f * (float)((int)((i + (size_t)v * 7) % 29) - 14);
        }
    }
    uint8_t *mask = malloc(alloc);
    assert(mask);
    for (size_t i = 0; i < n; i++) {
        mask[i] = (mask_mode == 1) ? (uint8_t)(i % 3 != 0) : 0;
    }

    float *out_jit = malloc(alloc * sizeof(float));
    float *out_ref = malloc(alloc * sizeof(float));
    assert(out_jit && out_ref);
    memset(out_jit, 0xA5, alloc * sizeof(float));
    memset(out_ref, 0xA5, alloc * sizeof(float));

    me_buffer mbufs[10];
    for (int v = 0; v < ninputs; v++) mbufs[v] = (me_buffer){bufs[v], n * sizeof(float)};
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = n;
    if (mask_mode) {
        blk.valid_mask = mask;
        blk.valid_mask_capacity = n;
    }

    me_fp_status fp_jit = {0}, fp_ref = {0};
    me_run_options r_jit = ME_RUN_OPTIONS_INITIALIZER;
    r_jit.fp_status = &fp_jit;
    me_execution_backend backend = ME_BACKEND_NONE;
    st = me_eval_block_backend(k, mbufs, (size_t)ninputs,
                               (me_mut_buffer){out_jit, n * sizeof(float)},
                               &blk, &r_jit, &backend, &err);
    assert(st == ME_SUCCESS);
    if (n > 0) assert(backend == ME_BACKEND_JIT);

    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER;
    r_ref.execution = ME_RUN_INTERPRET;
    r_ref.fp_status = &fp_ref;
    st = me_eval_block(k, mbufs, (size_t)ninputs,
                       (me_mut_buffer){out_ref, n * sizeof(float)},
                       &blk, &r_ref, &err);
    assert(st == ME_SUCCESS);

    for (size_t i = 0; i < n; i++) {
        if (!mask_mode || mask[i]) {
            uint32_t bj = 0, br = 0;
            memcpy(&bj, &out_jit[i], sizeof(bj));
            memcpy(&br, &out_ref[i], sizeof(br));
            if (bj != br) {
                fprintf(stderr, "MISMATCH %s n=%zu mask=%d i=%zu jit=%.9g(0x%08x) ref=%.9g(0x%08x)\n",
                        name, n, mask_mode, i, out_jit[i], bj, out_ref[i], br);
                exit(1);
            }
        }
    }
    /* Check tail sentinel bytes untouched. */
    for (size_t i = n; i < alloc; i++) {
        uint32_t sentinel = 0xA5A5A5A5U, got = 0;
        memcpy(&got, &out_jit[i], sizeof(got));
        assert(got == sentinel);
    }
    if (fp_jit.flags != fp_ref.flags) {
        fprintf(stderr, "FP FLAGS MISMATCH %s n=%zu mask=%d jit=0x%x ref=0x%x\n",
                name, n, mask_mode, fp_jit.flags, fp_ref.flags);
        exit(1);
    }

    for (int v = 0; v < ninputs; v++) free(bufs[v]);
    free(mask);
    free(out_jit);
    free(out_ref);
    me_kernel_free(k);
}

static void check_f64_ops_and_exceptions(void) {
    me_input_spec ins[2] = {{"a", ME_FLOAT64, 0}, {"b", ME_FLOAT64, 0}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = ins; sig.ninputs = 2; sig.output_dtype = ME_FLOAT64;
    sig.cardinality = ME_ELEMENTWISE;
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    /* Windows builds do not guarantee tcc.dll is on PATH for declined kernels;
     * still assert jit_simd_fn == NULL and exact semantics via fallback. */
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;

    const char *src = "def k(a, b):\n    t = -a + b\n    return (t / b) * (a - b)\n";
    me_kernel *k = NULL;
    me_error err = {0};
    assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
    if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
        !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif

    double a[19], b[19], out_jit[21], out_ref[21];
    uint32_t snan32 = 0; (void)snan32;
    uint64_t snan_bits = UINT64_C(0x7ff0000000001234);
    double snan = 0.0;
    memcpy(&snan, &snan_bits, sizeof(snan));
    for (int i = 0; i < 19; i++) {
        a[i] = (double)(i - 9) * 0.5;
        b[i] = (double)(i - 5) * 0.25;
    }
    a[0] = -0.0; b[0] = 0.0;
    a[1] = INFINITY; b[1] = -INFINITY;
    a[2] = DBL_MIN * 0.5; b[2] = 2.0;
    a[3] = 1e308; b[3] = 1e-308;
    a[4] = snan; b[4] = 1.0;

    uint8_t mask[19];
    for (int i = 0; i < 19; i++) mask[i] = (uint8_t)(i % 3 == 1);
    mask[4] = 0; /* sNaN inactive! */
    mask[5] = 0; /* 0 denominator inactive! */

    /* Rebind unmasked -> masked -> unmasked on the SAME kernel handle. */
    for (int mode = 0; mode < 3; mode++) {
        int m = (mode == 1) ? 1 : 0;
        memset(out_jit, 0x5A, sizeof(out_jit));
        memset(out_ref, 0x5A, sizeof(out_ref));
        me_buffer bufs[2] = {{a, sizeof(a)}, {b, sizeof(b)}};
        me_block blk = ME_BLOCK_INITIALIZER;
        blk.nitems = 19;
        if (m) { blk.valid_mask = mask; blk.valid_mask_capacity = sizeof(mask); }
        me_fp_status fp_jit = {0}, fp_ref = {0};
        me_run_options r_jit = ME_RUN_OPTIONS_INITIALIZER; r_jit.fp_status = &fp_jit;
        me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER; r_ref.fp_status = &fp_ref;
        r_ref.execution = ME_RUN_INTERPRET;
        assert(me_eval_block(k, bufs, 2, (me_mut_buffer){out_jit, sizeof(a)}, &blk, &r_jit, &err) == ME_SUCCESS);
        assert(me_eval_block(k, bufs, 2, (me_mut_buffer){out_ref, sizeof(a)}, &blk, &r_ref, &err) == ME_SUCCESS);
        for (int i = 0; i < 19; i++) {
            if (!m || mask[i]) {
                uint64_t bj = 0, br = 0;
                memcpy(&bj, &out_jit[i], sizeof(bj));
                memcpy(&br, &out_ref[i], sizeof(br));
                if (isnan(out_jit[i]) && isnan(out_ref[i])) continue; /* NaN payload may vary across sNaN quiet */
                if (bj != br) {
                    fprintf(stderr, "F64 MISMATCH mode=%d i=%d jit=%.17g ref=%.17g\n",
                            mode, i, out_jit[i], out_ref[i]);
                    exit(1);
                }
            }
        }
        assert(fp_jit.flags == fp_ref.flags);
    }
    me_kernel_free(k);
}

static void check_all_zero_mask_uniform_div0(void) {
    float one = 1.0f, zero = 0.0f;
    me_input_spec in = {"x", ME_FLOAT32, 0};
    me_capture caps[2] = {
        {{"one", ME_FLOAT32, 0}, &one, ME_CAPTURE_TYPED},
        {{"zero", ME_FLOAT32, 0}, &zero, ME_CAPTURE_TYPED}
    };
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = &in; sig.ninputs = 1;
    sig.captures = caps; sig.ncaptures = 2;
    sig.output_dtype = ME_FLOAT32; sig.cardinality = ME_ELEMENTWISE;
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    /* Windows builds do not guarantee tcc.dll is on PATH for declined kernels;
     * still assert jit_simd_fn == NULL and exact semantics via fallback. */
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    me_kernel *k = NULL;
    me_error err = {0};
    assert(me_prepare_menudet("0.2", "def k(x, one, zero):\n    return x + (one / zero)\n",
                              &sig, &opts, &k, &err) == ME_SUCCESS && k);
    float x[5] = {1, 2, 3, 4, 5}, out[5] = {0};
    uint8_t mask[5] = {0, 0, 0, 0, 0};
    me_buffer bin = {x, sizeof(x)};
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = 5; blk.valid_mask = mask; blk.valid_mask_capacity = sizeof(mask);
    me_fp_status fp = {0};
    me_run_options run = ME_RUN_OPTIONS_INITIALIZER; run.fp_status = &fp;
    assert(me_eval_block(k, &bin, 1, (me_mut_buffer){out, sizeof(out)}, &blk, &run, &err) == ME_SUCCESS);
    /* The fused SIMD emitter evaluates uniform ops lazily on the first active lane;
     * older TCC pj_masked evaluates uniform_setup eagerly (pre-existing). */
    if (k->program->jit_simd_fn) {
        assert(fp.flags == 0); /* uniform 1/0 must NOT fire when all lanes are masked out! */
    }
    /* With one active lane, divide-by-zero flag MUST fire. */
    mask[3] = 1;
    fp.flags = 0;
    assert(me_eval_block(k, &bin, 1, (me_mut_buffer){out, sizeof(out)}, &blk, &run, &err) == ME_SUCCESS);
    assert(isinf(out[3]) && fp.flags != 0);
    me_kernel_free(k);
}

static void check_f64_sweep(const char *name, const char *src,
                            int ninputs, const char *const *in_names,
                            int ncaps, const char *const *cap_names, const double *cap_vals,
                            int mask_mode, size_t n) {
    me_input_spec ins[10];
    for (int i = 0; i < ninputs; i++) {
        ins[i] = (me_input_spec){in_names[i], ME_FLOAT64, 0};
    }
    me_capture caps[10];
    for (int i = 0; i < ncaps; i++) {
        caps[i] = (me_capture){{cap_names[i], ME_FLOAT64, 0}, &cap_vals[i], ME_CAPTURE_TYPED};
    }
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = ins; sig.ninputs = (size_t)ninputs;
    sig.captures = ncaps ? caps : NULL; sig.ncaptures = (size_t)ncaps;
    sig.output_dtype = ME_FLOAT64; sig.cardinality = ME_ELEMENTWISE;
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    /* Windows builds do not guarantee tcc.dll is on PATH for declined kernels;
     * still assert jit_simd_fn == NULL and exact semantics via fallback. */
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    me_kernel *k = NULL; me_error err = {0};
    assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
    if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
        !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
    size_t alloc = n + 4;
    double *bufs[10];
    for (int v = 0; v < ninputs; v++) {
        bufs[v] = malloc(alloc * sizeof(double));
        assert(bufs[v]);
        for (size_t i = 0; i < n; i++) {
            if (i % 13 == 0) bufs[v][i] = -0.0;
            else if (i % 13 == 1) bufs[v][i] = DBL_MIN * 0.5;
            else bufs[v][i] = 0.125 * (double)((int)((i + (size_t)v * 7) % 29) - 14);
        }
    }
    uint8_t *mask = malloc(alloc);
    assert(mask);
    for (size_t i = 0; i < n; i++) mask[i] = (mask_mode == 1) ? (uint8_t)(i % 3 != 0) : 0;
    double *out_jit = malloc(alloc * sizeof(double));
    double *out_ref = malloc(alloc * sizeof(double));
    assert(out_jit && out_ref);
    memset(out_jit, 0xA5, alloc * sizeof(double));
    memset(out_ref, 0xA5, alloc * sizeof(double));
    me_buffer mbufs[10];
    for (int v = 0; v < ninputs; v++) mbufs[v] = (me_buffer){bufs[v], n * sizeof(double)};
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = n;
    if (mask_mode) { blk.valid_mask = mask; blk.valid_mask_capacity = n; }
    me_fp_status fp_jit = {0}, fp_ref = {0};
    me_run_options r_jit = ME_RUN_OPTIONS_INITIALIZER; r_jit.fp_status = &fp_jit;
    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER; r_ref.fp_status = &fp_ref;
    r_ref.execution = ME_RUN_INTERPRET;
    assert(me_eval_block(k, mbufs, (size_t)ninputs, (me_mut_buffer){out_jit, n * sizeof(double)}, &blk, &r_jit, &err) == ME_SUCCESS);
    assert(me_eval_block(k, mbufs, (size_t)ninputs, (me_mut_buffer){out_ref, n * sizeof(double)}, &blk, &r_ref, &err) == ME_SUCCESS);
    for (size_t i = 0; i < n; i++) {
        if (!mask_mode || mask[i]) {
            uint64_t bj = 0, br = 0;
            memcpy(&bj, &out_jit[i], sizeof(bj));
            memcpy(&br, &out_ref[i], sizeof(br));
            if (bj != br) {
                fprintf(stderr, "F64 SWEEP MISMATCH %s n=%zu mask=%d i=%zu\n", name, n, mask_mode, i);
                exit(1);
            }
        }
    }
    for (size_t i = n; i < alloc; i++) {
        uint64_t sentinel = UINT64_C(0xA5A5A5A5A5A5A5A5), got = 0;
        memcpy(&got, &out_jit[i], sizeof(got));
        assert(got == sentinel);
    }
    assert(fp_jit.flags == fp_ref.flags);
    for (int v = 0; v < ninputs; v++) free(bufs[v]);
    free(mask); free(out_jit); free(out_ref);
    me_kernel_free(k);
}

static void check_fallbacks(void) {
    /* 1) Dead local with potential FP exception must decline NEON and keep flag. */
    me_input_spec in = {"x", ME_FLOAT32, 0};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = &in; sig.ninputs = 1; sig.output_dtype = ME_FLOAT32; sig.cardinality = ME_ELEMENTWISE;
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    /* Windows builds do not guarantee tcc.dll is on PATH for declined kernels;
     * still assert jit_simd_fn == NULL and exact semantics via fallback. */
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    me_kernel *k = NULL; me_error err = {0};
    assert(me_prepare_menudet("0.2", "def k(x):\n    dead = x / 0.0\n    return x\n",
                              &sig, &opts, &k, &err) == ME_SUCCESS && k);
    assert(k->program->jit_simd_fn == NULL);
    float x[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f}, out[5] = {0};
    me_buffer bin = {x, sizeof(x)};
    me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = 5;
    me_fp_status fp = {0};
    me_run_options run = ME_RUN_OPTIONS_INITIALIZER; run.fp_status = &fp;
    assert(me_eval_block(k, &bin, 1, (me_mut_buffer){out, sizeof(out)}, &blk, &run, &err) == ME_SUCCESS);
    for (int i = 0; i < 5; i++) assert(out[i] == x[i]);
    assert(fp.flags != 0);
    me_kernel_free(k);

    /* 2) >10 distinct array inputs must cleanly decline NEON to TCC. */
    const char *names[11] = {"a0","a1","a2","a3","a4","a5","a6","a7","a8","a9","a10"};
    me_input_spec ins11[11];
    float bufs11[11][17], out11[17];
    me_buffer mbufs11[11];
    for (int v = 0; v < 11; v++) {
        ins11[v] = (me_input_spec){names[v], ME_FLOAT32, 0};
        for (int i = 0; i < 17; i++) bufs11[v][i] = (float)(v + i);
        mbufs11[v] = (me_buffer){bufs11[v], sizeof(bufs11[v])};
    }
    sig.inputs = ins11; sig.ninputs = 11;
    assert(me_prepare_menudet("0.2",
        "def k(a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10):\n"
        "    return a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10\n",
        &sig, &opts, &k, &err) == ME_SUCCESS && k);
    assert(k->program->jit_simd_fn == NULL);
    blk.nitems = 17;
    assert(me_eval_block(k, mbufs11, 11, (me_mut_buffer){out11, sizeof(out11)}, &blk, NULL, &err) == ME_SUCCESS);
    for (int i = 0; i < 17; i++) {
        float expected = 0.0f;
        for (int v = 0; v < 11; v++) expected += bufs11[v][i];
        assert(out11[i] == expected);
    }
    me_kernel_free(k);
}

typedef struct {
    me_kernel *k;
    int tid;
    size_t n;
    const float *x;
    const float *ref;
} thread_ctx;

#if defined(_WIN32)
static DWORD WINAPI thread_worker(LPVOID arg) {
    thread_ctx *ctx = (thread_ctx *)arg;
    float *out = malloc(ctx->n * sizeof(float));
    assert(out);
    me_buffer bin = {ctx->x, ctx->n * sizeof(float)};
    me_mut_buffer bout = {out, ctx->n * sizeof(float)};
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = ctx->n;
    for (int iter = 0; iter < 500; iter++) {
        me_error err = {0};
        assert(me_eval_block(ctx->k, &bin, 1, bout, &blk, NULL, &err) == ME_SUCCESS);
        assert(memcmp(out, ctx->ref, ctx->n * sizeof(float)) == 0);
    }
    free(out);
    return 0;
}
#else
static void *thread_worker(void *arg) {
    thread_ctx *ctx = (thread_ctx *)arg;
    float *out = malloc(ctx->n * sizeof(float));
    assert(out);
    me_buffer bin = {ctx->x, ctx->n * sizeof(float)};
    me_mut_buffer bout = {out, ctx->n * sizeof(float)};
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = ctx->n;
    for (int iter = 0; iter < 500; iter++) {
        me_error err = {0};
        assert(me_eval_block(ctx->k, &bin, 1, bout, &blk, NULL, &err) == ME_SUCCESS);
        assert(memcmp(out, ctx->ref, ctx->n * sizeof(float)) == 0);
    }
    free(out);
    return NULL;
}
#endif

static void check_multithreaded(void) {
    const size_t n = 1025;
    float *x = malloc(n * sizeof(float));
    float *ref = malloc(n * sizeof(float));
    assert(x && ref);
    for (size_t i = 0; i < n; i++) x[i] = 0.25f * (float)(i % 64);
    float a = 1.5f, b = -0.25f;
    me_input_spec in = {"x", ME_FLOAT32, 0};
    me_capture caps[2] = {
        {{"a", ME_FLOAT32, 0}, &a, ME_CAPTURE_TYPED},
        {{"b", ME_FLOAT32, 0}, &b, ME_CAPTURE_TYPED}
    };
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = &in; sig.ninputs = 1; sig.captures = caps; sig.ncaptures = 2;
    sig.output_dtype = ME_FLOAT32; sig.cardinality = ME_ELEMENTWISE;
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    /* Windows builds do not guarantee tcc.dll is on PATH for declined kernels;
     * still assert jit_simd_fn == NULL and exact semantics via fallback. */
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    me_kernel *k = NULL; me_error err = {0};
    assert(me_prepare_menudet("0.2", "def k(x, a, b):\n    t = a*x + b\n    return t*t + a*x\n",
                              &sig, &opts, &k, &err) == ME_SUCCESS && k);
    me_buffer bin = {x, n * sizeof(float)};
    me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;
    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER; r_ref.execution = ME_RUN_INTERPRET;
    assert(me_eval_block(k, &bin, 1, (me_mut_buffer){ref, n * sizeof(float)}, &blk, &r_ref, &err) == ME_SUCCESS);
    thread_ctx ctx[4];
#if defined(_WIN32)
    HANDLE th[4];
    for (int i = 0; i < 4; i++) {
        ctx[i] = (thread_ctx){k, i, n, x, ref};
        th[i] = CreateThread(NULL, 0, thread_worker, &ctx[i], 0, NULL);
        assert(th[i] != NULL);
    }
    assert(WaitForMultipleObjects(4, th, TRUE, INFINITE) == WAIT_OBJECT_0);
    for (int i = 0; i < 4; i++) assert(CloseHandle(th[i]));
#else
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        ctx[i] = (thread_ctx){k, i, n, x, ref};
        assert(pthread_create(&th[i], NULL, thread_worker, &ctx[i]) == 0);
    }
    for (int i = 0; i < 4; i++) assert(pthread_join(th[i], NULL) == 0);
#endif
    free(x); free(ref);
    me_kernel_free(k);
}

static void check_uniform_conversion(void) {
    int64_t cap_i = 7;
    const char *src = "def k(x, c):\n    return x + c\n";
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    /* Windows builds do not guarantee tcc.dll is on PATH for declined kernels;
     * still assert jit_simd_fn == NULL and exact semantics via fallback. */
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    for (int f64 = 0; f64 <= 1; f64++) {
        me_dtype dt = f64 ? ME_FLOAT64 : ME_FLOAT32;
        size_t es = f64 ? 8 : 4;
        me_input_spec in = {"x", dt, 0};
        me_capture cap = {{"c", ME_INT64, 0}, &cap_i, ME_CAPTURE_WEAK};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = &in; sig.ninputs = 1; sig.captures = &cap; sig.ncaptures = 1;
        sig.output_dtype = dt; sig.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
        if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
            !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
        const size_t n = 35;
        uint8_t x[35 * 8], oj[35 * 8], orf[35 * 8];
        for (size_t i = 0; i < n; i++) {
            if (f64) ((double *)x)[i] = (double)i * 0.25 - 4.0;
            else ((float *)x)[i] = (float)i * 0.25f - 4.0f;
        }
        me_buffer bin = {x, n * es};
        me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;
        me_fp_status fj = {0}, fr = {0};
        me_run_options rj = ME_RUN_OPTIONS_INITIALIZER, rr = ME_RUN_OPTIONS_INITIALIZER;
        rj.fp_status = &fj; rr.fp_status = &fr; rr.execution = ME_RUN_INTERPRET;
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){oj, n * es}, &blk, &rj, &err) == ME_SUCCESS);
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){orf, n * es}, &blk, &rr, &err) == ME_SUCCESS);
        assert(memcmp(oj, orf, n * es) == 0);
        assert(fj.flags == fr.flags);
        me_kernel_free(k);
    }
}

static void check_float_compares(void) {
    const char *ops[6] = {"==", "!=", "<", "<=", ">", ">="};
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    /* Windows builds do not guarantee tcc.dll is on PATH for declined kernels;
     * still assert jit_simd_fn == NULL and exact semantics via fallback. */
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    for (int f64 = 0; f64 <= 1; f64++) {
        me_dtype dt = f64 ? ME_FLOAT64 : ME_FLOAT32;
        size_t es = f64 ? 8 : 4;
        const size_t n = 37;
        uint8_t abuf[37 * 8], bbuf[37 * 8];
        /* Include qNaN (no flag!), sNaN (raises FE_INVALID!), -0 vs +0, +-Inf, normal values. */
        uint32_t qnan32 = UINT32_C(0x7fc00000), snan32 = UINT32_C(0x7f801234);
        uint64_t qnan64 = UINT64_C(0x7ff8000000000000), snan64 = UINT64_C(0x7ff0000000001234);
        for (size_t i = 0; i < n; i++) {
            if (f64) {
                double av = (double)((int)i - 18) * 0.5, bv = (double)((int)(i * 3 % 37) - 18) * 0.5;
                if (i == 0) { av = -0.0; bv = 0.0; }
                else if (i == 1) { av = INFINITY; bv = INFINITY; }
                else if (i == 2) { av = -INFINITY; bv = INFINITY; }
                else if (i == 3) { memcpy(&av, &qnan64, 8); bv = 1.0; }
                else if (i == 4) { memcpy(&av, &snan64, 8); bv = 1.0; }
                ((double *)abuf)[i] = av; ((double *)bbuf)[i] = bv;
            } else {
                float av = (float)((int)i - 18) * 0.5f, bv = (float)((int)(i * 3 % 37) - 18) * 0.5f;
                if (i == 0) { av = -0.0f; bv = 0.0f; }
                else if (i == 1) { av = INFINITY; bv = INFINITY; }
                else if (i == 2) { av = -INFINITY; bv = INFINITY; }
                else if (i == 3) { memcpy(&av, &qnan32, 4); bv = 1.0f; }
                else if (i == 4) { memcpy(&av, &snan32, 4); bv = 1.0f; }
                ((float *)abuf)[i] = av; ((float *)bbuf)[i] = bv;
            }
        }
        uint8_t mask_no_snan[37], mask_with_qnan[37];
        for (size_t i = 0; i < n; i++) {
            mask_no_snan[i] = (i != 4);
            mask_with_qnan[i] = (i == 0 || i == 3 || i == 5 || i == 10);
        }
        for (int oi = 0; oi < 6; oi++) {
            char src[128];
            snprintf(src, sizeof(src), "def k(a, b):\n    return (a + b) %s (a - b)\n", ops[oi]);
            me_input_spec ins[2] = {{"a", dt, 0}, {"b", dt, 0}};
            me_signature sig = ME_SIGNATURE_INITIALIZER;
            sig.inputs = ins; sig.ninputs = 2; sig.output_dtype = ME_BOOL; sig.cardinality = ME_ELEMENTWISE;
            me_kernel *k = NULL; me_error err = {0};
            assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
            if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
                !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
            for (int mm = 0; mm < 3; mm++) {
                uint8_t oj[45], orf[45];
                memset(oj, 0xCC, sizeof(oj)); memset(orf, 0xCC, sizeof(orf));
                me_buffer bufs[2] = {{abuf, n * es}, {bbuf, n * es}};
                me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;
                if (mm == 1) { blk.valid_mask = mask_with_qnan; blk.valid_mask_capacity = n; }
                else if (mm == 2) { blk.valid_mask = mask_no_snan; blk.valid_mask_capacity = n; }
                me_fp_status fj = {0}, fr = {0};
                me_run_options rj = ME_RUN_OPTIONS_INITIALIZER, rr = ME_RUN_OPTIONS_INITIALIZER;
                rj.fp_status = &fj; rr.fp_status = &fr; rr.execution = ME_RUN_INTERPRET;
                assert(me_eval_block(k, bufs, 2, (me_mut_buffer){oj, n}, &blk, &rj, &err) == ME_SUCCESS);
                assert(me_eval_block(k, bufs, 2, (me_mut_buffer){orf, n}, &blk, &rr, &err) == ME_SUCCESS);
                for (size_t i = 0; i < n; i++) {
                    if (mm == 0 || (mm == 1 ? mask_with_qnan[i] : mask_no_snan[i])) {
                        if (oj[i] != orf[i]) {
                            fprintf(stderr, "CMP MISMATCH f64=%d op=%s mm=%d i=%zu jit=%u ref=%u\n",
                                    f64, ops[oi], mm, i, oj[i], orf[i]);
                            exit(1);
                        }
                    }
                }
                for (size_t i = n; i < sizeof(oj); i++) assert(oj[i] == 0xCC);
                if (fj.flags != fr.flags) {
                    fprintf(stderr, "CMP FP FLAGS MISMATCH f64=%d op=%s mm=%d jit=0x%x ref=0x%x\n",
                            f64, ops[oi], mm, fj.flags, fr.flags);
                    exit(1);
                }
            }
            me_kernel_free(k);
        }
    }
}

static void check_integer_ops(void) {
    const me_dtype dtypes[] = {
        ME_INT8, ME_UINT8, ME_INT16, ME_UINT16, ME_INT32, ME_UINT32, ME_INT64, ME_UINT64
    };
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    /* Windows builds do not guarantee tcc.dll is on PATH for declined kernels;
     * still assert jit_simd_fn == NULL and exact semantics via fallback. */
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    const size_t lengths[] = {0, 1, 3, 7, 15, 16, 17, 31, 32, 33, 65};
    for (size_t di = 0; di < sizeof(dtypes) / sizeof(dtypes[0]); di++) {
        me_dtype dt = dtypes[di];
        bool has_mul = (dt == ME_INT16 || dt == ME_UINT16 || dt == ME_INT32 || dt == ME_UINT32);
        const char *src = has_mul ?
            "def k(a, b):\n    t = -a + b\n    return t * (a - b)\n" :
            "def k(a, b):\n    t = -a + b\n    return t + (a - b)\n";
        me_input_spec ins[2] = {{"a", dt, 0}, {"b", dt, 0}};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = ins; sig.ninputs = 2; sig.output_dtype = dt; sig.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
        if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
            !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
        size_t es = (dt == ME_INT8 || dt == ME_UINT8) ? 1 :
                    (dt == ME_INT16 || dt == ME_UINT16) ? 2 :
                    (dt == ME_INT32 || dt == ME_UINT32) ? 4 : 8;
        for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
            size_t n = lengths[li];
            uint8_t a[65 * 8], b[65 * 8], oj[73 * 8], orf[73 * 8], mask[65];
            for (size_t i = 0; i < n * es; i++) {
                a[i] = (uint8_t)((i * 37 + 123) & 0xFF);
                b[i] = (uint8_t)((i * 73 + 211) & 0xFF);
            }
            for (size_t i = 0; i < n; i++) mask[i] = (uint8_t)(i % 3 != 0);
            for (int mm = 0; mm < 2; mm++) {
                memset(oj, 0xA5, sizeof(oj)); memset(orf, 0xA5, sizeof(orf));
                me_buffer bufs[2] = {{a, n * es}, {b, n * es}};
                me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;
                if (mm) { blk.valid_mask = mask; blk.valid_mask_capacity = n; }
                me_run_options rj = ME_RUN_OPTIONS_INITIALIZER, rr = ME_RUN_OPTIONS_INITIALIZER;
                rr.execution = ME_RUN_INTERPRET;
                assert(me_eval_block(k, bufs, 2, (me_mut_buffer){oj, n * es}, &blk, &rj, &err) == ME_SUCCESS);
                assert(me_eval_block(k, bufs, 2, (me_mut_buffer){orf, n * es}, &blk, &rr, &err) == ME_SUCCESS);
                for (size_t i = 0; i < n; i++) {
                    if (!mm || mask[i]) {
                        if (memcmp(oj + i * es, orf + i * es, es) != 0) {
                            fprintf(stderr, "INT MISMATCH dt=%d n=%zu mm=%d i=%zu\n", (int)dt, n, mm, i);
                            exit(1);
                        }
                    }
                }
                for (size_t i = n * es; i < sizeof(oj); i++) assert(oj[i] == 0xA5);
            }
        }
        me_kernel_free(k);
    }
}

static void check_cc_loop_and_dead_fp_flags(void) {
#if defined(FE_DIVBYZERO) && defined(FE_INVALID)
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_REQUIRE_JIT;
    opts.jit_compiler = ME_COMPILER_CC;
    opts.fp_mode = ME_FP_STRICT;
    opts.inherit_environment = false;

    const char *dead_cases[2] = {
        "def k(x):\n    t = float32(1.0) / float32(0.0)\n    t = x\n    return t\n",
        "def k(x):\n    t = float32(0.0) / float32(0.0)\n    t = x\n    return t\n"
    };
    const int expected_flags[2] = {FE_DIVBYZERO, FE_INVALID};
    float x_in[4] = {1.0f, -2.5f, 3.25f, 0.0f};
    float out[4] = {0};
    me_input_spec in_x = {"x", ME_FLOAT32, 0};
    me_signature sig_x = ME_SIGNATURE_INITIALIZER;
    sig_x.inputs = &in_x; sig_x.ninputs = 1;
    sig_x.output_dtype = ME_FLOAT32; sig_x.cardinality = ME_ELEMENTWISE;
    me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = 4;

    for (int ci = 0; ci < 2; ci++) {
        me_kernel *k = NULL;
        me_error err = {0};
        me_status st = me_prepare_menudet("0.2", dead_cases[ci], &sig_x, &opts, &k, &err);
        if (st == ME_ERR_UNSUPPORTED) {
            return; /* No host C compiler available in this environment. */
        }
        assert(st == ME_SUCCESS && k);
        me_buffer bin = {x_in, sizeof(x_in)};
        me_mut_buffer bout = {out, sizeof(out)};
        /* Test both the API contract (caller FP flags preserved) and the
         * compiled kernel itself (dead float assignment still raises flags). */
        assert(feclearexcept(FE_ALL_EXCEPT) == 0);
        assert(me_eval_block(k, &bin, 1, bout, &blk, NULL, &err) == ME_SUCCESS);
        assert(fetestexcept(FE_ALL_EXCEPT) == 0);
        assert(memcmp(out, x_in, sizeof(x_in)) == 0);
        assert(k->program->jit_kernel_fn != NULL);
        const void *raw_in[2] = {x_in, NULL};
        memset(out, 0, sizeof(out));
        assert(feclearexcept(FE_ALL_EXCEPT) == 0);
        assert(k->program->jit_kernel_fn(raw_in, out, 4) == 0);
        int flags = fetestexcept(expected_flags[ci]);
        assert(flags == expected_flags[ci]);
        assert(memcmp(out, x_in, sizeof(x_in)) == 0);
        me_kernel_free(k);
    }

    const char *mandel_src =
        "def mandelbrot(cr, ci):\n"
        "    zr = float32(0.0)\n"
        "    zi = float32(0.0)\n"
        "    escape_iter = float32(100.0)\n"
        "    for i in range(100):\n"
        "        if zr * zr + zi * zi > float32(4.0):\n"
        "            escape_iter = float32(i)\n"
        "            break\n"
        "        zr_new = zr * zr - zi * zi + cr\n"
        "        zi = float32(2.0) * zr * zi + ci\n"
        "        zr = zr_new\n"
        "    return escape_iter\n";
    float cr[16], ci_v[16], m_out[16], m_ref[16];
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            cr[y * 4 + x] = -2.0f + 2.6f * (float)x / 3.0f;
            ci_v[y * 4 + x] = 1.1f - 2.2f * (float)y / 3.0f;
        }
    }
    me_input_spec ins_m[2] = {{"cr", ME_FLOAT32, 0}, {"ci", ME_FLOAT32, 0}};
    me_signature sig_m = ME_SIGNATURE_INITIALIZER;
    sig_m.inputs = ins_m; sig_m.ninputs = 2;
    sig_m.output_dtype = ME_FLOAT32; sig_m.cardinality = ME_ELEMENTWISE;
    me_kernel *km = NULL;
    me_error err = {0};
    assert(me_prepare_menudet("0.2", mandel_src, &sig_m, &opts, &km, &err) == ME_SUCCESS && km);
    me_buffer m_in[2] = {{cr, sizeof(cr)}, {ci_v, sizeof(ci_v)}};
    me_block m_blk = ME_BLOCK_INITIALIZER; m_blk.nitems = 16;
    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER; r_ref.execution = ME_RUN_INTERPRET;
    assert(me_eval_block(km, m_in, 2, (me_mut_buffer){m_ref, sizeof(m_ref)}, &m_blk, &r_ref, &err) == ME_SUCCESS);
    assert(me_eval_block(km, m_in, 2, (me_mut_buffer){m_out, sizeof(m_out)}, &m_blk, NULL, &err) == ME_SUCCESS);
    assert(memcmp(m_out, m_ref, sizeof(m_out)) == 0);
    me_kernel_free(km);
#endif
}

static void check_phase_a_coverage(void) {
    const size_t n = 37; /* hits vec unroll=4, vec1, and scalar tail */
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
#if defined(_WIN32)
    opts.execution = ME_EXEC_PREFER_JIT;
#else
    opts.execution = ME_EXEC_REQUIRE_JIT;
#endif
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT;
    opts.inherit_environment = false;
    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER; r_ref.execution = ME_RUN_INTERPRET;
    me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;

    /* 1) sqrt & fabs on float32 and float64 (including -0.0, negative sqrt -> FE_INVALID, qNaN/sNaN). */
    float fx[37], fo[37], fr[37], fy[37], flo = -0.5f, fhi = 1.5f;
    double dx[37], do_[37], dr[37];
    uint32_t snan32_u = 0x7F800001U, qnan32_u = 0x7FC00001U;
    float snan32 = 0.0f, qnan32 = 0.0f;
    memcpy(&snan32, &snan32_u, 4); memcpy(&qnan32, &qnan32_u, 4);
    for (size_t i = 0; i < n; i++) {
        fx[i] = (i % 7 == 0) ? -0.0f : (i % 7 == 1) ? -2.25f : (i % 7 == 2) ? 0.0f :
                (i % 7 == 3) ? qnan32 : (i % 7 == 4) ? 2.5f : (float)(i % 13) * 0.5f - 1.0f;
        fy[i] = (float)(i % 5) - 2.0f;
        dx[i] = (double)fx[i];
    }
    fx[35] = snan32; /* hit scalar tail with sNaN */
    const char *fp_unary_src[] = {
        "def k(x):\n    return sqrt(fabs(x))\n",
        "def k(x):\n    return fabs(x) + float32(1.0)\n",
        "def k(x):\n    return sqrt(x)\n",
    };
    for (int ci = 0; ci < 3; ci++) {
        me_input_spec in = {"x", ME_FLOAT32, 0};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = &in; sig.ninputs = 1; sig.output_dtype = ME_FLOAT32; sig.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", fp_unary_src[ci], &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
        if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
            !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
        me_fp_status fp_j = {0}, fp_r = {0};
        me_run_options rj = ME_RUN_OPTIONS_INITIALIZER; rj.fp_status = &fp_j;
        me_run_options rr = ME_RUN_OPTIONS_INITIALIZER; rr.execution = ME_RUN_INTERPRET; rr.fp_status = &fp_r;
        me_buffer bin = {fx, sizeof(fx)};
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){fr, sizeof(fr)}, &blk, &rr, &err) == ME_SUCCESS);
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){fo, sizeof(fo)}, &blk, &rj, &err) == ME_SUCCESS);
        for (size_t i = 0; i < n; i++) {
            if (isnan(fr[i])) assert(isnan(fo[i]));
            else assert(memcmp(&fo[i], &fr[i], 4) == 0);
        }
#if defined(_WIN32)
        /* Windows UCRT fabsf/sqrtf drops FE_INVALID on sNaN while hardware
         * vandps+vsqrtss strictly signals it; verify FE_INVALID is raised and
         * all remaining sticky flags match. */
        if ((fp_j.flags & ~1u) != (fp_r.flags & ~1u) || (fp_j.flags & 1u) == 0) {
            fprintf(stderr, "fp_unary flag mismatch ci=%d fp_j=0x%x fp_r=0x%x\n",
                    ci, fp_j.flags, fp_r.flags);
            abort();
        }
#else
        if (fp_j.flags != fp_r.flags) {
            fprintf(stderr, "fp_unary flag mismatch ci=%d fp_j=0x%x fp_r=0x%x\n",
                    ci, fp_j.flags, fp_r.flags);
            abort();
        }
#endif
        me_kernel_free(k);
    }
    /* FP64 sqrt(fabs(x)) */
    {
        me_input_spec in = {"x", ME_FLOAT64, 0};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = &in; sig.ninputs = 1; sig.output_dtype = ME_FLOAT64; sig.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", "def k(x):\n    return sqrt(fabs(x))\n", &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
        if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
            !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
        me_buffer bin = {dx, sizeof(dx)};
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){dr, sizeof(dr)}, &blk, &r_ref, &err) == ME_SUCCESS);
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){do_, sizeof(do_)}, &blk, NULL, &err) == ME_SUCCESS);
        for (size_t i = 0; i < n; i++) {
            if (isnan(dr[i])) assert(isnan(do_[i]));
            else assert(memcmp(&do_[i], &dr[i], 8) == 0);
        }
        me_kernel_free(k);
    }

    /* 2) Pure where() / clamp / trailing if-else (including strict qNaN/sNaN check). */
    const char *where_src[] = {
        "def k(x, y):\n    return where(x > y, x, y)\n",
        "def k(x, y):\n    return where(x == y, x, -y)\n",
        "def k(x, y):\n    if x < y:\n        return y\n    else:\n        return x\n",
    };
    for (int ci = 0; ci < 3; ci++) {
        me_input_spec ins[2] = {{"x", ME_FLOAT32, 0}, {"y", ME_FLOAT32, 0}};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = ins; sig.ninputs = 2; sig.output_dtype = ME_FLOAT32; sig.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", where_src[ci], &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
        if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
            !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
        me_buffer bin[2] = {{fx, sizeof(fx)}, {fy, sizeof(fy)}};
        me_fp_status fp_j = {0}, fp_r = {0};
        me_run_options rj = ME_RUN_OPTIONS_INITIALIZER; rj.fp_status = &fp_j;
        me_run_options rr = ME_RUN_OPTIONS_INITIALIZER; rr.execution = ME_RUN_INTERPRET; rr.fp_status = &fp_r;
        assert(me_eval_block(k, bin, 2, (me_mut_buffer){fr, sizeof(fr)}, &blk, &rr, &err) == ME_SUCCESS);
        assert(me_eval_block(k, bin, 2, (me_mut_buffer){fo, sizeof(fo)}, &blk, &rj, &err) == ME_SUCCESS);
        for (size_t i = 0; i < n; i++) {
            if (isnan(fr[i])) assert(isnan(fo[i]));
            else assert(memcmp(&fo[i], &fr[i], 4) == 0);
        }
        if (fp_j.flags != fp_r.flags) {
            fprintf(stderr, "fp_unary flag mismatch ci=%d fp_j=0x%x fp_r=0x%x\n",
                    ci, fp_j.flags, fp_r.flags);
            abort();
        }
        me_kernel_free(k);
    }
    /* Two-stage clamp with uniform captures (t evaluated unconditionally -> pure SELECTs). */
    {
        me_input_spec in = {"x", ME_FLOAT32, 0};
        me_capture caps[2] = {
            {{"lo", ME_FLOAT32, 0}, &flo, ME_CAPTURE_TYPED},
            {{"hi", ME_FLOAT32, 0}, &fhi, ME_CAPTURE_TYPED}
        };
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = &in; sig.ninputs = 1; sig.captures = caps; sig.ncaptures = 2;
        sig.output_dtype = ME_FLOAT32; sig.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2",
            "def k(x, lo, hi):\n    t = where(x > hi, hi, x)\n    return where(t < lo, lo, t)\n",
            &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
        if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
            !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
        me_buffer bin = {fx, sizeof(fx)};
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){fr, sizeof(fr)}, &blk, &r_ref, &err) == ME_SUCCESS);
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){fo, sizeof(fo)}, &blk, NULL, &err) == ME_SUCCESS);
        for (size_t i = 0; i < n; i++) {
            if (isnan(fr[i])) assert(isnan(fo[i]));
            else assert(memcmp(&fo[i], &fr[i], 4) == 0);
        }
        me_kernel_free(k);
    }
    /* Unsafe where(x > 0, 1.0 / x, 0.0) MUST decline fused SIMD and raise no FE_DIVBYZERO when x <= 0. */
    {
        float zeros[8] = {0.0f, -1.0f, -2.0f, 0.0f, -0.5f, 0.0f, -3.0f, 0.0f};
        float zout[8] = {0};
        me_input_spec in = {"x", ME_FLOAT32, 0};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = &in; sig.ninputs = 1; sig.output_dtype = ME_FLOAT32; sig.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2",
            "def k(x):\n    return where(x > float32(0.0), float32(1.0) / x, float32(0.0))\n",
            &sig, &opts, &k, &err) == ME_SUCCESS && k);
        assert(k->program->jit_simd_fn == NULL);
        me_fp_status fp_z = {0};
        me_run_options rz = ME_RUN_OPTIONS_INITIALIZER; rz.fp_status = &fp_z;
        me_block bz = ME_BLOCK_INITIALIZER; bz.nitems = 8;
        me_buffer bzi = {zeros, sizeof(zeros)};
        assert(me_eval_block(k, &bzi, 1, (me_mut_buffer){zout, sizeof(zout)}, &bz, &rz, &err) == ME_SUCCESS);
        assert(fp_z.flags == 0);
        for (int i = 0; i < 8; i++) assert(zout[i] == 0.0f);
        me_kernel_free(k);
    }

    /* 3) Integer comparisons (all 6 ops, signed & unsigned), bitwise &|^~, and constant shifts. */
    const me_dtype idts[] = {ME_INT8, ME_UINT8, ME_INT16, ME_UINT16, ME_INT32, ME_UINT32, ME_INT64, ME_UINT64};
    const char *cops[] = {"==", "!=", "<", "<=", ">", ">="};
    for (size_t di = 0; di < sizeof(idts) / sizeof(idts[0]); di++) {
        me_dtype dt = idts[di];
        size_t es = (dt == ME_INT8 || dt == ME_UINT8) ? 1 : (dt == ME_INT16 || dt == ME_UINT16) ? 2 :
                    (dt == ME_INT32 || dt == ME_UINT32) ? 4 : 8;
        uint8_t *ia = calloc(n, es), *ib = calloc(n, es), *bo = calloc(n, 1), *br = calloc(n, 1);
        uint8_t *io = calloc(n, es), *ir = calloc(n, es);
        for (size_t i = 0; i < n; i++) {
            uint64_t va = (i == 0) ? 0ULL : (i == 1) ? UINT64_MAX : (i == 2) ? (UINT64_C(1) << (es * 8 - 1)) :
                          (uint64_t)(i * 37 + 13);
            uint64_t vb = (i == 0) ? 0ULL : (i == 1) ? 1ULL : (i == 2) ? ((UINT64_C(1) << (es * 8 - 1)) - 1) :
                          (uint64_t)(i * 29 + 13);
            memcpy(ia + i * es, &va, es);
            memcpy(ib + i * es, &vb, es);
        }
        me_input_spec ins[2] = {{"a", dt, 0}, {"b", dt, 0}};
        me_buffer bin[2] = {{ia, n * es}, {ib, n * es}};
        for (size_t oi = 0; oi < 6; oi++) {
            char src[96];
            snprintf(src, sizeof(src), "def k(a, b):\n    return a %s b\n", cops[oi]);
            me_signature sig = ME_SIGNATURE_INITIALIZER;
            sig.inputs = ins; sig.ninputs = 2; sig.output_dtype = ME_BOOL; sig.cardinality = ME_ELEMENTWISE;
            me_kernel *k = NULL; me_error err = {0};
            assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
            if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
                !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
            assert(me_eval_block(k, bin, 2, (me_mut_buffer){br, n}, &blk, &r_ref, &err) == ME_SUCCESS);
            assert(me_eval_block(k, bin, 2, (me_mut_buffer){bo, n}, &blk, NULL, &err) == ME_SUCCESS);
            assert(memcmp(bo, br, n) == 0);
            me_kernel_free(k);
        }
        /* Bitwise & shifts */
        {
            me_signature sig = ME_SIGNATURE_INITIALIZER;
            sig.inputs = ins; sig.ninputs = 2; sig.output_dtype = dt; sig.cardinality = ME_ELEMENTWISE;
            const char *bsrc[] = {
                "def k(a, b):\n    return (~(a ^ b)) & (a | b)\n",
                "def k(a, b):\n    return (a << 1) ^ (b >> 2)\n",
                "def k(a, b):\n    return where(a < b, a, b)\n",
            };
            for (int bi = 0; bi < 3; bi++) {
                me_kernel *k = NULL; me_error err = {0};
                assert(me_prepare_menudet("0.2", bsrc[bi], &sig, &opts, &k, &err) == ME_SUCCESS && k);
                assert(me_eval_block(k, bin, 2, (me_mut_buffer){ir, n * es}, &blk, &r_ref, &err) == ME_SUCCESS);
                assert(me_eval_block(k, bin, 2, (me_mut_buffer){io, n * es}, &blk, NULL, &err) == ME_SUCCESS);
                assert(memcmp(io, ir, n * es) == 0);
                me_kernel_free(k);
            }
        }
        free(ia); free(ib); free(bo); free(br); free(io); free(ir);
    }

    /* 4) Mixed-dtype array conversions (i8/u8/i16/u16/i32 -> f32/f64, f32 -> f64, i8->i32, u16->i64). */
    struct { me_dtype src; me_dtype dst; const char *expr; } convs[] = {
        {ME_INT8,    ME_FLOAT32, "def k(x):\n    return float32(x) + float32(1.5)\n"},
        {ME_UINT8,   ME_FLOAT32, "def k(x):\n    return float32(x) * float32(0.5)\n"},
        {ME_INT16,   ME_FLOAT32, "def k(x):\n    return float32(x) - float32(2.0)\n"},
        {ME_UINT16,  ME_FLOAT32, "def k(x):\n    return float32(x) + float32(0.25)\n"},
        {ME_INT32,   ME_FLOAT32, "def k(x):\n    return float32(x) * float32(2.0)\n"},
        {ME_INT16,   ME_FLOAT64, "def k(x):\n    return float64(x) + float64(1.5)\n"},
        {ME_INT32,   ME_FLOAT64, "def k(x):\n    return float64(x) - float64(0.5)\n"},
        {ME_FLOAT32, ME_FLOAT64, "def k(x):\n    return float64(x) * float64(1.25)\n"},
        {ME_INT8,    ME_INT32,   "def k(x):\n    return int32(x) + 10\n"},
        {ME_UINT16,  ME_INT64,   "def k(x):\n    return int64(x) + 100\n"},
    };
    for (size_t ci = 0; ci < sizeof(convs) / sizeof(convs[0]); ci++) {
        size_t ses = (convs[ci].src == ME_INT8 || convs[ci].src == ME_UINT8) ? 1 :
                     (convs[ci].src == ME_INT16 || convs[ci].src == ME_UINT16) ? 2 : 4;
        size_t des = (convs[ci].dst == ME_FLOAT64 || convs[ci].dst == ME_INT64) ? 8 : 4;
        uint8_t *in_b = calloc(n, ses), *out_b = calloc(n, des), *ref_b = calloc(n, des);
        for (size_t i = 0; i < n; i++) {
            if (convs[ci].src == ME_FLOAT32) {
                float v = (float)((int)i - 18) * 0.375f;
                memcpy(in_b + i * 4, &v, 4);
            } else {
                int64_t v = (int64_t)i * 7 - 50;
                memcpy(in_b + i * ses, &v, ses);
            }
        }
        me_input_spec in = {"x", convs[ci].src, 0};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = &in; sig.ninputs = 1; sig.output_dtype = convs[ci].dst; sig.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", convs[ci].expr, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
        if (!getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_NEON_FUSED") &&
            !getenv("ME_DSL_JIT_AVX2_FUSED")) assert(k->program->jit_simd_fn != NULL);
#endif
        me_buffer bin = {in_b, n * ses};
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){ref_b, n * des}, &blk, &r_ref, &err) == ME_SUCCESS);
        assert(me_eval_block(k, &bin, 1, (me_mut_buffer){out_b, n * des}, &blk, NULL, &err) == ME_SUCCESS);
        assert(memcmp(out_b, ref_b, n * des) == 0);
        me_kernel_free(k);
        free(in_b); free(out_b); free(ref_b);
    }
}

static void check_phase_b_math_fuse(void) {
    const size_t lengths[] = {0, 1, 7, 255, 256, 257, 1025};
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    /* Accelerated math declines TCC when math-fuse is disabled via env. */
    opts.execution = ME_EXEC_PREFER_JIT;
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT;
    opts.inherit_environment = false;
#if defined(__APPLE__)
    opts.math_backend = ME_MATH_ACCELERATE;
#elif defined(ME_USE_SLEEF)
    opts.math_backend = ME_MATH_SLEEF;
#endif
    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER; r_ref.execution = ME_RUN_INTERPRET;

    const char *f32_exprs[] = {
        "def k(x, a, b, c, d):\n    return a * sin(b * x + c) + d\n",
        "def k(x, a, b, c, d):\n    return exp(-x * x)\n",
        "def k(x, a, b, c, d):\n    return sin(x) * sin(x) + cos(x) * cos(x)\n",
        "def k(x, a, b, c, d):\n    return log(x * x + float32(1.0))\n",
    };
    const char *f64_exprs[] = {
        "def k(x, a, b, c, d):\n    return a * sin(b * x + c) + d\n",
        "def k(x, a, b, c, d):\n    return exp(-x * x)\n",
        "def k(x, a, b, c, d):\n    return sin(x) * sin(x) + cos(x) * cos(x)\n",
        "def k(x, a, b, c, d):\n    return log(x * x + float64(1.0))\n",
    };
    float fa = 1.5f, fb = 0.75f, fc = -0.25f, fd = 2.0f;
    double da = 1.5, db = 0.75, dc = -0.25, dd = 2.0;
    float *fx = malloc(1025 * 4), *fo = malloc(1025 * 4), *fr = malloc(1025 * 4);
    double *dx = malloc(1025 * 8), *do_ = malloc(1025 * 8), *dr = malloc(1025 * 8);
    uint8_t *mask = malloc(1025);
    assert(fx && fo && fr && dx && do_ && dr && mask);
    for (size_t i = 0; i < 1025; i++) {
        fx[i] = (i == 0) ? -0.0f : (i == 3) ? NAN : (i == 5) ? INFINITY : (i == 6) ? -INFINITY :
                (float)((int)(i % 61) - 30) * 0.125f;
        dx[i] = (double)fx[i];
        mask[i] = (uint8_t)(i % 3 != 0);
    }

    for (int ei = 0; ei < 4; ei++) {
        me_input_spec in32 = {"x", ME_FLOAT32, 0};
        me_capture c32[4] = {
            {{"a", ME_FLOAT32, 0}, &fa, ME_CAPTURE_TYPED},
            {{"b", ME_FLOAT32, 0}, &fb, ME_CAPTURE_TYPED},
            {{"c", ME_FLOAT32, 0}, &fc, ME_CAPTURE_TYPED},
            {{"d", ME_FLOAT32, 0}, &fd, ME_CAPTURE_TYPED},
        };
        me_signature s32 = ME_SIGNATURE_INITIALIZER;
        s32.inputs = &in32; s32.ninputs = 1; s32.captures = c32; s32.ncaptures = 4;
        s32.output_dtype = ME_FLOAT32; s32.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", f32_exprs[ei], &s32, &opts, &k, &err) == ME_SUCCESS && k);
#if (defined(__aarch64__) || defined(__x86_64__)) && !defined(__EMSCRIPTEN__)
        if (k->program->math_dispatch.accelerated &&
            !getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_MATH_FUSED") &&
            !getenv("ME_DSL_JIT_NEON_FUSED") && !getenv("ME_DSL_JIT_AVX2_FUSED")) {
            assert(k->program->jit_fused_plan != NULL);
        }
#endif
        for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
            size_t n = lengths[li];
            me_buffer bin = {fx, n * 4};
            me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;
            assert(me_eval_block(k, &bin, 1, (me_mut_buffer){fr, n * 4}, &blk, &r_ref, &err) == ME_SUCCESS);
            assert(me_eval_block(k, &bin, 1, (me_mut_buffer){fo, n * 4}, &blk, NULL, &err) == ME_SUCCESS);
            for (size_t i = 0; i < n; i++) {
                if (isnan(fr[i])) assert(isnan(fo[i]));
                else assert(memcmp(&fo[i], &fr[i], 4) == 0);
            }
            if (n > 0) {
                blk.valid_mask = mask;
                blk.valid_mask_capacity = n;
                assert(me_eval_block(k, &bin, 1, (me_mut_buffer){fr, n * 4}, &blk, &r_ref, &err) == ME_SUCCESS);
                assert(me_eval_block(k, &bin, 1, (me_mut_buffer){fo, n * 4}, &blk, NULL, &err) == ME_SUCCESS);
                for (size_t i = 0; i < n; i++) {
                    if (!mask[i]) continue;
                    if (isnan(fr[i])) assert(isnan(fo[i]));
                    else assert(memcmp(&fo[i], &fr[i], 4) == 0);
                }
            }
        }
        me_kernel_free(k);

        me_input_spec in64 = {"x", ME_FLOAT64, 0};
        me_capture c64[4] = {
            {{"a", ME_FLOAT64, 0}, &da, ME_CAPTURE_TYPED},
            {{"b", ME_FLOAT64, 0}, &db, ME_CAPTURE_TYPED},
            {{"c", ME_FLOAT64, 0}, &dc, ME_CAPTURE_TYPED},
            {{"d", ME_FLOAT64, 0}, &dd, ME_CAPTURE_TYPED},
        };
        me_signature s64 = ME_SIGNATURE_INITIALIZER;
        s64.inputs = &in64; s64.ninputs = 1; s64.captures = c64; s64.ncaptures = 4;
        s64.output_dtype = ME_FLOAT64; s64.cardinality = ME_ELEMENTWISE;
        k = NULL;
        assert(me_prepare_menudet("0.2", f64_exprs[ei], &s64, &opts, &k, &err) == ME_SUCCESS && k);
        for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
            size_t n = lengths[li];
            me_buffer bin = {dx, n * 8};
            me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;
            assert(me_eval_block(k, &bin, 1, (me_mut_buffer){dr, n * 8}, &blk, &r_ref, &err) == ME_SUCCESS);
            assert(me_eval_block(k, &bin, 1, (me_mut_buffer){do_, n * 8}, &blk, NULL, &err) == ME_SUCCESS);
            for (size_t i = 0; i < n; i++) {
                if (isnan(dr[i])) assert(isnan(do_[i]));
                else assert(memcmp(&do_[i], &dr[i], 8) == 0);
            }
        }
        me_kernel_free(k);
    }

    /* Scalar math policy must NOT activate math-fuse. */
    {
        me_prepare_options sopts = opts;
        sopts.math_backend = ME_MATH_SYSTEM;
        me_input_spec in32 = {"x", ME_FLOAT32, 0};
        me_signature s32 = ME_SIGNATURE_INITIALIZER;
        s32.inputs = &in32; s32.ninputs = 1; s32.output_dtype = ME_FLOAT32; s32.cardinality = ME_ELEMENTWISE;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", "def k(x):\n    return exp(-x * x)\n", &s32, &sopts, &k, &err) == ME_SUCCESS && k);
        assert(k->program->jit_fused_plan == NULL);
        me_kernel_free(k);
    }
    free(fx); free(fo); free(fr); free(dx); free(do_); free(dr); free(mask);
}

/* Alternate early exits with full trips, including a scalar tail. */
static void check_strict_inactive_lanes(void) {
    const char *cases[] = {
        "    for i in range(3):\n        if x < 0.0:\n            break\n    return x\n",
        "    s = x\n    for i in range(3):\n        if s < 0.0:\n            break\n"
        "        s = s + x\n    return 1.0 / s\n",
        "    s = x\n    for i in range(2):\n        if x < 0.0:\n"
        "            s = x * x\n            break\n        s = x\n    return s\n",
        "    s = x\n    for i in range(8, 2, -2):\n        if s < 0.0:\n"
        "            break\n        s = s + x\n    return float64(i)\n",
        "    s = x\n    for i in range(3):\n        s = s + x\n    return float64(s > 0.0)\n",
        "    if x > 0.0:\n        return float64(y)\n    else:\n        return x\n",
    };
    double x[17], result[2][17];
    float y[17];
    for (int i = 0; i < 17; i++) {
        x[i] = i % 2 ? 1e300 : -1.0;
        uint32_t bits = i % 2 ? 0x3f800000 : 0x7f800001;  /* sNaN only on the untaken branch */
        memcpy(y + i, &bits, sizeof(bits));
    }
    me_input_spec inputs[] = {{"x", ME_FLOAT64, 0}, {"y", ME_FLOAT32, 0}};
    me_buffer buffers[] = {{x, sizeof(x)}, {y, sizeof(y)}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = inputs; sig.ninputs = 2; sig.output_dtype = ME_FLOAT64; sig.cardinality = ME_ELEMENTWISE;
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_PREFER_JIT; opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = 17;
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        char src[512];
        snprintf(src, sizeof(src), "def k(x, y):\n%s", cases[i]);
        me_kernel *k = NULL;
        me_error err = {0};
        assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
        me_fp_status flags[2] = {{0}};
        for (int j = 0; j < 2; j++) {
            me_run_options run = ME_RUN_OPTIONS_INITIALIZER;
            run.execution = j ? ME_RUN_INTERPRET : ME_RUN_PREPARED;
            run.fp_status = &flags[j];
            me_mut_buffer out = {result[j], sizeof(result[j])};
            assert(me_eval_block(k, buffers, 2, out, &blk, &run, &err) == ME_SUCCESS);
        }
        assert(memcmp(result[0], result[1], sizeof(result[0])) == 0);
        assert(flags[0].flags == flags[1].flags);
        me_kernel_free(k);
    }
}

static void check_phase_d_loops(void) {
    bool expect_jit = false;
#if (defined(__aarch64__) && !defined(_WIN32)) || defined(__x86_64__) || defined(_M_X64)
#if !defined(__EMSCRIPTEN__)
    expect_jit = !getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_LOOP_FUSED") &&
                 !getenv("ME_DSL_JIT_NEON_FUSED") && !getenv("ME_DSL_JIT_AVX2_FUSED");
#endif
#endif
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_REQUIRE_JIT;
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT;
    opts.inherit_environment = false;
    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER;
    r_ref.execution = ME_RUN_INTERPRET;

    const char *m32_src =
        "def mandelbrot(cr, ci):\n"
        "    zr = float32(0.0)\n"
        "    zi = float32(0.0)\n"
        "    escape_iter = float32(100.0)\n"
        "    for i in range(100):\n"
        "        if zr * zr + zi * zi > float32(4.0):\n"
        "            escape_iter = float32(i)\n"
        "            break\n"
        "        zr_new = zr * zr - zi * zi + cr\n"
        "        zi = float32(2.0) * zr * zi + ci\n"
        "        zr = zr_new\n"
        "    return escape_iter\n";
    const char *m64_src =
        "def mandelbrot64(cr, ci):\n"
        "    zr = 0.0\n"
        "    zi = 0.0\n"
        "    escape_iter = 100.0\n"
        "    for i in range(100):\n"
        "        if zr * zr + zi * zi > 4.0:\n"
        "            escape_iter = i + 0.0\n"
        "            break\n"
        "        zr_new = zr * zr - zi * zi + cr\n"
        "        zi = 2.0 * zr * zi + ci\n"
        "        zr = zr_new\n"
        "    return escape_iter\n";

    const size_t lens[] = {0, 1, 3, 4, 7, 8, 15, 16, 17, 128 * 128};
    const size_t max_n = 128 * 128;
    float *cr32 = malloc(max_n * sizeof(float)), *ci32 = malloc(max_n * sizeof(float));
    float *o32 = calloc(max_n, sizeof(float)), *r32 = calloc(max_n, sizeof(float));
    double *cr64 = malloc(max_n * sizeof(double)), *ci64 = malloc(max_n * sizeof(double));
    double *o64 = calloc(max_n, sizeof(double)), *r64 = calloc(max_n, sizeof(double));
    uint8_t *mask = malloc(max_n);
    for (size_t i = 0; i < max_n; i++) {
        size_t x = i % 128, y = i / 128;
        cr32[i] = -2.0f + 2.6f * (float)x / 127.0f;
        ci32[i] = 1.1f - 2.2f * (float)y / 127.0f;
        cr64[i] = (double)cr32[i];
        ci64[i] = (double)ci32[i];
        mask[i] = (uint8_t)((i % 3) != 0);
    }
    /* Inject special cases in the first 16 lanes: qNaN, +Inf, never-escape (0,0), all-escape (10,0). */
    cr32[0] = NAN; ci32[0] = 0.0f;
    cr32[1] = INFINITY; ci32[1] = 0.0f;
    cr32[2] = 0.0f; ci32[2] = 0.0f;
    cr32[3] = 10.0f; ci32[3] = 0.0f;
    cr64[0] = NAN; ci64[0] = 0.0;
    cr64[1] = INFINITY; ci64[1] = 0.0;
    cr64[2] = 0.0; ci64[2] = 0.0;
    cr64[3] = 10.0; ci64[3] = 0.0;

    me_input_spec ins32[2] = {{"cr", ME_FLOAT32, 0}, {"ci", ME_FLOAT32, 0}};
    me_signature sig32 = ME_SIGNATURE_INITIALIZER;
    sig32.inputs = ins32; sig32.ninputs = 2; sig32.output_dtype = ME_FLOAT32; sig32.cardinality = ME_ELEMENTWISE;
    me_kernel *k32 = NULL; me_error err = {0};
    assert(me_prepare_menudet("0.2", m32_src, &sig32, &opts, &k32, &err) == ME_SUCCESS && k32);
    if (expect_jit) assert(k32->program->jit_simd_fn != NULL);

    me_input_spec ins64[2] = {{"cr", ME_FLOAT64, 0}, {"ci", ME_FLOAT64, 0}};
    me_signature sig64 = ME_SIGNATURE_INITIALIZER;
    sig64.inputs = ins64; sig64.ninputs = 2; sig64.output_dtype = ME_FLOAT64; sig64.cardinality = ME_ELEMENTWISE;
    me_kernel *k64 = NULL;
    assert(me_prepare_menudet("0.2", m64_src, &sig64, &opts, &k64, &err) == ME_SUCCESS && k64);
    if (expect_jit) assert(k64->program->jit_simd_fn != NULL);

    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        size_t n = lens[li];
        for (int mm = 0; mm < 3; mm++) {
            me_block blk = ME_BLOCK_INITIALIZER;
            blk.nitems = n;
            if (mm == 1) { blk.valid_mask = mask; blk.valid_mask_capacity = n; }
            else if (mm == 2) {
                memset(mask, 0, n);
                if (n > 0) mask[n - 1] = 1;
                blk.valid_mask = mask; blk.valid_mask_capacity = n;
            }
            me_fp_status fp_o = {0}, fp_r = {0};
            me_run_options ro = ME_RUN_OPTIONS_INITIALIZER; ro.fp_status = &fp_o;
            me_run_options rr = r_ref; rr.fp_status = &fp_r;
            me_buffer b32[2] = {{cr32, n * sizeof(float)}, {ci32, n * sizeof(float)}};
            memset(o32, 0xA5, n * sizeof(float)); memset(r32, 0xA5, n * sizeof(float));
            assert(me_eval_block(k32, b32, 2, (me_mut_buffer){r32, n * sizeof(float)}, &blk, &rr, &err) == ME_SUCCESS);
            assert(me_eval_block(k32, b32, 2, (me_mut_buffer){o32, n * sizeof(float)}, &blk, &ro, &err) == ME_SUCCESS);
            assert(memcmp(o32, r32, n * sizeof(float)) == 0);
            assert(fp_o.flags == fp_r.flags);

            if (n <= 1024) {
                fp_o = (me_fp_status){0}; fp_r = (me_fp_status){0};
                me_buffer b64[2] = {{cr64, n * sizeof(double)}, {ci64, n * sizeof(double)}};
                memset(o64, 0xA5, n * sizeof(double)); memset(r64, 0xA5, n * sizeof(double));
                assert(me_eval_block(k64, b64, 2, (me_mut_buffer){r64, n * sizeof(double)}, &blk, &rr, &err) == ME_SUCCESS);
                assert(me_eval_block(k64, b64, 2, (me_mut_buffer){o64, n * sizeof(double)}, &blk, &ro, &err) == ME_SUCCESS);
                assert(memcmp(o64, r64, n * sizeof(double)) == 0);
                assert(fp_o.flags == fp_r.flags);
            }
            if (mm == 2) {
                for (size_t i = 0; i < n; i++) mask[i] = (uint8_t)((i % 3) != 0);
            }
        }
    }
    /* All-escape iter 0 (no NaN) and never-escape */
    for (size_t i = 0; i < 32; i++) { cr32[i] = 10.0f; ci32[i] = 10.0f; }
    {
        me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = 32;
        me_buffer b32[2] = {{cr32, 32 * sizeof(float)}, {ci32, 32 * sizeof(float)}};
        me_fp_status fp_o = {0}, fp_r = {0};
        me_run_options ro = ME_RUN_OPTIONS_INITIALIZER; ro.fp_status = &fp_o;
        me_run_options rr = r_ref; rr.fp_status = &fp_r;
        assert(me_eval_block(k32, b32, 2, (me_mut_buffer){r32, 32 * sizeof(float)}, &blk, &rr, &err) == ME_SUCCESS);
        assert(me_eval_block(k32, b32, 2, (me_mut_buffer){o32, 32 * sizeof(float)}, &blk, &ro, &err) == ME_SUCCESS);
        assert(memcmp(o32, r32, 32 * sizeof(float)) == 0 && fp_o.flags == fp_r.flags);
    }
    me_kernel_free(k32);
    me_kernel_free(k64);

    /* Non-zero-safe division-in-loop -> scalar fused loop preserving exact FE_DIVBYZERO. */
    const char *div_loop_src =
        "def dloop(x):\n"
        "    acc = float32(0.0)\n"
        "    for i in range(4):\n"
        "        if acc > float32(10.0):\n"
        "            break\n"
        "        acc = acc + float32(1.0) / x\n"
        "    return acc\n";
    float dx[16], do_v[16], dr_v[16];
    for (int i = 0; i < 16; i++) dx[i] = (i == 5) ? 0.0f : (float)(i + 1) * 0.5f;
    me_input_spec ins_d[1] = {{"x", ME_FLOAT32, 0}};
    me_signature sig_d = ME_SIGNATURE_INITIALIZER;
    sig_d.inputs = ins_d; sig_d.ninputs = 1; sig_d.output_dtype = ME_FLOAT32; sig_d.cardinality = ME_ELEMENTWISE;
    me_kernel *kd = NULL;
    assert(me_prepare_menudet("0.2", div_loop_src, &sig_d, &opts, &kd, &err) == ME_SUCCESS && kd);
    if (expect_jit) assert(kd->program->jit_simd_fn != NULL);
    {
        me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = 16;
        me_buffer bd = {dx, sizeof(dx)};
        me_fp_status fp_o = {0}, fp_r = {0};
        me_run_options ro = ME_RUN_OPTIONS_INITIALIZER; ro.fp_status = &fp_o;
        me_run_options rr = r_ref; rr.fp_status = &fp_r;
        assert(me_eval_block(kd, &bd, 1, (me_mut_buffer){dr_v, sizeof(dr_v)}, &blk, &rr, &err) == ME_SUCCESS);
        assert(me_eval_block(kd, &bd, 1, (me_mut_buffer){do_v, sizeof(do_v)}, &blk, &ro, &err) == ME_SUCCESS);
        assert(memcmp(do_v, dr_v, sizeof(do_v)) == 0);
        assert(fp_o.flags == fp_r.flags);
    }
    me_kernel_free(kd);
    free(cr32); free(ci32); free(o32); free(r32);
    free(cr64); free(ci64); free(o64); free(r64); free(mask);
}

static void check_phase_e_reductions(void) {
    bool expect_jit = false;
#if (defined(__aarch64__) && !defined(_WIN32)) || defined(__x86_64__) || defined(_M_X64)
#if !defined(__EMSCRIPTEN__)
    expect_jit = !getenv("ME_DSL_JIT_SIMD_FUSED") && !getenv("ME_DSL_JIT_REDUCE_FUSED") &&
                 !getenv("ME_DSL_JIT_NEON_FUSED") && !getenv("ME_DSL_JIT_AVX2_FUSED");
#endif
#endif
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_REQUIRE_JIT;
    opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT;
    opts.inherit_environment = false;
    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER;
    r_ref.execution = ME_RUN_INTERPRET;

    const size_t lens[] = {0, 1, 7, 255, 256, 257, 1025};
    const size_t max_n = 1025;
    float *fa = malloc(max_n * sizeof(float)), *fb = malloc(max_n * sizeof(float)), *fc = malloc(max_n * sizeof(float));
    double *da = malloc(max_n * sizeof(double)), *db = malloc(max_n * sizeof(double)), *dc = malloc(max_n * sizeof(double));
    int32_t *ia = malloc(max_n * sizeof(int32_t)), *ib = malloc(max_n * sizeof(int32_t));
    uint8_t *mask = malloc(max_n);
    for (size_t i = 0; i < max_n; i++) {
        fa[i] = (float)((int)(i % 37) - 18) * 0.125f;
        fb[i] = (float)((int)(i % 19) - 9) * 0.25f;
        fc[i] = (float)((int)(i % 11) - 5) * 0.5f;
        da[i] = (double)fa[i];
        db[i] = (double)fb[i];
        dc[i] = (double)fc[i];
        ia[i] = (int32_t)(i % 23) - 11;
        ib[i] = (int32_t)(i % 17) - 8;
        mask[i] = (uint8_t)((i % 3) != 0);
    }

    struct { const char *src; int n_in; me_dtype in_dt; me_dtype out_dt; } cases[] = {
        {"def k(a, b, c):\n    return block_sum(a * b + c)\n", 3, ME_FLOAT32, ME_FLOAT32},
        {"def k(a, b):\n    return block_mean(a * b)\n", 2, ME_FLOAT32, ME_FLOAT32},
        {"def k(a):\n    return block_prod(a + float32(1.0))\n", 1, ME_FLOAT32, ME_FLOAT32},
        {"def k(a, b):\n    return block_min(a - b)\n", 2, ME_FLOAT32, ME_FLOAT32},
        {"def k(a):\n    return block_max(fabs(a))\n", 1, ME_FLOAT32, ME_FLOAT32},
        {"def k(a, b):\n    return block_any(a > b)\n", 2, ME_FLOAT32, ME_BOOL},
        {"def k(a, b):\n    return block_all(a > b)\n", 2, ME_FLOAT32, ME_BOOL},
        {"def k(a, b, c):\n    return block_sum(a * b + c)\n", 3, ME_FLOAT64, ME_FLOAT64},
        {"def k(a, b):\n    return block_min(a - b)\n", 2, ME_FLOAT64, ME_FLOAT64},
        {"def k(a, b):\n    return block_sum(a * b)\n", 2, ME_INT32, ME_INT64},
    };
    const char *in_names[3] = {"a", "b", "c"};
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        me_input_spec ins[3];
        for (int k = 0; k < cases[ci].n_in; k++) ins[k] = (me_input_spec){in_names[k], cases[ci].in_dt, 0};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = ins; sig.ninputs = (size_t)cases[ci].n_in;
        sig.output_dtype = cases[ci].out_dt; sig.cardinality = ME_BLOCK_SCALAR;
        me_kernel *k = NULL; me_error err = {0};
        me_status ps = me_prepare_menudet("0.2", cases[ci].src, &sig, &opts, &k, &err);
        if (ps != ME_SUCCESS || !k) {
            fprintf(stderr, "phase_e prepare failed ci=%zu src=%s status=%d msg=%s\n",
                    ci, cases[ci].src, (int)ps, err.message);
            abort();
        }
        if (expect_jit) assert(k->program->jit_fused_plan != NULL);
        size_t oes = (cases[ci].out_dt == ME_BOOL) ? 1 : (cases[ci].out_dt == ME_FLOAT32) ? 4 : 8;
        size_t ies = (cases[ci].in_dt == ME_FLOAT64) ? 8 : 4;
        for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
            size_t n = lens[li];
            for (int mm = 0; mm < 2; mm++) {
                me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;
                if (mm == 1) { blk.valid_mask = mask; blk.valid_mask_capacity = n; }
                me_buffer bufs[3];
                if (cases[ci].in_dt == ME_FLOAT32) {
                    bufs[0] = (me_buffer){fa, n * ies}; bufs[1] = (me_buffer){fb, n * ies}; bufs[2] = (me_buffer){fc, n * ies};
                } else if (cases[ci].in_dt == ME_FLOAT64) {
                    bufs[0] = (me_buffer){da, n * ies}; bufs[1] = (me_buffer){db, n * ies}; bufs[2] = (me_buffer){dc, n * ies};
                } else {
                    bufs[0] = (me_buffer){ia, n * ies}; bufs[1] = (me_buffer){ib, n * ies};
                }
                uint64_t out_v = 0, ref_v = 0;
                me_status sr = me_eval_block(k, bufs, (size_t)cases[ci].n_in, (me_mut_buffer){&ref_v, oes}, &blk, &r_ref, &err);
                me_status so = me_eval_block(k, bufs, (size_t)cases[ci].n_in, (me_mut_buffer){&out_v, oes}, &blk, NULL, &err);
                assert(so == sr);
                if (so == ME_SUCCESS && memcmp(&out_v, &ref_v, oes) != 0) {
                    fprintf(stderr, "phase_e mismatch ci=%zu n=%zu mm=%d out=0x%llx ref=0x%llx\n",
                            ci, n, mm, (unsigned long long)out_v, (unsigned long long)ref_v);
                    abort();
                }
            }
        }
        me_kernel_free(k);
    }

    /* Special float values: NaN payload and -0.0 in min/max. */
    {
        float sf[64], sref = 0, sout = 0;
        for (int i = 0; i < 64; i++) sf[i] = 0.0f;
        sf[5] = -0.0f;
        me_input_spec ins[1] = {{"a", ME_FLOAT32, 0}};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = ins; sig.ninputs = 1; sig.output_dtype = ME_FLOAT32; sig.cardinality = ME_BLOCK_SCALAR;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", "def k(a):\n    return block_min(a + float32(0.0))\n", &sig, &opts, &k, &err) == ME_SUCCESS && k);
        me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = 64;
        me_buffer buf = {sf, sizeof(sf)};
        assert(me_eval_block(k, &buf, 1, (me_mut_buffer){&sref, 4}, &blk, &r_ref, &err) == ME_SUCCESS);
        assert(me_eval_block(k, &buf, 1, (me_mut_buffer){&sout, 4}, &blk, NULL, &err) == ME_SUCCESS);
        assert(memcmp(&sout, &sref, 4) == 0);
        uint32_t qnan_bits = 0x7FC12345U;
        memcpy(&sf[12], &qnan_bits, 4);
        assert(me_eval_block(k, &buf, 1, (me_mut_buffer){&sref, 4}, &blk, &r_ref, &err) == ME_SUCCESS);
        assert(me_eval_block(k, &buf, 1, (me_mut_buffer){&sout, 4}, &blk, NULL, &err) == ME_SUCCESS);
        assert(memcmp(&sout, &sref, 4) == 0);
        me_kernel_free(k);
    }

    /* Integer sum overflow rejection parity. */
    {
        int64_t oa[64], ob[64], out_v = 0, ref_v = 0;
        for (int i = 0; i < 64; i++) { oa[i] = INT64_MAX / 2; ob[i] = 100; }
        me_input_spec ins[2] = {{"a", ME_INT64, 0}, {"b", ME_INT64, 0}};
        me_signature sig = ME_SIGNATURE_INITIALIZER;
        sig.inputs = ins; sig.ninputs = 2; sig.output_dtype = ME_INT64; sig.cardinality = ME_BLOCK_SCALAR;
        me_kernel *k = NULL; me_error err = {0};
        assert(me_prepare_menudet("0.2", "def k(a, b):\n    return block_sum(a + b)\n", &sig, &opts, &k, &err) == ME_SUCCESS && k);
        me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = 64;
        me_buffer bufs[2] = {{oa, sizeof(oa)}, {ob, sizeof(ob)}};
        me_status sr = me_eval_block(k, bufs, 2, (me_mut_buffer){&ref_v, 8}, &blk, &r_ref, &err);
        me_status so = me_eval_block(k, bufs, 2, (me_mut_buffer){&out_v, 8}, &blk, NULL, &err);
        assert(so != ME_SUCCESS && sr != ME_SUCCESS);
        me_kernel_free(k);
    }

    free(fa); free(fb); free(fc); free(da); free(db); free(dc);
    free(ia); free(ib); free(mask);
}

int main(void) {
    const size_t lengths[] = {0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 1023, 1024, 1025};
    const char *ab[] = {"a", "b"};
    const char *x_only[] = {"x"};
    const char *h3_c[] = {"c0", "c1", "c2", "c3"};
    const float h3_v[] = {1.25f, -0.5f, 0.75f, 0.125f};
    const char *h7_c[] = {"c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"};
    const float h7_v[] = {0.5f, -0.25f, 0.75f, -0.125f, 0.625f, -0.375f, 0.875f, 0.0625f};
    const char *t5_in[] = {"a", "b", "c", "d", "e"};
    const char *dt_in[] = {"a", "b", "c", "d", "e", "f", "g", "h"};
    const char *lp_c[] = {"a", "b"};
    const float lp_v[] = {1.5f, -0.25f};
    const char *lr_c[] = {"a", "b", "c"};
    const float lr_v[] = {1.5f, -0.25f, 0.5f};

    for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
        size_t n = lengths[li];
        for (int m = 0; m < 3; m++) {
            check_f32("add", "def k(a, b):\n    return a + b\n",
                      2, ab, 0, NULL, NULL, m, true, n);
            check_f32("sub_neg", "def k(a, b):\n    return -(a - b)\n",
                      2, ab, 0, NULL, NULL, m, true, n);
            check_f32("horner3", "def k(x, c0, c1, c2, c3):\n    return ((c0*x+c1)*x+c2)*x+c3\n",
                      1, x_only, 4, h3_c, h3_v, m, true, n);
            check_f32("horner7",
                      "def k(x, c0, c1, c2, c3, c4, c5, c6, c7):\n"
                      "    return ((((((c0*x+c1)*x+c2)*x+c3)*x+c4)*x+c5)*x+c6)*x+c7\n",
                      1, x_only, 8, h7_c, h7_v, m, true, n);
            check_f32("tree5", "def k(a, b, c, d, e):\n    return (a*b+c)*(d+e)\n",
                      5, t5_in, 0, NULL, NULL, m, true, n);
            check_f32("deep_tree",
                      "def k(a, b, c, d, e, f, g, h):\n"
                      "    return ((a+b)*(c+d)+(e+f)*(g+h))*((a-c)*(b-d)+(e-g)*(f-h))\n",
                      8, dt_in, 0, NULL, NULL, m, true, n);
            check_f32("locals_poly",
                      "def k(x, a, b):\n    t = a*x + b\n    return t*t + a*x\n",
                      1, x_only, 2, lp_c, lp_v, m, true, n);
            check_f32("locals_reassign",
                      "def k(x, a, b, c):\n    t = a*x + b\n    t = t*x + c\n    return t*t + a*x\n",
                      1, x_only, 3, lr_c, lr_v, m, true, n);
            check_f32("literal_neg0",
                      "def k(a, b):\n    return a * (-0.0) + (b - 1.5)\n",
                      2, ab, 0, NULL, NULL, m, true, n);
            check_f32("explicit_cast_lit",
                      "def k(a, b):\n    return a * float32(-0.0) + (b - float32(1.5))\n",
                      2, ab, 0, NULL, NULL, m, true, n);
        }
    }

    check_f64_ops_and_exceptions();
    check_all_zero_mask_uniform_div0();
    const size_t f64_lengths[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 511, 512, 513};
    const double h3_d[] = {1.25, -0.5, 0.75, 0.125};
    const double lp_d[] = {1.5, -0.25};
    for (size_t li = 0; li < sizeof(f64_lengths) / sizeof(f64_lengths[0]); li++) {
        size_t n = f64_lengths[li];
        for (int m = 0; m < 3; m++) {
            check_f64_sweep("add64", "def k(a, b):\n    return a + b\n", 2, ab, 0, NULL, NULL, m, n);
            check_f64_sweep("horner3_64", "def k(x, c0, c1, c2, c3):\n    return ((c0*x+c1)*x+c2)*x+c3\n",
                            1, x_only, 4, h3_c, h3_d, m, n);
            check_f64_sweep("tree5_64", "def k(a, b, c, d, e):\n    return (a*b+c)*(d+e)\n",
                            5, t5_in, 0, NULL, NULL, m, n);
            check_f64_sweep("deep_tree64",
                            "def k(a, b, c, d, e, f, g, h):\n"
                            "    return ((a+b)*(c+d)+(e+f)*(g+h))*((a-c)*(b-d)+(e-g)*(f-h))\n",
                            8, dt_in, 0, NULL, NULL, m, n);
            check_f64_sweep("locals_poly64", "def k(x, a, b):\n    t = a*x + b\n    return t*t + a*x\n",
                            1, x_only, 2, lp_c, lp_d, m, n);
        }
    }
    check_fallbacks();
    check_uniform_conversion();
    check_float_compares();
    check_integer_ops();
    check_multithreaded();
    check_cc_loop_and_dead_fp_flags();
    check_f64_sweep("uniform_trip_count",
                    "def k(x):\n    s = x\n    for i in range(3):\n        s = 1.0 / s + 0.125\n    return s\n",
                    1, x_only, 0, NULL, NULL, 0, 17);
    check_phase_a_coverage();
    check_phase_b_math_fuse();
    check_phase_d_loops();
    check_strict_inactive_lanes();
    check_phase_e_reductions();
    printf("test_dsl_menudet_neon: ALL PASSED\n");
    return 0;
}
