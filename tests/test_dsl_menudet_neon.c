/*********************************************************************
  Copyright (c) 2026 Blosc Development Team
  License: BSD 3-Clause (see LICENSE.txt)
**********************************************************************/
#undef NDEBUG
#include <assert.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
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
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
    if (expect_neon && !getenv("ME_DSL_JIT_NEON_FUSED")) {
        assert(k->program->jit_neon_fn != NULL);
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
    opts.execution = ME_EXEC_REQUIRE_JIT; opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;

    const char *src = "def k(a, b):\n    t = -a + b\n    return (t / b) * (a - b)\n";
    me_kernel *k = NULL;
    me_error err = {0};
    assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
    if (!getenv("ME_DSL_JIT_NEON_FUSED")) assert(k->program->jit_neon_fn != NULL);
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
    opts.execution = ME_EXEC_REQUIRE_JIT; opts.jit_compiler = ME_COMPILER_TCC;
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
    /* The fused NEON emitter evaluates uniform ops lazily on the first active lane;
     * older TCC pj_masked evaluates uniform_setup eagerly (pre-existing). */
    if (k->program->jit_neon_fn) {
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
    opts.execution = ME_EXEC_REQUIRE_JIT; opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    me_kernel *k = NULL; me_error err = {0};
    assert(me_prepare_menudet("0.2", src, &sig, &opts, &k, &err) == ME_SUCCESS && k);
#if defined(__aarch64__) && !defined(__EMSCRIPTEN__)
    if (!getenv("ME_DSL_JIT_NEON_FUSED")) assert(k->program->jit_neon_fn != NULL);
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
    opts.execution = ME_EXEC_REQUIRE_JIT; opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    me_kernel *k = NULL; me_error err = {0};
    assert(me_prepare_menudet("0.2", "def k(x):\n    dead = x / 0.0\n    return x\n",
                              &sig, &opts, &k, &err) == ME_SUCCESS && k);
    assert(k->program->jit_neon_fn == NULL);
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
    assert(k->program->jit_neon_fn == NULL);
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
    opts.execution = ME_EXEC_REQUIRE_JIT; opts.jit_compiler = ME_COMPILER_TCC;
    opts.fp_mode = ME_FP_STRICT; opts.inherit_environment = false;
    me_kernel *k = NULL; me_error err = {0};
    assert(me_prepare_menudet("0.2", "def k(x, a, b):\n    t = a*x + b\n    return t*t + a*x\n",
                              &sig, &opts, &k, &err) == ME_SUCCESS && k);
    me_buffer bin = {x, n * sizeof(float)};
    me_block blk = ME_BLOCK_INITIALIZER; blk.nitems = n;
    me_run_options r_ref = ME_RUN_OPTIONS_INITIALIZER; r_ref.execution = ME_RUN_INTERPRET;
    assert(me_eval_block(k, &bin, 1, (me_mut_buffer){ref, n * sizeof(float)}, &blk, &r_ref, &err) == ME_SUCCESS);
    pthread_t th[4];
    thread_ctx ctx[4];
    for (int i = 0; i < 4; i++) {
        ctx[i] = (thread_ctx){k, i, n, x, ref};
        assert(pthread_create(&th[i], NULL, thread_worker, &ctx[i]) == 0);
    }
    for (int i = 0; i < 4; i++) assert(pthread_join(th[i], NULL) == 0);
    free(x); free(ref);
    me_kernel_free(k);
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
    check_multithreaded();
    printf("test_dsl_menudet_neon: ALL PASSED\n");
    return 0;
}
