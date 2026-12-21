/*********************************************************************
  Copyright (c) 2026 Blosc Development Team
  License: BSD 3-Clause (see LICENSE.txt)
**********************************************************************/
#include "miniexpr_kernel.h"
#include "core/kernel_internal.h"

#include <math.h>
#include <stdio.h>

static int test_cache_and_interp(me_jit_compiler compiler) {
    /* Control flow prevents direct SIMD from bypassing the compiler cache. */
    const char *src =
        "def k(x):\n"
        "    if x < 0.0:\n"
        "        return x\n"
        "    return sin(x) + x * 2.0\n";
    me_input_spec ins[] = {{"x", ME_FLOAT64, 0}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = ins;
    sig.ninputs = 1;
    sig.output_dtype = ME_FLOAT64;

    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_REQUIRE_JIT;
    opts.jit_compiler = compiler;

    me_kernel *k1 = NULL;
    me_kernel *k2 = NULL;
    me_error err = {0};
    int rc = 1;
    if (me_prepare_menudet("0.1", src, &sig, &opts, &k1, &err) != ME_SUCCESS) {
        printf("FAIL: prepare k1: %s\n", err.message);
        return 1;
    }
    if (me_prepare_menudet("0.1", src, &sig, &opts, &k2, &err) != ME_SUCCESS) {
        printf("FAIL: prepare k2 (cache hit): %s\n", err.message);
        goto cleanup;
    }

    if (!k1->program->jit_pos_cache_id || k1->program->jit_pos_cache_id != k2->program->jit_pos_cache_id ||
        !(compiler == ME_COMPILER_CC ? k1->program->jit_dl_handle : k1->program->jit_tcc_state)) {
        printf("FAIL: no shared cache entry for compiler %d\n", (int)compiler);
        goto cleanup;
    }

    double x[8] = {-1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5};
    double o1[8] = {0}, o2[8] = {0}, oi[8] = {0};
    me_buffer bufs[] = {{x, sizeof(x)}};
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = 8;

    me_run_options interp_opts = ME_RUN_OPTIONS_INITIALIZER;
    interp_opts.execution = ME_RUN_INTERPRET;
    me_execution_backend b1 = ME_BACKEND_NONE, b2 = ME_BACKEND_NONE, bi = ME_BACKEND_NONE;

    if (me_eval_block_backend(k1, bufs, 1, (me_mut_buffer){o1, sizeof(o1)}, &blk, NULL, &b1, &err) != ME_SUCCESS ||
        me_eval_block_backend(k2, bufs, 1, (me_mut_buffer){o2, sizeof(o2)}, &blk, NULL, &b2, &err) != ME_SUCCESS ||
        me_eval_block_backend(k1, bufs, 1, (me_mut_buffer){oi, sizeof(oi)}, &blk, &interp_opts, &bi, &err) != ME_SUCCESS) {
        printf("FAIL: eval failed: %s\n", err.message);
        goto cleanup;
    }
    if (b1 != ME_BACKEND_JIT || b2 != ME_BACKEND_JIT || bi != ME_BACKEND_INTERPRETER) {
        printf("FAIL: expected JIT, JIT, interpreter, got %d, %d, %d\n", (int)b1, (int)b2, (int)bi);
        goto cleanup;
    }
    for (int i = 0; i < 8; i++) {
        double ref = x[i] < 0.0 ? x[i] : sin(x[i]) + x[i] * 2.0;
        if (!(fabs(o1[i] - ref) <= 1e-12 && fabs(o2[i] - ref) <= 1e-12 && fabs(oi[i] - ref) <= 1e-12)) {
            printf("FAIL: mismatch at %d\n", i);
            goto cleanup;
        }
    }
    rc = 0;
cleanup:
    me_kernel_free(k1);
    me_kernel_free(k2);
    return rc;
}

int main(void) {
    int rc = test_cache_and_interp(ME_COMPILER_CC);
#ifdef TEST_BUNDLED_TCC
    rc |= test_cache_and_interp(ME_COMPILER_TCC);
#endif
    if (!rc) {
        printf("PASS: Menudet JIT runtime cache & compiler tests\n");
    }
    return rc;
}
