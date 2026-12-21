/*
 * Side-module wasm32 JIT helper registration coverage test.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/miniexpr.h"
#include "../src/miniexpr_kernel.h"
#include "minctest.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>

EM_JS(int, test_wasm_side_instantiate,
      (const unsigned char *wasm_bytes, int wasm_len, int bridge_lookup_fn_idx), {
    if (typeof _meJitInstantiate !== "function") {
        err("[test-side-module] missing _meJitInstantiate");
        return 0;
    }
    var runtime = {
        HEAPF64: HEAPF64,
        HEAPF32: HEAPF32,
        wasmMemory: wasmMemory,
        wasmTable: wasmTable,
        stackSave: stackSave,
        stackAlloc: stackAlloc,
        stackRestore: stackRestore,
        lengthBytesUTF8: lengthBytesUTF8,
        stringToUTF8: stringToUTF8,
        addFunction: addFunction,
        meJitEmitWarnings: !!globalThis.__meJitEmitWarnings,
        err: err
    };
    var src = HEAPU8.subarray(wasm_bytes, wasm_bytes + wasm_len);
    return _meJitInstantiate(runtime, src, bridge_lookup_fn_idx,
                             runtime.meJitEmitWarnings) | 0;
});

EM_JS(void, test_wasm_side_free, (int idx), {
    if (typeof _meJitFreeFn === "function") {
        _meJitFreeFn({ removeFunction: removeFunction }, idx);
        return;
    }
    if (idx) {
        removeFunction(idx);
    }
});
#endif

static int eval_simple_kernel(const char *src, int expect_jit, double expected_offset) {
    me_input_spec ins[] = {{"x", ME_FLOAT64, 0}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = ins;
    sig.ninputs = 1;
    sig.output_dtype = ME_FLOAT64;
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_PREFER_JIT;
    me_kernel *kernel = NULL;
    me_error err = {0};
    if (me_prepare_menudet("0.1", src, &sig, &opts, &kernel, &err) != ME_SUCCESS || !kernel) {
        printf("  FAILED: compile error: %s\n", err.message);
        return 1;
    }

    int has_jit = me_kernel_has_jit(kernel) ? 1 : 0;
    if (has_jit != expect_jit) {
        printf("  FAILED: expected has_jit=%d got %d\n", expect_jit, has_jit);
        me_kernel_free(kernel);
        return 1;
    }

    double in[4] = {0.0, 1.0, 2.0, 3.0};
    double out[4] = {0.0, 0.0, 0.0, 0.0};
    me_buffer bufs[] = {{in, sizeof(in)}};
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = 4;
    if (me_eval_block(kernel, bufs, 1, (me_mut_buffer){out, sizeof(out)}, &blk, NULL, &err) != ME_SUCCESS) {
        printf("  FAILED: eval failed: %s\n", err.message);
        me_kernel_free(kernel);
        return 1;
    }
    me_kernel_free(kernel);

    for (int i = 0; i < 4; i++) {
        double expected = in[i] + expected_offset;
        if (fabs(out[i] - expected) > 1e-12) {
            printf("  FAILED: mismatch at %d got %.12f expected %.12f\n", i, out[i], expected);
            return 1;
        }
    }
    return 0;
}

static int eval_int64_passthrough_kernel(const char *src, int expect_jit) {
    me_input_spec ins[] = {{"x", ME_INT64, 0}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = ins;
    sig.ninputs = 1;
    sig.output_dtype = ME_INT64;
    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_PREFER_JIT;
    me_kernel *kernel = NULL;
    me_error err = {0};
    if (me_prepare_menudet("0.1", src, &sig, &opts, &kernel, &err) != ME_SUCCESS || !kernel) {
        printf("  FAILED: int64 compile error: %s\n", err.message);
        return 1;
    }

    int has_jit = me_kernel_has_jit(kernel) ? 1 : 0;
    if (has_jit != expect_jit) {
        printf("  FAILED: int64 expected has_jit=%d got %d\n", expect_jit, has_jit);
        me_kernel_free(kernel);
        return 1;
    }

    int64_t in[4] = {0, 1, 2, 3};
    int64_t out[4] = {-1, -1, -1, -1};
    me_buffer bufs[] = {{in, sizeof(in)}};
    me_block blk = ME_BLOCK_INITIALIZER;
    blk.nitems = 4;
    if (me_eval_block(kernel, bufs, 1, (me_mut_buffer){out, sizeof(out)}, &blk, NULL, &err) != ME_SUCCESS) {
        printf("  FAILED: int64 eval failed: %s\n", err.message);
        me_kernel_free(kernel);
        return 1;
    }
    me_kernel_free(kernel);

    for (int i = 0; i < 4; i++) {
        if (out[i] != in[i]) {
            printf("  FAILED: int64 mismatch at %d got %lld expected %lld\n",
                   i, (long long)out[i], (long long)in[i]);
            return 1;
        }
    }
    return 0;
}

int main(void) {
#if !defined(__EMSCRIPTEN__)
    printf("Skipping side-module wasm32 helper test (requires Emscripten).\n");
    return 0;
#else
    const char *src =
        "def kernel(x):\n"
        "    y = x + 5\n"
        "    return y\n";
    const char *src_i64 =
        "def kernel(x):\n"
        "    return x\n";

    printf("=== Side-module wasm32 JIT helper registration test ===\n");

    me_register_wasm_jit_helpers(test_wasm_side_instantiate, test_wasm_side_free);
    /* A second preparation must reuse the registered module. */
    if (eval_simple_kernel(src, 1, 5.0) != 0 || eval_simple_kernel(src, 1, 5.0) != 0) {
        me_register_wasm_jit_helpers(NULL, NULL);
        return 1;
    }
    if (eval_int64_passthrough_kernel(src_i64, 1) != 0) {
        me_register_wasm_jit_helpers(NULL, NULL);
        return 1;
    }

    me_register_wasm_jit_helpers(NULL, NULL);
    if (eval_simple_kernel(src, 0, 5.0) != 0) {
        return 1;
    }
    if (eval_int64_passthrough_kernel(src_i64, 0) != 0) {
        return 1;
    }

    printf("PASS: side-module helper registration and fallback behavior verified.\n");
    return 0;
#endif
}
