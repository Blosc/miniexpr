#include "miniexpr_kernel.h"
#include <stdio.h>

int main(void) {
    double x[] = {-1.0, 0.0, 1.0, 2.0};
    double out[4] = {0};

    me_input_spec inputs[] = {{"x", ME_FLOAT64, 0}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = inputs;
    sig.ninputs = 1;
    sig.output_dtype = ME_FLOAT64;

    me_prepare_options opts = ME_PREPARE_OPTIONS_INITIALIZER;
    opts.execution = ME_EXEC_AUTO;

    const char *src =
        "def kernel(x):\n"
        "    if x < 0.0:\n"
        "        return -x\n"
        "    return x * x + 1.0\n";

    me_kernel *kernel = NULL;
    me_error err = {0};
    if (me_prepare_menudet("0.1", src, &sig, &opts, &kernel, &err) != ME_SUCCESS) {
        fprintf(stderr, "prepare failed: %s\n", err.message);
        return 1;
    }
    me_buffer bufs[] = {{x, sizeof(x)}};
    me_block block = ME_BLOCK_INITIALIZER;
    block.nitems = 4;
    if (me_eval_block(kernel, bufs, 1, (me_mut_buffer){out, sizeof(out)}, &block, NULL, &err) != ME_SUCCESS) {
        fprintf(stderr, "eval failed: %s\n", err.message);
        me_kernel_free(kernel);
        return 1;
    }
    for (int i = 0; i < 4; i++) {
        printf("out[%d] = %.1f\n", i, out[i]);
    }
    me_kernel_free(kernel);
    return 0;
}
