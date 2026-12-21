#include "miniexpr_kernel.h"
#include <stdio.h>

int main(void) {
    double a[] = {1.0, 2.0, 3.0, 4.0};
    double b[] = {10.0, 20.0, 30.0, 40.0};
    double out[4] = {0};

    me_input_spec inputs[] = {{"a", ME_FLOAT64, 0}, {"b", ME_FLOAT64, 0}};
    me_signature sig = ME_SIGNATURE_INITIALIZER;
    sig.inputs = inputs;
    sig.ninputs = 2;

    me_kernel *kernel = NULL;
    me_error err = {0};
    if (me_prepare_formula("a * 2.0 + b", &sig, NULL, &kernel, &err) != ME_SUCCESS) {
        fprintf(stderr, "prepare failed: %s\n", err.message);
        return 1;
    }
    me_buffer bufs[] = {{a, sizeof(a)}, {b, sizeof(b)}};
    me_block block = ME_BLOCK_INITIALIZER;
    block.nitems = 4;
    if (me_eval_block(kernel, bufs, 2, (me_mut_buffer){out, sizeof(out)}, &block, NULL, &err) != ME_SUCCESS) {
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
