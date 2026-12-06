#include "miniexpr_reduce.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>

int main(void) {
    uint8_t input[] = {127, 1, 255, 2};
    uint8_t reverse[4];
    uint64_t carry = 0;
    assert(me_scan_span(ME_INT8, false, input, 2, true, &carry, reverse + 3, -1));
    assert(me_scan_span(ME_INT8, false, input + 2, 2, false, &carry, reverse + 1, -1));
    const uint8_t expected[] = {129, 127, 128, 127};
    assert(!memcmp(reverse, expected, sizeof(expected)));
    assert(me_scan_span(ME_INT8, false, NULL, 0, true, &carry, NULL, 1) && carry == 129);

    double values[] = {-0.0, -2.0, 3.0};
    assert(me_scan_span(ME_FLOAT64, true, values, 1, true, &carry, values, sizeof(double)));
    assert(signbit(values[0]));
    assert(me_scan_span(ME_FLOAT64, true, values + 1, 2, false, &carry, values + 1, sizeof(double)));
    assert(values[1] == 0 && !signbit(values[1]) && values[2] == 0 && !signbit(values[2]));
    assert(!me_scan_span(ME_COMPLEX128, false, NULL, 0, true, &carry, NULL, 1));
    uint64_t wide[2] = {0};
    double pairs[][2] = {{1, 2}, {3, 4}, {-2, -3}};
    assert(me_scan_span_wide(ME_COMPLEX128, true, pairs, 2, true, wide, pairs, 16));
    assert(me_scan_span_wide(ME_COMPLEX128, true, pairs + 2, 1, false, wide, pairs + 2, 16));
    assert(pairs[1][0] == -5 && pairs[1][1] == 10 && pairs[2][0] == 40 && pairs[2][1] == -5);
    float lanes[][2] = {{1, -0.0f}, {3, 4}, {-2, -3}}, out[3][2];
    assert(me_scan_span_wide(ME_COMPLEX64, false, lanes, 3, true, wide, out + 2, -8));
    assert(signbit(out[2][1]) && out[0][0] == 2 && out[0][1] == 1);
    const double delta = 0x1p-27;
    double cancel[][2] = {{1 + delta, 1}, {1 - delta, 1}};
    double result[2][2];
    for (unsigned mode = 0; mode < 3; mode++) {
        assert(me_scan_span_ordered(ME_COMPLEX128, true, cancel, 2, true, wide, result, 16, mode));
        assert(result[1][0] == (mode == 1 ? -delta * delta : 0));
    }
    assert(!me_scan_span_ordered(ME_COMPLEX128, true, cancel, 2, true, wide, result, 16, 3));
    me_pairwise_sum_state states[2];
    assert(me_pairwise_sum_init(states, ME_FLOAT32) == ME_PAIRWISE_SUM_SUCCESS);
    assert(me_pairwise_sum_init(states + 1, ME_FLOAT32) == ME_PAIRWISE_SUM_SUCCESS);
    const uint8_t mask[] = {1, 0, 1};
    size_t accepted;
    assert(me_pairwise_sum_complex_update(states, lanes, mask, 3, &accepted) && accepted == 2);
    float re, im;
    assert(me_pairwise_sum_finish(states, &re) == ME_PAIRWISE_SUM_SUCCESS);
    assert(me_pairwise_sum_finish(states + 1, &im) == ME_PAIRWISE_SUM_SUCCESS);
    assert(re == -1 && im == -3);
    return 0;
}
