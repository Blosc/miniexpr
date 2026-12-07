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
    float small[][2] = {{16777216, -0.0f}, {1, 0}, {-16777216, 0}};
    double widened[3][2];
    bool cast_invalid = false;
    assert(me_scan_span_c64_to_c128(false, small, 2, true, wide, widened + 2, -16, 0, &cast_invalid));
    assert(me_scan_span_c64_to_c128(false, small + 2, 1, false, wide, widened, -16, 0, &cast_invalid));
    assert(signbit(widened[2][1]) && widened[1][0] == 16777217 && widened[0][0] == 1);
    float large[][2] = {{1e30f, 0}, {1e30f, 0}};
    assert(me_scan_span_c64_to_c128(true, large, 2, true, wide, widened, 16, 0, &cast_invalid));
    assert(widened[1][0] == (double)large[0][0] * large[1][0]);
    assert(!cast_invalid);
    const uint32_t signaling[2] = {UINT32_C(0xff800001), 0};
    assert(me_scan_span_c64_to_c128(false, signaling, 1, true, wide, widened, 16, 0, &cast_invalid));
    assert(cast_invalid && isnan(widened[0][0]) && signbit(widened[0][0]));
    unsigned cast_flags = 0;
    const double narrow[][2] = {{16777216., 1.}, {1., 0.}, {-16777216., 2.}};
    assert(me_scan_span_c128_to_c64(false, narrow, 2, true, wide, out+2, -8, 0, &cast_flags));
    assert(me_scan_span_c128_to_c64(false, narrow+2, 1, false, wide, out, -8, 0, &cast_flags));
    assert(out[0][0] == 0 && out[0][1] == 3 && !cast_flags);
    const double delta = 0x1p-27;
    double cancel[][2] = {{1 + delta, 1}, {1 - delta, 1}};
    double result[2][2];
    for (unsigned mode = 0; mode < 3; mode++) {
        assert(me_scan_span_ordered(ME_COMPLEX128, true, cancel, 2, true, wide, result, 16, mode));
        assert(result[1][0] == (mode == 1 ? -delta * delta : 0));
    }
    assert(!me_scan_span_ordered(ME_COMPLEX128, true, cancel, 2, true, wide, result, 16, 3));
    unsigned map_flags = 0;
    assert(me_complex_map_span(ME_COMPLEX128, '*', cancel, cancel + 1, 1, 1, result, &map_flags));
    assert(result[0][0] == -delta * delta && result[0][1] == 2 && !map_flags);
    assert(me_complex_map_span(ME_COMPLEX64, 'n', lanes, NULL, 1, 0, out, &map_flags));
    assert(out[0][0] == -1 && !signbit(out[0][1]));
    assert(me_complex_map_span(ME_COMPLEX64, 'c', lanes, NULL, 1, 0, out, &map_flags));
    assert(out[0][0] == 1 && !signbit(out[0][1]) && !map_flags);
    double numerator[2] = {-1, 1 + delta}, denominator[2] = {1, 1 - delta};
    assert(me_complex_map_span(ME_COMPLEX128, '/', numerator, denominator, 1, 0, result, &map_flags));
    assert(result[0][0] == 0);
    assert(me_complex_map_span(ME_COMPLEX128, '/', numerator, denominator, 1, 1, result, &map_flags));
    assert(result[0][0] < 0);
    assert(!me_complex_map_span(ME_COMPLEX64, '*', lanes, NULL, 1, 0, out, &map_flags));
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
    assert(me_pairwise_sum_init(states, ME_FLOAT32) == ME_PAIRWISE_SUM_SUCCESS);
    assert(me_pairwise_sum_init(states+1, ME_FLOAT32) == ME_PAIRWISE_SUM_SUCCESS);
    assert(me_pairwise_sum_complex_update_as(states, ME_COMPLEX128, narrow, mask, 3, &accepted));
    assert(accepted == 2 && !me_pairwise_sum_finish(states, &re) && !me_pairwise_sum_finish(states+1, &im));
    assert(re == 0 && im == 3);
    return 0;
}
