#include "miniexpr_reduce.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>

static void test_saturating_mean(void) {
    const struct {me_dtype dtype; unsigned exponent; bool sign;} cases[] = {
        {ME_INT8, 7, true}, {ME_INT16, 15, true}, {ME_INT32, 31, true}, {ME_INT64, 63, true},
        {ME_UINT8, 8, false}, {ME_UINT16, 16, false}, {ME_UINT32, 32, false}, {ME_UINT64, 64, false},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        unsigned exponent = cases[i].exponent;
        double upper = ldexp(1.0, exponent), lower = cases[i].sign ? -upper : 0;
        uint64_t high = UINT64_MAX >> (64 - exponent), low = cases[i].sign ? ~high : 0;
        const double values[] = {upper, nextafter(upper, 0), lower, nextafter(lower, -INFINITY),
                                 INFINITY, -INFINITY, NAN, -0.75, -0.0};
        const uint64_t expected[] = {high, (uint64_t)values[1], low, low, high, low, 0, 0, 0};
        for (size_t j = 0; j < sizeof(values) / sizeof(*values); j++) {
            uint64_t sum = 0;
            size_t selected = 0;
            unsigned flags = 0;
            assert(me_sum_saturating_float_span(ME_FLOAT64, cases[i].dtype, values + j,
                                                NULL, 1, &sum, &selected, &flags));
            assert(sum == expected[j] && selected == 1);
            bool invalid = j == 0 || (j >= 4 && j <= 6) || (j == 3 && trunc(values[j]) < lower);
            assert(flags == (invalid ? ME_FP_INVALID : 0));
        }
    }
    const float values[] = {INFINITY, 127.75f, NAN, 1.0f};
    const uint8_t mask[] = {0, 1, 0, 1}, empty[] = {0, 0, 0, 0};
    uint64_t sum = 0;
    size_t selected = 99;
    unsigned flags = 0;
    assert(me_sum_saturating_float_span(ME_FLOAT32, ME_INT8, values, empty, 4, &sum, &selected, &flags));
    assert(!sum && !selected && !flags);
    assert(me_sum_saturating_float_span(ME_FLOAT32, ME_INT8, values, mask, 4, &sum, &selected, &flags));
    assert((uint8_t)sum == 128 && selected == 2 && !flags);
}

static void test_complex_exp(void) {
    /* MP arithmetic, evaluated at the exact binary inputs and rounded once. */
    const double input[][2] = {{1.25, -0.75}, {710.1, 0x1.921fb54442d18p-1}, {-744, 0.25}};
    const double reference[][2] = {
        {0x1.46e4655b6e85dp+1, -0x1.3088164579341p+1},
        {0x1.f13907025a0c7p+1023, 0x1.f13907025a0c6p+1023},
        {0x1p-1073, 0},
    };
    double out[3][2];
    unsigned flags = 0;
    assert(me_complex_map_span(ME_COMPLEX128, 'e', input, NULL, 3, 0, out, &flags));
    assert(flags == ME_FP_UNDERFLOW);
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 2; j++) {
            double expected = reference[i][j];
            assert(fabs(out[i][j] - expected) <= fmax(4e-15 * fabs(expected), 0x1p-1074));
        }
    }
    const float wide[2] = {89.0f, 0x1.921fb6p-1f};
    float narrow[2];
    flags = 0;
    assert(me_complex_map_span(ME_COMPLEX64, 'e', wide, NULL, 1, 0, narrow, &flags));
    assert(!flags && fabsf(narrow[0] / 0x1.ddaa84p+127f - 1) < 3e-7f);
    assert(fabsf(narrow[1] / 0x1.ddaa86p+127f - 1) < 3e-7f);

    const double leading[] = {1000, 0x1p-500};
    assert(me_complex_map_span(ME_COMPLEX128, 'e', leading, NULL, 1, 0, out, &flags));
    assert(flags == ME_FP_OVERFLOW && isinf(out[0][0]));
    assert(fabs(out[0][1] / 0x1.9e72379aed73bp+942 - 1) < 4e-15);

    const double special[][2] = {{1, -0.0}, {1, INFINITY}, {INFINITY, -0.0},
                                 {-INFINITY, -0.0}, {NAN, -0.0}, {1, NAN},
                                 {-INFINITY, NAN}, {INFINITY, INFINITY}};
    for (size_t i = 0; i < sizeof(special) / sizeof(*special); i++) {
        flags = 0;
        assert(me_complex_map_span(ME_COMPLEX128, 'e', special[i], NULL, 1, 0, out, &flags));
        if (i == 1 || i == 7) assert(flags == ME_FP_INVALID);
        else assert(!flags);
        if (i == 0) assert(out[0][0] > 2.7 && out[0][0] < 2.8);
        if (i == 2 || i == 7) assert(out[0][0] == INFINITY);
        if (i == 3 || i == 6) assert(out[0][0] == 0 && !signbit(out[0][0]));
        if (i == 1 || i == 4 || i == 5) assert(isnan(out[0][0]));
        if (i == 0 || (i >= 2 && i <= 4)) assert(out[0][1] == 0 && signbit(out[0][1]));
        if (i == 6) assert(out[0][1] == 0 && !signbit(out[0][1]));
        if (i == 1 || i == 5 || i == 7) assert(isnan(out[0][1]));
    }
}

int main(void) {
    test_complex_exp();
    test_saturating_mean();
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
