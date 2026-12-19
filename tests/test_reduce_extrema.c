#include "miniexpr_reduce.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <fenv.h>
#include <stdio.h>

#define CHECK_TYPE(TYPE, DTYPE) do { \
    TYPE values[] = {3, 1, 1, 4, 4}; \
    for (int minimum = 0; minimum <= 1; minimum++) { \
        uint64_t whole, split_value; \
        assert(me_extrema_span(DTYPE, values, 5, 0, false, minimum, &whole)); \
        assert(me_extrema_span(DTYPE, values, 2, 0, false, minimum, &split_value)); \
        assert(me_extrema_span(DTYPE, values + 2, 3, split_value, true, minimum, &split_value)); \
        assert(whole == split_value); \
        me_argextrema_state serial = {0}, split = {0}, tail = {0}; \
        assert(me_argextrema_update(DTYPE, values, 5, 100, minimum, &serial)); \
        assert(serial.index == (minimum ? 101 : 103)); \
        assert(me_argextrema_update(DTYPE, values + 2, 3, 102, minimum, &tail)); \
        /* Deliberately merge in reverse position order. */ \
        assert(me_argextrema_merge(DTYPE, &split, tail.value, tail.index, minimum)); \
        assert(me_argextrema_update(DTYPE, values, 2, 100, minimum, &split)); \
        assert(split.index == serial.index && split.value == serial.value); \
    } \
} while (0)

static void test_integers(void) {
    CHECK_TYPE(int8_t, ME_INT8);
    CHECK_TYPE(int16_t, ME_INT16);
    CHECK_TYPE(int32_t, ME_INT32);
    CHECK_TYPE(int64_t, ME_INT64);
    CHECK_TYPE(uint8_t, ME_UINT8);
    CHECK_TYPE(uint16_t, ME_UINT16);
    CHECK_TYPE(uint32_t, ME_UINT32);
    CHECK_TYPE(uint64_t, ME_UINT64);
    CHECK_TYPE(float, ME_FLOAT32);
    CHECK_TYPE(double, ME_FLOAT64);
    uint64_t large[] = {UINT64_MAX - 1, UINT64_MAX, UINT64_MAX};
    me_argextrema_state state = {0};
    assert(me_argextrema_update(ME_UINT64, large, 3, 0, false, &state));
    assert(state.index == 1 && state.value == UINT64_MAX);
    int64_t signed_values[] = {INT64_MIN, INT64_MAX, INT64_MIN};
    state.initialized = false;
    assert(me_argextrema_update(ME_INT64, signed_values, 3, 0, true, &state));
    assert(state.index == 0);
    bool truth[] = {false, true, true};
    state.initialized = false;
    assert(me_argextrema_update(ME_BOOL, truth, 3, 0, false, &state));
    assert(state.index == 1);
    uint8_t noncanonical[] = {2, 1, 3};
    state.initialized = false;
    assert(me_argextrema_update(ME_BOOL, noncanonical, 3, 0, true, &state));
    assert(state.index == 0);
}

static void test_floating(me_dtype dtype) {
    for (int minimum = 0; minimum <= 1; minimum++) {
        uint64_t result = 0;
        float f[] = {-0.0f, 0.0f, -0.0f};
        double d[] = {-0.0, 0.0, -0.0};
        const void *values = dtype == ME_FLOAT32 ? (void *)f : (void *)d;
        assert(me_extrema_span(dtype, values, 3, 0, false, minimum, &result));
        if (dtype == ME_FLOAT32) {
            float v; memcpy(&v, &result, 4);
            assert(!!signbit(v) == !!minimum);
        } else {
            double v; memcpy(&v, &result, 8);
            assert(!!signbit(v) == !!minimum);
        }
        me_argextrema_state state = {0};
        assert(me_argextrema_update(dtype, values, 3, 0, minimum, &state));
        assert(state.index == 0);  /* Zero sign is NOT an arg-extrema tie-breaker. */
        if (dtype == ME_FLOAT32) {
            uint32_t bits[] = {0x3f800000u, 0xffc00011u, 0x7fc00022u};
            memcpy(f, bits, sizeof(f));
        } else {
            uint64_t bits[] = {UINT64_C(0x3ff0000000000000),
                              UINT64_C(0xfff8000000000011), UINT64_C(0x7ff8000000000022)};
            memcpy(d, bits, sizeof(d));
        }
        state.initialized = false;
        assert(me_argextrema_update(dtype, values, 3, 0, minimum, &state));
        assert(state.index == 1);
        assert(me_extrema_span(dtype, values, 3, 0, false, minimum, &result));
        assert(result == state.value);
        /* Unaligned input and nonzero initial state use the same rules. */
        unsigned char unaligned[25] = {0};
        size_t width = me_extrema_itemsize(dtype);
        memcpy(unaligned + 1, values, 3 * width);
        uint64_t again = 0;
        assert(me_extrema_float(dtype, unaligned + 1, 3, result, true, minimum, &again));
        assert(again == result);
    }
}

static void test_signaling_nan(void) {
    uint64_t raw[] = {UINT64_C(0x3ff0000000000000),
                      UINT64_C(0xfff0000000000011), UINT64_C(0x7ff0000000000022)};
    uint64_t out = 0;
    assert(me_extrema_float(ME_FLOAT64, raw, 3, 0, false, true, &out));
    assert(out == UINT64_C(0xfff8000000000011));
    uint32_t raw32[] = {0x3f800000u, 0xff800011u, 0x7f800022u};
    assert(me_extrema_float(ME_FLOAT32, raw32, 3, 0, false, false, &out));
    assert((uint32_t)out == 0xffc00011u);
    me_argextrema_state state = {0};
    assert(me_argextrema_update(ME_FLOAT64, raw, 3, 0, true, &state));
    assert(state.index == 1);
    /* A NaN in the earlier partition wins regardless of completion order. */
    me_argextrema_state merged = {0};
    assert(me_argextrema_update(ME_FLOAT64, raw + 2, 1, 2, true, &merged));
    assert(me_argextrema_merge(ME_FLOAT64, &merged, state.value, state.index, true));
    assert(merged.index == 1);
}

static void test_simd_spans(void) {
    /* Exercise 8-way SIMD/unrolled paths (length 37: 4 full octets + 5 tail). */
    double d[37];
    float f[37];
    int32_t i32[37];
    uint64_t u64[37];
    for (size_t i = 0; i < 37; i++) {
        d[i] = (double)((int)i - 18) * 1.25;
        f[i] = (float)((int)i - 18) * 1.25f;
        i32[i] = (int32_t)i - 18;
        u64[i] = (uint64_t)i + 1;
    }
    uint64_t out = 0;
    double dval = 0.0;
    float fval = 0.0f;
#ifdef FE_INVALID
    /* A finite double whose low word is a signaling NaN when read as float. */
    uint64_t seed = UINT64_C(0x3ff000007f800001);
    feclearexcept(FE_ALL_EXCEPT);
    assert(me_extrema_span(ME_FLOAT64, d, 1, seed, true, false, &out));
    assert(out == seed && !fetestexcept(FE_INVALID));
#endif
    assert(me_extrema_span(ME_FLOAT64, d, 37, 0, false, true, &out));
    memcpy(&dval, &out, 8);
    assert(dval == -18.0 * 1.25);
    assert(me_extrema_span(ME_FLOAT64, d, 37, 0, false, false, &out));
    memcpy(&dval, &out, 8);
    assert(dval == 18.0 * 1.25);
    assert(me_extrema_span(ME_FLOAT32, f, 37, 0, false, true, &out));
    memcpy(&fval, &out, 4);
    assert(fval == -18.0f * 1.25f);
    assert(me_extrema_span(ME_FLOAT32, f, 37, 0, false, false, &out));
    memcpy(&fval, &out, 4);
    assert(fval == 18.0f * 1.25f);
    assert(me_extrema_span(ME_INT32, i32, 37, 0, false, true, &out));
    assert((int64_t)out == -18);
    assert(me_extrema_span(ME_INT32, i32, 37, 0, false, false, &out));
    assert((int64_t)out == 18);
    assert(me_extrema_span(ME_UINT64, u64, 37, 0, false, true, &out));
    assert(out == 1);
    assert(me_extrema_span(ME_UINT64, u64, 37, 0, false, false, &out));
    assert(out == 37);

    /* Signed zero preference on SIMD spans: -0.0 wins min, +0.0 wins max. */
    double zeros[37];
    for (size_t i = 0; i < 37; i++) {
        zeros[i] = 0.0;
    }
    zeros[19] = -0.0;
    assert(me_extrema_span(ME_FLOAT64, zeros, 37, 0, false, true, &out));
    memcpy(&dval, &out, 8);
    assert(dval == 0.0 && signbit(dval));
    assert(me_extrema_span(ME_FLOAT64, zeros, 37, 0, false, false, &out));
    memcpy(&dval, &out, 8);
    assert(dval == 0.0 && !signbit(dval));

    /* First-NaN payload preserved across multiple NaNs in SIMD spans. */
    uint64_t nan1 = UINT64_C(0xfff8000000000011);
    uint64_t nan2 = UINT64_C(0x7ff8000000000022);
    memcpy(&d[13], &nan1, 8);
    memcpy(&d[29], &nan2, 8);
    assert(me_extrema_span(ME_FLOAT64, d, 37, 0, false, true, &out));
    assert(out == nan1);
    assert(me_extrema_span(ME_FLOAT64, d, 37, 0, false, false, &out));
    assert(out == nan1);

    uint32_t nan32_1 = 0xffc00011u;
    uint32_t nan32_2 = 0x7fc00022u;
    memcpy(&f[9], &nan32_1, 4);
    memcpy(&f[35], &nan32_2, 4);
    assert(me_extrema_span(ME_FLOAT32, f, 37, 0, false, true, &out));
    assert((uint32_t)out == nan32_1);
    assert(me_extrema_span(ME_FLOAT32, f, 37, 0, false, false, &out));
    assert((uint32_t)out == nan32_1);

    /* Quiet NaN in an 8+ element SIMD span must preserve payload without raising FE_INVALID. */
    double qnan_zeros[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    memcpy(&qnan_zeros[3], &nan1, 8);
    for (int minimum = 0; minimum <= 1; minimum++) {
#ifdef FE_INVALID
        feclearexcept(FE_ALL_EXCEPT);
#endif
        assert(me_extrema_span(ME_FLOAT64, qnan_zeros, 8, 0, false, minimum, &out));
        assert(out == nan1);
#ifdef FE_INVALID
        assert((fetestexcept(FE_INVALID)) == 0);
#endif
    }
    float qnan_zeros32[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    memcpy(&qnan_zeros32[5], &nan32_1, 4);
    for (int minimum = 0; minimum <= 1; minimum++) {
#ifdef FE_INVALID
        feclearexcept(FE_ALL_EXCEPT);
#endif
        assert(me_extrema_span(ME_FLOAT32, qnan_zeros32, 8, 0, false, minimum, &out));
        assert((uint32_t)out == nan32_1);
#ifdef FE_INVALID
        assert((fetestexcept(FE_INVALID)) == 0);
#endif
    }

    /* Unchecked integer sum/prod and truth spans over 37 elements. */
    double order_values[] = {-0.0, NAN, 0.0, -INFINITY, NAN};
    int64_t order[] = {4, 3, 2, 1, 0}, work[5], expected_order[] = {3, 2, 0, 4, 1};
    uint64_t keys[5];
    int64_t empty_order = 23;
    assert(me_argsort_refine(ME_UINT8, NULL, 0, &empty_order, NULL, NULL));
    assert(empty_order == 23);
    assert(me_argsort_refine(ME_FLOAT64, order_values, 5, order, work, keys));
    assert(!memcmp(order, expected_order, sizeof(order)));
    uint32_t labels[5][2] = {{256, 1}, {255, 0}, {256, 0}, {255, 0}, {256, 1}};
    assert(me_argsort_refine_text(labels, 5, sizeof(labels[0]), 4, order, work));
    assert(!memcmp(order, (int64_t[]){3, 1, 2, 0, 4}, sizeof(order)));
    uint16_t half[] = {0xfe00, 0x8000, 0, 0xfc00, 0x7c00};
    assert(me_argsort_refine_key(ME_ORDER_FLOAT16, half, 5, order, work, keys));
    assert(!memcmp(order, (int64_t[]){3, 1, 2, 4, 0}, sizeof(order)));
    int64_t times[] = {INT64_MIN, 0, INT64_MAX, INT64_MIN + 1, -3};
    assert(me_argsort_refine_key(ME_ORDER_TIME64, times, 5, order, work, keys));
    assert(!memcmp(order, (int64_t[]){3, 4, 1, 2, 0}, sizeof(order)));
    uint8_t mask[] = {1, 0, 0xff, 1};
    int16_t masked_values[] = {-4, 99, 2, 5};
    size_t selected = 0;
    out = UINT64_MAX;
    assert(me_sum_masked_integer_span(ME_INT16, masked_values, mask, 4, &out, &selected));
    assert(out == 2 && selected == 3);
    assert(me_sum_span(ME_INT32, i32, 37, 0, false, &out));
    assert((int64_t)out == 0);
    assert(me_sum_span(ME_UINT64, u64, 37, 0, false, &out));
    assert(out == 37 * 38 / 2);
    uint8_t ones[37];
    for (size_t i = 0; i < 37; i++) {
        ones[i] = (i < 5) ? 2 : 1;
    }
    assert(me_prod_span(ME_UINT8, ones, 37, 1, false, &out));
    assert(out == 32);
    bool truth = false;
    assert(me_truth_span(ME_UINT8, ones, 37, true, true, &truth) && truth);
    ones[23] = 0;
    assert(me_truth_span(ME_UINT8, ones, 37, true, true, &truth) && !truth);
    assert(me_truth_span(ME_UINT8, ones, 37, false, false, &truth) && truth);
    assert(me_truth_span(ME_FLOAT64, zeros, 37, false, false, &truth) && !truth);
    assert(me_truth_span(ME_FLOAT64, d, 37, false, false, &truth) && truth);
}

int main(void) {
    const uint8_t raw_bool[] = {0, 2, 255, 0, 4, 1, 0, 128, 77};
    uint64_t count;
    assert(me_sum_span(ME_BOOL, raw_bool, sizeof(raw_bool), 0, false, &count) && count == 6);
    test_integers();
    test_floating(ME_FLOAT32);
    test_floating(ME_FLOAT64);
    test_signaling_nan();
    test_simd_spans();
    me_argextrema_state state = {0};
    assert(!me_argextrema_update(ME_AUTO, NULL, 1, 0, true, &state));
    assert(!me_argextrema_merge(ME_AUTO, &state, 0, 0, true));
    assert(!me_argextrema_update(ME_FLOAT64, NULL, 1, INT64_MAX, true, &state));
    puts("shared extrema and arg-extrema: passed");
    return 0;
}
