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
    return 0;
}
