/* Shared scalar extrema, arg-extrema, and moments for embedding schedulers.
 * Callers validate buffers and own the floating environment. No allocation,
 * alignment requirement, or dependency on the graph executor.
 */
#ifndef MINIEXPR_REDUCE_H
#define MINIEXPR_REDUCE_H
#include "miniexpr_types.h"
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ME_EXTREMA_REDUCE_API 1
#define ME_EXTREMA_SPAN_API 1

#define ME_MOMENTS_REDUCE_API 1

#define ME_PAIRWISE_SUM_API 1
#define ME_PAIRWISE_SUM_LEAF_ITEMS 128

/* Shared graph accumulator policy, independent of array traversal/artifacts.
 * ME_AUTO means an invalid/unsupported request. Explicit truth accumulator
 * requests retain the adapter's rejection contract. */
#define ME_SERIAL_REDUCE_API 1
typedef enum {
    ME_REDUCTION_NONE,
    ME_REDUCTION_SUM,
    ME_REDUCTION_PROD,
    ME_REDUCTION_MIN,
    ME_REDUCTION_MAX,
    ME_REDUCTION_ANY,
    ME_REDUCTION_ALL
} me_reduction_kind;
ME_EXPORT me_dtype me_reduce_accumulator_dtype(me_dtype source, me_reduction_kind kind, me_dtype requested);
/* Native scalar bytes in uint64_t storage; false for extrema (no identity) or
 * non-real accumulator dtypes. */
ME_EXPORT bool me_reduce_identity(me_reduction_kind kind, me_dtype accumulator, uint64_t *out);

/* Stably refine an existing permutation by one native real key. NaNs sort last,
 * signed zeros tie. Scratch and keys each have count entries and do not alias. */
#define ME_ARGSORT_REFINE_API 3
/* Additional ordering projections. Numeric me_dtype values are valid keys too.
 * ME_ORDER_SWAPPED reads a non-native-endian scalar of the same width. */
typedef enum {
    ME_ORDER_FLOAT16 = 64, ME_ORDER_TIME64, ME_ORDER_ISNAN32, ME_ORDER_ISNAN64, ME_ORDER_FLOAT16_NAN_FIRST,
    ME_ORDER_SWAPPED = 128
} me_order_projection;
ME_EXPORT size_t me_order_itemsize(unsigned key_type);
ME_EXPORT bool me_argsort_refine_key(unsigned key_type, const void *values, size_t count,
                                     int64_t *positions, int64_t *scratch, uint64_t *keys);
ME_EXPORT bool me_argsort_refine(me_dtype dtype, const void *values, size_t count,
                                 int64_t *positions, int64_t *scratch, uint64_t *keys);

/* Stably refine positions over contiguous records of unsigned 8- or 32-bit keys. */
ME_EXPORT bool me_argsort_refine_text(const void *values, size_t count, size_t bytes, size_t unit,
                                      int64_t *positions, int64_t *scratch);

#define ME_MASKED_SUM_SPAN_API 1
/* Add selected integer lanes modulo 2**64 and return the number selected. */
ME_EXPORT bool me_sum_masked_integer_span(me_dtype dtype, const void *values, const uint8_t *mask,
                                          size_t count, uint64_t *sum, size_t *selected);

#define ME_SATURATING_MEAN_SPAN_API 1
/* Add selected truncated, saturated float lanes modulo 2**64. A NULL mask
 * selects every lane. The caller narrows the total to the accumulator width. */
ME_EXPORT bool me_sum_saturating_float_span(me_dtype source, me_dtype accumulator, const void *values,
                                            const uint8_t *mask, size_t count, uint64_t *sum,
                                            size_t *selected, unsigned *flags);

/* Serial default-accumulator spans. The caller validates buffers, supplies
 * initial accumulator bytes in uint64_t storage and owns the FP scope.
 * Floating sums/products preserve each rounding step and span order.
 * Integer checked=false is graph modulo arithmetic; checked=true retains DSL
 * range errors. Complex values/explicit accumulator conversions are not
 * supported by these two span entry points. Output publishes only on success. */
ME_EXPORT bool me_sum_span(me_dtype source, const void *values, size_t count,
    uint64_t initial, bool checked, uint64_t *out);
ME_EXPORT bool me_prod_span(me_dtype source, const void *values, size_t count,
    uint64_t initial, bool checked, uint64_t *out);

/* Non-short-circuiting graph/array truth reduction over a native span.
 * Evaluates every lane so floating-point diagnostics (e.g. signaling NaNs)
 * are preserved. Quiet and signaling NaNs are truthy (matching NumPy and
 * dsl_array.c). Complex dtypes are not admitted here. */
#define ME_TRUTH_REDUCE_API 1
ME_EXPORT bool me_truth_span(me_dtype source, const void *values, size_t count,
    bool initial, bool all, bool *out);

/* Store a reduced scalar from host-order uint64_t accumulator storage into
 * native output bytes of dtype's width, safely on both little- and
 * big-endian hosts. Float32/float64 values live in the first 4/8 bytes of
 * `value` (as written by me_sum_span/me_prod_span/me_extrema_span). */
#define ME_REDUCE_STORE_SCALAR_API 1
ME_EXPORT bool me_reduce_store_scalar(me_dtype dtype, uint64_t value, void *out);

/* Inclusive sum/product of contiguous real values in accumulator dtype. The caller
 * validates span extents and supplies a signed output byte stride; exact contiguous
 * in-place operation is supported. seed_first copies the first lane unchanged.
 * Otherwise carry continues a previous span (or starts with me_reduce_identity).
 * Floating carry uses native bytes; integer carry holds the accumulator's low bits.
 * An empty span leaves carry unchanged. The caller owns the FP environment. */
#define ME_SCAN_SPAN_API 9
/* Component arithmetic in storage precision (c conjugates the input). The multiplication contraction is
 * selected by the caller just as for ordered products. For division, a nonzero
 * contraction requests fused multiply-add in the scaled quotient.
 * The unary 'e' computes complex exponential and reports software flags. */
ME_EXPORT bool me_complex_map_span(me_dtype dtype, char op, const void *left, const void *right,
                                   size_t count, unsigned contraction, void *output, unsigned *flags);
ME_EXPORT bool me_scan_span(me_dtype dtype, bool product, const void *values, size_t count,
                            bool seed_first, uint64_t *state, void *output, int64_t stride);

/* As me_scan_span, with two native components of carry for complex values. */
ME_EXPORT bool me_scan_span_wide(me_dtype dtype, bool product, const void *values, size_t count,
                                 bool seed_first, uint64_t state[2], void *output, int64_t stride);

/* Each component may fuse its first or second product (bits 0/1 for real,
 * 2/3 for imaginary). Zero rounds every product separately. */
ME_EXPORT bool me_scan_span_ordered(me_dtype dtype, bool product, const void *values, size_t count,
                                    bool seed_first, uint64_t state[2], void *output, int64_t stride,
                                    unsigned contraction);

/* Widen before accumulation. A signaling input sets *cast_invalid (sticky across spans). */
ME_EXPORT bool me_scan_span_c64_to_c128(bool product, const void *values, size_t count, bool seed_first,
                                        uint64_t state[2], void *output, int64_t stride, unsigned contraction, bool *cast_invalid);

/* Narrow input before accumulation, collecting conversion exceptions separately. */
ME_EXPORT bool me_scan_span_c128_to_c64(bool product, const void *values, size_t count, bool seed_first,
                                        uint64_t state[2], void *output, int64_t stride, unsigned contraction,
                                        unsigned *cast_flags);

enum {
    ME_PAIRWISE_SUM_SUCCESS = 0,
    ME_PAIRWISE_SUM_ERR_INVALID_ARG = -4
};

/* Invocation-local streaming state. No FP environment management: hosts scope
 * their own arithmetic diagnostics. Append complete logical leaves in order;
 * update accepts raw boundary fragments. Never merge arbitrary storage sums.
 * finish consumes the state; reinitialize before another reduction. */
typedef struct {
    union { float f32[8]; double f64[8]; } lanes;
    uint64_t tree[sizeof(size_t) * CHAR_BIT];
    size_t used, occupied, leaves;
    me_dtype dtype;
} me_pairwise_sum_state;

ME_EXPORT int me_pairwise_sum_init(me_pairwise_sum_state *state, me_dtype dtype);
ME_EXPORT int me_pairwise_sum_update(me_pairwise_sum_state *state,
    const void *values, size_t count);
/* Accumulate interleaved components into two same-precision states. */
ME_EXPORT bool me_pairwise_sum_complex_update_cast(me_pairwise_sum_state states[2], me_dtype source,
                                                   const void *values, const uint8_t *mask, size_t count,
                                                   bool cast_before_mask, size_t *accepted);
ME_EXPORT bool me_pairwise_sum_complex_update_as(me_pairwise_sum_state states[2], me_dtype source,
                                                 const void *values, const uint8_t *mask, size_t count,
                                                 size_t *accepted);
ME_EXPORT bool me_pairwise_sum_complex_update(me_pairwise_sum_state states[2], const void *values,
                                              const uint8_t *mask, size_t count, size_t *accepted);
ME_EXPORT int me_pairwise_sum_append(me_pairwise_sum_state *state,
    const void *leaves, size_t count);
ME_EXPORT int me_pairwise_sum_leaves(me_dtype dtype, const void *values,
    size_t count, void *leaves, size_t capacity);
/* Merge an aligned suffix state into `dst` (whose partial leaf must be empty
 * and whose leaf count must be aligned to `src`'s highest occupied tree level),
 * preserving the exact bitwise carry tree of serial streaming. */
ME_EXPORT int me_pairwise_sum_merge(me_pairwise_sum_state *dst,
    const me_pairwise_sum_state *src);
ME_EXPORT int me_pairwise_sum_finish(me_pairwise_sum_state *state, void *output);

/* Packed doubles (count, origin, mean offset, M2), for embedding schedulers. Counts
 * must stay exactly representable (<= 2**53). Float32 inputs are widened before
 * accumulation; callers cast the final result to their requested dtype.
 * Two centered scans of each already-decoded span avoid Welford's per-lane
 * division dependency without the cancellation of E[x*x] - E[x]*E[x].
 */
static inline bool me_moments_span(me_dtype dtype, const void *values,
    size_t count, double out[4]) {
    if ((dtype != ME_FLOAT32 && dtype != ME_FLOAT64) ||
        (uint64_t)count > UINT64_C(9007199254740992)) return false;
    out[0] = (double)count;
    out[1] = out[2] = out[3] = 0;
    if (!count) return true;
#define ME_MOMENTS_SCAN(TYPE) do { \
    const unsigned char *data = (const unsigned char *)values; \
    TYPE first; memcpy(&first, data, sizeof(first)); \
    double origin = first, sums[8] = {0}; \
    size_t i = 0; \
    for (; i + 8 <= count; i += 8) { \
        TYPE blk[8]; memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
        for (size_t k = 0; k < 8; k++) { \
            sums[k] += (double)blk[k] - origin; \
        } \
    } \
    for (; i < count; i++) { \
        TYPE raw; memcpy(&raw, data + i * sizeof(raw), sizeof(raw)); \
        sums[i % 8] += (double)raw - origin; \
    } \
    double total = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + \
                   ((sums[4] + sums[5]) + (sums[6] + sums[7])); \
    double offset = total / (double)count; \
    bool absolute = !isfinite(offset) && isfinite(origin); \
    if (absolute) { \
        memset(sums, 0, sizeof(sums)); \
        i = 0; \
        for (; i + 8 <= count; i += 8) { \
            TYPE blk[8]; memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
            for (size_t k = 0; k < 8; k++) { \
                sums[k] += (double)blk[k] / (double)count; \
            } \
        } \
        for (; i < count; i++) { \
            TYPE raw; memcpy(&raw, data + i * sizeof(raw), sizeof(raw)); \
            sums[i % 8] += (double)raw / (double)count; \
        } \
        offset = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + \
                 ((sums[4] + sums[5]) + (sums[6] + sums[7])); \
    } \
    memset(sums, 0, sizeof(sums)); \
    i = 0; \
    if (absolute) { \
        for (; i + 8 <= count; i += 8) { \
            TYPE blk[8]; memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
            for (size_t k = 0; k < 8; k++) { \
                double deviation = (double)blk[k] - offset; \
                sums[k] += deviation * deviation; \
            } \
        } \
    } else { \
        for (; i + 8 <= count; i += 8) { \
            TYPE blk[8]; memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
            for (size_t k = 0; k < 8; k++) { \
                double deviation = ((double)blk[k] - origin) - offset; \
                sums[k] += deviation * deviation; \
            } \
        } \
    } \
    for (; i < count; i++) { \
        TYPE raw; memcpy(&raw, data + i * sizeof(raw), sizeof(raw)); \
        double deviation = absolute ? (double)raw - offset : ((double)raw - origin) - offset; \
        sums[i % 8] += deviation * deviation; \
    } \
    out[1] = absolute ? 0 : origin; \
    out[2] = offset; \
    out[3] = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + \
             ((sums[4] + sums[5]) + (sums[6] + sums[7])); \
} while (0)
    if (dtype == ME_FLOAT32) { ME_MOMENTS_SCAN(float); }
    else { ME_MOMENTS_SCAN(double); }
#undef ME_MOMENTS_SCAN
    return true;
}

/* Chan's parallel merge. Merge in logical span order for repeatable results.
 * Non-finite input makes the variance NaN, as in a centered two-pass reducer.
 */
static inline bool me_moments_merge(double state[4], const double part[4]) {
    if (!(part[0] >= 0) || !(state[0] >= 0) ||
        part[0] > 9007199254740992.0 ||
        state[0] > 9007199254740992.0 - part[0] ||
        floor(part[0]) != part[0] || floor(state[0]) != state[0]) return false;
    if (!part[0]) return true;
    if (!state[0]) {
        memcpy(state, part, 4 * sizeof(double));
        return true;
    }
    double count = state[0] + part[0];
    /* Keep the origin separate: rounding an absolute mean at a large offset
     * would destroy low bits before the next merge. */
    double delta = (part[1] - state[1]) + (part[2] - state[2]);
    state[3] += part[3] + delta * (delta * (state[0] / count)) * part[0];
    if (isfinite(state[1]) && isfinite(part[1]) && !isfinite(delta)) {
        state[2] = (state[1] + state[2]) * (state[0] / count) +
                   (part[1] + part[2]) * (part[0] / count);
        state[1] = 0;
    } else {
        state[2] += delta * (part[0] / count);
    }
    state[0] = count;
    return true;
}

static inline bool me_moments_finish(const double state[4], double ddof,
    bool standard_deviation, double *out) {
    if (!isfinite(ddof) || !(state[0] > ddof) || !state[0]) return false;
    double variance = state[3] / (state[0] - ddof);
    *out = standard_deviation ? sqrt(variance) : variance;
    return true;
}

#define ME_MOMENTS_SIGNED_DENOMINATOR_API 1
/* Public NumPy-style diagnostics for the degree-of-freedom correction and square root. */
static inline bool me_moments_finish_signed(const double state[4], double ddof,
    bool standard_deviation, double *out, unsigned *flags) {
    if (!isfinite(ddof) || state[0] <= 0) return false;
    double divisor = state[0] - ddof;
    double variance = state[3] / divisor;
    if (divisor == 0 && isfinite(state[3]))
        *flags |= state[3] == 0 ? ME_FP_INVALID : ME_FP_DIVIDE;
    if (standard_deviation && variance < 0) *flags |= ME_FP_INVALID;
    *out = standard_deviation ? sqrt(variance) : variance;
    return true;
}

typedef struct {
    uint64_t value;
    int64_t index;
    bool initialized;
} me_argextrema_state;

/* Equal values (including signed zeros) choose the earliest logical position.
 * NaNs outrank finite values; among NaNs the earliest position wins. Comparing
 * floating values through double matches the native graph's float32 widening.
 * Index reductions preserve the selected value representation unchanged.
 */
static inline bool me_argextrema_merge(me_dtype dtype, me_argextrema_state *state,
    uint64_t value, int64_t index, bool minimum) {
    if (dtype < ME_BOOL || dtype > ME_FLOAT64 || index < 0) return false;
    bool better = !state->initialized;
    bool equal = false;
#define ME_ARG_COMPARE(TYPE) do { \
    TYPE a, b; \
    memcpy(&a, &state->value, sizeof(a)); \
    memcpy(&b, &value, sizeof(b)); \
    better = minimum ? b < a : b > a; \
    equal = b == a; \
} while (0)
    if (state->initialized) {
        switch (dtype) {
        case ME_BOOL: {
            bool a = state->value != 0, b = value != 0;
            better = minimum ? b < a : b > a;
            equal = b == a;
            break;
        }
        case ME_UINT8: ME_ARG_COMPARE(uint8_t); break;
        case ME_UINT16: ME_ARG_COMPARE(uint16_t); break;
        case ME_UINT32: ME_ARG_COMPARE(uint32_t); break;
        case ME_UINT64: ME_ARG_COMPARE(uint64_t); break;
        case ME_INT8: ME_ARG_COMPARE(int8_t); break;
        case ME_INT16: ME_ARG_COMPARE(int16_t); break;
        case ME_INT32: ME_ARG_COMPARE(int32_t); break;
        case ME_INT64: ME_ARG_COMPARE(int64_t); break;
        case ME_FLOAT32:
        case ME_FLOAT64: {
            double a, b;
            if (dtype == ME_FLOAT32) {
                float x, y;
                memcpy(&x, &state->value, sizeof(x));
                memcpy(&y, &value, sizeof(y));
                a = x; b = y;
            } else {
                memcpy(&a, &state->value, sizeof(a));
                memcpy(&b, &value, sizeof(b));
            }
            bool an = isnan(a), bn = isnan(b);
            better = bn ? !an : (!an && (minimum ? b < a : b > a));
            equal = (an && bn) || a == b;
            break;
        }
        default: return false;
        }
    }
#undef ME_ARG_COMPARE
    if (better || (equal && index < state->index)) {
        state->value = value;
        state->index = index;
        state->initialized = true;
    }
    return true;
}

static inline size_t me_extrema_itemsize(me_dtype dtype) {
    switch (dtype) {
    case ME_BOOL: case ME_INT8: case ME_UINT8: return 1;
    case ME_INT16: case ME_UINT16: return 2;
    case ME_INT32: case ME_UINT32: case ME_FLOAT32: return 4;
    case ME_INT64: case ME_UINT64: case ME_FLOAT64: return 8;
    default: return 0;
    }
}

static inline bool me_argextrema_update(me_dtype dtype, const void *values,
    size_t count, int64_t origin, bool minimum, me_argextrema_state *state) {
    size_t width = me_extrema_itemsize(dtype);
    if (!width || origin < 0 || count > (uint64_t)(INT64_MAX - origin)) return false;
    if (!count) return true;
    const unsigned char *data = (const unsigned char *)values;
#define ME_ARG_SCAN(TYPE, FLOATING) do { \
    TYPE best; \
    size_t begin = 0; \
    int64_t best_index = state->index; \
    if (state->initialized) memcpy(&best, &state->value, sizeof(best)); \
    else { memcpy(&best, data, sizeof(best)); best_index = origin; begin = 1; } \
    for (size_t i = begin; i < count; i++) { \
        TYPE value; memcpy(&value, data + i * sizeof(value), sizeof(value)); \
        int64_t index = origin + (int64_t)i; \
        if ((minimum ? value < best : value > best) || \
            ((FLOATING) && isnan((double)value) && !isnan((double)best)) || \
            (index < best_index && (value == best || \
                ((FLOATING) && isnan((double)value) && isnan((double)best))))) { \
            best = value; best_index = index; \
        } \
    } \
    state->value = 0; memcpy(&state->value, &best, sizeof(best)); \
    state->index = best_index; state->initialized = true; \
} while (0)
    /* Dispatch once per span, not once per lane. */
    switch (dtype) {
    case ME_BOOL: {
        bool best = state->initialized ? state->value != 0 : data[0] != 0;
        int64_t index = state->initialized ? state->index : origin;
        for (size_t i = state->initialized ? 0 : 1; i < count; i++) {
            bool value = data[i] != 0;
            int64_t position = origin + (int64_t)i;
            if ((minimum ? value < best : value > best) || (value == best && position < index)) {
                best = value; index = position;
            }
        }
        state->value = best ? 1 : 0;
        state->index = index; state->initialized = true;
        break;
    }
    case ME_UINT8: ME_ARG_SCAN(uint8_t, 0); break;
    case ME_UINT16: ME_ARG_SCAN(uint16_t, 0); break;
    case ME_UINT32: ME_ARG_SCAN(uint32_t, 0); break;
    case ME_UINT64: ME_ARG_SCAN(uint64_t, 0); break;
    case ME_INT8: ME_ARG_SCAN(int8_t, 0); break;
    case ME_INT16: ME_ARG_SCAN(int16_t, 0); break;
    case ME_INT32: ME_ARG_SCAN(int32_t, 0); break;
    case ME_INT64: ME_ARG_SCAN(int64_t, 0); break;
    case ME_FLOAT32: ME_ARG_SCAN(float, 1); break;
    case ME_FLOAT64: ME_ARG_SCAN(double, 1); break;
    default: return false;
    }
#undef ME_ARG_SCAN
    return true;
}

/* Float extrema retain the first NaN payload (quieting signaling NaNs),
 * prefer -0 for min and +0 for max, and inspect every lane for FP status.
 * Value-only extrema for resident or decoded spans; integer accumulator
 * bits use the sign- or zero-extended value, matching the graph adapter.
 */
ME_EXPORT bool me_extrema_float(me_dtype dtype, const void *values,
    size_t count, uint64_t initial, bool initialized, bool minimum, uint64_t *out);
ME_EXPORT bool me_extrema_span(me_dtype dtype, const void *values, size_t count,
    uint64_t initial, bool initialized, bool minimum, uint64_t *out);

#ifdef __cplusplus
}
#endif
#endif
