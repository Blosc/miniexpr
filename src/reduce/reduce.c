/*********************************************************************
  Copyright (c) 2026 Blosc Development Team
  License: BSD 3-Clause (see LICENSE.txt)
**********************************************************************/
#include "miniexpr_reduce.h"
#include "miniexpr_kernel.h"
#include "reduce/menudet_reduce.h"
#include <float.h>

#if defined(__aarch64__) || defined(_M_ARM64)
#define ME_REDUCE_NEON 1
#include <arm_neon.h>
#elif (defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)) && !defined(_M_ARM64EC)
#define ME_REDUCE_SSE2 1
#include <emmintrin.h>
#endif

static bool reduce_float(me_dtype dtype) {
    return dtype == ME_FLOAT32 || dtype == ME_FLOAT64;
}

static bool reduce_complex(me_dtype dtype) {
    return dtype == ME_COMPLEX64 || dtype == ME_COMPLEX128;
}

me_dtype me_reduce_accumulator_dtype(me_dtype source, me_reduction_kind kind, me_dtype requested) {
    if (source < ME_BOOL || source > ME_COMPLEX128 ||
        kind < ME_REDUCTION_NONE || kind > ME_REDUCTION_ALL) {
        return ME_AUTO;
    }
    if (kind == ME_REDUCTION_ANY || kind == ME_REDUCTION_ALL) {
        return requested == ME_AUTO ? ME_BOOL : ME_AUTO;
    }
    if (requested != ME_AUTO) {
        bool compatible = reduce_float(source) ? reduce_float(requested) :
            reduce_complex(source) ? (reduce_float(requested) || reduce_complex(requested)) : true;
        return requested >= ME_BOOL && requested <= ME_COMPLEX128 && compatible ? requested : ME_AUTO;
    }
    if ((kind == ME_REDUCTION_SUM || kind == ME_REDUCTION_PROD) &&
        !reduce_float(source) && !reduce_complex(source)) {
        return source >= ME_UINT8 && source <= ME_UINT64 ? ME_UINT64 : ME_INT64;
    }
    return source;
}

bool me_reduce_identity(me_reduction_kind kind, me_dtype accumulator, uint64_t *out) {
    size_t width = me_extrema_itemsize(accumulator);
    if (!out || !width || (kind != ME_REDUCTION_SUM && kind != ME_REDUCTION_PROD &&
        kind != ME_REDUCTION_ANY && kind != ME_REDUCTION_ALL)) {
        return false;
    }
    uint64_t result = 0;
    if (kind == ME_REDUCTION_PROD || kind == ME_REDUCTION_ALL) {
        if (accumulator == ME_FLOAT32) {
            float one = 1;
            memcpy(&result, &one, sizeof(one));
        } else if (accumulator == ME_FLOAT64) {
            double one = 1;
            memcpy(&result, &one, sizeof(one));
        } else {
            result = 1;
        }
    }
    *out = result;
    return true;
}
static bool serial_span(me_dtype source, const void *values, size_t count,
                        uint64_t initial, bool checked, bool product, uint64_t *out) {
    if (!out || (count && !values)) {
        return false;
    }
    uint64_t result = 0;
    if (source == ME_FLOAT32) {
        float acc;
        memcpy(&acc, &initial, sizeof(acc));
        acc = product ? dsl_menudet_prod_f32(acc, values, count) :
            dsl_menudet_sum_f32(acc, values, count);
        memcpy(&result, &acc, sizeof(acc));
    } else if (source == ME_FLOAT64) {
        double acc;
        memcpy(&acc, &initial, sizeof(acc));
        acc = product ? dsl_menudet_prod_f64(acc, values, count) :
            dsl_menudet_sum_f64(acc, values, count);
        memcpy(&result, &acc, sizeof(acc));
    } else {
        bool success = product ?
            dsl_menudet_prod_integer(source, values, count, initial, checked, &result) :
            dsl_menudet_sum_integer(source, values, count, initial, checked, &result);
        if (!success) {
            return false;
        }
    }
    *out = result;
    return true;
}

bool me_sum_span(me_dtype source, const void *values, size_t count,
                 uint64_t initial, bool checked, uint64_t *out) {
    return serial_span(source, values, count, initial, checked, false, out);
}

bool me_argsort_refine(me_dtype dtype, const void *values, size_t count,
                       int64_t *positions, int64_t *scratch, uint64_t *keys) {
    return me_argsort_refine_key(dtype, values, count, positions, scratch, keys);
}

size_t me_order_itemsize(unsigned key_type) {
    switch (key_type & ~ME_ORDER_SWAPPED) {
        case ME_ORDER_FLOAT16: case ME_ORDER_FLOAT16_NAN_FIRST: return 2;
        case ME_ORDER_ISNAN32: return 4;
        case ME_ORDER_ISNAN64: case ME_ORDER_TIME64: return 8;
        default: return me_extrema_itemsize((me_dtype)(key_type & ~ME_ORDER_SWAPPED));
    }
}

bool me_argsort_refine_key(unsigned key_type, const void *values, size_t count,
                           int64_t *positions, int64_t *scratch, uint64_t *keys) {
    unsigned dtype = key_type & ~ME_ORDER_SWAPPED;
    size_t width = me_order_itemsize(key_type);
    if (!width || count > SIZE_MAX / width || (count && (!positions || !scratch || !keys || !values))) return false;
    if (!count) return true;
    bool nan_key = dtype == ME_ORDER_ISNAN32 || dtype == ME_ORDER_ISNAN64;
    bool floating = nan_key || dtype == ME_ORDER_FLOAT16_NAN_FIRST || dtype == ME_ORDER_FLOAT16 || dtype == ME_FLOAT32 || dtype == ME_FLOAT64;
    bool signed_int = dtype >= ME_INT8 && dtype <= ME_INT64;
    uint64_t sign = UINT64_C(1) << (width * 8 - 1);
    uint64_t mask = sign | (sign - 1);
    uint64_t infinity = width == 2 ? UINT16_C(0x7c00) :
                        width == 4 ? UINT32_C(0x7f800000) : UINT64_C(0x7ff0000000000000);
    uint64_t all_or = 0, all_and = UINT64_MAX;
    for (size_t i = 0; i < count; i++) {
        if (positions[i] < 0 || (uint64_t)positions[i] >= count) return false;
        const unsigned char *src = (const unsigned char *)values + i * width;
        uint64_t key;
        switch (width) {
            case 1: key = *src; break;
            case 2: { uint16_t u; memcpy(&u, src, 2); key = u; break; }
            case 4: { uint32_t u; memcpy(&u, src, 4); key = u; break; }
            case 8: memcpy(&key, src, 8); break;
            default: return false;
        }
        if (key_type & ME_ORDER_SWAPPED) {
            uint64_t reversed = 0;
            for (size_t b = 0; b < width; b++, key >>= 8) reversed = (reversed << 8) | (key & 255);
            key = reversed;
        }
        if (floating) {
            uint64_t magnitude = key & (sign - 1);
            if (nan_key) key = magnitude > infinity;
            else if (magnitude > infinity) key = dtype == ME_ORDER_FLOAT16_NAN_FIRST ? 0 : mask;
            else if (!magnitude) key = sign;
            else key ^= (key & sign) ? mask : sign;
        } else if (dtype == ME_ORDER_TIME64) key = (key ^ sign) - 1; /* NaT (INT64_MIN) sorts last. */
        else if (signed_int) key ^= sign;
        else if (dtype == ME_BOOL) key = key != 0;
        keys[i] = key;
        all_or |= key;
        all_and &= key;
    }
    int64_t *src = positions, *dst = scratch;
    for (size_t shift = 0; shift < width * 8; shift += 8) {
        if (!(((all_or ^ all_and) >> shift) & 255)) continue;
        size_t buckets[256] = {0};
        for (size_t i = 0; i < count; i++) buckets[(keys[i] >> shift) & 255]++;
        size_t start = 0;
        for (size_t b = 0; b < 256; b++) {
            size_t n = buckets[b];
            buckets[b] = start;
            start += n;
        }
        for (size_t i = 0; i < count; i++) {
            size_t bucket = (keys[src[i]] >> shift) & 255;
            dst[buckets[bucket]++] = src[i];
        }
        int64_t *tmp = src; src = dst; dst = tmp;
    }
    if (src != positions) memcpy(positions, src, count * sizeof(*src));
    return true;
}

static int text_compare(const uint8_t *left, const uint8_t *right, size_t bytes, size_t unit) {
    int result = memcmp(left, right, bytes);
    if (unit == 1 || !result) return result;
    for (size_t i = 0; i < bytes; i += sizeof(uint32_t)) {
        uint32_t a, b;
        memcpy(&a, left + i, sizeof(a));
        memcpy(&b, right + i, sizeof(b));
        if (a != b) return a < b ? -1 : 1;
    }
    return 0;
}

bool me_argsort_refine_text(const void *values, size_t count, size_t bytes, size_t unit,
                            int64_t *positions, int64_t *scratch) {
    if (!bytes || (unit != 1 && unit != 4) || bytes % unit || count > SIZE_MAX / bytes ||
        count > SIZE_MAX / sizeof(int64_t) || (count && (!values || !positions || !scratch))) return false;
    for (size_t i = 0; i < count; i++)
        if (positions[i] < 0 || (uint64_t)positions[i] >= count) return false;
    const uint8_t *base = values;
    int64_t *src = positions, *dst = scratch;
    for (size_t run = 1; run < count; run *= 2) {
        for (size_t start = 0; start < count;) {
            size_t mid = count - start < run ? count : start + run;
            size_t end = count - mid < run ? count : mid + run;
            size_t a = start, b = mid;
            for (size_t i = start; i < end; i++) {
                bool first = b == end || (a < mid && text_compare(base + src[a] * bytes,
                                          base + src[b] * bytes, bytes, unit) <= 0);
                dst[i] = first ? src[a++] : src[b++];
            }
            start = end;
        }
        int64_t *tmp = src; src = dst; dst = tmp;
    }
    if (src != positions) memcpy(positions, src, count * sizeof(*src));
    return true;
}

bool me_sum_masked_integer_span(me_dtype dtype, const void *values, const uint8_t *mask,
                                size_t count, uint64_t *sum, size_t *selected) {
    if (!sum || !selected || (count && (!mask || !values))) return false;
    const unsigned char *data = values;
    uint64_t partial = 0;
    size_t active = 0;
#define MASKED_SUM(TYPE) do { \
    for (size_t i = 0; i < count; i++) { \
        TYPE x; memcpy(&x, data + i * sizeof(x), sizeof(x)); \
        bool take = mask[i] != 0; \
        partial += take ? (uint64_t)x : 0; \
        active += take; \
    } \
} while (0)
    switch (dtype) {
        case ME_INT8: MASKED_SUM(int8_t); break;
        case ME_INT16: MASKED_SUM(int16_t); break;
        case ME_INT32: MASKED_SUM(int32_t); break;
        case ME_INT64: MASKED_SUM(int64_t); break;
        case ME_UINT8: MASKED_SUM(uint8_t); break;
        case ME_UINT16: MASKED_SUM(uint16_t); break;
        case ME_UINT32: MASKED_SUM(uint32_t); break;
        case ME_UINT64: MASKED_SUM(uint64_t); break;
        default: return false;
    }
#undef MASKED_SUM
    *sum += partial;
    *selected = active;
    return true;
}

bool me_sum_saturating_float_span(me_dtype source, me_dtype accumulator, const void *values,
                                  const uint8_t *mask, size_t count, uint64_t *sum,
                                  size_t *selected, unsigned *flags) {
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    bool is_signed = accumulator >= ME_INT8 && accumulator <= ME_INT64;
    if (!reduce_float(source) || (!is_signed && !(accumulator >= ME_UINT8 && accumulator <= ME_UINT64)) ||
        !sum || !selected || !flags || (count && !values)) return false;
    unsigned bits = (unsigned)me_extrema_itemsize(accumulator) * 8;
    unsigned exponent = bits - is_signed;
    double upper = ldexp(1.0, exponent), lower = is_signed ? -upper : 0;
    uint64_t high = UINT64_MAX >> (64 - exponent);
    uint64_t low = is_signed ? ~high : 0;
    const unsigned char *data = values;
    uint64_t partial = 0;
    size_t active = 0;
    bool invalid = false;
    for (size_t i = 0; i < count; i++) {
        if (mask && !mask[i]) continue;
        active++;
        double x;
        /* Classify NaNs before widening so signaling NaNs only set the cast flag. */
        if (source == ME_FLOAT32) {
            uint32_t raw;
            float f;
            memcpy(&raw, data + i * sizeof(raw), sizeof(raw));
            if ((raw & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000)) {
                invalid = true;
                continue;
            }
            memcpy(&f, &raw, sizeof(f));
            x = f;
        } else {
            uint64_t raw;
            memcpy(&raw, data + i * sizeof(raw), sizeof(raw));
            if ((raw & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000)) {
                invalid = true;
                continue;
            }
            memcpy(&x, &raw, sizeof(x));
        }
        x = trunc(x);
        if (x < lower) {
            partial += low;
            invalid = true;
        } else if (x >= upper) {
            partial += high;
            invalid = true;
        } else {
            partial += is_signed ? (uint64_t)(int64_t)x : (uint64_t)x;
        }
    }
    *sum += partial;
    *selected = active;
    if (invalid) *flags |= ME_FP_INVALID;
    return true;
}

bool me_prod_span(me_dtype source, const void *values, size_t count,
                  uint64_t initial, bool checked, uint64_t *out) {
    return serial_span(source, values, count, initial, checked, true, out);
}

bool me_truth_span(me_dtype source, const void *values, size_t count,
                   bool initial, bool all, bool *out) {
    if (!out || (count && !values) || source < ME_BOOL || source > ME_FLOAT64) {
        return false;
    }
    const unsigned char *data = (const unsigned char *)values;
    bool result = initial;
#define TRUTH_INT_SPAN(TYPE) do { \
    size_t i = 0; \
    if (all) { \
        uint8_t acc[8] = {1, 1, 1, 1, 1, 1, 1, 1}; \
        for (; i + 8 <= count; i += 8) { \
            TYPE blk[8]; \
            memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
            for (size_t k = 0; k < 8; k++) { \
                acc[k] &= (uint8_t)(blk[k] != 0); \
            } \
        } \
        result = result && ((acc[0] & acc[1] & acc[2] & acc[3] & \
                             acc[4] & acc[5] & acc[6] & acc[7]) != 0); \
        for (; i < count; i++) { \
            TYPE value; \
            memcpy(&value, data + i * sizeof(value), sizeof(value)); \
            result = result && (value != 0); \
        } \
    } else { \
        TYPE acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; \
        for (; i + 8 <= count; i += 8) { \
            TYPE blk[8]; \
            memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
            for (size_t k = 0; k < 8; k++) { \
                acc[k] |= blk[k]; \
            } \
        } \
        TYPE folded = (TYPE)(acc[0] | acc[1] | acc[2] | acc[3] | \
                             acc[4] | acc[5] | acc[6] | acc[7]); \
        result = result || (folded != 0); \
        for (; i < count; i++) { \
            TYPE value; \
            memcpy(&value, data + i * sizeof(value), sizeof(value)); \
            result = result || (value != 0); \
        } \
    } \
} while (0)
/* Evaluate every tail lane for signaling NaNs even after any/all is decided. */
#define TRUTH_FLOAT_SPAN(TYPE) do { \
    size_t i = 0; \
    if (all) { \
        uint8_t acc[8] = {1, 1, 1, 1, 1, 1, 1, 1}; \
        for (; i + 8 <= count; i += 8) { \
            TYPE blk[8]; \
            memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
            for (size_t k = 0; k < 8; k++) { \
                acc[k] &= (uint8_t)(blk[k] != (TYPE)0); \
            } \
        } \
        result = result && ((acc[0] & acc[1] & acc[2] & acc[3] & \
                             acc[4] & acc[5] & acc[6] & acc[7]) != 0); \
    } else { \
        uint8_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; \
        for (; i + 8 <= count; i += 8) { \
            TYPE blk[8]; \
            memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
            for (size_t k = 0; k < 8; k++) { \
                acc[k] |= (uint8_t)(blk[k] != (TYPE)0); \
            } \
        } \
        result = result || ((acc[0] | acc[1] | acc[2] | acc[3] | \
                             acc[4] | acc[5] | acc[6] | acc[7]) != 0); \
    } \
    for (; i < count; i++) { \
        TYPE value; \
        memcpy(&value, data + i * sizeof(value), sizeof(value)); \
        volatile bool lane = value != (TYPE)0; \
        result = all ? result && lane : result || lane; \
    } \
} while (0)
    switch (source) {
    case ME_BOOL: TRUTH_INT_SPAN(uint8_t); break;
    case ME_INT8: TRUTH_INT_SPAN(uint8_t); break;
    case ME_INT16: TRUTH_INT_SPAN(uint16_t); break;
    case ME_INT32: TRUTH_INT_SPAN(uint32_t); break;
    case ME_INT64: TRUTH_INT_SPAN(uint64_t); break;
    case ME_UINT8: TRUTH_INT_SPAN(uint8_t); break;
    case ME_UINT16: TRUTH_INT_SPAN(uint16_t); break;
    case ME_UINT32: TRUTH_INT_SPAN(uint32_t); break;
    case ME_UINT64: TRUTH_INT_SPAN(uint64_t); break;
    case ME_FLOAT32: TRUTH_FLOAT_SPAN(float); break;
    case ME_FLOAT64: TRUTH_FLOAT_SPAN(double); break;
    default:
        return false;
    }
#undef TRUTH_INT_SPAN
#undef TRUTH_FLOAT_SPAN
    *out = result;
    return true;
}

static bool extrema_float_scalar(me_dtype dtype, const unsigned char *data,
                                 size_t count, uint64_t initial, bool initialized,
                                 bool minimum, uint64_t *out) {
#if defined(__clang__) && !defined(__EMSCRIPTEN__)
    /* A speculative float conversion of a double seed can raise FE_INVALID. */
#pragma STDC FENV_ACCESS ON
#endif
    double best = 0;
    if (initialized) {
        if (dtype == ME_FLOAT32) {
            float value;
            memcpy(&value, &initial, sizeof(value));
            best = value;
        } else {
            memcpy(&best, &initial, sizeof(best));
        }
    }
    for (size_t i = 0; i < count; i++) {
        double value;
        if (dtype == ME_FLOAT32) {
            float raw;
            memcpy(&raw, data + i * sizeof(raw), sizeof(raw));
            value = raw;
        } else {
            memcpy(&value, data + i * sizeof(value), sizeof(value));
        }
        if (!initialized) {
            best = value;
        } else if (isnan(best)) {
            /* Keep first NaN, but still inspect each lane for FP status. */
            (void)isnan(value);
        } else if (isnan(value) || (minimum ? value < best : value > best) ||
                   (value == 0 && best == 0 && (minimum ? signbit(value) : !signbit(value)))) {
            best = value;
        }
        initialized = true;
    }
    if (!initialized) {
        return false;
    }
    /* Quiet the selected NaN without replacing its payload. */
    if (isnan(best)) {
        best = best + best;
    }
    *out = 0;
    if (dtype == ME_FLOAT32) {
        float value = (float)best;
        memcpy(out, &value, sizeof(value));
    } else {
        memcpy(out, &best, sizeof(best));
    }
    return true;
}

bool me_extrema_float(me_dtype dtype, const void *values,
                      size_t count, uint64_t initial, bool initialized,
                      bool minimum, uint64_t *out) {
    if (!out || (count && !values) || (dtype != ME_FLOAT32 && dtype != ME_FLOAT64)) {
        return false;
    }
    const unsigned char *data = (const unsigned char *)values;
    if (count < 8) {
        return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
    }
    if (dtype == ME_FLOAT64) {
        double init_val = 0.0;
        if (initialized) {
            memcpy(&init_val, &initial, sizeof(init_val));
            if (isnan(init_val)) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
        }
#if defined(ME_REDUCE_NEON)
        double blk[8];
        memcpy(blk, data, sizeof(blk));
        float64x2_t v0 = vld1q_f64(blk + 0);
        float64x2_t v1 = vld1q_f64(blk + 2);
        float64x2_t v2 = vld1q_f64(blk + 4);
        float64x2_t v3 = vld1q_f64(blk + 6);
        size_t i = 8;
        if (minimum) {
            for (; i + 8 <= count; i += 8) {
                memcpy(blk, data + i * sizeof(double), sizeof(blk));
                v0 = vminq_f64(v0, vld1q_f64(blk + 0));
                v1 = vminq_f64(v1, vld1q_f64(blk + 2));
                v2 = vminq_f64(v2, vld1q_f64(blk + 4));
                v3 = vminq_f64(v3, vld1q_f64(blk + 6));
            }
            v0 = vminq_f64(v0, v1);
            v2 = vminq_f64(v2, v3);
            v0 = vminq_f64(v0, v2);
            v0 = vminq_f64(v0, vextq_f64(v0, v0, 1));
            for (; i < count; i++) {
                double tail;
                memcpy(&tail, data + i * sizeof(double), sizeof(tail));
                v0 = vminq_f64(v0, vdupq_n_f64(tail));
            }
            if (initialized) {
                v0 = vminq_f64(v0, vdupq_n_f64(init_val));
            }
        } else {
            for (; i + 8 <= count; i += 8) {
                memcpy(blk, data + i * sizeof(double), sizeof(blk));
                v0 = vmaxq_f64(v0, vld1q_f64(blk + 0));
                v1 = vmaxq_f64(v1, vld1q_f64(blk + 2));
                v2 = vmaxq_f64(v2, vld1q_f64(blk + 4));
                v3 = vmaxq_f64(v3, vld1q_f64(blk + 6));
            }
            v0 = vmaxq_f64(v0, v1);
            v2 = vmaxq_f64(v2, v3);
            v0 = vmaxq_f64(v0, v2);
            v0 = vmaxq_f64(v0, vextq_f64(v0, v0, 1));
            for (; i < count; i++) {
                double tail;
                memcpy(&tail, data + i * sizeof(double), sizeof(tail));
                v0 = vmaxq_f64(v0, vdupq_n_f64(tail));
            }
            if (initialized) {
                v0 = vmaxq_f64(v0, vdupq_n_f64(init_val));
            }
        }
        double res = vgetq_lane_f64(v0, 0);
        if (isnan(res)) {
            return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
        }
        *out = 0;
        memcpy(out, &res, sizeof(res));
        return true;
#elif defined(ME_REDUCE_SSE2)
        double blk[8];
        memcpy(blk, data, sizeof(blk));
        __m128d v0 = _mm_loadu_pd(blk + 0);
        __m128d v1 = _mm_loadu_pd(blk + 2);
        __m128d v2 = _mm_loadu_pd(blk + 4);
        __m128d v3 = _mm_loadu_pd(blk + 6);
        __m128d unord = _mm_or_pd(_mm_or_pd(_mm_cmpunord_pd(v0, v0), _mm_cmpunord_pd(v1, v1)),
                                  _mm_or_pd(_mm_cmpunord_pd(v2, v2), _mm_cmpunord_pd(v3, v3)));
        if (_mm_movemask_pd(unord) != 0) {
            return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
        }
        size_t i = 8;
        if (minimum) {
            for (; i + 8 <= count; i += 8) {
                memcpy(blk, data + i * sizeof(double), sizeof(blk));
                __m128d x0 = _mm_loadu_pd(blk + 0);
                __m128d x1 = _mm_loadu_pd(blk + 2);
                __m128d x2 = _mm_loadu_pd(blk + 4);
                __m128d x3 = _mm_loadu_pd(blk + 6);
                __m128d bu = _mm_or_pd(_mm_or_pd(_mm_cmpunord_pd(x0, x0), _mm_cmpunord_pd(x1, x1)),
                                       _mm_or_pd(_mm_cmpunord_pd(x2, x2), _mm_cmpunord_pd(x3, x3)));
                if (_mm_movemask_pd(bu) != 0) {
                    return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
                }
                v0 = _mm_min_pd(v0, x0);
                v1 = _mm_min_pd(v1, x1);
                v2 = _mm_min_pd(v2, x2);
                v3 = _mm_min_pd(v3, x3);
            }
            v0 = _mm_min_pd(_mm_min_pd(v0, v1), _mm_min_pd(v2, v3));
            v0 = _mm_min_sd(v0, _mm_unpackhi_pd(v0, v0));
        } else {
            for (; i + 8 <= count; i += 8) {
                memcpy(blk, data + i * sizeof(double), sizeof(blk));
                __m128d x0 = _mm_loadu_pd(blk + 0);
                __m128d x1 = _mm_loadu_pd(blk + 2);
                __m128d x2 = _mm_loadu_pd(blk + 4);
                __m128d x3 = _mm_loadu_pd(blk + 6);
                __m128d bu = _mm_or_pd(_mm_or_pd(_mm_cmpunord_pd(x0, x0), _mm_cmpunord_pd(x1, x1)),
                                       _mm_or_pd(_mm_cmpunord_pd(x2, x2), _mm_cmpunord_pd(x3, x3)));
                if (_mm_movemask_pd(bu) != 0) {
                    return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
                }
                v0 = _mm_max_pd(v0, x0);
                v1 = _mm_max_pd(v1, x1);
                v2 = _mm_max_pd(v2, x2);
                v3 = _mm_max_pd(v3, x3);
            }
            v0 = _mm_max_pd(_mm_max_pd(v0, v1), _mm_max_pd(v2, v3));
            v0 = _mm_max_sd(v0, _mm_unpackhi_pd(v0, v0));
        }
        double res = _mm_cvtsd_f64(v0);
        for (; i < count; i++) {
            double tail;
            memcpy(&tail, data + i * sizeof(double), sizeof(tail));
            if (isnan(tail)) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
            if (minimum ? (tail < res) : (tail > res)) {
                res = tail;
            }
        }
        if (initialized && (minimum ? (init_val < res) : (init_val > res))) {
            res = init_val;
        }
        if (res == 0.0) {
            return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
        }
        *out = 0;
        memcpy(out, &res, sizeof(res));
        return true;
#else
        double acc[8];
        memcpy(acc, data, sizeof(acc));
        for (size_t k = 0; k < 8; k++) {
            if (isnan(acc[k])) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
        }
        size_t i = 8;
        for (; i + 8 <= count; i += 8) {
            double blk[8];
            memcpy(blk, data + i * sizeof(double), sizeof(blk));
            for (size_t k = 0; k < 8; k++) {
                if (isnan(blk[k])) {
                    return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
                }
                if (minimum ? (blk[k] < acc[k]) : (blk[k] > acc[k])) {
                    acc[k] = blk[k];
                }
            }
        }
        double res = acc[0];
        for (size_t k = 1; k < 8; k++) {
            if (minimum ? (acc[k] < res) : (acc[k] > res)) {
                res = acc[k];
            }
        }
        for (; i < count; i++) {
            double tail;
            memcpy(&tail, data + i * sizeof(double), sizeof(tail));
            if (isnan(tail)) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
            if (minimum ? (tail < res) : (tail > res)) {
                res = tail;
            }
        }
        if (initialized && (minimum ? (init_val < res) : (init_val > res))) {
            res = init_val;
        }
        if (res == 0.0) {
            return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
        }
        *out = 0;
        memcpy(out, &res, sizeof(res));
        return true;
#endif
    } else {
        float init_val = 0.0f;
        if (initialized) {
            memcpy(&init_val, &initial, sizeof(init_val));
            if (isnan(init_val)) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
        }
#if defined(ME_REDUCE_NEON)
        float blk[8];
        memcpy(blk, data, sizeof(blk));
        float32x4_t v0 = vld1q_f32(blk + 0);
        float32x4_t v1 = vld1q_f32(blk + 4);
        size_t i = 8;
        if (minimum) {
            for (; i + 8 <= count; i += 8) {
                memcpy(blk, data + i * sizeof(float), sizeof(blk));
                v0 = vminq_f32(v0, vld1q_f32(blk + 0));
                v1 = vminq_f32(v1, vld1q_f32(blk + 4));
            }
            v0 = vminq_f32(v0, v1);
            float32x2_t pair = vmin_f32(vget_low_f32(v0), vget_high_f32(v0));
            pair = vpmin_f32(pair, pair);
            for (; i < count; i++) {
                float tail;
                memcpy(&tail, data + i * sizeof(float), sizeof(tail));
                pair = vmin_f32(pair, vdup_n_f32(tail));
            }
            if (initialized) {
                pair = vmin_f32(pair, vdup_n_f32(init_val));
            }
            float res = vget_lane_f32(pair, 0);
            if (isnan(res)) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
            *out = 0;
            memcpy(out, &res, sizeof(res));
            return true;
        } else {
            for (; i + 8 <= count; i += 8) {
                memcpy(blk, data + i * sizeof(float), sizeof(blk));
                v0 = vmaxq_f32(v0, vld1q_f32(blk + 0));
                v1 = vmaxq_f32(v1, vld1q_f32(blk + 4));
            }
            v0 = vmaxq_f32(v0, v1);
            float32x2_t pair = vmax_f32(vget_low_f32(v0), vget_high_f32(v0));
            pair = vpmax_f32(pair, pair);
            for (; i < count; i++) {
                float tail;
                memcpy(&tail, data + i * sizeof(float), sizeof(tail));
                pair = vmax_f32(pair, vdup_n_f32(tail));
            }
            if (initialized) {
                pair = vmax_f32(pair, vdup_n_f32(init_val));
            }
            float res = vget_lane_f32(pair, 0);
            if (isnan(res)) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
            *out = 0;
            memcpy(out, &res, sizeof(res));
            return true;
        }
#elif defined(ME_REDUCE_SSE2)
        float blk[8];
        memcpy(blk, data, sizeof(blk));
        __m128 v0 = _mm_loadu_ps(blk + 0);
        __m128 v1 = _mm_loadu_ps(blk + 4);
        __m128 unord = _mm_or_ps(_mm_cmpunord_ps(v0, v0), _mm_cmpunord_ps(v1, v1));
        if (_mm_movemask_ps(unord) != 0) {
            return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
        }
        size_t i = 8;
        if (minimum) {
            for (; i + 8 <= count; i += 8) {
                memcpy(blk, data + i * sizeof(float), sizeof(blk));
                __m128 x0 = _mm_loadu_ps(blk + 0);
                __m128 x1 = _mm_loadu_ps(blk + 4);
                __m128 bu = _mm_or_ps(_mm_cmpunord_ps(x0, x0), _mm_cmpunord_ps(x1, x1));
                if (_mm_movemask_ps(bu) != 0) {
                    return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
                }
                v0 = _mm_min_ps(v0, x0);
                v1 = _mm_min_ps(v1, x1);
            }
            v0 = _mm_min_ps(v0, v1);
            v0 = _mm_min_ps(v0, _mm_movehl_ps(v0, v0));
            v0 = _mm_min_ss(v0, _mm_shuffle_ps(v0, v0, 1));
        } else {
            for (; i + 8 <= count; i += 8) {
                memcpy(blk, data + i * sizeof(float), sizeof(blk));
                __m128 x0 = _mm_loadu_ps(blk + 0);
                __m128 x1 = _mm_loadu_ps(blk + 4);
                __m128 bu = _mm_or_ps(_mm_cmpunord_ps(x0, x0), _mm_cmpunord_ps(x1, x1));
                if (_mm_movemask_ps(bu) != 0) {
                    return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
                }
                v0 = _mm_max_ps(v0, x0);
                v1 = _mm_max_ps(v1, x1);
            }
            v0 = _mm_max_ps(v0, v1);
            v0 = _mm_max_ps(v0, _mm_movehl_ps(v0, v0));
            v0 = _mm_max_ss(v0, _mm_shuffle_ps(v0, v0, 1));
        }
        float res = _mm_cvtss_f32(v0);
        for (; i < count; i++) {
            float tail;
            memcpy(&tail, data + i * sizeof(float), sizeof(tail));
            if (isnan(tail)) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
            if (minimum ? (tail < res) : (tail > res)) {
                res = tail;
            }
        }
        if (initialized && (minimum ? (init_val < res) : (init_val > res))) {
            res = init_val;
        }
        if (res == 0.0f) {
            return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
        }
        *out = 0;
        memcpy(out, &res, sizeof(res));
        return true;
#else
        float acc[8];
        memcpy(acc, data, sizeof(acc));
        for (size_t k = 0; k < 8; k++) {
            if (isnan(acc[k])) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
        }
        size_t i = 8;
        for (; i + 8 <= count; i += 8) {
            float blk[8];
            memcpy(blk, data + i * sizeof(float), sizeof(blk));
            for (size_t k = 0; k < 8; k++) {
                if (isnan(blk[k])) {
                    return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
                }
                if (minimum ? (blk[k] < acc[k]) : (blk[k] > acc[k])) {
                    acc[k] = blk[k];
                }
            }
        }
        float res = acc[0];
        for (size_t k = 1; k < 8; k++) {
            if (minimum ? (acc[k] < res) : (acc[k] > res)) {
                res = acc[k];
            }
        }
        for (; i < count; i++) {
            float tail;
            memcpy(&tail, data + i * sizeof(float), sizeof(tail));
            if (isnan(tail)) {
                return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
            }
            if (minimum ? (tail < res) : (tail > res)) {
                res = tail;
            }
        }
        if (initialized && (minimum ? (init_val < res) : (init_val > res))) {
            res = init_val;
        }
        if (res == 0.0f) {
            return extrema_float_scalar(dtype, data, count, initial, initialized, minimum, out);
        }
        *out = 0;
        memcpy(out, &res, sizeof(res));
        return true;
#endif
    }
}

bool me_extrema_span(me_dtype dtype, const void *values, size_t count,
                     uint64_t initial, bool initialized, bool minimum, uint64_t *out) {
    if (!out || (count && !values)) {
        return false;
    }
    if (dtype == ME_FLOAT32 || dtype == ME_FLOAT64) {
        return me_extrema_float(dtype, values, count, initial, initialized, minimum, out);
    }
    const unsigned char *data = (const unsigned char *)values;
    if (dtype == ME_BOOL) {
        if (!count) {
            *out = initial;
            return initialized;
        }
        bool truth = false;
        if (!me_truth_span(ME_BOOL, values, count, minimum ? true : false, minimum, &truth)) {
            return false;
        }
        uint64_t best = truth ? 1 : 0;
        if (initialized) {
            uint64_t cur = initial ? 1 : 0;
            best = minimum ? (best < cur ? best : cur) : (best > cur ? best : cur);
        }
        *out = best;
        return true;
    }
#define EXTREMA_INT(TYPE, WIDE) do { \
    if (!count) { \
        *out = initial; \
        return initialized; \
    } \
    TYPE best_raw; \
    size_t i = 0; \
    if (count >= 8) { \
        TYPE acc[8]; \
        memcpy(acc, data, sizeof(acc)); \
        i = 8; \
        if (minimum) { \
            for (; i + 8 <= count; i += 8) { \
                TYPE blk[8]; \
                memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
                for (size_t k = 0; k < 8; k++) { \
                    if (blk[k] < acc[k]) { \
                        acc[k] = blk[k]; \
                    } \
                } \
            } \
            best_raw = acc[0]; \
            for (size_t k = 1; k < 8; k++) { \
                if (acc[k] < best_raw) { \
                    best_raw = acc[k]; \
                } \
            } \
            for (; i < count; i++) { \
                TYPE raw; \
                memcpy(&raw, data + i * sizeof(raw), sizeof(raw)); \
                if (raw < best_raw) { \
                    best_raw = raw; \
                } \
            } \
        } else { \
            for (; i + 8 <= count; i += 8) { \
                TYPE blk[8]; \
                memcpy(blk, data + i * sizeof(TYPE), sizeof(blk)); \
                for (size_t k = 0; k < 8; k++) { \
                    if (blk[k] > acc[k]) { \
                        acc[k] = blk[k]; \
                    } \
                } \
            } \
            best_raw = acc[0]; \
            for (size_t k = 1; k < 8; k++) { \
                if (acc[k] > best_raw) { \
                    best_raw = acc[k]; \
                } \
            } \
            for (; i < count; i++) { \
                TYPE raw; \
                memcpy(&raw, data + i * sizeof(raw), sizeof(raw)); \
                if (raw > best_raw) { \
                    best_raw = raw; \
                } \
            } \
        } \
    } else { \
        memcpy(&best_raw, data, sizeof(best_raw)); \
        for (i = 1; i < count; i++) { \
            TYPE raw; \
            memcpy(&raw, data + i * sizeof(raw), sizeof(raw)); \
            if (minimum ? (raw < best_raw) : (raw > best_raw)) { \
                best_raw = raw; \
            } \
        } \
    } \
    WIDE value = best_raw; \
    if (initialized) { \
        WIDE current; \
        memcpy(&current, &initial, sizeof(current)); \
        if (minimum ? (current < value) : (current > value)) { \
            value = current; \
        } \
    } \
    *out = (uint64_t)value; \
    return true; \
} while (0)
    switch (dtype) {
    case ME_INT8: EXTREMA_INT(int8_t, int64_t);
    case ME_INT16: EXTREMA_INT(int16_t, int64_t);
    case ME_INT32: EXTREMA_INT(int32_t, int64_t);
    case ME_INT64: EXTREMA_INT(int64_t, int64_t);
    case ME_UINT8: EXTREMA_INT(uint8_t, uint64_t);
    case ME_UINT16: EXTREMA_INT(uint16_t, uint64_t);
    case ME_UINT32: EXTREMA_INT(uint32_t, uint64_t);
    case ME_UINT64: EXTREMA_INT(uint64_t, uint64_t);
    default:
        return false;
    }
#undef EXTREMA_INT
}

bool me_reduce_store_scalar(me_dtype dtype, uint64_t value, void *out) {
    size_t width = me_extrema_itemsize(dtype);
    if (!out || !width) {
        return false;
    }
    if (dtype == ME_FLOAT32 || dtype == ME_FLOAT64) {
        memcpy(out, &value, width);
        return true;
    }
    uint16_t endian = 1;
    size_t offset = *(const unsigned char *)&endian ? 0 : sizeof(value) - width;
    memcpy(out, (const unsigned char *)&value + offset, width);
    return true;
}

bool me_scan_span(me_dtype dtype, bool product, const void *values, size_t count,
                  bool seed_first, uint64_t *state, void *output, int64_t stride) {
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    if (!me_extrema_itemsize(dtype) || !state || (count && (!values || !output))) {
        return false;
    }
    if (!count) {
        return true;
    }
    const unsigned char *src = values;
    unsigned char *dst = output;
#define SCAN_LOOP(T, UPDATE, SAVE) do { \
    T acc; \
    if (seed_first) { \
        memcpy(&acc, src, sizeof(acc)); \
        memcpy(dst, &acc, sizeof(acc)); \
    } else { \
        me_reduce_store_scalar(dtype, *state, &acc); \
    } \
    for (size_t i = seed_first ? 1 : 0; i < count; i++) { \
        T value; \
        memcpy(&value, src + i * sizeof(T), sizeof(T)); \
        acc = (UPDATE); \
        memcpy(dst + (int64_t)i * stride, &acc, sizeof(acc)); \
    } \
    SAVE; \
} while (0)
#define SCAN_INTEGER(T) SCAN_LOOP(T, (T)(product ? (uint64_t)acc * value : (uint64_t)acc + value), *state = acc)
#define SCAN_FLOAT(T) SCAN_LOOP(T, product ? acc * value : acc + value, \
                                do { *state = 0; memcpy(state, &acc, sizeof(acc)); } while (0))
    switch (dtype) {
        case ME_BOOL: SCAN_LOOP(uint8_t, product ? (acc && value) : (acc || value), *state = !!acc); break;
        case ME_INT8: case ME_UINT8: SCAN_INTEGER(uint8_t); break;
        case ME_INT16: case ME_UINT16: SCAN_INTEGER(uint16_t); break;
        case ME_INT32: case ME_UINT32: SCAN_INTEGER(uint32_t); break;
        case ME_INT64: case ME_UINT64: SCAN_INTEGER(uint64_t); break;
        case ME_FLOAT32: SCAN_FLOAT(float); break;
        case ME_FLOAT64: SCAN_FLOAT(double); break;
        default: return false;
    }
#undef SCAN_FLOAT
#undef SCAN_INTEGER
#undef SCAN_LOOP
    return true;
}

/* Quiet a signaling input before widening so cast and arithmetic diagnostics stay separate. */
static inline void quiet_scan_pair(float lane[2], bool *cast_invalid) {
    for (int j = 0; j < 2; j++) {
        uint32_t bits;
        memcpy(&bits, lane + j, sizeof(bits));
        uint32_t magnitude = bits & UINT32_C(0x7fffffff);
        if (magnitude > UINT32_C(0x7f800000) && magnitude < UINT32_C(0x7fc00000)) {
            bits |= UINT32_C(0x00400000);
            memcpy(lane + j, &bits, sizeof(bits));
            *cast_invalid = true;
        }
    }
}

#define SCAN_MULTIPLY(T, F, a, b, c, d, mode, dest) do { \
    if ((mode) == 1) (dest) = F((a), (b), (c) * (d)); \
    else if ((mode) == 2) (dest) = F((c), (d), (a) * (b)); \
    else { \
        volatile T first = (a) * (b), second = (c) * (d); \
        (dest) = first + second; \
    } \
} while (0)

#define DIV_MADD(T, F, a, b, c, dest) do { \
    if (contraction) (dest) = F((a), (b), (c)); \
    else { volatile T rounded = (a) * (b); (dest) = rounded + (c); } \
} while (0)

static unsigned complex_exp_components(double real, double imag, double out[2], bool narrow) {
    if (!isfinite(imag)) {
        out[0] = isnan(real) || isfinite(real) ? NAN : real < 0 ? 0 : INFINITY;
        out[1] = real == -INFINITY ? 0 : NAN;
        return isinf(imag) && real != -INFINITY ? ME_FP_INVALID : 0;
    }
    if (isnan(real)) {
        out[0] = NAN;
        out[1] = imag == 0 ? imag : NAN;
        return 0;
    }
    double factors[2] = {cos(imag), sin(imag)};
    double scale = 1;
    int power = 0;
    if (real >= -700 && real <= 700) {
        scale = exp(real);
    } else if (fabs(real) <= 1500) {
        /* Reduce with a split ln(2), then scale each component independently. */
        power = (int)(real * 0x1.71547652b82fep+0);
        double remainder = fma(-power, 0x1.62e42fefa39efp-1, real);
        scale = exp(fma(-power, 0x1.abc9e3b39803fp-56, remainder));
    }
    unsigned flags = 0;
    for (unsigned i = 0; i < 2; i++) {
        double factor = factors[i], value = factor;
        if (factor != 0) {
            if (real > 1500 || real < -1500) {
                value = copysign(real > 0 ? INFINITY : 0, factor);
            } else if (power) {
                int factor_power;
                double fraction = frexp(factor, &factor_power);
                value = scalbn(scale * fraction, power + factor_power);
            } else {
                value = scale * factor;
            }
        }
        if (narrow && fabs(value) > FLT_MAX) {
            /* Round the last half-ulp without a floating cast beyond FLT_MAX. */
            value = copysign(fabs(value) >= 0x1.ffffffp127 ? INFINITY : FLT_MAX, value);
        }
        if (narrow) value = (float)value;
        if (isfinite(real) && factor != 0) {
            if (isinf(value)) flags |= ME_FP_OVERFLOW;
            else if (fabs(value) < (narrow ? FLT_MIN : DBL_MIN)) flags |= ME_FP_UNDERFLOW;
        }
        out[i] = value;
    }
    return flags;
}

bool me_complex_map_span(me_dtype dtype, char op, const void *left, const void *right,
                         size_t count, unsigned contraction, void *output, unsigned *flags) {
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF
#endif
    if (!reduce_complex(dtype) || !flags || (count && (!left || !output)) ||
        (op != 'p' && op != 'n' && op != 'c' && op != 'e' && ((op != '+' && op != '-' && op != '*' && op != '/') || !right)) ||
        contraction > 10 || (contraction & 3) == 3) return false;
    me_fp_scope scope;
    me_fp_status status;
    if (me_fp_scope_begin(&scope, &status, NULL) != ME_SUCCESS) return false;
#define COMPLEX_MAP(T, F) do { \
    const unsigned char *x = left, *y = right; \
    unsigned char *dst = output; \
    for (size_t i = 0; i < count; i++) { \
        T a[2], b[2], z[2]; \
        memcpy(a, x + i * sizeof(a), sizeof(a)); \
        if (op == 'e') { \
            double parts[2]; \
            *flags |= complex_exp_components(a[0], a[1], parts, sizeof(T) == sizeof(float)); \
            z[0] = (T)parts[0]; z[1] = (T)parts[1]; \
        } else if (op == 'n' || op == 'p' || op == 'c') { \
            z[0] = op == 'n' ? -a[0] : a[0]; z[1] = op == 'p' ? a[1] : -a[1]; \
        } else { \
            memcpy(b, y + i * sizeof(b), sizeof(b)); \
            if (op == '*') { \
                SCAN_MULTIPLY(T, F, a[0], b[0], -a[1], b[1], contraction & 3, z[0]); \
                SCAN_MULTIPLY(T, F, a[0], b[1], a[1], b[0], contraction >> 2, z[1]); \
            } else if (op == '/') { \
                bool real_dominates = fabs(b[0]) >= fabs(b[1]); \
                unsigned major = real_dominates ? 0 : 1, minor = 1 - major; \
                if (b[major] == 0 && b[minor] == 0) { \
                    z[0] = a[0] / (T)0; z[1] = a[1] / (T)0; \
                } else { \
                    T ratio = b[minor] / b[major]; \
                    T denom; DIV_MADD(T, F, b[minor], ratio, b[major], denom); \
                    T scale = (T)1 / denom; \
                    T real; DIV_MADD(T, F, a[minor], ratio, a[major], real); \
                    T factor = real_dominates ? -a[0] : a[1]; \
                    T addend = real_dominates ? a[1] : -a[0]; \
                    T imag; DIV_MADD(T, F, factor, ratio, addend, imag); \
                    z[0] = real * scale; z[1] = imag * scale; \
                } \
            } else if (op == '+') { z[0] = a[0]+b[0]; z[1] = a[1]+b[1]; } \
            else { z[0] = a[0]-b[0]; z[1] = a[1]-b[1]; } \
        } \
        memcpy(dst + i * sizeof(z), z, sizeof(z)); \
    } \
} while (0)
    if (dtype == ME_COMPLEX64) COMPLEX_MAP(float, fmaf);
    else COMPLEX_MAP(double, fma);
#undef COMPLEX_MAP
#undef DIV_MADD
    if (me_fp_scope_end(&scope, NULL) != ME_SUCCESS) return false;
    if (op != 'e') *flags |= status.flags;
    return true;
}

static bool scan_span_ordered(me_dtype input_dtype, me_dtype dtype, bool product, const void *values, size_t count,
                       bool seed_first, uint64_t state[2], void *output, int64_t stride, unsigned contraction, bool *cast_invalid) {
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF
#endif
    if (contraction > 10 || (contraction & 3) == 3) return false;
    if (!reduce_complex(dtype))
        return me_scan_span(dtype, product, values, count, seed_first, state, output, stride);
    if (!state || (count && (!values || !output))) return false;
    if (!count) return true;
    const unsigned char *src = values;
    unsigned char *dst = output;
#define COMPLEX_SCAN(INPUT, T, F, PREPARE) do { \
    T acc[2]; \
    INPUT lane[2]; \
    if (seed_first) { \
        memcpy(lane, src, sizeof(lane)); PREPARE; \
        acc[0] = lane[0]; acc[1] = lane[1]; \
        memcpy(dst, acc, sizeof(acc)); \
    } else memcpy(acc, state, sizeof(acc)); \
    for (size_t i = seed_first ? 1 : 0; i < count; i++) { \
        memcpy(lane, src + i * sizeof(lane), sizeof(lane)); PREPARE; \
        if (product) { \
            T re; \
            SCAN_MULTIPLY(T, F, acc[0], lane[0], -acc[1], lane[1], contraction & 3, re); \
            SCAN_MULTIPLY(T, F, acc[0], lane[1], acc[1], lane[0], contraction >> 2, acc[1]); \
            acc[0] = re; \
        } else { \
            acc[0] += lane[0]; \
            acc[1] += lane[1]; \
        } \
        memcpy(dst + (int64_t)i * stride, acc, sizeof(acc)); \
    } \
    memcpy(state, acc, sizeof(acc)); \
} while (0)
    if (dtype == ME_COMPLEX64) COMPLEX_SCAN(float, float, fmaf, (void)0);
    else if (input_dtype == ME_COMPLEX64) COMPLEX_SCAN(float, double, fma, quiet_scan_pair(lane, cast_invalid));
    else COMPLEX_SCAN(double, double, fma, (void)0);
#undef COMPLEX_SCAN
#undef SCAN_MULTIPLY
    return true;
}

bool me_scan_span_c128_to_c64(bool product, const void *values, size_t count, bool seed_first,
                              uint64_t state[2], void *output, int64_t stride, unsigned contraction,
                              unsigned *cast_flags) {
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    if (!cast_flags || !state || (count && (!values || !output)) ||
        contraction > 10 || (contraction & 3) == 3) return false;
    const unsigned char *src = values;
    unsigned char *dst = output;
    for (size_t pos = 0; pos < count;) {
        float lanes[128][2];
        size_t n = count - pos < 128 ? count - pos : 128;
        me_fp_scope scope;
        me_fp_status status;
        if (me_fp_scope_begin(&scope, &status, NULL) != ME_SUCCESS) return false;
        for (size_t j = 0; j < n; j++) {
            double pair[2];
            memcpy(pair, src + (pos+j)*sizeof(pair), sizeof(pair));
            lanes[j][0] = (float)pair[0];
            lanes[j][1] = (float)pair[1];
        }
        if (me_fp_scope_end(&scope, NULL) != ME_SUCCESS) return false;
        *cast_flags |= status.flags;
        if (!me_scan_span_ordered(ME_COMPLEX64, product, lanes, n, seed_first && pos == 0,
                                  state, dst + (int64_t)pos*stride, stride, contraction)) return false;
        pos += n;
    }
    return true;
}

bool me_scan_span_c64_to_c128(bool product, const void *values, size_t count, bool seed_first,
                              uint64_t state[2], void *output, int64_t stride, unsigned contraction, bool *cast_invalid) {
    if (!cast_invalid) return false;
    return scan_span_ordered(ME_COMPLEX64, ME_COMPLEX128, product, values, count, seed_first,
                             state, output, stride, contraction, cast_invalid);
}

bool me_scan_span_ordered(me_dtype dtype, bool product, const void *values, size_t count,
                          bool seed_first, uint64_t state[2], void *output, int64_t stride, unsigned contraction) {
    return scan_span_ordered(dtype, dtype, product, values, count, seed_first, state, output, stride, contraction, NULL);
}

bool me_scan_span_wide(me_dtype dtype, bool product, const void *values, size_t count,
                       bool seed_first, uint64_t state[2], void *output, int64_t stride) {
#if defined(__aarch64__) || defined(_M_ARM64)
    const unsigned contraction = 5;
#else
    const unsigned contraction = 0;
#endif
    return me_scan_span_ordered(dtype, product, values, count, seed_first, state, output, stride, contraction);
}
