/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "core/builtins.h"
#include "core/unicode_case_table.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Keep these stubs distinct to avoid identical code folding (ICF) on some linkers. */
double me_str_startswith(double a, double b) {
    (void)a;
    (void)b;
    return 1.0;
}

double me_str_endswith(double a, double b) {
    (void)a;
    (void)b;
    return 2.0;
}

double me_str_contains(double a, double b) {
    (void)a;
    (void)b;
    return 3.0;
}

/* String-returning ops.  Like the predicates above these are identity tags only,
 * never called; keep the return values distinct so ICF cannot fold them. */
double me_str_concat(double a, double b) {
    (void)a;
    (void)b;
    return 4.0;
}

double me_str_lower(double a) { (void)a; return 5.0; }
double me_str_upper(double a) { (void)a; return 6.0; }
double me_str_strip(double a) { (void)a; return 7.0; }
double me_str_lstrip(double a) { (void)a; return 8.0; }
double me_str_rstrip(double a) { (void)a; return 9.0; }

double me_str_removeprefix(double a, double b) { (void)a; (void)b; return 11.0; }
double me_str_removesuffix(double a, double b) { (void)a; (void)b; return 12.0; }

double me_str_split_part(double a, double b, double c) {
    (void)a; (void)b; (void)c;
    return 13.0;
}

double me_str_replace(double a, double b, double c) {
    (void)a; (void)b; (void)c;
    return 14.0;
}

double me_str_substr(double a, double b, double c) {
    (void)a; (void)b; (void)c;
    return 15.0;
}

bool is_string_function(const void* func) {
    return func == (void*)me_str_startswith || func == (void*)me_str_endswith ||
        func == (void*)me_str_contains;
}

/* Functions whose result is itself a string (as opposed to the predicates above). */
bool is_string_returning_function(const void* func) {
    return func == (void*)me_str_concat ||
        func == (void*)me_str_lower || func == (void*)me_str_upper ||
        func == (void*)me_str_strip || func == (void*)me_str_lstrip ||
        func == (void*)me_str_rstrip ||
        func == (void*)me_str_removeprefix || func == (void*)me_str_removesuffix ||
        func == (void*)me_str_split_part || func == (void*)me_str_replace ||
        func == (void*)me_str_substr;
}


static bool is_string_node(const me_expr* n) {
    if (!n) return false;
    if (TYPE_MASK(n->type) == ME_STRING_CONSTANT) return true;
    return TYPE_MASK(n->type) == ME_VARIABLE && is_string_dtype(n->dtype);
}

/* A read-only view of one string value, carrying its own code-unit width so a
 * UCS4 literal can be compared against a 1-byte operand without a conversion
 * buffer.  Literals mixed with ME_BYTES are ASCII-only (checked at compile
 * time), so a codepoint and a byte compare directly. */
typedef struct {
    const void* p;
    size_t len;    /* code units, not bytes */
    size_t unit;   /* bytes per code unit: 1 or 4 */
} sview;

static inline uint32_t sv_at(sview v, size_t i) {
    return (v.unit == 1) ? (uint32_t)((const uint8_t*)v.p)[i] : ((const uint32_t*)v.p)[i];
}

static inline sview sv_slice(sview v, size_t from, size_t len) {
    sview r = {(const char*)v.p + from * v.unit, len, v.unit};
    return r;
}

static inline void su_put(void* dst, size_t unit, size_t i, uint32_t v) {
    if (unit == 1) ((uint8_t*)dst)[i] = (uint8_t)v;
    else ((uint32_t*)dst)[i] = v;
}

/* Copy `n` code units of `src` to slot index `at` of `dst`.  Same-width copies
 * are a memcpy; a 4-byte literal into a 1-byte slot goes unit by unit. */
static void sv_copy(void* dst, size_t dst_unit, size_t at, sview src, size_t n) {
    if (n == 0) return;
    if (src.unit == dst_unit) {
        memcpy((char*)dst + at * dst_unit, src.p, n * dst_unit);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        su_put(dst, dst_unit, at + i, sv_at(src, i));
    }
}

static inline size_t string_len_units(const void* s, size_t unit, size_t max_units) {
    if (!s) return 0;
    if (unit == 1) {
        const void* z = memchr(s, 0, max_units);
        return z ? (size_t)((const char*)z - (const char*)s) : max_units;
    }
    const uint32_t* p = (const uint32_t*)s;
    size_t len = 0;
    while (len < max_units && p[len] != 0) {
        len++;
    }
    return len;
}

static bool string_view_at(const me_expr* n, int idx, sview* out) {
    if (!n || !out) return false;
    if (TYPE_MASK(n->type) == ME_STRING_CONSTANT) {
        /* Literals are always stored as UCS4, whatever the tree's code unit. */
        out->p = n->bound;
        out->len = n->str_len;
        out->unit = sizeof(uint32_t);
        return out->p != NULL;
    }
    const size_t unit = dtype_code_unit(n->dtype);
    const void* base = NULL;
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_string_dtype(n->dtype)) {
        base = n->bound;
    }
    /* Computed string node: its value lives in the per-node output buffer that
     * eval_string_expr() filled in before the parent runs. */
    else if (IS_FUNCTION(n->type) && is_string_dtype(n->dtype) && n->output) {
        base = n->output;
    }
    if (!base) return false;
    if (n->itemsize == 0 || (n->itemsize % unit) != 0) return false;
    const size_t max_units = n->itemsize / unit;
    out->p = (const char*)base + (size_t)idx * n->itemsize;
    out->unit = unit;
    out->len = string_len_units(out->p, unit, max_units);
    return true;
}

static bool sv_equal_range(sview a, size_t aoff, sview b, size_t n) {
    if (n == 0) return true;
    if (a.unit == b.unit) {
        return memcmp((const char*)a.p + aoff * a.unit, b.p, n * a.unit) == 0;
    }
    for (size_t i = 0; i < n; i++) {
        if (sv_at(a, aoff + i) != sv_at(b, i)) return false;
    }
    return true;
}

static bool string_equals(sview a, sview b) {
    if (a.len != b.len) return false;
    return sv_equal_range(a, 0, b, a.len);
}

static bool string_starts_with(sview s, sview prefix) {
    if (prefix.len > s.len) return false;
    return sv_equal_range(s, 0, prefix, prefix.len);
}

static bool string_ends_with(sview s, sview suffix) {
    if (suffix.len > s.len) return false;
    return sv_equal_range(s, s.len - suffix.len, suffix, suffix.len);
}

static const me_case_pair* case_lookup_simple(const me_case_pair* table, int count, uint32_t cp) {
    int lo = 0, hi = count - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (table[mid].from == cp) return &table[mid];
        if (table[mid].from < cp) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static const me_case_expansion* case_lookup_expand(const me_case_expansion* table, int count,
                                                   uint32_t cp) {
    int lo = 0, hi = count - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (table[mid].from == cp) return &table[mid];
        if (table[mid].from < cp) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

/* Full Unicode case mapping, matching NumPy (i.e. Python) semantics including
 * the expanding cases.  Writes at most out_units codepoints and returns the
 * number written. */
/* Full Unicode case mapping, matching NumPy (i.e. Python) semantics including
 * the expanding cases.  For ME_BYTES the mapping is ASCII-only, which is what
 * NumPy does for `S`.  Writes at most out_units code units and returns the
 * number written. */
static size_t string_case_map(sview s, void* out, size_t out_unit, size_t out_units,
                              bool to_upper) {
    if (out_unit == 1) {
        size_t n = s.len < out_units ? s.len : out_units;
        uint8_t* dst = (uint8_t*)out;
        if (s.unit == 1) {
            const uint8_t* src = (const uint8_t*)s.p;
            if (to_upper) {
                for (size_t i = 0; i < n; i++) {
                    uint8_t c = src[i];
                    dst[i] = (uint8_t)((c >= 'a' && c <= 'z') ? c - 32 : c);
                }
            }
            else {
                for (size_t i = 0; i < n; i++) {
                    uint8_t c = src[i];
                    dst[i] = (uint8_t)((c >= 'A' && c <= 'Z') ? c + 32 : c);
                }
            }
            return n;
        }
        size_t w = 0;
        for (size_t i = 0; i < s.len && w < out_units; i++) {
            uint32_t c = sv_at(s, i);
            if (to_upper) {
                if (c >= 'a' && c <= 'z') c -= 32;
            }
            else if (c >= 'A' && c <= 'Z') {
                c += 32;
            }
            dst[w++] = (uint8_t)c;
        }
        return w;
    }

    uint32_t* dst = (uint32_t*)out;
    size_t w = 0;
    size_t i = 0;
    if (s.unit == 4) {
        const uint32_t* src = (const uint32_t*)s.p;
        const size_t n = s.len < out_units ? s.len : out_units;
        if (to_upper) {
            for (; i < n; i++) {
                uint32_t cp = src[i];
                if (cp >= 0x80) break;
                dst[i] = (cp >= 'a' && cp <= 'z') ? cp - 32 : cp;
            }
        }
        else {
            for (; i < n; i++) {
                uint32_t cp = src[i];
                if (cp >= 0x80) break;
                dst[i] = (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp;
            }
        }
        if (i == n) return n;
        w = i;
    }

    const me_case_pair* simple = to_upper ? me_case_upper_simple : me_case_lower_simple;
    const int simple_count = to_upper ? ME_CASE_UPPER_SIMPLE_COUNT : ME_CASE_LOWER_SIMPLE_COUNT;
    const me_case_expansion* expand = to_upper ? me_case_upper_expand : me_case_lower_expand;
    const int expand_count = to_upper ? ME_CASE_UPPER_EXPAND_COUNT : ME_CASE_LOWER_EXPAND_COUNT;

    for (; i < s.len && w < out_units; i++) {
        const uint32_t cp = sv_at(s, i);
        if (cp < 0x80) {
            if (to_upper) dst[w++] = (cp >= 'a' && cp <= 'z') ? cp - 32 : cp;
            else dst[w++] = (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp;
            continue;
        }
        const me_case_pair* hit = case_lookup_simple(simple, simple_count, cp);
        if (hit) {
            dst[w++] = hit->to;
            continue;
        }
        const me_case_expansion* exp = case_lookup_expand(expand, expand_count, cp);
        if (exp) {
            for (uint8_t k = 0; k < exp->len && w < out_units; k++) {
                dst[w++] = exp->to[k];
            }
            continue;
        }
        dst[w++] = cp;
    }
    return w;
}

static size_t string_case_map_var(const void* src_ptr, size_t src_unit, size_t max_units,
                                  void* out, size_t out_unit, size_t out_units, bool to_upper) {
    if (src_unit == 4 && out_unit == 4) {
        const uint32_t* src = (const uint32_t*)src_ptr;
        uint32_t* dst = (uint32_t*)out;
        const size_t n = max_units < out_units ? max_units : out_units;
        size_t i = 0;
        if (to_upper) {
            for (; i < n; i++) {
                uint32_t cp = src[i];
                if (cp == 0) return i;
                if (cp >= 0x80) break;
                dst[i] = (cp >= 'a' && cp <= 'z') ? cp - 32 : cp;
            }
        }
        else {
            for (; i < n; i++) {
                uint32_t cp = src[i];
                if (cp == 0) return i;
                if (cp >= 0x80) break;
                dst[i] = (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp;
            }
        }
        if (i == n) return n;
        size_t rem_len = string_len_units(src + i, 4, max_units - i);
        sview rem = {src + i, rem_len, 4};
        return i + string_case_map(rem, dst + i, 4, out_units - i, to_upper);
    }
    if (src_unit == 1 && out_unit == 1) {
        const uint8_t* src = (const uint8_t*)src_ptr;
        uint8_t* dst = (uint8_t*)out;
        const size_t n = max_units < out_units ? max_units : out_units;
        size_t i = 0;
        if (to_upper) {
            for (; i < n; i++) {
                uint8_t c = src[i];
                if (c == 0) return i;
                dst[i] = (uint8_t)((c >= 'a' && c <= 'z') ? c - 32 : c);
            }
        }
        else {
            for (; i < n; i++) {
                uint8_t c = src[i];
                if (c == 0) return i;
                dst[i] = (uint8_t)((c >= 'A' && c <= 'Z') ? c + 32 : c);
            }
        }
        return i;
    }
    sview sv = {src_ptr, string_len_units(src_ptr, src_unit, max_units), src_unit};
    return string_case_map(sv, out, out_unit, out_units, to_upper);
}

/* Python str.strip() with no argument: ASCII/Unicode whitespace.  For bytes the
 * set is bytes.strip()'s ASCII one, which is what NumPy uses for `S`. */
static bool string_is_space_ascii(uint32_t cp) {
    switch (cp) {
    case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x20:
        return true;
    default:
        return false;
    }
}

static bool string_is_space(uint32_t cp) {
    switch (cp) {
    case 0x09: case 0x0A: case 0x0B: case 0x0C: case 0x0D: case 0x20:
    case 0x1C: case 0x1D: case 0x1E: case 0x1F:
    case 0x85: case 0xA0: case 0x1680:
    case 0x2000: case 0x2001: case 0x2002: case 0x2003: case 0x2004:
    case 0x2005: case 0x2006: case 0x2007: case 0x2008: case 0x2009:
    case 0x200A: case 0x2028: case 0x2029: case 0x202F: case 0x205F:
    case 0x3000:
        return true;
    default:
        return false;
    }
}

/* Narrow [*start, *end) to the stripped range. */
static void string_strip_range(sview s, bool left, bool right, size_t* start, size_t* end) {
    size_t a = 0, b = s.len;
    const bool ascii_only = (s.unit == 1);
#define ME_IS_SPACE(cp) (ascii_only ? string_is_space_ascii(cp) : string_is_space(cp))
    if (left) {
        while (a < b && ME_IS_SPACE(sv_at(s, a))) a++;
    }
    if (right) {
        while (b > a && ME_IS_SPACE(sv_at(s, b - 1))) b--;
    }
#undef ME_IS_SPACE
    *start = a;
    *end = b;
}

/* Index of the first occurrence of needle in s, or (size_t)-1. */
static size_t string_find(sview s, sview needle) {
    if (needle.len == 0) return 0;
    if (needle.len > s.len) return (size_t)-1;
    const size_t limit = s.len - needle.len;
    if (s.unit == 4 && needle.unit == 4) {
        const uint32_t* hp = (const uint32_t*)s.p;
        const uint32_t* np = (const uint32_t*)needle.p;
        const uint32_t first = np[0];
        if (needle.len == 1) {
            for (size_t i = 0; i <= limit; i++) {
                if (hp[i] == first) return i;
            }
            return (size_t)-1;
        }
        const uint32_t last = np[needle.len - 1];
        const size_t nbytes = needle.len * sizeof(uint32_t);
        for (size_t i = 0; i <= limit; i++) {
            if (hp[i] == first && hp[i + needle.len - 1] == last &&
                memcmp(hp + i, np, nbytes) == 0) {
                return i;
            }
        }
        return (size_t)-1;
    }
    for (size_t i = 0; i <= limit; i++) {
        if (sv_equal_range(s, i, needle, needle.len)) return i;
    }
    return (size_t)-1;
}

static bool string_contains(sview s, sview needle) {
    return string_find(s, needle) != (size_t)-1;
}

/* Negative literals can arrive as negate(constant) during validation. */
static bool string_const_number(const me_expr* n, double* out) {
    if (!n) return false;
    if (TYPE_MASK(n->type) == ME_CONSTANT) {
        double v = n->value;
        if (n->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
            v = (n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL ? -1.0 : 1.0) * (double)n->integer_magnitude;
        }
        *out = v > 1048576.0 ? 1048576.0 : v < -1048576.0 ? -1048576.0 : v;
        return true;
    }
    if (IS_FUNCTION(n->type) && ARITY(n->type) == 1) {
        const char *op = me_arithmetic_operator(n);
        if (op && strcmp(op, "-") == 0) {
            double inner = 0.0;
            if (!string_const_number((const me_expr*)n->parameters[0], &inner)) return false;
            *out = -inner;
            return true;
        }
    }
    return false;
}

/* Like is_string_node(), but also true for computed nodes that yield a string
 * (e.g. a concat).  is_string_node() stays leaf-only because the predicate
 * evaluator reads its operands directly from the input buffers. */
bool is_string_producing_node(const me_expr* n) {
    if (!n) return false;
    if (is_string_node(n)) return true;
    return IS_FUNCTION(n->type) && is_string_returning_function(n->function);
}

/* Compile-time upper bound, in bytes, on one element of a string-valued node.
 * Returns 0 when the node is not a string or the bound is not computable, which
 * is what callers use to reject unbounded string output.
 *
 * The bound is conservative: it never depends on the data, only on the operand
 * itemsizes. */
/* The code unit of a string tree, found at its first string variable leaf.
 * Literals are stored as UCS4 whatever the tree's unit, so they do not decide
 * it; a tree with only literals is `U`. */
static size_t string_expr_unit(const me_expr* n) {
    if (!n) return sizeof(uint32_t);
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_string_dtype(n->dtype)) {
        return dtype_code_unit(n->dtype);
    }
    if (IS_FUNCTION(n->type) || IS_CLOSURE(n->type)) {
        const int arity = ARITY(n->type);
        for (int i = 0; i < arity; i++) {
            const me_expr* p = (const me_expr*)n->parameters[i];
            if (p && TYPE_MASK(p->type) == ME_VARIABLE && is_string_dtype(p->dtype)) {
                return dtype_code_unit(p->dtype);
            }
        }
        for (int i = 0; i < arity; i++) {
            const size_t u = string_expr_unit((const me_expr*)n->parameters[i]);
            if (u == 1) return 1;
        }
    }
    return sizeof(uint32_t);
}

/* True when any string literal in the tree has a non-ASCII codepoint.  Literals
 * are stored as UCS4 and compared against `S` operands codepoint-to-byte, which
 * is only exact below 0x80; NumPy refuses `S`-vs-`str` comparison outright. */
static bool string_has_non_ascii_literal(const me_expr* n) {
    if (!n) return false;
    if (TYPE_MASK(n->type) == ME_STRING_CONSTANT) {
        const uint32_t* p = (const uint32_t*)n->bound;
        if (!p) return false;
        for (size_t i = 0; i < n->str_len; i++) {
            if (p[i] > 0x7F) return true;
        }
        return false;
    }
    if (IS_FUNCTION(n->type) || IS_CLOSURE(n->type)) {
        const int arity = ARITY(n->type);
        for (int i = 0; i < arity; i++) {
            if (string_has_non_ascii_literal((const me_expr*)n->parameters[i])) return true;
        }
    }
    return false;
}

/* ME_BYTES when any string variable in the tree is `S`, else ME_STRING. */
me_dtype string_family_of(const me_expr* n) {
    return (string_expr_unit(n) == 1) ? ME_BYTES : ME_STRING;
}

/* True when the tree mixes `S` and `U` string variables, which NumPy rejects
 * too and which the shared kernels cannot represent (one unit per tree). */
bool string_families_mixed(const me_expr* n) {
    if (!n) return false;
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_string_dtype(n->dtype)) return false;
    bool saw_str = false, saw_bytes = false;
    const me_expr* stack[256];
    int top = 0;
    stack[top++] = n;
    while (top) {
        const me_expr* c = stack[--top];
        if (!c) continue;
        if (TYPE_MASK(c->type) == ME_VARIABLE && is_string_dtype(c->dtype)) {
            if (c->dtype == ME_BYTES) saw_bytes = true;
            else saw_str = true;
        }
        else if (IS_FUNCTION(c->type) || IS_CLOSURE(c->type)) {
            const int arity = ARITY(c->type);
            for (int i = 0; i < arity && top < 256; i++) {
                stack[top++] = (const me_expr*)c->parameters[i];
            }
        }
    }
    return saw_str && saw_bytes;
}

static size_t infer_output_itemsize_u(const me_expr* n, size_t unit) {
    if (!n) return 0;

    if (TYPE_MASK(n->type) == ME_STRING_CONSTANT) {
        /* NumPy fixed-width semantics: an <Un slot holds n code units, padded
         * with NULs only when the value is shorter.  A full-width value has no
         * terminator, so the width is str_len, not str_len + 1. */
        return (n->str_len ? n->str_len : 1) * unit;
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_string_dtype(n->dtype)) {
        return n->itemsize;
    }
    if (!IS_FUNCTION(n->type)) return 0;

    const size_t arg0 = infer_output_itemsize_u((const me_expr*)n->parameters[0], unit);

    if (n->function == (void*)me_str_concat) {
        const size_t b = infer_output_itemsize_u((const me_expr*)n->parameters[1], unit);
        if (arg0 == 0 || b == 0) return 0;
        return arg0 + b;
    }

    /* Width-preserving, which is what NumPy does.  Case mapping can expand
     * (U+00DF -> "SS" on upper, U+0130 -> 2 cp on lower), and np.strings.upper
     * on <Un returns <Un and truncates when the mapping does not fit: "straße"
     * in <U6 gives "STRASS".  Full case mapping is still applied here -- only
     * the slot stays the operand's width -- so this agrees with numpy exactly.
     *
     * This used to reserve 3x (upper) / 2x (lower) so no value could ever be
     * truncated, which was both wider than numpy and paid on every row for a
     * handful of codepoints: the lower table has exactly one expanding entry.
     * string_case_map() bounds every write by the slot, expansions included. */
    if (n->function == (void*)me_str_upper || n->function == (void*)me_str_lower) {
        return arg0;
    }

    /* Ops that can only shrink or preserve their first operand. */
    if (n->function == (void*)me_str_strip || n->function == (void*)me_str_lstrip ||
        n->function == (void*)me_str_rstrip ||
        n->function == (void*)me_str_removeprefix || n->function == (void*)me_str_removesuffix ||
        n->function == (void*)me_str_split_part) {
        return arg0;
    }

    if (n->function == (void*)me_str_substr) {
        /* A literal length gives an exact bound; otherwise fall back to the input. */
        const me_expr* len_arg = (const me_expr*)n->parameters[2];
        double len_val;
        if (string_const_number(len_arg, &len_val) && len_val > 0) {
            const size_t want = (size_t)len_val * unit;
            return (arg0 != 0 && want > arg0) ? arg0 : want;
        }
        return arg0;
    }

    if (n->function == (void*)me_str_replace) {
        const me_expr* old_arg = (const me_expr*)n->parameters[1];
        const me_expr* new_arg = (const me_expr*)n->parameters[2];
        if (arg0 == 0 || !old_arg || !new_arg) return 0;
        /* Only literal needles let us bound the growth. */
        if (TYPE_MASK(old_arg->type) != ME_STRING_CONSTANT ||
            TYPE_MASK(new_arg->type) != ME_STRING_CONSTANT) {
            return 0;
        }
        const size_t old_len = old_arg->str_len;
        const size_t new_len = new_arg->str_len;
        if (old_len == 0) return 0;  /* empty needle would match unboundedly */
        if (new_len <= old_len) return arg0;
        const size_t chars = arg0 / unit;
        /* At most floor(chars / old_len) replacements, each growing the result. */
        const size_t grown = chars + (chars / old_len) * (new_len - old_len);
        return grown * unit;
    }

    return 0;
}

size_t infer_output_itemsize(const me_expr* n) {
    return infer_output_itemsize_u(n, string_expr_unit(n));
}

/* The typed pass resolves string addition after typing both operands. */
bool retag_string_concat(me_expr* node) {
    if (!node || ARITY(node->type) != 2) return false;
    const char *op = me_arithmetic_operator(node);
    if (!op || strcmp(op, "+") != 0) return false;
    if (!is_string_producing_node((const me_expr*)node->parameters[0])) return false;
    if (!is_string_producing_node((const me_expr*)node->parameters[1])) return false;

    node->function = (void*)me_str_concat;
    node->dtype = infer_output_type(node);
    if (!is_string_dtype(node->dtype)) return false;
    node->itemsize = infer_output_itemsize(node);
    return node->itemsize != 0;
}

static bool contains_string_node(const me_expr* n) {
    if (!n) return false;
    if ((n->flags & ME_EXPR_FLAG_HAS_STRING_VALID) != 0) {
        return (n->flags & ME_EXPR_FLAG_HAS_STRING) != 0;
    }

    bool has_string = false;
    if (is_string_node(n)) {
        has_string = true;
    }
    else if (IS_FUNCTION(n->type) || IS_CLOSURE(n->type)) {
        const int arity = ARITY(n->type);
        for (int i = 0; i < arity; i++) {
            if (contains_string_node((const me_expr*)n->parameters[i])) {
                has_string = true;
                break;
            }
        }
    }

    me_expr* mut = (me_expr*)n;
    if (has_string) {
        mut->flags |= ME_EXPR_FLAG_HAS_STRING;
    }
    else {
        mut->flags &= ~ME_EXPR_FLAG_HAS_STRING;
    }
    mut->flags |= ME_EXPR_FLAG_HAS_STRING_VALID;
    return has_string;
}

static bool validate_string_usage_node(const me_expr* n) {
    if (!n) return true;
    if (is_string_node(n)) return true;

    if (IS_FUNCTION(n->type) || IS_CLOSURE(n->type)) {
        const int arity = ARITY(n->type);

        if (is_reduction_node(n)) {
            const me_expr* arg = (const me_expr*)n->parameters[0];
            if (arg && contains_string_node(arg)) {
                return false;
            }
        }

        if (is_string_function(n->function)) {
            if (arity != 2) return false;
            const me_expr* left = (const me_expr*)n->parameters[0];
            const me_expr* right = (const me_expr*)n->parameters[1];
            return is_string_node(left) && is_string_node(right);
        }

        if (is_string_returning_function(n->function)) {
            /* First operand is always the subject string.  Later operands are
             * strings too, except the numeric ones noted below, which must be
             * compile-time constants so the width bound stays static. */
            const me_expr* subject = (const me_expr*)n->parameters[0];
            if (!is_string_producing_node(subject)) return false;
            if (!validate_string_usage_node(subject)) return false;

            for (int i = 1; i < arity; i++) {
                const me_expr* child = (const me_expr*)n->parameters[i];
                if (!child) return false;
                const bool wants_number =
                    (n->function == (void*)me_str_split_part && i == 2) ||
                    (n->function == (void*)me_str_substr && (i == 1 || i == 2));
                if (wants_number) {
                    double ignored;
                    if (!string_const_number(child, &ignored)) return false;
                    continue;
                }
                if (!is_string_producing_node(child)) return false;
                if (!validate_string_usage_node(child)) return false;
            }
            return true;
        }

        if (is_comparison_node(n)) {
            const me_expr* left = (const me_expr*)n->parameters[0];
            const me_expr* right = (const me_expr*)n->parameters[1];
            const bool left_str = is_string_node(left);
            const bool right_str = is_string_node(right);
            if (left_str || right_str) {
                if (!left_str || !right_str) {
                    return false;
                }
                me_cmp_kind ck = comparison_kind(n->function);
                return ck == ME_CMP_EQ || ck == ME_CMP_NE;
            }
        }

        for (int i = 0; i < arity; i++) {
            const me_expr* child = (const me_expr*)n->parameters[i];
            if (is_string_node(child)) {
                return false;
            }
            if (!validate_string_usage_node(child)) {
                return false;
            }
        }
    }

    return true;
}

/* Write one string into a fixed-width slot, truncating at the slot size and
 * zero-filling the tail, so the result is always NUL-padded (NumPy `<Un`/`Sn`
 * semantics: a value that fills the slot carries no terminator). */
static void string_store(void* slot, size_t unit, size_t slot_units, sview src) {
    if (slot_units == 0) return;
    size_t n = src.len;
    if (n > slot_units) n = slot_units;
    sv_copy(slot, unit, 0, src, n);
    memset((char*)slot + n * unit, 0, (slot_units - n) * unit);
}

static inline const void* string_var_base(const me_expr* n, const void* const* vars) {
    if (vars && is_synthetic_address(n->bound)) {
        int index = (int)((const char*)n->bound - synthetic_var_addresses);
        return vars[index];
    }
    return n->bound;
}

static bool literal_has_no_nul(const me_expr* n) {
    if (!n || TYPE_MASK(n->type) != ME_STRING_CONSTANT) return false;
    if (!n->bound && n->str_len > 0) return false;
    const uint32_t* p = (const uint32_t*)n->bound;
    for (size_t i = 0; i < n->str_len; i++) {
        if (p[i] == 0) return false;
    }
    return true;
}

static bool can_stream_string_expr(const me_expr* n, size_t unit, size_t* scratch_needed) {
    if (!n || !is_string_dtype(n->dtype)) return false;
    if (TYPE_MASK(n->type) == ME_STRING_CONSTANT) {
        return n->bound != NULL && literal_has_no_nul(n);
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE) {
        return n->itemsize > 0 && (n->itemsize % unit) == 0;
    }
    if (!IS_FUNCTION(n->type) || !is_string_returning_function(n->function)) {
        return false;
    }
    const int arity = ARITY(n->type);
    const me_expr* left = (const me_expr*)n->parameters[0];
    const me_expr* right = (arity > 1) ? (const me_expr*)n->parameters[1] : NULL;
    const me_expr* third = (arity > 2) ? (const me_expr*)n->parameters[2] : NULL;

    if (n->function == (void*)me_str_concat) {
        return can_stream_string_expr(left, unit, scratch_needed) &&
               can_stream_string_expr(right, unit, scratch_needed);
    }
    if (n->function == (void*)me_str_split_part) {
        double kv;
        if (!string_const_number(third, &kv)) return false;
    }
    else if (n->function == (void*)me_str_substr) {
        double sv, wv;
        if (!string_const_number(right, &sv) || !string_const_number(third, &wv)) return false;
    }

    for (int a = 0; a < arity; a++) {
        const me_expr* child = (const me_expr*)n->parameters[a];
        if (!child || !is_string_producing_node(child)) continue;
        if (!can_stream_string_expr(child, unit, scratch_needed)) return false;
        if (IS_FUNCTION(child->type)) {
            size_t cb = child->itemsize > 0 ? child->itemsize : infer_output_itemsize_u(child, unit);
            if (cb == 0 || cb > 16384) return false;
            *scratch_needed += (cb + 7u) & ~(size_t)7u;
            if (*scratch_needed > 16384) return false;
        }
    }
    return true;
}

static bool eval_string_node_into(const me_expr* n, const void* const* vars, int idx,
                                  void* slot, size_t unit, size_t outer_cap, size_t* w_inout,
                                  void* scratch, size_t scratch_cap, size_t* scratch_used);

static bool eval_string_node_view(const me_expr* n, const void* const* vars, int idx,
                                  size_t unit, sview* out,
                                  void* scratch, size_t scratch_cap, size_t* scratch_used) {
    if (!n || !out) return false;
    if (TYPE_MASK(n->type) == ME_STRING_CONSTANT) {
        out->p = n->bound;
        out->len = n->str_len;
        out->unit = sizeof(uint32_t);
        return out->p != NULL;
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_string_dtype(n->dtype)) {
        const void* base = string_var_base(n, vars);
        if (!base || n->itemsize == 0 || (n->itemsize % unit) != 0) return false;
        size_t lane = (vars && (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT)) ? 0 : (size_t)idx;
        out->p = (const char*)base + lane * n->itemsize;
        out->unit = unit;
        out->len = string_len_units(out->p, unit, n->itemsize / unit);
        return true;
    }
    if (IS_FUNCTION(n->type) && is_string_returning_function(n->function)) {
        size_t cb = n->itemsize > 0 ? n->itemsize : infer_output_itemsize_u(n, unit);
        size_t aligned = (cb + 7u) & ~(size_t)7u;
        if (cb == 0 || *scratch_used + aligned > scratch_cap) return false;
        void* buf = (char*)scratch + *scratch_used;
        *scratch_used += aligned;
        size_t w = 0;
        if (!eval_string_node_into(n, vars, idx, buf, unit, cb / unit, &w,
                                   scratch, scratch_cap, scratch_used)) {
            return false;
        }
        out->p = buf;
        out->len = w;
        out->unit = unit;
        return true;
    }
    return false;
}

static bool eval_string_node_into(const me_expr* n, const void* const* vars, int idx,
                                  void* slot, size_t unit, size_t outer_cap, size_t* w_inout,
                                  void* scratch, size_t scratch_cap, size_t* scratch_used) {
    size_t own_bytes = n->itemsize > 0 ? n->itemsize : infer_output_itemsize_u(n, unit);
    size_t own_units = own_bytes / unit;
    size_t cap = (*w_inout + own_units < outer_cap) ? (*w_inout + own_units) : outer_cap;

    if (TYPE_MASK(n->type) == ME_STRING_CONSTANT) {
        size_t avail = cap - *w_inout;
        size_t take = n->str_len < avail ? n->str_len : avail;
        sview sv = {n->bound, n->str_len, sizeof(uint32_t)};
        sv_copy(slot, unit, *w_inout, sv, take);
        *w_inout += take;
        return true;
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE) {
        const void* base = string_var_base(n, vars);
        if (!base) return false;
        size_t lane = (vars && (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT)) ? 0 : (size_t)idx;
        const void* src_p = (const char*)base + lane * n->itemsize;
        size_t max_units = n->itemsize / unit;
        size_t avail = cap - *w_inout;
        size_t limit = max_units < avail ? max_units : avail;
        if (unit == 4) {
            const uint32_t* src = (const uint32_t*)src_p;
            uint32_t* dst = (uint32_t*)slot + *w_inout;
            size_t k = 0;
            while (k < limit && src[k] != 0) {
                dst[k] = src[k];
                k++;
            }
            *w_inout += k;
        }
        else {
            const uint8_t* src = (const uint8_t*)src_p;
            uint8_t* dst = (uint8_t*)slot + *w_inout;
            size_t k = 0;
            while (k < limit && src[k] != 0) {
                dst[k] = src[k];
                k++;
            }
            *w_inout += k;
        }
        return true;
    }

    const int arity = ARITY(n->type);
    const me_expr* left = (const me_expr*)n->parameters[0];
    const me_expr* right = (arity > 1) ? (const me_expr*)n->parameters[1] : NULL;
    const me_expr* third = (arity > 2) ? (const me_expr*)n->parameters[2] : NULL;

    if (n->function == (void*)me_str_concat) {
        return eval_string_node_into(left, vars, idx, slot, unit, cap, w_inout,
                                     scratch, scratch_cap, scratch_used) &&
               eval_string_node_into(right, vars, idx, slot, unit, cap, w_inout,
                                     scratch, scratch_cap, scratch_used);
    }

    const size_t avail = cap - *w_inout;
    void* dst_p = (char*)slot + *w_inout * unit;

    if (n->function == (void*)me_str_lower || n->function == (void*)me_str_upper) {
        const bool to_upper = (n->function == (void*)me_str_upper);
        if (TYPE_MASK(left->type) == ME_VARIABLE) {
            const void* base = string_var_base(left, vars);
            if (!base) return false;
            size_t lane = (vars && (left->flags & ME_EXPR_FLAG_UNIFORM_INPUT)) ? 0 : (size_t)idx;
            const void* src_p = (const char*)base + lane * left->itemsize;
            *w_inout += string_case_map_var(src_p, unit, left->itemsize / unit,
                                            dst_p, unit, avail, to_upper);
            return true;
        }
        sview lv;
        if (!eval_string_node_view(left, vars, idx, unit, &lv, scratch, scratch_cap, scratch_used)) {
            return false;
        }
        *w_inout += string_case_map(lv, dst_p, unit, avail, to_upper);
        return true;
    }

    sview lv = {NULL, 0, unit};
    sview rv = {NULL, 0, unit};
    if (!eval_string_node_view(left, vars, idx, unit, &lv, scratch, scratch_cap, scratch_used)) {
        return false;
    }
    if (right && is_string_producing_node(right) &&
        !eval_string_node_view(right, vars, idx, unit, &rv, scratch, scratch_cap, scratch_used)) {
        return false;
    }

    size_t w = 0;
    if (n->function == (void*)me_str_strip || n->function == (void*)me_str_lstrip ||
        n->function == (void*)me_str_rstrip) {
        size_t a, b;
        string_strip_range(lv,
                           n->function != (void*)me_str_rstrip,
                           n->function != (void*)me_str_lstrip, &a, &b);
        w = b - a;
        if (w > avail) w = avail;
        sv_copy(slot, unit, *w_inout, sv_slice(lv, a, w), w);
    }
    else if (n->function == (void*)me_str_removeprefix) {
        size_t off = string_starts_with(lv, rv) ? rv.len : 0;
        w = lv.len - off;
        if (w > avail) w = avail;
        sv_copy(slot, unit, *w_inout, sv_slice(lv, off, w), w);
    }
    else if (n->function == (void*)me_str_removesuffix) {
        w = string_ends_with(lv, rv) ? lv.len - rv.len : lv.len;
        if (w > avail) w = avail;
        sv_copy(slot, unit, *w_inout, lv, w);
    }
    else if (n->function == (void*)me_str_split_part) {
        double kv;
        if (!string_const_number(third, &kv)) return false;
        const long k = (long)kv;
        const size_t at = string_find(lv, rv);
        if (k <= 0) {
            w = (at == (size_t)-1) ? lv.len : at;
            if (w > avail) w = avail;
            sv_copy(slot, unit, *w_inout, lv, w);
        }
        else if (at == (size_t)-1) {
            w = 0;
        }
        else {
            const size_t off = at + rv.len;
            w = lv.len - off;
            if (w > avail) w = avail;
            sv_copy(slot, unit, *w_inout, sv_slice(lv, off, w), w);
        }
    }
    else if (n->function == (void*)me_str_replace) {
        if (vars && rv.len == 0) return false;
        sview nv = {NULL, 0, unit};
        if (!third || !eval_string_node_view(third, vars, idx, unit, &nv,
                                             scratch, scratch_cap, scratch_used)) {
            return false;
        }
        size_t pos = 0;
        while (pos < lv.len && w < avail) {
            if (rv.len > 0 && pos + rv.len <= lv.len && sv_equal_range(lv, pos, rv, rv.len)) {
                const size_t take = (nv.len > avail - w) ? avail - w : nv.len;
                sv_copy(slot, unit, *w_inout + w, nv, take);
                w += take;
                pos += rv.len;
            }
            else {
                su_put(slot, unit, *w_inout + w, sv_at(lv, pos++));
                w++;
            }
        }
    }
    else if (n->function == (void*)me_str_substr) {
        double sv_start, wv;
        if (!string_const_number(right, &sv_start) || !string_const_number(third, &wv)) return false;
        long start = (long)sv_start;
        long want = (long)wv;
        if (start < 0) start += (long)lv.len;
        if (start < 0) start = 0;
        if (want < 0) want = 0;
        if ((size_t)start < lv.len) {
            w = lv.len - (size_t)start;
            if (w > (size_t)want) w = (size_t)want;
            if (w > avail) w = avail;
            sv_copy(slot, unit, *w_inout, sv_slice(lv, (size_t)start, w), w);
        }
    }
    else {
        return false;
    }

    *w_inout += w;
    return true;
}

/* Evaluate a string-valued node into its own output buffer, bottom-up.
 * Children get a scratch buffer allocated here and freed by me_free() with the
 * rest of the tree, mirroring how the numeric evaluator manages intermediates. */
static bool eval_string_expr(const me_expr* n) {
    if (!n || !n->output) return false;
    const size_t unit = dtype_code_unit(n->dtype);
    if (n->itemsize == 0 || (n->itemsize % unit) != 0) return false;

    size_t scratch_needed = 0;
    if (can_stream_string_expr(n, unit, &scratch_needed)) {
        const size_t slot_units = n->itemsize / unit;
        uint64_t scratch_buf[2048];
        for (int i = 0; i < n->nitems; i++) {
            void* slot = (char*)n->output + (size_t)i * n->itemsize;
            size_t w = 0;
            size_t scratch_used = 0;
            if (!eval_string_node_into(n, NULL, i, slot, unit, slot_units, &w,
                                       scratch_buf, sizeof(scratch_buf), &scratch_used)) {
                return false;
            }
            memset((char*)slot + w * unit, 0, (slot_units - w) * unit);
        }
        return true;
    }

    /* A bare variable or literal as the whole expression: copy it out. */
    if (!IS_FUNCTION(n->type)) {
        const size_t slot_units = n->itemsize / unit;
        for (int i = 0; i < n->nitems; i++) {
            sview sv;
            if (!string_view_at(n, i, &sv)) return false;
            string_store((char*)n->output + (size_t)i * n->itemsize, unit, slot_units, sv);
        }
        return true;
    }

    if (!is_string_returning_function(n->function)) return false;

    /* Materialise any computed children first. */
    const int arity = ARITY(n->type);
    for (int a = 0; a < arity; a++) {
        me_expr* child = (me_expr*)n->parameters[a];
        if (!child || !IS_FUNCTION(child->type)) continue;
        if (!is_string_returning_function(child->function)) continue;
        if (!child->output) {
            child->dtype = n->dtype;
            child->itemsize = infer_output_itemsize(child);
            if (child->itemsize == 0) return false;
            child->nitems = n->nitems;
            child->output = malloc((size_t)n->nitems * child->itemsize);
            if (!child->output) return false;
        }
        if (!eval_string_expr(child)) return false;
    }

    const me_expr* left = (const me_expr*)n->parameters[0];
    const me_expr* right = (arity > 1) ? (const me_expr*)n->parameters[1] : NULL;
    const me_expr* third = (arity > 2) ? (const me_expr*)n->parameters[2] : NULL;
    const size_t slot_units = n->itemsize / unit;
    /* NumPy fixed-width semantics: all slot_units code units are usable; the
     * tail is NUL-padded only when the value is shorter. */
    const size_t cap = slot_units;

    for (int i = 0; i < n->nitems; i++) {
        sview lv = {NULL, 0, unit};
        sview rv = {NULL, 0, unit};
        if (!string_view_at(left, i, &lv)) return false;
        if (right && is_string_producing_node(right) && !string_view_at(right, i, &rv)) {
            return false;
        }

        void* slot = (char*)n->output + (size_t)i * n->itemsize;
        size_t w = 0;

        if (n->function == (void*)me_str_concat) {
            size_t la = lv.len > cap ? cap : lv.len;
            size_t lb = rv.len > cap - la ? cap - la : rv.len;
            sv_copy(slot, unit, 0, lv, la);
            sv_copy(slot, unit, la, rv, lb);
            w = la + lb;
        }
        else if (n->function == (void*)me_str_lower || n->function == (void*)me_str_upper) {
            w = string_case_map(lv, slot, unit, cap, n->function == (void*)me_str_upper);
        }
        else if (n->function == (void*)me_str_strip || n->function == (void*)me_str_lstrip ||
                 n->function == (void*)me_str_rstrip) {
            size_t a, b;
            string_strip_range(lv,
                               n->function != (void*)me_str_rstrip,
                               n->function != (void*)me_str_lstrip, &a, &b);
            w = b - a;
            if (w > cap) w = cap;
            sv_copy(slot, unit, 0, sv_slice(lv, a, w), w);
        }
        else if (n->function == (void*)me_str_removeprefix) {
            size_t off = string_starts_with(lv, rv) ? rv.len : 0;
            w = lv.len - off;
            if (w > cap) w = cap;
            sv_copy(slot, unit, 0, sv_slice(lv, off, w), w);
        }
        else if (n->function == (void*)me_str_removesuffix) {
            w = string_ends_with(lv, rv) ? lv.len - rv.len : lv.len;
            if (w > cap) w = cap;
            sv_copy(slot, unit, 0, lv, w);
        }
        else if (n->function == (void*)me_str_split_part) {
            /* split_part(s, sep, k): k==0 is the head, k==1 the remainder after
             * the first separator.  Absent separator -> whole string for k==0,
             * empty for k>0.  This differs from Python's str.split(), which
             * raises when unpacking a missing separator. */
            double kv;
            if (!string_const_number(third, &kv)) return false;
            const long k = (long)kv;
            const size_t at = string_find(lv, rv);
            if (k <= 0) {
                w = (at == (size_t)-1) ? lv.len : at;
            }
            else if (at == (size_t)-1) {
                w = 0;
            }
            else {
                const size_t off = at + rv.len;
                w = lv.len - off;
                if (w > cap) w = cap;
                sv_copy(slot, unit, 0, sv_slice(lv, off, w), w);
                memset((char*)slot + w * unit, 0, (slot_units - w) * unit);
                continue;
            }
            if (w > cap) w = cap;
            sv_copy(slot, unit, 0, lv, w);
        }
        else if (n->function == (void*)me_str_replace) {
            sview nv = {NULL, 0, unit};
            if (!third || !string_view_at(third, i, &nv)) return false;
            size_t pos = 0;
            while (pos < lv.len && w < cap) {
                if (rv.len > 0 && pos + rv.len <= lv.len && sv_equal_range(lv, pos, rv, rv.len)) {
                    const size_t take = (nv.len > cap - w) ? cap - w : nv.len;
                    sv_copy(slot, unit, w, nv, take);
                    w += take;
                    pos += rv.len;
                }
                else {
                    su_put(slot, unit, w++, sv_at(lv, pos++));
                }
            }
        }
        else if (n->function == (void*)me_str_substr) {
            /* substr(s, start, len); a negative start counts from the end. */
            double sv_start, wv;
            if (!string_const_number(right, &sv_start)) return false;
            if (!string_const_number(third, &wv)) return false;
            long start = (long)sv_start;
            long want = (long)wv;
            if (start < 0) start += (long)lv.len;
            if (start < 0) start = 0;
            if (want < 0) want = 0;
            if ((size_t)start >= lv.len) {
                w = 0;
            }
            else {
                w = lv.len - (size_t)start;
                if (w > (size_t)want) w = (size_t)want;
                if (w > cap) w = cap;
                sv_copy(slot, unit, 0, sv_slice(lv, (size_t)start, w), w);
            }
        }
        else {
            return false;
        }

        memset((char*)slot + w * unit, 0, (slot_units - w) * unit);
    }

    return true;
}

bool me_menudet_string_operation(const me_expr *n) {
    if (!n || !IS_FUNCTION(n->type)) return false;
    if (is_string_returning_function(n->function) || is_string_function(n->function)) return true;
    return is_comparison_node(n) && is_string_dtype(((const me_expr *)n->parameters[0])->dtype);
}

/* Reuse the full-DSL string validator/kernels on per-call materialized operands.
 * These stack nodes never mutate a compiled handle or invoke the full numeric
 * evaluator; numeric indices have already been checked by menudet typing. */
static void menudet_string_nodes(const me_expr *n, me_expr *root, me_expr *children,
                                 const void *const *values) {
    memset(root, 0, sizeof(*root));
    memcpy(root, n, offsetof(me_expr, parameters));
    for (int i = 0; i < ARITY(n->type); i++) {
        const me_expr *arg = n->parameters[i];
        memset(&children[i], 0, sizeof(children[i]));
        memcpy(&children[i], arg, offsetof(me_expr, parameters));
        if (is_string_dtype(arg->dtype) && TYPE_MASK(arg->type) != ME_STRING_CONSTANT) {
            children[i].type = ME_VARIABLE;
            children[i].bound = values ? values[i] : NULL;
        }
        else if (!is_string_dtype(arg->dtype)) {
            double value = TYPE_MASK(arg->type) == ME_CONSTANT ? arg->value : 1048576.0;
            if (values) value = *(const double *)values[i];
            else if (arg->flags & ME_EXPR_FLAG_INTEGER_LITERAL) value =
                (arg->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL ? -1.0 : 1.0) * (double)arg->integer_magnitude;
            /* The subject width is bounded to one MiB; larger integral indices
             * only select empty/full results. Clamp before legacy long casts. */
            children[i].type = ME_CONSTANT;
            children[i].value = value > 1048576.0 ? 1048576.0 : value < -1048576.0 ? -1048576.0 : value;
        }
        root->parameters[i] = &children[i];
    }
}

bool me_menudet_string_validate(me_expr *n) {
    struct { me_expr node; void *tail[6]; } storage;
    me_expr children[7];
    menudet_string_nodes(n, &storage.node, children, NULL);
    for (int i = 0; i < ARITY(n->type); i++) {
        const me_expr *arg = n->parameters[i];
        if (!is_string_dtype(arg->dtype) &&
            !(arg->dtype >= ME_BOOL && arg->dtype <= ME_UINT64)) return false;
    }
    if (!validate_string_usage_node(&storage.node) || string_families_mixed(&storage.node) ||
        (string_expr_unit(&storage.node) == 1 && string_has_non_ascii_literal(&storage.node))) return false;
    n->dtype = is_string_returning_function(n->function) ? string_family_of(n) : ME_BOOL;
    if (n->function == (void *)me_str_replace) {
        size_t unit = dtype_code_unit(n->dtype), chars = infer_output_itemsize_u(&children[0], unit) / unit;
        const me_expr *old = n->parameters[1], *replacement = n->parameters[2];
        size_t old_min = TYPE_MASK(old->type) == ME_STRING_CONSTANT ? old->str_len : 1;
        size_t new_max = TYPE_MASK(replacement->type) == ME_STRING_CONSTANT ? replacement->str_len : replacement->itemsize / unit;
        if (!old_min || !chars) return false;
        size_t growth = new_max > old_min ? new_max - old_min : 0;
        size_t matches = chars / old_min;
        if (growth && matches > (1048576 / unit - chars) / growth) return false;
        n->itemsize = (chars + matches * growth) * unit;
    }
    else n->itemsize = is_string_dtype(n->dtype) ? infer_output_itemsize(&storage.node) : sizeof(bool);
    return n->itemsize > 0 && n->itemsize <= 1024 * 1024;
}

static bool eval_string_predicate_masked(const me_expr* n, const void* const* vars,
                                         int nitems, const uint8_t* mask, bool* out) {
    if (!n || !out) return false;
    if (!IS_FUNCTION(n->type) || ARITY(n->type) != 2) return false;

    const me_expr* left = (const me_expr*)n->parameters[0];
    const me_expr* right = (const me_expr*)n->parameters[1];
    if (!left || !right || !is_string_dtype(left->dtype) || !is_string_dtype(right->dtype)) {
        return false;
    }

    const bool is_cmp = is_comparison_node(n);
    const bool is_func = is_string_function(n->function);
    if (!is_cmp && !is_func) return false;

    const size_t unit = string_expr_unit(n);
    const bool left_var = (TYPE_MASK(left->type) == ME_VARIABLE);
    const bool right_const = (TYPE_MASK(right->type) == ME_STRING_CONSTANT);

    if (unit == 4 && left_var && right_const && literal_has_no_nul(right)) {
        const void* lbase = string_var_base(left, vars);
        if (!lbase || left->itemsize == 0 || (left->itemsize % 4) != 0) return false;
        const size_t lstride = left->itemsize;
        const size_t max_units = lstride / 4;
        const bool l_uniform = vars && ((left->flags & ME_EXPR_FLAG_UNIFORM_INPUT) != 0);
        const uint32_t* np = (const uint32_t*)right->bound;
        const size_t nlen = right->str_len;

        me_cmp_kind ck = comparison_kind(n->function);
        if (ck == ME_CMP_EQ || ck == ME_CMP_NE) {
            const bool is_ne = (ck == ME_CMP_NE);
            if (nlen > max_units) {
                for (int i = 0; i < nitems; i++) {
                    if (mask && !mask[i]) continue;
                    out[i] = is_ne;
                }
                return true;
            }
            if (nlen == 0) {
                for (int i = 0; i < nitems; i++) {
                    if (mask && !mask[i]) continue;
                    size_t lane = l_uniform ? 0 : (size_t)i;
                    const uint32_t* hp = (const uint32_t*)((const char*)lbase + lane * lstride);
                    bool eq = (hp[0] == 0);
                    out[i] = is_ne ? !eq : eq;
                }
                return true;
            }
            const bool need_term = (nlen < max_units);
            const uint32_t first = np[0];
            const uint32_t last = np[nlen - 1];
            const size_t mid_bytes = (nlen > 2) ? (nlen - 2) * sizeof(uint32_t) : 0;
            for (int i = 0; i < nitems; i++) {
                if (mask && !mask[i]) continue;
                size_t lane = l_uniform ? 0 : (size_t)i;
                const uint32_t* hp = (const uint32_t*)((const char*)lbase + lane * lstride);
                bool eq = (!need_term || hp[nlen] == 0) &&
                          hp[0] == first && hp[nlen - 1] == last &&
                          (mid_bytes == 0 || memcmp(hp + 1, np + 1, mid_bytes) == 0);
                out[i] = is_ne ? !eq : eq;
            }
            return true;
        }
        if (n->function == (void*)me_str_startswith) {
            if (nlen == 0) {
                for (int i = 0; i < nitems; i++) {
                    if (mask && !mask[i]) continue;
                    out[i] = true;
                }
                return true;
            }
            if (nlen > max_units) {
                for (int i = 0; i < nitems; i++) {
                    if (mask && !mask[i]) continue;
                    out[i] = false;
                }
                return true;
            }
            const uint32_t first = np[0];
            const uint32_t last = np[nlen - 1];
            const size_t mid_bytes = (nlen > 2) ? (nlen - 2) * sizeof(uint32_t) : 0;
            for (int i = 0; i < nitems; i++) {
                if (mask && !mask[i]) continue;
                size_t lane = l_uniform ? 0 : (size_t)i;
                const uint32_t* hp = (const uint32_t*)((const char*)lbase + lane * lstride);
                out[i] = (hp[0] == first && hp[nlen - 1] == last &&
                          (mid_bytes == 0 || memcmp(hp + 1, np + 1, mid_bytes) == 0));
            }
            return true;
        }
        if (n->function == (void*)me_str_contains) {
            if (nlen == 0) {
                for (int i = 0; i < nitems; i++) {
                    if (mask && !mask[i]) continue;
                    out[i] = true;
                }
                return true;
            }
            if (nlen > max_units) {
                for (int i = 0; i < nitems; i++) {
                    if (mask && !mask[i]) continue;
                    out[i] = false;
                }
                return true;
            }
            const uint32_t first = np[0];
            if (nlen == 1) {
                for (int i = 0; i < nitems; i++) {
                    if (mask && !mask[i]) continue;
                    size_t lane = l_uniform ? 0 : (size_t)i;
                    const uint32_t* hp = (const uint32_t*)((const char*)lbase + lane * lstride);
                    bool found = false;
                    for (size_t k = 0; k < max_units; k++) {
                        uint32_t c = hp[k];
                        if (c == 0) break;
                        if (c == first) { found = true; break; }
                    }
                    out[i] = found;
                }
                return true;
            }
            const size_t limit = max_units - nlen;
            const uint32_t last = np[nlen - 1];
            const size_t mid_bytes = (nlen - 2) * sizeof(uint32_t);
            for (int i = 0; i < nitems; i++) {
                if (mask && !mask[i]) continue;
                size_t lane = l_uniform ? 0 : (size_t)i;
                const uint32_t* hp = (const uint32_t*)((const char*)lbase + lane * lstride);
                bool found = false;
                for (size_t k = 0; k <= limit; k++) {
                    uint32_t c = hp[k];
                    if (c == 0) break;
                    if (c == first && hp[k + nlen - 1] == last &&
                        (mid_bytes == 0 || memcmp(hp + k + 1, np + 1, mid_bytes) == 0)) {
                        found = true;
                        break;
                    }
                }
                out[i] = found;
            }
            return true;
        }
    }

    size_t scratch_needed = 0;
    if (!can_stream_string_expr(left, unit, &scratch_needed)) return false;
    if (!can_stream_string_expr(right, unit, &scratch_needed)) return false;
    if (IS_FUNCTION(left->type)) {
        size_t cb = left->itemsize > 0 ? left->itemsize : infer_output_itemsize_u(left, unit);
        if (cb == 0 || cb > 16384) return false;
        scratch_needed += (cb + 7u) & ~(size_t)7u;
    }
    if (IS_FUNCTION(right->type)) {
        size_t cb = right->itemsize > 0 ? right->itemsize : infer_output_itemsize_u(right, unit);
        if (cb == 0 || cb > 16384) return false;
        scratch_needed += (cb + 7u) & ~(size_t)7u;
    }
    if (scratch_needed > 16384) return false;

    uint64_t scratch_buf[2048];
    for (int i = 0; i < nitems; i++) {
        if (mask && !mask[i]) continue;
        size_t scratch_used = 0;
        sview lv = {NULL, 0, unit};
        sview rv = {NULL, 0, unit};
        if (!eval_string_node_view(left, vars, i, unit, &lv, scratch_buf, sizeof(scratch_buf), &scratch_used) ||
            !eval_string_node_view(right, vars, i, unit, &rv, scratch_buf, sizeof(scratch_buf), &scratch_used)) {
            return false;
        }
        bool result = false;
        if (is_cmp) {
            me_cmp_kind ck = comparison_kind(n->function);
            if (ck == ME_CMP_EQ) result = string_equals(lv, rv);
            else if (ck == ME_CMP_NE) result = !string_equals(lv, rv);
            else return false;
        }
        else {
            if (n->function == (void*)me_str_startswith) result = string_starts_with(lv, rv);
            else if (n->function == (void*)me_str_endswith) result = string_ends_with(lv, rv);
            else if (n->function == (void*)me_str_contains) result = string_contains(lv, rv);
            else return false;
        }
        out[i] = result;
    }
    return true;
}

static bool eval_string_predicate(const me_expr* n, bool* out, int nitems) {
    if (!n || !out) return false;
    if (!IS_FUNCTION(n->type) || ARITY(n->type) != 2) return false;

    const me_expr* left = (const me_expr*)n->parameters[0];
    const me_expr* right = (const me_expr*)n->parameters[1];
    if (!is_string_node(left) || !is_string_node(right)) {
        return false;
    }
    if (eval_string_predicate_masked(n, NULL, nitems, NULL, out)) {
        return true;
    }

    bool is_cmp = is_comparison_node(n);
    bool is_func = is_string_function(n->function);
    if (!is_cmp && !is_func) {
        return false;
    }

    sview lconst = {NULL, 0, sizeof(uint32_t)};
    sview rconst = {NULL, 0, sizeof(uint32_t)};
    const bool left_const = (TYPE_MASK(left->type) == ME_STRING_CONSTANT);
    const bool right_const = (TYPE_MASK(right->type) == ME_STRING_CONSTANT);

    if (left_const) {
        lconst.p = left->bound;
        lconst.len = left->str_len;
    }
    if (right_const) {
        rconst.p = right->bound;
        rconst.len = right->str_len;
    }

    for (int i = 0; i < nitems; i++) {
        sview lv = lconst;
        sview rv = rconst;

        if (!left_const && !string_view_at(left, i, &lv)) {
            return false;
        }
        if (!right_const && !string_view_at(right, i, &rv)) {
            return false;
        }

        bool result = false;
        if (is_cmp) {
            me_cmp_kind ck = comparison_kind(n->function);
            if (ck == ME_CMP_EQ) {
                result = string_equals(lv, rv);
            }
            else if (ck == ME_CMP_NE) {
                result = !string_equals(lv, rv);
            }
            else {
                return false;
            }
        }
        else {
            if (n->function == (void*)me_str_startswith) {
                result = string_starts_with(lv, rv);
            }
            else if (n->function == (void*)me_str_endswith) {
                result = string_ends_with(lv, rv);
            }
            else if (n->function == (void*)me_str_contains) {
                result = string_contains(lv, rv);
            }
            else {
                return false;
            }
        }

        out[i] = result;
    }

    return true;
}

static int check_menudet_string_tree_vars(const me_expr* n, const void* const* vars, int nvars,
                                          const uint8_t* const* initialized,
                                          int nitems, const uint8_t* mask) {
    if (!n) return ME_EVAL_ERR_INVALID_ARG;
    if (TYPE_MASK(n->type) == ME_VARIABLE) {
        if (!is_synthetic_address(n->bound)) return ME_EVAL_ERR_INVALID_ARG;
        int index = (int)((const char*)n->bound - synthetic_var_addresses);
        if (index < 0 || index >= nvars || !vars[index]) return ME_EVAL_ERR_VAR_MISMATCH;
        if (initialized && initialized[index]) {
            const uint8_t* init = initialized[index];
            if (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT) {
                if (!init[0]) return 1;
            }
            else if (!mask) {
                for (int i = 0; i < nitems; i++) {
                    if (!init[i]) return 1;
                }
            }
            else {
                for (int i = 0; i < nitems; i++) {
                    if (mask[i] && !init[i]) return 1;
                }
            }
        }
        return ME_EVAL_SUCCESS;
    }
    if (IS_FUNCTION(n->type)) {
        const int arity = ARITY(n->type);
        for (int a = 0; a < arity; a++) {
            const me_expr* child = (const me_expr*)n->parameters[a];
            if (!child) continue;
            if (!is_string_dtype(child->dtype) &&
                !(child->dtype == ME_BOOL && IS_FUNCTION(child->type)) &&
                TYPE_MASK(child->type) != ME_CONSTANT) {
                return 1;
            }
            int rc = check_menudet_string_tree_vars(child, vars, nvars, initialized, nitems, mask);
            if (rc != ME_EVAL_SUCCESS) return rc;
        }
    }
    return ME_EVAL_SUCCESS;
}

static void vec_and_bool(const bool* a, const bool* b, bool* out, int n) {
    for (int i = 0; i < n; i++) out[i] = a[i] && b[i];
}
static void vec_or_bool(const bool* a, const bool* b, bool* out, int n) {
    for (int i = 0; i < n; i++) out[i] = a[i] || b[i];
}
static void vec_xor_bool(const bool* a, const bool* b, bool* out, int n) {
    for (int i = 0; i < n; i++) out[i] = a[i] != b[i];
}
static void vec_not_bool(const bool* a, bool* out, int n) {
    for (int i = 0; i < n; i++) out[i] = !a[i];
}

static bool eval_bool_string_tree_masked(const me_expr* n, const void* const* vars,
                                         int nitems, const uint8_t* mask, bool* out) {
    if (!n || !out || !IS_FUNCTION(n->type)) return false;
    const int arity = ARITY(n->type);

    if (arity == 2 && (is_comparison_node(n) || is_string_function(n->function))) {
        const me_expr* left = (const me_expr*)n->parameters[0];
        const me_expr* right = (const me_expr*)n->parameters[1];
        if (!left || !right || !is_string_dtype(left->dtype) || !is_string_dtype(right->dtype)) {
            return false;
        }
        return eval_string_predicate_masked(n, vars, nitems, mask, out);
    }

    if (is_logical_function(n->function)) {
        if (arity == 1 && n->function == (void*)me_op_logical_not) {
            const me_expr* arg = (const me_expr*)n->parameters[0];
            if (!eval_bool_string_tree_masked(arg, vars, nitems, mask, out)) return false;
            if (!mask) {
                vec_not_bool(out, out, nitems);
            }
            else {
                for (int i = 0; i < nitems; i++) {
                    if (mask[i]) out[i] = !out[i];
                }
            }
            return true;
        }
        if (arity == 2) {
            const me_expr* left = (const me_expr*)n->parameters[0];
            const me_expr* right = (const me_expr*)n->parameters[1];
            if (!left || !right) return false;
            if (n->function == (void*)me_op_logical_and && !mask &&
                IS_FUNCTION(right->type) && ARITY(right->type) == 2 &&
                (is_comparison_node(right) || is_string_function(right->function))) {
                if (!eval_bool_string_tree_masked(left, vars, nitems, NULL, out)) return false;
                return eval_bool_string_tree_masked(right, vars, nitems, (const uint8_t*)out, out);
            }
            bool rstack[4096];
            bool* rbuf = (nitems <= 4096) ? rstack : (bool*)malloc((size_t)nitems * sizeof(bool));
            if (!rbuf) return false;
            bool ok = eval_bool_string_tree_masked(left, vars, nitems, mask, out) &&
                      eval_bool_string_tree_masked(right, vars, nitems, mask, rbuf);
            if (ok) {
                if (!mask) {
                    if (n->function == (void*)me_op_logical_and) vec_and_bool(out, rbuf, out, nitems);
                    else if (n->function == (void*)me_op_logical_or) vec_or_bool(out, rbuf, out, nitems);
                    else if (n->function == (void*)me_op_logical_xor) vec_xor_bool(out, rbuf, out, nitems);
                    else ok = false;
                }
                else {
                    for (int i = 0; i < nitems; i++) {
                        if (!mask[i]) continue;
                        if (n->function == (void*)me_op_logical_and) out[i] = out[i] && rbuf[i];
                        else if (n->function == (void*)me_op_logical_or) out[i] = out[i] || rbuf[i];
                        else if (n->function == (void*)me_op_logical_xor) out[i] = (out[i] != rbuf[i]);
                        else { ok = false; break; }
                    }
                }
            }
            if (rbuf != rstack) free(rbuf);
            return ok;
        }
    }
    return false;
}

int me_menudet_eval_string_expr_masked(const me_expr *expr, const void *const *vars, int nvars,
                                       const uint8_t *const *initialized,
                                       int nitems, const uint8_t *mask, size_t stride, void *out) {
    if (!expr || !out || nitems < 0) return 1;
    if (nitems == 0) return ME_EVAL_SUCCESS;

    bool has_active = !mask;
    if (mask) {
        for (int i = 0; i < nitems; i++) {
            if (mask[i]) { has_active = true; break; }
        }
    }
    if (!has_active) return ME_EVAL_SUCCESS;

    if (is_string_dtype(expr->dtype)) {
        if (stride < expr->itemsize) return ME_EVAL_ERR_INVALID_ARG;
        const size_t unit = dtype_code_unit(expr->dtype);
        if (expr->itemsize == 0 || (expr->itemsize % unit) != 0) return 1;
        size_t scratch_needed = 0;
        if (!can_stream_string_expr(expr, unit, &scratch_needed)) return 1;
        int vrc = check_menudet_string_tree_vars(expr, vars, nvars, initialized, nitems, mask);
        if (vrc != ME_EVAL_SUCCESS) return vrc;

        const size_t slot_units = expr->itemsize / unit;
        uint64_t scratch_buf[2048];
        for (int i = 0; i < nitems; i++) {
            if (mask && !mask[i]) continue;
            void* slot = (unsigned char*)out + (size_t)i * stride;
            size_t w = 0;
            size_t scratch_used = 0;
            if (!eval_string_node_into(expr, vars, i, slot, unit, slot_units, &w,
                                       scratch_buf, sizeof(scratch_buf), &scratch_used)) {
                return ME_EVAL_ERR_INVALID_ARG;
            }
            memset((char*)slot + w * unit, 0, stride - w * unit);
        }
        return ME_EVAL_SUCCESS;
    }

    if (expr->dtype == ME_BOOL && stride == sizeof(bool) && IS_FUNCTION(expr->type)) {
        int vrc = check_menudet_string_tree_vars(expr, vars, nvars, initialized, nitems, mask);
        if (vrc != ME_EVAL_SUCCESS) return vrc;
        if (eval_bool_string_tree_masked(expr, vars, nitems, mask, (bool*)out)) {
            return ME_EVAL_SUCCESS;
        }
    }

    return 1;
}

bool me_menudet_string_execute(const me_expr *n, const void *const *values, void *output) {
    struct { me_expr node; void *tail[6]; } storage;
    me_expr children[7];
    menudet_string_nodes(n, &storage.node, children, values);
    if (n->function == (void *)me_str_replace) {
        sview needle;
        if (!string_view_at(&children[1], 0, &needle) || !needle.len) return false;
    }
    storage.node.nitems = 1;
    storage.node.output = output;
    return is_string_dtype(n->dtype) ? eval_string_expr(&storage.node) :
        eval_string_predicate(&storage.node, output, 1);
}

