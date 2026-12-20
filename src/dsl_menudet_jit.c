/* Menudet 1.1 scalar C lowering, revision 32. Never translate source
 * text: the typed tree includes promotion and final output conversions. The
 * private kernel ABI appends a participating mask and host comparison/math bindings;
 * legacy/full kernels retain their unchanged three-argument ABI. */
#include "dsl_compile_internal.h"
#include "dsl_math_dispatch.h"
#include "dsl_menudet_expr.h"
#include "dsl_menudet_types.h"
#include "dsl_menudet_batch.h"
#include "dsl_menudet_simd.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

static const char *pj_type(me_dtype dtype) {
    switch (dtype) {
        case ME_FLOAT32: return "float";
        case ME_FLOAT64: return "double";
        case ME_BOOL: return "_Bool";
        case ME_INT8: return "int8_t";
        case ME_INT16: return "int16_t";
        case ME_INT32: return "int32_t";
        case ME_INT64: return "int64_t";
        case ME_UINT8: return "uint8_t";
        case ME_UINT16: return "uint16_t";
        case ME_UINT32: return "uint32_t";
        case ME_UINT64: return "uint64_t";
        default: return NULL;
    }
}

static bool pj_integer(me_dtype d) {
    return d != ME_BOOL && d != ME_FLOAT32 && d != ME_FLOAT64 && pj_type(d);
}

static bool pj_unsigned(me_dtype d) {
    return d == ME_UINT8 || d == ME_UINT16 || d == ME_UINT32 || d == ME_UINT64;
}

static bool pj_float(me_dtype d) {
    return d == ME_FLOAT32 || d == ME_FLOAT64;
}

/* Keep accelerated-backend admission identical to the multiplication-chain
 * lowering. Strict squares are already arithmetic; other literal powers need
 * fast mode or the explicit integer-power policy, never a backend substitution. */
static bool pj_constant_power(const me_dsl_compiled_program *p, const me_expr *n, int64_t *exponent) {
    return dsl_menudet_integer_power(n, exponent) &&
        (*exponent == 2 || p->fp_mode == ME_DSL_FP_FAST || (n->flags & ME_EXPR_FLAG_INTEGER_POWERS));
}

static bool pj_integral(me_dtype d) {
    return d == ME_BOOL || pj_integer(d);
}

typedef struct {
    char *text;
    size_t used, capacity;
} pj_text;

typedef struct {
    const int64_t *values;
    const bool *known;
    int count;
    bool scalar_phase;
    const char *nd_preamble;
    const int64_t *loop_values;
    const bool *loop_known;
    int *unroll_budget;
    pj_text *uniform_setup;
} pj_constants;

typedef struct {
    const me_expr *node;
    uint64_t hash;
    int uses;
    char value[32];
} pj_cse_entry;

typedef struct {
    pj_cse_entry entries[64];
    int count;
} pj_cse_context;

static bool pj_append(pj_text *s, const char *format, ...);
static bool pj_uniform_tree(const me_dsl_compiled_program *p, const me_expr *n, int depth);
static bool pj_has_uniform_var(const me_dsl_compiled_program *p, const me_expr *n, int depth);

static const char *pj_unsigned_type(me_dtype dtype) {
    switch (dtype) {
        case ME_INT8: case ME_UINT8: return "uint8_t";
        case ME_INT16: case ME_UINT16: return "uint16_t";
        case ME_INT32: case ME_UINT32: return "uint32_t";
        case ME_INT64: case ME_UINT64: return "uint64_t";
        default: return NULL;
    }
}

static const char *pj_arithmetic_carrier(me_dtype dtype) {
    return dtype_size(dtype) <= 2 ? "uint32_t" : "uint64_t";
}

static bool pj_literal_integer_bits(const me_expr *n, me_dtype dtype, uint64_t *out) {
    if (!n || TYPE_MASK(n->type) != ME_CONSTANT || !(n->flags & ME_EXPR_FLAG_INTEGER_LITERAL) ||
        !pj_integer(n->dtype) || !pj_integer(dtype)) return false;
    int bits = (int)(dtype_size(dtype)*8);
    bool negative = (n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) != 0;
    uint64_t limit = pj_unsigned(dtype) ? (negative ? 0 : UINT64_MAX >> (64-bits)) :
        negative ? UINT64_C(1) << (bits-1) : UINT64_MAX >> (65-bits);
    if (n->integer_magnitude > limit) return false;
    *out = negative ? 0ULL-n->integer_magnitude : n->integer_magnitude;
    return true;
}

/* Only exact bounded integer bookkeeping is folded. Floating operations retain
 * their original sequencing, rounding barriers and observable FP status. */
static bool pj_loop_integer(const me_dsl_compiled_program *p, const me_expr *n,
    const pj_constants *constants, int64_t *out, int depth) {
    if (!n || !constants || !constants->loop_known || depth > 128 ||
        (n->dtype != ME_INT64 && n->dtype != ME_BOOL)) return false;
    uint64_t bits;
    if (pj_literal_integer_bits(n,ME_INT64,&bits)) {
        *out=(int64_t)bits;
        return *out >= -1000000 && *out <= 1000000;
    }
    if (TYPE_MASK(n->type) == ME_CONSTANT && n->dtype == ME_BOOL) {
        *out=n->value != 0;
        return true;
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int index=(int)((const char *)n->bound-synthetic_var_addresses);
        if (index < 0 || index >= p->vars.count) return false;
        if (constants->loop_known && constants->loop_known[index]) {
            *out=constants->loop_values[index];
            return true;
        }
        if (constants->known && index < constants->count && constants->known[index] && p->vars.uniform[index]) {
            *out=constants->values[index];
            return true;
        }
        return false;
    }
    if (!IS_FUNCTION(n->type)) return false;
    int arity=ARITY(n->type);
    int64_t a, b=0, value;
    if (arity < 1 || arity > 2 || !pj_loop_integer(p,n->parameters[0],constants,&a,depth+1) ||
        (arity == 2 && !pj_loop_integer(p,n->parameters[1],constants,&b,depth+1))) return false;
    if (!n->function) { *out=a; return true; }
    const char *op=me_menudet_operator(n);
    if (!op) return false;
    if (!strcmp(op,"+")) value=arity == 1 ? a : a+b;
    else if (!strcmp(op,"-")) value=arity == 1 ? -a : a-b;
    else if (!strcmp(op,"*")) value=a*b;
    else if (!strcmp(op,"==")) value=a == b;
    else if (!strcmp(op,"!=")) value=a != b;
    else if (!strcmp(op,"<")) value=a < b;
    else if (!strcmp(op,"<=")) value=a <= b;
    else if (!strcmp(op,">")) value=a > b;
    else if (!strcmp(op,">=")) value=a >= b;
    else if ((!strcmp(op,"%") || !strcmp(op,"//")) && b) {
        int64_t remainder=a%b, quotient=a/b;
        if (remainder && ((remainder < 0) != (b < 0))) { remainder+=b; quotient--; }
        value=!strcmp(op,"%") ? remainder : quotient;
    } else return false;
    if (value < -1000000 || value > 1000000) return false;
    *out=value;
    return true;
}

/* Projection to the low N bits commutes with +,-,*,&,|,^ and unary -/~.
 * Keep a whole same-width strong integer tree unsigned until its consumer,
 * instead of materializing a signed representation after every node. Never
 * absorb checked weak subtrees, casts, shifts, comparisons or mixed widths. */
static bool pj_integer_tree(const me_dsl_compiled_program *p, const me_expr *n,
    const bool *defined, const pj_constants *constants, me_dtype dtype, pj_text *out, int depth) {
    if (!n || n->dtype != dtype || !pj_integer(dtype) || depth > 128) return false;
    if (TYPE_MASK(n->type) == ME_CONSTANT && (n->flags & ME_EXPR_FLAG_INTEGER_LITERAL)) {
        uint64_t bits;
        if (!pj_literal_integer_bits(n,dtype,&bits)) return false;
        return pj_append(out,"%lluULL",(unsigned long long)bits);
    }
    if (IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1) {
        const me_expr *arg = n->parameters[0];
        uint64_t bits, original;
        if (!arg || !(arg->flags & (ME_EXPR_FLAG_WEAK_LITERAL | ME_EXPR_FLAG_WEAK_SCALAR))) return false;
        if (pj_literal_integer_bits(arg,arg->dtype,&original) && pj_literal_integer_bits(arg,dtype,&bits))
            return pj_append(out,"%lluULL",(unsigned long long)bits);
        if (!constants || !constants->known || TYPE_MASK(arg->type) != ME_VARIABLE ||
            !is_synthetic_address(arg->bound) || (arg->dtype != ME_INT64 && arg->dtype != ME_BOOL)) return false;
        int index = (int)((const char *)arg->bound-synthetic_var_addresses);
        if (index < 0 || index >= constants->count || !constants->known[index] || !p->vars.uniform[index]) return false;
        /* Artifact-owned weak captures are immutable. Only absorb a conversion
         * after checking its exact target range; never fold scalar arithmetic or
         * an out-of-range leaf, whose error still depends on lane participation. */
        if (pj_unsigned(dtype)) {
            if (dsl_menudet_signed_to_unsigned(dtype,constants->values[index],&bits)) return false;
        } else {
            int64_t value;
            if (dsl_menudet_signed_to_signed(dtype,constants->values[index],&value)) return false;
            bits = (uint64_t)value;
        }
        return pj_append(out,"%lluULL",(unsigned long long)bits);
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int index = (int)((const char *)n->bound-synthetic_var_addresses);
        if (index < 0 || index >= p->vars.count) return false;
        if (index < p->n_inputs) return pj_append(out,
            p->vars.uniform[index] ? "((uint64_t)pj_uni_%d)" : "((uint64_t)pj_input_%d[i])", index);
        if (defined && p->local_slots && p->local_slots[index] >= 0 && defined[index] && !p->output_is_scalar)
            return pj_append(out,"((uint64_t)local_%d)",index);
        return false;
    }
    if (!IS_FUNCTION(n->type) || !n->function || (n->flags & ME_EXPR_FLAG_WEAK_SCALAR) ||
        !(n->flags & ME_EXPR_FLAG_NUMPY_1_1)) return false;
    int arity = ARITY(n->type);
    const char *op = me_menudet_operator(n);
    if (!op || (arity == 1 ? (strcmp(op,"-") && strcmp(op,"+") && strcmp(op,"~")) :
        arity != 2 || (strcmp(op,"+") && strcmp(op,"-") && strcmp(op,"*") &&
                       strcmp(op,"&") && strcmp(op,"|") && strcmp(op,"^")))) return false;
    if (!pj_append(out,"(%s",arity == 1 ? (!strcmp(op,"-") ? "0ULL-" : op) : "")) return false;
    if (!pj_integer_tree(p,n->parameters[0],defined,constants,dtype,out,depth+1)) return false;
    if (arity == 2 && (!pj_append(out," %s ",op) ||
        !pj_integer_tree(p,n->parameters[1],defined,constants,dtype,out,depth+1))) return false;
    return pj_append(out,")");
}

static bool pj_supported_reduction(const me_expr *n) {
    if (!n || !is_reduction_node(n) || !pj_type(n->dtype)) return false;
    const me_expr *arg = n->parameters[0];
    if (!arg || !pj_type(arg->dtype)) return false;
    me_reduce_kind kind = reduction_kind(n->function);
    if (kind == ME_REDUCE_MIN || kind == ME_REDUCE_MAX ||
        kind == ME_REDUCE_ANY || kind == ME_REDUCE_ALL) return true;
    if (kind == ME_REDUCE_SUM || kind == ME_REDUCE_PROD) return true;
    return pj_float(n->dtype) && (pj_float(arg->dtype) || pj_integral(arg->dtype)) &&
        (kind == ME_REDUCE_SUM || kind == ME_REDUCE_PROD || kind == ME_REDUCE_MEAN);
}

/* Only immutable integral capture leaves can be specialized. Validate the exact
 * checked weak conversion; out-of-range captures keep interpretation, including
 * its lazy participation/error timing. Never alter the shared typed tree. */
static char *pj_weak_conversion(const me_expr *n, const pj_constants *constants) {
    const me_expr *arg = n->parameters[0];
    if (!constants || !constants->known || TYPE_MASK(arg->type) != ME_VARIABLE ||
        !is_synthetic_address(arg->bound) || (arg->dtype != ME_INT64 && arg->dtype != ME_BOOL)) return NULL;
    int index = (int)((const char *)arg->bound - synthetic_var_addresses);
    if (index < 0 || index >= constants->count || !constants->known[index]) return NULL;
    int64_t value = constants->values[index];
    uint64_t bits;
    if (pj_unsigned(n->dtype)) {
        if (dsl_menudet_signed_to_unsigned(n->dtype, value, &bits)) return NULL;
    } else {
        int64_t converted;
        if (dsl_menudet_signed_to_signed(n->dtype, value, &converted)) return NULL;
        bits = (uint64_t)converted;
    }
    char literal[128];
    snprintf(literal, sizeof(literal), "pj_%s(UINT64_C(%llu))", pj_type(n->dtype), (unsigned long long)bits);
    return strdup(literal);
}

/* Prove runtime participation only through floating arithmetic and array inputs.
 * In particular, a constant-only subtree of a larger array expression is not
 * runtime arithmetic and must retain its exception-preserving literal loads. */
static bool pj_runtime_float(const me_dsl_compiled_program *p, const me_expr *n, int depth) {
    if (!n || depth > 128 || !pj_float(n->dtype)) return false;
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int index = (int)((const char *)n->bound - synthetic_var_addresses);
#ifdef __EMSCRIPTEN__
        return index >= 0 && index < p->vars.count;
#else
        return (index >= 0 && index < p->n_inputs && !p->vars.uniform[index]) ||
               (index >= p->n_inputs && index < p->vars.count);
#endif
    }
    if (!IS_FUNCTION(n->type) || is_reduction_node(n)) return false;
    const char *op = me_menudet_operator(n);
    int arity = ARITY(n->type);
    bool arithmetic = op && arity == 2 && (!strcmp(op,"+") || !strcmp(op,"-") || !strcmp(op,"*") || !strcmp(op,"/"));
    bool math = !arithmetic && (dsl_menudet_resolve_unary_math(n) || dsl_menudet_resolve_binary_math(n) || dsl_menudet_resolve_ternary_math(n));
    if (!arithmetic && !math) return false;
    for (int i=0; i<arity; i++) if (pj_runtime_float(p,n->parameters[i],depth+1)) return true;
    return false;
}

static bool pj_plain_literal(const me_expr *n, const char *op) {
    if (!n) return false;
    if (IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1 && pj_float(n->dtype)) {
        n = (const me_expr *)n->parameters[0];
    }
    if (!n || TYPE_MASK(n->type) != ME_CONSTANT || !pj_float(n->dtype)) return false;
    double value;
    if (n->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
        /* Conservatively accept only the contiguous exact-integer range. Do not
         * fold a potentially inexact integer-to-float conversion into a literal. */
        uint64_t limit = UINT64_C(1) << (n->dtype == ME_FLOAT32 ? 24 : 53);
        if (n->integer_magnitude > limit) return false;
        value = (double)n->integer_magnitude;
    } else {
        value = n->dtype == ME_FLOAT32 ? (double)n->literal_f32 : n->value;
    }
    /* Identities can erase the runtime operation, including signaling-NaN
     * exceptions. Keep their barriers even though the literal itself is exact. */
    return isfinite(value) && value != 0 &&
        ((strcmp(op,"*") && strcmp(op,"/")) || fabs(value) != 1);
}

static bool pj_finite_literal(const me_expr *n) {
    if (!n) return false;
    if (IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1 && pj_float(n->dtype)) {
        n = (const me_expr *)n->parameters[0];
    }
    if (TYPE_MASK(n->type) != ME_CONSTANT) return false;
    if (n->flags & ME_EXPR_FLAG_INTEGER_LITERAL) return true;
    double value = n->dtype == ME_FLOAT32 ? (double)n->literal_f32 : n->value;
    return isfinite(value);
}

#ifdef __EMSCRIPTEN__
static const char *pj_direct_libm_unary_name(const char *name, me_dtype dtype) {
    (void)name;
    (void)dtype;
    return NULL;
}

static const char *pj_direct_libm_binary_name(const char *name, me_dtype dtype) {
    (void)name;
    (void)dtype;
    return NULL;
}
#else
static const char *pj_direct_libm_unary_name(const char *name, me_dtype dtype) {
    if (!name) return NULL;
    bool f32 = (dtype == ME_FLOAT32);
    if (!strcmp(name, "floating_abs")) return f32 ? "fabsf" : "fabs";
    if (!strcmp(name, "fabs")) return f32 ? NULL : "fabs";
    if (!strcmp(name, "sqrt")) return f32 ? "sqrtf" : "sqrt";
    if (!strcmp(name, "floor")) return f32 ? "floorf" : "floor";
    if (!strcmp(name, "ceil")) return f32 ? "ceilf" : "ceil";
    if (!strcmp(name, "trunc")) return f32 ? "truncf" : "trunc";
    if (!strcmp(name, "exp")) return f32 ? "expf" : "exp";
    if (!strcmp(name, "exp2")) return f32 ? "exp2f" : "exp2";
    if (!strcmp(name, "expm1")) return f32 ? "expm1f" : "expm1";
    if (!strcmp(name, "log")) return f32 ? "logf" : "log";
    if (!strcmp(name, "log10")) return f32 ? "log10f" : "log10";
    if (!strcmp(name, "log1p")) return f32 ? "log1pf" : "log1p";
    if (!strcmp(name, "log2")) return f32 ? "log2f" : "log2";
    if (!strcmp(name, "sin")) return f32 ? "sinf" : "sin";
    if (!strcmp(name, "cos")) return f32 ? "cosf" : "cos";
    if (!strcmp(name, "tan")) return f32 ? "tanf" : "tan";
    if (!strcmp(name, "sinh")) return f32 ? "sinhf" : "sinh";
    if (!strcmp(name, "cosh")) return f32 ? "coshf" : "cosh";
    if (!strcmp(name, "tanh")) return f32 ? "tanhf" : "tanh";
    if (!strcmp(name, "asin")) return f32 ? "asinf" : "asin";
    if (!strcmp(name, "acos")) return f32 ? "acosf" : "acos";
    if (!strcmp(name, "atan")) return f32 ? "atanf" : "atan";
    if (!strcmp(name, "asinh")) return f32 ? "asinhf" : "asinh";
    if (!strcmp(name, "acosh")) return f32 ? "acoshf" : "acosh";
    if (!strcmp(name, "atanh")) return f32 ? "atanhf" : "atanh";
    if (!strcmp(name, "cbrt")) return f32 ? "cbrtf" : "cbrt";
    if (!strcmp(name, "erf")) return f32 ? "erff" : "erf";
    if (!strcmp(name, "erfc")) return f32 ? "erfcf" : "erfc";
    if (!strcmp(name, "lgamma")) return f32 ? "lgammaf" : "lgamma";
    if (!strcmp(name, "tgamma")) return f32 ? "tgammaf" : "tgamma";
    return NULL;
}

static const char *pj_direct_libm_binary_name(const char *name, me_dtype dtype) {
    if (!name) return NULL;
    bool f32 = (dtype == ME_FLOAT32);
    if (!strcmp(name, "atan2")) return f32 ? "atan2f" : "atan2";
    if (!strcmp(name, "hypot")) return f32 ? "hypotf" : "hypot";
    if (!strcmp(name, "copysign")) return f32 ? NULL : "copysign";
    if (!strcmp(name, "fdim")) return f32 ? "fdimf" : "fdim";
    if (!strcmp(name, "fmod")) return f32 ? "fmodf" : "fmod";
    if (!strcmp(name, "nextafter")) return f32 ? "nextafterf" : "nextafter";
    if (!strcmp(name, "pow")) return f32 ? "powf" : "pow";
    return NULL;
}
#endif

static bool pj_cse_key(const me_dsl_compiled_program *p, const me_expr *n, uint64_t *hash,
                       int depth) {
    if (!n || depth > 32 || n->flags & (ME_EXPR_FLAG_WEAK_LITERAL | ME_EXPR_FLAG_WEAK_SCALAR))
        return false;
    uint64_t h = UINT64_C(1469598103934665603);
#define PJ_CSE_MIX(v) do { uint64_t pj_v_ = (uint64_t)(v); \
    for (int pj_b_ = 0; pj_b_ < 8; pj_b_++) { h ^= (unsigned char)(pj_v_ >> (pj_b_ * 8)); \
    h *= UINT64_C(1099511628211); } } while (0)
    PJ_CSE_MIX(n->type); PJ_CSE_MIX(n->dtype); PJ_CSE_MIX(n->flags);
    int kind = TYPE_MASK(n->type), arity = ARITY(n->type);
    if (kind == ME_VARIABLE) {
        if (!is_synthetic_address(n->bound)) return false;
        int index = (int)((const char *)n->bound - synthetic_var_addresses);
        if (index < 0 || index >= p->vars.count ||
            (p->output_is_scalar && !p->vars.uniform[index])) return false;
        PJ_CSE_MIX(index);
    } else if (kind == ME_CONSTANT) {
        if (pj_float(n->dtype)) {
            uint64_t bits = 0;
            if (n->dtype == ME_FLOAT32) memcpy(&bits, &n->literal_f32, sizeof(float));
            else memcpy(&bits, &n->value, sizeof(double));
            PJ_CSE_MIX(bits);
        } else {
            PJ_CSE_MIX(n->integer_magnitude);
        }
    } else {
        const char *op = me_menudet_operator(n);
        if (!op || (strcmp(op,"+") && strcmp(op,"-") &&
            strcmp(op,"*") && strcmp(op,"/")) || arity < 1 || arity > 2) return false;
        for (int i = 0; i < arity; i++) {
            uint64_t child;
            if (!pj_cse_key(p,(const me_expr *)n->parameters[i],&child,depth+1)) return false;
            PJ_CSE_MIX(child);
        }
    }
    *hash = h;
#undef PJ_CSE_MIX
    return true;
}

static bool pj_cse_equal(const me_dsl_compiled_program *p, const me_expr *a,
                         const me_expr *b, int depth) {
    if (!a || !b || depth > 32 || a->type != b->type || a->dtype != b->dtype ||
        a->flags != b->flags) return false;
    int kind = TYPE_MASK(a->type), arity = ARITY(a->type);
    if (kind == ME_VARIABLE) return a->bound == b->bound;
    if (kind == ME_CONSTANT) {
        if (pj_float(a->dtype)) return a->dtype == ME_FLOAT32 ?
            memcmp(&a->literal_f32,&b->literal_f32,sizeof(float)) == 0 :
            memcmp(&a->value,&b->value,sizeof(double)) == 0;
        return a->integer_magnitude == b->integer_magnitude;
    }
    if (a->function != b->function || !me_menudet_operator(a) || arity < 1 || arity > 2)
        return false;
    for (int i = 0; i < arity; i++)
        if (!pj_cse_equal(p,(const me_expr *)a->parameters[i],
                          (const me_expr *)b->parameters[i],depth+1)) return false;
    (void)p;
    return true;
}

static void pj_cse_prescan(const me_dsl_compiled_program *p, const me_expr *n,
                           pj_cse_context *cse, int depth) {
    if (!n || depth > 32 || !IS_FUNCTION(n->type) || is_reduction_node(n)) return;
    uint64_t hash = 0;
    if (pj_cse_key(p, n, &hash, 0)) {
        for (int i = 0; i < cse->count; i++) {
            if (cse->entries[i].hash == hash && pj_cse_equal(p, cse->entries[i].node, n, 0)) {
                cse->entries[i].uses++;
                return;
            }
        }
        if (cse->count < (int)(sizeof(cse->entries) / sizeof(cse->entries[0]))) {
            pj_cse_entry *entry = &cse->entries[cse->count++];
            entry->node = n;
            entry->hash = hash;
            entry->uses = 1;
            entry->value[0] = '\0';
        }
    }
    const char *op = me_menudet_operator(n);
    if (op && (!strcmp(op, "where") || !strcmp(op, "and") || !strcmp(op, "or"))) return;
    int arity = ARITY(n->type);
    for (int i = 0; i < arity && i < 3; i++) {
        pj_cse_prescan(p, (const me_expr *)n->parameters[i], cse, depth + 1);
    }
}

static char *pj_expr_impl(me_dsl_compiled_program *p, const me_expr *n, const bool *defined, int depth,
    const pj_constants *constants, pj_text *s, int *next_temp, bool plain_literal,
    pj_cse_context *cse);

static char *pj_expr(me_dsl_compiled_program *p, const me_expr *n, const bool *defined, int depth,
    const pj_constants *constants, pj_text *s, int *next_temp) {
#ifdef __EMSCRIPTEN__
    /* Nested lazy expressions call this wrapper recursively. Keep the CSE table
     * off the wasm stack, whose default budget is much smaller than a host's. */
    pj_cse_context *cse = calloc(1,sizeof(*cse));
    if (!cse) return NULL;
    pj_cse_prescan(p, n, cse, 0);
    char *result = pj_expr_impl(p,n,defined,depth,constants,s,next_temp,false,cse);
    free(cse);
    return result;
#else
    pj_cse_context cse = {0};
    pj_cse_prescan(p, n, &cse, 0);
    return pj_expr_impl(p,n,defined,depth,constants,s,next_temp,false,&cse);
#endif
}

static bool pj_has_checked_weak(const me_expr *n, int depth) {
    if (!n || depth > 128) return false;
    if (pj_integer(n->dtype) && (n->flags & ME_EXPR_FLAG_WEAK_SCALAR) && IS_FUNCTION(n->type)) {
        return true;
    }
    if (!IS_FUNCTION(n->type)) return false;
    for (int i = 0; i < ARITY(n->type); i++) {
        if (pj_has_checked_weak(n->parameters[i], depth + 1)) return true;
    }
    return false;
}

static char *pj_expr_impl(me_dsl_compiled_program *p, const me_expr *n, const bool *defined, int depth,
    const pj_constants *constants, pj_text *s, int *next_temp, bool plain_literal,
    pj_cse_context *cse) {
    if (!n || depth > 128 || !pj_type(n->dtype)) return NULL;
    bool can_hoist = !p->output_is_scalar && constants && constants->uniform_setup &&
                     !(constants->scalar_phase) && pj_uniform_tree(p, n, 0) &&
                     pj_has_uniform_var(p, n, 0) &&
                     pj_float(n->dtype) && !pj_has_checked_weak(n, 0);
    pj_text *target = can_hoist ? constants->uniform_setup : s;
    int64_t loop_constant;
    if (pj_loop_integer(p,n,constants,&loop_constant,0)) {
        char folded[96];
        snprintf(folded,sizeof(folded),"((%s)%lldLL)",pj_type(n->dtype),(long long)loop_constant);
        return strdup(folded);
    }
    uint64_t cse_hash = 0;
    bool cse_eligible = !plain_literal && pj_cse_key(p,n,&cse_hash,0);
    pj_cse_entry *cse_slot = NULL;
    if (cse_eligible) for (int i = 0; i < cse->count; i++) {
        pj_cse_entry *entry = &cse->entries[i];
        if (entry->hash == cse_hash && pj_cse_equal(p,entry->node,n,0)) {
            if (entry->value[0]) return strdup(entry->value);
            cse_slot = entry;
            break;
        }
    }
    const char *type = pj_type(n->dtype);
    char leaf[256];
    if (IS_FUNCTION(n->type) && pj_integer(n->dtype)) {
        pj_text integer = {0};
        if (pj_integer_tree(p,n,defined,constants,n->dtype,&integer,0)) {
            size_t length = integer.used + 64;
            char *result = malloc(length);
            if (result) snprintf(result,length,"pj_%s(%s)",type,integer.text);
            free(integer.text);
            return result;
        }
        free(integer.text);
    }
    if (is_reduction_node(n) && constants && constants->scalar_phase) {
        me_reduce_kind kind = reduction_kind(n->function);
        const me_expr *arg = n->parameters[0];
        if (!pj_supported_reduction(n)) return NULL;
        bool extrema = kind == ME_REDUCE_MIN || kind == ME_REDUCE_MAX;
        bool truth = kind == ME_REDUCE_ANY || kind == ME_REDUCE_ALL;
        bool integer = (kind == ME_REDUCE_SUM || kind == ME_REDUCE_PROD || kind == ME_REDUCE_MEAN) &&
            pj_integral(arg->dtype);
        bool bridged = extrema || truth || integer;
        int id = (*next_temp)++;
        const char *acc_type = pj_type(arg->dtype);
        int bridge = -1;
        if (bridged) {
            if (p->menudet_jit_nchecked == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) return NULL;
            bridge = p->menudet_jit_nchecked++;
            p->menudet_jit_checked[bridge] = n;
            acc_type = "uint64_t";
        }
        if (bridged && TYPE_MASK(arg->type) == ME_VARIABLE && is_synthetic_address(arg->bound)) {
            int index = (int)((const char *)arg->bound - synthetic_var_addresses);
            if (index >= 0 && index < p->n_inputs && !p->vars.uniform[index]) {
                const char *decode = n->dtype == ME_FLOAT32 ? "pj_unpack_f32" :
                    n->dtype == ME_FLOAT64 ? "pj_unpack_f64" : NULL;
                char integer_decode[64];
                if (!decode) {
                    snprintf(integer_decode,sizeof(integer_decode),"pj_%s",type);
                    decode = n->dtype == ME_BOOL ? "(_Bool)" : integer_decode;
                }
                if (!pj_append(s,"uint64_t pj_bits_%d = ((pj_checked)inputs[%d])(inputs[%d],"
                    "(uint64_t)(uintptr_t)inputs[%d],(uint64_t)(uintptr_t)mask,"
                    "(uint64_t)count | (UINT64_C(1) << 63),&pj_status); if (pj_status) return pj_status;\n"
                    "volatile %s pj_reduced_%d = %s(pj_bits_%d);\n",
                    id,p->n_inputs+ME_DSL_MENUDET_JIT_CHECKED_OFF,
                    p->n_inputs+ME_DSL_MENUDET_JIT_CHECKED_OFF+1+bridge,index,type,id,decode,id)) return NULL;
                snprintf(leaf,sizeof(leaf),"pj_reduced_%d",id);
                return strdup(leaf);
            }
        }
        bool ok = pj_append(s,"%s pj_acc_%d = %d; int64_t pj_count_%d = 0;\n"
            "for (int64_t i=0; i<count; i++) { if (mask && !mask[i]) continue;\n%s",
            acc_type,id,kind == ME_REDUCE_PROD || kind == ME_REDUCE_ALL ? 1 : 0,id,
            constants->nd_preamble ? constants->nd_preamble : "");
        pj_constants mapped = *constants;
        mapped.scalar_phase = false;
        char *value = ok ? pj_expr(p,arg,defined,depth+1,&mapped,s,next_temp) : NULL;
        if (!value) return NULL;
        if (bridged) {
            const char *pack = arg->dtype == ME_FLOAT32 ? "pj_pack_f32" :
                arg->dtype == ME_FLOAT64 ? "pj_pack_f64" : "(uint64_t)";
            ok = pj_append(s,"pj_acc_%d = ((pj_checked)inputs[%d])(inputs[%d],pj_acc_%d,%s(%s),"
                "pj_count_%d != 0,&pj_status); if (pj_status) return pj_status; pj_count_%d++;\n}\n",
                id,p->n_inputs+ME_DSL_MENUDET_JIT_CHECKED_OFF,
                p->n_inputs+ME_DSL_MENUDET_JIT_CHECKED_OFF+1+bridge,id,pack,value,id,id);
        } else ok = pj_append(s,"pj_acc_%d = (%s)(pj_acc_%d %s (%s)); pj_count_%d++;\n}\n",
            id,acc_type,id,kind == ME_REDUCE_PROD ? "*" : "+",value,id);
        free(value);
        if (!ok) return NULL;
        if (bridged) {
            if (extrema && !pj_append(s,"if (!pj_count_%d) return -5;\n",id)) return NULL;
            /* Integer mean retains a checked integer accumulator. Finalize in
             * the host bridge so uint64 conversion/rounding matches p_reduce. */
            if (integer && kind == ME_REDUCE_MEAN && !pj_append(s,
                "pj_acc_%d = ((pj_checked)inputs[%d])(inputs[%d],pj_acc_%d,"
                "(uint64_t)pj_count_%d,UINT64_C(1) << 62,&pj_status); if (pj_status) return pj_status;\n",
                id,p->n_inputs+ME_DSL_MENUDET_JIT_CHECKED_OFF,
                p->n_inputs+ME_DSL_MENUDET_JIT_CHECKED_OFF+1+bridge,id,id)) return NULL;
            const char *decode = n->dtype == ME_FLOAT32 ? "pj_unpack_f32" :
                n->dtype == ME_FLOAT64 ? "pj_unpack_f64" : NULL;
            char integer_decode[64];
            if (!decode) {
                snprintf(integer_decode,sizeof(integer_decode),"pj_%s",type);
                decode = n->dtype == ME_BOOL ? "(_Bool)" : integer_decode;
            }
            if (!pj_append(s,"volatile %s pj_reduced_%d = %s(pj_acc_%d);\n",type,id,decode,id)) return NULL;
        } else if (kind == ME_REDUCE_MEAN) {
            const char *nan = arg->dtype == ME_FLOAT32 ?
                "pj_unpack_f32(UINT64_C(0x7fc00000))" : "pj_unpack_f64(UINT64_C(0x7ff8000000000000))";
            if (!pj_append(s,"volatile %s pj_reduced_%d = pj_count_%d ? pj_acc_%d / (%s)pj_count_%d : %s;\n",
                type,id,id,id,acc_type,id,nan)) return NULL;
        } else if (!pj_append(s,"volatile %s pj_reduced_%d = pj_acc_%d;\n",type,id,id)) return NULL;
        snprintf(leaf,sizeof(leaf),"pj_reduced_%d",id);
        return strdup(leaf);
    }
    if (TYPE_MASK(n->type) == ME_CONSTANT) {
        if (n->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
            if (pj_integer(n->dtype)) {
                snprintf(leaf,sizeof(leaf),"pj_%s(%s%lluULL)",type,
                    n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL ? "0ULL-" : "",
                    (unsigned long long)n->integer_magnitude);
            }
            else {
                snprintf(leaf,sizeof(leaf),"((%s)(%s(%s)%lluULL))",type,
                    n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL ? "-" : "",type,
                    (unsigned long long)n->integer_magnitude);
            }
        }
        else {
            if (pj_integer(n->dtype)) return NULL;
            double value = n->dtype == ME_FLOAT32 ? (double)n->literal_f32 : n->value;
            if (!isfinite(value)) return NULL;
            snprintf(leaf,sizeof(leaf),"((%s)%a)",type,value);
        }
        /* Integer literal construction has no observable FP exceptions. Keep
         * any checked conversions in the typed tree, but do not force an
         * otherwise constant integer through a volatile load on every lane. */
        if (plain_literal || pj_integral(n->dtype)) return strdup(leaf);
        char literal[300];
        /* A volatile scalar compound literal prevents arithmetic on constants
         * being folded away together with its observable IEEE exceptions. */
        snprintf(literal, sizeof(literal), "((volatile %s){%s})", type, leaf);
        return strdup(literal);
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE) {
        if (!is_synthetic_address(n->bound)) return NULL;
        int index = (int)((const char *)n->bound - synthetic_var_addresses);
        if (index < 0 || index >= p->vars.count) return NULL;
        if (constants && constants->scalar_phase &&
            (!p->vars.uniform[index] || (index >= p->n_inputs && !defined[index]))) return NULL;
        /* ND reserved symbols are recomputed per lane in the kernel preamble. */
        if (p->idx_ndim >= 0 && index == p->idx_ndim) return strdup("nd[0]");
        if (p->idx_flat_idx >= 0 && index == p->idx_flat_idx) return strdup("flat");
        for (int d = 0; d < p->compile_ndims && d < ME_DSL_MAX_NDIM; d++) {
            if (p->idx_i[d] >= 0 && index == p->idx_i[d]) {
                snprintf(leaf,sizeof(leaf),"coord_%d",d);
                return strdup(leaf);
            }
            if (p->idx_n[d] >= 0 && index == p->idx_n[d]) {
                snprintf(leaf,sizeof(leaf),"nd[%d]",1+d);
                return strdup(leaf);
            }
        }
        if (index < p->n_inputs) {
            if (p->vars.uniform[index]) snprintf(leaf,sizeof(leaf),"pj_uni_%d",index);
            else snprintf(leaf,sizeof(leaf),"pj_input_%d[%s]",index,
                (constants && constants->scalar_phase) ? "0" : "i");
        }
        else if (p->local_slots && p->local_slots[index] >= 0 && defined[index]) {
            snprintf(leaf,sizeof(leaf),p->output_is_scalar && !p->vars.uniform[index] ?
                "local_%d[i]" : "local_%d",index);
        }
        else return NULL;
        return strdup(leaf);
    }
    if (!IS_FUNCTION(n->type) || is_reduction_node(n)) return NULL;
    /* Checked weak intermediates are not modular typed arithmetic. Only audited
     * operators may use the invocation-local checked integer bridge. */
    bool checked_weak = pj_integer(n->dtype) && (n->flags & ME_EXPR_FLAG_WEAK_SCALAR);
    int arity = ARITY(n->type);
    const char *op = me_menudet_operator(n);
    const me_expr *arg0 = arity > 0 ? (const me_expr *)n->parameters[0] : NULL;
    const me_expr *arg1 = arity > 1 ? (const me_expr *)n->parameters[1] : NULL;
    bool float_result = pj_float(n->dtype);
    /* Float/Boolean conversions and integer identities are safe C casts.
     * Integral narrowing/widening is modular in 1.1. Float-to-integer conversion
     * uses the checked scalar bridge rather than an unchecked C cast. */
    bool conversion = !n->function && arity == 1;
    bool weak_operand = arg0 &&
        (arg0->flags & (ME_EXPR_FLAG_WEAK_LITERAL | ME_EXPR_FLAG_WEAK_SCALAR)) != 0;
    if (conversion && pj_integer(n->dtype) && weak_operand) {
        uint64_t original, converted;
        if (pj_literal_integer_bits(arg0,arg0->dtype,&original) && pj_literal_integer_bits(arg0,n->dtype,&converted)) {
            char literal[128];
            snprintf(literal,sizeof(literal),"pj_%s(%lluULL)",type,(unsigned long long)converted);
            return strdup(literal);
        }
    }
    if (conversion && pj_float(n->dtype) && arg0 && TYPE_MASK(arg0->type) == ME_CONSTANT) {
        double val = 0.0;
        bool ok = false;
        if (arg0->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
            uint64_t bits;
            if (pj_literal_integer_bits(arg0, arg0->dtype, &bits)) {
                val = pj_unsigned(arg0->dtype) ? (double)bits : (double)(int64_t)bits;
                ok = true;
            }
        } else if (arg0->dtype == ME_FLOAT32) {
            val = (double)arg0->literal_f32;
            ok = true;
        } else if (arg0->dtype == ME_FLOAT64) {
            val = arg0->value;
            ok = true;
        } else if (arg0->dtype == ME_BOOL) {
            val = arg0->value != 0 ? 1.0 : 0.0;
            ok = true;
        }
        if (ok && (plain_literal || isfinite(val))) {
            char leaf[128];
            if (n->dtype == ME_FLOAT32) {
                snprintf(leaf, sizeof(leaf), "((float)%af)", (double)(float)val);
            } else {
                snprintf(leaf, sizeof(leaf), "((double)%a)", val);
            }
            if (plain_literal) {
                return strdup(leaf);
            }
            char literal[300];
            snprintf(literal, sizeof(literal), "((volatile %s){%s})", type, leaf);
            return strdup(literal);
        }
    }
    bool int_cast = conversion && (n->flags & ME_EXPR_FLAG_NUMPY_1_1) && pj_integer(n->dtype) && pj_integral(arg0->dtype) &&
        arg0->dtype != n->dtype && !weak_operand;
    if (conversion && pj_integer(n->dtype) && arg0->dtype != n->dtype && weak_operand) {
        /* Artifact capture leaves are immutable, but their values arrive only
         * after validation. Defer preparation so constant specialization keeps
         * its fast path and out-of-range immutable leaves keep safe fallback. */
        if ((!constants || !constants->known) && TYPE_MASK(arg0->type) == ME_VARIABLE && is_synthetic_address(arg0->bound) &&
            (arg0->dtype == ME_INT64 || arg0->dtype == ME_BOOL)) {
            int index = (int)((const char *)arg0->bound - synthetic_var_addresses);
            if (index >= 0 && index < p->vars.count && p->vars.uniform[index]) return NULL;
        }
        char *specialized = pj_weak_conversion(n, constants);
        if (specialized) return specialized;
        /* Preserve fail-closed behavior for known out-of-range immutable integer
         * captures. Unknown/computed/floating operands use runtime checks. */
        if (constants && TYPE_MASK(arg0->type) == ME_VARIABLE && is_synthetic_address(arg0->bound) &&
            (arg0->dtype == ME_INT64 || arg0->dtype == ME_BOOL)) {
            int index = (int)((const char *)arg0->bound - synthetic_var_addresses);
            if (index >= 0 && index < constants->count && constants->known[index]) return NULL;
        }
    }
    bool checked_conversion = conversion && pj_integer(n->dtype) &&
        ((arg0->dtype != n->dtype && !int_cast) || weak_operand);
    bool where = op && !strcmp(op,"where") && arity == 3;
    bool comparison = op && is_comparison_node(n) && arity == 2;
    bool integer_comparison = comparison && pj_integral(arg0->dtype) && pj_integral(arg1->dtype);
    /* Keep mixed-domain comparisons on the authoritative exact-bit operation
     * bridge. Host ARM64 system-CC qualification exposed a boundary mismatch
     * in generated mixed comparison code; no floating transport is involved. */
    bool checked_comparison = integer_comparison &&
        pj_unsigned(arg0->dtype) != pj_unsigned(arg1->dtype);
#ifdef __EMSCRIPTEN__
    bool comparison_bridge = false;
#else
    bool comparison_bridge = comparison && !integer_comparison;
#endif
    bool arithmetic = op && float_result &&
        (!strcmp(op,"+") || !strcmp(op,"-") || !strcmp(op,"*") || !strcmp(op,"/")) &&
        (arity == 2 || (arity == 1 && !strcmp(op,"-")));
    bool integer_arithmetic = op && pj_integer(n->dtype) &&
        (!strcmp(op,"+") || !strcmp(op,"-") || !strcmp(op,"*")) &&
        (arity == 2 || (arity == 1 && !strcmp(op,"-")));
    bool checked_arithmetic = checked_weak && n->dtype == ME_INT64 && integer_arithmetic;
    /* Unary/binary math, predicates and the divmod/power operators are lowered
     * through host bridges that replay the exact interpreter scalar path. */
    const char *math = me_menudet_math_name(n);
    bool predicate = math && arity == 1 && n->dtype == ME_BOOL && arg0 && pj_float(arg0->dtype);
    bool integer_predicate = math && arity == 1 && n->dtype == ME_BOOL && arg0 && pj_integral(arg0->dtype) &&
        (!strcmp(math,"isfinite") || !strcmp(math,"isinf") || !strcmp(math,"isnan") || !strcmp(math,"signbit"));
    bool integer_math = math && arity == 1 && !checked_weak && arg0 && pj_integral(n->dtype) && arg0->dtype == n->dtype &&
        (!strcmp(math,"fabs") || !strcmp(math,"sign") || !strcmp(math,"square") || !strcmp(math,"real") ||
         !strcmp(math,"imag") || !strcmp(math,"conj") || !strcmp(math,"floor") || !strcmp(math,"ceil") ||
          !strcmp(math,"trunc") || !strcmp(math,"round") || !strcmp(math,"rint"));
    /* Typed integral extrema require neither conversion nor checked arithmetic.
     * Keep them in the generated loop instead of rebuilding an interpreter
     * operation per lane. Mixed domains/weak computed results retain the bridge. */
    bool integer_extrema = math && arity == 2 && !checked_weak && arg0 && arg1 &&
        pj_integral(n->dtype) && arg0->dtype == n->dtype && arg1->dtype == n->dtype &&
        (!strcmp(math,"minimum") || !strcmp(math,"maximum") ||
         !strcmp(math,"fmin") || !strcmp(math,"fmax"));
    bool integer_fmod = math && !strcmp(math,"fmod") && arity == 2 && !checked_weak &&
        (n->flags & ME_EXPR_FLAG_NUMPY_1_1) && arg0 && arg1 && pj_integer(n->dtype) &&
        arg0->dtype == n->dtype && arg1->dtype == n->dtype;
    bool native_power = op && !strcmp(op,"**") && arity == 2 && !checked_weak && pj_integer(n->dtype) &&
        (n->flags & ME_EXPR_FLAG_NUMPY_1_1) && arg0 && arg1 && arg0->dtype == n->dtype && arg1->dtype == n->dtype;
    bool unary_math = math && arity == 1 && !predicate && float_result && arg0 && pj_float(arg0->dtype);
    bool binary_math = math && arity == 2 && float_result && arg0 && arg1 &&
        pj_float(arg0->dtype) && pj_float(arg1->dtype);
    bool exponent_math = math && !strcmp(math,"ldexp") && arity == 2 && float_result && arg0 && arg1 &&
        pj_float(arg0->dtype) && arg1->dtype == ME_INT64;
    bool ternary_math = math && !strcmp(math,"fma") && arity == 3 && float_result && arg0 && arg1 &&
        pj_float(arg0->dtype) && pj_float(arg1->dtype) && pj_float(((const me_expr *)n->parameters[2])->dtype);
    bool checked_math = (math && arity >= 1 && arity <= 3 &&
        !predicate && !integer_predicate && !integer_math && !integer_extrema && !integer_fmod && !unary_math && !binary_math && !exponent_math && !ternary_math) ||
        (op && !strcmp(op,"**") && arity == 2 && pj_integer(n->dtype) && !native_power);
    bool float_operator = op && arity == 2 && float_result && arg0 && arg1 &&
        (!strcmp(op,"//") || !strcmp(op,"%") || !strcmp(op,"**")) &&
        pj_float(arg0->dtype) && pj_float(arg1->dtype);
    /* Except for squares, chains may round differently from libm. Fast mode or
     * explicit integer-power policy permits this rewrite. Literal bounds guarantee exact exponent
     * representation after float32/float64 promotion and bounded code size. */
    int64_t power_exponent=0;
    bool constant_power = pj_constant_power(p,n,&power_exponent);
    bool integer_operator = op && pj_integer(n->dtype) &&
        ((arity == 2 && (!strcmp(op,"%") || !strcmp(op,"//") || !strcmp(op,"<<") ||
                         !strcmp(op,">>") || !strcmp(op,"&") || !strcmp(op,"|") || !strcmp(op,"^"))) ||
          (arity == 1 && !strcmp(op,"~")));
    bool boolean_bitwise = op && n->dtype == ME_BOOL &&
        ((arity == 2 && (!strcmp(op,"&") || !strcmp(op,"|") || !strcmp(op,"^") ||
                        !strcmp(op,"+") || !strcmp(op,"*"))) ||
         (arity == 1 && !strcmp(op,"~")));
    bool native_shift = integer_operator && !checked_weak && (n->flags & ME_EXPR_FLAG_NUMPY_1_1) &&
        arity == 2 && (!strcmp(op,"<<") || !strcmp(op,">>"));
    /* Same-width typed bitwise operations cannot fail. Avoid replaying the
     * interpreter scalar bridge for every XOR in integer hash kernels. */
    bool native_bitwise = integer_operator && !checked_weak && arg0 && arg0->dtype == n->dtype &&
        ((arity == 1 && !strcmp(op,"~")) ||
         (arity == 2 && arg1 && arg1->dtype == n->dtype &&
          (!strcmp(op,"&") || !strcmp(op,"|") || !strcmp(op,"^"))));
    bool native_divmod = integer_operator && !checked_weak && (n->flags & ME_EXPR_FLAG_NUMPY_1_1) &&
        arity == 2 && (!strcmp(op,"//") || !strcmp(op,"%"));
    if (checked_weak) {
        if (!integer_arithmetic && !integer_operator && !checked_math && !checked_conversion && !where) return NULL;
        if (!checked_math && !checked_conversion) { integer_operator = true; integer_arithmetic = false; }
    }
    bool logical = op && ((!strcmp(op,"not") && arity == 1) ||
        ((!strcmp(op,"and") || !strcmp(op,"or")) && arity == 2));
    if (!conversion && !where && !comparison && !arithmetic && !integer_arithmetic &&
        !logical && !predicate && !integer_predicate && !unary_math && !binary_math && !float_operator && !exponent_math && !ternary_math &&
         !integer_operator && !checked_math && !boolean_bitwise && !integer_math && !integer_extrema && !integer_fmod && !native_power) return NULL;
    /* Emit selected operands in their branch, never as eager C call arguments.
     * Every other operation gets sequenced temporaries and an immediate status
     * check, so a failed left operand prevents right-operand participation. */
    if (where || (logical && arity == 2)) {
        char *condition = pj_expr(p,arg0,defined,depth+1,constants,s,next_temp);
        if (!condition) return NULL;
        int id = (*next_temp)++;
        bool is_or = logical && !strcmp(op,"or");
        bool ok = pj_append(s,"%s pj_expr_%d; if (%s(%s)) {\n",type,id,is_or ? "!" : "",condition);
        free(condition);
        if (!ok) return NULL;
        char *selected = pj_expr(p,arg1,defined,depth+1,constants,s,next_temp);
        if (!selected) return NULL;
        ok = pj_append(s,"pj_expr_%d = (%s)(%s); } else {\n",id,type,selected);
        free(selected);
        if (!ok) return NULL;
        if (where) {
            selected = pj_expr(p,n->parameters[2],defined,depth+1,constants,s,next_temp);
            if (!selected) return NULL;
            ok = pj_append(s,"pj_expr_%d = (%s)(%s); }\n",id,type,selected);
            free(selected);
        } else ok = pj_append(s,"pj_expr_%d = %d; }\n",id,is_or ? 1 : 0);
        if (!ok) return NULL;
        snprintf(leaf,sizeof(leaf),"pj_expr_%d",id);
        return strdup(leaf);
    }
    char *args[3] = {0};
    for (int j = 0; j < arity; j++) {
        bool plain = arithmetic && arity == 2 && pj_plain_literal(n->parameters[j],op) &&
            pj_runtime_float(p,n->parameters[1-j],0);
        const me_expr *lit = n->parameters[j];
        if (lit && IS_FUNCTION(lit->type) && !lit->function && ARITY(lit->type) == 1 && pj_float(lit->dtype)) {
            lit = (const me_expr *)lit->parameters[0];
        }
        plain = plain || (comparison && arity == 2 &&
            lit && TYPE_MASK(lit->type) == ME_CONSTANT &&
            pj_runtime_float(p,n->parameters[1-j],0));
        /* Runtime-bound callbacks cannot be folded into compile-time libm
         * answers. Exact nonzero call literals therefore need no barrier. */
        plain = plain || ((predicate || unary_math || binary_math || exponent_math || ternary_math) &&
            pj_plain_literal(n->parameters[j],"+"));
        args[j] = pj_expr_impl(p,n->parameters[j],defined,depth+1,constants,target,next_temp,plain,cse);
        if (!args[j]) {
            for (int k = 0; k < arity; k++) free(args[k]);
            return NULL;
        }
    }
    size_t capacity = 512;
    for (int j = 0; j < arity; j++) capacity += 8*strlen(args[j]);
    char *out = malloc(capacity);
    if (out) {
        if (integer_predicate) {
            if (!strcmp(math,"isfinite")) snprintf(out,capacity,"((_Bool)1)");
            else if (strcmp(math,"signbit") || pj_unsigned(arg0->dtype) || arg0->dtype == ME_BOOL)
                snprintf(out,capacity,"((_Bool)0)");
            else snprintf(out,capacity,"((_Bool)((%s) < 0))",args[0]);
        }
        else if (integer_math) {
            if (!strcmp(math,"imag")) snprintf(out,capacity,"((%s)0)",type);
            else if (n->dtype == ME_BOOL) snprintf(out,capacity,"((_Bool)(%s))",args[0]);
            else if (!strcmp(math,"sign")) {
                if (pj_unsigned(n->dtype)) snprintf(out,capacity,"((%s)((%s) != 0))",type,args[0]);
                else snprintf(out,capacity,"((%s)(((%s) > 0) - ((%s) < 0)))",type,args[0],args[0]);
            }
            else if (!strcmp(math,"square")) snprintf(out,capacity,"pj_%s((uint64_t)(%s)*(uint64_t)(%s))",type,args[0],args[0]);
            else if (!strcmp(math,"fabs") && !pj_unsigned(n->dtype)) snprintf(out,capacity,
                "pj_%s((%s) < 0 ? 0ULL-(uint64_t)(%s) : (uint64_t)(%s))",type,args[0],args[0],args[0]);
            else snprintf(out,capacity,"((%s)(%s))",type,args[0]);
        }
        else if (integer_extrema) {
            snprintf(out,capacity,"((%s)((%s) %s (%s) ? (%s) : (%s)))",type,args[0],
                !strcmp(math,"minimum") || !strcmp(math,"fmin") ? "<" : ">",args[1],args[0],args[1]);
        }
        else if (native_power) {
            int id = (*next_temp)++;
            bool ok = pj_append(target,"uint64_t pj_power_base_%d = (uint64_t)(%s), pj_power_exp_%d = (uint64_t)(%s), pj_power_result_%d = 1;\n",
                id,args[0],id,args[1],id);
            if (!pj_unsigned(n->dtype)) ok = ok && pj_append(target,"if ((%s) < 0) return %d;\n",args[1],ME_DSL_MENUDET_ERR_NEG_INT_POW);
            ok = ok && pj_append(target,"while (pj_power_exp_%d) { if (pj_power_exp_%d & 1) pj_power_result_%d *= pj_power_base_%d;\n"
                "pj_power_exp_%d >>= 1; if (pj_power_exp_%d) pj_power_base_%d *= pj_power_base_%d; }\n",
                id,id,id,id,id,id,id,id);
            if (!ok) { free(out); out = NULL; }
            else snprintf(out,capacity,"pj_%s(pj_power_result_%d)",type,id);
        }
        else if (checked_conversion || checked_math || checked_comparison) {
            if (p->menudet_jit_nchecked == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) { free(out); out = NULL; }
            else {
                int id = p->menudet_jit_nchecked++;
                p->menudet_jit_checked[id] = n;
                char *packed[3] = {0};
                bool ok = true;
                for (int j = 0; j < arity; j++) {
                    const me_expr *arg = n->parameters[j];
                    size_t size = strlen(args[j]) + 64;
                    packed[j] = malloc(size);
                    if (!packed[j]) { ok = false; break; }
                    snprintf(packed[j],size,"%s(%s)",arg->dtype == ME_FLOAT32 ? "pj_pack_f32" :
                        arg->dtype == ME_FLOAT64 ? "pj_pack_f64" : "(uint64_t)",args[j]);
                }
                if (ok) {
                    const char *decode = n->dtype == ME_FLOAT32 ? "pj_unpack_f32" :
                        n->dtype == ME_FLOAT64 ? "pj_unpack_f64" : n->dtype == ME_BOOL ? "(_Bool)" : NULL;
                    char integer_decode[64];
                    if (!decode) { snprintf(integer_decode,sizeof(integer_decode),"pj_%s",type); decode = integer_decode; }
                    snprintf(out,capacity,"%s(((pj_checked)inputs[%d])(inputs[%d],%s,%s,%s,&pj_status))",
                        decode,p->n_inputs+ME_DSL_MENUDET_JIT_CHECKED_OFF,
                        p->n_inputs+ME_DSL_MENUDET_JIT_CHECKED_OFF+1+id,
                        packed[0],arity > 1 ? packed[1] : "0ULL",arity > 2 ? packed[2] : "0ULL");
                } else { free(out); out = NULL; }
                for (int j = 0; j < arity; j++) free(packed[j]);
            }
        }
        else if (boolean_bitwise) {
            if (arity == 1) snprintf(out,capacity,"((_Bool)!(%s))",args[0]);
            else snprintf(out,capacity,"((_Bool)((%s) %s (%s)))",args[0],
                !strcmp(op,"+") ? "|" : !strcmp(op,"*") ? "&" : op,args[1]);
        }
        else if (where) snprintf(out,capacity,"((%s)((%s) ? (%s) : (%s)))",type,args[0],args[1],args[2]);
        else if (int_cast) snprintf(out,capacity,"pj_%s((uint64_t)(%s))",type,args[0]);
        else if (conversion) snprintf(out,capacity,"((%s)(%s))",type,args[0]);
        else if (integer_comparison) {
            /* Mixed signed/unsigned comparisons were routed to the checked
             * bridge above. Same-domain integer C comparisons need no helper. */
            snprintf(out,capacity,"((%s) %s (%s))",args[0],op,args[1]);
        }
        else if (checked_arithmetic) {
            int id = (*next_temp)++;
            const char *left = arity == 1 ? "0ULL" : args[0];
            const char *right = arity == 1 ? args[0] : args[1];
            bool ok = pj_append(target,"uint64_t pj_weak_a_%d = (uint64_t)(%s), pj_weak_b_%d = (uint64_t)(%s);\n",
                id,left,id,right);
            if (!strcmp(op,"*")) {
                ok = ok && pj_append(target,"int64_t pj_weak_x_%d = pj_int64_t(pj_weak_a_%d), pj_weak_y_%d = pj_int64_t(pj_weak_b_%d);\n"
                    "if (pj_weak_x_%d > 0 ? (pj_weak_y_%d > 0 ? pj_weak_x_%d > INT64_MAX/pj_weak_y_%d : "
                    "pj_weak_y_%d < INT64_MIN/pj_weak_x_%d) : (pj_weak_x_%d < 0 && "
                    "(pj_weak_y_%d > 0 ? pj_weak_x_%d < INT64_MIN/pj_weak_y_%d : pj_weak_y_%d < INT64_MAX/pj_weak_x_%d))) return -5;\n",
                    id,id,id,id,id,id,id,id,id,id,id,id,id,id,id,id);
            }
            ok = ok && pj_append(target,"uint64_t pj_weak_r_%d = pj_weak_a_%d %s pj_weak_b_%d;\n",id,id,op,id);
            if (strcmp(op,"*")) {
                ok = ok && pj_append(target,!strcmp(op,"+") ?
                    "if ((~(pj_weak_a_%d ^ pj_weak_b_%d) & (pj_weak_a_%d ^ pj_weak_r_%d)) >> 63) return -5;\n" :
                    "if (((pj_weak_a_%d ^ pj_weak_b_%d) & (pj_weak_a_%d ^ pj_weak_r_%d)) >> 63) return -5;\n",
                    id,id,id,id);
            }
            if (!ok) { free(out); out = NULL; }
            else snprintf(out,capacity,"pj_int64_t(pj_weak_r_%d)",id);
        }
        else if (predicate) {
            if (p->menudet_jit_npreds == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) { free(out); out = NULL; }
            else {
                int id = p->menudet_jit_npreds++;
                p->menudet_jit_preds[id] = n;
                p->menudet_jit_pred_fn[id] = dsl_menudet_resolve_predicate(n);
                if (p->menudet_jit_pred_fn[id]) snprintf(out,capacity,"((_Bool)(((%s)inputs[%d])((%s)(%s))))",
                    arg0->dtype == ME_FLOAT32 ? "pj_predf" : "pj_predd",
                    p->n_inputs+ME_DSL_MENUDET_JIT_PRED_FN_OFF+id,pj_type(arg0->dtype),args[0]);
                else snprintf(out,capacity,"((_Bool)(((pj_pred)inputs[%d])(inputs[%d],(double)(%s))))",
                    p->n_inputs+ME_DSL_MENUDET_JIT_PRED_OFF,
                    p->n_inputs+ME_DSL_MENUDET_JIT_PRED_OFF+1+id,args[0]);
            }
        }
        else if (exponent_math) {
            if (p->menudet_jit_nmath2 == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) { free(out); out = NULL; }
            else {
                int id = p->menudet_jit_nmath2++, exponent = (*next_temp)++;
                p->menudet_jit_math2[id] = n;
                p->menudet_jit_math2_fn[id] = dsl_menudet_resolve_binary_math(n);
                if (!p->menudet_jit_math2_fn[id] || !pj_append(target,
                    "int64_t pj_exponent_%d = (int64_t)(%s); if (pj_exponent_%d < INT_MIN || pj_exponent_%d > INT_MAX) return -5;\n",
                    exponent,args[1],exponent,exponent)) { free(out); out = NULL; }
                else snprintf(out,capacity,"((%s)(((%s)inputs[%d])((%s)(%s),(int)pj_exponent_%d)))",
                    type,n->dtype == ME_FLOAT32 ? "pj_ldexpf" : "pj_ldexpd",
                    p->n_inputs+ME_DSL_MENUDET_JIT_MATH2_FN_OFF+id,type,args[0],exponent);
            }
        }
        else if (ternary_math) {
            if (p->menudet_jit_nmath3 == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) { free(out); out = NULL; }
            else {
                int id = p->menudet_jit_nmath3++;
                p->menudet_jit_math3[id] = n;
                p->menudet_jit_math3_fn[id] = dsl_menudet_resolve_ternary_math(n);
                if (!p->menudet_jit_math3_fn[id]) { free(out); out = NULL; }
                else snprintf(out,capacity,"((%s)(((%s)inputs[%d])((%s)(%s),(%s)(%s),(%s)(%s))))",
                    type,n->dtype == ME_FLOAT32 ? "pj_libm3f" : "pj_libm3",
                    p->n_inputs+ME_DSL_MENUDET_JIT_MATH3_FN_OFF+id,type,args[0],type,args[1],type,args[2]);
            }
        }
        else if (unary_math) {
            if (p->menudet_jit_nmath == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) { free(out); out = NULL; }
            else {
                int id = p->menudet_jit_nmath++;
                p->menudet_jit_math[id] = n;
                p->menudet_jit_math_fn[id] = dsl_menudet_resolve_unary_math(n);
                const char *direct_fn = p->menudet_jit_math_fn[id] ?
                    pj_direct_libm_unary_name(math, n->dtype) : NULL;
                if (direct_fn) {
                    snprintf(out, capacity, "((%s)(%s((%s)(%s))))",
                        type, direct_fn, type, args[0]);
                } else if (p->menudet_jit_math_fn[id]) {
                    snprintf(out,capacity,"((%s)(((%s)inputs[%d])((%s)(%s))))",
                        type,n->dtype == ME_FLOAT32 ? "pj_libmf" : "pj_libm",
                        p->n_inputs+ME_DSL_MENUDET_JIT_MATH1_FN_OFF+id,type,args[0]);
                } else {
                    snprintf(out,capacity,"((%s)(((pj_math)inputs[%d])(inputs[%d],(double)(%s))))",
                        type,p->n_inputs+ME_DSL_MENUDET_JIT_MATH1_OFF,
                        p->n_inputs+ME_DSL_MENUDET_JIT_MATH1_OFF+1+id,args[0]);
                }
            }
        }
        else if (constant_power) {
            int id=(*next_temp)++;
            uint64_t exponent=(uint64_t)(power_exponent < 0 ? -power_exponent : power_exponent);
            bool negative=power_exponent < 0;
            bool ok=pj_append(target,"%s pj_power_base_%d = (%s)(%s);\n%s pj_power_result_%d = (%s)1;\n",
                type,id,type,args[0],type,id,type);
            /* A zero exponent must not erase evaluation/status of a compound
             * base under the targeted policy (global fast mode is separate). */
            if (!exponent && p->fp_mode != ME_DSL_FP_FAST) ok=ok && pj_append(target,
                "volatile %s pj_power_observed_%d = pj_power_base_%d; (void)pj_power_observed_%d;\n",
                type,id,id,id);
            /* Invert first for negative powers: forming x^abs(n) first can
             * overflow even when the reciprocal result is representable. */
            if (negative && exponent) ok=ok && pj_append(target,
                "pj_power_base_%d = (%s)1 / pj_power_base_%d;\n",id,type,id);
            bool first=true;
            while (exponent && ok) {
                if (exponent & 1) {
                    ok=pj_append(target,first ? "pj_power_result_%d = pj_power_base_%d;\n" :
                        "pj_power_result_%d *= pj_power_base_%d;\n",id,id);
                    first=false;
                }
                exponent >>= 1;
                if (exponent) ok=ok && pj_append(target,"pj_power_base_%d *= pj_power_base_%d;\n",id,id);
            }
            if (ok) snprintf(out,capacity,"pj_power_result_%d",id);
            else { free(out); out=NULL; }
        }
        else if (binary_math || float_operator) {
            if (p->menudet_jit_nmath2 == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) { free(out); out = NULL; }
            else {
                int id = p->menudet_jit_nmath2++;
                p->menudet_jit_math2[id] = n;
                p->menudet_jit_math2_fn[id] = dsl_menudet_resolve_binary_math(n);
                bool power = op && !strcmp(op, "**");
                const char *direct_fn2 = p->menudet_jit_math2_fn[id] ?
                    pj_direct_libm_binary_name(math ? math : (power ? "pow" : NULL), n->dtype) : NULL;
                bool is_minmax = math && p->menudet_jit_math2_fn[id] &&
                    (!strcmp(math, "minimum") || !strcmp(math, "maximum") ||
                     !strcmp(math, "fmin") || !strcmp(math, "fmax"));
                if (direct_fn2) {
                    snprintf(out, capacity, "((%s)(%s((%s)(%s),(%s)(%s))))",
                        type, direct_fn2, type, args[0], type, args[1]);
                } else if (is_minmax) {
                    bool is_min = !strcmp(math, "minimum") || !strcmp(math, "fmin");
                    int temporary = (*next_temp)++;
                    bool ok;
                    if (n->dtype == ME_FLOAT32) {
                        ok = pj_append(target,
                            "union { float f; uint32_t u; } pj_mm_a_%d, pj_mm_b_%d, pj_mm_r_%d;\n"
                            "pj_mm_a_%d.f = (float)(%s); pj_mm_b_%d.f = (float)(%s);\n"
                            "if ((pj_mm_a_%d.u & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000) || "
                            "(pj_mm_b_%d.u & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000))\n"
                            "pj_mm_r_%d.f = ((pj_libm2f)inputs[%d])(pj_mm_a_%d.f, pj_mm_b_%d.f);\n"
                            "else if (((pj_mm_a_%d.u | pj_mm_b_%d.u) & UINT32_C(0x7fffffff)) == 0)\n"
                            "pj_mm_r_%d.u = pj_mm_a_%d.u %s pj_mm_b_%d.u;\n"
                            "else pj_mm_r_%d.f = pj_mm_a_%d.f %s pj_mm_b_%d.f ? pj_mm_a_%d.f : pj_mm_b_%d.f;\n",
                            temporary, temporary, temporary,
                            temporary, args[0], temporary, args[1],
                            temporary, temporary,
                            temporary, p->n_inputs + ME_DSL_MENUDET_JIT_MATH2_FN_OFF + id, temporary, temporary,
                            temporary, temporary,
                            temporary, temporary, is_min ? "|" : "&", temporary,
                            temporary, temporary, is_min ? "<" : ">", temporary, temporary, temporary);
                    } else {
                        ok = pj_append(target,
                            "union { double f; uint64_t u; } pj_mm_a_%d, pj_mm_b_%d, pj_mm_r_%d;\n"
                            "pj_mm_a_%d.f = (double)(%s); pj_mm_b_%d.f = (double)(%s);\n"
                            "if ((pj_mm_a_%d.u & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000) || "
                            "(pj_mm_b_%d.u & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000))\n"
                            "pj_mm_r_%d.f = ((pj_libm2)inputs[%d])(pj_mm_a_%d.f, pj_mm_b_%d.f);\n"
                            "else if (((pj_mm_a_%d.u | pj_mm_b_%d.u) & UINT64_C(0x7fffffffffffffff)) == 0)\n"
                            "pj_mm_r_%d.u = pj_mm_a_%d.u %s pj_mm_b_%d.u;\n"
                            "else pj_mm_r_%d.f = pj_mm_a_%d.f %s pj_mm_b_%d.f ? pj_mm_a_%d.f : pj_mm_b_%d.f;\n",
                            temporary, temporary, temporary,
                            temporary, args[0], temporary, args[1],
                            temporary, temporary,
                            temporary, p->n_inputs + ME_DSL_MENUDET_JIT_MATH2_FN_OFF + id, temporary, temporary,
                            temporary, temporary,
                            temporary, temporary, is_min ? "|" : "&", temporary,
                            temporary, temporary, is_min ? "<" : ">", temporary, temporary, temporary);
                    }
                    if (!ok) {
                        free(out);
                        out = NULL;
                    } else {
                        snprintf(out, capacity, "pj_mm_r_%d.f", temporary);
                    }
                } else if (p->menudet_jit_math2_fn[id]) {
                    snprintf(out,capacity,"((%s)(((%s)inputs[%d])((%s)(%s),(%s)(%s))))",
                        type,n->dtype == ME_FLOAT32 ? "pj_libm2f" : "pj_libm2",
                        p->n_inputs+ME_DSL_MENUDET_JIT_MATH2_FN_OFF+id,type,args[0],type,args[1]);
                } else {
                    snprintf(out,capacity,"((%s)(((pj_math2)inputs[%d])(inputs[%d],(double)(%s),(double)(%s))))",
                        type,p->n_inputs+ME_DSL_MENUDET_JIT_MATH2_OFF,
                        p->n_inputs+ME_DSL_MENUDET_JIT_MATH2_OFF+1+id,args[0],args[1]);
                }
            }
        }
        else if (native_bitwise) {
            if (arity == 1) snprintf(out,capacity,"pj_%s(~(uint64_t)(%s))",type,args[0]);
            else snprintf(out,capacity,"pj_%s((uint64_t)(%s) %s (uint64_t)(%s))",type,args[0],op,args[1]);
        }
        else if (native_shift) {
            int bits = (int)(dtype_size(n->dtype)*8);
            bool right = !strcmp(op,">>");
            if (pj_unsigned(n->dtype)) {
                snprintf(out,capacity,"pj_%s((uint64_t)(%s) >= %d ? 0ULL : ((uint64_t)(%s) %s (uint64_t)(%s)))",
                    type,args[1],bits,args[0],op,args[1]);
            } else if (!right) {
                snprintf(out,capacity,"pj_%s((uint64_t)(%s) >= %d ? 0ULL : ((uint64_t)(%s) << (uint64_t)(%s)))",
                    type,args[1],bits,args[0],args[1]);
            } else {
                snprintf(out,capacity,"pj_%s((uint64_t)(%s) >= %d ? ((%s) < 0 ? UINT64_MAX : 0ULL) : "
                    "((%s) < 0 ? ~((~(uint64_t)(%s)) >> (uint64_t)(%s)) : (uint64_t)(%s) >> (uint64_t)(%s)))",
                    type,args[1],bits,args[0],args[0],args[0],args[1],args[0],args[1]);
            }
        }
        else if (native_divmod || integer_fmod) {
            int id = (*next_temp)++;
            bool modulo = integer_fmod || !strcmp(op,"%");
            bool ok;
            if (pj_unsigned(n->dtype)) {
                ok = pj_append(target,"uint64_t pj_div_left_%d = (uint64_t)(%s), pj_div_right_%d = (uint64_t)(%s);\n"
                    "uint64_t pj_div_bits_%d = pj_div_right_%d ? pj_div_left_%d %s pj_div_right_%d : 0ULL;\n",
                    id,args[0],id,args[1],id,id,id,modulo ? "%" : "/",id);
            } else {
                int bits = (int)(dtype_size(n->dtype)*8);
                char overflow[64];
                if (modulo) strcpy(overflow,"0ULL");
                else snprintf(overflow,sizeof(overflow),"(uint64_t)pj_div_left_%d",id);
                ok = pj_append(target,"int64_t pj_div_left_%d = (int64_t)(%s), pj_div_right_%d = (int64_t)(%s);\n"
                    "uint64_t pj_div_bits_%d = 0;\n",id,args[0],id,args[1],id);
                ok = ok && pj_append(target,
                    "if (pj_div_right_%d) { if ((uint64_t)pj_div_left_%d == (UINT64_MAX << %d) && pj_div_right_%d == -1) "
                    "pj_div_bits_%d = %s; else {\n",id,id,bits-1,id,id,overflow);
                ok = ok && pj_append(target,
                    "int64_t pj_div_q_%d = pj_div_left_%d / pj_div_right_%d;\n"
                    "int64_t pj_div_r_%d = pj_div_left_%d %% pj_div_right_%d;\n",id,id,id,id,id,id);
                if (!integer_fmod) ok = ok && pj_append(target,
                    "if (pj_div_r_%d && ((pj_div_left_%d < 0) != (pj_div_right_%d < 0))) "
                    "{ pj_div_q_%d--; pj_div_r_%d += pj_div_right_%d; }\n",id,id,id,id,id,id);
                ok = ok && pj_append(target,"pj_div_bits_%d = (uint64_t)pj_div_%s_%d; } }\n",id,modulo ? "r" : "q",id);
            }
            if (!ok) { free(out); out = NULL; }
            else snprintf(out,capacity,"pj_%s(pj_div_bits_%d)",type,id);
        }
        else if (integer_operator) {
            if (p->menudet_jit_niops == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) { free(out); out = NULL; }
            else {
                int id = p->menudet_jit_niops++;
                p->menudet_jit_iops[id] = n;
                snprintf(out,capacity,"pj_%s((uint64_t)(((pj_iop)inputs[%d])(inputs[%d],(uint64_t)(%s),(uint64_t)(%s),&pj_status)))",
                    type,p->n_inputs+ME_DSL_MENUDET_JIT_IOP_OFF,
                    p->n_inputs+ME_DSL_MENUDET_JIT_IOP_OFF+1+id,args[0],arity > 1 ? args[1] : "0ULL");
            }
        }
        else if (integer_arithmetic) {
            const char *carrier = pj_arithmetic_carrier(n->dtype);
            if (arity == 1) snprintf(out,capacity,"pj_%s((%s)0-(%s)(%s))",
                type,carrier,carrier,args[0]);
            else snprintf(out,capacity,"pj_%s((%s)(%s) %s (%s)(%s))",
                type,carrier,args[0],op,carrier,args[1]);
        }
        else if (comparison_bridge) {
            if (p->menudet_jit_ncomparisons == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) { free(out); out = NULL; }
            else {
                int id = p->menudet_jit_ncomparisons++;
                p->menudet_jit_comparisons[id] = n;
                int temporary = (*next_temp)++;
                bool is_f32 = (arg0->dtype == ME_FLOAT32 && arg1->dtype == ME_FLOAT32);
                bool lit0 = pj_finite_literal(arg0);
                bool lit1 = pj_finite_literal(arg1);
                bool ok = true;
                if (is_f32) {
                    if (!lit0) ok = ok && pj_append(target,"union { float f; uint32_t u; } pj_cmp_a_%d;\npj_cmp_a_%d.f = (float)(%s);\n",temporary,temporary,args[0]);
                    if (!lit1) ok = ok && pj_append(target,"union { float f; uint32_t u; } pj_cmp_b_%d;\npj_cmp_b_%d.f = (float)(%s);\n",temporary,temporary,args[1]);
                    ok = ok && pj_append(target,"_Bool pj_cmp_result_%d;\n",temporary);
                    char a_val[64], b_val[64];
                    if (lit0) snprintf(a_val,sizeof(a_val),"(%s)",args[0]);
                    else snprintf(a_val,sizeof(a_val),"pj_cmp_a_%d.f",temporary);
                    if (lit1) snprintf(b_val,sizeof(b_val),"(%s)",args[1]);
                    else snprintf(b_val,sizeof(b_val),"pj_cmp_b_%d.f",temporary);
                    if (lit0 && lit1) {
                        ok = ok && pj_append(target,"pj_cmp_result_%d = %s %s %s;\n",temporary,a_val,op,b_val);
                    } else if (lit0) {
                        ok = ok && pj_append(target,
                            "if ((pj_cmp_b_%d.u & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000))\n"
                            "pj_cmp_result_%d = ((pj_cmp)inputs[%d])(inputs[%d],(double)%s,(double)%s);\n"
                            "else pj_cmp_result_%d = %s %s %s;\n",
                            temporary,temporary,p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF,
                            p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF+1+id,a_val,b_val,
                            temporary,a_val,op,b_val);
                    } else if (lit1) {
                        ok = ok && pj_append(target,
                            "if ((pj_cmp_a_%d.u & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000))\n"
                            "pj_cmp_result_%d = ((pj_cmp)inputs[%d])(inputs[%d],(double)%s,(double)%s);\n"
                            "else pj_cmp_result_%d = %s %s %s;\n",
                            temporary,temporary,p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF,
                            p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF+1+id,a_val,b_val,
                            temporary,a_val,op,b_val);
                    } else {
                        ok = ok && pj_append(target,
                            "if ((pj_cmp_a_%d.u & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000) || "
                            "(pj_cmp_b_%d.u & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000))\n"
                            "pj_cmp_result_%d = ((pj_cmp)inputs[%d])(inputs[%d],(double)%s,(double)%s);\n"
                            "else pj_cmp_result_%d = %s %s %s;\n",
                            temporary,temporary,temporary,p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF,
                            p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF+1+id,a_val,b_val,
                            temporary,a_val,op,b_val);
                    }
                } else {
                    if (!lit0) ok = ok && pj_append(target,"union { double f; uint64_t u; } pj_cmp_a_%d;\npj_cmp_a_%d.f = (double)(%s);\n",temporary,temporary,args[0]);
                    if (!lit1) ok = ok && pj_append(target,"union { double f; uint64_t u; } pj_cmp_b_%d;\npj_cmp_b_%d.f = (double)(%s);\n",temporary,temporary,args[1]);
                    ok = ok && pj_append(target,"_Bool pj_cmp_result_%d;\n",temporary);
                    char a_val[64], b_val[64];
                    if (lit0) snprintf(a_val,sizeof(a_val),"(%s)",args[0]);
                    else snprintf(a_val,sizeof(a_val),"pj_cmp_a_%d.f",temporary);
                    if (lit1) snprintf(b_val,sizeof(b_val),"(%s)",args[1]);
                    else snprintf(b_val,sizeof(b_val),"pj_cmp_b_%d.f",temporary);
                    if (lit0 && lit1) {
                        ok = ok && pj_append(target,"pj_cmp_result_%d = %s %s %s;\n",temporary,a_val,op,b_val);
                    } else if (lit0) {
                        ok = ok && pj_append(target,
                            "if ((pj_cmp_b_%d.u & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000))\n"
                            "pj_cmp_result_%d = ((pj_cmp)inputs[%d])(inputs[%d],%s,%s);\n"
                            "else pj_cmp_result_%d = %s %s %s;\n",
                            temporary,temporary,p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF,
                            p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF+1+id,a_val,b_val,
                            temporary,a_val,op,b_val);
                    } else if (lit1) {
                        ok = ok && pj_append(target,
                            "if ((pj_cmp_a_%d.u & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000))\n"
                            "pj_cmp_result_%d = ((pj_cmp)inputs[%d])(inputs[%d],%s,%s);\n"
                            "else pj_cmp_result_%d = %s %s %s;\n",
                            temporary,temporary,p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF,
                            p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF+1+id,a_val,b_val,
                            temporary,a_val,op,b_val);
                    } else {
                        ok = ok && pj_append(target,
                            "if ((pj_cmp_a_%d.u & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000) || "
                            "(pj_cmp_b_%d.u & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000))\n"
                            "pj_cmp_result_%d = ((pj_cmp)inputs[%d])(inputs[%d],%s,%s);\n"
                            "else pj_cmp_result_%d = %s %s %s;\n",
                            temporary,temporary,temporary,p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF,
                            p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF+1+id,a_val,b_val,
                            temporary,a_val,op,b_val);
                    }
                }
                if (!ok) { free(out); out = NULL; }
                else snprintf(out,capacity,"pj_cmp_result_%d",temporary);
            }
        }
        else if (arity == 1) snprintf(out,capacity,"((%s)(%s(%s)))",type,logical ? "!" : "-",args[0]);
        else snprintf(out,capacity,"((%s)((%s) %s (%s)))",type,args[0],
            logical ? (!strcmp(op,"and") ? "&&" : "||") : op,args[1]);
    }
    for (int j = 0; j < arity; j++) free(args[j]);
    if (!out) return NULL;
#ifdef __EMSCRIPTEN__
    if (!cse_slot || cse_slot->uses <= 1) {
        return out;
    }
#endif
    int id = (*next_temp)++;
    bool ok = pj_append(target,"%s pj_expr_%d = %s; PJ_STATUS_CHECK();\n",type,id,out);
    free(out);
    if (!ok) return NULL;
    snprintf(leaf,sizeof(leaf),"pj_expr_%d",id);
    if (cse_slot) {
        snprintf(cse_slot->value,sizeof(cse_slot->value),"pj_expr_%d",id);
    }
    else if (cse_eligible && cse->count < (int)(sizeof(cse->entries)/sizeof(cse->entries[0]))) {
        pj_cse_entry *entry = &cse->entries[cse->count++];
        entry->node = n; entry->hash = cse_hash; entry->uses = 1;
        snprintf(entry->value,sizeof(entry->value),"pj_expr_%d",id);
    }
    return strdup(leaf);
}

static bool pj_append(pj_text *s, const char *format, ...) {
    va_list ap;
    va_start(ap, format);
    va_list copy;
    va_copy(copy, ap);
    int needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0 || s->used + (size_t)needed > 1048576) {
        va_end(ap);
        return false;
    }
    size_t capacity = s->used + (size_t)needed + 1;
    if (capacity > s->capacity) {
        char *next = realloc(s->text, capacity);
        if (!next) {
            va_end(ap);
            return false;
        }
        s->text = next;
        s->capacity = capacity;
    }
    vsnprintf(s->text+s->used, s->capacity-s->used, format, ap);
    va_end(ap);
    s->used += (size_t)needed;
    return true;
}

/* Lane-local statements preserve assignment rounding and observable exceptions.
 * Definite assignment is checked again here; unsupported flow remains interpreted. */
typedef struct {
    int *next_label;
    int *next_temp;
    int loop_label;
} pj_flow;

/* Only paths reaching the join constrain definite assignment. Loops may execute
 * zero times; their exits never establish definitions after the loop. */
static bool pj_loop_readonly(const me_dsl_compiled_program *p, const me_dsl_compiled_block *block,
    int index, int depth) {
    if (depth > 64) return false;
    for (int i=0; i<block->nstmts; i++) {
        const me_dsl_compiled_stmt *s=block->stmts[i];
        if (s->kind == ME_DSL_STMT_ASSIGN && p->local_var_indices[s->as.assign.local_slot] == index) return false;
        if (s->kind == ME_DSL_STMT_IF) {
            if (!pj_loop_readonly(p,&s->as.if_stmt.then_block,index,depth+1) ||
                !pj_loop_readonly(p,&s->as.if_stmt.else_block,index,depth+1)) return false;
            for (int j=0; j<s->as.if_stmt.n_elifs; j++) {
                if (!pj_loop_readonly(p,&s->as.if_stmt.elif_branches[j].block,index,depth+1)) return false;
            }
        } else if (s->kind == ME_DSL_STMT_FOR) {
            if (p->local_var_indices[s->as.for_loop.loop_var_slot] == index ||
                !pj_loop_readonly(p,&s->as.for_loop.body,index,depth+1)) return false;
        } else if (s->kind == ME_DSL_STMT_WHILE || s->kind == ME_DSL_STMT_BREAK ||
            s->kind == ME_DSL_STMT_CONTINUE) return false;
    }
    return true;
}

static bool pj_falls_through(const me_dsl_compiled_block *block, int depth) {
    if (depth > 64) return true;
    for (int i = 0; i < block->nstmts; i++) {
        const me_dsl_compiled_stmt *stmt = block->stmts[i];
        if (stmt->kind == ME_DSL_STMT_RETURN) return false;
        if ((stmt->kind == ME_DSL_STMT_BREAK || stmt->kind == ME_DSL_STMT_CONTINUE) &&
            !stmt->as.flow.cond.expr) return false;
        if (stmt->kind == ME_DSL_STMT_IF && stmt->as.if_stmt.has_else) {
            bool live = pj_falls_through(&stmt->as.if_stmt.then_block,depth+1) ||
                pj_falls_through(&stmt->as.if_stmt.else_block,depth+1);
            for (int j = 0; j < stmt->as.if_stmt.n_elifs; j++) {
                live |= pj_falls_through(&stmt->as.if_stmt.elif_branches[j].block,depth+1);
            }
            if (!live) return false;
        }
    }
    return true;
}

static bool pj_expr_uses_var(const me_expr *n, int var_index, int depth) {
    if (!n || depth > 128) return true;
    if (TYPE_MASK(n->type) == ME_VARIABLE) {
        return n->bound == synthetic_var_addresses + var_index;
    }
    if (!IS_FUNCTION(n->type)) return false;
    int arity = ARITY(n->type);
    for (int i = 0; i < arity && i < 3; i++) {
        if (pj_expr_uses_var((const me_expr *)n->parameters[i], var_index, depth + 1)) return true;
    }
    return false;
}

/* A terminal same-width modular operation can store its unsigned bit pattern
 * directly. Corresponding signed/unsigned types may alias in C99. This avoids
 * per-lane representation temporaries with non-inlining compilers such as TCC;
 * checked conversions, computed operands and uniform captures use normal lowering. */
static int pj_direct_integer_return(const me_dsl_compiled_program *p, const me_expr *n,
                                    const bool *defined, const pj_constants *constants, pj_text *s) {
    if (!n || !pj_integer(n->dtype) || n->dtype != p->output_dtype) return 0;
    pj_text integer = {0};
    if (!pj_integer_tree(p,n,defined,constants,n->dtype,&integer,0)) { free(integer.text); return 0; }
    const char *type = pj_unsigned_type(n->dtype);
    bool ok = pj_append(s,"((%s *)output)[i] = (%s)(%s); goto pj_lane_done;\n",type,type,integer.text);
    free(integer.text);
    return ok ? 1 : -1;
}

static bool pj_block(me_dsl_compiled_program *p, const me_dsl_compiled_block *block,
                     bool *defined, pj_text *s, int depth, const pj_constants *constants,
                     pj_flow flow) {
    if (depth > 64) return false;
    for (int i = 0; i < block->nstmts; i++) {
        const me_dsl_compiled_stmt *stmt = block->stmts[i];
        if (stmt->kind == ME_DSL_STMT_ASSIGN || stmt->kind == ME_DSL_STMT_RETURN) {
            bool assignment = stmt->kind == ME_DSL_STMT_ASSIGN;
            const me_expr *node = assignment ? stmt->as.assign.value.expr : stmt->as.return_stmt.expr.expr;
            if (!assignment && !(constants && constants->scalar_phase)) {
                int direct = pj_direct_integer_return(p,node,defined,constants,s);
                if (direct) return direct > 0;
            }
            if (assignment && constants && constants->scalar_phase) {
                int index = p->local_var_indices[stmt->as.assign.local_slot];
                if (!p->vars.uniform[index]) {
                    /* Materialize whole-participation array assignments in
                     * statement order. Branch/loop-local arrays need per-lane
                     * initialization tracking and deliberately retain fallback. */
                    if (depth || node->dtype != p->vars.dtypes[index]) return false;
                    pj_constants mapped = *constants;
                    mapped.scalar_phase = false;
                    if (!pj_append(s,"for (int64_t i=0; i<count; i++) { if (mask && !mask[i]) continue;\n%s",
                        constants->nd_preamble ? constants->nd_preamble : "")) return false;
                    char *lane = pj_expr(p,node,defined,0,&mapped,s,flow.next_temp);
                    if (!lane) return false;
                    bool ok = pj_append(s,"local_%d[i] = %s; PJ_STATUS_CHECK();\n}\n",index,lane);
                    free(lane);
                    if (!ok) return false;
                    defined[index] = true;
                    continue;
                }
            }
            char *value = pj_expr(p,node,defined,0,constants,s,flow.next_temp);
            if (!value) {
                dsl_tracef("menudet jit ineligible: expression lowering failed dtype=%d",(int)node->dtype);
                return false;
            }
            bool ok;
            if (assignment) {
                int index = p->local_var_indices[stmt->as.assign.local_slot];
                me_dtype ldt = p->vars.dtypes[index];
                ok = node->dtype == ldt &&
                    pj_append(s,"local_%d = %s; PJ_STATUS_CHECK();\n",index,value);
                if (ok && pj_float(ldt) && p->compiler != ME_DSL_COMPILER_LIBTCC) {
                    ok = pj_append(s,"{ volatile %s pj_fp_obs = local_%d; (void)pj_fp_obs; }\n",
                                   pj_type(ldt), index);
                }
                defined[index] = true;
            }
            else if (constants && constants->scalar_phase) {
                ok = pj_append(s,"((%s *)output)[0] = %s; PJ_STATUS_CHECK(); return 0;\n",
                    pj_type(p->output_dtype),value);
            } else {
                ok = pj_append(s,"((%s *)output)[i] = %s; PJ_STATUS_CHECK(); goto pj_lane_done;\n",
                    pj_type(p->output_dtype),value);
            }
            free(value);
            if (!ok) return false;
            if (!assignment) return true;
        }
        else if (stmt->kind == ME_DSL_STMT_IF) {
            int64_t condition;
            if (!stmt->as.if_stmt.n_elifs && pj_loop_integer(p,stmt->as.if_stmt.cond.expr,constants,&condition,0)) {
                const me_dsl_compiled_block *selected=condition ? &stmt->as.if_stmt.then_block : &stmt->as.if_stmt.else_block;
                if (!pj_block(p,selected,defined,s,depth+1,constants,flow)) return false;
                if (!pj_falls_through(selected,depth+1)) return true;
                continue;
            }
            bool merged[ME_MAX_VARS], branch[ME_MAX_VARS];
            memcpy(merged,defined,sizeof(merged));
            int alternatives = 1 + stmt->as.if_stmt.n_elifs;
            bool live = false;
            for (int j = 0; j <= alternatives; j++) {
                const me_dsl_compiled_block *body;
                if (j < alternatives) {
                    const me_expr *cond = j == 0 ? stmt->as.if_stmt.cond.expr :
                        stmt->as.if_stmt.elif_branches[j-1].cond.expr;
                    /* Nest else branches so condition preludes execute only
                     * after preceding conditions are false. */
                    if (j && !pj_append(s,"else {\n")) return false;
                    char *value = pj_expr(p,cond,defined,0,constants,s,flow.next_temp);
                    if (!value) return false;
                    /* Test status after evaluating the condition, before either
                     * branch participates. Keep else-if chains syntactically intact. */
                    bool ok = pj_append(s,"if (%s) { PJ_STATUS_CHECK();\n",value);
                    free(value);
                    if (!ok) return false;
                    body = j == 0 ? &stmt->as.if_stmt.then_block : &stmt->as.if_stmt.elif_branches[j-1].block;
                }
                else {
                    if (!pj_append(s,"else { PJ_STATUS_CHECK();\n")) return false;
                    body = &stmt->as.if_stmt.else_block;
                }
                memcpy(branch,defined,sizeof(branch));
                if (!pj_block(p,body,branch,s,depth+1,constants,flow) || !pj_append(s,"}\n")) return false;
                if (pj_falls_through(body,depth+1)) {
                    if (!live) memcpy(merged,branch,sizeof(merged));
                    else for (int k = 0; k < p->vars.count; k++) merged[k] &= branch[k];
                    live = true;
                }
            }
            for (int j = 1; j < alternatives; j++) if (!pj_append(s,"}\n")) return false;
            memcpy(defined,merged,sizeof(merged));
            if (!live) return true;
        }
        else if (stmt->kind == ME_DSL_STMT_FOR) {
            const me_expr *nodes[] = {stmt->as.for_loop.start.expr,
                stmt->as.for_loop.stop.expr, stmt->as.for_loop.step.expr};
            int index = p->local_var_indices[stmt->as.for_loop.loop_var_slot];
            uint64_t ubounds[3] = {0};
            if (p->vars.dtypes[index] == ME_INT64 &&
                nodes[0] && pj_integral(nodes[0]->dtype) && !pj_unsigned(nodes[0]->dtype) &&
                nodes[1] && pj_integral(nodes[1]->dtype) && !pj_unsigned(nodes[1]->dtype) &&
                nodes[2] && pj_integral(nodes[2]->dtype) && !pj_unsigned(nodes[2]->dtype) &&
                pj_literal_integer_bits(nodes[0],ME_INT64,&ubounds[0]) &&
                pj_literal_integer_bits(nodes[1],ME_INT64,&ubounds[1]) &&
                pj_literal_integer_bits(nodes[2],ME_INT64,&ubounds[2])) {
                int64_t cstart = (int64_t)ubounds[0], cstop = (int64_t)ubounds[1], cstep = (int64_t)ubounds[2];
                if (cstep != 0) {
                    int trips = 0;
                    int64_t iter = cstart, last_iter = cstart;
                    while (cstep > 0 ? iter < cstop : iter > cstop) {
                        last_iter = iter;
                        trips++;
                        if (trips > 64) break;
                        if (cstep > 0 ? iter > INT64_MAX - cstep : iter < INT64_MIN - cstep) break;
                        iter += cstep;
                    }
                    if (trips == 0) continue;
                    bool simple_assignment=stmt->as.for_loop.body.nstmts == 1 &&
                        stmt->as.for_loop.body.stmts[0]->kind == ME_DSL_STMT_ASSIGN &&
                        !pj_expr_uses_var(stmt->as.for_loop.body.stmts[0]->as.assign.value.expr,index,0);
                    if (!simple_assignment && trips <= 16 && cstart >= -1000000 && cstart <= 1000000 &&
                        cstop >= -1000000 && cstop <= 1000000 && cstep >= -1000000 && cstep <= 1000000 &&
                        constants && !constants->scalar_phase && constants->unroll_budget &&
                        *constants->unroll_budget >= trips && pj_loop_readonly(p,&stmt->as.for_loop.body,index,0)) {
                        int64_t values[ME_MAX_VARS]={0}; bool known[ME_MAX_VARS]={0};
                        if (constants->loop_known) {
                            memcpy(values,constants->loop_values,sizeof(values));
                            memcpy(known,constants->loop_known,sizeof(known));
                        }
                        pj_constants iteration=*constants;
                        iteration.loop_values=values; iteration.loop_known=known;
                        known[index]=true;
                        for (int t=0; t<trips; t++) {
                            --*constants->unroll_budget;
                            values[index]=cstart+t*cstep;
                            if (!pj_append(s,"local_%d = %lldLL;\n",index,(long long)values[index])) return false;
                            defined[index]=true;
                            if (!pj_block(p,&stmt->as.for_loop.body,defined,s,depth+1,&iteration,flow)) return false;
                        }
                        continue;
                    }
                    if (trips <= 64 && !(constants && constants->scalar_phase) &&
                        stmt->as.for_loop.body.nstmts == 1 &&
                        stmt->as.for_loop.body.stmts[0] &&
                        stmt->as.for_loop.body.stmts[0]->kind == ME_DSL_STMT_ASSIGN) {
                        const me_dsl_compiled_stmt *only = stmt->as.for_loop.body.stmts[0];
                        int target_idx = p->local_var_indices[only->as.assign.local_slot];
                        const me_expr *rhs = only->as.assign.value.expr;
                        const char *op = rhs && IS_FUNCTION(rhs->type) && ARITY(rhs->type) == 2 ?
                            me_menudet_operator(rhs) : NULL;
                        if (target_idx >= 0 && target_idx < p->vars.count &&
                            target_idx != index && defined[target_idx] &&
                            !(p->output_is_scalar && !p->vars.uniform[target_idx]) &&
                            rhs && pj_float(rhs->dtype) && rhs->dtype == p->vars.dtypes[target_idx] &&
                            op && (!strcmp(op,"+") || !strcmp(op,"-") || !strcmp(op,"*") || !strcmp(op,"/"))) {
                            const me_expr *a0 = (const me_expr *)rhs->parameters[0];
                            const me_expr *a1 = (const me_expr *)rhs->parameters[1];
                            bool left_is_target = TYPE_MASK(a0->type) == ME_VARIABLE &&
                                a0->bound == synthetic_var_addresses + target_idx &&
                                a0->dtype == rhs->dtype;
                            bool right_is_target = !left_is_target &&
                                TYPE_MASK(a1->type) == ME_VARIABLE &&
                                a1->bound == synthetic_var_addresses + target_idx &&
                                a1->dtype == rhs->dtype;
                            const me_expr *other = left_is_target ? a1 : (right_is_target ? a0 : NULL);
                            if (other && other->dtype == rhs->dtype &&
                                !pj_expr_uses_var(other,target_idx,0) &&
                                !pj_expr_uses_var(other,index,0)) {
                                char *other_val = pj_expr(p,other,defined,0,constants,s,flow.next_temp);
                                if (!other_val) return false;
                                int step_id = (*flow.next_temp)++;
                                const char *ttype = pj_type(rhs->dtype);
                                bool next_is_return = (i + 1 < block->nstmts &&
                                    block->stmts[i + 1] &&
                                    block->stmts[i + 1]->kind == ME_DSL_STMT_RETURN);
                                const me_expr *ret_expr = next_is_return ?
                                    block->stmts[i + 1]->as.return_stmt.expr.expr : NULL;
                                bool fuse_return = next_is_return && ret_expr &&
                                    TYPE_MASK(ret_expr->type) == ME_VARIABLE &&
                                    ret_expr->bound == synthetic_var_addresses + target_idx &&
                                    ret_expr->dtype == p->output_dtype &&
                                    ret_expr->dtype == rhs->dtype;
                                bool need_loop_var = !next_is_return ||
                                    (ret_expr && pj_expr_uses_var(ret_expr,index,0));
                                bool ok = pj_append(s,"const %s pj_for_rhs_%d = %s; PJ_STATUS_CHECK();\n",
                                    ttype,step_id,other_val);
                                free(other_val);
                                if (!ok) return false;
                                if (need_loop_var &&
                                    !pj_append(s,"local_%d = %lldLL;\n",index,(long long)last_iter)) {
                                    return false;
                                }
                                if (fuse_return ? !pj_append(s,"((%s *)output)[i] = ",ttype) :
                                                  !pj_append(s,"local_%d = ",target_idx)) {
                                    return false;
                                }
                                for (int t = 0; t < trips; t++) {
                                    if (!pj_append(s,left_is_target ? "((%s)(" : "((%s)(pj_for_rhs_%d %s ",
                                        ttype,step_id,op)) return false;
                                }
                                if (!pj_append(s,"local_%d",target_idx)) return false;
                                for (int t = 0; t < trips; t++) {
                                    if (!pj_append(s,left_is_target ? " %s pj_for_rhs_%d))" : "))",
                                        op,step_id)) return false;
                                }
                                if (fuse_return) {
                                    return pj_append(s,"; goto pj_lane_done;\n");
                                }
                                if (!pj_append(s,";\n")) return false;
                                if (pj_float(p->vars.dtypes[target_idx]) && p->compiler != ME_DSL_COMPILER_LIBTCC) {
                                    if (!pj_append(s,"{ volatile %s pj_fp_obs = local_%d; (void)pj_fp_obs; }\n",
                                                   pj_type(p->vars.dtypes[target_idx]), target_idx)) return false;
                                }
                                continue;
                            }
                        }
                    }
                }
            }
            int64_t cstart = 0, cstop = 0, cstep = 0;
            bool const_bounds = p->vars.dtypes[index] == ME_INT64 &&
                nodes[0] && pj_integral(nodes[0]->dtype) && !pj_unsigned(nodes[0]->dtype) &&
                nodes[1] && pj_integral(nodes[1]->dtype) && !pj_unsigned(nodes[1]->dtype) &&
                nodes[2] && pj_integral(nodes[2]->dtype) && !pj_unsigned(nodes[2]->dtype) &&
                pj_loop_integer(p, nodes[0], constants, &cstart, 0) &&
                pj_loop_integer(p, nodes[1], constants, &cstop, 0) &&
                pj_loop_integer(p, nodes[2], constants, &cstep, 0) &&
                cstep != 0 &&
                (cstep > 0 ? cstop <= INT64_MAX - cstep : cstop >= INT64_MIN - cstep);
            int label = (*flow.next_label)++;
            bool ok = true;
            if (const_bounds) {
                ok = pj_append(s,
                    "{ for (int64_t pj_iter_%d = %lldLL; pj_iter_%d %s %lldLL; pj_iter_%d += %lldLL) {\n"
                    "local_%d = pj_iter_%d;\n",
                    label, (long long)cstart,
                    label, cstep > 0 ? "<" : ">", (long long)cstop,
                    label, (long long)cstep,
                    index, label);
                if (!ok) return false;
                bool body_defined[ME_MAX_VARS];
                memcpy(body_defined, defined, sizeof(body_defined));
                body_defined[index] = true;
                pj_flow loop_flow = {flow.next_label, flow.next_temp, label};
                if (!pj_block(p, &stmt->as.for_loop.body, body_defined, s, depth+1, constants, loop_flow)) return false;
                if (!pj_append(s, "pj_continue_%d: ;\n} pj_break_%d: ; }\n", label, label)) return false;
            } else {
                char *values[3] = {0};
                for (int j = 0; j < 3; j++) {
                    /* The compiler inserts authoritative checked int64 conversions
                     * for floating/unsigned bounds before lowering. */
                    if (!nodes[j] || !pj_integral(nodes[j]->dtype) || pj_unsigned(nodes[j]->dtype)) {
                        ok = false;
                        break;
                    }
                    values[j] = pj_expr(p,nodes[j],defined,0,constants,s,flow.next_temp);
                    if (!values[j]) { ok = false; break; }
                }
                ok = ok && p->vars.dtypes[index] == ME_INT64 && pj_append(s,
                    "{ int64_t pj_iter_%d = %s; int64_t pj_stop_%d = %s; int64_t pj_step_%d = %s;\n"
                    "if (pj_status) return pj_status; if (!pj_step_%d) return -5;\n"
                    "while (pj_step_%d > 0 ? pj_iter_%d < pj_stop_%d : pj_iter_%d > pj_stop_%d) {\n"
                    "local_%d = pj_iter_%d;\n",
                    label,values[0],label,values[1],label,values[2],label,
                    label,label,label,label,label,index,label);
                for (int j = 0; j < 3; j++) free(values[j]);
                if (!ok) return false;
                bool body_defined[ME_MAX_VARS];
                memcpy(body_defined,defined,sizeof(body_defined));
                body_defined[index] = true;
                pj_flow loop_flow = {flow.next_label,flow.next_temp,label};
                if (!pj_block(p,&stmt->as.for_loop.body,body_defined,s,depth+1,constants,loop_flow)) return false;
                /* Continue performs advancement; overflow exhausts the range just as
                 * in the interpreter, without executing overflowing signed addition. */
                if (!pj_append(s,
                    "pj_continue_%d: ;\n"
                    "if (pj_step_%d > 0 ? pj_iter_%d > INT64_MAX-pj_step_%d : pj_iter_%d < INT64_MIN-pj_step_%d) break;\n"
                    "pj_iter_%d += pj_step_%d;\n} pj_break_%d: ; }\n",
                    label,label,label,label,label,label,label,label,label)) return false;
            }
            /* A range can be empty. Newly initialized locals cannot be assumed
             * defined afterwards; retain safe fallback for such later reads. */
        }
        else if (stmt->kind == ME_DSL_STMT_WHILE) {
            int label = (*flow.next_label)++;
            pj_flow loop_flow = {flow.next_label,flow.next_temp,label};
            bool body_defined[ME_MAX_VARS];
            memcpy(body_defined,defined,sizeof(body_defined));
            if (!pj_append(s,"{ uint64_t pj_count_%d = 0; while (1) {\npj_continue_%d: ;\n",label,label)) return false;
            me_dsl_compiled_block prefix = stmt->as.while_loop.body;
            prefix.nstmts = stmt->as.while_loop.condition_nstmts;
            if (!pj_block(p,&prefix,body_defined,s,depth+1,constants,loop_flow)) return false;
            char *condition = pj_expr(p,stmt->as.while_loop.cond.expr,body_defined,0,constants,s,flow.next_temp);
            if (!condition) return false;
            bool ok = pj_append(s,
                "int pj_cond_%d = (%s); if (pj_status) return pj_status; if (!pj_cond_%d) break;\n"
                "if (pj_cap > 0 && pj_count_%d >= (uint64_t)pj_cap) return -5;\n"
                "pj_count_%d++;\n",label,condition,label,label,label);
            free(condition);
            if (!ok) return false;
            me_dsl_compiled_block body = stmt->as.while_loop.body;
            body.stmts += prefix.nstmts;
            body.nstmts -= prefix.nstmts;
            if (!pj_block(p,&body,body_defined,s,depth+1,constants,loop_flow) ||
                !pj_append(s,"} pj_break_%d: ; }\n",label)) return false;
        }
        else if (stmt->kind == ME_DSL_STMT_BREAK || stmt->kind == ME_DSL_STMT_CONTINUE) {
            if (flow.loop_label < 0) return false;
            const char *target = stmt->kind == ME_DSL_STMT_BREAK ? "break" : "continue";
            if (stmt->as.flow.cond.expr) {
                char *condition = pj_expr(p,stmt->as.flow.cond.expr,defined,0,constants,s,flow.next_temp);
                if (!condition) return false;
                bool ok = pj_append(s,"if (%s) { if (pj_status) return pj_status; goto pj_%s_%d; }\n"
                    "if (pj_status) return pj_status;\n",condition,target,flow.loop_label);
                free(condition);
                if (!ok) return false;
            }
            else {
                if (!pj_append(s,"goto pj_%s_%d;\n",target,flow.loop_label)) return false;
                return true;
            }
        }
        else return false;
    }
    return true;
}

/* Qualified numeric reductions in a scalar recipe. Reduction loops are
 * emitted at their expression position, not hoisted ahead of checked/lazy
 * operands. Independent scans are intentionally not fused. Scalar-phase input
 * reads must be uniform captures or previously initialized scalar locals. */
static bool pj_count_scalar_reductions(const me_expr *n, int *count, int depth) {
    if (!n || depth > 128) return false;
    if (!IS_FUNCTION(n->type)) return true;
    if (is_reduction_node(n)) {
        ++*count;
        if (!pj_supported_reduction(n)) return false;
    }
    int arity = ARITY(n->type);
    if (arity < 1 || arity > 3) return false;
    for (int j = 0; j < arity; j++) {
        if (!pj_count_scalar_reductions(n->parameters[j],count,depth+1)) return false;
    }
    return true;
}

static bool pj_scalar_block(const me_dsl_compiled_block *block, int *count, int depth) {
    if (depth > 64) return false;
    for (int j = 0; j < block->nstmts; j++) {
        const me_dsl_compiled_stmt *stmt = block->stmts[j];
        const me_expr *expr;
        if (stmt->kind == ME_DSL_STMT_ASSIGN) expr = stmt->as.assign.value.expr;
        else if (stmt->kind == ME_DSL_STMT_RETURN) expr = stmt->as.return_stmt.expr.expr;
        else if (stmt->kind == ME_DSL_STMT_IF) {
            if (!pj_count_scalar_reductions(stmt->as.if_stmt.cond.expr,count,0) ||
                !pj_scalar_block(&stmt->as.if_stmt.then_block,count,depth+1) ||
                !pj_scalar_block(&stmt->as.if_stmt.else_block,count,depth+1)) return false;
            for (int k = 0; k < stmt->as.if_stmt.n_elifs; k++) {
                if (!pj_count_scalar_reductions(stmt->as.if_stmt.elif_branches[k].cond.expr,count,0) ||
                    !pj_scalar_block(&stmt->as.if_stmt.elif_branches[k].block,count,depth+1)) return false;
            }
            continue;
        }
        else if (stmt->kind == ME_DSL_STMT_FOR) {
            if (!pj_count_scalar_reductions(stmt->as.for_loop.start.expr,count,0) ||
                !pj_count_scalar_reductions(stmt->as.for_loop.stop.expr,count,0) ||
                !pj_count_scalar_reductions(stmt->as.for_loop.step.expr,count,0) ||
                !pj_scalar_block(&stmt->as.for_loop.body,count,depth+1)) return false;
            continue;
        }
        else if (stmt->kind == ME_DSL_STMT_WHILE) {
            if (!pj_count_scalar_reductions(stmt->as.while_loop.cond.expr,count,0) ||
                !pj_scalar_block(&stmt->as.while_loop.body,count,depth+1)) return false;
            continue;
        }
        else if (stmt->kind == ME_DSL_STMT_BREAK || stmt->kind == ME_DSL_STMT_CONTINUE) {
            expr = stmt->as.flow.cond.expr;
            if (!expr) continue;
        }
        else return false;
        if (!pj_count_scalar_reductions(expr,count,0)) return false;
    }
    return true;
}

static bool pj_has_uniform_var(const me_dsl_compiled_program *p, const me_expr *n, int depth) {
    if (!n || depth > 128) return false;
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int index = (int)((const char *)n->bound - synthetic_var_addresses);
        return index >= 0 && index < p->n_inputs &&
            (p->vars.uniform[index] || (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT));
    }
    if (!IS_FUNCTION(n->type)) return false;
    for (int i=0; i<ARITY(n->type); i++) {
        if (pj_has_uniform_var(p, n->parameters[i], depth+1)) return true;
    }
    return false;
}

static bool pj_uniform_tree(const me_dsl_compiled_program *p, const me_expr *n, int depth) {
    if (!n || depth > 128) return false;
    int kind = TYPE_MASK(n->type);
    if (kind == ME_CONSTANT) return true;
    if (kind == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int index = (int)((const char *)n->bound - synthetic_var_addresses);
        return index >= 0 && index < p->n_inputs &&
            (p->vars.uniform[index] || (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT));
    }
    if (!IS_FUNCTION(n->type) || is_reduction_node(n)) return false;
    const char *op = me_menudet_operator(n);
    if (op && (!strcmp(op, "where") || !strcmp(op, "and") || !strcmp(op, "or"))) return false;
    for (int i=0; i<ARITY(n->type); i++) {
        if (!pj_uniform_tree(p, n->parameters[i], depth+1)) return false;
    }
    return true;
}

#ifndef __EMSCRIPTEN__

static bool pj_arith_bridge_enabled(void) {
    const char *env = getenv("ME_DSL_JIT_ARITH_BRIDGE");
    if (env && strcmp(env, "0") == 0) return false;
    return true;
}

static bool pj_arith_node_is_exact_widen(me_dtype src, me_dtype dst) {
    /* Widening a signaling NaN from float to double can raise FE_INVALID. */
    if (dst == ME_FLOAT32) {
        return src == ME_INT8 || src == ME_UINT8 || src == ME_INT16 || src == ME_UINT16;
    }
    if (dst == ME_FLOAT64) {
        return src == ME_INT8 || src == ME_UINT8 || src == ME_INT16 || src == ME_UINT16 ||
               src == ME_INT32 || src == ME_UINT32;
    }
    return false;
}

static bool pj_arith_branch_is_pure_ex(const pj_arith_dag *dag, int idx, int g0, int g1, int depth) {
    if (idx < 0 || idx >= dag->count || depth > 64) return false;
    if (idx == g0 || idx == g1) return true; /* already evaluated unconditionally by SELECT cond */
    const pj_arith_node *n = &dag->nodes[idx];
    switch (n->kind) {
        case PJ_ARITH_NODE_VAR:
        case PJ_ARITH_NODE_UNIFORM_VAR:
        case PJ_ARITH_NODE_LITERAL:
            return true;
        case PJ_ARITH_NODE_UNIFORM_CONVERSION:
            return !pj_float(dag->dtype) || pj_arith_node_is_exact_widen(n->src_dtype, dag->dtype);
        case PJ_ARITH_NODE_ARRAY_CONVERT:
            return !pj_float(dag->dtype) || pj_arith_node_is_exact_widen(n->src_dtype, dag->dtype);
        case PJ_ARITH_NODE_UNARY:
            if (n->op == 0 || n->op == 1 || n->op == 3) {
                return pj_arith_branch_is_pure_ex(dag, n->left, g0, g1, depth + 1);
            }
            return false; /* sqrt can raise FE_INVALID / FE_INEXACT */
        case PJ_ARITH_NODE_BINARY:
            if (pj_integer(dag->dtype)) {
                return pj_arith_branch_is_pure_ex(dag, n->left, g0, g1, depth + 1) &&
                       pj_arith_branch_is_pure_ex(dag, n->right, g0, g1, depth + 1);
            }
            return false; /* float + - * / can raise FP flags */
        case PJ_ARITH_NODE_COMPARE:
            /* Integer compares never raise; float compares can raise on sNaN. */
            return pj_integer(dag->dtype) &&
                   pj_arith_branch_is_pure_ex(dag, n->left, g0, g1, depth + 1) &&
                   pj_arith_branch_is_pure_ex(dag, n->right, g0, g1, depth + 1);
        case PJ_ARITH_NODE_SELECT:
            return pj_arith_branch_is_pure_ex(dag, n->cond, g0, g1, depth + 1) &&
                   pj_arith_branch_is_pure_ex(dag, n->left, g0, g1, depth + 1) &&
                   pj_arith_branch_is_pure_ex(dag, n->right, g0, g1, depth + 1);
        default:
            return false;
    }
}

static bool pj_arith_select_is_pure(const pj_arith_dag *dag, int cond_idx, int left_idx, int right_idx) {
    int g0 = dag->nodes[cond_idx].left;
    int g1 = dag->nodes[cond_idx].right;
    return pj_arith_branch_is_pure_ex(dag, left_idx, g0, g1, 0) &&
           pj_arith_branch_is_pure_ex(dag, right_idx, g0, g1, 0);
}

static bool pj_arith_can_convert_array(me_dtype src, me_dtype dst) {
    if (pj_integer(dst) && pj_integer(src)) {
        return dtype_size(src) < dtype_size(dst) && (!pj_unsigned(dst) || pj_unsigned(src));
    }
    if (dst == ME_FLOAT32) {
        return src == ME_INT8 || src == ME_UINT8 || src == ME_INT16 || src == ME_UINT16 ||
               src == ME_INT32 || src == ME_UINT32;
    }
    if (dst == ME_FLOAT64) {
        return src == ME_INT8 || src == ME_UINT8 || src == ME_INT16 || src == ME_UINT16 ||
               src == ME_INT32 || src == ME_UINT32 || src == ME_FLOAT32;
    }
    return false;
}

static int pj_arith_find_or_add_node(pj_arith_dag *dag, const me_dsl_compiled_program *p,
                                     const me_expr *n, const int *local_node,
                                     const char **reason) {
    if (!n) {
        *reason = "unsupported-leaf";
        return -1;
    }
    if (!local_node) {
        for (int i = 0; i < dag->count; i++) {
            if (pj_cse_equal(p, dag->nodes[i].expr, n, 0)) {
                dag->nodes[i].uses++;
                return i;
            }
        }
    }
    if (dag->count >= ME_PJ_ARITH_MAX_NODES) {
        *reason = "too-many-temps";
        return -1;
    }
    bool comparison = is_comparison_node(n) && n->dtype == ME_BOOL &&
        ARITY(n->type) == 2 && (pj_float(dag->dtype) || pj_integer(dag->dtype));
    if (n->dtype != dag->dtype && !comparison) {
        *reason = "mixed-dtype";
        return -1;
    }

    /* A uniform integer-to-float conversion is non-failing and can execute
     * once after the unmasked kernel's positive-count guard. Keep the original
     * source type and runtime cast (not a preparation-time rounded literal). */
    if (pj_float(dag->dtype) && IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1) {
        const me_expr *arg = n->parameters[0];
        if (arg && pj_integral(arg->dtype) && TYPE_MASK(arg->type) == ME_VARIABLE &&
            is_synthetic_address(arg->bound)) {
            int index = (int)((const char *)arg->bound - synthetic_var_addresses);
            if (index >= 0 && index < p->n_inputs &&
                (p->vars.uniform[index] || (arg->flags & ME_EXPR_FLAG_UNIFORM_INPUT))) {
                int idx = dag->count++;
                pj_arith_node *node = &dag->nodes[idx];
                node->expr = n;
                node->uses = 1;
                node->temp_slot = node->left = node->right = node->cond = node->scalar_id = -1;
                node->var_index = index;
                node->src_dtype = arg->dtype;
                node->kind = PJ_ARITH_NODE_UNIFORM_CONVERSION;
                node->uniform = true;
                return idx;
            }
        }
        /* Explicit constant float cast (e.g. float32(-0.0), float32(4.0), float64(1.5)).
         * Admit only exact finite conversions so no FE_INEXACT flag is lost. */
        if (arg && TYPE_MASK(arg->type) == ME_CONSTANT) {
            uint64_t lit_bits = 0;
            bool exact = false;
            if (arg->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
                uint64_t max_exact = (dag->dtype == ME_FLOAT32) ? (UINT64_C(1) << 24) : (UINT64_C(1) << 53);
                if (pj_integer(arg->dtype) && arg->integer_magnitude <= max_exact) {
                    bool neg = (arg->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) != 0;
                    if (dag->dtype == ME_FLOAT32) {
                        float fv = neg ? -(float)arg->integer_magnitude : (float)arg->integer_magnitude;
                        uint32_t u = 0;
                        memcpy(&u, &fv, sizeof(u));
                        lit_bits = (uint64_t)u;
                    } else {
                        double dv = neg ? -(double)arg->integer_magnitude : (double)arg->integer_magnitude;
                        memcpy(&lit_bits, &dv, sizeof(lit_bits));
                    }
                    exact = true;
                }
            } else if (arg->dtype == dag->dtype) {
                if (dag->dtype == ME_FLOAT32 && isfinite(arg->literal_f32)) {
                    uint32_t u = 0;
                    memcpy(&u, &arg->literal_f32, sizeof(u));
                    lit_bits = (uint64_t)u;
                    exact = true;
                } else if (dag->dtype == ME_FLOAT64 && isfinite(arg->value)) {
                    memcpy(&lit_bits, &arg->value, sizeof(lit_bits));
                    exact = true;
                }
            } else if (arg->dtype == ME_FLOAT64 && dag->dtype == ME_FLOAT32 && isfinite(arg->value)) {
                /* Accept only if round-tripping through float32 is exact (no FE_INEXACT). */
                float fv = (float)arg->value;
                if (isfinite(fv) && (double)fv == arg->value) {
                    uint32_t u = 0;
                    memcpy(&u, &fv, sizeof(u));
                    lit_bits = (uint64_t)u;
                    exact = true;
                }
            } else if (arg->dtype == ME_FLOAT32 && dag->dtype == ME_FLOAT64 && isfinite(arg->literal_f32)) {
                double dv = (double)arg->literal_f32;
                memcpy(&lit_bits, &dv, sizeof(lit_bits));
                exact = true;
            }
            if (exact) {
                if (local_node) {
                    for (int i = 0; i < dag->count; i++) {
                        if (dag->nodes[i].kind == PJ_ARITH_NODE_LITERAL &&
                            dag->nodes[i].lit_bits == lit_bits) {
                            dag->nodes[i].uses++;
                            return i;
                        }
                    }
                }
                int idx = dag->count++;
                pj_arith_node *node = &dag->nodes[idx];
                node->expr = n;
                node->uses = 1;
                node->temp_slot = node->left = node->right = node->cond = node->scalar_id = -1;
                node->kind = PJ_ARITH_NODE_LITERAL;
                node->uniform = true;
                node->lit_bits = lit_bits;
                return idx;
            }
        }
    }

    if (IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1) {
        const me_expr *arg = n->parameters[0];
        if (arg && pj_arith_can_convert_array(arg->dtype, dag->dtype) &&
            TYPE_MASK(arg->type) == ME_VARIABLE && is_synthetic_address(arg->bound)) {
            int index = (int)((const char *)arg->bound - synthetic_var_addresses);
            if (index >= 0 && index < p->n_inputs && !p->vars.uniform[index] &&
                !(arg->flags & ME_EXPR_FLAG_UNIFORM_INPUT)) {
                int idx = dag->count++;
                pj_arith_node *node = &dag->nodes[idx];
                node->expr = n;
                node->uses = 1;
                node->temp_slot = node->left = node->right = node->cond = node->scalar_id = -1;
                node->var_index = index;
                node->src_dtype = arg->dtype;
                node->kind = PJ_ARITH_NODE_ARRAY_CONVERT;
                return idx;
            }
        }
    }

    int kind = TYPE_MASK(n->type);
    if (kind == ME_VARIABLE) {
        if (!is_synthetic_address(n->bound)) {
            *reason = "unsupported-leaf";
            return -1;
        }
        int var_idx = (int)((const char *)n->bound - synthetic_var_addresses);
        if (var_idx < 0 || var_idx >= p->vars.count) {
            *reason = "unsupported-leaf";
            return -1;
        }
        if (var_idx >= p->n_inputs) {
            if (!local_node || local_node[var_idx] < 0) {
                *reason = "unsupported-leaf";
                return -1;
            }
            dag->nodes[local_node[var_idx]].uses++;
            return local_node[var_idx];
        }
        pj_arith_node_kind vkind = (p->vars.uniform[var_idx] || (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT)) ?
            PJ_ARITH_NODE_UNIFORM_VAR : PJ_ARITH_NODE_VAR;
        if (local_node) {
            for (int i = 0; i < dag->count; i++) {
                if (dag->nodes[i].kind == vkind && dag->nodes[i].var_index == var_idx) {
                    dag->nodes[i].uses++;
                    return i;
                }
            }
        }
        if (dag->count >= ME_PJ_ARITH_MAX_NODES) {
            *reason = "too-many-temps";
            return -1;
        }
        int idx = dag->count++;
        pj_arith_node *node = &dag->nodes[idx];
        node->expr = n;
        node->uses = 1;
        node->temp_slot = -1;
        node->left = -1;
        node->right = -1;
        node->cond = -1;
        node->scalar_id = -1;
        node->var_index = var_idx;
        node->kind = vkind;
        node->uniform = (vkind == PJ_ARITH_NODE_UNIFORM_VAR);
        return idx;
    }

    if (kind == ME_CONSTANT) {
        uint64_t lit_bits = 0;
        if (pj_float(dag->dtype)) {
            double val = (dag->dtype == ME_FLOAT32) ? (double)n->literal_f32 : n->value;
            if (!isfinite(val)) {
                *reason = "unsupported-leaf";
                return -1;
            }
            if (dag->dtype == ME_FLOAT32) {
                uint32_t u = 0;
                memcpy(&u, &n->literal_f32, sizeof(u));
                lit_bits = (uint64_t)u;
            } else {
                memcpy(&lit_bits, &n->value, sizeof(lit_bits));
            }
        } else if (pj_integer(dag->dtype)) {
            if (!(n->flags & ME_EXPR_FLAG_INTEGER_LITERAL)) {
                *reason = "unsupported-leaf";
                return -1;
            }
            if (n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) {
                lit_bits = 0ULL - n->integer_magnitude;
            } else {
                lit_bits = n->integer_magnitude;
            }
        } else {
            *reason = "unsupported-leaf";
            return -1;
        }
        if (local_node) {
            for (int i = 0; i < dag->count; i++) {
                if (dag->nodes[i].kind == PJ_ARITH_NODE_LITERAL &&
                    dag->nodes[i].lit_bits == lit_bits) {
                    dag->nodes[i].uses++;
                    return i;
                }
            }
        }
        if (dag->count >= ME_PJ_ARITH_MAX_NODES) {
            *reason = "too-many-temps";
            return -1;
        }
        int idx = dag->count++;
        pj_arith_node *node = &dag->nodes[idx];
        node->expr = n;
        node->uses = 1;
        node->temp_slot = -1;
        node->left = -1;
        node->right = -1;
        node->cond = -1;
        node->scalar_id = -1;
        node->kind = PJ_ARITH_NODE_LITERAL;
        node->uniform = true;
        node->lit_bits = lit_bits;
        return idx;
    }

    if (IS_FUNCTION(n->type)) {
        if (!n->function) {
            *reason = "conversion";
            return -1;
        }
        if (is_reduction_node(n)) {
            *reason = "unsupported-op";
            return -1;
        }
        if (n->flags & ME_EXPR_FLAG_WEAK_SCALAR) {
            *reason = "conversion";
            return -1;
        }

        const char *op = me_menudet_operator(n);
        const char *math = op ? NULL : me_menudet_math_name(n);
        int64_t exponent;
        bool square = dsl_menudet_integer_power(n, &exponent) && exponent == 2;
        if (square) {
            op = "*";
            math = NULL;
        }
        int arity = ARITY(n->type);
        if (arity == 1) {
            int uop = -1;
            if (op && strcmp(op, "-") == 0) uop = 0;
            else if (op && strcmp(op, "~") == 0 && pj_integer(dag->dtype)) uop = 3;
            else if (math && pj_float(dag->dtype) &&
                     (!strcmp(math, "fabs") || !strcmp(math, "floating_abs"))) uop = 1;
            else if (math && pj_float(dag->dtype) && !strcmp(math, "sqrt")) uop = 2;
            if (uop < 0) {
                *reason = "unsupported-op";
                return -1;
            }
            if (uop == 3 && ((const me_expr *)n->parameters[0])->dtype != dag->dtype) {
                *reason = "mixed-dtype";
                return -1;
            }
            int left_idx = pj_arith_find_or_add_node(dag, p, (const me_expr *)n->parameters[0], local_node, reason);
            if (left_idx < 0) return -1;
            if (local_node) {
                for (int i = 0; i < dag->count; i++) {
                    if (dag->nodes[i].kind == PJ_ARITH_NODE_UNARY &&
                        dag->nodes[i].op == uop && dag->nodes[i].left == left_idx) {
                        dag->nodes[i].uses++;
                        return i;
                    }
                }
            }
            if (dag->count >= ME_PJ_ARITH_MAX_NODES) {
                *reason = "too-many-temps";
                return -1;
            }
            int idx = dag->count++;
            pj_arith_node *node = &dag->nodes[idx];
            node->expr = n;
            node->uses = 1;
            node->temp_slot = -1;
            node->right = -1;
            node->cond = -1;
            node->scalar_id = -1;
            node->kind = PJ_ARITH_NODE_UNARY;
            node->op = uop;
            node->left = left_idx;
            node->uniform = dag->nodes[left_idx].uniform;
            return idx;
        }
        if (arity == 3 && op && strcmp(op, "where") == 0) {
            const me_expr *ce = (const me_expr *)n->parameters[0];
            const me_expr *te = (const me_expr *)n->parameters[1];
            const me_expr *fe = (const me_expr *)n->parameters[2];
            if (!ce || !is_comparison_node(ce) || ce->dtype != ME_BOOL || ARITY(ce->type) != 2 ||
                !te || !fe || te->dtype != dag->dtype || fe->dtype != dag->dtype) {
                *reason = "unsupported-op";
                return -1;
            }
            const me_expr *c0 = (const me_expr *)ce->parameters[0];
            const me_expr *c1 = (const me_expr *)ce->parameters[1];
            if (!c0 || !c1 || c0->dtype != dag->dtype || c1->dtype != dag->dtype) {
                *reason = "mixed-dtype";
                return -1;
            }
            int cond_idx = pj_arith_find_or_add_node(dag, p, ce, local_node, reason);
            if (cond_idx < 0) return -1;
            int left_idx = pj_arith_find_or_add_node(dag, p, te, local_node, reason);
            if (left_idx < 0) return -1;
            int right_idx = pj_arith_find_or_add_node(dag, p, fe, local_node, reason);
            if (right_idx < 0) return -1;
            if (p->fp_mode == ME_DSL_FP_STRICT &&
                !pj_arith_select_is_pure(dag, cond_idx, left_idx, right_idx)) {
                *reason = "impure-where";
                return -1;
            }
            if (dag->count >= ME_PJ_ARITH_MAX_NODES) {
                *reason = "too-many-temps";
                return -1;
            }
            int idx = dag->count++;
            pj_arith_node *node = &dag->nodes[idx];
            node->expr = n;
            node->uses = 1;
            node->temp_slot = -1;
            node->scalar_id = -1;
            node->kind = PJ_ARITH_NODE_SELECT;
            node->cond = cond_idx;
            node->left = left_idx;
            node->right = right_idx;
            node->uniform = dag->nodes[cond_idx].uniform &&
                            dag->nodes[left_idx].uniform &&
                            dag->nodes[right_idx].uniform;
            return idx;
        }
        if (!op) {
            *reason = "unsupported-op";
            return -1;
        }
        if (arity == 2) {
            int op_code;
            if (comparison) {
                const me_expr *c0 = (const me_expr *)n->parameters[0];
                const me_expr *c1 = (const me_expr *)n->parameters[1];
                if (!c0 || !c1 || c0->dtype != dag->dtype || c1->dtype != dag->dtype) {
                    *reason = "mixed-dtype";
                    return -1;
                }
                op_code = (int)comparison_kind(n->function);
            } else if (strcmp(op, "+") == 0) op_code = 0;
            else if (strcmp(op, "-") == 0) op_code = 1;
            else if (strcmp(op, "*") == 0) op_code = 2;
            else if (strcmp(op, "/") == 0) {
                if (pj_integer(dag->dtype)) {
                    *reason = "unsupported-op";
                    return -1;
                }
                op_code = 3;
            } else if (pj_integer(dag->dtype) && strcmp(op, "&") == 0) op_code = 4;
            else if (pj_integer(dag->dtype) && strcmp(op, "|") == 0) op_code = 5;
            else if (pj_integer(dag->dtype) && strcmp(op, "^") == 0) op_code = 6;
            else if (pj_integer(dag->dtype) && (!strcmp(op, "<<") || !strcmp(op, ">>"))) {
                const me_expr *rhs = (const me_expr *)n->parameters[1];
                int bits = (int)(dtype_size(dag->dtype) * 8);
                if (!rhs || TYPE_MASK(rhs->type) != ME_CONSTANT ||
                    !(rhs->flags & ME_EXPR_FLAG_INTEGER_LITERAL) ||
                    (rhs->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) ||
                    rhs->integer_magnitude >= (uint64_t)bits) {
                    *reason = "unsupported-shift";
                    return -1;
                }
                op_code = (!strcmp(op, "<<")) ? 7 : 8;
            } else {
                *reason = "unsupported-op";
                return -1;
            }
            if (op_code >= 4 && op_code <= 6) {
                const me_expr *a0 = (const me_expr *)n->parameters[0];
                const me_expr *a1 = (const me_expr *)n->parameters[1];
                if (!a0 || !a1 || a0->dtype != dag->dtype || a1->dtype != dag->dtype) {
                    *reason = "mixed-dtype";
                    return -1;
                }
            }
            int left_idx = pj_arith_find_or_add_node(dag, p, (const me_expr *)n->parameters[0], local_node, reason);
            if (left_idx < 0) return -1;
            int right_idx = (op_code == 7 || op_code == 8) ? -1 :
                pj_arith_find_or_add_node(dag, p, (const me_expr *)n->parameters[square ? 0 : 1], local_node, reason);
            if (op_code != 7 && op_code != 8 && right_idx < 0) return -1;
            pj_arith_node_kind bkind = comparison ? PJ_ARITH_NODE_COMPARE : PJ_ARITH_NODE_BINARY;
            if (local_node && !comparison && op_code < 7) {
                for (int i = 0; i < dag->count; i++) {
                    if (dag->nodes[i].kind == bkind && dag->nodes[i].op == op_code &&
                        dag->nodes[i].left == left_idx && dag->nodes[i].right == right_idx) {
                        dag->nodes[i].uses++;
                        return i;
                    }
                }
            }
            if (dag->count >= ME_PJ_ARITH_MAX_NODES) {
                *reason = "too-many-temps";
                return -1;
            }
            int idx = dag->count++;
            pj_arith_node *node = &dag->nodes[idx];
            node->expr = n;
            node->uses = 1;
            node->temp_slot = -1;
            node->cond = -1;
            node->scalar_id = -1;
            node->kind = bkind;
            node->op = op_code;
            node->left = left_idx;
            node->right = right_idx;
            if (op_code == 7 || op_code == 8) {
                node->lit_bits = ((const me_expr *)n->parameters[1])->integer_magnitude;
                node->uniform = dag->nodes[left_idx].uniform;
            } else {
                node->uniform = dag->nodes[left_idx].uniform && dag->nodes[right_idx].uniform;
            }
            return idx;
        }
    }

    *reason = "unsupported-leaf";
    return -1;
}

static bool pj_arith_assign_temp_slots(pj_arith_dag *dag, const char **reason) {
    /* Temporary slot allocation (4 strip buffers for the C arithmetic bridge). */
    int free_mask = 0x0F;
    int peak_temps = 0;
    int rem_uses[ME_PJ_ARITH_MAX_NODES];
    for (int i = 0; i < dag->count; i++) {
        rem_uses[i] = dag->nodes[i].uses;
    }

    for (int i = 0; i < dag->count; i++) {
        pj_arith_node *node = &dag->nodes[i];
        if (node->uniform || node->kind == PJ_ARITH_NODE_VAR) {
            continue;
        }
        if (i == dag->root) {
            node->temp_slot = -1;
        } else {
            int slot = -1;
            for (int s = 0; s < 4; s++) {
                if (free_mask & (1 << s)) {
                    slot = s;
                    break;
                }
            }
            if (slot < 0) {
                *reason = "too-many-temps";
                return false;
            }
            node->temp_slot = slot;
            free_mask &= ~(1 << slot);
            if (slot + 1 > peak_temps) peak_temps = slot + 1;
        }

        if (node->left >= 0) {
            pj_arith_node *child = &dag->nodes[node->left];
            if (!child->uniform && child->temp_slot >= 0) {
                rem_uses[node->left]--;
                if (rem_uses[node->left] <= 0) {
                    free_mask |= (1 << child->temp_slot);
                }
            }
        }
        if (node->right >= 0) {
            pj_arith_node *child = &dag->nodes[node->right];
            if (!child->uniform && child->temp_slot >= 0) {
                rem_uses[node->right]--;
                if (rem_uses[node->right] <= 0) {
                    free_mask |= (1 << child->temp_slot);
                }
            }
        }
    }
    dag->ntemps = peak_temps;
    return true;
}

static bool pj_match_arith_block(pj_arith_dag *dag, const me_dsl_compiled_program *p,
                                 const char **reason) {
    if (!p || p->block.nstmts < 1) {
        *reason = "unsupported-leaf";
        return false;
    }
    int nstmts = p->block.nstmts;
    for (int s = 0; s < nstmts - 1; s++) {
        if (p->block.stmts[s]->kind != ME_DSL_STMT_ASSIGN) {
            *reason = "control-flow";
            return false;
        }
    }
    if (p->block.stmts[nstmts - 1]->kind != ME_DSL_STMT_RETURN &&
        p->block.stmts[nstmts - 1]->kind != ME_DSL_STMT_IF) {
        *reason = "control-flow";
        return false;
    }
    const me_dsl_compiled_stmt *last_stmt = p->block.stmts[nstmts - 1];
    const me_expr *root = NULL;
    bool trailing_if = (last_stmt->kind == ME_DSL_STMT_IF);
    if (trailing_if) {
        if (!last_stmt->as.if_stmt.has_else || last_stmt->as.if_stmt.n_elifs != 0 ||
            last_stmt->as.if_stmt.then_block.nstmts != 1 ||
            last_stmt->as.if_stmt.else_block.nstmts != 1 ||
            last_stmt->as.if_stmt.then_block.stmts[0]->kind != ME_DSL_STMT_RETURN ||
            last_stmt->as.if_stmt.else_block.stmts[0]->kind != ME_DSL_STMT_RETURN) {
            *reason = "control-flow";
            return false;
        }
        root = last_stmt->as.if_stmt.then_block.stmts[0]->as.return_stmt.expr.expr;
    } else {
        root = last_stmt->as.return_stmt.expr.expr;
    }
    if (!root) {
        *reason = "unsupported-leaf";
        return false;
    }
    bool has_locals = (nstmts > 1 || p->n_locals > 0);
    memset(dag, 0, sizeof(*dag));
    bool comparison = !trailing_if && is_comparison_node(root) &&
        root->dtype == ME_BOOL && ARITY(root->type) == 2;
    dag->dtype = comparison ? ((const me_expr *)root->parameters[0])->dtype : root->dtype;
    if (comparison && (!(pj_float(dag->dtype) || pj_integer(dag->dtype)) ||
        ((const me_expr *)root->parameters[1])->dtype != dag->dtype)) {
        *reason = "mixed-dtype";
        return false;
    }
    if (dag->dtype == ME_FLOAT64) {
        dag->carrier = "f64";
        dag->carrier_type = "double";
        dag->var_type = "double";
        dag->strip = 512;
    } else if (dag->dtype == ME_FLOAT32) {
        dag->carrier = "f32";
        dag->carrier_type = "float";
        dag->var_type = "float";
        dag->strip = 1024;
    } else if (dag->dtype == ME_INT64 || dag->dtype == ME_UINT64) {
        dag->carrier = "u64";
        dag->carrier_type = "uint64_t";
        dag->var_type = pj_type(dag->dtype);
        dag->strip = 512;
    } else if (dag->dtype == ME_INT32 || dag->dtype == ME_UINT32) {
        dag->carrier = "u32";
        dag->carrier_type = "uint32_t";
        dag->var_type = pj_type(dag->dtype);
        dag->strip = 1024;
    } else if (dag->dtype == ME_INT16 || dag->dtype == ME_UINT16) {
        dag->carrier = "u16";
        dag->carrier_type = "uint16_t";
        dag->var_type = pj_type(dag->dtype);
        dag->strip = 2048;
    } else if (dag->dtype == ME_INT8 || dag->dtype == ME_UINT8) {
        dag->carrier = "u8";
        dag->carrier_type = "uint8_t";
        dag->var_type = pj_type(dag->dtype);
        dag->strip = 4096;
    } else {
        *reason = "mixed-dtype";
        return false;
    }

    if (p->output_dtype != (comparison ? ME_BOOL : dag->dtype)) {
        *reason = "mixed-dtype";
        return false;
    }

    int local_node[ME_MAX_VARS];
    for (int i = 0; i < ME_MAX_VARS; i++) local_node[i] = -1;
    int assigned_nodes[ME_PJ_ARITH_MAX_NODES];
    int n_assigned = 0;

    if (has_locals) {
        for (int s = 0; s < nstmts - 1; s++) {
            const me_dsl_compiled_stmt *st = p->block.stmts[s];
            int slot = st->as.assign.local_slot;
            if (slot < 0 || slot >= p->n_locals) {
                *reason = "unsupported-leaf";
                return false;
            }
            int var_idx = p->local_var_indices[slot];
            if (var_idx < p->n_inputs || var_idx >= p->vars.count ||
                p->vars.dtypes[var_idx] != dag->dtype) {
                *reason = "mixed-dtype";
                return false;
            }
            const me_expr *rhs = st->as.assign.value.expr;
            if (!rhs || rhs->dtype != dag->dtype) {
                *reason = "mixed-dtype";
                return false;
            }
            int rhs_idx = pj_arith_find_or_add_node(dag, p, rhs, local_node, reason);
            if (rhs_idx < 0) return false;
            /* The assignment itself does not count as a consumer use. */
            if (dag->nodes[rhs_idx].uses > 0) dag->nodes[rhs_idx].uses--;
            local_node[var_idx] = rhs_idx;
            if (n_assigned < ME_PJ_ARITH_MAX_NODES) {
                assigned_nodes[n_assigned++] = rhs_idx;
            } else {
                *reason = "too-many-temps";
                return false;
            }
        }
    }

    int root_idx = -1;
    if (trailing_if) {
        const me_expr *ce = last_stmt->as.if_stmt.cond.expr;
        const me_expr *te = last_stmt->as.if_stmt.then_block.stmts[0]->as.return_stmt.expr.expr;
        const me_expr *fe = last_stmt->as.if_stmt.else_block.stmts[0]->as.return_stmt.expr.expr;
        if (!ce || !is_comparison_node(ce) || ce->dtype != ME_BOOL || ARITY(ce->type) != 2 ||
            !te || !fe || te->dtype != dag->dtype || fe->dtype != dag->dtype) {
            *reason = "control-flow";
            return false;
        }
        const me_expr *c0 = (const me_expr *)ce->parameters[0];
        const me_expr *c1 = (const me_expr *)ce->parameters[1];
        if (!c0 || !c1 || c0->dtype != dag->dtype || c1->dtype != dag->dtype) {
            *reason = "mixed-dtype";
            return false;
        }
        int cond_idx = pj_arith_find_or_add_node(dag, p, ce, has_locals ? local_node : NULL, reason);
        if (cond_idx < 0) return false;
        int left_idx = pj_arith_find_or_add_node(dag, p, te, has_locals ? local_node : NULL, reason);
        if (left_idx < 0) return false;
        int right_idx = pj_arith_find_or_add_node(dag, p, fe, has_locals ? local_node : NULL, reason);
        if (right_idx < 0) return false;
        if (p->fp_mode == ME_DSL_FP_STRICT &&
            !pj_arith_select_is_pure(dag, cond_idx, left_idx, right_idx)) {
            *reason = "impure-where";
            return false;
        }
        if (dag->count >= ME_PJ_ARITH_MAX_NODES) {
            *reason = "too-many-temps";
            return false;
        }
        root_idx = dag->count++;
        pj_arith_node *rn = &dag->nodes[root_idx];
        rn->expr = te;
        rn->uses = 1;
        rn->temp_slot = -1;
        rn->scalar_id = -1;
        rn->kind = PJ_ARITH_NODE_SELECT;
        rn->cond = cond_idx;
        rn->left = left_idx;
        rn->right = right_idx;
        rn->uniform = dag->nodes[cond_idx].uniform &&
                      dag->nodes[left_idx].uniform &&
                      dag->nodes[right_idx].uniform;
    } else {
        root_idx = pj_arith_find_or_add_node(dag, p, root, has_locals ? local_node : NULL, reason);
        if (root_idx < 0) {
            return false;
        }
    }
    if (has_locals) {
        /* Reject dead local assignments so potentially raising FP ops are not dropped. */
        for (int a = 0; a < n_assigned; a++) {
            if (dag->nodes[assigned_nodes[a]].uses == 0 && assigned_nodes[a] != root_idx) {
                *reason = "dead-local";
                return false;
            }
        }
        /* Recompute exact consumer use counts across the DAG. */
        for (int i = 0; i < dag->count; i++) dag->nodes[i].uses = 0;
        for (int i = 0; i < dag->count; i++) {
            pj_arith_node *node = &dag->nodes[i];
            if (node->kind == PJ_ARITH_NODE_UNARY && node->left >= 0) {
                dag->nodes[node->left].uses++;
            } else if (node->kind == PJ_ARITH_NODE_BINARY || node->kind == PJ_ARITH_NODE_COMPARE) {
                if (node->left >= 0) dag->nodes[node->left].uses++;
                if (node->right >= 0) dag->nodes[node->right].uses++;
            } else if (node->kind == PJ_ARITH_NODE_SELECT) {
                if (node->cond >= 0) dag->nodes[node->cond].uses++;
                if (node->left >= 0) dag->nodes[node->left].uses++;
                if (node->right >= 0) dag->nodes[node->right].uses++;
            }
        }
        dag->nodes[root_idx].uses++;
    }
    dag->root = root_idx;
    dag->nnodes = dag->count;

    int n_literals = 0;
    int n_uniform_subs = 0;
    for (int i = 0; i < dag->count; i++) {
        pj_arith_node *node = &dag->nodes[i];
        if (node->kind == PJ_ARITH_NODE_LITERAL) {
            node->scalar_id = n_literals++;
        } else if (node->uniform && (node->kind == PJ_ARITH_NODE_UNARY ||
                   node->kind == PJ_ARITH_NODE_BINARY || node->kind == PJ_ARITH_NODE_UNIFORM_CONVERSION)) {
            node->scalar_id = n_uniform_subs++;
        }
    }
    dag->uniform_ops = n_uniform_subs;
    return true;
}

static void pj_arith_node_scalar_name(const pj_arith_dag *dag, int idx, char *buf, size_t cap) {
    const pj_arith_node *node = &dag->nodes[idx];
    if (node->kind == PJ_ARITH_NODE_LITERAL) {
        snprintf(buf, cap, "pj_c%d", node->scalar_id);
    } else if (node->kind == PJ_ARITH_NODE_UNIFORM_VAR) {
        snprintf(buf, cap, "pj_input_%d[0]", node->var_index);
    } else if (node->scalar_id >= 0) {
        snprintf(buf, cap, "pj_u%d", node->scalar_id);
    } else {
        snprintf(buf, cap, "0");
    }
}

static void pj_arith_emit_uniform_expr(const pj_arith_dag *dag, int idx, char *buf, size_t cap) {
    const pj_arith_node *node = &dag->nodes[idx];
    bool integer = pj_integer(dag->dtype);
    if (node->kind == PJ_ARITH_NODE_UNIFORM_CONVERSION) {
        snprintf(buf, cap, "((%s)pj_input_%d[0])", dag->var_type, node->var_index);
    } else if (node->kind == PJ_ARITH_NODE_UNARY) {
        char child_name[64];
        pj_arith_node_scalar_name(dag, node->left, child_name, sizeof(child_name));
        if (integer) {
            snprintf(buf, cap, "pj_%s(0ULL-(uint64_t)(%s))", dag->var_type, child_name);
        } else {
            snprintf(buf, cap, "-%s", child_name);
        }
    } else if (node->kind == PJ_ARITH_NODE_BINARY) {
        char left_name[64], right_name[64];
        pj_arith_node_scalar_name(dag, node->left, left_name, sizeof(left_name));
        pj_arith_node_scalar_name(dag, node->right, right_name, sizeof(right_name));
        const char *op_sym = (node->op == 0) ? "+" : (node->op == 1) ? "-" : (node->op == 2) ? "*" : "/";
        if (integer) {
            snprintf(buf, cap, "pj_%s((uint64_t)(%s) %s (uint64_t)(%s))",
                dag->var_type, left_name, op_sym, right_name);
        } else {
            snprintf(buf, cap, "%s %s %s", left_name, op_sym, right_name);
        }
    } else {
        pj_arith_node_scalar_name(dag, idx, buf, cap);
    }
}

static bool pj_arith_bridge_supported(const pj_arith_dag *dag) {
    if (!dag || dag->count <= 0 || dag->root < 0 || dag->root >= dag->count) return false;
    if (dag->nodes[dag->root].kind == PJ_ARITH_NODE_COMPARE && !pj_float(dag->dtype)) return false;
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *n = &dag->nodes[i];
        switch (n->kind) {
            case PJ_ARITH_NODE_VAR:
            case PJ_ARITH_NODE_UNIFORM_VAR:
            case PJ_ARITH_NODE_UNIFORM_CONVERSION:
            case PJ_ARITH_NODE_LITERAL:
                break;
            case PJ_ARITH_NODE_ARRAY_CONVERT:
                if (!pj_integer(dag->dtype) || !pj_integer(n->src_dtype)) return false;
                break;
            case PJ_ARITH_NODE_UNARY:
                if (n->op != 0) return false;
                break;
            case PJ_ARITH_NODE_BINARY:
                if (n->op < 0 || n->op > 3) return false;
                break;
            case PJ_ARITH_NODE_COMPARE:
                if (i != dag->root || !pj_float(dag->dtype)) return false;
                break;
            default:
                return false;
        }
    }
    return true;
}

static bool pj_emit_arith_bridge(const pj_arith_dag *dag, me_dsl_compiled_program *p, pj_text *out) {
    if (!pj_arith_bridge_supported(dag)) return false;
    if (!pj_append(out, "static int pj_unmasked(const void *const *inputs, void *restrict output, int64_t count) {\n"))
        return false;
    if (!pj_append(out, "    if (count <= 0) return 0;\n"))
        return false;
    if (!pj_append(out, "    const me_pj_arith_table *pj_t = (const me_pj_arith_table *)inputs[%d];\n",
                   p->n_inputs + ME_DSL_MENUDET_JIT_ARITH_OFF))
        return false;
    for (int i = 0; i < p->n_inputs; i++) {
        const char *type = pj_type(p->vars.dtypes[i]);
        if (!pj_append(out, "    const %s *pj_input_%d = (const %s *)inputs[%d];\n", type, i, type, i))
            return false;
    }
    bool comparison = dag->nodes[dag->root].kind == PJ_ARITH_NODE_COMPARE;
    int comparison_id = -1;
    if (comparison) {
        if (p->menudet_jit_ncomparisons == ME_DSL_MENUDET_JIT_BRIDGE_LIMIT) return false;
        comparison_id = p->menudet_jit_ncomparisons++;
        p->menudet_jit_comparisons[comparison_id] = dag->nodes[dag->root].expr;
    }
    const char *output_type = comparison ? "uint8_t" : dag->var_type;
    if (!pj_append(out, "    %s *out = (%s *)output;\n", output_type, output_type))
        return false;

    /* Literals */
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *node = &dag->nodes[i];
        if (node->kind == PJ_ARITH_NODE_LITERAL) {
            char val_str[128];
            const me_expr *n = node->expr;
            if (pj_float(dag->dtype)) {
                double val;
                if (dag->dtype == ME_FLOAT32) {
                    uint32_t u = (uint32_t)node->lit_bits;
                    float fv = 0.0f;
                    memcpy(&fv, &u, sizeof(fv));
                    val = (double)fv;
                } else {
                    memcpy(&val, &node->lit_bits, sizeof(val));
                }
                snprintf(val_str, sizeof(val_str), "((%s)%a)", dag->var_type, val);
            } else {
                snprintf(val_str, sizeof(val_str), "pj_%s(%lluULL)",
                         dag->var_type, (unsigned long long)node->lit_bits);
            }
            if (!pj_append(out, "    const %s pj_c%d = %s;\n", dag->var_type, node->scalar_id, val_str))
                return false;
        }
    }

    /* Uniform subtrees */
    for (int i = 0; i < dag->count; i++) {
        const pj_arith_node *node = &dag->nodes[i];
        if (node->uniform && (node->kind == PJ_ARITH_NODE_UNARY ||
            node->kind == PJ_ARITH_NODE_BINARY || node->kind == PJ_ARITH_NODE_UNIFORM_CONVERSION)) {
            char expr_str[256];
            pj_arith_emit_uniform_expr(dag, i, expr_str, sizeof(expr_str));
            if (!pj_append(out, "    const %s pj_u%d = ((volatile %s){ %s });\n",
                           dag->var_type, node->scalar_id, dag->var_type, expr_str))
                return false;
        }
    }

    /* Temporaries */
    for (int t = 0; t < dag->ntemps; t++) {
        if (!pj_append(out, "    %s pj_tmp%d[%d];\n", dag->carrier_type, t, dag->strip))
            return false;
    }

    /* Strip loop */
    if (!pj_append(out, "    for (int64_t s = 0; s < count; s += %d) {\n", dag->strip))
        return false;
    if (!pj_append(out, "        int n = (int)(count - s < %d ? count - s : %d);\n", dag->strip, dag->strip))
        return false;

    /* Inside strip loop */
    if (dag->nodes[dag->root].uniform && !comparison) {
        char scalar_name[64];
        pj_arith_node_scalar_name(dag, dag->root, scalar_name, sizeof(scalar_name));
        if (!pj_append(out, "        pj_t->%s_fill((%s)(%s), (%s *)(out + s), n);\n",
                       dag->carrier, dag->carrier_type, scalar_name, dag->carrier_type))
            return false;
    } else {
        for (int i = 0; i < dag->count; i++) {
            const pj_arith_node *node = &dag->nodes[i];
            if (node->uniform && node->kind != PJ_ARITH_NODE_COMPARE) continue;

            if (node->kind == PJ_ARITH_NODE_VAR) {
                if (i == dag->root) {
                    if (!pj_append(out, "        memcpy(out + s, pj_input_%d + s, (size_t)n * sizeof(%s));\n",
                                   node->var_index, dag->var_type))
                        return false;
                }
                continue;
            }

            char dst[64];
            if (i == dag->root) {
                snprintf(dst, sizeof(dst), "(%s *)(out + s)", dag->carrier_type);
            } else {
                snprintf(dst, sizeof(dst), "pj_tmp%d", node->temp_slot);
            }

            if (node->kind == PJ_ARITH_NODE_ARRAY_CONVERT) {
                if (!pj_append(out,
                    "        if (pj_t->integer_widen(%d, %d, pj_input_%d + s, %s, n)) return -1;\n",
                    (int)node->src_dtype,
                    (int)dag->dtype, node->var_index, dst)) return false;
                continue;
            }

            if (node->kind == PJ_ARITH_NODE_COMPARE) {
                char operands[2][96];
                int strides[2];
                for (int j=0; j<2; j++) {
                    int child_idx = j ? node->right : node->left;
                    const pj_arith_node *child = &dag->nodes[child_idx];
                    strides[j] = !child->uniform;
                    if (child->uniform) {
                        char scalar_name[64];
                        pj_arith_node_scalar_name(dag,child_idx,scalar_name,sizeof(scalar_name));
                        snprintf(operands[j],sizeof(operands[j]),"&%s",scalar_name);
                    } else if (child->kind == PJ_ARITH_NODE_VAR) {
                        snprintf(operands[j],sizeof(operands[j]),"pj_input_%d + s",child->var_index);
                    } else snprintf(operands[j],sizeof(operands[j]),"pj_tmp%d",child->temp_slot);
                }
                if (!pj_append(out,"        pj_t->%s_compare(inputs[%d], %s, %d, %s, %d, out+s, n);\n",
                    dag->carrier,p->n_inputs+ME_DSL_MENUDET_JIT_CMP_OFF+1+comparison_id,
                    operands[0],strides[0],operands[1],strides[1])) return false;
            } else if (node->kind == PJ_ARITH_NODE_UNARY) {
                char src[64];
                const pj_arith_node *child = &dag->nodes[node->left];
                if (child->kind == PJ_ARITH_NODE_VAR) {
                    snprintf(src, sizeof(src), "(const %s *)(pj_input_%d + s)", dag->carrier_type, child->var_index);
                } else {
                    snprintf(src, sizeof(src), "pj_tmp%d", child->temp_slot);
                }
                if (!pj_append(out, "        pj_t->%s_neg(%s, %s, n);\n", dag->carrier, src, dst))
                    return false;
            } else if (node->kind == PJ_ARITH_NODE_BINARY) {
                const char *op_name;
                switch (node->op) {
                    case 0: op_name = "PJ_ARITH_ADD"; break;
                    case 1: op_name = "PJ_ARITH_SUB"; break;
                    case 2: op_name = "PJ_ARITH_MUL"; break;
                    case 3: op_name = "PJ_ARITH_DIV"; break;
                    default: return false;
                }
                const pj_arith_node *l = &dag->nodes[node->left];
                const pj_arith_node *r = &dag->nodes[node->right];

                if (!l->uniform && !r->uniform) {
                    char left_src[64], right_src[64];
                    if (l->kind == PJ_ARITH_NODE_VAR) {
                        snprintf(left_src, sizeof(left_src), "(const %s *)(pj_input_%d + s)", dag->carrier_type, l->var_index);
                    } else {
                        snprintf(left_src, sizeof(left_src), "pj_tmp%d", l->temp_slot);
                    }
                    if (r->kind == PJ_ARITH_NODE_VAR) {
                        snprintf(right_src, sizeof(right_src), "(const %s *)(pj_input_%d + s)", dag->carrier_type, r->var_index);
                    } else {
                        snprintf(right_src, sizeof(right_src), "pj_tmp%d", r->temp_slot);
                    }
                    if (!pj_append(out, "        pj_t->%s_vv[%s](%s, %s, %s, n);\n",
                                   dag->carrier, op_name, left_src, right_src, dst))
                        return false;
                } else if (!l->uniform && r->uniform) {
                    char left_src[64], right_scalar[64];
                    if (l->kind == PJ_ARITH_NODE_VAR) {
                        snprintf(left_src, sizeof(left_src), "(const %s *)(pj_input_%d + s)", dag->carrier_type, l->var_index);
                    } else {
                        snprintf(left_src, sizeof(left_src), "pj_tmp%d", l->temp_slot);
                    }
                    pj_arith_node_scalar_name(dag, node->right, right_scalar, sizeof(right_scalar));
                    if (!pj_append(out, "        pj_t->%s_vs[%s](%s, (%s)(%s), %s, n);\n",
                                   dag->carrier, op_name, left_src, dag->carrier_type, right_scalar, dst))
                        return false;
                } else if (l->uniform && !r->uniform) {
                    char left_scalar[64], right_src[64];
                    pj_arith_node_scalar_name(dag, node->left, left_scalar, sizeof(left_scalar));
                    if (r->kind == PJ_ARITH_NODE_VAR) {
                        snprintf(right_src, sizeof(right_src), "(const %s *)(pj_input_%d + s)", dag->carrier_type, r->var_index);
                    } else {
                        snprintf(right_src, sizeof(right_src), "pj_tmp%d", r->temp_slot);
                    }
                    if (!pj_append(out, "        pj_t->%s_sv[%s]((%s)(%s), %s, %s, n);\n",
                                   dag->carrier, op_name, dag->carrier_type, left_scalar, right_src, dst))
                        return false;
                }
            }
        }
    }

    if (!pj_append(out, "    }\n    return 0;\n}\n"))
        return false;
    return true;
}

static bool pj_emit_ramp_bridge(const me_dsl_compiled_program *p, const char *start,
                                const char *step, const char *setup, pj_text *out) {
    const char *fn, *type;
    if (p->output_dtype == ME_INT64) {
        fn = "ramp_i64";
        type = "int64_t";
    } else if (p->output_dtype == ME_FLOAT32) {
        fn = "ramp_f32";
        type = "float";
    } else if (p->output_dtype == ME_FLOAT64) {
        fn = "ramp_f64";
        type = "double";
    } else return false;
    bool ok = pj_append(out,
        "static int pj_unmasked(const void *const *inputs, void *restrict output, int64_t count) {\n"
        "if (count <= 0) return 0;\n"
        "const me_pj_arith_table *pj_t = (const me_pj_arith_table *)inputs[%d];\n"
        "const int64_t *nd = (const int64_t *)inputs[%d];\n",
        p->n_inputs + ME_DSL_MENUDET_JIT_ARITH_OFF,
        p->n_inputs + ME_DSL_MENUDET_JIT_ND_OFF);
    if (!ok) return false;
    /* Scalar constructor arguments are represented as uniform input slots. */
    for (int i=0; i<p->n_inputs; i++) {
        const char *input_type = pj_type(p->vars.dtypes[i]);
        if (!input_type || !pj_append(out,
            "const %s *pj_input_%d = (const %s *)inputs[%d];\n",
            input_type, i, input_type, i)) return false;
        if (p->vars.uniform[i]) {
            if (!pj_append(out,
                "const %s pj_uni_%d = pj_input_%d[0];\n",
                input_type, i, i)) return false;
        }
    }
    if (setup && *setup) {
        ok = ok && pj_append(out,
            "#ifndef PJ_STATUS_CHECK\n"
            "#define PJ_STATUS_CHECK() do { if (pj_status) return pj_status; } while (0)\n"
            "#endif\n"
            "int pj_status = 0;\n%s", setup);
        if (!ok) return false;
    }
    if (p->compile_ndims <= 1) {
        return pj_append(out,
            "int64_t pj_origin = nd ? nd[2] : 0;\n"
            "if (nd && (pj_origin > nd[1] || count > nd[1] - pj_origin)) return -2;\n"
            "%s *out = (%s *)output;\n"
            "%s pj_start = (%s)(%s);\n"
            "%s pj_step = (%s)(%s);\n"
            "for (int64_t s = 0; s < count; ) {\n"
            "int n = (int)(count - s < 1073741824 ? count - s : 1073741824);\n"
            "pj_t->%s(pj_origin + s, pj_start, pj_step, out + s, n);\n"
            "s += n;\n"
            "}\nreturn 0;\n}\n",
            type, type,
            type, type, start,
            type, type, step,
            fn);
    }
    return pj_append(out,
        "int64_t pj_origin = 0, pj_stride = 1;\n"
        "_Bool pj_contig = 1;\n"
        "if (nd) {\n"
        "int64_t pj_nd = nd[0];\n"
        "for (int64_t d = pj_nd - 1; d >= 0; d--) {\n"
        "pj_origin += nd[1 + pj_nd + d] * pj_stride;\n"
        "pj_stride *= nd[1 + d];\n"
        "if (d > 0 && nd[1 + 2 * pj_nd + d] != nd[1 + d]) pj_contig = 0;\n"
        "}\n"
        "if (count > pj_stride - pj_origin) return -2;\n"
        "}\n"
        "%s *out = (%s *)output;\n"
        "if (pj_contig) {\n"
        "%s pj_start = (%s)(%s);\n"
        "%s pj_step = (%s)(%s);\n"
        "for (int64_t s = 0; s < count; ) {\n"
        "int n = (int)(count - s < 1073741824 ? count - s : 1073741824);\n"
        "pj_t->%s(pj_origin + s, pj_start, pj_step, out + s, n);\n"
        "s += n;\n"
        "}\nreturn 0;\n}\n"
        /* Traverse compact output one innermost row at a time. Decode outer
         * coordinates once per row, not once per lane, for every logical rank. */
        "if (nd && nd[0] >= 2) {\n"
        "%s pj_start = (%s)(%s);\n"
        "%s pj_step = (%s)(%s);\n"
        "int64_t rank = nd[0], cols = nd[1 + 3*rank - 1], rows = count / cols;\n"
        "for (int64_t r = 0; r < rows; r++) {\n"
        "int64_t row_origin = pj_origin, offset = r, stride = nd[rank];\n"
        "for (int64_t d = rank - 2; d >= 0; d--) {\n"
        "int64_t extent = nd[1 + 2*rank + d];\n"
        "row_origin += (offset %% extent) * stride;\n"
        "offset /= extent; stride *= nd[1 + d];\n"
        "}\n"
        "%s *row_out = out + r * cols;\n"
        "for (int64_t s = 0; s < cols; ) {\n"
        "int n = (int)(cols - s < 1073741824 ? cols - s : 1073741824);\n"
        "pj_t->%s(row_origin + s, pj_start, pj_step, row_out + s, n);\n"
        "s += n;\n"
        "}\n}\nreturn 0;\n}\n"
        "return -1;\n}\n",
        type, type,
        type, type, start, type, type, step, fn,
        type, type, start, type, type, step, type, fn);
}

#endif

/* Accelerated math backends own the numerical semantics of transcendental calls,
 * so a generated kernel that would bypass that dispatch must decline JIT. Programs
 * that never call a math function, including constant powers already lowered to
 * arithmetic, stay eligible. Their operands must still be checked recursively.
 * Depth failures are treated as "uses math" to keep the safe path. */
static bool pj_expr_uses_math(const me_dsl_compiled_program *p, const me_expr *n, int depth) {
    if (!n || depth > 128) return true;
    if (!IS_FUNCTION(n->type)) return false;
    int64_t exponent;
    bool constant_power = pj_constant_power(p,n,&exponent);
    if (me_menudet_math_name(n) && !constant_power) return true;
    const char *op = me_menudet_operator(n);
    if (op && (!strcmp(op, "**") || !strcmp(op, "pow")) && !constant_power) return true;
    int arity = ARITY(n->type);
    for (int i = 0; i < arity && i < 3; i++) {
        if (pj_expr_uses_math(p, n->parameters[i], depth + 1)) return true;
    }
    return false;
}

static bool pj_block_uses_math(const me_dsl_compiled_program *p, const me_dsl_compiled_block *block, int depth) {
    if (!block || depth > 64) return true;
    for (int i = 0; i < block->nstmts; i++) {
        const me_dsl_compiled_stmt *stmt = block->stmts[i];
        if (!stmt) continue;
        switch (stmt->kind) {
        case ME_DSL_STMT_ASSIGN:
            if (pj_expr_uses_math(p, stmt->as.assign.value.expr, 0)) return true;
            break;
        case ME_DSL_STMT_EXPR:
            if (pj_expr_uses_math(p, stmt->as.expr_stmt.expr.expr, 0)) return true;
            break;
        case ME_DSL_STMT_RETURN:
            if (pj_expr_uses_math(p, stmt->as.return_stmt.expr.expr, 0)) return true;
            break;
        case ME_DSL_STMT_PRINT:
            for (int j = 0; j < stmt->as.print_stmt.nargs; j++) {
                if (pj_expr_uses_math(p, stmt->as.print_stmt.args[j].expr, 0)) return true;
            }
            break;
        case ME_DSL_STMT_IF:
            if (pj_expr_uses_math(p, stmt->as.if_stmt.cond.expr, 0) ||
                pj_block_uses_math(p, &stmt->as.if_stmt.then_block, depth + 1) ||
                pj_block_uses_math(p, &stmt->as.if_stmt.else_block, depth + 1)) return true;
            for (int j = 0; j < stmt->as.if_stmt.n_elifs; j++) {
                if (pj_block_uses_math(p, &stmt->as.if_stmt.elif_branches[j].block, depth + 1)) return true;
            }
            break;
        case ME_DSL_STMT_FOR:
            if (pj_expr_uses_math(p, stmt->as.for_loop.start.expr, 0) ||
                pj_expr_uses_math(p, stmt->as.for_loop.stop.expr, 0) ||
                pj_expr_uses_math(p, stmt->as.for_loop.step.expr, 0) ||
                pj_block_uses_math(p, &stmt->as.for_loop.body, depth + 1)) return true;
            break;
        case ME_DSL_STMT_WHILE:
            if (pj_expr_uses_math(p, stmt->as.while_loop.cond.expr, 0) ||
                pj_block_uses_math(p, &stmt->as.while_loop.body, depth + 1)) return true;
            break;
        default:
            break;
        }
    }
    return false;
}

/* Keep strict JIT qualification identical for direct SIMD and generated C. */
static bool pj_compiler_flags_allowed(void) {
    const char *flags = me_jit_option_value("CFLAGS"), *tcc = getenv("ME_DSL_JIT_TCC_OPTIONS");
    bool optimization_only = flags && (!strcmp(flags, "-O0") || !strcmp(flags, "-O1") ||
        !strcmp(flags, "-O2") || !strcmp(flags, "-O3") || !strcmp(flags, "-Os") || !strcmp(flags, "-Og"));
    return (!flags || !*flags || optimization_only) && (!tcc || !*tcc);
}

static void pj_prepare_source(me_dsl_compiled_program *p, const pj_constants *constants) {
    if (p) dsl_tracef("menudet jit prepare: request=%d profile=%d",p->jit_request_mode,p->semantic_profile);
    /* Elementwise statements, lane-local loops, and audited float reductions. ND logical
     * context is supported through lane-local reserved index recomputation. */
    if (!p || p->semantic_profile != ME_DSL_PROFILE_MENUDET_0_1 ||
        p->jit_request_mode != ME_JIT_ON ||
        p->compile_ndims < 0 || p->compile_ndims > ME_DSL_MAX_NDIM ||
        !p->guaranteed_return || p->vars.count > ME_MAX_VARS ||
        !pj_type(p->output_dtype)) {
        if (p) dsl_tracef("menudet jit ineligible: request=%d statements=%d rank=%d",p->jit_request_mode,p->block.nstmts,p->compile_ndims);
        return;
    }
    if ((p->math_backend == ME_DSL_MATH_SLEEF || p->math_backend == ME_DSL_MATH_ACCELERATE) &&
        pj_block_uses_math(p, &p->block, 0)) {
        /* Generated kernels are fused per lane; their scalar callback bridge
         * would pay one lane-packing dispatch per element. The bounded vector
         * interpreter already batches the same math policy over tiles and is the
         * documented optional-JIT fallback for accelerated backends. Programs
         * without math calls keep JIT: the library cannot change their results. */
        dsl_tracef("menudet jit ineligible: accelerated math uses bounded vector interpretation");
        return;
    }
    bool scalar = p->output_is_scalar;
    int reduction_count = 0;
    if (scalar && (!pj_scalar_block(&p->block,&reduction_count,0) || !reduction_count)) {
        dsl_tracef("menudet jit ineligible: unsupported scalar recipe");
        return;
    }
    for (int i = 0; i < p->n_inputs; i++) if (!pj_type(p->vars.dtypes[i])) {
        dsl_tracef("menudet jit ineligible: unsupported input dtype"); return;
    }
    /* User compiler switches can override strict flags, so fail closed rather
     * than claim qualification under arbitrary host toolchain configuration. */
    if (!pj_compiler_flags_allowed()) {
        dsl_tracef("menudet jit ineligible: explicit compiler flags");
        return;
    }
    bool defined[ME_MAX_VARS] = {false};
    pj_text body = {0};
    p->menudet_jit_ncomparisons = p->menudet_jit_nmath = 0;
    p->menudet_jit_nmath2 = p->menudet_jit_npreds = p->menudet_jit_niops = 0;
    p->menudet_jit_nmath3 = 0;
    p->menudet_jit_nchecked = 0;
    for (int i = 0; i < p->n_locals; i++) {
        int index = p->local_var_indices[i];
        if (scalar && !p->vars.uniform[index]) {
            if (!pj_type(p->vars.dtypes[index]) || !pj_append(&body,
                "volatile %s *local_%d = (%s *)((void *const *)inputs[%d])[%d];\n",
                pj_type(p->vars.dtypes[index]),index,pj_type(p->vars.dtypes[index]),
                p->n_inputs+ME_DSL_MENUDET_JIT_LOCALS_OFF,i)) {
                free(body.text);
                dsl_tracef("menudet jit ineligible: scalar scratch declaration");
                return;
            }
            continue;
        }
        /* A dead floating-point assignment can still raise observable FP
         * flags. On optimizing host compilers, keep locals non-volatile so
         * loop-carried values stay in registers and emit a volatile sink on
         * each assignment instead; MiniCC does not eliminate dead stores. */
        me_dtype dtype = p->vars.dtypes[index];
        if (!pj_type(dtype) ||
            !pj_append(&body,"%s local_%d;\n",pj_type(dtype),index)) {
            free(body.text);
            dsl_tracef("menudet jit ineligible: local declaration");
            return;
        }
    }
    int next_label = 0, next_temp = 0;
    pj_flow flow = {&next_label,&next_temp,-1};
    int unroll_budget=256;
    pj_constants bounded_constants=constants ? *constants : (pj_constants){0};
    bounded_constants.unroll_budget=&unroll_budget;
    pj_text uniform_setup = {0};
    if (!scalar) {
        bounded_constants.uniform_setup = &uniform_setup;
    }
    bool lowered;
    /* Scalar loops need the ND preamble; lower them after constructing it. */
    lowered = scalar || pj_block(p,&p->block,defined,&body,0,&bounded_constants,flow);
    if (!lowered) {
        free(body.text);
        free(uniform_setup.text);
        dsl_tracef("menudet jit ineligible: unsupported typed statements");
        return;
    }
#ifdef __EMSCRIPTEN__
    /* The initial wasm ABI supports only elementwise source with all operations
     * emitted inline. Host callbacks and pointer-table scratch state are not
     * menudet across the independently instantiated wasm module. */
    if (scalar || p->uses_i_mask || p->uses_n_mask || p->uses_ndim ||
        p->uses_flat_idx || p->menudet_jit_nchecked || p->menudet_jit_niops ||
        p->menudet_jit_ncomparisons || p->menudet_jit_npreds || p->menudet_jit_nmath ||
        p->menudet_jit_nmath2 || p->menudet_jit_nmath3) {
        free(body.text);
        free(uniform_setup.text);
        dsl_tracef("menudet jit ineligible: wasm32 first slice requires bridge-free elementwise kernel");
        return;
    }
#endif
    /* Lane-local ND index recomputation, range-checked like the interpreter's
     * logical traversal. Masked lanes are skipped before this preamble. */
    pj_text preamble = {0};
    char nd_decl[96] = "";
    bool uses_nd = (p->uses_i_mask || p->uses_n_mask || p->uses_ndim || p->uses_flat_idx);
    if (uses_nd) {
        snprintf(nd_decl,sizeof(nd_decl),
            "const int64_t *nd = (const int64_t *)inputs[%d];\n",
            p->n_inputs + ME_DSL_MENUDET_JIT_ND_OFF);
        bool ok = pj_append(&preamble, "int64_t jit_bad = 0;\n");
        for (int d = 0; d < ME_DSL_MAX_NDIM; d++) {
            if (p->uses_i_mask & (1 << d)) ok = ok && pj_append(&preamble, "int64_t coord_%d = 0;\n", d);
        }
        if (p->uses_flat_idx) ok = ok && pj_append(&preamble, "int64_t flat = 0;\n");
        /* A one-dimensional flat index is just origin + lane. Avoid the
         * general mixed-radix coordinate loop (including division/modulo)
         * for the common ramp kernel. Keep the generic checked path for
         * every other reserved-index combination and rank. */
        bool flat_1d = p->uses_flat_idx && p->compile_ndims == 1 &&
            !p->uses_i_mask && !p->uses_n_mask && !p->uses_ndim;
        if (flat_1d) {
            ok = ok && pj_append(&preamble,
                "if (nd) { flat = nd[2] + i; if (i >= nd[1] - nd[2]) jit_bad = 1; } else flat = 0;\n"
                "if (jit_bad) return -2;\n");
        } else {
            ok = ok && pj_append(&preamble,
                "if (nd) { int64_t jit_off = i, jit_stride = 1; int jit_nd = (int)nd[0];\n"
                "for (int jit_d = jit_nd - 1; jit_d >= 0; jit_d--) {\n"
                "int64_t jit_ext = nd[1+2*jit_nd+jit_d];\n"
                "int64_t jit_rem = nd[1+jit_d]-nd[1+jit_nd+jit_d];\n"
                "int64_t jit_rel = jit_ext > 0 ? jit_off %% jit_ext : 0;\n"
                "jit_off = jit_ext > 0 ? jit_off / jit_ext : 0;\n"
                "int64_t jit_coord = nd[1+jit_nd+jit_d] + jit_rel;\n"
                "if (jit_rel >= jit_rem) jit_bad = 1;\n");
            for (int d = 0; d < ME_DSL_MAX_NDIM; d++) {
                if (p->uses_i_mask & (1 << d)) {
                    ok = ok && pj_append(&preamble, "if (jit_d == %d) coord_%d = jit_coord;\n", d, d);
                }
            }
            if (p->uses_flat_idx) {
                ok = ok && pj_append(&preamble, "flat += jit_coord * jit_stride; jit_stride *= nd[1+jit_d];\n");
            }
            ok = ok && pj_append(&preamble, "}\n}\nif (jit_bad) return -2;\n");
        }
        if (!ok) {
            dsl_tracef("menudet jit ineligible: ND preamble");
            free(preamble.text);
            free(body.text);
            free(uniform_setup.text);
            return;
        }
    }
    if (scalar) {
        pj_constants scalar_constants = constants ? *constants : (pj_constants){0};
        scalar_constants.scalar_phase = true;
        scalar_constants.nd_preamble = preamble.text;
        if (!pj_block(p,&p->block,defined,&body,0,&scalar_constants,flow)) {
            free(preamble.text);
            free(body.text);
            dsl_tracef("menudet jit ineligible: unsupported scalar recipe");
            return;
        }
    }
    pj_text input_declarations = {0}, unmasked_body = {0};
    bool declarations_ok = true;
    for (int i=0; i<p->n_inputs; i++) {
        const char *type = pj_type(p->vars.dtypes[i]);
        declarations_ok = declarations_ok && type && pj_append(&input_declarations,
            "const %s *pj_input_%d = (const %s *)inputs[%d];\n",type,i,type,i);
        if (p->vars.uniform[i]) {
            declarations_ok = declarations_ok && type && pj_append(&input_declarations,
                "const %s pj_uni_%d = pj_input_%d[0];\n",type,i,i);
        }
    }
    /* Pointer-table reads must be outside byte-output loops: a char store may
     * otherwise alias inputs[] and force a reload on every lane. Separate
     * unmasked/masked functions also make vectorization independent of loop
     * unswitching heuristics, without duplicating function-scoped goto labels. */
    const char *skip = "if (mask && !mask[i]) continue;\n";
    const char *scan = body.text ? body.text : "", *found;
    while ((found=strstr(scan,skip)) != NULL) {
        declarations_ok = declarations_ok && pj_append(&unmasked_body,"%.*s",(int)(found-scan),scan);
        scan = found+strlen(skip);
    }
    declarations_ok = declarations_ok && pj_append(&unmasked_body,"%s",scan);
    if (!declarations_ok) {
        dsl_tracef("menudet jit ineligible: input declarations");
        free(input_declarations.text); free(uniform_setup.text); free(unmasked_body.text); free(body.text); free(preamble.text);
        return;
    }
    bool use_arith_bridge = false;
    bool use_ramp_bridge = false;
    pj_text unmasked_bridge = {0};
    const char *arith_rejection_reason = NULL;

#ifndef __EMSCRIPTEN__
    if ((p->compiler == ME_DSL_COMPILER_LIBTCC || p->compiler == ME_DSL_COMPILER_CC) && !scalar &&
        p->block.nstmts == 1 && p->block.stmts[0]->kind == ME_DSL_STMT_RETURN) {
        const me_expr *ramp_start = NULL, *ramp_step = NULL;
        me_dsl_ramp_kind ramp_kind = ME_DSL_RAMP_NONE;
        const me_expr *root = p->block.stmts[0]->as.return_stmt.expr.expr;
        if (dsl_menudet_match_ramp(p, root, &ramp_start, &ramp_step, &ramp_kind) &&
            ((ramp_kind == ME_DSL_RAMP_I64 && p->output_dtype == ME_INT64) ||
             ramp_kind == ME_DSL_RAMP_F32 || ramp_kind == ME_DSL_RAMP_F64)) {
            pj_text scalar_setup = {0};
            int scalar_temp = 0;
            char *start_expr = pj_expr(p, ramp_start, defined, 0, constants, &scalar_setup, &scalar_temp);
            char *step_expr = pj_expr(p, ramp_step, defined, 0, constants, &scalar_setup, &scalar_temp);
            if (start_expr && step_expr &&
                pj_emit_ramp_bridge(p, start_expr, step_expr, scalar_setup.text, &unmasked_bridge)) {
                use_ramp_bridge = true;
                dsl_tracef("menudet jit affine ramp bridge: dtype=%s compiler=%s",
                    pj_type(p->output_dtype), p->compiler == ME_DSL_COMPILER_LIBTCC ? "tcc" : "cc");
            }
            free(start_expr);
            free(step_expr);
            free(scalar_setup.text);
        }
    }
    pj_arith_dag arith_dag = {0};
    if (p->compiler == ME_DSL_COMPILER_LIBTCC && !scalar &&
        p->block.nstmts >= 1 && !p->uses_ndim && !p->uses_flat_idx &&
        !p->uses_i_mask && !p->uses_n_mask) {
        if (!pj_arith_bridge_enabled()) {
            arith_rejection_reason = "disabled";
        } else if (p->fp_mode != ME_DSL_FP_STRICT) {
            arith_rejection_reason = "non-strict-fp";
        } else if (pj_match_arith_block(&arith_dag, p, &arith_rejection_reason) &&
                   pj_arith_bridge_supported(&arith_dag) &&
                   pj_arith_assign_temp_slots(&arith_dag, &arith_rejection_reason)) {
            if (pj_emit_arith_bridge(&arith_dag, p, &unmasked_bridge)) {
                use_arith_bridge = true;
            }
        }
        if (use_arith_bridge) {
            dsl_tracef("menudet jit arithmetic bridge: dtype=%s nodes=%d temps=%d uniform_ops=%d compiler=tcc",
                pj_type(arith_dag.dtype), arith_dag.nnodes, arith_dag.ntemps, arith_dag.uniform_ops);
        } else if (arith_rejection_reason) {
            dsl_tracef("menudet jit arithmetic bridge rejected: reason=%s", arith_rejection_reason);
        }
    }
    p->menudet_jit_has_arith_bridge = use_arith_bridge;
    p->menudet_jit_has_ramp_bridge = use_ramp_bridge;
    p->menudet_jit_arith_ntemps = use_arith_bridge ? (uint8_t)arith_dag.ntemps : 0;
    p->menudet_jit_arith_nnodes = use_arith_bridge ? (uint16_t)arith_dag.nnodes : 0;
#else
    p->menudet_jit_has_arith_bridge = false;
    p->menudet_jit_has_ramp_bridge = false;
    p->menudet_jit_arith_ntemps = 0;
    p->menudet_jit_arith_nnodes = 0;
#endif

    size_t capacity = 2*(body.used + preamble.used + input_declarations.used +
        uniform_setup.used + unmasked_bridge.used) + 32768;
    char *source = malloc(capacity);
    me_dsl_jit_ir_program *ir = calloc(1,sizeof(*ir));
    if (!source || !ir) {
        free(preamble.text);
        free(body.text);
        free(source);
        free(ir);
        free(input_declarations.text);
        free(unmasked_body.text);
        free(unmasked_bridge.text);
        free(uniform_setup.text);
        return;
    }
    ir->nparams = p->n_inputs;
    ir->param_dtypes = calloc(p->n_inputs ? p->n_inputs : 1,sizeof(me_dtype));
    ir->params = calloc(p->n_inputs ? p->n_inputs : 1,sizeof(char *));
    if (!ir->param_dtypes || !ir->params) {
        free(preamble.text);
        free(body.text);
        free(source);
        me_dsl_jit_ir_free(ir);
        free(input_declarations.text);
        free(unmasked_body.text);
        free(unmasked_bridge.text);
        free(uniform_setup.text);
        return;
    }
    for (int i = 0; i < p->n_inputs; i++) ir->param_dtypes[i] = p->vars.dtypes[i];
    const char *entry_count_type = "int64_t";
    const char *unmasked_loop = "for (int64_t i=0; i<count; i++) {\n";
    const char *masked_loop = "for (int64_t i=0; i<count; i++) { if (mask && !mask[i]) continue;\n";
    const char *loop_close = "pj_lane_done: ; }";
#ifdef __EMSCRIPTEN__
    /* Keep counts and address induction on wasm32 i32. Use a single-header
     * while loop so TCC's wasm32 backend emits structured loop/br_if control
     * flow instead of falling back to the br_table state-machine dispatcher. */
    entry_count_type = "int";
    unmasked_loop = "{ int i=0; while (i<count) {\n";
    masked_loop = "{ int i=0; while (i<count) { if (mask && !mask[i]) goto pj_lane_done;\n";
    loop_close = "pj_lane_done: i++; } }";
#endif

    const char *status_macro = (p->menudet_jit_nchecked || p->menudet_jit_niops) ?
        "#undef PJ_STATUS_CHECK\n#define PJ_STATUS_CHECK() do { if (pj_status) return pj_status; } while (0)\n" :
        "#undef PJ_STATUS_CHECK\n#define PJ_STATUS_CHECK() ((void)0)\n";

    pj_text unmasked_func = {0};
    if (use_arith_bridge || use_ramp_bridge) {
        pj_append(&unmasked_func, "%s", unmasked_bridge.text);
    } else {
        pj_append(&unmasked_func,
            "static int pj_unmasked(const void *const *inputs, void *restrict output, %s count) {\n"
            "%s"
            "const unsigned char *mask = 0;\n"
            "const int64_t pj_cap = *(const int64_t *)inputs[%d];\n"
            "int pj_status = 0;\n"
            "%s"
            "%s"
            "%s"
            "%s"
            "%s"
            "%s"
            "%s %s return 0; }\n",
            entry_count_type,
            scalar ? "" : "if (count <= 0) return 0;\n",
            p->n_inputs + ME_DSL_MENUDET_JIT_CAP_OFF,
            status_macro,
            input_declarations.text ? input_declarations.text : "",
            uniform_setup.text ? uniform_setup.text : "",
            nd_decl,
            scalar ? "" : unmasked_loop,
            scalar ? "" : (preamble.text ? preamble.text : ""), unmasked_body.text,
            scalar ? "" : loop_close);
    }

    const char *arith_table_decl = (use_arith_bridge || use_ramp_bridge) ?
        "typedef struct me_pj_arith_table {\n"
        "    void (*f64_vv[4])(const double *, const double *, double *restrict, int);\n"
        "    void (*f64_vs[4])(const double *, double, double *restrict, int);\n"
        "    void (*f64_sv[4])(double, const double *, double *restrict, int);\n"
        "    void (*f64_neg)(const double *, double *restrict, int);\n"
        "    void (*f64_fill)(double, double *restrict, int);\n"
        "    void (*f32_vv[4])(const float *, const float *, float *restrict, int);\n"
        "    void (*f32_vs[4])(const float *, float, float *restrict, int);\n"
        "    void (*f32_sv[4])(float, const float *, float *restrict, int);\n"
        "    void (*f32_neg)(const float *, float *restrict, int);\n"
        "    void (*f32_fill)(float, float *restrict, int);\n"
        "    void (*u8_vv[3])(const uint8_t *, const uint8_t *, uint8_t *restrict, int);\n"
        "    void (*u8_vs[3])(const uint8_t *, uint8_t, uint8_t *restrict, int);\n"
        "    void (*u8_sv[3])(uint8_t, const uint8_t *, uint8_t *restrict, int);\n"
        "    void (*u8_neg)(const uint8_t *, uint8_t *restrict, int);\n"
        "    void (*u8_fill)(uint8_t, uint8_t *restrict, int);\n"
        "    void (*u16_vv[3])(const uint16_t *, const uint16_t *, uint16_t *restrict, int);\n"
        "    void (*u16_vs[3])(const uint16_t *, uint16_t, uint16_t *restrict, int);\n"
        "    void (*u16_sv[3])(uint16_t, const uint16_t *, uint16_t *restrict, int);\n"
        "    void (*u16_neg)(const uint16_t *, uint16_t *restrict, int);\n"
        "    void (*u16_fill)(uint16_t, uint16_t *restrict, int);\n"
        "    void (*u32_vv[3])(const uint32_t *, const uint32_t *, uint32_t *restrict, int);\n"
        "    void (*u32_vs[3])(const uint32_t *, uint32_t, uint32_t *restrict, int);\n"
        "    void (*u32_sv[3])(uint32_t, const uint32_t *, uint32_t *restrict, int);\n"
        "    void (*u32_neg)(const uint32_t *, uint32_t *restrict, int);\n"
        "    void (*u32_fill)(uint32_t, uint32_t *restrict, int);\n"
        "    void (*u64_vv[3])(const uint64_t *, const uint64_t *, uint64_t *restrict, int);\n"
        "    void (*u64_vs[3])(const uint64_t *, uint64_t, uint64_t *restrict, int);\n"
        "    void (*u64_sv[3])(uint64_t, const uint64_t *, uint64_t *restrict, int);\n"
        "    void (*u64_neg)(const uint64_t *, uint64_t *restrict, int);\n"
        "    void (*u64_fill)(uint64_t, uint64_t *restrict, int);\n"
        "    void (*ramp_i64)(int64_t, int64_t, int64_t, int64_t *restrict, int);\n"
        "    void (*ramp_f32)(int64_t, float, float, float *restrict, int);\n"
        "    void (*ramp_f64)(int64_t, double, double, double *restrict, int);\n"
        "    void (*f32_compare)(const void *, const float *, int, const float *, int, uint8_t *restrict, int);\n"
        "    void (*f64_compare)(const void *, const double *, int, const double *, int, uint8_t *restrict, int);\n"
        "    int (*integer_widen)(int, int, const void *, void *restrict, int);\n"
        "} me_pj_arith_table;\n"
        "#define PJ_ARITH_ADD 0\n"
        "#define PJ_ARITH_SUB 1\n"
        "#define PJ_ARITH_MUL 2\n"
        "#define PJ_ARITH_DIV 3\n"
        "extern void *memcpy(void *, const void *, size_t);\n"
        : "";

    const char *libm_decls = (p->menudet_jit_nmath > 0 || p->menudet_jit_nmath2 > 0) ?
        "extern double fabs(double);\nextern float fabsf(float);\n"
        "extern double sqrt(double);\nextern float sqrtf(float);\n"
        "extern double floor(double);\nextern float floorf(float);\n"
        "extern double ceil(double);\nextern float ceilf(float);\n"
        "extern double trunc(double);\nextern float truncf(float);\n"
        "extern double exp(double);\nextern float expf(float);\n"
        "extern double exp2(double);\nextern float exp2f(float);\n"
        "extern double expm1(double);\nextern float expm1f(float);\n"
        "extern double log(double);\nextern float logf(float);\n"
        "extern double log10(double);\nextern float log10f(float);\n"
        "extern double log1p(double);\nextern float log1pf(float);\n"
        "extern double log2(double);\nextern float log2f(float);\n"
        "extern double sin(double);\nextern float sinf(float);\n"
        "extern double cos(double);\nextern float cosf(float);\n"
        "extern double tan(double);\nextern float tanf(float);\n"
        "extern double sinh(double);\nextern float sinhf(float);\n"
        "extern double cosh(double);\nextern float coshf(float);\n"
        "extern double tanh(double);\nextern float tanhf(float);\n"
        "extern double asin(double);\nextern float asinf(float);\n"
        "extern double acos(double);\nextern float acosf(float);\n"
        "extern double atan(double);\nextern float atanf(float);\n"
        "extern double asinh(double);\nextern float asinhf(float);\n"
        "extern double acosh(double);\nextern float acoshf(float);\n"
        "extern double atanh(double);\nextern float atanhf(float);\n"
        "extern double cbrt(double);\nextern float cbrtf(float);\n"
        "extern double erf(double);\nextern float erff(float);\n"
        "extern double erfc(double);\nextern float erfcf(float);\n"
        "extern double lgamma(double);\nextern float lgammaf(float);\n"
        "extern double tgamma(double);\nextern float tgammaf(float);\n"
        "extern double atan2(double, double);\nextern float atan2f(float, float);\n"
        "extern double hypot(double, double);\nextern float hypotf(float, float);\n"
        "extern double copysign(double, double);\n"
        "extern double fdim(double, double);\nextern float fdimf(float, float);\n"
        "extern double fmod(double, double);\nextern float fmodf(float, float);\n"
        "extern double nextafter(double, double);\nextern float nextafterf(float, float);\n"
        "extern double pow(double, double);\nextern float powf(float, float);\n"
        : "";

    int used = snprintf(source,capacity,
        "/* menudet-1.1 lowering-r35 integral-math arith-bridge abi-r12 */\n"
        "#if defined(__INT64_TYPE__) && defined(__SIZE_TYPE__) && defined(__UINTPTR_TYPE__)\n"
        "typedef signed char int8_t;\n"
        "typedef short int16_t;\n"
        "typedef int int32_t;\n"
        "typedef __INT64_TYPE__ int64_t;\n"
        "typedef unsigned char uint8_t;\n"
        "typedef unsigned short uint16_t;\n"
        "typedef unsigned int uint32_t;\n"
        "typedef unsigned __INT64_TYPE__ uint64_t;\n"
        "typedef __SIZE_TYPE__ size_t;\n"
        "typedef __UINTPTR_TYPE__ uintptr_t;\n"
        "#define INT_MAX 2147483647\n"
        "#define INT_MIN (-INT_MAX - 1)\n"
        "#define INT64_MAX ((int64_t)((~(uint64_t)0) >> 1))\n"
        "#define INT64_MIN (-INT64_MAX - 1)\n"
        "#define UINT64_MAX (~(uint64_t)0)\n"
        "#define UINT32_C(x) ((uint32_t)(x##U))\n"
        "#define UINT64_C(x) ((uint64_t)(x##ULL))\n"
        "#else\n"
        "#include <stdint.h>\n"
        "#include <limits.h>\n"
        "#include <string.h>\n"
        "#endif\n"
        "%s"
        "typedef _Bool (*pj_cmp)(const void *,double,double);\n"
        "typedef double (*pj_math)(const void *,double);\n"
        "typedef double (*pj_math2)(const void *,double,double);\n"
        "typedef double (*pj_libm)(double);\n"
        "typedef double (*pj_libm2)(double,double);\n"
        "typedef float (*pj_libmf)(float);\n"
        "typedef float (*pj_libm2f)(float,float);\n"
        "typedef double (*pj_libm3)(double,double,double);\n"
        "typedef float (*pj_libm3f)(float,float,float);\n"
        "typedef double (*pj_ldexpd)(double,int);\n"
        "typedef float (*pj_ldexpf)(float,int);\n"
        "typedef _Bool (*pj_predf)(float);\n"
        "typedef _Bool (*pj_predd)(double);\n"
        "typedef _Bool (*pj_pred)(const void *,double);\n"
        "typedef uint64_t (*pj_iop)(const void *,uint64_t,uint64_t,int *);\n"
        "typedef uint64_t (*pj_checked)(const void *,uint64_t,uint64_t,uint64_t,int *);\n"
        "%s"
        "#define pj_pack_f32(x) ((uint64_t)((union { float f; uint32_t u; }){ .f = (x) }).u)\n"
        "#define pj_pack_f64(x) (((union { double f; uint64_t u; }){ .f = (x) }).u)\n"
        "#define pj_unpack_f32(x) (((union { uint32_t u; float f; }){ .u = (uint32_t)(x) }).f)\n"
        "#define pj_unpack_f64(x) (((union { uint64_t u; double f; }){ .u = (uint64_t)(x) }).f)\n"
        "#define PJ_SIGNED(S,U,x) (((union { U u; S s; }){ .u = (U)(x) }).s)\n"
        "#define pj_int8_t(x) PJ_SIGNED(int8_t,uint8_t,x)\n"
        "#define pj_int16_t(x) PJ_SIGNED(int16_t,uint16_t,x)\n"
        "#define pj_int32_t(x) PJ_SIGNED(int32_t,uint32_t,x)\n"
        "#define pj_int64_t(x) PJ_SIGNED(int64_t,uint64_t,x)\n"
        "#define pj_uint8_t(x) ((uint8_t)(x))\n"
        "#define pj_uint16_t(x) ((uint16_t)(x))\n"
        "#define pj_uint32_t(x) ((uint32_t)(x))\n"
        "#define pj_uint64_t(x) ((uint64_t)(x))\n"
        "%s"
        "static int pj_masked(const void *const *inputs, void *restrict output, %s count) {\n"
        "%s"
        "const unsigned char *mask = inputs[%d];\n"
        "const int64_t pj_cap = *(const int64_t *)inputs[%d];\nint pj_status = 0;\n"
        "%s"
        "%s%s%s%s%s%s %s return 0; }\n"
        "int %s(const void *const *inputs, void *output, %s count) {\n"
        "if (count < 0) return -1;\n"
        "return inputs[%d] ? pj_masked(inputs,output,count) : pj_unmasked(inputs,output,count); }\n",
        libm_decls,
        arith_table_decl,
        unmasked_func.text ? unmasked_func.text : "",
        entry_count_type,
        scalar ? "" : "if (count <= 0) return 0;\n",
        p->n_inputs,p->n_inputs+ME_DSL_MENUDET_JIT_CAP_OFF,
        status_macro,
        input_declarations.text ? input_declarations.text : "",
        uniform_setup.text ? uniform_setup.text : "",
        nd_decl,
        scalar ? "" : masked_loop,
        scalar ? "" : (preamble.text ? preamble.text : ""),body.text,
        scalar ? "" : loop_close,ME_DSL_JIT_SYMBOL_NAME,entry_count_type,p->n_inputs);
    /* The assembled source owns copies, not these temporary builder buffers. */
    free(body.text);
    free(preamble.text);
    free(input_declarations.text);
    free(uniform_setup.text);
    free(unmasked_body.text);
    free(unmasked_func.text);
    free(unmasked_bridge.text);
    if (used < 0 || (size_t)used >= capacity) {
        dsl_tracef("menudet jit ineligible: generated source exceeds capacity");
        free(source); me_dsl_jit_ir_free(ir); return;
    }
    p->jit_ir = ir;
    p->jit_c_source = source;
#ifdef __EMSCRIPTEN__
    p->jit_menudet_wasm_source = true;
#endif
    p->jit_nparams = p->n_inputs;
    uint64_t hash = UINT64_C(1469598103934665603);
    for (const unsigned char *c = (const unsigned char *)source; *c; c++) {
        hash ^= *c; hash *= UINT64_C(1099511628211);
    }
    p->jit_ir_fingerprint = hash;
}

void dsl_menudet_prepare_jit_source(me_dsl_compiled_program *p) {
    const me_math_dispatch *previous = me_math_dispatch_set(p ? &p->math_dispatch : NULL);
    pj_prepare_source(p, NULL);
    me_math_dispatch_set(previous);
}

void dsl_menudet_prepare_jit_constants_source(me_dsl_compiled_program *p,
    const int64_t *values, const bool *known) {
    if (!p || !values || !known || p->jit_c_source || p->jit_ir) return;
    pj_constants constants = {.values = values, .known = known, .count = p->n_inputs};
    const me_math_dispatch *previous = me_math_dispatch_set(&p->math_dispatch);
    pj_prepare_source(p, &constants);
    me_math_dispatch_set(previous);
}

void dsl_menudet_prepare_jit_constants(me_dsl_compiled_program *p,
    const int64_t *values, const bool *known) {
    if (!p || !values || !known || p->jit_c_source || p->jit_ir) return;
    dsl_menudet_prepare_jit_constants_source(p, values, known);
    dsl_try_prepare_jit_runtime(p);
}

#ifndef __EMSCRIPTEN__
bool dsl_menudet_match_expr_dag(pj_arith_dag *dag, const me_dsl_compiled_program *p,
                                const me_expr *expr, const char **reason) {
    if (!dag || !p || !expr) {
        if (reason) *reason = "invalid";
        return false;
    }
    const char *local_reason = NULL;
    const char **rp = reason ? reason : &local_reason;
    memset(dag, 0, sizeof(*dag));
    bool comparison = is_comparison_node(expr) && expr->dtype == ME_BOOL && ARITY(expr->type) == 2;
    dag->dtype = comparison ? ((const me_expr *)expr->parameters[0])->dtype : expr->dtype;
    if (dag->dtype == ME_FLOAT64) {
        dag->carrier = "f64"; dag->carrier_type = "double"; dag->var_type = "double"; dag->strip = 512;
    } else if (dag->dtype == ME_FLOAT32) {
        dag->carrier = "f32"; dag->carrier_type = "float"; dag->var_type = "float"; dag->strip = 1024;
    } else if (dag->dtype == ME_INT64 || dag->dtype == ME_UINT64) {
        dag->carrier = "u64"; dag->carrier_type = "uint64_t"; dag->var_type = pj_type(dag->dtype); dag->strip = 512;
    } else if (dag->dtype == ME_INT32 || dag->dtype == ME_UINT32) {
        dag->carrier = "u32"; dag->carrier_type = "uint32_t"; dag->var_type = pj_type(dag->dtype); dag->strip = 1024;
    } else if (dag->dtype == ME_INT16 || dag->dtype == ME_UINT16) {
        dag->carrier = "u16"; dag->carrier_type = "uint16_t"; dag->var_type = pj_type(dag->dtype); dag->strip = 2048;
    } else if (dag->dtype == ME_INT8 || dag->dtype == ME_UINT8) {
        dag->carrier = "u8"; dag->carrier_type = "uint8_t"; dag->var_type = pj_type(dag->dtype); dag->strip = 4096;
    } else {
        *rp = "mixed-dtype";
        return false;
    }
    int root_idx = pj_arith_find_or_add_node(dag, p, expr, NULL, rp);
    if (root_idx < 0) return false;
    dag->root = root_idx;
    dag->nnodes = dag->count;
    return true;
}

static int pj_loop_add_node(pj_loop_plan *plan, const pj_loop_node *node) {
    if (plan->n_nodes >= ME_PJ_LOOP_MAX_NODES) return -1;
    int idx = plan->n_nodes++;
    plan->nodes[idx] = *node;
    return idx;
}

static int pj_loop_get_input(pj_loop_plan *plan, int var_index, bool is_uniform) {
    for (int i = 0; i < plan->n_inputs; i++) {
        if (plan->input_vars[i] == var_index) return i;
    }
    if (plan->n_inputs >= ME_PJ_LOOP_MAX_INPUTS) return -1;
    int idx = plan->n_inputs++;
    plan->input_vars[idx] = var_index;
    plan->input_uniform[idx] = is_uniform;
    return idx;
}

static int pj_loop_get_local(pj_loop_plan *plan, int *var_to_local, int var_index) {
    if (var_index < 0 || var_index >= ME_MAX_VARS) return -1;
    if (var_to_local[var_index] >= 0) return var_to_local[var_index];
    if (plan->n_locals >= ME_PJ_LOOP_MAX_LOCALS) return -1;
    int idx = plan->n_locals++;
    var_to_local[var_index] = idx;
    return idx;
}

static bool pj_loop_lit_bits(const me_expr *n, me_dtype dt, uint64_t *out_bits) {
    if (!n) return false;
    if (IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1 && n->dtype == dt) {
        return pj_loop_lit_bits((const me_expr *)n->parameters[0], dt, out_bits);
    }
    if (TYPE_MASK(n->type) != ME_CONSTANT) return false;
    if (n->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
        uint64_t max_exact = (dt == ME_FLOAT32) ? (UINT64_C(1) << 24) : (UINT64_C(1) << 53);
        if (!pj_integer(n->dtype) || n->integer_magnitude > max_exact) return false;
        bool neg = (n->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) != 0;
        if (dt == ME_FLOAT32) {
            float fv = neg ? -(float)n->integer_magnitude : (float)n->integer_magnitude;
            uint32_t u = 0; memcpy(&u, &fv, 4); *out_bits = u;
        } else {
            double dv = neg ? -(double)n->integer_magnitude : (double)n->integer_magnitude;
            memcpy(out_bits, &dv, 8);
        }
        return true;
    }
    if (n->dtype == ME_FLOAT32 && isfinite(n->literal_f32)) {
        if (dt == ME_FLOAT32) {
            uint32_t u = 0; memcpy(&u, &n->literal_f32, 4); *out_bits = u; return true;
        }
        double dv = (double)n->literal_f32;
        memcpy(out_bits, &dv, 8); return true;
    }
    if (n->dtype == ME_FLOAT64 && isfinite(n->value)) {
        if (dt == ME_FLOAT64) {
            memcpy(out_bits, &n->value, 8); return true;
        }
        float fv = (float)n->value;
        if (isfinite(fv) && (double)fv == n->value) {
            uint32_t u = 0; memcpy(&u, &fv, 4); *out_bits = u; return true;
        }
    }
    return false;
}

static bool pj_loop_is_iter_expr(const me_expr *n, int loop_var_idx, me_dtype dt) {
    if (!n) return false;
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int vi = (int)((const char *)n->bound - synthetic_var_addresses);
        return vi == loop_var_idx;
    }
    if (IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1 && n->dtype == dt) {
        return pj_loop_is_iter_expr((const me_expr *)n->parameters[0], loop_var_idx, dt);
    }
    return false;
}

static bool pj_loop_is_pos_zero_lit(const me_expr *n, me_dtype dt) {
    uint64_t bits = 0;
    if (!pj_loop_lit_bits(n, dt, &bits)) return false;
    return bits == 0;
}

static int pj_loop_match_expr(pj_loop_plan *plan, const me_dsl_compiled_program *p,
                              const me_expr *n, int loop_var_idx,
                              const int *var_to_local, const bool *local_defined,
                              bool mark_input_body, int depth) {
    if (!n || depth > 32) return -1;
    me_dtype dt = plan->dtype;
    uint64_t lbits = 0;
    if (pj_loop_lit_bits(n, dt, &lbits)) {
        pj_loop_node nd = {0};
        nd.kind = PJ_LOOP_NODE_LITERAL;
        nd.left = nd.right = -1;
        nd.lit_bits = lbits;
        return pj_loop_add_node(plan, &nd);
    }
    if (pj_loop_is_iter_expr(n, loop_var_idx, dt)) {
        plan->uses_iter = true;
        pj_loop_node nd = {0};
        nd.kind = PJ_LOOP_NODE_ITER;
        nd.left = nd.right = -1;
        return pj_loop_add_node(plan, &nd);
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        if (n->dtype != dt) return -1;
        int vi = (int)((const char *)n->bound - synthetic_var_addresses);
        if (vi < 0 || vi >= p->vars.count) return -1;
        if (vi < p->n_inputs) {
            bool is_uni = p->vars.uniform[vi] || ((n->flags & ME_EXPR_FLAG_UNIFORM_INPUT) != 0);
            int in_idx = pj_loop_get_input(plan, vi, is_uni);
            if (in_idx < 0) return -1;
            if (mark_input_body) plan->input_used_in_body |= (uint8_t)(1U << in_idx);
            pj_loop_node nd = {0};
            nd.kind = PJ_LOOP_NODE_VAR;
            nd.left = nd.right = -1;
            nd.idx = in_idx;
            nd.is_uniform = is_uni;
            return pj_loop_add_node(plan, &nd);
        }
        int li = var_to_local[vi];
        if (li < 0 || !local_defined[li]) return -1;
        pj_loop_node nd = {0};
        nd.kind = PJ_LOOP_NODE_LOCAL;
        nd.left = nd.right = -1;
        nd.idx = li;
        return pj_loop_add_node(plan, &nd);
    }
    if (IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1 && n->dtype == dt) {
        return pj_loop_match_expr(plan, p, (const me_expr *)n->parameters[0],
                                  loop_var_idx, var_to_local, local_defined, mark_input_body, depth + 1);
    }
    if (is_comparison_node(n) && n->dtype == ME_BOOL && ARITY(n->type) == 2) {
        const me_expr *a = (const me_expr *)n->parameters[0];
        const me_expr *b = (const me_expr *)n->parameters[1];
        if (!a || !b || a->dtype != dt || b->dtype != dt) return -1;
        int ck = (int)comparison_kind(n->function);
        if (ck < 0) return -1;
        int l = pj_loop_match_expr(plan, p, a, loop_var_idx, var_to_local, local_defined, mark_input_body, depth + 1);
        int r = pj_loop_match_expr(plan, p, b, loop_var_idx, var_to_local, local_defined, mark_input_body, depth + 1);
        if (l < 0 || r < 0) return -1;
        pj_loop_node nd = {0};
        nd.kind = PJ_LOOP_NODE_COMPARE;
        nd.op = ck; nd.left = l; nd.right = r;
        return pj_loop_add_node(plan, &nd);
    }
    const char *op = me_menudet_operator(n);
    if (op && n->dtype == dt) {
        if (!strcmp(op, "-") && ARITY(n->type) == 1) {
            int l = pj_loop_match_expr(plan, p, (const me_expr *)n->parameters[0],
                                       loop_var_idx, var_to_local, local_defined, mark_input_body, depth + 1);
            if (l < 0) return -1;
            pj_loop_node nd = {0};
            nd.kind = PJ_LOOP_NODE_UNARY; nd.op = 0; nd.left = l; nd.right = -1;
            return pj_loop_add_node(plan, &nd);
        }
        int bop = !strcmp(op, "+") ? 0 : !strcmp(op, "-") ? 1 :
                  !strcmp(op, "*") ? 2 : !strcmp(op, "/") ? 3 : -1;
        if (bop >= 0 && ARITY(n->type) == 2) {
            const me_expr *a = (const me_expr *)n->parameters[0];
            const me_expr *b = (const me_expr *)n->parameters[1];
            /* Match `i + 0.0` / `0.0 + i` as PJ_LOOP_NODE_ITER (exact FP cast idiom). */
            if (bop == 0 && ((pj_loop_is_iter_expr(a, loop_var_idx, dt) && pj_loop_is_pos_zero_lit(b, dt)) ||
                             (pj_loop_is_iter_expr(b, loop_var_idx, dt) && pj_loop_is_pos_zero_lit(a, dt)))) {
                plan->uses_iter = true;
                pj_loop_node nd = {0};
                nd.kind = PJ_LOOP_NODE_ITER; nd.left = nd.right = -1;
                return pj_loop_add_node(plan, &nd);
            }
            int l = pj_loop_match_expr(plan, p, a, loop_var_idx, var_to_local, local_defined, mark_input_body, depth + 1);
            int r = pj_loop_match_expr(plan, p, b, loop_var_idx, var_to_local, local_defined, mark_input_body, depth + 1);
            if (l < 0 || r < 0) return -1;
            pj_loop_node nd = {0};
            nd.kind = PJ_LOOP_NODE_BINARY; nd.op = bop; nd.left = l; nd.right = r;
            return pj_loop_add_node(plan, &nd);
        }
    }
    const char *fname = me_menudet_math_name(n);
    if (fname && n->dtype == dt && ARITY(n->type) == 1) {
        int uop = (!strcmp(fname, "fabs") || !strcmp(fname, "floating_abs")) ? 1 :
                  !strcmp(fname, "sqrt") ? 2 : -1;
        if (uop >= 0) {
            int l = pj_loop_match_expr(plan, p, (const me_expr *)n->parameters[0],
                                       loop_var_idx, var_to_local, local_defined, mark_input_body, depth + 1);
            if (l < 0) return -1;
            pj_loop_node nd = {0};
            nd.kind = PJ_LOOP_NODE_UNARY; nd.op = uop; nd.left = l; nd.right = -1;
            return pj_loop_add_node(plan, &nd);
        }
    }
    return -1;
}

static bool pj_loop_node_zp(const pj_loop_plan *plan, int idx, const bool *zp_local,
                            const bool *finite_local, bool allow_finite, bool *out_is_finite) {
    if (idx < 0 || idx >= plan->n_nodes) return false;
    const pj_loop_node *n = &plan->nodes[idx];
    if (out_is_finite) *out_is_finite = false;
    switch (n->kind) {
        case PJ_LOOP_NODE_VAR:
            return (plan->input_used_in_body & (1U << n->idx)) != 0;
        case PJ_LOOP_NODE_LITERAL:
            if (out_is_finite) *out_is_finite = true;
            return allow_finite;
        case PJ_LOOP_NODE_LOCAL:
            if (zp_local[n->idx]) return true;
            if (finite_local[n->idx]) {
                if (out_is_finite) *out_is_finite = true;
                return allow_finite;
            }
            return false;
        case PJ_LOOP_NODE_ITER:
            return allow_finite;
        case PJ_LOOP_NODE_UNARY:
            if (n->op == 2) return false; /* sqrt: reject from SIMD loop */
            return pj_loop_node_zp(plan, n->left, zp_local, finite_local, allow_finite, out_is_finite);
        case PJ_LOOP_NODE_BINARY: {
            if (n->op == 3) return false; /* div: reject from SIMD loop */
            bool lf = false, rf = false;
            bool lz = pj_loop_node_zp(plan, n->left, zp_local, finite_local, true, &lf);
            bool rz = pj_loop_node_zp(plan, n->right, zp_local, finite_local, true, &rf);
            if (!lz || !rz) return false;
            if (n->op == 2) {
                bool l_pure_zp = pj_loop_node_zp(plan, n->left, zp_local, finite_local, false, NULL);
                bool r_pure_zp = pj_loop_node_zp(plan, n->right, zp_local, finite_local, false, NULL);
                if (l_pure_zp || r_pure_zp) return true;
                if (out_is_finite) *out_is_finite = (lf && rf);
                return allow_finite && lf && rf;
            }
            bool l_pure_zp = pj_loop_node_zp(plan, n->left, zp_local, finite_local, false, NULL);
            bool r_pure_zp = pj_loop_node_zp(plan, n->right, zp_local, finite_local, false, NULL);
            if (l_pure_zp && r_pure_zp) return true;
            if (out_is_finite) *out_is_finite = (lf && rf);
            return allow_finite && lf && rf;
        }
        default:
            return false;
    }
}

static bool pj_match_loop_plan(pj_loop_plan *plan, const me_dsl_compiled_program *p) {
    if (!plan || !p || !dsl_menudet_simd_env_enabled("ME_DSL_JIT_LOOP_FUSED")) return false;
    if (p->output_dtype != ME_FLOAT32 && p->output_dtype != ME_FLOAT64) return false;
    if (p->block.nstmts < 2 || p->n_inputs > ME_PJ_LOOP_MAX_INPUTS) return false;

    memset(plan, 0, sizeof(*plan));
    plan->dtype = p->output_dtype;
    plan->break_cond = -1;
    plan->ret_node = -1;

    int for_pos = -1;
    for (int i = 0; i < p->block.nstmts - 1; i++) {
        me_dsl_stmt_kind k = p->block.stmts[i]->kind;
        if (k == ME_DSL_STMT_FOR) {
            if (for_pos >= 0) return false;
            for_pos = i;
        } else if (k != ME_DSL_STMT_ASSIGN) {
            return false;
        }
    }
    if (for_pos < 0 || for_pos != p->block.nstmts - 2) return false;
    const me_dsl_compiled_stmt *ret_st = p->block.stmts[p->block.nstmts - 1];
    if (ret_st->kind != ME_DSL_STMT_RETURN || !ret_st->as.return_stmt.expr.expr) return false;
    const me_dsl_compiled_stmt *fst = p->block.stmts[for_pos];

    int loop_slot = fst->as.for_loop.loop_var_slot;
    if (loop_slot < 0 || loop_slot >= p->n_locals) return false;
    int loop_var_idx = p->local_var_indices[loop_slot];
    const me_expr *bn[3] = {fst->as.for_loop.start.expr,
                            fst->as.for_loop.stop.expr,
                            fst->as.for_loop.step.expr};
    uint64_t ub[3] = {0};
    for (int k = 0; k < 3; k++) {
        if (!bn[k] || !pj_integral(bn[k]->dtype) || pj_unsigned(bn[k]->dtype)) return false;
        if (!pj_literal_integer_bits(bn[k], ME_INT64, &ub[k])) return false;
    }
    plan->start = (int64_t)ub[0];
    plan->stop = (int64_t)ub[1];
    plan->step = (int64_t)ub[2];
    if (plan->step == 0) return false;
    if (plan->step > 0 ? plan->start >= plan->stop : plan->start <= plan->stop) return false;

    int var_to_local[ME_MAX_VARS];
    for (int i = 0; i < ME_MAX_VARS; i++) var_to_local[i] = -1;
    bool local_defined[ME_PJ_LOOP_MAX_LOCALS] = {0};

    /* Init assignments before loop. */
    for (int i = 0; i < for_pos; i++) {
        if (plan->n_init >= ME_PJ_LOOP_MAX_ASSIGNS) return false;
        const me_dsl_compiled_stmt *st = p->block.stmts[i];
        int slot = st->as.assign.local_slot;
        if (slot < 0 || slot >= p->n_locals || st->as.assign.active_only) return false;
        int vi = p->local_var_indices[slot];
        int en = pj_loop_match_expr(plan, p, st->as.assign.value.expr, loop_var_idx,
                                    var_to_local, local_defined, false, 0);
        if (en < 0) return false;
        int li = pj_loop_get_local(plan, var_to_local, vi);
        if (li < 0) return false;
        local_defined[li] = true;
        plan->init[plan->n_init++] = (pj_loop_assign){li, en};
    }

    /* For loop body: optional single `if cond: [assigns]; break`, then assigns. */
    const me_dsl_compiled_block *body = &fst->as.for_loop.body;
    bool seen_if = false;
    for (int i = 0; i < body->nstmts; i++) {
        const me_dsl_compiled_stmt *st = body->stmts[i];
        if (st->kind == ME_DSL_STMT_IF) {
            if (seen_if || i != 0 || st->as.if_stmt.n_elifs != 0 || st->as.if_stmt.has_else) return false;
            const me_dsl_compiled_block *tb = &st->as.if_stmt.then_block;
            if (tb->nstmts < 1 || tb->stmts[tb->nstmts - 1]->kind != ME_DSL_STMT_BREAK) return false;
            if (tb->stmts[tb->nstmts - 1]->as.flow.cond.expr != NULL) return false;
            int cn = pj_loop_match_expr(plan, p, st->as.if_stmt.cond.expr, loop_var_idx,
                                        var_to_local, local_defined, true, 0);
            if (cn < 0 || plan->nodes[cn].kind != PJ_LOOP_NODE_COMPARE) return false;
            plan->has_break = true;
            plan->break_cond = cn;
            for (int j = 0; j < tb->nstmts - 1; j++) {
                if (plan->n_break_assign >= ME_PJ_LOOP_MAX_ASSIGNS) return false;
                const me_dsl_compiled_stmt *bs = tb->stmts[j];
                if (bs->kind != ME_DSL_STMT_ASSIGN || bs->as.assign.active_only) return false;
                int slot = bs->as.assign.local_slot;
                if (slot < 0 || slot >= p->n_locals) return false;
                int vi = p->local_var_indices[slot];
                int en = pj_loop_match_expr(plan, p, bs->as.assign.value.expr, loop_var_idx,
                                            var_to_local, local_defined, true, 0);
                if (en < 0) return false;
                int li = pj_loop_get_local(plan, var_to_local, vi);
                if (li < 0) return false;
                local_defined[li] = true;
                plan->local_written_in_break |= (uint8_t)(1U << li);
                plan->break_assign[plan->n_break_assign++] = (pj_loop_assign){li, en};
            }
            seen_if = true;
        } else if (st->kind == ME_DSL_STMT_ASSIGN && !st->as.assign.active_only) {
            if (plan->n_body >= ME_PJ_LOOP_MAX_ASSIGNS) return false;
            int slot = st->as.assign.local_slot;
            if (slot < 0 || slot >= p->n_locals) return false;
            int vi = p->local_var_indices[slot];
            int en = pj_loop_match_expr(plan, p, st->as.assign.value.expr, loop_var_idx,
                                        var_to_local, local_defined, true, 0);
            if (en < 0) return false;
            int li = pj_loop_get_local(plan, var_to_local, vi);
            if (li < 0) return false;
            local_defined[li] = true;
            plan->local_written_in_body |= (uint8_t)(1U << li);
            plan->body[plan->n_body++] = (pj_loop_assign){li, en};
        } else {
            return false;
        }
    }

    int ret_first = plan->n_nodes;
    int rn = pj_loop_match_expr(plan, p, ret_st->as.return_stmt.expr.expr, loop_var_idx,
                                var_to_local, local_defined, false, 0);
    if (rn < 0) return false;
    plan->ret_node = rn;

    /* A loop compare yields a branch condition or mask, never a floating-point value. */
    for (int i = 0; i < plan->n_nodes; i++) {
        if (plan->nodes[i].kind == PJ_LOOP_NODE_COMPARE && i != plan->break_cond) return false;
    }

    /* The counter has advanced past the last iteration on normal exit. Save its
     * value on both paths if the result uses it, including a per-lane break. */
    int saved_iter = -1;
    for (int i = ret_first; i <= rn; i++) {
        if (plan->nodes[i].kind != PJ_LOOP_NODE_ITER) continue;
        if (saved_iter < 0) {
            if (plan->n_locals >= ME_PJ_LOOP_MAX_LOCALS || plan->n_body >= ME_PJ_LOOP_MAX_ASSIGNS ||
                plan->n_break_assign >= ME_PJ_LOOP_MAX_ASSIGNS) return false;
            int iter = pj_loop_add_node(plan, &plan->nodes[i]);
            if (iter < 0) return false;
            saved_iter = plan->n_locals++;
            pj_loop_assign save = {saved_iter, iter};
            plan->body[plan->n_body++] = save;
            plan->local_written_in_body |= (uint8_t)(1U << saved_iter);
            if (plan->has_break) {
                plan->break_assign[plan->n_break_assign++] = save;
                plan->local_written_in_break |= (uint8_t)(1U << saved_iter);
            }
        }
        plan->nodes[i].kind = PJ_LOOP_NODE_LOCAL;
        plan->nodes[i].idx = saved_iter;
    }

    /* Determine whether active-lane SIMD vectorization is guaranteed zero-flag-safe. */
    bool vec_ok = true;
    int64_t max_exact = (plan->dtype == ME_FLOAT32) ? (1LL << 24) : (1LL << 53);
    if (plan->uses_iter) {
        if (plan->start < -max_exact || plan->start > max_exact ||
            plan->stop < -max_exact || plan->stop > max_exact) {
            vec_ok = false;
        }
    }
    bool zp_local[ME_PJ_LOOP_MAX_LOCALS] = {0};
    bool finite_local[ME_PJ_LOOP_MAX_LOCALS] = {0};
    for (int i = 0; i < plan->n_init; i++) {
        int li = plan->init[i].local_idx;
        if (plan->nodes[plan->init[i].expr_node].kind == PJ_LOOP_NODE_LITERAL) {
            finite_local[li] = true;
        }
    }
    for (int i = 0; i < plan->n_locals; i++) {
        if (plan->local_written_in_body & (1U << i)) {
            zp_local[i] = true;
            finite_local[i] = false;
        }
    }
    /* A mixed exit evaluates return and break expressions for other lanes too.
     * Use the scalar loop when those operations could raise or read cleared inputs. */
    if (plan->has_break && plan->nodes[rn].kind != PJ_LOOP_NODE_LOCAL) vec_ok = false;
    if (vec_ok && plan->has_break) {
        const pj_loop_node *cn = &plan->nodes[plan->break_cond];
        if (!pj_loop_node_zp(plan, cn->left, zp_local, finite_local, true, NULL) ||
            !pj_loop_node_zp(plan, cn->right, zp_local, finite_local, true, NULL)) {
            vec_ok = false;
        }
        for (int i = 0; i < plan->n_break_assign && vec_ok; i++) {
            pj_loop_node_kind kind = plan->nodes[plan->break_assign[i].expr_node].kind;
            if (kind == PJ_LOOP_NODE_BINARY || kind == PJ_LOOP_NODE_UNARY) {
                vec_ok = false;
            }
        }
    }
    /* Without a break every SIMD lane runs every iteration. */
    for (int i = 0; plan->has_break && i < plan->n_body && vec_ok; i++) {
        if (!pj_loop_node_zp(plan, plan->body[i].expr_node, zp_local, finite_local, false, NULL)) {
            vec_ok = false;
        }
    }
    plan->vectorizable = vec_ok;
    return true;
}
#else
bool dsl_menudet_match_expr_dag(pj_arith_dag *dag, const me_dsl_compiled_program *p,
                                const me_expr *expr, const char **reason) {
    (void)dag; (void)p; (void)expr;
    if (reason) *reason = "unsupported";
    return false;
}
#endif

bool dsl_menudet_try_prepare_simd(me_dsl_compiled_program *p) {
#ifndef __EMSCRIPTEN__
    if (!p || p->jit_simd_fn || p->jit_fused_plan ||
        p->semantic_profile != ME_DSL_PROFILE_MENUDET_0_1 ||
        (p->jit_request_mode != ME_JIT_ON && p->jit_request_mode != ME_JIT_AUTO) ||
        !p->guaranteed_return ||
        p->compile_ndims < 0 || p->compile_ndims > ME_DSL_MAX_NDIM ||
        p->vars.count > ME_MAX_VARS ||
        p->compiler != ME_DSL_COMPILER_LIBTCC ||
        p->fp_mode != ME_DSL_FP_STRICT ||
        !dsl_jit_runtime_enabled() || !pj_compiler_flags_allowed() ||
        p->uses_ndim || p->uses_flat_idx || p->uses_i_mask || p->uses_n_mask) {
        return false;
    }
    if (!p->output_is_scalar) {
        pj_arith_dag dag = {0};
        const char *reason = NULL;
        if (pj_match_arith_block(&dag, p, &reason) && dsl_menudet_try_emit_simd(p, &dag)) {
            return true;
        }
        if (dsl_menudet_try_prepare_math_fuse(p)) {
            return true;
        }
        pj_loop_plan lplan;
        if (pj_match_loop_plan(&lplan, p) && dsl_menudet_try_emit_loop_simd(p, &lplan)) {
            return true;
        }
        return false;
    }
    if (dsl_menudet_try_prepare_reduce_fuse(p)) {
        return true;
    }
    return false;
#else
    (void)p;
    return false;
#endif
}

void dsl_menudet_prepare_jit(me_dsl_compiled_program *p) {
    if (!p || dsl_menudet_try_prepare_simd(p) || p->jit_request_mode == ME_JIT_AUTO) {
        return;
    }
    dsl_menudet_prepare_jit_source(p);
    dsl_try_prepare_jit_runtime(p);
}
