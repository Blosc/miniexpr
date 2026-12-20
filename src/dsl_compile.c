/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "dsl_compile_internal.h"
#include "dsl_math_policy.h"
#include "dsl_menudet_expr.h"
#include "dsl_menudet_types.h"
#include "dsl_menudet_fp.h"

#include "dsl_jit_cgen.h"
#include "functions.h"

/* Defined in miniexpr.c. */
bool contains_reduction(const me_expr *n);

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32) && !defined(_WIN64) && !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif

#define ME_DSL_JIT_SYNTH_ND_CTX_PARAM "__me_nd_ctx"

typedef struct {
    const char *source;
    me_dtype output_dtype;
    bool output_dtype_auto;
    int loop_depth;
    int control_depth;   /* nesting inside if/while/for bodies */
    int varying_control_depth; /* menudet lane-dependent participation */
    bool varying_loop_flow;
    int in_condition;    /* compiling an if/while condition */
    bool allow_new_locals;
    bool infer_menudet_joins;
    bool menudet_types_changed;
    bool menudet_seen_bindings[ME_MAX_VARS];
    bool menudet_synthetic_expr;
    int *error_pos;
    me_dsl_compiled_expr *output_expr;
    bool has_return;
    me_dtype return_dtype;
    size_t return_itemsize;   /* widest string return seen so far */
    me_dsl_compiled_program *program;
    const me_variable *funcs;
    int func_count;
    char *error_reason;
    size_t error_reason_cap;
} dsl_compile_ctx;

static me_dtype dsl_menudet_join(me_dtype a, me_dtype b, me_dsl_semantic_profile profile) {
    return a == b ? a : profile == ME_DSL_PROFILE_MENUDET_0_1 ?
        dsl_numpy_numeric_promote(a, b) : dsl_menudet_numeric_promote(a, b);
}

static bool is_function_entry(const me_variable *var) {
    if (!var) {
        return false;
    }
    return IS_FUNCTION(var->type) || IS_CLOSURE(var->type);
}

static bool is_variable_entry(const me_variable *var) {
    if (!var) {
        return false;
    }
    if (var->type == 0) {
        return true;
    }
    return TYPE_MASK(var->type) == ME_VARIABLE;
}

static bool is_valid_dtype(me_dtype dtype) {
    return dtype >= ME_AUTO && dtype <= ME_BYTES;
}

static void dsl_set_error_reason(dsl_compile_ctx *ctx, const char *msg) {
    if (!ctx || !ctx->error_reason || ctx->error_reason_cap == 0) {
        return;
    }
    if (!msg || msg[0] == '\0') {
        ctx->error_reason[0] = '\0';
        return;
    }
    snprintf(ctx->error_reason, ctx->error_reason_cap, "%s", msg);
}

static int dsl_offset_from_linecol(const char *source, int line, int column) {
    if (!source || line <= 0 || column <= 0) {
        return -1;
    }
    int current_line = 1;
    int current_col = 1;
    for (int i = 0; source[i] != '\0'; i++) {
        if (current_line == line && current_col == column) {
            return i;
        }
        if (source[i] == '\n') {
            current_line++;
            current_col = 1;
        }
        else {
            current_col++;
        }
    }
    return -1;
}

static bool dsl_is_reserved_name(const char *name) {
    if (!name) {
        return false;
    }
    if (strcmp(name, "print") == 0) {
        return true;
    }
    if (strcmp(name, "int") == 0 || strcmp(name, "float") == 0 || strcmp(name, "bool") == 0) {
        return true;
    }
    if (strcmp(name, "def") == 0 || strcmp(name, "return") == 0) {
        return true;
    }
    if (strcmp(name, "_ndim") == 0) {
        return true;
    }
    if (strcmp(name, "_flat_idx") == 0) {
        return true;
    }
    if ((name[0] == '_' && (name[1] == 'i' || name[1] == 'n')) && isdigit((unsigned char)name[2])) {
        return true;
    }
    return false;
}

static double dsl_cast_int_intrinsic(double x) {
    return (double)(int64_t)x;
}

/* Address identity distinguishes this cast from real/conj identity callbacks.
 * A unique volatile read prevents Windows Release identical-code folding from
 * merging them, without arithmetic that would change signed zero or NaNs. */
static volatile unsigned char dsl_float_cast_identity;
static double dsl_cast_float_intrinsic(double x) {
    (void)dsl_float_cast_identity;
    return x;
}

static double dsl_cast_bool_intrinsic(double x) {
    return x != 0.0 ? 1.0 : 0.0;
}

static bool dsl_dtype_is_integer(me_dtype dtype) {
    switch (dtype) {
    case ME_BOOL:
    case ME_INT8:
    case ME_INT16:
    case ME_INT32:
    case ME_INT64:
    case ME_UINT8:
    case ME_UINT16:
    case ME_UINT32:
    case ME_UINT64:
        return true;
    default:
        return false;
    }
}

static bool dsl_dtype_is_float_or_complex(me_dtype dtype) {
    switch (dtype) {
    case ME_FLOAT32:
    case ME_FLOAT64:
    case ME_COMPLEX64:
    case ME_COMPLEX128:
        return true;
    default:
        return false;
    }
}

/* Join a weak scalar binding with a strong one using NumPy 2.x strength rules.
 * Weak floats adopt a strong float/complex width but promote to float64 over a
 * strong integer; weak integers/booleans adopt a strong numeric storage width. */
static me_dtype dsl_menudet_join_weak(me_dtype weak, me_dtype strong) {
    if (weak == ME_AUTO || strong == ME_AUTO) {
        return dsl_numpy_numeric_promote(weak, strong);
    }
    if (weak == strong) {
        return strong;
    }
    if (dsl_menudet_is_complex(weak)) {
        return dsl_numpy_numeric_promote(weak, strong);
    }
    if (dsl_dtype_is_float_or_complex(weak)) {
        if (dsl_dtype_is_float_or_complex(strong)) {
            return strong;
        }
        return ME_FLOAT64;
    }
    if (dsl_dtype_is_integer(weak)) {
        if (strong == ME_BOOL) {
            return dsl_numpy_numeric_promote(weak, strong);
        }
        return strong;
    }
    return dsl_numpy_numeric_promote(weak, strong);
}

static me_dtype dsl_cast_int_target_dtype(me_dtype expr_dtype) {
    switch (expr_dtype) {
    case ME_INT8:
    case ME_INT16:
    case ME_INT32:
    case ME_INT64:
        return expr_dtype;
    default:
        return ME_INT64;
    }
}

static me_dtype dsl_cast_float_target_dtype(me_dtype expr_dtype) {
    switch (expr_dtype) {
    case ME_FLOAT32:
    case ME_FLOAT64:
        return expr_dtype;
    default:
        return ME_FLOAT64;
    }
}

static bool dsl_expr_uses_identifier(const char *expr, const char *ident) {
    if (!expr || !ident) {
        return false;
    }
    size_t ident_len = strlen(ident);
    const char *p = expr;
    while (*p) {
        if (isalpha((unsigned char)*p) || *p == '_') {
            const char *start = p;
            p++;
            while (isalnum((unsigned char)*p) || *p == '_') {
                p++;
            }
            size_t len = (size_t)(p - start);
            if (len == ident_len && strncmp(start, ident, len) == 0) {
                return true;
            }
        }
        else {
            p++;
        }
    }
    return false;
}

static bool dsl_is_ident_char_scan(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static bool dsl_is_cast_intrinsic_name_len(const char *s, size_t n) {
    return (n == 3 && strncmp(s, "int", 3) == 0) ||
        (n == 5 && strncmp(s, "float", 5) == 0) ||
        (n == 4 && strncmp(s, "bool", 4) == 0);
}

static bool dsl_validate_cast_intrinsics_usage(const char *text, int *error_offset) {
    if (error_offset) {
        *error_offset = -1;
    }
    if (!text) {
        return true;
    }

    const char *p = text;
    while (*p) {
        if (*p == '"' || *p == '\'') {
            char quote = *p++;
            while (*p) {
                if (*p == '\\' && p[1] != '\0') {
                    p += 2;
                    continue;
                }
                if (*p == quote) {
                    p++;
                    break;
                }
                p++;
            }
            continue;
        }

        if (!(isalpha((unsigned char)*p) || *p == '_')) {
            p++;
            continue;
        }

        const char *ident_start = p;
        p++;
        while (*p && dsl_is_ident_char_scan(*p)) {
            p++;
        }
        size_t ident_len = (size_t)(p - ident_start);
        if (!dsl_is_cast_intrinsic_name_len(ident_start, ident_len)) {
            continue;
        }

        const char *q = p;
        while (*q && isspace((unsigned char)*q)) {
            q++;
        }
        if (*q != '(') {
            continue;
        }

        const char *arg_start = q + 1;
        const char *r = arg_start;
        int depth = 1;
        int top_level_commas = 0;
        char quote = '\0';
        while (*r && depth > 0) {
            char c = *r;
            if (quote) {
                if (c == '\\' && r[1] != '\0') {
                    r += 2;
                    continue;
                }
                if (c == quote) {
                    quote = '\0';
                }
                r++;
                continue;
            }
            if (c == '"' || c == '\'') {
                quote = c;
                r++;
                continue;
            }
            if (c == '(') {
                depth++;
            }
            else if (c == ')') {
                depth--;
                if (depth == 0) {
                    break;
                }
            }
            else if (c == ',' && depth == 1) {
                top_level_commas++;
            }
            r++;
        }

        if (depth != 0) {
            if (error_offset) {
                *error_offset = (int)(ident_start - text) + 1;
            }
            return false;
        }

        const char *arg_end = r;
        const char *trim_start = arg_start;
        const char *trim_end = arg_end;
        while (trim_start < trim_end && isspace((unsigned char)*trim_start)) {
            trim_start++;
        }
        while (trim_end > trim_start && isspace((unsigned char)trim_end[-1])) {
            trim_end--;
        }

        if (trim_start == trim_end || top_level_commas > 0) {
            if (error_offset) {
                *error_offset = (int)(ident_start - text) + 1;
            }
            return false;
        }

        p = r + 1;
    }

    return true;
}

static bool dsl_collect_var_indices(const me_expr *expr, int **out_indices, int *out_count) {
    if (!expr || !out_indices || !out_count) {
        return false;
    }
    bool used[ME_MAX_VARS];
    memset(used, 0, sizeof(used));
    int max_idx = -1;

    const me_expr *stack[512];
    int sp = 0;
    stack[sp++] = expr;

    while (sp > 0) {
        const me_expr *node = stack[--sp];
        if (!node) {
            continue;
        }
        if (TYPE_MASK(node->type) == ME_VARIABLE) {
            const char *ptr = (const char *)node->bound;
            int idx = (int)(ptr - synthetic_var_addresses);
            if (idx >= 0 && idx < ME_MAX_VARS) {
                used[idx] = true;
                if (idx > max_idx) {
                    max_idx = idx;
                }
            }
        }
        else if (IS_FUNCTION(node->type) || IS_CLOSURE(node->type)) {
            int arity = ARITY(node->type);
            for (int i = 0; i < arity; i++) {
                if (sp < (int)(sizeof(stack) / sizeof(stack[0]))) {
                    stack[sp++] = (const me_expr *)node->parameters[i];
                }
            }
        }
    }

    int count = 0;
    for (int i = 0; i <= max_idx; i++) {
        if (used[i]) {
            count++;
        }
    }
    if (count == 0) {
        *out_indices = NULL;
        *out_count = 0;
        return true;
    }
    int *indices = malloc((size_t)count * sizeof(*indices));
    if (!indices) {
        return false;
    }
    int pos = 0;
    for (int i = 0; i <= max_idx; i++) {
        if (used[i]) {
            indices[pos++] = i;
        }
    }
    *out_indices = indices;
    *out_count = count;
    return true;
}

bool dsl_compiled_expr_uniform(const me_expr *n, const bool *uniform, int nvars) {
    if (!n) {
        return true;
    }
    if (is_reduction_node(n)) {
        return true;
    }

    switch (TYPE_MASK(n->type)) {
    case ME_CONSTANT:
    case ME_STRING_CONSTANT:
        return true;
    case ME_VARIABLE: {
        if (!is_synthetic_address(n->bound)) {
            return false;
        }
        int idx = (int)((const char *)n->bound - synthetic_var_addresses);
        if (idx < 0 || idx >= nvars) {
            return false;
        }
        return uniform[idx];
    }
    case ME_FUNCTION0:
    case ME_FUNCTION1:
    case ME_FUNCTION2:
    case ME_FUNCTION3:
    case ME_FUNCTION4:
    case ME_FUNCTION5:
    case ME_FUNCTION6:
    case ME_FUNCTION7:
    case ME_CLOSURE0:
    case ME_CLOSURE1:
    case ME_CLOSURE2:
    case ME_CLOSURE3:
    case ME_CLOSURE4:
    case ME_CLOSURE5:
    case ME_CLOSURE6:
    case ME_CLOSURE7: {
        int arity = ARITY(n->type);
        for (int i = 0; i < arity; i++) {
            if (!dsl_compiled_expr_uniform((const me_expr *)n->parameters[i], uniform, nvars)) {
                return false;
            }
        }
        return true;
    }
    default:
        return true;
    }
}

static bool dsl_ramp_flat_index_node(const me_dsl_compiled_program *p, const me_expr *n) {
    if (!n || TYPE_MASK(n->type) != ME_VARIABLE || !is_synthetic_address(n->bound)) return false;
    return (int)((const char *)n->bound - synthetic_var_addresses) == p->idx_flat_idx;
}

static bool dsl_ramp_flat_index_expr(const me_dsl_compiled_program *p, const me_expr *n,
                                     me_dtype target_dtype) {
    if (dsl_ramp_flat_index_node(p, n)) return true;
    if (!n || !IS_FUNCTION(n->type) || n->function != NULL || ARITY(n->type) != 1 ||
        n->dtype != target_dtype) return false;
    return dsl_ramp_flat_index_node(p, n->parameters[0]);
}

static bool dsl_ramp_uniform_tree(const me_dsl_compiled_program *p, const me_expr *n, int depth) {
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
    for (int i = 0; i < ARITY(n->type); i++) {
        if (!dsl_ramp_uniform_tree(p, n->parameters[i], depth + 1)) return false;
    }
    return true;
}

/* Match only the affine form used by the ramp constructors. Restricting the
 * fast path to unmasked strict kernels keeps global-index semantics and
 * fallback behavior identical across both interpreter and JIT paths. */
bool dsl_menudet_match_ramp(const me_dsl_compiled_program *p, const me_expr *root,
                            const me_expr **start, const me_expr **step,
                            me_dsl_ramp_kind *kind) {
    if (!p || !root || p->semantic_profile != ME_DSL_PROFILE_MENUDET_0_1 ||
        p->output_is_scalar || p->n_locals != 0 || !p->uses_flat_idx || p->idx_flat_idx < 0 ||
        p->compile_ndims < 1 || p->uses_i_mask || p->uses_n_mask || p->uses_ndim ||
        p->fp_mode != ME_DSL_FP_STRICT || p->block.nstmts != 1 ||
        p->block.stmts[0]->kind != ME_DSL_STMT_RETURN) return false;
    /* Unwrap outer conversion to output_dtype if present (e.g. float64 -> float32 or int64 -> int32). */
    const me_expr *outer = NULL;
    if (!root->function && ARITY(root->type) == 1 && root->dtype == p->output_dtype) {
        outer = root;
        root = (const me_expr *)root->parameters[0];
        if (!root) return false;
    }
    const char *root_op = me_menudet_operator(root);
    if (!root_op || strcmp(root_op, "+") || ARITY(root->type) != 2) return false;
    const me_expr *base = root->parameters[0];
    const me_expr *product = root->parameters[1];
    const char *product_op = me_menudet_operator(product);
    if (!product_op || strcmp(product_op, "*") || ARITY(product->type) != 2) {
        base = root->parameters[1];
        product = root->parameters[0];
        product_op = me_menudet_operator(product);
        if (!product_op || strcmp(product_op, "*") || ARITY(product->type) != 2) return false;
    }
    const me_expr *index = product->parameters[0];
    const me_expr *stride = product->parameters[1];
    if (!dsl_ramp_flat_index_expr(p, index, root->dtype)) {
        index = product->parameters[1];
        stride = product->parameters[0];
    }
    bool flat_index = dsl_ramp_flat_index_expr(p, index, root->dtype);
    bool uniform_base = dsl_ramp_uniform_tree(p, base, 0);
    bool uniform_stride = dsl_ramp_uniform_tree(p, stride, 0);
    if (!flat_index || !uniform_base || !uniform_stride) return false;
    me_dsl_ramp_kind matched = ME_DSL_RAMP_NONE;
    if (p->output_dtype == ME_INT64) {
        if (root->dtype != ME_INT64 || product->dtype != ME_INT64 ||
            base->dtype != ME_INT64 || stride->dtype != ME_INT64) return false;
        matched = ME_DSL_RAMP_I64;
    } else if (p->output_dtype == ME_UINT64 ||
               p->output_dtype == ME_INT32 || p->output_dtype == ME_UINT32 ||
               p->output_dtype == ME_INT16 || p->output_dtype == ME_UINT16 ||
               p->output_dtype == ME_INT8 || p->output_dtype == ME_UINT8) {
        /* Modular integer narrowing applies only to non-weak NumPy output casts. */
        if (!outer || !(outer->flags & ME_EXPR_FLAG_NUMPY_1_1) ||
            (root->flags & (ME_EXPR_FLAG_WEAK_SCALAR | ME_EXPR_FLAG_WEAK_LITERAL)) != 0 ||
            root->dtype != ME_INT64 || product->dtype != ME_INT64 ||
            base->dtype != ME_INT64 || stride->dtype != ME_INT64) return false;
        if (p->output_dtype == ME_UINT64) matched = ME_DSL_RAMP_I64;
        else if (p->output_dtype == ME_INT32 || p->output_dtype == ME_UINT32) matched = ME_DSL_RAMP_U32;
        else if (p->output_dtype == ME_INT16 || p->output_dtype == ME_UINT16) matched = ME_DSL_RAMP_U16;
        else matched = ME_DSL_RAMP_U8;
    } else if (p->output_dtype == ME_FLOAT64) {
        if (root->dtype != ME_FLOAT64 || product->dtype != ME_FLOAT64 ||
            (base->dtype != ME_FLOAT64 && base->dtype != ME_INT64) ||
            (stride->dtype != ME_FLOAT64 && stride->dtype != ME_INT64)) return false;
        matched = ME_DSL_RAMP_F64;
    } else if (p->output_dtype == ME_FLOAT32) {
        if (root->dtype == ME_FLOAT32 && product->dtype == ME_FLOAT32 &&
            (base->dtype == ME_FLOAT32 || base->dtype == ME_INT64) &&
            (stride->dtype == ME_FLOAT32 || stride->dtype == ME_INT64)) {
            matched = ME_DSL_RAMP_F32;
        } else if (outer && root->dtype == ME_FLOAT64 && product->dtype == ME_FLOAT64 &&
                   (base->dtype == ME_FLOAT64 || base->dtype == ME_INT64) &&
                   (stride->dtype == ME_FLOAT64 || stride->dtype == ME_INT64)) {
            matched = ME_DSL_RAMP_F64_TO_F32;
        } else return false;
    } else return false;
    *start = base;
    *step = stride;
    if (kind) *kind = matched;
    return true;
}

static bool dsl_menudet_reduced_value(const me_expr *n, const me_dsl_compiled_program *program) {
    if (is_reduction_node(n)) return true;
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int index = (int)((const char *)n->bound - synthetic_var_addresses);
        return index >= 0 && index < program->vars.count && program->menudet_reduced_vars[index];
    }
    for (int i = 0; i < ARITY(n->type); i++) {
        if (dsl_menudet_reduced_value(n->parameters[i], program)) return true;
    }
    return false;
}

static bool dsl_menudet_scalar_value(const me_expr *n, const me_dsl_compiled_program *program) {
    return dsl_menudet_reduced_value(n, program) &&
           dsl_compiled_expr_uniform(n, program->vars.uniform, program->vars.count);
}

/* Break/continue in this loop can leave different lanes at different return
 * sites. Nested loops rejoin locally, so their flow does not split this loop. */
static bool dsl_menudet_split_flow(const me_dsl_compiled_block *block,
                                  const me_dsl_compiled_program *program, bool varying) {
    for (int i = 0; i < block->nstmts; i++) {
        const me_dsl_compiled_stmt *stmt = block->stmts[i];
        if (stmt->kind == ME_DSL_STMT_BREAK || stmt->kind == ME_DSL_STMT_CONTINUE) {
            if (varying || (stmt->as.flow.cond.expr &&
                !dsl_compiled_expr_uniform(stmt->as.flow.cond.expr, program->vars.uniform, program->vars.count))) return true;
        }
        else if (stmt->kind == ME_DSL_STMT_IF) {
            bool split = varying || !dsl_compiled_expr_uniform(stmt->as.if_stmt.cond.expr, program->vars.uniform, program->vars.count);
            if (dsl_menudet_split_flow(&stmt->as.if_stmt.then_block, program, split)) return true;
            for (int j = 0; j < stmt->as.if_stmt.n_elifs; j++) {
                const me_dsl_compiled_if_branch *branch = &stmt->as.if_stmt.elif_branches[j];
                split |= !dsl_compiled_expr_uniform(branch->cond.expr, program->vars.uniform, program->vars.count);
                if (dsl_menudet_split_flow(&branch->block, program, split)) return true;
            }
            if (stmt->as.if_stmt.has_else && dsl_menudet_split_flow(&stmt->as.if_stmt.else_block, program, split)) return true;
        }
    }
    return false;
}

/* Validate after static joins converge. A scalar expression is not a scalar
 * block result if varying control can send lanes to distinct return sites. */
static bool dsl_menudet_coherent_returns(dsl_compile_ctx *ctx,
                                         const me_dsl_compiled_block *block, bool varying) {
    const me_dsl_compiled_program *program = ctx->program;
    for (int i = 0; i < block->nstmts; i++) {
        const me_dsl_compiled_stmt *stmt = block->stmts[i];
        if (stmt->kind == ME_DSL_STMT_RETURN && varying) {
            dsl_set_error_reason(ctx, "ambiguous block-scalar output: return under lane-varying control or loop flow");
            if (ctx->error_pos) *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
            return false;
        }
        if (stmt->kind == ME_DSL_STMT_IF) {
            bool split = varying || !dsl_compiled_expr_uniform(stmt->as.if_stmt.cond.expr, program->vars.uniform, program->vars.count);
            if (!dsl_menudet_coherent_returns(ctx, &stmt->as.if_stmt.then_block, split)) return false;
            for (int j = 0; j < stmt->as.if_stmt.n_elifs; j++) {
                const me_dsl_compiled_if_branch *branch = &stmt->as.if_stmt.elif_branches[j];
                split |= !dsl_compiled_expr_uniform(branch->cond.expr, program->vars.uniform, program->vars.count);
                if (!dsl_menudet_coherent_returns(ctx, &branch->block, split)) return false;
            }
            if (stmt->as.if_stmt.has_else && !dsl_menudet_coherent_returns(ctx, &stmt->as.if_stmt.else_block, split)) return false;
        }
        else if (stmt->kind == ME_DSL_STMT_WHILE || stmt->kind == ME_DSL_STMT_FOR) {
            const me_dsl_compiled_block *body;
            bool split = varying;
            if (stmt->kind == ME_DSL_STMT_WHILE) {
                body = &stmt->as.while_loop.body;
                split |= !dsl_compiled_expr_uniform(stmt->as.while_loop.cond.expr, program->vars.uniform, program->vars.count);
            }
            else {
                body = &stmt->as.for_loop.body;
                split |= !dsl_compiled_expr_uniform(stmt->as.for_loop.start.expr, program->vars.uniform, program->vars.count) ||
                         !dsl_compiled_expr_uniform(stmt->as.for_loop.stop.expr, program->vars.uniform, program->vars.count) ||
                         !dsl_compiled_expr_uniform(stmt->as.for_loop.step.expr, program->vars.uniform, program->vars.count);
            }
            split |= dsl_menudet_split_flow(body, program, split);
            if (!dsl_menudet_coherent_returns(ctx, body, split)) return false;
        }
    }
    return true;
}

static void dsl_menudet_demote_loop_locals(dsl_compile_ctx *ctx, const me_dsl_compiled_block *block) {
    for (int i = 0; i < block->nstmts; i++) {
        const me_dsl_compiled_stmt *stmt = block->stmts[i];
        if (stmt->kind == ME_DSL_STMT_ASSIGN || stmt->kind == ME_DSL_STMT_FOR) {
            int slot = stmt->kind == ME_DSL_STMT_ASSIGN ? stmt->as.assign.local_slot : stmt->as.for_loop.loop_var_slot;
            int index = ctx->program->local_var_indices[slot];
            if (ctx->program->vars.uniform[index]) {
                ctx->program->vars.uniform[index] = false;
                if (ctx->infer_menudet_joins) ctx->menudet_types_changed = true;
            }
        }
        if (stmt->kind == ME_DSL_STMT_IF) {
            dsl_menudet_demote_loop_locals(ctx, &stmt->as.if_stmt.then_block);
            for (int j = 0; j < stmt->as.if_stmt.n_elifs; j++) dsl_menudet_demote_loop_locals(ctx, &stmt->as.if_stmt.elif_branches[j].block);
            if (stmt->as.if_stmt.has_else) dsl_menudet_demote_loop_locals(ctx, &stmt->as.if_stmt.else_block);
        }
        else if (stmt->kind == ME_DSL_STMT_FOR) dsl_menudet_demote_loop_locals(ctx, &stmt->as.for_loop.body);
        else if (stmt->kind == ME_DSL_STMT_WHILE) dsl_menudet_demote_loop_locals(ctx, &stmt->as.while_loop.body);
    }
}

static bool dsl_program_is_dsl(const me_dsl_program *program) {
    if (!program) {
        return false;
    }
    return program->name != NULL;
}

static void dsl_scan_reserved_usage_block(const me_dsl_block *block, int *uses_i_mask,
                                          int *uses_n_mask, bool *uses_ndim,
                                          bool *uses_flat_idx) {
    if (!block) {
        return;
    }
    for (int i = 0; i < block->nstmts; i++) {
        me_dsl_stmt *stmt = block->stmts[i];
        const char *expr_text = NULL;
        if (!stmt) {
            continue;
        }
        switch (stmt->kind) {
        case ME_DSL_STMT_ASSIGN:
            expr_text = stmt->as.assign.value ? stmt->as.assign.value->text : NULL;
            break;
        case ME_DSL_STMT_EXPR:
            expr_text = stmt->as.expr_stmt.expr ? stmt->as.expr_stmt.expr->text : NULL;
            break;
        case ME_DSL_STMT_RETURN:
            expr_text = stmt->as.return_stmt.expr ? stmt->as.return_stmt.expr->text : NULL;
            break;
        case ME_DSL_STMT_PRINT:
            expr_text = stmt->as.print_stmt.call ? stmt->as.print_stmt.call->text : NULL;
            break;
        case ME_DSL_STMT_IF:
            expr_text = stmt->as.if_stmt.cond ? stmt->as.if_stmt.cond->text : NULL;
            break;
        case ME_DSL_STMT_WHILE:
            expr_text = stmt->as.while_loop.cond ? stmt->as.while_loop.cond->text : NULL;
            break;
        case ME_DSL_STMT_FOR:
            expr_text = stmt->as.for_loop.limit ? stmt->as.for_loop.limit->text : NULL;
            break;
        case ME_DSL_STMT_BREAK:
        case ME_DSL_STMT_CONTINUE:
            expr_text = stmt->as.flow.cond ? stmt->as.flow.cond->text : NULL;
            break;
        }
        if (expr_text) {
            if (dsl_expr_uses_identifier(expr_text, "_ndim")) {
                *uses_ndim = true;
            }
            if (dsl_expr_uses_identifier(expr_text, "_flat_idx")) {
                *uses_flat_idx = true;
            }
            for (int d = 0; d < ME_DSL_MAX_NDIM; d++) {
                char name[8];
                snprintf(name, sizeof(name), "_i%d", d);
                if (dsl_expr_uses_identifier(expr_text, name)) {
                    *uses_i_mask |= (1 << d);
                }
                snprintf(name, sizeof(name), "_n%d", d);
                if (dsl_expr_uses_identifier(expr_text, name)) {
                    *uses_n_mask |= (1 << d);
                }
            }
        }
        if (stmt->kind == ME_DSL_STMT_IF) {
            dsl_scan_reserved_usage_block(&stmt->as.if_stmt.then_block, uses_i_mask, uses_n_mask, uses_ndim,
                                          uses_flat_idx);
            for (int j = 0; j < stmt->as.if_stmt.n_elifs; j++) {
                dsl_scan_reserved_usage_block(&stmt->as.if_stmt.elif_branches[j].block,
                                              uses_i_mask, uses_n_mask, uses_ndim,
                                              uses_flat_idx);
                const char *elif_text = stmt->as.if_stmt.elif_branches[j].cond
                                            ? stmt->as.if_stmt.elif_branches[j].cond->text
                                            : NULL;
                if (elif_text) {
                    if (dsl_expr_uses_identifier(elif_text, "_ndim")) {
                        *uses_ndim = true;
                    }
                    if (dsl_expr_uses_identifier(elif_text, "_flat_idx")) {
                        *uses_flat_idx = true;
                    }
                    for (int d = 0; d < ME_DSL_MAX_NDIM; d++) {
                        char name[8];
                        snprintf(name, sizeof(name), "_i%d", d);
                        if (dsl_expr_uses_identifier(elif_text, name)) {
                            *uses_i_mask |= (1 << d);
                        }
                        snprintf(name, sizeof(name), "_n%d", d);
                        if (dsl_expr_uses_identifier(elif_text, name)) {
                            *uses_n_mask |= (1 << d);
                        }
                    }
                }
            }
            if (stmt->as.if_stmt.has_else) {
                dsl_scan_reserved_usage_block(&stmt->as.if_stmt.else_block,
                                              uses_i_mask, uses_n_mask, uses_ndim,
                                              uses_flat_idx);
            }
        }
        if (stmt->kind == ME_DSL_STMT_FOR) {
            dsl_scan_reserved_usage_block(&stmt->as.for_loop.body, uses_i_mask, uses_n_mask, uses_ndim,
                                          uses_flat_idx);
        }
        if (stmt->kind == ME_DSL_STMT_WHILE) {
            dsl_scan_reserved_usage_block(&stmt->as.while_loop.body, uses_i_mask, uses_n_mask, uses_ndim,
                                          uses_flat_idx);
        }
    }
}

static const char *dsl_skip_space_inline(const char *p) {
    while (p && *p && isspace((unsigned char)*p)) {
        p++;
    }
    return p;
}

static bool dsl_is_ident_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

static char *dsl_trim_copy(const char *start, const char *end) {
    if (!start || !end || end <= start) {
        return NULL;
    }
    while (start < end && isspace((unsigned char)*start)) {
        start++;
    }
    while (end > start && isspace((unsigned char)end[-1])) {
        end--;
    }
    size_t len = (size_t)(end - start);
    char *out = malloc(len + 1);
    if (!out) {
        return NULL;
    }
    memcpy(out, start, len);
    out[len] = '\0';
    return out;
}

static int dsl_utf8_encode(uint32_t cp, char *out, int cap) {
    if (cap < 1) {
        return 0;
    }
    if (cp <= 0x7F) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp <= 0x7FF && cap >= 2) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp <= 0xFFFF && cap >= 3) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    if (cp <= 0x10FFFF && cap >= 4) {
        out[0] = (char)(0xF0 | (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
    return 0;
}

static bool dsl_parse_hex_digits(const char **p, int digits, uint32_t *out) {
    uint32_t value = 0;
    for (int i = 0; i < digits; i++) {
        char c = (*p)[i];
        uint32_t v;
        if (c >= '0' && c <= '9') {
            v = (uint32_t)(c - '0');
        }
        else if (c >= 'a' && c <= 'f') {
            v = (uint32_t)(10 + c - 'a');
        }
        else if (c >= 'A' && c <= 'F') {
            v = (uint32_t)(10 + c - 'A');
        }
        else {
            return false;
        }
        value = (value << 4) | v;
    }
    *p += digits;
    *out = value;
    return true;
}

static char *dsl_unescape_string_literal(const char *text) {
    if (!text) {
        return NULL;
    }
    const char *p = dsl_skip_space_inline(text);
    if (!p || (*p != '"' && *p != '\'')) {
        return NULL;
    }
    char quote = *p++;
    size_t cap = 64;
    size_t len = 0;
    char *out = malloc(cap);
    if (!out) {
        return NULL;
    }
    while (*p && *p != quote) {
        uint32_t cp = 0;
        if (*p == '\\') {
            p++;
            if (!*p) {
                free(out);
                return NULL;
            }
            char esc = *p++;
            switch (esc) {
            case '\\': cp = '\\'; break;
            case '"': cp = '"'; break;
            case '\'': cp = '\''; break;
            case 'n': cp = '\n'; break;
            case 't': cp = '\t'; break;
            case 'u':
                if (!dsl_parse_hex_digits(&p, 4, &cp)) {
                    free(out);
                    return NULL;
                }
                break;
            case 'U':
                if (!dsl_parse_hex_digits(&p, 8, &cp)) {
                    free(out);
                    return NULL;
                }
                break;
            default:
                free(out);
                return NULL;
            }
        }
        else {
            cp = (unsigned char)*p++;
        }

        char utf8[4];
        int wrote = dsl_utf8_encode(cp, utf8, (int)sizeof(utf8));
        if (wrote <= 0) {
            free(out);
            return NULL;
        }
        if (len + (size_t)wrote + 1 > cap) {
            size_t next_cap = cap * 2;
            while (len + (size_t)wrote + 1 > next_cap) {
                next_cap *= 2;
            }
            char *next = realloc(out, next_cap);
            if (!next) {
                free(out);
                return NULL;
            }
            out = next;
            cap = next_cap;
        }
        memcpy(out + len, utf8, (size_t)wrote);
        len += (size_t)wrote;
    }
    if (*p != quote) {
        free(out);
        return NULL;
    }
    out[len] = '\0';
    return out;
}

static int dsl_count_placeholders(const char *fmt) {
    int count = 0;
    if (!fmt) {
        return -1;
    }
    for (size_t i = 0; fmt[i] != '\0'; i++) {
        if (fmt[i] == '{') {
            if (fmt[i + 1] == '{') {
                i++;
                continue;
            }
            if (fmt[i + 1] == '}') {
                count++;
                i++;
                continue;
            }
            return -1;
        }
        if (fmt[i] == '}') {
            if (fmt[i + 1] == '}') {
                i++;
                continue;
            }
            return -1;
        }
    }
    return count;
}

static bool dsl_split_print_args(const char *text, char ***out_args, int *out_nargs) {
    if (!text || !out_args || !out_nargs) {
        return false;
    }
    *out_args = NULL;
    *out_nargs = 0;

    const char *p = dsl_skip_space_inline(text);
    const char *ident = "print";
    size_t ident_len = strlen(ident);
    if (strncmp(p, ident, ident_len) != 0 || dsl_is_ident_char(p[ident_len])) {
        return false;
    }
    p += ident_len;
    p = dsl_skip_space_inline(p);
    if (*p != '(') {
        return false;
    }
    p++;

    const char *arg_start = p;
    int depth = 0;
    bool in_string = false;
    char quote = '\0';
    char **args = NULL;
    int nargs = 0;

    bool closed = false;
    for (; *p; p++) {
        char c = *p;
        if (in_string) {
            if (c == '\\' && p[1]) {
                p++;
                continue;
            }
            if (c == quote) {
                in_string = false;
            }
            continue;
        }
        if (c == '"' || c == '\'') {
            in_string = true;
            quote = c;
            continue;
        }
        if (c == '(') {
            depth++;
            continue;
        }
        if (c == ')') {
            if (depth == 0) {
                char *arg = dsl_trim_copy(arg_start, p);
                if (!arg) {
                    goto fail;
                }
                char **next_args = realloc(args, (size_t)(nargs + 1) * sizeof(*next_args));
                if (!next_args) {
                    free(arg);
                    goto fail;
                }
                args = next_args;
                args[nargs++] = arg;
                p++;
                closed = true;
                break;
            }
            depth--;
            continue;
        }
        if (c == ',' && depth == 0) {
            char *arg = dsl_trim_copy(arg_start, p);
            if (!arg) {
                goto fail;
            }
            char **next_args = realloc(args, (size_t)(nargs + 1) * sizeof(*next_args));
            if (!next_args) {
                free(arg);
                goto fail;
            }
            args = next_args;
            args[nargs++] = arg;
            arg_start = p + 1;
        }
    }

    if (!closed) {
        goto fail;
    }
    p = dsl_skip_space_inline(p);
    if (*p != '\0') {
        goto fail;
    }

    *out_args = args;
    *out_nargs = nargs;
    return true;

fail:
    if (args) {
        for (int i = 0; i < nargs; i++) {
            free(args[i]);
        }
    }
    free(args);
    return false;
}

static void dsl_mark_scalar_inputs(me_expr *expr, const me_dsl_compiled_program *program) {
    if (!expr) return;
    if (TYPE_MASK(expr->type) == ME_VARIABLE && is_synthetic_address(expr->bound)) {
        int index = (int)((const char *)expr->bound - synthetic_var_addresses);
        if (index >= 0 && index < ME_MAX_VARS &&
            program->semantic_profile == ME_DSL_PROFILE_MENUDET_0_1 && program->numpy_weak_vars[index]) {
            expr->flags |= ME_EXPR_FLAG_WEAK_SCALAR;
        }
        if (index >= 0 && index < program->n_inputs && program->vars.uniform[index]) {
            expr->flags |= ME_EXPR_FLAG_UNIFORM_INPUT;
        }
    }
    for (int i = 0; i < ARITY(expr->type); i++) dsl_mark_scalar_inputs(expr->parameters[i], program);
}

me_dtype dsl_menudet_cast_dtype(const me_expr *expr) {
    if (!expr || !IS_FUNCTION(expr->type) || ARITY(expr->type) != 1) return ME_AUTO;
    if ((expr->flags & ME_EXPR_FLAG_NUMPY_1_1) && (expr->flags & ME_EXPR_FLAG_EXPLICIT_DTYPE) &&
        (expr->function == (const void *)dsl_cast_int_intrinsic ||
         expr->function == (const void *)dsl_cast_float_intrinsic)) return expr->dtype;
    if (expr->function == (const void *)dsl_cast_int_intrinsic) return ME_INT64;
    if (expr->function == (const void *)dsl_cast_float_intrinsic) return ME_FLOAT64;
    if (expr->function == (const void *)dsl_cast_bool_intrinsic) return ME_BOOL;
    return ME_AUTO;
}

static void dsl_mark_integer_powers(me_expr *expr) {
    if (!expr) return;
    expr->flags |= ME_EXPR_FLAG_INTEGER_POWERS;
    if (IS_FUNCTION(expr->type)) {
        for (int i=0; i<ARITY(expr->type); i++) dsl_mark_integer_powers(expr->parameters[i]);
    }
}

static void dsl_mark_value_casts(me_expr *expr, me_dsl_fp_mode fp_mode, bool preserve_bool_output) {
    if (!expr || (!IS_FUNCTION(expr->type) && !IS_CLOSURE(expr->type))) {
        return;
    }
    if (IS_FUNCTION(expr->type) && ARITY(expr->type) == 1 &&
        (expr->function == (const void *)dsl_cast_int_intrinsic ||
         expr->function == (const void *)dsl_cast_bool_intrinsic)) {
        expr->flags |= ME_EXPR_FLAG_DSL_VALUE_CAST;
        if (expr->function == (const void *)dsl_cast_bool_intrinsic) {
            expr->flags |= ME_EXPR_FLAG_DSL_BOOL_CAST;
        }
    }
    if (fp_mode == ME_DSL_FP_STRICT && IS_FUNCTION(expr->type) && ARITY(expr->type) == 1 &&
        (expr->function == (const void *)sin || expr->function == (const void *)cos)) {
        const me_expr *arg = expr->parameters[0];
        if (arg && TYPE_MASK(arg->type) == ME_VARIABLE && arg->dtype == ME_FLOAT32) {
            expr->flags |= ME_EXPR_FLAG_DSL_STRICT_F32_MATH;
        }
    }
    for (int i = 0; i < ARITY(expr->type); i++) {
        dsl_mark_value_casts(expr->parameters[i], fp_mode, false);
    }
    /* Arithmetic on bool() results in a requested floating context must use
     * numeric 0/1 operands, not compute into one-byte Boolean storage first.
     * In particular, a sum of two true values is 2, not an invalid bool byte.
     * Boolean-output arithmetic and mixed operand promotion remain separate. */
    if (me_arithmetic_operator(expr) &&
        (expr->dtype == ME_FLOAT32 || expr->dtype == ME_FLOAT64) &&
        infer_result_type(expr) == ME_BOOL) {
        expr->flags |= ME_EXPR_FLAG_EXPLICIT_DTYPE | ME_EXPR_FLAG_DSL_FLOAT_BOOL_ARITH;
    }
    /* Boolean operands are numeric 0/1, not one-byte arithmetic storage.
     * Keep fractional literals and intermediate values until the requested
     * Boolean output (or an explicit bool() intrinsic) performs nonzero truth.
     * Integral literals/Boolean-only arithmetic use int64; fractional literals
     * use float64. Wide integral/mixed arithmetic remains a separate audit. */
    if (me_arithmetic_operator(expr) && expr->dtype == ME_BOOL) {
        for (int i = 0; i < ARITY(expr->type); i++) {
            me_expr *operand = expr->parameters[i];
            if (TYPE_MASK(operand->type) == ME_CONSTANT && operand->dtype == ME_BOOL) {
                operand->dtype = trunc(operand->value) == operand->value ? ME_INT64 : ME_FLOAT64;
            }
        }
        me_dtype computation = infer_result_type(expr);
        if (computation == ME_BOOL) {
            expr->flags |= ME_EXPR_FLAG_DSL_BOOL_NUMERIC_ARITH;
            computation = ME_INT64;
        }
        if (!preserve_bool_output) expr->dtype = computation;
    }
}

static bool dsl_compile_expr(dsl_compile_ctx *ctx, const me_dsl_expr *expr_node,
                             me_dtype expr_dtype, me_dsl_compiled_expr *out_expr) {
    if (!ctx || !expr_node || !out_expr) {
        return false;
    }
    memset(out_expr, 0, sizeof(*out_expr));
    int cast_error_offset = -1;
    if (!dsl_validate_cast_intrinsics_usage(expr_node->text, &cast_error_offset)) {
        dsl_set_error_reason(ctx, "invalid cast intrinsic usage: int()/float()/bool() must be called as functions");
        if (ctx->error_pos) {
            int offset = dsl_offset_from_linecol(ctx->source, expr_node->line, expr_node->column);
            if (offset >= 0 && cast_error_offset > 0) {
                *ctx->error_pos = offset + cast_error_offset - 1;
            }
            else {
                *ctx->error_pos = offset >= 0 ? offset : -1;
            }
        }
        return false;
    }
    me_variable cast_funcs[13];
    int cast_count = 0;
    cast_funcs[cast_count++] = (me_variable){
        .name = "int",
        .dtype = dsl_menudet_typed_profile(ctx->program->semantic_profile) ? ME_AUTO : dsl_cast_int_target_dtype(expr_dtype),
        .address = (const void *)dsl_cast_int_intrinsic,
        .type = ME_FUNCTION1 | ME_FLAG_PURE,
        .context = NULL,
        .itemsize = 0
    };
    cast_funcs[cast_count++] = (me_variable){
        .name = "float",
        .dtype = dsl_menudet_typed_profile(ctx->program->semantic_profile) ? ME_AUTO : dsl_cast_float_target_dtype(expr_dtype),
        .address = (const void *)dsl_cast_float_intrinsic,
        .type = ME_FUNCTION1 | ME_FLAG_PURE,
        .context = NULL,
        .itemsize = 0
    };
    cast_funcs[cast_count++] = (me_variable){
        .name = "bool",
        .dtype = dsl_menudet_typed_profile(ctx->program->semantic_profile) ? ME_AUTO : ME_BOOL,
        .address = (const void *)dsl_cast_bool_intrinsic,
        .type = ME_FUNCTION1 | ME_FLAG_PURE,
        .context = NULL,
        .itemsize = 0
    };

    if (ctx->program->semantic_profile == ME_DSL_PROFILE_MENUDET_0_1) {
        static const char *names[] = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float32", "float64"};
        static const me_dtype types[] = {ME_INT8, ME_INT16, ME_INT32, ME_INT64, ME_UINT8, ME_UINT16, ME_UINT32, ME_UINT64, ME_FLOAT32, ME_FLOAT64};
        for (int i = 0; i < 10; i++) {
            cast_funcs[cast_count++] = (me_variable){.name = names[i], .dtype = types[i],
                .address = i < 8 ? (const void *)dsl_cast_int_intrinsic : (const void *)dsl_cast_float_intrinsic,
                .type = ME_FUNCTION1 | ME_FLAG_PURE};
        }
    }
    me_variable *all_funcs = NULL;
    int all_func_count = ctx->func_count + cast_count;
    if (all_func_count > 0) {
        all_funcs = calloc((size_t)all_func_count, sizeof(*all_funcs));
        if (!all_funcs) {
            return false;
        }
        for (int i = 0; i < ctx->func_count; i++) {
            all_funcs[i] = ctx->funcs[i];
        }
        for (int i = 0; i < cast_count; i++) {
            all_funcs[ctx->func_count + i] = cast_funcs[i];
        }
    }

    me_variable *lookup = NULL;
    int lookup_count = 0;
    if (!dsl_build_var_lookup(&ctx->program->vars, all_funcs, all_func_count,
                              &lookup, &lookup_count)) {
        free(all_funcs);
        return false;
    }
    free(all_funcs);
    me_expr *compiled = NULL;
    int local_error = 0;
    int rc = private_compile_profile_ex(expr_node->text, lookup, lookup_count,
                                        NULL, 0, expr_dtype, ctx->program->semantic_profile,
                                        &local_error, &compiled);
    free(lookup);
    if (rc != ME_COMPILE_SUCCESS || !compiled) {
        dsl_set_error_reason(ctx, "failed to compile DSL expression");
        if (ctx->error_pos) {
            int offset = dsl_offset_from_linecol(ctx->source, expr_node->line, expr_node->column);
            if (offset >= 0 && local_error > 0) {
                *ctx->error_pos = offset + local_error - 1;
            }
            else {
                *ctx->error_pos = offset >= 0 ? offset : -1;
            }
        }
        if (compiled) {
            me_free(compiled);
        }
        return false;
    }
    int *indices = NULL;
    if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
        char reason[256];
        dsl_mark_scalar_inputs(compiled, ctx->program);
        if (!dsl_menudet_type_expr_profile(&compiled, expr_dtype, ctx->program->semantic_profile, reason, sizeof(reason))) {
            dsl_set_error_reason(ctx, reason);
            if (ctx->error_pos) *ctx->error_pos = dsl_offset_from_linecol(ctx->source, expr_node->line, expr_node->column);
            me_free(compiled);
            return false;
        }
        if (ctx->program->integer_powers) dsl_mark_integer_powers(compiled);
    }
    else {
        dsl_mark_value_casts(compiled, ctx->program->fp_mode, expr_dtype == ME_BOOL);
    }
    int count = 0;
    if (!dsl_collect_var_indices(compiled, &indices, &count)) {
        me_free(compiled);
        free(indices);
        return false;
    }
    /* A reduction inside per-element control flow silently produces wrong
     * results past element 0 (the reduction collapses the whole block while the
     * surrounding mask is per-element).  Reject it rather than mislead.
     * Conditions are exempt: any()/all() collapsing to a scalar is the
     * documented idiom there. Menudet 1.1 uniform conditionals are safe: all
     * participating lanes select the same branch. Loops remain excluded. */
    if (ctx->control_depth > 0 && ctx->in_condition == 0 &&
        !ctx->menudet_synthetic_expr && contains_reduction(compiled) &&
        !(ctx->program->semantic_profile == ME_DSL_PROFILE_MENUDET_0_1 &&
          ctx->loop_depth == 0 && ctx->varying_control_depth == 0)) {
        dsl_set_error_reason(ctx,
            "reductions (sum/mean/prod/min/max/any/all) are not supported inside "
            "if/for/while bodies; compute the reduction outside the control flow");
        me_free(compiled);
        free(indices);
        memset(out_expr, 0, sizeof(*out_expr));
        return false;
    }

    out_expr->expr = compiled;
    out_expr->var_indices = indices;
    out_expr->n_vars = count;
    return true;
}

static bool dsl_compile_condition_expr(dsl_compile_ctx *ctx, const me_dsl_expr *expr_node,
                                       me_dsl_compiled_expr *out_expr) {
    if (!ctx || !expr_node || !expr_node->text || !out_expr) {
        return false;
    }
    int saved_error = 0;
    if (ctx->error_pos) {
        saved_error = *ctx->error_pos;
    }

    ctx->in_condition++;
    const bool cond_ok = dsl_compile_expr(ctx, expr_node, ME_AUTO, out_expr);
    ctx->in_condition--;
    if (cond_ok) {
        return true;
    }

    if (ctx->error_pos) {
        *ctx->error_pos = saved_error;
    }
    size_t expr_len = strlen(expr_node->text);
    size_t need = expr_len + 16;
    char *truthy_text = malloc(need);
    if (!truthy_text) {
        return false;
    }
    snprintf(truthy_text, need, "(%s) != \"\"", expr_node->text);
    me_dsl_expr truthy_expr = {
        .text = truthy_text,
        .line = expr_node->line,
        .column = expr_node->column
    };
    bool ok = dsl_compile_expr(ctx, &truthy_expr, ME_BOOL, out_expr);
    free(truthy_text);
    return ok;
}

static bool dsl_split_top_level_csv(const char *text, char ***out_parts, int *out_nparts) {
    if (!text || !out_parts || !out_nparts) {
        return false;
    }
    *out_parts = NULL;
    *out_nparts = 0;

    const char *part_start = text;
    const char *p = text;
    int paren_depth = 0;
    int bracket_depth = 0;
    int brace_depth = 0;
    char quote = '\0';
    char **parts = NULL;
    int nparts = 0;

    while (*p) {
        char c = *p;
        if (quote) {
            if (c == '\\' && p[1] != '\0') {
                p += 2;
                continue;
            }
            if (c == quote) {
                quote = '\0';
            }
            p++;
            continue;
        }
        if (c == '"' || c == '\'') {
            quote = c;
            p++;
            continue;
        }
        if (c == '(') {
            paren_depth++;
            p++;
            continue;
        }
        if (c == ')') {
            if (paren_depth > 0) {
                paren_depth--;
            }
            p++;
            continue;
        }
        if (c == '[') {
            bracket_depth++;
            p++;
            continue;
        }
        if (c == ']') {
            if (bracket_depth > 0) {
                bracket_depth--;
            }
            p++;
            continue;
        }
        if (c == '{') {
            brace_depth++;
            p++;
            continue;
        }
        if (c == '}') {
            if (brace_depth > 0) {
                brace_depth--;
            }
            p++;
            continue;
        }
        if (c == ',' && paren_depth == 0 && bracket_depth == 0 && brace_depth == 0) {
            char *part = dsl_trim_copy(part_start, p);
            if (!part || part[0] == '\0') {
                free(part);
                for (int i = 0; i < nparts; i++) {
                    free(parts[i]);
                }
                free(parts);
                return false;
            }
            char **next = realloc(parts, (size_t)(nparts + 1) * sizeof(*next));
            if (!next) {
                free(part);
                for (int i = 0; i < nparts; i++) {
                    free(parts[i]);
                }
                free(parts);
                return false;
            }
            parts = next;
            parts[nparts++] = part;
            part_start = p + 1;
        }
        p++;
    }

    if (quote || paren_depth != 0 || bracket_depth != 0 || brace_depth != 0) {
        for (int i = 0; i < nparts; i++) {
            free(parts[i]);
        }
        free(parts);
        return false;
    }

    char *tail = dsl_trim_copy(part_start, p);
    if (!tail || tail[0] == '\0') {
        free(tail);
        for (int i = 0; i < nparts; i++) {
            free(parts[i]);
        }
        free(parts);
        return false;
    }
    char **next = realloc(parts, (size_t)(nparts + 1) * sizeof(*next));
    if (!next) {
        free(tail);
        for (int i = 0; i < nparts; i++) {
            free(parts[i]);
        }
        free(parts);
        return false;
    }
    parts = next;
    parts[nparts++] = tail;

    *out_parts = parts;
    *out_nparts = nparts;
    return true;
}

static bool dsl_compile_range_bound_expr(dsl_compile_ctx *ctx, const char *text,
                                         int line, int column,
                                         me_dsl_compiled_expr *out_expr) {
    if (!ctx || !text || !out_expr) {
        return false;
    }
    me_dsl_expr expr = {
        .text = (char *)text,
        .line = line,
        .column = column
    };
    return dsl_compile_expr(ctx, &expr, ME_AUTO, out_expr);
}

static bool dsl_compile_for_range_args(dsl_compile_ctx *ctx, const me_dsl_stmt *stmt,
                                       me_dsl_compiled_stmt *compiled) {
    if (!ctx || !stmt || !compiled || !stmt->as.for_loop.limit || !stmt->as.for_loop.limit->text) {
        return false;
    }

    char **parts = NULL;
    int nparts = 0;
    if (!dsl_split_top_level_csv(stmt->as.for_loop.limit->text, &parts, &nparts)) {
        if (ctx->error_pos) {
            *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
        }
        return false;
    }
    if (nparts < 1 || nparts > 3) {
        if (ctx->error_pos) {
            *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
        }
        for (int i = 0; i < nparts; i++) {
            free(parts[i]);
        }
        free(parts);
        return false;
    }

    const char *start_text = "0";
    const char *stop_text = parts[0];
    const char *step_text = "1";
    if (nparts == 2) {
        start_text = parts[0];
        stop_text = parts[1];
    }
    else if (nparts == 3) {
        start_text = parts[0];
        stop_text = parts[1];
        step_text = parts[2];
    }

    bool ok = dsl_compile_range_bound_expr(ctx, start_text, stmt->line, stmt->column,
                                           &compiled->as.for_loop.start) &&
              dsl_compile_range_bound_expr(ctx, stop_text, stmt->line, stmt->column,
                                           &compiled->as.for_loop.stop) &&
              dsl_compile_range_bound_expr(ctx, step_text, stmt->line, stmt->column,
                                           &compiled->as.for_loop.step);
    if (!ok) {
        dsl_compiled_expr_free(&compiled->as.for_loop.start);
        dsl_compiled_expr_free(&compiled->as.for_loop.stop);
        dsl_compiled_expr_free(&compiled->as.for_loop.step);
    }

    for (int i = 0; i < nparts; i++) {
        free(parts[i]);
    }
    free(parts);
    return ok;
}

static bool dsl_jit_ir_resolve_dtype(void *resolve_ctx, const me_dsl_expr *expr,
                                     me_dsl_jit_ir_resolve_mode mode,
                                     me_dtype *out_dtype) {
    dsl_compile_ctx *ctx = (dsl_compile_ctx *)resolve_ctx;
    if (!ctx || !expr || !out_dtype) {
        return false;
    }
    me_dsl_compiled_expr compiled_expr;
    me_dtype expr_dtype = ME_AUTO;
    if (mode == ME_DSL_JIT_IR_RESOLVE_OUTPUT) {
        expr_dtype = ctx->output_dtype_auto ? ME_AUTO : ctx->output_dtype;
    }
    int saved_error = 0;
    if (ctx->error_pos) {
        saved_error = *ctx->error_pos;
    }
    if (!dsl_compile_expr(ctx, expr, expr_dtype, &compiled_expr)) {
        if (ctx->error_pos) {
            *ctx->error_pos = saved_error;
        }
        return false;
    }
    *out_dtype = me_get_dtype(compiled_expr.expr);
    dsl_compiled_expr_free(&compiled_expr);
    if (ctx->error_pos) {
        *ctx->error_pos = saved_error;
    }
    return true;
}

/* Do not infer division semantics from the requested output dtype or C's usual
 * promotions. The interpreter's compiled tree contains the actual operand and
 * intermediate types (including constant folding and explicit conversions). */
static const char *dsl_jit_arithmetic_ctype(me_dtype dtype) {
    switch (dtype) {
    case ME_BOOL: return "bool";
    case ME_INT32: return "int32_t";
    case ME_INT64: return "int64_t";
    case ME_FLOAT32: return "float";
    case ME_FLOAT64: return "double";
    default: return NULL;
    }
}

static char *dsl_jit_typed_arithmetic(const dsl_compile_ctx *ctx, const me_expr *node, int depth) {
    if (!node || depth > 128) {
        return NULL;
    }
    const char *ctype = dsl_jit_arithmetic_ctype(node->dtype);
    if (!ctype) {
        return NULL;
    }
    char leaf[128];
    const char *value = NULL;
    int kind = TYPE_MASK(node->type);
    if (kind == ME_CONSTANT) {
        if (!isfinite(node->value)) {
            return NULL;
        }
        /* C99 hex floats preserve the exact optimized value and signed zero. */
        snprintf(leaf, sizeof(leaf), "%a", node->value);
        value = leaf;
    }
    else if (kind == ME_VARIABLE && is_synthetic_address(node->bound)) {
        int index = (int)((const char *)node->bound - synthetic_var_addresses);
        if (index < 0 || index >= ctx->program->vars.count) {
            return NULL;
        }
        value = ctx->program->vars.names[index];
    }
    if (value) {
        size_t size = strlen(value) + strlen(ctype) + 16;
        char *out = malloc(size);
        if (out) snprintf(out, size, "((%s)(%s))", ctype, value);
        return out;
    }
    if (!IS_FUNCTION(node->type)) {
        return NULL;
    }
    int arity = ARITY(node->type);
    const char *op = me_arithmetic_operator(node);
    bool conversion = arity == 1 && (node->function == NULL ||
        node->function == (const void *)dsl_cast_int_intrinsic ||
        node->function == (const void *)dsl_cast_float_intrinsic ||
        node->function == (const void *)dsl_cast_bool_intrinsic);
    const me_expr *child = arity ? node->parameters[0] : NULL;
    /* Intrinsics with expression arguments have additional evaluator dispatch
     * rules which are not represented by dtype alone. Only lower leaf casts;
     * nested casts remain a separate semantic audit, not guessed C semantics. */
    if (conversion && node->function != NULL && child &&
        TYPE_MASK(child->type) != ME_CONSTANT && TYPE_MASK(child->type) != ME_VARIABLE) {
        return NULL;
    }
    /* Unsupported calls/conditions retain the interpreter rather than emitting
     * an untyped division. Boolean arithmetic has a distinct native eval path. */
    if ((!op && !conversion) || (op && node->dtype != ME_FLOAT32 && node->dtype != ME_FLOAT64)) {
        return NULL;
    }
    if (op) {
        for (int i = 0; i < arity; i++) {
            const me_expr *operand = node->parameters[i];
            if (operand && me_arithmetic_operator(operand) && operand->dtype != node->dtype) {
                return NULL;
            }
            /* The native scalar-constant division path uses a double callback;
             * do not pre-round an inexact constant to float32 in generated C. */
            if (!strcmp(op, "/") && node->dtype == ME_FLOAT32 && operand &&
                TYPE_MASK(operand->type) == ME_CONSTANT && (double)(float)operand->value != operand->value) {
                return NULL;
            }
        }
    }
    char *left = dsl_jit_typed_arithmetic(ctx, node->parameters[0], depth + 1);
    char *right = arity == 2 ? dsl_jit_typed_arithmetic(ctx, node->parameters[1], depth + 1) : NULL;
    if (!left || (arity == 2 && !right)) {
        free(left);
        free(right);
        return NULL;
    }
    size_t size = strlen(left) + (right ? strlen(right) : 0) + strlen(ctype) * 3 + 64;
    char *out = malloc(size);
    if (out && arity == 2) {
        snprintf(out, size, "((%s)(((%s)(%s)) %s ((%s)(%s))))",
                 ctype, ctype, left, op, ctype, right);
    }
    else if (out && node->function == (const void *)dsl_cast_int_intrinsic) {
        snprintf(out, size, "((%s)((double)((int64_t)((double)(%s)))))", ctype, left);
    }
    else if (out && node->function == (const void *)dsl_cast_bool_intrinsic) {
        snprintf(out, size, "((%s)(((double)(%s)) != 0.0))", ctype, left);
    }
    else if (out) {
        snprintf(out, size, "((%s)(%s((%s)(%s))))", ctype, conversion ? "" : op, ctype, left);
    }
    free(left);
    free(right);
    return out;
}

/* Only leaf sin/cos and comparisons against exact constants are certified here.
 * In particular, do not infer contextual arithmetic or nested call dispatch
 * from node dtype alone. A float32 math result rounds before output widening
 * or comparison, not after either operation. */
static char *dsl_jit_leaf_math(const dsl_compile_ctx *ctx, const me_expr *node) {
    if (!node || !IS_FUNCTION(node->type) || ARITY(node->type) != 1 ||
        !(node->flags & ME_EXPR_FLAG_FLOAT_MATH)) return NULL;
    const char *function = node->function == (const void *)sin ? "sinf" :
                           node->function == (const void *)cos ? "cosf" : NULL;
    const me_expr *arg = node->parameters[0];
    if (!function || !arg || TYPE_MASK(arg->type) != ME_VARIABLE ||
        arg->dtype != ME_FLOAT32 || infer_result_type(node) != ME_FLOAT32) return NULL;
    char *input = dsl_jit_typed_arithmetic(ctx, arg, 0);
    if (!input) return NULL;
    size_t size = strlen(input) + 32;
    char *out = malloc(size);
    if (out) snprintf(out, size, "((float)%s(%s))", function, input);
    free(input);
    return out;
}

static char *dsl_jit_typed_leaf_math(const dsl_compile_ctx *ctx, const me_expr *node) {
    char *out = dsl_jit_leaf_math(ctx, node);
    if (out || !node) return out;
    const char *op = me_comparison_operator(node);
    if (!op) return NULL;
    const me_expr *left = node->parameters[0], *right = node->parameters[1];
    const me_expr *constant = TYPE_MASK(right->type) == ME_CONSTANT ? right : left;
    const me_expr *math = constant == right ? left : right;
    if (TYPE_MASK(constant->type) != ME_CONSTANT || !isfinite(constant->value) ||
        (double)(float)constant->value != constant->value) return NULL;
    char *value = dsl_jit_leaf_math(ctx, math);
    if (!value) return NULL;
    char literal[128];
    snprintf(literal, sizeof(literal), "((float)%a)", constant->value);
    size_t size = strlen(value) + strlen(literal) + 32;
    out = malloc(size);
    if (out) snprintf(out, size, "((%s) %s (%s))",
                      constant == right ? value : literal, op, constant == right ? literal : value);
    free(value);
    return out;
}

/* The pure floating arithmetic slice deliberately excludes general calls/conversions,
 * comparisons and division. Unlike division's double callback, native +, -,
 * and * round scalar constants to the evaluator's dtype before operating. */
static char *dsl_jit_pure_float_arithmetic(const dsl_compile_ctx *ctx, const me_expr *node, int depth) {
    if (!node || depth > 128) return NULL;
    if (TYPE_MASK(node->type) == ME_CONSTANT || TYPE_MASK(node->type) == ME_VARIABLE) {
        if (node->dtype != ME_FLOAT32 && node->dtype != ME_FLOAT64) return NULL;
        return dsl_jit_typed_arithmetic(ctx, node, depth);
    }
    /* float() is an identity only within this same-dtype float32 slice. Its
     * callback passes through double, which exactly represents every float32
     * value; the result rounds back before any enclosing arithmetic. Do not
     * infer mixed/integral argument dispatch from the conversion's dtype. */
    if (IS_FUNCTION(node->type) && ARITY(node->type) == 1 &&
        node->function == (const void *)dsl_cast_float_intrinsic &&
        node->dtype == ME_FLOAT32 && infer_result_type(node->parameters[0]) == ME_FLOAT32) {
        return dsl_jit_pure_float_arithmetic(ctx, node->parameters[0], depth + 1);
    }
    const char *op = me_arithmetic_operator(node);
    me_dtype dtype = infer_result_type(node);
    if (!op || !strcmp(op, "/") || (dtype != ME_FLOAT32 && dtype != ME_FLOAT64)) return NULL;
    int arity = ARITY(node->type);
    const me_expr *left_node = node->parameters[0];
    const me_expr *right_node = arity == 2 ? node->parameters[1] : NULL;
    /* Mixed intermediate dispatch is a separate audit: do not guess its rule. */
    if (infer_result_type(left_node) != dtype ||
        (right_node && infer_result_type(right_node) != dtype)) return NULL;
    char *left = NULL, *right = NULL;
    const me_expr *operands[] = {left_node, right_node};
    char **texts[] = {&left, &right};
    for (int i = 0; i < arity; i++) {
        *texts[i] = dsl_jit_pure_float_arithmetic(ctx, operands[i], depth + 1);
    }
    if (!left || (arity == 2 && !right)) {
        free(left);
        free(right);
        return NULL;
    }
    const char *ctype = dsl_jit_arithmetic_ctype(dtype);
    size_t size = strlen(left) + (right ? strlen(right) : 0) + 128;
    char *out = malloc(size);
    if (out && arity == 2) {
        snprintf(out, size, "((%s)(((%s)(%s)) %s ((%s)(%s))))",
                 ctype, ctype, left, op, ctype, right);
    }
    else if (out) {
        snprintf(out, size, "((%s)(-(%s)))", ctype, left);
    }
    free(left);
    free(right);
    return out;
}

static bool dsl_jit_is_bool_local(const dsl_compile_ctx *ctx, const me_expr *node) {
    if (!node || TYPE_MASK(node->type) != ME_VARIABLE || !is_synthetic_address(node->bound)) return false;
    int index = (int)((const char *)node->bound - synthetic_var_addresses);
    const me_dsl_compiled_block *block = &ctx->program->block;
    for (int i = 0; i < block->nstmts; i++) {
        const me_dsl_compiled_stmt *stmt = block->stmts[i];
        if (stmt->kind == ME_DSL_STMT_ASSIGN &&
            ctx->program->local_var_indices[stmt->as.assign.local_slot] == index &&
            (stmt->as.assign.value.expr->flags & ME_EXPR_FLAG_DSL_BOOL_CAST)) return true;
    }
    return false;
}

static void dsl_jit_bind_division_expr(dsl_compile_ctx *ctx, me_dsl_jit_ir_expr *ir,
                                      const me_dsl_compiled_expr *compiled) {
    if (ir->text && strchr(ir->text, '/')) {
        if (compiled->expr && (compiled->expr->dtype == ME_FLOAT32 || compiled->expr->dtype == ME_FLOAT64)) {
            ir->division_c = dsl_jit_typed_arithmetic(ctx, compiled->expr, 0);
        }
    }
    else {
        ir->math_c = dsl_jit_typed_leaf_math(ctx, compiled->expr);
        if (compiled->expr && (compiled->expr->flags & ME_EXPR_FLAG_DSL_FLOAT_BOOL_ARITH)) {
            ir->arithmetic_c = dsl_jit_typed_arithmetic(ctx, compiled->expr, 0);
        }
        /* A bool() assignment can be a floating local in the interpreter but
         * a Boolean local in source-derived IR. Cast before unary negation so
         * false produces floating -0, rather than integer zero widened later.
         * Do not enable general float64 tree lowering/hybrid exclusion here. */
        if (!ir->arithmetic_c && compiled->expr &&
            me_arithmetic_operator(compiled->expr) && ARITY(compiled->expr->type) == 1 &&
            dsl_jit_is_bool_local(ctx, compiled->expr->parameters[0]) &&
            infer_result_type(compiled->expr) == ME_FLOAT64) {
            ir->arithmetic_c = dsl_jit_pure_float_arithmetic(ctx, compiled->expr, 0);
        }
        if (!ir->math_c && !ir->arithmetic_c && compiled->expr &&
            (me_arithmetic_operator(compiled->expr) ||
             compiled->expr->function == (const void *)dsl_cast_float_intrinsic) &&
            infer_result_type(compiled->expr) == ME_FLOAT32 &&
            (compiled->expr->dtype == ME_FLOAT32 || compiled->expr->dtype == ME_FLOAT64)) {
            ir->arithmetic_c = dsl_jit_pure_float_arithmetic(ctx, compiled->expr, 0);
        }
    }
}

static void dsl_jit_bind_divisions(dsl_compile_ctx *ctx, me_dsl_jit_ir_block *ir,
                                  const me_dsl_compiled_block *compiled) {
    for (int i = 0; i < ir->nstmts; i++) {
        me_dsl_jit_ir_stmt *stmt = ir->stmts[i];
        for (int j = 0; j < compiled->nstmts; j++) {
            const me_dsl_compiled_stmt *native = compiled->stmts[j];
            if (stmt->line != native->line || stmt->column != native->column) {
                continue;
            }
            switch (stmt->kind) {
            case ME_DSL_JIT_IR_STMT_ASSIGN:
                if (native->kind != ME_DSL_STMT_ASSIGN || strcmp(stmt->as.assign.name,
                    ctx->program->vars.names[ctx->program->local_var_indices[native->as.assign.local_slot]])) {
                    continue;
                }
                dsl_jit_bind_division_expr(ctx, &stmt->as.assign.value, &native->as.assign.value);
                break;
            case ME_DSL_JIT_IR_STMT_RETURN:
                if (native->kind != ME_DSL_STMT_RETURN) continue;
                dsl_jit_bind_division_expr(ctx, &stmt->as.return_stmt.expr, &native->as.return_stmt.expr);
                break;
            case ME_DSL_JIT_IR_STMT_IF:
                if (native->kind != ME_DSL_STMT_IF) continue;
                dsl_jit_bind_division_expr(ctx, &stmt->as.if_stmt.cond, &native->as.if_stmt.cond);
                dsl_jit_bind_divisions(ctx, &stmt->as.if_stmt.then_block, &native->as.if_stmt.then_block);
                if (stmt->as.if_stmt.n_elifs != native->as.if_stmt.n_elifs) continue;
                for (int k = 0; k < stmt->as.if_stmt.n_elifs; k++) {
                    dsl_jit_bind_division_expr(ctx, &stmt->as.if_stmt.elif_branches[k].cond,
                                               &native->as.if_stmt.elif_branches[k].cond);
                    dsl_jit_bind_divisions(ctx, &stmt->as.if_stmt.elif_branches[k].block,
                                           &native->as.if_stmt.elif_branches[k].block);
                }
                dsl_jit_bind_divisions(ctx, &stmt->as.if_stmt.else_block, &native->as.if_stmt.else_block);
                break;
            case ME_DSL_JIT_IR_STMT_WHILE:
                if (native->kind != ME_DSL_STMT_WHILE) continue;
                dsl_jit_bind_division_expr(ctx, &stmt->as.while_loop.cond, &native->as.while_loop.cond);
                dsl_jit_bind_divisions(ctx, &stmt->as.while_loop.body, &native->as.while_loop.body);
                break;
            case ME_DSL_JIT_IR_STMT_FOR:
                if (native->kind != ME_DSL_STMT_FOR) continue;
                dsl_jit_bind_division_expr(ctx, &stmt->as.for_loop.start, &native->as.for_loop.start);
                dsl_jit_bind_division_expr(ctx, &stmt->as.for_loop.stop, &native->as.for_loop.stop);
                dsl_jit_bind_division_expr(ctx, &stmt->as.for_loop.step, &native->as.for_loop.step);
                dsl_jit_bind_divisions(ctx, &stmt->as.for_loop.body, &native->as.for_loop.body);
                break;
            default:
                break;
            }
            break;
        }
    }
}

static bool dsl_jit_tcc_reserved_index_mix_auto_disabled(const me_dsl_compiled_program *program) {
    if (!program || program->compiler != ME_DSL_COMPILER_LIBTCC) {
        return false;
    }
    if (!program->uses_flat_idx) {
        return false;
    }
    if ((program->uses_i_mask == 0) && (program->uses_n_mask == 0) && !program->uses_ndim) {
        return false;
    }
    return true;
}

static bool dsl_compiled_block_guarantees_return(const me_dsl_compiled_block *block);

static bool dsl_compiled_stmt_guarantees_return(const me_dsl_compiled_stmt *stmt) {
    if (!stmt) {
        return false;
    }
    if (stmt->kind == ME_DSL_STMT_RETURN) {
        return true;
    }
    if (stmt->kind != ME_DSL_STMT_IF) {
        return false;
    }
    if (!stmt->as.if_stmt.has_else) {
        return false;
    }
    if (!dsl_compiled_block_guarantees_return(&stmt->as.if_stmt.then_block)) {
        return false;
    }
    for (int i = 0; i < stmt->as.if_stmt.n_elifs; i++) {
        if (!dsl_compiled_block_guarantees_return(&stmt->as.if_stmt.elif_branches[i].block)) {
            return false;
        }
    }
    return dsl_compiled_block_guarantees_return(&stmt->as.if_stmt.else_block);
}

static bool dsl_compiled_block_guarantees_return(const me_dsl_compiled_block *block) {
    if (!block) {
        return false;
    }
    for (int i = 0; i < block->nstmts; i++) {
        if (dsl_compiled_stmt_guarantees_return(block->stmts[i])) {
            return true;
        }
    }
    return false;
}

static void dsl_try_build_jit_ir(dsl_compile_ctx *ctx, const me_dsl_program *parsed,
                                 me_dsl_compiled_program *program,
                                 bool prepare_runtime) {
    if (!ctx || !parsed || !program) {
        return;
    }

    program->jit_ir = NULL;
    program->jit_ir_fingerprint = 0;
    program->jit_ir_error_line = 0;
    program->jit_ir_error_column = 0;
    program->jit_ir_error[0] = '\0';
    free(program->jit_param_bindings);
    program->jit_param_bindings = NULL;
    program->jit_nparams = 0;
    program->jit_kernel_fn = NULL;
    dsl_menudet_simd_free(program);
#if ME_USE_LIBTCC_FALLBACK
    if (program->jit_tcc_state) {
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__EMSCRIPTEN__)
        if (program->jit_dl_handle_cached) {
            dsl_jit_pos_cache_release_program(program);
        }
        else {
            dsl_jit_libtcc_delete_state(program->jit_tcc_state);
        }
#else
        dsl_jit_libtcc_delete_state(program->jit_tcc_state);
#endif
        program->jit_tcc_state = NULL;
    }
#endif
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__EMSCRIPTEN__)
    if (program->jit_dl_handle) {
        if (program->jit_dl_handle_cached) {
            dsl_jit_pos_cache_release_program(program);
        }
        else {
            dlclose(program->jit_dl_handle);
        }
    }
#endif
    program->jit_dl_handle = NULL;
    program->jit_runtime_key = 0;
    program->jit_pos_cache_id = 0;
    program->jit_dl_handle_cached = false;
    free(program->jit_c_source);
    program->jit_c_source = NULL;
    program->jit_menudet_wasm_source = false;
    program->jit_use_runtime_math_bridge = false;
    program->jit_scalar_math_bridge_enabled = false;
    program->jit_synth_reserved_non_nd = false;
    program->jit_synth_reserved_nd = false;
    program->jit_vec_math_enabled = false;
    program->jit_branch_aware_if_lowering_enabled = false;
    program->jit_hybrid_expr_vec_math_enabled = false;
    program->jit_c_error_line = 0;
    program->jit_c_error_column = 0;
    program->jit_c_error[0] = '\0';
    program->jit_lowering_mode[0] = '\0';
    program->jit_vector_ops[0] = '\0';
    program->jit_lowering_reason[0] = '\0';
    program->menudet_jit_has_arith_bridge = false;
    program->menudet_jit_has_ramp_bridge = false;
    program->menudet_jit_arith_ntemps = 0;
    program->menudet_jit_arith_nnodes = 0;

    if (parsed->nparams < 0) {
        snprintf(program->jit_ir_error, sizeof(program->jit_ir_error), "%s",
                 "invalid dsl parameter metadata");
        dsl_tracef("jit ir skip: fp=%s reason=%s",
                   dsl_fp_mode_name(program->fp_mode), program->jit_ir_error);
        return;
    }

    bool uses_reserved_index_vars = (program->uses_i_mask != 0) ||
                                    (program->uses_n_mask != 0) ||
                                    program->uses_ndim ||
                                    program->uses_flat_idx;
    if (uses_reserved_index_vars && !dsl_jit_index_vars_enabled()) {
        snprintf(program->jit_ir_error, sizeof(program->jit_ir_error), "%s",
                 "reserved index vars disabled by ME_DSL_JIT_INDEX_VARS");
        dsl_tracef("jit ir skip: fp=%s reason=%s",
                   dsl_fp_mode_name(program->fp_mode), program->jit_ir_error);
        return;
    }
    if (uses_reserved_index_vars && dsl_jit_tcc_reserved_index_mix_auto_disabled(program)) {
        snprintf(program->jit_ir_error, sizeof(program->jit_ir_error), "%s",
                 "tcc mixed reserved index vars auto-disabled");
        dsl_tracef("jit ir skip: fp=%s reason=%s",
                   dsl_fp_mode_name(program->fp_mode), program->jit_ir_error);
        return;
    }
    if (uses_reserved_index_vars) {
        int compile_ndims = program->compile_ndims;
        if (compile_ndims <= 0) {
            program->jit_synth_reserved_non_nd = true;
        }
        else {
            program->jit_synth_reserved_nd = true;
        }
    }

    const char **param_names = NULL;
    me_dtype *param_dtypes = NULL;
    me_dsl_jit_param_binding *param_bindings = NULL;
    int jit_param_count = parsed->nparams;
    for (int d = 0; d < ME_DSL_MAX_NDIM; d++) {
        if ((program->uses_i_mask & (1 << d)) && program->idx_i[d] >= 0) {
            jit_param_count++;
        }
        if ((program->uses_n_mask & (1 << d)) && program->idx_n[d] >= 0) {
            jit_param_count++;
        }
    }
    if (program->uses_ndim && program->idx_ndim >= 0) {
        jit_param_count++;
    }
    if (program->uses_flat_idx && program->idx_flat_idx >= 0) {
        jit_param_count++;
    }
    if (program->jit_synth_reserved_nd) {
        jit_param_count++;
    }
    if (jit_param_count > ME_MAX_VARS) {
        snprintf(program->jit_ir_error, sizeof(program->jit_ir_error), "%s",
                 "jit parameter metadata exceeds ME_MAX_VARS");
        dsl_tracef("jit ir skip: fp=%s reason=%s",
                   dsl_fp_mode_name(program->fp_mode), program->jit_ir_error);
        return;
    }

    if (jit_param_count > 0) {
        param_names = calloc((size_t)jit_param_count, sizeof(*param_names));
        param_dtypes = calloc((size_t)jit_param_count, sizeof(*param_dtypes));
        param_bindings = calloc((size_t)jit_param_count, sizeof(*param_bindings));
        if (!param_names || !param_dtypes || !param_bindings) {
            snprintf(program->jit_ir_error, sizeof(program->jit_ir_error), "%s",
                     "out of memory building jit ir metadata");
            dsl_tracef("jit ir skip: fp=%s reason=%s",
                       dsl_fp_mode_name(program->fp_mode), program->jit_ir_error);
            free(param_names);
            free(param_dtypes);
            free(param_bindings);
            return;
        }
    }

    int nparams = 0;
    for (int i = 0; i < parsed->nparams; i++) {
        int idx = dsl_var_table_find(&program->vars, parsed->params[i]);
        if (idx < 0 || idx >= program->vars.count) {
            snprintf(program->jit_ir_error, sizeof(program->jit_ir_error), "%s",
                     "failed to resolve dsl parameter dtype for jit ir");
            dsl_tracef("jit ir skip: fp=%s reason=%s",
                       dsl_fp_mode_name(program->fp_mode), program->jit_ir_error);
            free(param_names);
            free(param_dtypes);
            free(param_bindings);
            return;
        }
        param_names[nparams] = program->vars.names[idx];
        param_dtypes[nparams] = program->vars.dtypes[idx];
        param_bindings[nparams].var_index = idx;
        param_bindings[nparams].dim = -1;
        param_bindings[nparams].kind = ME_DSL_JIT_BIND_USER_INPUT;
        nparams++;
    }
    for (int d = 0; d < ME_DSL_MAX_NDIM; d++) {
        if ((program->uses_i_mask & (1 << d)) && program->idx_i[d] >= 0) {
            int idx = program->idx_i[d];
            param_names[nparams] = program->vars.names[idx];
            param_dtypes[nparams] = program->vars.dtypes[idx];
            param_bindings[nparams].var_index = idx;
            param_bindings[nparams].dim = d;
            param_bindings[nparams].kind = ME_DSL_JIT_BIND_RESERVED_I;
            nparams++;
        }
    }
    for (int d = 0; d < ME_DSL_MAX_NDIM; d++) {
        if ((program->uses_n_mask & (1 << d)) && program->idx_n[d] >= 0) {
            int idx = program->idx_n[d];
            param_names[nparams] = program->vars.names[idx];
            param_dtypes[nparams] = program->vars.dtypes[idx];
            param_bindings[nparams].var_index = idx;
            param_bindings[nparams].dim = d;
            param_bindings[nparams].kind = ME_DSL_JIT_BIND_RESERVED_N;
            nparams++;
        }
    }
    if (program->uses_ndim && program->idx_ndim >= 0) {
        int idx = program->idx_ndim;
        param_names[nparams] = program->vars.names[idx];
        param_dtypes[nparams] = program->vars.dtypes[idx];
        param_bindings[nparams].var_index = idx;
        param_bindings[nparams].dim = -1;
        param_bindings[nparams].kind = ME_DSL_JIT_BIND_RESERVED_NDIM;
        nparams++;
    }
    if (program->uses_flat_idx && program->idx_flat_idx >= 0) {
        int idx = program->idx_flat_idx;
        param_names[nparams] = program->vars.names[idx];
        param_dtypes[nparams] = program->vars.dtypes[idx];
        param_bindings[nparams].var_index = idx;
        param_bindings[nparams].dim = -1;
        param_bindings[nparams].kind = ME_DSL_JIT_BIND_RESERVED_GLOBAL_LINEAR_IDX;
        nparams++;
    }
    if (program->jit_synth_reserved_nd) {
        param_names[nparams] = ME_DSL_JIT_SYNTH_ND_CTX_PARAM;
        param_dtypes[nparams] = ME_INT64;
        param_bindings[nparams].var_index = -1;
        param_bindings[nparams].dim = -1;
        param_bindings[nparams].kind = ME_DSL_JIT_BIND_SYNTH_ND_CTX;
        nparams++;
    }

    me_dsl_error ir_error;
    memset(&ir_error, 0, sizeof(ir_error));
    me_dsl_jit_ir_program *jit_ir = NULL;
    bool ok = me_dsl_jit_ir_build(parsed, param_names, param_dtypes, nparams,
                                  dsl_jit_ir_resolve_dtype, ctx, &jit_ir, &ir_error);

    free(param_names);
    free(param_dtypes);

    if (!ok || !jit_ir) {
        program->jit_ir_error_line = ir_error.line;
        program->jit_ir_error_column = ir_error.column;
        snprintf(program->jit_ir_error, sizeof(program->jit_ir_error), "%s",
                 ir_error.message[0] ? ir_error.message : "jit ir build rejected");
        dsl_tracef("jit ir reject: fp=%s at %d:%d reason=%s",
                   dsl_fp_mode_name(program->fp_mode),
                   program->jit_ir_error_line, program->jit_ir_error_column,
                   program->jit_ir_error);
        me_dsl_jit_ir_free(jit_ir);
        free(param_bindings);
        return;
    }

    program->jit_ir = jit_ir;
    dsl_jit_bind_divisions(ctx, &jit_ir->block, &program->block);
    program->jit_ir_fingerprint = me_dsl_jit_ir_fingerprint(jit_ir);
    program->jit_param_bindings = param_bindings;
    program->jit_nparams = nparams;

    me_dsl_error cg_error;
    memset(&cg_error, 0, sizeof(cg_error));
    me_dsl_jit_cgen_options cg_options;
    memset(&cg_options, 0, sizeof(cg_options));
    cg_options.symbol_name = ME_DSL_JIT_SYMBOL_NAME;
    cg_options.synth_reserved_non_nd = program->jit_synth_reserved_non_nd;
    cg_options.synth_reserved_nd = program->jit_synth_reserved_nd;
    cg_options.synth_nd_ctx_name = ME_DSL_JIT_SYNTH_ND_CTX_PARAM;
    cg_options.synth_nd_compile_ndims = program->compile_ndims;
    char lowering_mode[16] = {0};
    char vector_ops[128] = {0};
    char lowering_reason[128] = {0};
    cg_options.trace_lowering_mode = lowering_mode;
    cg_options.trace_lowering_mode_cap = sizeof(lowering_mode);
    cg_options.trace_vector_ops = vector_ops;
    cg_options.trace_vector_ops_cap = sizeof(vector_ops);
    cg_options.trace_lowering_reason = lowering_reason;
    cg_options.trace_lowering_reason_cap = sizeof(lowering_reason);
    cg_options.has_enable_scalar_math_bridge = true;
    cg_options.enable_scalar_math_bridge = dsl_jit_scalar_math_bridge_enabled();
    cg_options.has_enable_vector_math = true;
    cg_options.enable_vector_math = dsl_jit_vec_math_enabled();
    cg_options.has_enable_hybrid_vector_math = true;
    cg_options.enable_hybrid_vector_math = cg_options.enable_vector_math;
    cg_options.has_enable_hybrid_expr_vector_math = true;
    cg_options.enable_hybrid_expr_vector_math = dsl_jit_hybrid_expr_vector_math_enabled();
    cg_options.has_enable_branch_aware_if_lowering = true;
    cg_options.enable_branch_aware_if_lowering = dsl_jit_branch_aware_if_lowering_enabled();
    if (program->compiler == ME_DSL_COMPILER_LIBTCC) {
        cg_options.enable_hybrid_vector_math = false;
    }
    bool use_bridge = false;
    bool bridge_gate_enabled = dsl_jit_math_bridge_enabled();
    bool cc_bridge_forced = false;
    if (bridge_gate_enabled && program->compiler == ME_DSL_COMPILER_CC) {
        const char *scalar_env = getenv("ME_DSL_JIT_SCALAR_MATH_BRIDGE");
        const char *vec_env = getenv("ME_DSL_JIT_VEC_MATH");
        const char *expr_vec_env = getenv("ME_DSL_JIT_HYBRID_EXPR_VEC_MATH");
        cc_bridge_forced = (scalar_env && cg_options.enable_scalar_math_bridge) ||
            (vec_env && cg_options.enable_vector_math) ||
            (expr_vec_env && cg_options.enable_hybrid_expr_vector_math);
    }
    if (bridge_gate_enabled && program->compiler == ME_DSL_COMPILER_LIBTCC) {
        use_bridge = true;
    }
    else if (bridge_gate_enabled && program->compiler == ME_DSL_COMPILER_CC) {
        if (dsl_jit_cc_math_bridge_available() || cc_bridge_forced) {
            use_bridge = true;
        }
        else {
            dsl_tracef("jit codegen: runtime math bridge unavailable for cc backend");
        }
    }
    else if (!bridge_gate_enabled) {
        dsl_tracef("jit codegen: runtime math bridge disabled by ME_DSL_JIT_MATH_BRIDGE");
    }
    if (program->compiler == ME_DSL_COMPILER_LIBTCC &&
        cg_options.enable_vector_math &&
        !cg_options.enable_hybrid_vector_math) {
        dsl_tracef("jit codegen: hybrid statement vector lowering disabled for tcc backend");
    }
    cg_options.use_runtime_math_bridge = use_bridge;
    char *generated_c = NULL;
    bool cg_ok = me_dsl_jit_codegen_c(jit_ir, ctx->return_dtype, &cg_options,
                                      &generated_c, &cg_error);
    if (!cg_ok || !generated_c) {
        program->jit_c_error_line = cg_error.line;
        program->jit_c_error_column = cg_error.column;
        snprintf(program->jit_c_error, sizeof(program->jit_c_error), "%s",
                 cg_error.message[0] ? cg_error.message : "jit c codegen rejected");
        dsl_tracef("jit codegen reject: fp=%s at %d:%d reason=%s",
                   dsl_fp_mode_name(program->fp_mode),
                   program->jit_c_error_line, program->jit_c_error_column,
                   program->jit_c_error);
        free(generated_c);
        free(program->jit_param_bindings);
        program->jit_param_bindings = NULL;
        program->jit_nparams = 0;
        return;
    }
    program->jit_c_source = generated_c;
    program->jit_use_runtime_math_bridge = cg_options.use_runtime_math_bridge;
    program->jit_scalar_math_bridge_enabled = cg_options.use_runtime_math_bridge &&
                                              cg_options.enable_scalar_math_bridge;
    program->jit_vec_math_enabled = cg_options.use_runtime_math_bridge && cg_options.enable_vector_math;
    program->jit_branch_aware_if_lowering_enabled = cg_options.enable_branch_aware_if_lowering;
    program->jit_hybrid_expr_vec_math_enabled = cg_options.use_runtime_math_bridge &&
                                                cg_options.enable_vector_math &&
                                                cg_options.enable_hybrid_vector_math &&
                                                cg_options.enable_hybrid_expr_vector_math;
    snprintf(program->jit_lowering_mode, sizeof(program->jit_lowering_mode), "%s", lowering_mode);
    snprintf(program->jit_vector_ops, sizeof(program->jit_vector_ops), "%s", vector_ops);
    snprintf(program->jit_lowering_reason, sizeof(program->jit_lowering_reason), "%s", lowering_reason);
    if (program->jit_use_runtime_math_bridge) {
        dsl_tracef("jit codegen: runtime math bridge enabled (scalar=%s vec=%s expr=%s if=%s)",
                   program->jit_scalar_math_bridge_enabled ? "bridge" : "libm",
                   program->jit_vec_math_enabled ? "on" : "off",
                   program->jit_hybrid_expr_vec_math_enabled ? "on" : "off",
                   program->jit_branch_aware_if_lowering_enabled ? "select" : "if");
    }
    dsl_tracef("jit codegen: lowering=%s vec_ops=%s reason=%s",
               program->jit_lowering_mode[0] ? program->jit_lowering_mode : "scalar",
               program->jit_vector_ops[0] ? program->jit_vector_ops : "-",
               program->jit_lowering_reason[0] ? program->jit_lowering_reason : "-");
    dsl_tracef("jit ir built: fp=%s compiler=%s fingerprint=%016llx",
               dsl_fp_mode_name(program->fp_mode),
               dsl_compiler_name(program->compiler),
               (unsigned long long)program->jit_ir_fingerprint);
    if (prepare_runtime) {
        dsl_try_prepare_jit_runtime(program);
    }
    else {
        dsl_tracef("jit runtime skipped: fp=%s compiler=%s reason=jit_mode=off",
                   dsl_fp_mode_name(program->fp_mode),
                   dsl_compiler_name(program->compiler));
    }
}

static bool dsl_compile_block(dsl_compile_ctx *ctx, const me_dsl_block *block,
                              me_dsl_compiled_block *out_block);

static bool dsl_compile_block(dsl_compile_ctx *ctx, const me_dsl_block *block,
                              me_dsl_compiled_block *out_block) {
    if (!ctx || !block || !out_block) {
        return false;
    }
    memset(out_block, 0, sizeof(*out_block));
    for (int i = 0; i < block->nstmts; i++) {
        me_dsl_stmt *stmt = block->stmts[i];
        if (!stmt) {
            continue;
        }
        me_dsl_compiled_stmt *compiled = calloc(1, sizeof(*compiled));
        if (!compiled) {
            return false;
        }
        compiled->kind = stmt->kind;
        compiled->line = stmt->line;
        compiled->column = stmt->column;

        switch (stmt->kind) {
        case ME_DSL_STMT_ASSIGN: {
            ctx->menudet_synthetic_expr = dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                                           stmt->as.assign.synthetic;
            const char *name = stmt->as.assign.name;
            if (!name) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            if (dsl_is_reserved_name(name)) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            int var_index = dsl_var_table_find(&ctx->program->vars, name);
            if (var_index >= 0 && var_index < ctx->program->n_inputs) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                dsl_compiled_stmt_free(compiled);
                return false;
            }

            me_dtype assigned_dtype = ME_AUTO;
            bool rhs_compiled = false;

            if (var_index >= 0 && var_index < ctx->program->vars.count) {
                me_dtype expr_dtype = dsl_menudet_typed_profile(ctx->program->semantic_profile) ?
                                      ME_AUTO : ctx->program->vars.dtypes[var_index];
                if (!dsl_compile_expr(ctx, stmt->as.assign.value, expr_dtype, &compiled->as.assign.value)) {
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                assigned_dtype = me_get_dtype(compiled->as.assign.value.expr);
                rhs_compiled = true;
            }
            else if (!dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                     !ctx->output_dtype_auto && dsl_dtype_is_integer(ctx->output_dtype)) {
                me_dsl_compiled_expr probe_expr;
                memset(&probe_expr, 0, sizeof(probe_expr));
                int saved_error = 0;
                if (ctx->error_pos) {
                    saved_error = *ctx->error_pos;
                }
                if (dsl_compile_expr(ctx, stmt->as.assign.value, ME_AUTO, &probe_expr)) {
                    me_dtype probe_dtype = me_get_dtype(probe_expr.expr);
                    if (dsl_dtype_is_float_or_complex(probe_dtype)) {
                        compiled->as.assign.value = probe_expr;
                        assigned_dtype = probe_dtype;
                        rhs_compiled = true;
                    }
                    else {
                        dsl_compiled_expr_free(&probe_expr);
                    }
                }
                else if (ctx->error_pos) {
                    *ctx->error_pos = saved_error;
                }
            }

            if (!rhs_compiled) {
                /* A Boolean result does not make intermediate numeric operands
                 * Boolean. Infer new locals before casting only the return. */
                me_dtype expr_dtype = (dsl_menudet_typed_profile(ctx->program->semantic_profile) ||
                                      stmt->as.assign.synthetic || ctx->output_dtype_auto ||
                                      ctx->output_dtype == ME_BOOL)
                                      ? ME_AUTO : ctx->output_dtype;
                if (!dsl_compile_expr(ctx, stmt->as.assign.value, expr_dtype, &compiled->as.assign.value)) {
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                assigned_dtype = me_get_dtype(compiled->as.assign.value.expr);
            }

            bool is_uniform = dsl_compiled_expr_uniform(compiled->as.assign.value.expr,
                                                       ctx->program->vars.uniform,
                                                       ctx->program->vars.count);
            if (dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                ctx->varying_control_depth) is_uniform = false;
            /* Guarded chain temporaries are per-lane values, even if an RHS
             * is constant. Inactive lane zero may never have been assigned. */
            if (stmt->as.assign.synthetic && !contains_reduction(compiled->as.assign.value.expr)) {
                is_uniform = false;
                compiled->as.assign.active_only = true;
            }
            bool assigned_weak =
                (compiled->as.assign.value.expr->flags &
                 (ME_EXPR_FLAG_WEAK_LITERAL | ME_EXPR_FLAG_WEAK_SCALAR)) != 0;

            if (var_index < 0) {
                if (!ctx->allow_new_locals) {
                    if (ctx->error_pos) {
                        *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                    }
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                /* A string local needs its width recorded, or every later
                 * reference compiles against itemsize 0 and fails. */
                size_t assigned_itemsize = 0;
                if (is_string_dtype(assigned_dtype)) {
                    assigned_itemsize = me_get_itemsize(compiled->as.assign.value.expr);
                    if (assigned_itemsize == 0) {
                        dsl_set_error_reason(ctx,
                            "cannot infer a string width for this assignment");
                        if (ctx->error_pos) {
                            *ctx->error_pos =
                                dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                        }
                        dsl_compiled_stmt_free(compiled);
                        return false;
                    }
                }
                var_index = dsl_var_table_add_with_uniform(&ctx->program->vars, name,
                                                           assigned_dtype, assigned_itemsize,
                                                           is_uniform);
                if (var_index < 0) {
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                ctx->program->numpy_weak_vars[var_index] =
                    ctx->program->semantic_profile == ME_DSL_PROFILE_MENUDET_0_1 && assigned_weak;
                if (ctx->infer_menudet_joins) ctx->menudet_types_changed = true;
            }
            else if (is_string_dtype(assigned_dtype) &&
                     ctx->program->vars.dtypes[var_index] == assigned_dtype &&
                     ctx->program->vars.itemsizes &&
                     me_get_itemsize(compiled->as.assign.value.expr) >
                         ctx->program->vars.itemsizes[var_index]) {
                if (ctx->infer_menudet_joins) {
                    ctx->program->vars.itemsizes[var_index] = me_get_itemsize(compiled->as.assign.value.expr);
                    ctx->menudet_types_changed = true;
                }
                else {
                    /* Full DSL retains its single-pass width restriction;
                     * menudet discovery already joined widths before execution. */
                    dsl_set_error_reason(ctx,
                        "reassigning a string variable to a wider value is not supported yet; "
                        "use a separate variable for the longer result");
                    if (ctx->error_pos) {
                        *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                    }
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
            }
            else if (ctx->program->vars.dtypes[var_index] != assigned_dtype) {
                if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
                    me_dtype previous = ctx->program->vars.dtypes[var_index];
                    me_dtype joined;
                    if (ctx->program->semantic_profile == ME_DSL_PROFILE_MENUDET_0_1 &&
                        ctx->program->numpy_weak_vars[var_index] != assigned_weak) {
                        joined = ctx->program->numpy_weak_vars[var_index] ?
                            dsl_menudet_join_weak(previous, assigned_dtype) :
                            dsl_menudet_join_weak(assigned_dtype, previous);
                    }
                    else {
                        joined = dsl_menudet_join(previous, assigned_dtype,
                                                  ctx->program->semantic_profile);
                    }
                    if (joined != ME_AUTO && ctx->infer_menudet_joins) {
                        ctx->program->vars.dtypes[var_index] = joined;
                        ctx->menudet_types_changed |= joined != previous;
                    }
                    else if (joined == previous && !ctx->infer_menudet_joins &&
                             dsl_menudet_convert_expr(&compiled->as.assign.value.expr, previous)) {
                        /* Convert storage only after evaluating the RHS in its
                         * own operand dtype; the stable local has one type. */
                    }
                    else {
                        dsl_set_error_reason(ctx, "no supported static numeric local type join");
                        if (ctx->error_pos) *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                        dsl_compiled_stmt_free(compiled);
                        return false;
                    }
                }
                else {
                    if (ctx->error_pos) {
                        *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                    }
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
            }
            else {
                if (!dsl_menudet_typed_profile(ctx->program->semantic_profile)) ctx->program->vars.uniform[var_index] = is_uniform;
            }

            if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
                if (ctx->program->vars.uniform[var_index] && !is_uniform) {
                    ctx->program->vars.uniform[var_index] = false;
                    if (ctx->infer_menudet_joins) ctx->menudet_types_changed = true;
                }
                if (ctx->program->numpy_weak_vars[var_index] && !assigned_weak) {
                    ctx->program->numpy_weak_vars[var_index] = false;
                    if (ctx->infer_menudet_joins) ctx->menudet_types_changed = true;
                }
                bool reduced = dsl_menudet_reduced_value(compiled->as.assign.value.expr, ctx->program);
                if (reduced && !ctx->program->menudet_reduced_vars[var_index]) {
                    ctx->program->menudet_reduced_vars[var_index] = true;
                    if (ctx->infer_menudet_joins) ctx->menudet_types_changed = true;
                }
            }

            if (!dsl_program_add_local(ctx->program, var_index)) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            compiled->as.assign.local_slot = ctx->program->local_slots[var_index];
            if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) ctx->menudet_seen_bindings[var_index] = true;
            ctx->menudet_synthetic_expr = false;
            break;
        }
        case ME_DSL_STMT_EXPR: {
            me_dtype expr_dtype = ctx->output_dtype_auto ? ME_AUTO : ctx->output_dtype;
            if (!dsl_compile_expr(ctx, stmt->as.expr_stmt.expr, expr_dtype, &compiled->as.expr_stmt.expr)) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            break;
        }
        case ME_DSL_STMT_RETURN: {
            me_dtype expr_dtype = ctx->infer_menudet_joins || ctx->output_dtype_auto ? ME_AUTO : ctx->output_dtype;
            if (!dsl_compile_expr(ctx, stmt->as.return_stmt.expr, expr_dtype, &compiled->as.return_stmt.expr)) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            me_dtype return_dtype = me_get_dtype(compiled->as.return_stmt.expr.expr);
            const size_t return_itemsize = me_get_itemsize(compiled->as.return_stmt.expr.expr);
            if (return_itemsize > ctx->return_itemsize) {
                ctx->return_itemsize = return_itemsize;
            }
            if (!ctx->has_return) {
                ctx->has_return = true;
                ctx->return_dtype = return_dtype;
                ctx->output_expr = &compiled->as.return_stmt.expr;
            }
            else if (ctx->return_dtype != return_dtype) {
                if (ctx->infer_menudet_joins) {
                    me_dtype joined = dsl_menudet_join(ctx->return_dtype, return_dtype, ctx->program->semantic_profile);
                    if (joined != ME_AUTO) {
                        ctx->return_dtype = joined;
                        break;
                    }
                    dsl_set_error_reason(ctx, "no supported static numeric return type join");
                }
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            else if (dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                     dsl_menudet_scalar_value(ctx->output_expr->expr, ctx->program) !=
                     dsl_menudet_scalar_value(compiled->as.return_stmt.expr.expr, ctx->program)) {
                dsl_set_error_reason(ctx, "menudet return paths have inconsistent result cardinality");
                if (ctx->error_pos) *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            break;
        }
        case ME_DSL_STMT_PRINT: {
            if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
                dsl_set_error_reason(ctx, "print is not allowed in Menudet 0.1 beta");
                if (ctx->error_pos) *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            const char *call = stmt->as.print_stmt.call ? stmt->as.print_stmt.call->text : NULL;
            char **args = NULL;
            int nargs = 0;
            if (!call || !dsl_split_print_args(call, &args, &nargs) || nargs < 1) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            char *format = NULL;
            int arg_count = nargs - 1;
            bool first_is_string = false;
            if (args[0][0] == '"' || args[0][0] == '\'') {
                format = dsl_unescape_string_literal(args[0]);
                if (!format) {
                    if (ctx->error_pos) {
                        *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                    }
                    for (int i = 0; i < nargs; i++) {
                        free(args[i]);
                    }
                    free(args);
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                first_is_string = true;
            }
            if (!first_is_string) {
                size_t fmt_len = 0;
                for (int i = 0; i < nargs; i++) {
                    fmt_len += (i == 0) ? 2 : 3;
                }
                format = malloc(fmt_len + 1);
                if (!format) {
                    for (int i = 0; i < nargs; i++) {
                        free(args[i]);
                    }
                    free(args);
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                char *out = format;
                for (int i = 0; i < nargs; i++) {
                    if (i > 0) {
                        *out++ = ' ';
                    }
                    *out++ = '{';
                    *out++ = '}';
                }
                *out = '\0';
                arg_count = nargs;
            }
            int placeholder_count = dsl_count_placeholders(format);
            if (placeholder_count < 0) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                free(format);
                for (int i = 0; i < nargs; i++) {
                    free(args[i]);
                }
                free(args);
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            if (first_is_string && placeholder_count == 0 && arg_count > 0) {
                bool needs_space = format[0] != '\0' && !isspace((unsigned char)format[strlen(format) - 1]);
                size_t fmt_len = strlen(format);
                size_t extra = (needs_space ? 1 : 0) + (size_t)(arg_count * 2) + (size_t)(arg_count - 1);
                char *expanded = malloc(fmt_len + extra + 1);
                if (!expanded) {
                    if (ctx->error_pos) {
                        *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                    }
                    free(format);
                    for (int i = 0; i < nargs; i++) {
                        free(args[i]);
                    }
                    free(args);
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                memcpy(expanded, format, fmt_len);
                char *out = expanded + fmt_len;
                if (needs_space) {
                    *out++ = ' ';
                }
                for (int i = 0; i < arg_count; i++) {
                    if (i > 0) {
                        *out++ = ' ';
                    }
                    *out++ = '{';
                    *out++ = '}';
                }
                *out = '\0';
                free(format);
                format = expanded;
                placeholder_count = arg_count;
            }
            if (placeholder_count != arg_count) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                free(format);
                for (int i = 0; i < nargs; i++) {
                    free(args[i]);
                }
                free(args);
                dsl_compiled_stmt_free(compiled);
                return false;
            }

            if (arg_count > 0) {
                compiled->as.print_stmt.args = calloc((size_t)arg_count, sizeof(*compiled->as.print_stmt.args));
                if (!compiled->as.print_stmt.args) {
                    free(format);
                    for (int i = 0; i < nargs; i++) {
                        free(args[i]);
                    }
                    free(args);
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
            }
            compiled->as.print_stmt.format = format;
            compiled->as.print_stmt.nargs = arg_count;

            for (int i = 0; i < arg_count; i++) {
                int arg_index = first_is_string ? (i + 1) : i;
                me_dsl_expr temp_expr = {
                    .text = args[arg_index],
                    .line = stmt->line,
                    .column = stmt->column
                };
                me_dtype expr_dtype = ctx->output_dtype_auto ? ME_AUTO : ctx->output_dtype;
                if (!dsl_compile_expr(ctx, &temp_expr, expr_dtype, &compiled->as.print_stmt.args[i])) {
                    if (ctx->error_pos) {
                        *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                    }
                    dsl_compiled_stmt_free(compiled);
                    for (int j = 0; j < nargs; j++) {
                        free(args[j]);
                    }
                    free(args);
                    return false;
                }
                if (!dsl_compiled_expr_uniform(compiled->as.print_stmt.args[i].expr,
                                         ctx->program->vars.uniform,
                                         ctx->program->vars.count)) {
                    if (ctx->error_pos) {
                        *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                    }
                    dsl_compiled_stmt_free(compiled);
                    for (int j = 0; j < nargs; j++) {
                        free(args[j]);
                    }
                    free(args);
                    return false;
                }
            }
            for (int i = 0; i < nargs; i++) {
                free(args[i]);
            }
            free(args);
            break;
        }
        case ME_DSL_STMT_IF: {
            if (!dsl_compile_condition_expr(ctx, stmt->as.if_stmt.cond, &compiled->as.if_stmt.cond)) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }

            bool varying = dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                           !dsl_compiled_expr_uniform(compiled->as.if_stmt.cond.expr,
                                                      ctx->program->vars.uniform, ctx->program->vars.count);
            ctx->varying_control_depth += varying;
            ctx->control_depth++;
            if (!dsl_compile_block(ctx, &stmt->as.if_stmt.then_block,
                                   &compiled->as.if_stmt.then_block)) {
                ctx->control_depth--;
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            ctx->control_depth--;

            compiled->as.if_stmt.n_elifs = stmt->as.if_stmt.n_elifs;
            compiled->as.if_stmt.elif_capacity = stmt->as.if_stmt.n_elifs;
            if (compiled->as.if_stmt.n_elifs > 0) {
                compiled->as.if_stmt.elif_branches = calloc((size_t)compiled->as.if_stmt.n_elifs,
                                                            sizeof(*compiled->as.if_stmt.elif_branches));
                if (!compiled->as.if_stmt.elif_branches) {
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
            }
            for (int i = 0; i < stmt->as.if_stmt.n_elifs; i++) {
                me_dsl_if_branch *elif_branch = &stmt->as.if_stmt.elif_branches[i];
                me_dsl_compiled_if_branch *out_branch = &compiled->as.if_stmt.elif_branches[i];
                if (!dsl_compile_condition_expr(ctx, elif_branch->cond, &out_branch->cond)) {
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                if (!varying && dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                    !dsl_compiled_expr_uniform(out_branch->cond.expr, ctx->program->vars.uniform, ctx->program->vars.count)) {
                    varying = true;
                    ctx->varying_control_depth++;
                }
                ctx->control_depth++;
                if (!dsl_compile_block(ctx, &elif_branch->block, &out_branch->block)) {
                    ctx->control_depth--;
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                ctx->control_depth--;
            }

            if (stmt->as.if_stmt.has_else) {
                ctx->control_depth++;
                if (!dsl_compile_block(ctx, &stmt->as.if_stmt.else_block,
                                       &compiled->as.if_stmt.else_block)) {
                    ctx->control_depth--;
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
                ctx->control_depth--;
                compiled->as.if_stmt.has_else = true;
            }
            ctx->varying_control_depth -= varying;
            break;
        }
        case ME_DSL_STMT_WHILE: {
            ctx->program->has_while = true;
            compiled->as.while_loop.condition_nstmts = stmt->as.while_loop.condition_nstmts;
            if (!dsl_compile_condition_expr(ctx, stmt->as.while_loop.cond, &compiled->as.while_loop.cond)) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            bool varying = dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                           !dsl_compiled_expr_uniform(compiled->as.while_loop.cond.expr,
                                                      ctx->program->vars.uniform, ctx->program->vars.count);
            ctx->varying_control_depth += varying;
            bool enclosing_flow = ctx->varying_loop_flow;
            ctx->varying_loop_flow = false;
            ctx->loop_depth++;
            ctx->control_depth++;
            if (!dsl_compile_block(ctx, &stmt->as.while_loop.body, &compiled->as.while_loop.body)) {
                ctx->loop_depth--;
                ctx->control_depth--;
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            ctx->loop_depth--;
            ctx->control_depth--;
            ctx->varying_control_depth -= varying;
            if (ctx->varying_loop_flow) dsl_menudet_demote_loop_locals(ctx, &compiled->as.while_loop.body);
            ctx->varying_loop_flow |= enclosing_flow;
            break;
        }
        case ME_DSL_STMT_FOR: {
            const char *var = stmt->as.for_loop.var;
            if (!var || dsl_is_reserved_name(var)) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            if (!ctx->allow_new_locals) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            int var_index = dsl_var_table_find(&ctx->program->vars, var);
            bool reusable = dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                            var_index >= ctx->program->n_inputs && var_index >= 0 &&
                            !ctx->menudet_seen_bindings[var_index] &&
                            ctx->program->vars.dtypes[var_index] == ME_INT64;
            if (var_index >= 0 && !reusable) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            if (var_index < 0) {
                var_index = dsl_var_table_add_with_uniform(&ctx->program->vars, var, ME_INT64, 0, true);
                if (ctx->infer_menudet_joins) ctx->menudet_types_changed = true;
            }
            if (var_index < 0) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            if (!dsl_program_add_local(ctx->program, var_index)) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            compiled->as.for_loop.loop_var_slot = ctx->program->local_slots[var_index];
            if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) ctx->menudet_seen_bindings[var_index] = true;

            if (!dsl_compile_for_range_args(ctx, stmt, compiled)) {
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            if (dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                (!dsl_menudet_convert_range_expr(&compiled->as.for_loop.start.expr) ||
                 !dsl_menudet_convert_range_expr(&compiled->as.for_loop.stop.expr) ||
                 !dsl_menudet_convert_range_expr(&compiled->as.for_loop.step.expr))) {
                dsl_set_error_reason(ctx, "range arguments require checked int64 conversion");
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            bool varying = dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                           (!dsl_compiled_expr_uniform(compiled->as.for_loop.start.expr, ctx->program->vars.uniform, ctx->program->vars.count) ||
                            !dsl_compiled_expr_uniform(compiled->as.for_loop.stop.expr, ctx->program->vars.uniform, ctx->program->vars.count) ||
                            !dsl_compiled_expr_uniform(compiled->as.for_loop.step.expr, ctx->program->vars.uniform, ctx->program->vars.count));
            if (varying && ctx->program->vars.uniform[var_index]) {
                ctx->program->vars.uniform[var_index] = false;
                if (ctx->infer_menudet_joins) ctx->menudet_types_changed = true;
            }
            ctx->varying_control_depth += varying;
            bool enclosing_flow = ctx->varying_loop_flow;
            ctx->varying_loop_flow = false;
            ctx->loop_depth++;
            ctx->control_depth++;
            if (!dsl_compile_block(ctx, &stmt->as.for_loop.body, &compiled->as.for_loop.body)) {
                ctx->loop_depth--;
                ctx->control_depth--;
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            ctx->loop_depth--;
            ctx->control_depth--;
            ctx->varying_control_depth -= varying;
            if (ctx->varying_loop_flow) dsl_menudet_demote_loop_locals(ctx, &compiled->as.for_loop.body);
            ctx->varying_loop_flow |= enclosing_flow;
            break;
        }
        case ME_DSL_STMT_BREAK:
        case ME_DSL_STMT_CONTINUE: {
            if (ctx->loop_depth <= 0) {
                if (ctx->error_pos) {
                    *ctx->error_pos = dsl_offset_from_linecol(ctx->source, stmt->line, stmt->column);
                }
                dsl_compiled_stmt_free(compiled);
                return false;
            }
            if (stmt->as.flow.cond) {
                if (!dsl_compile_condition_expr(ctx, stmt->as.flow.cond, &compiled->as.flow.cond)) {
                    dsl_compiled_stmt_free(compiled);
                    return false;
                }
            }
            else {
                memset(&compiled->as.flow.cond, 0, sizeof(compiled->as.flow.cond));
            }
            if (dsl_menudet_typed_profile(ctx->program->semantic_profile) &&
                (ctx->varying_control_depth ||
                 (compiled->as.flow.cond.expr && !dsl_compiled_expr_uniform(compiled->as.flow.cond.expr,
                     ctx->program->vars.uniform, ctx->program->vars.count)))) ctx->varying_loop_flow = true;
            break;
        }
        }

        if (!dsl_compiled_block_push(out_block, compiled)) {
            dsl_compiled_stmt_free(compiled);
            return false;
        }
    }
    return true;
}

me_dsl_compiled_program *dsl_compile_program(const char *source,
                                             const me_variable *variables,
                                             int var_count,
                                             me_dtype dtype,
                                             int compile_ndims,
                                             int jit_mode,
                                             int *error_pos,
                                             bool *is_dsl,
                                              char *error_reason,
                                              size_t error_reason_cap) {
    return dsl_compile_program_profile(source, variables, var_count, dtype, compile_ndims,
                                        jit_mode, ME_DSL_PROFILE_FULL, error_pos, is_dsl,
                                        error_reason, error_reason_cap);
}

static me_dsl_compiled_program *dsl_compile_program_profile_impl(const char *source,
                                                     const me_variable *variables, int var_count,
                                                     me_dtype dtype, int compile_ndims, int jit_mode,
                                                     me_dsl_semantic_profile profile,
                                                     const me_dsl_declared_policy *declared,
                                                     bool annotations,
                                                     bool defer_jit, bool *binding_error,
                                                     char **entry_point,
                                                     int *error_pos, bool *is_dsl,
                                                     char *error_reason, size_t error_reason_cap) {
    me_dsl_error parse_error;
    if (binding_error) *binding_error = false;
    if (entry_point) *entry_point = NULL;
    if (error_reason && error_reason_cap > 0) {
        error_reason[0] = '\0';
    }
    if (is_dsl) {
        *is_dsl = false;
    }
    me_dsl_program *parsed = annotations ? me_dsl_parse_menudet02(source, &parse_error) :
        me_dsl_parse_profile(source, profile, &parse_error);
    if (!parsed) {
        if (error_reason && error_reason_cap > 0) {
            snprintf(error_reason, error_reason_cap, "dsl parse error: %s",
                     parse_error.message[0] ? parse_error.message : "unknown parse error");
        }
        if (error_pos) {
            int off = dsl_offset_from_linecol(source, parse_error.line, parse_error.column);
            *error_pos = off >= 0 ? off : -1;
        }
        if (is_dsl) {
            *is_dsl = true;
        }
        return NULL;
    }
    if (!dsl_program_is_dsl(parsed)) {
        me_dsl_program_free(parsed);
        return NULL;
    }
    if (is_dsl) {
        *is_dsl = true;
    }

    if (annotations) {
        for (int p = 0; p < parsed->nparams; p++) {
            if (parsed->param_dtypes[p] == ME_AUTO) continue;
            for (int i = 0; i < var_count; i++) {
                if (variables[i].name && !strcmp(parsed->params[p], variables[i].name) &&
                    variables[i].dtype != parsed->param_dtypes[p]) {
                    if (error_reason && error_reason_cap) snprintf(error_reason, error_reason_cap,
                        "input '%s' does not match its dtype annotation", parsed->params[p]);
                    if (error_pos) *error_pos = -1;
                    if (binding_error) *binding_error = true;
                    me_dsl_program_free(parsed);
                    return NULL;
                }
            }
        }
        if (parsed->return_dtype != ME_AUTO) {
            if (dtype != ME_AUTO && dtype != parsed->return_dtype) {
                if (error_reason && error_reason_cap) snprintf(error_reason, error_reason_cap,
                    "output dtype conflicts with return annotation");
                if (error_pos) *error_pos = -1;
                if (binding_error) *binding_error = true;
                me_dsl_program_free(parsed);
                return NULL;
            }
            dtype = parsed->return_dtype;
        }
    }

    me_dsl_compiled_program *program = dsl_compiled_program_alloc(parsed, source, compile_ndims,
                                                                  error_reason, error_reason_cap);
    if (!program) {
        me_dsl_program_free(parsed);
        if (error_pos) {
            *error_pos = -1;
        }
        return NULL;
    }
    program->semantic_profile = profile;
    /* Classify the parsed structure, never physical source lines. Consumers may
     * opt into this policy without changing legacy ME_JIT_DEFAULT behavior. */
    program->expression_only = parsed->block.nstmts == 1 &&
        parsed->block.stmts[0]->kind == ME_DSL_STMT_RETURN;
    if (jit_mode == ME_JIT_AUTO) {
        const char *requested = getenv("ME_DSL_JIT");
        if (requested && requested[0]) {
            jit_mode = strcmp(requested, "0") ? ME_JIT_ON : ME_JIT_OFF;
        } else if (!program->expression_only || parsed->compiler_explicit) {
            jit_mode = ME_JIT_ON;
        } else if (!dsl_menudet_typed_profile(profile)) {
            jit_mode = ME_JIT_OFF;
        }
        /* AUTO now means a typed expression may use direct SIMD only. */
    }
    {
        /* Resolve one immutable policy before any typed preparation or JIT
         * eligibility decision. Source pragmas override artifact declarations,
         * which override the environment. */
        char policy_error[256];
        if (!parsed->compiler_explicit && declared && declared->has_compiler) {
            program->compiler = declared->compiler;
        }
        if (parsed->math_explicit || parsed->ulp_explicit) {
            if (!dsl_menudet_typed_profile(profile)) {
                if (error_reason && error_reason_cap) {
                    snprintf(error_reason, error_reason_cap,
                             "me:math and me:ulp are supported only by Menudet menudet kernels");
                }
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                if (error_pos) *error_pos = -1;
                return NULL;
            }
        }
        if (!dsl_math_policy_resolve(parsed, declared, program->compiler,
                                     &program->fp_mode, &program->math_backend,
                                     &program->sleef_ulp, &program->math_dispatch,
                                     policy_error, sizeof(policy_error))) {
            if (error_reason && error_reason_cap) {
                snprintf(error_reason, error_reason_cap, "%s", policy_error);
            }
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            if (error_pos) *error_pos = -1;
            return NULL;
        }
    }
    program->integer_powers=declared && declared->integer_powers;
    if (jit_mode == ME_JIT_ON || jit_mode == ME_JIT_OFF || jit_mode == ME_JIT_AUTO) {
        program->jit_request_mode = (me_jit_mode)jit_mode;
    }
    else {
        program->jit_request_mode = ME_JIT_DEFAULT;
    }

    me_variable *funcs = NULL;
    int func_count = 0;
    int func_capacity = 0;
    int input_count = 0;

    for (int i = 0; i < var_count; i++) {
        const me_variable *entry = &variables[i];
        const char *name = entry->name;
        if (!name) {
            if (error_reason && error_reason_cap > 0) {
                snprintf(error_reason, error_reason_cap, "invalid DSL input: variable name is NULL");
            }
            if (error_pos) {
                *error_pos = -1;
            }
            free(funcs);
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            return NULL;
        }
        if (!is_variable_entry(entry) && !is_function_entry(entry)) {
            if (error_reason && error_reason_cap > 0) {
                snprintf(error_reason, error_reason_cap, "invalid DSL input entry type for '%s'", name);
            }
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            if (error_pos) {
                *error_pos = -1;
            }
            free(funcs);
            return NULL;
        }
        if (is_function_entry(entry)) {
            if (dsl_menudet_typed_profile(profile)) {
                if (error_reason && error_reason_cap) snprintf(error_reason, error_reason_cap,
                                                              "external callbacks are not allowed in Menudet 0.1 beta");
                if (error_pos) *error_pos = -1;
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
            size_t name_len = strlen(name);
            if (dsl_is_reserved_name(name) || me_is_builtin_function_name(name, name_len)) {
                if (error_reason && error_reason_cap > 0) {
                    snprintf(error_reason, error_reason_cap,
                             "DSL function name '%s' is reserved or collides with a builtin", name);
                }
                if (error_pos) {
                    *error_pos = -1;
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
            for (int j = 0; j < parsed->nparams; j++) {
                if (strcmp(parsed->params[j], name) == 0) {
                    if (error_reason && error_reason_cap > 0) {
                        snprintf(error_reason, error_reason_cap,
                                 "DSL function name '%s' collides with a parameter name", name);
                    }
                    if (error_pos) {
                        *error_pos = -1;
                    }
                    free(funcs);
                    dsl_compiled_program_free(program);
                    me_dsl_program_free(parsed);
                    return NULL;
                }
            }
            if (entry->dtype == ME_AUTO || !is_valid_dtype(entry->dtype) || is_string_dtype(entry->dtype)) {
                if (error_reason && error_reason_cap > 0) {
                    snprintf(error_reason, error_reason_cap,
                             "DSL function '%s' has unsupported return dtype", name);
                }
                if (error_pos) {
                    *error_pos = -1;
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
            if (!entry->address) {
                if (error_reason && error_reason_cap > 0) {
                    snprintf(error_reason, error_reason_cap,
                             "DSL function '%s' has NULL address", name);
                }
                if (error_pos) {
                    *error_pos = -1;
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
            if (dsl_var_table_find(&program->vars, name) >= 0) {
                if (error_reason && error_reason_cap > 0) {
                    snprintf(error_reason, error_reason_cap,
                             "duplicate DSL symbol '%s' in input/function table", name);
                }
                if (error_pos) {
                    *error_pos = -1;
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
            for (int j = 0; j < func_count; j++) {
                if (strcmp(funcs[j].name, name) == 0) {
                    if (error_reason && error_reason_cap > 0) {
                        snprintf(error_reason, error_reason_cap,
                                 "duplicate DSL function name '%s'", name);
                    }
                    if (error_pos) {
                        *error_pos = -1;
                    }
                    free(funcs);
                    dsl_compiled_program_free(program);
                    me_dsl_program_free(parsed);
                    return NULL;
                }
            }
            if (func_count == func_capacity) {
                int new_cap = func_capacity ? func_capacity * 2 : 8;
                me_variable *next = realloc(funcs, (size_t)new_cap * sizeof(*next));
                if (!next) {
                    if (error_reason && error_reason_cap > 0) {
                        snprintf(error_reason, error_reason_cap,
                                 "out of memory while storing DSL function symbols");
                    }
                    if (error_pos) {
                        *error_pos = -1;
                    }
                    free(funcs);
                    dsl_compiled_program_free(program);
                    me_dsl_program_free(parsed);
                    return NULL;
                }
                funcs = next;
                func_capacity = new_cap;
            }
            funcs[func_count++] = *entry;
            continue;
        }
        if (dsl_is_reserved_name(name)) {
            if (error_reason && error_reason_cap > 0) {
                snprintf(error_reason, error_reason_cap,
                         "DSL input variable '%s' uses a reserved name", name);
            }
            if (error_pos) {
                *error_pos = -1;
            }
            free(funcs);
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            return NULL;
        }
        for (int j = 0; j < func_count; j++) {
            if (strcmp(funcs[j].name, name) == 0) {
                if (error_reason && error_reason_cap > 0) {
                    snprintf(error_reason, error_reason_cap,
                             "DSL input variable '%s' collides with a function name", name);
                }
                if (error_pos) {
                    *error_pos = -1;
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
        }
        me_dtype vtype = entry->dtype;
        if (vtype == ME_AUTO && dtype != ME_AUTO) {
            vtype = dtype;
        }
        size_t itemsize = 0;
        if (is_string_dtype(entry->dtype)) {
            itemsize = entry->itemsize;
        }
        int idx = dsl_var_table_add_with_uniform(&program->vars, name, vtype, itemsize,
            dsl_menudet_typed_profile(profile) && (entry->type & ME_DSL_UNIFORM_INPUT));
        if (idx >= 0 && profile == ME_DSL_PROFILE_MENUDET_0_1) {
            bool weak = (entry->type & ME_DSL_WEAK_INPUT) != 0;
            /* A 0.2 authored dtype makes even a weak captured parameter strong.
             * Its native representation was checked against the annotation. */
            for (int p = 0; annotations && p < parsed->nparams; p++) {
                if (parsed->param_dtypes[p] != ME_AUTO && !strcmp(name, parsed->params[p])) weak = false;
            }
            program->numpy_weak_vars[idx] = weak;
        }
        if (idx < 0) {
            if (error_reason && error_reason_cap > 0) {
                snprintf(error_reason, error_reason_cap,
                         "failed to register DSL input variable '%s'", name);
            }
            free(funcs);
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            if (error_pos) {
                *error_pos = -1;
            }
            return NULL;
        }
        input_count++;
    }
    if (input_count != parsed->nparams) {
        if (binding_error) *binding_error = true;
        if (error_reason && error_reason_cap > 0) {
            snprintf(error_reason, error_reason_cap,
                     "DSL input count mismatch: function expects %d parameter(s), got %d",
                     parsed->nparams, input_count);
        }
        if (error_pos) {
            *error_pos = -1;
        }
        free(funcs);
        dsl_compiled_program_free(program);
        me_dsl_program_free(parsed);
        return NULL;
    }
    for (int i = 0; i < parsed->nparams; i++) {
        if (dsl_var_table_find(&program->vars, parsed->params[i]) < 0) {
            if (binding_error) *binding_error = true;
            if (error_reason && error_reason_cap > 0) {
                snprintf(error_reason, error_reason_cap,
                         "missing DSL input for parameter '%s'", parsed->params[i]);
            }
            if (error_pos) {
                *error_pos = -1;
            }
            free(funcs);
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            return NULL;
        }
    }
    program->n_inputs = input_count;

    if (dtype == ME_AUTO) {
        for (int i = 0; i < program->vars.count; i++) {
            if (program->vars.dtypes[i] == ME_AUTO) {
                if (error_reason && error_reason_cap > 0) {
                    snprintf(error_reason, error_reason_cap,
                             "output dtype is ME_AUTO but variable '%s' dtype is unspecified",
                             program->vars.names[i]);
                }
                if (error_pos) {
                    *error_pos = -1;
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
        }
    }

    int uses_i_mask = 0;
    int uses_n_mask = 0;
    bool uses_ndim = false;
    bool uses_flat_idx = false;
    dsl_scan_reserved_usage_block(&parsed->block, &uses_i_mask, &uses_n_mask, &uses_ndim,
                                  &uses_flat_idx);

    program->uses_i_mask = uses_i_mask;
    program->uses_n_mask = uses_n_mask;
    program->uses_ndim = uses_ndim;
    program->uses_flat_idx = uses_flat_idx;
    if (dsl_menudet_typed_profile(profile) &&
        (uses_i_mask || uses_n_mask || uses_ndim || uses_flat_idx) &&
        (compile_ndims <= 0 || compile_ndims > ME_DSL_MAX_NDIM ||
         ((unsigned)(uses_i_mask | uses_n_mask) >> compile_ndims))) {
        if (binding_error) *binding_error = true;
        if (error_reason && error_reason_cap) snprintf(error_reason, error_reason_cap,
                                                       "menudet ND context descriptors require a covering logical rank");
        if (error_pos) *error_pos = -1;
        free(funcs);
        dsl_compiled_program_free(program);
        me_dsl_program_free(parsed);
        return NULL;
    }

    for (int d = 0; d < ME_DSL_MAX_NDIM; d++) {
        if (uses_i_mask & (1 << d)) {
            char name[8];
            snprintf(name, sizeof(name), "_i%d", d);
            program->idx_i[d] = dsl_var_table_add(&program->vars, name, ME_INT64);
            if (program->idx_i[d] < 0) {
                if (error_reason && error_reason_cap > 0) {
                    snprintf(error_reason, error_reason_cap,
                             "failed to register reserved index symbol '%s'", name);
                }
                if (error_pos) {
                    *error_pos = -1;
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
        }
        if (uses_n_mask & (1 << d)) {
            char name[8];
            snprintf(name, sizeof(name), "_n%d", d);
            program->idx_n[d] = dsl_var_table_add_with_uniform(&program->vars, name, ME_INT64,
                                                               0, true);
            if (program->idx_n[d] < 0) {
                if (error_reason && error_reason_cap > 0) {
                    snprintf(error_reason, error_reason_cap,
                             "failed to register reserved shape symbol '%s'", name);
                }
                if (error_pos) {
                    *error_pos = -1;
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
        }
    }
    if (uses_ndim) {
        program->idx_ndim = dsl_var_table_add_with_uniform(&program->vars, "_ndim", ME_INT64,
                                                           0, true);
        if (program->idx_ndim < 0) {
            if (error_reason && error_reason_cap > 0) {
                snprintf(error_reason, error_reason_cap,
                         "failed to register reserved symbol '_ndim'");
            }
            if (error_pos) {
                *error_pos = -1;
            }
            free(funcs);
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            return NULL;
        }
    }
    if (uses_flat_idx) {
        program->idx_flat_idx = dsl_var_table_add(&program->vars, "_flat_idx", ME_INT64);
        if (program->idx_flat_idx < 0) {
            if (error_reason && error_reason_cap > 0) {
                snprintf(error_reason, error_reason_cap,
                         "failed to register reserved symbol '_flat_idx'");
            }
            if (error_pos) {
                *error_pos = -1;
            }
            free(funcs);
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            return NULL;
        }
    }

    /* Zero first: this struct is initialised field by field below, so any field
     * added later would otherwise silently read uninitialised stack. */
    dsl_compile_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.source = source;
    ctx.output_dtype = dtype;
    ctx.output_dtype_auto = (dtype == ME_AUTO);
    ctx.loop_depth = 0;
    ctx.allow_new_locals = true;
    ctx.error_pos = error_pos;
    ctx.output_expr = NULL;
    ctx.return_itemsize = 0;
    ctx.has_return = false;
    ctx.return_dtype = ME_AUTO;
    ctx.program = program;
    ctx.funcs = funcs;
    ctx.func_count = func_count;
    ctx.error_reason = error_reason;
    ctx.error_reason_cap = error_reason_cap;

    if (dsl_menudet_typed_profile(profile)) {
        /* Discovery trees are never evaluated. Each widening causes a rebuild,
         * so no earlier variable/conversion node keeps an obsolete local dtype.
         * The numeric lattice is finite; cap iterations by its size and vars. */
        bool stable = false;
        for (int pass = 0; pass < 12 * ME_MAX_VARS; pass++) {
            ctx.infer_menudet_joins = true;
            ctx.menudet_types_changed = false;
            memset(ctx.menudet_seen_bindings, 0, sizeof(ctx.menudet_seen_bindings));
            ctx.has_return = false;
            ctx.output_expr = NULL;
            ctx.return_dtype = ME_AUTO;
            if (!dsl_compile_block(&ctx, &parsed->block, &program->block)) {
                if (error_reason && error_reason_cap > 0 && !error_reason[0]) {
                    snprintf(error_reason, error_reason_cap, "failed to compile menudet inference block");
                }
                free(funcs);
                dsl_compiled_program_free(program);
                me_dsl_program_free(parsed);
                return NULL;
            }
            stable = !ctx.menudet_types_changed;
            me_dtype inferred_output = ctx.return_dtype;
            dsl_compiled_block_free(&program->block);
            ctx.output_expr = NULL;
            ctx.has_return = false;
            ctx.return_dtype = ME_AUTO;
            if (stable) {
                program->inferred_dtype = inferred_output;
                if (dtype == ME_AUTO && inferred_output != ME_AUTO) {
                    ctx.output_dtype = inferred_output;
                    ctx.output_dtype_auto = false;
                }
                break;
            }
        }
        if (!stable) {
            dsl_set_error_reason(&ctx, "menudet local type inference did not converge");
            free(funcs);
            dsl_compiled_program_free(program);
            me_dsl_program_free(parsed);
            return NULL;
        }
        ctx.infer_menudet_joins = false;
        memset(ctx.menudet_seen_bindings, 0, sizeof(ctx.menudet_seen_bindings));
    }

    if (!dsl_compile_block(&ctx, &parsed->block, &program->block)) {
        if (error_reason && error_reason_cap > 0 && error_reason[0] == '\0') {
            snprintf(error_reason, error_reason_cap, "failed to compile DSL statement block");
        }
        free(funcs);
        dsl_compiled_program_free(program);
        me_dsl_program_free(parsed);
        return NULL;
    }

    if (!ctx.has_return || !ctx.output_expr || !ctx.output_expr->expr) {
        if (error_reason && error_reason_cap > 0) {
            snprintf(error_reason, error_reason_cap,
                     "DSL kernel must return a value via a return statement");
        }
        if (error_pos) {
            *error_pos = -1;
        }
        free(funcs);
        me_dsl_program_free(parsed);
        dsl_compiled_program_free(program);
        return NULL;
    }

    program->output_dtype = ctx.return_dtype;
    /* A string-valued kernel needs its width bound published too, or callers
     * cannot size the output container. */
    program->output_itemsize = 0;
    if (dsl_menudet_typed_profile(profile) && !is_string_dtype(program->output_dtype)) program->output_itemsize = dtype_size(program->output_dtype);
    if (is_string_dtype(ctx.return_dtype)) {
        /* The widest branch wins: narrower returns are NUL-padded on the way out. */
        program->output_itemsize = ctx.return_itemsize;
    }
    program->guaranteed_return = dsl_compiled_block_guarantees_return(&program->block);
    program->output_is_scalar = contains_reduction(ctx.output_expr->expr) &&
                                output_is_scalar(ctx.output_expr->expr);
    if (dsl_menudet_typed_profile(profile)) program->output_is_scalar = dsl_menudet_scalar_value(ctx.output_expr->expr, program);
    if (dsl_menudet_typed_profile(profile) && program->output_is_scalar &&
        !dsl_menudet_coherent_returns(&ctx, &program->block, false)) {
        me_dsl_program_free(parsed);
        free(funcs);
        dsl_compiled_program_free(program);
        return NULL;
    }
    if (!dsl_menudet_typed_profile(profile)) {
        dsl_try_build_jit_ir(&ctx, parsed, program, jit_mode != ME_JIT_OFF);
    }
    else {
        const me_expr *ramp_start = NULL, *ramp_step = NULL;
        me_dsl_ramp_kind ramp_kind = ME_DSL_RAMP_NONE;
        if (program->block.nstmts == 1 &&
            program->block.stmts[0]->kind == ME_DSL_STMT_RETURN &&
            dsl_menudet_match_ramp(program, program->block.stmts[0]->as.return_stmt.expr.expr,
                                   &ramp_start, &ramp_step, &ramp_kind)) {
            program->menudet_direct_ramp = true;
            program->menudet_ramp_kind = ramp_kind;
            program->menudet_ramp_start = ramp_start;
            program->menudet_ramp_step = ramp_step;
        }
        if (!defer_jit) dsl_menudet_prepare_jit(program);
        else if (jit_mode != ME_JIT_AUTO) dsl_menudet_prepare_jit_source(program);
    }

    if (entry_point) {
        *entry_point = parsed->name;
        parsed->name = NULL;
    }
    me_dsl_program_free(parsed);
    free(funcs);

    return program;
}

me_dsl_compiled_program *dsl_compile_program_profile(const char *source,
                                                     const me_variable *variables, int var_count,
                                                     me_dtype dtype, int compile_ndims, int jit_mode,
                                                     me_dsl_semantic_profile profile,
                                                     int *error_pos, bool *is_dsl,
                                                     char *error_reason, size_t error_reason_cap) {
    return dsl_compile_program_profile_declared(source, variables, var_count, dtype, compile_ndims,
                                                jit_mode, profile, NULL, error_pos, is_dsl,
                                                error_reason, error_reason_cap);
}

static me_dsl_compiled_program *dsl_compile_declared_impl(const char *source,
                                                     const me_variable *variables, int var_count,
                                                     me_dtype dtype, int compile_ndims, int jit_mode,
                                                     me_dsl_semantic_profile profile,
                                                     const me_dsl_declared_policy *declared,
                                                     bool annotations,
                                                     bool defer_jit, bool *binding_error,
                                                     char **entry_point,
                                                     int *error_pos, bool *is_dsl,
                                                     char *error_reason, size_t error_reason_cap) {
    dsl_menudet_fp_state saved;
    bool strict = dsl_menudet_typed_profile(profile);
    if (strict && !dsl_menudet_fp_begin(&saved)) {
        if (error_reason && error_reason_cap) snprintf(error_reason, error_reason_cap, "cannot establish menudet nearest rounding");
        if (error_pos) *error_pos = -1;
        if (is_dsl) *is_dsl = true;
        return NULL;
    }
    me_dsl_compiled_program *program = dsl_compile_program_profile_impl(source, variables, var_count,
        dtype, compile_ndims, jit_mode, profile, declared, annotations,
        defer_jit, binding_error, entry_point,
        error_pos, is_dsl, error_reason, error_reason_cap);
    if (strict && !dsl_menudet_fp_end(&saved)) {
        dsl_compiled_program_free(program);
        if (entry_point) {
            free(*entry_point);
            *entry_point = NULL;
        }
        if (error_reason && error_reason_cap) snprintf(error_reason, error_reason_cap, "cannot restore caller floating environment");
        return NULL;
    }
    return program;
}

me_dsl_compiled_program *dsl_compile_program_profile_declared(const char *source,
    const me_variable *variables, int var_count, me_dtype dtype, int compile_ndims,
    int jit_mode, me_dsl_semantic_profile profile, const me_dsl_declared_policy *declared,
    int *error_pos, bool *is_dsl, char *error_reason, size_t error_reason_cap) {
    return dsl_compile_declared_impl(source, variables, var_count, dtype, compile_ndims,
        jit_mode, profile, declared, false, false, NULL, NULL,
        error_pos, is_dsl, error_reason, error_reason_cap);
}

me_dsl_compiled_program *dsl_compile_program_menudet02(const char *source,
    const me_variable *variables, int var_count, me_dtype dtype, int compile_ndims,
    int jit_mode, const me_dsl_declared_policy *declared, int *error_pos,
    bool *is_dsl, char *error_reason, size_t error_reason_cap) {
    return dsl_compile_declared_impl(source, variables, var_count, dtype, compile_ndims,
        jit_mode, ME_DSL_PROFILE_MENUDET_0_1, declared, true, false, NULL, NULL, error_pos, is_dsl,
        error_reason, error_reason_cap);
}

me_dsl_compiled_program *dsl_compile_menudet_deferred(const char *source,
    bool annotations, const me_variable *variables, int var_count, me_dtype dtype,
    int compile_ndims, int jit_mode, const me_dsl_declared_policy *declared,
    int *error_pos, bool *binding_error, char **entry_point,
    char *error_reason, size_t error_reason_cap) {
    return dsl_compile_declared_impl(source, variables, var_count, dtype, compile_ndims,
        jit_mode, ME_DSL_PROFILE_MENUDET_0_1, declared, annotations, true,
        binding_error, entry_point, error_pos, NULL, error_reason, error_reason_cap);
}
