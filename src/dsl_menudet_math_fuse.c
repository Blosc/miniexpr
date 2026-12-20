/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "dsl_menudet_simd.h"

#ifndef __EMSCRIPTEN__
#include "dsl_math_dispatch.h"
#include "dsl_menudet_expr.h"
#include "dsl_menudet_reduce.h"
#include "dsl_menudet_types.h"
#include "functions-simd.h"

#include <math.h>

#define MF_MAX_STAGES 24
#define MF_MAX_TILES 12
#define MF_TILE_BYTES 1024 /* 256 floats or 128 doubles -> hot in L1D */
#define MF_OK_ROOT (-2)

#if defined(_MSC_VER)
#define MF_ALIGN64 __declspec(align(64))
#else
#define MF_ALIGN64 __attribute__((aligned(64)))
#endif

typedef enum {
    MF_STAGE_ARITH = 0,
    MF_STAGE_MATH = 1
} mf_stage_kind;

typedef struct {
    mf_stage_kind kind;
    /* Inputs for MF_STAGE_ARITH: ref < p->n_inputs = original input,
     * else tile slot (ref - p->n_inputs). */
    int n_stage_inputs;
    int input_refs[ME_MAX_VARS];
    bool input_is_uniform[ME_MAX_VARS];
    size_t input_elem_size[ME_MAX_VARS];
    me_dsl_jit_kernel_fn fn;
    void *exec_mem;
    size_t exec_mem_size;
    /* For MF_STAGE_MATH */
    me_math_op math_op;
    int math_in_ref; /* < p->n_inputs = original input, else tile slot */
    bool math_in_uniform;
    /* Destination: -1 means write directly to output buffer, else tile slot. */
    int dst_tile;
} mf_stage;

typedef struct {
    int kind; /* 0 = math_fuse, 1 = reduce_fuse */
    me_dtype dtype;
    int elem_size;
    int n_inputs;
    int tile_n;
    int n_tiles;
    int n_stages;
    /* For kind == 1 (reduce_fuse) */
    me_reduce_kind reduce_kind;
    me_dtype arg_dtype;
    me_dtype acc_dtype;
    me_dtype out_dtype;
    mf_stage stages[];  /* Reductions need just one stage. */
} mf_plan;

static bool rf_env_enabled(void) {
    const char *env = getenv("ME_DSL_JIT_REDUCE_FUSED");
    if (env && strcmp(env, "0") == 0) return false;
    return dsl_menudet_simd_env_enabled(NULL);
}

static bool rf_is_float(me_dtype d) {
    return d == ME_FLOAT32 || d == ME_FLOAT64;
}
static bool rf_is_unsigned(me_dtype d) {
    return d == ME_BOOL || d == ME_UINT8 || d == ME_UINT16 || d == ME_UINT32 || d == ME_UINT64;
}
static bool rf_is_numeric(me_dtype d) {
    return rf_is_float(d) || d == ME_BOOL ||
           d == ME_INT8 || d == ME_INT16 || d == ME_INT32 || d == ME_INT64 ||
           d == ME_UINT8 || d == ME_UINT16 || d == ME_UINT32 || d == ME_UINT64;
}
static int rf_elem_size(me_dtype d) {
    switch (d) {
        case ME_BOOL: case ME_INT8: case ME_UINT8: return 1;
        case ME_INT16: case ME_UINT16: return 2;
        case ME_INT32: case ME_UINT32: case ME_FLOAT32: return 4;
        case ME_INT64: case ME_UINT64: case ME_FLOAT64: return 8;
        default: return 0;
    }
}

static bool mf_env_enabled(void) {
    const char *env = getenv("ME_DSL_JIT_MATH_FUSED");
    if (env && strcmp(env, "0") == 0) return false;
    return dsl_menudet_simd_env_enabled(NULL);
}

static bool mf_is_supported_math_node(const me_dsl_compiled_program *p, const me_expr *n,
                                      me_dtype dtype, me_math_op *out_op) {
    if (!p || !n || !IS_FUNCTION(n->type) || !n->function || ARITY(n->type) != 1) return false;
    if (me_menudet_operator(n)) return false;
    const char *name = me_menudet_math_name(n);
    if (!name) return false;
    /* sqrt and fabs already live directly inside pj_arith_dag. */
    if (!strcmp(name, "sqrt") || !strcmp(name, "fabs") || !strcmp(name, "floating_abs")) return false;
    const me_expr *arg = (const me_expr *)n->parameters[0];
    if (!arg || arg->dtype != dtype || n->dtype != dtype) return false;
    me_math_op op = me_math_op_from_name(name);
    if (op >= ME_MATHOP_COUNT) return false;
    bool has = (dtype == ME_FLOAT32) ? (p->math_dispatch.unary_f32[op] != NULL) :
                                       (p->math_dispatch.unary_f64[op] != NULL);
    if (!has) return false;
    if (out_op) *out_op = op;
    return true;
}

static bool mf_has_any_math_node(const me_dsl_compiled_program *p, const me_expr *n,
                                 me_dtype dtype, int depth) {
    if (!n || depth > 64) return false;
    if (mf_is_supported_math_node(p, n, dtype, NULL)) return true;
    if (!IS_FUNCTION(n->type)) return false;
    int arity = ARITY(n->type);
    for (int i = 0; i < arity && i < 3; i++) {
        if (mf_has_any_math_node(p, (const me_expr *)n->parameters[i], dtype, depth + 1)) {
            return true;
        }
    }
    return false;
}

/* Build a sub-DAG for an arithmetic expression, turning math children (already
 * lowered into tiles) into PJ_ARITH_NODE_VAR inputs. */
typedef struct {
    mf_plan *plan;
    const me_dsl_compiled_program *p;
    const me_expr *const *local_exprs;
    const int *local_refs; /* < n_inputs = input, >= n_inputs = tile */
    int n_locals_seen;
    /* Per-stage input remapping */
    int stage_refs[ME_MAX_VARS];
    bool stage_uni[ME_MAX_VARS];
    int n_stage_refs;
} mf_ctx;

static int mf_stage_add_input(mf_ctx *c, int ref, bool is_uniform) {
    for (int i = 0; i < c->n_stage_refs; i++) {
        if (c->stage_refs[i] == ref && c->stage_uni[i] == is_uniform) return i;
    }
    if (c->n_stage_refs >= ME_MAX_VARS) return -1;
    int idx = c->n_stage_refs++;
    c->stage_refs[idx] = ref;
    c->stage_uni[idx] = is_uniform;
    return idx;
}

static int mf_lower_expr(mf_ctx *c, const me_expr *n, bool is_root_stage, int depth, bool *out_uni);

static int mf_build_subdag_node(mf_ctx *c, pj_arith_dag *dag, const me_expr *n,
                                const int *math_ref_map, int n_math, int depth) {
    if (!n || depth > 64 || dag->count >= ME_PJ_ARITH_MAX_NODES) return -1;
    for (int m = 0; m < n_math; m++) {
        /* Exact pointer match for lowered math child */
        const me_expr *me_node = (const me_expr *)c->local_exprs[m];
        if (n == me_node) {
            int ref = math_ref_map[m];
            int si = mf_stage_add_input(c, ref, false);
            if (si < 0) return -1;
            int idx = dag->count++;
            pj_arith_node *dn = &dag->nodes[idx];
            memset(dn, 0, sizeof(*dn));
            dn->expr = n;
            dn->kind = PJ_ARITH_NODE_VAR;
            dn->left = dn->right = dn->cond = dn->scalar_id = dn->temp_slot = -1;
            dn->var_index = si;
            dn->uses = 1;
            return idx;
        }
    }
    if (TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int vi = dsl_synthetic_var_index(n->bound);
        if (vi < 0) return -1;
        if (vi >= c->p->n_inputs) {
            /* Should not reach here if locals are substituted cleanly. */
            return -1;
        }
        bool uni = c->p->vars.uniform[vi] || (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT);
        int si = mf_stage_add_input(c, vi, uni);
        if (si < 0) return -1;
        int idx = dag->count++;
        pj_arith_node *dn = &dag->nodes[idx];
        memset(dn, 0, sizeof(*dn));
        dn->expr = n;
        dn->kind = uni ? PJ_ARITH_NODE_UNIFORM_VAR : PJ_ARITH_NODE_VAR;
        dn->uniform = uni;
        dn->left = dn->right = dn->cond = dn->scalar_id = dn->temp_slot = -1;
        dn->var_index = si;
        dn->uses = 1;
        return idx;
    }
    if (TYPE_MASK(n->type) == ME_CONSTANT) {
        if (n->dtype != dag->dtype) return -1;
        uint64_t lit_bits = 0;
        if (dag->dtype == ME_FLOAT32) {
            if (!isfinite(n->literal_f32)) return -1;
            uint32_t u = 0; memcpy(&u, &n->literal_f32, 4); lit_bits = u;
        } else {
            if (!isfinite(n->value)) return -1;
            memcpy(&lit_bits, &n->value, 8);
        }
        int idx = dag->count++;
        pj_arith_node *dn = &dag->nodes[idx];
        memset(dn, 0, sizeof(*dn));
        dn->expr = n;
        dn->kind = PJ_ARITH_NODE_LITERAL;
        dn->uniform = true;
        dn->left = dn->right = dn->cond = dn->scalar_id = dn->temp_slot = -1;
        dn->lit_bits = lit_bits;
        dn->uses = 1;
        return idx;
    }
    if (IS_FUNCTION(n->type) && !n->function && ARITY(n->type) == 1) {
        const me_expr *arg = (const me_expr *)n->parameters[0];
        if (!arg || TYPE_MASK(arg->type) != ME_CONSTANT) return -1;
        uint64_t lit_bits = 0;
        bool exact = false;
        if (arg->flags & ME_EXPR_FLAG_INTEGER_LITERAL) {
            uint64_t max_e = (dag->dtype == ME_FLOAT32) ? (UINT64_C(1) << 24) : (UINT64_C(1) << 53);
            if (arg->integer_magnitude <= max_e) {
                bool neg = (arg->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) != 0;
                if (dag->dtype == ME_FLOAT32) {
                    float fv = neg ? -(float)arg->integer_magnitude : (float)arg->integer_magnitude;
                    uint32_t u = 0; memcpy(&u, &fv, 4); lit_bits = u;
                } else {
                    double dv = neg ? -(double)arg->integer_magnitude : (double)arg->integer_magnitude;
                    memcpy(&lit_bits, &dv, 8);
                }
                exact = true;
            }
        } else if (arg->dtype == dag->dtype) {
            if (dag->dtype == ME_FLOAT32 && isfinite(arg->literal_f32)) {
                uint32_t u = 0; memcpy(&u, &arg->literal_f32, 4); lit_bits = u; exact = true;
            } else if (dag->dtype == ME_FLOAT64 && isfinite(arg->value)) {
                memcpy(&lit_bits, &arg->value, 8); exact = true;
            }
        } else if (arg->dtype == ME_FLOAT64 && dag->dtype == ME_FLOAT32 && isfinite(arg->value)) {
            float fv = (float)arg->value;
            if (isfinite(fv) && (double)fv == arg->value) {
                uint32_t u = 0; memcpy(&u, &fv, 4); lit_bits = u; exact = true;
            }
        } else if (arg->dtype == ME_FLOAT32 && dag->dtype == ME_FLOAT64 && isfinite(arg->literal_f32)) {
            double dv = (double)arg->literal_f32;
            memcpy(&lit_bits, &dv, 8); exact = true;
        }
        if (!exact) return -1;
        int idx = dag->count++;
        pj_arith_node *dn = &dag->nodes[idx];
        memset(dn, 0, sizeof(*dn));
        dn->expr = n;
        dn->kind = PJ_ARITH_NODE_LITERAL;
        dn->uniform = true;
        dn->left = dn->right = dn->cond = dn->scalar_id = dn->temp_slot = -1;
        dn->lit_bits = lit_bits;
        dn->uses = 1;
        return idx;
    }
    if (IS_FUNCTION(n->type) && n->function) {
        const char *op = me_menudet_operator(n);
        const char *math = op ? NULL : me_menudet_math_name(n);
        int64_t exp_i = 0;
        bool square = dsl_menudet_integer_power(n, &exp_i) && exp_i == 2;
        if (square) { op = "*"; math = NULL; }
        int arity = ARITY(n->type);
        if (arity == 1) {
            int uop = -1;
            if (op && !strcmp(op, "-")) uop = 0;
            else if (math && (!strcmp(math, "fabs") || !strcmp(math, "floating_abs"))) uop = 1;
            else if (math && !strcmp(math, "sqrt")) uop = 2;
            if (uop < 0 || n->dtype != dag->dtype) return -1;
            int l = mf_build_subdag_node(c, dag, (const me_expr *)n->parameters[0], math_ref_map, n_math, depth + 1);
            if (l < 0 || dag->count >= ME_PJ_ARITH_MAX_NODES) return -1;
            int idx = dag->count++;
            pj_arith_node *dn = &dag->nodes[idx];
            memset(dn, 0, sizeof(*dn));
            dn->expr = n; dn->kind = PJ_ARITH_NODE_UNARY; dn->op = uop;
            dn->left = l; dn->right = dn->cond = dn->scalar_id = dn->temp_slot = -1;
            dn->uniform = dag->nodes[l].uniform; dn->uses = 1;
            return idx;
        }
        if (arity == 2 && op && n->dtype == dag->dtype) {
            int bop = !strcmp(op, "+") ? 0 : !strcmp(op, "-") ? 1 :
                      !strcmp(op, "*") ? 2 : !strcmp(op, "/") ? 3 : -1;
            if (bop < 0) return -1;
            int l = mf_build_subdag_node(c, dag, (const me_expr *)n->parameters[0], math_ref_map, n_math, depth + 1);
            if (l < 0) return -1;
            int r = mf_build_subdag_node(c, dag, (const me_expr *)n->parameters[square ? 0 : 1], math_ref_map, n_math, depth + 1);
            if (r < 0 || dag->count >= ME_PJ_ARITH_MAX_NODES) return -1;
            int idx = dag->count++;
            pj_arith_node *dn = &dag->nodes[idx];
            memset(dn, 0, sizeof(*dn));
            dn->expr = n; dn->kind = PJ_ARITH_NODE_BINARY; dn->op = bop;
            dn->left = l; dn->right = r; dn->cond = dn->scalar_id = dn->temp_slot = -1;
            dn->uniform = dag->nodes[l].uniform && dag->nodes[r].uniform; dn->uses = 1;
            return idx;
        }
    }
    return -1;
}

/* Recursively collect math children in an expression so they become math stages first. */
typedef struct {
    const me_expr *exprs[MF_MAX_STAGES];
    int refs[MF_MAX_STAGES];
    int count;
} mf_math_list;

static bool mf_collect_math(mf_ctx *c, const me_expr *n, mf_math_list *ml, int depth) {
    if (!n || depth > 64) return false;
    me_math_op mop = ME_MATHOP_COUNT;
    if (mf_is_supported_math_node(c->p, n, c->plan->dtype, &mop)) {
        bool uni = false;
        int arg_ref = mf_lower_expr(c, (const me_expr *)n->parameters[0], false, depth + 1, &uni);
        if (arg_ref < 0 || c->plan->n_stages >= MF_MAX_STAGES ||
            c->plan->n_tiles >= MF_MAX_TILES || ml->count >= MF_MAX_STAGES) {
            return false;
        }
        int dst_tile = c->plan->n_tiles++;
        mf_stage *st = &c->plan->stages[c->plan->n_stages++];
        memset(st, 0, sizeof(*st));
        st->kind = MF_STAGE_MATH;
        st->math_op = mop;
        st->math_in_ref = arg_ref;
        st->math_in_uniform = uni;
        st->dst_tile = dst_tile;
        ml->exprs[ml->count] = n;
        ml->refs[ml->count] = c->p->n_inputs + dst_tile;
        ml->count++;
        return true;
    }
    if (!IS_FUNCTION(n->type)) return true;
    int arity = ARITY(n->type);
    for (int i = 0; i < arity && i < 3; i++) {
        if (!mf_collect_math(c, (const me_expr *)n->parameters[i], ml, depth + 1)) {
            return false;
        }
    }
    return true;
}

static int mf_lower_expr(mf_ctx *c, const me_expr *n, bool is_root_stage, int depth, bool *out_uni) {
    if (!n || depth > 64) return -1;
    if (out_uni) *out_uni = false;
    /* Plain input leaf (not root) needs no stage at all. */
    if (!is_root_stage && TYPE_MASK(n->type) == ME_VARIABLE && is_synthetic_address(n->bound)) {
        int vi = dsl_synthetic_var_index(n->bound);
        if (vi >= 0 && vi < c->p->n_inputs) {
            if (out_uni) *out_uni = c->p->vars.uniform[vi] || (n->flags & ME_EXPR_FLAG_UNIFORM_INPUT);
            return vi;
        }
        return -1;
    }
    /* Direct supported math call at root of a sub-expression. */
    me_math_op mop = ME_MATHOP_COUNT;
    if (mf_is_supported_math_node(c->p, n, c->plan->dtype, &mop)) {
        bool uni = false;
        int arg_ref = mf_lower_expr(c, (const me_expr *)n->parameters[0], false, depth + 1, &uni);
        if (arg_ref < 0 || c->plan->n_stages >= MF_MAX_STAGES) return -1;
        int dst_tile = is_root_stage ? -1 : c->plan->n_tiles;
        if (!is_root_stage) {
            if (c->plan->n_tiles >= MF_MAX_TILES) return -1;
            c->plan->n_tiles++;
        }
        mf_stage *st = &c->plan->stages[c->plan->n_stages++];
        memset(st, 0, sizeof(*st));
        st->kind = MF_STAGE_MATH;
        st->math_op = mop;
        st->math_in_ref = arg_ref;
        st->math_in_uniform = uni;
        st->dst_tile = dst_tile;
        return is_root_stage ? MF_OK_ROOT : (c->p->n_inputs + dst_tile);
    }

    mf_math_list ml;
    ml.count = 0;
    if (!mf_collect_math(c, n, &ml, depth + 1)) return -1;

    c->local_exprs = ml.exprs;
    c->n_stage_refs = 0;
    pj_arith_dag dag;
    memset(&dag, 0, sizeof(dag));
    dag.dtype = c->plan->dtype;
    dag.var_type = (dag.dtype == ME_FLOAT32) ? "float" : "double";
    dag.carrier_type = dag.var_type;
    dag.carrier = (dag.dtype == ME_FLOAT32) ? "f32" : "f64";
    dag.strip = c->plan->tile_n;
    int root = mf_build_subdag_node(c, &dag, n, ml.refs, ml.count, 0);
    if (root < 0) return -1;
    dag.root = root;
    dag.nnodes = dag.count;
    if (dag.nodes[root].uniform) return -1;

    me_dsl_jit_kernel_fn fn = NULL;
    void *mem = NULL;
    size_t mem_size = 0;
    if (!dsl_menudet_emit_subdag_simd(c->p, &dag, c->n_stage_refs, &fn, &mem, &mem_size)) {
        return -1;
    }
    if (c->plan->n_stages >= MF_MAX_STAGES) {
        dsl_menudet_free_exec_mem(mem, mem_size);
        return -1;
    }
    int dst_tile = is_root_stage ? -1 : c->plan->n_tiles;
    if (!is_root_stage) {
        if (c->plan->n_tiles >= MF_MAX_TILES) {
            dsl_menudet_free_exec_mem(mem, mem_size);
            return -1;
        }
        c->plan->n_tiles++;
    }
    mf_stage *st = &c->plan->stages[c->plan->n_stages++];
    memset(st, 0, sizeof(*st));
    st->kind = MF_STAGE_ARITH;
    st->n_stage_inputs = c->n_stage_refs;
    for (int i = 0; i < c->n_stage_refs; i++) {
        st->input_refs[i] = c->stage_refs[i];
        st->input_is_uniform[i] = c->stage_uni[i];
    }
    st->fn = fn;
    st->exec_mem = mem;
    st->exec_mem_size = mem_size;
    st->dst_tile = dst_tile;
    return is_root_stage ? MF_OK_ROOT : (c->p->n_inputs + dst_tile);
}

static void mf_plan_destroy(mf_plan *plan) {
    if (!plan) return;
    for (int i = 0; i < plan->n_stages; i++) {
        if (plan->stages[i].kind == MF_STAGE_ARITH && plan->stages[i].exec_mem) {
            dsl_menudet_free_exec_mem(plan->stages[i].exec_mem, plan->stages[i].exec_mem_size);
        }
    }
    free(plan);
}

bool dsl_menudet_try_prepare_math_fuse(me_dsl_compiled_program *p) {
    if (!p || !mf_env_enabled()) return false;
    if (!p->math_dispatch.accelerated) return false;
    if (p->output_is_scalar || p->block.nstmts != 1 || p->n_locals != 0) return false;
    if (p->block.stmts[0]->kind != ME_DSL_STMT_RETURN) return false;
    const me_expr *root = p->block.stmts[0]->as.return_stmt.expr.expr;
    if (!root || (root->dtype != ME_FLOAT32 && root->dtype != ME_FLOAT64)) return false;
    if (p->output_dtype != root->dtype) return false;
    if (!mf_has_any_math_node(p, root, root->dtype, 0)) return false;

    mf_plan *plan = calloc(1, sizeof(*plan) + MF_MAX_STAGES * sizeof(mf_stage));
    if (!plan) return false;
    plan->kind = 0;
    plan->dtype = root->dtype;
    plan->elem_size = (root->dtype == ME_FLOAT32) ? 4 : 8;
    plan->n_inputs = p->n_inputs;
    plan->tile_n = MF_TILE_BYTES / plan->elem_size;

    mf_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.plan = plan;
    ctx.p = p;

    bool uni = false;
    if (mf_lower_expr(&ctx, root, true, 0, &uni) != MF_OK_ROOT || plan->n_stages < 2) {
        mf_plan_destroy(plan);
        return false;
    }

    p->jit_fused_plan = plan;
    /* Mark jit_kernel_fn non-NULL so dispatch treats program as JIT-prepared. */
    p->jit_kernel_fn = (me_dsl_jit_kernel_fn)(uintptr_t)1;
    dsl_tracef("menudet jit math fused: dtype=%s stages=%d tiles=%d tile_n=%d",
               plan->dtype == ME_FLOAT32 ? "float" : "double",
               plan->n_stages, plan->n_tiles, plan->tile_n);
    return true;
}

bool dsl_menudet_try_prepare_reduce_fuse(me_dsl_compiled_program *p) {
    if (!p || !rf_env_enabled()) return false;
    if (!p->output_is_scalar || p->compiler != ME_DSL_COMPILER_LIBTCC || p->fp_mode != ME_DSL_FP_STRICT) {
        return false;
    }
    if (p->uses_ndim || p->uses_flat_idx || p->uses_i_mask || p->uses_n_mask) return false;
    if (p->block.nstmts != 1 || p->block.stmts[0]->kind != ME_DSL_STMT_RETURN) return false;
    const me_expr *ret = p->block.stmts[0]->as.return_stmt.expr.expr;
    if (!ret || !IS_FUNCTION(ret->type) || !ret->function || ARITY(ret->type) != 1) return false;
    if (ret->dtype != p->output_dtype) return false;
    me_reduce_kind rkind = reduction_kind(ret->function);
    if (rkind != ME_REDUCE_SUM && rkind != ME_REDUCE_MEAN && rkind != ME_REDUCE_PROD &&
        rkind != ME_REDUCE_MIN && rkind != ME_REDUCE_MAX &&
        rkind != ME_REDUCE_ANY && rkind != ME_REDUCE_ALL) {
        return false;
    }
    const me_expr *arg = (const me_expr *)ret->parameters[0];
    if (!arg || !rf_is_numeric(arg->dtype)) return false;

    me_dtype acc_dtype = ret->dtype;
    if (rkind == ME_REDUCE_MEAN) {
        acc_dtype = rf_is_float(arg->dtype) ? arg->dtype :
                    rf_is_unsigned(arg->dtype) ? ME_UINT64 : ME_INT64;
    }
    bool direct_float = (arg->dtype == acc_dtype && rf_is_float(acc_dtype));
    bool direct_integer = (!rf_is_float(arg->dtype) && rf_is_numeric(arg->dtype) &&
                           acc_dtype == (rf_is_unsigned(arg->dtype) ? ME_UINT64 : ME_INT64));
    bool arithmetic = (rkind == ME_REDUCE_SUM || rkind == ME_REDUCE_PROD ||
                       (rkind == ME_REDUCE_MEAN && direct_integer));
    bool extrema = (rkind == ME_REDUCE_MIN || rkind == ME_REDUCE_MAX);
    bool logical = (rkind == ME_REDUCE_ANY || rkind == ME_REDUCE_ALL);
    if (rkind == ME_REDUCE_MEAN && !direct_float && !direct_integer) return false;
    if (arithmetic && !direct_float && !direct_integer) return false;
    if (extrema && arg->dtype != acc_dtype) return false;
    if (logical && !rf_is_numeric(arg->dtype)) return false;

    pj_arith_dag dag;
    const char *reason = NULL;
    if (!dsl_menudet_match_expr_dag(&dag, p, arg, &reason)) return false;
    if (dag.count <= 0 || dag.root < 0 || dag.nodes[dag.root].uniform) return false;
    bool is_compare = (dag.nodes[dag.root].kind == PJ_ARITH_NODE_COMPARE);
    me_dtype out_elem_dt = is_compare ? ME_BOOL : dag.dtype;
    if (out_elem_dt != arg->dtype) return false;
    int es = rf_elem_size(arg->dtype);
    if (es <= 0) return false;

    me_dsl_jit_kernel_fn fn = NULL;
    void *mem = NULL;
    size_t mem_size = 0;
    if (!dsl_menudet_emit_subdag_simd(p, &dag, p->n_inputs, &fn, &mem, &mem_size)) return false;

    mf_plan *plan = calloc(1, sizeof(*plan) + sizeof(mf_stage));
    if (!plan) {
        dsl_menudet_free_exec_mem(mem, mem_size);
        return false;
    }
    plan->kind = 1;
    plan->dtype = arg->dtype;
    plan->elem_size = es;
    plan->n_inputs = p->n_inputs;
    plan->tile_n = MF_TILE_BYTES / es;
    if (plan->tile_n < 16) plan->tile_n = 16;
    plan->n_tiles = 1;
    plan->n_stages = 1;
    plan->reduce_kind = rkind;
    plan->arg_dtype = arg->dtype;
    plan->acc_dtype = acc_dtype;
    plan->out_dtype = ret->dtype;

    mf_stage *st = &plan->stages[0];
    st->kind = MF_STAGE_ARITH;
    st->n_stage_inputs = p->n_inputs;
    for (int k = 0; k < p->n_inputs; k++) {
        st->input_refs[k] = k;
        st->input_is_uniform[k] = p->vars.uniform[k];
        st->input_elem_size[k] = (size_t)rf_elem_size(p->vars.dtypes[k]);
    }
    st->fn = fn;
    st->exec_mem = mem;
    st->exec_mem_size = mem_size;
    st->dst_tile = 0;

    p->jit_fused_plan = plan;
    p->jit_kernel_fn = (me_dsl_jit_kernel_fn)(uintptr_t)1;
    dsl_tracef("menudet jit reduce fused: kind=%d arg_dtype=%d tile_n=%d nodes=%d",
               (int)rkind, (int)arg->dtype, plan->tile_n, dag.count);
    return true;
}

static int rf_eval_plan(const mf_plan *plan, const void *const *inputs,
                        void *output, int64_t count, const uint8_t *mask, bool *out_fallback) {
    if (mask || count == 0) {
        if (out_fallback) *out_fallback = true;
        return ME_EVAL_SUCCESS;
    }
    MF_ALIGN64 uint8_t tile[MF_TILE_BYTES];
    const mf_stage *st = &plan->stages[0];
    const int tile_n = plan->tile_n;
    const me_reduce_kind rkind = plan->reduce_kind;
    const me_dtype arg_dt = plan->arg_dtype;
    const me_dtype acc_dt = plan->acc_dtype;

    float f32_acc = (rkind == ME_REDUCE_PROD) ? 1.0f : 0.0f;
    double f64_acc = (rkind == ME_REDUCE_PROD) ? 1.0 : 0.0;
    uint64_t u64_acc = (rkind == ME_REDUCE_PROD) ? 1ULL : 0ULL;
    uint64_t ext_acc = 0ULL;
    bool ext_init = false;
    bool truth = (rkind == ME_REDUCE_ALL);

    for (int64_t off = 0; off < count; off += tile_n) {
        int n = (int)((count - off < tile_n) ? (count - off) : tile_n);
        const void *ptrs[ME_MAX_VARS + 1];
        for (int k = 0; k < st->n_stage_inputs; k++) {
            ptrs[k] = st->input_is_uniform[k] ? inputs[k] :
                ((const uint8_t *)inputs[k] + (size_t)off * st->input_elem_size[k]);
        }
        ptrs[st->n_stage_inputs] = NULL;
        if (st->fn(ptrs, tile, (int64_t)n) != 0) return ME_EVAL_ERR_INVALID_ARG;

        if (rkind == ME_REDUCE_ANY || rkind == ME_REDUCE_ALL) {
            if (!dsl_menudet_truth_reduce(arg_dt, tile, (size_t)n, truth, rkind == ME_REDUCE_ALL, &truth)) {
                if (out_fallback) *out_fallback = true;
                return ME_EVAL_SUCCESS;
            }
        } else if (rkind == ME_REDUCE_MIN || rkind == ME_REDUCE_MAX) {
            if (!me_extrema_span(arg_dt, tile, (size_t)n, ext_acc, ext_init, rkind == ME_REDUCE_MIN, &ext_acc)) {
                if (out_fallback) *out_fallback = true;
                return ME_EVAL_SUCCESS;
            }
            ext_init = true;
        } else if (acc_dt == ME_FLOAT32) {
            f32_acc = (rkind == ME_REDUCE_PROD) ? dsl_menudet_prod_f32(f32_acc, tile, (size_t)n) :
                                                  dsl_menudet_sum_f32(f32_acc, tile, (size_t)n);
        } else if (acc_dt == ME_FLOAT64) {
            f64_acc = (rkind == ME_REDUCE_PROD) ? dsl_menudet_prod_f64(f64_acc, tile, (size_t)n) :
                                                  dsl_menudet_sum_f64(f64_acc, tile, (size_t)n);
        } else {
            bool ok = (rkind == ME_REDUCE_PROD) ?
                dsl_menudet_prod_integer(arg_dt, tile, (size_t)n, u64_acc, true, &u64_acc) :
                dsl_menudet_sum_integer(arg_dt, tile, (size_t)n, u64_acc, true, &u64_acc);
            if (!ok) return ME_EVAL_ERR_INVALID_ARG;
        }
    }

    if (rkind == ME_REDUCE_ANY || rkind == ME_REDUCE_ALL) {
        uint8_t b = truth ? 1 : 0;
        memcpy(output, &b, 1);
    } else if (rkind == ME_REDUCE_MIN || rkind == ME_REDUCE_MAX) {
        if (plan->out_dtype == ME_BOOL) {
            uint8_t b = (ext_acc != 0) ? 1 : 0;
            memcpy(output, &b, 1);
        } else {
            int oes = rf_elem_size(plan->out_dtype);
            memcpy(output, &ext_acc, (size_t)(oes > 0 ? oes : 8));
        }
    } else if (rkind == ME_REDUCE_MEAN) {
        if (plan->out_dtype == ME_FLOAT32) {
            float m = f32_acc / (float)count;
            memcpy(output, &m, 4);
        } else {
            double num = (acc_dt == ME_FLOAT64) ? f64_acc :
                         (acc_dt == ME_UINT64) ? (double)u64_acc : (double)(int64_t)u64_acc;
            double m = num / (double)count;
            memcpy(output, &m, 8);
        }
    } else if (acc_dt == ME_FLOAT32) {
        memcpy(output, &f32_acc, 4);
    } else if (acc_dt == ME_FLOAT64) {
        memcpy(output, &f64_acc, 8);
    } else {
        memcpy(output, &u64_acc, 8);
    }
    return ME_EVAL_SUCCESS;
}

int dsl_menudet_eval_fused_plan(const me_dsl_compiled_program *p,
                                const void *const *inputs,
                                void *output,
                                int64_t count,
                                const uint8_t *mask,
                                const me_eval_params *params,
                                bool *out_fallback) {
    if (out_fallback) *out_fallback = false;
    if (!p || !p->jit_fused_plan) return ME_EVAL_ERR_INVALID_ARG;
    const mf_plan *plan = (const mf_plan *)p->jit_fused_plan;
    if (count < 0) return ME_EVAL_ERR_INVALID_ARG;
    if (plan->kind == 1) {
        return rf_eval_plan(plan, inputs, output, count, mask, out_fallback);
    }
    if (count == 0) return ME_EVAL_SUCCESS;
    /* Keep masked and tiny calls on the interpreter path for exact parity. */
    if (mask || count < 32) {
        if (out_fallback) *out_fallback = true;
        return ME_EVAL_SUCCESS;
    }

    /* 64-byte aligned stack tiles (1 KB each -> stays hot in L1D). */
    MF_ALIGN64 uint8_t tiles[MF_MAX_TILES][MF_TILE_BYTES];
    MF_ALIGN64 uint8_t pad_in[MF_TILE_BYTES];
    MF_ALIGN64 uint8_t pad_out[MF_TILE_BYTES];

    me_simd_params_state pstate;
    me_simd_accuracy_state astate;
    me_simd_params_push(params, &pstate);
    me_simd_accuracy_push(p->sleef_ulp, &astate);
    const me_math_dispatch *prev_disp = me_math_dispatch_set(&p->math_dispatch);

    int rc = ME_EVAL_SUCCESS;
    const size_t es = (size_t)plan->elem_size;
    const int tile_n = plan->tile_n;
    const int vec_width = (plan->dtype == ME_FLOAT32) ? 8 : 4;

    for (int64_t off = 0; off < count; off += tile_n) {
        int n = (int)((count - off < tile_n) ? (count - off) : tile_n);
        int pad = (n + vec_width - 1) & ~(vec_width - 1);
        if (pad > tile_n) pad = tile_n;

        for (int si = 0; si < plan->n_stages; si++) {
            const mf_stage *st = &plan->stages[si];
            void *dst = (st->dst_tile < 0) ? ((uint8_t *)output + (size_t)off * es) : tiles[st->dst_tile];
            if (st->kind == MF_STAGE_ARITH) {
                const void *stage_ptrs[ME_MAX_VARS + 1];
                for (int k = 0; k < st->n_stage_inputs; k++) {
                    int ref = st->input_refs[k];
                    if (ref < plan->n_inputs) {
                        stage_ptrs[k] = st->input_is_uniform[k] ? inputs[ref] :
                            ((const uint8_t *)inputs[ref] + (size_t)off * es);
                    } else {
                        stage_ptrs[k] = tiles[ref - plan->n_inputs];
                    }
                }
                stage_ptrs[st->n_stage_inputs] = NULL;
                if (st->fn(stage_ptrs, dst, (int64_t)n) != 0) {
                    rc = ME_EVAL_ERR_INVALID_ARG;
                    goto done;
                }
            } else {
                const void *src = (st->math_in_ref < plan->n_inputs) ?
                    (st->math_in_uniform ? inputs[st->math_in_ref] :
                        ((const uint8_t *)inputs[st->math_in_ref] + (size_t)off * es)) :
                    tiles[st->math_in_ref - plan->n_inputs];
                const void *call_in = src;
                void *call_out = dst;
                if (st->math_in_uniform || pad != n) {
                    if (st->math_in_uniform) {
                        if (plan->dtype == ME_FLOAT32) {
                            float v = 0.0f; memcpy(&v, src, 4);
                            float *pi = (float *)pad_in;
                            for (int i = 0; i < pad; i++) pi[i] = v;
                        } else {
                            double v = 0.0; memcpy(&v, src, 8);
                            double *pi = (double *)pad_in;
                            for (int i = 0; i < pad; i++) pi[i] = v;
                        }
                    } else {
                        memcpy(pad_in, src, (size_t)n * es);
                        if (plan->dtype == ME_FLOAT32) {
                            float *pi = (float *)pad_in;
                            for (int i = n; i < pad; i++) pi[i] = pi[n - 1];
                        } else {
                            double *pi = (double *)pad_in;
                            for (int i = n; i < pad; i++) pi[i] = pi[n - 1];
                        }
                    }
                    call_in = pad_in;
                    call_out = (pad != n && st->dst_tile < 0) ? pad_out : dst;
                }
                if (plan->dtype == ME_FLOAT32) {
                    p->math_dispatch.unary_f32[st->math_op]((const float *)call_in, (float *)call_out, pad);
                } else {
                    p->math_dispatch.unary_f64[st->math_op]((const double *)call_in, (double *)call_out, pad);
                }
                if (call_out != dst) {
                    memcpy(dst, call_out, (size_t)n * es);
                }
            }
        }
    }

done:
    me_math_dispatch_set(prev_disp);
    me_simd_accuracy_pop(&astate);
    me_simd_params_pop(&pstate);
    return rc;
}

void dsl_menudet_fused_plan_free(me_dsl_compiled_program *p) {
    if (!p || !p->jit_fused_plan) return;
    mf_plan_destroy((mf_plan *)p->jit_fused_plan);
    p->jit_fused_plan = NULL;
}

#else

bool dsl_menudet_try_prepare_math_fuse(me_dsl_compiled_program *p) {
    (void)p;
    return false;
}

bool dsl_menudet_try_prepare_reduce_fuse(me_dsl_compiled_program *p) {
    (void)p;
    return false;
}

int dsl_menudet_eval_fused_plan(const me_dsl_compiled_program *p,
                                const void *const *inputs,
                                void *output,
                                int64_t count,
                                const uint8_t *mask,
                                const me_eval_params *params,
                                bool *out_fallback) {
    (void)p; (void)inputs; (void)output; (void)count; (void)mask; (void)params;
    if (out_fallback) *out_fallback = true;
    return ME_EVAL_SUCCESS;
}

void dsl_menudet_fused_plan_free(me_dsl_compiled_program *p) {
    (void)p;
}

#endif
