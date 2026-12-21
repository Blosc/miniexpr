/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#ifndef MINIEXPR_DSL_MENUDET_SIMD_H
#define MINIEXPR_DSL_MENUDET_SIMD_H

#include "dsl/compile.h"
#include "core/builtins.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define ME_PJ_ARITH_MAX_NODES 128

typedef enum {
    PJ_ARITH_NODE_VAR,
    PJ_ARITH_NODE_UNIFORM_VAR,
    PJ_ARITH_NODE_UNIFORM_CONVERSION,
    PJ_ARITH_NODE_ARRAY_CONVERT,
    PJ_ARITH_NODE_LITERAL,
    PJ_ARITH_NODE_UNARY,
    PJ_ARITH_NODE_BINARY,
    PJ_ARITH_NODE_COMPARE,
    PJ_ARITH_NODE_SELECT
} pj_arith_node_kind;

typedef struct {
    const me_expr *expr;
    pj_arith_node_kind kind;
    /* unary: 0=neg, 1=fabs, 2=sqrt, 3=bitnot
     * binary: 0=add, 1=sub, 2=mul, 3=div, 4=bitand, 5=bitor, 6=bitxor, 7=shl, 8=shr
     * compare: me_cmp_kind */
    int op;
    int left;           /* operand 0 / SELECT true branch */
    int right;          /* operand 1 / SELECT false branch */
    int cond;           /* SELECT condition node index (COMPARE), else -1 */
    bool uniform;
    int uses;
    int temp_slot;
    int var_index;
    int scalar_id;
    me_dtype src_dtype; /* source dtype for UNIFORM_CONVERSION / ARRAY_CONVERT */
    uint64_t lit_bits;  /* exact IEEE-754 bits (float) or 2's-complement bits (int) */
} pj_arith_node;

typedef struct {
    pj_arith_node nodes[ME_PJ_ARITH_MAX_NODES];
    int count;
    int root;
    int ntemps;
    int nnodes;
    int uniform_ops;
    me_dtype dtype;
    const char *carrier;
    const char *carrier_type;
    const char *var_type;
    int strip;
} pj_arith_dag;

static inline bool dsl_menudet_simd_env_enabled(const char *arch_env) {
    const char *env = getenv("ME_DSL_JIT_SIMD_FUSED");
    if (env && strcmp(env, "0") == 0) {
        return false;
    }
    if (arch_env) {
        env = getenv(arch_env);
        if (env && strcmp(env, "0") == 0) {
            return false;
        }
    }
    return true;
}

/* Returns true and populates program->jit_simd_fn / jit_simd_mem /
 * jit_simd_mem_size and program->jit_kernel_fn when eligible. */
bool dsl_menudet_try_emit_simd(me_dsl_compiled_program *program, const pj_arith_dag *dag);

/* Compiles dag directly to an executable function without mutating program.
 * Used by Phase B (math fusion) and Phase E (reduction fusion). */
bool dsl_menudet_emit_subdag_simd(const me_dsl_compiled_program *program,
                                  const pj_arith_dag *dag,
                                  int n_stage_inputs,
                                  me_dsl_jit_kernel_fn *out_fn,
                                  void **out_mem,
                                  size_t *out_mem_size);

/* Optional x86-64 AVX-512 backend tried before AVX2 when available. */
bool dsl_menudet_try_emit_avx512(me_dsl_compiled_program *program, const pj_arith_dag *dag);

/* Shared executable memory, dtype info, and DAG liveness (simd_jit/common.c). */
void *me_simd_alloc_exec_mem(const void *code, size_t code_bytes, size_t *out_size);
bool me_simd_dtype_info(me_dtype d, bool *is_float, int *sz);
void me_simd_node_uses(const pj_arith_node *n, int *rem_uses);
int me_simd_peak_live_inplace(const pj_arith_dag *dag, int max_regs, bool compare_uses_mask);

/* Releases executable memory owned by program->jit_simd_mem or jit_fused_plan. */
void dsl_menudet_simd_free(me_dsl_compiled_program *program);
void dsl_menudet_free_exec_mem(void *mem, size_t size);

/* Phase B (math+arith fusion) and Phase E (reduction+arith fusion). */
bool dsl_menudet_try_prepare_math_fuse(me_dsl_compiled_program *program);
bool dsl_menudet_try_prepare_reduce_fuse(me_dsl_compiled_program *program);
int dsl_menudet_eval_fused_plan(const me_dsl_compiled_program *program,
                                const void *const *inputs,
                                void *output,
                                int64_t count,
                                const uint8_t *mask,
                                const me_eval_params *params,
                                bool *out_fallback);
void dsl_menudet_fused_plan_free(me_dsl_compiled_program *program);

/* Phase D: Bounded lane-local FP loop plan (e.g. mandelbrot). */
#define ME_PJ_LOOP_MAX_LOCALS 8
#define ME_PJ_LOOP_MAX_INPUTS 4
#define ME_PJ_LOOP_MAX_ASSIGNS 8
#define ME_PJ_LOOP_MAX_NODES 64

typedef enum {
    PJ_LOOP_NODE_VAR = 0,
    PJ_LOOP_NODE_LITERAL = 1,
    PJ_LOOP_NODE_LOCAL = 2,
    PJ_LOOP_NODE_ITER = 3,
    PJ_LOOP_NODE_UNARY = 4,   /* op: 0=neg, 1=fabs, 2=sqrt */
    PJ_LOOP_NODE_BINARY = 5,  /* op: 0=add, 1=sub, 2=mul, 3=div */
    PJ_LOOP_NODE_COMPARE = 6  /* op: me_cmp_kind */
} pj_loop_node_kind;

typedef struct {
    pj_loop_node_kind kind;
    int op;
    int left;
    int right;
    int idx;           /* input index (VAR) or local index (LOCAL) */
    uint64_t lit_bits;
    bool is_uniform;
} pj_loop_node;

typedef struct {
    int local_idx;
    int expr_node;
} pj_loop_assign;

typedef struct {
    me_dtype dtype;    /* ME_FLOAT32 or ME_FLOAT64 */
    int n_inputs;
    int input_vars[ME_PJ_LOOP_MAX_INPUTS];
    bool input_uniform[ME_PJ_LOOP_MAX_INPUTS];
    int n_locals;
    int n_nodes;
    pj_loop_node nodes[ME_PJ_LOOP_MAX_NODES];
    int n_init;
    pj_loop_assign init[ME_PJ_LOOP_MAX_ASSIGNS];
    int64_t start;
    int64_t stop;
    int64_t step;
    bool has_break;
    int break_cond;
    int n_break_assign;
    pj_loop_assign break_assign[ME_PJ_LOOP_MAX_ASSIGNS];
    int n_body;
    pj_loop_assign body[ME_PJ_LOOP_MAX_ASSIGNS];
    int ret_node;
    bool uses_iter;
    bool vectorizable;
    uint8_t local_written_in_body;
    uint8_t local_written_in_break;
    uint8_t input_used_in_body;
} pj_loop_plan;

bool dsl_menudet_try_emit_loop_simd(me_dsl_compiled_program *program, const pj_loop_plan *plan);
bool dsl_menudet_try_emit_loop_avx512(me_dsl_compiled_program *program, const pj_loop_plan *plan);

/* Convenience entry point matching the compiled program's straight-line
 * arithmetic block directly and emitting fused SIMD when eligible. */
bool dsl_menudet_try_prepare_simd(me_dsl_compiled_program *program);

/* Helper exposed from dsl_menudet_jit.c to match a single expression into dag. */
bool dsl_menudet_match_expr_dag(pj_arith_dag *dag, const me_dsl_compiled_program *program,
                                const me_expr *expr, const char **reason);

#endif
