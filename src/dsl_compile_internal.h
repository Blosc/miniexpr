/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#ifndef MINIEXPR_DSL_COMPILE_INTERNAL_H
#define MINIEXPR_DSL_COMPILE_INTERNAL_H

#include "dsl_jit_runtime_internal.h"

/* Internal signature marker: immutable scalar binding broadcast by the host. */
#define ME_DSL_UNIFORM_INPUT (1 << 16)
#define ME_DSL_WEAK_INPUT (1 << 17)
#include "dsl_parser.h"

#include <stdbool.h>
#include <stddef.h>

void dsl_var_table_init(me_dsl_var_table *table);
void dsl_var_table_free(me_dsl_var_table *table);
int dsl_var_table_find(const me_dsl_var_table *table, const char *name);
int dsl_var_table_add_with_uniform(me_dsl_var_table *table, const char *name, me_dtype dtype,
                                   size_t itemsize, bool uniform);
int dsl_var_table_add(me_dsl_var_table *table, const char *name, me_dtype dtype);

extern char synthetic_var_addresses[ME_MAX_VARS];
/* Function accessor for the synthetic address array: data symbols are not
 * exported from Windows DLL builds. Returns -1 when bound is not synthetic. */
int dsl_synthetic_var_index(const void *bound);
void dsl_menudet_prepare_jit(me_dsl_compiled_program *program);
void dsl_menudet_prepare_jit_source(me_dsl_compiled_program *program);
void dsl_menudet_prepare_jit_constants(me_dsl_compiled_program *program,
    const int64_t *values, const bool *known);
void dsl_menudet_prepare_jit_constants_source(me_dsl_compiled_program *program,
    const int64_t *values, const bool *known);
bool dsl_menudet_try_prepare_neon(me_dsl_compiled_program *program);
void dsl_menudet_neon_free(me_dsl_compiled_program *program);

int private_compile_ex(const char *expression, const me_variable *variables, int var_count,
                       void *output, int nitems, me_dtype dtype, int *error, me_expr **out);
int private_compile_profile_ex(const char *expression, const me_variable *variables, int var_count,
                               void *output, int nitems, me_dtype dtype,
                               me_dsl_semantic_profile profile, int *error, me_expr **out);
bool contains_reduction(const me_expr *n);
bool output_is_scalar(const me_expr *n);
bool dsl_compiled_expr_uniform(const me_expr *n, const bool *uniform, int nvars);
bool dsl_menudet_match_ramp(const me_dsl_compiled_program *p, const me_expr *root,
                            const me_expr **start, const me_expr **step,
                            me_dsl_ramp_kind *kind);
me_dsl_compiled_program *dsl_compile_program(const char *source,
                                             const me_variable *variables,
                                             int var_count,
                                             me_dtype dtype,
                                             int compile_ndims,
                                             int jit_mode,
                                             int *error_pos,
                                             bool *is_dsl,
                                             char *error_reason,
                                              size_t error_reason_cap);
me_dsl_compiled_program *dsl_compile_program_profile(const char *source,
                                                     const me_variable *variables, int var_count,
                                                     me_dtype dtype, int compile_ndims, int jit_mode,
                                                     me_dsl_semantic_profile profile,
                                                     int *error_pos, bool *is_dsl,
                                                     char *error_reason, size_t error_reason_cap);
me_dsl_compiled_program *dsl_compile_program_profile_declared(const char *source,
                                                     const me_variable *variables, int var_count,
                                                     me_dtype dtype, int compile_ndims, int jit_mode,
                                                     me_dsl_semantic_profile profile,
                                                     const me_dsl_declared_policy *declared,
                                                     int *error_pos, bool *is_dsl,
                                                      char *error_reason, size_t error_reason_cap);
me_dsl_compiled_program *dsl_compile_program_menudet02(const char *source,
    const me_variable *variables, int var_count, me_dtype dtype, int compile_ndims,
    int jit_mode, const me_dsl_declared_policy *declared, int *error_pos,
    bool *is_dsl, char *error_reason, size_t error_reason_cap);
/* Typed preparation without invoking a JIT backend. On success transfers the
 * parsed entry name to *entry_point; binding failures are classified directly,
 * not by matching diagnostic strings. Callers validate their result contract
 * before dsl_try_prepare_jit_runtime(). */
me_dsl_compiled_program *dsl_compile_menudet_deferred(const char *source,
    bool annotations, const me_variable *variables, int var_count, me_dtype dtype,
    int compile_ndims, int jit_mode, const me_dsl_declared_policy *declared,
    int *error_pos, bool *binding_error, char **entry_point,
    char *error_reason, size_t error_reason_cap);
me_dsl_compiled_program *dsl_compiled_program_alloc(const me_dsl_program *parsed,
                                                    const char *source,
                                                    int compile_ndims,
                                                    char *error_reason,
                                                    size_t error_reason_cap);
void dsl_compiled_expr_free(me_dsl_compiled_expr *expr);
void dsl_compiled_block_free(me_dsl_compiled_block *block);
void dsl_compiled_stmt_free(me_dsl_compiled_stmt *stmt);
void dsl_compiled_program_free(me_dsl_compiled_program *program);
bool dsl_compiled_block_push(me_dsl_compiled_block *block, me_dsl_compiled_stmt *stmt);
bool dsl_build_var_lookup(const me_dsl_var_table *table, const me_variable *funcs,
                          int n_funcs, me_variable **out_vars, int *out_count);
bool dsl_program_add_local(me_dsl_compiled_program *program, int var_index);

#endif
