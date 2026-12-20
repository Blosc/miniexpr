/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "dsl_eval_internal.h"
#include "dsl_jit_cgen.h"
#include "dsl_math_dispatch.h"
#include "dsl_menudet_fp.h"
#include "dsl_menudet_expr.h"
#include "dsl_menudet_batch.h"
#include "dsl_menudet_simd.h"
#include "functions-simd.h"

#include "functions.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER)
#define ME_DSL_THREAD_LOCAL __declspec(thread)
#else
#define ME_DSL_THREAD_LOCAL __thread
#endif

#ifdef GRAPH_TEST_ALLOCATOR_H
#define ME_DSL_ALLOW_STACK_ARENA 0
#else
#define ME_DSL_ALLOW_STACK_ARENA 1
#endif

typedef struct {
    uint8_t *data;
    size_t capacity;
    bool busy;
} dsl_scratch;

#ifndef __EMSCRIPTEN__
static void dsl_scratch_free(dsl_scratch *scratch) {
    if (scratch) {
        free(scratch->data);
        free(scratch);
    }
}
#endif

#if !defined(__EMSCRIPTEN__) && !defined(_WIN32)
#include <pthread.h>
/* The scratch arena is a per-thread cache. A joined worker must release it at
 * thread exit rather than retaining storage until process termination. */
static pthread_key_t dsl_tls_arena_key;
static pthread_once_t dsl_tls_arena_once = PTHREAD_ONCE_INIT;
static int dsl_tls_arena_key_ready = 0;

static void dsl_tls_arena_release(void *value) {
    dsl_scratch_free(value);
}

#if defined(__GNUC__) || defined(__clang__)
static __attribute__((destructor)) void dsl_tls_arena_fini(void) {
    if (!dsl_tls_arena_key_ready) {
        return;
    }
    void *value = pthread_getspecific(dsl_tls_arena_key);
    if (value) {
        pthread_setspecific(dsl_tls_arena_key, NULL);
        dsl_tls_arena_release(value);
    }
    pthread_key_delete(dsl_tls_arena_key);
    dsl_tls_arena_key_ready = 0;
}
#else
static void dsl_tls_arena_exit(void) {
    void *value = pthread_getspecific(dsl_tls_arena_key);
    if (value) {
        pthread_setspecific(dsl_tls_arena_key, NULL);
        dsl_tls_arena_release(value);
    }
}
#endif

static void dsl_tls_arena_init(void) {
    dsl_tls_arena_key_ready = pthread_key_create(&dsl_tls_arena_key, dsl_tls_arena_release) == 0;
#if !defined(__GNUC__) && !defined(__clang__)
    if (dsl_tls_arena_key_ready) atexit(dsl_tls_arena_exit);
#endif
}

static dsl_scratch *dsl_scratch_get(void) {
    pthread_once(&dsl_tls_arena_once, dsl_tls_arena_init);
    if (!dsl_tls_arena_key_ready) return NULL;
    dsl_scratch *scratch = pthread_getspecific(dsl_tls_arena_key);
    if (!scratch) {
        scratch = calloc(1, sizeof(*scratch));
        if (scratch && pthread_setspecific(dsl_tls_arena_key, scratch)) {
            free(scratch);
            return NULL;
        }
    }
    return scratch;
}
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

static DWORD dsl_tls_arena_fls = FLS_OUT_OF_INDEXES;
static INIT_ONCE dsl_tls_arena_once = INIT_ONCE_STATIC_INIT;

static void WINAPI dsl_tls_arena_release(PVOID value) {
    dsl_scratch_free(value);
}

static void dsl_tls_arena_exit(void) {
    if (dsl_tls_arena_fls == FLS_OUT_OF_INDEXES) {
        return;
    }
    /* FlsFree invokes the callback for all fibers with a non-NULL value. */
    FlsFree(dsl_tls_arena_fls);
    dsl_tls_arena_fls = FLS_OUT_OF_INDEXES;
}

static BOOL CALLBACK dsl_tls_arena_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;
    dsl_tls_arena_fls = FlsAlloc(dsl_tls_arena_release);
    if (dsl_tls_arena_fls != FLS_OUT_OF_INDEXES) {
        atexit(dsl_tls_arena_exit);
    }
    return TRUE;
}

static dsl_scratch *dsl_scratch_get(void) {
    InitOnceExecuteOnce(&dsl_tls_arena_once, dsl_tls_arena_init, NULL, NULL);
    if (dsl_tls_arena_fls == FLS_OUT_OF_INDEXES) return NULL;
    dsl_scratch *scratch = FlsGetValue(dsl_tls_arena_fls);
    if (!scratch) {
        scratch = calloc(1, sizeof(*scratch));
        if (scratch && !FlsSetValue(dsl_tls_arena_fls, scratch)) {
            free(scratch);
            return NULL;
        }
    }
    return scratch;
}
#else
static dsl_scratch *dsl_scratch_get(void) {
    static ME_DSL_THREAD_LOCAL dsl_scratch scratch;
    return &scratch;
}
#endif

/* Reserve an aligned local/defined-mask region without wrapping size_t. */
static bool dsl_scratch_region(size_t *total, size_t count, size_t width) {
    if (count && width > (SIZE_MAX - 15u) / count) return false;
    size_t padded = (count * width + 15u) & ~(size_t)15u;
    if (padded > SIZE_MAX - *total) return false;
    *total += padded;
    return true;
}

typedef struct {
    const me_dsl_compiled_program *program;
    void **var_buffers;
    void **local_buffers;
    int nitems;
    const me_eval_params *params;
    void *output_block;
    const uint8_t *valid_mask;
    int group_nitems;
    bool scalar_output;
    bool empty_group;
    uint8_t **initialized;
    const me_dsl_menudet_eval_descriptor *descriptor;
} dsl_eval_ctx;

static int dsl_eval_expr_nitems(dsl_eval_ctx *ctx, const me_dsl_compiled_expr *expr,
                                void *out, int nitems) {
    if (!expr || !expr->expr) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
        return dsl_menudet_eval_expr_masked(expr->expr, (const void *const *)ctx->var_buffers,
                                             ctx->program->vars.count, (const uint8_t *const *)ctx->initialized, nitems, NULL,
                                             dtype_size(expr->expr->dtype), out);
    }
    const void *vars[ME_MAX_VARS];
    for (int i = 0; i < expr->n_vars; i++) {
        vars[i] = ctx->var_buffers[expr->var_indices[i]];
    }
    return me_eval(expr->expr, vars, expr->n_vars, out, nitems, ctx->params);
}

static int dsl_eval_expr_item(dsl_eval_ctx *ctx, const me_dsl_compiled_expr *expr,
                              int item, void *out) {
    if (!ctx || !ctx->program || !expr || !expr->expr || !out || item < 0 || item >= ctx->nitems) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
        return dsl_menudet_eval_expr(expr->expr, (const void *const *)ctx->var_buffers,
                                      ctx->program->vars.count, (const uint8_t *const *)ctx->initialized, item, ctx->nitems, NULL, out);
    }
    const void *vars[ME_MAX_VARS];
    for (int i = 0; i < expr->n_vars; i++) {
        const int var_index = expr->var_indices[i];
        if (var_index < 0 || var_index >= ctx->program->vars.count || !ctx->var_buffers[var_index]) {
            return ME_EVAL_ERR_INVALID_ARG;
        }
        size_t var_size = dsl_var_item_size(ctx->program, var_index);
        if (var_size == 0) {
            return ME_EVAL_ERR_INVALID_ARG;
        }
        /* Locals always own full per-lane buffers. A compile-time uniform RHS
         * does not guarantee uniform storage after masked assignments/updates:
         * lane zero may have exited while other lanes continue changing it. */
        bool is_local = ctx->program->local_slots && ctx->program->local_slots[var_index] >= 0;
        if (!is_local && ctx->program->vars.uniform && ctx->program->vars.uniform[var_index]) {
            vars[i] = (const unsigned char *)ctx->var_buffers[var_index];
        }
        else {
            vars[i] = (const unsigned char *)ctx->var_buffers[var_index] + (size_t)item * var_size;
        }
    }
    return me_eval(expr->expr, vars, expr->n_vars, out, 1, ctx->params);
}

static int dsl_eval_block_element_loop(dsl_eval_ctx *ctx, const me_dsl_compiled_block *block,
                                       uint8_t *run_mask, uint8_t *break_mask,
                                       uint8_t *continue_mask, uint8_t *return_mask);
static int dsl_eval_while_element_loop(dsl_eval_ctx *ctx, const me_dsl_compiled_stmt *stmt,
                                       const uint8_t *input_mask, uint8_t *return_mask);
static int dsl_eval_for_element_loop(dsl_eval_ctx *ctx, const me_dsl_compiled_stmt *stmt,
                                     const uint8_t *input_mask, uint8_t *return_mask);

static bool dsl_mask_any(const uint8_t *mask, int nitems) {
    if (!mask || nitems <= 0) {
        return false;
    }
    for (int i = 0; i < nitems; i++) {
        if (mask[i]) {
            return true;
        }
    }
    return false;
}

static void dsl_mask_remove_flow(uint8_t *run_mask, const uint8_t *break_mask,
                                 const uint8_t *continue_mask,
                                 const uint8_t *return_mask, int nitems) {
    if (!run_mask || nitems <= 0) {
        return;
    }
    for (int i = 0; i < nitems; i++) {
        if ((break_mask && break_mask[i]) ||
            (continue_mask && continue_mask[i]) ||
            (return_mask && return_mask[i])) {
            run_mask[i] = 0;
        }
    }
}

static bool dsl_string_nonempty_at(const void *data, size_t item_size, int idx) {
    if (!data || idx < 0 || item_size == 0 || (item_size % sizeof(uint32_t)) != 0) {
        return false;
    }
    const char *base = (const char *)data + (size_t)idx * item_size;
    const uint32_t *s = (const uint32_t *)base;
    return s[0] != 0;
}

static bool dsl_value_nonzero_at(const void *data, me_dtype dtype, size_t item_size, int idx) {
    if (!data || idx < 0) {
        return false;
    }
    switch (dtype) {
    case ME_BOOL:
        return ((const bool *)data)[idx];
    case ME_INT8:
        return ((const int8_t *)data)[idx] != 0;
    case ME_INT16:
        return ((const int16_t *)data)[idx] != 0;
    case ME_INT32:
        return ((const int32_t *)data)[idx] != 0;
    case ME_INT64:
        return ((const int64_t *)data)[idx] != 0;
    case ME_UINT8:
        return ((const uint8_t *)data)[idx] != 0;
    case ME_UINT16:
        return ((const uint16_t *)data)[idx] != 0;
    case ME_UINT32:
        return ((const uint32_t *)data)[idx] != 0;
    case ME_UINT64:
        return ((const uint64_t *)data)[idx] != 0;
    case ME_FLOAT32:
        return ((const float *)data)[idx] != 0.0f;
    case ME_FLOAT64:
        return ((const double *)data)[idx] != 0.0;
    case ME_COMPLEX64: {
        float _Complex v = ((const float _Complex *)data)[idx];
        return (me_crealf(v) != 0.0f || me_cimagf(v) != 0.0f);
    }
    case ME_COMPLEX128: {
        double _Complex v = ((const double _Complex *)data)[idx];
        return (me_creal(v) != 0.0 || me_cimag(v) != 0.0);
    }
    case ME_STRING:
    case ME_BYTES:
        return dsl_string_nonempty_at(data, item_size, idx);
    default:
        return false;
    }
}

/* Copy the value of `expr` into `dst` for the items `mask` selects.
 *
 * `dst_item_size` is the destination slot width, which for strings need not be
 * the expression's own: the program's output width is the widest of its return
 * expressions, so a narrower branch must be widened (NUL-padded) on the way in.
 * Pass 0 when the widths are known to agree (numeric output). */
static int dsl_eval_expr_masked_copy(dsl_eval_ctx *ctx, const me_dsl_compiled_expr *expr,
                                      void *dst, const uint8_t *mask, int nitems,
                                      size_t dst_item_size, bool active_only) {
    if (!ctx || !expr || !expr->expr || !dst || nitems < 0) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (nitems == 0) {
        return ME_EVAL_SUCCESS;
    }

    const size_t item_size = me_get_itemsize(expr->expr);
    if (item_size == 0) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (dst_item_size == 0) {
        dst_item_size = item_size;
    }
    if (dst_item_size < item_size) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (ctx->empty_group) {
        if (!dsl_compiled_expr_uniform(expr->expr, ctx->program->vars.uniform, ctx->program->vars.count)) return ME_EVAL_SUCCESS;
        return dsl_menudet_eval_expr(expr->expr, (const void *const *)ctx->var_buffers,
                                      ctx->program->vars.count, (const uint8_t *const *)ctx->initialized, 0, ctx->group_nitems, ctx->valid_mask, dst);
    }
    if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
        return dsl_menudet_eval_expr_masked(expr->expr, (const void *const *)ctx->var_buffers,
                                             ctx->program->vars.count, (const uint8_t *const *)ctx->initialized, nitems, mask, dst_item_size, dst);
    }
    /* me_eval writes one result for a root reduction. DSL destinations are
     * full per-lane buffers, so materialize that scalar at every copied lane.
     * Otherwise masked chain captures can read uninitialized local slots. */
    bool scalar_result = is_reduction_node(expr->expr);

    bool all_active = (mask == NULL);
    if (!all_active) {
        all_active = true;
        for (int i = 0; i < nitems; i++) {
            if (!mask[i]) {
                all_active = false;
                break;
            }
        }
    }
    if (all_active && dst_item_size == item_size) {
        int rc = dsl_eval_expr_nitems(ctx, expr, dst, nitems);
        if (rc == ME_EVAL_SUCCESS && scalar_result) {
            for (int i = 1; i < nitems; i++) {
                memcpy((unsigned char *)dst + (size_t)i * item_size, dst, item_size);
            }
        }
        return rc;
    }

    if (active_only || dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
        /* Masking the copy after full-vector evaluation is not short-circuit
         * evaluation: skipped callbacks and invalid arithmetic still run.
         * Chain operand captures must evaluate only the active lanes. */
        for (int i = 0; i < nitems; i++) {
            if (mask && !mask[i]) {
                continue;
            }
            unsigned char *slot = (unsigned char *)dst + (size_t)i * dst_item_size;
            int rc = dsl_eval_expr_item(ctx, expr, i, slot);
            if (rc != ME_EVAL_SUCCESS) {
                return rc;
            }
            if (dst_item_size > item_size) {
                memset(slot + item_size, 0, dst_item_size - item_size);
            }
        }
        return ME_EVAL_SUCCESS;
    }

    void *tmp = malloc((size_t)nitems * item_size);
    if (!tmp) {
        return ME_EVAL_ERR_OOM;
    }
    int rc = dsl_eval_expr_nitems(ctx, expr, tmp, nitems);
    if (rc != ME_EVAL_SUCCESS) {
        free(tmp);
        return rc;
    }

    unsigned char *dst_bytes = (unsigned char *)dst;
    const unsigned char *src_bytes = (const unsigned char *)tmp;
    for (int i = 0; i < nitems; i++) {
        if (mask && !mask[i]) {
            continue;
        }
        unsigned char *slot = dst_bytes + (size_t)i * dst_item_size;
        memcpy(slot, src_bytes + (scalar_result ? 0 : (size_t)i * item_size), item_size);
        if (dst_item_size > item_size) {
            memset(slot + item_size, 0, dst_item_size - item_size);
        }
    }

    free(tmp);
    return ME_EVAL_SUCCESS;
}

static int dsl_eval_condition_masked(dsl_eval_ctx *ctx, const me_dsl_compiled_expr *cond,
                                     const uint8_t *input_mask, uint8_t *true_mask,
                                     bool *is_reduction, bool *scalar_true) {
    if (!ctx || !cond || !cond->expr || !is_reduction || !scalar_true) {
        return ME_EVAL_ERR_INVALID_ARG;
    }

    *is_reduction = is_reduction_node(cond->expr);
    *scalar_true = false;

    me_dtype cond_dtype = me_get_dtype(cond->expr);
    size_t cond_size = dtype_size(cond_dtype);
    if (is_string_dtype(cond_dtype)) {
        cond_size = cond->expr->itemsize;
    }
    if (cond_size == 0) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    int cond_nitems = *is_reduction ? 1 : ctx->nitems;
    if (cond_nitems <= 0) {
        if (true_mask && !*is_reduction && ctx->nitems > 0) {
            memset(true_mask, 0, (size_t)ctx->nitems);
        }
        return ME_EVAL_SUCCESS;
    }

    if (!*is_reduction && cond_dtype == ME_BOOL && cond_size == 1 &&
        dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
        if (!true_mask) {
            return ME_EVAL_ERR_INVALID_ARG;
        }
        memset(true_mask, 0, (size_t)ctx->nitems);
        return dsl_eval_expr_masked_copy(ctx, cond, true_mask, input_mask, ctx->nitems, 0, true);
    }

    uint64_t cond_stack[512];
    size_t cond_bytes = (size_t)cond_nitems * cond_size;
    void *cond_buf = (cond_bytes <= sizeof(cond_stack)) ? (void *)cond_stack : malloc(cond_bytes);
    if (!cond_buf) {
        return ME_EVAL_ERR_OOM;
    }
    int rc;
    if (dsl_menudet_typed_profile(ctx->program->semantic_profile)) {
        memset(cond_buf, 0, cond_bytes);
        if (*is_reduction) {
            rc = dsl_menudet_eval_expr(cond->expr, (const void *const *)ctx->var_buffers,
                                        ctx->program->vars.count, (const uint8_t *const *)ctx->initialized, 0, ctx->nitems, input_mask, cond_buf);
        }
        else rc = dsl_eval_expr_masked_copy(ctx, cond, cond_buf, input_mask, ctx->nitems, 0, true);
    }
    else rc = dsl_eval_expr_nitems(ctx, cond, cond_buf, ctx->nitems);
    if (rc != ME_EVAL_SUCCESS) {
        if (cond_buf != (void *)cond_stack) free(cond_buf);
        return rc;
    }

    if (*is_reduction) {
        *scalar_true = dsl_any_nonzero(cond_buf, cond_dtype, cond_nitems);
    }
    else {
        if (!true_mask) {
            if (cond_buf != (void *)cond_stack) free(cond_buf);
            return ME_EVAL_ERR_INVALID_ARG;
        }
        for (int i = 0; i < ctx->nitems; i++) {
            bool active = !input_mask || input_mask[i];
            true_mask[i] = (uint8_t)(active &&
                                     dsl_value_nonzero_at(cond_buf, cond_dtype, cond_size, i));
        }
    }

    if (cond_buf != (void *)cond_stack) free(cond_buf);
    return ME_EVAL_SUCCESS;
}

static int dsl_eval_element_conditional_branch(dsl_eval_ctx *ctx,
                                               const me_dsl_compiled_expr *cond,
                                               const me_dsl_compiled_block *branch_block,
                                               uint8_t *remaining_mask,
                                               uint8_t *break_mask,
                                               uint8_t *continue_mask,
                                               uint8_t *return_mask) {
    if (!ctx || !cond || !branch_block || !remaining_mask ||
        !break_mask || !continue_mask || !return_mask) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (!dsl_mask_any(remaining_mask, ctx->nitems)) {
        return ME_EVAL_SUCCESS;
    }

    uint8_t cond_stack[1024];
    uint8_t branch_stack[1024];
    uint8_t *cond_mask = (ctx->nitems <= 1024) ? cond_stack : calloc((size_t)ctx->nitems, sizeof(*cond_mask));
    if (!cond_mask) {
        return ME_EVAL_ERR_OOM;
    }
    if (cond_mask == cond_stack) {
        memset(cond_mask, 0, (size_t)ctx->nitems);
    }
    bool cond_is_reduction = false;
    bool cond_scalar_true = false;
    int rc = dsl_eval_condition_masked(ctx, cond, remaining_mask, cond_mask,
                                       &cond_is_reduction, &cond_scalar_true);
    if (rc != ME_EVAL_SUCCESS) {
        if (cond_mask != cond_stack) free(cond_mask);
        return rc;
    }

    if (cond_is_reduction) {
        if (cond_scalar_true) {
            uint8_t *branch_run = (ctx->nitems <= 1024) ? branch_stack : malloc((size_t)ctx->nitems);
            if (!branch_run) {
                if (cond_mask != cond_stack) free(cond_mask);
                return ME_EVAL_ERR_OOM;
            }
            memcpy(branch_run, remaining_mask, (size_t)ctx->nitems);
            memset(remaining_mask, 0, (size_t)ctx->nitems);
            rc = dsl_eval_block_element_loop(ctx, branch_block, branch_run,
                                             break_mask, continue_mask, return_mask);
            if (branch_run != branch_stack) free(branch_run);
        }
        if (cond_mask != cond_stack) free(cond_mask);
        return rc;
    }

    if (!dsl_mask_any(cond_mask, ctx->nitems)) {
        if (cond_mask != cond_stack) free(cond_mask);
        return ME_EVAL_SUCCESS;
    }

    uint8_t *branch_run = (ctx->nitems <= 1024) ? branch_stack : malloc((size_t)ctx->nitems);
    if (!branch_run) {
        if (cond_mask != cond_stack) free(cond_mask);
        return ME_EVAL_ERR_OOM;
    }
    memcpy(branch_run, cond_mask, (size_t)ctx->nitems);
    for (int i = 0; i < ctx->nitems; i++) {
        if (cond_mask[i]) {
            remaining_mask[i] = 0;
        }
    }
    rc = dsl_eval_block_element_loop(ctx, branch_block, branch_run,
                                     break_mask, continue_mask, return_mask);
    if (branch_run != branch_stack) free(branch_run);
    if (cond_mask != cond_stack) free(cond_mask);
    return rc;
}

static void dsl_format_value(char *buf, size_t cap, me_dtype dtype, const void *data) {
    if (!buf || cap == 0 || !data) {
        return;
    }
    switch (dtype) {
    case ME_BOOL:
        snprintf(buf, cap, "%s", (*(const bool *)data) ? "true" : "false");
        break;
    case ME_INT8:
        snprintf(buf, cap, "%lld", (long long)*(const int8_t *)data);
        break;
    case ME_INT16:
        snprintf(buf, cap, "%lld", (long long)*(const int16_t *)data);
        break;
    case ME_INT32:
        snprintf(buf, cap, "%lld", (long long)*(const int32_t *)data);
        break;
    case ME_INT64:
        snprintf(buf, cap, "%lld", (long long)*(const int64_t *)data);
        break;
    case ME_UINT8:
        snprintf(buf, cap, "%llu", (unsigned long long)*(const uint8_t *)data);
        break;
    case ME_UINT16:
        snprintf(buf, cap, "%llu", (unsigned long long)*(const uint16_t *)data);
        break;
    case ME_UINT32:
        snprintf(buf, cap, "%llu", (unsigned long long)*(const uint32_t *)data);
        break;
    case ME_UINT64:
        snprintf(buf, cap, "%llu", (unsigned long long)*(const uint64_t *)data);
        break;
    case ME_FLOAT32:
        snprintf(buf, cap, "%.9g", (double)*(const float *)data);
        break;
    case ME_FLOAT64:
        snprintf(buf, cap, "%.17g", *(const double *)data);
        break;
    case ME_COMPLEX64: {
        float _Complex v = *(const float _Complex *)data;
        snprintf(buf, cap, "%.9g%+.9gj", (double)me_crealf(v), (double)me_cimagf(v));
        break;
    }
    case ME_COMPLEX128: {
        double _Complex v = *(const double _Complex *)data;
        snprintf(buf, cap, "%.17g%+.17gj", me_creal(v), me_cimag(v));
        break;
    }
    default:
        snprintf(buf, cap, "<unsupported>");
        break;
    }
}

static void dsl_print_formatted(const char *fmt, char **arg_strs, int nargs) {
    int arg_idx = 0;
    for (size_t i = 0; fmt && fmt[i] != '\0'; i++) {
        if (fmt[i] == '{') {
            if (fmt[i + 1] == '{') {
                fputc('{', stdout);
                i++;
                continue;
            }
            if (fmt[i + 1] == '}') {
                if (arg_idx < nargs) {
                    fputs(arg_strs[arg_idx], stdout);
                }
                arg_idx++;
                i++;
                continue;
            }
        }
        if (fmt[i] == '}' && fmt[i + 1] == '}') {
            fputc('}', stdout);
            i++;
            continue;
        }
        fputc(fmt[i], stdout);
    }
    fputc('\n', stdout);
    fflush(stdout);
}

static int dsl_eval_block_element_loop(dsl_eval_ctx *ctx, const me_dsl_compiled_block *block,
                                       uint8_t *run_mask, uint8_t *break_mask,
                                       uint8_t *continue_mask, uint8_t *return_mask) {
    if (!ctx || !block || !run_mask || !break_mask || !continue_mask || !return_mask) {
        return ME_EVAL_ERR_INVALID_ARG;
    }

    for (int i = 0; i < block->nstmts; i++) {
        dsl_mask_remove_flow(run_mask, break_mask, continue_mask, return_mask, ctx->nitems);
        if (!dsl_mask_any(run_mask, ctx->nitems)) {
            break;
        }

        me_dsl_compiled_stmt *stmt = block->stmts[i];
        if (!stmt) {
            continue;
        }

        switch (stmt->kind) {
        case ME_DSL_STMT_ASSIGN: {
            int slot = stmt->as.assign.local_slot;
            if (ctx->empty_group && !dsl_compiled_expr_uniform(stmt->as.assign.value.expr, ctx->program->vars.uniform, ctx->program->vars.count)) break;
            void *out = ctx->local_buffers[slot];
            int rc = dsl_eval_expr_masked_copy(ctx, &stmt->as.assign.value, out,
                                               run_mask, ctx->nitems,
                                               dsl_var_item_size(ctx->program,
                                                                  ctx->program->local_var_indices[slot]),
                                               stmt->as.assign.active_only);
            if (rc != ME_EVAL_SUCCESS) {
                return rc;
            }
            if (ctx->initialized) {
                uint8_t *defined = ctx->initialized[ctx->program->local_var_indices[slot]];
                for (int j = 0; j < ctx->nitems; j++) if (run_mask[j]) defined[j] = 1;
            }
            break;
        }
        case ME_DSL_STMT_EXPR: {
            if (ctx->scalar_output) {
                size_t size = me_get_itemsize(stmt->as.expr_stmt.expr.expr);
                void *scratch = malloc((size_t)ctx->nitems * size);
                if (!scratch) return ME_EVAL_ERR_OOM;
                int rc = dsl_eval_expr_masked_copy(ctx, &stmt->as.expr_stmt.expr, scratch, run_mask, ctx->nitems, size, true);
                free(scratch);
                if (rc) return rc;
                break;
            }
            int rc = dsl_eval_expr_masked_copy(ctx, &stmt->as.expr_stmt.expr,
                                               ctx->output_block, run_mask, ctx->nitems,
                                               ctx->program->output_itemsize, false);
            if (rc != ME_EVAL_SUCCESS) {
                return rc;
            }
            break;
        }
        case ME_DSL_STMT_RETURN: {
            int rc;
            if (ctx->scalar_output) {
                int lane = 0;
                while (lane < ctx->nitems && !run_mask[lane]) lane++;
                rc = dsl_menudet_eval_expr(stmt->as.return_stmt.expr.expr,
                    (const void *const *)ctx->var_buffers, ctx->program->vars.count,
                    (const uint8_t *const *)ctx->initialized, lane, ctx->group_nitems,
                    ctx->empty_group ? ctx->valid_mask : run_mask, ctx->output_block);
            }
            else rc = dsl_eval_expr_masked_copy(ctx, &stmt->as.return_stmt.expr,
                                               ctx->output_block, run_mask, ctx->nitems,
                                               ctx->program->output_itemsize, false);
            if (rc != ME_EVAL_SUCCESS) {
                return rc;
            }
            for (int j = 0; j < ctx->nitems; j++) {
                if (run_mask[j]) {
                    return_mask[j] = 1;
                    run_mask[j] = 0;
                }
            }
            break;
        }
        case ME_DSL_STMT_PRINT: {
            if (!dsl_mask_any(run_mask, ctx->nitems)) {
                break;
            }
            int nargs = stmt->as.print_stmt.nargs;
            char **arg_strs = NULL;
            void **arg_bufs = NULL;
            if (nargs > 0) {
                arg_strs = calloc((size_t)nargs, sizeof(*arg_strs));
                arg_bufs = calloc((size_t)nargs, sizeof(*arg_bufs));
                if (!arg_strs || !arg_bufs) {
                    free(arg_strs);
                    free(arg_bufs);
                    return ME_EVAL_ERR_OOM;
                }
            }
            for (int j = 0; j < nargs; j++) {
                me_dsl_compiled_expr *arg = &stmt->as.print_stmt.args[j];
                me_dtype dtype = me_get_dtype(arg->expr);
                size_t size = dtype_size(dtype);
                if (size == 0) {
                    size = sizeof(double);
                }
                arg_bufs[j] = calloc(1, size);
                if (!arg_bufs[j]) {
                    for (int k = 0; k < j; k++) {
                        free(arg_bufs[k]);
                        free(arg_strs[k]);
                    }
                    free(arg_bufs);
                    free(arg_strs);
                    return ME_EVAL_ERR_OOM;
                }
                int rc = dsl_eval_expr_nitems(ctx, arg, arg_bufs[j], 1);
                if (rc != ME_EVAL_SUCCESS) {
                    for (int k = 0; k <= j; k++) {
                        free(arg_bufs[k]);
                        free(arg_strs[k]);
                    }
                    free(arg_bufs);
                    free(arg_strs);
                    return rc;
                }
                arg_strs[j] = calloc(1, 64);
                if (!arg_strs[j]) {
                    for (int k = 0; k <= j; k++) {
                        free(arg_bufs[k]);
                        free(arg_strs[k]);
                    }
                    free(arg_bufs);
                    free(arg_strs);
                    return ME_EVAL_ERR_OOM;
                }
                dsl_format_value(arg_strs[j], 64, dtype, arg_bufs[j]);
            }
            dsl_print_formatted(stmt->as.print_stmt.format, arg_strs, nargs);
            for (int j = 0; j < nargs; j++) {
                free(arg_bufs[j]);
                free(arg_strs[j]);
            }
            free(arg_bufs);
            free(arg_strs);
            break;
        }
        case ME_DSL_STMT_IF: {
            if (ctx->empty_group) break; /* No lanes participate in control-flow bodies. */
            uint8_t rem_stack[1024];
            uint8_t else_stack[1024];
            uint8_t *remaining = (ctx->nitems <= 1024) ? rem_stack : malloc((size_t)ctx->nitems);
            if (!remaining) {
                return ME_EVAL_ERR_OOM;
            }
            memcpy(remaining, run_mask, (size_t)ctx->nitems);

            int rc = dsl_eval_element_conditional_branch(ctx, &stmt->as.if_stmt.cond,
                                                         &stmt->as.if_stmt.then_block,
                                                         remaining, break_mask,
                                                         continue_mask, return_mask);
            if (rc != ME_EVAL_SUCCESS) {
                if (remaining != rem_stack) free(remaining);
                return rc;
            }

            for (int j = 0; j < stmt->as.if_stmt.n_elifs; j++) {
                if (!dsl_mask_any(remaining, ctx->nitems)) {
                    break;
                }
                me_dsl_compiled_if_branch *branch = &stmt->as.if_stmt.elif_branches[j];
                rc = dsl_eval_element_conditional_branch(ctx, &branch->cond, &branch->block,
                                                         remaining, break_mask,
                                                         continue_mask, return_mask);
                if (rc != ME_EVAL_SUCCESS) {
                    if (remaining != rem_stack) free(remaining);
                    return rc;
                }
            }

            if (stmt->as.if_stmt.has_else && dsl_mask_any(remaining, ctx->nitems)) {
                uint8_t *else_run = (ctx->nitems <= 1024) ? else_stack : malloc((size_t)ctx->nitems);
                if (!else_run) {
                    if (remaining != rem_stack) free(remaining);
                    return ME_EVAL_ERR_OOM;
                }
                memcpy(else_run, remaining, (size_t)ctx->nitems);
                rc = dsl_eval_block_element_loop(ctx, &stmt->as.if_stmt.else_block,
                                                 else_run, break_mask,
                                                 continue_mask, return_mask);
                if (else_run != else_stack) free(else_run);
                if (rc != ME_EVAL_SUCCESS) {
                    if (remaining != rem_stack) free(remaining);
                    return rc;
                }
            }

            if (remaining != rem_stack) free(remaining);
            dsl_mask_remove_flow(run_mask, break_mask, continue_mask, return_mask, ctx->nitems);
            break;
        }
        case ME_DSL_STMT_FOR: {
            if (ctx->empty_group) break;
            int rc = dsl_eval_for_element_loop(ctx, stmt, run_mask, return_mask);
            if (rc != ME_EVAL_SUCCESS) {
                return rc;
            }
            break;
        }
        case ME_DSL_STMT_WHILE: {
            if (ctx->empty_group) break;
            int rc = dsl_eval_while_element_loop(ctx, stmt, run_mask, return_mask);
            if (rc != ME_EVAL_SUCCESS) {
                return rc;
            }
            break;
        }
        case ME_DSL_STMT_BREAK:
        case ME_DSL_STMT_CONTINUE: {
            bool cond_is_reduction = false;
            bool cond_scalar_true = false;
            uint8_t *trigger_mask = calloc((size_t)ctx->nitems, sizeof(*trigger_mask));
            if (!trigger_mask) {
                return ME_EVAL_ERR_OOM;
            }

            int rc = ME_EVAL_SUCCESS;
            if (stmt->as.flow.cond.expr) {
                rc = dsl_eval_condition_masked(ctx, &stmt->as.flow.cond, run_mask,
                                               trigger_mask, &cond_is_reduction,
                                               &cond_scalar_true);
                if (rc != ME_EVAL_SUCCESS) {
                    free(trigger_mask);
                    return rc;
                }
                if (cond_is_reduction) {
                    memset(trigger_mask, 0, (size_t)ctx->nitems);
                    if (cond_scalar_true) {
                        memcpy(trigger_mask, run_mask, (size_t)ctx->nitems);
                    }
                }
            }
            else {
                memcpy(trigger_mask, run_mask, (size_t)ctx->nitems);
            }

            for (int j = 0; j < ctx->nitems; j++) {
                if (!trigger_mask[j]) {
                    continue;
                }
                run_mask[j] = 0;
                if (stmt->kind == ME_DSL_STMT_BREAK) {
                    break_mask[j] = 1;
                }
                else {
                    continue_mask[j] = 1;
                }
            }
            free(trigger_mask);
            break;
        }
        }
    }

    return ME_EVAL_SUCCESS;
}

static int dsl_eval_while_element_loop(dsl_eval_ctx *ctx, const me_dsl_compiled_stmt *stmt,
                                       const uint8_t *input_mask, uint8_t *return_mask) {
    if (!ctx || !stmt || stmt->kind != ME_DSL_STMT_WHILE) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (!stmt->as.while_loop.cond.expr) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (ctx->nitems <= 0) {
        return ME_EVAL_SUCCESS;
    }

    uint8_t *active_mask = malloc((size_t)ctx->nitems);
    if (!active_mask) {
        return ME_EVAL_ERR_OOM;
    }
    if (input_mask) {
        memcpy(active_mask, input_mask, (size_t)ctx->nitems);
    }
    else {
        memset(active_mask, 1, (size_t)ctx->nitems);
    }
    dsl_mask_remove_flow(active_mask, NULL, NULL, return_mask, ctx->nitems);
    if (!dsl_mask_any(active_mask, ctx->nitems)) {
        free(active_mask);
        return ME_EVAL_SUCCESS;
    }

    int64_t max_iters = dsl_while_max_iters();
    int64_t iter_count = 0;

    int rc = ME_EVAL_SUCCESS;
    for (;;) {
        if (stmt->as.while_loop.condition_nstmts && dsl_mask_any(active_mask, ctx->nitems)) {
            /* Lowered condition statements belong to condition evaluation,
             * not to the body iteration count (especially at the cap). */
            uint8_t *prefix_run = malloc((size_t)ctx->nitems);
            uint8_t *prefix_break = calloc((size_t)ctx->nitems, 1);
            uint8_t *prefix_continue = calloc((size_t)ctx->nitems, 1);
            if (!prefix_run || !prefix_break || !prefix_continue) {
                free(prefix_run);
                free(prefix_break);
                free(prefix_continue);
                free(active_mask);
                return ME_EVAL_ERR_OOM;
            }
            memcpy(prefix_run, active_mask, (size_t)ctx->nitems);
            me_dsl_compiled_block prefix = stmt->as.while_loop.body;
            prefix.nstmts = stmt->as.while_loop.condition_nstmts;
            rc = dsl_eval_block_element_loop(ctx, &prefix, prefix_run,
                                             prefix_break, prefix_continue, return_mask);
            for (int i = 0; i < ctx->nitems; i++) {
                if (prefix_break[i] || return_mask[i]) {
                    active_mask[i] = 0;
                }
            }
            free(prefix_run);
            free(prefix_break);
            free(prefix_continue);
            if (rc != ME_EVAL_SUCCESS) {
                free(active_mask);
                return rc;
            }
        }
        if (!dsl_mask_any(active_mask, ctx->nitems)) {
            break;
        }

        uint8_t *cond_mask = calloc((size_t)ctx->nitems, sizeof(*cond_mask));
        if (!cond_mask) {
            free(active_mask);
            return ME_EVAL_ERR_OOM;
        }
        bool cond_is_reduction = false;
        bool cond_scalar_true = false;
        rc = dsl_eval_condition_masked(ctx, &stmt->as.while_loop.cond, active_mask,
                                       cond_mask, &cond_is_reduction, &cond_scalar_true);
        if (rc != ME_EVAL_SUCCESS) {
            free(cond_mask);
            free(active_mask);
            return rc;
        }

        if (cond_is_reduction && !cond_scalar_true) {
            free(cond_mask);
            break;
        }
        if (!cond_is_reduction && !dsl_mask_any(cond_mask, ctx->nitems)) {
            free(cond_mask);
            break;
        }
        if (max_iters > 0 && iter_count >= max_iters) {
            dsl_tracef("while iteration cap hit at %d:%d after %lld iterations (limit=%lld)",
                       stmt->line, stmt->column,
                       (long long)iter_count, (long long)max_iters);
            free(cond_mask);
            free(active_mask);
            return ME_EVAL_ERR_INVALID_ARG;
        }
        iter_count++;

        uint8_t *run_mask = malloc((size_t)ctx->nitems);
        uint8_t *break_mask = calloc((size_t)ctx->nitems, sizeof(*break_mask));
        uint8_t *continue_mask = calloc((size_t)ctx->nitems, sizeof(*continue_mask));
        if (!run_mask || !break_mask || !continue_mask) {
            free(run_mask);
            free(break_mask);
            free(continue_mask);
            free(cond_mask);
            free(active_mask);
            return ME_EVAL_ERR_OOM;
        }

        if (cond_is_reduction) {
            memcpy(run_mask, active_mask, (size_t)ctx->nitems);
        }
        else {
            memcpy(run_mask, cond_mask, (size_t)ctx->nitems);
            for (int i = 0; i < ctx->nitems; i++) {
                if (!cond_mask[i]) {
                    active_mask[i] = 0;
                }
            }
        }

        me_dsl_compiled_block body = stmt->as.while_loop.body;
        if (stmt->as.while_loop.condition_nstmts) {
            body.stmts += stmt->as.while_loop.condition_nstmts;
            body.nstmts -= stmt->as.while_loop.condition_nstmts;
        }
        rc = dsl_eval_block_element_loop(ctx, &body, run_mask,
                                         break_mask, continue_mask, return_mask);
        free(run_mask);
        free(cond_mask);
        if (rc != ME_EVAL_SUCCESS) {
            free(break_mask);
            free(continue_mask);
            free(active_mask);
            return rc;
        }

        for (int i = 0; i < ctx->nitems; i++) {
            if (break_mask[i] || return_mask[i]) {
                active_mask[i] = 0;
            }
        }

        free(break_mask);
        free(continue_mask);
    }

    free(active_mask);
    return ME_EVAL_SUCCESS;
}

static int dsl_eval_for_element_loop(dsl_eval_ctx *ctx, const me_dsl_compiled_stmt *stmt,
                                     const uint8_t *input_mask, uint8_t *return_mask) {
    if (!ctx || !stmt || stmt->kind != ME_DSL_STMT_FOR) {
        return ME_EVAL_ERR_INVALID_ARG;
    }

    const me_dsl_compiled_expr *start_expr = &stmt->as.for_loop.start;
    const me_dsl_compiled_expr *stop_expr = &stmt->as.for_loop.stop;
    const me_dsl_compiled_expr *step_expr = &stmt->as.for_loop.step;
    if (!start_expr->expr || !stop_expr->expr || !step_expr->expr) {
        return ME_EVAL_ERR_INVALID_ARG;
    }

    if (ctx->nitems <= 0) {
        return ME_EVAL_SUCCESS;
    }

    uint8_t *active_mask = malloc((size_t)ctx->nitems);
    if (!active_mask) {
        return ME_EVAL_ERR_OOM;
    }

    if (input_mask) {
        memcpy(active_mask, input_mask, (size_t)ctx->nitems);
    }
    else {
        memset(active_mask, 1, (size_t)ctx->nitems);
    }
    dsl_mask_remove_flow(active_mask, NULL, NULL, return_mask, ctx->nitems);

    if (!dsl_mask_any(active_mask, ctx->nitems)) {
        free(active_mask);
        return ME_EVAL_SUCCESS;
    }

    int rc = ME_EVAL_SUCCESS;
    me_dtype start_dtype = me_get_dtype(start_expr->expr);
    me_dtype stop_dtype = me_get_dtype(stop_expr->expr);
    me_dtype step_dtype = me_get_dtype(step_expr->expr);
    size_t start_size = dtype_size(start_dtype);
    size_t stop_size = dtype_size(stop_dtype);
    size_t step_size = dtype_size(step_dtype);
    if (start_size == 0 || stop_size == 0 || step_size == 0) {
        free(active_mask);
        return ME_EVAL_ERR_INVALID_ARG;
    }

    int slot = stmt->as.for_loop.loop_var_slot;
    int loop_var_index = ctx->program->local_var_indices[slot];
    int64_t *loop_buf = (int64_t *)ctx->local_buffers[slot];

    bool uniform_bounds = !contains_reduction(start_expr->expr) &&
                          !contains_reduction(stop_expr->expr) &&
                          !contains_reduction(step_expr->expr);
    const me_dsl_compiled_expr *bound_exprs[3] = {start_expr, stop_expr, step_expr};
    for (int b = 0; b < 3 && uniform_bounds; b++) {
        for (int k = 0; k < bound_exprs[b]->n_vars; k++) {
            int v = bound_exprs[b]->var_indices[k];
            if (v < 0 || v >= ctx->program->vars.count ||
                (ctx->program->local_slots && ctx->program->local_slots[v] >= 0) ||
                !ctx->program->vars.uniform || !ctx->program->vars.uniform[v]) {
                uniform_bounds = false;
                break;
            }
        }
    }

    void *start_buf = malloc(start_size);
    void *stop_buf = malloc(stop_size);
    void *step_buf = malloc(step_size);
    int64_t *iter_vals = uniform_bounds ? NULL : malloc((size_t)ctx->nitems * sizeof(*iter_vals));
    int64_t *stop_vals = uniform_bounds ? NULL : malloc((size_t)ctx->nitems * sizeof(*stop_vals));
    int64_t *step_vals = uniform_bounds ? NULL : malloc((size_t)ctx->nitems * sizeof(*step_vals));
    uint8_t *run_mask = malloc((size_t)ctx->nitems);
    uint8_t *break_mask = malloc((size_t)ctx->nitems);
    uint8_t *continue_mask = malloc((size_t)ctx->nitems);
    if (!start_buf || !stop_buf || !step_buf || !run_mask || !break_mask || !continue_mask ||
        (!uniform_bounds && (!iter_vals || !stop_vals || !step_vals))) {
        rc = ME_EVAL_ERR_OOM;
        goto cleanup;
    }

    int64_t uniform_iter = 0;
    int64_t uniform_stop = 0;
    int64_t uniform_step = 0;
    if (uniform_bounds) {
        int first_active = 0;
        while (first_active < ctx->nitems && !active_mask[first_active]) {
            first_active++;
        }
        rc = dsl_eval_expr_item(ctx, start_expr, first_active, start_buf);
        if (rc != ME_EVAL_SUCCESS) goto cleanup;
        rc = dsl_eval_expr_item(ctx, stop_expr, first_active, stop_buf);
        if (rc != ME_EVAL_SUCCESS) goto cleanup;
        rc = dsl_eval_expr_item(ctx, step_expr, first_active, step_buf);
        if (rc != ME_EVAL_SUCCESS) goto cleanup;
        if (!dsl_read_int64(start_buf, start_dtype, &uniform_iter) ||
            !dsl_read_int64(stop_buf, stop_dtype, &uniform_stop) ||
            !dsl_read_int64(step_buf, step_dtype, &uniform_step) ||
            uniform_step == 0) {
            rc = ME_EVAL_ERR_INVALID_ARG;
            goto cleanup;
        }
        if ((uniform_step > 0 && uniform_iter >= uniform_stop) ||
            (uniform_step < 0 && uniform_iter <= uniform_stop)) {
            rc = ME_EVAL_SUCCESS;
            goto cleanup;
        }
    }
    else {
        for (int i = 0; i < ctx->nitems; i++) {
            if (!active_mask[i]) {
                continue;
            }
            int64_t start_val = 0;
            int64_t stop_val = 0;
            int64_t step_val = 0;
            rc = dsl_eval_expr_item(ctx, start_expr, i, start_buf);
            if (rc != ME_EVAL_SUCCESS) {
                goto cleanup;
            }
            rc = dsl_eval_expr_item(ctx, stop_expr, i, stop_buf);
            if (rc != ME_EVAL_SUCCESS) {
                goto cleanup;
            }
            rc = dsl_eval_expr_item(ctx, step_expr, i, step_buf);
            if (rc != ME_EVAL_SUCCESS) {
                goto cleanup;
            }
            if (!dsl_read_int64(start_buf, start_dtype, &start_val) ||
                !dsl_read_int64(stop_buf, stop_dtype, &stop_val) ||
                !dsl_read_int64(step_buf, step_dtype, &step_val)) {
                rc = ME_EVAL_ERR_INVALID_ARG;
                goto cleanup;
            }
            if (step_val == 0) {
                rc = ME_EVAL_ERR_INVALID_ARG;
                goto cleanup;
            }
            iter_vals[i] = start_val;
            stop_vals[i] = stop_val;
            step_vals[i] = step_val;
            if ((step_val > 0 && start_val >= stop_val) ||
                (step_val < 0 && start_val <= stop_val)) {
                active_mask[i] = 0;
            }
        }
    }

    bool body_reads_loop_var = false;
    if (uniform_bounds && stmt->as.for_loop.body.nstmts == 1 &&
        stmt->as.for_loop.body.stmts[0] &&
        stmt->as.for_loop.body.stmts[0]->kind == ME_DSL_STMT_ASSIGN) {
        const me_dsl_compiled_stmt *only = stmt->as.for_loop.body.stmts[0];
        body_reads_loop_var = (only->as.assign.local_slot == slot);
        for (int k = 0; k < only->as.assign.value.n_vars && !body_reads_loop_var; k++) {
            if (only->as.assign.value.var_indices[k] == loop_var_index) {
                body_reads_loop_var = true;
            }
        }
    }
    else {
        body_reads_loop_var = true;
    }

    bool initialized_marked = false;
    bool typed_profile = dsl_menudet_typed_profile(ctx->program->semantic_profile);

    while (dsl_mask_any(active_mask, ctx->nitems)) {
        if (!initialized_marked && ctx->initialized) {
            uint8_t *init_lanes = ctx->initialized[loop_var_index];
            for (int i = 0; i < ctx->nitems; i++) {
                if (active_mask[i]) init_lanes[i] = 1;
            }
            initialized_marked = true;
        }
        if (body_reads_loop_var) {
            for (int i = 0; i < ctx->nitems; i++) {
                /* A lane that exhausted its range or broke retains its last local
                 * value. Do not let other lanes' iterations overwrite it. */
                if (!active_mask[i] && typed_profile) continue;
                int64_t val = uniform_bounds ? uniform_iter : iter_vals[i];
                loop_buf[i] = active_mask[i] ? val : 0;
            }
        }

        memcpy(run_mask, active_mask, (size_t)ctx->nitems);
        memset(break_mask, 0, (size_t)ctx->nitems);
        memset(continue_mask, 0, (size_t)ctx->nitems);

        rc = dsl_eval_block_element_loop(ctx, &stmt->as.for_loop.body, run_mask,
                                         break_mask, continue_mask, return_mask);
        if (rc != ME_EVAL_SUCCESS) {
            goto cleanup;
        }

        if (uniform_bounds) {
            bool range_done = (uniform_step > 0) ?
                (uniform_iter > INT64_MAX - uniform_step || uniform_iter + uniform_step >= uniform_stop) :
                (uniform_iter < INT64_MIN - uniform_step || uniform_iter + uniform_step <= uniform_stop);
            for (int i = 0; i < ctx->nitems; i++) {
                if (!active_mask[i]) {
                    if (!body_reads_loop_var && !typed_profile) loop_buf[i] = 0;
                    continue;
                }
                if (break_mask[i] || (return_mask && return_mask[i]) || range_done) {
                    if (!body_reads_loop_var) loop_buf[i] = uniform_iter;
                    active_mask[i] = 0;
                }
            }
            if (range_done) {
                break;
            }
            uniform_iter += uniform_step;
        }
        else {
            for (int i = 0; i < ctx->nitems; i++) {
                if (!active_mask[i]) {
                    continue;
                }
                if (break_mask[i] || (return_mask && return_mask[i])) {
                    active_mask[i] = 0;
                    continue;
                }
                int64_t step_val = step_vals[i];
                if (step_val > 0) {
                    if (iter_vals[i] > INT64_MAX - step_val) {
                        active_mask[i] = 0;
                        continue;
                    }
                }
                else {
                    if (iter_vals[i] < INT64_MIN - step_val) {
                        active_mask[i] = 0;
                        continue;
                    }
                }
                iter_vals[i] += step_val;
                if ((step_val > 0 && iter_vals[i] >= stop_vals[i]) ||
                    (step_val < 0 && iter_vals[i] <= stop_vals[i])) {
                    active_mask[i] = 0;
                }
            }
        }
    }

    rc = ME_EVAL_SUCCESS;

cleanup:
    free(start_buf);
    free(stop_buf);
    free(step_buf);
    free(iter_vals);
    free(stop_vals);
    free(step_vals);
    free(run_mask);
    free(break_mask);
    free(continue_mask);
    free(active_mask);
    return rc;
}

/* Recognize an immutable input-free endpoint override in the typed program:
 *     if _flat_idx == last: return stop
 *     return expression
 * The descriptor proves whether this block contains the final logical lane.
 * Evaluate the ordinary return only over its prefix, never speculatively at
 * the overridden lane (which could change errors or IEEE status). The artifact
 * itself stays unchanged, so sliced/persisted/rechunked evaluation is identical.
 * Masks, vector inputs, aliases and more general control flow retain the
 * authoritative statement evaluator. */
static bool dsl_eval_endpoint_return(dsl_eval_ctx *ctx, const me_dsl_compiled_block *block,
                                     int *status) {
    const me_dsl_compiled_program *program=ctx->program;
    const me_dsl_menudet_eval_descriptor *descriptor=ctx->descriptor;
    if (!dsl_menudet_typed_profile(program->semantic_profile) || !descriptor ||
        ctx->valid_mask || ctx->scalar_output || ctx->empty_group || ctx->nitems<=0 ||
        program->n_locals || !program->uses_flat_idx || program->idx_flat_idx<0 ||
        descriptor->ndim<=0 || block!=&program->block || block->nstmts!=2 ||
        (program->output_dtype!=ME_COMPLEX64 && program->output_dtype!=ME_COMPLEX128)) return false;
    const me_dsl_compiled_stmt *guard=block->stmts[0], *tail=block->stmts[1];
    if (guard->kind!=ME_DSL_STMT_IF || tail->kind!=ME_DSL_STMT_RETURN ||
        guard->as.if_stmt.has_else || guard->as.if_stmt.n_elifs ||
        guard->as.if_stmt.then_block.nstmts!=1 ||
        guard->as.if_stmt.then_block.stmts[0]->kind!=ME_DSL_STMT_RETURN) return false;
    const me_expr *condition=guard->as.if_stmt.cond.expr;
    if (!condition || !IS_FUNCTION(condition->type) || ARITY(condition->type)!=2 ||
        comparison_kind(condition->function)!=ME_CMP_EQ) return false;
    const me_expr *index=condition->parameters[0], *last=condition->parameters[1];
    if (!index || !last || TYPE_MASK(index->type)!=ME_VARIABLE ||
        index->bound!=synthetic_var_addresses+program->idx_flat_idx || index->dtype!=ME_INT64 ||
        TYPE_MASK(last->type)!=ME_VARIABLE || last->dtype!=ME_INT64) return false;
    const me_dsl_compiled_expr *endpoint=&guard->as.if_stmt.then_block.stmts[0]->as.return_stmt.expr;
    const me_expr *ordinary=tail->as.return_stmt.expr.expr;
    if (!endpoint->expr || !ordinary || contains_reduction(endpoint->expr) || contains_reduction(ordinary) ||
        endpoint->expr->dtype!=program->output_dtype || ordinary->dtype!=program->output_dtype ||
        !dsl_compiled_expr_uniform(endpoint->expr,program->vars.uniform,program->vars.count)) return false;

    size_t width=program->output_itemsize;
    uintptr_t output=(uintptr_t)ctx->output_block;
    if (!width || (size_t)ctx->nitems>(UINTPTR_MAX-output)/width) return false;
    uintptr_t output_end=output+(size_t)ctx->nitems*width;
    int last_input=-1;
    for (int i=0; i<program->n_inputs; i++) {
        if (!program->vars.uniform || !program->vars.uniform[i] || !ctx->var_buffers[i]) return false;
        uintptr_t input=(uintptr_t)ctx->var_buffers[i];
        size_t input_width=dsl_var_item_size(program,i);
        if (input_width>UINTPTR_MAX-input || (input<output_end && output<input+input_width)) return false;
        if (last->bound==synthetic_var_addresses+i) last_input=i;
    }
    if (last_input<0) return false;
    int64_t domain=1, target;
    bool contains_endpoint=true;
    for (int d=0; d<descriptor->ndim; d++) {
        int64_t size=descriptor->logical_shape[d];
        int64_t remaining=size-descriptor->block_origin[d], extent=descriptor->block_extent[d];
        if (size<=0 || domain>INT64_MAX/size || extent<=0 || extent>remaining) return false;
        domain*=size;
        contains_endpoint &= extent==remaining;
    }
    memcpy(&target,ctx->var_buffers[last_input],sizeof(target));
    if (target!=domain-1) return false;

    int prefix=ctx->nitems-(contains_endpoint ? 1 : 0);
    *status=ME_EVAL_SUCCESS;
    if (contains_endpoint) {
        /* The original conditional return executes before the ordinary return;
         * retain that ordering if the ordinary expression subsequently fails. */
        *status=dsl_eval_expr_item(ctx,endpoint,ctx->nitems-1,
            (unsigned char *)ctx->output_block+(size_t)(ctx->nitems-1)*width);
    }
    if (*status==ME_EVAL_SUCCESS && prefix>0) {
        *status=dsl_menudet_eval_expr_masked(ordinary,(const void *const *)ctx->var_buffers,
            program->vars.count,(const uint8_t *const *)ctx->initialized,prefix,NULL,width,ctx->output_block);
    }
    return true;
}

static int dsl_eval_block(dsl_eval_ctx *ctx, const me_dsl_compiled_block *block,
                          bool *did_break, bool *did_continue, bool *did_return) {
    if (!ctx || !block) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (ctx->nitems <= 0) {
        if (did_break) {
            *did_break = false;
        }
        if (did_continue) {
            *did_continue = false;
        }
        if (did_return) {
            *did_return = true;
        }
        return ME_EVAL_SUCCESS;
    }

    int endpoint_status;
    if (dsl_eval_endpoint_return(ctx,block,&endpoint_status)) {
        if (did_break) *did_break=false;
        if (did_continue) *did_continue=false;
        if (did_return) *did_return=endpoint_status==ME_EVAL_SUCCESS;
        return endpoint_status;
    }

    uint8_t run_stack[1024];
    uint8_t break_stack[1024];
    uint8_t cont_stack[1024];
    uint8_t ret_stack[1024];
    uint8_t *run_mask = (ctx->nitems <= 1024) ? run_stack : malloc((size_t)ctx->nitems);
    uint8_t *break_mask = (ctx->nitems <= 1024) ? break_stack : calloc((size_t)ctx->nitems, sizeof(*break_mask));
    uint8_t *continue_mask = (ctx->nitems <= 1024) ? cont_stack : calloc((size_t)ctx->nitems, sizeof(*continue_mask));
    uint8_t *return_mask = (ctx->nitems <= 1024) ? ret_stack : calloc((size_t)ctx->nitems, sizeof(*return_mask));
    if (!run_mask || !break_mask || !continue_mask || !return_mask) {
        if (run_mask != run_stack) free(run_mask);
        if (break_mask != break_stack) free(break_mask);
        if (continue_mask != cont_stack) free(continue_mask);
        if (return_mask != ret_stack) free(return_mask);
        return ME_EVAL_ERR_OOM;
    }
    if (ctx->nitems <= 1024) {
        memset(break_mask, 0, (size_t)ctx->nitems);
        memset(continue_mask, 0, (size_t)ctx->nitems);
        memset(return_mask, 0, (size_t)ctx->nitems);
    }
    if (ctx->valid_mask && !ctx->empty_group) memcpy(run_mask, ctx->valid_mask, (size_t)ctx->nitems);
    else memset(run_mask, 1, (size_t)ctx->nitems);

    int rc = dsl_eval_block_element_loop(ctx, block, run_mask, break_mask, continue_mask, return_mask);
    if (did_break) {
        *did_break = dsl_mask_any(break_mask, ctx->nitems);
    }
    if (did_continue) {
        *did_continue = dsl_mask_any(continue_mask, ctx->nitems);
    }
    if (did_return) {
        *did_return = true;
        for (int i = 0; i < ctx->nitems; i++) {
            if (!return_mask[i] && (!ctx->valid_mask || ctx->empty_group || ctx->valid_mask[i])) {
                *did_return = false;
                break;
            }
        }
    }

    if (run_mask != run_stack) free(run_mask);
    if (break_mask != break_stack) free(break_mask);
    if (continue_mask != cont_stack) free(continue_mask);
    if (return_mask != ret_stack) free(return_mask);
    return rc;
}

static bool dsl_fill_reserved_from_nd_synth_ctx(int nitems,
                                                const int64_t *nd_ctx,
                                                int64_t **idx_outputs,
                                                uint32_t idx_mask,
                                                int64_t *global_output);

#if ME_USE_WASM32_JIT
/* wasm32 runtime JIT lowers int64/uint64 generated C types to 32-bit.
   Marshal 64-bit outputs through temporary 32-bit buffers and widen back. */
static bool dsl_wasm32_prepare_jit_output(const me_dsl_compiled_program *program,
                                          void *output_block, int nitems,
                                          void **jit_output, void **jit_output_tmp) {
    if (!program || !output_block || !jit_output || !jit_output_tmp || nitems < 0) {
        return false;
    }

    *jit_output = output_block;
    *jit_output_tmp = NULL;
    if (nitems == 0) {
        return true;
    }

    switch (program->output_dtype) {
    case ME_INT64: {
        int *tmp = malloc((size_t)nitems * sizeof(*tmp));
        if (!tmp) {
            return false;
        }
        *jit_output = (void *)tmp;
        *jit_output_tmp = (void *)tmp;
        return true;
    }
    case ME_UINT64: {
        unsigned int *tmp = malloc((size_t)nitems * sizeof(*tmp));
        if (!tmp) {
            return false;
        }
        *jit_output = (void *)tmp;
        *jit_output_tmp = (void *)tmp;
        return true;
    }
    default:
        return true;
    }
}

static void dsl_wasm32_finalize_jit_output(const me_dsl_compiled_program *program,
                                           void *output_block, int nitems,
                                           void *jit_output_tmp, bool jit_success) {
    if (!jit_output_tmp) {
        return;
    }

    if (jit_success && program && output_block && nitems > 0) {
        switch (program->output_dtype) {
        case ME_INT64: {
            const int *src = (const int *)jit_output_tmp;
            int64_t *dst = (int64_t *)output_block;
            for (int i = 0; i < nitems; i++) {
                dst[i] = (int64_t)src[i];
            }
            break;
        }
        case ME_UINT64: {
            const unsigned int *src = (const unsigned int *)jit_output_tmp;
            uint64_t *dst = (uint64_t *)output_block;
            for (int i = 0; i < nitems; i++) {
                dst[i] = (uint64_t)src[i];
            }
            break;
        }
        default:
            break;
        }
    }

    free(jit_output_tmp);
}
#endif

/* Single-return programs have no statement-level flow control or local state.
 * Reuse the expression evaluator directly, without allocating statement flow masks. */
static const me_expr *dsl_simple_single_return(const me_dsl_compiled_program *program,
    const me_dsl_menudet_eval_descriptor *descriptor) {
    if (program->semantic_profile != ME_DSL_PROFILE_MENUDET_0_1 ||
        !descriptor || descriptor->nitems <= 0 ||
        descriptor->valid_mask || program->n_locals ||
        program->vars.count != program->n_inputs ||
        program->uses_i_mask || program->uses_n_mask ||
        program->uses_ndim || program->uses_flat_idx ||
        program->block.nstmts != 1 ||
        program->block.stmts[0]->kind != ME_DSL_STMT_RETURN) return NULL;
    const me_expr *expr = program->block.stmts[0]->as.return_stmt.expr.expr;
    if (!expr || expr->dtype < ME_BOOL || expr->dtype > ME_FLOAT64 ||
        expr->dtype != program->output_dtype ||
        me_get_itemsize(expr) != program->output_itemsize) return NULL;
    return expr;
}

static int dsl_eval_program_impl(const me_dsl_compiled_program *program,
                     const void **vars_block, int n_vars,
                     void *output_block, int nitems,
                     const me_eval_params *params,
                     int ndim, const int64_t *shape,
                     int64_t **idx_buffers,
                     const int64_t *global_linear_idx_buffer,
                      const int64_t *nd_synth_ctx_buffer,
                      const me_dsl_menudet_eval_descriptor *descriptor) {
    if (!program || !output_block || nitems < 0) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    if (n_vars != program->n_inputs) {
        return ME_EVAL_ERR_VAR_MISMATCH;
    }
    int group_nitems = nitems;
    bool empty_group = descriptor && program->output_is_scalar &&
                       (nitems == 0 || (descriptor->valid_mask && !dsl_mask_any(descriptor->valid_mask, nitems)));
    if (empty_group && nitems == 0) nitems = 1; /* Scalar dependency storage, not a valid input lane. */

    bool jit_attempted = false;
    /* Empty scalar groups skip statement control flow in the interpreter, and
     * use its initialized dependency storage. Decide fallback before execution,
     * never replay generated code after a semantic error. */
    bool empty_scalar_flow = false;
    if (empty_group) {
        for (int i = 0; i < program->block.nstmts; i++) {
            me_dsl_stmt_kind kind = program->block.stmts[i]->kind;
            empty_scalar_flow |= kind == ME_DSL_STMT_IF || kind == ME_DSL_STMT_FOR ||
                kind == ME_DSL_STMT_WHILE;
        }
    }
    if (program->semantic_profile == ME_DSL_PROFILE_MENUDET_0_1 &&
        dsl_program_has_jit(program) && !empty_scalar_flow && !me_eval_jit_disabled(params)) {
        /* Scalar storage needs one slot even for an empty group, but a compiled
         * reduction must traverse the original group, not that synthetic slot. */
        int jit_nitems = program->output_is_scalar ? group_nitems : nitems;
        if (n_vars && !vars_block) return ME_EVAL_ERR_VAR_MISMATCH;
        if (program->jit_fused_plan) {
            const void *fast_inputs[ME_MAX_VARS + 1];
            for (int i = 0; i < n_vars; i++) {
                if (jit_nitems && !vars_block[i]) return ME_EVAL_ERR_VAR_MISMATCH;
                fast_inputs[i] = vars_block[i];
            }
            const uint8_t *mask = descriptor ? descriptor->valid_mask : NULL;
            fast_inputs[n_vars] = mask;
            bool fallback = false;
            dsl_menudet_fp_state saved;
            int rc = ME_EVAL_ERR_INVALID_ARG;
            if (dsl_menudet_fp_begin(&saved)) {
                rc = dsl_menudet_eval_fused_plan(program, fast_inputs, output_block,
                                                 (int64_t)jit_nitems, mask, params, &fallback);
                if (!dsl_menudet_fp_end(&saved)) rc = ME_EVAL_ERR_INVALID_ARG;
            }
            if (!fallback) {
                if (rc == ME_EVAL_SUCCESS && descriptor && descriptor->actual_backend) {
                    *descriptor->actual_backend = ME_BACKEND_JIT;
                }
                return rc == ME_EVAL_SUCCESS ? ME_EVAL_SUCCESS : ME_EVAL_ERR_INVALID_ARG;
            }
            /* Masked/unsupported dynamic case falls through to interpreter below. */
            goto skip_jit_fused_fallback;
        }
        if (program->jit_simd_fn && !program->output_is_scalar) {
            const void *fast_inputs[ME_MAX_VARS + 1];
            for (int i = 0; i < n_vars; i++) {
                if (jit_nitems && !vars_block[i]) return ME_EVAL_ERR_VAR_MISMATCH;
                fast_inputs[i] = vars_block[i];
            }
            fast_inputs[n_vars] = descriptor ? descriptor->valid_mask : NULL;
            dsl_menudet_fp_state saved;
            int rc = ME_EVAL_ERR_INVALID_ARG;
            if (dsl_menudet_fp_begin(&saved)) {
                if (descriptor && descriptor->actual_backend) {
                    *descriptor->actual_backend = ME_BACKEND_JIT;
                }
                rc = program->jit_simd_fn(fast_inputs, output_block, (int64_t)jit_nitems);
                if (!dsl_menudet_fp_end(&saved)) rc = ME_EVAL_ERR_INVALID_ARG;
            }
            return rc == ME_EVAL_SUCCESS ? ME_EVAL_SUCCESS : ME_EVAL_ERR_INVALID_ARG;
        }
        const void *inputs[ME_MAX_VARS + ME_DSL_MENUDET_JIT_EXTRA];
        for (int i = 0; i < n_vars; i++) {
            if (jit_nitems && !vars_block[i]) return ME_EVAL_ERR_VAR_MISMATCH;
            inputs[i] = vars_block[i];
        }
        inputs[n_vars] = descriptor ? descriptor->valid_mask : NULL;
        inputs[n_vars+ME_DSL_MENUDET_JIT_CMP_OFF] = (const void *)dsl_menudet_float_compare;
        for (int i = 0; i < program->menudet_jit_ncomparisons; i++) {
            inputs[n_vars+ME_DSL_MENUDET_JIT_CMP_OFF+1+i] = program->menudet_jit_comparisons[i];
        }
        inputs[n_vars+ME_DSL_MENUDET_JIT_MATH1_OFF] = (const void *)dsl_menudet_jit_unary_math;
        for (int i = 0; i < program->menudet_jit_nmath; i++) {
            inputs[n_vars+ME_DSL_MENUDET_JIT_MATH1_OFF+1+i] = program->menudet_jit_math[i];
            inputs[n_vars+ME_DSL_MENUDET_JIT_MATH1_FN_OFF+i] = (const void *)program->menudet_jit_math_fn[i];
        }
        inputs[n_vars+ME_DSL_MENUDET_JIT_MATH2_OFF] = (const void *)dsl_menudet_jit_binary_math;
        for (int i = 0; i < program->menudet_jit_nmath2; i++) {
            inputs[n_vars+ME_DSL_MENUDET_JIT_MATH2_OFF+1+i] = program->menudet_jit_math2[i];
            inputs[n_vars+ME_DSL_MENUDET_JIT_MATH2_FN_OFF+i] = (const void *)program->menudet_jit_math2_fn[i];
        }
        for (int i = 0; i < program->menudet_jit_nmath3; i++) {
            inputs[n_vars+ME_DSL_MENUDET_JIT_MATH3_FN_OFF+i] = program->menudet_jit_math3_fn[i];
        }
        inputs[n_vars+ME_DSL_MENUDET_JIT_PRED_OFF] = (const void *)dsl_menudet_jit_predicate;
        for (int i = 0; i < program->menudet_jit_npreds; i++) {
            inputs[n_vars+ME_DSL_MENUDET_JIT_PRED_OFF+1+i] = program->menudet_jit_preds[i];
            inputs[n_vars+ME_DSL_MENUDET_JIT_PRED_FN_OFF+i] = program->menudet_jit_pred_fn[i];
        }
        inputs[n_vars+ME_DSL_MENUDET_JIT_IOP_OFF] = (const void *)dsl_menudet_jit_int_op;
        for (int i = 0; i < program->menudet_jit_niops; i++) {
            inputs[n_vars+ME_DSL_MENUDET_JIT_IOP_OFF+1+i] = program->menudet_jit_iops[i];
        }
        inputs[n_vars+ME_DSL_MENUDET_JIT_CHECKED_OFF] = (const void *)dsl_menudet_jit_checked;
        for (int i = 0; i < program->menudet_jit_nchecked; i++) {
            inputs[n_vars+ME_DSL_MENUDET_JIT_CHECKED_OFF+1+i] = program->menudet_jit_checked[i];
        }
        inputs[n_vars+ME_DSL_MENUDET_JIT_ARITH_OFF] = (const void *)dsl_menudet_batch_arith_table();
        /* ND logical context for reserved index variables. The kernel recomputes
         * each lane's coordinates and validates them, so the interpreter's index
         * buffers are not built on this path. */
        int64_t nd_ctx[1 + 3 * ME_DSL_MAX_NDIM];
        const int64_t *nd_shape = shape;
        const int64_t *nd_origin = descriptor ? descriptor->block_origin : NULL;
        const int64_t *nd_extent = descriptor ? descriptor->block_extent : NULL;
        if (ndim > 0) {
            nd_ctx[0] = ndim;
            for (int d = 0; d < ndim; d++) {
                nd_ctx[1 + d] = nd_shape ? nd_shape[d] : 0;
                nd_ctx[1 + ndim + d] = nd_origin ? nd_origin[d] : 0;
                nd_ctx[1 + 2 * ndim + d] = nd_extent ? nd_extent[d] : 0;
            }
            inputs[n_vars+ME_DSL_MENUDET_JIT_ND_OFF] = nd_ctx;
        }
        else {
            inputs[n_vars+ME_DSL_MENUDET_JIT_ND_OFF] = NULL;
        }
        /* Loop-free blocks cannot observe the cap. Avoid a process-environment
         * lock on every block when many native workers evaluate one kernel. */
        int64_t while_cap = program->has_while ? dsl_while_max_iters() : 0;
        if (while_cap < 0) while_cap = 0;
        inputs[n_vars+ME_DSL_MENUDET_JIT_CAP_OFF] = &while_cap;
        /* Scratch ownership stays in the invocation, so every generated early
         * return/error releases array locals without interpreter replay. */
        void *jit_locals[ME_MAX_VARS] = {0};
        if (program->output_is_scalar && jit_nitems > 0) {
            for (int i = 0; i < program->n_locals; i++) {
                int index = program->local_var_indices[i];
                if (program->vars.uniform[index]) continue;
                size_t size = dtype_size(program->vars.dtypes[index]);
                if (!size || (size_t)jit_nitems > SIZE_MAX / size) {
                    for (int j = 0; j < i; j++) free(jit_locals[j]);
                    return ME_EVAL_ERR_OOM;
                }
                jit_locals[i] = malloc((size_t)jit_nitems * size);
                if (!jit_locals[i]) {
                    for (int j = 0; j < i; j++) free(jit_locals[j]);
                    return ME_EVAL_ERR_OOM;
                }
            }
        }
        inputs[n_vars+ME_DSL_MENUDET_JIT_LOCALS_OFF] = jit_locals;
        dsl_menudet_fp_state saved;
        int rc = ME_EVAL_ERR_INVALID_ARG;
        if (dsl_menudet_fp_begin(&saved)) {
            if (descriptor && descriptor->actual_backend) {
                *descriptor->actual_backend = ME_BACKEND_JIT;
            }
            rc = program->jit_kernel_fn(inputs,output_block,(int64_t)jit_nitems);
            if (!dsl_menudet_fp_end(&saved)) rc = ME_EVAL_ERR_INVALID_ARG;
        }
        for (int i = 0; i < program->n_locals; i++) free(jit_locals[i]);
        return rc == ME_EVAL_SUCCESS || rc == ME_EVAL_ERR_OOM ||
               rc == ME_DSL_MENUDET_ERR_NEG_INT_POW ? rc : ME_EVAL_ERR_INVALID_ARG;
    }
skip_jit_fused_fallback:;
    int64_t current_cap = program->has_while ? dsl_while_max_iters() : 0;
    if (current_cap < 0) current_cap = 0;
    bool jit_cap_matches = !program->jit_ir || !program->jit_ir->has_while ||
        program->jit_ir->while_max_iters == current_cap;
    /* JIT is best-effort for backend failures, not semantic execution errors. */
    if (!dsl_menudet_typed_profile(program->semantic_profile) &&
        jit_cap_matches && !me_eval_jit_disabled(params) &&
        program->jit_kernel_fn &&
        program->jit_nparams >= 0 &&
        program->jit_nparams <= ME_MAX_VARS) {
        const void *jit_inputs_stack[ME_MAX_VARS];
        void *jit_temp_buffers[ME_MAX_VARS];
        int jit_temp_count = 0;
        const void **jit_inputs = (program->jit_nparams > 0) ? jit_inputs_stack : NULL;
        bool can_run_jit_direct = true;
        if (program->jit_nparams > 0) {
            if (!program->jit_param_bindings) {
                can_run_jit_direct = false;
            }
            else {
                for (int i = 0; i < program->jit_nparams; i++) {
                    const me_dsl_jit_param_binding *binding = &program->jit_param_bindings[i];
                    if (binding->kind == ME_DSL_JIT_BIND_USER_INPUT) {
                        int idx = binding->var_index;
                        if (!vars_block || idx < 0 || idx >= n_vars || !vars_block[idx]) {
                            can_run_jit_direct = false;
                            break;
                        }
                        jit_inputs_stack[i] = vars_block[idx];
                    }
                    else if ((program->jit_synth_reserved_non_nd || program->jit_synth_reserved_nd) &&
                             (binding->kind == ME_DSL_JIT_BIND_RESERVED_I ||
                              binding->kind == ME_DSL_JIT_BIND_RESERVED_N ||
                              binding->kind == ME_DSL_JIT_BIND_RESERVED_NDIM ||
                              binding->kind == ME_DSL_JIT_BIND_RESERVED_GLOBAL_LINEAR_IDX)) {
                        jit_inputs_stack[i] = NULL;
                    }
                    else if (binding->kind == ME_DSL_JIT_BIND_SYNTH_ND_CTX &&
                             program->jit_synth_reserved_nd &&
                             nd_synth_ctx_buffer) {
                        jit_inputs_stack[i] = (const void *)nd_synth_ctx_buffer;
                    }
                    else {
                        can_run_jit_direct = false;
                        break;
                    }
#if ME_USE_WASM32_JIT
                    if (jit_inputs_stack[i] &&
                        program->jit_ir &&
                        i < program->jit_ir->nparams &&
                        program->jit_ir->param_dtypes[i] == ME_INT64) {
                        size_t count = (size_t)nitems;
                        if (binding->kind == ME_DSL_JIT_BIND_SYNTH_ND_CTX) {
                            count = (size_t)ME_DSL_JIT_SYNTH_ND_CTX_WORDS;
                        }
                        int *tmp_i32 = malloc(count * sizeof(*tmp_i32));
                        if (!tmp_i32) {
                            can_run_jit_direct = false;
                            break;
                        }
                        const int64_t *src_i64 = (const int64_t *)jit_inputs_stack[i];
                        for (size_t j = 0; j < count; j++) {
                            tmp_i32[j] = (int)src_i64[j];
                        }
                        jit_inputs_stack[i] = (const void *)tmp_i32;
                        jit_temp_buffers[jit_temp_count++] = tmp_i32;
                    }
#endif
                }
            }
        }
        if (can_run_jit_direct) {
            void *jit_output = output_block;
            void *jit_output_tmp = NULL;
#if ME_USE_WASM32_JIT
            if (!dsl_wasm32_prepare_jit_output(program, output_block, nitems,
                                               &jit_output, &jit_output_tmp)) {
                can_run_jit_direct = false;
            }
#endif
            if (can_run_jit_direct) {
                int jit_rc = program->jit_kernel_fn(program->jit_nparams > 0 ? jit_inputs : NULL,
                                                    jit_output, (int64_t)nitems);
                bool jit_success = (jit_rc == 0);
                jit_attempted = true;
#if ME_USE_WASM32_JIT
                dsl_wasm32_finalize_jit_output(program, output_block, nitems,
                                               jit_output_tmp, jit_success);
                jit_output_tmp = NULL;
#endif
                for (int i = 0; i < jit_temp_count; i++) {
                    free(jit_temp_buffers[i]);
                }
                if (jit_success) {
                    return ME_EVAL_SUCCESS;
                }
                if (jit_rc == ME_DSL_JIT_MISSING_RETURN || jit_rc == ME_DSL_JIT_LOOP_CAP) {
                    return ME_EVAL_ERR_INVALID_ARG;
                }
            }
#if ME_USE_WASM32_JIT
            dsl_wasm32_finalize_jit_output(program, output_block, nitems,
                                           jit_output_tmp, false);
#endif
        }
        if (!can_run_jit_direct) {
            for (int i = 0; i < jit_temp_count; i++) {
                free(jit_temp_buffers[i]);
            }
        }
    }

    /* JIT retains precedence. All descriptor/binding validation remains outside
     * this dispatch, and numerical errors are returned, never retried. */
    if (descriptor && descriptor->actual_backend) {
        *descriptor->actual_backend = ME_BACKEND_INTERPRETER;
    }
    const me_expr *single_return = dsl_simple_single_return(program, descriptor);
    if (single_return) {
        if (program->output_is_scalar) {
            return dsl_menudet_eval_expr(single_return, (const void *const *)vars_block,
                n_vars, NULL, 0, group_nitems, NULL, output_block);
        } else {
            return dsl_menudet_eval_expr_masked(single_return, (const void *const *)vars_block,
                n_vars, NULL, nitems, NULL, (size_t)program->output_itemsize, output_block);
        }
    }
    void *var_stack[ME_MAX_VARS * 2];
    void *local_stack[ME_MAX_VARS * 2];
    uint8_t *init_stack[ME_MAX_VARS * 2];
    size_t vcount = program->vars.count ? (size_t)program->vars.count : 1;
    size_t lcount = program->n_locals ? (size_t)program->n_locals : 1;
    void **var_buffers = (ME_DSL_ALLOW_STACK_ARENA && vcount <= ME_MAX_VARS * 2) ? var_stack : calloc(vcount, sizeof(*var_buffers));
    void **local_buffers = (ME_DSL_ALLOW_STACK_ARENA && lcount <= ME_MAX_VARS * 2) ? local_stack : calloc(lcount, sizeof(*local_buffers));
    if (!var_buffers || !local_buffers) {
        if (var_buffers != var_stack) free(var_buffers);
        if (local_buffers != local_stack) free(local_buffers);
        return ME_EVAL_ERR_OOM;
    }
    if (var_buffers == var_stack) memset(var_buffers, 0, vcount * sizeof(*var_buffers));
    if (local_buffers == local_stack) memset(local_buffers, 0, lcount * sizeof(*local_buffers));

    for (int i = 0; i < program->n_inputs; i++) {
        var_buffers[i] = (void *)vars_block[i];
    }

    size_t total_local_bytes = 0;
    for (int i = 0; i < program->n_locals; i++) {
        int var_index = program->local_var_indices[i];
        size_t sz = dsl_var_item_size(program, var_index);
        if (sz == 0 || !dsl_scratch_region(&total_local_bytes, (size_t)nitems, sz)) {
            if (var_buffers != var_stack) free(var_buffers);
            if (local_buffers != local_stack) free(local_buffers);
            return ME_EVAL_ERR_INVALID_ARG;
        }
    }

    size_t lane_count = nitems ? (size_t)nitems : 1;
    size_t total_arena_bytes = total_local_bytes;
    if (dsl_menudet_typed_profile(program->semantic_profile) &&
        !dsl_scratch_region(&total_arena_bytes, lcount, lane_count)) {
        if (var_buffers != var_stack) free(var_buffers);
        if (local_buffers != local_stack) free(local_buffers);
        return ME_EVAL_ERR_INVALID_ARG;
    }
    bool used_tls_arena = false;
    dsl_scratch *scratch = ME_DSL_ALLOW_STACK_ARENA && total_arena_bytes > 0 &&
        total_arena_bytes <= 64u * 1024u * 1024u ? dsl_scratch_get() : NULL;
    if (scratch && !scratch->busy) {
        if (scratch->capacity < total_arena_bytes) {
            uint8_t *new_arena = realloc(scratch->data, total_arena_bytes);
            if (new_arena) {
                scratch->data = new_arena;
                scratch->capacity = total_arena_bytes;
            }
        }
        if (scratch->capacity >= total_arena_bytes) {
            scratch->busy = true;
            used_tls_arena = true;
        }
    }

    size_t arena_offset = 0;
    for (int i = 0; i < program->n_locals; i++) {
        int var_index = program->local_var_indices[i];
        size_t sz = dsl_var_item_size(program, var_index);
        size_t bytes = (size_t)nitems * sz;
        if (used_tls_arena) {
            local_buffers[i] = scratch->data + arena_offset;
            arena_offset += (bytes + 15u) & ~(size_t)15u;
        }
        else {
            local_buffers[i] = malloc(bytes);
            if (!local_buffers[i]) {
                for (int j = 0; j < i; j++) {
                    if (local_buffers[j]) {
                        free(local_buffers[j]);
                    }
                }
                if (var_buffers != var_stack) free(var_buffers);
                if (local_buffers != local_stack) free(local_buffers);
                return ME_EVAL_ERR_OOM;
            }
        }
        var_buffers[var_index] = local_buffers[i];
    }

    void *reserved_buffers[ME_DSL_MAX_NDIM * 2 + 2];
    int reserved_count = 0;
    bool reserved_ctx_error = false;
    const bool use_nd_ctx_reserved = program->jit_synth_reserved_nd &&
                                     nd_synth_ctx_buffer &&
                                     ndim > 0;
    int64_t *synth_idx_outputs[ME_DSL_MAX_NDIM];
    memset(synth_idx_outputs, 0, sizeof(synth_idx_outputs));
    uint32_t synth_idx_mask = 0;
    int64_t *synth_global_output = NULL;
    if (program->uses_ndim && program->idx_ndim >= 0) {
        int64_t *buf = malloc((size_t)nitems * sizeof(int64_t));
        if (!buf) {
            reserved_count = -1;
        }
        else {
            dsl_fill_i64(buf, nitems, (int64_t)ndim);
            var_buffers[program->idx_ndim] = buf;
            reserved_buffers[reserved_count++] = buf;
        }
    }
    for (int d = 0; d < ME_DSL_MAX_NDIM && reserved_count >= 0; d++) {
        if ((program->uses_n_mask & (1 << d)) && program->idx_n[d] >= 0) {
            int64_t *buf = malloc((size_t)nitems * sizeof(int64_t));
            if (!buf) {
                reserved_count = -1;
                break;
            }
            int64_t val = 1;
            if (shape && d < ndim) {
                val = shape[d];
            }
            else if (d == 0) {
                val = nitems;
            }
            dsl_fill_i64(buf, nitems, val);
            var_buffers[program->idx_n[d]] = buf;
            reserved_buffers[reserved_count++] = buf;
        }
        if ((program->uses_i_mask & (1 << d)) && program->idx_i[d] >= 0) {
            if (idx_buffers && idx_buffers[d]) {
                var_buffers[program->idx_i[d]] = idx_buffers[d];
            }
            else {
                int64_t *buf = malloc((size_t)nitems * sizeof(int64_t));
                if (!buf) {
                    reserved_count = -1;
                    break;
                }
                var_buffers[program->idx_i[d]] = buf;
                reserved_buffers[reserved_count++] = buf;
                if (use_nd_ctx_reserved) {
                    synth_idx_outputs[d] = buf;
                    synth_idx_mask |= (1u << d);
                }
                else if (d == 0) {
                    dsl_fill_iota_i64(buf, nitems, 0);
                }
                else {
                    dsl_fill_i64(buf, nitems, 0);
                }
            }
        }
    }
    if (program->uses_flat_idx && program->idx_flat_idx >= 0 && reserved_count >= 0) {
        if (global_linear_idx_buffer) {
            var_buffers[program->idx_flat_idx] = (void *)global_linear_idx_buffer;
        }
        else {
            int64_t *buf = malloc((size_t)nitems * sizeof(int64_t));
            if (!buf) {
                reserved_count = -1;
            }
            else {
                var_buffers[program->idx_flat_idx] = buf;
                reserved_buffers[reserved_count++] = buf;
                if (use_nd_ctx_reserved) {
                    synth_global_output = buf;
                }
                else {
                    dsl_fill_iota_i64(buf, nitems, 0);
                }
            }
        }
    }

    if (reserved_count >= 0 &&
        use_nd_ctx_reserved &&
        (synth_idx_mask != 0 || synth_global_output != NULL)) {
        if (!dsl_fill_reserved_from_nd_synth_ctx(nitems, nd_synth_ctx_buffer,
                                                 synth_idx_outputs, synth_idx_mask,
                                                 synth_global_output)) {
            reserved_ctx_error = true;
        }
    }

    if (reserved_count < 0 || reserved_ctx_error) {
        for (int i = 0; i < reserved_count; i++) {
            free(reserved_buffers[i]);
        }
        if (used_tls_arena) {
            scratch->busy = false;
        }
        else {
            for (int i = 0; i < program->n_locals; i++) {
                if (local_buffers[i]) {
                    free(local_buffers[i]);
                }
            }
        }
        if (var_buffers != var_stack) free(var_buffers);
        if (local_buffers != local_stack) free(local_buffers);
        return reserved_ctx_error ? ME_EVAL_ERR_INVALID_ARG : ME_EVAL_ERR_OOM;
    }

    if (!dsl_menudet_typed_profile(program->semantic_profile) &&
        jit_cap_matches && !jit_attempted &&
        !me_eval_jit_disabled(params) &&
        program->jit_kernel_fn &&
        program->jit_nparams >= 0 &&
        program->jit_nparams <= ME_MAX_VARS) {
        const void *jit_inputs_stack[ME_MAX_VARS];
        void *jit_temp_buffers[ME_MAX_VARS];
        int jit_temp_count = 0;
        const void **jit_inputs = jit_inputs_stack;
        bool can_run_jit = true;
        if (program->jit_nparams > 0) {
            if (!program->jit_param_bindings) {
                can_run_jit = false;
            }
            else {
                for (int i = 0; i < program->jit_nparams; i++) {
                    const me_dsl_jit_param_binding *binding = &program->jit_param_bindings[i];
                    int idx = binding->var_index;
                    bool synth_reserved = false;
                    switch (binding->kind) {
                    case ME_DSL_JIT_BIND_USER_INPUT:
                        break;
                    case ME_DSL_JIT_BIND_RESERVED_NDIM:
                    case ME_DSL_JIT_BIND_RESERVED_GLOBAL_LINEAR_IDX:
                        synth_reserved = program->jit_synth_reserved_non_nd ||
                                         program->jit_synth_reserved_nd;
                        break;
                    case ME_DSL_JIT_BIND_RESERVED_I:
                    case ME_DSL_JIT_BIND_RESERVED_N:
                        if (binding->dim < 0 || binding->dim >= ME_DSL_MAX_NDIM) {
                            can_run_jit = false;
                        }
                        synth_reserved = program->jit_synth_reserved_non_nd ||
                                         program->jit_synth_reserved_nd;
                        break;
                    case ME_DSL_JIT_BIND_SYNTH_ND_CTX:
                        if (!program->jit_synth_reserved_nd || !nd_synth_ctx_buffer) {
                            can_run_jit = false;
                        }
                        break;
                    default:
                        can_run_jit = false;
                        break;
                    }
                    if (!can_run_jit) {
                        break;
                    }
                    if (synth_reserved) {
                        jit_inputs_stack[i] = NULL;
                    }
                    else if (binding->kind == ME_DSL_JIT_BIND_SYNTH_ND_CTX) {
                        jit_inputs_stack[i] = (const void *)nd_synth_ctx_buffer;
                    }
                    else {
                        if (idx < 0 || idx >= program->vars.count || !var_buffers[idx]) {
                            can_run_jit = false;
                            break;
                        }
                        jit_inputs_stack[i] = (const void *)var_buffers[idx];
                    }
#if ME_USE_WASM32_JIT
                    if (jit_inputs_stack[i] &&
                        program->jit_ir &&
                        i < program->jit_ir->nparams &&
                        program->jit_ir->param_dtypes[i] == ME_INT64) {
                        size_t count = (size_t)nitems;
                        if (binding->kind == ME_DSL_JIT_BIND_SYNTH_ND_CTX) {
                            count = (size_t)ME_DSL_JIT_SYNTH_ND_CTX_WORDS;
                        }
                        int *tmp_i32 = malloc(count * sizeof(*tmp_i32));
                        if (!tmp_i32) {
                            can_run_jit = false;
                            break;
                        }
                        const int64_t *src_i64 = (const int64_t *)jit_inputs_stack[i];
                        for (size_t j = 0; j < count; j++) {
                            tmp_i32[j] = (int)src_i64[j];
                        }
                        jit_inputs_stack[i] = (const void *)tmp_i32;
                        jit_temp_buffers[jit_temp_count++] = tmp_i32;
                    }
#endif
                }
            }
        }
        if (can_run_jit) {
            void *jit_output = output_block;
            void *jit_output_tmp = NULL;
#if ME_USE_WASM32_JIT
            if (!dsl_wasm32_prepare_jit_output(program, output_block, nitems,
                                               &jit_output, &jit_output_tmp)) {
                can_run_jit = false;
            }
#endif
            if (can_run_jit) {
                int jit_rc = program->jit_kernel_fn(program->jit_nparams > 0 ? jit_inputs : NULL,
                                                    jit_output, (int64_t)nitems);
                bool jit_success = (jit_rc == 0);
#if ME_USE_WASM32_JIT
                dsl_wasm32_finalize_jit_output(program, output_block, nitems,
                                               jit_output_tmp, jit_success);
                jit_output_tmp = NULL;
#endif
                for (int i = 0; i < jit_temp_count; i++) {
                    free(jit_temp_buffers[i]);
                }
                if (jit_success || jit_rc == ME_DSL_JIT_MISSING_RETURN || jit_rc == ME_DSL_JIT_LOOP_CAP) {
                    for (int i = 0; i < reserved_count; i++) {
                        free(reserved_buffers[i]);
                    }
                    if (used_tls_arena) {
                        scratch->busy = false;
                    }
                    else {
                        for (int i = 0; i < program->n_locals; i++) {
                            if (local_buffers[i]) {
                                free(local_buffers[i]);
                            }
                        }
                    }
                    if (var_buffers != var_stack) free(var_buffers);
                    if (local_buffers != local_stack) free(local_buffers);
                    return jit_success ? ME_EVAL_SUCCESS : ME_EVAL_ERR_INVALID_ARG;
                }
            }
#if ME_USE_WASM32_JIT
            dsl_wasm32_finalize_jit_output(program, output_block, nitems,
                                           jit_output_tmp, false);
#endif
        }
        if (!can_run_jit) {
            for (int i = 0; i < jit_temp_count; i++) {
                free(jit_temp_buffers[i]);
            }
        }
    }

    dsl_eval_ctx ctx;
    ctx.program = program;
    ctx.var_buffers = var_buffers;
    ctx.local_buffers = local_buffers;
    ctx.nitems = nitems;
    ctx.params = params;
    ctx.output_block = output_block;
    ctx.valid_mask = descriptor ? descriptor->valid_mask : NULL;
    ctx.group_nitems = group_nitems;
    ctx.scalar_output = descriptor && program->output_is_scalar;
    ctx.empty_group = empty_group;
    if (empty_group) ctx.nitems = 1;
    ctx.initialized = NULL;
    ctx.descriptor = descriptor;
    uint8_t *defined_storage = NULL;
    int rc = ME_EVAL_SUCCESS;
    if (dsl_menudet_typed_profile(program->semantic_profile)) {
        size_t storage_count = lcount;
        ctx.initialized = (ME_DSL_ALLOW_STACK_ARENA && vcount <= ME_MAX_VARS * 2) ? init_stack : calloc(vcount, sizeof(*ctx.initialized));
        if (ctx.initialized == init_stack) memset(ctx.initialized, 0, vcount * sizeof(*ctx.initialized));
        if (storage_count > SIZE_MAX / lane_count) rc = ME_EVAL_ERR_OOM;
        else if (used_tls_arena) {
            defined_storage = scratch->data + arena_offset;
            memset(defined_storage, 0, storage_count * lane_count);
        }
        else defined_storage = calloc(storage_count * lane_count, 1);
        if (!ctx.initialized || !defined_storage) rc = ME_EVAL_ERR_OOM;
        if (rc == ME_EVAL_SUCCESS) {
            for (int i = 0; i < program->n_locals; i++) ctx.initialized[program->local_var_indices[i]] = defined_storage + (size_t)i * lane_count;
        }
    }

    bool did_break = false;
    bool did_continue = false;
    bool did_return = false;
    if (rc == ME_EVAL_SUCCESS) rc = dsl_eval_block(&ctx, &program->block, &did_break, &did_continue, &did_return);
    if (!used_tls_arena) free(defined_storage);
    if (ctx.initialized != init_stack) free(ctx.initialized);

    for (int i = 0; i < reserved_count; i++) {
        free(reserved_buffers[i]);
    }
    if (used_tls_arena) {
        scratch->busy = false;
    }
    else {
        for (int i = 0; i < program->n_locals; i++) {
            if (local_buffers[i]) {
                free(local_buffers[i]);
            }
        }
    }
    if (var_buffers != var_stack) free(var_buffers);
    if (local_buffers != local_stack) free(local_buffers);

    if (rc == ME_EVAL_SUCCESS && !did_return) {
        return ME_EVAL_ERR_INVALID_ARG;
    }
    return rc;
}

static int dsl_eval_program_body(const me_dsl_compiled_program *program,
                      const void **vars_block, int n_vars, void *output_block, int nitems,
                      const me_eval_params *params, int ndim, const int64_t *shape,
                      int64_t **idx_buffers, const int64_t *global_linear_idx_buffer,
                      const int64_t *nd_synth_ctx_buffer) {
    return dsl_eval_program_impl(program, vars_block, n_vars, output_block, nitems, params,
                                 ndim, shape, idx_buffers, global_linear_idx_buffer, nd_synth_ctx_buffer, NULL);
}

int dsl_eval_program(const me_dsl_compiled_program *program,
                      const void **vars_block, int n_vars, void *output_block, int nitems,
                      const me_eval_params *params, int ndim, const int64_t *shape,
                      int64_t **idx_buffers, const int64_t *global_linear_idx_buffer,
                      const int64_t *nd_synth_ctx_buffer) {
    const me_math_dispatch *previous = me_math_dispatch_set(
        program ? &program->math_dispatch : NULL);
    me_simd_accuracy_state accuracy;
    me_simd_accuracy_push(program ? program->sleef_ulp : ME_DSL_ULP_OMIT, &accuracy);
    int rc = dsl_eval_program_body(program, vars_block, n_vars, output_block, nitems, params,
                                   ndim, shape, idx_buffers, global_linear_idx_buffer,
                                   nd_synth_ctx_buffer);
    me_simd_accuracy_pop(&accuracy);
    me_math_dispatch_set(previous);
    return rc == ME_DSL_MENUDET_ERR_NEG_INT_POW ? ME_EVAL_ERR_INVALID_ARG : rc;
}

typedef union {
    int64_t i64;
    float f32;
    double f64;
} dsl_ramp_scalar;

static inline void dsl_call_menudet_ramp(const me_ramp_table *tbl, me_dsl_ramp_kind kind,
                                         int64_t base, const dsl_ramp_scalar *start,
                                         const dsl_ramp_scalar *step, void *out, int count) {
    switch (kind) {
    case ME_DSL_RAMP_I64:
        tbl->ramp_i64(base, start->i64, step->i64, (int64_t *)out, count);
        break;
    case ME_DSL_RAMP_U32:
        tbl->ramp_u32(base, start->i64, step->i64, (uint32_t *)out, count);
        break;
    case ME_DSL_RAMP_U16:
        tbl->ramp_u16(base, start->i64, step->i64, (uint16_t *)out, count);
        break;
    case ME_DSL_RAMP_U8:
        tbl->ramp_u8(base, start->i64, step->i64, (uint8_t *)out, count);
        break;
    case ME_DSL_RAMP_F32:
        tbl->ramp_f32(base, start->f32, step->f32, (float *)out, count);
        break;
    case ME_DSL_RAMP_F64:
        tbl->ramp_f64(base, start->f64, step->f64, (double *)out, count);
        break;
    case ME_DSL_RAMP_F64_TO_F32:
        tbl->ramp_f64_to_f32(base, start->f64, step->f64, (float *)out, count);
        break;
    default:
        break;
    }
}

static bool dsl_ramp_read_fast_scalar(const me_dsl_compiled_program *program,
                                      const me_expr *expr, const void **inputs, int ninputs,
                                      dsl_ramp_scalar *out, me_dtype *out_dtype) {
    if (!expr) return false;
    me_dtype target = expr->dtype;
    if (target != ME_INT64 && target != ME_FLOAT32 && target != ME_FLOAT64) return false;
    const me_expr *leaf = expr;
    if (IS_FUNCTION(leaf->type) && !leaf->function && ARITY(leaf->type) == 1) {
        leaf = (const me_expr *)leaf->parameters[0];
        if (!leaf) return false;
        if (leaf->dtype != target &&
            !(leaf->dtype == ME_INT64 && (target == ME_FLOAT32 || target == ME_FLOAT64))) {
            return false;
        }
    }
    dsl_ramp_scalar raw = {0};
    int kind = TYPE_MASK(leaf->type);
    if (kind == ME_VARIABLE && is_synthetic_address(leaf->bound)) {
        int idx = (int)((const char *)leaf->bound - synthetic_var_addresses);
        if (idx < 0 || idx >= ninputs || !inputs[idx]) return false;
        if (!program->vars.uniform[idx] && !(leaf->flags & ME_EXPR_FLAG_UNIFORM_INPUT)) return false;
        if (leaf->dtype == ME_INT64) memcpy(&raw.i64, inputs[idx], sizeof(int64_t));
        else if (leaf->dtype == ME_FLOAT32) memcpy(&raw.f32, inputs[idx], sizeof(float));
        else if (leaf->dtype == ME_FLOAT64) memcpy(&raw.f64, inputs[idx], sizeof(double));
        else return false;
    }
    else if (kind == ME_CONSTANT) {
        if (leaf->dtype == ME_INT64) {
            if (!(leaf->flags & ME_EXPR_FLAG_INTEGER_LITERAL)) return false;
            if (leaf->flags & ME_EXPR_FLAG_NEGATIVE_LITERAL) {
                if (leaf->integer_magnitude > (uint64_t)INT64_MAX + 1ULL) return false;
                raw.i64 = (leaf->integer_magnitude == (uint64_t)INT64_MAX + 1ULL)
                    ? INT64_MIN : -(int64_t)leaf->integer_magnitude;
            }
            else {
                if (leaf->integer_magnitude > (uint64_t)INT64_MAX) return false;
                raw.i64 = (int64_t)leaf->integer_magnitude;
            }
        }
        else if (leaf->dtype == ME_FLOAT32) {
            raw.f32 = leaf->literal_f32;
        }
        else if (leaf->dtype == ME_FLOAT64) {
            raw.f64 = leaf->value;
        }
        else {
            return false;
        }
    }
    else {
        return false;
    }
    *out = raw;
    *out_dtype = leaf->dtype;
    return true;
}

/* Direct interpreter-side dispatch to the AOT SIMD ramp kernels, matching the
 * JIT ramp bridge without requiring runtime compilation or per-block index buffers. */
static int dsl_eval_menudet_direct_ramp(const me_dsl_compiled_program *program,
                                        const void **inputs, int ninputs, void *output,
                                        const me_dsl_menudet_eval_descriptor *descriptor,
                                        const int64_t *strides) {
    int ndim = descriptor->ndim;
    int64_t origin_flat = 0;
    bool contiguous = true;
    for (int d = ndim - 1; d >= 0; d--) {
        int64_t size = descriptor->logical_shape[d];
        int64_t origin = descriptor->block_origin[d];
        int64_t extent = descriptor->block_extent[d];
        if (extent > size - origin) return ME_EVAL_ERR_INVALID_ARG;
        origin_flat += origin * strides[d];
        if (d > 0 && extent != size) contiguous = false;
    }
    for (int i = 0; i < ninputs; i++) {
        if (!inputs[i]) return ME_EVAL_ERR_VAR_MISMATCH;
    }
    const me_expr *start_expr = program->menudet_ramp_start;
    const me_expr *step_expr = program->menudet_ramp_step;
    dsl_ramp_scalar raw_start = {0}, raw_step = {0};
    me_dtype start_dtype = start_expr->dtype;
    me_dtype step_dtype = step_expr->dtype;
    if (!dsl_ramp_read_fast_scalar(program, start_expr, inputs, ninputs, &raw_start, &start_dtype)) {
        int rc = dsl_menudet_eval_expr_masked(start_expr, inputs, ninputs, NULL, 1, NULL,
                                              dtype_size(start_expr->dtype), &raw_start);
        if (rc != ME_EVAL_SUCCESS) return rc;
    }
    if (!dsl_ramp_read_fast_scalar(program, step_expr, inputs, ninputs, &raw_step, &step_dtype)) {
        int rc = dsl_menudet_eval_expr_masked(step_expr, inputs, ninputs, NULL, 1, NULL,
                                              dtype_size(step_expr->dtype), &raw_step);
        if (rc != ME_EVAL_SUCCESS) return rc;
    }

    dsl_menudet_fp_state saved;
    if (!dsl_menudet_fp_begin(&saved)) return ME_EVAL_ERR_INVALID_ARG;
    dsl_ramp_scalar start_val = {0}, step_val = {0};
    me_dsl_ramp_kind ramp_kind = program->menudet_ramp_kind;
    if (ramp_kind == ME_DSL_RAMP_I64 || ramp_kind == ME_DSL_RAMP_U32 ||
        ramp_kind == ME_DSL_RAMP_U16 || ramp_kind == ME_DSL_RAMP_U8) {
        start_val.i64 = raw_start.i64;
        step_val.i64 = raw_step.i64;
    }
    else if (ramp_kind == ME_DSL_RAMP_F32) {
        start_val.f32 = (start_dtype == ME_INT64) ? (float)raw_start.i64 : raw_start.f32;
        step_val.f32 = (step_dtype == ME_INT64) ? (float)raw_step.i64 : raw_step.f32;
    }
    else {
        start_val.f64 = (start_dtype == ME_INT64) ? (double)raw_start.i64 : raw_start.f64;
        step_val.f64 = (step_dtype == ME_INT64) ? (double)raw_step.i64 : raw_step.f64;
    }
    const me_ramp_table *tbl = dsl_menudet_batch_ramp_table();
    int nitems = descriptor->nitems;
    if (contiguous) {
        dsl_call_menudet_ramp(tbl, ramp_kind, origin_flat, &start_val, &step_val,
                              output, nitems);
    }
    else {
        int cols = (int)descriptor->block_extent[ndim - 1];
        int64_t rows = (int64_t)nitems / cols;
        size_t itemsize = program->output_itemsize;
        int64_t coords[ME_DSL_MAX_NDIM] = {0};
        int64_t row_origin = origin_flat;
        for (int64_t r = 0; r < rows; r++) {
            dsl_call_menudet_ramp(tbl, ramp_kind, row_origin, &start_val, &step_val,
                                  (unsigned char *)output + (size_t)r * (size_t)cols * itemsize, cols);
            if (r + 1 < rows) {
                for (int d = ndim - 2; d >= 0; d--) {
                    if (coords[d] + 1 < descriptor->block_extent[d]) {
                        coords[d]++;
                        row_origin += strides[d];
                        break;
                    }
                    row_origin -= coords[d] * strides[d];
                    coords[d] = 0;
                }
            }
        }
    }
    if (!dsl_menudet_fp_end(&saved)) return ME_EVAL_ERR_INVALID_ARG;
    return ME_EVAL_SUCCESS;
}

static int dsl_eval_program_menudet_body(const me_dsl_compiled_program *program,
                               const void **inputs, int ninputs, void *output,
                               const me_dsl_menudet_eval_descriptor *descriptor) {
    if (!program || !dsl_menudet_typed_profile(program->semantic_profile) || !descriptor ||
        descriptor->nitems < 0 || ninputs != program->n_inputs || (ninputs && !inputs)) return ME_EVAL_ERR_INVALID_ARG;
    size_t count = program->output_is_scalar ? 1 : (size_t)descriptor->nitems;
    size_t itemsize = program->output_itemsize;
    if (!itemsize || count > SIZE_MAX / itemsize || descriptor->output_capacity < count * itemsize ||
        (count && !output)) return ME_EVAL_ERR_INVALID_ARG;
    if (descriptor->valid_mask) {
        unsigned invalid_bits = 0;
        for (int i = 0; i < descriptor->nitems; i++) {
            invalid_bits |= descriptor->valid_mask[i] & ~1U;
        }
        if (invalid_bits) return ME_EVAL_ERR_INVALID_ARG;
    }
    int ndim = descriptor->ndim;
    bool needs_context = program->uses_i_mask || program->uses_n_mask || program->uses_ndim || program->uses_flat_idx;
    if (ndim < 0 || ndim > ME_DSL_MAX_NDIM || (needs_context && ndim != program->compile_ndims) ||
        (ndim && (!descriptor->logical_shape || !descriptor->block_origin || !descriptor->block_extent)) ||
        (!ndim && (needs_context || descriptor->logical_shape || descriptor->block_origin || descriptor->block_extent))) return ME_EVAL_ERR_INVALID_ARG;
    int64_t *indices[ME_DSL_MAX_NDIM] = {0};
    int64_t *flat = NULL;
    int64_t strides[ME_DSL_MAX_NDIM];
    size_t block_count = 1;
    int64_t shape_count = 1;
    for (int d = ndim - 1; d >= 0; d--) {
        int64_t size = descriptor->logical_shape[d], origin = descriptor->block_origin[d], extent = descriptor->block_extent[d];
        if (size < 0 || origin < 0 || origin > size || extent < 0 ||
            (size && shape_count > INT64_MAX / size) ||
            (extent && block_count > SIZE_MAX / (uint64_t)extent)) return ME_EVAL_ERR_INVALID_ARG;
        strides[d] = shape_count;
        shape_count *= size;
        block_count *= (size_t)extent;
    }
    if (ndim && block_count != (size_t)descriptor->nitems) return ME_EVAL_ERR_INVALID_ARG;
    if (!count) return ME_EVAL_SUCCESS;
    size_t allocated_lanes = descriptor->nitems ? (size_t)descriptor->nitems : 1;
    if (allocated_lanes > SIZE_MAX / sizeof(int64_t)) return ME_EVAL_ERR_INVALID_ARG;
    int rc = ME_EVAL_SUCCESS;
    /* When the JIT kernel will run, it recomputes and validates the logical
     * coordinates in-kernel; building interpreter index buffers here would be
     * pure overhead (and duplicate the same range validation). */
    bool jit_direct = dsl_program_has_jit(program) && !descriptor->force_interpreter;
    if (!jit_direct && !descriptor->valid_mask && program->menudet_direct_ramp && ndim >= 1) {
        if (descriptor->actual_backend) {
            *descriptor->actual_backend = ME_BACKEND_INTERPRETER;
        }
        return dsl_eval_menudet_direct_ramp(program, inputs, ninputs, output, descriptor, strides);
    }
    if (!jit_direct) {
        for (int d = 0; d < ndim; d++) {
            if (program->uses_i_mask & (1 << d)) {
                indices[d] = calloc(allocated_lanes, sizeof(int64_t));
                if (!indices[d]) rc = ME_EVAL_ERR_OOM;
            }
        }
        if (program->uses_flat_idx) {
            flat = calloc(allocated_lanes, sizeof(int64_t));
            if (!flat) rc = ME_EVAL_ERR_OOM;
        }
        for (int lane = 0; rc == ME_EVAL_SUCCESS && lane < descriptor->nitems && ndim; lane++) {
            size_t offset = (size_t)lane;
            bool valid = !descriptor->valid_mask || descriptor->valid_mask[lane];
            int64_t linear = 0;
            for (int d = ndim - 1; d >= 0; d--) {
                size_t extent = (size_t)descriptor->block_extent[d];
                size_t relative = offset % extent;
                offset /= extent;
                int64_t remaining = descriptor->logical_shape[d] - descriptor->block_origin[d];
                if (relative >= (uint64_t)remaining) {
                    if (valid) rc = ME_EVAL_ERR_INVALID_ARG;
                    continue;
                }
                int64_t coordinate = descriptor->block_origin[d] + (int64_t)relative;
                if (indices[d]) indices[d][lane] = coordinate;
                linear += coordinate * strides[d]; /* Validated shape product fits int64. */
            }
            if (flat) flat[lane] = linear;
        }
    }
    me_eval_params params = ME_EVAL_PARAMS_DEFAULTS;
    if (descriptor->force_interpreter) params.jit_mode = ME_JIT_OFF;
    if (rc == ME_EVAL_SUCCESS) rc = dsl_eval_program_impl(program, inputs, ninputs, output, descriptor->nitems, &params,
        ndim, descriptor->logical_shape, indices, flat, NULL, descriptor);
    if (!jit_direct) {
        for (int d = 0; d < ndim; d++) free(indices[d]);
        free(flat);
    }
    return rc;
}

int dsl_eval_program_menudet(const me_dsl_compiled_program *program,
                               const void **inputs, int ninputs, void *output,
                               const me_dsl_menudet_eval_descriptor *descriptor) {
    const me_math_dispatch *previous = me_math_dispatch_set(
        program ? &program->math_dispatch : NULL);
    me_simd_accuracy_state accuracy;
    me_simd_accuracy_push(program ? program->sleef_ulp : ME_DSL_ULP_OMIT, &accuracy);
    int rc = dsl_eval_program_menudet_body(program, inputs, ninputs, output, descriptor);
    me_simd_accuracy_pop(&accuracy);
    me_math_dispatch_set(previous);
    return rc;
}

/* Fill missing reserved index buffers from ND synth context.
   This is used only as a fallback path when ND synth JIT is enabled but direct
   JIT execution does not run and interpreter buffers are still needed. */
static bool dsl_fill_reserved_from_nd_synth_ctx(int nitems,
                                                const int64_t *nd_ctx,
                                                int64_t **idx_outputs,
                                                uint32_t idx_mask,
                                                int64_t *global_output) {
    if (nitems < 0 || !nd_ctx) {
        return false;
    }
    int nd = (int)nd_ctx[0];
    if (nd <= 0 || nd > ME_DSL_MAX_NDIM) {
        return false;
    }
    const int64_t *shape_stride = nd_ctx + 1 + nd;
    const int64_t *base_idx = nd_ctx + 1 + 2 * nd;
    const int64_t *iter_len = nd_ctx + 1 + 3 * nd;
    const int64_t tail = 1 + 4 * nd;
    const bool has_v2_tail = (nd_ctx[tail] >= (int64_t)ME_DSL_JIT_SYNTH_ND_CTX_V2_VERSION);
    const bool seq = has_v2_tail && ((nd_ctx[tail + 1] & (int64_t)ME_DSL_ND_CTX_FLAG_SEQ) != 0);

    for (int d = nd; d < ME_DSL_MAX_NDIM; d++) {
        if ((idx_mask & (1u << d)) && idx_outputs && idx_outputs[d]) {
            dsl_fill_i64(idx_outputs[d], nitems, 0);
        }
    }

    if (seq && idx_mask == 0 && global_output) {
        int64_t glin = nd_ctx[tail + 2];
        for (int64_t it = 0; it < nitems; it++) {
            global_output[it] = glin;
            glin = dsl_i64_add_wrap(glin, 1);
        }
        return true;
    }

    int64_t indices[ME_DSL_MAX_NDIM];
    memset(indices, 0, sizeof(indices));
    for (int64_t it = 0; it < nitems; it++) {
        int64_t global_idx = 0;
        for (int d = 0; d < nd; d++) {
            int64_t coord = dsl_i64_add_wrap(base_idx[d], indices[d]);
            if ((idx_mask & (1u << d)) && idx_outputs && idx_outputs[d]) {
                idx_outputs[d][it] = coord;
            }
            if (global_output) {
                global_idx = dsl_i64_addmul_wrap(global_idx, coord, shape_stride[d]);
            }
        }
        if (global_output) {
            global_output[it] = global_idx;
        }
        for (int d = nd - 1; d >= 0; d--) {
            int64_t len = iter_len[d];
            if (len <= 0) {
                indices[d] = 0;
                continue;
            }
            indices[d]++;
            if (indices[d] < len) {
                break;
            }
            indices[d] = 0;
        }
    }
    return true;
}
