/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#ifndef MINIEXPR_INTERNAL_H
#define MINIEXPR_INTERNAL_H

#include "core/builtins.h"
#include <stdbool.h>
#include <complex.h>
#include <stdint.h>
#include <string.h>

/* Internal scalar value container shared by Menudet expression evaluation. */
typedef union {
    bool b;
    int64_t i64;
    uint64_t u64;
    float f32;
    double f64;
    float _Complex c64;
    double _Complex c128;
    const void *string;
} me_scalar;

extern char synthetic_var_addresses[ME_MAX_VARS];

bool contains_reduction(const me_expr *n);
bool output_is_scalar(const me_expr *n);

static inline void read_scalar(const void *in, me_dtype in_type, me_scalar *v) {
    memset(v, 0, sizeof(*v));
    if (!in) return;
    switch (in_type) {
    case ME_BOOL: { uint8_t x = 0; memcpy(&x, in, 1); v->b = x != 0; break; }
    case ME_INT8: { int8_t x = 0; memcpy(&x, in, 1); v->i64 = x; break; }
    case ME_INT16: { int16_t x = 0; memcpy(&x, in, 2); v->i64 = x; break; }
    case ME_INT32: { int32_t x = 0; memcpy(&x, in, 4); v->i64 = x; break; }
    case ME_INT64: memcpy(&v->i64, in, 8); break;
    case ME_UINT8: { uint8_t x = 0; memcpy(&x, in, 1); v->u64 = x; break; }
    case ME_UINT16: { uint16_t x = 0; memcpy(&x, in, 2); v->u64 = x; break; }
    case ME_UINT32: { uint32_t x = 0; memcpy(&x, in, 4); v->u64 = x; break; }
    case ME_UINT64: memcpy(&v->u64, in, 8); break;
    case ME_FLOAT32: memcpy(&v->f32, in, 4); break;
    case ME_FLOAT64: memcpy(&v->f64, in, 8); break;
    case ME_COMPLEX64: memcpy(&v->c64, in, sizeof(v->c64)); break;
    case ME_COMPLEX128: memcpy(&v->c128, in, sizeof(v->c128)); break;
    default: v->string = in; break;
    }
}

static inline void write_scalar(void *out, me_dtype out_type, me_dtype in_type, const me_scalar *v) {
    (void)in_type;
    if (!out || !v) return;
    switch (out_type) {
    case ME_BOOL: { uint8_t x = v->b ? 1u : 0u; memcpy(out, &x, 1); break; }
    case ME_INT8: { int8_t x = (int8_t)v->i64; memcpy(out, &x, 1); break; }
    case ME_INT16: { int16_t x = (int16_t)v->i64; memcpy(out, &x, 2); break; }
    case ME_INT32: { int32_t x = (int32_t)v->i64; memcpy(out, &x, 4); break; }
    case ME_INT64: memcpy(out, &v->i64, 8); break;
    case ME_UINT8: { uint8_t x = (uint8_t)v->u64; memcpy(out, &x, 1); break; }
    case ME_UINT16: { uint16_t x = (uint16_t)v->u64; memcpy(out, &x, 2); break; }
    case ME_UINT32: { uint32_t x = (uint32_t)v->u64; memcpy(out, &x, 4); break; }
    case ME_UINT64: memcpy(out, &v->u64, 8); break;
    case ME_FLOAT32: memcpy(out, &v->f32, 4); break;
    case ME_FLOAT64: memcpy(out, &v->f64, 8); break;
    case ME_COMPLEX64: memcpy(out, &v->c64, sizeof(v->c64)); break;
    case ME_COMPLEX128: memcpy(out, &v->c128, sizeof(v->c128)); break;
    default: break;
    }
}

#endif
