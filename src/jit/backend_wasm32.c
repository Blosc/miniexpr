/*********************************************************************
  Blosc - Blocked Shuffling and Compression Library

  Copyright (c) 2025-2026  Blosc Development Team <blosc@blosc.org>
  https://blosc.org
  License: BSD 3-Clause (see LICENSE.txt)

  See LICENSE.txt for details about copyright and rights to use.
**********************************************************************/

#include "jit/runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if ME_USE_WASM32_JIT

#include "libtcc.h"

#include <emscripten.h>

#if !ME_WASM32_SIDE_MODULE
EM_JS(int, me_wasm_jit_instantiate,
      (const unsigned char *wasm_bytes, int wasm_len, int bridge_lookup_fn_idx,
       int emit_warnings, int force_invalid), {
    if (typeof addFunction !== "function") {
        return 0;
    }
    var src = HEAPU8.subarray(wasm_bytes, wasm_bytes + wasm_len);
    if (force_invalid) {
        src = new Uint8Array([0x00]);
    }
    var enc = new TextEncoder();
    var dec = new TextDecoder();
    function readULEB(buf, pos) {
        var r = 0, s = 0, b;
        do { b = buf[pos++]; r |= (b & 0x7f) << s; s += 7; } while (b & 0x80);
        return [r, pos];
    }
    function encULEB(v) {
        var a = [];
        do { var b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; a.push(b); } while (v);
        return a;
    }
    function encStr(s) {
        var b = enc.encode(s);
        return encULEB(b.length).concat(Array.from(b));
    }
    function readName(buf, pos) {
        var t = readULEB(buf, pos);
        var n = t[0];
        pos = t[1];
        var s = dec.decode(buf.subarray(pos, pos + n));
        return [s, pos + n];
    }
    function skipLimits(buf, pos) {
        var t = readULEB(buf, pos);
        var flags = t[0];
        pos = t[1];
        t = readULEB(buf, pos);
        pos = t[1];
        if (flags & 0x01) {
            t = readULEB(buf, pos);
            pos = t[1];
        }
        return pos;
    }
    function encMemoryImport() {
        var imp = [];
        imp = imp.concat(encStr("env"), encStr("memory"));
        imp.push(0x02, 0x00);
        imp = imp.concat(encULEB(256));
        return imp;
    }
    function buildImportSecWithMemory() {
        var body = encULEB(1);
        body = body.concat(encMemoryImport());
        var sec = [0x02];
        sec = sec.concat(encULEB(body.length));
        return sec.concat(body);
    }
    function patchImportSec(secData) {
        var pos = 0;
        var t = readULEB(secData, pos);
        var nimports = t[0];
        pos = t[1];
        var entries = [];
        var hasEnvMemory = false;
        for (var i = 0; i < nimports; i++) {
            var start = pos;
            var moduleName = "";
            var fieldName = "";
            t = readName(secData, pos);
            moduleName = t[0];
            pos = t[1];
            t = readName(secData, pos);
            fieldName = t[0];
            pos = t[1];
            var kind = secData[pos++];
            if (kind === 0x00) {
                t = readULEB(secData, pos);
                pos = t[1];
            }
            else if (kind === 0x01) {
                pos++;
                pos = skipLimits(secData, pos);
            }
            else if (kind === 0x02) {
                pos = skipLimits(secData, pos);
                if (moduleName === "env" && fieldName === "memory") {
                    hasEnvMemory = true;
                }
            }
            else if (kind === 0x03) {
                pos += 2;
            }
            else {
                throw new Error("unsupported wasm import kind " + kind);
            }
            entries.push(Array.from(secData.subarray(start, pos)));
        }
        if (!hasEnvMemory) {
            entries.push(encMemoryImport());
        }
        var body = encULEB(entries.length);
        for (var ei = 0; ei < entries.length; ei++) {
            body = body.concat(entries[ei]);
        }
        var sec = [0x02];
        sec = sec.concat(encULEB(body.length));
        return sec.concat(body);
    }
    function buildEnvImports() {
        if (!bridge_lookup_fn_idx) {
            return {
                memory: wasmMemory,
                memset: function(ptr, value, n) {
                    if (n > 0) {
                        HEAPU8.fill(value & 255, ptr, ptr + n);
                    }
                    return ptr | 0;
                }
            };
        }
        var bridgeLookup = wasmTable.get(bridge_lookup_fn_idx);
        var bridgeCache = Object.create(null);
        function lookupBridge(name) {
            if (!bridgeLookup) {
                return null;
            }
            if (Object.prototype.hasOwnProperty.call(bridgeCache, name)) {
                return bridgeCache[name];
            }
            var sp = stackSave();
            try {
                var nbytes = lengthBytesUTF8(name) + 1;
                var namePtr = stackAlloc(nbytes);
                stringToUTF8(name, namePtr, nbytes);
                var fnIdx = bridgeLookup(namePtr) | 0;
                bridgeCache[name] = fnIdx ? wasmTable.get(fnIdx) : null;
            } finally {
                stackRestore(sp);
            }
            return bridgeCache[name];
        }
        function bindBridge(name, fallback) {
            var fn = lookupBridge(name);
            return fn ? fn : fallback;
        }
        function fdim(x, y) { return x > y ? (x - y) : 0.0; }
        function copysign(x, y) {
            if (y === 0) {
                return (1 / y === -Infinity) ? -Math.abs(x) : Math.abs(x);
            }
            return y < 0 ? -Math.abs(x) : Math.abs(x);
        }
        function ldexp(x, e) { return x * Math.pow(2.0, e); }
        function rint(x) {
            if (!isFinite(x)) {
                return x;
            }
            var n = Math.round(x);
            if (Math.abs(x - n) === 0.5) {
                n = 2 * Math.round(x / 2);
            }
            return n;
        }
        function remainder(x, y) {
            if (!isFinite(x) || !isFinite(y) || y === 0.0) {
                return NaN;
            }
            return x - y * Math.round(x / y);
        }
        function erfApprox(x) {
            var sign = x < 0 ? -1.0 : 1.0;
            x = Math.abs(x);
            var a1 = 0.254829592;
            var a2 = -0.284496736;
            var a3 = 1.421413741;
            var a4 = -1.453152027;
            var a5 = 1.061405429;
            var p = 0.3275911;
            var t = 1.0 / (1.0 + p * x);
            var y = 1.0 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * Math.exp(-x * x);
            return sign * y;
        }
        function erfcApprox(x) { return 1.0 - erfApprox(x); }
        function tgammaApprox(z) {
            var p = [
                676.5203681218851, -1259.1392167224028, 771.32342877765313,
                -176.61502916214059, 12.507343278686905, -0.13857109526572012,
                9.9843695780195716e-6, 1.5056327351493116e-7
            ];
            if (z < 0.5) {
                return Math.PI / (Math.sin(Math.PI * z) * tgammaApprox(1.0 - z));
            }
            z -= 1.0;
            var x = 0.99999999999980993;
            for (var i = 0; i < p.length; i++) {
                x += p[i] / (z + i + 1.0);
            }
            var t = z + p.length - 0.5;
            return Math.sqrt(2.0 * Math.PI) * Math.pow(t, z + 0.5) * Math.exp(-t) * x;
        }
        function lgammaApprox(x) {
            var g = tgammaApprox(x);
            return Math.log(Math.abs(g));
        }
        function nextafterApprox(x, y) {
            if (isNaN(x) || isNaN(y)) {
                return NaN;
            }
            if (x === y) {
                return y;
            }
            if (x === 0.0) {
                return y > 0.0 ? Number.MIN_VALUE : -Number.MIN_VALUE;
            }
            var buf = new ArrayBuffer(8);
            var dv = new DataView(buf);
            dv.setFloat64(0, x, true);
            var bits = dv.getBigUint64(0, true);
            if ((y > x) === (x > 0.0)) {
                bits += 1n;
            }
            else {
                bits -= 1n;
            }
            dv.setBigUint64(0, bits, true);
            return dv.getFloat64(0, true);
        }
        function meJitExp10(x) { return Math.pow(10.0, x); }
        function meJitSinpi(x) { return Math.sin(Math.PI * x); }
        function meJitCospi(x) { return Math.cos(Math.PI * x); }
        var mathExp2 = Math.exp2 ? Math.exp2 : function(x) { return Math.pow(2.0, x); };
        function meJitLogaddexp(a, b) {
            var hi = a > b ? a : b;
            var lo = a > b ? b : a;
            return hi + Math.log1p(Math.exp(lo - hi));
        }
        function meJitWhere(c, x, y) { return c !== 0.0 ? x : y; }
        function vecUnaryF64(inPtr, outPtr, n, fn) {
            var ii = inPtr >> 3;
            var oo = outPtr >> 3;
            for (var i = 0; i < n; i++) {
                HEAPF64[oo + i] = fn(HEAPF64[ii + i]);
            }
        }
        function vecBinaryF64(aPtr, bPtr, outPtr, n, fn) {
            var aa = aPtr >> 3;
            var bb = bPtr >> 3;
            var oo = outPtr >> 3;
            for (var i = 0; i < n; i++) {
                HEAPF64[oo + i] = fn(HEAPF64[aa + i], HEAPF64[bb + i]);
            }
        }
        function vecUnaryF32(inPtr, outPtr, n, fn) {
            var ii = inPtr >> 2;
            var oo = outPtr >> 2;
            for (var i = 0; i < n; i++) {
                HEAPF32[oo + i] = fn(HEAPF32[ii + i]);
            }
        }
        function vecBinaryF32(aPtr, bPtr, outPtr, n, fn) {
            var aa = aPtr >> 2;
            var bb = bPtr >> 2;
            var oo = outPtr >> 2;
            for (var i = 0; i < n; i++) {
                HEAPF32[oo + i] = fn(HEAPF32[aa + i], HEAPF32[bb + i]);
            }
        }
        var env = {
            memory: wasmMemory,
            acos: Math.acos, acosh: Math.acosh, asin: Math.asin, asinh: Math.asinh,
            atan: Math.atan, atan2: Math.atan2, atanh: Math.atanh, cbrt: Math.cbrt,
            ceil: Math.ceil, copysign: copysign, cos: Math.cos, cosh: Math.cosh,
            erf: erfApprox, erfc: erfcApprox, exp: Math.exp, exp2: mathExp2,
            expm1: Math.expm1, fabs: Math.abs, fdim: fdim, floor: Math.floor,
            fma: function(a, b, c) { return a * b + c; }, fmax: Math.max, fmin: Math.min,
            fmod: function(a, b) { return a % b; }, hypot: Math.hypot, ldexp: ldexp,
            lgamma: lgammaApprox, log: Math.log, log10: Math.log10, log1p: Math.log1p,
            log2: Math.log2, nextafter: nextafterApprox, pow: Math.pow, remainder: remainder,
            rint: rint, round: Math.round, sin: Math.sin, sinh: Math.sinh, sqrt: Math.sqrt,
            tan: Math.tan, tanh: Math.tanh, tgamma: tgammaApprox, trunc: Math.trunc,
            me_jit_exp10: meJitExp10, me_jit_sinpi: meJitSinpi, me_jit_cospi: meJitCospi,
            me_jit_logaddexp: meJitLogaddexp, me_jit_where: meJitWhere
        };
        env.me_wasm32_cast_int = function(x) {
            return x < 0 ? Math.ceil(x) : Math.floor(x);
        };
        env.me_wasm32_cast_float = function(x) {
            return x;
        };
        env.me_wasm32_cast_bool = function(x) {
            return x !== 0 ? 1 : 0;
        };
        env.memset = bindBridge("memset", function(ptr, value, n) {
            if (n > 0) {
                HEAPU8.fill(value & 255, ptr, ptr + n);
            }
            return ptr | 0;
        });
        env.me_jit_exp10 = bindBridge("me_jit_exp10", env.me_jit_exp10);
        env.me_jit_sinpi = bindBridge("me_jit_sinpi", env.me_jit_sinpi);
        env.me_jit_cospi = bindBridge("me_jit_cospi", env.me_jit_cospi);
        env.me_jit_logaddexp = bindBridge("me_jit_logaddexp", env.me_jit_logaddexp);
        env.me_jit_where = bindBridge("me_jit_where", env.me_jit_where);
        env.me_jit_vec_sin_f64 = bindBridge("me_jit_vec_sin_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.sin); });
        env.me_jit_vec_cos_f64 = bindBridge("me_jit_vec_cos_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.cos); });
        env.me_jit_vec_exp_f64 = bindBridge("me_jit_vec_exp_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.exp); });
        env.me_jit_vec_log_f64 = bindBridge("me_jit_vec_log_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.log); });
        env.me_jit_vec_exp10_f64 = bindBridge("me_jit_vec_exp10_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, meJitExp10); });
        env.me_jit_vec_sinpi_f64 = bindBridge("me_jit_vec_sinpi_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, meJitSinpi); });
        env.me_jit_vec_cospi_f64 = bindBridge("me_jit_vec_cospi_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, meJitCospi); });
        env.me_jit_vec_atan2_f64 = bindBridge("me_jit_vec_atan2_f64", function(aPtr, bPtr, outPtr, n) { vecBinaryF64(aPtr, bPtr, outPtr, n, Math.atan2); });
        env.me_jit_vec_hypot_f64 = bindBridge("me_jit_vec_hypot_f64", function(aPtr, bPtr, outPtr, n) { vecBinaryF64(aPtr, bPtr, outPtr, n, Math.hypot); });
        env.me_jit_vec_pow_f64 = bindBridge("me_jit_vec_pow_f64", function(aPtr, bPtr, outPtr, n) { vecBinaryF64(aPtr, bPtr, outPtr, n, Math.pow); });
        env.me_jit_vec_fmax_f64 = bindBridge("me_jit_vec_fmax_f64", function(aPtr, bPtr, outPtr, n) { vecBinaryF64(aPtr, bPtr, outPtr, n, Math.max); });
        env.me_jit_vec_fmin_f64 = bindBridge("me_jit_vec_fmin_f64", function(aPtr, bPtr, outPtr, n) { vecBinaryF64(aPtr, bPtr, outPtr, n, Math.min); });
        env.me_jit_vec_expm1_f64 = bindBridge("me_jit_vec_expm1_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.expm1); });
        env.me_jit_vec_log10_f64 = bindBridge("me_jit_vec_log10_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.log10); });
        env.me_jit_vec_sinh_f64 = bindBridge("me_jit_vec_sinh_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.sinh); });
        env.me_jit_vec_cosh_f64 = bindBridge("me_jit_vec_cosh_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.cosh); });
        env.me_jit_vec_tanh_f64 = bindBridge("me_jit_vec_tanh_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.tanh); });
        env.me_jit_vec_asinh_f64 = bindBridge("me_jit_vec_asinh_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.asinh); });
        env.me_jit_vec_acosh_f64 = bindBridge("me_jit_vec_acosh_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.acosh); });
        env.me_jit_vec_atanh_f64 = bindBridge("me_jit_vec_atanh_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.atanh); });
        env.me_jit_vec_asin_f64 = bindBridge("me_jit_vec_asin_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.asin); });
        env.me_jit_vec_acos_f64 = bindBridge("me_jit_vec_acos_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.acos); });
        env.me_jit_vec_atan_f64 = bindBridge("me_jit_vec_atan_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.atan); });
        env.me_jit_vec_abs_f64 = bindBridge("me_jit_vec_abs_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.abs); });
        env.me_jit_vec_sqrt_f64 = bindBridge("me_jit_vec_sqrt_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.sqrt); });
        env.me_jit_vec_log1p_f64 = bindBridge("me_jit_vec_log1p_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.log1p); });
        env.me_jit_vec_exp2_f64 = bindBridge("me_jit_vec_exp2_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, mathExp2); });
        env.me_jit_vec_log2_f64 = bindBridge("me_jit_vec_log2_f64", function(inPtr, outPtr, n) { vecUnaryF64(inPtr, outPtr, n, Math.log2); });
        env.me_jit_vec_sin_f32 = bindBridge("me_jit_vec_sin_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.sin); });
        env.me_jit_vec_cos_f32 = bindBridge("me_jit_vec_cos_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.cos); });
        env.me_jit_vec_exp_f32 = bindBridge("me_jit_vec_exp_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.exp); });
        env.me_jit_vec_log_f32 = bindBridge("me_jit_vec_log_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.log); });
        env.me_jit_vec_exp10_f32 = bindBridge("me_jit_vec_exp10_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, meJitExp10); });
        env.me_jit_vec_sinpi_f32 = bindBridge("me_jit_vec_sinpi_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, meJitSinpi); });
        env.me_jit_vec_cospi_f32 = bindBridge("me_jit_vec_cospi_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, meJitCospi); });
        env.me_jit_vec_atan2_f32 = bindBridge("me_jit_vec_atan2_f32", function(aPtr, bPtr, outPtr, n) { vecBinaryF32(aPtr, bPtr, outPtr, n, Math.atan2); });
        env.me_jit_vec_hypot_f32 = bindBridge("me_jit_vec_hypot_f32", function(aPtr, bPtr, outPtr, n) { vecBinaryF32(aPtr, bPtr, outPtr, n, Math.hypot); });
        env.me_jit_vec_pow_f32 = bindBridge("me_jit_vec_pow_f32", function(aPtr, bPtr, outPtr, n) { vecBinaryF32(aPtr, bPtr, outPtr, n, Math.pow); });
        env.me_jit_vec_fmax_f32 = bindBridge("me_jit_vec_fmax_f32", function(aPtr, bPtr, outPtr, n) { vecBinaryF32(aPtr, bPtr, outPtr, n, Math.max); });
        env.me_jit_vec_fmin_f32 = bindBridge("me_jit_vec_fmin_f32", function(aPtr, bPtr, outPtr, n) { vecBinaryF32(aPtr, bPtr, outPtr, n, Math.min); });
        env.me_jit_vec_expm1_f32 = bindBridge("me_jit_vec_expm1_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.expm1); });
        env.me_jit_vec_log10_f32 = bindBridge("me_jit_vec_log10_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.log10); });
        env.me_jit_vec_sinh_f32 = bindBridge("me_jit_vec_sinh_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.sinh); });
        env.me_jit_vec_cosh_f32 = bindBridge("me_jit_vec_cosh_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.cosh); });
        env.me_jit_vec_tanh_f32 = bindBridge("me_jit_vec_tanh_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.tanh); });
        env.me_jit_vec_asinh_f32 = bindBridge("me_jit_vec_asinh_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.asinh); });
        env.me_jit_vec_acosh_f32 = bindBridge("me_jit_vec_acosh_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.acosh); });
        env.me_jit_vec_atanh_f32 = bindBridge("me_jit_vec_atanh_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.atanh); });
        env.me_jit_vec_asin_f32 = bindBridge("me_jit_vec_asin_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.asin); });
        env.me_jit_vec_acos_f32 = bindBridge("me_jit_vec_acos_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.acos); });
        env.me_jit_vec_atan_f32 = bindBridge("me_jit_vec_atan_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.atan); });
        env.me_jit_vec_abs_f32 = bindBridge("me_jit_vec_abs_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.abs); });
        env.me_jit_vec_sqrt_f32 = bindBridge("me_jit_vec_sqrt_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.sqrt); });
        env.me_jit_vec_log1p_f32 = bindBridge("me_jit_vec_log1p_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.log1p); });
        env.me_jit_vec_exp2_f32 = bindBridge("me_jit_vec_exp2_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, mathExp2); });
        env.me_jit_vec_log2_f32 = bindBridge("me_jit_vec_log2_f32", function(inPtr, outPtr, n) { vecUnaryF32(inPtr, outPtr, n, Math.log2); });
        return env;
    }
    var pos = 8, sections = [];
    while (pos < src.length) {
        var id = src[pos++];
        var tmp = readULEB(src, pos), len = tmp[0]; pos = tmp[1];
        sections.push({ id: id, data: src.subarray(pos, pos + len) });
        pos += len;
    }
    var out = [0x00,0x61,0x73,0x6d, 0x01,0x00,0x00,0x00];
    var impDone = false;
    for (var i = 0; i < sections.length; i++) {
        var s = sections[i];
        if (s.id === 5) continue;
        if (s.id === 2) {
            out = out.concat(patchImportSec(s.data));
            impDone = true;
            continue;
        }
        if (!impDone && s.id > 2) {
            out = out.concat(buildImportSecWithMemory());
            impDone = true;
        }
        if (s.id === 7) {
            var ep = 0, et = readULEB(s.data, ep), ne = et[0]; ep = et[1];
            var exps = [];
            for (var e = 0; e < ne; e++) {
                var nt = readULEB(s.data, ep), nl = nt[0]; ep = nt[1];
                var nm = dec.decode(s.data.subarray(ep, ep + nl)); ep += nl;
                var kd = s.data[ep++];
                var xt = readULEB(s.data, ep), xi = xt[0]; ep = xt[1];
                if (nm === "memory" && kd === 0x02) continue;
                exps.push({ n: nm, k: kd, i: xi });
            }
            var eb = encULEB(exps.length);
            for (var ei = 0; ei < exps.length; ei++) {
                eb = eb.concat(encStr(exps[ei].n));
                eb.push(exps[ei].k);
                eb = eb.concat(encULEB(exps[ei].i));
            }
            out.push(0x07);
            out = out.concat(encULEB(eb.length));
            out = out.concat(eb);
            continue;
        }
        out.push(s.id);
        out = out.concat(encULEB(s.data.length));
        out = out.concat(Array.from(s.data));
    }
    if (!impDone) {
        out = out.concat(buildImportSecWithMemory());
    }
    var patched = new Uint8Array(out);
    try {
        var mod = new WebAssembly.Module(patched);
        if (!bridge_lookup_fn_idx) {
            var imports = WebAssembly.Module.imports(mod);
            for (var ii = 0; ii < imports.length; ii++) {
                var imp = imports[ii];
                var allowedMemory = imp.module === "env" && imp.name === "memory" && imp.kind === "memory";
                var allowedMemset = imp.module === "env" && imp.name === "memset" && imp.kind === "function";
                if (!allowedMemory && !allowedMemset) {
                    throw new Error("menudet wasm kernel has unexpected import " + imp.module + "." + imp.name);
                }
            }
        }
        var inst = new WebAssembly.Instance(mod, { env: buildEnvImports() });
    } catch (e) {
        if (emit_warnings) {
            globalThis.__meJitWarningCount = ((globalThis.__meJitWarningCount | 0) + 1) | 0;
            globalThis.__meJitLastWarning = "[me-wasm-jit] " + e.message;
            err(globalThis.__meJitLastWarning);
        }
        return 0;
    }
    var fn = inst.exports["me_dsl_jit_kernel"];
    if (!fn || fn.length !== 3) {
        if (emit_warnings) {
            globalThis.__meJitWarningCount = ((globalThis.__meJitWarningCount | 0) + 1) | 0;
            globalThis.__meJitLastWarning = "[me-wasm-jit] missing export or wrong kernel arity";
            err(globalThis.__meJitLastWarning);
        }
        return 0;
    }
    return addFunction(fn, "iiii");
});

EM_JS(void, me_wasm_jit_free_fn, (int idx), {
    if (idx && typeof removeFunction === "function") removeFunction(idx);
});

EM_JS(int, me_wasm_jit_has_add_function, (void), {
    return typeof addFunction === "function" ? 1 : 0;
});
#endif

#if !ME_WASM32_SIDE_MODULE
EM_JS(void, me_wasm_jit_set_emit_warnings, (int emit_warnings), {
    globalThis.__meJitEmitWarnings = !!emit_warnings;
});

EM_JS(void, me_wasm_jit_set_force_invalid, (int force_invalid), {
    globalThis.__meJitForceInvalidWasm = !!force_invalid;
});
#endif

static me_wasm_jit_instantiate_helper g_me_wasm_jit_instantiate_helper = NULL;
static me_wasm_jit_free_helper g_me_wasm_jit_free_helper = NULL;

#if ME_WASM32_SIDE_MODULE
bool me_wasm_jit_helpers_available(void) {
    return g_me_wasm_jit_instantiate_helper != NULL &&
           g_me_wasm_jit_free_helper != NULL;
}
#endif

void dsl_register_wasm_jit_helpers(me_wasm_jit_instantiate_helper instantiate_helper,
                                   me_wasm_jit_free_helper free_helper) {
    g_me_wasm_jit_instantiate_helper = instantiate_helper;
    g_me_wasm_jit_free_helper = free_helper;
}

static int me_wasm_jit_instantiate_dispatch(const unsigned char *wasm_bytes, int wasm_len,
                                            int bridge_lookup_fn_idx,
                                            int emit_warnings,
                                            int force_invalid) {
#if ME_WASM32_SIDE_MODULE
    if (!g_me_wasm_jit_instantiate_helper) {
        return 0;
    }
    // emit_warnings / force_invalid use JS-side defaults in side module builds
    // (EM_JS is not available in SIDE_MODULE).
    return g_me_wasm_jit_instantiate_helper(wasm_bytes, wasm_len, bridge_lookup_fn_idx);
#else
    return me_wasm_jit_instantiate(wasm_bytes, wasm_len, bridge_lookup_fn_idx,
                                   emit_warnings, force_invalid);
#endif
}

void dsl_wasm_jit_free_dispatch(int idx) {
#if ME_WASM32_SIDE_MODULE
    if (g_me_wasm_jit_free_helper) {
        g_me_wasm_jit_free_helper(idx);
    }
#else
    me_wasm_jit_free_fn(idx);
#endif
}

typedef struct {
    bool valid;
    uint64_t key;
    int fn_idx;
    void *scratch;
    unsigned int ref_count;
} me_dsl_jit_wasm_pos_cache_entry;

static me_dsl_jit_wasm_pos_cache_entry g_dsl_jit_wasm_pos_cache[ME_DSL_JIT_WASM_POS_CACHE_SLOTS];
static int g_dsl_jit_wasm_pos_cache_cursor = 0;

void dsl_jit_wasm_pos_cache_reset_for_tests(void) {
    for (int i = 0; i < ME_DSL_JIT_WASM_POS_CACHE_SLOTS; i++) {
        if (g_dsl_jit_wasm_pos_cache[i].valid) {
            if (g_dsl_jit_wasm_pos_cache[i].fn_idx != 0) {
                dsl_wasm_jit_free_dispatch(g_dsl_jit_wasm_pos_cache[i].fn_idx);
            }
            free(g_dsl_jit_wasm_pos_cache[i].scratch);
            memset(&g_dsl_jit_wasm_pos_cache[i], 0, sizeof(g_dsl_jit_wasm_pos_cache[i]));
        }
    }
    g_dsl_jit_wasm_pos_cache_cursor = 0;
}

static int dsl_jit_wasm_pos_cache_find_slot(uint64_t key) {
    for (int i = 0; i < ME_DSL_JIT_WASM_POS_CACHE_SLOTS; i++) {
        if (g_dsl_jit_wasm_pos_cache[i].valid && g_dsl_jit_wasm_pos_cache[i].key == key) {
            return i;
        }
    }
    return -1;
}

static int dsl_jit_wasm_pos_cache_find_free_slot(void) {
    for (int i = 0; i < ME_DSL_JIT_WASM_POS_CACHE_SLOTS; i++) {
        if (!g_dsl_jit_wasm_pos_cache[i].valid) {
            return i;
        }
    }
    return -1;
}

bool dsl_jit_wasm_pos_cache_bind_program(me_dsl_compiled_program *program, uint64_t key) {
    if (!program) {
        return false;
    }
    int slot = dsl_jit_wasm_pos_cache_find_slot(key);
    if (slot < 0) {
        return false;
    }
    program->jit_kernel_fn = (me_dsl_jit_kernel_fn)(uintptr_t)g_dsl_jit_wasm_pos_cache[slot].fn_idx;
    program->jit_dl_handle = NULL;
    program->jit_runtime_key = key;
    program->jit_dl_handle_cached = true;
    g_dsl_jit_wasm_pos_cache[slot].ref_count++;
    return true;
}

void dsl_jit_wasm_pos_cache_release_program(me_dsl_compiled_program *program) {
    if (!program || !program->jit_dl_handle_cached) {
        return;
    }
    int slot = dsl_jit_wasm_pos_cache_find_slot(program->jit_runtime_key);
    if (slot >= 0 && g_dsl_jit_wasm_pos_cache[slot].ref_count > 0) {
        g_dsl_jit_wasm_pos_cache[slot].ref_count--;
    }
}

static bool dsl_jit_wasm_pos_cache_store_program(me_dsl_compiled_program *program, uint64_t key,
                                                 int fn_idx, void *scratch) {
    if (!program || fn_idx == 0 || !scratch) {
        return false;
    }

    int slot = dsl_jit_wasm_pos_cache_find_slot(key);
    if (slot >= 0) {
        if (fn_idx != g_dsl_jit_wasm_pos_cache[slot].fn_idx) {
            dsl_wasm_jit_free_dispatch(fn_idx);
            free(scratch);
        }
        program->jit_kernel_fn = (me_dsl_jit_kernel_fn)(uintptr_t)g_dsl_jit_wasm_pos_cache[slot].fn_idx;
        program->jit_dl_handle = NULL;
        program->jit_runtime_key = key;
        program->jit_dl_handle_cached = true;
        g_dsl_jit_wasm_pos_cache[slot].ref_count++;
        return true;
    }

    slot = dsl_jit_wasm_pos_cache_find_free_slot();
    if (slot < 0) {
        for (int offset = 0; offset < ME_DSL_JIT_WASM_POS_CACHE_SLOTS; offset++) {
            int candidate =
                (g_dsl_jit_wasm_pos_cache_cursor + offset) % ME_DSL_JIT_WASM_POS_CACHE_SLOTS;
            if (g_dsl_jit_wasm_pos_cache[candidate].ref_count == 0) {
                slot = candidate;
                break;
            }
        }
        if (slot < 0) {
            return false;
        }
        g_dsl_jit_wasm_pos_cache_cursor = (slot + 1) % ME_DSL_JIT_WASM_POS_CACHE_SLOTS;
        dsl_wasm_jit_free_dispatch(g_dsl_jit_wasm_pos_cache[slot].fn_idx);
        free(g_dsl_jit_wasm_pos_cache[slot].scratch);
        memset(&g_dsl_jit_wasm_pos_cache[slot], 0, sizeof(g_dsl_jit_wasm_pos_cache[slot]));
    }

    g_dsl_jit_wasm_pos_cache[slot].valid = true;
    g_dsl_jit_wasm_pos_cache[slot].key = key;
    g_dsl_jit_wasm_pos_cache[slot].fn_idx = fn_idx;
    g_dsl_jit_wasm_pos_cache[slot].scratch = scratch;
    g_dsl_jit_wasm_pos_cache[slot].ref_count = 1;

    program->jit_kernel_fn = (me_dsl_jit_kernel_fn)(uintptr_t)fn_idx;
    program->jit_dl_handle = NULL;
    program->jit_runtime_key = key;
    program->jit_dl_handle_cached = true;
    return true;
}

static void dsl_wasm_tcc_error_handler(void *opaque, const char *msg) {
    (void)opaque;
    dsl_tracef("jit tcc error: %s", msg);
}

/* MiniCC's wasm target is intentionally invoked with -nostdinc.
 * Menudet source uses standard fixed-width names, so provide the precise wasm32
 * typedefs locally rather than applying the lossy legacy type substitutions. */
static char *dsl_wasm32_prepare_menudet_source(const char *src) {
    static const char preamble[] =
        "typedef signed char int8_t; typedef unsigned char uint8_t;\n"
        "typedef signed short int16_t; typedef unsigned short uint16_t;\n"
        "typedef signed int int32_t; typedef unsigned int uint32_t;\n"
        "typedef signed long long int64_t; typedef unsigned long long uint64_t;\n"
        "typedef unsigned int uintptr_t; typedef unsigned int size_t;\n"
        "typedef char me_assert_i8[(sizeof(int8_t)==1)?1:-1];\n"
        "typedef char me_assert_i16[(sizeof(int16_t)==2)?1:-1];\n"
        "typedef char me_assert_i32[(sizeof(int32_t)==4)?1:-1];\n"
        "typedef char me_assert_i64[(sizeof(int64_t)==8)?1:-1];\n"
        "typedef char me_assert_ptr[(sizeof(void *)==4)?1:-1];\n"
        "#define UINT64_C(x) x##ULL\n"
        "#define UINT64_MAX 0xffffffffffffffffULL\n"
        "#define INT64_MAX 0x7fffffffffffffffLL\n"
        "#define INT64_MIN (-0x7fffffffffffffffLL-1LL)\n"
        "#define INT_MAX 2147483647\n#define INT_MIN (-2147483647-1)\n";
    if (!src) return NULL;
    size_t capacity = strlen(src) + sizeof(preamble) + 1;
    char *out = malloc(capacity);
    if (!out) return NULL;
    memcpy(out, preamble, sizeof(preamble)-1);
    size_t used = sizeof(preamble)-1;
    const char *p = src;
    while (*p) {
        if (strncmp(p, "#include <stdint.h>\n", 20) == 0) p += 20;
        else if (strncmp(p, "#include <limits.h>\n", 20) == 0) p += 20;
        else if (strncmp(p, "#include <string.h>\n", 20) == 0) p += 20;
        else if (strncmp(p, "#include <math.h>\n", 18) == 0) p += 18;
        else out[used++] = *p++;
    }
    out[used] = '\0';
    return out;
}

/* Legacy bridge symbol table removed; Menudet wasm32 kernels are self-contained. */

bool dsl_jit_compile_wasm32(me_dsl_compiled_program *program, uint64_t key) {
    if (!program || !program->jit_c_source || !program->jit_menudet_wasm_source) {
        return false;
    }
#if ME_WASM32_SIDE_MODULE
    if (!me_wasm_jit_helpers_available()) {
        dsl_tracef("jit runtime skip: side-module wasm32 helpers are not registered");
        return false;
    }
#else
    if (!me_wasm_jit_has_add_function()) {
        dsl_tracef("jit runtime skip: Emscripten addFunction helper is not exported");
        return false;
    }
#endif
    char *patched_src = dsl_wasm32_prepare_menudet_source(program->jit_c_source);
    if (!patched_src) {
        return false;
    }
    dsl_tracef("jit wasm32: menudet source prepared (%zu bytes)", strlen(patched_src));

    TCCState *state = tcc_new();
    if (!state) {
        free(patched_src);
        dsl_tracef("jit runtime skip: tcc_new failed");
        return false;
    }
    tcc_set_error_func(state, NULL, dsl_wasm_tcc_error_handler);
    tcc_set_options(state, "-nostdlib -nostdinc");

    if (tcc_set_output_type(state, TCC_OUTPUT_EXE) < 0) {
        tcc_delete(state);
        free(patched_src);
        dsl_tracef("jit runtime skip: tcc_set_output_type failed");
        return false;
    }

    void *jit_scratch = malloc(256 * 1024);
    if (!jit_scratch) {
        tcc_delete(state);
        free(patched_src);
        return false;
    }
    unsigned int jit_base = ((unsigned int)(uintptr_t)jit_scratch + 0xFFFFu) & ~0xFFFFu;
    tcc_set_wasm_data_base(state, jit_base);

    if (tcc_compile_string(state, patched_src) < 0) {
        dsl_tracef("jit runtime skip: tcc_compile_string failed");
        tcc_delete(state);
        free(patched_src);
        free(jit_scratch);
        return false;
    }
    free(patched_src);

    char wasm_path[64];
    /* A live TCCState has a unique wasm32 address, avoiding collisions when
     * independent compilations overlap in the Emscripten virtual filesystem. */
    snprintf(wasm_path, sizeof(wasm_path), "/tmp/me_jit_%08x.wasm",
             (unsigned int)(uintptr_t)state);
    if (tcc_output_file(state, wasm_path) < 0) {
        tcc_delete(state);
        free(jit_scratch);
        dsl_tracef("jit runtime skip: tcc_output_file failed");
        return false;
    }
    tcc_delete(state);

    FILE *fp = fopen(wasm_path, "rb");
    if (!fp) {
        remove(wasm_path);
        free(jit_scratch);
        dsl_tracef("jit runtime skip: cannot read wasm file");
        return false;
    }
    fseek(fp, 0, SEEK_END);
    long wasm_len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (wasm_len <= 0 || wasm_len > 1024 * 1024) {
        fclose(fp);
        remove(wasm_path);
        free(jit_scratch);
        dsl_tracef("jit runtime skip: wasm file size %ld unexpected", wasm_len);
        return false;
    }
    unsigned char *wasm_bytes = (unsigned char *)malloc((size_t)wasm_len);
    if (!wasm_bytes) {
        fclose(fp);
        remove(wasm_path);
        free(jit_scratch);
        return false;
    }
    if ((long)fread(wasm_bytes, 1, (size_t)wasm_len, fp) != wasm_len) {
        free(wasm_bytes);
        fclose(fp);
        remove(wasm_path);
        free(jit_scratch);
        return false;
    }
    fclose(fp);
    remove(wasm_path);

    int force_invalid = dsl_env_flag_enabled("ME_WASM_JIT_TEST_FORCE_INVALID", false) ? 1 : 0;
    int fn_idx = me_wasm_jit_instantiate_dispatch(wasm_bytes, (int)wasm_len, 0,
                                                  dsl_wasm_jit_emit_warnings(program) ? 1 : 0,
                                                  force_invalid);
    free(wasm_bytes);
    if (fn_idx == 0) {
        free(jit_scratch);
        dsl_tracef("jit runtime skip: wasm instantiation failed");
        return false;
    }

    if (!dsl_jit_wasm_pos_cache_store_program(program, key, fn_idx, jit_scratch)) {
        program->jit_kernel_fn = (me_dsl_jit_kernel_fn)(uintptr_t)fn_idx;
        program->jit_dl_handle = jit_scratch;
        program->jit_runtime_key = key;
        program->jit_dl_handle_cached = false;
    }
    program->jit_c_error[0] = '\0';
    return true;
}

#else

bool dsl_jit_compile_wasm32(me_dsl_compiled_program *program, uint64_t key) {
    (void)program;
    (void)key;
    return false;
}

bool dsl_jit_wasm_pos_cache_bind_program(me_dsl_compiled_program *program, uint64_t key) {
    (void)program;
    (void)key;
    return false;
}

void dsl_wasm_jit_free_dispatch(int idx) {
    (void)idx;
}

void dsl_register_wasm_jit_helpers(me_wasm_jit_instantiate_helper instantiate_helper,
                                   me_wasm_jit_free_helper free_helper) {
    (void)instantiate_helper;
    (void)free_helper;
}

#endif
