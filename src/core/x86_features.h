/* Shared x86-64 SIMD feature detection for SLEEF dispatch, pairwise sum, and
 * Menudet emitters/batch kernels. */
#ifndef MINIEXPR_CORE_X86_FEATURES_H
#define MINIEXPR_CORE_X86_FEATURES_H

enum {
    ME_X86_AVX2 = 1,
    ME_X86_AVX512 = 2,
    ME_X86_FMA = 4
};

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

#if defined(_MSC_VER)
static __declspec(noinline) int me_detect_x86_simd(void) {
#elif defined(__GNUC__) || defined(__clang__)
static __attribute__((noinline)) int me_detect_x86_simd(void) {
#else
static int me_detect_x86_simd(void) {
#endif
    unsigned int ecx1, ebx7, xcr0;
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return 0;
    }
    __cpuid(info, 1);
    ecx1 = (unsigned int)info[2];
    if (((ecx1 >> 27) & 3U) != 3U) {
        return 0; /* OSXSAVE + AVX */
    }
    xcr0 = (unsigned int)_xgetbv(0);
    __cpuidex(info, 7, 0);
    ebx7 = (unsigned int)info[1];
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax, ebx, c7, edx;
    if (!__get_cpuid(0, &eax, &ebx, &c7, &edx) || eax < 7) {
        return 0;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx1, &edx) || ((ecx1 >> 27) & 3U) != 3U) {
        return 0;
    }
    __asm__ __volatile__("xgetbv" : "=a"(xcr0), "=d"(edx) : "c"(0));
    if (!__get_cpuid_count(7, 0, &eax, &ebx7, &c7, &edx)) {
        return 0;
    }
#else
    return 0;
#endif
    /* Require OS support for all the vector registers each ISA uses. */
    const unsigned int avx512 = (1U << 16) | (1U << 17) | (1U << 30) | (1U << 31); /* F, DQ, BW, VL */
    int result = 0;
    if ((xcr0 & 0x6U) == 0x6U) {
        if (ebx7 & (1U << 5)) {
            result |= ME_X86_AVX2;
        }
        if (ecx1 & (1U << 12)) {
            result |= ME_X86_FMA;
        }
    }
    if ((xcr0 & 0xe6U) == 0xe6U && (ebx7 & avx512) == avx512) {
        result |= ME_X86_AVX512;
    }
    return result;
}

static inline int me_x86_simd(void) {
#if defined(_MSC_VER)
    static volatile long cached = -1;
    long val = cached;
    if (val < 0) {
        val = (long)me_detect_x86_simd();
        cached = val;
    }
    return (int)val;
#elif defined(__GNUC__) || defined(__clang__)
    static int cached = -1;
    int val = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (val < 0) {
        val = me_detect_x86_simd();
        __atomic_store_n(&cached, val, __ATOMIC_RELAXED);
    }
    return val;
#else
    return 0;
#endif
}

#else

static inline int me_x86_simd(void) {
    return 0;
}

#endif

#endif
