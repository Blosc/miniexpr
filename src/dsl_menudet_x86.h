/* Private x86 dispatch for the Menudet emitters and batch kernels. */
#ifndef MINIEXPR_DSL_MENUDET_X86_H
#define MINIEXPR_DSL_MENUDET_X86_H

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

enum { ME_X86_AVX2 = 1, ME_X86_AVX512 = 2 };

static inline int me_detect_x86_simd(void) {
    unsigned int features, xcr0;
#if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return 0;
    __cpuid(info, 1);
    if (((info[2] >> 27) & 3) != 3) return 0;  /* OSXSAVE + AVX */
    xcr0 = (unsigned int)_xgetbv(0);
    __cpuidex(info, 7, 0);
    features = (unsigned int)info[1];
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int a, c, d;
    if (!__get_cpuid(1, &a, &features, &c, &d) || ((c >> 27) & 3U) != 3U) return 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0), "=d"(d) : "c"(0));
    if (!__get_cpuid_count(7, 0, &a, &features, &c, &d)) return 0;
#else
    return 0;
#endif
    /* Require OS support for all the vector registers the emitter uses. */
    const unsigned int avx512 = (1U << 16) | (1U << 17) | (1U << 30) | (1U << 31);  /* F, DQ, BW, VL */
    int result = 0;
    if ((xcr0 & 0x6U) == 0x6U && (features & (1U << 5))) result |= ME_X86_AVX2;
    if ((xcr0 & 0xe6U) == 0xe6U && (features & avx512) == avx512) result |= ME_X86_AVX512;
    return result;
}

static inline int me_x86_simd(void) {
    /* Independent first-use probes avoid racing concurrent JIT preparations. */
#if defined(_MSC_VER)
    static __declspec(thread) int cached = -1;
#elif defined(__GNUC__) || defined(__clang__)
    static __thread int cached = -1;
#else
    return 0;
#endif
#if defined(_MSC_VER) || defined(__GNUC__) || defined(__clang__)
    if (cached < 0) cached = me_detect_x86_simd();
    return cached;
#endif
}

#endif
