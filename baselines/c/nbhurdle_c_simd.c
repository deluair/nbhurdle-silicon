/* Matched NEON-C baseline for NB2 & Hurdle-NB2 (MEPS 2024 Healthcare Visits).
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra -o nbhurdle_c_simd nbhurdle_c_simd.c -lm
 *
 * 100% algorithmic parity with dist/nbhurdle_arm64 (zero artificial handicap):
 * - 4x4 register-blocked symmetric Gram accumulation (10 diag / 16 off-diag accumulators)
 * - Single-pass 8-double compute_eta_simd (4 float64x2_t accumulators, 1 store pass)
 * - Fused 4-column dot4_cols_simd (8 accumulators)
 * - 4-wide interleaved neon_exp_4d & neon_log1p_4d sharing hoisted Estrin constants
 * - Precombined A0[j] - lfact[j] prefix tables, fast-path y_max <= TABLE_CAP dispatch,
 *   and O(1) Stirling lgamma(y+1) fallback for y > TABLE_CAP (up to y = 1e7)
 * - Exact discrete contrasts E[Y|d=1] - E[Y|d=0] for binary/factor covariates &
 *   chain-rule derivative for quadratic pairs, stratified Taylor-linearization SEs,
 *   pre-allocated workspace outside the timer, aligned decoding, and atomic output.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define NBH1_MAGIC 0x000000013148424EULL
#define NBO1_MAGIC 0x00000001314F424EULL
#define MAX_N 10000000ULL
#define MAX_K 64ULL
#define MAX_B 2000ULL
#define TABLE_CAP 4096

static inline uint64_t read_ticks(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v) :: "memory");
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline int is_finite_d(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline int is_inf_d(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFULL) == 0x7FFULL && (u & 0x000FFFFFFFFFFFFFULL) == 0ULL;
}

static inline double make_qnan(void) {
    uint64_t u = 0x7FF8000000000000ULL;
    double d;
    memcpy(&d, &u, sizeof(d));
    return d;
}

#if defined(__aarch64__)
static inline float64x2_t neon_exp_2d(float64x2_t x) {
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi  = vdupq_n_f64(6.93147180369123816490e-01);
    const float64x2_t ln2_lo  = vdupq_n_f64(1.90821492927058770002e-10);
    const float64x2_t hi_lim  = vdupq_n_f64(709.782712893384);
    const float64x2_t lo_lim  = vdupq_n_f64(-745.1332191019412);

    float64x2_t xc = vminq_f64(vmaxq_f64(x, lo_lim), hi_lim);
    float64x2_t kd = vrndnq_f64(vmulq_f64(xc, inv_ln2));
    int64x2_t k = vcvtq_s64_f64(kd);
    float64x2_t r = vfmsq_f64(vfmsq_f64(xc, kd, ln2_hi), kd, ln2_lo);
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t p01 = vaddq_f64(vdupq_n_f64(1.0), r);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(0.5), r, vdupq_n_f64(1.0 / 6.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, vdupq_n_f64(1.0 / 120.0));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), r, vdupq_n_f64(1.0 / 5040.0));
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r, vdupq_n_f64(1.0 / 362880.0));
    float64x2_t pAB = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), r, vdupq_n_f64(1.0 / 39916800.0));
    float64x2_t pCD = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r, vdupq_n_f64(1.0 / 6227020800.0));

    float64x2_t q0 = vfmaq_f64(p01, p23, r2);
    float64x2_t q1 = vfmaq_f64(p45, p67, r2);
    float64x2_t q2 = vfmaq_f64(vfmaq_f64(p89, pAB, r2), pCD, r4);
    float64x2_t poly = vfmaq_f64(vfmaq_f64(q0, q1, r4), q2, r8);

    int64x2_t k1 = vshrq_n_s64(k, 1);
    int64x2_t k2 = vsubq_s64(k, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    float64x2_t res = vmulq_f64(vmulq_f64(poly, s1), s2);

    uint64x2_t m_ovf = vcgtq_f64(x, hi_lim);
    uint64x2_t m_unf = vcleq_f64(x, lo_lim);
    uint64x2_t m_nan = vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(x, x))));
    res = vbslq_f64(m_ovf, vdupq_n_f64(INFINITY), res);
    res = vbslq_f64(m_unf, vdupq_n_f64(0.0), res);
    res = vbslq_f64(m_nan, x, res);
    return res;
}

static inline void neon_exp_4d(float64x2_t x0, float64x2_t x1, float64x2_t *o0, float64x2_t *o1) {
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi  = vdupq_n_f64(6.93147180369123816490e-01);
    const float64x2_t ln2_lo  = vdupq_n_f64(1.90821492927058770002e-10);
    const float64x2_t hi_lim  = vdupq_n_f64(709.782712893384);
    const float64x2_t lo_lim  = vdupq_n_f64(-745.1332191019412);

    float64x2_t a0 = vminq_f64(vmaxq_f64(x0, lo_lim), hi_lim);
    float64x2_t a1 = vminq_f64(vmaxq_f64(x1, lo_lim), hi_lim);
    float64x2_t kd0 = vrndnq_f64(vmulq_f64(a0, inv_ln2));
    float64x2_t kd1 = vrndnq_f64(vmulq_f64(a1, inv_ln2));
    int64x2_t k0 = vcvtq_s64_f64(kd0);
    int64x2_t k1 = vcvtq_s64_f64(kd1);
    float64x2_t r0 = vfmsq_f64(vfmsq_f64(a0, kd0, ln2_hi), kd0, ln2_lo);
    float64x2_t r1 = vfmsq_f64(vfmsq_f64(a1, kd1, ln2_hi), kd1, ln2_lo);
    float64x2_t r2_0 = vmulq_f64(r0, r0), r2_1 = vmulq_f64(r1, r1);
    float64x2_t r4_0 = vmulq_f64(r2_0, r2_0), r4_1 = vmulq_f64(r2_1, r2_1);

    const float64x2_t c1 = vdupq_n_f64(1.0), c2 = vdupq_n_f64(0.5);
    const float64x2_t c3 = vdupq_n_f64(1.0 / 6.0), c4 = vdupq_n_f64(1.0 / 24.0);
    const float64x2_t c5 = vdupq_n_f64(1.0 / 120.0), c6 = vdupq_n_f64(1.0 / 720.0);
    const float64x2_t c7 = vdupq_n_f64(1.0 / 5040.0), c8 = vdupq_n_f64(1.0 / 40320.0);
    const float64x2_t c9 = vdupq_n_f64(1.0 / 362880.0), c10 = vdupq_n_f64(1.0 / 3628800.0);
    const float64x2_t c11 = vdupq_n_f64(1.0 / 39916800.0), c12 = vdupq_n_f64(1.0 / 479001600.0);
    const float64x2_t c13 = vdupq_n_f64(1.0 / 6227020800.0);

    float64x2_t p01_0 = vaddq_f64(c1, r0),       p01_1 = vaddq_f64(c1, r1);
    float64x2_t p23_0 = vfmaq_f64(c2, r0, c3),   p23_1 = vfmaq_f64(c2, r1, c3);
    float64x2_t p45_0 = vfmaq_f64(c4, r0, c5),   p45_1 = vfmaq_f64(c4, r1, c5);
    float64x2_t p67_0 = vfmaq_f64(c6, r0, c7),   p67_1 = vfmaq_f64(c6, r1, c7);
    float64x2_t p89_0 = vfmaq_f64(c8, r0, c9),   p89_1 = vfmaq_f64(c8, r1, c9);
    float64x2_t pAB_0 = vfmaq_f64(c10, r0, c11), pAB_1 = vfmaq_f64(c10, r1, c11);
    float64x2_t pCD_0 = vfmaq_f64(c12, r0, c13), pCD_1 = vfmaq_f64(c12, r1, c13);

    float64x2_t q0_0 = vfmaq_f64(p01_0, p23_0, r2_0), q0_1 = vfmaq_f64(p01_1, p23_1, r2_1);
    float64x2_t q1_0 = vfmaq_f64(p45_0, p67_0, r2_0), q1_1 = vfmaq_f64(p45_1, p67_1, r2_1);
    float64x2_t q2_0 = vfmaq_f64(vfmaq_f64(p89_0, pAB_0, r2_0), pCD_0, r4_0);
    float64x2_t q2_1 = vfmaq_f64(vfmaq_f64(p89_1, pAB_1, r2_1), pCD_1, r4_1);
    float64x2_t r8_0 = vmulq_f64(r4_0, r4_0), r8_1 = vmulq_f64(r4_1, r4_1);
    float64x2_t poly0 = vfmaq_f64(vfmaq_f64(q0_0, q1_0, r4_0), q2_0, r8_0);
    float64x2_t poly1 = vfmaq_f64(vfmaq_f64(q0_1, q1_1, r4_1), q2_1, r8_1);

    int64x2_t bias = vdupq_n_s64(1023);
    int64x2_t k0a = vshrq_n_s64(k0, 1), k0b = vsubq_s64(k0, k0a);
    int64x2_t k1a = vshrq_n_s64(k1, 1), k1b = vsubq_s64(k1, k1a);
    float64x2_t s0a = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k0a, bias), 52));
    float64x2_t s0b = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k0b, bias), 52));
    float64x2_t s1a = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1a, bias), 52));
    float64x2_t s1b = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1b, bias), 52));
    *o0 = vmulq_f64(vmulq_f64(poly0, s0a), s0b);
    *o1 = vmulq_f64(vmulq_f64(poly1, s1a), s1b);
}

static inline float64x2_t neon_ln_2d(float64x2_t x) {
    uint64x2_t u = vreinterpretq_u64_f64(x);
    uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    uint64x2_t mant_mask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    uint64x2_t one_bits = vdupq_n_u64(0x3FF0000000000000ULL);
    uint64x2_t is_sub = vceqq_u64(vandq_u64(u, exp_mask), vdupq_n_u64(0));

    float64x2_t x_scaled = vmulq_f64(x, vdupq_n_f64(18014398509481984.0)); /* 2^54 */
    float64x2_t xn = vbslq_f64(is_sub, x_scaled, x);
    float64x2_t exp_adj = vbslq_f64(is_sub, vdupq_n_f64(-54.0), vdupq_n_f64(0.0));

    uint64x2_t un = vreinterpretq_u64_f64(xn);
    int64x2_t e_int = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(vandq_u64(un, exp_mask), 52)),
                                vdupq_n_s64(1023));
    float64x2_t e = vaddq_f64(vcvtq_f64_s64(e_int), exp_adj);

    uint64x2_t m_bits = vorrq_u64(vandq_u64(un, mant_mask), one_bits);
    uint64x2_t gt_sqrt2 = vcgeq_u64(m_bits, vdupq_n_u64(0x3FF6A09E667F3BCDULL));
    m_bits = vsubq_u64(m_bits, vandq_u64(gt_sqrt2, vdupq_n_u64(0x0010000000000000ULL)));
    e = vaddq_f64(e, vbslq_f64(gt_sqrt2, vdupq_n_f64(1.0), vdupq_n_f64(0.0)));

    float64x2_t m = vreinterpretq_f64_u64(m_bits);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t s = vmulq_f64(z, z);
    float64x2_t s2 = vmulq_f64(s, s);
    float64x2_t s4 = vmulq_f64(s2, s2);
    float64x2_t s8 = vmulq_f64(s4, s4);

    float64x2_t p01 = vfmaq_f64(vdupq_n_f64(2.0 / 3.0), s, vdupq_n_f64(2.0 / 5.0));
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(2.0 / 7.0), s, vdupq_n_f64(2.0 / 9.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(2.0 / 11.0), s, vdupq_n_f64(2.0 / 13.0));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(2.0 / 15.0), s, vdupq_n_f64(2.0 / 17.0));
    float64x2_t poly = vfmaq_f64(vfmaq_f64(vfmaq_f64(p01, p23, s2),
                                           vfmaq_f64(p45, p67, s2), s4),
                                 vdupq_n_f64(2.0 / 19.0), s8);

    float64x2_t ln2_hi = vdupq_n_f64(6.93147180369123816490e-01);
    float64x2_t ln2_lo = vdupq_n_f64(1.90821492927058770002e-10);
    float64x2_t lo = vfmaq_f64(vmulq_f64(e, ln2_lo), vmulq_f64(z, s), poly);
    float64x2_t res = vfmaq_f64(vaddq_f64(vaddq_f64(z, z), lo), e, ln2_hi);

    uint64x2_t m_zero = vceqq_f64(x, vdupq_n_f64(0.0));
    uint64x2_t m_neg  = vcltq_f64(x, vdupq_n_f64(0.0));
    uint64x2_t m_inf  = vceqq_f64(x, vdupq_n_f64(INFINITY));
    uint64x2_t m_nan  = vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(x, x))));
    res = vbslq_f64(m_zero, vdupq_n_f64(-INFINITY), res);
    res = vbslq_f64(m_neg, vdupq_n_f64(NAN), res);
    res = vbslq_f64(m_inf, vdupq_n_f64(INFINITY), res);
    res = vbslq_f64(m_nan, x, res);
    return res;
}

static inline void neon_log1p_4d(float64x2_t u0, float64x2_t u1, float64x2_t *o0, float64x2_t *o1) {
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t s0 = vaddq_f64(one, u0), s1 = vaddq_f64(one, u1);
    float64x2_t d0 = vsubq_f64(s0, one), d1 = vsubq_f64(s1, one);

    const uint64x2_t exp_mask  = vdupq_n_u64(0x7FF0000000000000ULL);
    const uint64x2_t mant_mask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    const uint64x2_t one_bits  = vdupq_n_u64(0x3FF0000000000000ULL);
    const uint64x2_t sqrt2_b   = vdupq_n_u64(0x3FF6A09E667F3BCDULL);
    const uint64x2_t exp_step  = vdupq_n_u64(0x0010000000000000ULL);
    const int64x2_t  bias      = vdupq_n_s64(1023);

    uint64x2_t un0 = vreinterpretq_u64_f64(s0), un1 = vreinterpretq_u64_f64(s1);
    float64x2_t e0 = vcvtq_f64_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(vandq_u64(un0, exp_mask), 52)), bias));
    float64x2_t e1 = vcvtq_f64_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(vandq_u64(un1, exp_mask), 52)), bias));

    uint64x2_t mb0 = vorrq_u64(vandq_u64(un0, mant_mask), one_bits);
    uint64x2_t mb1 = vorrq_u64(vandq_u64(un1, mant_mask), one_bits);
    uint64x2_t gt0 = vcgeq_u64(mb0, sqrt2_b), gt1 = vcgeq_u64(mb1, sqrt2_b);
    mb0 = vsubq_u64(mb0, vandq_u64(gt0, exp_step));
    mb1 = vsubq_u64(mb1, vandq_u64(gt1, exp_step));
    e0 = vaddq_f64(e0, vbslq_f64(gt0, one, vdupq_n_f64(0.0)));
    e1 = vaddq_f64(e1, vbslq_f64(gt1, one, vdupq_n_f64(0.0)));

    float64x2_t m0 = vreinterpretq_f64_u64(mb0), m1 = vreinterpretq_f64_u64(mb1);
    float64x2_t z0 = vdivq_f64(vsubq_f64(m0, one), vaddq_f64(m0, one));
    float64x2_t z1 = vdivq_f64(vsubq_f64(m1, one), vaddq_f64(m1, one));
    float64x2_t sq0 = vmulq_f64(z0, z0), sq1 = vmulq_f64(z1, z1);
    float64x2_t s2_0 = vmulq_f64(sq0, sq0), s2_1 = vmulq_f64(sq1, sq1);
    float64x2_t s4_0 = vmulq_f64(s2_0, s2_0), s4_1 = vmulq_f64(s2_1, s2_1);

    const float64x2_t l1 = vdupq_n_f64(2.0 / 3.0), l2 = vdupq_n_f64(2.0 / 5.0);
    const float64x2_t l3 = vdupq_n_f64(2.0 / 7.0), l4 = vdupq_n_f64(2.0 / 9.0);
    const float64x2_t l5 = vdupq_n_f64(2.0 / 11.0), l6 = vdupq_n_f64(2.0 / 13.0);
    const float64x2_t l7 = vdupq_n_f64(2.0 / 15.0), l8 = vdupq_n_f64(2.0 / 17.0);
    const float64x2_t l9 = vdupq_n_f64(2.0 / 19.0);

    float64x2_t q0_0 = vfmaq_f64(vfmaq_f64(l1, sq0, l2), vfmaq_f64(l3, sq0, l4), s2_0);
    float64x2_t q0_1 = vfmaq_f64(vfmaq_f64(l1, sq1, l2), vfmaq_f64(l3, sq1, l4), s2_1);
    float64x2_t q1_0 = vfmaq_f64(vfmaq_f64(l5, sq0, l6), vfmaq_f64(l7, sq0, l8), s2_0);
    float64x2_t q1_1 = vfmaq_f64(vfmaq_f64(l5, sq1, l6), vfmaq_f64(l7, sq1, l8), s2_1);
    float64x2_t poly0 = vfmaq_f64(vfmaq_f64(q0_0, q1_0, s4_0), l9, vmulq_f64(s4_0, s4_0));
    float64x2_t poly1 = vfmaq_f64(vfmaq_f64(q0_1, q1_1, s4_1), l9, vmulq_f64(s4_1, s4_1));

    const float64x2_t ln2_hi = vdupq_n_f64(6.93147180369123816490e-01);
    const float64x2_t ln2_lo = vdupq_n_f64(1.90821492927058770002e-10);
    float64x2_t lo0 = vfmaq_f64(vmulq_f64(e0, ln2_lo), vmulq_f64(z0, sq0), poly0);
    float64x2_t lo1 = vfmaq_f64(vmulq_f64(e1, ln2_lo), vmulq_f64(z1, sq1), poly1);
    float64x2_t ln0 = vfmaq_f64(vaddq_f64(vaddq_f64(z0, z0), lo0), e0, ln2_hi);
    float64x2_t ln1 = vfmaq_f64(vaddq_f64(vaddq_f64(z1, z1), lo1), e1, ln2_hi);

    const float64x2_t th = vdupq_n_f64(1e-4);
    uint64x2_t t0 = vcltq_f64(vabsq_f64(u0), th), t1 = vcltq_f64(vabsq_f64(u1), th);
    float64x2_t sd0 = vbslq_f64(t0, one, d0), sd1 = vbslq_f64(t1, one, d1);
    float64x2_t g0 = vmulq_f64(ln0, vdivq_f64(u0, sd0));
    float64x2_t g1 = vmulq_f64(ln1, vdivq_f64(u1, sd1));

    const float64x2_t c_mhalf = vdupq_n_f64(-0.5), c_third = vdupq_n_f64(1.0 / 3.0);
    const float64x2_t c_mq = vdupq_n_f64(-0.25), c_fifth = vdupq_n_f64(0.2);
    float64x2_t tay0 = vmulq_f64(u0, vfmaq_f64(one, u0, vfmaq_f64(c_mhalf, u0, vfmaq_f64(c_third, u0, vfmaq_f64(c_mq, u0, c_fifth)))));
    float64x2_t tay1 = vmulq_f64(u1, vfmaq_f64(one, u1, vfmaq_f64(c_mhalf, u1, vfmaq_f64(c_third, u1, vfmaq_f64(c_mq, u1, c_fifth)))));
    *o0 = vbslq_f64(t0, tay0, g0);
    *o1 = vbslq_f64(t1, tay1, g1);
}

static inline float64x2_t neon_log1p_2d(float64x2_t u) {
    float64x2_t o0, o1;
    neon_log1p_4d(u, u, &o0, &o1);
    return o0;
}
#endif

static inline double exact_exp_s(double x) {
#if defined(__aarch64__)
    return vgetq_lane_f64(neon_exp_2d(vdupq_n_f64(x)), 0);
#else
    return exp(x);
#endif
}

static inline double exact_ln_s(double x) {
#if defined(__aarch64__)
    return vgetq_lane_f64(neon_ln_2d(vdupq_n_f64(x)), 0);
#else
    return log(x);
#endif
}

static inline double exact_log1p_s(double u) {
#if defined(__aarch64__)
    return vgetq_lane_f64(neon_log1p_2d(vdupq_n_f64(u)), 0);
#else
    return log1p(u);
#endif
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int chol_solve(int P, const double *A, const double *b, double *x, double *L) {
    for (int i = 0; i < P; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = A[i * P + j];
            for (int k = 0; k < j; k++) sum -= L[i * P + k] * L[j * P + k];
            if (i == j) {
                if (!(sum > 1e-18) || !is_finite_d(sum)) return -1;
                L[i * P + j] = sqrt(sum);
            } else {
                L[i * P + j] = sum / L[j * P + j];
            }
        }
    }
    for (int i = 0; i < P; i++) {
        double sum = b[i];
        for (int k = 0; k < i; k++) sum -= L[i * P + k] * x[k];
        x[i] = sum / L[i * P + i];
    }
    for (int i = P - 1; i >= 0; i--) {
        double sum = x[i];
        for (int k = i + 1; k < P; k++) sum -= L[k * P + i] * x[k];
        x[i] = sum / L[i * P + i];
    }
    return 0;
}

static int invert_spd(int P, const double *A, double *Ainv, double *L, double *rhs, double *col) {
    for (int i = 0; i < P; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = A[i * P + j];
            for (int k = 0; k < j; k++) sum -= L[i * P + k] * L[j * P + k];
            if (i == j) {
                if (!(sum > 1e-18) || !is_finite_d(sum)) return -1;
                L[i * P + j] = sqrt(sum);
            } else {
                L[i * P + j] = sum / L[j * P + j];
            }
        }
    }
    for (int c = 0; c < P; c++) {
        for (int i = 0; i < P; i++) rhs[i] = (i == c) ? 1.0 : 0.0;
        for (int i = 0; i < P; i++) {
            double sum = rhs[i];
            for (int k = 0; k < i; k++) sum -= L[i * P + k] * col[k];
            col[i] = sum / L[i * P + i];
        }
        for (int i = P - 1; i >= 0; i--) {
            double sum = col[i];
            for (int k = i + 1; k < P; k++) sum -= L[k * P + i] * col[k];
            col[i] = sum / L[i * P + i];
        }
        for (int i = 0; i < P; i++) Ainv[i * P + c] = col[i];
    }
    return 0;
}

typedef struct {
    size_t N, N_pad, K, G, S, B;
    int y_max;
    int has_singleton;
    size_t non_singleton_strata;
    double *y, *w, *z_bin;
    uint32_t *y_int;
    uint32_t *cluster_id, *stratum_of_cluster;
    double *X_col;
    size_t N_pos, N_pos_pad;
    double *y_pos, *w_pos;
    uint32_t *y_pos_int, *cl_pos, *pos_idx;
    double *X_pos_col;
    double *lfact, *A0, *A1, *A2; /* A0 stores raw_A0[j] - lfact[j]! */
    double *eta, *d_eta, *d_delta, *d2_ee, *d2_ed;
    double *tmp_eg0, *tmp_ez0, *tmp_p0, *tmp_m0;
    uint32_t *stratum_off, *stratum_cls;
    /* Pre-allocated inference & bootstrap scratch (allocated BEFORE timer, matching ARM64!) */
    double *Sg, *D_g, *diff_arr, *draws, *wb, *wb_pos, *mult, *col_vals;
    uint8_t *active;
    double *boot_se, *boot_lo, *boot_hi;
    /* Feature schema */
    int col_type[64];         /* 0=cont, 1=const, 2=binary, 3=quad_partner */
    uint64_t grp_mask[64];
    size_t quad_partner[64];
} Workspace;

static void build_alpha_tables(Workspace *ws, double alpha) {
    int cap = ws->y_max < TABLE_CAP ? ws->y_max : TABLE_CAP;
    ws->A0[0] = 0.0; ws->A1[0] = 0.0; ws->A2[0] = 0.0;
    double raw_a0 = 0.0;
    for (int j = 0; j < cap; j++) {
        double t = alpha * (double)j;
        double inv = 1.0 / (1.0 + t);
        raw_a0 += exact_log1p_s(t);
        ws->A0[j + 1] = raw_a0 - ws->lfact[j + 1];
        ws->A1[j + 1] = ws->A1[j] + t * inv;
        ws->A2[j + 1] = ws->A2[j] + t * inv * inv;
    }
}

static inline double get_lfact(const Workspace *ws, int yi) {
    if (yi <= TABLE_CAP) return ws->lfact[yi];
    double y = (double)yi;
    double inv_y = 1.0 / y;
    double inv_y2 = inv_y * inv_y;
    return (y + 0.5) * exact_ln_s(y) - y + 0.91893853320467274178
           + inv_y * ((1.0 / 12.0) + inv_y2 * ((-1.0 / 360.0) + inv_y2 * (1.0 / 1260.0)));
}

static inline void get_a_terms(const Workspace *ws, int yi, double alpha,
                               double *a0_sub_lf, double *a1, double *a2) {
    if (yi <= TABLE_CAP) { *a0_sub_lf = ws->A0[yi]; *a1 = ws->A1[yi]; *a2 = ws->A2[yi]; return; }
    double s0 = ws->A0[TABLE_CAP], s1 = ws->A1[TABLE_CAP], s2 = ws->A2[TABLE_CAP];
    for (int j = TABLE_CAP; j < yi; j++) {
        double t = alpha * (double)j;
        double inv = 1.0 / (1.0 + t);
        s0 += exact_ln_s((1.0 + t) / (double)(j + 1));
        s1 += t * inv;
        s2 += t * inv * inv;
    }
    *a0_sub_lf = s0; *a1 = s1; *a2 = s2;
}

static void detect_feature_schema(Workspace *ws) {
    size_t N = ws->N, Np = ws->N_pad, K = ws->K;
    for (size_t k = 0; k < K; k++) {
        ws->grp_mask[k] = 0;
        ws->quad_partner[k] = 0;
        const double *xk = ws->X_col + k * Np;
        double x0 = xk[0];
        int is_const = 1, is_bin = 1;
        for (size_t i = 0; i < N; i++) {
            double v = xk[i];
            if (v != x0) is_const = 0;
            if (v != 0.0 && v != 1.0) is_bin = 0;
        }
        ws->col_type[k] = is_const ? 1 : (is_bin ? 2 : 0);
    }
    for (size_t k = 0; k < K; k++) {
        if (ws->col_type[k] != 2) continue;
        uint64_t mask = 1ULL << k;
        const double *xk = ws->X_col + k * Np;
        for (size_t m = 0; m < K; m++) {
            if (m == k || ws->col_type[m] != 2) continue;
            const double *xm = ws->X_col + m * Np;
            int disj = 1;
            for (size_t i = 0; i < N; i++) {
                if (xk[i] != 0.0 && xm[i] != 0.0) { disj = 0; break; }
            }
            if (disj) mask |= (1ULL << m);
        }
        ws->grp_mask[k] = mask;
    }
    for (size_t k = 1; k < K; k++) {
        if (ws->col_type[k] != 0 || ws->col_type[k - 1] != 0) continue;
        const double *xp = ws->X_col + (k - 1) * Np;
        const double *xk = ws->X_col + k * Np;
        int is_sq = 1;
        for (size_t i = 0; i < N; i++) {
            double x2 = xp[i] * xp[i];
            if (fabs(xk[i] - x2) > 1e-12 * (1.0 + x2)) { is_sq = 0; break; }
        }
        if (is_sq) {
            ws->quad_partner[k - 1] = k;
            ws->col_type[k] = 3;
        }
    }
}

/* Single-pass 8-double compute_eta_simd (matches ARM64 compute_eta_neon!) */
static void compute_eta_simd(size_t Np, size_t K, const double *restrict X_col,
                             const double *restrict beta, double *restrict eta) {
#if defined(__aarch64__)
    for (size_t i = 0; i < Np; i += 8) {
        float64x2_t b0 = vdupq_n_f64(beta[0]);
        float64x2_t a0 = vmulq_f64(b0, vld1q_f64(X_col + i + 0));
        float64x2_t a1 = vmulq_f64(b0, vld1q_f64(X_col + i + 2));
        float64x2_t a2 = vmulq_f64(b0, vld1q_f64(X_col + i + 4));
        float64x2_t a3 = vmulq_f64(b0, vld1q_f64(X_col + i + 6));
        for (size_t k = 1; k < K; k++) {
            float64x2_t bk = vdupq_n_f64(beta[k]);
            const double *xk = X_col + k * Np + i;
            a0 = vfmaq_f64(a0, bk, vld1q_f64(xk + 0));
            a1 = vfmaq_f64(a1, bk, vld1q_f64(xk + 2));
            a2 = vfmaq_f64(a2, bk, vld1q_f64(xk + 4));
            a3 = vfmaq_f64(a3, bk, vld1q_f64(xk + 6));
        }
        vst1q_f64(eta + i + 0, a0);
        vst1q_f64(eta + i + 2, a1);
        vst1q_f64(eta + i + 4, a2);
        vst1q_f64(eta + i + 6, a3);
    }
#else
    for (size_t i = 0; i < Np; i++) eta[i] = 0.0;
    for (size_t k = 0; k < K; k++) {
        double bk = beta[k];
        const double *xk = X_col + k * Np;
        for (size_t i = 0; i < Np; i++) eta[i] += bk * xk[i];
    }
#endif
}

static double dot_simd(size_t Np, const double *restrict a, const double *restrict b) {
#if defined(__aarch64__)
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
    for (size_t i = 0; i < Np; i += 8) {
        s0 = vfmaq_f64(s0, vld1q_f64(a + i + 0), vld1q_f64(b + i + 0));
        s1 = vfmaq_f64(s1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        s2 = vfmaq_f64(s2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        s3 = vfmaq_f64(s3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }
    return vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
#else
    double s = 0.0;
    for (size_t i = 0; i < Np; i++) s += a[i] * b[i];
    return s;
#endif
}

/* Fused 4-column dot product (matches ARM64 dot4_cols_neon!) */
static void dot4_cols_simd(size_t Np, size_t K, const double *restrict X_col,
                           const double *restrict vec, double *restrict out) {
#if defined(__aarch64__)
    size_t k = 0;
    for (; k + 4 <= K; k += 4) {
        const double *x0 = X_col + (k + 0) * Np;
        const double *x1 = X_col + (k + 1) * Np;
        const double *x2 = X_col + (k + 2) * Np;
        const double *x3 = X_col + (k + 3) * Np;
        float64x2_t a0 = vdupq_n_f64(0.0), b0 = vdupq_n_f64(0.0);
        float64x2_t a1 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
        float64x2_t a2 = vdupq_n_f64(0.0), b2 = vdupq_n_f64(0.0);
        float64x2_t a3 = vdupq_n_f64(0.0), b3 = vdupq_n_f64(0.0);
        for (size_t i = 0; i < Np; i += 4) {
            float64x2_t v0 = vld1q_f64(vec + i + 0);
            float64x2_t v1 = vld1q_f64(vec + i + 2);
            a0 = vfmaq_f64(a0, v0, vld1q_f64(x0 + i + 0)); b0 = vfmaq_f64(b0, v1, vld1q_f64(x0 + i + 2));
            a1 = vfmaq_f64(a1, v0, vld1q_f64(x1 + i + 0)); b1 = vfmaq_f64(b1, v1, vld1q_f64(x1 + i + 2));
            a2 = vfmaq_f64(a2, v0, vld1q_f64(x2 + i + 0)); b2 = vfmaq_f64(b2, v1, vld1q_f64(x2 + i + 2));
            a3 = vfmaq_f64(a3, v0, vld1q_f64(x3 + i + 0)); b3 = vfmaq_f64(b3, v1, vld1q_f64(x3 + i + 2));
        }
        out[k + 0] = vaddvq_f64(vaddq_f64(a0, b0));
        out[k + 1] = vaddvq_f64(vaddq_f64(a1, b1));
        out[k + 2] = vaddvq_f64(vaddq_f64(a2, b2));
        out[k + 3] = vaddvq_f64(vaddq_f64(a3, b3));
    }
    for (; k < K; k++) out[k] = dot_simd(Np, vec, X_col + k * Np);
#else
    for (size_t k = 0; k < K; k++) out[k] = dot_simd(Np, vec, X_col + k * Np);
#endif
}

/* 4x4 register-blocked symmetric Gram matrix (matches ARM64 gram_4x4_neon!) */
static void weighted_gram_simd(size_t Np, size_t K, size_t P, const double *restrict X_col,
                               const double *restrict w_h, double *restrict negH) {
#if defined(__aarch64__)
    size_t K4 = K & ~(size_t)3;
    for (size_t a = 0; a < K4; a += 4) {
        /* Diagonal 4x4 tile (a, a): 10 accumulators */
        {
            const double *xa0 = X_col + (a + 0) * Np;
            const double *xa1 = X_col + (a + 1) * Np;
            const double *xa2 = X_col + (a + 2) * Np;
            const double *xa3 = X_col + (a + 3) * Np;
            float64x2_t p00 = vdupq_n_f64(0.0), p01 = vdupq_n_f64(0.0), p02 = vdupq_n_f64(0.0), p03 = vdupq_n_f64(0.0);
            float64x2_t p11 = vdupq_n_f64(0.0), p12 = vdupq_n_f64(0.0), p13 = vdupq_n_f64(0.0);
            float64x2_t p22 = vdupq_n_f64(0.0), p23 = vdupq_n_f64(0.0), p33 = vdupq_n_f64(0.0);
            for (size_t t = 0; t < Np; t += 4) {
                float64x2_t u0 = vld1q_f64(w_h + t);
                float64x2_t x0 = vld1q_f64(xa0 + t), x1 = vld1q_f64(xa1 + t);
                float64x2_t x2 = vld1q_f64(xa2 + t), x3 = vld1q_f64(xa3 + t);
                float64x2_t r0 = vmulq_f64(x0, u0), r1 = vmulq_f64(x1, u0);
                float64x2_t r2 = vmulq_f64(x2, u0), r3 = vmulq_f64(x3, u0);
                p00 = vfmaq_f64(p00, r0, x0); p01 = vfmaq_f64(p01, r0, x1);
                p02 = vfmaq_f64(p02, r0, x2); p03 = vfmaq_f64(p03, r0, x3);
                p11 = vfmaq_f64(p11, r1, x1); p12 = vfmaq_f64(p12, r1, x2); p13 = vfmaq_f64(p13, r1, x3);
                p22 = vfmaq_f64(p22, r2, x2); p23 = vfmaq_f64(p23, r2, x3);
                p33 = vfmaq_f64(p33, r3, x3);

                float64x2_t u1 = vld1q_f64(w_h + t + 2);
                x0 = vld1q_f64(xa0 + t + 2); x1 = vld1q_f64(xa1 + t + 2);
                x2 = vld1q_f64(xa2 + t + 2); x3 = vld1q_f64(xa3 + t + 2);
                r0 = vmulq_f64(x0, u1); r1 = vmulq_f64(x1, u1);
                r2 = vmulq_f64(x2, u1); r3 = vmulq_f64(x3, u1);
                p00 = vfmaq_f64(p00, r0, x0); p01 = vfmaq_f64(p01, r0, x1);
                p02 = vfmaq_f64(p02, r0, x2); p03 = vfmaq_f64(p03, r0, x3);
                p11 = vfmaq_f64(p11, r1, x1); p12 = vfmaq_f64(p12, r1, x2); p13 = vfmaq_f64(p13, r1, x3);
                p22 = vfmaq_f64(p22, r2, x2); p23 = vfmaq_f64(p23, r2, x3);
                p33 = vfmaq_f64(p33, r3, x3);
            }
            negH[(a+0)*P+a+0] = vaddvq_f64(p00);
            negH[(a+0)*P+a+1] = negH[(a+1)*P+a+0] = vaddvq_f64(p01);
            negH[(a+0)*P+a+2] = negH[(a+2)*P+a+0] = vaddvq_f64(p02);
            negH[(a+0)*P+a+3] = negH[(a+3)*P+a+0] = vaddvq_f64(p03);
            negH[(a+1)*P+a+1] = vaddvq_f64(p11);
            negH[(a+1)*P+a+2] = negH[(a+2)*P+a+1] = vaddvq_f64(p12);
            negH[(a+1)*P+a+3] = negH[(a+3)*P+a+1] = vaddvq_f64(p13);
            negH[(a+2)*P+a+2] = vaddvq_f64(p22);
            negH[(a+2)*P+a+3] = negH[(a+3)*P+a+2] = vaddvq_f64(p23);
            negH[(a+3)*P+a+3] = vaddvq_f64(p33);
        }
        /* Off-diagonal 4x4 tiles (a, b): 16 accumulators */
        for (size_t b = a + 4; b < K4; b += 4) {
            const double *xa0 = X_col + (a + 0) * Np, *xa1 = X_col + (a + 1) * Np;
            const double *xa2 = X_col + (a + 2) * Np, *xa3 = X_col + (a + 3) * Np;
            const double *xb0 = X_col + (b + 0) * Np, *xb1 = X_col + (b + 1) * Np;
            const double *xb2 = X_col + (b + 2) * Np, *xb3 = X_col + (b + 3) * Np;
            float64x2_t p00 = vdupq_n_f64(0.0), p01 = vdupq_n_f64(0.0), p02 = vdupq_n_f64(0.0), p03 = vdupq_n_f64(0.0);
            float64x2_t p10 = vdupq_n_f64(0.0), p11 = vdupq_n_f64(0.0), p12 = vdupq_n_f64(0.0), p13 = vdupq_n_f64(0.0);
            float64x2_t p20 = vdupq_n_f64(0.0), p21 = vdupq_n_f64(0.0), p22 = vdupq_n_f64(0.0), p23 = vdupq_n_f64(0.0);
            float64x2_t p30 = vdupq_n_f64(0.0), p31 = vdupq_n_f64(0.0), p32 = vdupq_n_f64(0.0), p33 = vdupq_n_f64(0.0);
            for (size_t t = 0; t < Np; t += 4) {
                float64x2_t u0 = vld1q_f64(w_h + t);
                float64x2_t r0 = vmulq_f64(vld1q_f64(xa0 + t), u0), r1 = vmulq_f64(vld1q_f64(xa1 + t), u0);
                float64x2_t r2 = vmulq_f64(vld1q_f64(xa2 + t), u0), r3 = vmulq_f64(vld1q_f64(xa3 + t), u0);
                float64x2_t y0 = vld1q_f64(xb0 + t), y1 = vld1q_f64(xb1 + t);
                float64x2_t y2 = vld1q_f64(xb2 + t), y3 = vld1q_f64(xb3 + t);
                p00 = vfmaq_f64(p00, r0, y0); p01 = vfmaq_f64(p01, r0, y1); p02 = vfmaq_f64(p02, r0, y2); p03 = vfmaq_f64(p03, r0, y3);
                p10 = vfmaq_f64(p10, r1, y0); p11 = vfmaq_f64(p11, r1, y1); p12 = vfmaq_f64(p12, r1, y2); p13 = vfmaq_f64(p13, r1, y3);
                p20 = vfmaq_f64(p20, r2, y0); p21 = vfmaq_f64(p21, r2, y1); p22 = vfmaq_f64(p22, r2, y2); p23 = vfmaq_f64(p23, r2, y3);
                p30 = vfmaq_f64(p30, r3, y0); p31 = vfmaq_f64(p31, r3, y1); p32 = vfmaq_f64(p32, r3, y2); p33 = vfmaq_f64(p33, r3, y3);

                float64x2_t u1 = vld1q_f64(w_h + t + 2);
                r0 = vmulq_f64(vld1q_f64(xa0 + t + 2), u1); r1 = vmulq_f64(vld1q_f64(xa1 + t + 2), u1);
                r2 = vmulq_f64(vld1q_f64(xa2 + t + 2), u1); r3 = vmulq_f64(vld1q_f64(xa3 + t + 2), u1);
                y0 = vld1q_f64(xb0 + t + 2); y1 = vld1q_f64(xb1 + t + 2);
                y2 = vld1q_f64(xb2 + t + 2); y3 = vld1q_f64(xb3 + t + 2);
                p00 = vfmaq_f64(p00, r0, y0); p01 = vfmaq_f64(p01, r0, y1); p02 = vfmaq_f64(p02, r0, y2); p03 = vfmaq_f64(p03, r0, y3);
                p10 = vfmaq_f64(p10, r1, y0); p11 = vfmaq_f64(p11, r1, y1); p12 = vfmaq_f64(p12, r1, y2); p13 = vfmaq_f64(p13, r1, y3);
                p20 = vfmaq_f64(p20, r2, y0); p21 = vfmaq_f64(p21, r2, y1); p22 = vfmaq_f64(p22, r2, y2); p23 = vfmaq_f64(p23, r2, y3);
                p30 = vfmaq_f64(p30, r3, y0); p31 = vfmaq_f64(p31, r3, y1); p32 = vfmaq_f64(p32, r3, y2); p33 = vfmaq_f64(p33, r3, y3);
            }
            negH[(a+0)*P+b+0] = negH[(b+0)*P+a+0] = vaddvq_f64(p00);
            negH[(a+0)*P+b+1] = negH[(b+1)*P+a+0] = vaddvq_f64(p01);
            negH[(a+0)*P+b+2] = negH[(b+2)*P+a+0] = vaddvq_f64(p02);
            negH[(a+0)*P+b+3] = negH[(b+3)*P+a+0] = vaddvq_f64(p03);
            negH[(a+1)*P+b+0] = negH[(b+0)*P+a+1] = vaddvq_f64(p10);
            negH[(a+1)*P+b+1] = negH[(b+1)*P+a+1] = vaddvq_f64(p11);
            negH[(a+1)*P+b+2] = negH[(b+2)*P+a+1] = vaddvq_f64(p12);
            negH[(a+1)*P+b+3] = negH[(b+3)*P+a+1] = vaddvq_f64(p13);
            negH[(a+2)*P+b+0] = negH[(b+0)*P+a+2] = vaddvq_f64(p20);
            negH[(a+2)*P+b+1] = negH[(b+1)*P+a+2] = vaddvq_f64(p21);
            negH[(a+2)*P+b+2] = negH[(b+2)*P+a+2] = vaddvq_f64(p22);
            negH[(a+2)*P+b+3] = negH[(b+3)*P+a+2] = vaddvq_f64(p23);
            negH[(a+3)*P+b+0] = negH[(b+0)*P+a+3] = vaddvq_f64(p30);
            negH[(a+3)*P+b+1] = negH[(b+1)*P+a+3] = vaddvq_f64(p31);
            negH[(a+3)*P+b+2] = negH[(b+2)*P+a+3] = vaddvq_f64(p32);
            negH[(a+3)*P+b+3] = negH[(b+3)*P+a+3] = vaddvq_f64(p33);
        }
    }
    for (size_t b = K4; b < K; b++) {
        const double *xb = X_col + b * Np;
        for (size_t a = 0; a <= b; a++) {
            const double *xa = X_col + a * Np;
            float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
            for (size_t i = 0; i < Np; i += 4) {
                s0 = vfmaq_f64(s0, vmulq_f64(vld1q_f64(w_h + i), vld1q_f64(xa + i)), vld1q_f64(xb + i));
                s1 = vfmaq_f64(s1, vmulq_f64(vld1q_f64(w_h + i + 2), vld1q_f64(xa + i + 2)), vld1q_f64(xb + i + 2));
            }
            double h = vaddvq_f64(vaddq_f64(s0, s1));
            negH[a * P + b] = negH[b * P + a] = h;
        }
    }
#else
    for (size_t a = 0; a < K; a++) {
        const double *xa = X_col + a * Np;
        for (size_t b = a; b < K; b++) {
            const double *xb = X_col + b * Np;
            double h = 0.0;
            for (size_t i = 0; i < Np; i++) h += w_h[i] * xa[i] * xb[i];
            negH[a * P + b] = negH[b * P + a] = h;
        }
    }
#endif
}

static void eval_poisson(Workspace *restrict ws, const double *restrict beta, const double *restrict w,
                         int need_hess, double *restrict ll_out, double *restrict grad, double *restrict negH) {
    size_t Np = ws->N_pad, K = ws->K;
    compute_eta_simd(Np, K, ws->X_col, beta, ws->eta);
    double ll = 0.0;
#if defined(__aarch64__)
    float64x2_t ll0 = vdupq_n_f64(0.0), ll1 = vdupq_n_f64(0.0);
    float64x2_t lim_hi = vdupq_n_f64(30.0), lim_lo = vdupq_n_f64(-30.0);
    int fast_tbl = (ws->y_max <= TABLE_CAP);
    const double *restrict eta_p = ws->eta;
    const double *restrict y_p = ws->y;
    const uint32_t *restrict y_int_p = ws->y_int;
    const double *restrict lfact_p = ws->lfact;
    double *restrict d_eta_p = ws->d_eta;
    double *restrict d2_ee_p = ws->d2_ee;
    for (size_t i = 0; i < Np; i += 4) {
        float64x2_t e0 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i), lim_lo), lim_hi);
        float64x2_t e1 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i + 2), lim_lo), lim_hi);
        float64x2_t mu0, mu1;
        neon_exp_4d(e0, e1, &mu0, &mu1);
        float64x2_t w0 = vld1q_f64(w + i), w1 = vld1q_f64(w + i + 2);
        float64x2_t y0 = vld1q_f64(y_p + i), y1 = vld1q_f64(y_p + i + 2);
        float64x2_t lf0, lf1;
        if (fast_tbl) {
            lf0 = (float64x2_t){ lfact_p[y_int_p[i]], lfact_p[y_int_p[i + 1]] };
            lf1 = (float64x2_t){ lfact_p[y_int_p[i + 2]], lfact_p[y_int_p[i + 3]] };
        } else {
            lf0 = (float64x2_t){ get_lfact(ws, (int)y_int_p[i]), get_lfact(ws, (int)y_int_p[i + 1]) };
            lf1 = (float64x2_t){ get_lfact(ws, (int)y_int_p[i + 2]), get_lfact(ws, (int)y_int_p[i + 3]) };
        }
        ll0 = vfmaq_f64(ll0, w0, vsubq_f64(vsubq_f64(vmulq_f64(y0, e0), mu0), lf0));
        ll1 = vfmaq_f64(ll1, w1, vsubq_f64(vsubq_f64(vmulq_f64(y1, e1), mu1), lf1));
        vst1q_f64(d_eta_p + i, vmulq_f64(w0, vsubq_f64(y0, mu0)));
        vst1q_f64(d_eta_p + i + 2, vmulq_f64(w1, vsubq_f64(y1, mu1)));
        if (need_hess) {
            vst1q_f64(d2_ee_p + i, vmulq_f64(w0, mu0));
            vst1q_f64(d2_ee_p + i + 2, vmulq_f64(w1, mu1));
        }
    }
    ll = vaddvq_f64(vaddq_f64(ll0, ll1));
#else
    for (size_t i = 0; i < ws->N; i++) {
        double e = ws->eta[i];
        if (e > 30.0) e = 30.0;
        if (e < -30.0) e = -30.0;
        double mu = exact_exp_s(e);
        double wi = w[i], yi = ws->y[i];
        ll += wi * (yi * e - mu - get_lfact(ws, (int)ws->y_int[i]));
        ws->d_eta[i] = wi * (yi - mu);
        if (need_hess) ws->d2_ee[i] = wi * mu;
    }
#endif
    *ll_out = ll;
    dot4_cols_simd(Np, K, ws->X_col, ws->d_eta, grad);
    if (need_hess) weighted_gram_simd(Np, K, K, ws->X_col, ws->d2_ee, negH);
}

static void eval_nb2(Workspace *restrict ws, const double *restrict theta, const double *restrict w,
                     int need_hess, double *restrict ll_out, double *restrict grad, double *restrict negH) {
    size_t Np = ws->N_pad, K = ws->K, P = K + 1;
    double delta = theta[K];
    double alpha = exact_exp_s(delta);
    double inv_a = 1.0 / alpha;
    build_alpha_tables(ws, alpha);
    compute_eta_simd(Np, K, ws->X_col, theta, ws->eta);

    double ll = 0.0, gd = 0.0, nh_dd = 0.0;
#if defined(__aarch64__)
    float64x2_t v_ll = vdupq_n_f64(0.0), v_gd = vdupq_n_f64(0.0), v_nh = vdupq_n_f64(0.0);
    float64x2_t va = vdupq_n_f64(alpha), vinva = vdupq_n_f64(inv_a), vone = vdupq_n_f64(1.0);
    float64x2_t lim_hi = vdupq_n_f64(30.0), lim_lo = vdupq_n_f64(-30.0);
    int fast_tbl = (ws->y_max <= TABLE_CAP);
    const double *restrict eta_p = ws->eta;
    const double *restrict y_p = ws->y;
    const uint32_t *restrict y_int_p = ws->y_int;
    const double *restrict A0_p = ws->A0;
    const double *restrict A1_p = ws->A1;
    const double *restrict A2_p = ws->A2;
    double *restrict d_eta_p = ws->d_eta;
    double *restrict d_delta_p = ws->d_delta;
    double *restrict d2_ee_p = ws->d2_ee;
    double *restrict d2_ed_p = ws->d2_ed;
    for (size_t i = 0; i < Np; i += 4) {
        float64x2_t e0 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i), lim_lo), lim_hi);
        float64x2_t e1 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i + 2), lim_lo), lim_hi);
        float64x2_t mu0, mu1, L0, L1;
        neon_exp_4d(e0, e1, &mu0, &mu1);
        float64x2_t am0 = vmulq_f64(va, mu0), am1 = vmulq_f64(va, mu1);
        neon_log1p_4d(am0, am1, &L0, &L1);

        float64x2_t es[2] = { e0, e1 }, mus[2] = { mu0, mu1 }, ams[2] = { am0, am1 }, Ls[2] = { L0, L1 };
        for (int h = 0; h < 2; h++) {
            size_t idx = i + (size_t)(h * 2);
            float64x2_t wi = vld1q_f64(w + idx);
            float64x2_t yi = vld1q_f64(y_p + idx);
            float64x2_t va0, va1, va2;
            if (fast_tbl) {
                uint32_t y0 = y_int_p[idx], y1 = y_int_p[idx + 1];
                va0 = (float64x2_t){ A0_p[y0], A0_p[y1] };
                va1 = (float64x2_t){ A1_p[y0], A1_p[y1] };
                va2 = (float64x2_t){ A2_p[y0], A2_p[y1] };
            } else {
                double a00, a10, a20, a01, a11, a21;
                get_a_terms(ws, (int)y_int_p[idx], alpha, &a00, &a10, &a20);
                get_a_terms(ws, (int)y_int_p[idx + 1], alpha, &a01, &a11, &a21);
                va0 = (float64x2_t){ a00, a01 };
                va1 = (float64x2_t){ a10, a11 };
                va2 = (float64x2_t){ a20, a21 };
            }
            float64x2_t q = vdivq_f64(vone, vaddq_f64(vone, ams[h]));
            float64x2_t ymm = vsubq_f64(yi, mus[h]);
            float64x2_t opay = vfmaq_f64(vone, va, yi);
            float64x2_t invaL = vmulq_f64(vinva, Ls[h]);

            float64x2_t lli = vfmsq_f64(vfmaq_f64(va0, yi, es[h]), vaddq_f64(yi, vinva), Ls[h]);
            v_ll = vfmaq_f64(v_ll, wi, lli);

            float64x2_t de = vmulq_f64(q, ymm);
            float64x2_t dd = vfmsq_f64(vaddq_f64(va1, invaL), vmulq_f64(mus[h], opay), q);
            vst1q_f64(d_eta_p + idx, vmulq_f64(wi, de));
            vst1q_f64(d_delta_p + idx, vmulq_f64(wi, dd));
            v_gd = vfmaq_f64(v_gd, wi, dd);

            if (need_hess) {
                float64x2_t q2 = vmulq_f64(q, q);
                float64x2_t d2ee = vmulq_f64(vmulq_f64(mus[h], opay), q2);
                float64x2_t d2ed = vmulq_f64(vmulq_f64(ams[h], ymm), q2);
                float64x2_t d2dd = vsubq_f64(vaddq_f64(invaL, d2ed), vfmaq_f64(va2, mus[h], q));
                vst1q_f64(d2_ee_p + idx, vmulq_f64(wi, d2ee));
                vst1q_f64(d2_ed_p + idx, vmulq_f64(wi, d2ed));
                v_nh = vfmaq_f64(v_nh, wi, d2dd);
            }
        }
    }
    ll = vaddvq_f64(v_ll);
    gd = vaddvq_f64(v_gd);
    nh_dd = vaddvq_f64(v_nh);
#else
    for (size_t i = 0; i < ws->N; i++) {
        double wi = w[i];
        if (wi == 0.0) { ws->d_eta[i] = ws->d_delta[i] = ws->d2_ee[i] = ws->d2_ed[i] = 0.0; continue; }
        double e = ws->eta[i];
        if (e > 30.0) e = 30.0;
        if (e < -30.0) e = -30.0;
        double mu = exact_exp_s(e), yi = ws->y[i];
        int yint = (int)ws->y_int[i];
        double a0, a1, a2; get_a_terms(ws, yint, alpha, &a0, &a1, &a2);
        double am = alpha * mu, L = exact_log1p_s(am), q = 1.0 / (1.0 + am);
        ll += wi * (a0 + yi * e - (yi + inv_a) * L);
        ws->d_eta[i] = wi * q * (yi - mu);
        double dd = a1 + inv_a * L - mu * (1.0 + alpha * yi) * q;
        ws->d_delta[i] = wi * dd; gd += wi * dd;
        if (need_hess) {
            double q2 = q * q;
            ws->d2_ee[i] = wi * mu * (1.0 + alpha * yi) * q2;
            double d2ed = alpha * mu * (yi - mu) * q2;
            ws->d2_ed[i] = wi * d2ed;
            nh_dd += wi * (inv_a * L + d2ed - a2 - mu * q);
        }
    }
#endif
    *ll_out = ll;
    grad[K] = gd;
    dot4_cols_simd(Np, K, ws->X_col, ws->d_eta, grad);
    if (need_hess) {
        weighted_gram_simd(Np, K, P, ws->X_col, ws->d2_ee, negH);
        double hed[64];
        dot4_cols_simd(Np, K, ws->X_col, ws->d2_ed, hed);
        for (size_t a = 0; a < K; a++) {
            negH[a * P + K] = hed[a];
            negH[K * P + a] = hed[a];
        }
        negH[K * P + K] = nh_dd;
    }
}

static void eval_logit(Workspace *restrict ws, const double *restrict gamma, const double *restrict w,
                       int need_hess, double *restrict ll_out, double *restrict grad, double *restrict negH) {
    size_t Np = ws->N_pad, K = ws->K;
    compute_eta_simd(Np, K, ws->X_col, gamma, ws->eta);
    double ll = 0.0;
#if defined(__aarch64__)
    float64x2_t ll0 = vdupq_n_f64(0.0), ll1 = vdupq_n_f64(0.0);
    float64x2_t vone = vdupq_n_f64(1.0), vzero = vdupq_n_f64(0.0);
    float64x2_t lim_hi = vdupq_n_f64(35.0), lim_lo = vdupq_n_f64(-35.0);
    const double *restrict eta_p = ws->eta;
    const double *restrict z_bin_p = ws->z_bin;
    double *restrict d_eta_p = ws->d_eta;
    double *restrict d2_ee_p = ws->d2_ee;
    for (size_t i = 0; i < Np; i += 4) {
        float64x2_t e0 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i), lim_lo), lim_hi);
        float64x2_t e1 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i + 2), lim_lo), lim_hi);
        float64x2_t em0, em1, L0, L1;
        neon_exp_4d(vnegq_f64(vabsq_f64(e0)), vnegq_f64(vabsq_f64(e1)), &em0, &em1);
        neon_log1p_4d(em0, em1, &L0, &L1);

        float64x2_t p0 = vdivq_f64(vbslq_f64(vcgeq_f64(e0, vzero), vone, em0), vaddq_f64(vone, em0));
        float64x2_t p1 = vdivq_f64(vbslq_f64(vcgeq_f64(e1, vzero), vone, em1), vaddq_f64(vone, em1));
        float64x2_t w0 = vld1q_f64(w + i), w1 = vld1q_f64(w + i + 2);
        float64x2_t z0 = vld1q_f64(z_bin_p + i), z1 = vld1q_f64(z_bin_p + i + 2);

        ll0 = vfmaq_f64(ll0, w0, vsubq_f64(vsubq_f64(vmulq_f64(z0, e0), vmaxq_f64(e0, vzero)), L0));
        ll1 = vfmaq_f64(ll1, w1, vsubq_f64(vsubq_f64(vmulq_f64(z1, e1), vmaxq_f64(e1, vzero)), L1));
        vst1q_f64(d_eta_p + i, vmulq_f64(w0, vsubq_f64(z0, p0)));
        vst1q_f64(d_eta_p + i + 2, vmulq_f64(w1, vsubq_f64(z1, p1)));
        if (need_hess) {
            vst1q_f64(d2_ee_p + i, vmulq_f64(w0, vmulq_f64(p0, vsubq_f64(vone, p0))));
            vst1q_f64(d2_ee_p + i + 2, vmulq_f64(w1, vmulq_f64(p1, vsubq_f64(vone, p1))));
        }
    }
    ll = vaddvq_f64(vaddq_f64(ll0, ll1));
#else
    for (size_t i = 0; i < ws->N; i++) {
        double wi = w[i];
        double e = ws->eta[i];
        if (e > 35.0) e = 35.0;
        if (e < -35.0) e = -35.0;
        double ae = fabs(e), em = exact_exp_s(-ae);
        double p = e >= 0.0 ? (1.0 / (1.0 + em)) : (em / (1.0 + em));
        double zi = ws->z_bin[i];
        ll += wi * (zi * e - (e >= 0.0 ? e : 0.0) - exact_log1p_s(em));
        ws->d_eta[i] = wi * (zi - p);
        if (need_hess) ws->d2_ee[i] = wi * p * (1.0 - p);
    }
#endif
    *ll_out = ll;
    dot4_cols_simd(Np, K, ws->X_col, ws->d_eta, grad);
    if (need_hess) weighted_gram_simd(Np, K, K, ws->X_col, ws->d2_ee, negH);
}

static void eval_ztnb2(Workspace *restrict ws, const double *restrict theta, const double *restrict w_pos,
                       int need_hess, double *restrict ll_out, double *restrict grad, double *restrict negH) {
    size_t Np = ws->N_pos_pad, K = ws->K, P = K + 1;
    double delta = theta[K];
    double alpha = exact_exp_s(delta);
    double inv_a = 1.0 / alpha;
    build_alpha_tables(ws, alpha);
    compute_eta_simd(Np, K, ws->X_pos_col, theta, ws->eta);

    double ll = 0.0, gd = 0.0, nh_dd = 0.0;
#if defined(__aarch64__)
    float64x2_t v_ll = vdupq_n_f64(0.0), v_gd = vdupq_n_f64(0.0), v_nh = vdupq_n_f64(0.0);
    float64x2_t va = vdupq_n_f64(alpha), vinva = vdupq_n_f64(inv_a);
    float64x2_t vone = vdupq_n_f64(1.0), vzero = vdupq_n_f64(0.0);
    float64x2_t lim_hi = vdupq_n_f64(30.0), lim_lo = vdupq_n_f64(-30.0);
    float64x2_t u_big = vdupq_n_f64(40.0), u_tiny = vdupq_n_f64(1e-4);
    int fast_tbl = (ws->y_max <= TABLE_CAP);
    const double *restrict eta_p = ws->eta;
    const double *restrict y_pos_p = ws->y_pos;
    const uint32_t *restrict y_pos_int_p = ws->y_pos_int;
    const double *restrict A0_p = ws->A0;
    const double *restrict A1_p = ws->A1;
    const double *restrict A2_p = ws->A2;
    double *restrict d_eta_p = ws->d_eta;
    double *restrict d_delta_p = ws->d_delta;
    double *restrict d2_ee_p = ws->d2_ee;
    double *restrict d2_ed_p = ws->d2_ed;

    for (size_t i = 0; i < Np; i += 4) {
        float64x2_t e0 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i), lim_lo), lim_hi);
        float64x2_t e1 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i + 2), lim_lo), lim_hi);
        float64x2_t mu0, mu1, L0, L1, p0_0, p0_1, c0, c1;
        neon_exp_4d(e0, e1, &mu0, &mu1);
        float64x2_t am0 = vmulq_f64(va, mu0), am1 = vmulq_f64(va, mu1);
        neon_log1p_4d(am0, am1, &L0, &L1);
        float64x2_t u0 = vmulq_f64(vinva, L0), u1 = vmulq_f64(vinva, L1);
        neon_exp_4d(vnegq_f64(u0), vnegq_f64(u1), &p0_0, &p0_1);

        uint64x2_t mb0 = vcgtq_f64(u0, u_big), mb1 = vcgtq_f64(u1, u_big);
        uint64x2_t mt0 = vcltq_f64(u0, u_tiny), mt1 = vcltq_f64(u1, u_tiny);
        uint64x2_t ms0 = vorrq_u64(mb0, mt0), ms1 = vorrq_u64(mb1, mt1);

        neon_log1p_4d(vnegq_f64(vbslq_f64(ms0, vzero, p0_0)),
                      vnegq_f64(vbslq_f64(ms1, vzero, p0_1)), &c0, &c1);
        c0 = vbslq_f64(mb0, vzero, vnegq_f64(c0));
        c1 = vbslq_f64(mb1, vzero, vnegq_f64(c1));

        float64x2_t R0 = vbslq_f64(mb0, vzero, vdivq_f64(p0_0, vbslq_f64(ms0, vone, vsubq_f64(vone, p0_0))));
        float64x2_t R1 = vbslq_f64(mb1, vzero, vdivq_f64(p0_1, vbslq_f64(ms1, vone, vsubq_f64(vone, p0_1))));

        /* Branch around tiny-u Taylor+ln unless a lane actually has u < 1e-4 (matches ARM64!) */
        uint64x2_t any_tiny = vorrq_u64(mt0, mt1);
        if ((vgetq_lane_u64(any_tiny, 0) | vgetq_lane_u64(any_tiny, 1)) != 0ULL) {
            float64x2_t em1_0 = vmulq_f64(u0, vfmaq_f64(vone, u0, vfmaq_f64(vdupq_n_f64(0.5), u0,
                                vfmaq_f64(vdupq_n_f64(1.0 / 6.0), u0, vdupq_n_f64(1.0 / 24.0)))));
            float64x2_t em1_1 = vmulq_f64(u1, vfmaq_f64(vone, u1, vfmaq_f64(vdupq_n_f64(0.5), u1,
                                vfmaq_f64(vdupq_n_f64(1.0 / 6.0), u1, vdupq_n_f64(1.0 / 24.0)))));
            float64x2_t se0 = vbslq_f64(mt0, em1_0, vone), se1 = vbslq_f64(mt1, em1_1, vone);
            R0 = vbslq_f64(mt0, vdivq_f64(vone, se0), R0);
            R1 = vbslq_f64(mt1, vdivq_f64(vone, se1), R1);
            c0 = vbslq_f64(mt0, neon_ln_2d(vdivq_f64(vaddq_f64(vone, se0), se0)), c0);
            c1 = vbslq_f64(mt1, neon_ln_2d(vdivq_f64(vaddq_f64(vone, se1), se1)), c1);
        }

        float64x2_t es[2] = { e0, e1 }, mus[2] = { mu0, mu1 }, ams[2] = { am0, am1 };
        float64x2_t Ls[2] = { L0, L1 }, us[2] = { u0, u1 }, Rs[2] = { R0, R1 }, cs[2] = { c0, c1 };
        for (int h = 0; h < 2; h++) {
            size_t idx = i + (size_t)(h * 2);
            float64x2_t wi = vld1q_f64(w_pos + idx);
            float64x2_t yi = vld1q_f64(y_pos_p + idx);
            float64x2_t va0, va1, va2;
            if (fast_tbl) {
                uint32_t y0 = y_pos_int_p[idx], y1 = y_pos_int_p[idx + 1];
                va0 = (float64x2_t){ A0_p[y0], A0_p[y1] };
                va1 = (float64x2_t){ A1_p[y0], A1_p[y1] };
                va2 = (float64x2_t){ A2_p[y0], A2_p[y1] };
            } else {
                double a00, a10, a20, a01, a11, a21;
                get_a_terms(ws, (int)y_pos_int_p[idx], alpha, &a00, &a10, &a20);
                get_a_terms(ws, (int)y_pos_int_p[idx + 1], alpha, &a01, &a11, &a21);
                va0 = (float64x2_t){ a00, a01 };
                va1 = (float64x2_t){ a10, a11 };
                va2 = (float64x2_t){ a20, a21 };
            }
            float64x2_t q = vdivq_f64(vone, vaddq_f64(vone, ams[h]));
            float64x2_t ymm = vsubq_f64(yi, mus[h]);
            float64x2_t opay = vfmaq_f64(vone, va, yi);
            float64x2_t lli = vaddq_f64(vfmsq_f64(vfmaq_f64(va0, yi, es[h]), vaddq_f64(yi, vinva), Ls[h]), cs[h]);
            v_ll = vfmaq_f64(v_ll, wi, lli);

            float64x2_t ue = vmulq_f64(mus[h], q);
            float64x2_t ud = vsubq_f64(ue, us[h]);
            float64x2_t de = vfmsq_f64(vmulq_f64(q, ymm), Rs[h], ue);
            float64x2_t dd = vfmsq_f64(vfmsq_f64(vaddq_f64(va1, us[h]), vmulq_f64(mus[h], opay), q), Rs[h], ud);
            vst1q_f64(d_eta_p + idx, vmulq_f64(wi, de));
            vst1q_f64(d_delta_p + idx, vmulq_f64(wi, dd));
            v_gd = vfmaq_f64(v_gd, wi, dd);

            if (need_hess) {
                float64x2_t q2 = vmulq_f64(q, q);
                float64x2_t d2ee_nb = vnegq_f64(vmulq_f64(vmulq_f64(mus[h], opay), q2));
                float64x2_t d2ed_nb = vnegq_f64(vmulq_f64(vmulq_f64(ams[h], ymm), q2));
                float64x2_t d2dd_nb = vaddq_f64(vsubq_f64(vaddq_f64(va2, ue), us[h]), d2ed_nb);

                float64x2_t uee = vmulq_f64(mus[h], q2);
                float64x2_t ued = vnegq_f64(vmulq_f64(ams[h], uee));
                float64x2_t udd = vaddq_f64(vsubq_f64(us[h], ue), ued);
                float64x2_t R1v = vmulq_f64(Rs[h], vaddq_f64(vone, Rs[h]));

                float64x2_t d2ee = vfmaq_f64(vfmsq_f64(d2ee_nb, Rs[h], uee), R1v, vmulq_f64(ue, ue));
                float64x2_t d2ed = vfmaq_f64(vfmsq_f64(d2ed_nb, Rs[h], ued), R1v, vmulq_f64(ue, ud));
                float64x2_t d2dd = vfmaq_f64(vfmsq_f64(d2dd_nb, Rs[h], udd), R1v, vmulq_f64(ud, ud));
                vst1q_f64(d2_ee_p + idx, vnegq_f64(vmulq_f64(wi, d2ee)));
                vst1q_f64(d2_ed_p + idx, vnegq_f64(vmulq_f64(wi, d2ed)));
                v_nh = vfmsq_f64(v_nh, wi, d2dd);
            }
        }
    }
    ll = vaddvq_f64(v_ll);
    gd = vaddvq_f64(v_gd);
    nh_dd = vaddvq_f64(v_nh);
#else
    for (size_t i = 0; i < ws->N_pos; i++) {
        double wi = w_pos[i];
        if (wi == 0.0) { ws->d_eta[i] = ws->d_delta[i] = ws->d2_ee[i] = ws->d2_ed[i] = 0.0; continue; }
        double e = ws->eta[i];
        if (e > 30.0) e = 30.0;
        if (e < -30.0) e = -30.0;
        double mu = exact_exp_s(e), yi = ws->y_pos[i];
        int yint = (int)ws->y_pos_int[i];
        double a0, a1, a2; get_a_terms(ws, yint, alpha, &a0, &a1, &a2);
        double am = alpha * mu, L = exact_log1p_s(am), q = 1.0 / (1.0 + am), u = inv_a * L;
        double R = 0.0, c_val = 0.0;
        if (u > 40.0) {
            R = 0.0; c_val = 0.0;
        } else if (u < 1e-4) {
            double em1 = u * (1.0 + u * (0.5 + u * ((1.0 / 6.0) + u * (1.0 / 24.0))));
            R = 1.0 / em1;
            c_val = exact_ln_s((1.0 + em1) / em1);
        } else {
            double p0 = exact_exp_s(-u);
            R = p0 / (1.0 - p0);
            c_val = -exact_log1p_s(-p0);
        }
        ll += wi * (a0 + yi * e - (yi + inv_a) * L + c_val);
        double ue = mu * q, ud = ue - u;
        ws->d_eta[i] = wi * (q * (yi - mu) - R * ue);
        double dd = (a1 + u - mu * (1.0 + alpha * yi) * q) - R * ud;
        ws->d_delta[i] = wi * dd; gd += wi * dd;
        if (need_hess) {
            double q2 = q * q, R1v = R * (1.0 + R);
            double d2ee = -mu * (1.0 + alpha * yi) * q2 - R * mu * q2 + R1v * ue * ue;
            double d2ed = -alpha * mu * (yi - mu) * q2 + R * alpha * mu * mu * q2 + R1v * ue * ud;
            double d2dd = (a2 - u + ue - alpha * mu * (yi - mu) * q2) - R * (u - ue - alpha * mu * mu * q2) + R1v * ud * ud;
            ws->d2_ee[i] = -wi * d2ee;
            ws->d2_ed[i] = -wi * d2ed;
            nh_dd += -wi * d2dd;
        }
    }
#endif
    *ll_out = ll;
    grad[K] = gd;
    dot4_cols_simd(Np, K, ws->X_pos_col, ws->d_eta, grad);
    if (need_hess) {
        weighted_gram_simd(Np, K, P, ws->X_pos_col, ws->d2_ee, negH);
        double hed[64];
        dot4_cols_simd(Np, K, ws->X_pos_col, ws->d2_ed, hed);
        for (size_t a = 0; a < K; a++) {
            negH[a * P + K] = hed[a];
            negH[K * P + a] = hed[a];
        }
        negH[K * P + K] = nh_dd;
    }
}

typedef enum { MODEL_POIS = 0, MODEL_NB2 = 1, MODEL_LOGIT = 2, MODEL_ZTNB2 = 3 } ModelKind;

static void eval_dispatch(Workspace *ws, ModelKind kind, const double *th, const double *w,
                          int need_hess, double *ll, double *g, double *negH) {
    if (kind == MODEL_POIS) eval_poisson(ws, th, w, need_hess, ll, g, negH);
    else if (kind == MODEL_NB2) eval_nb2(ws, th, w, need_hess, ll, g, negH);
    else if (kind == MODEL_LOGIT) eval_logit(ws, th, w, need_hess, ll, g, negH);
    else eval_ztnb2(ws, th, w, need_hess, ll, g, negH);
}

static inline int is_active_boundary(int has_delta, int P, const double *theta, const double *grad) {
    if (!has_delta) return 0;
    return ((theta[P - 1] <= -16.0 && grad[P - 1] <= 0.0) ||
            (theta[P - 1] >= 7.5 && grad[P - 1] >= 0.0)) ? 1 : 0;
}

static int fit_newton(Workspace *ws, ModelKind kind, int P, double *theta, const double *w,
                      int max_iter, double tol, double *ll_out, double *grad_out,
                      double *negH_out, int *iters_out, int *boundary_out) {
    double M[65 * 65], L[65 * 65], step[65], cand[65], g_c[65], nh_c[65 * 65];
    double ll = 0.0;
    int has_delta = (kind == MODEL_NB2 || kind == MODEL_ZTNB2);
    eval_dispatch(ws, kind, theta, w, 1, &ll, grad_out, negH_out);

    for (int it = 0; it < max_iter; it++) {
        int freeze_delta = is_active_boundary(has_delta, P, theta, grad_out);
        int Peff = freeze_delta ? (P - 1) : P;
        double gnorm = 0.0;
        for (int j = 0; j < Peff; j++) {
            double a = fabs(grad_out[j]);
            if (a > gnorm) gnorm = a;
        }
        if (gnorm < tol) {
            *ll_out = ll;
            *iters_out = it;
            *boundary_out = is_active_boundary(has_delta, P, theta, grad_out);
            return 1;
        }
        double lam = 0.0;
        int solved = 0;
        for (int tries = 0; tries < 14; tries++) {
            for (int r = 0; r < Peff; r++) {
                for (int c = 0; c < Peff; c++) {
                    M[r * Peff + c] = negH_out[r * P + c] + ((r == c) ? lam : 0.0);
                }
            }
            if (chol_solve(Peff, M, grad_out, step, L) == 0) {
                double dot = 0.0;
                for (int j = 0; j < Peff; j++) dot += grad_out[j] * step[j];
                if (dot > 0.0 && is_finite_d(dot)) { solved = 1; break; }
            }
            lam = (lam == 0.0) ? 1e-6 : lam * 10.0;
        }
        if (!solved) {
            double gn = 0.0;
            for (int j = 0; j < Peff; j++) gn += grad_out[j] * grad_out[j];
            gn = sqrt(gn) + 1e-12;
            for (int j = 0; j < Peff; j++) step[j] = grad_out[j] / gn;
        }
        if (freeze_delta) step[P - 1] = 0.0;
        double max_s = 0.0;
        for (int j = 0; j < P; j++) { double a = fabs(step[j]); if (a > max_s) max_s = a; }
        if (max_s > 5.0) { double sc = 5.0 / max_s; for (int j = 0; j < P; j++) step[j] *= sc; }

        double alpha_s = 1.0;
        int accepted = 0;
        double ll_tol = 1e-9 * (1.0 + fabs(ll));
        for (int ls = 0; ls < 20; ls++) {
            for (int j = 0; j < P; j++) cand[j] = theta[j] + alpha_s * step[j];
            if (has_delta) {
                if (cand[P - 1] < -18.0) cand[P - 1] = -18.0;
                if (cand[P - 1] > 8.0) cand[P - 1] = 8.0;
            }
            double ll_c = 0.0;
            int eval_h = (ls == 0) ? 1 : 0;
            eval_dispatch(ws, kind, cand, w, eval_h, &ll_c, g_c, nh_c);
            double gnorm_c = 0.0;
            for (int j = 0; j < Peff; j++) {
                double a = fabs(g_c[j]);
                if (a > gnorm_c) gnorm_c = a;
            }
            if (is_finite_d(ll_c) && (ll_c >= ll - ll_tol || gnorm_c < 0.5 * gnorm)) {
                memcpy(theta, cand, (size_t)P * sizeof(double));
                ll = ll_c;
                if (gnorm_c < tol) {
                    memcpy(grad_out, g_c, (size_t)P * sizeof(double));
                    if (eval_h) memcpy(negH_out, nh_c, (size_t)(P * P) * sizeof(double));
                    *ll_out = ll;
                    *iters_out = it + 1;
                    *boundary_out = is_active_boundary(has_delta, P, theta, grad_out);
                    return 1;
                }
                if (eval_h) {
                    memcpy(grad_out, g_c, (size_t)P * sizeof(double));
                    memcpy(negH_out, nh_c, (size_t)(P * P) * sizeof(double));
                } else {
                    eval_dispatch(ws, kind, theta, w, 1, &ll, grad_out, negH_out);
                }
                accepted = 1;
                break;
            }
            alpha_s *= 0.5;
        }
        if (!accepted) {
            *ll_out = ll;
            *iters_out = it + 1;
            *boundary_out = is_active_boundary(has_delta, P, theta, grad_out);
            return gnorm < 1e-7;
        }
    }
    *ll_out = ll;
    *iters_out = max_iter;
    int freeze_fin = is_active_boundary(has_delta, P, theta, grad_out);
    int Peff = freeze_fin ? (P - 1) : P;
    double gnorm = 0.0;
    for (int j = 0; j < Peff; j++) { double a = fabs(grad_out[j]); if (a > gnorm) gnorm = a; }
    *boundary_out = freeze_fin;
    return gnorm < 1e-7;
}

/* Stratified within-stratum centered Taylor-linearization PSU sandwich SEs.
 * Uses pre-allocated ws->Sg and ws->active (zero allocation inside timed region). */
static int compute_cluster_se(Workspace *ws, int P, size_t N, size_t Np, size_t K, size_t G,
                              const double *X_col, const double *w, const double *d_eta,
                              const double *d_delta, const uint32_t *cl,
                              const double *negH, double *se_out) {
    double *Sg = ws->Sg;
    uint8_t *active = ws->active;
    memset(Sg, 0, G * (size_t)P * sizeof(double));
    memset(active, 0, G);

    for (size_t i = 0; i < N; i++) {
        if (w[i] <= 0.0) continue;
        uint32_t g = cl[i];
        active[g] = 1;
        double de = d_eta[i];
        double *row = Sg + (size_t)g * (size_t)P;
        for (size_t k = 0; k < K; k++) row[k] += de * X_col[k * Np + i];
        if (d_delta) row[K] += d_delta[i];
    }

    double meat[65 * 65], Ainv[65 * 65], L[65 * 65], rhs[65], col[65], tmp[65 * 65];
    memset(meat, 0, (size_t)(P * P) * sizeof(double));
    size_t valid_strata = 0;
    for (size_t s = 0; s < ws->S; s++) {
        uint32_t off = ws->stratum_off[s], end = ws->stratum_off[s + 1];
        size_t nh = 0;
        for (uint32_t idx = off; idx < end; idx++) nh += active[ws->stratum_cls[idx]];
        if (nh < 2) continue;
        valid_strata++;
        memset(rhs, 0, (size_t)P * sizeof(double));
        for (uint32_t idx = off; idx < end; idx++) {
            uint32_t g = ws->stratum_cls[idx];
            if (!active[g]) continue;
            const double *r = Sg + (size_t)g * (size_t)P;
            for (int a = 0; a < P; a++) rhs[a] += r[a];
        }
        double inv_nh = 1.0 / (double)nh;
        for (int a = 0; a < P; a++) rhs[a] *= inv_nh;
        double scale_h = (double)nh / (double)(nh - 1);
        for (uint32_t idx = off; idx < end; idx++) {
            uint32_t g = ws->stratum_cls[idx];
            if (!active[g]) continue;
            const double *r = Sg + (size_t)g * (size_t)P;
            for (int a = 0; a < P; a++) col[a] = r[a] - rhs[a];
            for (int a = 0; a < P; a++) {
                double sa = scale_h * col[a];
                for (int b = a; b < P; b++) meat[a * P + b] += sa * col[b];
            }
        }
    }
    if (valid_strata == 0) {
        double qn = make_qnan();
        for (int i = 0; i < P; i++) se_out[i] = qn;
        return 0;
    }
    for (int a = 0; a < P; a++)
        for (int b = 0; b < a; b++) meat[a * P + b] = meat[b * P + a];

    if (invert_spd(P, negH, Ainv, L, rhs, col) != 0) return -1;
    for (int i = 0; i < P; i++) {
        for (int j = 0; j < P; j++) {
            double s = 0.0;
            for (int k = 0; k < P; k++) s += Ainv[i * P + k] * meat[k * P + j];
            tmp[i * P + j] = s;
        }
    }
    for (int i = 0; i < P; i++) {
        double v = 0.0;
        for (int k = 0; k < P; k++) v += tmp[i * P + k] * Ainv[k * P + i];
        se_out[i] = !is_finite_d(v) ? make_qnan() : (v > 0.0 ? sqrt(v) : 0.0);
    }
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void eval_hurdle_pm_vec(size_t Np, const double *restrict eg_in, const double *restrict ez_in,
                               double alpha, double *restrict p_out, double *restrict m_out) {
    double inv_a = 1.0 / alpha;
#if defined(__aarch64__)
    float64x2_t va = vdupq_n_f64(alpha), vinva = vdupq_n_f64(inv_a);
    float64x2_t vone = vdupq_n_f64(1.0);
    float64x2_t u_big = vdupq_n_f64(40.0), u_tiny = vdupq_n_f64(1e-4);
    for (size_t i = 0; i < Np; i += 4) {
        float64x2_t eg0 = vminq_f64(vmaxq_f64(vld1q_f64(eg_in + i), vdupq_n_f64(-35.0)), vdupq_n_f64(35.0));
        float64x2_t eg1 = vminq_f64(vmaxq_f64(vld1q_f64(eg_in + i + 2), vdupq_n_f64(-35.0)), vdupq_n_f64(35.0));
        float64x2_t ex0, ex1;
        neon_exp_4d(vnegq_f64(eg0), vnegq_f64(eg1), &ex0, &ex1);
        vst1q_f64(p_out + i, vdivq_f64(vone, vaddq_f64(vone, ex0)));
        vst1q_f64(p_out + i + 2, vdivq_f64(vone, vaddq_f64(vone, ex1)));

        float64x2_t ez0 = vminq_f64(vmaxq_f64(vld1q_f64(ez_in + i), vdupq_n_f64(-30.0)), vdupq_n_f64(30.0));
        float64x2_t ez1 = vminq_f64(vmaxq_f64(vld1q_f64(ez_in + i + 2), vdupq_n_f64(-30.0)), vdupq_n_f64(30.0));
        float64x2_t mu0, mu1, L0, L1, p0_0, p0_1;
        neon_exp_4d(ez0, ez1, &mu0, &mu1);
        neon_log1p_4d(vmulq_f64(va, mu0), vmulq_f64(va, mu1), &L0, &L1);
        float64x2_t u0 = vmulq_f64(vinva, L0), u1 = vmulq_f64(vinva, L1);
        neon_exp_4d(vnegq_f64(u0), vnegq_f64(u1), &p0_0, &p0_1);

        float64x2_t mus[2] = { mu0, mu1 }, us[2] = { u0, u1 }, p0s[2] = { p0_0, p0_1 };
        for (int h = 0; h < 2; h++) {
            uint64x2_t mb = vcgtq_f64(us[h], u_big), mt = vcltq_f64(us[h], u_tiny);
            float64x2_t safe_omp = vbslq_f64(vorrq_u64(mb, mt), vone, vsubq_f64(vone, p0s[h]));
            float64x2_t m_pos = vdivq_f64(mus[h], safe_omp);
            float64x2_t em1 = vmulq_f64(us[h], vfmaq_f64(vone, us[h], vfmaq_f64(vdupq_n_f64(0.5), us[h], vdupq_n_f64(1.0 / 6.0))));
            float64x2_t se = vbslq_f64(mt, em1, vone);
            m_pos = vbslq_f64(mt, vmulq_f64(mus[h], vaddq_f64(vone, vdivq_f64(vone, se))), m_pos);
            m_pos = vbslq_f64(mb, mus[h], m_pos);
            vst1q_f64(m_out + i + (size_t)(h * 2), m_pos);
        }
    }
#else
    for (size_t i = 0; i < Np; i++) {
        double eg = eg_in[i]; if (eg > 35.0) eg = 35.0; if (eg < -35.0) eg = -35.0;
        double ez = ez_in[i]; if (ez > 30.0) ez = 30.0; if (ez < -30.0) ez = -30.0;
        p_out[i] = 1.0 / (1.0 + exact_exp_s(-eg));
        double mu = exact_exp_s(ez), u = inv_a * exact_log1p_s(alpha * mu);
        if (u > 40.0) m_out[i] = mu;
        else if (u < 1e-4) {
            double em1 = u * (1.0 + u * (0.5 + u * (1.0 / 6.0)));
            m_out[i] = mu * (1.0 + 1.0 / em1);
        } else {
            m_out[i] = mu / (1.0 - exact_exp_s(-u));
        }
    }
#endif
}

static void eval_hurdle_contrast_4d(size_t Np, const double *restrict w, const double *restrict eg0,
                                    const double *restrict ez0, const double *restrict p0_vec,
                                    const double *restrict m0_vec, double gamma_k, double beta_k,
                                    double alpha, double *restrict ext_sum_out, double *restrict int_sum_out) {
    double inv_a = 1.0 / alpha;
#if defined(__aarch64__)
    float64x2_t v_ext = vdupq_n_f64(0.0), v_int = vdupq_n_f64(0.0);
    float64x2_t vg = vdupq_n_f64(gamma_k), vb = vdupq_n_f64(beta_k);
    float64x2_t va = vdupq_n_f64(alpha), vinva = vdupq_n_f64(inv_a);
    float64x2_t vone = vdupq_n_f64(1.0), vhalf = vdupq_n_f64(0.5);
    float64x2_t u_big = vdupq_n_f64(40.0), u_tiny = vdupq_n_f64(1e-4);
    for (size_t i = 0; i < Np; i += 4) {
        float64x2_t eg1_0 = vminq_f64(vmaxq_f64(vaddq_f64(vld1q_f64(eg0 + i), vg), vdupq_n_f64(-35.0)), vdupq_n_f64(35.0));
        float64x2_t eg1_1 = vminq_f64(vmaxq_f64(vaddq_f64(vld1q_f64(eg0 + i + 2), vg), vdupq_n_f64(-35.0)), vdupq_n_f64(35.0));
        float64x2_t ex0, ex1;
        neon_exp_4d(vnegq_f64(eg1_0), vnegq_f64(eg1_1), &ex0, &ex1);
        float64x2_t p1_0 = vdivq_f64(vone, vaddq_f64(vone, ex0));
        float64x2_t p1_1 = vdivq_f64(vone, vaddq_f64(vone, ex1));

        float64x2_t ez1_0 = vminq_f64(vmaxq_f64(vaddq_f64(vld1q_f64(ez0 + i), vb), vdupq_n_f64(-30.0)), vdupq_n_f64(30.0));
        float64x2_t ez1_1 = vminq_f64(vmaxq_f64(vaddq_f64(vld1q_f64(ez0 + i + 2), vb), vdupq_n_f64(-30.0)), vdupq_n_f64(30.0));
        float64x2_t mu0, mu1, L0, L1, p0z_0, p0z_1;
        neon_exp_4d(ez1_0, ez1_1, &mu0, &mu1);
        neon_log1p_4d(vmulq_f64(va, mu0), vmulq_f64(va, mu1), &L0, &L1);
        float64x2_t u0 = vmulq_f64(vinva, L0), u1 = vmulq_f64(vinva, L1);
        neon_exp_4d(vnegq_f64(u0), vnegq_f64(u1), &p0z_0, &p0z_1);

        float64x2_t p1s[2] = { p1_0, p1_1 }, mus[2] = { mu0, mu1 }, us[2] = { u0, u1 }, p0zs[2] = { p0z_0, p0z_1 };
        for (int h = 0; h < 2; h++) {
            size_t idx = i + (size_t)(h * 2);
            uint64x2_t mb = vcgtq_f64(us[h], u_big), mt = vcltq_f64(us[h], u_tiny);
            float64x2_t safe_omp = vbslq_f64(vorrq_u64(mb, mt), vone, vsubq_f64(vone, p0zs[h]));
            float64x2_t m1 = vdivq_f64(mus[h], safe_omp);
            float64x2_t em1 = vmulq_f64(us[h], vfmaq_f64(vone, us[h], vfmaq_f64(vhalf, us[h], vdupq_n_f64(1.0 / 6.0))));
            float64x2_t se = vbslq_f64(mt, em1, vone);
            m1 = vbslq_f64(mt, vmulq_f64(mus[h], vaddq_f64(vone, vdivq_f64(vone, se))), m1);
            m1 = vbslq_f64(mb, mus[h], m1);

            float64x2_t wi = vld1q_f64(w + idx);
            float64x2_t p0 = vld1q_f64(p0_vec + idx);
            float64x2_t m0 = vld1q_f64(m0_vec + idx);
            v_ext = vfmaq_f64(v_ext, wi, vmulq_f64(vhalf, vmulq_f64(vsubq_f64(p1s[h], p0), vaddq_f64(m1, m0))));
            v_int = vfmaq_f64(v_int, wi, vmulq_f64(vhalf, vmulq_f64(vsubq_f64(m1, m0), vaddq_f64(p1s[h], p0))));
        }
    }
    *ext_sum_out = vaddvq_f64(v_ext);
    *int_sum_out = vaddvq_f64(v_int);
#else
    double es = 0.0, is = 0.0;
    for (size_t i = 0; i < Np; i++) {
        double wi = w[i];
        if (wi == 0.0) continue;
        double eg1 = eg0[i] + gamma_k; if (eg1 > 35.0) eg1 = 35.0; if (eg1 < -35.0) eg1 = -35.0;
        double ez1 = ez0[i] + beta_k;  if (ez1 > 30.0) ez1 = 30.0; if (ez1 < -30.0) ez1 = -30.0;
        double p1 = 1.0 / (1.0 + exact_exp_s(-eg1));
        double mu1 = exact_exp_s(ez1), u1 = inv_a * exact_log1p_s(alpha * mu1), m1;
        if (u1 > 40.0) m1 = mu1;
        else if (u1 < 1e-4) {
            double em1 = u1 * (1.0 + u1 * (0.5 + u1 * (1.0 / 6.0)));
            m1 = mu1 * (1.0 + 1.0 / em1);
        } else {
            m1 = mu1 / (1.0 - exact_exp_s(-u1));
        }
        es += wi * 0.5 * (p1 - p0_vec[i]) * (m1 + m0_vec[i]);
        is += wi * 0.5 * (m1 - m0_vec[i]) * (p1 + p0_vec[i]);
    }
    *ext_sum_out = es;
    *int_sum_out = is;
#endif
}

static double compute_nb2_ames(Workspace *restrict ws, const double *restrict w,
                               const double *restrict theta_nb2, double *restrict ame_out) {
    size_t Np = ws->N_pad, K = ws->K;
    compute_eta_simd(Np, K, ws->X_col, theta_nb2, ws->eta);
    double sw = 0.0, sum_wmu = 0.0;
#if defined(__aarch64__)
    float64x2_t vsw = vdupq_n_f64(0.0), vsm = vdupq_n_f64(0.0);
    float64x2_t hi = vdupq_n_f64(30.0), lo = vdupq_n_f64(-30.0);
    const double *restrict eta_p = ws->eta;
    double *restrict d2_ee_p = ws->d2_ee;
    for (size_t i = 0; i < Np; i += 4) {
        float64x2_t e0 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i), lo), hi);
        float64x2_t e1 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i + 2), lo), hi);
        float64x2_t m0, m1;
        neon_exp_4d(e0, e1, &m0, &m1);
        float64x2_t w0 = vld1q_f64(w + i), w1 = vld1q_f64(w + i + 2);
        vsw = vaddq_f64(vsw, vaddq_f64(w0, w1));
        float64x2_t wm0 = vmulq_f64(w0, m0), wm1 = vmulq_f64(w1, m1);
        vsm = vaddq_f64(vsm, vaddq_f64(wm0, wm1));
        vst1q_f64(d2_ee_p + i, wm0);
        vst1q_f64(d2_ee_p + i + 2, wm1);
    }
    sw = vaddvq_f64(vsw);
    sum_wmu = vaddvq_f64(vsm);
#else
    for (size_t i = 0; i < Np; i++) {
        double e = ws->eta[i]; if (e > 30.0) e = 30.0; if (e < -30.0) e = -30.0;
        double wm = w[i] * exact_exp_s(e);
        ws->d2_ee[i] = wm;
        sw += w[i]; sum_wmu += wm;
    }
#endif
    double mean_ey = sum_wmu / sw;
    uint64_t last_mask = 0;
    for (size_t k = 0; k < K; k++) {
        int ct = ws->col_type[k];
        if (ct == 1 || ct == 3) { ame_out[k] = 0.0; continue; }
        if (ct == 0) {
            double v = theta_nb2[k] * mean_ey;
            size_t qp = ws->quad_partner[k];
            if (qp) v += 2.0 * theta_nb2[qp] * dot_simd(Np, ws->d2_ee, ws->X_col + k * Np) / sw;
            ame_out[k] = v;
            continue;
        }
        uint64_t mask = ws->grp_mask[k];
        if (mask != last_mask) {
            last_mask = mask;
            memcpy(ws->tmp_eg0, ws->eta, Np * sizeof(double));
            for (size_t m = 0; m < K; m++) {
                if (!((mask >> m) & 1ULL)) continue;
                const double *xm = ws->X_col + m * Np;
                double bm = theta_nb2[m];
                for (size_t i = 0; i < Np; i++) ws->tmp_eg0[i] -= bm * xm[i];
            }
#if defined(__aarch64__)
            for (size_t i = 0; i < Np; i += 4) {
                float64x2_t e0 = vminq_f64(vmaxq_f64(vld1q_f64(ws->tmp_eg0 + i), lo), hi);
                float64x2_t e1 = vminq_f64(vmaxq_f64(vld1q_f64(ws->tmp_eg0 + i + 2), lo), hi);
                float64x2_t m0, m1;
                neon_exp_4d(e0, e1, &m0, &m1);
                vst1q_f64(ws->tmp_m0 + i, m0);
                vst1q_f64(ws->tmp_m0 + i + 2, m1);
            }
#else
            for (size_t i = 0; i < Np; i++) {
                double e = ws->tmp_eg0[i]; if (e > 30.0) e = 30.0; if (e < -30.0) e = -30.0;
                ws->tmp_m0[i] = exact_exp_s(e);
            }
#endif
        }
        double sdiff = 0.0;
#if defined(__aarch64__)
        float64x2_t vb = vdupq_n_f64(theta_nb2[k]), vsd = vdupq_n_f64(0.0);
        for (size_t i = 0; i < Np; i += 4) {
            float64x2_t e0 = vminq_f64(vmaxq_f64(vaddq_f64(vld1q_f64(ws->tmp_eg0 + i), vb), lo), hi);
            float64x2_t e1 = vminq_f64(vmaxq_f64(vaddq_f64(vld1q_f64(ws->tmp_eg0 + i + 2), vb), lo), hi);
            float64x2_t m0, m1;
            neon_exp_4d(e0, e1, &m0, &m1);
            vsd = vfmaq_f64(vsd, vld1q_f64(w + i), vsubq_f64(m0, vld1q_f64(ws->tmp_m0 + i)));
            vsd = vfmaq_f64(vsd, vld1q_f64(w + i + 2), vsubq_f64(m1, vld1q_f64(ws->tmp_m0 + i + 2)));
        }
        sdiff = vaddvq_f64(vsd);
#else
        for (size_t i = 0; i < Np; i++) {
            double e = ws->tmp_eg0[i] + theta_nb2[k]; if (e > 30.0) e = 30.0; if (e < -30.0) e = -30.0;
            sdiff += w[i] * (exact_exp_s(e) - ws->tmp_m0[i]);
        }
#endif
        ame_out[k] = sdiff / sw;
    }
    return mean_ey;
}

static void compute_hurdle_ames(Workspace *restrict ws, const double *restrict w,
                                const double *restrict gamma, const double *restrict theta_zt,
                                double *restrict mean_ey_out, double *restrict mean_p_out,
                                double *restrict ame_out, double *restrict ext_out, double *restrict int_out) {
    size_t Np = ws->N_pad, K = ws->K;
    compute_eta_simd(Np, K, ws->X_col, gamma, ws->eta);
    compute_eta_simd(Np, K, ws->X_col, theta_zt, ws->d_eta); /* reuse d_eta for ez */
    double alpha = exact_exp_s(theta_zt[K]);
    double inv_a = 1.0 / alpha;
    double sw = 0.0, sey = 0.0, sp = 0.0, sext = 0.0, sint = 0.0;
#if defined(__aarch64__)
    float64x2_t v_sw = vdupq_n_f64(0.0), v_sey = vdupq_n_f64(0.0), v_sp = vdupq_n_f64(0.0);
    float64x2_t v_sext = vdupq_n_f64(0.0), v_sint = vdupq_n_f64(0.0);
    float64x2_t va = vdupq_n_f64(alpha), vinva = vdupq_n_f64(inv_a);
    float64x2_t vone = vdupq_n_f64(1.0), vzero = vdupq_n_f64(0.0);
    float64x2_t u_big = vdupq_n_f64(40.0), u_tiny = vdupq_n_f64(1e-4);
    const double *restrict eta_p = ws->eta;
    const double *restrict ez_p = ws->d_eta;
    double *restrict d2_ee_p = ws->d2_ee;
    double *restrict d2_ed_p = ws->d2_ed;
    for (size_t i = 0; i < Np; i += 4) {
        float64x2_t eg0 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i), vdupq_n_f64(-35.0)), vdupq_n_f64(35.0));
        float64x2_t eg1 = vminq_f64(vmaxq_f64(vld1q_f64(eta_p + i + 2), vdupq_n_f64(-35.0)), vdupq_n_f64(35.0));
        float64x2_t ex0, ex1;
        neon_exp_4d(vnegq_f64(eg0), vnegq_f64(eg1), &ex0, &ex1);
        float64x2_t p_0 = vdivq_f64(vone, vaddq_f64(vone, ex0));
        float64x2_t p_1 = vdivq_f64(vone, vaddq_f64(vone, ex1));

        float64x2_t ez0 = vminq_f64(vmaxq_f64(vld1q_f64(ez_p + i), vdupq_n_f64(-30.0)), vdupq_n_f64(30.0));
        float64x2_t ez1 = vminq_f64(vmaxq_f64(vld1q_f64(ez_p + i + 2), vdupq_n_f64(-30.0)), vdupq_n_f64(30.0));
        float64x2_t mu0, mu1, L0, L1, p0_0, p0_1;
        neon_exp_4d(ez0, ez1, &mu0, &mu1);
        float64x2_t am0 = vmulq_f64(va, mu0), am1 = vmulq_f64(va, mu1);
        neon_log1p_4d(am0, am1, &L0, &L1);
        float64x2_t u0 = vmulq_f64(vinva, L0), u1 = vmulq_f64(vinva, L1);
        neon_exp_4d(vnegq_f64(u0), vnegq_f64(u1), &p0_0, &p0_1);

        float64x2_t ps[2] = { p_0, p_1 }, mus[2] = { mu0, mu1 }, ams[2] = { am0, am1 };
        float64x2_t us[2] = { u0, u1 }, p0s[2] = { p0_0, p0_1 };
        for (int h = 0; h < 2; h++) {
            size_t idx = i + (size_t)(h * 2);
            float64x2_t wi = vld1q_f64(w + idx);
            uint64x2_t mb = vcgtq_f64(us[h], u_big), mt = vcltq_f64(us[h], u_tiny);
            float64x2_t safe_omp = vbslq_f64(vorrq_u64(mb, mt), vone, vsubq_f64(vone, p0s[h]));
            float64x2_t R = vdivq_f64(p0s[h], safe_omp);
            float64x2_t m_pos = vdivq_f64(mus[h], safe_omp);
            float64x2_t em1 = vmulq_f64(us[h], vfmaq_f64(vone, us[h], vfmaq_f64(vdupq_n_f64(0.5), us[h], vdupq_n_f64(1.0 / 6.0))));
            float64x2_t se = vbslq_f64(mt, em1, vone);
            float64x2_t R_t = vdivq_f64(vone, se);
            R = vbslq_f64(mt, R_t, R);
            m_pos = vbslq_f64(mt, vmulq_f64(mus[h], vaddq_f64(vone, R_t)), m_pos);
            R = vbslq_f64(mb, vzero, R);
            m_pos = vbslq_f64(mb, mus[h], m_pos);

            float64x2_t q = vdivq_f64(vone, vaddq_f64(vone, ams[h]));
            float64x2_t ey = vmulq_f64(ps[h], m_pos);
            v_sw = vaddq_f64(v_sw, wi);
            v_sp = vfmaq_f64(v_sp, wi, ps[h]);
            v_sey = vfmaq_f64(v_sey, wi, ey);
            float64x2_t wext = vmulq_f64(wi, vmulq_f64(ey, vsubq_f64(vone, ps[h])));
            float64x2_t wint = vmulq_f64(wi, vmulq_f64(ey, vfmsq_f64(vone, R, vmulq_f64(mus[h], q))));
            v_sext = vaddq_f64(v_sext, wext);
            v_sint = vaddq_f64(v_sint, wint);
            vst1q_f64(d2_ee_p + idx, wext);
            vst1q_f64(d2_ed_p + idx, wint);
        }
    }
    sw = vaddvq_f64(v_sw); sp = vaddvq_f64(v_sp); sey = vaddvq_f64(v_sey);
    sext = vaddvq_f64(v_sext); sint = vaddvq_f64(v_sint);
#else
    for (size_t i = 0; i < Np; i++) {
        double wi = w[i];
        if (wi == 0.0) { ws->d2_ee[i] = ws->d2_ed[i] = 0.0; continue; }
        double eg = ws->eta[i]; if (eg > 35.0) eg = 35.0; if (eg < -35.0) eg = -35.0;
        double ez = ws->d_eta[i]; if (ez > 30.0) ez = 30.0; if (ez < -30.0) ez = -30.0;
        double p = 1.0 / (1.0 + exact_exp_s(-eg));
        double mu = exact_exp_s(ez);
        double am = alpha * mu, L = exact_log1p_s(am), u = inv_a * L, q = 1.0 / (1.0 + am);
        double R, m_pos;
        if (u > 40.0) { R = 0.0; m_pos = mu; }
        else if (u < 1e-4) {
            double em1 = u * (1.0 + u * (0.5 + u * (1.0 / 6.0)));
            R = 1.0 / em1; m_pos = mu * (1.0 + R);
        } else {
            double p0 = exact_exp_s(-u), omp = 1.0 - p0;
            R = p0 / omp; m_pos = mu / omp;
        }
        sw += wi; sp += wi * p; sey += wi * p * m_pos;
        double wext = wi * p * (1.0 - p) * m_pos;
        double wint = wi * p * m_pos * (1.0 - R * mu * q);
        sext += wext; sint += wint;
        ws->d2_ee[i] = wext; ws->d2_ed[i] = wint;
    }
#endif
    double ef = sext / sw, inf = sint / sw;
    if (mean_ey_out) *mean_ey_out = sey / sw;
    if (mean_p_out) *mean_p_out = sp / sw;

    uint64_t last_mask = 0;
    for (size_t k = 0; k < K; k++) {
        int ct = ws->col_type[k];
        double e_k = 0.0, i_k = 0.0;
        if (ct == 1 || ct == 3) {
            e_k = 0.0; i_k = 0.0;
        } else if (ct == 0) {
            e_k = ef * gamma[k];
            i_k = inf * theta_zt[k];
            size_t qp = ws->quad_partner[k];
            if (qp) {
                e_k += 2.0 * gamma[qp] * dot_simd(Np, ws->d2_ee, ws->X_col + k * Np) / sw;
                i_k += 2.0 * theta_zt[qp] * dot_simd(Np, ws->d2_ed, ws->X_col + k * Np) / sw;
            }
        } else {
            uint64_t mask = ws->grp_mask[k];
            if (mask != last_mask) {
                last_mask = mask;
                memcpy(ws->tmp_eg0, ws->eta, Np * sizeof(double));
                memcpy(ws->tmp_ez0, ws->d_eta, Np * sizeof(double));
                for (size_t m = 0; m < K; m++) {
                    if (!((mask >> m) & 1ULL)) continue;
                    const double *restrict xm = ws->X_col + m * Np;
                    double *restrict eg0_p = ws->tmp_eg0;
                    double *restrict ez0_p = ws->tmp_ez0;
                    double gm = gamma[m], bm = theta_zt[m];
#if defined(__aarch64__)
                    float64x2_t vgm = vdupq_n_f64(gm), vbm = vdupq_n_f64(bm);
                    for (size_t i = 0; i < Np; i += 4) {
                        float64x2_t x0 = vld1q_f64(xm + i), x1 = vld1q_f64(xm + i + 2);
                        vst1q_f64(eg0_p + i, vfmsq_f64(vld1q_f64(eg0_p + i), x0, vgm));
                        vst1q_f64(eg0_p + i + 2, vfmsq_f64(vld1q_f64(eg0_p + i + 2), x1, vgm));
                        vst1q_f64(ez0_p + i, vfmsq_f64(vld1q_f64(ez0_p + i), x0, vbm));
                        vst1q_f64(ez0_p + i + 2, vfmsq_f64(vld1q_f64(ez0_p + i + 2), x1, vbm));
                    }
#else
                    for (size_t i = 0; i < Np; i++) {
                        ws->tmp_eg0[i] -= gm * xm[i];
                        ws->tmp_ez0[i] -= bm * xm[i];
                    }
#endif
                }
                eval_hurdle_pm_vec(Np, ws->tmp_eg0, ws->tmp_ez0, alpha, ws->tmp_p0, ws->tmp_m0);
            }
            double es = 0.0, is = 0.0;
            eval_hurdle_contrast_4d(Np, w, ws->tmp_eg0, ws->tmp_ez0, ws->tmp_p0, ws->tmp_m0,
                                    gamma[k], theta_zt[k], alpha, &es, &is);
            e_k = es / sw;
            i_k = is / sw;
        }
        if (ext_out) ext_out[k] = e_k;
        if (int_out) int_out[k] = i_k;
        ame_out[k] = e_k + i_k;
    }
}

static int read_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) { ssize_t r = read(fd, p + got, n - got); if (r <= 0) return -1; got += (size_t)r; }
    return 0;
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) { ssize_t w = write(fd, p + sent, n - sent); if (w <= 0) return -1; sent += (size_t)w; }
    return 0;
}

/* Atomic safe output writer: sibling temp file + alias check + checked close + rename. */
static int write_output_atomic(const char *dst_path, const struct stat *in_st,
                               const void *buf, size_t len) {
    struct stat dst_st;
    if (stat(dst_path, &dst_st) == 0) {
        if (dst_st.st_dev == in_st->st_dev && dst_st.st_ino == in_st->st_ino) return 6;
    }
    char tmp_path[4096];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%08x", dst_path, (unsigned int)getpid());
    if (n <= 0 || (size_t)n >= sizeof(tmp_path)) return 6;

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return 6;
    struct stat out_st;
    if (fstat(fd, &out_st) != 0 ||
        (out_st.st_dev == in_st->st_dev && out_st.st_ino == in_st->st_ino)) {
        close(fd); unlink(tmp_path); return 6;
    }
    if (write_all(fd, buf, len) != 0) { close(fd); unlink(tmp_path); return 6; }
    if (close(fd) != 0) { unlink(tmp_path); return 6; }
    if (rename(tmp_path, dst_path) != 0) { unlink(tmp_path); return 6; }
    return 0;
}

static int output_nan_allowed(size_t idx, size_t K, uint64_t mode) {
    if (mode != 0) return 0;
    if (idx >= 11 && idx < 15) return 1;                      /* vuong */
    if (idx >= 25 + 2 * K && idx < 26 + 3 * K) return 1;      /* se_nb2 */
    if (idx >= 26 + 5 * K && idx < 26 + 6 * K) return 1;      /* se_lg */
    if (idx >= 27 + 7 * K && idx < 28 + 8 * K) return 1;      /* se_zt */
    if (idx >= 28 + 11 * K) return 1;                         /* boot_se/lo/hi */
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 3;
    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0 || !S_ISREG(in_st.st_mode) || in_st.st_size < 64) { close(in_fd); return 3; }
    size_t fsize = (size_t)in_st.st_size;

    /* Read and validate 64-byte header FIRST before allocating full file! */
    uint64_t hdr[8];
    if (read_all(in_fd, hdr, 64) != 0) { close(in_fd); return 3; }
    uint64_t magic = hdr[0], N = hdr[1], K = hdr[2], G = hdr[3], S = hdr[4], B = hdr[5], seed = hdr[6], flags = hdr[7];
    if (magic != NBH1_MAGIC || flags > 2) { close(in_fd); return 4; }
    uint64_t mode = flags;

    if (mode == 2) {
        if (N == 0 || N > MAX_N || K != 0 || G != 0 || S != 0 || B != 0 || fsize != 64 + N * 8) {
            close(in_fd); return 4;
        }
    } else {
        if (N == 0 || N > MAX_N || K == 0 || K > MAX_K || G == 0 || G > N || S == 0 || S > G || B > MAX_B) {
            close(in_fd); return 4;
        }
        size_t base_bytes = 64 + N * 8 + N * 8 + N * 4 + G * 4 + K * N * 8;
        size_t probe_bytes = (mode == 1) ? ((3 * K + 2) * 8) : 0;
        if (fsize != base_bytes + probe_bytes) { close(in_fd); return 3; }
    }

    void *raw_buf = mmap(NULL, fsize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (raw_buf == MAP_FAILED) { close(in_fd); return 8; }
    memcpy(raw_buf, hdr, 64);
    if (fsize > 64 && read_all(in_fd, (uint8_t *)raw_buf + 64, fsize - 64) != 0) {
        munmap(raw_buf, fsize); close(in_fd); return 3;
    }
    close(in_fd);

    if (mode == 2) {
        const uint8_t *in_p = (const uint8_t *)raw_buf + 64;
        size_t out_bytes = 64 + 2 * N * 8;
        uint8_t *out_buf = (uint8_t *)malloc(out_bytes);
        if (!out_buf) { munmap(raw_buf, fsize); return 8; }
        double *exp_o = (double *)(out_buf + 64);
        double *ln_o = exp_o + N;
        uint64_t frq = read_cntfrq(), t0 = read_ticks();
        size_t i = 0;
#if defined(__aarch64__)
        for (; i + 1 < N; i += 2) {
            double tmp2[2];
            memcpy(tmp2, in_p + i * 8, 16);
            float64x2_t vx = vld1q_f64(tmp2);
            vst1q_f64(exp_o + i, neon_exp_2d(vx));
            vst1q_f64(ln_o + i, neon_ln_2d(vx));
        }
#endif
        for (; i < N; i++) {
            double v; memcpy(&v, in_p + i * 8, 8);
            exp_o[i] = exact_exp_s(v);
            ln_o[i] = exact_ln_s(v);
        }
        uint64_t t1 = read_ticks();
        uint64_t ohdr[8] = { NBO1_MAGIC, 2, N, 0, 0, t1 - t0, frq, 0 };
        memcpy(out_buf, ohdr, 64);
        int rc = write_output_atomic(argv[2], &in_st, out_buf, out_bytes);
        free(out_buf); munmap(raw_buf, fsize);
        return rc;
    }

    /* Aligned byte-pointer decoding (clean under -fsanitize=alignment even for odd N+G!) */
    const uint8_t *p = (const uint8_t *)raw_buf + 64;
    const uint8_t *y_p = p; p += N * 8;
    const uint8_t *w_p = p; p += N * 8;
    const uint8_t *cl_p = p; p += N * 4;
    const uint8_t *st_p = p; p += G * 4;
    const uint8_t *X_p = p; p += K * N * 8;
    const uint8_t *probe_p = (mode == 1) ? p : NULL;

    double sum_w = 0.0;
    size_t n_pos = 0;
    int y_max = 0;
    for (size_t i = 0; i < N; i++) {
        double yi, wi; uint32_t cli;
        memcpy(&yi, y_p + i * 8, 8);
        memcpy(&wi, w_p + i * 8, 8);
        memcpy(&cli, cl_p + i * 4, 4);
        if (!is_finite_d(yi) || yi < 0.0 || yi > 1e7 || floor(yi) != yi) { munmap(raw_buf, fsize); return 5; }
        if (!is_finite_d(wi) || wi < 0.0) { munmap(raw_buf, fsize); return 5; }
        if (cli >= G) { munmap(raw_buf, fsize); return 5; }
        sum_w += wi;
        if (yi > 0.0) n_pos++;
        if ((int)yi > y_max) y_max = (int)yi;
    }
    if (!is_finite_d(sum_w) || sum_w <= 0.0 || n_pos == 0 || n_pos == N) { munmap(raw_buf, fsize); return 5; }
    for (size_t g = 0; g < G; g++) {
        uint32_t stg; memcpy(&stg, st_p + g * 4, 4);
        if (stg >= S) { munmap(raw_buf, fsize); return 5; }
    }
    for (size_t idx = 0; idx < K * N; idx++) {
        double xv; memcpy(&xv, X_p + idx * 8, 8);
        if (!is_finite_d(xv)) { munmap(raw_buf, fsize); return 5; }
    }
    double probe_copy[3 * 64 + 2];
    if (mode == 1) {
        memcpy(probe_copy, probe_p, (3 * K + 2) * sizeof(double));
        for (size_t idx = 0; idx < 3 * K + 2; idx++) {
            if (!is_finite_d(probe_copy[idx])) { munmap(raw_buf, fsize); return 5; }
        }
    }

    Workspace ws;
    memset(&ws, 0, sizeof(ws));
    ws.N = N; ws.N_pad = (N + 7) & ~(size_t)7;
    ws.K = K; ws.G = G; ws.S = S; ws.B = B; ws.y_max = y_max;
    ws.N_pos = n_pos; ws.N_pos_pad = (n_pos + 7) & ~(size_t)7;
    size_t p_boot = 4 * K + 2;
    int tcap = (y_max < TABLE_CAP ? y_max : TABLE_CAP) + 1;

    ws.y = (double *)calloc(ws.N_pad, sizeof(double));
    ws.y_int = (uint32_t *)calloc(ws.N_pad, sizeof(uint32_t));
    ws.w = (double *)calloc(ws.N_pad, sizeof(double));
    ws.z_bin = (double *)calloc(ws.N_pad, sizeof(double));
    ws.cluster_id = (uint32_t *)calloc(ws.N_pad, sizeof(uint32_t));
    ws.stratum_of_cluster = (uint32_t *)calloc(G, sizeof(uint32_t));
    ws.X_col = (double *)calloc(K * ws.N_pad, sizeof(double));
    ws.y_pos = (double *)calloc(ws.N_pos_pad, sizeof(double));
    ws.y_pos_int = (uint32_t *)calloc(ws.N_pos_pad, sizeof(uint32_t));
    ws.w_pos = (double *)calloc(ws.N_pos_pad, sizeof(double));
    ws.cl_pos = (uint32_t *)calloc(ws.N_pos_pad, sizeof(uint32_t));
    ws.pos_idx = (uint32_t *)calloc(ws.N_pos, sizeof(uint32_t));
    ws.X_pos_col = (double *)calloc(K * ws.N_pos_pad, sizeof(double));
    ws.lfact = (double *)calloc((size_t)tcap, sizeof(double));
    ws.A0 = (double *)calloc((size_t)tcap, sizeof(double));
    ws.A1 = (double *)calloc((size_t)tcap, sizeof(double));
    ws.A2 = (double *)calloc((size_t)tcap, sizeof(double));
    ws.eta = (double *)calloc(ws.N_pad, sizeof(double));
    ws.d_eta = (double *)calloc(ws.N_pad, sizeof(double));
    ws.d_delta = (double *)calloc(ws.N_pad, sizeof(double));
    ws.d2_ee = (double *)calloc(ws.N_pad, sizeof(double));
    ws.d2_ed = (double *)calloc(ws.N_pad, sizeof(double));
    ws.tmp_eg0 = (double *)calloc(ws.N_pad, sizeof(double));
    ws.tmp_ez0 = (double *)calloc(ws.N_pad, sizeof(double));
    ws.tmp_p0 = (double *)calloc(ws.N_pad, sizeof(double));
    ws.tmp_m0 = (double *)calloc(ws.N_pad, sizeof(double));
    ws.stratum_off = (uint32_t *)calloc(S + 1, sizeof(uint32_t));
    ws.stratum_cls = (uint32_t *)calloc(G, sizeof(uint32_t));
    ws.Sg = (double *)calloc(G * (K + 1), sizeof(double));
    ws.active = (uint8_t *)calloc(G, 1);
    ws.D_g = (double *)calloc(G, sizeof(double));
    ws.diff_arr = (double *)calloc(ws.N_pad, sizeof(double));
    ws.draws = (double *)calloc((B + 1) * p_boot, sizeof(double));
    ws.wb = (double *)calloc(ws.N_pad, sizeof(double));
    ws.wb_pos = (double *)calloc(ws.N_pos_pad, sizeof(double));
    ws.mult = (double *)calloc(G, sizeof(double));
    ws.col_vals = (double *)calloc(B + 1, sizeof(double));
    ws.boot_se = (double *)calloc(p_boot, sizeof(double));
    ws.boot_lo = (double *)calloc(p_boot, sizeof(double));
    ws.boot_hi = (double *)calloc(p_boot, sizeof(double));

    if (!ws.y || !ws.y_int || !ws.w || !ws.z_bin || !ws.cluster_id || !ws.stratum_of_cluster ||
        !ws.X_col || !ws.y_pos || !ws.y_pos_int || !ws.w_pos || !ws.cl_pos || !ws.pos_idx ||
        !ws.X_pos_col || !ws.lfact || !ws.A0 || !ws.A1 || !ws.A2 || !ws.eta || !ws.d_eta ||
        !ws.d_delta || !ws.d2_ee || !ws.d2_ed || !ws.tmp_eg0 || !ws.tmp_ez0 || !ws.tmp_p0 ||
        !ws.tmp_m0 || !ws.stratum_off || !ws.stratum_cls || !ws.Sg || !ws.active || !ws.D_g ||
        !ws.diff_arr || !ws.draws || !ws.wb || !ws.wb_pos || !ws.mult || !ws.col_vals ||
        !ws.boot_se || !ws.boot_lo || !ws.boot_hi) {
        munmap(raw_buf, fsize); return 8;
    }

    memcpy(ws.y, y_p, N * sizeof(double));
    memcpy(ws.w, w_p, N * sizeof(double));
    memcpy(ws.cluster_id, cl_p, N * sizeof(uint32_t));
    memcpy(ws.stratum_of_cluster, st_p, G * sizeof(uint32_t));
    for (size_t k = 0; k < K; k++) memcpy(ws.X_col + k * ws.N_pad, X_p + k * N * 8, N * sizeof(double));
    munmap(raw_buf, fsize);

    size_t pi = 0;
    for (size_t i = 0; i < N; i++) {
        ws.y_int[i] = (uint32_t)ws.y[i];
        if (ws.y[i] > 0.0) {
            ws.z_bin[i] = 1.0;
            ws.y_pos[pi] = ws.y[i];
            ws.y_pos_int[pi] = (uint32_t)ws.y[i];
            ws.w_pos[pi] = ws.w[i];
            ws.cl_pos[pi] = ws.cluster_id[i];
            ws.pos_idx[pi] = (uint32_t)i;
            pi++;
        }
    }
    for (size_t k = 0; k < K; k++) {
        const double *src = ws.X_col + k * ws.N_pad;
        double *dst = ws.X_pos_col + k * ws.N_pos_pad;
        for (size_t j = 0; j < n_pos; j++) dst[j] = src[ws.pos_idx[j]];
    }
    for (int j = 1; j < tcap; j++) ws.lfact[j] = ws.lfact[j - 1] + exact_ln_s((double)j);

    for (size_t g = 0; g < G; g++) ws.stratum_off[ws.stratum_of_cluster[g] + 1]++;
    for (size_t s = 0; s < S; s++) ws.stratum_off[s + 1] += ws.stratum_off[s];
    uint32_t *cur = (uint32_t *)calloc(S, sizeof(uint32_t));
    if (!cur) return 8;
    for (size_t g = 0; g < G; g++) {
        uint32_t s = ws.stratum_of_cluster[g];
        ws.stratum_cls[ws.stratum_off[s] + cur[s]++] = (uint32_t)g;
    }
    free(cur);
    for (size_t s = 0; s < S; s++) {
        uint32_t ns = ws.stratum_off[s + 1] - ws.stratum_off[s];
        if (ns == 1) ws.has_singleton = 1;
        else if (ns >= 2) ws.non_singleton_strata++;
    }
    detect_feature_schema(&ws);

    uint64_t cntfrq = read_cntfrq();
    size_t out_doubles = (mode == 1) ? (3 * K + 5) : (23 * K + 34);
    size_t out_bytes = 64 + out_doubles * 8;
    uint8_t *out_buf = (uint8_t *)calloc(out_bytes, 1);
    if (!out_buf) return 8;
    double *out_d = (double *)(out_buf + 64);

    /* Identical compute-timer boundary to dist/nbhurdle_arm64 (zero alloc inside!) */
    uint64_t t_start = read_ticks();
    uint64_t status_flags = 0;

    if (mode == 1) {
        double ll_nb = 0.0, ll_lg = 0.0, ll_zt = 0.0;
        double g_nb[65], g_lg[64], g_zt[65];
        eval_nb2(&ws, probe_copy, ws.w, 0, &ll_nb, g_nb, NULL);
        eval_logit(&ws, probe_copy + K + 1, ws.w, 0, &ll_lg, g_lg, NULL);
        eval_ztnb2(&ws, probe_copy + 2 * K + 1, ws.w_pos, 0, &ll_zt, g_zt, NULL);
        out_d[0] = ll_nb; out_d[1] = ll_lg; out_d[2] = ll_zt;
        memcpy(out_d + 3, g_nb, (K + 1) * sizeof(double));
        memcpy(out_d + 3 + K + 1, g_lg, K * sizeof(double));
        memcpy(out_d + 3 + 2 * K + 1, g_zt, (K + 1) * sizeof(double));
    } else {
        int P = (int)K + 1;
        double beta_pois[64] = {0}, g_pois[64], nh_pois[64 * 64];
        double yw_sum = dot_simd(ws.N_pad, ws.w, ws.y);
        double zw_sum = dot_simd(ws.N_pad, ws.w, ws.z_bin);
        double ybar = yw_sum / sum_w;
        beta_pois[0] = exact_ln_s(ybar > 1e-3 ? ybar : 1e-3);
        double ll_pois = 0.0; int it_pois = 0, bnd_pois = 0;
        int conv_pois = fit_newton(&ws, MODEL_POIS, (int)K, beta_pois, ws.w, 60, 1e-10, &ll_pois, g_pois, nh_pois, &it_pois, &bnd_pois);

        double theta_nb2[65] = {0}, g_nb2[65], nh_nb2[65 * 65], se_nb2[65];
        memcpy(theta_nb2, beta_pois, K * sizeof(double));
        theta_nb2[K] = 0.0;
        double ll_nb2 = 0.0; int it_nb2 = 0, bnd_nb2 = 0;
        int conv_nb2 = fit_newton(&ws, MODEL_NB2, P, theta_nb2, ws.w, 80, 1e-10, &ll_nb2, g_nb2, nh_nb2, &it_nb2, &bnd_nb2);
        eval_nb2(&ws, theta_nb2, ws.w, 1, &ll_nb2, g_nb2, nh_nb2);
        if (compute_cluster_se(&ws, P, N, ws.N_pad, K, G, ws.X_col, ws.w, ws.d_eta, ws.d_delta, ws.cluster_id, nh_nb2, se_nb2) != 0) return 8;

        double gamma_lg[64] = {0}, g_lg[64], nh_lg[64 * 64], se_lg[64];
        double pbar = zw_sum / sum_w;
        gamma_lg[0] = exact_ln_s(pbar / (1.0 - pbar));
        double ll_lg = 0.0; int it_lg = 0, bnd_lg = 0;
        int conv_lg = fit_newton(&ws, MODEL_LOGIT, (int)K, gamma_lg, ws.w, 80, 1e-10, &ll_lg, g_lg, nh_lg, &it_lg, &bnd_lg);
        eval_logit(&ws, gamma_lg, ws.w, 1, &ll_lg, g_lg, nh_lg);
        if (compute_cluster_se(&ws, (int)K, N, ws.N_pad, K, G, ws.X_col, ws.w, ws.d_eta, NULL, ws.cluster_id, nh_lg, se_lg) != 0) return 8;

        double theta_zt[65] = {0}, g_zt[65], nh_zt[65 * 65], se_zt[65];
        memcpy(theta_zt, theta_nb2, (size_t)P * sizeof(double));
        double ll_zt = 0.0; int it_zt = 0, bnd_zt = 0;
        int conv_zt = fit_newton(&ws, MODEL_ZTNB2, P, theta_zt, ws.w_pos, 80, 1e-10, &ll_zt, g_zt, nh_zt, &it_zt, &bnd_zt);
        eval_ztnb2(&ws, theta_zt, ws.w_pos, 1, &ll_zt, g_zt, nh_zt);
        if (compute_cluster_se(&ws, P, n_pos, ws.N_pos_pad, K, G, ws.X_pos_col, ws.w_pos, ws.d_eta, ws.d_delta, ws.cl_pos, nh_zt, se_zt) != 0) return 8;

        double ame_nb2[64];
        double mean_ey_nb2 = compute_nb2_ames(&ws, ws.w, theta_nb2, ame_nb2);

        double mean_ey_h = 0.0, mean_p = 0.0;
        double ame_h[64], ame_ext[64], ame_int[64];
        compute_hurdle_ames(&ws, ws.w, gamma_lg, theta_zt, &mean_ey_h, &mean_p, ame_h, ame_ext, ame_int);

        double alpha_nb = exact_exp_s(theta_nb2[K]), inv_anb = 1.0 / alpha_nb;
        double alpha_zt = exact_exp_s(theta_zt[K]), inv_azt = 1.0 / alpha_zt;
        memset(ws.D_g, 0, G * sizeof(double));
        double sum_diff = 0.0;
        compute_eta_simd(ws.N_pad, K, ws.X_col, theta_nb2, ws.eta);
        compute_eta_simd(ws.N_pad, K, ws.X_col, gamma_lg, ws.d_eta);
        build_alpha_tables(&ws, alpha_nb);
        for (size_t i = 0; i < N; i++) {
            double enb = ws.eta[i], elg = ws.d_eta[i];
            double mu_nb = exact_exp_s(enb), yi = ws.y[i];
            int yint = (int)ws.y_int[i];
            double a0, a1, a2; get_a_terms(&ws, yint, alpha_nb, &a0, &a1, &a2);
            double ll_nb_i = a0 + yi * enb - (yi + inv_anb) * exact_log1p_s(alpha_nb * mu_nb);
            double ae = fabs(elg);
            double ll_lg_i = ws.z_bin[i] * elg - (elg >= 0.0 ? elg : 0.0) - exact_log1p_s(exact_exp_s(-ae));
            ws.diff_arr[i] = ll_lg_i - ll_nb_i;
        }
        compute_eta_simd(ws.N_pad, K, ws.X_col, theta_zt, ws.eta);
        build_alpha_tables(&ws, alpha_zt);
        for (size_t i = 0; i < N; i++) {
            if (ws.y[i] > 0.0) {
                double ezt = ws.eta[i], mu_zt = exact_exp_s(ezt), yi = ws.y[i];
                int yint = (int)ws.y_int[i];
                double a0, a1, a2; get_a_terms(&ws, yint, alpha_zt, &a0, &a1, &a2);
                double L = exact_log1p_s(alpha_zt * mu_zt), u = inv_azt * L;
                double c_val = (u > 40.0) ? 0.0 : -exact_log1p_s(-exact_exp_s(-u));
                ws.diff_arr[i] += a0 + yi * ezt - (yi + inv_azt) * L + c_val;
            }
            double wd = ws.w[i] * ws.diff_arr[i];
            sum_diff += wd;
            ws.D_g[ws.cluster_id[i]] += wd;
        }
        double dbar = sum_diff / sum_w, var_iid = 0.0;
        for (size_t i = 0; i < N; i++) { double dv = ws.diff_arr[i] - dbar; var_iid += ws.w[i] * dv * dv; }
        double D_bar = sum_diff / (double)G, var_cl = 0.0;
        for (size_t g = 0; g < G; g++) { double dv = ws.D_g[g] - D_bar; var_cl += dv * dv; }
        if (G > 1) var_cl *= (double)G / (double)(G - 1);
        double bic_pen = 0.5 * (double)K * exact_ln_s((double)N);
        double qnan = make_qnan();
        double vuong_raw_iid = (var_iid > 1e-30) ? (sum_diff / sqrt(var_iid)) : qnan;
        double vuong_bic_iid = (var_iid > 1e-30) ? ((sum_diff - bic_pen) / sqrt(var_iid)) : qnan;
        double vuong_raw_cl  = (G >= 2 && var_cl > 1e-30) ? (sum_diff / sqrt(var_cl)) : qnan;
        double vuong_bic_cl  = (G >= 2 && var_cl > 1e-30) ? ((sum_diff - bic_pen) / sqrt(var_cl)) : qnan;

        size_t boot_ok = 0, boot_bnd_zt = 0;
        if (B > 0) {
            uint64_t rng = seed;
            for (size_t b = 0; b < B; b++) {
                memset(ws.mult, 0, G * sizeof(double));
                for (size_t s = 0; s < S; s++) {
                    uint32_t off = ws.stratum_off[s];
                    uint32_t ns = ws.stratum_off[s + 1] - off;
                    if (ns <= 1) {
                        for (uint32_t j = 0; j < ns; j++) ws.mult[ws.stratum_cls[off + j]] = 1.0;
                    } else {
                        uint32_t ms = ns - 1;
                        double sc = (double)ns / (double)ms;
                        for (uint32_t j = 0; j < ms; j++) {
                            uint64_t u64 = splitmix64_next(&rng);
                            uint32_t idx = (uint32_t)(((__uint128_t)u64 * ns) >> 64);
                            ws.mult[ws.stratum_cls[off + idx]] += sc;
                        }
                    }
                }
                double sw0 = 0.0, swp = 0.0;
                for (size_t i = 0; i < N; i++) {
                    double wbi = ws.w[i] * ws.mult[ws.cluster_id[i]];
                    ws.wb[i] = wbi;
                    if (ws.y_int[i] == 0) sw0 += wbi; else swp += wbi;
                }
                if (sw0 <= 0.0 || swp <= 0.0) continue;
                for (size_t j = 0; j < n_pos; j++) ws.wb_pos[j] = ws.wb[ws.pos_idx[j]];

                double b_nb[65], b_lg[64], b_zt[65], gb[65], nhb[65 * 65];
                memcpy(b_nb, theta_nb2, (size_t)P * sizeof(double));
                memcpy(b_lg, gamma_lg, K * sizeof(double));
                memcpy(b_zt, theta_zt, (size_t)P * sizeof(double));
                double llb = 0.0; int itb = 0, bnd1 = 0, bnd2 = 0, bnd3 = 0;
                int ok1 = fit_newton(&ws, MODEL_NB2, P, b_nb, ws.wb, 40, 1e-8, &llb, gb, nhb, &itb, &bnd1);
                int ok2 = fit_newton(&ws, MODEL_LOGIT, (int)K, b_lg, ws.wb, 40, 1e-8, &llb, gb, nhb, &itb, &bnd2);
                int ok3 = fit_newton(&ws, MODEL_ZTNB2, P, b_zt, ws.wb_pos, 40, 1e-8, &llb, gb, nhb, &itb, &bnd3);
                if (ok1 && ok2 && ok3) {
                    if (bnd3) boot_bnd_zt++;
                    double b_ame[64];
                    compute_hurdle_ames(&ws, ws.wb, b_lg, b_zt, NULL, NULL, b_ame, NULL, NULL);
                    double *dst = ws.draws + boot_ok * p_boot;
                    memcpy(dst, b_nb, (size_t)P * sizeof(double));
                    memcpy(dst + P, b_lg, K * sizeof(double));
                    memcpy(dst + P + K, b_zt, (size_t)P * sizeof(double));
                    memcpy(dst + 2 * P + K, b_ame, K * sizeof(double));
                    boot_ok++;
                }
            }
            if (ws.non_singleton_strata == 0 || boot_ok < 2) {
                for (size_t j = 0; j < p_boot; j++) {
                    ws.boot_se[j] = qnan; ws.boot_lo[j] = qnan; ws.boot_hi[j] = qnan;
                }
            } else {
                for (size_t j = 0; j < p_boot; j++) {
                    double mean = 0.0;
                    for (size_t b = 0; b < boot_ok; b++) {
                        double v = ws.draws[b * p_boot + j];
                        ws.col_vals[b] = v; mean += v;
                    }
                    mean /= (double)boot_ok;
                    double ss = 0.0;
                    for (size_t b = 0; b < boot_ok; b++) { double d = ws.col_vals[b] - mean; ss += d * d; }
                    ws.boot_se[j] = sqrt(ss / (double)(boot_ok - 1));
                    qsort(ws.col_vals, boot_ok, sizeof(double), cmp_double);
                    double pos_lo = 0.025 * (double)(boot_ok - 1), pos_hi = 0.975 * (double)(boot_ok - 1);
                    size_t ilo = (size_t)pos_lo, ihi = (size_t)pos_hi;
                    double flo = pos_lo - (double)ilo, fhi = pos_hi - (double)ihi;
                    ws.boot_lo[j] = ws.col_vals[ilo] * (1.0 - flo) + ws.col_vals[ilo + (ilo + 1 < boot_ok ? 1 : 0)] * flo;
                    ws.boot_hi[j] = ws.col_vals[ihi] * (1.0 - fhi) + ws.col_vals[ihi + (ihi + 1 < boot_ok ? 1 : 0)] * fhi;
                }
            }
        }

        double gn_nb = 0.0, gn_lg = 0.0, gn_zt = 0.0;
        for (int j = 0; j < P; j++) if (fabs(g_nb2[j]) > gn_nb) gn_nb = fabs(g_nb2[j]);
        for (size_t j = 0; j < K; j++) if (fabs(g_lg[j]) > gn_lg) gn_lg = fabs(g_lg[j]);
        for (int j = 0; j < P; j++) if (fabs(g_zt[j]) > gn_zt) gn_zt = fabs(g_zt[j]);

        double ll_h = ll_lg + ll_zt, lnN = exact_ln_s((double)N);
        size_t o = 0;
        out_d[o++] = ll_pois; out_d[o++] = ll_nb2; out_d[o++] = ll_lg; out_d[o++] = ll_zt; out_d[o++] = ll_h;
        out_d[o++] = -2.0 * ll_pois + 2.0 * (double)K;
        out_d[o++] = -2.0 * ll_pois + (double)K * lnN;
        out_d[o++] = -2.0 * ll_nb2 + 2.0 * (double)(K + 1);
        out_d[o++] = -2.0 * ll_nb2 + (double)(K + 1) * lnN;
        out_d[o++] = -2.0 * ll_h + 2.0 * (double)(2 * K + 1);
        out_d[o++] = -2.0 * ll_h + (double)(2 * K + 1) * lnN;
        out_d[o++] = vuong_raw_iid; out_d[o++] = vuong_bic_iid;
        out_d[o++] = vuong_raw_cl; out_d[o++] = vuong_bic_cl;
        out_d[o++] = gn_nb; out_d[o++] = gn_lg; out_d[o++] = gn_zt;
        out_d[o++] = mean_ey_nb2; out_d[o++] = mean_ey_h; out_d[o++] = mean_p;
        out_d[o++] = sum_w; out_d[o++] = (double)n_pos; out_d[o++] = 2.0 * (ll_nb2 - ll_pois);

        memcpy(out_d + o, beta_pois, K * sizeof(double)); o += K;
        memcpy(out_d + o, theta_nb2, (K + 1) * sizeof(double)); o += K + 1;
        memcpy(out_d + o, se_nb2, (K + 1) * sizeof(double)); o += K + 1;
        memcpy(out_d + o, ame_nb2, K * sizeof(double)); o += K;
        memcpy(out_d + o, gamma_lg, K * sizeof(double)); o += K;
        memcpy(out_d + o, se_lg, K * sizeof(double)); o += K;
        memcpy(out_d + o, theta_zt, (K + 1) * sizeof(double)); o += K + 1;
        memcpy(out_d + o, se_zt, (K + 1) * sizeof(double)); o += K + 1;
        memcpy(out_d + o, ame_h, K * sizeof(double)); o += K;
        memcpy(out_d + o, ame_ext, K * sizeof(double)); o += K;
        memcpy(out_d + o, ame_int, K * sizeof(double)); o += K;
        memcpy(out_d + o, ws.boot_se, p_boot * sizeof(double)); o += p_boot;
        memcpy(out_d + o, ws.boot_lo, p_boot * sizeof(double)); o += p_boot;
        memcpy(out_d + o, ws.boot_hi, p_boot * sizeof(double)); o += p_boot;

        status_flags = (uint64_t)(conv_nb2 ? 1 : 0)
                     | (uint64_t)(conv_lg ? 2 : 0)
                     | (uint64_t)(conv_zt ? 4 : 0)
                     | (uint64_t)(bnd_nb2 ? 8 : 0)
                     | (uint64_t)(bnd_zt ? 16 : 0)
                     | (uint64_t)(conv_pois ? 32 : 0)
                     | (uint64_t)(ws.has_singleton ? 64 : 0)
                     | ((uint64_t)(it_nb2 & 0xFF) << 8)
                     | ((uint64_t)(it_lg & 0xFF) << 16)
                     | ((uint64_t)(it_zt & 0xFF) << 24)
                     | ((uint64_t)(boot_ok & 0xFFFF) << 32)
                     | ((uint64_t)(boot_bnd_zt & 0xFFFF) << 48);
    }

    uint64_t t_end = read_ticks();
    for (size_t i = 0; i < out_doubles; i++) {
        if (is_inf_d(out_d[i])) { free(out_buf); return 7; }
        if (!is_finite_d(out_d[i]) && !output_nan_allowed(i, K, mode)) { free(out_buf); return 7; }
    }

    uint64_t ohdr[8] = { NBO1_MAGIC, mode, N, K, B, t_end - t_start, cntfrq, status_flags };
    memcpy(out_buf, ohdr, 64);

    int rc = write_output_atomic(argv[2], &in_st, out_buf, out_bytes);
    free(out_buf);
    return rc;
}
