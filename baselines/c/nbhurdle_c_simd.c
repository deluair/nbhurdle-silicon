/* Fair NEON-C matched baseline for NB2 & Hurdle-NB2 (MEPS 2024 Healthcare Visits).
 * Compiled with: clang -O3 -mcpu=native -lm
 * Uses <arm_neon.h> FP64 NEON intrinsics, inline vectorized Estrin exp_2d/ln_2d
 * (with 2^54 subnormal normalization), 4-accumulator dot products & Gram updates,
 * zero-gamma prefix tables, and exact same ABI/security/timer boundaries.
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
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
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
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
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

    uint64x2_t m_ovf = vcgeq_f64(x, hi_lim);
    uint64x2_t m_unf = vcleq_f64(x, lo_lim);
    uint64x2_t m_nan = vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(vceqq_f64(x, x))));
    res = vbslq_f64(m_ovf, vdupq_n_f64(INFINITY), res);
    res = vbslq_f64(m_unf, vdupq_n_f64(0.0), res);
    res = vbslq_f64(m_nan, x, res);
    return res;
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

static inline float64x2_t neon_log1p_2d(float64x2_t u) {
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t s = vaddq_f64(one, u);
    float64x2_t d = vsubq_f64(s, one);
    uint64x2_t tiny = vcltq_f64(vabsq_f64(u), vdupq_n_f64(1e-4));
    float64x2_t tay = vmulq_f64(u, vfmaq_f64(one, u,
                      vfmaq_f64(vdupq_n_f64(-0.5), u,
                      vfmaq_f64(vdupq_n_f64(1.0 / 3.0), u,
                      vfmaq_f64(vdupq_n_f64(-0.25), u, vdupq_n_f64(0.2))))));
    float64x2_t safe_d = vbslq_f64(tiny, one, d);
    float64x2_t gen = vmulq_f64(neon_ln_2d(s), vdivq_f64(u, safe_d));
    return vbslq_f64(tiny, tay, gen);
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
        for (int j = i + 1; j < P; j++) L[i * P + j] = 0.0;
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
    double *y, *w, *z_bin;
    uint32_t *y_int;
    uint32_t *cluster_id, *stratum_of_cluster;
    double *X_col;
    size_t N_pos, N_pos_pad;
    double *y_pos, *w_pos;
    uint32_t *y_pos_int, *cl_pos, *pos_idx;
    double *X_pos_col;
    double *lfact, *A0, *A1, *A2;
    double *eta, *d_eta, *d_delta, *d2_ee, *d2_ed;
    uint32_t *stratum_off, *stratum_cls;
} Workspace;

static void build_alpha_tables(Workspace *ws, double alpha) {
    int cap = ws->y_max < TABLE_CAP ? ws->y_max : TABLE_CAP;
    ws->A0[0] = 0.0; ws->A1[0] = 0.0; ws->A2[0] = 0.0;
    for (int j = 0; j < cap; j++) {
        double t = alpha * (double)j;
        double inv = 1.0 / (1.0 + t);
        ws->A0[j + 1] = ws->A0[j] + exact_log1p_s(t);
        ws->A1[j + 1] = ws->A1[j] + t * inv;
        ws->A2[j + 1] = ws->A2[j] + t * inv * inv;
    }
}

static inline void get_a_terms(const Workspace *ws, int yi, double alpha,
                               double *a0, double *a1, double *a2) {
    if (yi <= TABLE_CAP) { *a0 = ws->A0[yi]; *a1 = ws->A1[yi]; *a2 = ws->A2[yi]; return; }
    double s0 = ws->A0[TABLE_CAP], s1 = ws->A1[TABLE_CAP], s2 = ws->A2[TABLE_CAP];
    for (int j = TABLE_CAP; j < yi; j++) {
        double t = alpha * (double)j;
        double inv = 1.0 / (1.0 + t);
        s0 += exact_log1p_s(t); s1 += t * inv; s2 += t * inv * inv;
    }
    *a0 = s0; *a1 = s1; *a2 = s2;
}

static inline double get_lfact(const Workspace *ws, int yi) {
    if (yi <= TABLE_CAP) return ws->lfact[yi];
    double s = ws->lfact[TABLE_CAP];
    for (int j = TABLE_CAP + 1; j <= yi; j++) s += exact_ln_s((double)j);
    return s;
}

static void compute_eta_simd(size_t Np, size_t K, const double *X_col, const double *beta, double *eta) {
#if defined(__aarch64__)
    float64x2_t b0 = vdupq_n_f64(beta[0]);
    const double *x0 = X_col;
    for (size_t i = 0; i < Np; i += 8) {
        vst1q_f64(eta + i + 0, vmulq_f64(b0, vld1q_f64(x0 + i + 0)));
        vst1q_f64(eta + i + 2, vmulq_f64(b0, vld1q_f64(x0 + i + 2)));
        vst1q_f64(eta + i + 4, vmulq_f64(b0, vld1q_f64(x0 + i + 4)));
        vst1q_f64(eta + i + 6, vmulq_f64(b0, vld1q_f64(x0 + i + 6)));
    }
    for (size_t k = 1; k < K; k++) {
        float64x2_t bk = vdupq_n_f64(beta[k]);
        const double *xk = X_col + k * Np;
        for (size_t i = 0; i < Np; i += 8) {
            vst1q_f64(eta + i + 0, vfmaq_f64(vld1q_f64(eta + i + 0), bk, vld1q_f64(xk + i + 0)));
            vst1q_f64(eta + i + 2, vfmaq_f64(vld1q_f64(eta + i + 2), bk, vld1q_f64(xk + i + 2)));
            vst1q_f64(eta + i + 4, vfmaq_f64(vld1q_f64(eta + i + 4), bk, vld1q_f64(xk + i + 4)));
            vst1q_f64(eta + i + 6, vfmaq_f64(vld1q_f64(eta + i + 6), bk, vld1q_f64(xk + i + 6)));
        }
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

static double dot_simd(size_t Np, const double *a, const double *b) {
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

static void weighted_gram_simd(size_t Np, size_t K, size_t P, const double *X_col,
                               const double *w_h, double *negH) {
#if defined(__aarch64__)
    for (size_t a = 0; a < K; a++) {
        const double *xa = X_col + a * Np;
        for (size_t b = a; b < K; b++) {
            const double *xb = X_col + b * Np;
            float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
            float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
            for (size_t i = 0; i < Np; i += 8) {
                float64x2_t w0 = vmulq_f64(vld1q_f64(w_h + i + 0), vld1q_f64(xa + i + 0));
                float64x2_t w1 = vmulq_f64(vld1q_f64(w_h + i + 2), vld1q_f64(xa + i + 2));
                float64x2_t w2 = vmulq_f64(vld1q_f64(w_h + i + 4), vld1q_f64(xa + i + 4));
                float64x2_t w3 = vmulq_f64(vld1q_f64(w_h + i + 6), vld1q_f64(xa + i + 6));
                s0 = vfmaq_f64(s0, w0, vld1q_f64(xb + i + 0));
                s1 = vfmaq_f64(s1, w1, vld1q_f64(xb + i + 2));
                s2 = vfmaq_f64(s2, w2, vld1q_f64(xb + i + 4));
                s3 = vfmaq_f64(s3, w3, vld1q_f64(xb + i + 6));
            }
            double h = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
            negH[a * P + b] = h;
            negH[b * P + a] = h;
        }
    }
#else
    for (size_t a = 0; a < K; a++) {
        const double *xa = X_col + a * Np;
        for (size_t b = a; b < K; b++) {
            const double *xb = X_col + b * Np;
            double h = 0.0;
            for (size_t i = 0; i < Np; i++) h += w_h[i] * xa[i] * xb[i];
            negH[a * P + b] = h;
            negH[b * P + a] = h;
        }
    }
#endif
}

static void eval_poisson(Workspace *ws, const double *beta, const double *w,
                         int need_hess, double *ll_out, double *grad, double *negH) {
    size_t Np = ws->N_pad, K = ws->K;
    compute_eta_simd(Np, K, ws->X_col, beta, ws->eta);
    double ll = 0.0;
#if defined(__aarch64__)
    float64x2_t ll_v = vdupq_n_f64(0.0);
    float64x2_t lim_hi = vdupq_n_f64(30.0), lim_lo = vdupq_n_f64(-30.0);
    for (size_t i = 0; i < Np; i += 2) {
        float64x2_t e = vminq_f64(vmaxq_f64(vld1q_f64(ws->eta + i), lim_lo), lim_hi);
        float64x2_t mu = neon_exp_2d(e);
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t yi = vld1q_f64(ws->y + i);
        double lf0 = get_lfact(ws, (int)ws->y_int[i]);
        double lf1 = get_lfact(ws, (int)ws->y_int[i + 1]);
        float64x2_t lf = { lf0, lf1 };
        ll_v = vfmaq_f64(ll_v, wi, vsubq_f64(vfmsq_f64(vmulq_f64(yi, e), vdupq_n_f64(1.0), mu), lf));
        vst1q_f64(ws->d_eta + i, vmulq_f64(wi, vsubq_f64(yi, mu)));
        if (need_hess) vst1q_f64(ws->d2_ee + i, vmulq_f64(wi, mu));
    }
    ll = vaddvq_f64(ll_v);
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
    for (size_t a = 0; a < K; a++) grad[a] = dot_simd(Np, ws->d_eta, ws->X_col + a * Np);
    if (need_hess) weighted_gram_simd(Np, K, K, ws->X_col, ws->d2_ee, negH);
}

static void eval_nb2(Workspace *ws, const double *theta, const double *w,
                     int need_hess, double *ll_out, double *grad, double *negH) {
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
    for (size_t i = 0; i < Np; i += 2) {
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t e = vminq_f64(vmaxq_f64(vld1q_f64(ws->eta + i), lim_lo), lim_hi);
        float64x2_t mu = neon_exp_2d(e);
        float64x2_t yi = vld1q_f64(ws->y + i);
        int y0 = (int)ws->y_int[i], y1 = (int)ws->y_int[i + 1];
        double a00, a10, a20, a01, a11, a21;
        get_a_terms(ws, y0, alpha, &a00, &a10, &a20);
        get_a_terms(ws, y1, alpha, &a01, &a11, &a21);
        float64x2_t va0 = { a00 - get_lfact(ws, y0), a01 - get_lfact(ws, y1) };
        float64x2_t va1 = { a10, a11 };
        float64x2_t va2 = { a20, a21 };

        float64x2_t am = vmulq_f64(va, mu);
        float64x2_t L = neon_log1p_2d(am);
        float64x2_t q = vdivq_f64(vone, vaddq_f64(vone, am));
        float64x2_t ymm = vsubq_f64(yi, mu);
        float64x2_t opay = vfmaq_f64(vone, va, yi);
        float64x2_t invaL = vmulq_f64(vinva, L);

        float64x2_t lli = vfmsq_f64(vfmaq_f64(va0, yi, e), vaddq_f64(yi, vinva), L);
        v_ll = vfmaq_f64(v_ll, wi, lli);

        float64x2_t de = vmulq_f64(q, ymm);
        float64x2_t dd = vfmsq_f64(vaddq_f64(va1, invaL), vmulq_f64(mu, opay), q);
        vst1q_f64(ws->d_eta + i, vmulq_f64(wi, de));
        vst1q_f64(ws->d_delta + i, vmulq_f64(wi, dd));
        v_gd = vfmaq_f64(v_gd, wi, dd);

        if (need_hess) {
            float64x2_t q2 = vmulq_f64(q, q);
            float64x2_t d2ee = vmulq_f64(vmulq_f64(mu, opay), q2);
            float64x2_t d2ed = vmulq_f64(vmulq_f64(am, ymm), q2);
            float64x2_t d2dd = vsubq_f64(vaddq_f64(invaL, d2ed), vfmaq_f64(va2, mu, q));
            vst1q_f64(ws->d2_ee + i, vmulq_f64(wi, d2ee));
            vst1q_f64(ws->d2_ed + i, vmulq_f64(wi, d2ed));
            v_nh = vfmaq_f64(v_nh, wi, d2dd);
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
        ll += wi * (a0 - get_lfact(ws, yint) + yi * e - (yi + inv_a) * L);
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
    for (size_t a = 0; a < K; a++) grad[a] = dot_simd(Np, ws->d_eta, ws->X_col + a * Np);
    if (need_hess) {
        weighted_gram_simd(Np, K, P, ws->X_col, ws->d2_ee, negH);
        for (size_t a = 0; a < K; a++) {
            double hed = dot_simd(Np, ws->d2_ed, ws->X_col + a * Np);
            negH[a * P + K] = hed;
            negH[K * P + a] = hed;
        }
        negH[K * P + K] = nh_dd;
    }
}

static void eval_logit(Workspace *ws, const double *gamma, const double *w,
                       int need_hess, double *ll_out, double *grad, double *negH) {
    size_t Np = ws->N_pad, K = ws->K;
    compute_eta_simd(Np, K, ws->X_col, gamma, ws->eta);
    double ll = 0.0;
#if defined(__aarch64__)
    float64x2_t v_ll = vdupq_n_f64(0.0);
    float64x2_t vone = vdupq_n_f64(1.0), vzero = vdupq_n_f64(0.0);
    float64x2_t lim_hi = vdupq_n_f64(35.0), lim_lo = vdupq_n_f64(-35.0);
    for (size_t i = 0; i < Np; i += 2) {
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t e = vminq_f64(vmaxq_f64(vld1q_f64(ws->eta + i), lim_lo), lim_hi);
        float64x2_t ae = vabsq_f64(e);
        float64x2_t em = neon_exp_2d(vnegq_f64(ae));
        float64x2_t pos_e = vmaxq_f64(e, vzero);
        uint64x2_t ge0 = vcgeq_f64(e, vzero);
        float64x2_t denom = vaddq_f64(vone, em);
        float64x2_t num = vbslq_f64(ge0, vone, em);
        float64x2_t p = vdivq_f64(num, denom);
        float64x2_t zi = vld1q_f64(ws->z_bin + i);
        float64x2_t lli = vsubq_f64(vfmsq_f64(vmulq_f64(zi, e), vone, pos_e), neon_log1p_2d(em));
        v_ll = vfmaq_f64(v_ll, wi, lli);
        vst1q_f64(ws->d_eta + i, vmulq_f64(wi, vsubq_f64(zi, p)));
        if (need_hess) vst1q_f64(ws->d2_ee + i, vmulq_f64(wi, vmulq_f64(p, vsubq_f64(vone, p))));
    }
    ll = vaddvq_f64(v_ll);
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
    for (size_t a = 0; a < K; a++) grad[a] = dot_simd(Np, ws->d_eta, ws->X_col + a * Np);
    if (need_hess) weighted_gram_simd(Np, K, K, ws->X_col, ws->d2_ee, negH);
}

static void eval_ztnb2(Workspace *ws, const double *theta, const double *w_pos,
                       int need_hess, double *ll_out, double *grad, double *negH) {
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
    for (size_t i = 0; i < Np; i += 2) {
        float64x2_t wi = vld1q_f64(w_pos + i);
        float64x2_t e = vminq_f64(vmaxq_f64(vld1q_f64(ws->eta + i), lim_lo), lim_hi);
        float64x2_t mu = neon_exp_2d(e);
        float64x2_t yi = vld1q_f64(ws->y_pos + i);
        int y0 = (int)ws->y_pos_int[i], y1 = (int)ws->y_pos_int[i + 1];
        double a00, a10, a20, a01, a11, a21;
        get_a_terms(ws, y0, alpha, &a00, &a10, &a20);
        get_a_terms(ws, y1, alpha, &a01, &a11, &a21);
        float64x2_t va0 = { a00 - get_lfact(ws, y0), a01 - get_lfact(ws, y1) };
        float64x2_t va1 = { a10, a11 };
        float64x2_t va2 = { a20, a21 };

        float64x2_t am = vmulq_f64(va, mu);
        float64x2_t L = neon_log1p_2d(am);
        float64x2_t q = vdivq_f64(vone, vaddq_f64(vone, am));
        float64x2_t u = vmulq_f64(vinva, L);

        /* Truncation terms R and c_val */
        float64x2_t p0 = neon_exp_2d(vnegq_f64(u));
        float64x2_t omp = vsubq_f64(vone, p0);
        uint64x2_t m_big = vcgtq_f64(u, u_big);
        uint64x2_t m_tiny = vcltq_f64(u, u_tiny);
        float64x2_t em1 = vmulq_f64(u, vfmaq_f64(vone, u,
                          vfmaq_f64(vdupq_n_f64(0.5), u,
                          vfmaq_f64(vdupq_n_f64(1.0 / 6.0), u, vdupq_n_f64(1.0 / 24.0)))));
        float64x2_t safe_omp = vbslq_f64(vorrq_u64(m_big, m_tiny), vone, omp);
        float64x2_t safe_em1 = vbslq_f64(m_tiny, em1, vone);
        float64x2_t R = vdivq_f64(p0, safe_omp);
        float64x2_t c_val = vnegq_f64(neon_log1p_2d(vnegq_f64(vbslq_f64(vorrq_u64(m_big, m_tiny), vzero, p0))));
        R = vbslq_f64(m_tiny, vdivq_f64(vone, safe_em1), R);
        c_val = vbslq_f64(m_tiny, neon_ln_2d(vdivq_f64(vaddq_f64(vone, safe_em1), safe_em1)), c_val);
        R = vbslq_f64(m_big, vzero, R);
        c_val = vbslq_f64(m_big, vzero, c_val);

        float64x2_t ymm = vsubq_f64(yi, mu);
        float64x2_t opay = vfmaq_f64(vone, va, yi);
        float64x2_t lli = vaddq_f64(vfmsq_f64(vfmaq_f64(va0, yi, e), vaddq_f64(yi, vinva), L), c_val);
        v_ll = vfmaq_f64(v_ll, wi, lli);

        float64x2_t ue = vmulq_f64(mu, q);
        float64x2_t ud = vsubq_f64(ue, u);
        float64x2_t de = vfmsq_f64(vmulq_f64(q, ymm), R, ue);
        float64x2_t dd = vfmsq_f64(vfmsq_f64(vaddq_f64(va1, u), vmulq_f64(mu, opay), q), R, ud);
        vst1q_f64(ws->d_eta + i, vmulq_f64(wi, de));
        vst1q_f64(ws->d_delta + i, vmulq_f64(wi, dd));
        v_gd = vfmaq_f64(v_gd, wi, dd);

        if (need_hess) {
            float64x2_t q2 = vmulq_f64(q, q);
            float64x2_t d2ee_nb = vnegq_f64(vmulq_f64(vmulq_f64(mu, opay), q2));
            float64x2_t d2ed_nb = vnegq_f64(vmulq_f64(vmulq_f64(am, ymm), q2));
            float64x2_t d2dd_nb = vaddq_f64(vsubq_f64(vaddq_f64(va2, ue), u), d2ed_nb);

            float64x2_t uee = vmulq_f64(mu, q2);
            float64x2_t ued = vnegq_f64(vmulq_f64(am, uee));
            float64x2_t udd = vaddq_f64(vsubq_f64(u, ue), ued);
            float64x2_t R1 = vmulq_f64(R, vaddq_f64(vone, R));

            float64x2_t d2ee = vfmaq_f64(vfmsq_f64(d2ee_nb, R, uee), R1, vmulq_f64(ue, ue));
            float64x2_t d2ed = vfmaq_f64(vfmsq_f64(d2ed_nb, R, ued), R1, vmulq_f64(ue, ud));
            float64x2_t d2dd = vfmaq_f64(vfmsq_f64(d2dd_nb, R, udd), R1, vmulq_f64(ud, ud));
            vst1q_f64(ws->d2_ee + i, vnegq_f64(vmulq_f64(wi, d2ee)));
            vst1q_f64(ws->d2_ed + i, vnegq_f64(vmulq_f64(wi, d2ed)));
            v_nh = vfmsq_f64(v_nh, wi, d2dd);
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
        if (u <= 40.0) {
            double p0 = exact_exp_s(-u);
            R = p0 / (1.0 - p0);
            c_val = -exact_log1p_s(-p0);
        }
        ll += wi * (a0 - get_lfact(ws, yint) + yi * e - (yi + inv_a) * L + c_val);
        double ue = mu * q, ud = ue - u;
        ws->d_eta[i] = wi * (q * (yi - mu) - R * ue);
        double dd = (a1 + u - mu * (1.0 + alpha * yi) * q) - R * ud;
        ws->d_delta[i] = wi * dd; gd += wi * dd;
        if (need_hess) {
            double q2 = q * q, R1 = R * (1.0 + R);
            double d2ee = -mu * (1.0 + alpha * yi) * q2 - R * mu * q2 + R1 * ue * ue;
            double d2ed = -alpha * mu * (yi - mu) * q2 + R * alpha * mu * mu * q2 + R1 * ue * ud;
            double d2dd = (a2 - u + ue - alpha * mu * (yi - mu) * q2) - R * (u - ue - alpha * mu * mu * q2) + R1 * ud * ud;
            ws->d2_ee[i] = -wi * d2ee;
            ws->d2_ed[i] = -wi * d2ed;
            nh_dd += -wi * d2dd;
        }
    }
#endif
    *ll_out = ll;
    grad[K] = gd;
    for (size_t a = 0; a < K; a++) grad[a] = dot_simd(Np, ws->d_eta, ws->X_pos_col + a * Np);
    if (need_hess) {
        weighted_gram_simd(Np, K, P, ws->X_pos_col, ws->d2_ee, negH);
        for (size_t a = 0; a < K; a++) {
            double hed = dot_simd(Np, ws->d2_ed, ws->X_pos_col + a * Np);
            negH[a * P + K] = hed;
            negH[K * P + a] = hed;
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

static int fit_newton(Workspace *ws, ModelKind kind, int P, double *theta, const double *w,
                      int max_iter, double tol, double *ll_out, double *grad_out,
                      double *negH_out, int *iters_out, int *boundary_out) {
    double M[65 * 65], L[65 * 65], step[65], cand[65], g_c[65], nh_c[65 * 65];
    double ll = 0.0;
    int has_delta = (kind == MODEL_NB2 || kind == MODEL_ZTNB2);
    *boundary_out = 0;
    eval_dispatch(ws, kind, theta, w, 1, &ll, grad_out, negH_out);

    for (int it = 0; it < max_iter; it++) {
        int freeze_delta = 0;
        if (has_delta && ((theta[P - 1] <= -16.0 && grad_out[P - 1] <= 0.0) ||
                          (theta[P - 1] >= 7.5 && grad_out[P - 1] >= 0.0))) {
            freeze_delta = 1;
            *boundary_out = 1;
        }
        int Peff = freeze_delta ? (P - 1) : P;
        double gnorm = 0.0;
        for (int j = 0; j < Peff; j++) {
            double a = fabs(grad_out[j]);
            if (a > gnorm) gnorm = a;
        }
        if (gnorm < tol) {
            *ll_out = ll;
            *iters_out = it;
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
            return gnorm < 1e-6;
        }
    }
    *ll_out = ll;
    *iters_out = max_iter;
    double gnorm = 0.0;
    for (int j = 0; j < P; j++) { double a = fabs(grad_out[j]); if (a > gnorm) gnorm = a; }
    return gnorm < 1e-7;
}

static int compute_cluster_se(int P, size_t N, size_t Np, size_t K, size_t G,
                              const double *X_col, const double *d_eta,
                              const double *d_delta, const uint32_t *cl,
                              const double *negH, double *se_out) {
    double *Sg = (double *)calloc(G * (size_t)P, sizeof(double));
    uint8_t *active = (uint8_t *)calloc(G, 1);
    if (!Sg || !active) { free(Sg); free(active); return -1; }
    for (size_t i = 0; i < N; i++) {
        uint32_t g = cl[i];
        active[g] = 1;
        double de = d_eta[i];
        double *row = Sg + (size_t)g * (size_t)P;
        for (size_t k = 0; k < K; k++) row[k] += de * X_col[k * Np + i];
        if (d_delta) row[K] += d_delta[i];
    }
    size_t G_eff = 0;
    for (size_t g = 0; g < G; g++) G_eff += active[g];
    double scale = (G_eff > 1) ? ((double)G_eff / (double)(G_eff - 1)) : 1.0;

    double meat[65 * 65], Ainv[65 * 65], L[65 * 65], rhs[65], col[65], tmp[65 * 65];
    memset(meat, 0, (size_t)(P * P) * sizeof(double));
    for (size_t g = 0; g < G; g++) {
        const double *r = Sg + g * (size_t)P;
        for (int a = 0; a < P; a++)
            for (int b = a; b < P; b++) meat[a * P + b] += r[a] * r[b];
    }
    for (int a = 0; a < P; a++)
        for (int b = 0; b < a; b++) meat[a * P + b] = meat[b * P + a];
    free(Sg); free(active);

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
        v *= scale;
        se_out[i] = v > 0.0 ? sqrt(v) : 0.0;
    }
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void compute_hurdle_ames(Workspace *ws, const double *w,
                                const double *gamma, const double *theta_zt,
                                double *mean_ey_out, double *mean_p_out,
                                double *ame_out, double *ext_out, double *int_out) {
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
    for (size_t i = 0; i < Np; i += 2) {
        float64x2_t wi = vld1q_f64(w + i);
        float64x2_t eg = vminq_f64(vmaxq_f64(vld1q_f64(ws->eta + i), vdupq_n_f64(-35.0)), vdupq_n_f64(35.0));
        float64x2_t ez = vminq_f64(vmaxq_f64(vld1q_f64(ws->d_eta + i), vdupq_n_f64(-30.0)), vdupq_n_f64(30.0));
        float64x2_t p = vdivq_f64(vone, vaddq_f64(vone, neon_exp_2d(vnegq_f64(eg))));
        float64x2_t mu = neon_exp_2d(ez);
        float64x2_t am = vmulq_f64(va, mu);
        float64x2_t L = neon_log1p_2d(am);
        float64x2_t u = vmulq_f64(vinva, L);
        float64x2_t q = vdivq_f64(vone, vaddq_f64(vone, am));

        float64x2_t p0 = neon_exp_2d(vnegq_f64(u));
        float64x2_t omp = vsubq_f64(vone, p0);
        uint64x2_t m_big = vcgtq_f64(u, u_big);
        uint64x2_t m_tiny = vcltq_f64(u, u_tiny);
        float64x2_t em1 = vmulq_f64(u, vfmaq_f64(vone, u, vfmaq_f64(vdupq_n_f64(0.5), u, vdupq_n_f64(1.0 / 6.0))));
        float64x2_t safe_omp = vbslq_f64(vorrq_u64(m_big, m_tiny), vone, omp);
        float64x2_t safe_em1 = vbslq_f64(m_tiny, em1, vone);
        float64x2_t R = vdivq_f64(p0, safe_omp);
        float64x2_t m_pos = vdivq_f64(mu, safe_omp);
        float64x2_t R_t = vdivq_f64(vone, safe_em1);
        R = vbslq_f64(m_tiny, R_t, R);
        m_pos = vbslq_f64(m_tiny, vmulq_f64(mu, vaddq_f64(vone, R_t)), m_pos);
        R = vbslq_f64(m_big, vzero, R);
        m_pos = vbslq_f64(m_big, mu, m_pos);

        float64x2_t ey = vmulq_f64(p, m_pos);
        v_sw = vaddq_f64(v_sw, wi);
        v_sp = vfmaq_f64(v_sp, wi, p);
        v_sey = vfmaq_f64(v_sey, wi, ey);
        v_sext = vfmaq_f64(v_sext, wi, vmulq_f64(ey, vsubq_f64(vone, p)));
        v_sint = vfmaq_f64(v_sint, wi, vmulq_f64(ey, vfmsq_f64(vone, R, vmulq_f64(mu, q))));
    }
    sw = vaddvq_f64(v_sw);
    sp = vaddvq_f64(v_sp);
    sey = vaddvq_f64(v_sey);
    sext = vaddvq_f64(v_sext);
    sint = vaddvq_f64(v_sint);
#else
    for (size_t i = 0; i < ws->N; i++) {
        double wi = w[i];
        if (wi == 0.0) continue;
        double eg = ws->eta[i], ez = ws->d_eta[i];
        double p = 1.0 / (1.0 + exact_exp_s(-eg));
        double mu = exact_exp_s(ez);
        double am = alpha * mu, L = exact_log1p_s(am), u = inv_a * L, q = 1.0 / (1.0 + am);
        double p0 = u > 40.0 ? 0.0 : exact_exp_s(-u);
        double omp = 1.0 - p0;
        double R = p0 / omp, m_pos = mu / omp;
        sw += wi; sp += wi * p; sey += wi * p * m_pos;
        sext += wi * p * (1.0 - p) * m_pos;
        sint += wi * p * m_pos * (1.0 - R * mu * q);
    }
#endif
    double ef = sext / sw, inf = sint / sw;
    if (mean_ey_out) *mean_ey_out = sey / sw;
    if (mean_p_out) *mean_p_out = sp / sw;
    for (size_t k = 0; k < K; k++) {
        double e_k = ef * gamma[k], i_k = inf * theta_zt[k];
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

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 3;
    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0 || !S_ISREG(in_st.st_mode) || in_st.st_size < 64) { close(in_fd); return 3; }
    size_t fsize = (size_t)in_st.st_size;
    void *raw_buf = mmap(NULL, fsize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (raw_buf == MAP_FAILED) { close(in_fd); return 8; }
    if (read_all(in_fd, raw_buf, fsize) != 0) { munmap(raw_buf, fsize); close(in_fd); return 3; }
    close(in_fd);

    uint64_t hdr[8];
    memcpy(hdr, raw_buf, 64);
    uint64_t magic = hdr[0], N = hdr[1], K = hdr[2], G = hdr[3], S = hdr[4], B = hdr[5], seed = hdr[6], flags = hdr[7];
    uint64_t mode = flags & 0xFULL;
    if (magic != NBH1_MAGIC || mode > 2) { munmap(raw_buf, fsize); return 4; }

    if (mode == 2) {
        if (N == 0 || N > MAX_N || fsize != 64 + N * 8) { munmap(raw_buf, fsize); return 4; }
        const double *in_x = (const double *)((const uint8_t *)raw_buf + 64);
        size_t out_bytes = 64 + 2 * N * 8;
        uint8_t *out_buf = (uint8_t *)malloc(out_bytes);
        if (!out_buf) { munmap(raw_buf, fsize); return 8; }
        double *exp_o = (double *)(out_buf + 64);
        double *ln_o = exp_o + N;
        uint64_t frq = read_cntfrq(), t0 = read_ticks();
        size_t i = 0;
#if defined(__aarch64__)
        for (; i + 1 < N; i += 2) {
            float64x2_t vx = vld1q_f64(in_x + i);
            vst1q_f64(exp_o + i, neon_exp_2d(vx));
            vst1q_f64(ln_o + i, neon_ln_2d(vx));
        }
#endif
        for (; i < N; i++) {
            exp_o[i] = exact_exp_s(in_x[i]);
            ln_o[i] = exact_ln_s(in_x[i]);
        }
        uint64_t t1 = read_ticks();
        uint64_t ohdr[8] = { NBO1_MAGIC, 2, N, 0, 0, t1 - t0, frq, 0 };
        memcpy(out_buf, ohdr, 64);
        int out_fd = open(argv[2], O_WRONLY | O_CREAT, 0644);
        if (out_fd < 0) { free(out_buf); munmap(raw_buf, fsize); return 6; }
        struct stat out_st;
        if (fstat(out_fd, &out_st) != 0 ||
            (out_st.st_dev == in_st.st_dev && out_st.st_ino == in_st.st_ino)) {
            close(out_fd); free(out_buf); munmap(raw_buf, fsize); return 6;
        }
        if (ftruncate(out_fd, 0) != 0 || write_all(out_fd, out_buf, out_bytes) != 0 || close(out_fd) != 0) {
            free(out_buf); munmap(raw_buf, fsize); return 6;
        }
        free(out_buf); munmap(raw_buf, fsize);
        return 0;
    }

    if (N == 0 || N > MAX_N || K == 0 || K > MAX_K || G == 0 || G > N || S == 0 || S > G || B > MAX_B) {
        munmap(raw_buf, fsize); return 4;
    }
    size_t base_bytes = 64 + N * 8 + N * 8 + N * 4 + G * 4 + K * N * 8;
    size_t probe_bytes = (mode == 1) ? ((3 * K + 2) * 8) : 0;
    if (fsize != base_bytes + probe_bytes) { munmap(raw_buf, fsize); return 3; }

    const uint8_t *p = (const uint8_t *)raw_buf + 64;
    const double *y_in = (const double *)p; p += N * 8;
    const double *w_in = (const double *)p; p += N * 8;
    const uint32_t *cl_in = (const uint32_t *)p; p += N * 4;
    const uint32_t *st_in = (const uint32_t *)p; p += G * 4;
    const double *X_in = (const double *)p; p += K * N * 8;
    const double *probe_in = (mode == 1) ? (const double *)p : NULL;

    double sum_w = 0.0;
    size_t n_pos = 0;
    int y_max = 0;
    for (size_t i = 0; i < N; i++) {
        double yi = y_in[i], wi = w_in[i];
        if (!is_finite_d(yi) || yi < 0.0 || yi > 1e7 || floor(yi) != yi) { munmap(raw_buf, fsize); return 5; }
        if (!is_finite_d(wi) || wi < 0.0) { munmap(raw_buf, fsize); return 5; }
        if (cl_in[i] >= G) { munmap(raw_buf, fsize); return 5; }
        sum_w += wi;
        if (yi > 0.0) n_pos++;
        if ((int)yi > y_max) y_max = (int)yi;
    }
    if (!is_finite_d(sum_w) || sum_w <= 0.0 || n_pos == 0 || n_pos == N) { munmap(raw_buf, fsize); return 5; }
    for (size_t g = 0; g < G; g++) if (st_in[g] >= S) { munmap(raw_buf, fsize); return 5; }
    for (size_t idx = 0; idx < K * N; idx++) if (!is_finite_d(X_in[idx])) { munmap(raw_buf, fsize); return 5; }
    if (mode == 1) {
        for (size_t idx = 0; idx < 3 * K + 2; idx++) if (!is_finite_d(probe_in[idx])) { munmap(raw_buf, fsize); return 5; }
    }

    Workspace ws;
    memset(&ws, 0, sizeof(ws));
    ws.N = N; ws.N_pad = (N + 7) & ~(size_t)7;
    ws.K = K; ws.G = G; ws.S = S; ws.B = B; ws.y_max = y_max;
    ws.N_pos = n_pos; ws.N_pos_pad = (n_pos + 7) & ~(size_t)7;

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

    int tcap = (y_max < TABLE_CAP ? y_max : TABLE_CAP) + 1;
    ws.lfact = (double *)calloc((size_t)tcap, sizeof(double));
    ws.A0 = (double *)calloc((size_t)tcap, sizeof(double));
    ws.A1 = (double *)calloc((size_t)tcap, sizeof(double));
    ws.A2 = (double *)calloc((size_t)tcap, sizeof(double));
    ws.eta = (double *)calloc(ws.N_pad, sizeof(double));
    ws.d_eta = (double *)calloc(ws.N_pad, sizeof(double));
    ws.d_delta = (double *)calloc(ws.N_pad, sizeof(double));
    ws.d2_ee = (double *)calloc(ws.N_pad, sizeof(double));
    ws.d2_ed = (double *)calloc(ws.N_pad, sizeof(double));
    ws.stratum_off = (uint32_t *)calloc(S + 1, sizeof(uint32_t));
    ws.stratum_cls = (uint32_t *)calloc(G, sizeof(uint32_t));
    if (!ws.y || !ws.w || !ws.X_col || !ws.X_pos_col || !ws.A0 || !ws.d2_ed) { munmap(raw_buf, fsize); return 8; }

    memcpy(ws.y, y_in, N * sizeof(double));
    memcpy(ws.w, w_in, N * sizeof(double));
    memcpy(ws.cluster_id, cl_in, N * sizeof(uint32_t));
    memcpy(ws.stratum_of_cluster, st_in, G * sizeof(uint32_t));
    for (size_t k = 0; k < K; k++) memcpy(ws.X_col + k * ws.N_pad, X_in + k * N, N * sizeof(double));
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
    for (size_t g = 0; g < G; g++) {
        uint32_t s = ws.stratum_of_cluster[g];
        ws.stratum_cls[ws.stratum_off[s] + cur[s]++] = (uint32_t)g;
    }
    free(cur);

    double probe_copy[3 * 64 + 2];
    if (mode == 1) memcpy(probe_copy, probe_in, (3 * K + 2) * sizeof(double));
    munmap(raw_buf, fsize);

    uint64_t cntfrq = read_cntfrq();
    size_t out_doubles = (mode == 1) ? (3 * K + 5) : (23 * K + 34);
    size_t out_bytes = 64 + out_doubles * 8;
    uint8_t *out_buf = (uint8_t *)calloc(out_bytes, 1);
    if (!out_buf) return 8;
    double *out_d = (double *)(out_buf + 64);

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
        fit_newton(&ws, MODEL_POIS, (int)K, beta_pois, ws.w, 60, 1e-10, &ll_pois, g_pois, nh_pois, &it_pois, &bnd_pois);

        double theta_nb2[65] = {0}, g_nb2[65], nh_nb2[65 * 65], se_nb2[65];
        memcpy(theta_nb2, beta_pois, K * sizeof(double));
        theta_nb2[K] = 0.0;
        double ll_nb2 = 0.0; int it_nb2 = 0, bnd_nb2 = 0;
        int conv_nb2 = fit_newton(&ws, MODEL_NB2, P, theta_nb2, ws.w, 80, 1e-10, &ll_nb2, g_nb2, nh_nb2, &it_nb2, &bnd_nb2);
        eval_nb2(&ws, theta_nb2, ws.w, 1, &ll_nb2, g_nb2, nh_nb2);
        if (compute_cluster_se(P, N, ws.N_pad, K, G, ws.X_col, ws.d_eta, ws.d_delta, ws.cluster_id, nh_nb2, se_nb2) != 0) return 8;

        double gamma_lg[64] = {0}, g_lg[64], nh_lg[64 * 64], se_lg[64];
        double pbar = zw_sum / sum_w;
        gamma_lg[0] = exact_ln_s(pbar / (1.0 - pbar));
        double ll_lg = 0.0; int it_lg = 0, bnd_lg = 0;
        int conv_lg = fit_newton(&ws, MODEL_LOGIT, (int)K, gamma_lg, ws.w, 80, 1e-10, &ll_lg, g_lg, nh_lg, &it_lg, &bnd_lg);
        eval_logit(&ws, gamma_lg, ws.w, 1, &ll_lg, g_lg, nh_lg);
        if (compute_cluster_se((int)K, N, ws.N_pad, K, G, ws.X_col, ws.d_eta, NULL, ws.cluster_id, nh_lg, se_lg) != 0) return 8;

        double theta_zt[65] = {0}, g_zt[65], nh_zt[65 * 65], se_zt[65];
        memcpy(theta_zt, theta_nb2, (size_t)P * sizeof(double));
        double ll_zt = 0.0; int it_zt = 0, bnd_zt = 0;
        int conv_zt = fit_newton(&ws, MODEL_ZTNB2, P, theta_zt, ws.w_pos, 80, 1e-10, &ll_zt, g_zt, nh_zt, &it_zt, &bnd_zt);
        eval_ztnb2(&ws, theta_zt, ws.w_pos, 1, &ll_zt, g_zt, nh_zt);
        if (compute_cluster_se(P, n_pos, ws.N_pos_pad, K, G, ws.X_pos_col, ws.d_eta, ws.d_delta, ws.cl_pos, nh_zt, se_zt) != 0) return 8;

        compute_eta_simd(ws.N_pad, K, ws.X_col, theta_nb2, ws.eta);
        double mean_ey_nb2 = 0.0;
        for (size_t i = 0; i < N; i++) mean_ey_nb2 += ws.w[i] * exact_exp_s(ws.eta[i]);
        mean_ey_nb2 /= sum_w;
        double ame_nb2[64];
        for (size_t k = 0; k < K; k++) ame_nb2[k] = theta_nb2[k] * mean_ey_nb2;

        double mean_ey_h = 0.0, mean_p = 0.0;
        double ame_h[64], ame_ext[64], ame_int[64];
        compute_hurdle_ames(&ws, ws.w, gamma_lg, theta_zt, &mean_ey_h, &mean_p, ame_h, ame_ext, ame_int);

        double alpha_nb = exact_exp_s(theta_nb2[K]), inv_anb = 1.0 / alpha_nb;
        double alpha_zt = exact_exp_s(theta_zt[K]), inv_azt = 1.0 / alpha_zt;
        double *D_g = (double *)calloc(G, sizeof(double));
        double *diff_arr = (double *)calloc(N, sizeof(double));
        double sum_diff = 0.0;
        compute_eta_simd(ws.N_pad, K, ws.X_col, theta_nb2, ws.eta);
        compute_eta_simd(ws.N_pad, K, ws.X_col, gamma_lg, ws.d_eta);
        build_alpha_tables(&ws, alpha_nb);
        for (size_t i = 0; i < N; i++) {
            double enb = ws.eta[i], elg = ws.d_eta[i];
            double mu_nb = exact_exp_s(enb), yi = ws.y[i];
            int yint = (int)ws.y_int[i];
            double a0, a1, a2; get_a_terms(&ws, yint, alpha_nb, &a0, &a1, &a2);
            double ll_nb_i = a0 - get_lfact(&ws, yint) + yi * enb - (yi + inv_anb) * exact_log1p_s(alpha_nb * mu_nb);
            double ae = fabs(elg);
            double ll_lg_i = ws.z_bin[i] * elg - (elg >= 0.0 ? elg : 0.0) - exact_log1p_s(exact_exp_s(-ae));
            diff_arr[i] = ll_lg_i - ll_nb_i;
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
                diff_arr[i] += a0 - get_lfact(&ws, yint) + yi * ezt - (yi + inv_azt) * L + c_val;
            }
            double wd = ws.w[i] * diff_arr[i];
            sum_diff += wd;
            D_g[ws.cluster_id[i]] += wd;
        }
        double dbar = sum_diff / sum_w, var_iid = 0.0;
        for (size_t i = 0; i < N; i++) { double dv = diff_arr[i] - dbar; var_iid += ws.w[i] * dv * dv; }
        double D_bar = sum_diff / (double)G, var_cl = 0.0;
        for (size_t g = 0; g < G; g++) { double dv = D_g[g] - D_bar; var_cl += dv * dv; }
        if (G > 1) var_cl *= (double)G / (double)(G - 1);
        double bic_pen = 0.5 * (double)K * exact_ln_s((double)N);
        double vuong_raw_iid = sum_diff / sqrt(var_iid > 1e-30 ? var_iid : 1e-30);
        double vuong_bic_iid = (sum_diff - bic_pen) / sqrt(var_iid > 1e-30 ? var_iid : 1e-30);
        double vuong_raw_cl = sum_diff / sqrt(var_cl > 1e-30 ? var_cl : 1e-30);
        double vuong_bic_cl = (sum_diff - bic_pen) / sqrt(var_cl > 1e-30 ? var_cl : 1e-30);
        free(D_g); free(diff_arr);

        size_t p_boot = 4 * K + 2;
        double *boot_se = (double *)calloc(p_boot, sizeof(double));
        double *boot_lo = (double *)calloc(p_boot, sizeof(double));
        double *boot_hi = (double *)calloc(p_boot, sizeof(double));
        size_t boot_ok = 0;

        if (B > 0) {
            double *draws = (double *)calloc(B * p_boot, sizeof(double));
            double *wb = (double *)calloc(ws.N_pad, sizeof(double));
            double *wb_pos = (double *)calloc(ws.N_pos_pad, sizeof(double));
            double *mult = (double *)calloc(G, sizeof(double));
            uint64_t rng = seed;
            for (size_t b = 0; b < B; b++) {
                memset(mult, 0, G * sizeof(double));
                for (size_t s = 0; s < S; s++) {
                    uint32_t off = ws.stratum_off[s];
                    uint32_t ns = ws.stratum_off[s + 1] - off;
                    if (ns <= 1) {
                        for (uint32_t j = 0; j < ns; j++) mult[ws.stratum_cls[off + j]] = 1.0;
                    } else {
                        uint32_t ms = ns - 1;
                        double sc = (double)ns / (double)ms;
                        for (uint32_t j = 0; j < ms; j++) {
                            uint64_t u64 = splitmix64_next(&rng);
                            uint32_t idx = (uint32_t)(((__uint128_t)u64 * ns) >> 64);
                            mult[ws.stratum_cls[off + idx]] += sc;
                        }
                    }
                }
                for (size_t i = 0; i < N; i++) wb[i] = ws.w[i] * mult[ws.cluster_id[i]];
                for (size_t j = 0; j < n_pos; j++) wb_pos[j] = wb[ws.pos_idx[j]];
                double b_nb[65], b_lg[64], b_zt[65], gb[65], nhb[65 * 65];
                memcpy(b_nb, theta_nb2, (size_t)P * sizeof(double));
                memcpy(b_lg, gamma_lg, K * sizeof(double));
                memcpy(b_zt, theta_zt, (size_t)P * sizeof(double));
                double llb = 0.0; int itb = 0, bndb = 0;
                int ok1 = fit_newton(&ws, MODEL_NB2, P, b_nb, wb, 40, 1e-8, &llb, gb, nhb, &itb, &bndb);
                int ok2 = fit_newton(&ws, MODEL_LOGIT, (int)K, b_lg, wb, 40, 1e-8, &llb, gb, nhb, &itb, &bndb);
                int ok3 = fit_newton(&ws, MODEL_ZTNB2, P, b_zt, wb_pos, 40, 1e-8, &llb, gb, nhb, &itb, &bndb);
                if (ok1 && ok2 && ok3) {
                    double b_ame[64];
                    compute_hurdle_ames(&ws, wb, b_lg, b_zt, NULL, NULL, b_ame, NULL, NULL);
                    double *dst = draws + boot_ok * p_boot;
                    memcpy(dst, b_nb, (size_t)P * sizeof(double));
                    memcpy(dst + P, b_lg, K * sizeof(double));
                    memcpy(dst + P + K, b_zt, (size_t)P * sizeof(double));
                    memcpy(dst + 2 * P + K, b_ame, K * sizeof(double));
                    boot_ok++;
                }
            }
            if (boot_ok > 1) {
                double *col_vals = (double *)malloc(boot_ok * sizeof(double));
                for (size_t j = 0; j < p_boot; j++) {
                    double mean = 0.0;
                    for (size_t b = 0; b < boot_ok; b++) { col_vals[b] = draws[b * p_boot + j]; mean += col_vals[b]; }
                    mean /= (double)boot_ok;
                    double ss = 0.0;
                    for (size_t b = 0; b < boot_ok; b++) { double d = col_vals[b] - mean; ss += d * d; }
                    boot_se[j] = sqrt(ss / (double)(boot_ok - 1));
                    qsort(col_vals, boot_ok, sizeof(double), cmp_double);
                    double pos_lo = 0.025 * (double)(boot_ok - 1), pos_hi = 0.975 * (double)(boot_ok - 1);
                    size_t ilo = (size_t)pos_lo, ihi = (size_t)pos_hi;
                    double flo = pos_lo - (double)ilo, fhi = pos_hi - (double)ihi;
                    boot_lo[j] = col_vals[ilo] * (1.0 - flo) + col_vals[ilo + (ilo + 1 < boot_ok ? 1 : 0)] * flo;
                    boot_hi[j] = col_vals[ihi] * (1.0 - fhi) + col_vals[ihi + (ihi + 1 < boot_ok ? 1 : 0)] * fhi;
                }
                free(col_vals);
            }
            free(draws); free(wb); free(wb_pos); free(mult);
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
        memcpy(out_d + o, boot_se, p_boot * sizeof(double)); o += p_boot;
        memcpy(out_d + o, boot_lo, p_boot * sizeof(double)); o += p_boot;
        memcpy(out_d + o, boot_hi, p_boot * sizeof(double)); o += p_boot;
        free(boot_se); free(boot_lo); free(boot_hi);

        status_flags = (uint64_t)(conv_nb2 ? 1 : 0) | (uint64_t)(conv_lg ? 2 : 0) | (uint64_t)(conv_zt ? 4 : 0)
                     | (uint64_t)(bnd_nb2 ? 8 : 0) | (uint64_t)(bnd_zt ? 16 : 0)
                     | ((uint64_t)(it_nb2 & 0xFF) << 8) | ((uint64_t)(it_lg & 0xFF) << 16)
                     | ((uint64_t)(it_zt & 0xFF) << 24) | ((uint64_t)(boot_ok & 0xFFFF) << 32);
    }

    uint64_t t_end = read_ticks();
    for (size_t i = 0; i < out_doubles; i++) if (!is_finite_d(out_d[i])) { free(out_buf); return 7; }

    uint64_t ohdr[8] = { NBO1_MAGIC, mode, N, K, B, t_end - t_start, cntfrq, status_flags };
    memcpy(out_buf, ohdr, 64);

    int out_fd = open(argv[2], O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) { free(out_buf); return 6; }
    struct stat out_st;
    if (fstat(out_fd, &out_st) != 0 ||
        (out_st.st_dev == in_st.st_dev && out_st.st_ino == in_st.st_ino)) {
        close(out_fd); free(out_buf); return 6;
    }
    if (ftruncate(out_fd, 0) != 0 || write_all(out_fd, out_buf, out_bytes) != 0 || close(out_fd) != 0) {
        free(out_buf); return 6;
    }
    free(out_buf);
    return 0;
}
