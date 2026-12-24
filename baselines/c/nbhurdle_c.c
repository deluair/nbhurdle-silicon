/* Scalar-C & Auto-Vec C matched baseline for NB2 & Hurdle-NB2 (MEPS 2024 Healthcare Visits).
 * Compiled in two transparent configurations:
 *   1. Scalar-C:   clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -o nbhurdle_c nbhurdle_c.c -lm
 *   2. Auto-Vec C: clang -O3 -mcpu=native -Wall -Wextra -o nbhurdle_c_autovec nbhurdle_c.c -lm
 * Exact same algorithm, discrete contrasts, stratified Taylor SEs, binary ABI (NBH1/NBO1),
 * aligned decoding, atomic output, and timer boundaries as dist/nbhurdle_arm64 and nbhurdle_c_simd.c.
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

static inline double exact_exp(double x) {
    if (!is_finite_d(x)) {
        uint64_t u;
        memcpy(&u, &x, sizeof(u));
        if ((u & 0x000FFFFFFFFFFFFFULL) != 0) return x; /* NaN */
        return (u >> 63) ? 0.0 : x; /* -Inf -> 0, +Inf -> +Inf */
    }
    if (x > 709.782712893384) return INFINITY;
    if (x <= -745.1332191019412) return 0.0;
    const double inv_ln2 = 1.44269504088896340736;
    const double ln2_hi  = 6.93147180369123816490e-01; /* 0x1.62e42fee00000p-1 */
    const double ln2_lo  = 1.90821492927058770002e-10; /* 0x1.a39ef35793c76p-33 */
    double kd = nearbyint(x * inv_ln2);
    int64_t k = (int64_t)kd;
    double r = (x - kd * ln2_hi) - kd * ln2_lo;
    double r2 = r * r;
    double r4 = r2 * r2;
    double r8 = r4 * r4;
    double p01 = 1.0 + r;
    double p23 = 0.5 + r * (1.0 / 6.0);
    double p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
    double p67 = (1.0 / 720.0) + r * (1.0 / 5040.0);
    double p89 = (1.0 / 40320.0) + r * (1.0 / 362880.0);
    double pAB = (1.0 / 3628800.0) + r * (1.0 / 39916800.0);
    double pCD = (1.0 / 479001600.0) + r * (1.0 / 6227020800.0);
    double q0 = p01 + p23 * r2;
    double q1 = p45 + p67 * r2;
    double q2 = (p89 + pAB * r2) + pCD * r4;
    double poly = (q0 + q1 * r4) + q2 * r8;
    int64_t k1 = k >> 1;
    int64_t k2 = k - k1;
    uint64_t u1 = (uint64_t)(k1 + 1023) << 52;
    uint64_t u2 = (uint64_t)(k2 + 1023) << 52;
    double s1, s2;
    memcpy(&s1, &u1, sizeof(s1));
    memcpy(&s2, &u2, sizeof(s2));
    return (poly * s1) * s2;
}

static inline double exact_ln(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    uint64_t exp_bits = (u >> 52) & 0x7FFULL;
    if (exp_bits == 0x7FFULL) {
        if ((u & 0x000FFFFFFFFFFFFFULL) != 0) return x; /* NaN */
        return (u >> 63) ? NAN : x; /* -Inf -> NaN, +Inf -> +Inf */
    }
    if ((u & 0x7FFFFFFFFFFFFFFFULL) == 0) return -INFINITY;
    if (u >> 63) return NAN;

    double exp_adj = 0.0;
    if (exp_bits == 0) {
        x *= 18014398509481984.0; /* 2^54 subnormal normalization */
        memcpy(&u, &x, sizeof(u));
        exp_adj = -54.0;
    }
    int64_t e_int = (int64_t)((u >> 52) & 0x7FFULL) - 1023;
    uint64_t m_bits = (u & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double e = (double)e_int + exp_adj;
    if (m_bits >= 0x3FF6A09E667F3BCDULL) {
        m_bits -= 0x0010000000000000ULL;
        e += 1.0;
    }
    double m;
    memcpy(&m, &m_bits, sizeof(m));
    double z = (m - 1.0) / (m + 1.0);
    double s = z * z;
    double s2 = s * s;
    double s4 = s2 * s2;
    double s8 = s4 * s4;
    double p01 = (2.0 / 3.0) + s * (2.0 / 5.0);
    double p23 = (2.0 / 7.0) + s * (2.0 / 9.0);
    double p45 = (2.0 / 11.0) + s * (2.0 / 13.0);
    double p67 = (2.0 / 15.0) + s * (2.0 / 17.0);
    double p8  = (2.0 / 19.0);
    double poly = ((p01 + p23 * s2) + (p45 + p67 * s2) * s4) + p8 * s8;
    const double ln2_hi = 6.93147180369123816490e-01;
    const double ln2_lo = 1.90821492927058770002e-10;
    double lo = (e * ln2_lo) + (z * s * poly);
    return (e * ln2_hi) + (2.0 * z + lo);
}

static inline double exact_log1p(double u) {
    if (u < 1e-4 && u > -1e-4) {
        return u * (1.0 + u * (-0.5 + u * ((1.0 / 3.0) + u * (-0.25 + u * 0.2))));
    }
    double s = 1.0 + u;
    double d = s - 1.0;
    if (d == 0.0) return u;
    return exact_ln(s) * (u / d);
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
    double *Sg, *D_g, *diff_arr, *draws, *wb, *wb_pos, *mult, *col_vals;
    uint8_t *active;
    double *boot_se, *boot_lo, *boot_hi;
    int col_type[64];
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
        raw_a0 += exact_log1p(t);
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
    return (y + 0.5) * exact_ln(y) - y + 0.91893853320467274178
           + inv_y * ((1.0 / 12.0) + inv_y2 * ((-1.0 / 360.0) + inv_y2 * (1.0 / 1260.0)));
}

static inline void get_a_terms(const Workspace *ws, int yi, double alpha,
                               double *a0_sub_lf, double *a1, double *a2) {
    if (yi <= TABLE_CAP) {
        *a0_sub_lf = ws->A0[yi];
        *a1 = ws->A1[yi];
        *a2 = ws->A2[yi];
        return;
    }
    double s0 = ws->A0[TABLE_CAP], s1 = ws->A1[TABLE_CAP], s2 = ws->A2[TABLE_CAP];
    for (int j = TABLE_CAP; j < yi; j++) {
        double t = alpha * (double)j;
        double inv = 1.0 / (1.0 + t);
        s0 += exact_ln((1.0 + t) / (double)(j + 1));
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

static void eval_poisson(Workspace *ws, const double *beta, const double *w,
                         int need_hess, double *ll_out, double *grad, double *negH) {
    size_t N = ws->N, Np = ws->N_pad, K = ws->K;
    for (size_t i = 0; i < N; i++) ws->eta[i] = 0.0;
    for (size_t k = 0; k < K; k++) {
        double bk = beta[k];
        const double *xk = ws->X_col + k * Np;
        for (size_t i = 0; i < N; i++) ws->eta[i] += bk * xk[i];
    }
    double ll = 0.0;
    for (size_t i = 0; i < N; i++) {
        double e = ws->eta[i];
        if (e > 30.0) e = 30.0;
        if (e < -30.0) e = -30.0;
        double mu = exact_exp(e);
        double wi = w[i], yi = ws->y[i];
        ll += wi * (yi * e - mu - get_lfact(ws, (int)ws->y_int[i]));
        ws->d_eta[i] = wi * (yi - mu);
        if (need_hess) ws->d2_ee[i] = wi * mu;
    }
    *ll_out = ll;
    for (size_t a = 0; a < K; a++) {
        const double *xa = ws->X_col + a * Np;
        double ga = 0.0;
        for (size_t i = 0; i < N; i++) ga += ws->d_eta[i] * xa[i];
        grad[a] = ga;
        if (need_hess) {
            for (size_t b = a; b < K; b++) {
                const double *xb = ws->X_col + b * Np;
                double h = 0.0;
                for (size_t i = 0; i < N; i++) h += ws->d2_ee[i] * xa[i] * xb[i];
                negH[a * K + b] = h;
                negH[b * K + a] = h;
            }
        }
    }
}

static void eval_nb2(Workspace *ws, const double *theta, const double *w,
                     int need_hess, double *ll_out, double *grad, double *negH) {
    size_t N = ws->N, Np = ws->N_pad, K = ws->K, P = K + 1;
    double delta = theta[K];
    double alpha = exact_exp(delta);
    double inv_a = 1.0 / alpha;
    build_alpha_tables(ws, alpha);

    for (size_t i = 0; i < N; i++) ws->eta[i] = 0.0;
    for (size_t k = 0; k < K; k++) {
        double bk = theta[k];
        const double *xk = ws->X_col + k * Np;
        for (size_t i = 0; i < N; i++) ws->eta[i] += bk * xk[i];
    }

    double ll = 0.0, gd = 0.0, nh_dd = 0.0;
    for (size_t i = 0; i < N; i++) {
        double wi = w[i];
        if (wi == 0.0) {
            ws->d_eta[i] = ws->d_delta[i] = ws->d2_ee[i] = ws->d2_ed[i] = 0.0;
            continue;
        }
        double e = ws->eta[i];
        if (e > 30.0) e = 30.0;
        if (e < -30.0) e = -30.0;
        double mu = exact_exp(e), yi = ws->y[i];
        int yint = (int)ws->y_int[i];
        double a0, a1, a2;
        get_a_terms(ws, yint, alpha, &a0, &a1, &a2);
        double am = alpha * mu;
        double L = exact_log1p(am);
        double q = 1.0 / (1.0 + am);
        double y_minus_mu = yi - mu;
        double one_p_ay = 1.0 + alpha * yi;

        ll += wi * (a0 + yi * e - (yi + inv_a) * L);
        double de = q * y_minus_mu;
        double dd = a1 + inv_a * L - mu * one_p_ay * q;
        ws->d_eta[i] = wi * de;
        ws->d_delta[i] = wi * dd;
        gd += wi * dd;
        if (need_hess) {
            double q2 = q * q;
            double d2ee = mu * one_p_ay * q2;
            double d2ed = alpha * mu * y_minus_mu * q2;
            double d2dd = -(a2 - inv_a * L + mu * q - d2ed);
            ws->d2_ee[i] = wi * d2ee;
            ws->d2_ed[i] = wi * d2ed;
            nh_dd += wi * d2dd;
        }
    }
    *ll_out = ll;
    grad[K] = gd;
    for (size_t a = 0; a < K; a++) {
        const double *xa = ws->X_col + a * Np;
        double ga = 0.0;
        for (size_t i = 0; i < N; i++) ga += ws->d_eta[i] * xa[i];
        grad[a] = ga;
    }
    if (need_hess) {
        for (size_t a = 0; a < K; a++) {
            const double *xa = ws->X_col + a * Np;
            double hed = 0.0;
            for (size_t i = 0; i < N; i++) hed += ws->d2_ed[i] * xa[i];
            negH[a * P + K] = hed;
            negH[K * P + a] = hed;
            for (size_t b = a; b < K; b++) {
                const double *xb = ws->X_col + b * Np;
                double h = 0.0;
                for (size_t i = 0; i < N; i++) h += ws->d2_ee[i] * xa[i] * xb[i];
                negH[a * P + b] = h;
                negH[b * P + a] = h;
            }
        }
        negH[K * P + K] = nh_dd;
    }
}

static void eval_logit(Workspace *ws, const double *gamma, const double *w,
                       int need_hess, double *ll_out, double *grad, double *negH) {
    size_t N = ws->N, Np = ws->N_pad, K = ws->K;
    for (size_t i = 0; i < N; i++) ws->eta[i] = 0.0;
    for (size_t k = 0; k < K; k++) {
        double gk = gamma[k];
        const double *xk = ws->X_col + k * Np;
        for (size_t i = 0; i < N; i++) ws->eta[i] += gk * xk[i];
    }
    double ll = 0.0;
    for (size_t i = 0; i < N; i++) {
        double wi = w[i];
        if (wi == 0.0) { ws->d_eta[i] = ws->d2_ee[i] = 0.0; continue; }
        double e = ws->eta[i];
        if (e > 35.0) e = 35.0;
        if (e < -35.0) e = -35.0;
        double ae = e >= 0.0 ? e : -e;
        double em = exact_exp(-ae);
        double pos_e = e >= 0.0 ? e : 0.0;
        double p = e >= 0.0 ? (1.0 / (1.0 + em)) : (em / (1.0 + em));
        double zi = ws->z_bin[i];
        ll += wi * (zi * e - pos_e - exact_log1p(em));
        ws->d_eta[i] = wi * (zi - p);
        if (need_hess) ws->d2_ee[i] = wi * p * (1.0 - p);
    }
    *ll_out = ll;
    for (size_t a = 0; a < K; a++) {
        const double *xa = ws->X_col + a * Np;
        double ga = 0.0;
        for (size_t i = 0; i < N; i++) ga += ws->d_eta[i] * xa[i];
        grad[a] = ga;
        if (need_hess) {
            for (size_t b = a; b < K; b++) {
                const double *xb = ws->X_col + b * Np;
                double h = 0.0;
                for (size_t i = 0; i < N; i++) h += ws->d2_ee[i] * xa[i] * xb[i];
                negH[a * K + b] = h;
                negH[b * K + a] = h;
            }
        }
    }
}

static void eval_ztnb2(Workspace *ws, const double *theta, const double *w_pos,
                       int need_hess, double *ll_out, double *grad, double *negH) {
    size_t N = ws->N_pos, Np = ws->N_pos_pad, K = ws->K, P = K + 1;
    double delta = theta[K];
    double alpha = exact_exp(delta);
    double inv_a = 1.0 / alpha;
    build_alpha_tables(ws, alpha);

    for (size_t i = 0; i < N; i++) ws->eta[i] = 0.0;
    for (size_t k = 0; k < K; k++) {
        double bk = theta[k];
        const double *xk = ws->X_pos_col + k * Np;
        for (size_t i = 0; i < N; i++) ws->eta[i] += bk * xk[i];
    }

    double ll = 0.0, gd = 0.0, nh_dd = 0.0;
    for (size_t i = 0; i < N; i++) {
        double wi = w_pos[i];
        if (wi == 0.0) {
            ws->d_eta[i] = ws->d_delta[i] = ws->d2_ee[i] = ws->d2_ed[i] = 0.0;
            continue;
        }
        double e = ws->eta[i];
        if (e > 30.0) e = 30.0;
        if (e < -30.0) e = -30.0;
        double mu = exact_exp(e), yi = ws->y_pos[i];
        int yint = (int)ws->y_pos_int[i];
        double a0, a1, a2;
        get_a_terms(ws, yint, alpha, &a0, &a1, &a2);
        double am = alpha * mu;
        double L = exact_log1p(am);
        double q = 1.0 / (1.0 + am);
        double u = inv_a * L;
        double R, c_val;
        if (u > 40.0) {
            R = 0.0; c_val = 0.0;
        } else if (u < 1e-4) {
            double em1 = u * (1.0 + u * (0.5 + u * ((1.0 / 6.0) + u * (1.0 / 24.0))));
            R = 1.0 / em1;
            c_val = exact_ln((1.0 + em1) / em1);
        } else {
            double p0 = exact_exp(-u);
            double omp = 1.0 - p0;
            R = p0 / omp;
            c_val = -exact_log1p(-p0);
        }

        double y_minus_mu = yi - mu;
        double one_p_ay = 1.0 + alpha * yi;
        ll += wi * (a0 + yi * e - (yi + inv_a) * L + c_val);

        double u_e = mu * q;
        double u_d = u_e - u;
        double de = q * y_minus_mu - R * u_e;
        double dd = (a1 + u - mu * one_p_ay * q) - R * u_d;
        ws->d_eta[i] = wi * de;
        ws->d_delta[i] = wi * dd;
        gd += wi * dd;

        if (need_hess) {
            double q2 = q * q;
            double d2ee_nb = -mu * one_p_ay * q2;
            double d2ed_nb = -alpha * mu * y_minus_mu * q2;
            double d2dd_nb = a2 - u + mu * q + d2ed_nb;

            double u_ee = mu * q2;
            double u_ed = -alpha * mu * mu * q2;
            double u_dd = u - u_e + u_ed;
            double R1 = R * (1.0 + R);

            double d2ee = d2ee_nb - R * u_ee + R1 * u_e * u_e;
            double d2ed = d2ed_nb - R * u_ed + R1 * u_e * u_d;
            double d2dd = d2dd_nb - R * u_dd + R1 * u_d * u_d;
            ws->d2_ee[i] = -wi * d2ee;
            ws->d2_ed[i] = -wi * d2ed;
            nh_dd += -wi * d2dd;
        }
    }
    *ll_out = ll;
    grad[K] = gd;
    for (size_t a = 0; a < K; a++) {
        const double *xa = ws->X_pos_col + a * Np;
        double ga = 0.0;
        for (size_t i = 0; i < N; i++) ga += ws->d_eta[i] * xa[i];
        grad[a] = ga;
    }
    if (need_hess) {
        for (size_t a = 0; a < K; a++) {
            const double *xa = ws->X_pos_col + a * Np;
            double hed = 0.0;
            for (size_t i = 0; i < N; i++) hed += ws->d2_ed[i] * xa[i];
            negH[a * P + K] = hed;
            negH[K * P + a] = hed;
            for (size_t b = a; b < K; b++) {
                const double *xb = ws->X_pos_col + b * Np;
                double h = 0.0;
                for (size_t i = 0; i < N; i++) h += ws->d2_ee[i] * xa[i] * xb[i];
                negH[a * P + b] = h;
                negH[b * P + a] = h;
            }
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

static double compute_nb2_ames(Workspace *ws, const double *w, const double *theta_nb2, double *ame_out) {
    size_t N = ws->N, Np = ws->N_pad, K = ws->K;
    for (size_t i = 0; i < N; i++) ws->eta[i] = 0.0;
    for (size_t k = 0; k < K; k++) {
        double bk = theta_nb2[k];
        const double *xk = ws->X_col + k * Np;
        for (size_t i = 0; i < N; i++) ws->eta[i] += bk * xk[i];
    }
    double sw = 0.0, sum_wmu = 0.0;
    for (size_t i = 0; i < N; i++) {
        double e = ws->eta[i]; if (e > 30.0) e = 30.0; if (e < -30.0) e = -30.0;
        double wm = w[i] * exact_exp(e);
        ws->d2_ee[i] = wm;
        sw += w[i]; sum_wmu += wm;
    }
    double mean_ey = sum_wmu / sw;
    uint64_t last_mask = 0;
    for (size_t k = 0; k < K; k++) {
        int ct = ws->col_type[k];
        if (ct == 1 || ct == 3) { ame_out[k] = 0.0; continue; }
        if (ct == 0) {
            double v = theta_nb2[k] * mean_ey;
            size_t qp = ws->quad_partner[k];
            if (qp) {
                double d = 0.0;
                const double *xk = ws->X_col + k * Np;
                for (size_t i = 0; i < N; i++) d += ws->d2_ee[i] * xk[i];
                v += 2.0 * theta_nb2[qp] * d / sw;
            }
            ame_out[k] = v;
            continue;
        }
        uint64_t mask = ws->grp_mask[k];
        if (mask != last_mask) {
            last_mask = mask;
            memcpy(ws->tmp_eg0, ws->eta, N * sizeof(double));
            for (size_t m = 0; m < K; m++) {
                if (!((mask >> m) & 1ULL)) continue;
                const double *xm = ws->X_col + m * Np;
                double bm = theta_nb2[m];
                for (size_t i = 0; i < N; i++) ws->tmp_eg0[i] -= bm * xm[i];
            }
            for (size_t i = 0; i < N; i++) {
                double e = ws->tmp_eg0[i]; if (e > 30.0) e = 30.0; if (e < -30.0) e = -30.0;
                ws->tmp_m0[i] = exact_exp(e);
            }
        }
        double sdiff = 0.0, bk = theta_nb2[k];
        for (size_t i = 0; i < N; i++) {
            double e = ws->tmp_eg0[i] + bk; if (e > 30.0) e = 30.0; if (e < -30.0) e = -30.0;
            sdiff += w[i] * (exact_exp(e) - ws->tmp_m0[i]);
        }
        ame_out[k] = sdiff / sw;
    }
    return mean_ey;
}

static void compute_hurdle_ames(Workspace *ws, const double *w,
                                const double *gamma, const double *theta_zt,
                                double *mean_ey_out, double *mean_p_out,
                                double *ame_out, double *ext_out, double *int_out) {
    size_t N = ws->N, Np = ws->N_pad, K = ws->K;
    for (size_t i = 0; i < N; i++) { ws->eta[i] = 0.0; ws->d_eta[i] = 0.0; }
    for (size_t k = 0; k < K; k++) {
        double gk = gamma[k], bk = theta_zt[k];
        const double *xk = ws->X_col + k * Np;
        for (size_t i = 0; i < N; i++) {
            ws->eta[i] += gk * xk[i];
            ws->d_eta[i] += bk * xk[i];
        }
    }
    double alpha = exact_exp(theta_zt[K]);
    double inv_a = 1.0 / alpha;
    double sw = 0.0, sey = 0.0, sp = 0.0, sext = 0.0, sint = 0.0;
    for (size_t i = 0; i < N; i++) {
        double wi = w[i];
        if (wi == 0.0) { ws->d2_ee[i] = ws->d2_ed[i] = 0.0; continue; }
        double eg = ws->eta[i]; if (eg > 35.0) eg = 35.0; if (eg < -35.0) eg = -35.0;
        double ez = ws->d_eta[i]; if (ez > 30.0) ez = 30.0; if (ez < -30.0) ez = -30.0;
        double p = 1.0 / (1.0 + exact_exp(-eg));
        double mu = exact_exp(ez);
        double am = alpha * mu, L = exact_log1p(am), u = inv_a * L, q = 1.0 / (1.0 + am);
        double R, m_pos;
        if (u > 40.0) { R = 0.0; m_pos = mu; }
        else if (u < 1e-4) {
            double em1 = u * (1.0 + u * (0.5 + u * (1.0 / 6.0)));
            R = 1.0 / em1; m_pos = mu * (1.0 + R);
        } else {
            double p0 = exact_exp(-u), omp = 1.0 - p0;
            R = p0 / omp; m_pos = mu / omp;
        }
        sw += wi; sp += wi * p; sey += wi * p * m_pos;
        double wext = wi * p * (1.0 - p) * m_pos;
        double wint = wi * p * m_pos * (1.0 - R * mu * q);
        sext += wext; sint += wint;
        ws->d2_ee[i] = wext; ws->d2_ed[i] = wint;
    }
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
                double de = 0.0, di = 0.0;
                const double *xk = ws->X_col + k * Np;
                for (size_t i = 0; i < N; i++) { de += ws->d2_ee[i] * xk[i]; di += ws->d2_ed[i] * xk[i]; }
                e_k += 2.0 * gamma[qp] * de / sw;
                i_k += 2.0 * theta_zt[qp] * di / sw;
            }
        } else {
            uint64_t mask = ws->grp_mask[k];
            if (mask != last_mask) {
                last_mask = mask;
                memcpy(ws->tmp_eg0, ws->eta, N * sizeof(double));
                memcpy(ws->tmp_ez0, ws->d_eta, N * sizeof(double));
                for (size_t m = 0; m < K; m++) {
                    if (!((mask >> m) & 1ULL)) continue;
                    const double *xm = ws->X_col + m * Np;
                    double gm = gamma[m], bm = theta_zt[m];
                    for (size_t i = 0; i < N; i++) {
                        ws->tmp_eg0[i] -= gm * xm[i];
                        ws->tmp_ez0[i] -= bm * xm[i];
                    }
                }
                for (size_t i = 0; i < N; i++) {
                    double eg0 = ws->tmp_eg0[i]; if (eg0 > 35.0) eg0 = 35.0; if (eg0 < -35.0) eg0 = -35.0;
                    double ez0 = ws->tmp_ez0[i]; if (ez0 > 30.0) ez0 = 30.0; if (ez0 < -30.0) ez0 = -30.0;
                    ws->tmp_p0[i] = 1.0 / (1.0 + exact_exp(-eg0));
                    double mu0 = exact_exp(ez0), u0 = inv_a * exact_log1p(alpha * mu0);
                    if (u0 > 40.0) ws->tmp_m0[i] = mu0;
                    else if (u0 < 1e-4) {
                        double em1 = u0 * (1.0 + u0 * (0.5 + u0 * (1.0 / 6.0)));
                        ws->tmp_m0[i] = mu0 * (1.0 + 1.0 / em1);
                    } else {
                        ws->tmp_m0[i] = mu0 / (1.0 - exact_exp(-u0));
                    }
                }
            }
            double es = 0.0, is = 0.0, gk = gamma[k], bk = theta_zt[k];
            for (size_t i = 0; i < N; i++) {
                double wi = w[i];
                if (wi == 0.0) continue;
                double eg1 = ws->tmp_eg0[i] + gk; if (eg1 > 35.0) eg1 = 35.0; if (eg1 < -35.0) eg1 = -35.0;
                double ez1 = ws->tmp_ez0[i] + bk; if (ez1 > 30.0) ez1 = 30.0; if (ez1 < -30.0) ez1 = -30.0;
                double p1 = 1.0 / (1.0 + exact_exp(-eg1));
                double mu1 = exact_exp(ez1), u1 = inv_a * exact_log1p(alpha * mu1), m1;
                if (u1 > 40.0) m1 = mu1;
                else if (u1 < 1e-4) {
                    double em1 = u1 * (1.0 + u1 * (0.5 + u1 * (1.0 / 6.0)));
                    m1 = mu1 * (1.0 + 1.0 / em1);
                } else {
                    m1 = mu1 / (1.0 - exact_exp(-u1));
                }
                es += wi * 0.5 * (p1 - ws->tmp_p0[i]) * (m1 + ws->tmp_m0[i]);
                is += wi * 0.5 * (m1 - ws->tmp_m0[i]) * (p1 + ws->tmp_p0[i]);
            }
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
    if (idx >= 11 && idx < 15) return 1;
    if (idx >= 25 + 2 * K && idx < 26 + 3 * K) return 1;
    if (idx >= 26 + 5 * K && idx < 26 + 6 * K) return 1;
    if (idx >= 27 + 7 * K && idx < 28 + 8 * K) return 1;
    if (idx >= 28 + 11 * K) return 1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 3;
    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0 || !S_ISREG(in_st.st_mode) || in_st.st_size < 64) { close(in_fd); return 3; }
    size_t fsize = (size_t)in_st.st_size;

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
        for (size_t i = 0; i < N; i++) {
            double v; memcpy(&v, in_p + i * 8, 8);
            exp_o[i] = exact_exp(v);
            ln_o[i] = exact_ln(v);
        }
        uint64_t t1 = read_ticks();
        uint64_t ohdr[8] = { NBO1_MAGIC, 2, N, 0, 0, t1 - t0, frq, 0 };
        memcpy(out_buf, ohdr, 64);
        int rc = write_output_atomic(argv[2], &in_st, out_buf, out_bytes);
        free(out_buf); munmap(raw_buf, fsize);
        return rc;
    }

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
    for (int j = 1; j < tcap; j++) ws.lfact[j] = ws.lfact[j - 1] + exact_ln((double)j);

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
        double yw_sum = 0.0, zw_sum = 0.0;
        for (size_t i = 0; i < N; i++) {
            yw_sum += ws.w[i] * ws.y[i];
            zw_sum += ws.w[i] * ws.z_bin[i];
        }
        double ybar = yw_sum / sum_w;
        beta_pois[0] = exact_ln(ybar > 1e-3 ? ybar : 1e-3);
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
        gamma_lg[0] = exact_ln(pbar / (1.0 - pbar));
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

        double alpha_nb = exact_exp(theta_nb2[K]), inv_anb = 1.0 / alpha_nb;
        double alpha_zt = exact_exp(theta_zt[K]), inv_azt = 1.0 / alpha_zt;
        memset(ws.D_g, 0, G * sizeof(double));
        double sum_diff = 0.0;
        build_alpha_tables(&ws, alpha_nb);
        for (size_t i = 0; i < N; i++) {
            double enb = 0.0, elg = 0.0;
            for (size_t k = 0; k < K; k++) {
                double xik = ws.X_col[k * ws.N_pad + i];
                enb += theta_nb2[k] * xik;
                elg += gamma_lg[k] * xik;
            }
            double mu_nb = exact_exp(enb), yi = ws.y[i];
            int yint = (int)ws.y_int[i];
            double a0, a1, a2; get_a_terms(&ws, yint, alpha_nb, &a0, &a1, &a2);
            double ll_nb_i = a0 + yi * enb - (yi + inv_anb) * exact_log1p(alpha_nb * mu_nb);
            double ae = elg >= 0.0 ? elg : -elg;
            double ll_lg_i = ws.z_bin[i] * elg - (elg >= 0.0 ? elg : 0.0) - exact_log1p(exact_exp(-ae));
            ws.diff_arr[i] = ll_lg_i - ll_nb_i;
        }
        build_alpha_tables(&ws, alpha_zt);
        for (size_t i = 0; i < N; i++) {
            if (ws.y[i] > 0.0) {
                double ezt = 0.0;
                for (size_t k = 0; k < K; k++) ezt += theta_zt[k] * ws.X_col[k * ws.N_pad + i];
                double mu_zt = exact_exp(ezt), yi = ws.y[i];
                int yint = (int)ws.y_int[i];
                double a0, a1, a2; get_a_terms(&ws, yint, alpha_zt, &a0, &a1, &a2);
                double L = exact_log1p(alpha_zt * mu_zt), u = inv_azt * L;
                double c_val = (u > 40.0) ? 0.0 : -exact_log1p(-exact_exp(-u));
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
        double bic_pen = 0.5 * (double)K * exact_ln((double)N);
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

        double ll_h = ll_lg + ll_zt, lnN = exact_ln((double)N);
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
