#!/usr/bin/env python3
"""Independent Python/statsmodels/SciPy reference oracle for NB2 & Hurdle-NB2.

Provides:
1. Independent verification using statsmodels (NegativeBinomial NB2, Logit)
   and SciPy (exact BFGS ZTNB2 + analytical score/Hessian).
2. Exact fixed-parameter log-likelihood and gradient evaluator (Class A < 1e-12),
   with cancellation-safe small-alpha finite sums and stable small-u truncation.
3. Matched full econometric + B=500 Rao-Wu stratified-cluster bootstrap timing
   baseline in Python/NumPy/SciPy (unified dispersion bounds, discrete contrasts,
   quadratic chain-rule Age effect, stratified Taylor SEs, and boundary tracking).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, polygamma

NBH1_MAGIC = 0x000000013148424E
NBO1_MAGIC = 0x00000001314F424E
MAX_N = 10_000_000
MAX_K = 64
MAX_B = 2000


def read_nbh1(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Truncated NBH1 file: {len(raw)} bytes")
    magic, N, K, G, S, B, seed, flags = struct.unpack_from("<8Q", raw, 0)
    if magic != NBH1_MAGIC:
        raise ValueError(f"Bad NBH1 magic: {magic:#x}")
    if flags > 2:
        raise ValueError(f"Invalid/reserved NBH1 flags: {flags:#x}")
    if flags == 2:
        if N == 0 or N > MAX_N or K != 0 or G != 0 or S != 0 or B != 0:
            raise ValueError("Invalid mode 2 header dimensions")
        if len(raw) != 64 + 8 * N:
            raise ValueError(f"Mode 2 file length mismatch: {len(raw)} != {64 + 8 * N}")
        xs = np.frombuffer(raw, dtype="<f8", count=N, offset=64).copy()
        return {"N": N, "K": 0, "G": 0, "S": 0, "B": 0, "seed": seed, "flags": flags, "x": xs}
    if N == 0 or N > MAX_N or K == 0 or K > MAX_K or G == 0 or G > N or S == 0 or S > G or B > MAX_B:
        raise ValueError("Invalid NBH1 header dimensions")
    expected = 64 + 20 * N + 4 * G + 8 * K * N + ((3 * K + 2) * 8 if flags == 1 else 0)
    if len(raw) != expected:
        raise ValueError(f"NBH1 file length mismatch: {len(raw)} != {expected}")
    off = 64
    y = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += 8 * N
    w = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += 8 * N
    cluster_id = np.frombuffer(raw, dtype="<u4", count=N, offset=off).copy()
    off += 4 * N
    stratum_of_cluster = np.frombuffer(raw, dtype="<u4", count=G, offset=off).copy()
    off += 4 * G
    X_col = np.frombuffer(raw, dtype="<f8", count=K * N, offset=off).reshape(K, N).copy()
    off += 8 * K * N
    probe = np.frombuffer(raw, dtype="<f8", count=3 * K + 2, offset=off).copy() if flags == 1 else None
    X = np.ascontiguousarray(X_col.T)
    return {
        "N": N,
        "K": K,
        "G": G,
        "S": S,
        "B": B,
        "seed": seed,
        "flags": flags,
        "y": y,
        "w": w,
        "cluster_id": cluster_id,
        "stratum_of_cluster": stratum_of_cluster,
        "X": X,
        "X_col": X_col,
        "probe": probe,
    }


def read_nbo1(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Truncated NBO1 file: {len(raw)} bytes")
    magic, mode, N, K, B, elapsed_ticks, cntfrq_hz, status_flags = struct.unpack_from(
        "<8Q", raw, 0
    )
    if magic != NBO1_MAGIC:
        raise ValueError(f"Bad NBO1 magic: {magic:#x}")
    if mode not in (0, 1, 2):
        raise ValueError(f"Unknown NBO1 mode: {mode}")
    if (len(raw) - 64) % 8 != 0:
        raise ValueError(f"NBO1 payload not multiple of 8 bytes: {len(raw)}")
    arr = np.frombuffer(raw, dtype="<f8", offset=64).copy()
    if mode == 1:
        exp_len = 3 * K + 5
        if len(arr) != exp_len:
            raise ValueError(f"Mode 1 payload length mismatch: {len(arr)} != {exp_len}")
        ll = arr[:3]
        off = 3
        g_nb2 = arr[off : off + K + 1]
        off += K + 1
        g_logit = arr[off : off + K]
        off += K
        g_ztnb = arr[off : off + K + 1]
        return {
            "mode": mode,
            "elapsed_ticks": elapsed_ticks,
            "cntfrq_hz": cntfrq_hz,
            "status_flags": status_flags,
            "ll_nb2": float(ll[0]),
            "ll_logit": float(ll[1]),
            "ll_ztnb": float(ll[2]),
            "grad_nb2": g_nb2,
            "grad_logit": g_logit,
            "grad_ztnb": g_ztnb,
        }
    if mode == 2:
        if len(arr) != 2 * N:
            raise ValueError(f"Mode 2 payload length mismatch: {len(arr)} != {2 * N}")
        return {
            "mode": mode,
            "N": N,
            "elapsed_ticks": elapsed_ticks,
            "cntfrq_hz": cntfrq_hz,
            "exp_out": arr[:N],
            "ln_out": arr[N : 2 * N],
        }
    # mode == 0
    exp_len = 23 * K + 34
    if len(arr) != exp_len:
        raise ValueError(f"Mode 0 payload length mismatch: {len(arr)} != {exp_len}")
    s = arr[:24]
    off = 24

    def take(n: int) -> np.ndarray:
        nonlocal off
        out = arr[off : off + n]
        off += n
        return out

    beta_pois = take(K)
    theta_nb2 = take(K + 1)
    se_nb2_cluster = take(K + 1)
    ame_nb2 = take(K)
    gamma_logit = take(K)
    se_logit_cluster = take(K)
    theta_ztnb = take(K + 1)
    se_ztnb_cluster = take(K + 1)
    ame_hurdle = take(K)
    ame_hurdle_ext = take(K)
    ame_hurdle_int = take(K)
    p_boot = 4 * K + 2
    boot_se = take(p_boot)
    boot_ci_lo = take(p_boot)
    boot_ci_hi = take(p_boot)
    assert off == len(arr), f"NBO1 payload length mismatch: consumed {off}, file has {len(arr)}"
    return {
        "mode": mode,
        "N": N,
        "K": K,
        "B": B,
        "elapsed_ticks": elapsed_ticks,
        "cntfrq_hz": cntfrq_hz,
        "elapsed_ns": (elapsed_ticks * 1_000_000_000) // cntfrq_hz if cntfrq_hz else 0,
        "status_flags": status_flags,
        "nb2_converged": bool(status_flags & 1),
        "logit_converged": bool(status_flags & 2),
        "ztnb_converged": bool(status_flags & 4),
        "alpha_boundary_nb2": bool(status_flags & 8),
        "alpha_boundary_ztnb": bool(status_flags & 16),
        "pois_converged": bool(status_flags & 32),
        "has_singleton_strata": bool(status_flags & 64),
        "iters_nb2": (status_flags >> 8) & 0xFF,
        "iters_logit": (status_flags >> 16) & 0xFF,
        "iters_ztnb": (status_flags >> 24) & 0xFF,
        "boot_converged": (status_flags >> 32) & 0xFFFF,
        "boot_bnd_zt": (status_flags >> 48) & 0xFFFF,
        "scalars": {
            "ll_pois": float(s[0]),
            "ll_nb2": float(s[1]),
            "ll_logit": float(s[2]),
            "ll_ztnb": float(s[3]),
            "ll_hurdle": float(s[4]),
            "aic_pois": float(s[5]),
            "bic_pois": float(s[6]),
            "aic_nb2": float(s[7]),
            "bic_nb2": float(s[8]),
            "aic_hurdle": float(s[9]),
            "bic_hurdle": float(s[10]),
            "vuong_raw_iid": float(s[11]),
            "vuong_bic_iid": float(s[12]),
            "vuong_raw_cluster": float(s[13]),
            "vuong_bic_cluster": float(s[14]),
            "grad_norm_nb2": float(s[15]),
            "grad_norm_logit": float(s[16]),
            "grad_norm_ztnb": float(s[17]),
            "mean_ey_nb2": float(s[18]),
            "mean_ey_hurdle": float(s[19]),
            "mean_p_pos": float(s[20]),
            "sum_w": float(s[21]),
            "n_pos": float(s[22]),
            "lr_nb2_vs_pois": float(s[23]),
        },
        "beta_pois": beta_pois,
        "beta_nb2": theta_nb2[:K],
        "ln_alpha_nb2": float(theta_nb2[K]),
        "alpha_nb2": float(math.exp(theta_nb2[K])),
        "se_nb2_cluster": se_nb2_cluster,
        "ame_nb2": ame_nb2,
        "gamma_logit": gamma_logit,
        "se_logit_cluster": se_logit_cluster,
        "beta_ztnb": theta_ztnb[:K],
        "ln_alpha_ztnb": float(theta_ztnb[K]),
        "alpha_ztnb": float(math.exp(theta_ztnb[K])),
        "se_ztnb_cluster": se_ztnb_cluster,
        "ame_hurdle": ame_hurdle,
        "ame_hurdle_ext": ame_hurdle_ext,
        "ame_hurdle_int": ame_hurdle_int,
        "boot_se": boot_se,
        "boot_ci_lo": boot_ci_lo,
        "boot_ci_hi": boot_ci_hi,
    }


def _nb2_gamma_terms(y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (A0 - lfact, A1, A2). Uses cancellation-free finite sums for small alpha."""
    y_max = int(np.max(y)) if len(y) else 0
    if alpha < 1e-5 and y_max <= 4096:
        j = np.arange(y_max, dtype=np.float64)
        t = alpha * j
        inv = 1.0 / (1.0 + t)
        a0_tab = np.concatenate([[0.0], np.cumsum(np.log1p(t))])
        a1_tab = np.concatenate([[0.0], np.cumsum(t * inv)])
        a2_tab = np.concatenate([[0.0], np.cumsum(t * inv * inv)])
        yi = y.astype(np.int64)
        return a0_tab[yi] - gammaln(y + 1.0), a1_tab[yi], a2_tab[yi]
    inv_a = 1.0 / alpha
    a0_sub_lf = gammaln(y + inv_a) - gammaln(inv_a) - gammaln(y + 1.0) + y * math.log(alpha)
    dg = digamma(y + inv_a) - digamma(inv_a)
    a1 = y - inv_a * dg
    a2 = inv_a * dg + (inv_a * inv_a) * (polygamma(1, y + inv_a) - polygamma(1, inv_a))
    return a0_sub_lf, a1, a2


def nb2_ll_grad_hess_scipy(
    theta: np.ndarray, X: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Independent reference using scipy.special (gammaln/digamma/polygamma) with small-alpha guard."""
    K = X.shape[1]
    beta = theta[:K]
    delta = float(theta[K])
    alpha = math.exp(delta)
    inv_a = 1.0 / alpha

    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = np.exp(eta)
    u = alpha * mu
    L = np.log1p(u)
    q = 1.0 / (1.0 + u)

    a0_sub_lf, a1, a2 = _nb2_gamma_terms(y, alpha)
    ll_i = a0_sub_lf + y * eta - (y + inv_a) * L
    ll = float(np.sum(w * ll_i))

    d_eta = q * (y - mu)
    d_delta = a1 + inv_a * L - mu * (1.0 + alpha * y) * q

    grad = np.empty(K + 1, dtype=np.float64)
    grad[:K] = X.T @ (w * d_eta)
    grad[K] = float(np.sum(w * d_delta))

    d2_ee = -mu * (1.0 + alpha * y) * (q * q)
    d2_ed = -alpha * mu * (y - mu) * (q * q)
    d2_dd = a2 - inv_a * L + mu * q + d2_ed

    H = np.empty((K + 1, K + 1), dtype=np.float64)
    H[:K, :K] = (X.T * (w * d2_ee)) @ X
    H[:K, K] = X.T @ (w * d2_ed)
    H[K, :K] = H[:K, K]
    H[K, K] = float(np.sum(w * d2_dd))

    scores = np.empty((len(y), K + 1), dtype=np.float64)
    scores[:, :K] = (w * d_eta)[:, None] * X
    scores[:, K] = w * d_delta
    return ll, grad, H, scores


def logit_ll_grad_hess_scipy(
    gamma: np.ndarray, X: np.ndarray, z: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    eta = np.clip(X @ gamma, -35.0, 35.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    ll_i = z * eta - np.maximum(eta, 0.0) - np.log1p(np.exp(-np.abs(eta)))
    ll = float(np.sum(w * ll_i))
    r = z - p
    grad = X.T @ (w * r)
    H = -((X.T * (w * p * (1.0 - p))) @ X)
    scores = (w * r)[:, None] * X
    return ll, grad, H, scores


def ztnb2_ll_grad_hess_scipy(
    theta: np.ndarray, X: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Zero-Truncated NB2 on positive observations (y >= 1) with stable small-u truncation."""
    K = X.shape[1]
    beta = theta[:K]
    delta = float(theta[K])
    alpha = math.exp(delta)
    inv_a = 1.0 / alpha

    eta = np.clip(X @ beta, -30.0, 30.0)
    mu = np.exp(eta)
    am = alpha * mu
    L = np.log1p(am)
    q = 1.0 / (1.0 + am)

    a0_sub_lf, a1, a2 = _nb2_gamma_terms(y, alpha)
    ll_nb = a0_sub_lf + y * eta - (y + inv_a) * L
    d_eta_nb = q * (y - mu)
    d_delta_nb = a1 + inv_a * L - mu * (1.0 + alpha * y) * q

    d2_ee_nb = -mu * (1.0 + alpha * y) * (q * q)
    d2_ed_nb = -alpha * mu * (y - mu) * (q * q)
    d2_dd_nb = a2 - inv_a * L + mu * q + d2_ed_nb

    # Stable truncation term c(u) = -log(-expm1(-u)) and R = 1 / expm1(u)
    u = inv_a * L
    u_safe = np.minimum(u, 700.0)
    neg_em1_neg_u = -np.expm1(-u_safe)
    c_val = np.where(u > 40.0, 0.0, -np.log(np.maximum(neg_em1_neg_u, 1e-300)))
    R = np.where(u > 40.0, 0.0, 1.0 / np.maximum(np.expm1(u_safe), 1e-300))

    u_e = mu * q
    u_d = mu * q - u
    u_ee = mu * (q * q)
    u_ed = -alpha * (mu * mu) * (q * q)
    u_dd = u - mu * q + u_ed

    ll_i = ll_nb + c_val
    ll = float(np.sum(w * ll_i))

    d_eta = d_eta_nb - R * u_e
    d_delta = d_delta_nb - R * u_d

    R1 = R * (1.0 + R)
    d2_ee = d2_ee_nb - R * u_ee + R1 * (u_e * u_e)
    d2_ed = d2_ed_nb - R * u_ed + R1 * (u_e * u_d)
    d2_dd = d2_dd_nb - R * u_dd + R1 * (u_d * u_d)

    grad = np.empty(K + 1, dtype=np.float64)
    grad[:K] = X.T @ (w * d_eta)
    grad[K] = float(np.sum(w * d_delta))

    H = np.empty((K + 1, K + 1), dtype=np.float64)
    H[:K, :K] = (X.T * (w * d2_ee)) @ X
    H[:K, K] = X.T @ (w * d2_ed)
    H[K, :K] = H[:K, K]
    H[K, K] = float(np.sum(w * d2_dd))

    scores = np.empty((len(y), K + 1), dtype=np.float64)
    scores[:, :K] = (w * d_eta)[:, None] * X
    scores[:, K] = w * d_delta
    return ll, grad, H, scores


def cluster_sandwich_se(
    H: np.ndarray,
    scores: np.ndarray,
    cluster_id: np.ndarray,
    G: int,
    stratum_of_cluster: np.ndarray | None = None,
    S: int = 1,
    w: np.ndarray | None = None,
    unstratified: bool = False,
) -> np.ndarray:
    """Stratified within-stratum centered Taylor-linearization PSU sandwich SEs.

    When unstratified=True (or S==1), reduces to standard Liang-Zeger G/(G-1) cluster SE.
    Returns NaN when no stratum has >= 2 active positive-weight clusters.
    """
    P = H.shape[0]
    S_g = np.zeros((G, P), dtype=np.float64)
    if w is not None:
        pos_w = w > 0.0
        np.add.at(S_g, cluster_id[pos_w], scores[pos_w])
        active = np.bincount(cluster_id[pos_w], minlength=G) > 0
    else:
        np.add.at(S_g, cluster_id, scores)
        active = np.bincount(cluster_id, minlength=G) > 0

    if unstratified or stratum_of_cluster is None:
        G_eff = int(np.sum(active))
        if G_eff < 2:
            return np.full(P, np.nan, dtype=np.float64)
        scale = G_eff / (G_eff - 1.0)
        meat = scale * (S_g.T @ S_g)
    else:
        meat = np.zeros((P, P), dtype=np.float64)
        valid_strata = 0
        for s in range(S):
            cls = np.where((stratum_of_cluster == s) & active)[0]
            nh = len(cls)
            if nh < 2:
                continue
            valid_strata += 1
            sub = S_g[cls]
            centered = sub - np.mean(sub, axis=0, keepdims=True)
            meat += (nh / (nh - 1.0)) * (centered.T @ centered)
        if valid_strata == 0:
            return np.full(P, np.nan, dtype=np.float64)

    A_inv = np.linalg.inv(-H)
    V = A_inv @ meat @ A_inv
    diag = np.diag(V)
    return np.where(np.isfinite(diag), np.sqrt(np.maximum(diag, 0.0)), np.nan)


def _active_boundary(has_delta: bool, theta: np.ndarray, g: np.ndarray) -> bool:
    if not has_delta:
        return False
    return bool((theta[-1] <= -16.0 and g[-1] <= 0.0) or (theta[-1] >= 7.5 and g[-1] >= 0.0))


def damped_newton(
    eval_fn,
    theta0: np.ndarray,
    max_iter: int = 80,
    tol: float = 1e-10,
    has_delta: bool = False,
):
    theta = theta0.astype(np.float64).copy()
    ll, g, H, _ = eval_fn(theta)
    P = len(theta)
    for it in range(1, max_iter + 1):
        freeze = _active_boundary(has_delta, theta, g)
        Peff = P - 1 if freeze else P
        gnorm = float(np.max(np.abs(g[:Peff])))
        if gnorm < tol:
            return theta, ll, g, H, it - 1, True, freeze
        negH = -H[:Peff, :Peff]
        lam = 0.0
        step_eff = None
        for _ in range(14):
            try:
                M = negH + lam * np.eye(Peff) if lam > 0 else negH
                L = np.linalg.cholesky(M)
                s_try = np.linalg.solve(L.T, np.linalg.solve(L, g[:Peff]))
                dot = float(g[:Peff] @ s_try)
                if math.isfinite(dot) and dot > 0.0:
                    step_eff = s_try
                    break
            except np.linalg.LinAlgError:
                pass
            lam = 1e-6 if lam == 0.0 else lam * 10.0
        if step_eff is None:
            step_eff = g[:Peff] / (np.linalg.norm(g[:Peff]) + 1e-12)
        step = np.zeros(P, dtype=np.float64)
        step[:Peff] = step_eff
        max_step = float(np.max(np.abs(step)))
        if max_step > 5.0:
            step = step * (5.0 / max_step)
        alpha_step = 1.0
        ll_tol = 1e-9 * (1.0 + abs(ll))
        accepted = False
        for _ in range(20):
            cand = theta + alpha_step * step
            if has_delta:
                cand[-1] = min(8.0, max(-18.0, float(cand[-1])))
            ll_c, g_c, H_c, _ = eval_fn(cand)
            gnorm_c = float(np.max(np.abs(g_c[:Peff])))
            if math.isfinite(ll_c) and (ll_c >= ll - ll_tol or gnorm_c < 0.5 * gnorm):
                theta, ll, g, H = cand, ll_c, g_c, H_c
                accepted = True
                if gnorm_c < tol:
                    return theta, ll, g, H, it, True, _active_boundary(has_delta, theta, g)
                break
            alpha_step *= 0.5
        if not accepted:
            return theta, ll, g, H, it, gnorm < 1e-7, _active_boundary(has_delta, theta, g)
    freeze_fin = _active_boundary(has_delta, theta, g)
    Peff = P - 1 if freeze_fin else P
    return theta, ll, g, H, max_iter, float(np.max(np.abs(g[:Peff]))) < 1e-7, freeze_fin


def detect_feature_schema(X: np.ndarray) -> tuple[list[int], list[list[int]], list[int]]:
    """Data-driven schema detector matching ARM64/C identically."""
    _, K = X.shape
    col_type = [0] * K
    grp_cols: list[list[int]] = [[] for _ in range(K)]
    quad_partner = [0] * K
    for k in range(K):
        col = X[:, k]
        if np.all(col == col[0]):
            col_type[k] = 1
        elif np.all((col == 0.0) | (col == 1.0)):
            col_type[k] = 2
    for k in range(K):
        if col_type[k] != 2:
            continue
        grp = [k]
        for m in range(K):
            if m != k and col_type[m] == 2 and np.all(X[:, k] * X[:, m] == 0.0):
                grp.append(m)
        grp_cols[k] = sorted(grp)
    for k in range(1, K):
        if col_type[k] == 0 and col_type[k - 1] == 0:
            x2 = X[:, k - 1] ** 2
            if np.all(np.abs(X[:, k] - x2) <= 1e-12 * (1.0 + x2)):
                quad_partner[k - 1] = k
                col_type[k] = 3
    return col_type, grp_cols, quad_partner


def _hurdle_pm(eg: np.ndarray, ez: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eg_c = np.clip(eg, -35.0, 35.0)
    ez_c = np.clip(ez, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eg_c))
    mu = np.exp(ez_c)
    am = alpha * mu
    L = np.log1p(am)
    u = L / alpha
    q = 1.0 / (1.0 + am)
    u_safe = np.minimum(u, 700.0)
    R = np.where(u > 40.0, 0.0, 1.0 / np.maximum(np.expm1(u_safe), 1e-300))
    m_pos = np.where(u > 40.0, mu, mu / np.maximum(-np.expm1(-u_safe), 1e-300))
    return p, m_pos, mu, R, q


def compute_nb2_ames_oracle(
    X: np.ndarray, w: np.ndarray, theta_nb2: np.ndarray, schema: tuple
) -> tuple[float, np.ndarray]:
    col_type, grp_cols, quad_partner = schema
    K = X.shape[1]
    sw = float(np.sum(w))
    eta = X @ theta_nb2[:K]
    mu = np.exp(np.clip(eta, -30.0, 30.0))
    wmu = w * mu
    mean_ey = float(np.sum(wmu) / sw)
    ame = np.zeros(K, dtype=np.float64)
    cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    for k in range(K):
        ct = col_type[k]
        if ct in (1, 3):
            ame[k] = 0.0
        elif ct == 0:
            v = theta_nb2[k] * mean_ey
            qp = quad_partner[k]
            if qp:
                v += 2.0 * theta_nb2[qp] * float(np.sum(wmu * X[:, k]) / sw)
            ame[k] = v
        else:
            key = tuple(grp_cols[k])
            if key not in cache:
                eta0 = eta.copy()
                for m in key:
                    eta0 -= theta_nb2[m] * X[:, m]
                mu0 = np.exp(np.clip(eta0, -30.0, 30.0))
                cache[key] = (eta0, mu0)
            eta0, mu0 = cache[key]
            mu1 = np.exp(np.clip(eta0 + theta_nb2[k], -30.0, 30.0))
            ame[k] = float(np.sum(w * (mu1 - mu0)) / sw)
    return mean_ey, ame


def compute_hurdle_ames_oracle(
    X: np.ndarray, w: np.ndarray, gamma: np.ndarray, theta_zt: np.ndarray, schema: tuple
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    col_type, grp_cols, quad_partner = schema
    K = X.shape[1]
    sw = float(np.sum(w))
    eg = X @ gamma
    ez = X @ theta_zt[:K]
    alpha = math.exp(float(theta_zt[K]))
    p, m_pos, mu, R, q = _hurdle_pm(eg, ez, alpha)
    ey = p * m_pos
    mean_ey = float(np.sum(w * ey) / sw)
    mean_p = float(np.sum(w * p) / sw)
    w_ext = w * ey * (1.0 - p)
    w_int = w * ey * (1.0 - R * mu * q)
    ef = float(np.sum(w_ext) / sw)
    inf = float(np.sum(w_int) / sw)

    ame = np.zeros(K, dtype=np.float64)
    ext = np.zeros(K, dtype=np.float64)
    inte = np.zeros(K, dtype=np.float64)
    cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in range(K):
        ct = col_type[k]
        if ct in (1, 3):
            continue
        if ct == 0:
            ek = ef * gamma[k]
            ik = inf * theta_zt[k]
            qp = quad_partner[k]
            if qp:
                ek += 2.0 * gamma[qp] * float(np.sum(w_ext * X[:, k]) / sw)
                ik += 2.0 * theta_zt[qp] * float(np.sum(w_int * X[:, k]) / sw)
            ext[k] = ek
            inte[k] = ik
            ame[k] = ek + ik
        else:
            key = tuple(grp_cols[k])
            if key not in cache:
                eg0 = eg.copy()
                ez0 = ez.copy()
                for m in key:
                    eg0 -= gamma[m] * X[:, m]
                    ez0 -= theta_zt[m] * X[:, m]
                p0, m0, _, _, _ = _hurdle_pm(eg0, ez0, alpha)
                cache[key] = (eg0, ez0, p0, m0)
            eg0, ez0, p0, m0 = cache[key]
            p1, m1, _, _, _ = _hurdle_pm(eg0 + gamma[k], ez0 + theta_zt[k], alpha)
            ek = float(np.sum(w * 0.5 * (p1 - p0) * (m1 + m0)) / sw)
            ik = float(np.sum(w * 0.5 * (m1 - m0) * (p1 + p0)) / sw)
            ext[k] = ek
            inte[k] = ik
            ame[k] = ek + ik
    return mean_ey, mean_p, ame, ext, inte


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def run_oracle(data: dict, run_statsmodels: bool = True, run_bootstrap: bool = False) -> dict:
    X, y, w = data["X"], data["y"], data["w"]
    cluster_id = data["cluster_id"]
    stratum_of_cluster = data["stratum_of_cluster"]
    N, K, G, S, B, seed = (
        data["N"],
        data["K"],
        data["G"],
        data["S"],
        data["B"],
        data["seed"],
    )
    z = (y > 0).astype(np.float64)
    pos = y > 0
    X_pos, y_pos, w_pos, cl_pos = X[pos], y[pos], w[pos], cluster_id[pos]
    schema = detect_feature_schema(X)
    strata_clusters = [np.where(stratum_of_cluster == s)[0] for s in range(S)]
    non_singleton_strata = sum(1 for cls in strata_clusters if len(cls) >= 2)
    has_singleton_strata = any(len(cls) == 1 for cls in strata_clusters)

    t0 = time.perf_counter_ns()

    # 1. Poisson MLE
    def pois_eval(b):
        eta = np.clip(X @ b, -30.0, 30.0)
        mu = np.exp(eta)
        ll = float(np.sum(w * (y * eta - mu - gammaln(y + 1.0))))
        g = X.T @ (w * (y - mu))
        H = -((X.T * (w * mu)) @ X)
        return ll, g, H, None

    b0 = np.zeros(K)
    b0[0] = math.log(max(float(np.sum(w * y) / np.sum(w)), 1e-3))
    beta_pois, ll_pois, _, _, _, conv_pois, _ = damped_newton(pois_eval, b0, max_iter=60, tol=1e-10)

    # 2. NB2 MLE (unified dispersion bounds)
    theta0_nb = np.concatenate([beta_pois, [0.0]])
    theta_nb2, ll_nb2, _g_nb2, H_nb2, it_nb2, conv_nb2, bnd_nb2 = damped_newton(
        lambda th: nb2_ll_grad_hess_scipy(th, X, y, w), theta0_nb, max_iter=80, tol=1e-10, has_delta=True
    )
    _, _, _, sc_nb2 = nb2_ll_grad_hess_scipy(theta_nb2, X, y, w)
    se_nb2 = cluster_sandwich_se(H_nb2, sc_nb2, cluster_id, G, stratum_of_cluster, S, w)

    # 3. Logit MLE
    g0 = np.zeros(K)
    pbar = float(np.sum(w * z) / np.sum(w))
    g0[0] = math.log(pbar / (1.0 - pbar))
    gamma_logit, ll_logit, _g_logit, H_logit, it_logit, conv_logit, _ = damped_newton(
        lambda gm: logit_ll_grad_hess_scipy(gm, X, z, w), g0, max_iter=80, tol=1e-10
    )
    _, _, _, sc_logit = logit_ll_grad_hess_scipy(gamma_logit, X, z, w)
    se_logit = cluster_sandwich_se(H_logit, sc_logit, cluster_id, G, stratum_of_cluster, S, w)

    # 4. ZTNB2 MLE (unified dispersion bounds)
    theta0_zt = theta_nb2.copy()
    theta_ztnb, ll_ztnb, _g_ztnb, H_ztnb, it_ztnb, conv_ztnb, bnd_ztnb = damped_newton(
        lambda th: ztnb2_ll_grad_hess_scipy(th, X_pos, y_pos, w_pos),
        theta0_zt,
        max_iter=80,
        tol=1e-10,
        has_delta=True,
    )
    _, _, _, sc_ztnb = ztnb2_ll_grad_hess_scipy(theta_ztnb, X_pos, y_pos, w_pos)
    se_ztnb = cluster_sandwich_se(H_ztnb, sc_ztnb, cl_pos, G, stratum_of_cluster, S, w_pos)

    # 5. Exact discrete contrasts + combined quadratic Age AMEs
    mean_ey_nb2, ame_nb2 = compute_nb2_ames_oracle(X, w, theta_nb2, schema)
    mean_ey_hurdle, mean_p_pos, ame_hurdle, ame_hurdle_ext, ame_hurdle_int = compute_hurdle_ames_oracle(
        X, w, gamma_logit, theta_ztnb, schema
    )

    # Per-obs Vuong
    sum_w = float(np.sum(w))
    alpha_nb = math.exp(float(theta_nb2[K]))
    inv_anb = 1.0 / alpha_nb
    eta_nb = X @ theta_nb2[:K]
    mu_nb2 = np.exp(eta_nb)
    a0_nb, _, _ = _nb2_gamma_terms(y, alpha_nb)
    ll_nb_i = a0_nb + y * eta_nb - (y + inv_anb) * np.log1p(alpha_nb * mu_nb2)

    eta_lg = X @ gamma_logit
    ll_lg_i = z * eta_lg - np.maximum(eta_lg, 0.0) - np.log1p(np.exp(-np.abs(eta_lg)))

    alpha_zt = math.exp(float(theta_ztnb[K]))
    inv_azt = 1.0 / alpha_zt
    eta_zt = X @ theta_ztnb[:K]
    mu_zt = np.exp(eta_zt)
    L_zt = np.log1p(alpha_zt * mu_zt)
    u_zt = inv_azt * L_zt
    c_zt = np.where(u_zt > 40.0, 0.0, -np.log(np.maximum(-np.expm1(-np.minimum(u_zt, 700.0)), 1e-300)))
    a0_zt, _, _ = _nb2_gamma_terms(y, alpha_zt)
    ll_zt_all = a0_zt + y * eta_zt - (y + inv_azt) * L_zt + c_zt

    ll_hurdle_i = np.where(pos, ll_lg_i + ll_zt_all, ll_lg_i)
    diff_i = ll_hurdle_i - ll_nb_i
    sum_diff = float(np.sum(w * diff_i))
    dbar = sum_diff / sum_w
    var_iid = float(np.sum(w * (diff_i - dbar) ** 2))
    bic_pen = 0.5 * K * math.log(N)
    vuong_raw_iid = sum_diff / math.sqrt(var_iid) if var_iid > 1e-30 else float("nan")
    vuong_bic_iid = (sum_diff - bic_pen) / math.sqrt(var_iid) if var_iid > 1e-30 else float("nan")

    D_g = np.zeros(G, dtype=np.float64)
    np.add.at(D_g, cluster_id, w * diff_i)
    D_bar = float(np.mean(D_g))
    var_cl = (G / (G - 1.0)) * float(np.sum((D_g - D_bar) ** 2)) if G > 1 else 0.0
    vuong_raw_cl = sum_diff / math.sqrt(var_cl) if (G >= 2 and var_cl > 1e-30) else float("nan")
    vuong_bic_cl = (sum_diff - bic_pen) / math.sqrt(var_cl) if (G >= 2 and var_cl > 1e-30) else float("nan")

    boot_res = None
    if run_bootstrap and B > 0:
        p_boot = 4 * K + 2
        draws = np.zeros((B, p_boot), dtype=np.float64)
        st = int(seed)
        n_ok = 0
        n_bnd_zt = 0
        for _ in range(B):
            mult = np.zeros(G, dtype=np.float64)
            for s in range(S):
                cls = strata_clusters[s]
                ns = len(cls)
                if ns <= 1:
                    mult[cls] = 1.0
                else:
                    ms = ns - 1
                    scale = ns / float(ms)
                    for _ in range(ms):
                        st, u64 = splitmix64_next(st)
                        idx = (u64 * ns) >> 64
                        mult[cls[idx]] += scale
            wb = w * mult[cluster_id]
            if float(np.sum(wb[~pos])) <= 0.0 or float(np.sum(wb[pos])) <= 0.0:
                continue
            wb_pos = wb[pos]
            th_nb_b, _, _, _, _, ok1, _ = damped_newton(
                lambda th, w_=wb: nb2_ll_grad_hess_scipy(th, X, y, w_),
                theta_nb2,
                max_iter=40,
                tol=1e-8,
                has_delta=True,
            )
            gm_b, _, _, _, _, ok2, _ = damped_newton(
                lambda gm, w_=wb: logit_ll_grad_hess_scipy(gm, X, z, w_),
                gamma_logit,
                max_iter=40,
                tol=1e-8,
            )
            th_zt_b, _, _, _, _, ok3, bnd3 = damped_newton(
                lambda th, w_=wb_pos: ztnb2_ll_grad_hess_scipy(th, X_pos, y_pos, w_),
                theta_ztnb,
                max_iter=40,
                tol=1e-8,
                has_delta=True,
            )
            if ok1 and ok2 and ok3:
                if bnd3:
                    n_bnd_zt += 1
                _, _, ame_b, _, _ = compute_hurdle_ames_oracle(X, wb, gm_b, th_zt_b, schema)
                draws[n_ok] = np.concatenate([th_nb_b, gm_b, th_zt_b, ame_b])
                n_ok += 1
        draws = draws[:n_ok]
        if non_singleton_strata == 0 or n_ok < 2:
            nan_v = np.full(p_boot, np.nan, dtype=np.float64)
            boot_res = {
                "boot_converged": n_ok,
                "boot_bnd_zt": n_bnd_zt,
                "boot_se": nan_v.copy(),
                "boot_ci_lo": nan_v.copy(),
                "boot_ci_hi": nan_v.copy(),
            }
        else:
            boot_res = {
                "boot_converged": n_ok,
                "boot_bnd_zt": n_bnd_zt,
                "boot_se": np.std(draws, axis=0, ddof=1),
                "boot_ci_lo": np.percentile(draws, 2.5, axis=0),
                "boot_ci_hi": np.percentile(draws, 97.5, axis=0),
            }

    elapsed_ns = time.perf_counter_ns() - t0

    sm_check = {}
    if run_statsmodels:
        res_sm_nb_unw = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(
            disp=False, maxiter=500, method="bfgs", gtol=1e-10
        )
        res_sm_lg_unw = sm.Logit(z, X).fit(disp=False, maxiter=200, method="newton")
        # Independent SciPy BFGS with analytical Jacobians
        res_sp_nb = minimize(
            lambda th: -nb2_ll_grad_hess_scipy(th, X, y, w)[0],
            theta_nb2 + 0.01,
            jac=lambda th: -nb2_ll_grad_hess_scipy(th, X, y, w)[1],
            method="BFGS",
            options={"gtol": 1e-11},
        )
        res_sp_zt = minimize(
            lambda th: -ztnb2_ll_grad_hess_scipy(th, X_pos, y_pos, w_pos)[0],
            theta_ztnb + 0.01,
            jac=lambda th: -ztnb2_ll_grad_hess_scipy(th, X_pos, y_pos, w_pos)[1],
            method="BFGS",
            options={"gtol": 1e-11},
        )
        ones_w = np.ones(N, dtype=np.float64)
        th_nb_unw, _, _, _, _, _, _ = damped_newton(
            lambda th: nb2_ll_grad_hess_scipy(th, X, y, ones_w), theta0_nb, has_delta=True
        )
        gm_lg_unw, _, _, _, _, _, _ = damped_newton(
            lambda gm: logit_ll_grad_hess_scipy(gm, X, z, ones_w), g0
        )
        sm_nb_params = np.concatenate(
            [res_sm_nb_unw.params[:K], [math.log(res_sm_nb_unw.params[K])]]
        )
        res_sm_lg_cl = sm.Logit(z, X).fit(
            disp=False,
            maxiter=200,
            cov_type="cluster",
            cov_kwds={"groups": cluster_id, "use_correction": False},
        )
        _, _, H_lg_unw, sc_lg_unw = logit_ll_grad_hess_scipy(gm_lg_unw, X, z, ones_w)
        se_lg_unw_unstrat = cluster_sandwich_se(H_lg_unw, sc_lg_unw, cluster_id, G, unstratified=True)
        sm_check = {
            "statsmodels_nb2_converged": bool(res_sm_nb_unw.mle_retvals.get("converged", False)),
            "statsmodels_logit_converged": bool(res_sm_lg_unw.mle_retvals.get("converged", False)),
            "max_abs_diff_unw_nb2_vs_statsmodels": float(np.max(np.abs(th_nb_unw - sm_nb_params))),
            "max_abs_diff_unw_logit_vs_statsmodels": float(np.max(np.abs(gm_lg_unw - res_sm_lg_unw.params))),
            "max_abs_diff_weighted_nb2_vs_scipy_bfgs": float(np.max(np.abs(theta_nb2 - res_sp_nb.x))),
            "max_abs_diff_weighted_ztnb_vs_scipy_bfgs": float(np.max(np.abs(theta_ztnb - res_sp_zt.x))),
            "max_abs_diff_logit_se_vs_sm_nocorr": float(
                np.max(np.abs(se_lg_unw_unstrat * math.sqrt((G - 1.0) / G) - res_sm_lg_cl.bse))
            ),
        }

    return {
        "elapsed_ns": elapsed_ns,
        "ll_pois": ll_pois,
        "ll_nb2": ll_nb2,
        "ll_logit": ll_logit,
        "ll_ztnb": ll_ztnb,
        "ll_hurdle": ll_logit + ll_ztnb,
        "aic_pois": -2.0 * ll_pois + 2.0 * K,
        "bic_pois": -2.0 * ll_pois + K * math.log(N),
        "aic_nb2": -2.0 * ll_nb2 + 2.0 * (K + 1),
        "bic_nb2": -2.0 * ll_nb2 + (K + 1) * math.log(N),
        "aic_hurdle": -2.0 * (ll_logit + ll_ztnb) + 2.0 * (2 * K + 1),
        "bic_hurdle": -2.0 * (ll_logit + ll_ztnb) + (2 * K + 1) * math.log(N),
        "vuong_raw_iid": vuong_raw_iid,
        "vuong_bic_iid": vuong_bic_iid,
        "vuong_raw_cluster": vuong_raw_cl,
        "vuong_bic_cluster": vuong_bic_cl,
        "beta_pois": beta_pois,
        "theta_nb2": theta_nb2,
        "se_nb2_cluster": se_nb2,
        "ame_nb2": ame_nb2,
        "gamma_logit": gamma_logit,
        "se_logit_cluster": se_logit,
        "theta_ztnb": theta_ztnb,
        "se_ztnb_cluster": se_ztnb,
        "ame_hurdle": ame_hurdle,
        "ame_hurdle_ext": ame_hurdle_ext,
        "ame_hurdle_int": ame_hurdle_int,
        "mean_ey_nb2": mean_ey_nb2,
        "mean_ey_hurdle": mean_ey_hurdle,
        "mean_p_pos": mean_p_pos,
        "has_singleton_strata": has_singleton_strata,
        "iters": {"nb2": it_nb2, "logit": it_logit, "ztnb": it_ztnb},
        "converged": {"pois": conv_pois, "nb2": conv_nb2, "logit": conv_logit, "ztnb": conv_ztnb},
        "boundary": {"nb2": bnd_nb2, "ztnb": bnd_ztnb},
        "boot": boot_res,
        "statsmodels_check": sm_check,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Python/statsmodels/SciPy NB2 & Hurdle-NB2 oracle")
    ap.add_argument("input_bin", type=Path)
    ap.add_argument("--bootstrap", action="store_true", help="Run full B bootstrap replicates")
    ap.add_argument("--no-statsmodels", action="store_true", help="Skip statsmodels checks")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    data = read_nbh1(args.input_bin)
    res = run_oracle(data, run_statsmodels=not args.no_statsmodels, run_bootstrap=args.bootstrap)

    print(f"=== Oracle: {args.input_bin.name} (N={data['N']}, K={data['K']}, G={data['G']}) ===")
    print(f"Elapsed: {res['elapsed_ns'] / 1e6:.2f} ms (bootstrap={args.bootstrap})")
    print(
        f"LL: Pois={res['ll_pois']:.4f}  NB2={res['ll_nb2']:.4f}  "
        f"Hurdle={res['ll_hurdle']:.4f} (Logit={res['ll_logit']:.4f} + ZTNB2={res['ll_ztnb']:.4f})"
    )
    if args.json_out:
        ser = {}
        for k, v in res.items():
            if isinstance(v, np.ndarray):
                ser[k] = v.tolist()
            elif k == "boot" and v is not None:
                ser[k] = {
                    bk: bv.tolist() if isinstance(bv, np.ndarray) else bv
                    for bk, bv in v.items()
                }
            else:
                ser[k] = v
        args.json_out.write_text(json.dumps(ser, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
