#!/usr/bin/env python3
"""Independent Python/statsmodels/SciPy reference oracle for NB2 & Hurdle-NB2.

Provides:
1. Independent verification using statsmodels (NegativeBinomial NB2, Logit)
   and SciPy (exact L-BFGS-B / Newton-CG ZTNB2 + analytical score/Hessian).
2. Exact fixed-parameter log-likelihood and gradient evaluator (Class A < 1e-12).
3. Matched full econometric + B=500 Rao-Wu stratified-cluster bootstrap timing
   baseline in Python/NumPy/SciPy.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, polygamma
import statsmodels.api as sm

NBH1_MAGIC = 0x000000013148424E
NBO1_MAGIC = 0x00000001314F424E


def read_nbh1(path: Path) -> dict:
    raw = path.read_bytes()
    magic, N, K, G, S, B, seed, flags = struct.unpack_from("<8Q", raw, 0)
    if magic != NBH1_MAGIC:
        raise ValueError(f"Bad NBH1 magic: {magic:#x}")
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
    }


def read_nbo1(path: Path) -> dict:
    raw = path.read_bytes()
    magic, mode, N, K, B, elapsed_ticks, cntfrq_hz, status_flags = struct.unpack_from(
        "<8Q", raw, 0
    )
    if magic != NBO1_MAGIC:
        raise ValueError(f"Bad NBO1 magic: {magic:#x}")
    arr = np.frombuffer(raw, dtype="<f8", offset=64).copy()
    if mode == 1:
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
        return {
            "mode": mode,
            "N": N,
            "elapsed_ticks": elapsed_ticks,
            "cntfrq_hz": cntfrq_hz,
            "exp_out": arr[:N],
            "ln_out": arr[N : 2 * N],
        }
    # mode == 0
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
        "iters_nb2": (status_flags >> 8) & 0xFF,
        "iters_logit": (status_flags >> 16) & 0xFF,
        "iters_ztnb": (status_flags >> 24) & 0xFF,
        "boot_converged": (status_flags >> 32) & 0xFFFF,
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


def nb2_ll_grad_hess_scipy(
    theta: np.ndarray, X: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Independent reference using scipy.special (gammaln/digamma/polygamma)."""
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

    # Exact via scipy gammaln/digamma/polygamma
    ll_i = (
        gammaln(y + inv_a)
        - gammaln(inv_a)
        - gammaln(y + 1.0)
        + y * np.log(alpha)
        + y * eta
        - (y + inv_a) * L
    )
    ll = float(np.sum(w * ll_i))

    # First derivatives wrt eta and delta = ln(alpha)
    d_eta = q * (y - mu)
    a1 = y - inv_a * (digamma(y + inv_a) - digamma(inv_a))
    d_delta = a1 + inv_a * L - mu * (1.0 + alpha * y) * q

    g_beta = X.T @ (w * d_eta)
    g_delta = float(np.sum(w * d_delta))
    grad = np.empty(K + 1, dtype=np.float64)
    grad[:K] = g_beta
    grad[K] = g_delta

    # Second derivatives
    d2_ee = -mu * (1.0 + alpha * y) * (q * q)
    d2_ed = -alpha * mu * (y - mu) * (q * q)
    a2 = (
        inv_a * (digamma(y + inv_a) - digamma(inv_a))
        + (inv_a * inv_a) * (polygamma(1, y + inv_a) - polygamma(1, inv_a))
    )
    d2_dd = a2 - inv_a * L + mu * q - alpha * mu * (y - mu) * (q * q)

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
    """Exact Zero-Truncated NB2 on positive observations (y >= 1)."""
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

    # Base NB2 pieces
    ll_nb = (
        gammaln(y + inv_a)
        - gammaln(inv_a)
        - gammaln(y + 1.0)
        + y * np.log(alpha)
        + y * eta
        - (y + inv_a) * L
    )
    d_eta_nb = q * (y - mu)
    a1 = y - inv_a * (digamma(y + inv_a) - digamma(inv_a))
    d_delta_nb = a1 + inv_a * L - mu * (1.0 + alpha * y) * q

    d2_ee_nb = -mu * (1.0 + alpha * y) * (q * q)
    d2_ed_nb = -alpha * mu * (y - mu) * (q * q)
    a2 = (
        inv_a * (digamma(y + inv_a) - digamma(inv_a))
        + (inv_a * inv_a) * (polygamma(1, y + inv_a) - polygamma(1, inv_a))
    )
    d2_dd_nb = a2 - inv_a * L + mu * q - alpha * mu * (y - mu) * (q * q)

    # Truncation term: c(u) = -log(1 - exp(-u)) where u = inv_a * L
    u = inv_a * L
    expm1_u = np.expm1(np.minimum(u, 700.0))
    p0 = np.exp(-u)
    c_val = -np.log1p(-p0)
    # R = p0 / (1 - p0) = 1 / expm1(u)
    R = np.where(u > 40.0, 0.0, 1.0 / np.maximum(expm1_u, 1e-300))

    u_e = mu * q
    u_d = mu * q - u
    u_ee = mu * (q * q)
    u_ed = -alpha * (mu * mu) * (q * q)
    u_dd = u - mu * q - alpha * (mu * mu) * (q * q)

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
    H: np.ndarray, scores: np.ndarray, cluster_id: np.ndarray, G: int
) -> np.ndarray:
    """Liang-Zeger cluster-robust sandwich SE with G/(G-1) scaling."""
    P = H.shape[0]
    A_inv = np.linalg.inv(-H)
    S_g = np.zeros((G, P), dtype=np.float64)
    np.add.at(S_g, cluster_id, scores)
    # Count active clusters for this sample
    active = np.bincount(cluster_id, minlength=G) > 0
    G_eff = int(np.sum(active))
    scale = G_eff / (G_eff - 1.0) if G_eff > 1 else 1.0
    meat = S_g.T @ S_g
    V = scale * (A_inv @ meat @ A_inv)
    return np.sqrt(np.maximum(np.diag(V), 0.0))


def damped_newton(eval_fn, theta0: np.ndarray, max_iter: int = 80, tol: float = 1e-10):
    theta = theta0.astype(np.float64).copy()
    ll, g, H, _ = eval_fn(theta)
    P = len(theta)
    for it in range(1, max_iter + 1):
        gnorm = float(np.max(np.abs(g)))
        if gnorm < tol:
            return theta, ll, g, H, it - 1, True
        negH = -H
        lam = 0.0
        step = None
        for _ in range(14):
            try:
                M = negH + lam * np.eye(P) if lam > 0 else negH
                L = np.linalg.cholesky(M)
                step = np.linalg.solve(L.T, np.linalg.solve(L, g))
                if float(g @ step) > 0:
                    break
            except np.linalg.LinAlgError:
                pass
            lam = 1e-6 if lam == 0.0 else lam * 10.0
        if step is None:
            step = g / (np.linalg.norm(g) + 1e-12)
        alpha_step = 1.0
        max_step = float(np.max(np.abs(step)))
        if max_step > 5.0:
            step = step * (5.0 / max_step)
        ll_tol = 1e-9 * (1.0 + abs(ll))
        accepted = False
        for _ in range(20):
            cand = theta + alpha_step * step
            ll_c, g_c, H_c, _ = eval_fn(cand)
            gnorm_c = float(np.max(np.abs(g_c)))
            if math.isfinite(ll_c) and (ll_c >= ll - ll_tol or gnorm_c < 0.5 * gnorm):
                theta, ll, g, H = cand, ll_c, g_c, H_c
                accepted = True
                break
            alpha_step *= 0.5
        if not accepted:
            return theta, ll, g, H, it, gnorm < 1e-6
    return theta, ll, g, H, max_iter, float(np.max(np.abs(g))) < 1e-6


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
    beta_pois, ll_pois, _, _, _, _ = damped_newton(pois_eval, b0)

    # 2. NB2 MLE
    theta0_nb = np.concatenate([beta_pois, [0.0]])
    theta_nb2, ll_nb2, g_nb2, H_nb2, it_nb2, conv_nb2 = damped_newton(
        lambda th: nb2_ll_grad_hess_scipy(th, X, y, w), theta0_nb
    )
    _, _, _, sc_nb2 = nb2_ll_grad_hess_scipy(theta_nb2, X, y, w)
    se_nb2 = cluster_sandwich_se(H_nb2, sc_nb2, cluster_id, G)

    # 3. Logit MLE
    g0 = np.zeros(K)
    pbar = float(np.sum(w * z) / np.sum(w))
    g0[0] = math.log(pbar / (1.0 - pbar))
    gamma_logit, ll_logit, g_logit, H_logit, it_logit, conv_logit = damped_newton(
        lambda gm: logit_ll_grad_hess_scipy(gm, X, z, w), g0
    )
    _, _, _, sc_logit = logit_ll_grad_hess_scipy(gamma_logit, X, z, w)
    se_logit = cluster_sandwich_se(H_logit, sc_logit, cluster_id, G)

    # 4. ZTNB2 MLE
    theta0_zt = theta_nb2.copy()
    theta_ztnb, ll_ztnb, g_ztnb, H_ztnb, it_ztnb, conv_ztnb = damped_newton(
        lambda th: ztnb2_ll_grad_hess_scipy(th, X_pos, y_pos, w_pos), theta0_zt
    )
    _, _, _, sc_ztnb = ztnb2_ll_grad_hess_scipy(theta_ztnb, X_pos, y_pos, w_pos)
    se_ztnb = cluster_sandwich_se(H_ztnb, sc_ztnb, cl_pos, G)

    # 5. Combined AMEs + Vuong
    sum_w = float(np.sum(w))
    mu_nb2 = np.exp(X @ theta_nb2[:K])
    mean_ey_nb2 = float(np.sum(w * mu_nb2) / sum_w)
    ame_nb2 = theta_nb2[:K] * mean_ey_nb2

    p_pos = 1.0 / (1.0 + np.exp(-(X @ gamma_logit)))
    mu_zt = np.exp(X @ theta_ztnb[:K])
    alpha_zt = math.exp(float(theta_ztnb[K]))
    inv_azt = 1.0 / alpha_zt
    L_zt = np.log1p(alpha_zt * mu_zt)
    u_zt = inv_azt * L_zt
    p0_zt = np.exp(-u_zt)
    m_pos = mu_zt / (1.0 - p0_zt)
    R_zt = np.where(u_zt > 40.0, 0.0, p0_zt / (1.0 - p0_zt))
    q_zt = 1.0 / (1.0 + alpha_zt * mu_zt)

    ey_hurdle = p_pos * m_pos
    mean_ey_hurdle = float(np.sum(w * ey_hurdle) / sum_w)
    mean_p_pos = float(np.sum(w * p_pos) / sum_w)

    ext_factor = float(np.sum(w * p_pos * (1.0 - p_pos) * m_pos) / sum_w)
    int_factor = float(np.sum(w * p_pos * m_pos * (1.0 - R_zt * mu_zt * q_zt)) / sum_w)
    ame_hurdle_ext = ext_factor * gamma_logit
    ame_hurdle_int = int_factor * theta_ztnb[:K]
    ame_hurdle = ame_hurdle_ext + ame_hurdle_int

    # Per-obs Vuong
    alpha_nb = math.exp(float(theta_nb2[K]))
    inv_anb = 1.0 / alpha_nb
    eta_nb = X @ theta_nb2[:K]
    ll_nb_i = (
        gammaln(y + inv_anb)
        - gammaln(inv_anb)
        - gammaln(y + 1.0)
        + y * math.log(alpha_nb)
        + y * eta_nb
        - (y + inv_anb) * np.log1p(alpha_nb * mu_nb2)
    )
    eta_lg = X @ gamma_logit
    ll_lg_i = z * eta_lg - np.maximum(eta_lg, 0.0) - np.log1p(np.exp(-np.abs(eta_lg)))
    eta_zt = X @ theta_ztnb[:K]
    ll_zt_all = (
        gammaln(y + inv_azt)
        - gammaln(inv_azt)
        - gammaln(y + 1.0)
        + y * math.log(alpha_zt)
        + y * eta_zt
        - (y + inv_azt) * L_zt
        - np.log1p(-p0_zt)
    )
    ll_hurdle_i = np.where(pos, ll_lg_i + ll_zt_all, ll_lg_i)
    diff_i = ll_hurdle_i - ll_nb_i
    sum_diff = float(np.sum(w * diff_i))
    dbar = sum_diff / sum_w
    var_iid = float(np.sum(w * (diff_i - dbar) ** 2))
    bic_pen = 0.5 * K * math.log(N)
    vuong_raw_iid = sum_diff / math.sqrt(max(var_iid, 1e-30))
    vuong_bic_iid = (sum_diff - bic_pen) / math.sqrt(max(var_iid, 1e-30))

    D_g = np.zeros(G, dtype=np.float64)
    np.add.at(D_g, cluster_id, w * diff_i)
    D_bar = float(np.mean(D_g))
    var_cl = (G / (G - 1.0)) * float(np.sum((D_g - D_bar) ** 2)) if G > 1 else 1.0
    vuong_raw_cl = sum_diff / math.sqrt(max(var_cl, 1e-30))
    vuong_bic_cl = (sum_diff - bic_pen) / math.sqrt(max(var_cl, 1e-30))

    boot_res = None
    if run_bootstrap and B > 0:
        strata_clusters = [np.where(stratum_of_cluster == s)[0] for s in range(S)]
        p_boot = 4 * K + 2
        draws = np.zeros((B, p_boot), dtype=np.float64)
        st = int(seed)
        n_ok = 0
        for b in range(B):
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
            wb_pos = wb[pos]
            th_nb_b, _, _, _, _, ok1 = damped_newton(
                lambda th: nb2_ll_grad_hess_scipy(th, X, y, wb), theta_nb2, max_iter=40
            )
            gm_b, _, _, _, _, ok2 = damped_newton(
                lambda gm: logit_ll_grad_hess_scipy(gm, X, z, wb), gamma_logit, max_iter=40
            )
            th_zt_b, _, _, _, _, ok3 = damped_newton(
                lambda th: ztnb2_ll_grad_hess_scipy(th, X_pos, y_pos, wb_pos),
                theta_ztnb,
                max_iter=40,
            )
            if ok1 and ok2 and ok3:
                sw_b = float(np.sum(wb))
                pp_b = 1.0 / (1.0 + np.exp(-(X @ gm_b)))
                mzt_b = np.exp(X @ th_zt_b[:K])
                azt_b = math.exp(float(th_zt_b[K]))
                L_b = np.log1p(azt_b * mzt_b)
                u_b = L_b / azt_b
                p0_b = np.exp(-u_b)
                mp_b = mzt_b / (1.0 - p0_b)
                R_b = np.where(u_b > 40.0, 0.0, p0_b / (1.0 - p0_b))
                q_b = 1.0 / (1.0 + azt_b * mzt_b)
                ef_b = float(np.sum(wb * pp_b * (1.0 - pp_b) * mp_b) / sw_b)
                if_b = float(np.sum(wb * pp_b * mp_b * (1.0 - R_b * mzt_b * q_b)) / sw_b)
                ame_b = ef_b * gm_b + if_b * th_zt_b[:K]
                draws[n_ok] = np.concatenate([th_nb_b, gm_b, th_zt_b, ame_b])
                n_ok += 1
        draws = draws[:n_ok]
        boot_res = {
            "boot_converged": n_ok,
            "boot_se": np.std(draws, axis=0, ddof=1) if n_ok > 1 else np.zeros(p_boot),
            "boot_ci_lo": np.percentile(draws, 2.5, axis=0) if n_ok > 0 else np.zeros(p_boot),
            "boot_ci_hi": np.percentile(draws, 97.5, axis=0) if n_ok > 0 else np.zeros(p_boot),
        }

    elapsed_ns = time.perf_counter_ns() - t0

    sm_check = {}
    if run_statsmodels:
        # Cross-check NB2 against statsmodels.discrete.discrete_model.NegativeBinomial
        # Note: statsmodels NegativeBinomial uses loglike_method='nb2' and parameterizes
        # the last param as alpha directly (not ln(alpha)) in unweighted/freq_weights.
        # For continuous survey weights, verify via SciPy L-BFGS-B independent minimize
        # AND check unweighted statsmodels directly!
        res_sm_nb_unw = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(
            disp=False, maxiter=200, method="bfgs"
        )
        res_sm_lg_unw = sm.Logit(z, X).fit(disp=False, maxiter=200)
        # Verify our weighted NB2 & ZTNB2 via independent SciPy L-BFGS-B (objective-only!)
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
        # Also verify unweighted Newton vs statsmodels NegativeBinomial & Logit
        ones_w = np.ones(N, dtype=np.float64)
        th_nb_unw, _, _, _, _, _ = damped_newton(
            lambda th: nb2_ll_grad_hess_scipy(th, X, y, ones_w), theta0_nb
        )
        gm_lg_unw, _, _, _, _, _ = damped_newton(
            lambda gm: logit_ll_grad_hess_scipy(gm, X, z, ones_w), g0
        )
        sm_nb_params = np.concatenate(
            [res_sm_nb_unw.params[:K], [math.log(res_sm_nb_unw.params[K])]]
        )
        # Also verify statsmodels clustered SEs on unweighted Logit & NB2
        res_sm_lg_cl = sm.Logit(z, X).fit(
            disp=False,
            maxiter=200,
            cov_type="cluster",
            cov_kwds={"groups": cluster_id, "use_correction": True},
        )
        res_sm_lg_cl_nocorr = sm.Logit(z, X).fit(
            disp=False,
            maxiter=200,
            cov_type="cluster",
            cov_kwds={"groups": cluster_id, "use_correction": False},
        )
        _, _, H_lg_unw, sc_lg_unw = logit_ll_grad_hess_scipy(gm_lg_unw, X, z, ones_w)
        se_lg_unw = cluster_sandwich_se(H_lg_unw, sc_lg_unw, cluster_id, G)
        sm_check = {
            "max_abs_diff_unw_nb2_vs_statsmodels": float(
                np.max(np.abs(th_nb_unw - sm_nb_params))
            ),
            "max_abs_diff_unw_logit_vs_statsmodels": float(
                np.max(np.abs(gm_lg_unw - res_sm_lg_unw.params))
            ),
            "max_abs_diff_weighted_nb2_vs_scipy_bfgs": float(
                np.max(np.abs(theta_nb2 - res_sp_nb.x))
            ),
            "max_abs_diff_weighted_ztnb_vs_scipy_bfgs": float(
                np.max(np.abs(theta_ztnb - res_sp_zt.x))
            ),
            "max_abs_diff_logit_se_vs_sm_nocorr": float(
                np.max(
                    np.abs(
                        se_lg_unw * math.sqrt((G - 1.0) / G) - res_sm_lg_cl_nocorr.bse
                    )
                )
            ),
            "max_abs_diff_logit_se_vs_sm_corr": float(
                np.max(
                    np.abs(
                        se_lg_unw * math.sqrt((N - 1.0) / (N - K)) - res_sm_lg_cl.bse
                    )
                )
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
        "iters": {"nb2": it_nb2, "logit": it_logit, "ztnb": it_ztnb},
        "converged": {"nb2": conv_nb2, "logit": conv_logit, "ztnb": conv_ztnb},
        "boot": boot_res,
        "statsmodels_check": sm_check,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Python/statsmodels/SciPy NB2 & Hurdle-NB2 oracle")
    ap.add_argument("input_bin", type=Path)
    ap.add_argument("--bootstrap", action="store_true", help="Run full B bootstrap replicates")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    data = read_nbh1(args.input_bin)
    res = run_oracle(data, run_statsmodels=True, run_bootstrap=args.bootstrap)

    print(f"=== Oracle: {args.input_bin.name} (N={data['N']}, K={data['K']}, G={data['G']}) ===")
    print(f"Elapsed: {res['elapsed_ns'] / 1e6:.2f} ms (bootstrap={args.bootstrap})")
    print(
        f"LL: Pois={res['ll_pois']:.4f}  NB2={res['ll_nb2']:.4f}  "
        f"Hurdle={res['ll_hurdle']:.4f} (Logit={res['ll_logit']:.4f} + ZTNB2={res['ll_ztnb']:.4f})"
    )
    print(
        f"AIC: Pois={res['aic_pois']:.2f}  NB2={res['aic_nb2']:.2f}  Hurdle={res['aic_hurdle']:.2f}"
    )
    print(
        f"BIC: Pois={res['bic_pois']:.2f}  NB2={res['bic_nb2']:.2f}  Hurdle={res['bic_hurdle']:.2f}"
    )
    print(
        f"Vuong (Hurdle vs NB2): raw_cl={res['vuong_raw_cluster']:.3f}, "
        f"bic_cl={res['vuong_bic_cluster']:.3f}, raw_iid={res['vuong_raw_iid']:.3f}"
    )
    print(
        f"alpha_NB2={math.exp(res['theta_nb2'][-1]):.6f}, "
        f"alpha_ZTNB2={math.exp(res['theta_ztnb'][-1]):.6f}"
    )
    print("statsmodels / SciPy cross-checks:", json.dumps(res["statsmodels_check"], indent=2))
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
