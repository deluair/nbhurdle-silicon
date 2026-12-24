#!/usr/bin/env python3
"""Interleaved multi-rep benchmark & empirical results receipt generator.

Records:
- Balanced Latin-square interleaved runs across 4 native binaries:
  1. ARM64+NEON (dist/nbhurdle_arm64, 32.4 KiB raw Mach-O, 0 imported symbols)
  2. Matched NEON-C (-O3 -mcpu=native, exact same 4x4 Gram, 4-wide exp/log1p, pre-alloc)
  3. Auto-Vec C (-O3 -mcpu=native from scalar source)
  4. Scalar-C (-O3 -fno-tree-vectorize -fno-slp-vectorize)
- Warmed Python/NumPy/SciPy baseline run in an isolated subprocess with BLAS threads
  pinned to 1 (OPENBLAS_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1, OMP_NUM_THREADS=1),
  explicitly labeled n=1 (warmed), with exact converged and boundary-capped draw counts.
- Per-run numerical parity assertions across all 4 native engines (< 1e-9).
- ER ZTNB2 profile-likelihood flatness check, stratified vs unstratified SE ratios,
  design-based Kish N_eff AIC/BIC & Shi (2015) variance pre-test, and complete-case
  chronic-condition sensitivity analysis (N=14,826).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from baselines.python.nbhurdle_oracle import (
    cluster_sandwich_se,
    damped_newton,
    logit_ll_grad_hess_scipy,
    nb2_ll_grad_hess_scipy,
    read_nbh1,
    read_nbo1,
    run_oracle,
    ztnb2_ll_grad_hess_scipy,
)
from scripts.fetch_data import FEATURE_NAMES, RAW_ZIP_REL, write_text_atomic

ARM64_BIN = REPO_ROOT / "dist" / "nbhurdle_arm64"
NEON_C_BIN = REPO_ROOT / "baselines" / "c" / "nbhurdle_c_simd"
AUTOVEC_C_BIN = REPO_ROOT / "baselines" / "c" / "nbhurdle_c_autovec"
SCALAR_C_BIN = REPO_ROOT / "baselines" / "c" / "nbhurdle_c"
OB_BIN = REPO_ROOT / "data" / "processed" / "meps24_obtotv.bin"
ER_BIN = REPO_ROOT / "data" / "processed" / "meps24_ertot.bin"
OUT_JSON = REPO_ROOT / "data" / "benchmark_results.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ticks_to_ns_safe(ticks: int, cntfrq_hz: int) -> int:
    if cntfrq_hz <= 0:
        raise ValueError(f"Invalid CNTFRQ_EL0: {cntfrq_hz}")
    q, r = divmod(ticks, cntfrq_hz)
    return q * 1_000_000_000 + (r * 1_000_000_000) // cntfrq_hz


def run_binary(exe: Path, inp: Path, out: Path) -> tuple[dict, int]:
    t0 = time.perf_counter_ns()
    proc = subprocess.run([str(exe), str(inp), str(out)], check=False)
    wall_ns = time.perf_counter_ns() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{exe.name} failed on {inp.name} with rc={proc.returncode}")
    res = read_nbo1(out)
    if res["cntfrq_hz"] <= 0:
        raise RuntimeError(f"{exe.name} reported invalid cntfrq_hz={res['cntfrq_hz']}")
    if not (res["pois_converged"] and res["nb2_converged"] and res["logit_converged"] and res["ztnb_converged"]):
        raise RuntimeError(f"{exe.name} did not converge on {inp.name}: flags={res['status_flags']:#x}")
    res["kernel_ns_safe"] = ticks_to_ns_safe(res["elapsed_ticks"], res["cntfrq_hz"])
    return res, wall_ns


def verify_native_parity(ref: dict, cand: dict, name: str, tag: str) -> None:
    if ref["boot_converged"] != cand["boot_converged"] or ref["boot_bnd_zt"] != cand["boot_bnd_zt"]:
        raise RuntimeError(
            f"Bootstrap count mismatch {name}/{tag}: "
            f"({cand['boot_converged']}, {cand['boot_bnd_zt']}) vs ({ref['boot_converged']}, {ref['boot_bnd_zt']})"
        )
    for k in ("beta_pois", "beta_nb2", "se_nb2_cluster", "ame_nb2", "gamma_logit",
              "se_logit_cluster", "beta_ztnb", "se_ztnb_cluster", "ame_hurdle",
              "ame_hurdle_ext", "ame_hurdle_int", "boot_se", "boot_ci_lo", "boot_ci_hi"):
        d = float(np.max(np.abs(ref[k] - cand[k])))
        if not math.isfinite(d) or d >= 1e-9:
            raise RuntimeError(f"Per-run parity failure {name}/{tag} field {k}: max_abs={d:.3e}")
    for sk in ("ll_pois", "ll_nb2", "ll_logit", "ll_ztnb", "ll_hurdle"):
        rel = abs(ref["scalars"][sk] - cand["scalars"][sk]) / max(1.0, abs(ref["scalars"][sk]))
        if not math.isfinite(rel) or rel >= 1e-12:
            raise RuntimeError(f"Per-run LL parity failure {name}/{tag} {sk}: rel={rel:.3e}")


def run_python_pinned(inp: Path, td: Path) -> dict:
    """Run warmed Python/SciPy B=500 in a clean subprocess with BLAS threads pinned to 1."""
    out_json = td / f"py_{inp.stem}.json"
    code = r"""
import json, sys, time
from pathlib import Path
from baselines.python.nbhurdle_oracle import read_nbh1, run_oracle

inp = Path(sys.argv[1])
out_p = Path(sys.argv[2])
d = read_nbh1(inp)
# 1 warmup on full sample without bootstrap (warms NumPy/SciPy kernels & BLAS)
_ = run_oracle(d, run_statsmodels=False, run_bootstrap=False)
# 1 full timed B=500 run
res = run_oracle(d, run_statsmodels=False, run_bootstrap=True)
payload = {
    "elapsed_ms": round(res["elapsed_ns"] / 1e6, 3),
    "boot_converged": int(res["boot"]["boot_converged"]),
    "boot_bnd_zt": int(res["boot"]["boot_bnd_zt"]),
    "boot_se": res["boot"]["boot_se"].tolist(),
    "boot_ci_lo": res["boot"]["boot_ci_lo"].tolist(),
    "boot_ci_hi": res["boot"]["boot_ci_hi"].tolist(),
}
out_p.write_text(json.dumps(payload), encoding="utf-8")
"""
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code, str(inp), str(out_json)],
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Pinned Python benchmark failed on {inp.name} with rc={proc.returncode}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def summarize_ms(vals_ns: list[int]) -> dict:
    ms = [v / 1e6 for v in vals_ns]
    s = sorted(ms)
    return {
        "reps": len(ms),
        "samples_ms": [round(x, 3) for x in ms],
        "median_ms": round(statistics.median(ms), 3),
        "min_ms": round(s[0], 3),
        "max_ms": round(s[-1], 3),
        "mean_ms": round(statistics.mean(ms), 3),
    }


def compute_diagnostics(inp: Path, arm_res: dict) -> dict:
    """Compute design-based Kish AIC/BIC, Shi (2015) variance pre-test, stratified vs
    unstratified SE ratios, and (for ER) ZTNB2 profile likelihood flatness."""
    d = read_nbh1(inp)
    X, y, w = d["X"], d["y"], d["w"]
    cl = d["cluster_id"]
    K, G = d["K"], d["G"]
    pos = y > 0
    z = pos.astype(np.float64)

    kish_neff = float((np.sum(w) ** 2) / np.sum(w * w))
    sc = arm_res["scalars"]
    k_nb2 = K + 1
    k_hurdle = 2 * K + 1
    bic_nb2_kish = -2.0 * sc["ll_nb2"] + k_nb2 * math.log(kish_neff)
    bic_hurdle_kish = -2.0 * sc["ll_hurdle"] + k_hurdle * math.log(kish_neff)
    bic_pen_kish = 0.5 * K * math.log(kish_neff)

    # Recompute per-obs diff for Shi (2015) / Vuong variance pre-test
    ro = run_oracle(d, run_statsmodels=False, run_bootstrap=False)
    th_nb = np.append(arm_res["beta_nb2"], arm_res["ln_alpha_nb2"])
    gm_lg = arm_res["gamma_logit"]
    th_zt = np.append(arm_res["beta_ztnb"], arm_res["ln_alpha_ztnb"])

    # Stratified vs unstratified SE ratio range across NB2, Logit, ZTNB2
    _, _, H_nb, sc_nb = nb2_ll_grad_hess_scipy(th_nb, X, y, w)
    _, _, H_lg, sc_lg = logit_ll_grad_hess_scipy(gm_lg, X, z, w)
    _, _, H_zt, sc_zt = ztnb2_ll_grad_hess_scipy(th_zt, X[pos], y[pos], w[pos])

    se_nb_u = cluster_sandwich_se(H_nb, sc_nb, cl, G, unstratified=True)
    se_lg_u = cluster_sandwich_se(H_lg, sc_lg, cl, G, unstratified=True)
    se_zt_u = cluster_sandwich_se(H_zt, sc_zt, cl[pos], G, unstratified=True)

    ratios_nb_lg = np.concatenate([
        arm_res["se_nb2_cluster"] / se_nb_u,
        arm_res["se_logit_cluster"] / se_lg_u,
    ])
    ratios_all = np.concatenate([ratios_nb_lg, arm_res["se_ztnb_cluster"] / se_zt_u])

    # Cluster SD of per-PSU LL differences
    ll_diff = sc["ll_hurdle"] - sc["ll_nb2"]
    v_raw_cl = sc["vuong_raw_cluster"]
    cluster_sd_ll = abs(ll_diff / v_raw_cl) if (math.isfinite(v_raw_cl) and v_raw_cl != 0.0) else float("nan")
    vuong_bic_cl_kish = (ll_diff - bic_pen_kish) / cluster_sd_ll if cluster_sd_ll > 0 else float("nan")

    # Weighted variance of per-obs LL differences (omega^2_hat)
    v_raw_iid = sc["vuong_raw_iid"]
    sum_w = sc["sum_w"]
    omega2_hat = ((ll_diff / v_raw_iid) ** 2) / sum_w if (math.isfinite(v_raw_iid) and v_raw_iid != 0.0) else float("nan")

    out: dict = {
        "kish_n_eff": round(kish_neff, 2),
        "delta_ll_hurdle_minus_nb2": round(ll_diff, 4),
        "cluster_sd_ll_diff": round(cluster_sd_ll, 4),
        "omega2_hat": round(omega2_hat, 6),
        "bic_nb2_kish": round(bic_nb2_kish, 2),
        "bic_hurdle_kish": round(bic_hurdle_kish, 2),
        "delta_bic_kish_hurdle_minus_nb2": round(bic_hurdle_kish - bic_nb2_kish, 2),
        "vuong_bic_cluster_kish": round(vuong_bic_cl_kish, 3),
        "stratified_vs_unstratified_se_ratio_nb_logit": [
            round(float(np.min(ratios_nb_lg)), 4),
            round(float(np.max(ratios_nb_lg)), 4),
        ],
        "stratified_vs_unstratified_se_ratio_all": [
            round(float(np.min(ratios_all)), 4),
            round(float(np.max(ratios_all)), 4),
        ],
        "oracle_max_abs_diff_ame": float(np.max(np.abs(arm_res["ame_hurdle"] - ro["ame_hurdle"]))),
    }

    # For ERTOT24, compute exact ZTNB2 profile likelihood at MLE, delta=8.0 (cap), and delta=16.0 (alpha~8.9e6)
    if inp.stem == "meps24_ertot":
        X_pos, y_pos, w_pos = X[pos], y[pos], w[pos]
        prof = {}
        for lbl, d_fix in [("mle", float(arm_res["ln_alpha_ztnb"])), ("cap_8", 8.0), ("delta_16", 16.0)]:
            b0 = arm_res["beta_ztnb"].copy()
            b0[0] = arm_res["beta_ztnb"][0] - (d_fix - float(arm_res["ln_alpha_ztnb"]))

            def _eval_prof(b: np.ndarray, df: float = d_fix):
                ll_val, g_val, h_val, _ = ztnb2_ll_grad_hess_scipy(np.append(b, df), X_pos, y_pos, w_pos)
                return ll_val, g_val[:K], h_val[:K, :K], None

            bhat, ll_p, _, _, _, ok, _ = damped_newton(
                _eval_prof,
                b0,
                max_iter=80,
                tol=1e-10,
            )
            prof[lbl] = {
                "ln_alpha": round(d_fix, 6),
                "alpha": float(f"{math.exp(d_fix):.4g}"),
                "ll_ztnb": round(float(ll_p), 6),
                "intercept_ztnb": round(float(bhat[0]), 6),
                "converged": bool(ok),
            }
        prof["lr_mle_vs_delta16"] = round(2.0 * (prof["mle"]["ll_ztnb"] - prof["delta_16"]["ll_ztnb"]), 4)
        out["ztnb2_profile_likelihood"] = prof

    return out


def compute_chronic_sensitivity() -> dict:
    """Complete-case chronic-condition sensitivity analysis (N=14,826, dropping the 82 adults
    with a chronic-condition reserve code and no recorded yes)."""
    raw_zip = REPO_ROOT / RAW_ZIP_REL
    with zipfile.ZipFile(raw_zip, "r") as zf, zf.open("h256.dta") as f:
        df = pd.read_stata(f, convert_categoricals=False)

    mask_base = (
        (df["AGE24X"] >= 18) & (df["PERWT24F"] > 0) &
        (df["RTHLTH53"] >= 1) & (df["REGION24"] >= 1) &
        (df["OBTOTV24"] >= 0) & (df["ERTOT24"] >= 0)
    )
    sub = df.loc[mask_base].copy().reset_index(drop=True)
    any_yes = (sub["HIBPDX"] == 1) | (sub["DIABDX_M18"] == 1) | (sub["ASTHDX"] == 1)
    any_neg = (sub["HIBPDX"] < 0) | (sub["DIABDX_M18"] < 0) | (sub["ASTHDX"] < 0)
    keep = ~(any_neg & ~any_yes)
    s = sub.loc[keep].reset_index(drop=True)
    N = len(s)
    w = s["PERWT24F"].to_numpy(dtype=np.float64)
    w = w / np.mean(w)

    strata_vals = np.sort(s["VARSTR"].unique())
    st_map = {int(v): i for i, v in enumerate(strata_vals)}
    psu_keys = list(zip(s["VARSTR"].astype(int), s["VARPSU"].astype(int)))
    unique_psus = sorted(set(psu_keys))
    psu_map = {k: i for i, k in enumerate(unique_psus)}
    cl = np.array([psu_map[k] for k in psu_keys], dtype=np.uint32)
    st = np.array([st_map[k[0]] for k in unique_psus], dtype=np.uint32)

    age10 = (s["AGE24X"].to_numpy(dtype=np.float64) - 50.0) / 10.0
    X = np.column_stack([
        np.ones(N),
        (s["INSCOV24"].to_numpy() == 2).astype(float),
        (s["INSCOV24"].to_numpy() == 3).astype(float),
        age10, age10 * age10,
        (s["SEX"].to_numpy() == 2).astype(float),
        (s["POVCAT24"].to_numpy() <= 2).astype(float),
        (s["POVCAT24"].isin([3, 4]).to_numpy()).astype(float),
        (s["RTHLTH53"].to_numpy() == 3).astype(float),
        (s["RTHLTH53"].to_numpy() >= 4).astype(float),
        ((s["HIBPDX"].to_numpy() == 1) | (s["DIABDX_M18"].to_numpy() == 1) | (s["ASTHDX"].to_numpy() == 1)).astype(float),
        (s["REGION24"].to_numpy() == 3).astype(float),
    ])

    sens: dict = {"complete_case_n": N, "n_dropped_ambig_chronic": int((~keep).sum()), "outcomes": {}}
    key_feats = ["uninsured", "public_only", "health_fair_poor", "chronic_dx", "female", "age_10"]
    for col in ("OBTOTV24", "ERTOT24"):
        y = s[col].to_numpy(dtype=np.float64)
        d = {
            "N": N, "K": 12, "G": len(unique_psus), "S": len(strata_vals),
            "B": 0, "seed": 20261224, "y": y, "w": w,
            "cluster_id": cl, "stratum_of_cluster": st, "X": X,
        }
        ro = run_oracle(d, run_statsmodels=False, run_bootstrap=False)
        sens["outcomes"][col] = {
            "ll_hurdle": round(float(ro["ll_hurdle"]), 4),
            "alpha_ztnb2": round(float(math.exp(ro["theta_ztnb"][-1])), 4),
            "ame_hurdle": {
                f: round(float(ro["ame_hurdle"][FEATURE_NAMES.index(f)]), 4)
                for f in key_feats
            },
        }
    return sens


def extract_empirical(res: dict) -> dict:
    K = res["K"]
    p_nb = K + 1
    p_lg = K
    p_zt = K + 1
    b_se = res["boot_se"]
    b_lo = res["boot_ci_lo"]
    b_hi = res["boot_ci_hi"]

    off_nb = 0
    off_lg = off_nb + p_nb
    off_zt = off_lg + p_lg
    off_ame = off_zt + p_zt

    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        rows.append(
            {
                "feature": name,
                "beta_nb2": round(float(res["beta_nb2"][j]), 6),
                "se_nb2_cluster": round(float(res["se_nb2_cluster"][j]), 6),
                "se_nb2_boot": round(float(b_se[off_nb + j]), 6),
                "ame_nb2": round(float(res["ame_nb2"][j]), 6),
                "gamma_logit": round(float(res["gamma_logit"][j]), 6),
                "se_logit_cluster": round(float(res["se_logit_cluster"][j]), 6),
                "se_logit_boot": round(float(b_se[off_lg + j]), 6),
                "beta_ztnb": round(float(res["beta_ztnb"][j]), 6),
                "se_ztnb_cluster": round(float(res["se_ztnb_cluster"][j]), 6),
                "se_ztnb_boot": round(float(b_se[off_zt + j]), 6),
                "ame_hurdle_ext": round(float(res["ame_hurdle_ext"][j]), 6),
                "ame_hurdle_int": round(float(res["ame_hurdle_int"][j]), 6),
                "ame_hurdle": round(float(res["ame_hurdle"][j]), 6),
                "ame_hurdle_boot_se": round(float(b_se[off_ame + j]), 6),
                "ame_hurdle_ci95_lo": round(float(b_lo[off_ame + j]), 6),
                "ame_hurdle_ci95_hi": round(float(b_hi[off_ame + j]), 6),
            }
        )

    scalars_clean = {
        k: (float(v) if k.startswith("grad_norm_") else round(float(v), 6))
        for k, v in res["scalars"].items()
    }

    return {
        "N": res["N"],
        "K": res["K"],
        "B": res["B"],
        "boot_converged": int(res["boot_converged"]),
        "boot_bnd_zt": int(res["boot_bnd_zt"]),
        "iters": {
            "nb2": int(res["iters_nb2"]),
            "logit": int(res["iters_logit"]),
            "ztnb2": int(res["iters_ztnb"]),
        },
        "alpha_nb2": round(float(res["alpha_nb2"]), 6),
        "ln_alpha_nb2": round(float(res["ln_alpha_nb2"]), 6),
        "se_ln_alpha_nb2_cluster": round(float(res["se_nb2_cluster"][K]), 6),
        "se_ln_alpha_nb2_boot": round(float(b_se[off_nb + K]), 6),
        "alpha_ztnb2": round(float(res["alpha_ztnb"]), 6),
        "ln_alpha_ztnb2": round(float(res["ln_alpha_ztnb"]), 6),
        "se_ln_alpha_ztnb2_cluster": round(float(res["se_ztnb_cluster"][K]), 6),
        "se_ln_alpha_ztnb2_boot": round(float(b_se[off_zt + K]), 6),
        "ci95_ln_alpha_ztnb2_boot": [
            round(float(b_lo[off_zt + K]), 6),
            round(float(b_hi[off_zt + K]), 6),
        ],
        "scalars": scalars_clean,
        "coefficients": rows,
    }


def main() -> int:
    reps = 4  # Exact 4-engine Latin-square balanced rotation after 1 warmup!
    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    macos_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()

    engines = [
        ("arm64_neon", ARM64_BIN),
        ("neon_c", NEON_C_BIN),
        ("autovec_c", AUTOVEC_C_BIN),
        ("scalar_c", SCALAR_C_BIN),
    ]

    datasets = {}
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        for tag, inp in [("OBTOTV24", OB_BIN), ("ERTOT24", ER_BIN)]:
            print(f"\n=== Benchmarking {tag} ({reps} balanced Latin-square reps after 1 warmup) ===")
            for name, exe in engines:
                run_binary(exe, inp, td / f"warm_{tag}_{name}.nbo")

            kernel_ns: dict[str, list[int]] = {n: [] for n, _ in engines}
            wall_ns: dict[str, list[int]] = {n: [] for n, _ in engines}
            cntfrq_by_eng: dict[str, int] = {}
            arm_res_last = None

            for r in range(reps):
                order = engines[r % len(engines) :] + engines[: r % len(engines)]
                rep_results: dict[str, dict] = {}
                for name, exe in order:
                    res, wns = run_binary(exe, inp, td / f"rep{r}_{tag}_{name}.nbo")
                    kernel_ns[name].append(res["kernel_ns_safe"])
                    wall_ns[name].append(wns)
                    cntfrq_by_eng[name] = res["cntfrq_hz"]
                    rep_results[name] = res
                arm_res_last = rep_results["arm64_neon"]
                for name, _ in engines[1:]:
                    verify_native_parity(arm_res_last, rep_results[name], name, tag)
                print(
                    f"  rep {r+1}/{reps}: arm64={kernel_ns['arm64_neon'][-1]/1e6:.1f} ms, "
                    f"neon_c={kernel_ns['neon_c'][-1]/1e6:.1f} ms, "
                    f"autovec_c={kernel_ns['autovec_c'][-1]/1e6:.1f} ms, "
                    f"scalar_c={kernel_ns['scalar_c'][-1]/1e6:.1f} ms (parity PASS)"
                )

            print(f"  Running warmed Python/SciPy B=500 (1-thread pinned BLAS, n=1) on {tag}...")
            py_res = run_python_pinned(inp, td)
            py_ms = float(py_res["elapsed_ms"])
            py_boot_diff = float(np.max(np.abs(arm_res_last["boot_se"] - np.array(py_res["boot_se"]))))
            print(
                f"  Python/SciPy B=500 (n=1 warmed): {py_ms:.1f} ms "
                f"(boot_ok={py_res['boot_converged']}/500, boot_bnd_zt={py_res['boot_bnd_zt']}/500, "
                f"max|boot_SE - ARM64|={py_boot_diff:.2e})"
            )
            if py_boot_diff >= 1e-9:
                raise RuntimeError(f"Python vs ARM64 bootstrap SE mismatch on {tag}: {py_boot_diff:.3e}")

            arm_med = statistics.median(kernel_ns["arm64_neon"]) / 1e6
            neonc_med = statistics.median(kernel_ns["neon_c"]) / 1e6
            autovec_med = statistics.median(kernel_ns["autovec_c"]) / 1e6
            scalarc_med = statistics.median(kernel_ns["scalar_c"]) / 1e6

            datasets[tag] = {
                "input_rel": inp.relative_to(REPO_ROOT).as_posix(),
                "input_sha256": sha256_file(inp),
                "cntfrq_hz": cntfrq_by_eng,
                "timings": {
                    "arm64_neon": {
                        "kernel": summarize_ms(kernel_ns["arm64_neon"]),
                        "wall": summarize_ms(wall_ns["arm64_neon"]),
                    },
                    "neon_c": {
                        "kernel": summarize_ms(kernel_ns["neon_c"]),
                        "wall": summarize_ms(wall_ns["neon_c"]),
                    },
                    "autovec_c": {
                        "kernel": summarize_ms(kernel_ns["autovec_c"]),
                        "wall": summarize_ms(wall_ns["autovec_c"]),
                    },
                    "scalar_c": {
                        "kernel": summarize_ms(kernel_ns["scalar_c"]),
                        "wall": summarize_ms(wall_ns["scalar_c"]),
                    },
                    "python_scipy": {
                        "reps": 1,
                        "warmed": True,
                        "blas_threads_pinned": 1,
                        "elapsed_ms": round(py_ms, 3),
                        "boot_converged": int(py_res["boot_converged"]),
                        "boot_bnd_zt": int(py_res["boot_bnd_zt"]),
                        "max_diff_boot_se_vs_arm64": py_boot_diff,
                    },
                },
                "speedups_arm64_kernel": {
                    "vs_neon_c": round(neonc_med / arm_med, 3),
                    "vs_autovec_c": round(autovec_med / arm_med, 3),
                    "vs_scalar_c": round(scalarc_med / arm_med, 3),
                    "vs_python_scipy": round(py_ms / arm_med, 2),
                },
                "diagnostics": compute_diagnostics(inp, arm_res_last),
                "empirical": extract_empirical(arm_res_last),
            }
            print(
                f"  SUMMARY {tag}: ARM64={arm_med:.1f} ms | "
                f"{neonc_med/arm_med:.2f}x Matched NEON-C ({neonc_med:.1f} ms) | "
                f"{autovec_med/arm_med:.2f}x Auto-Vec C ({autovec_med:.1f} ms) | "
                f"{scalarc_med/arm_med:.2f}x Scalar-C ({scalarc_med:.1f} ms) | "
                f"{py_ms/arm_med:.1f}x Python ({py_ms:.1f} ms)"
            )

    print("\n=== Computing N=14,826 complete-case chronic-condition sensitivity analysis ===")
    chronic_sens = compute_chronic_sensitivity()

    payload = {
        "schema_version": 2,
        "environment": {
            "cpu": cpu_brand,
            "ncpu": ncpu,
            "arch": platform.machine(),
            "macos_version": macos_ver,
            "clang_version": clang_ver,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pandas_version": pd.__version__,
            "statsmodels_version": statsmodels.__version__,
            "blas_threads_pinned": 1,
            "compile_flags": {
                "neon_c": "clang -O3 -mcpu=native -Wall -Wextra -lm",
                "autovec_c": "clang -O3 -mcpu=native -Wall -Wextra -lm",
                "scalar_c": "clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -lm",
            },
        },
        "binaries": {
            "arm64_neon": {
                "path": ARM64_BIN.relative_to(REPO_ROOT).as_posix(),
                "size_bytes": ARM64_BIN.stat().st_size,
                "sha256": sha256_file(ARM64_BIN),
            },
            "neon_c": {
                "path": NEON_C_BIN.relative_to(REPO_ROOT).as_posix(),
                "size_bytes": NEON_C_BIN.stat().st_size,
                "sha256": sha256_file(NEON_C_BIN),
            },
            "autovec_c": {
                "path": AUTOVEC_C_BIN.relative_to(REPO_ROOT).as_posix(),
                "size_bytes": AUTOVEC_C_BIN.stat().st_size,
                "sha256": sha256_file(AUTOVEC_C_BIN),
            },
            "scalar_c": {
                "path": SCALAR_C_BIN.relative_to(REPO_ROOT).as_posix(),
                "size_bytes": SCALAR_C_BIN.stat().st_size,
                "sha256": sha256_file(SCALAR_C_BIN),
            },
        },
        "datasets": datasets,
        "chronic_complete_case_sensitivity": chronic_sens,
    }
    write_text_atomic(OUT_JSON, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote benchmark receipts -> {OUT_JSON.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
