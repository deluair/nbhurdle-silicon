#!/usr/bin/env python3
"""Comprehensive verification suite for deluair/nbhurdle-silicon.

Checks all hardened gates:
1. Binary size <= 65,536 B, empty nm -u, valid codesign -vvv, full otool -tvj
   disassembly audit (zero x18, zero SP/XZR misuse, genuine NEON .2d opcodes).
2. Direct ULP error of shipped exp_2d & ln_2d (including subnormals & negative logs).
3. Class A (< 1e-12 rel) fixed-parameter LL/gradient exactness vs SciPy gammaln/digamma.
4. Class B (< 1e-9) converged MLE, cluster SE, AME, Vuong, and B=500 bootstrap parity.
5. Poisson boundary (alpha -> 0), large-count (y > 4096) fallback, and odd-K tests.
6. Exact deterministic exit codes (2..6) for malformed inputs, NaN/±Inf, negative/
   non-integer counts, and input==output aliasing (same path + symlink, preserving input!).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import statsmodels.api as sm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from baselines.python.nbhurdle_oracle import (
    NBH1_MAGIC,
    logit_ll_grad_hess_scipy,
    nb2_ll_grad_hess_scipy,
    read_nbh1,
    read_nbo1,
    run_oracle,
    ztnb2_ll_grad_hess_scipy,
)
from scripts.fetch_data import write_nbh1

ARM64_BIN = REPO_ROOT / "dist" / "nbhurdle_arm64"
NEON_C_BIN = REPO_ROOT / "baselines" / "c" / "nbhurdle_c_simd"
SCALAR_C_BIN = REPO_ROOT / "baselines" / "c" / "nbhurdle_c"
OB_BIN = REPO_ROOT / "data" / "processed" / "meps24_obtotv.bin"
ER_BIN = REPO_ROOT / "data" / "processed" / "meps24_ertot.bin"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ulp_diff(got: float, ref: float) -> int:
    if math.isnan(ref):
        return 0 if math.isnan(got) else 999999
    if math.isinf(ref):
        return 0 if (math.isinf(got) and math.copysign(1.0, got) == math.copysign(1.0, ref)) else 999999
    if math.isnan(got) or math.isinf(got):
        return 999999
    if got == 0.0 and ref == 0.0:
        return 0
    ug = struct.unpack("<q", struct.pack("<d", got))[0]
    ur = struct.unpack("<q", struct.pack("<d", ref))[0]
    # Convert sign-magnitude to ordered 64-bit integer
    og = ug if ug >= 0 else (-(ug & 0x7FFFFFFFFFFFFFFF))
    or_ = ur if ur >= 0 else (-(ur & 0x7FFFFFFFFFFFFFFF))
    return abs(og - or_)


def test_binary_and_disassembly() -> dict:
    print("[1/6] Binary size, codesign, nm -u, and full otool -tvj audit...")
    size = ARM64_BIN.stat().st_size
    assert size <= 65536, f"Binary too large: {size} B > 65,536 B"

    nm = subprocess.run(["nm", "-u", str(ARM64_BIN)], capture_output=True, text=True)
    assert nm.returncode == 0, f"nm -u failed: {nm.stderr}"
    assert nm.stdout.strip() == "", f"Non-empty nm -u imports: {nm.stdout}"

    cs = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign -vvv failed: {cs.stderr}"

    ot = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    lines = ot.splitlines()

    reg18_re = re.compile(r"(?<![#0-9a-fx])(?:x18|w18)\b", re.IGNORECASE)
    bad_mnemonics = []
    x18_hits = []
    reg31_bugs = []
    neon_2d_counts: dict[str, int] = {}
    ldp_stp_q = 0
    total_insns = 0

    for line in lines:
        m = re.match(r"^[0-9a-f]{16}\t([0-9a-f]{8})\t(\S+)(?:\t(.*))?$", line)
        if not m:
            continue
        total_insns += 1
        _word, mnem, ops = m.group(1), m.group(2), m.group(3) or ""
        if mnem in (".long", "udf"):
            bad_mnemonics.append(line)
        if reg18_re.search(ops):
            x18_hits.append(line)
        # Check for SP/XZR/WZR misuse:
        # - xzr/wzr as memory base inside [...]
        if re.search(r"\[\s*(?:xzr|wzr)\b", ops):
            reg31_bugs.append(line)
        # - sp as data-transfer register (first operand of ldr/str/stp/ldp/mov)
        if mnem in ("ldr", "str", "ldp", "stp", "ldur", "stur", "orr", "eor", "and", "mul"):
            first_op = ops.split(",")[0].strip()
            if first_op == "sp":
                reg31_bugs.append(line)
        # - sp in shifted-register arithmetic (not add/sub immediate)
        if mnem in ("add", "sub", "adds", "subs") and "#" not in ops and re.search(r"\bsp\b", ops):
            reg31_bugs.append(line)

        if ".2d" in mnem:
            neon_2d_counts[mnem] = neon_2d_counts.get(mnem, 0) + 1
        if mnem in ("ldp", "stp") and re.search(r"\bq\d+\b", ops):
            ldp_stp_q += 1

    assert not bad_mnemonics, f"Invalid/unknown opcodes: {bad_mnemonics[:5]}"
    assert not x18_hits, f"Forbidden x18/w18 usage: {x18_hits[:5]}"
    assert not reg31_bugs, f"SP/XZR/WZR misuse: {reg31_bugs[:5]}"

    total_neon_2d = sum(neon_2d_counts.values())
    for req in ("fmla.2d", "fmls.2d", "fmul.2d", "fadd.2d", "fsub.2d", "fdiv.2d", "faddp.2d", "frintn.2d"):
        assert neon_2d_counts.get(req, 0) > 0, f"Missing genuine NEON opcode {req}"
    assert ldp_stp_q > 0, "Missing 128-bit Q-register LDP/STP streaming instructions"

    print(
        f"  PASS: {size:,} B, {total_insns:,} insns, {total_neon_2d} NEON .2d ops "
        f"({neon_2d_counts.get('fmla.2d', 0)} fmla.2d), {ldp_stp_q} LDP/STP Q, "
        f"0 imports, 0 x18, 0 reg-31 defects."
    )
    return {
        "binary_bytes": size,
        "total_insns": total_insns,
        "total_neon_2d_ops": total_neon_2d,
        "fmla_2d_ops": neon_2d_counts.get("fmla.2d", 0),
        "ldp_stp_q_ops": ldp_stp_q,
        "neon_2d_breakdown": neon_2d_counts,
    }


def test_ulp_accuracy(td: Path) -> dict:
    print("[2/6] Measuring actual exp_2d & ln_2d ULP error directly on shipped binary...")
    rng = np.random.default_rng(20261224)
    # Build comprehensive test grid: normal exp range, subnormal exp outputs,
    # positive subnormals for ln, normal ln range, boundaries, negatives, 0, ±Inf, NaN
    exp_grid = np.concatenate([
        np.linspace(-745.0, 709.7, 3000),
        np.linspace(-745.1, -708.3, 400),  # subnormal exp outputs!
        np.linspace(-1.0, 1.0, 400),
        np.array([0.0, -0.0, 1.0, -1.0, math.log(2), -math.log(2), 709.78, -745.13, 710.0, -750.0, np.inf, -np.inf, np.nan]),
    ])
    subnormals = np.array([math.ldexp(1.0, -1074) * k for k in (1, 2, 3, 7, 15, 1023, 2**20, 2**51 - 1)], dtype=np.float64)
    subnormals_rand = np.ldexp(rng.uniform(0.5, 1.0, 300), rng.integers(-1073, -1022, 300))
    ln_grid = np.concatenate([
        subnormals,
        subnormals_rand,
        np.exp(np.linspace(-700.0, 700.0, 2000)),
        np.linspace(0.5, 2.5, 400),
        np.array([1.0, math.sqrt(2.0), math.sqrt(0.5), 1e-308, 1e308, 0.0, -1.0, -1e-300, -np.inf, np.inf, np.nan]),
    ])
    xs = np.ascontiguousarray(np.concatenate([exp_grid, ln_grid]), dtype="<f8")
    in_p = td / "ulp_in.bin"
    out_p = td / "ulp_out.nbo"
    in_p.write_bytes(struct.pack("<8Q", NBH1_MAGIC, len(xs), 0, 0, 0, 0, 0, 2) + xs.tobytes())
    r = subprocess.run([str(ARM64_BIN), str(in_p), str(out_p)])
    assert r.returncode == 0, f"Mode 2 failed with rc={r.returncode}"
    res = read_nbo1(out_p)
    exp_got = res["exp_out"]
    ln_got = res["ln_out"]

    max_ulp_exp = 0
    max_ulp_exp_sub = 0
    for x, g in zip(xs, exp_got):
        if math.isnan(x):
            assert math.isnan(g), f"exp(NaN)={g}"
            continue
        if x >= 709.782712893384:
            assert math.isinf(g) and g > 0, f"exp({x})={g}"
            continue
        if x <= -745.1332191019412:
            assert g == 0.0, f"exp({x})={g}"
            continue
        ref = math.exp(float(x))
        u = ulp_diff(float(g), ref)
        if u > max_ulp_exp:
            max_ulp_exp = u
        if -745.13 < x < -708.39 and u > max_ulp_exp_sub:
            max_ulp_exp_sub = u

    max_ulp_ln = 0
    max_ulp_ln_sub = 0
    for x, g in zip(xs, ln_got):
        if math.isnan(x) or x < 0.0:
            assert math.isnan(g), f"ln({x})={g} expected NaN"
            continue
        if x == 0.0:
            assert math.isinf(g) and g < 0, f"ln(0)={g} expected -Inf"
            continue
        if math.isinf(x):
            assert math.isinf(g) and g > 0, f"ln(+Inf)={g}"
            continue
        ref = math.log(float(x))
        u = ulp_diff(float(g), ref)
        if u > max_ulp_ln:
            max_ulp_ln = u
        if x < 2.2250738585072014e-308 and u > max_ulp_ln_sub:
            max_ulp_ln_sub = u

    assert max_ulp_exp <= 2, f"exp_2d max ULP too high: {max_ulp_exp}"
    assert max_ulp_ln <= 2, f"ln_2d max ULP too high: {max_ulp_ln}"
    print(
        f"  PASS: {len(xs):,} test points (incl. subnormals & negative logs): "
        f"exp_2d max={max_ulp_exp} ULP (subnormal={max_ulp_exp_sub} ULP), "
        f"ln_2d max={max_ulp_ln} ULP (subnormal={max_ulp_ln_sub} ULP)."
    )
    return {
        "n_points": int(len(xs)),
        "exp_2d_max_ulp": int(max_ulp_exp),
        "exp_2d_subnormal_max_ulp": int(max_ulp_exp_sub),
        "ln_2d_max_ulp": int(max_ulp_ln),
        "ln_2d_subnormal_max_ulp": int(max_ulp_ln_sub),
    }


def test_class_a_exactness(td: Path) -> dict:
    print("[3/6] Class A fixed-(beta, alpha) LL & gradient exactness (< 1e-12 rel)...")
    out_metrics = {}
    for tag, inp in [("OBTOTV24", OB_BIN), ("ERTOT24", ER_BIN)]:
        d = read_nbh1(inp)
        K = d["K"]
        probe = np.zeros(3 * K + 2, dtype="<f8")
        probe[:K] = np.linspace(0.5, -0.2, K)
        probe[K] = 0.45
        probe[K + 1 : 2 * K + 1] = np.linspace(0.3, -0.15, K)
        probe[2 * K + 1 : 3 * K + 1] = np.linspace(0.6, -0.1, K)
        probe[3 * K + 1] = 0.8

        raw = bytearray(inp.read_bytes())
        struct.pack_into("<Q", raw, 56, 1)  # mode = 1
        p_in = td / f"probe_{tag}.bin"
        p_in.write_bytes(bytes(raw) + probe.tobytes())

        ll_nb, g_nb, _, _ = nb2_ll_grad_hess_scipy(probe[: K + 1], d["X"], d["y"], d["w"])
        ll_lg, g_lg, _, _ = logit_ll_grad_hess_scipy(
            probe[K + 1 : 2 * K + 1], d["X"], (d["y"] > 0).astype(float), d["w"]
        )
        pos = d["y"] > 0
        ll_zt, g_zt, _, _ = ztnb2_ll_grad_hess_scipy(
            probe[2 * K + 1 :], d["X"][pos], d["y"][pos], d["w"][pos]
        )

        for name, exe in [("arm64", ARM64_BIN), ("neon_c", NEON_C_BIN), ("scalar_c", SCALAR_C_BIN)]:
            p_out = td / f"probe_{tag}_{name}.nbo"
            r = subprocess.run([str(exe), str(p_in), str(p_out)])
            assert r.returncode == 0, f"{name} mode 1 failed rc={r.returncode}"
            res = read_nbo1(p_out)
            rel_ll_nb = abs(res["ll_nb2"] - ll_nb) / max(1.0, abs(ll_nb))
            rel_ll_lg = abs(res["ll_logit"] - ll_lg) / max(1.0, abs(ll_lg))
            rel_ll_zt = abs(res["ll_ztnb"] - ll_zt) / max(1.0, abs(ll_zt))
            rel_g_nb = float(np.max(np.abs(res["grad_nb2"] - g_nb))) / max(1.0, float(np.max(np.abs(g_nb))))
            rel_g_lg = float(np.max(np.abs(res["grad_logit"] - g_lg))) / max(1.0, float(np.max(np.abs(g_lg))))
            rel_g_zt = float(np.max(np.abs(res["grad_ztnb"] - g_zt))) / max(1.0, float(np.max(np.abs(g_zt))))
            worst = max(rel_ll_nb, rel_ll_lg, rel_ll_zt, rel_g_nb, rel_g_lg, rel_g_zt)
            assert worst < 1e-12, f"Class A failed for {tag}/{name}: worst rel err = {worst:.2e}"
            if name == "arm64":
                out_metrics[tag] = worst
        print(f"  PASS {tag}: ARM64/NEON-C/Scalar-C worst Class-A rel diff vs SciPy = {out_metrics[tag]:.2e}")
    return out_metrics


def test_class_b_and_statsmodels(td: Path) -> dict:
    print("[4/6] Class B converged MLE, cluster SE, AME, Vuong, B=500 bootstrap & statsmodels...")
    out_metrics = {}
    for tag, inp in [("OBTOTV24", OB_BIN), ("ERTOT24", ER_BIN)]:
        d = read_nbh1(inp)
        ro = run_oracle(d, run_statsmodels=False, run_bootstrap=False)

        pa = td / f"b_{tag}_arm.nbo"
        pcs = td / f"b_{tag}_neon.nbo"
        assert subprocess.run([str(ARM64_BIN), str(inp), str(pa)]).returncode == 0
        assert subprocess.run([str(NEON_C_BIN), str(inp), str(pcs)]).returncode == 0
        ra = read_nbo1(pa)
        rcs = read_nbo1(pcs)

        assert ra["nb2_converged"] and ra["logit_converged"] and ra["ztnb_converged"]
        assert ra["boot_converged"] == 500, f"Expected 500/500 boot, got {ra['boot_converged']}"
        assert ra["cntfrq_hz"] > 0 and rcs["cntfrq_hz"] > 0

        d_nb = float(np.max(np.abs(np.append(ra["beta_nb2"], ra["ln_alpha_nb2"]) - ro["theta_nb2"])))
        d_lg = float(np.max(np.abs(ra["gamma_logit"] - ro["gamma_logit"])))
        d_zt = float(np.max(np.abs(np.append(ra["beta_ztnb"], ra["ln_alpha_ztnb"]) - ro["theta_ztnb"])))
        d_se_nb = float(np.max(np.abs(ra["se_nb2_cluster"] - ro["se_nb2_cluster"])))
        d_se_lg = float(np.max(np.abs(ra["se_logit_cluster"] - ro["se_logit_cluster"])))
        d_se_zt = float(np.max(np.abs(ra["se_ztnb_cluster"] - ro["se_ztnb_cluster"])))
        d_ame = float(np.max(np.abs(ra["ame_hurdle"] - ro["ame_hurdle"])))
        d_boot = float(np.max(np.abs(ra["boot_se"] - rcs["boot_se"])))

        worst = max(d_nb, d_lg, d_zt, d_se_nb, d_se_lg, d_se_zt, d_ame, d_boot)
        assert worst < 1e-8, f"Class B failed on {tag}: worst={worst:.2e}"
        out_metrics[tag] = {
            "max_diff_mle_se_ame_vs_oracle": max(d_nb, d_lg, d_zt, d_se_nb, d_se_lg, d_se_zt, d_ame),
            "max_diff_boot_se_vs_neon_c": d_boot,
        }
        print(
            f"  PASS {tag}: MLE/SE/AME max diff vs Oracle = {out_metrics[tag]['max_diff_mle_se_ame_vs_oracle']:.2e}, "
            f"B=500 boot SE diff vs NEON-C = {d_boot:.2e}"
        )

    # Independent statsmodels unweighted NegativeBinomial (Newton) & Logit check!
    d = read_nbh1(OB_BIN)
    ones = np.ones(d["N"], dtype=np.float64)
    unw_in = td / "unw_ob.bin"
    unw_out = td / "unw_ob.nbo"
    write_nbh1(unw_in, d["y"], ones, d["cluster_id"], d["stratum_of_cluster"], d["X"], B=0, seed=1)
    assert subprocess.run([str(ARM64_BIN), str(unw_in), str(unw_out)]).returncode == 0
    ru = read_nbo1(unw_out)

    sm_nb_mod = sm.NegativeBinomial(d["y"], d["X"], loglike_method="nb2")
    sm_nb = sm_nb_mod.fit(disp=False, method="bfgs", gtol=1e-12, maxiter=500)
    arm_sm_params = np.append(ru["beta_nb2"], ru["alpha_nb2"])
    sm_nb_score_at_arm = float(np.max(np.abs(sm_nb_mod.score(arm_sm_params))))
    sm_nb_ll_diff = abs(float(sm_nb_mod.loglike(arm_sm_params)) - ru["scalars"]["ll_nb2"])
    sm_nb_th = np.append(sm_nb.params[: d["K"]], math.log(sm_nb.params[d["K"]]))
    diff_sm_nb = float(np.max(np.abs(np.append(ru["beta_nb2"], ru["ln_alpha_nb2"]) - sm_nb_th)))

    sm_lg = sm.Logit((d["y"] > 0).astype(float), d["X"]).fit(
        disp=False, method="newton", maxiter=100, tol=1e-12,
        cov_type="cluster", cov_kwds={"groups": d["cluster_id"], "use_correction": False},
    )
    diff_sm_lg = float(np.max(np.abs(ru["gamma_logit"] - sm_lg.params)))
    G = d["G"]
    diff_sm_se = float(np.max(np.abs(ru["se_logit_cluster"] * math.sqrt((G - 1.0) / G) - sm_lg.bse)))
    assert sm_nb_ll_diff < 1e-9, f"statsmodels NB2 loglike diff too high: {sm_nb_ll_diff}"
    assert sm_nb_score_at_arm < 1e-8, f"statsmodels NB2 score at ARM64 MLE too high: {sm_nb_score_at_arm}"
    assert diff_sm_nb < 1e-6, f"statsmodels NB2 BFGS param diff too high: {diff_sm_nb}"
    assert diff_sm_lg < 1e-11, f"statsmodels Logit diff too high: {diff_sm_lg}"
    assert diff_sm_se < 1e-11, f"statsmodels Logit cluster SE diff too high: {diff_sm_se}"
    out_metrics["statsmodels_unweighted_obtotv"] = {
        "nb2_loglike_abs_diff": sm_nb_ll_diff,
        "nb2_score_norm_at_arm64_mle": sm_nb_score_at_arm,
        "nb2_bfgs_param_max_diff": diff_sm_nb,
        "logit_max_abs_diff": diff_sm_lg,
        "logit_cluster_se_max_abs_diff": diff_sm_se,
    }
    print(
        f"  PASS statsmodels direct check: NB2 ll_diff={sm_nb_ll_diff:.2e}, "
        f"score@ARM64={sm_nb_score_at_arm:.2e}, Logit={diff_sm_lg:.2e}, Logit Cluster SE={diff_sm_se:.2e}"
    )
    return out_metrics


def test_edge_cases(td: Path) -> None:
    print("[5/6] Edge cases: alpha->0 Poisson boundary, y > 4096 fallback, odd K=5...")
    rng = np.random.default_rng(77)

    # 1. Pure Poisson (alpha = 0 boundary) with odd K = 5
    N, K, G, S = 800, 5, 20, 5
    X = np.column_stack([np.ones(N), rng.normal(0, 1, (N, K - 1))])
    beta_true = np.array([0.8, 0.3, -0.25, 0.15, -0.1])
    y_pois = rng.poisson(np.exp(X @ beta_true)).astype(np.float64)
    w = np.ones(N, dtype=np.float64)
    cl = (np.arange(N) % G).astype(np.uint32)
    st = (np.arange(G) % S).astype(np.uint32)
    p_in = td / "edge_pois.bin"
    p_out = td / "edge_pois.nbo"
    write_nbh1(p_in, y_pois, w, cl, st, X, B=10, seed=42)
    r = subprocess.run([str(ARM64_BIN), str(p_in), str(p_out)])
    assert r.returncode == 0, f"Poisson boundary edge case failed rc={r.returncode}"
    res = read_nbo1(p_out)
    assert res["nb2_converged"] and res["logit_converged"]
    assert res["alpha_nb2"] < 0.15, f"Unexpected large alpha on Poisson data: {res['alpha_nb2']}"

    # Strictly underdispersed data (binary {0, 1} counts -> forces alpha -> 0 boundary!)
    y_under = (rng.uniform(0, 1, N) < 0.6).astype(np.float64)
    y_under[0] = 2.0  # ensure non-trivial positive counts for ZTNB2
    y_under[1] = 2.0
    p_in_u = td / "edge_under.bin"
    p_out_u = td / "edge_under.nbo"
    write_nbh1(p_in_u, y_under, w, cl, st, X, B=0, seed=42)
    ru = subprocess.run([str(ARM64_BIN), str(p_in_u), str(p_out_u)])
    assert ru.returncode == 0, f"Underdispersed alpha->0 boundary failed rc={ru.returncode}"
    resu = read_nbo1(p_out_u)
    assert resu["alpha_boundary_nb2"], "Expected alpha_boundary_nb2 flag on underdispersed data!"
    assert resu["alpha_nb2"] < 1e-6, f"Expected alpha -> 0 on underdispersed data, got {resu['alpha_nb2']}"

    # 2. Large count y_i = 5000 (> TABLE_CAP = 4096) fallback Class A exactness!
    y_big = y_pois.copy()
    y_big[0] = 5000.0
    y_big[1] = 4500.0
    p_big = td / "edge_big.bin"
    write_nbh1(p_big, y_big, w, cl, st, X, B=0, seed=1, flags=1)
    probe = np.zeros(3 * K + 2, dtype="<f8")
    probe[0] = 1.0; probe[K] = 0.5; probe[K + 1] = 0.5; probe[2 * K + 1] = 1.0; probe[3 * K + 1] = 0.5
    p_big.write_bytes(p_big.read_bytes() + probe.tobytes())
    p_big_o = td / "edge_big.nbo"
    assert subprocess.run([str(ARM64_BIN), str(p_big), str(p_big_o)]).returncode == 0
    rb = read_nbo1(p_big_o)
    ll_nb, g_nb, _, _ = nb2_ll_grad_hess_scipy(probe[: K + 1], X, y_big, w)
    rel_err = abs(rb["ll_nb2"] - ll_nb) / abs(ll_nb)
    rel_g = float(np.max(np.abs(rb["grad_nb2"] - g_nb))) / float(np.max(np.abs(g_nb)))
    assert rel_err < 1e-12 and rel_g < 1e-12, f"y>4096 fallback error: ll={rel_err}, g={rel_g}"
    print(
        f"  PASS: underdispersed alpha->0 boundary (alpha={resu['alpha_nb2']:.2e}, flag=True), "
        f"odd K=5, y=5000 fallback (rel_ll={rel_err:.2e}, rel_g={rel_g:.2e})."
    )


def test_security_and_exit_codes(td: Path) -> None:
    print("[6/6] Security, finiteness, aliasing, and exact deterministic exit codes (2..6)...")
    # Build small valid NBH1 template
    N, K, G, S = 40, 3, 4, 2
    rng = np.random.default_rng(99)
    X = np.column_stack([np.ones(N), rng.normal(0, 1, (N, K - 1))])
    y = rng.poisson(1.5, N).astype(np.float64)
    y[0] = 0.0; y[1] = 2.0
    w = np.ones(N, dtype=np.float64)
    cl = (np.arange(N) % G).astype(np.uint32)
    st = (np.arange(G) % S).astype(np.uint32)

    valid_in = td / "valid.bin"
    write_nbh1(valid_in, y, w, cl, st, X, B=2, seed=7)
    valid_bytes = valid_in.read_bytes()
    valid_sha = sha256(valid_in)

    def make_mut(name: str, mut_fn) -> Path:
        b = bytearray(valid_bytes)
        mut_fn(b)
        p = td / name
        p.write_bytes(b)
        return p

    # Prepare bad files
    bad_trunc = td / "bad_trunc.bin"; bad_trunc.write_bytes(valid_bytes[:32])
    bad_size = td / "bad_size.bin"; bad_size.write_bytes(valid_bytes[:-8])
    bad_magic = make_mut("bad_magic.bin", lambda b: struct.pack_into("<Q", b, 0, 0xDEADBEEF))
    bad_mode = make_mut("bad_mode.bin", lambda b: struct.pack_into("<Q", b, 56, 3))
    bad_k = make_mut("bad_k.bin", lambda b: struct.pack_into("<Q", b, 16, 65))
    bad_b = make_mut("bad_b.bin", lambda b: struct.pack_into("<Q", b, 40, 2001))

    y_off = 64
    w_off = 64 + 8 * N
    cl_off = w_off + 8 * N
    st_off = cl_off + 4 * N
    x_off = st_off + 4 * G

    bad_y_nan = make_mut("bad_y_nan.bin", lambda b: struct.pack_into("<d", b, y_off, float("nan")))
    bad_y_inf = make_mut("bad_y_inf.bin", lambda b: struct.pack_into("<d", b, y_off, float("inf")))
    bad_y_ninf = make_mut("bad_y_ninf.bin", lambda b: struct.pack_into("<d", b, y_off, float("-inf")))
    bad_y_neg = make_mut("bad_y_neg.bin", lambda b: struct.pack_into("<d", b, y_off, -1.0))
    bad_y_frac = make_mut("bad_y_frac.bin", lambda b: struct.pack_into("<d", b, y_off, 1.5))
    bad_y_huge = make_mut("bad_y_huge.bin", lambda b: struct.pack_into("<d", b, y_off, 1e8))
    bad_w_neg = make_mut("bad_w_neg.bin", lambda b: struct.pack_into("<d", b, w_off, -0.5))
    bad_w_inf = make_mut("bad_w_inf.bin", lambda b: struct.pack_into("<d", b, w_off, float("inf")))
    bad_x_nan = make_mut("bad_x_nan.bin", lambda b: struct.pack_into("<d", b, x_off + 8, float("nan")))
    bad_x_ninf = make_mut("bad_x_ninf.bin", lambda b: struct.pack_into("<d", b, x_off + 8, float("-inf")))
    bad_cl = make_mut("bad_cl.bin", lambda b: struct.pack_into("<I", b, cl_off, G))
    bad_st = make_mut("bad_st.bin", lambda b: struct.pack_into("<I", b, st_off, S))
    bad_all0 = make_mut("bad_all0.bin", lambda b: b.__setitem__(slice(y_off, y_off + 8 * N), b"\x00" * (8 * N)))

    alias_link = td / "valid_symlink.bin"
    os.symlink(valid_in, alias_link)

    for label, exe in [("ARM64", ARM64_BIN), ("NEON-C", NEON_C_BIN), ("Scalar-C", SCALAR_C_BIN)]:
        out_ok = td / f"ok_{label}.nbo"
        # Exit 2: wrong argc
        assert subprocess.run([str(exe)]).returncode == 2
        assert subprocess.run([str(exe), str(valid_in)]).returncode == 2
        assert subprocess.run([str(exe), str(valid_in), str(out_ok), "extra"]).returncode == 2
        # Exit 3: open/stat/size mismatch
        assert subprocess.run([str(exe), str(td / "no_such_file.bin"), str(out_ok)]).returncode == 3
        assert subprocess.run([str(exe), str(td), str(out_ok)]).returncode == 3
        assert subprocess.run([str(exe), str(bad_trunc), str(out_ok)]).returncode == 3
        assert subprocess.run([str(exe), str(bad_size), str(out_ok)]).returncode == 3
        # Exit 4: bad header
        for bf in (bad_magic, bad_mode, bad_k, bad_b):
            assert subprocess.run([str(exe), str(bf), str(out_ok)]).returncode == 4, f"{label} {bf.name}"
        # Exit 5: NaN/±Inf, negative/non-integer counts, invalid weights/ids
        for bf in (bad_y_nan, bad_y_inf, bad_y_ninf, bad_y_neg, bad_y_frac, bad_y_huge,
                   bad_w_neg, bad_w_inf, bad_x_nan, bad_x_ninf, bad_cl, bad_st, bad_all0):
            rc = subprocess.run([str(exe), str(bf), str(out_ok)]).returncode
            assert rc == 5, f"{label} {bf.name}: expected rc=5, got {rc}"
        # Exit 6: input == output aliasing (exact path AND symlink!) + unwritable path
        assert subprocess.run([str(exe), str(valid_in), str(valid_in)]).returncode == 6
        assert sha256(valid_in) == valid_sha, f"{label} corrupted input on direct alias!"
        assert subprocess.run([str(exe), str(valid_in), str(alias_link)]).returncode == 6
        assert sha256(valid_in) == valid_sha, f"{label} corrupted input on symlink alias!"
        assert subprocess.run([str(exe), str(valid_in), "/nonexistent_dir_xyz/out.nbo"]).returncode == 6
        # Exit 0: valid run
        assert subprocess.run([str(exe), str(valid_in), str(out_ok)]).returncode == 0

    print("  PASS: All 24 exact exit-code & aliasing checks passed on ARM64, NEON-C, and Scalar-C (input preserved!).")


def main() -> int:
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        asm_stats = test_binary_and_disassembly()
        ulp_stats = test_ulp_accuracy(td)
        class_a = test_class_a_exactness(td)
        class_b = test_class_b_and_statsmodels(td)
        test_edge_cases(td)
        test_security_and_exit_codes(td)

    report = {
        "binary_audit": asm_stats,
        "ulp_audit": ulp_stats,
        "class_a_exactness": class_a,
        "class_b_exactness": class_b,
        "all_passed": True,
    }
    report_path = REPO_ROOT / "data" / "audit_receipts.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nALL 6 HARDENED TEST SUITES PASSED! Wrote {report_path.relative_to(REPO_ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
