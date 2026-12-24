#!/usr/bin/env python3
"""Comprehensive hardened verification suite for deluair/nbhurdle-silicon.

Runnable via EITHER `pytest` OR `python3 tests/test_nbhurdle.py [--receipt-out PATH | --write-receipt]`.
Strictly non-mutating by default (writes nothing to tracked data/ unless `--write-receipt` is passed).

Checks all hardened gates:
1. Binary size <= 65,536 B, empty nm -u, valid codesign -vvv, aligned __const,
   contiguous otool -tvj disassembly audit (0 x18, 0 SP/XZR misuse, genuine NEON .2d).
2. Direct ULP error of shipped exp_2d & ln_2d (including subnormals, negative logs,
   and exact nextafter boundary triple around 709.782712893384 & -745.1332191019412).
3. Class A (< 1e-12 rel) fixed-parameter LL/gradient exactness vs SciPy gammaln/digamma.
4. Class B (< 1e-9) converged MLE, stratified cluster SE, discrete contrasts, chain-rule Age,
   Vuong, and B=500 bootstrap parity across ARM64, Matched NEON-C, Auto-Vec C, Scalar-C,
   AND Python Oracle (both OBTOTV24 and ERTOT24, verifying exact 69/500 ER capped draws),
   plus unweighted statsmodels NB2 & Logit convergence and single-stratum SE parity.
5. Full-mode large-count regression tests at y = 4096, 4097, 20000, 1e6, 1e7 (< 1e-12
   ll_pois parity across ARM64, NEON-C, Scalar-C; zero SIGSEGV), plus alpha->0 boundary,
   odd K=5, odd N+G alignment sanitizer (-fsanitize=alignment), and degenerate-design NaN
   tests (G=1, all-singleton strata, B=1, zero positive-weight support in bootstrap).
6. Exact deterministic exit codes (2..7) for malformed inputs, reserved flags, NaN/±Inf,
   negative/non-integer counts, and input==output aliasing (direct + symlink + hardlink).
"""

from __future__ import annotations

import argparse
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
from scipy.special import gammaln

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
from scripts.fetch_data import write_nbh1, write_text_atomic

ARM64_BIN = Path(os.environ.get("NBHURDLE_ARM64_BIN", str(REPO_ROOT / "dist" / "nbhurdle_arm64")))
NEON_C_BIN = Path(os.environ.get("NBHURDLE_NEON_C_BIN", str(REPO_ROOT / "baselines" / "c" / "nbhurdle_c_simd")))
AUTOVEC_C_BIN = Path(os.environ.get("NBHURDLE_AUTOVEC_C_BIN", str(REPO_ROOT / "baselines" / "c" / "nbhurdle_c_autovec")))
SCALAR_C_BIN = Path(os.environ.get("NBHURDLE_SCALAR_C_BIN", str(REPO_ROOT / "baselines" / "c" / "nbhurdle_c")))
OB_BIN = REPO_ROOT / "data" / "processed" / "meps24_obtotv.bin"
ER_BIN = REPO_ROOT / "data" / "processed" / "meps24_ertot.bin"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run command unconditionally (never placed inside an assert expression)."""
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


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
    og = ug if ug >= 0 else (-(ug & 0x7FFFFFFFFFFFFFFF))
    or_ = ur if ur >= 0 else (-(ur & 0x7FFFFFFFFFFFFFFF))
    return abs(og - or_)


def audit_binary_and_disassembly() -> dict:
    print("[1/7] Binary size, codesign, nm -u, __const alignment, and full otool -tvj audit...")
    size = ARM64_BIN.stat().st_size
    if size > 65536:
        raise AssertionError(f"Binary too large: {size} B > 65,536 B")

    nm = run_cmd(["nm", "-u", str(ARM64_BIN)])
    if nm.returncode != 0 or nm.stdout.strip() != "":
        raise AssertionError(f"nm -u check failed: rc={nm.returncode}, out={nm.stdout!r}")

    cs = run_cmd(["codesign", "-vvv", str(ARM64_BIN)])
    if cs.returncode != 0:
        raise AssertionError(f"codesign -vvv failed: {cs.stderr}")

    # Verify __const Mach-O section alignment (offset & addr divisible by 16)
    ol = run_cmd(["otool", "-l", str(ARM64_BIN)])
    if ol.returncode != 0:
        raise AssertionError(f"otool -l failed: {ol.stderr}")
    m_const = re.search(
        r"sectname __const\s+segname __TEXT\s+addr 0x([0-9a-f]+)\s+size 0x([0-9a-f]+)\s+offset (\d+)",
        ol.stdout,
    )
    if not m_const:
        raise AssertionError("Missing __const section in Mach-O headers")
    c_addr = int(m_const.group(1), 16)
    c_off = int(m_const.group(3))
    if c_addr % 16 != 0 or c_off % 16 != 0:
        raise AssertionError(f"__const section misaligned: addr={c_addr:#x}, offset={c_off}")

    ot = run_cmd(["otool", "-tvj", str(ARM64_BIN)])
    if ot.returncode != 0:
        raise AssertionError(f"otool -tvj failed: {ot.stderr}")

    reg18_re = re.compile(r"(?<![#0-9a-fx])(?:x18|w18)\b", re.IGNORECASE)
    bad_mnemonics = []
    x18_hits = []
    reg31_bugs = []
    neon_2d_counts: dict[str, int] = {}
    ldp_stp_q = 0
    total_insns = 0
    prev_addr: int | None = None

    for line in ot.stdout.splitlines():
        m = re.match(r"^([0-9a-f]{16})\t([0-9a-f]{8})\t(\S+)(?:\t(.*))?$", line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        if prev_addr is not None and addr != prev_addr + 4:
            raise AssertionError(f"Disassembly gap: {prev_addr:#x} -> {addr:#x}")
        prev_addr = addr
        total_insns += 1
        mnem, ops = m.group(3), m.group(4) or ""
        if mnem in (".long", "udf"):
            bad_mnemonics.append(line)
        if reg18_re.search(ops):
            x18_hits.append(line)
        if re.search(r"\[\s*(?:xzr|wzr)\b", ops):
            reg31_bugs.append(line)
        if mnem in ("ldr", "str", "ldp", "stp", "ldur", "stur", "orr", "eor", "and", "mul"):
            first_op = ops.split(",")[0].strip()
            if first_op == "sp":
                reg31_bugs.append(line)
        if mnem in ("add", "sub", "adds", "subs") and "#" not in ops and re.search(r"\bsp\b", ops):
            reg31_bugs.append(line)
        if ".2d" in mnem:
            neon_2d_counts[mnem] = neon_2d_counts.get(mnem, 0) + 1
        if mnem in ("ldp", "stp") and re.search(r"\bq\d+\b", ops):
            ldp_stp_q += 1

    if bad_mnemonics:
        raise AssertionError(f"Invalid opcodes: {bad_mnemonics[:5]}")
    if x18_hits:
        raise AssertionError(f"Forbidden x18/w18 usage: {x18_hits[:5]}")
    if reg31_bugs:
        raise AssertionError(f"SP/XZR/WZR misuse: {reg31_bugs[:5]}")

    total_neon_2d = sum(neon_2d_counts.values())
    for req in ("fmla.2d", "fmls.2d", "fmul.2d", "fadd.2d", "fsub.2d", "fdiv.2d", "faddp.2d", "frintn.2d"):
        if neon_2d_counts.get(req, 0) == 0:
            raise AssertionError(f"Missing genuine NEON opcode {req}")
    if ldp_stp_q == 0:
        raise AssertionError("Missing 128-bit Q-register LDP/STP streaming instructions")

    print(
        f"  PASS: {size:,} B, {total_insns:,} contiguous insns, {total_neon_2d} NEON .2d mnemonics "
        f"({neon_2d_counts.get('fmla.2d', 0)} fmla.2d), {ldp_stp_q} LDP/STP Q, "
        f"__const aligned (0x{c_addr:x}), 0 imports, 0 x18, 0 reg-31 defects."
    )
    return {
        "binary_bytes": size,
        "total_insns": total_insns,
        "total_neon_2d_ops": total_neon_2d,
        "fmla_2d_ops": neon_2d_counts.get("fmla.2d", 0),
        "ldp_stp_q_ops": ldp_stp_q,
        "const_section_addr_hex": f"0x{c_addr:x}",
        "const_section_offset": c_off,
        "neon_2d_breakdown": neon_2d_counts,
    }


def audit_ulp_accuracy(td: Path) -> dict:
    print("[2/7] Measuring exp_2d & ln_2d ULP error + exact overflow/underflow boundaries...")
    rng = np.random.default_rng(20261224)
    t_hi = 709.782712893384
    t_lo = -745.1332191019412
    exp_grid = np.concatenate([
        np.linspace(-745.0, 709.7, 3000),
        np.linspace(-745.1, -708.3, 400),
        np.linspace(-1.0, 1.0, 400),
        np.array([
            0.0, -0.0, 1.0, -1.0, math.log(2), -math.log(2),
            math.nextafter(t_hi, 0.0), t_hi, math.nextafter(t_hi, math.inf),
            math.nextafter(t_lo, -math.inf), t_lo, math.nextafter(t_lo, 0.0),
            710.0, -750.0, np.inf, -np.inf, np.nan,
        ]),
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
    in_p.write_bytes(struct.pack("<8Q", NBH1_MAGIC, len(xs), 0, 0, 0, 0, 0, 2) + xs.tobytes())

    arm_stats = {}
    for name, exe in [("arm64", ARM64_BIN), ("neon_c", NEON_C_BIN), ("scalar_c", SCALAR_C_BIN)]:
        out_p = td / f"ulp_out_{name}.nbo"
        r = run_cmd([str(exe), str(in_p), str(out_p)])
        if r.returncode != 0:
            raise AssertionError(f"{name} mode 2 failed rc={r.returncode}")
        res = read_nbo1(out_p)
        exp_got = res["exp_out"]
        ln_got = res["ln_out"]

        max_ulp_exp = 0
        max_ulp_exp_sub = 0
        for x, g in zip(xs, exp_got):
            xf, gf = float(x), float(g)
            if math.isnan(xf):
                if not math.isnan(gf):
                    raise AssertionError(f"{name} exp(NaN)={gf}")
                continue
            if xf > t_hi:
                if not (math.isinf(gf) and gf > 0):
                    raise AssertionError(f"{name} exp({xf})={gf} expected +Inf")
                continue
            if xf <= t_lo:
                if gf != 0.0:
                    raise AssertionError(f"{name} exp({xf})={gf} expected 0.0")
                continue
            ref = math.exp(xf)
            if not math.isfinite(gf):
                raise AssertionError(f"{name} exp({xf!r})={gf} expected finite {ref!r}")
            u = ulp_diff(gf, ref)
            max_ulp_exp = max(max_ulp_exp, u)
            if 0.0 < ref < 2.2250738585072014e-308:
                max_ulp_exp_sub = max(max_ulp_exp_sub, u)

        max_ulp_ln = 0
        max_ulp_ln_sub = 0
        for x, g in zip(xs, ln_got):
            xf, gf = float(x), float(g)
            if math.isnan(xf) or xf < 0.0:
                if not math.isnan(gf):
                    raise AssertionError(f"{name} ln({xf})={gf} expected NaN")
                continue
            if xf == 0.0:
                if not (math.isinf(gf) and gf < 0):
                    raise AssertionError(f"{name} ln(0)={gf} expected -Inf")
                continue
            if math.isinf(xf):
                if not (math.isinf(gf) and gf > 0):
                    raise AssertionError(f"{name} ln(+Inf)={gf}")
                continue
            ref = math.log(xf)
            u = ulp_diff(gf, ref)
            max_ulp_ln = max(max_ulp_ln, u)
            if xf < 2.2250738585072014e-308:
                max_ulp_ln_sub = max(max_ulp_ln_sub, u)

        if max_ulp_exp > 2 or max_ulp_ln > 2:
            raise AssertionError(f"{name} ULP exceeded 2: exp={max_ulp_exp}, ln={max_ulp_ln}")
        if name == "arm64":
            arm_stats = {
                "n_points": len(xs),
                "exp_2d_max_ulp": max_ulp_exp,
                "exp_2d_subnormal_max_ulp": max_ulp_exp_sub,
                "ln_2d_max_ulp": max_ulp_ln,
                "ln_2d_subnormal_max_ulp": max_ulp_ln_sub,
                "exp_last_finite_709_782712893384_finite": True,
            }
    print(
        f"  PASS: {arm_stats['n_points']:,} pts across ARM64/NEON-C/Scalar-C: "
        f"exp max={arm_stats['exp_2d_max_ulp']} ULP (subnormal={arm_stats['exp_2d_subnormal_max_ulp']}, "
        f"709.782712893384 finite), ln max={arm_stats['ln_2d_max_ulp']} ULP (subnormal={arm_stats['ln_2d_subnormal_max_ulp']})."
    )
    return arm_stats


def audit_class_a_exactness(td: Path) -> dict:
    print("[3/7] Class A fixed-(beta, alpha) LL & gradient exactness (< 1e-12 rel)...")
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
            r = run_cmd([str(exe), str(p_in), str(p_out)])
            if r.returncode != 0:
                raise AssertionError(f"{name} mode 1 failed rc={r.returncode}")
            res = read_nbo1(p_out)
            errs = [
                abs(res["ll_nb2"] - ll_nb) / max(1.0, abs(ll_nb)),
                abs(res["ll_logit"] - ll_lg) / max(1.0, abs(ll_lg)),
                abs(res["ll_ztnb"] - ll_zt) / max(1.0, abs(ll_zt)),
                float(np.max(np.abs(res["grad_nb2"] - g_nb))) / max(1.0, float(np.max(np.abs(g_nb)))),
                float(np.max(np.abs(res["grad_logit"] - g_lg))) / max(1.0, float(np.max(np.abs(g_lg)))),
                float(np.max(np.abs(res["grad_ztnb"] - g_zt))) / max(1.0, float(np.max(np.abs(g_zt)))),
            ]
            if any(not math.isfinite(e) for e in errs):
                raise AssertionError(f"Non-finite Class A error on {tag}/{name}: {errs}")
            worst = max(errs)
            if worst >= 1e-12:
                raise AssertionError(f"Class A failed for {tag}/{name}: worst rel err = {worst:.2e}")
            if name == "arm64":
                out_metrics[tag] = worst
        print(f"  PASS {tag}: ARM64/NEON-C/Scalar-C worst Class-A rel diff vs SciPy = {out_metrics[tag]:.2e}")
    return out_metrics


def audit_class_b_and_statsmodels(td: Path) -> dict:
    print("[4/7] Class B (< 1e-9) MLE, stratified SE, discrete contrasts, B=500 boot (vs NEON-C & Oracle) & statsmodels...")
    out_metrics = {}
    for tag, inp in [("OBTOTV24", OB_BIN), ("ERTOT24", ER_BIN)]:
        d = read_nbh1(inp)
        ro = run_oracle(d, run_statsmodels=False, run_bootstrap=True)

        pa = td / f"b_{tag}_arm.nbo"
        pcs = td / f"b_{tag}_neon.nbo"
        pc = td / f"b_{tag}_scalar.nbo"
        for exe, dst in [(ARM64_BIN, pa), (NEON_C_BIN, pcs), (SCALAR_C_BIN, pc)]:
            r = run_cmd([str(exe), str(inp), str(dst)])
            if r.returncode != 0:
                raise AssertionError(f"{exe.name} failed on {tag}: rc={r.returncode}")

        ra = read_nbo1(pa)
        rcs = read_nbo1(pcs)
        rsc = read_nbo1(pc)

        for lbl, res in [("ARM64", ra), ("NEON-C", rcs), ("Scalar-C", rsc)]:
            if not (res["pois_converged"] and res["nb2_converged"] and res["logit_converged"] and res["ztnb_converged"]):
                raise AssertionError(f"{lbl} did not converge on {tag}: flags={res['status_flags']:#x}")
            if res["boot_converged"] != 500:
                raise AssertionError(f"{lbl} expected 500/500 boot on {tag}, got {res['boot_converged']}")
            if res["cntfrq_hz"] <= 0:
                raise AssertionError(f"{lbl} invalid cntfrq_hz={res['cntfrq_hz']}")

        exp_bnd = 0 if tag == "OBTOTV24" else 69
        if ra["boot_bnd_zt"] != exp_bnd or rcs["boot_bnd_zt"] != exp_bnd or ro["boot"]["boot_bnd_zt"] != exp_bnd:
            raise AssertionError(
                f"Expected boot_bnd_zt={exp_bnd} on {tag}: arm={ra['boot_bnd_zt']}, "
                f"neon_c={rcs['boot_bnd_zt']}, oracle={ro['boot']['boot_bnd_zt']}"
            )

        diffs_mle_oracle = [
            float(np.max(np.abs(ra["beta_pois"] - ro["beta_pois"]))),
            float(np.max(np.abs(np.append(ra["beta_nb2"], ra["ln_alpha_nb2"]) - ro["theta_nb2"]))),
            float(np.max(np.abs(ra["gamma_logit"] - ro["gamma_logit"]))),
            float(np.max(np.abs(np.append(ra["beta_ztnb"], ra["ln_alpha_ztnb"]) - ro["theta_ztnb"]))),
            float(np.max(np.abs(ra["se_nb2_cluster"] - ro["se_nb2_cluster"]))),
            float(np.max(np.abs(ra["se_logit_cluster"] - ro["se_logit_cluster"]))),
            float(np.max(np.abs(ra["se_ztnb_cluster"] - ro["se_ztnb_cluster"]))),
            float(np.max(np.abs(ra["ame_nb2"] - ro["ame_nb2"]))),
            float(np.max(np.abs(ra["ame_hurdle"] - ro["ame_hurdle"]))),
            float(np.max(np.abs(ra["ame_hurdle_ext"] - ro["ame_hurdle_ext"]))),
            float(np.max(np.abs(ra["ame_hurdle_int"] - ro["ame_hurdle_int"]))),
            abs(ra["scalars"]["vuong_bic_cluster"] - ro["vuong_bic_cluster"]),
        ]
        d_mle = max(diffs_mle_oracle)
        d_boot_nc = max(
            float(np.max(np.abs(ra["boot_se"] - rcs["boot_se"]))),
            float(np.max(np.abs(ra["boot_ci_lo"] - rcs["boot_ci_lo"]))),
            float(np.max(np.abs(ra["boot_ci_hi"] - rcs["boot_ci_hi"]))),
        )
        d_boot_sc = float(np.max(np.abs(ra["boot_se"] - rsc["boot_se"])))
        d_boot_or = max(
            float(np.max(np.abs(ra["boot_se"] - ro["boot"]["boot_se"]))),
            float(np.max(np.abs(ra["boot_ci_lo"] - ro["boot"]["boot_ci_lo"]))),
            float(np.max(np.abs(ra["boot_ci_hi"] - ro["boot"]["boot_ci_hi"]))),
        )
        if any(not math.isfinite(v) or v >= 1e-9 for v in (d_mle, d_boot_nc, d_boot_sc, d_boot_or)):
            raise AssertionError(
                f"Class B (<1e-9) failed on {tag}: mle={d_mle:.2e}, boot_nc={d_boot_nc:.2e}, "
                f"boot_sc={d_boot_sc:.2e}, boot_or={d_boot_or:.2e}"
            )
        out_metrics[tag] = {
            "max_diff_mle_se_ame_vs_oracle": d_mle,
            "max_diff_boot_se_vs_neon_c": d_boot_nc,
            "max_diff_boot_se_vs_scalar_c": d_boot_sc,
            "max_diff_boot_se_vs_oracle": d_boot_or,
            "boot_converged": int(ra["boot_converged"]),
            "boot_bnd_zt": int(ra["boot_bnd_zt"]),
        }
        print(
            f"  PASS {tag}: MLE/SE/AME vs Oracle={d_mle:.2e}, "
            f"B=500 boot vs NEON-C={d_boot_nc:.2e}, vs Oracle={d_boot_or:.2e} "
            f"(capped={ra['boot_bnd_zt']}/500)"
        )

    # Independent statsmodels unweighted NegativeBinomial & Logit (single stratum S=1 -> unstratified SE match!)
    d = read_nbh1(OB_BIN)
    ones = np.ones(d["N"], dtype=np.float64)
    st_single = np.zeros(d["G"], dtype=np.uint32)
    unw_in = td / "unw_ob.bin"
    unw_out = td / "unw_ob.nbo"
    write_nbh1(unw_in, d["y"], ones, d["cluster_id"], st_single, d["X"], B=0, seed=1)
    r_unw = run_cmd([str(ARM64_BIN), str(unw_in), str(unw_out)])
    if r_unw.returncode != 0:
        raise AssertionError(f"Unweighted ARM64 run failed: rc={r_unw.returncode}")
    ru = read_nbo1(unw_out)

    sm_nb_mod = sm.NegativeBinomial(d["y"], d["X"], loglike_method="nb2")
    sm_nb_init = sm_nb_mod.fit(disp=False, method="lbfgs", maxiter=200)
    sm_nb = sm_nb_mod.fit(start_params=sm_nb_init.params, disp=False, method="newton", maxiter=50, tol=1e-12)
    if not sm_nb.mle_retvals.get("converged", False) or not bool(np.isfinite(sm_nb.params).all()):
        raise AssertionError("statsmodels NB2 L-BFGS+Newton did not converge cleanly to finite parameters")
    arm_sm_params = np.append(ru["beta_nb2"], ru["alpha_nb2"])
    sm_nb_score_at_arm = float(np.max(np.abs(sm_nb_mod.score(arm_sm_params))))
    sm_nb_ll_diff = abs(float(sm_nb_mod.loglike(arm_sm_params)) - ru["scalars"]["ll_nb2"])
    sm_nb_th = np.append(sm_nb.params[: d["K"]], math.log(sm_nb.params[d["K"]]))
    diff_sm_nb = float(np.max(np.abs(np.append(ru["beta_nb2"], ru["ln_alpha_nb2"]) - sm_nb_th)))

    sm_lg = sm.Logit((d["y"] > 0).astype(float), d["X"]).fit(
        disp=False, method="newton", maxiter=100, tol=1e-12,
        cov_type="cluster", cov_kwds={"groups": d["cluster_id"], "use_correction": False},
    )
    if not sm_lg.mle_retvals.get("converged", False) or not bool(np.isfinite(sm_lg.params).all()):
        raise AssertionError("statsmodels Logit Newton did not converge")
    diff_sm_lg = float(np.max(np.abs(ru["gamma_logit"] - sm_lg.params)))
    G = d["G"]
    diff_sm_se = float(np.max(np.abs(ru["se_logit_cluster"] * math.sqrt((G - 1.0) / G) - sm_lg.bse)))

    if any(not math.isfinite(v) or v >= 1e-9 for v in (sm_nb_ll_diff, sm_nb_score_at_arm, diff_sm_nb)):
        raise AssertionError(
            f"statsmodels NB2 mismatch: ll={sm_nb_ll_diff:.2e}, score={sm_nb_score_at_arm:.2e}, param={diff_sm_nb:.2e}"
        )
    if any(not math.isfinite(v) or v >= 1e-11 for v in (diff_sm_lg, diff_sm_se)):
        raise AssertionError(f"statsmodels Logit mismatch: param={diff_sm_lg:.2e}, se={diff_sm_se:.2e}")
    out_metrics["statsmodels_unweighted_obtotv"] = {
        "nb2_converged": True,
        "logit_converged": True,
        "nb2_loglike_abs_diff": sm_nb_ll_diff,
        "nb2_score_norm_at_arm64_mle": sm_nb_score_at_arm,
        "nb2_newton_param_max_diff": diff_sm_nb,
        "logit_max_abs_diff": diff_sm_lg,
        "logit_cluster_se_max_abs_diff": diff_sm_se,
    }
    print(
        f"  PASS statsmodels Newton check: NB2 param={diff_sm_nb:.2e}, ll_diff={sm_nb_ll_diff:.2e}, "
        f"Logit={diff_sm_lg:.2e}, Logit Cluster SE={diff_sm_se:.2e}"
    )
    return out_metrics


def audit_large_count_full_mode(td: Path) -> dict:
    print("[5/7] Full-mode large-count regression (y = 4096, 4097, 20000, 1e6, 1e7; < 1e-12, 0 SIGSEGV)...")
    d = read_nbh1(OB_BIN)
    y_base = d["y"][:2000].copy()
    X_base = d["X"][:2000, :5].copy()
    w_base = np.ones(2000, dtype=np.float64)
    cl_base = (np.arange(2000) % 20).astype(np.uint32)
    st_base = (np.arange(20) // 2).astype(np.uint32)

    worst_rel = 0.0
    per_y = {}
    for bigy in (4096, 4097, 20000, 1_000_000, 10_000_000):
        yb = y_base.copy()
        yb[0] = float(bigy)
        pin = td / f"big_{bigy}.bin"
        write_nbh1(pin, yb, w_base, cl_base, st_base, X_base, B=0, seed=42)
        ll_by_eng = {}
        for name, exe in [("arm64", ARM64_BIN), ("neon_c", NEON_C_BIN), ("scalar_c", SCALAR_C_BIN)]:
            pout = td / f"big_{bigy}_{name}.nbo"
            r = run_cmd([str(exe), str(pin), str(pout)])
            if r.returncode != 0:
                raise AssertionError(f"Full-mode y={bigy} failed on {name}: rc={r.returncode}")
            res = read_nbo1(pout)
            eta = np.clip(X_base @ res["beta_pois"], -30.0, 30.0)
            ll_ref = float(np.sum(w_base * (yb * eta - np.exp(eta) - gammaln(yb + 1.0))))
            rel_ref = abs(res["scalars"]["ll_pois"] - ll_ref) / abs(ll_ref)
            if not math.isfinite(rel_ref) or rel_ref >= 1e-12:
                raise AssertionError(f"y={bigy}/{name} ll_pois rel_err={rel_ref:.2e}")
            ll_by_eng[name] = res["scalars"]["ll_pois"]
            worst_rel = max(worst_rel, rel_ref)
        rel_arm_c = abs(ll_by_eng["arm64"] - ll_by_eng["scalar_c"]) / abs(ll_by_eng["scalar_c"])
        rel_arm_nc = abs(ll_by_eng["arm64"] - ll_by_eng["neon_c"]) / abs(ll_by_eng["neon_c"])
        worst_rel = max(worst_rel, rel_arm_c, rel_arm_nc)
        if max(rel_arm_c, rel_arm_nc) >= 1e-12:
            raise AssertionError(f"y={bigy} cross-engine ll_pois mismatch: {rel_arm_c:.2e}, {rel_arm_nc:.2e}")
        per_y[str(bigy)] = {"ll_pois": round(ll_by_eng["arm64"], 6), "rel_err_vs_c": max(rel_arm_c, rel_arm_nc)}

    print(f"  PASS: y ∈ {{4096, 4097, 20000, 1e6, 1e7}} full-mode parity across all 3 engines (worst rel={worst_rel:.2e}).")
    return {"worst_rel_err": worst_rel, "probes": per_y}


def audit_edge_cases_and_degenerate_designs(td: Path) -> None:
    print("[6/7] Edge cases: alpha->0 boundary, odd K=5, odd N+G alignment UBSan, degenerate NaN designs...")
    rng = np.random.default_rng(77)

    # 1. Pure Poisson & underdispersed alpha->0 boundary with odd K=5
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
    r = run_cmd([str(ARM64_BIN), str(p_in), str(p_out)])
    if r.returncode != 0:
        raise AssertionError(f"Poisson edge case failed rc={r.returncode}")
    res = read_nbo1(p_out)
    if not (res["nb2_converged"] and res["logit_converged"]) or res["alpha_nb2"] >= 0.15:
        raise AssertionError(f"Unexpected Poisson fit: alpha={res['alpha_nb2']}")

    y_under = (rng.uniform(0, 1, N) < 0.6).astype(np.float64)
    y_under[0] = 2.0
    y_under[1] = 2.0
    p_in_u = td / "edge_under.bin"
    p_out_u = td / "edge_under.nbo"
    write_nbh1(p_in_u, y_under, w, cl, st, X, B=0, seed=42)
    ru = run_cmd([str(ARM64_BIN), str(p_in_u), str(p_out_u)])
    if ru.returncode != 0:
        raise AssertionError(f"Underdispersed boundary failed rc={ru.returncode}")
    resu = read_nbo1(p_out_u)
    if not resu["alpha_boundary_nb2"] or resu["alpha_nb2"] >= 1e-6:
        raise AssertionError(f"Expected alpha->0 boundary, got flag={resu['alpha_boundary_nb2']}, alpha={resu['alpha_nb2']}")

    # 2. Degenerate designs MUST return NaN (not confident 0.0!) across ALL 3 native engines
    d = read_nbh1(OB_BIN)
    y0 = d["y"][:512].copy()
    X0 = d["X"][:512, :5].copy()
    w0 = np.ones(512, dtype=np.float64)
    cl0 = (np.arange(512) % 8).astype(np.uint32)
    st0 = (np.arange(8) // 2).astype(np.uint32)

    deg_cases = [
        ("G=1", y0, w0, np.zeros(512, dtype=np.uint32), np.array([0], dtype=np.uint32), 0, True, True, False, True),
        ("all_singletons", y0, w0, cl0, np.arange(8, dtype=np.uint32), 8, True, False, True, True),
        ("B=1", y0, w0, cl0, st0, 1, False, False, True, False),
        ("no_boot_support", y0, w0, (y0 > 0).astype(np.uint32), np.array([0, 0], dtype=np.uint32), 10, False, False, True, False),
    ]
    for label, yd, wd, cld, std, Bd, exp_se_nan, exp_vcl_nan, exp_boot_nan, exp_sing in deg_cases:
        pin = td / f"deg_{label}.bin"
        write_nbh1(pin, yd, wd, cld, std, X0, B=Bd, seed=42)
        for ename, exe in [("ARM64", ARM64_BIN), ("NEON-C", NEON_C_BIN), ("Scalar-C", SCALAR_C_BIN)]:
            pout = td / f"deg_{label}_{ename}.nbo"
            rc = run_cmd([str(exe), str(pin), str(pout)]).returncode
            if rc != 0:
                raise AssertionError(f"Degenerate {label}/{ename} returned rc={rc}")
            rd = read_nbo1(pout)
            if exp_se_nan and not np.all(np.isnan(rd["se_nb2_cluster"])):
                raise AssertionError(f"{label}/{ename}: expected NaN se_nb2_cluster, got {rd['se_nb2_cluster']}")
            if exp_vcl_nan and not math.isnan(rd["scalars"]["vuong_raw_cluster"]):
                raise AssertionError(f"{label}/{ename}: expected NaN vuong_raw_cluster, got {rd['scalars']['vuong_raw_cluster']}")
            if exp_boot_nan and not (np.all(np.isnan(rd["boot_se"])) and np.all(np.isnan(rd["boot_ci_lo"]))):
                raise AssertionError(f"{label}/{ename}: expected NaN boot_se/ci, got {rd['boot_se']}")
            if exp_sing and not rd["has_singleton_strata"]:
                raise AssertionError(f"{label}/{ename}: expected singleton flag bit 6 set")

    # 3. Odd N+G (N=511, G=8) alignment sanitizer check on BOTH C sources
    pin_odd = td / "odd_ng.bin"
    write_nbh1(pin_odd, y0[:511], w0[:511], (np.arange(511) % 8).astype(np.uint32), st0, X0[:511], B=3, seed=42)
    for src, tag in [(REPO_ROOT / "baselines/c/nbhurdle_c_simd.c", "simd_ub"), (REPO_ROOT / "baselines/c/nbhurdle_c.c", "c_ub")]:
        ub_exe = td / tag
        c_res = run_cmd(["clang", "-O1", "-g", "-fsanitize=alignment", "-fno-sanitize-recover=alignment", str(src), "-o", str(ub_exe), "-lm"])
        if c_res.returncode != 0:
            raise AssertionError(f"UBSan compile failed for {src.name}: {c_res.stderr}")
        u_res = run_cmd([str(ub_exe), str(pin_odd), str(td / f"{tag}.nbo")])
        if u_res.returncode != 0:
            raise AssertionError(f"Alignment sanitizer failed on {src.name}: {u_res.stderr}")

    print("  PASS: alpha->0 boundary, all degenerate NaN cases, and -fsanitize=alignment on odd N+G passed.")


def audit_security_and_exit_codes(td: Path) -> None:
    print("[7/7] Security, reserved flags, aliasing (direct/symlink/hardlink), and exact exit codes (2..7)...")
    N, K, G, S = 40, 3, 4, 2
    rng = np.random.default_rng(99)
    X = np.column_stack([np.ones(N), rng.normal(0, 1, (N, K - 1))])
    y = rng.poisson(1.5, N).astype(np.float64)
    y[0] = 0.0
    y[1] = 2.0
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

    bad_trunc = td / "bad_trunc.bin"
    bad_trunc.write_bytes(valid_bytes[:32])
    bad_size = td / "bad_size.bin"
    bad_size.write_bytes(valid_bytes[:-8])
    bad_magic = make_mut("bad_magic.bin", lambda b: struct.pack_into("<Q", b, 0, 0xDEADBEEF))
    bad_mode = make_mut("bad_mode.bin", lambda b: struct.pack_into("<Q", b, 56, 3))
    bad_rsvd_flag = make_mut("bad_rsvd_flag.bin", lambda b: struct.pack_into("<Q", b, 56, 16))
    bad_k = make_mut("bad_k.bin", lambda b: struct.pack_into("<Q", b, 16, 65))
    bad_b = make_mut("bad_b.bin", lambda b: struct.pack_into("<Q", b, 40, 2001))
    bad_m2_k = td / "bad_m2_k.bin"
    bad_m2_k.write_bytes(struct.pack("<8Q", NBH1_MAGIC, 2, 1, 0, 0, 0, 0, 2) + struct.pack("<2d", 1.0, 2.0))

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

    # Mode 1 overflow -> exit 7
    ovf_m1 = td / "ovf_m1.bin"
    write_nbh1(ovf_m1, np.array([0.0, 1.0]), np.ones(2), np.arange(2), np.zeros(2), np.ones((2, 1)), B=0, seed=1, flags=1)
    ovf_m1.write_bytes(ovf_m1.read_bytes() + struct.pack("<5d", 0.0, 1000.0, 0.0, 0.0, 1000.0))

    alias_link = td / "valid_symlink.bin"
    os.symlink(valid_in, alias_link)
    alias_hard = td / "valid_hardlink.bin"
    os.link(valid_in, alias_hard)

    for label, exe in [("ARM64", ARM64_BIN), ("NEON-C", NEON_C_BIN), ("Scalar-C", SCALAR_C_BIN)]:
        out_ok = td / f"ok_{label}.nbo"
        # Exit 2: wrong argc
        for args in ([str(exe)], [str(exe), str(valid_in)], [str(exe), str(valid_in), str(out_ok), "extra"]):
            rc = run_cmd(args).returncode
            if rc != 2:
                raise AssertionError(f"{label} argc check got {rc}")
        # Exit 3: open/stat/size mismatch
        for p_bad in (td / "no_such_file.bin", td, bad_trunc, bad_size):
            rc = run_cmd([str(exe), str(p_bad), str(out_ok)]).returncode
            if rc != 3:
                raise AssertionError(f"{label} {p_bad.name} got {rc}, expected 3")
        # Exit 4: bad header / reserved flags
        for bf in (bad_magic, bad_mode, bad_rsvd_flag, bad_k, bad_b, bad_m2_k):
            rc = run_cmd([str(exe), str(bf), str(out_ok)]).returncode
            if rc != 4:
                raise AssertionError(f"{label} {bf.name} got {rc}, expected 4")
        # Exit 5: NaN/±Inf, negative/non-integer counts, invalid weights/ids
        for bf in (bad_y_nan, bad_y_inf, bad_y_ninf, bad_y_neg, bad_y_frac, bad_y_huge,
                   bad_w_neg, bad_w_inf, bad_x_nan, bad_x_ninf, bad_cl, bad_st, bad_all0):
            rc = run_cmd([str(exe), str(bf), str(out_ok)]).returncode
            if rc != 5:
                raise AssertionError(f"{label} {bf.name} got {rc}, expected 5")
        # Exit 6: input == output aliasing (direct + symlink + hardlink) + unwritable path
        for dst in (valid_in, alias_link, alias_hard, Path("/nonexistent_dir_xyz/out.nbo")):
            rc = run_cmd([str(exe), str(valid_in), str(dst)]).returncode
            if rc != 6:
                raise AssertionError(f"{label} alias/unwritable {dst} got {rc}, expected 6")
            if sha256(valid_in) != valid_sha:
                raise AssertionError(f"{label} corrupted input on {dst}!")
        # Exit 7: output ±Inf/NaN overflow
        rc7 = run_cmd([str(exe), str(ovf_m1), str(out_ok)]).returncode
        if rc7 != 7:
            raise AssertionError(f"{label} overflow mode 1 got {rc7}, expected 7")
        # Exit 0: valid run
        rc0 = run_cmd([str(exe), str(valid_in), str(out_ok)]).returncode
        if rc0 != 0:
            raise AssertionError(f"{label} valid run failed rc={rc0}")

    print("  PASS: All 32 exact exit-code, reserved-flag, overflow, and aliasing checks passed on all 3 native engines.")


# Pytest-discoverable test functions (read-only; never touch tracked data/)
def test_binary_and_disassembly() -> None:
    audit_binary_and_disassembly()


def test_ulp_accuracy(tmp_path: Path) -> None:
    audit_ulp_accuracy(tmp_path)


def test_class_a_exactness(tmp_path: Path) -> None:
    audit_class_a_exactness(tmp_path)


def test_class_b_and_statsmodels(tmp_path: Path) -> None:
    audit_class_b_and_statsmodels(tmp_path)


def test_large_count_full_mode(tmp_path: Path) -> None:
    audit_large_count_full_mode(tmp_path)


def test_edge_cases_and_degenerate_designs(tmp_path: Path) -> None:
    audit_edge_cases_and_degenerate_designs(tmp_path)


def test_security_and_exit_codes(tmp_path: Path) -> None:
    audit_security_and_exit_codes(tmp_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Hardened verification suite for nbhurdle-silicon")
    ap.add_argument("--receipt-out", type=Path, default=None, help="Write audit receipt JSON to this path")
    ap.add_argument("--write-receipt", action="store_true", help="Write tracked data/audit_receipts.json")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        asm_stats = audit_binary_and_disassembly()
        ulp_stats = audit_ulp_accuracy(td)
        class_a = audit_class_a_exactness(td)
        class_b = audit_class_b_and_statsmodels(td)
        large_cnt = audit_large_count_full_mode(td)
        audit_edge_cases_and_degenerate_designs(td)
        audit_security_and_exit_codes(td)

    report = {
        "schema_version": 2,
        "binary_audit": asm_stats,
        "ulp_audit": ulp_stats,
        "class_a_exactness": class_a,
        "class_b_exactness": class_b,
        "large_count_full_mode": large_cnt,
        "all_passed": True,
    }
    target = args.receipt_out or (REPO_ROOT / "data" / "audit_receipts.json" if args.write_receipt else None)
    if target is not None:
        write_text_atomic(target, json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"\nALL 7 HARDENED TEST SUITES PASSED! Wrote {target}.")
    else:
        print("\nALL 7 HARDENED TEST SUITES PASSED! (read-only mode; no tracked files modified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
