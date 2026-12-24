#!/usr/bin/env python3
"""Interleaved multi-rep benchmark & empirical results receipt generator.

Records:
- Live CNTFRQ_EL0 per binary and overflow-safe integer nanosecond conversion
- Both kernel CNTVCT_EL0 compute time and full end-to-end wall-clock process time
- SHA-256 digests of all 3 compiled binaries and both MEPS 2024 binary datasets
- Full empirical NB2 vs Hurdle-NB2 estimates, cluster SEs, AMEs, and B=500 bootstrap CIs
"""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from baselines.python.nbhurdle_oracle import read_nbh1, read_nbo1, run_oracle
from scripts.fetch_data import FEATURE_NAMES

ARM64_BIN = REPO_ROOT / "dist" / "nbhurdle_arm64"
NEON_C_BIN = REPO_ROOT / "baselines" / "c" / "nbhurdle_c_simd"
SCALAR_C_BIN = REPO_ROOT / "baselines" / "c" / "nbhurdle_c"
OB_BIN = REPO_ROOT / "data" / "processed" / "meps24_obtotv.bin"
ER_BIN = REPO_ROOT / "data" / "processed" / "meps24_ertot.bin"
OUT_JSON = REPO_ROOT / "data" / "benchmark_results.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ticks_to_ns_safe(ticks: int, cntfrq_hz: int) -> int:
    """Overflow-safe integer nanosecond conversion (exact in Python big-int)."""
    if cntfrq_hz <= 0:
        return 0
    q, r = divmod(ticks, cntfrq_hz)
    return q * 1_000_000_000 + (r * 1_000_000_000) // cntfrq_hz


def run_binary(exe: Path, inp: Path, out: Path) -> tuple[dict, int]:
    t0 = time.perf_counter_ns()
    proc = subprocess.run([str(exe), str(inp), str(out)], check=True)
    wall_ns = time.perf_counter_ns() - t0
    assert proc.returncode == 0
    res = read_nbo1(out)
    res["kernel_ns_safe"] = ticks_to_ns_safe(res["elapsed_ticks"], res["cntfrq_hz"])
    return res, wall_ns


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

    return {
        "N": res["N"],
        "K": res["K"],
        "B": res["B"],
        "boot_converged": res["boot_converged"],
        "iters": {
            "nb2": res["iters_nb2"],
            "logit": res["iters_logit"],
            "ztnb2": res["iters_ztnb"],
        },
        "alpha_nb2": round(float(res["alpha_nb2"]), 6),
        "ln_alpha_nb2": round(float(res["ln_alpha_nb2"]), 6),
        "se_ln_alpha_nb2_cluster": round(float(res["se_nb2_cluster"][K]), 6),
        "se_ln_alpha_nb2_boot": round(float(b_se[off_nb + K]), 6),
        "alpha_ztnb2": round(float(res["alpha_ztnb"]), 6),
        "ln_alpha_ztnb2": round(float(res["ln_alpha_ztnb"]), 6),
        "se_ln_alpha_ztnb2_cluster": round(float(res["se_ztnb_cluster"][K]), 6),
        "se_ln_alpha_ztnb2_boot": round(float(b_se[off_zt + K]), 6),
        "scalars": {k: round(float(v), 6) for k, v in res["scalars"].items()},
        "coefficients": rows,
    }


def main() -> int:
    reps = 5
    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    macos_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()

    engines = [
        ("arm64_neon", ARM64_BIN),
        ("neon_c", NEON_C_BIN),
        ("scalar_c", SCALAR_C_BIN),
    ]

    datasets = {}
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        for tag, inp in [("OBTOTV24", OB_BIN), ("ERTOT24", ER_BIN)]:
            print(f"\n=== Benchmarking {tag} ({reps} interleaved reps after 1 warmup) ===")
            # Warmup
            for name, exe in engines:
                run_binary(exe, inp, td / f"warm_{tag}_{name}.nbo")

            kernel_ns: dict[str, list[int]] = {n: [] for n, _ in engines}
            wall_ns: dict[str, list[int]] = {n: [] for n, _ in engines}
            cntfrq_by_eng: dict[str, int] = {}
            arm_res_last = None

            for r in range(reps):
                # Rotate starting engine each rep to eliminate thermal/order drift
                order = engines[r % len(engines) :] + engines[: r % len(engines)]
                for name, exe in order:
                    res, wns = run_binary(exe, inp, td / f"rep{r}_{tag}_{name}.nbo")
                    kernel_ns[name].append(res["kernel_ns_safe"])
                    wall_ns[name].append(wns)
                    cntfrq_by_eng[name] = res["cntfrq_hz"]
                    if name == "arm64_neon":
                        arm_res_last = res
                print(
                    f"  rep {r+1}/{reps}: arm64={kernel_ns['arm64_neon'][-1]/1e6:.2f} ms, "
                    f"neon_c={kernel_ns['neon_c'][-1]/1e6:.2f} ms, "
                    f"scalar_c={kernel_ns['scalar_c'][-1]/1e6:.2f} ms"
                )

            # Exact unextrapolated full B=500 Python/NumPy/SciPy baseline
            print(f"  Running exact full B=500 Python/NumPy/SciPy baseline on {tag}...")
            d_py = read_nbh1(inp)
            py_res = run_oracle(d_py, run_statsmodels=False, run_bootstrap=True)
            py_ms = py_res["elapsed_ns"] / 1e6
            print(
                f"  Python/SciPy B=500: {py_ms:.1f} ms "
                f"(boot_ok={py_res['boot']['boot_converged']}/500)"
            )

            arm_med = statistics.median(kernel_ns["arm64_neon"]) / 1e6
            neonc_med = statistics.median(kernel_ns["neon_c"]) / 1e6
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
                    "scalar_c": {
                        "kernel": summarize_ms(kernel_ns["scalar_c"]),
                        "wall": summarize_ms(wall_ns["scalar_c"]),
                    },
                    "python_scipy": {
                        "reps": 1,
                        "median_ms": round(py_ms, 3),
                        "boot_converged": int(py_res["boot"]["boot_converged"]),
                    },
                },
                "speedups_arm64_kernel": {
                    "vs_neon_c": round(neonc_med / arm_med, 3),
                    "vs_scalar_c": round(scalarc_med / arm_med, 3),
                    "vs_python_scipy": round(py_ms / arm_med, 2),
                },
                "empirical": extract_empirical(arm_res_last),
            }
            print(
                f"  SUMMARY {tag}: ARM64={arm_med:.2f} ms | "
                f"{neonc_med/arm_med:.2f}x vs NEON-C ({neonc_med:.2f} ms) | "
                f"{scalarc_med/arm_med:.2f}x vs Scalar-C ({scalarc_med:.2f} ms) | "
                f"{py_ms/arm_med:.1f}x vs Python/SciPy ({py_ms:.1f} ms)"
            )

    payload = {
        "schema_version": 1,
        "environment": {
            "cpu": cpu_brand,
            "ncpu": ncpu,
            "arch": platform.machine(),
            "macos_version": macos_ver,
            "clang_version": clang_ver,
            "python_version": platform.python_version(),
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
            "scalar_c": {
                "path": SCALAR_C_BIN.relative_to(REPO_ROOT).as_posix(),
                "size_bytes": SCALAR_C_BIN.stat().st_size,
                "sha256": sha256_file(SCALAR_C_BIN),
            },
        },
        "datasets": datasets,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nWrote benchmark receipts -> {OUT_JSON.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
