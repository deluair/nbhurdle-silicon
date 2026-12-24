#!/usr/bin/env python3
"""Generate dark-mode benchmark chart and clean hero banner strictly from verified JSON receipts.

- assets/nbhurdle_benchmark.png:
  Panel A: Honest non-truncated linear dot-range timing plot (0 ms baseline) across
           ARM64+NEON, Matched NEON-C, Auto-Vec C, and Scalar-C with min-max replicate
           whiskers + explicit Python/SciPy (n=1 warmed, 1-thread BLAS) reference annotation.
  Panel B: Exact discrete average marginal contrasts E[Y|d=1] - E[Y|d=0] (and chain-rule
           Age per decade) with symmetric extensive/intensive margin bars and B=500 Rao-Wu CIs.
- assets/header.jpg:
  Plots the REAL empirical weighted MEPS 2024 OBTOTV24 visit-count distribution directly
  from data/processed/meps24_meta.json (zero synthetic curves).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-nbhurdle")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.fetch_data import load_json_strict

BENCH_JSON = REPO_ROOT / "data" / "benchmark_results.json"
AUDIT_JSON = REPO_ROOT / "data" / "audit_receipts.json"
META_JSON = REPO_ROOT / "data" / "processed" / "meps24_meta.json"
CHART_PNG = REPO_ROOT / "assets" / "nbhurdle_benchmark.png"
HEADER_JPG = REPO_ROOT / "assets" / "header.jpg"


def make_benchmark_chart(bench: dict, audit: dict, meta: dict) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B0F17",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#E2E8F0",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "text.color": "#F8FAFC",
            "grid.color": "#1E293B",
            "font.family": "DejaVu Sans",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.4), dpi=180)
    fig.patch.set_facecolor("#0B0F17")

    ob = bench["datasets"]["OBTOTV24"]
    er = bench["datasets"]["ERTOT24"]
    size_kib = audit["binary_audit"]["binary_bytes"] / 1024.0
    n_reps = ob["timings"]["arm64_neon"]["kernel"]["reps"]

    # Panel A: Honest non-truncated linear axis (0 ms baseline) with median dots + min-max whiskers
    eng_specs = [
        ("scalar_c", "Scalar-C\n(-O3 -fno-vec)", "#64748B", "#475569"),
        ("autovec_c", "Auto-Vec C\n(-O3 -mcpu=native)", "#3B82F6", "#2563EB"),
        ("neon_c", "Matched NEON-C\n(4x4 Gram, 4-wide SIMD)", "#06B6D4", "#0891B2"),
        ("arm64_neon", f"ARM64+NEON\n(Raw Mach-O, {size_kib:.1f} KiB)", "#10B981", "#34D399"),
    ]

    y = np.arange(len(eng_specs))
    offset = 0.16
    ob_meds, er_meds = [], []
    max_x = 0.0

    for idx, (key, _lbl, c_ob, c_er) in enumerate(eng_specs):
        to = ob["timings"][key]["kernel"]
        te = er["timings"][key]["kernel"]
        ob_meds.append(to["median_ms"])
        er_meds.append(te["median_ms"])
        max_x = max(max_x, to["max_ms"], te["max_ms"])

        # Horizontal thin stem from 0 + min-max whisker + median dot
        ax1.hlines(idx - offset, 0.0, to["median_ms"], color=c_ob, linewidth=2.6, alpha=0.55, zorder=2)
        ax1.hlines(idx + offset, 0.0, te["median_ms"], color=c_er, linewidth=2.6, alpha=0.45, linestyle="--", zorder=2)
        ax1.errorbar(
            to["median_ms"], idx - offset,
            xerr=[[to["median_ms"] - to["min_ms"]], [to["max_ms"] - to["median_ms"]]],
            fmt="o", color=c_ob, ecolor=c_ob, elinewidth=2.0, capsize=4, markersize=7.5,
            label="Office Visits (OBTOTV24)" if idx == 3 else None, zorder=4,
        )
        ax1.errorbar(
            te["median_ms"], idx + offset,
            xerr=[[te["median_ms"] - te["min_ms"]], [te["max_ms"] - te["median_ms"]]],
            fmt="s", color=c_er, ecolor=c_er, elinewidth=2.0, capsize=4, markersize=6.8,
            label="ER Visits (ERTOT24)" if idx == 3 else None, zorder=4,
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _, _ in eng_specs], fontsize=9.3, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, max_x * 1.48)
    ax1.set_xlabel(f"Kernel Compute Time (ms, linear scale from 0 — median & min-max of {n_reps} interleaved reps)", fontsize=9.5, fontweight="bold")
    ax1.set_title(
        f"Native Engine Timing Parity: Full MLE + B={meta['bootstrap_B']} Rao-Wu Bootstrap\n"
        f"({bench['environment']['cpu']}, N={meta['analytic_n']:,} adults, K={meta['k_features']}, {meta['n_psus']} PSUs)",
        fontsize=10.6,
        fontweight="bold",
        pad=12,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.6)

    for idx, (key, _lbl, _c_ob, _c_er) in enumerate(eng_specs):
        vo = ob_meds[idx]
        ve = er_meds[idx]
        if key == "arm64_neon":
            sp_nc_o = ob["timings"]["neon_c"]["kernel"]["median_ms"] / vo
            sp_av_o = ob["timings"]["autovec_c"]["kernel"]["median_ms"] / vo
            sp_nc_e = er["timings"]["neon_c"]["kernel"]["median_ms"] / ve
            sp_av_e = er["timings"]["autovec_c"]["kernel"]["median_ms"] / ve
            txt_o = f" {vo:,.0f} ms ({sp_nc_o:.2f}x NEON-C, {sp_av_o:.2f}x Auto-Vec)"
            txt_e = f" {ve:,.0f} ms ({sp_nc_e:.2f}x NEON-C, {sp_av_e:.2f}x Auto-Vec)"
            col, fw = "#34D399", "bold"
        else:
            txt_o = f" {vo:,.0f} ms"
            txt_e = f" {ve:,.0f} ms"
            col, fw = "#E2E8F0", "normal"
        ax1.text(ob["timings"][key]["kernel"]["max_ms"] + max_x * 0.015, idx - offset, txt_o, va="center", fontsize=8.3, color=col, fontweight=fw)
        ax1.text(er["timings"][key]["kernel"]["max_ms"] + max_x * 0.015, idx + offset, txt_e, va="center", fontsize=8.3, color=col, fontweight=fw)

    py_ob = ob["timings"]["python_scipy"]["elapsed_ms"]
    py_er = er["timings"]["python_scipy"]["elapsed_ms"]
    sp_py_o = py_ob / ob["timings"]["arm64_neon"]["kernel"]["median_ms"]
    sp_py_e = py_er / er["timings"]["arm64_neon"]["kernel"]["median_ms"]
    ax1.text(
        0.98, 0.36,
        f"Python/SciPy ref (n=1 warmed, 1-thread BLAS):\n"
        f"OBTOTV24: {py_ob:,.0f} ms ({sp_py_o:.1f}x)\n"
        f"ERTOT24: {py_er:,.0f} ms ({sp_py_e:.1f}x)",
        transform=ax1.transAxes, ha="right", va="center", fontsize=8.0, color="#CBD5E1",
        bbox={"boxstyle": "round,pad=0.40", "facecolor": "#0F172A", "edgecolor": "#334155", "alpha": 0.96},
    )
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.54), frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.3)

    # Panel B: Exact Discrete Contrasts E[Y|d=1] - E[Y|d=0] (+ chain-rule Age/decade) on MEPS 2024 OBTOTV24
    keep_keys = [
        ("health_fair_poor", "Fair / Poor Health (vs Exc/VG)"),
        ("female", "Female (vs Male)"),
        ("chronic_dx", "Recorded Chronic Dx"),
        ("health_good", "Good Health (vs Exc/VG)"),
        ("age_10", "Age (per decade, chain-rule)"),
        ("public_only", "Public Insurance (vs Private)"),
        ("poor_near_poor", "Poor / Near-Poor (vs High Inc)"),
        ("uninsured", "Uninsured (vs Private)"),
    ]
    coef_map = {row["feature"]: row for row in ob["empirical"]["coefficients"]}
    names = [lbl for _, lbl in keep_keys]
    ext_vals = np.array([coef_map[k]["ame_hurdle_ext"] for k, _ in keep_keys])
    int_vals = np.array([coef_map[k]["ame_hurdle_int"] for k, _ in keep_keys])
    tot_vals = np.array([coef_map[k]["ame_hurdle"] for k, _ in keep_keys])
    ci_lo = np.array([coef_map[k]["ame_hurdle_ci95_lo"] for k, _ in keep_keys])
    ci_hi = np.array([coef_map[k]["ame_hurdle_ci95_hi"] for k, _ in keep_keys])

    y2 = np.arange(len(names))
    ax2.axvline(0.0, color="#64748B", linewidth=1.0, zorder=1)
    ax2.barh(y2 - 0.17, ext_vals, height=0.32, color="#38BDF8", label="Extensive Share (Symmetric Δp·m̄)", zorder=2)
    ax2.barh(y2 + 0.17, int_vals, height=0.32, color="#A78BFA", label="Intensive Share (Symmetric Δm·p̄)", zorder=2)
    ax2.errorbar(
        tot_vals, y2,
        xerr=[tot_vals - ci_lo, ci_hi - tot_vals],
        fmt="D", color="#F59E0B", ecolor="#FCD34D", elinewidth=1.6, capsize=3.5, markersize=5.5,
        label=f"Total Contrast + 95% Rao-Wu CI (B={meta['bootstrap_B']})", zorder=4,
    )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(names, fontsize=8.9, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Standardized Discrete Contrast (Office Visits / Year, Associational)", fontsize=9.5, fontweight="bold")
    vuong = ob["empirical"]["scalars"]["vuong_bic_cluster"]
    ax2.set_title(
        f"MEPS 2024 Office Visits (OBTOTV24): Exact Discrete Contrasts\n"
        f"(Hurdle-NB2 vs NB2 Descriptive Cluster-Vuong BIC Z = {vuong:+.2f})",
        fontsize=10.6,
        fontweight="bold",
        pad=12,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.0)

    fig.suptitle(
        "nbhurdle-silicon  ·  Raw Apple Silicon ARM64+NEON Healthcare Count Engine (AHRQ MEPS 2024 HC-256)",
        fontsize=12.8,
        fontweight="bold",
        color="#F8FAFC",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    CHART_PNG.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = CHART_PNG.with_name(f".{CHART_PNG.name}.tmp.{os.getpid()}.png")
    fig.savefig(tmp_png, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    os.replace(tmp_png, CHART_PNG)
    print(f"Wrote {CHART_PNG.relative_to(REPO_ROOT)}")


def make_header_jpg(bench: dict, audit: dict, meta: dict) -> None:
    fig = plt.figure(figsize=(12.8, 4.2), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#090E1A")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    for x in np.linspace(0.4, 12.4, 31):
        ax.plot([x, x], [0.2, 4.0], color="#131C2E", linewidth=0.6, zorder=1)
    for y in np.linspace(0.2, 4.0, 11):
        ax.plot([0.4, 12.4], [y, y], color="#131C2E", linewidth=0.6, zorder=1)

    ax.plot([0.6, 12.2], [3.85, 3.85], color="#10B981", linewidth=2.2, zorder=2)

    # REAL empirical weighted MEPS 2024 OBTOTV24 visit-count histogram (0..16, 17+)
    hist_probs = np.array(meta["outcomes"]["OBTOTV24"]["weighted_hist_0_to_16_and_17plus"], dtype=np.float64)
    xs = np.arange(len(hist_probs))
    ys = hist_probs / hist_probs.max() * 1.92
    bx = 8.95 + xs * 0.186
    colors = ["#F59E0B"] + ["#10B981" if k < 6 else "#06B6D4" for k in xs[1:]]
    ax.bar(bx, ys, width=0.13, bottom=0.92, color=colors, alpha=0.88, zorder=3)
    pct_zero = meta["outcomes"]["OBTOTV24"]["pct_zero_weighted"]
    ax.text(8.90, 0.62, f"Y = 0 ({pct_zero:.1f}%)", fontsize=7.9, color="#F59E0B", fontweight="bold", zorder=4)
    ax.text(10.18, 0.62, f"Y >= 1: ZTNB2 ({100.0 - pct_zero:.1f}%, 17+ bar)", fontsize=7.8, color="#34D399", fontweight="bold", zorder=4)
    ax.text(8.90, 3.08, "Observed Weighted MEPS 2024 OBTOTV24 Counts (0..16, 17+)", fontsize=7.6, color="#94A3B8", zorder=4)

    ax.text(0.60, 3.15, "nbhurdle-silicon", fontsize=30, fontweight="bold", color="#F8FAFC", family="DejaVu Sans", zorder=5)
    ax.text(
        0.60, 2.58,
        "Raw Apple Silicon ARM64+NEON NB2 & Logit-ZTNB2 Hurdle Engine",
        fontsize=13, color="#34D399", fontweight="bold", zorder=5,
    )
    ax.text(
        0.60, 2.05,
        f"Zero-gamma integer count MLE  ·  Stratified Taylor PSU SEs  ·  B={meta['bootstrap_B']} Rao-Wu bootstrap",
        fontsize=10.1, color="#CBD5E1", zorder=5,
    )
    ax.text(
        0.60, 1.58,
        f"Empirical application: AHRQ MEPS 2024 HC-256 (N = {meta['analytic_n']:,} U.S. adults, {meta['n_psus']} PSUs)",
        fontsize=9.6, color="#94A3B8", zorder=5,
    )

    ob_t = bench["datasets"]["OBTOTV24"]["timings"]
    sp_nc = ob_t["neon_c"]["kernel"]["median_ms"] / ob_t["arm64_neon"]["kernel"]["median_ms"]
    sp_av = ob_t["autovec_c"]["kernel"]["median_ms"] / ob_t["arm64_neon"]["kernel"]["median_ms"]
    size_kib = audit["binary_audit"]["binary_bytes"] / 1024.0
    neon_ops = audit["binary_audit"]["total_neon_2d_ops"]
    pills = [
        f"{size_kib:.1f} KiB Mach-O · 0 imports",
        f"{neon_ops} NEON .2d ops",
        f"Office: {sp_nc:.2f}x NEON-C · {sp_av:.2f}x Auto-Vec",
    ]
    px = 0.60
    for txt in pills:
        w = len(txt) * 0.075 + 0.24
        ax.add_patch(
            plt.Rectangle((px, 0.72), w, 0.42, facecolor="#111827", edgecolor="#334155", linewidth=1.0, zorder=4)
        )
        ax.text(px + w / 2, 0.93, txt, ha="center", va="center", fontsize=8.0, color="#E2E8F0", fontweight="bold", zorder=5)
        px += w + 0.14

    tmp_png = HEADER_JPG.with_name(f".{HEADER_JPG.name}.tmp.{os.getpid()}.png")
    tmp_jpg = HEADER_JPG.with_name(f".{HEADER_JPG.name}.tmp.{os.getpid()}.jpg")
    fig.savefig(tmp_png, dpi=150, facecolor="#090E1A")
    plt.close(fig)
    Image.open(tmp_png).convert("RGB").save(tmp_jpg, quality=94, optimize=True)
    tmp_png.unlink()
    os.replace(tmp_jpg, HEADER_JPG)
    print(f"Wrote {HEADER_JPG.relative_to(REPO_ROOT)}")


def main() -> int:
    bench = load_json_strict(BENCH_JSON)
    audit = load_json_strict(AUDIT_JSON)
    meta = load_json_strict(META_JSON)
    make_benchmark_chart(bench, audit, meta)
    make_header_jpg(bench, audit, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
