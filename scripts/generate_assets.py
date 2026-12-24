#!/usr/bin/env python3
"""Generate dark-mode benchmark chart and clean hero banner strictly from data/benchmark_results.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-nbhurdle")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "data" / "benchmark_results.json"
AUDIT_JSON = REPO_ROOT / "data" / "audit_receipts.json"
CHART_PNG = REPO_ROOT / "assets" / "nbhurdle_benchmark.png"
HEADER_JPG = REPO_ROOT / "assets" / "header.jpg"


def make_benchmark_chart(bench: dict) -> None:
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=180)
    fig.patch.set_facecolor("#0B0F17")

    # Panel A: Interleaved runtime comparison (log scale) on OBTOTV24 & ERTOT24 (B=500 bootstrap)
    ob = bench["datasets"]["OBTOTV24"]
    er = bench["datasets"]["ERTOT24"]

    labels = [
        "Python / SciPy\n(NumPy + gammaln)",
        "Scalar-C\n(-O3 -fno-vec)",
        "NEON-C\n(-O3 -mcpu=native)",
        "ARM64+NEON\n(Raw Mach-O, 32.4 KiB)",
    ]
    ob_ms = [
        ob["timings"]["python_scipy"]["median_ms"],
        ob["timings"]["scalar_c"]["kernel"]["median_ms"],
        ob["timings"]["neon_c"]["kernel"]["median_ms"],
        ob["timings"]["arm64_neon"]["kernel"]["median_ms"],
    ]
    er_ms = [
        er["timings"]["python_scipy"]["median_ms"],
        er["timings"]["scalar_c"]["kernel"]["median_ms"],
        er["timings"]["neon_c"]["kernel"]["median_ms"],
        er["timings"]["arm64_neon"]["kernel"]["median_ms"],
    ]

    y = np.arange(len(labels))
    h = 0.35
    colors_ob = ["#64748B", "#3B82F6", "#06B6D4", "#10B981"]
    colors_er = ["#475569", "#2563EB", "#0891B2", "#34D399"]

    bars_ob = ax1.barh(y - h / 2, ob_ms, height=h, color=colors_ob, edgecolor="#0B0F17", linewidth=0.8, label="Office Visits (OBTOTV24)")
    bars_er = ax1.barh(y + h / 2, er_ms, height=h, color=colors_er, edgecolor="#0B0F17", linewidth=0.8, alpha=0.88, hatch="///", label="ER Visits (ERTOT24)")

    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Compute Time (ms, log scale — lower is faster)", fontsize=10, fontweight="bold")
    ax1.set_title(
        f"Full NB2 + Hurdle-NB2 MLE + B=500 Rao-Wu Bootstrap\n({bench['environment']['cpu']}, N=14,908 adults, K=12, 264 PSUs)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.set_xlim(right=max(ob_ms + er_ms) * 4.5)

    for idx, (b_ob, b_er) in enumerate(zip(bars_ob, bars_er)):
        v_ob = ob_ms[idx]
        v_er = er_ms[idx]
        if idx == 3:
            sp_c = ob["speedups_arm64_kernel"]["vs_neon_c"]
            sp_py = ob["speedups_arm64_kernel"]["vs_python_scipy"]
            txt_ob = f" {v_ob:,.0f} ms  ({sp_c:.2f}x vs NEON-C, {sp_py:.1f}x vs Py)"
            sp_ce = er["speedups_arm64_kernel"]["vs_neon_c"]
            sp_pe = er["speedups_arm64_kernel"]["vs_python_scipy"]
            txt_er = f" {v_er:,.0f} ms  ({sp_ce:.2f}x vs NEON-C, {sp_pe:.1f}x vs Py)"
            col = "#34D399"
            fw = "bold"
        else:
            txt_ob = f" {v_ob:,.0f} ms"
            txt_er = f" {v_er:,.0f} ms"
            col = "#E2E8F0"
            fw = "normal"
        ax1.text(v_ob * 1.06, b_ob.get_y() + b_ob.get_height() / 2, txt_ob, va="center", fontsize=8.5, color=col, fontweight=fw)
        ax1.text(v_er * 1.06, b_er.get_y() + b_er.get_height() / 2, txt_er, va="center", fontsize=8.5, color=col, fontweight=fw)

    ax1.legend(loc="lower right", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)

    # Panel B: Real MEPS 2024 OBTOTV24 Hurdle-NB2 Extensive vs Intensive AME Decomposition
    keep_keys = [
        ("health_fair_poor", "Fair / Poor Health"),
        ("chronic_dx", "Chronic Condition"),
        ("female", "Female"),
        ("health_good", "Good Health"),
        ("public_only", "Public Insurance Only"),
        ("poor_near_poor", "Poor / Near-Poor"),
        ("uninsured", "Uninsured"),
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
    ax2.barh(y2 - 0.17, ext_vals, height=0.32, color="#38BDF8", label="Extensive Margin (Logit P(Y>0))", zorder=2)
    ax2.barh(y2 + 0.17, int_vals, height=0.32, color="#A78BFA", label="Intensive Margin (ZTNB2 E[Y|Y>0])", zorder=2)
    ax2.errorbar(
        tot_vals,
        y2,
        xerr=[tot_vals - ci_lo, ci_hi - tot_vals],
        fmt="D",
        color="#F59E0B",
        ecolor="#FCD34D",
        elinewidth=1.6,
        capsize=3.5,
        markersize=5.5,
        label="Combined AME + 95% Rao-Wu CI",
        zorder=4,
    )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(names, fontsize=9.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Average Marginal Effect (Office-Based Visits / Year)", fontsize=10, fontweight="bold")
    vuong = ob["empirical"]["scalars"]["vuong_bic_cluster"]
    ax2.set_title(
        f"MEPS 2024 Office Visits (OBTOTV24): Two-Part Margin Split\n(Hurdle-NB2 vs NB2 Cluster-Vuong BIC Z = +{vuong:.2f})",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.6)
    ax2.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.3)

    fig.suptitle(
        "nbhurdle-silicon  ·  Raw Apple Silicon ARM64+NEON Healthcare Count Engine (AHRQ MEPS 2024 HC-256)",
        fontsize=13,
        fontweight="bold",
        color="#F8FAFC",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    CHART_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PNG, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Wrote {CHART_PNG.relative_to(REPO_ROOT)}")


def make_header_jpg(bench: dict, audit: dict) -> None:
    fig = plt.figure(figsize=(12.8, 4.2), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#090E1A")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Subtle geometric silicon grid + NB2/Hurdle count distribution silhouette on right
    for x in np.linspace(0.4, 12.4, 31):
        ax.plot([x, x], [0.2, 4.0], color="#131C2E", linewidth=0.6, zorder=1)
    for y in np.linspace(0.2, 4.0, 11):
        ax.plot([0.4, 12.4], [y, y], color="#131C2E", linewidth=0.6, zorder=1)

    # Accent top bar
    ax.plot([0.6, 12.2], [3.85, 3.85], color="#10B981", linewidth=2.2, zorder=2)

    # Stylized NB2 zero-mass + overdispersed count curve on right panel
    xs = np.arange(0, 18)
    # Real shape: high P(Y=0) mass + heavy right tail
    p0 = 0.256
    ys = np.array([p0] + [0.145 * np.exp(-0.22 * (k - 1)) * (1 + 0.35 * k) for k in xs[1:]])
    ys = ys / ys.max() * 1.95
    bx = 8.75 + xs * 0.195
    colors = ["#F59E0B"] + ["#10B981" if k < 6 else "#06B6D4" for k in xs[1:]]
    ax.bar(bx, ys, width=0.13, bottom=0.85, color=colors, alpha=0.85, zorder=3)
    ax.text(8.72, 0.55, "Part 1: Logit P(Y > 0 | X)", fontsize=8.2, color="#F59E0B", fontweight="bold", zorder=4)
    ax.text(10.65, 0.55, "Part 2: ZTNB2 (Y >= 1)", fontsize=8.2, color="#34D399", fontweight="bold", zorder=4)

    # Left typography (clean, ZERO premature "AUDITED" badge text!)
    ax.text(0.65, 3.15, "nbhurdle-silicon", fontsize=30, fontweight="bold", color="#F8FAFC", family="DejaVu Sans", zorder=5)
    ax.text(
        0.65,
        2.58,
        "Raw Apple Silicon ARM64+NEON NB2 & Logit-ZTNB2 Hurdle Engine",
        fontsize=13,
        color="#34D399",
        fontweight="bold",
        zorder=5,
    )
    ax.text(
        0.65,
        2.05,
        "Zero-gamma integer count MLE  ·  PSU-clustered Liang-Zeger SEs  ·  B=500 Rao-Wu bootstrap",
        fontsize=10.2,
        color="#CBD5E1",
        zorder=5,
    )
    ax.text(
        0.65,
        1.58,
        "Empirical application: AHRQ MEPS 2024 Full-Year Consolidated PUF (HC-256, N = 14,908 U.S. adults)",
        fontsize=9.6,
        color="#94A3B8",
        zorder=5,
    )

    ob_sp = bench["datasets"]["OBTOTV24"]["speedups_arm64_kernel"]
    size_kib = audit["binary_audit"]["binary_bytes"] / 1024.0
    neon_ops = audit["binary_audit"]["total_neon_2d_ops"]
    pills = [
        f"{size_kib:.1f} KiB Mach-O · 0 imports",
        f"{neon_ops} FP64 NEON .2d ops",
        f"{ob_sp['vs_neon_c']:.2f}x NEON-C · {ob_sp['vs_python_scipy']:.1f}x Python",
    ]
    px = 0.65
    for txt in pills:
        w = len(txt) * 0.082 + 0.26
        ax.add_patch(
            plt.Rectangle((px, 0.72), w, 0.42, facecolor="#111827", edgecolor="#334155", linewidth=1.0, zorder=4)
        )
        ax.text(px + w / 2, 0.93, txt, ha="center", va="center", fontsize=8.4, color="#E2E8F0", fontweight="bold", zorder=5)
        px += w + 0.14

    tmp_png = HEADER_JPG.with_suffix(".tmp.png")
    fig.savefig(tmp_png, dpi=150, facecolor="#090E1A")
    plt.close(fig)
    Image.open(tmp_png).convert("RGB").save(HEADER_JPG, quality=94, optimize=True)
    tmp_png.unlink()
    print(f"Wrote {HEADER_JPG.relative_to(REPO_ROOT)}")


def main() -> int:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    make_benchmark_chart(bench)
    make_header_jpg(bench, audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
