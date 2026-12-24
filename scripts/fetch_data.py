#!/usr/bin/env python3
"""Fetch, build, and verify real AHRQ MEPS 2024 Full-Year Consolidated PUF (HC-256).

Default mode is read-only `--verify`, which enforces exact file membership and
SHA-256 digests against `data/manifest.json`. Use `--refresh` (mutually
exclusive with `--verify`) to download from AHRQ, rebuild binary datasets,
and write `data/manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.json"

MEPS_URL = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dta.zip"
RAW_ZIP_REL = "data/raw/h256dta.zip"
OBTOTV_BIN_REL = "data/processed/meps24_obtotv.bin"
ERTOT_BIN_REL = "data/processed/meps24_ertot.bin"
META_JSON_REL = "data/processed/meps24_meta.json"

FEATURE_NAMES = [
    "intercept",
    "public_only",
    "uninsured",
    "age_10",
    "age_10_sq",
    "female",
    "poor_near_poor",
    "low_mid_inc",
    "health_good",
    "health_fair_poor",
    "chronic_dx",
    "region_south",
]

NBH1_MAGIC = 0x000000013148424E
DEFAULT_B = 500
DEFAULT_SEED = 20261224


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_nbh1(
    path: Path,
    y: np.ndarray,
    w: np.ndarray,
    cluster_id: np.ndarray,
    stratum_of_cluster: np.ndarray,
    X_rowmajor: np.ndarray,
    B: int = DEFAULT_B,
    seed: int = DEFAULT_SEED,
    flags: int = 0,
) -> None:
    y = np.ascontiguousarray(y, dtype="<f8")
    w = np.ascontiguousarray(w, dtype="<f8")
    cluster_id = np.ascontiguousarray(cluster_id, dtype="<u4")
    stratum_of_cluster = np.ascontiguousarray(stratum_of_cluster, dtype="<u4")
    X_col = np.ascontiguousarray(X_rowmajor.T, dtype="<f8")  # K x N column-major

    N = int(y.shape[0])
    K = int(X_col.shape[0])
    G = int(stratum_of_cluster.shape[0])
    S = int(stratum_of_cluster.max()) + 1

    assert X_col.shape == (K, N)
    assert w.shape == (N,)
    assert cluster_id.shape == (N,)
    assert np.all(np.isfinite(y)) and np.all(y >= 0) and np.all(np.floor(y) == y)
    assert np.all(np.isfinite(w)) and np.all(w >= 0) and w.sum() > 0
    assert np.all(np.isfinite(X_col))
    assert int(cluster_id.max()) < G

    header = struct.pack(
        "<8Q",
        NBH1_MAGIC,
        N,
        K,
        G,
        S,
        int(B),
        int(seed),
        int(flags),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(y.tobytes())
        f.write(w.tobytes())
        f.write(cluster_id.tobytes())
        f.write(stratum_of_cluster.tobytes())
        f.write(X_col.tobytes())


def build_datasets_from_zip(raw_zip: Path) -> dict:
    with zipfile.ZipFile(raw_zip, "r") as zf, zf.open("h256.dta") as f:
        df = pd.read_stata(f, convert_categoricals=False)

    raw_rows = int(len(df))
    # Complete-case adult analytic sample (age >= 18, positive survey weight,
    # valid perceived health status and Census region)
    mask = (
        (df["AGE24X"] >= 18)
        & (df["PERWT24F"] > 0)
        & (df["RTHLTH53"] >= 1)
        & (df["REGION24"] >= 1)
        & (df["OBTOTV24"] >= 0)
        & (df["ERTOT24"] >= 0)
    )
    sub = df.loc[mask].copy().reset_index(drop=True)
    N = int(len(sub))

    # Build normalized survey weights (mean = 1.0, sum = N)
    raw_w = sub["PERWT24F"].to_numpy(dtype=np.float64)
    w = raw_w / np.mean(raw_w)

    # Deterministic stratum (0..S-1) and PSU cluster (0..G-1) mapping
    strata_vals = np.sort(sub["VARSTR"].unique())
    stratum_map = {int(v): i for i, v in enumerate(strata_vals)}

    psu_keys = list(zip(sub["VARSTR"].astype(int), sub["VARPSU"].astype(int)))
    unique_psus = sorted(set(psu_keys))
    psu_map = {k: i for i, k in enumerate(unique_psus)}

    cluster_id = np.array([psu_map[k] for k in psu_keys], dtype=np.uint32)
    stratum_of_cluster = np.array(
        [stratum_map[k[0]] for k in unique_psus], dtype=np.uint32
    )
    G = len(unique_psus)
    S = len(strata_vals)

    # Design matrix (N x 12)
    age10 = (sub["AGE24X"].to_numpy(dtype=np.float64) - 50.0) / 10.0
    X = np.column_stack(
        [
            np.ones(N, dtype=np.float64),
            (sub["INSCOV24"].to_numpy() == 2).astype(np.float64),
            (sub["INSCOV24"].to_numpy() == 3).astype(np.float64),
            age10,
            age10 * age10,
            (sub["SEX"].to_numpy() == 2).astype(np.float64),
            (sub["POVCAT24"].to_numpy() <= 2).astype(np.float64),
            (sub["POVCAT24"].isin([3, 4]).to_numpy()).astype(np.float64),
            (sub["RTHLTH53"].to_numpy() == 3).astype(np.float64),
            (sub["RTHLTH53"].to_numpy() >= 4).astype(np.float64),
            (
                (sub["HIBPDX"].to_numpy() == 1)
                | (sub["DIABDX_M18"].to_numpy() == 1)
                | (sub["ASTHDX"].to_numpy() == 1)
            ).astype(np.float64),
            (sub["REGION24"].to_numpy() == 3).astype(np.float64),
        ]
    )

    y_ob = sub["OBTOTV24"].to_numpy(dtype=np.float64)
    y_er = sub["ERTOT24"].to_numpy(dtype=np.float64)

    write_nbh1(
        REPO_ROOT / OBTOTV_BIN_REL,
        y_ob,
        w,
        cluster_id,
        stratum_of_cluster,
        X,
        B=DEFAULT_B,
        seed=DEFAULT_SEED,
        flags=0,
    )
    write_nbh1(
        REPO_ROOT / ERTOT_BIN_REL,
        y_er,
        w,
        cluster_id,
        stratum_of_cluster,
        X,
        B=DEFAULT_B,
        seed=DEFAULT_SEED,
        flags=0,
    )

    def summarize_count(arr: np.ndarray) -> dict:
        wmean = float(np.sum(w * arr) / np.sum(w))
        wvar = float(np.sum(w * (arr - wmean) ** 2) / np.sum(w))
        return {
            "n_zero": int(np.sum(arr == 0)),
            "pct_zero": round(float(np.mean(arr == 0) * 100.0), 4),
            "pct_zero_weighted": round(
                float(np.sum(w[arr == 0]) / np.sum(w) * 100.0), 4
            ),
            "mean_unweighted": round(float(np.mean(arr)), 6),
            "var_unweighted": round(float(np.var(arr, ddof=1)), 6),
            "mean_weighted": round(wmean, 6),
            "var_weighted": round(wvar, 6),
            "dispersion_ratio_weighted": round(wvar / wmean, 4),
            "max": int(np.max(arr)),
        }

    meta = {
        "source": "AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated Data File (HC-256)",
        "source_url": MEPS_URL,
        "puf_number": "HC-256",
        "survey_year": 2024,
        "raw_rows": raw_rows,
        "analytic_n": N,
        "k_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "n_strata": S,
        "n_psus": G,
        "n_households_duid": int(sub["DUID"].nunique()),
        "design_cond_number": round(float(np.linalg.cond(X)), 4),
        "bootstrap_B": DEFAULT_B,
        "bootstrap_seed": DEFAULT_SEED,
        "outcomes": {
            "OBTOTV24": summarize_count(y_ob),
            "ERTOT24": summarize_count(y_er),
        },
        "weighted_covariate_means": {
            name: round(float(np.sum(w * X[:, j]) / np.sum(w)), 6)
            for j, name in enumerate(FEATURE_NAMES)
        },
    }
    meta_path = REPO_ROOT / META_JSON_REL
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def do_refresh() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    raw_zip = REPO_ROOT / RAW_ZIP_REL
    if not raw_zip.exists():
        print(f"Downloading {MEPS_URL} -> {raw_zip} ...")
        req = urllib.request.Request(MEPS_URL, headers={"User-Agent": "nbhurdle-silicon/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, raw_zip.open("wb") as out:
            out.write(resp.read())
    else:
        print(f"Using existing raw archive {raw_zip} (delete to force re-download)")

    meta = build_datasets_from_zip(raw_zip)

    tracked = [RAW_ZIP_REL, OBTOTV_BIN_REL, ERTOT_BIN_REL, META_JSON_REL]
    manifest = {
        "schema_version": 1,
        "source_url": MEPS_URL,
        "puf_number": "HC-256",
        "files": {
            rel: {
                "size_bytes": (REPO_ROOT / rel).stat().st_size,
                "sha256": sha256_file(REPO_ROOT / rel),
            }
            for rel in tracked
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote {MANIFEST_PATH} with {len(tracked)} pinned files.")
    print(f"Analytic sample N={meta['analytic_n']}, K={meta['k_features']}, S={meta['n_strata']}, G={meta['n_psus']}")
    return 0


def do_verify() -> int:
    if not MANIFEST_PATH.exists():
        print(f"ERROR: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = manifest.get("files", {})
    if not expected:
        print("ERROR: manifest contains no files", file=sys.stderr)
        return 1

    # Enforce exact file set under data/raw and data/processed
    actual_rel = set()
    for sub in (RAW_DIR, PROC_DIR):
        if sub.exists():
            for p in sub.rglob("*"):
                if p.is_file():
                    actual_rel.add(p.relative_to(REPO_ROOT).as_posix())

    expected_rel = set(expected.keys())
    extra = sorted(actual_rel - expected_rel)
    missing = sorted(expected_rel - actual_rel)
    if extra:
        print(f"ERROR: unexpected untracked files in data/: {extra}", file=sys.stderr)
        return 1
    if missing:
        print(f"ERROR: missing pinned files: {missing}", file=sys.stderr)
        return 1

    for rel in sorted(expected_rel):
        path = REPO_ROOT / rel
        meta = expected[rel]
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != meta["size_bytes"] or digest != meta["sha256"]:
            print(
                f"ERROR: digest/size mismatch for {rel}: "
                f"got ({size}, {digest}), expected ({meta['size_bytes']}, {meta['sha256']})",
                file=sys.stderr,
            )
            return 1
        print(f"OK  {rel}  ({size:,} B, sha256={digest[:16]}...)")
    print("Manifest verification PASSED (exact file set + SHA-256).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MEPS 2024 HC-256 data manager")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(
        "--verify",
        action="store_true",
        help="Read-only verification of data/ against data/manifest.json (default)",
    )
    grp.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild binary datasets from AHRQ MEPS 2024 HC-256 and update manifest.json",
    )
    args = parser.parse_args()
    if args.refresh:
        return do_refresh()
    return do_verify()


if __name__ == "__main__":
    raise SystemExit(main())
