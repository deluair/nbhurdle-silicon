#!/usr/bin/env python3
"""Fetch, build, and verify real AHRQ MEPS 2024 Full-Year Consolidated PUF (HC-256).

Default mode is read-only `--verify`, which enforces:
- Strict JSON parsing (rejects duplicate keys recursively and non-finite constants)
- Exact independent 4-path schema, validated schema_version/PUF/source_url
- Regular files only (rejects any symlink inside data/raw or data/processed)
- Exact file membership and SHA-256 + byte-size verification against data/manifest.json

Use `--refresh` (mutually exclusive with `--verify`) to rebuild binary datasets
from AHRQ MEPS 2024 HC-256 and update `data/manifest.json`. Refuses to silently
re-pin a changed upstream ZIP hash unless `--accept-new-hash` is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
REQUIRED_FILES = {RAW_ZIP_REL, OBTOTV_BIN_REL, ERTOT_BIN_REL, META_JSON_REL}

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


def load_json_strict(path: Path) -> dict:
    """Parse JSON rejecting duplicate keys recursively and non-finite constants."""
    def _no_dups(pairs: list[tuple[str, object]]) -> dict:
        obj: dict[str, object] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key {k!r} in {path}")
            obj[k] = v
        return obj

    def _no_nonfinite(tok: str) -> object:
        raise ValueError(f"Disallowed JSON constant {tok!r} in {path}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_no_dups,
        parse_constant=_no_nonfinite,
    )


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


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
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            f.write(header)
            f.write(y.tobytes())
            f.write(w.tobytes())
            f.write(cluster_id.tobytes())
            f.write(stratum_of_cluster.tobytes())
            f.write(X_col.tobytes())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def build_datasets_from_zip(raw_zip: Path) -> dict:
    with zipfile.ZipFile(raw_zip, "r") as zf, zf.open("h256.dta") as f:
        df = pd.read_stata(f, convert_categoricals=False)

    raw_rows = len(df)
    m_age = df["AGE24X"] >= 18
    excl_under_18 = int((~m_age).sum())

    m_wt = m_age & (df["PERWT24F"] > 0)
    excl_nonpos_weight = int((m_age & ~m_wt).sum())

    m_hlth = m_wt & (df["RTHLTH53"] >= 1)
    rth_excl_df = df.loc[m_wt & ~m_hlth]
    excl_rthlth53_reserve = len(rth_excl_df)
    rth_code_counts = {str(int(k)): int(v) for k, v in sorted(rth_excl_df["RTHLTH53"].value_counts().items())}
    rth_excl_wpop = float(rth_excl_df["PERWT24F"].sum())
    rth_excl_er_wmean = float(np.average(rth_excl_df["ERTOT24"], weights=rth_excl_df["PERWT24F"]))

    m_reg = m_hlth & (df["REGION24"] >= 1)
    excl_region24 = int((m_hlth & ~m_reg).sum())

    m_cnt = m_reg & (df["OBTOTV24"] >= 0) & (df["ERTOT24"] >= 0)
    excl_neg_outcome = int((m_reg & ~m_cnt).sum())

    sub = df.loc[m_cnt].copy().reset_index(drop=True)
    N = len(sub)

    # Audit chronic-condition reserve codes explicitly (NEVER silently recoded)
    chronic_any_yes = (
        (sub["HIBPDX"] == 1) | (sub["DIABDX_M18"] == 1) | (sub["ASTHDX"] == 1)
    )
    chronic_any_neg = (
        (sub["HIBPDX"] < 0) | (sub["DIABDX_M18"] < 0) | (sub["ASTHDX"] < 0)
    )
    chronic_reserve_no_yes = chronic_any_neg & ~chronic_any_yes
    chronic_audit = {
        "definition": "any_recorded_yes_in_HIBPDX_DIABDX_M18_ASTHDX",
        "reference_group": "no_recorded_yes_including_82_reserve_code_adults_see_sensitivity",
        "n_any_chronic_reserve": int(chronic_any_neg.sum()),
        "n_chronic_reserve_no_yes": int(chronic_reserve_no_yes.sum()),
        "n_complete_case_chronic": int((~chronic_reserve_no_yes).sum()),
        "by_var_negative_count": {
            "HIBPDX": int((sub["HIBPDX"] < 0).sum()),
            "DIABDX_M18": int((sub["DIABDX_M18"] < 0).sum()),
            "ASTHDX": int((sub["ASTHDX"] < 0).sum()),
        },
    }

    # Build normalized survey weights (mean = 1.0, sum = N)
    raw_w = sub["PERWT24F"].to_numpy(dtype=np.float64)
    w = raw_w / np.mean(raw_w)
    kish_n_eff = float((np.sum(w) ** 2) / np.sum(w * w))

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
            chronic_any_yes.to_numpy().astype(np.float64),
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
        pos_mask = arr > 0
        eq1_mask = arr == 1
        n_pos = int(np.sum(pos_mask))
        n_eq1 = int(np.sum(eq1_mask))
        # Empirical weighted histogram for k = 0..16, plus 17+
        w_sum = float(np.sum(w))
        hist_bins = [
            round(float(np.sum(w[arr == k]) / w_sum), 6) for k in range(17)
        ] + [round(float(np.sum(w[arr >= 17]) / w_sum), 6)]
        return {
            "n_zero": int(np.sum(arr == 0)),
            "n_pos": n_pos,
            "n_eq_1": n_eq1,
            "pct_zero": round(float(np.mean(arr == 0) * 100.0), 4),
            "pct_zero_weighted": round(float(np.sum(w[arr == 0]) / w_sum * 100.0), 4),
            "pct_pos_eq_1_unweighted": round(float(n_eq1 / n_pos * 100.0), 4) if n_pos else 0.0,
            "pct_pos_eq_1_weighted": round(
                float(np.sum(w[eq1_mask]) / np.sum(w[pos_mask]) * 100.0), 4
            ) if n_pos else 0.0,
            "mean_unweighted": round(float(np.mean(arr)), 6),
            "var_unweighted": round(float(np.var(arr, ddof=1)), 6),
            "mean_weighted": round(wmean, 6),
            "var_weighted": round(wvar, 6),
            "dispersion_ratio_weighted": round(wvar / wmean, 4),
            "max": int(np.max(arr)),
            "weighted_hist_0_to_16_and_17plus": hist_bins,
        }

    meta = {
        "source": "AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated Data File (HC-256)",
        "source_url": MEPS_URL,
        "dua_url": "https://meps.ahrq.gov/data_stats/download_data/pufs/h256/h256doc.shtml",
        "puf_number": "HC-256",
        "survey_year": 2024,
        "raw_rows": raw_rows,
        "analytic_n": N,
        "kish_n_eff": round(kish_n_eff, 2),
        "age_top_coded_at": 85,
        "k_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "n_strata": S,
        "n_psus": G,
        "n_dwelling_units_duid": int(sub["DUID"].nunique()),
        "design_cond_number": round(float(np.linalg.cond(X)), 4),
        "bootstrap_B": DEFAULT_B,
        "bootstrap_seed": DEFAULT_SEED,
        "sample_flow": {
            "raw_rows": raw_rows,
            "excl_under_18": excl_under_18,
            "excl_nonpos_weight": excl_nonpos_weight,
            "excl_rthlth53_reserve": excl_rthlth53_reserve,
            "rthlth53_reserve_codes": rth_code_counts,
            "rthlth53_excl_weighted_pop": round(rth_excl_wpop, 2),
            "rthlth53_excl_er_mean_weighted": round(rth_excl_er_wmean, 6),
            "excl_region24": excl_region24,
            "excl_neg_outcome": excl_neg_outcome,
            "analytic_n": N,
        },
        "chronic_reserve_audit": chronic_audit,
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
    write_text_atomic(meta_path, json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


def do_refresh(accept_new_hash: bool = False) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    raw_zip = REPO_ROOT / RAW_ZIP_REL
    old_zip_sha = None
    if MANIFEST_PATH.exists():
        old_m = load_json_strict(MANIFEST_PATH)
        old_zip_sha = old_m.get("files", {}).get(RAW_ZIP_REL, {}).get("sha256")

    if not raw_zip.exists():
        print(f"Downloading {MEPS_URL} -> {raw_zip} ...")
        req = urllib.request.Request(MEPS_URL, headers={"User-Agent": "nbhurdle-silicon/1.0"})
        tmp = raw_zip.with_name(f".{raw_zip.name}.tmp.{os.getpid()}")
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            out.write(resp.read())
        os.replace(tmp, raw_zip)
    else:
        print(f"Using existing raw archive {raw_zip} (delete to force re-download)")

    new_zip_sha = sha256_file(raw_zip)
    if old_zip_sha is not None and new_zip_sha != old_zip_sha and not accept_new_hash:
        print(
            f"ERROR: upstream raw archive SHA-256 changed ({old_zip_sha} -> {new_zip_sha}). "
            "Pass --accept-new-hash to explicitly confirm re-pinning.",
            file=sys.stderr,
        )
        return 1

    meta = build_datasets_from_zip(raw_zip)

    tracked = sorted(REQUIRED_FILES)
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
    write_text_atomic(MANIFEST_PATH, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {MANIFEST_PATH} with {len(tracked)} pinned files.")
    print(
        f"Analytic sample N={meta['analytic_n']}, Kish N_eff={meta['kish_n_eff']}, "
        f"K={meta['k_features']}, S={meta['n_strata']}, G={meta['n_psus']}"
    )
    return 0


def _has_symlink_component(path: Path, stop_at: Path) -> bool:
    cur = path
    while True:
        if cur.is_symlink():
            return True
        if cur == stop_at or cur == cur.parent:
            return False
        cur = cur.parent


def do_verify() -> int:
    if not MANIFEST_PATH.exists() or MANIFEST_PATH.is_symlink():
        print(f"ERROR: missing or symlinked manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        manifest = load_json_strict(MANIFEST_PATH)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: invalid manifest JSON: {exc}", file=sys.stderr)
        return 1

    if manifest.get("schema_version") != 1:
        print(f"ERROR: unexpected schema_version: {manifest.get('schema_version')!r}", file=sys.stderr)
        return 1
    if manifest.get("puf_number") != "HC-256":
        print(f"ERROR: unexpected puf_number: {manifest.get('puf_number')!r}", file=sys.stderr)
        return 1
    if manifest.get("source_url") != MEPS_URL:
        print(f"ERROR: unexpected source_url: {manifest.get('source_url')!r}", file=sys.stderr)
        return 1

    expected = manifest.get("files")
    if not isinstance(expected, dict) or set(expected.keys()) != REQUIRED_FILES:
        print(
            f"ERROR: manifest files set {set(expected.keys()) if isinstance(expected, dict) else expected!r} "
            f"does not match required {sorted(REQUIRED_FILES)}",
            file=sys.stderr,
        )
        return 1

    # Enforce exact regular-file set under data/raw and data/processed (reject ALL symlinks!)
    actual_rel = set()
    for sub in (RAW_DIR, PROC_DIR):
        if _has_symlink_component(sub, REPO_ROOT):
            print(f"ERROR: symlink directory not allowed: {sub}", file=sys.stderr)
            return 1
        if sub.exists():
            for p in sub.rglob("*"):
                if p.is_symlink():
                    print(f"ERROR: symlink not allowed under data/: {p}", file=sys.stderr)
                    return 1
                if p.is_file():
                    actual_rel.add(p.relative_to(REPO_ROOT).as_posix())

    extra = sorted(actual_rel - REQUIRED_FILES)
    missing = sorted(REQUIRED_FILES - actual_rel)
    if extra:
        print(f"ERROR: unexpected untracked files in data/: {extra}", file=sys.stderr)
        return 1
    if missing:
        print(f"ERROR: missing pinned files: {missing}", file=sys.stderr)
        return 1

    for rel in sorted(REQUIRED_FILES):
        path = REPO_ROOT / rel
        if _has_symlink_component(path, REPO_ROOT) or not path.is_file():
            print(f"ERROR: {rel} is not a regular non-symlinked file", file=sys.stderr)
            return 1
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
    print("Manifest verification PASSED (strict JSON + exact 4-file schema + non-symlink + SHA-256).")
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
    parser.add_argument(
        "--accept-new-hash",
        action="store_true",
        help="Explicitly allow re-pinning if upstream raw ZIP SHA-256 changed",
    )
    args = parser.parse_args()
    if args.refresh:
        return do_refresh(accept_new_hash=args.accept_new_hash)
    return do_verify()


if __name__ == "__main__":
    raise SystemExit(main())
