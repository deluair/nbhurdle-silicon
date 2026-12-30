#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
# Strictly NON-MUTATING end-to-end release verification script for deluair/nbhurdle-silicon.
# Writes all temporary build/test artifacts into an ephemeral /tmp directory and cleans up on exit.
# Never modifies tracked dist/, data/, assets/, or README.md.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TMP_DIR="$(mktemp -d /tmp/nbhurdle_verify.XXXXXX)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== [1/8] Verify pinned MEPS 2024 data manifest (strict JSON + non-symlink + SHA-256) ==="
python3 scripts/fetch_data.py --verify

echo "=== [2/8] Verify shipped ARM64 binary reproducibility, size, codesign, and 0 imported symbols ==="
test -f dist/nbhurdle_arm64
BIN_SIZE="$(stat -f%z dist/nbhurdle_arm64)"
if [ "$BIN_SIZE" -eq 0 ] || [ "$BIN_SIZE" -gt 65536 ]; then
    echo "ERROR: dist/nbhurdle_arm64 invalid size: $BIN_SIZE B (must be 1..65,536 B)" >&2
    exit 1
fi
codesign -vvv dist/nbhurdle_arm64
NM_OUT="$(nm -u dist/nbhurdle_arm64)"
if [ -n "$NM_OUT" ]; then
    echo "ERROR: non-empty nm -u imports: $NM_OUT" >&2
    exit 1
fi
python3 - "$TMP_DIR/nbhurdle_arm64" <<'PY'
import hashlib, sys
from pathlib import Path
from src.build_arm64 import build

rebuilt = Path(sys.argv[1])
build(rebuilt)
shipped = Path("dist/nbhurdle_arm64")
h_ship = hashlib.sha256(shipped.read_bytes()).hexdigest()
h_reb = hashlib.sha256(rebuilt.read_bytes()).hexdigest()
if h_ship != h_reb:
    raise SystemExit(f"ERROR: shipped dist/nbhurdle_arm64 SHA-256 ({h_ship}) != rebuilt ({h_reb})")
print(f"OK  Reproducible ARM64 Mach-O byte-identical: sha256={h_ship[:16]}... ({shipped.stat().st_size:,} B)")
PY

echo "=== [3/8] Compile C baselines into ephemeral scratch directory ==="
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra \
    -o "$TMP_DIR/nbhurdle_c" baselines/c/nbhurdle_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra \
    -o "$TMP_DIR/nbhurdle_c_autovec" baselines/c/nbhurdle_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra \
    -o "$TMP_DIR/nbhurdle_c_simd" baselines/c/nbhurdle_c_simd.c -lm

echo "=== [4/8] Run 7-gate hardened verification suite (read-only; receipt -> /tmp) ==="
NBHURDLE_ARM64_BIN="$ROOT_DIR/dist/nbhurdle_arm64" \
NBHURDLE_NEON_C_BIN="$TMP_DIR/nbhurdle_c_simd" \
NBHURDLE_AUTOVEC_C_BIN="$TMP_DIR/nbhurdle_c_autovec" \
NBHURDLE_SCALAR_C_BIN="$TMP_DIR/nbhurdle_c" \
    python3 tests/test_nbhurdle.py --receipt-out "$TMP_DIR/audit_check.json"

echo "=== [5/8] Strictly parse & cross-check tracked receipts against live binary and data ==="
python3 - "$TMP_DIR/audit_check.json" <<'PY'
import hashlib, sys
from pathlib import Path
from scripts.fetch_data import load_json_strict

live_audit = load_json_strict(Path(sys.argv[1]))
tracked_audit = load_json_strict(Path("data/audit_receipts.json"))
bench = load_json_strict(Path("data/benchmark_results.json"))
manifest = load_json_strict(Path("data/manifest.json"))

if tracked_audit.get("all_passed") is not True:
    raise SystemExit("ERROR: data/audit_receipts.json all_passed is not True")
if tracked_audit["binary_audit"]["binary_bytes"] != live_audit["binary_audit"]["binary_bytes"]:
    raise SystemExit("ERROR: tracked audit binary_bytes differs from live binary")
if tracked_audit["binary_audit"]["total_insns"] != live_audit["binary_audit"]["total_insns"]:
    raise SystemExit("ERROR: tracked audit total_insns differs from live binary")

shipped_sha = hashlib.sha256(Path("dist/nbhurdle_arm64").read_bytes()).hexdigest()
bench_sha = bench["binaries"]["arm64_neon"]["sha256"]
if shipped_sha != bench_sha:
    raise SystemExit(f"ERROR: benchmark_results.json ARM64 sha256 ({bench_sha}) != shipped ({shipped_sha})")

for tag, rel in [("OBTOTV24", "data/processed/meps24_obtotv.bin"), ("ERTOT24", "data/processed/meps24_ertot.bin")]:
    if tag not in bench.get("datasets", {}):
        raise SystemExit(f"ERROR: missing dataset {tag} in benchmark_results.json")
    if bench["datasets"][tag]["input_sha256"] != manifest["files"][rel]["sha256"]:
        raise SystemExit(f"ERROR: dataset SHA-256 mismatch for {tag}")
print("OK  Tracked receipts strictly valid and consistent with shipped binary & pinned datasets.")
PY

echo "=== [6/8] Verify README.md matches regenerated receipt output byte-for-byte ==="
python3 scripts/generate_readme.py --out "$TMP_DIR/README.check.md"
diff -u README.md "$TMP_DIR/README.check.md"
echo "OK  README.md matches regenerated receipts byte-for-byte."

echo "=== [7/8] Verify chart & banner assets decode cleanly with non-empty dimensions ==="
python3 - <<'PY'
from pathlib import Path
from PIL import Image

for rel, min_w, min_h in [
    ("assets/nbhurdle_benchmark.png", 1000, 400),
    ("assets/header.jpg", 1000, 300),
]:
    p = Path(rel)
    if not p.is_file() or p.stat().st_size < 10_000:
        raise SystemExit(f"ERROR: {rel} missing or unexpectedly small ({p.stat().st_size if p.exists() else 0} B)")
    with Image.open(p) as im:
        im.verify()
    with Image.open(p) as im:
        w, h = im.size
    if w < min_w or h < min_h:
        raise SystemExit(f"ERROR: {rel} dimensions too small: {w}x{h}")
    print(f"OK  {rel}: {w}x{h} ({p.stat().st_size:,} B)")
PY

echo "=== [8/8] Check ZERO .github/workflows, NO CODEBASE_LEDGER.md, and scan ALL tracked files ==="
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist" >&2
    exit 1
fi
if [ -e "docs/CODEBASE_LEDGER.md" ]; then
    echo "ERROR: docs/CODEBASE_LEDGER.md must not exist in repo" >&2
    exit 1
fi
python3 - <<'PY'
import re, subprocess

pat = re.compile(
    r"dot" r"files|dulal" r"m5|dulal" r"m4|agent" r"box|/Users/[a-zA-Z0-9._-]+|@gmail\.com|@utk\.edu",
    re.IGNORECASE,
)
tracked = subprocess.check_output(["git", "ls-files", "-z"]).split(b"\x00")
hits = []
for raw_name in tracked:
    if not raw_name:
        continue
    name = raw_name.decode("utf-8")
    if name == "scripts/verify.sh":
        continue
    data = open(name, "rb").read()
    # Scan both text and binary strings cleanly
    text = data.decode("latin-1")
    for m in pat.finditer(text):
        hits.append((name, m.group(0)))
if hits:
    raise SystemExit(f"ERROR: private path, machine name, or email leaked in tracked files: {hits[:10]}")
print(f"OK  Scanned all {sum(1 for x in tracked if x)} tracked files (text + binaries): 0 leaks.")
PY

echo "=== ALL 8 READ-ONLY VERIFY.SH GATES PASSED 100% ==="
