#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/7] Verify pinned data manifest (read-only) ==="
python3 scripts/fetch_data.py --verify

echo "=== [2/7] Rebuild raw ARM64+NEON Mach-O binary ==="
python3 src/build_arm64.py

echo "=== [3/7] Compile matched Scalar-C and NEON-C baselines ==="
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra \
    -o baselines/c/nbhurdle_c baselines/c/nbhurdle_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra \
    -o baselines/c/nbhurdle_c_simd baselines/c/nbhurdle_c_simd.c -lm

echo "=== [4/7] Verify binary size, codesign, and zero imports ==="
BIN_SIZE="$(stat -f%z dist/nbhurdle_arm64)"
if [ "$BIN_SIZE" -gt 65536 ]; then
    echo "ERROR: dist/nbhurdle_arm64 is $BIN_SIZE B (> 65,536 B)" >&2
    exit 1
fi
codesign -vvv dist/nbhurdle_arm64
NM_OUT="$(nm -u dist/nbhurdle_arm64)"
if [ -n "$NM_OUT" ]; then
    echo "ERROR: non-empty nm -u imports: $NM_OUT" >&2
    exit 1
fi

echo "=== [5/7] Run 6-gate hardened verification suite ==="
python3 tests/test_nbhurdle.py

echo "=== [6/7] Check ZERO .github/workflows and repo hygiene ==="
if [ -d ".github/workflows" ]; then
    echo "ERROR: .github/workflows must not exist" >&2
    exit 1
fi
if grep -rnE --exclude=verify.sh "dot""files|dulal""m5|dulal""m4|agent""box|/Users/[a-zA-Z0-9._-]+|@gmail\.com|@utk\.edu" \
    README.md src/ scripts/ baselines/ tests/ 2>/dev/null; then
    echo "ERROR: private path, machine name, or personal email leaked!" >&2
    exit 1
fi

echo "=== [7/7] Verify benchmark & asset receipts exist ==="
test -f data/benchmark_results.json
test -f data/audit_receipts.json
test -f assets/nbhurdle_benchmark.png
test -f assets/header.jpg
test -f README.md

echo "=== ALL VERIFY.SH GATES PASSED 100% ==="
