#!/bin/bash
# Build the native MUSA kernels library: libbitsandbytes_musa.so
# Requires the Moore Threads MUSA toolkit (mcc); default MUSA_HOME=/usr/local/musa.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
MCC="${MCC:-$MUSA_HOME/bin/mcc}"
OUT="${OUT:-$HERE/../bnb_musa/libbitsandbytes_musa.so}"
"$MCC" -shared -fPIC -O3 -o "$OUT" "$HERE/bnb_musa_kernels.mu"
echo "[build] wrote $OUT"
ls -la "$OUT"
echo "[build] exported symbols:"
nm -D "$OUT" | grep -E ' T bnb_musa_' || true
