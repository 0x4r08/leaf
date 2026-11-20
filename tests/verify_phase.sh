#!/usr/bin/env bash
# Phase gate: tokenizer, model, engine parity, anonymity and ISA checks.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${1:-$ROOT/../model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf}
BUILD=${LEAF_BUILD_DIR:-$ROOT/build}

if [ ! -f "$MODEL" ]; then
    echo "missing model: $MODEL" >&2
    exit 2
fi

if [ ! -x "$BUILD/test_token" ]; then
    cmake -S "$ROOT" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLEAF_CUDA=ON
    "$ROOT/scripts/safe_run.sh" cmake --build "$BUILD" -j4
fi

echo "[1/5] tokenizer parity"
"$BUILD/test_token" "$MODEL"

echo "[2/5] model loader"
"$BUILD/test_model" "$MODEL"

echo "[3/5] engine stream parity"
"$BUILD/test_engine" "$MODEL"

if [ -x "$BUILD/test_cuda" ]; then
    echo "[3b/5] cuda differential"
    "$BUILD/test_cuda"
fi

echo "[4/5] anonymity"
if grep -rnE 'llama\.cpp|strata|vllm|sglang' \
    "$ROOT/src" "$ROOT/tests" "$ROOT/scripts" "$ROOT/CMakeLists.txt" \
    "$ROOT/README.md" "$ROOT/BENCHMARK.md" "$ROOT/docs" 2>/dev/null \
    | grep -v 'verify_phase.sh'; then
    echo "forbidden reference leaked into the tree" >&2
    exit 1
fi
if git -C "$ROOT" log --all --oneline | grep -iE 'llama\.cpp|strata|vllm|sglang'; then
    echo "forbidden reference in commit history" >&2
    exit 1
fi

echo "[5/5] portable ISA check"
SCALAR_OBJS=(
    "$BUILD/CMakeFiles/leaf_core.dir/src/quant/quant.cpp.o"
    "$BUILD/CMakeFiles/leaf_core.dir/src/quant/dot.cpp.o"
)
for obj in "${SCALAR_OBJS[@]}"; do
    [ -f "$obj" ] || { echo "missing object: $obj" >&2; exit 1; }
    if objdump -d "$obj" | grep -qE '\bvpdpbusd\b|\bzmm[0-9]*\b'; then
        echo "portable object contains VNNI or AVX-512 instructions: $obj" >&2
        exit 1
    fi
done

FAST_OBJ="$BUILD/CMakeFiles/leaf_core.dir/src/quant/f16c.cpp.o"
if [ -f "$FAST_OBJ" ]; then
    if objdump -d "$FAST_OBJ" | grep -qE '\bzmm[0-9]*\b'; then
        echo "F16C helper contains AVX-512 instructions" >&2
        exit 1
    fi
fi

echo "phase gate passed"
