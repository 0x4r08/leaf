# Leaf

Leaf is a standalone C++ inference engine for the `qwen35moe` family of
mixture-of-experts models with hybrid gated-delta-net and full-attention
layers. It is built as a small set of independent modules:

```
src/os       process, hardware, mapping and scheduling primitives
src/format   GGUF container, unicode, vocabulary and model description
src/quant    quantized tensor decode and dot kernels, one TU per ISA tier
src/memory   host/device arenas, KV cache, recurrent state, expert stores
src/plan     runtime budget planning and shape tuning
src/cuda     GPU kernel families
src/engine   layer execution, sampling and multi-token prediction
src/apps     command line, benchmark and server front ends
```

## Build

```
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLEAF_CUDA=ON
./scripts/safe_run.sh cmake --build build -j4
```

`LEAF_CUDA=OFF` produces a portable CPU-only build.

## Run

```
./build/leaf -m model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf \
    --ctx 4096 -t 12 -ngl 0 -p "The capital of France is" -n 32
```

## Safety

`scripts/safe_run.sh` runs builds, tests and benchmarks inside a transient
cgroup v2 scope with a memory ceiling, and every binary raises its own OOM
score so a memory spike cannot take down the desktop.
