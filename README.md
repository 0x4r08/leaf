# Leaf

Leaf is a standalone C++ inference engine for the `qwen35moe` family of
mixture-of-experts models with hybrid gated-delta-net and full-attention
layers. It is built as a small set of independent modules:

```
src/os       process, hardware, mapping and scheduling primitives
src/format   GGUF container, unicode, vocabulary and model description
src/quant    quantized tensor decode and integer dot kernels
src/memory   host arenas, KV state, recurrent state, expert cache
src/plan     runtime budget planning
src/cuda     GPU kernel families (toolchain wired, kernels pending)
src/engine   layer execution, batched prefill, sampling and prediction
src/apps     command line, benchmark and server front ends
```

## Build

```
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLEAF_CUDA=ON
./scripts/safe_run.sh cmake --build build -j4
```

`LEAF_CUDA=OFF` produces a CPU-only configure. Every heavy command should run
through `scripts/safe_run.sh`, which places it in a transient cgroup v2 scope
and raises its OOM score so the desktop survives a memory spike.

## Run

```
./build/leaf -m model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf \
    --ctx 4096 -t 12 -p "The capital of France is" -n 64
```

Useful flags:

```
--tokenize              print prompt token ids and exit
--info                  print the model profile and exit
--logits                print top logits for the prompt and exit
--trace                 per-layer activation fingerprints on stderr
--expert-cache-mb N     bounded LFU host cache for routed experts
--no-expert-cache       disable the expert cache (default)
```

## Server

```
./build/leaf-server -m model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf --port 8080 -c 4096
```

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/completions` (with SSE
streaming) and `POST /v1/chat/completions` (ChatML-style template).

## Benchmark

```
./build/leaf-bench -m model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf \
    --ctx 4096 --prompt-tokens 512 --gen-tokens 16
```

Results on the reference host are in `BENCHMARK.md`.

## Verification

```
./tests/verify_phase.sh
```

Checks tokenizer parity, model binding, single-thread and multi-thread greedy
stream identity, forbidden references, and that the portable objects contain no
VNNI or AVX-512 instructions. Exact tokenizer IDs, the 64-token greedy stream
and the measured benchmark rows are the current parity contract.

## Status

Working: GGUF v3 loader, BPE tokenizer, every weight format in the container,
Gated DeltaNet layers, GQA attention with partial rotary embedding, routed and
shared experts, batched 4,096-token prefill chunks, greedy/temperature
sampling, OpenAI-style server, parity tracing, CUDA FP16 dense projections,
CUDA FP16 expert streaming, optional GPU decode attention and a bounded LFU
host expert cache. `BENCHMARK.md` lists every measured row.

Flags: `--no-gpu` (portable integer path), `--gpu-decode` (FP16 decode GEMV),
`--gpu-attn` (GPU KV mirror and decode attention), `--expert-cache-mb N`, `--vram-expert-cache-mb N`, `--gpu-attn`.
The default keeps the verified greedy stream; the opt-in GPU decode paths are
faster on some shapes and are measured per shape.
