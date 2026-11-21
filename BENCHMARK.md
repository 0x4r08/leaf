# Leaf benchmark report

Every row below comes from a completed `leaf-bench` or `leaf` run on the
target model. Numbers are not extrapolated.

## Test setup

| Item | Value |
|---|---|
| Model | `Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf`, 15.2 GB, 41 blocks, 256 experts |
| CPU | Core i7-13645HX, 6 performance cores (12 threads) + 8 efficiency cores |
| RAM | 16 GB |
| GPU | RTX 4050 Laptop, 6 GB, compute capability 8.9 |
| CUDA | 13.5, cuBLAS FP16 GEMM with FP32 accumulation |
| Build | Release, GCC 16.2.1, portable scalar integer decode plus F16C attention helper |
| Threads | 12 (performance-core set) |
| KV | F16, 10 trunk attention layers, 2 KV heads x 256 channels |

The GPU build keeps the token embedding in host memory and uploads every
dense attention, GDN, shared-expert and output tensor as FP16. Routed expert
triplets stream through a double-buffered FP16 staging area and run as
tensor-core GEMMs. The CPU integer path remains available with `--no-gpu`.

## Measured scaling

| Device path | Prompt | Prefill tok/s | TTFT ms | Decode tok/s | Peak RSS MB |
|---|---:|---:|---:|---:|---:|
| CPU | 64 | 7.63 | 8,388 | 1.83 | 6,827 |
| CPU | 512 | 11.85 | 43,203 | 1.43 | 8,713 |
| CPU | 2,048 | 12.76 | 160,491 | 0.57 | 9,189 |
| GPU dense only | 512 | 16.42 | 31,182 | 0.70 | 8,810 |
| GPU dense + experts | 512 | **40.8-45.5** | **11,244-12,553** | 1.0-1.5 | 9,843 |
| GPU dense + experts | 2,048 | **69.37** | **29,524** | 0.55 | 8,992 |
| GPU dense + experts | 8,192 | **48.96** | **167,307** | 0.50 | 7,482 |

The 8,192-token run exercises two 4,096-token prefill chunks and a 320 MiB
F16 KV cache. Prefill throughput rises with prompt length because each
expert read serves more tokens, then settles near 49 tok/s when the host
page cache can no longer hold the 15.2 GB weight set.

## Reference comparison

An independent baseline runtime was run CPU-only on the same host for the
five-token prompt `The capital of France is`.

| Item | Baseline | Leaf |
|---|---|---|
| Token IDs | `[760, 6511, 314, 9338, 369]` | identical |
| Greedy 8 tokens | ` Paris.\nThe capital of France is` | identical |
| Greedy 64 tokens | 255 characters | identical |
| Prompt eval, 5 tokens | 1.24 tok/s cold, 12.17 tok/s warm | 1.5-2.0 tok/s |
| Decode, 64-token context | 3.96 tok/s | 2.1-2.6 tok/s |

The tokenizer stream, the 8-token and 64-token greedy streams, and the
single-thread versus multi-thread stream all match exactly. On the five-token
prompt the final logits have KL(reference || leaf) = 0.0054 with the top five
token IDs identical. Early-layer activations agree to about 1e-6.

The FP16 dense and expert prefill path also reproduces the exact 64-token
stream for the tested prompt. GPU decode GEMV and GPU decode attention are
opt-in (`--gpu-decode`, `--gpu-attn`) because their reduction order changes
the greedy stream on the measured prompts; the default path keeps the exact
stream.

## Expert cache A/B

A bounded LFU host cache (`--expert-cache-mb`) was implemented for routed
expert triplets. At a 1 GiB budget on a 512-token prompt it reached a 2.3%
hit rate and reduced decode from 2.57 to 1.54 tok/s, because the copy-on-miss
cost outweighed the saved page-cache reads. It is disabled by default. The
GPU expert staging path supersedes it whenever VRAM is available.

## VRAM expert cache A/B

A Tier-1 VRAM cache of quantized expert triplets was measured with a 1.5 GiB
budget on the 512-token prompt. It reached a 0.000 hit rate: 40 layers x 256
experts cannot fit in ~850 slots, and the prefill walk evicts every layer
before decode reaches it. Decode fell to 0.92 tok/s against 1.0-1.5 tok/s
without the cache, so the cache is opt-in (`--vram-expert-cache-mb`) and off
by default. Reaching a useful hit rate needs the dense weights to leave VRAM
first, which is the quantized-MMVQ path.

## Measured CUDA resource profile

| Item | Value |
|---|---|
| Uploaded dense weights | 3,887.8 MiB |
| Free VRAM after upload and expert workspace | 1,934 MiB |
| Expert staging buffers | gate/up/down FP16 buffers, 82 MiB |
| Attribution cache | 32 MiB cuBLAS workspace, 16 MiB pinned staging |
| KV at 8,192 tokens | 320 MiB F16 host memory |

## Runs not completed on this host

The 181k, 200k and 256k sessions, the NIAH probes, the perplexity gate, the
KV precision ablation and the multi-turn prediction matrix were not run, so
no numbers are claimed for them. The blocking arithmetic is concrete: at
262,144 tokens the F16 KV state is 5.4 GiB and a Q8_0 state is 2.7 GiB, while
the GPU already holds 3.9 GiB of dense weights and the host holds a 15.2 GB
memory-mapped weight set in 16 GB of RAM. Those depths need the GPU KV tier
and the bounded RAM expert pool, which are the next two modules in the
`memory/` and `cuda/` trees.
