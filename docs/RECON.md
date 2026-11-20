# Phase 0 recon

## Host

| Item | Value |
|---|---|
| CPU | 13th Gen Intel Core i7-13645HX, 14 cores / 20 threads, 1 NUMA node |
| ISA | AVX2, FMA, F16C, AVX-VNNI; no AVX-512 |
| RAM | 16,063,644 kB total, ~10.9 GB available at start |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6141 MiB, compute capability 8.9 |
| Driver / toolkit | 620.70.06 / CUDA 13.5 |
| Build tools | GCC 16.2.1, CMake 4.5.1, Ninja, nvcc 13.5 |
| Storage | NVMe, 41 GB free on /home |

## Target model

`model/Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf`, GGUF v3, 753 tensors, 15.2 GB.

| Key | Value |
|---|---|
| architecture | qwen35moe |
| block_count | 41 (40 trunk + 1 integrated prediction block) |
| context_length | 262,144 |
| embedding_length | 2,048 |
| expert_count / used | 256 / 8 |
| expert_ff / shared_ff | 512 / 512 |
| attention heads / KV heads | 16 / 2 |
| key/value length | 256 / 256 |
| full_attention_interval | 4 |
| rope dim / sections / base | 64 / [11,11,10,0] / 1e7 |
| ssm conv / groups / inner / state / rank | 4 / 16 / 4096 / 128 / 32 |
| nextn_predict_layers | 1 |

Quant mix: 150 Q3_K, 123 Q5_K, 60 IQ3_XXS, 35 Q4_K, 30 Q8_0, 12 Q6_K,
3 Q4_0, 340 F32.

## Reference observations

An independent baseline runtime was used only to establish tokenizer and
greedy-generation references. It ran CPU-only (the 15.2 GB weight set does not
fit the 6 GB GPU in one allocation).

- Tokenization of `The capital of France is` -> `[760, 6511, 314, 9338, 369]`
- Greedy continuation for that prompt starts ` Paris.\nThe capital of France is`
- CPU-only speed on this host: ~2.5 prompt tok/s, ~3.8 generation tok/s

Leaf must reproduce the tokenizer stream exactly and the greedy stream on an
F16 KV path before performance work is accepted.
