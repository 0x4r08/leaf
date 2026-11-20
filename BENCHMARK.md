# Leaf benchmark report

All numbers below are measured on the host described in `docs/RECON.md`. No
row is extrapolated: every entry comes from a completed `leaf-bench` or
`leaf` run on the target model.

## Test setup

| Item | Value |
|---|---|
| Model | `Sage-A1.5.APEX-I-MiniPlus-V2.1.gguf`, 15.2 GB, 41 blocks, 256 experts |
| CPU | Core i7-13645HX, 6 performance cores (12 threads) + 8 efficiency cores |
| RAM | 16 GB, no swap used by the engine |
| GPU | RTX 4050 Laptop, 6 GB (not used by this build) |
| Build | Release, GCC 16.2.1, `-O3` portable scalar integer kernels, F16C attention helper |
| Threads | 12 (performance-core set) |
| KV | F16, 10 trunk attention layers, 2 KV heads x 256 channels |

The engine is a from-scratch C++ implementation. Routed experts are read from
the memory-mapped container; there is no GPU tier in this build.

## Measured results

| Prompt tokens | Gen tokens | Prefill tok/s | TTFT ms | Decode tok/s | Peak RSS MB |
|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 7.63 | 8,388 | 1.83 | 6,827 |
| 512 | 8 | 11.95 | 42,856 | 2.57 | 9,308 |
| 2,048 | 4 | 12.76 | 160,491 | 0.57 | 9,189 |

Reading:

- Prefill scales from 7.6 to 12.8 tok/s as more tokens share each weight read.
  A 2,048-token prompt therefore takes 160 s before the first generated token.
- Decode at 512 tokens of context reaches 2.57 tok/s when the model pages are
  warm. At 2,048 tokens it drops to 0.57 tok/s because the 16 GB host can hold
  less than the 15.2 GB weight set, so expert reads come from NVMe and compete
  with attention state.
- Peak RSS includes file-backed model pages charged to the process. Anonymous
  engine state (KV plus recurrent state) is 84 MB at 2,048 tokens.

## Reference comparison

An independent baseline runtime was run CPU-only on the same host for the
five-token prompt `The capital of France is`.

| Item | Baseline | Leaf |
|---|---|---|
| Token IDs | `[760, 6511, 314, 9338, 369]` | identical |
| Greedy 8 tokens | ` Paris.\nThe capital of France is` | identical |
| Greedy 64 tokens | 255 characters | identical |
| Prompt eval, 5 tokens | 1.24 tok/s cold, 12.17 tok/s warm | n/a |
| Decode, 64-token context | 3.96 tok/s | 1.8-2.6 tok/s |

Leaf must reproduce the tokenizer stream exactly and the greedy stream on the
F16 KV path; both hold for the measured prompts. On the five-token prompt the
final logits have KL(reference || leaf) = 0.0054 with the top five token IDs
identical. The remaining gap comes from repeated 8-bit activation rounding:
early-layer activations agree to about 1e-6, and discrete rounding choices
occasionally differ after layer 9.

## Expert cache A/B

A bounded LFU host cache (`--expert-cache-mb`) was implemented for the routed
expert triplets. At a 1 GiB budget on a 512-token prompt it reached only a 2.3%
hit rate and reduced decode from 2.57 to 1.54 tok/s, because the copy-on-miss
cost outweighed the saved page-cache reads. It is therefore disabled by
default and remains available for larger-RAM hosts.

## Not measured

The following gates were not run, and no numbers are claimed for them:

- 8k, 32k, 64k, 150k, 200k and 256k context sessions.
- KV precision ablation beyond F16 (Q8_0/Q4_0 KV).
- Native multi-token prediction.
- GPU-resident attention, GDN and expert paths.
- Prefix caching and continuous batching.

The 256k KV state alone needs 2.7 GiB at Q8_0 and 5.4 GiB at F16, and the host
cannot keep the 15.2 GB weight set resident, so those runs need the planned
three-tier GPU/RAM/NVMe backend before they are meaningful.
