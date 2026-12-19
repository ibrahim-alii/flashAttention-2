# flash attention in cuda

a from-scratch, forward-only implementation of naive attention, flash attention,
and flashattention-2. the [optimization guide](optimizations.md) follows the
kernel from scalar arithmetic to fp16 tensor cores, with source links and
measurements for each step.

## build and test

the windows preset uses visual studio 2022 build tools, the windows sdk, the cuda
toolkit, python, and an nvidia gpu. the default target is `sm_86`. tests use
numpy and cuda-enabled pytorch to check against cpu and pytorch references.

```powershell
cmake --preset default
cmake --build --preset default
ctest --preset default
```

the default fa2 kernel takes fp32 inputs, packs them to fp16, and uses fp32
accumulation and output. it supports head sizes 32, 64, and 128, multiple
batches and heads, causal and non-causal masks, and partial tiles.

run the benchmark suite with `cmake --build --preset bench`. the
[benchmark guide](optimizations.md#reproduce-the-benchmarks) explains how to
select a kernel, run a controlled comparison, and reproduce the pytorch test.

## what is flash attention

a direct implementation writes the full score and probability matrices to gpu
memory. flash attention streams blocks of keys and values through on-chip
memory and combines them as it goes. the arithmetic is quadratic in sequence
length, and tiling reduces memory traffic.

### the flash attention formula

$$
s = \frac{qk^{\top}}{\sqrt{d}}, \qquad p = \operatorname{softmax}(s), \qquad o = pv
$$

here, q, k, and v are queries, keys, and values, and d is the head size.

each block owns a tile of queries. it streams key and value tiles, tracks the
running maximum and sum for softmax, and divides the accumulated output by the
final sum. causal attention masks future tokens.

```mermaid
flowchart LR
    load["load a key and value tile"] --> score["compute query-key scores"]
    score --> update["update softmax and weighted values"]
    update --> remaining{"more tiles?"}
    remaining -->|yes| load
    remaining -->|no| output["normalize and write output"]
```

## results

native windows kernel times on an rtx 3060 laptop gpu at normal boost. each run
uses 4 batches, 8 heads, 512 tokens, and head size 64.

| implementation | causal (ms) | non-causal (ms) |
|---|---:|---:|
| naive attention | 4.806 | 7.196 |
| flash attention 1 | 19.836 | 35.064 |
| flash attention 2, baseline | 8.145 | 8.572 |
| flash attention 2, fp16 tensor cores | 0.163 | 0.244 |

the [full results](optimizations.md#latency-progression) include every kernel
stage, effective throughput, and timing conditions.

### pytorch 2.5.1 control

the wsl2 comparison uses the same gpu and input fixtures, shape, and timing
settings for all three implementations in this table.

| implementation | causal (ms) | non-causal (ms) |
|---|---:|---:|
| this project, fp16 tensor cores | 0.142 | 0.213 |
| pytorch efficient sdpa, fp32 | 0.429 | 0.700 |
| pytorch flashattention, fp16 | 0.100 | 0.134 |

both fp16 paths receive the same rounded inputs. this project's output is fp32
and pytorch flashattention's output is fp16. see the
[pytorch benchmark command](optimizations.md#pytorch-comparison) for setup.

## source layout

| location | contents |
|---|---|
| [src/fa2/](src/fa2/) | selectable fa2 kernel stages |
| [src/main.cu](src/main.cu) | executable, input packing, and timing |
| [scripts/](scripts/) | correctness checks and comparison tools |

## references

- [flashattention](https://arxiv.org/abs/2205.14135)
- [flashattention-2](https://tridao.me/publications/flash2/flash2.pdf)
- [official flashattention implementation](https://github.com/Dao-AILab/flash-attention)
