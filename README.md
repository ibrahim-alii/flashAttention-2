<p align="center">

  <img src="assets/readme/title.png" alt="flash attention" width="680" />

</p>

<p align="center">

  flash attention from scratch in cuda, from a scalar baseline to measured kernel optimizations.

</p>

<p align="center">

  <a href="#what-is-flash-attention">overview</a> &amp;middot;
  <a href="#the-flash-attention-formula">the math</a> &amp;middot;
  <a href="#results">results</a> &amp;middot;
  <a href="#optimizations">optimizations</a> &amp;middot;
  <a href="#build-and-test">getting started</a>

</p>

## what is flash attention

attention lets each query combine information from values, using its similarity
to the keys as weights. a direct implementation writes an n by n score matrix
and its softmax probabilities to gpu memory.

flash attention computes the same operation in tiles. it brings blocks into
on-chip memory, updates softmax statistics and the output as it goes, and avoids
storing those full intermediate matrices in global memory. the arithmetic is
still quadratic in sequence length; the change reduces memory traffic.

flashattention-2 also changes how work is split across thread blocks and warps,
with fewer non-matmul operations and less communication between warps.
[the paper](https://tridao.me/publications/flash2/flash2.pdf) describes that work
partitioning; this project builds and measures its own cuda implementations.

## the flash attention formula

flash attention computes scaled dot-product attention in tiles. for one head:

$$
s = \frac{qk^{\top}}{\sqrt{d}}, \qquad p = \text{softmax}(s), \qquad o = pv
$$

$q$ contains the queries, $k$ the keys, and $v$ the values. the scores $s$
measure query-key similarity. softmax turns each score row into attention
weights $p$, and $o$ is the weighted combination of values.

$n$ is sequence length and $d$ is the head dimension. the inputs and output
have shape $n \times d$; the full score and weight matrices have shape
$n \times n$.

**why divide by** $\sqrt{d}$**?** the dot-product variance grows with d when
components are roughly independent with unit variance. scaling keeps scores
from growing just because the head dimension increases. for d=64, divide by 8.

**softmax:** subtract the row maximum for stability, exponentiate the scores,
and divide by their sum. that sum is the denominator; it makes each row's
attention weights add up to one. causal attention masks future scores to
negative infinity before this step.

**online softmax:** process k/v tiles while keeping a running maximum,
denominator, and weighted-value sum. if the maximum changes, rescale the
previous sums before merging the next tile. normalize once at the end,
avoiding full score and weight matrices in global memory.

<p align="center">

  <img src="assets/readme/tiling.png" alt="tiled flash attention dataflow between global memory and on-chip memory" width="500" />

</p>

<p align="center">

  tiled attention dataflow. the fa2 kernels here assign each block its own query tile and stream k/v through it.

</p>

## results

rtx 3060 laptop, b=4 h=8, n=512, d=64 for both modes. normal boost,
median of three run medians, with 30 warmups and 100 timed iterations per
implementation in each run. the early stages use fp32. stages 09 and 10 use
fp16 inputs internally and are shown as a separate paired windows comparison.

![native stage timings and a separate pytorch 2.5.1 comparison](assets/readme/fa2-latency.svg)

subwarp query tiling brings fa2 latency from 8.023 to 0.797 ms for causal
attention and from 8.530 to 1.452 ms for non-causal attention. the tensor qk
trial was slower in both modes.


| implementation                           | causal, ms | causal, gflop/s | non-causal, ms | non-causal, gflop/s |
| ---------------------------------------- | ----------: | ---------------: | --------------: | -------------------: |
| naive attention                          | 4.229      | 253.90          | 6.857          | 313.19              |
| flash attention 1                        | 17.461     | 61.49           | 33.979         | 63.20               |
| flash attention 2, baseline              | 8.023      | 133.84          | 8.530          | 251.74              |
| fa2 + register residency                 | 3.511      | 305.80          | 3.616          | 593.87              |
| fa2 + online-softmax update              | 3.524      | 304.70          | 3.587          | 598.67              |
| fa2 + register tiling                    | 2.888      | 371.77          | 3.006          | 714.29              |
| fa2 + causal tile skipping               | 1.603      | 669.82          | 3.005          | 714.55              |
| fa2 + async staging and double buffering | 1.472      | 729.25          | 2.774          | 774.15              |
| fa2 + warp all-reduce                    | 1.332      | 806.09          | 2.500          | 858.96              |
| fa2 + base-2 softmax                     | 1.320      | 813.48          | 2.457          | 874.18              |
| fa2 + subwarp query tiling               | 0.797      | 1347.78         | 1.452          | 1478.95             |
| fa2 + tensor qk, rejected                | 0.828      | 1296.31         | 1.487          | 1444.32             |


| mixed-precision stage, windows | causal, ms | non-causal, ms |
|---|---:|---:|
| 09 fp16 staging, fp32 math | 0.812 | 1.452 |
| 10 fp16 tensor cores, fp32 accumulation | 0.192 | 0.272 |

stage 10 is 4.23× faster causal and 5.34× faster non-causal than stage 09.
both use fp32 output and time fp32-to-fp16 conversion separately. stage 08
remains the default scalar fp32 build.

the baseline through warp all-reduce use matched backfill measurements. base-2
softmax uses fresh alternating pairs against its preceding kernel. all headline
runs interleave naive/fa1/fa2 with matching counts; naive/fa1 rows come from the
warp all-reduce runs.
the subwarp and tensor rows use fresh matched pairs; earlier subwarp acceptance
measurements remain in the local log. fixed 900/7001 mhz comparisons remain there too.

effective gflop/s uses the two matrix-product operation counts divided by total
attention time, including softmax and reductions. causal uses half the dense
count. native timings exclude allocation and host/device copies.

### pytorch 2.5.1 control

the lower panel compares all three implementations in wsl2 on the same
rtx 3060 laptop gpu, on ac power at normal boost. each headline uses 30
warmups and 100 timed iterations per run, with cuda events and the median
of three alternating runs.

| implementation | causal, ms | non-causal, ms |
|---|---:|---:|
| stage 10 tensor cores (fp16) | 0.142 | 0.213 |
| pytorch efficient sdpa (fp32) | 0.429 | 0.700 |
| pytorch flashattention (fp16) | 0.100 | 0.134 |

memory-efficient sdpa uses fp32 with tf32 disabled. stage 10 and flashattention
consume the same fp16-rounded inputs. stage 10 writes fp32 output, and
flashattention writes fp16 output. the benchmark checks outputs against math
sdpa before timing and measures attention after input conversion. [benchmark script](scripts/bench_pytorch25.py)

## optimizations

the original fa2 baseline already had fused tiling, online softmax, final-only
normalization, batch/head and query-block parallelism, sliced-q warp ownership,
and coalesced k/v loads. those are starting features, not new speedup claims.

see [the optimization guide](optimizations.md) for each change's explanation,
before/after results, tradeoffs, and profiler screenshots. use `FA2_STAGE`
to select a kernel at build time.


| #   | optimization                                       | what it does                                                                   |
| --- | -------------------------------------------------- | ------------------------------------------------------------------------------ |
| 01  | register residency and compile-time specialization | keep per-thread fragments in registers instead of repeated local-memory access |
| 02  | online-softmax simplification                      | remove redundant rescaling from the running softmax update                     |
| 03  | 2d register tiling and block-size tuning           | reuse k/v values across multiple query rows                                    |
| 04  | causal tile skipping                               | skip k/v tiles entirely beyond the causal boundary                             |
| 05  | async k/v staging and double buffering             | overlap loading the next k/v tile with computing the current tile              |
| 06  | warp all-reduce                                    | share each sum across lanes with fewer shuffle instructions                    |
| 07  | base-2 softmax                                     | use base-2 exponentials with conversion folded into the score scale            |
| 08  | subwarp query tiling                               | use 16-lane groups to reuse k/v across more query rows                         |
| 09  | fp16 input staging | halve q/k/v storage and keep the stage 08 fp32 math |
| 10  | fp16 tensor cores | run both matrix products on tensor cores and keep scores in registers |


small changes can overlap run noise. kernel 02 has no measured causal boost gain,
and tile skipping has no material non-causal gain. register and shared-memory
tradeoffs, rejected trials, and per-shape results are in the detailed log.
kernel 08 adds register spills at d=64/128; all measured regression cases still
improve.

## build and test

forward-only attention in cuda c++17, with naive, fa1, and fa2 implementations.
the default uses scalar fp32 and supports d=32/64/128, multi-head inputs,
causal and non-causal attention, and partial tiles. backward attention,
dropout, attention bias, and native fp16/bf16 input interfaces are outside the
current scope. stages 09 and 10 pack the fp32 inputs to fp16 internally.

use visual studio 2022 build tools, the windows sdk, the cuda toolkit, and an
nvidia gpu. run from developer powershell. tests require cuda-enabled pytorch
and numpy. the default target is sm_86; adjust `CMAKE_CUDA_ARCHITECTURES` for
another gpu.

```powershell
cmake --preset default
cmake --build --preset default
ctest --preset default
```

tests compare outputs with a double-precision cpu reference and pytorch math
sdpa. when compute sanitizer is installed, ctest also checks the naive softmax
for shared-memory races.

<details class="orca-details">
<summary>select a kernel stage</summary>

```powershell
cmake --preset default -B build/kernels/01 -DFA2_STAGE=01_register_residency
cmake --build build/kernels/01 --config Release
ctest --test-dir build/kernels/01 -C Release --output-on-failure
```

use `09_fp16_staging` for fp16 storage with fp32 arithmetic, or build the
tensor-core stage for the default sm_86 target:

```powershell
cmake --preset default -B build/kernels/10 -DFA2_STAGE=10_fp16_tensor_cores
cmake --build build/kernels/10 --config Release
ctest --test-dir build/kernels/10 -C Release --output-on-failure
```

for the pinned pytorch 2.5.1 comparison, use a cuda-enabled pytorch 2.5
environment and run `python scripts/bench_pytorch25.py --binary <stage-10-binary> --stage 10 --flash --output <new-report.json>`.

</details>

## benchmarks

use ac power for performance runs. cuda events time the complete attention
evaluation after warmup; implementations rotate order between iterations.
correctness checks run outside the timed region.

<details>
<summary>controlled measurements</summary>

both headline cases use b=4, h=8, n=512, d=64, with 30 warmups and
100 timed iterations. the full suite adds larger non-causal lengths, n=2048
causal, and d=128 as regression checks. earlier 18-row runs do not satisfy
the updated 21-row suite; use a fresh full-suite baseline for new comparisons.

run the suite from administrator developer powershell:

```powershell
try {
  nvidia-smi --lock-memory-clocks=7001,7001
  if ($LASTEXITCODE -ne 0) { throw "memory clock lock failed" }
  powershell -ExecutionPolicy Bypass -File scripts/bench.ps1 my-run
} finally { nvidia-smi --reset-memory-clocks }
python scripts/compare.py old-run my-run
```

the script builds, requires tests to pass, requests a 900 mhz sm clock, and
records clock telemetry. memory is locked separately at 7001 mhz on the recorded
gpu to prevent state changes between cases. automatic-boost validation resets
both locks. use `-ClockMHz` for a different core target and establish
a new reference afterward. automatic clocks are restored when the run exits.
comparisons reject mismatched environments, incomplete suites, duplicate
cases, and clock samples outside the accepted range.

each run saves csv data, test output, environment details, and source/binary
hashes under `results/<label>/`. timings use cuda events and exclude allocation
and host/device copies. median, minimum, p90, and effective gflop/s are recorded.

</details>

## references

- [flashattention](https://arxiv.org/abs/2205.14135): io-aware attention with tiling and online softmax.
- [flashattention-2](https://tridao.me/publications/flash2/flash2.pdf): work partitioning across blocks and warps.
- [official implementation](https://github.com/Dao-AILab/flash-attention): the optimized library, separate from these kernels.