# flash attention optimizations

this guide follows the cumulative kernels in `src/fa2/` and the fp16 stages.
the original tensor qk prototype is recorded separately from stage 10. [the readme](README.md#the-flash-attention-formula) explains
the attention formula and online softmax.

quick links: [baseline](#what-already-existed-in-the-baseline) ·
[latency chart](#latency-progression) ·
[profile metrics](#profile-metrics) ·
[accepted changes](#register-residency-and-compile-time-specialization) ·
[tensor trial](#tensor-core-qk-prototype) ·
[stage 09](#stage-09-fp16-input-staging) · [stage 10](#stage-10-fp16-tensor-cores)

## how to read the results

- headline shape: b=4, h=8, n=512, d=64, in both modes. stages 09 and 10 use
  fp16 inputs internally. earlier stages use fp32.
- headline timings: normal boost, 30 warmups, 100 timed iterations, median of
  three run medians. native runs interleave naive, fa1, and fa2.
- the [readme results](README.md#results) come from one fresh windows benchmark
  series across stages 00 through 10. all stages use the same fixture seeds,
  ordering protocol, build tools, and timing settings. during high gpu
  utilization, sampled memory clocks stayed at 7001 mhz and core clocks
  ranged from 1387 to 1942 mhz.
- the stage tables below preserve the original before/after experiments.
  controls differ slightly between experiments at normal boost.
- lower milliseconds mean less time. gflop/s in the readme counts the two
  matrix products while timing the whole attention calculation.
- historical profiler captures include fixed-clock runs. the fp16 captures
  use normal boost. latency tables use unprofiled cuda-event measurements.

original acceptance runs for some early changes used n=2048 causal. their
larger-shape counters are labeled below; the headline tables here use n=512.
the local `OPTIMIZATION_RESULTS.md` retains those original runs, fixed-clock
comparisons, checks, raw artifact paths, and rejected variants.

## latency progression

![causal and non-causal fa2 latency by descriptive optimization name](assets/optimizations/latency-progression.svg)

each point compares causal latency with non-causal latency. lower-left is
faster in both modes. both axes are logarithmic, making the early and later
changes visible together. close changes share labels; the tables below keep
their separate results.

blue marks accepted implementations, an outlined point marks the baseline,
and a red cross marks the rejected tensor trial. the connecting line follows
fp32 implementation order. the readme includes the newer fp16 stages.

## profile metrics

![four before/after profiler comparisons, including the tensor regression](assets/optimizations/profile-changes.svg)

each panel has its own metric and matched control. lower counts can indicate
less work, but the complete kernel must also become faster. the tensor trial
is included because a rejected idea helps explain the final design.

## what already existed in the baseline

[baseline source](src/fa2/00_baseline.cu)

| feature | existing behavior |
|---|---|
| fused tiling | stream k/v through shared memory without storing full score or probability matrices |
| online softmax | maintain a running maximum, denominator, and output numerator |
| final-only normalization | divide the output numerator by the denominator once, after all tiles |
| query ownership | each warp owns its query row, with no cross-warp output reduction |
| parallelism | distribute batch, heads, and query tiles across blocks |
| coalesced k/v loads | neighboring threads load neighboring input elements |
| causal masking | replace future scores with negative infinity before softmax |

these are baseline features, not additional measured improvements. the score
tile already had a per-thread array; whether that array stayed in registers
depended on code generation. the first change addresses that distinction.

the original fa2 was slower than our naive attention at the headline shape.
avoiding full intermediate matrices did not remove local-array traffic or
duplicated scalar work. both are educational kernels, not optimized-library
implementations.

## register residency and compile-time specialization

[source](src/fa2/01_register_residency.cu)

**before:** runtime array indexing caused score and query/output fragments to
use local memory. local traffic accounted for 92.34% of l1/tex sectors in the
baseline profile.

**change:** specialize the head dimension for d=32/64/128 and unroll fragment
accesses. constant indices let the compiler keep those arrays in registers.
the tile sizes and attention math stay the same.

**why:** local reads and writes were visible in nsight at the array accesses.
removing that traffic was a measured target.

| normal boost | baseline, ms | register residency, ms |
|---|---:|---:|
| causal | 8.023 | 3.511 |
| non-causal | 8.530 | 3.616 |

**proof:** captured local loads, stores, and sectors fall to zero. the compiler
stack frame falls from 160 bytes to zero. registers rise from 56 to 80 per
thread, while achieved occupancy falls from 65.84% to 49.28%.

![before: red boxes identify local-memory traffic and the array instructions](assets/optimizations/register-before.svg)

![after: red boxes identify zero local-load and local-store counters](assets/optimizations/register-after.svg)

lower occupancy is acceptable here because latency improves.
specialization also changes loop/address overhead, so the entire speedup cannot
be attributed to local memory alone. later cumulative kernels can spill again.

## online-softmax simplification

[source](src/fa2/02_online_softmax.cu)

**before:** calculate tile weights relative to the tile maximum, then multiply
the tile denominator and weighted values by a separate scale before merging.

**change:** calculate tile weights relative to the updated running maximum
directly. the tile contribution is already on the right scale. the old running
denominator and output numerator still need their rescale factor.

**why:** remove a redundant exponential and tile rescaling from the softmax
update described in the readme. online softmax itself was already present.

| normal boost | register residency, ms | simplified update, ms |
|---|---:|---:|
| causal | 3.511 | 3.524 |
| non-causal | 3.616 | 3.587 |

**proof:** static exponential instruction sites fall from 34 to 33; registers
fall from 80 to 79. these are compiled instruction sites, not dynamic counts.

the matched headline series has a small
non-causal gain and no causal gain. the original d=128 guard was 0.2% slower.
a separate lane-owned score/softmax trial was rejected: its screening run was
6.14% slower despite fewer exponentials and higher occupancy.

## 2d register tiling

[source](src/fa2/03_register_tiling.cu)

**before:** each warp computes one query row. different query rows repeat
shared-memory loads of the same k/v values.

**change:** each warp computes two query rows, keeping separate query/output
fragments and softmax state. loaded k/v values serve both rows. eight warps
now cover 16 query rows per block instead of eight.

**why:** increase reuse inside the block. the k/v input loads were already
coalesced; this change reduces how often data is loaded and consumed.

| normal boost | simplified update, ms | register tiling, ms |
|---|---:|---:|
| causal | 3.524 | 2.888 |
| non-causal | 3.587 | 3.006 |

**proof:** non-causal shared-load instructions fall from 33,554,432 to
16,777,216. global-load requests fall from 4,227,072 to 2,129,920.
local loads and stores remain zero in this capture.

more query/output state uses more registers and lowers
occupancy, but reusing k/v reduces the measured latency.

## causal tile skipping

[source](src/fa2/04_causal_tile_skipping.cu)

**before:** visit every k/v tile, then mask scores belonging to future keys.
fully future tiles cannot contribute, yet still incur loads and score work.

**change:** stop the tile loop at the last tile needed by any query in the
block. keep elementwise masking for the tile crossing the causal boundary.

**why:** avoid work whose contribution is known to be zero. non-causal attention
needs all keys, so it has no corresponding tiles to skip.

| normal boost | register tiling, ms | tile skipping, ms |
|---|---:|---:|
| causal | 2.888 | 1.603 |
| non-causal | 3.006 | 3.005 |

**proof:** in the n=2048 causal profile, shared-load instructions fall from
268,435,456 to 136,314,880, about 49% fewer. non-causal load counts stay unchanged.

the causal gain is measured; the non-causal difference is
too small to claim a useful gain. compute sol also falls in the causal profile
because less work executes, showing why sol alone is not the acceptance test.

## async k/v staging and double buffering

[source](src/fa2/05_double_buffering.cu)

**before:** load a tile through registers into shared memory, then compute it.
the next tile is not being loaded while the current tile is consumed.

**change:** use 16-byte async global-to-shared copies. for d=32/64, alternate
between two shared buffers so the next tile can load during current-tile work.
d=128 uses one async buffer to limit shared-memory use.

**why:** reduce copy requests and intermediate register staging, and allow
load/compute overlap where the resource cost pays off.

| normal boost | tile skipping, ms | async staging, ms |
|---|---:|---:|
| causal | 1.603 | 1.472 |
| non-causal | 3.005 | 2.774 |

**proof:** non-causal aggregate global-load requests fall from 2,129,920 to
557,056; direct global-to-shared requests rise from zero to 524,288. shared-load
instructions stay at 16,777,216. logical k/v input bytes are unchanged.

d=64 shared memory rises
from 16 to 32 kib. forcing two buffers at d=128 regressed its screening result
by 13.68%, so that option was rejected. the selected d=128 path has a 24-byte
spill frame but improves its original full-suite guard by 8.76%.

the gain combines wider async copies and buffering; it does not isolate
double buffering alone.

## warp all-reduce

[source](src/fa2/06_warp_all_reduce.cu)

**before:** five downward shuffle steps reduce a score into lane zero, then
another shuffle broadcasts the result to every lane.

**change:** use five butterfly shuffle steps. every lane finishes with the
sum, removing the separate broadcast.

**why:** the preceding non-causal capture executed 50,331,648 shuffle
instructions. removing one repeated communication step targets that work.

| normal boost | async staging, ms | warp all-reduce, ms |
|---|---:|---:|
| causal | 1.472 | 1.332 |
| non-causal | 2.774 | 2.500 |

**proof:** executed shuffles fall to 41,943,040, 16.67% fewer. shared-load
instructions stay unchanged, with 128 registers and no d=64 local traffic.

the gain comes with the same ownership and memory layout.
24 finite-input comparisons were bitwise identical to the preceding kernel;
the recorded accuracy and sanitizer checks also pass.

## base-2 softmax

[source](src/fa2/07_base2_softmax.cu)

**before:** the natural exponential path repeatedly converts arguments to
base 2 inside the softmax work.

**change:** fold the conversion into the score scale once per launch and
track maxima in those units. use the identity $e^x=2^{x\log_2(e)}$ for both
new weights and old-state rescaling.

**why:** remove repeated multiplies without changing the softmax operation.
the denominator and output numerator must use the same converted scale.

| normal boost | warp all-reduce, ms | base-2 softmax, ms |
|---|---:|---:|
| causal | 1.342 | 1.320 |
| non-causal | 2.494 | 2.457 |

**proof:** non-causal multiply instructions fall from 34,373,632 to
25,722,880. shuffle and special-function instruction counts stay unchanged.

a flush-to-zero variant
lost tiny weights that mattered when multiplied by large values, so it was
rejected. all seven final full-suite fa2 cases improve, with a small headline
gain of about 1.5% non-causal and 1.7% causal.

## subwarp query tiling

[source](src/fa2/08_subwarp_tiling.cu)

**before:** a 32-lane warp owns two query rows, duplicating score/softmax work
across all its lanes. each block covers 16 query rows.

**change:** split each warp into two independent 16-lane groups, each owning
two queries. the block now covers 32 query rows using the same shared k/v tile.

**why:** reduce duplicated softmax work and reduction steps while increasing
query reuse of each k/v tile. this refines the existing query partitioning.

| normal boost | base-2 softmax, ms | subwarp tiling, ms |
|---|---:|---:|
| causal | 1.327 | 0.795 |
| non-causal | 2.452 | 1.455 |

![paired subwarp before/after results with three repeats in each policy](assets/optimizations/subwarp-latency.png)

**proof:** non-causal shuffles fall from 41,943,040 to 16,777,216.
special-function instructions halve; shared-load instructions stay unchanged.
the reduction takes four shuffle steps instead of five.

paired boost latency falls 40.12% causal and 40.66%
non-causal; all seven full-suite fa2 cases improve. this introduces 24-byte
and 88-byte compiler spill frames at d=64 and d=128. measured local traffic is
accepted because the complete kernels are faster.

the readme's latest subwarp row uses the fresh tensor comparison control,
0.797 ms causal and 1.452 ms non-causal. those are separate runs of this same
accepted implementation, not another optimization.

## tensor-core qk prototype

[experimental source](https://github.com/ibrahim-alii/flashAttention-2/blob/perf/fa2-tensor-cores/src/fa2/09_tensor_cores.cu)

**before:** scalar fp32 computes both qk and pv in the accepted subwarp kernel.

**change:** use wmma for qk, combining three tf32 products with fp32
accumulation. softmax and pv remain fp32. changed query ownership and a shared
score tile connect the tensor result to the existing scalar work.

**why:** test tensor hardware on the score product while retaining the tested
fp32 error limits. this is an experiment, not a complete tensor-core fa2 path.

| normal boost | subwarp control, ms | tensor qk, ms |
|---|---:|---:|
| causal | 0.79667 | 0.82830 |
| non-causal | 1.45203 | 1.48685 |

![tensor qk before/after latency, including individual repeat medians](assets/optimizations/tensor-latency.png)

| non-causal n=512 profile | subwarp control | tensor qk |
|---|---:|---:|
| compute / memory sol | 86.54% | 47.98% |
| achieved occupancy | 32.60% | 8.32% |
| shared-load bank conflicts | 3,744 | 16,515,345 |
| executed hmma instructions | 0 | 3,145,728 |

![tensor qk capture: red boxes identify low sol and the remaining scalar pv load](assets/optimizations/tensor-sol.svg)

**result:** rejected as the default. it passes 60 reference cases, 24 extra
accuracy cases, 90 boundary cases, and eight sanitizer runs, with no measured
allocation leaks. however, boost latency rises 3.97% causal and 2.40%
non-causal. all seven fixed-clock regression cases are slower; n=1024 d=128
takes 3.08 times as long.

**interpretation:** more shared-memory conflicts and fewer resident warps
are likely contributors. the profiles do not isolate a single cause. fewer
scalar operations or the presence of hmma instructions do not prove a speedup.

## stage 09 fp16 input staging

[shared stage 08/09 source](src/fa2/08_subwarp_tiling.cu)

**change:** pack q/k/v to fp16 before attention. the existing kernel keeps the
same tiles, async copies, fp32 math, and fp32 output. at d=64 and d=128 the
shared k/v allocation drops from 32 to 16 kib per block.

**why:** smaller inputs reduce the amount of data the kernel needs to move
and give the next stage packed fp16 values for tensor-core instructions.

| paired windows boost | stage 08, ms | stage 09, ms |
|---|---:|---:|
| causal | 0.835 | 0.825 |
| non-causal | 1.483 | 1.464 |

**proof:** nsight reports 128 registers per thread and about 33% achieved
occupancy for both stages. tensor activity is zero. the small kernel gain is
less than the roughly 0.09 ms packing cost for fp32 inputs. cpu and pytorch
checks use fp16-rounded inputs to measure the arithmetic separately.

![stage 09 nsight compute summary](assets/optimizations/stage09-nsight.png)

## stage 10 fp16 tensor cores

[source](src/fa2/10_fp16_tensor_cores.cu)

**change:** build on stage 09's packed inputs, async k/v copies, causal tile
skipping, and online softmax. change the warp layout for tensor cores and
use them for both qk and pv with fp32 accumulation. scores
and softmax weights stay in registers between products. the key/value tile
shrinks from 32 to 16 rows. d=64 uses two k/v buffers and d=128 uses one.

**why:** the earlier qk-only prototype used three tf32 products, wrote its
scores to shared memory, and left pv on scalar cores. stage 10 uses fp16
for both products and avoids that intermediate shared-memory transfer.

| paired windows boost | stage 09, ms | stage 10, ms | speedup |
|---|---:|---:|---:|
| causal | 0.812 | 0.192 | 4.23× |
| non-causal | 1.452 | 0.272 | 5.34× |
| n=1024 d=128 causal | 5.884 | 0.871 | 6.75× |
| n=1024 d=128 non-causal | 9.530 | 1.714 | 5.56× |
| n=2048 d=64 causal guard | 11.043 | 1.670 | 6.61× |

the repeated headline and d=128 medians use three alternating runs on ac
power at normal boost. the causal guard uses the full suite with 10 warmups
and 20 timed iterations. all seven suite shapes improve. input packing is
timed separately. the stage 09 control here was measured again alongside
stage 10, so it differs slightly from the stage 08/09 results above.

| nsight, n=512 d=64 non-causal | stage 09 | stage 10 |
|---|---:|---:|
| registers per thread | 128 | 95 |
| dynamic shared memory per block | 16 kib | 8 kib |
| resident block limit from registers | 2 | 5 |
| achieved occupancy | 32.59% | 36.44% |
| fp16 tensor pipeline active cycles | 0% | 17.08% |
| local-memory load/store sectors | 491,352 / 98,304 | 0 / 0 |
| shared-load bank conflicts | 0 | 6,815,744 |

**proof:** tensor instructions execute in stage 10 and the profiled local
loads and stores disappear. the smaller blocks increase the resident block
limit, while achieved occupancy rises by about four percentage points.
nsight also shows contention on shared loads. the replay clocks differ in
the screenshots, so the timing table uses separate unprofiled measurements.

![stage 10 nsight compute summary and shared-load findings](assets/optimizations/stage10-nsight.png)

**correctness:** five test targets and eight sanitizer checks pass. rounding
the softmax weights for pv increases the largest measured pytorch reference
difference to 0.0004132. stage 10 uses an absolute tolerance of 0.0005,
while keeping the relative tolerance at 0.001. outputs stay fp32.

the [pytorch 2.5.1 results](README.md#pytorch-251-control) compare stage 10 with
forced fp32 efficient sdpa and fp16 flashattention on the same gpu in wsl.


### matched long-sequence guard

the same windows rerun included a causal n=2048, d=64 guard for stages 08
through 10, with b=4, h=8, 10 warmups, and 20 timed iterations. these are
single-run medians. the headline comparisons use three runs.

| stage 08, ms | stage 09, ms | stage 10, ms |
|---:|---:|---:|
| 13.141 | 12.626 | 1.648 |

## paper and implementation scope

the [fa2 paper](https://tridao.me/publications/flash2/flash2.pdf) motivates
reducing non-matmul work and improving block/warp partitioning. its published
results use a different implementation and hardware setup. our scalar fp32
timings are measured locally, not predictions from the paper.

coalescing, multi-head support, online softmax, and baseline warp partitioning
are already implemented. extra ptx or shared-memory changes are future
experiments only if profiling identifies a useful target.

the presentation follows the measured progression in
[simon boehm's matmul worklog](https://siboehm.com/articles/22/CUDA-MMM).
for a later view of hardware limits, a
[roofline plot](https://developer.nvidia.com/blog/accelerating-hpc-applications-with-nsight-compute-roofline-analysis/)
can place measured throughput against arithmetic intensity. no roofline is
drawn here: it needs the appropriate operation and byte counters, not just
the readme's effective gflop/s or sol percentages.
