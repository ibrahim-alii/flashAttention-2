# benchmark evidence

each timing csv contains the original result rows for three causal and three
non-causal runs. the rows are gathered into one file per stage with their
run labels and values intact. the repeat ranges in the guide are the minimum
and maximum of the three run medians for each mask.

stages 00–10 use the matched windows series behind the readme chart. the qk
prototype uses its own historical windows run on normal boost. the optimization
guide also retains historical before/after tables from separate experiments.

## matched windows builds

the recorded build starts at commit
[`4e65e3a482e897bb78c9b8f501ec7693f61df505`](https://github.com/ibrahim-alii/flashAttention-2/tree/4e65e3a482e897bb78c9b8f501ec7693f61df505)
with the [captured build patch](matched-build.patch). the patch records the
default stage selection and source comments present during measurement.
all eleven builds use Release, sm_86, nvcc 13.3.73, and msvc 19.44.35229.0.
the [manifest](manifest.json) records the stage identifiers, executable hashes,
repeat statistics, and profiler capture metadata.

from a checkout at that commit, apply the captured patch, then build each
stage using its `stage` value from the manifest:

```powershell
git apply path/to/matched-build.patch
$stage = '10_fp16_tensor_cores'
$dir = "build/matched-headlines/$($stage.Substring(0, 2))"
cmake --preset default -B $dir "-DFA2_STAGE=$stage"
cmake --build $dir --config Release
$binary = Join-Path $dir 'Release/flashattn.exe'
& $binary --check-only --variant flash_v2
```

these are the recorded headline arguments. use a fresh csv path for each
round. the matched series rotated the order of stages across three rounds
on ac power at normal boost.

```powershell
& $binary --no-check --B 4 --H 8 --N 512 --d 64 --warmup 30 --iters 100 --csv causal-1.csv --label causal-1 --causal
& $binary --no-check --B 4 --H 8 --N 512 --d 64 --warmup 30 --iters 100 --csv non-causal-1.csv --label non-causal-1
```

the qk prototype used `09_tensor_cores` at commit
[`6935564`](https://github.com/ibrahim-alii/flashAttention-2/tree/693556429787ff31c3bfcb9f8c3215112905fa93)
with the same headline shape and iteration counts.

## profiler captures

each stage links to an original Nsight Compute report. these are historical
captures made separately from the matched timing runs. the manifest records
the capture checkout label, report hash, and profiled executable hash.
the checkout label is what the original launcher reported. the executable
hash identifies the measured build when the capture used a frozen binary
or an uncommitted checkout.

stages 00–06 use causal captures. stages 07–10 and the qk prototype use
non-causal captures. all use b=4, h=8, n=512, d=64 and one replayed launch
after 30 warmups. the early stages and qk prototype use the recorded
900/7001 mhz core and memory locks. stages 09 and 10 use normal boost.

```powershell
$sections = @(
  '--section','LaunchStats','--section','Occupancy','--section','SpeedOfLight',
  '--section','MemoryWorkloadAnalysis','--section','MemoryWorkloadAnalysis_Tables',
  '--section','SchedulerStats','--section','WarpStateStats','--section','SourceCounters',
  '--section','InstructionStats','--section','ComputeWorkloadAnalysis'
)
$mask = @('--causal')
ncu @sections --clock-control none --cache-control all --import-source on --launch-skip 30 --launch-count 1 -k flash_attention_v2_kernel -o profile $binary --no-check --variant flash_v2 --B 4 --H 8 --N 512 --d 64 --warmup 30 --iters 1 @mask
```

use `$mask = @()` for non-causal captures. the fp16 capture scripts used
`--kernel-name 'regex:flash_attention_v2_kernel'` as the kernel filter.
the profiler commands expect the matching executable and external GPU clock
settings from the manifest.
