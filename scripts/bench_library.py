#!/usr/bin/env python3
"""compare native fa2 with forced fp32 pytorch memory-efficient attention."""

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch.nn.attention import SDPBackend, sdpa_kernel

from compare import SUITE, load_gpu_samples
from verify_pytorch import pytorch_reference, read_output, write_tensor


def require_ac_power():
    if sys.platform != 'win32':
        raise RuntimeError('automatic ac verification currently requires windows')

    class PowerStatus(ctypes.Structure):
        _fields_ = [('ac', ctypes.c_ubyte), ('flag', ctypes.c_ubyte),
                    ('percent', ctypes.c_ubyte), ('reserved', ctypes.c_ubyte),
                    ('remaining', ctypes.c_uint32), ('full', ctypes.c_uint32)]

    status = PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) or status.ac != 1:
        raise RuntimeError('connect ac power before timing; --check-only remains available')


def reset_clocks():
    failures = []
    for option in ('--reset-gpu-clocks', '--reset-memory-clocks'):
        result = subprocess.run(['nvidia-smi', '-i', '0', option], capture_output=True, text=True)
        if result.returncode:
            failures.append(f'{option}: {result.stdout} {result.stderr}')
    if failures:
        raise RuntimeError('clock reset failed: ' + '; '.join(failures))


def summarize(samples):
    values = sorted(samples)
    if not values or not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError('timings must be finite and positive')
    return dict(median_ms=statistics.median(values), min_ms=values[0],
                p90_ms=values[math.ceil(.9 * len(values)) - 1])


def check_native_row(row, expected_checksum):
    actual = float(row['checksum'])
    if not math.isclose(actual, expected_checksum, rel_tol=1e-5, abs_tol=1e-3):
        raise RuntimeError('native benchmark did not use the validated inputs; rebuild the executable')
    return {name: float(row[name]) for name in ('median_ms', 'min_ms', 'p90_ms')}


def time_library(q, k, v, causal, warmup, iterations, backend=SDPBackend.EFFICIENT_ATTENTION):
    with sdpa_kernel(backend):
        for _ in range(warmup):
            functional.scaled_dot_product_attention(q, k, v, is_causal=causal, dropout_p=0.0)
            torch.cuda.synchronize()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(iterations):
            start.record()
            output = functional.scaled_dot_product_attention(q, k, v, is_causal=causal, dropout_p=0.0)
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop))
            del output
    return {**summarize(samples), 'samples_ms': samples}


def run(args):
    binary = args.binary.resolve(strict=True)
    if not args.check_only:
        require_ac_power()
    if os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('unset CUDA_VISIBLE_DEVICES so native, pytorch, and telemetry use gpu 0')
    if not torch.cuda.is_available():
        raise RuntimeError('cuda-enabled pytorch is required')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(status='running', clock_policy='check only' if args.check_only else args.clock_policy,
                  torch_version=torch.__version__, torch_cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0), backend='EFFICIENT_ATTENTION', dtype='fp32',
                  allow_tf32=False, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  cpu_threads=torch.get_num_threads(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cases=[])
    report['gpu_environment'] = subprocess.check_output(
        ['nvidia-smi', '-i', '0', '-q'], text=True)
    sampler = None
    sampler_file = None
    try:
        if not args.check_only:
            reset_clocks()
            if args.clock_policy == 'fixed':
                for option in ('--lock-memory-clocks=7001,7001', '--lock-gpu-clocks=900,900'):
                    subprocess.run(['nvidia-smi', '-i', '0', option], check=True, capture_output=True)
            sampler_file = (args.output / 'gpu-samples.csv').open('w')
            sampler = subprocess.Popen([
                'nvidia-smi', '-i', '0',
                '--query-gpu=timestamp,clocks.current.sm,clocks.current.memory,pstate,temperature.gpu,power.draw,power.limit,utilization.gpu',
                '--format=csv', '--loop-ms=100'], stdout=sampler_file, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
        with torch.inference_mode(), tempfile.TemporaryDirectory() as temporary:
            inputs = Path(temporary)
            for index, (b, h, n, d, causal, warmup, iterations) in enumerate(SUITE):
                if not args.check_only:
                    require_ac_power()
                shape = (b, h, n, d)
                torch.manual_seed(20260914 + index)
                tensors = [torch.randn(shape, dtype=torch.float32) for _ in range(3)]
                for name, tensor in zip(('Q', 'K', 'V'), tensors):
                    write_tensor(inputs / f'{name}.bin', tensor)
                command = [str(binary), '--variant', 'flash_v2', '--B', str(b), '--H', str(h),
                           '--N', str(n), '--d', str(d), '--input-dir', str(inputs)]
                if causal:
                    command.append('--causal')
                subprocess.run(command + ['--run-only', '--output', str(inputs / 'O.bin')],
                               check=True, capture_output=True, text=True)
                output = read_output(inputs / 'O.bin', shape)
                reference = pytorch_reference(*tensors, causal)
                torch.testing.assert_close(output, reference, atol=1e-4, rtol=1e-3)
                weights = (torch.arange(output.numel(), dtype=torch.int64) % 977 + 1).double()
                expected_checksum = (output.reshape(-1).double() * weights).sum().item()
                del weights
                gpu_tensors = [tensor.cuda() for tensor in tensors]
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    library = functional.scaled_dot_product_attention(
                        *gpu_tensors, is_causal=causal, dropout_p=0.0).cpu()
                torch.testing.assert_close(library, reference, atol=1e-4, rtol=1e-3)
                case = dict(B=b, H=h, N=n, d=d, causal=causal, warmup=warmup, iterations=iterations,
                            input_sha256={name: hashlib.sha256((inputs / f'{name}.bin').read_bytes()).hexdigest()
                                          for name in ('Q', 'K', 'V')},
                            native_max_abs=(output-reference).abs().max().item(),
                            library_max_abs=(library-reference).abs().max().item(), repeats=[])
                case['validated_native_checksum'] = expected_checksum
                report['cases'].append(case)
                print(f'correctness passed: b={b} h={h} n={n} d={d} causal={causal}', flush=True)
                if not args.check_only:
                    for repeat in range(3):
                        require_ac_power()
                        pair = {}
                        order = ('native', 'library') if repeat % 2 == 0 else ('library', 'native')
                        for implementation in order:
                            require_ac_power()
                            if implementation == 'library':
                                pair['library'] = time_library(*gpu_tensors, causal, warmup, iterations)
                            else:
                                csv_path = args.output / f'case-{index}-repeat-{repeat}.csv'
                                timed = subprocess.run(command + ['--no-check', '--warmup', str(warmup),
                                    '--iters', str(iterations), '--csv', str(csv_path), '--label', 'library-reference'],
                                    check=True, capture_output=True, text=True)
                                (args.output / f'case-{index}-repeat-{repeat}.txt').write_text(timed.stdout, encoding='utf-8')
                                with csv_path.open(encoding='utf-8', newline='') as handle:
                                    row, = list(csv.DictReader(handle))
                                pair['native'] = check_native_row(row, expected_checksum)
                                case['native_math_profile'] = row['dtype']
                            require_ac_power()
                        case['repeats'].append(pair)
                    for implementation in ('native', 'library'):
                        case[f'{implementation}_median_ms'] = statistics.median(
                            pair[implementation]['median_ms'] for pair in case['repeats'])
                        operations = 4 * b * h * n * n * d * (0.5 if causal else 1)
                        case[f'{implementation}_gflops'] = operations / (case[f'{implementation}_median_ms'] * 1e6)
                    case['native_over_library_time_ratio'] = case['native_median_ms'] / case['library_median_ms']
                    print(f"native {case['native_median_ms']:.5f} ms; library {case['library_median_ms']:.5f} ms", flush=True)
                del gpu_tensors, library, output, reference, tensors
                torch.cuda.empty_cache()
        report['status'] = 'correctness passed; timing pending' if args.check_only else 'complete'
        if hashlib.sha256(binary.read_bytes()).hexdigest() != report['binary_sha256']:
            raise RuntimeError('native binary changed during the run')
        if not args.check_only:
            require_ac_power()
            report['ac_verified_at_measurement_boundaries'] = True
    except Exception as error:
        report.update(status='failed; do not use partial timings', error=str(error))
        raise
    finally:
        if sampler is not None:
            if sampler.poll() is None:
                sampler.terminate()
            sampler.wait()
        if sampler_file is not None:
            sampler_file.close()
        if sampler is not None and report['status'] == 'complete':
            try:
                telemetry = load_gpu_samples(args.output / 'gpu-samples.csv')
                if not telemetry:
                    raise ValueError('missing gpu telemetry')
                if args.clock_policy == 'fixed':
                    active = [row for row in telemetry if int(row['utilization.gpu [%]'].split()[0]) >= 90]
                    if not active or any(abs(int(row['clocks.current.sm [MHz]'].split()[0])-900) > 18 or
                                         int(row['clocks.current.memory [MHz]'].split()[0]) != 7001 for row in active):
                        raise ValueError('fixed clock telemetry does not match 900/7001 mhz')
            except (SystemExit, ValueError, OSError) as error:
                report.update(status='failed; invalid gpu telemetry', error=str(error))
        try:
            if not args.check_only:
                reset_clocks()
                report['both_clock_locks_reset'] = True
        except (OSError, RuntimeError, subprocess.SubprocessError):
            report['status'] = 'failed; clock reset failed'
            raise
        finally:
            (args.output / 'library.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if report['status'].startswith('failed'):
        raise RuntimeError(report['status'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('build/Release/flashattn.exe'))
    parser.add_argument('--output', type=Path, required=True, help='new results directory')
    parser.add_argument('--check-only', action='store_true', help='validate all seven shapes without timing')
    parser.add_argument('--clock-policy', choices=('boost', 'fixed'), default='boost')
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, RuntimeError, AssertionError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    main()
