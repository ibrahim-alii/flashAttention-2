#!/usr/bin/env python3
"""Measure a native stage and forced PyTorch 2.5 attention backends."""

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench_library import check_native_row, require_ac_power, time_library
from compare import SUITE
from verify_pytorch import pytorch_reference, read_output, write_tensor


@torch.inference_mode()
def run(binary, output, flash, stage):
    stage_name, native_dtype = {
        '08': ('08_subwarp_tiling', 'fp32'),
        '10': ('10_fp16_tensor_cores', 'fp16_tensor_fp32_accum'),
    }[stage]
    native_key = 'native_fp32' if stage == '08' else 'native_tensor_fp16'
    if not torch.__version__.split('+')[0].startswith('2.5.') or not torch.cuda.is_available():
        raise RuntimeError('a cuda-enabled pytorch 2.5 build is required')
    if flash and not torch.backends.cuda.is_flash_attention_available():
        raise RuntimeError('this pytorch build lacks the flashattention backend')
    if sys.platform == 'win32':
        require_ac_power()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(torch_version=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                  platform=platform.platform(), allow_tf32=False, native_stage=stage_name,
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), cases=[])
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        for index, (b, h, n, d, causal, warmup, iterations) in enumerate(SUITE):
            shape = (b, h, n, d)
            torch.manual_seed(20260914 + index)
            inputs = [torch.randn(shape, dtype=torch.float32) for _ in range(3)]
            hashes = {}
            for name, tensor in zip(('Q', 'K', 'V'), inputs):
                fixture = directory / f'{name}.bin'
                write_tensor(fixture, tensor)
                hashes[name] = hashlib.sha256(fixture.read_bytes()).hexdigest()
            command = [str(binary), '--variant', 'flash_v2', '--B', str(b), '--H', str(h),
                       '--N', str(n), '--d', str(d), '--input-dir', str(directory)]
            if causal:
                command.append('--causal')
            result_file = directory / 'output.bin'
            result_file.unlink(missing_ok=True)
            subprocess.run(command + ['--run-only', '--output', str(result_file)],
                           check=True, capture_output=True, text=True)
            native = read_output(result_file, shape)
            weights = (torch.arange(native.numel(), dtype=torch.int64) % 977 + 1).double()
            checksum = (native.reshape(-1).double() * weights).sum().item()
            del weights
            reference = pytorch_reference(*inputs, causal)
            native_reference = reference
            if stage == '10':
                native_reference = pytorch_reference(*(t.half().float() for t in inputs), causal)
            torch.testing.assert_close(native, native_reference,
                                       atol=5e-4 if stage == '10' else 1e-4, rtol=1e-3)
            variants = dict(efficient_fp32=(SDPBackend.EFFICIENT_ATTENTION, inputs))
            if flash:
                variants['flash_fp16'] = (SDPBackend.FLASH_ATTENTION, [t.half() for t in inputs])
            errors = {native_key: (native - native_reference).abs().max().item()}
            gpu_inputs = {}
            for name, (backend, tensors) in variants.items():
                gpu_inputs[name] = [t.cuda() for t in tensors]
                with sdpa_kernel(backend):
                    actual = functional.scaled_dot_product_attention(
                        *gpu_inputs[name], is_causal=causal, dropout_p=0.0).cpu().float()
                if backend == SDPBackend.FLASH_ATTENTION:
                    # Use the rounded inputs in the higher-precision reference.
                    expected = pytorch_reference(*(t.float() for t in tensors), causal)
                    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-3)
                else:
                    expected = reference
                    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)
                errors[name] = (actual - expected).abs().max().item()

            runs = {name: [] for name in [native_key, *variants]}
            for repeat in range(3):
                if sys.platform == 'win32':
                    require_ac_power()
                order = list(runs) if repeat % 2 == 0 else list(reversed(runs))
                for name in order:
                    if name == native_key:
                        csv_path = directory / f'case-{index}-repeat-{repeat}.csv'
                        timed = subprocess.run(command + ['--no-check', '--warmup', str(warmup),
                            '--iters', str(iterations), '--csv', str(csv_path), '--label', 'pytorch25'],
                            check=True, capture_output=True, text=True)
                        if f'fa2 stage: {stage_name}' not in timed.stdout.splitlines():
                            raise RuntimeError(f'expected native stage {stage_name}')
                        with csv_path.open(newline='', encoding='utf-8') as handle:
                            row, = list(csv.DictReader(handle))
                        if row['dtype'] != native_dtype:
                            raise RuntimeError(f'expected {native_dtype} native timing')
                        runs[name].append(check_native_row(row, checksum))
                    else:
                        runs[name].append(time_library(*gpu_inputs[name], causal, warmup, iterations,
                                                       backend=variants[name][0]))
            medians = {name: statistics.median(r['median_ms'] for r in repeats)
                       for name, repeats in runs.items()}
            report['cases'].append(dict(B=b, H=h, N=n, d=d, causal=causal, warmup=warmup,
                                        iterations=iterations, input_sha256=hashes,
                                        max_abs_error=errors, medians_ms=medians, repeats=runs))
            print(f'n={n} d={d} causal={causal} {medians}', flush=True)
    with output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('08', '10'), default='08')
    parser.add_argument('--flash', action='store_true', help='also require and measure the fp16 flash backend')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('use a new output file')
    run(args.binary.resolve(strict=True), args.output, args.flash, args.stage)


if __name__ == '__main__':
    main()
