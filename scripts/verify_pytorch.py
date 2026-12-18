#!/usr/bin/env python3
"""Validate CUDA attention variants against PyTorch's math SDPA backend."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from compare import SUITE

import torch
import torch.nn.functional as functional
from torch.nn.attention import SDPBackend, sdpa_kernel


CASES = (
    (1, 2, 17, 32, False),
    (1, 2, 33, 32, True),
    (1, 2, 65, 64, False),
    (1, 2, 65, 64, True),
    (2, 3, 33, 128, True),
) + tuple(case[:5] for case in SUITE)
VARIANTS = ("naive", "flash_v1", "flash_v2")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path("build/Release/flashattn.exe"),
        help="flashattn executable (default: build/Release/flashattn.exe)",
    )
    parser.add_argument(
        "--variant",
        choices=(*VARIANTS, "all"),
        default="all",
        help="variant to validate (default: all)",
    )
    parser.add_argument("--fp16-inputs", action="store_true", help="compare flash_v2 against fp16-rounded inputs")
    parser.add_argument("--fp16-weights", action="store_true", help="allow rounding of flash_v2 weights to fp16")
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    return parser.parse_args()


def write_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.write_bytes(tensor.detach().cpu().contiguous().numpy().tobytes())


def read_output(path: Path, shape: tuple[int, int, int, int]) -> torch.Tensor:
    expected_values = math.prod(shape)
    expected_bytes = expected_values * 4
    if not path.is_file() or path.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"{path} has {path.stat().st_size if path.exists() else 0} bytes; "
            f"expected {expected_bytes}"
        )
    raw = torch.from_file(str(path), shared=False, size=expected_values,
                          dtype=torch.float32)
    return raw.reshape(shape)


def pytorch_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    # Force the unfused math implementation so this is an independent oracle.
    with sdpa_kernel(SDPBackend.MATH):
        # Validate full benchmark shapes one batch at a time to fit the 6 GiB GPU.
        return torch.cat([
            functional.scaled_dot_product_attention(
                qb.cuda(), kb.cuda(), vb.cuda(), dropout_p=0.0, is_causal=causal
            ).cpu()
            for qb, kb, vb in zip(q.split(1), k.split(1), v.split(1))
        ])


def run_case(
    binary: Path,
    variant: str,
    shape: tuple[int, int, int, int],
    causal: bool,
    atol: float,
    rtol: float,
    case_index: int,
    max_shift: bool = False,
    underflow: bool = False,
    fp16_inputs: bool = False,
) -> bool:
    b, h, n, d = shape
    torch.manual_seed(20260914 + case_index)
    q = torch.randn(shape, dtype=torch.float32)
    k = torch.randn(shape, dtype=torch.float32)
    v = torch.randn(shape, dtype=torch.float32)
    if max_shift:
        # A late tile changes the running maximum; causal rows also encounter fully masked tiles.
        q.fill_(1.0)
        k[..., :32, :].fill_(-16.0)
        k[..., 32:64, :].zero_()
        k[..., 64:, :].fill_(16.0)
    if underflow:
        q.zero_()
        k.zero_()
        v.zero_()
        q[..., 0] = math.sqrt(d)
        k[..., 1, 0] = -90.0
        v[..., 1, :] = 1e38
        # a tiny probability still matters when multiplied by a large value.
        scores = q.double() @ k.double().transpose(-1, -2) / math.sqrt(d)
        if causal:
            scores.masked_fill_(torch.ones(n, n, dtype=torch.bool).triu(1), -math.inf)
        reference = (torch.softmax(scores, dim=-1) @ v.double()).float()
    else:
        reference_inputs = (t.half().float() for t in (q, k, v)) if fp16_inputs else (q, k, v)
        reference = pytorch_reference(*reference_inputs, causal)

    with tempfile.TemporaryDirectory(prefix="flashattn-pytorch-") as temporary:
        input_dir = Path(temporary)
        output_path = input_dir / "O.bin"
        write_tensor(input_dir / "Q.bin", q)
        write_tensor(input_dir / "K.bin", k)
        write_tensor(input_dir / "V.bin", v)
        command = [
            str(binary), "--variant", variant, "--B", str(b), "--H", str(h),
            "--N", str(n), "--d", str(d), "--input-dir", str(input_dir),
            "--output", str(output_path), "--run-only",
        ]
        if causal:
            command.append("--causal")
        if fp16_inputs and underflow:
            rejected = subprocess.run(command, capture_output=True, text=True)
            passed = rejected.returncode != 0 and "fp16 inputs must be finite" in rejected.stderr
            print(f"flash_v2 out-of-range fp16 input rejected: {passed}")
            return passed
        subprocess.run(command, check=True)
        output = read_output(output_path, shape)

    absolute = (output - reference).abs()
    max_abs = absolute.max().item()
    max_rel = (absolute / reference.abs().clamp_min(1e-8)).max().item()
    passed = torch.allclose(output, reference, atol=atol, rtol=rtol)
    print(
        f"{variant:9s} B={b} H={h} N={n} d={d} causal={causal} max_shift={max_shift} underflow={underflow} "
        f"max_abs={max_abs:.3e} max_rel={max_rel:.3e} "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return passed


def main() -> int:
    args = parse_args()
    if not args.binary.is_file():
        print(f"error: executable not found: {args.binary}", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("error: PyTorch CUDA is required for this validator", file=sys.stderr)
        return 2

    torch.backends.cuda.matmul.allow_tf32 = False

    variants = VARIANTS if args.variant == "all" else (args.variant,)
    succeeded = True
    for variant in variants:
        half_inputs = args.fp16_inputs and variant == "flash_v2"
        atol = max(args.atol, 5e-4) if args.fp16_weights and variant == "flash_v2" else args.atol
        for case_index, (b, h, n, d, causal) in enumerate(CASES):
            succeeded &= run_case(
                args.binary, variant, (b, h, n, d), causal,
                atol, args.rtol, case_index, fp16_inputs=half_inputs,
            )
        for d in (32, 64, 128):
            for causal in (False, True):
                succeeded &= run_case(
                    args.binary, variant, (1, 2, 65, d), causal,
                    atol, args.rtol, len(CASES) + d + int(causal), max_shift=True, fp16_inputs=half_inputs,
                )
        for causal in (False, True):
            succeeded &= run_case(
                args.binary, variant, (1, 1, 2, 64), causal,
                atol, args.rtol, len(CASES), underflow=True, fp16_inputs=half_inputs,
            )
    return 0 if succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
