#!/usr/bin/env python3
"""Convert an exported Microduck ONNX policy to OpenVINO IR and benchmark Intel devices.

Usage:
    uv run --extra intel scripts/export_openvino.py output.onnx
    uv run --extra intel scripts/export_openvino.py output.onnx --devices CPU GPU NPU --fp16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mjlab_microduck.intel.openvino import export_onnx_to_openvino


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert a Microduck ONNX policy (65->15 or 61->14) to OpenVINO IR (.xml + .bin)."
    )
    parser.add_argument("onnx", type=Path, help="Input ONNX policy produced by scripts/export.py")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output OpenVINO IR .xml path (default: <onnx_stem>.xml alongside the ONNX)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Compress weights to FP16 in the saved OpenVINO IR",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["CPU", "GPU", "NPU"],
        help="OpenVINO devices to benchmark if available (default: CPU GPU NPU)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=200,
        help="Benchmark iterations per device (default: 200)",
    )
    parser.add_argument(
        "--no-parity-check",
        action="store_true",
        help="Skip ONNX Runtime vs OpenVINO numerical parity check",
    )
    args = parser.parse_args()

    summary = export_onnx_to_openvino(
        args.onnx,
        out_xml=args.out,
        fp16=args.fp16,
        devices=tuple(args.devices),
        benchmark_iters=args.iters,
        check_parity=not args.no_parity_check,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
