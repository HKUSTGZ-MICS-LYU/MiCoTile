#!/usr/bin/env python3
"""Batch benchmark MiCoTile models and write parseable reports.

Example:
    python ext/MiCoTile/benchmarks/benchmark_ops.py \
        --models lenet_mnist mobilenetv2_cifar100 \
        --weight-q 4 --act-q 8 --output output/micotile/benchmark.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

_MICOTILE_PARENT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _MICOTILE_PARENT.parent if _MICOTILE_PARENT.name == "ext" else _MICOTILE_PARENT
for _p in (str(_REPO_ROOT), str(_MICOTILE_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from MiCoTile import MiCoTileGen
from MiCoTile.benchmarking import write_report_csv, write_report_json
from models.model_zoo import from_zoo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run MiCoTile e2e benchmarks")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--weight-q", type=int, default=4)
    parser.add_argument("--act-q", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default="output/micotile/benchmark.json")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--int8-gemm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--activation-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse INT8 activation quantization for repeated live tensors.",
    )
    parser.add_argument(
        "--fuse-activation-quant",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fuse q8 activation quantization into TileLang INT8 Linear kernels.",
    )
    args = parser.parse_args(argv)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    reports = []
    for model_name in args.models:
        model, _, test_loader = from_zoo(model_name)
        model.to(device).eval()
        n_layers = model.n_layers
        model.set_qscheme([[args.weight_q] * n_layers, [args.act_q] * n_layers])
        example_input = next(iter(test_loader))[0].to(device)

        t0 = time.perf_counter()
        tile_module = MiCoTileGen().generate(
            model,
            example_input=example_input,
            use_int8_gemm=args.int8_gemm,
            use_activation_cache=args.activation_cache,
            fuse_activation_quant=args.fuse_activation_quant,
        )
        tile_module.to(device)
        generation_time_s = time.perf_counter() - t0

        report = tile_module.benchmark_report(
            example_input,
            reference_model=model,
            warmup=args.warmup,
            rep=args.rep,
            layer_warmup=max(1, args.warmup // 2),
            layer_rep=max(1, args.rep // 2),
        )
        report["model"] = model_name
        report["qscheme"] = {"weight_q": args.weight_q, "act_q": args.act_q}
        report["options"] = {
            "int8_gemm": args.int8_gemm,
            "activation_cache": args.activation_cache,
            "fuse_activation_quant": args.fuse_activation_quant,
        }
        report["generation_time_s"] = generation_time_s
        reports.append(report)

        speedup = report.get("speedup", float("nan"))
        summary = report["summary"]
        print(
            f"{model_name}: speedup={speedup:.3f}x "
            f"tilelang={summary['tilelang_wrappers']} "
            f"fallback={summary['fallback_wrappers']}"
        )

    output = {
        "device": str(device),
        "weight_q": args.weight_q,
        "act_q": args.act_q,
        "options": {
            "int8_gemm": args.int8_gemm,
            "activation_cache": args.activation_cache,
            "fuse_activation_quant": args.fuse_activation_quant,
        },
        "reports": reports,
    }
    write_report_json(output, args.output)
    print(f"Wrote JSON report: {args.output}")

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        for report in reports:
            per_model_csv = csv_path.with_name(
                f"{csv_path.stem}_{report['model']}{csv_path.suffix}"
            )
            write_report_csv(report, per_model_csv)
            print(f"Wrote CSV report: {per_model_csv}")


if __name__ == "__main__":
    main()
