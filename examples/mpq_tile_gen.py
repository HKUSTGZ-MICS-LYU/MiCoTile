#!/usr/bin/env python3
"""mpq_tile_gen.py — Generate a TileLang-accelerated inference module from a MiCoModel.

Usage:
    python ext/MiCoTile/examples/mpq_tile_gen.py lenet_mnist \\
        --weight-q 8 --act-q 8 --benchmark

The script:
1. Loads the model and applies the quantization scheme.
2. Generates a ``MiCoTileModule`` via ``MiCoTileGen``.
3. Optionally checks correctness against PyTorch native inference.
4. Optionally benchmarks the TileLang module.
"""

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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate TileLang inference module for a MiCoModel",
    )
    parser.add_argument(
        "model", type=str,
        help="Model name registered in models/model_zoo.py",
    )
    parser.add_argument(
        "--weight-q", type=int, default=8,
        help="Weight bitwidth (default: 8)",
    )
    parser.add_argument(
        "--act-q", type=int, default=8,
        help="Activation bitwidth (default: 8)",
    )
    parser.add_argument(
        "--ckpt", type=str, default=None,
        help="Path to checkpoint (default: auto-load from output/ckpt/).",
    )
    parser.add_argument(
        "--benchmark", action="store_true",
        help="Run benchmark after generation.",
    )
    parser.add_argument(
        "--report-json", type=str, default=None,
        help="Write a machine-readable benchmark report to this JSON path.",
    )
    parser.add_argument(
        "--report-csv", type=str, default=None,
        help="Write per-layer/per-operator benchmark rows to this CSV path.",
    )
    parser.add_argument(
        "--warmup", type=int, default=50,
        help="Benchmark warmup iterations (default: 50).",
    )
    parser.add_argument(
        "--rep", type=int, default=200,
        help="Benchmark measurement iterations (default: 200).",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="Check correctness vs PyTorch native on a single batch.",
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Run full test set and report accuracy for both PyTorch and TileLang.",
    )
    parser.add_argument(
        "--int8-gemm", action=argparse.BooleanOptionalAction, default=True,
        help="Use INT8 Tensor Core GEMM for 8-bit linear layers (default: on).",
    )
    parser.add_argument(
        "--activation-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse INT8 activation quantization for repeated live tensors (default: on).",
    )
    parser.add_argument(
        "--fuse-activation-quant",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fuse q8 activation quantization into TileLang INT8 Linear kernels (experimental).",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to run on (default: cuda).",
    )
    args = parser.parse_args(argv)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ------------------------------------------------------------------
    # 1. Load model & dataloaders
    # ------------------------------------------------------------------
    from models.model_zoo import from_zoo

    model, train_loader, test_loader = from_zoo(args.model)
    model.to(device)

    # Optionally load a checkpoint
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt, strict=False)
        print(f"Loaded checkpoint from {args.ckpt}")
    else:
        # Try default checkpoint location
        import os
        default_ckpt = f"output/ckpt/{args.model}.pth"
        if os.path.exists(default_ckpt):
            ckpt = torch.load(default_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ckpt, strict=False)
            print(f"Loaded default checkpoint: {default_ckpt}")

    model.eval()

    # ------------------------------------------------------------------
    # 2. Apply quantization scheme
    # ------------------------------------------------------------------
    n_layers = model.n_layers
    qscheme = [[args.weight_q] * n_layers, [args.act_q] * n_layers]
    model.set_qscheme(qscheme)
    print(f"Applied qscheme: w={args.weight_q}b, a={args.act_q}b ({n_layers} layers)")

    # Get a sample input
    example_input = next(iter(test_loader))[0].to(device)
    print(f"Example input shape: {example_input.shape}")

    # ------------------------------------------------------------------
    # 3. Generate TileLang module
    # ------------------------------------------------------------------
    print("Generating TileLang module...")
    t0 = time.perf_counter()
    print(f"INT8 Tensor Core GEMM: {'ON' if args.int8_gemm else 'OFF'}")
    print(f"Activation quant cache: {'ON' if args.activation_cache else 'OFF'}")
    print(f"Fused activation quant: {'ON' if args.fuse_activation_quant else 'OFF'}")
    gen = MiCoTileGen()
    tile_module = gen.generate(model, example_input=example_input,
                               use_int8_gemm=args.int8_gemm,
                               use_activation_cache=args.activation_cache,
                               fuse_activation_quant=args.fuse_activation_quant)
    tile_module.to(device)
    gen_time = time.perf_counter() - t0
    print(f"Generated in {gen_time:.2f}s")

    # ------------------------------------------------------------------
    # 4. Correctness check
    # ------------------------------------------------------------------
    if args.check:
        print("Running correctness check...")
        with torch.no_grad():
            # Use the original model (already has qscheme set) as reference
            ref_out = model(example_input)
            tile_out = tile_module(example_input)

        if isinstance(ref_out, tuple):
            ref_out = ref_out[0]
        if isinstance(tile_out, tuple):
            tile_out = tile_out[0]

        max_diff = (ref_out - tile_out).abs().max().item()
        mean_diff = (ref_out - tile_out).abs().mean().item()
        print(f"  Max difference: {max_diff:.6f}")
        print(f"  Mean difference: {mean_diff:.6f}")

        try:
            torch.testing.assert_close(tile_out, ref_out, rtol=0.5, atol=0.5)
            print("  ✓ Correctness check PASSED")
        except AssertionError as e:
            print(f"  ✗ Correctness check FAILED: {e}")

    # ------------------------------------------------------------------
    # 5. Benchmark
    # ------------------------------------------------------------------
    if args.benchmark or args.report_json or args.report_csv:
        print("Benchmarking...")

        # Warmup + TileLang benchmark
        stats = tile_module.benchmark(example_input, warmup=args.warmup, rep=args.rep)
        print(f"  TileLang: {stats['latency_ms']:.3f} ms ± {stats['std_ms']:.3f}")

        # PyTorch native benchmark
        model.to(device)
        for _ in range(args.warmup):
            _ = model(example_input)

        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch_times = []
            for _ in range(args.rep):
                start.record()
                _ = model(example_input)
                end.record()
                torch.cuda.synchronize()
                torch_times.append(start.elapsed_time(end))
            torch_ms = float(torch.tensor(torch_times).mean())
        else:
            t0 = time.perf_counter()
            for _ in range(args.rep):
                _ = model(example_input)
            torch_ms = (time.perf_counter() - t0) / args.rep * 1000

        print(f"  PyTorch:  {torch_ms:.3f} ms")
        speedup = torch_ms / stats["latency_ms"]
        print(f"  Speedup:  {speedup:.2f}x")

        # Per-layer breakdown
        print("\nPer-layer latency (top-10 by latency):")
        layer_stats = tile_module.benchmark_layers(
            example_input,
            warmup=max(1, args.warmup // 2),
            rep=max(1, args.rep // 2),
        )
        for entry in layer_stats[:10]:
            print(f"  {entry['name']:40s} {entry['type']:25s} {entry['latency_ms']:.4f} ms")

        operator_summary = tile_module.operator_summary(example_input)
        fallback_count = sum(
            1 for op in operator_summary
            if not ((op.get("decision") or {}).get("uses_tilelang"))
        )
        print(f"\nOperator paths: {len(operator_summary) - fallback_count} TileLang, "
              f"{fallback_count} fallback")
        for entry in operator_summary[:10]:
            decision = entry.get("decision") or {}
            print(f"  {entry['name']:40s} {decision.get('selected_path', 'unknown')}")

        if args.report_json or args.report_csv:
            report = tile_module.benchmark_report(
                example_input,
                reference_model=model,
                warmup=args.warmup,
                rep=args.rep,
                layer_warmup=max(1, args.warmup // 2),
                layer_rep=max(1, args.rep // 2),
            )
            report["model"] = args.model
            report["qscheme"] = {"weight_q": args.weight_q, "act_q": args.act_q}
            report["options"] = {
                "int8_gemm": args.int8_gemm,
                "activation_cache": args.activation_cache,
                "fuse_activation_quant": args.fuse_activation_quant,
            }
            report["generation_time_s"] = gen_time
            if args.report_json:
                write_report_json(report, args.report_json)
                print(f"  Wrote JSON report: {args.report_json}")
            if args.report_csv:
                write_report_csv(report, args.report_csv)
                print(f"  Wrote CSV report:  {args.report_csv}")

    # ------------------------------------------------------------------
    # 6. Full test-set accuracy
    # ------------------------------------------------------------------
    if args.test:
        print("Evaluating accuracy on full test set...")
        total, ref_correct, tile_correct = 0, 0, 0

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)

                ref_out = model(batch_x)
                tile_out = tile_module(batch_x)

                if isinstance(ref_out, tuple):
                    ref_out = ref_out[0]
                if isinstance(tile_out, tuple):
                    tile_out = tile_out[0]

                ref_pred = ref_out.argmax(dim=-1)
                tile_pred = tile_out.argmax(dim=-1)

                total += batch_y.size(0)
                ref_correct += (ref_pred == batch_y).sum().item()
                tile_correct += (tile_pred == batch_y).sum().item()

        ref_acc = ref_correct / total * 100
        tile_acc = tile_correct / total * 100
        gap = ref_acc - tile_acc

        print(f"  Samples:     {total}")
        print(f"  PyTorch:     {ref_acc:.2f}%")
        print(f"  TileLang:    {tile_acc:.2f}%")
        print(f"  Gap:         {gap:+.2f}%")
        if abs(gap) < 1.0:
            print("  ✓ Accuracy preserved")
        else:
            print("  ✗ Accuracy gap > 1%")


if __name__ == "__main__":
    main()
