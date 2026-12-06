"""Command-line interface for nanoinfer."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from nanoinfer import __version__
from nanoinfer.benchmark import format_benchmark_report, run_benchmarks
from nanoinfer.checkpoint import (
    inspect_safetensors_header,
    load_model_safetensors,
    save_model_safetensors,
)
from nanoinfer.config import get_preset
from nanoinfer.model import TransformerModel
from nanoinfer.quant import QuantMode
from nanoinfer.sampler import SamplingParams
from nanoinfer.tokenizer import default_tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nanoinfer",
        description="Minimal from-scratch Transformer inference engine in pure NumPy.",
    )
    parser.add_argument("--version", action="version", version=f"nanoinfer {__version__}")

    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # `nanoinfer generate`
    gen = subparsers.add_parser("generate", help="Run autoregressive token generation.")
    gen.add_argument(
        "--prompt",
        type=str,
        default="Transformer inference with KV-cache",
        help="Input prompt text.",
    )
    gen.add_argument(
        "--preset", choices=["tiny", "small", "medium"], default="small", help="Model size preset."
    )
    gen.add_argument(
        "--checkpoint", type=Path, default=None, help="Optional .safetensors checkpoint to load."
    )
    gen.add_argument(
        "--quant", choices=["fp32", "int8", "int4"], default="fp32", help="Weight precision."
    )
    gen.add_argument("--max-tokens", type=int, default=32, help="Maximum new tokens to generate.")
    gen.add_argument(
        "--temperature", type=float, default=0.8, help="Sampling temperature (0.0 for greedy)."
    )
    gen.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff.")
    gen.add_argument("--top-p", type=float, default=0.9, help="Top-p (nucleus) sampling threshold.")
    gen.add_argument(
        "--no-cache", action="store_true", help="Disable KV-cache (naive recomputation)."
    )
    gen.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")

    # `nanoinfer bench`
    bench = subparsers.add_parser(
        "bench", help="Benchmark KV-cache speedup and INT8/INT4 quantization."
    )
    bench.add_argument(
        "--preset", choices=["tiny", "small", "medium"], default="small", help="Model preset."
    )
    bench.add_argument(
        "--format", dest="output_format", choices=["markdown", "json"], default="markdown"
    )
    bench.add_argument("--seed", type=int, default=42, help="Random seed.")

    # `nanoinfer export`
    exp = subparsers.add_parser(
        "export", help="Export a model preset to a .safetensors checkpoint."
    )
    exp.add_argument("output", type=Path, help="Destination .safetensors path.")
    exp.add_argument("--preset", choices=["tiny", "small", "medium"], default="tiny")
    exp.add_argument("--seed", type=int, default=42)

    # `nanoinfer inspect`
    insp = subparsers.add_parser(
        "inspect", help="Inspect tensor shapes and dtypes in a .safetensors file."
    )
    insp.add_argument("path", type=Path, help="Path to a .safetensors file.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    if args.subcommand == "generate":
        quant_mode: QuantMode = args.quant
        if args.checkpoint is not None:
            model = load_model_safetensors(args.checkpoint, quant_mode=quant_mode)
        else:
            config = get_preset(args.preset)
            model = TransformerModel.from_random(config, quant_mode=quant_mode, seed=args.seed)

        tokenizer = default_tokenizer(vocab_size=min(320, model.config.vocab_size))
        prompt_ids = tokenizer.encode(args.prompt)
        sampling = SamplingParams(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
        out_ids, stats = model.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_tokens,
            sampling=sampling,
            use_cache=not args.no_cache,
        )

        table = Table(show_header=False, box=None, padding=(0, 1))
        table.add_column("Metric", style="bold cyan", no_wrap=True)
        table.add_column("Value")
        table.add_row("Parameters", f"{model.param_count:,}")
        table.add_row(
            "Precision",
            f"{model.quant_mode} ({model.linear_weight_bytes / 1024:.1f} KB linear weights)",
        )
        table.add_row("KV-Cache", "enabled" if stats.use_cache else "disabled")
        table.add_row("Prefill", f"{stats.prompt_tokens} tokens in {stats.prefill_ms:.2f} ms")
        table.add_row(
            "Decode",
            f"{stats.generated_tokens} tokens in {stats.decode_ms:.2f} ms ({stats.tokens_per_sec:.1f} tok/s)",
        )
        console.print(Panel(table, title="[bold]nanoinfer Telemetry[/]", border_style="cyan"))
        console.print(
            Panel(tokenizer.decode(out_ids), title="Decoded Sequence", border_style="green")
        )
        return 0

    if args.subcommand == "bench":
        report = run_benchmarks(preset=args.preset, seed=args.seed)
        print(format_benchmark_report(report, output_format=args.output_format))
        return 0

    if args.subcommand == "export":
        config = get_preset(args.preset)
        model = TransformerModel.from_random(config, quant_mode="fp32", seed=args.seed)
        save_model_safetensors(model, args.output)
        console.print(
            f"[bold green]Saved[/] {args.preset} model ({model.param_count:,} params) to `{args.output}`."
        )
        return 0

    if args.subcommand == "inspect":
        header = inspect_safetensors_header(args.path)
        header.pop("__metadata__", None)
        table = Table(title=f"Safetensors: {args.path.name}")
        table.add_column("Tensor Name", style="cyan")
        table.add_column("DType", style="magenta")
        table.add_column("Shape", style="green")
        for name, info in sorted(header.items()):
            table.add_row(name, str(info["dtype"]), str(info["shape"]))
        console.print(table)
        return 0

    return 1
