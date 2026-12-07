"""CLI controls shared by the attention execution-plan tuners."""

from __future__ import annotations

import argparse

from .attention import ATTENTION_DTYPE_NAMES
from .tuning import add_tuning_arguments, validate_tuning_arguments

_BLOCK_M_VALUES = (64, 128)


def add_attention_tuning_arguments(parser: argparse.ArgumentParser) -> None:
    """Add workload and launch-plan axes for an attention tuner."""
    parser.add_argument("--case", help="use an unchanged case from the shared benchmark catalog")
    parser.add_argument("--sequence", type=int, default=8192)
    parser.add_argument("--kv-sequence", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--head-dim", type=int, choices=(64, 128), default=128)
    parser.add_argument("--dtype", choices=ATTENTION_DTYPE_NAMES, default="bfloat16")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--window-left", type=int, default=None)
    parser.add_argument("--window-right", type=int, default=None)
    parser.add_argument("--block-m", type=int, choices=_BLOCK_M_VALUES, nargs="+")
    add_tuning_arguments(parser)


def validate_attention_tuning_arguments(arguments: argparse.Namespace) -> None:
    """Validate workload and launch controls shared by attention tuners."""
    lengths = (arguments.sequence, arguments.kv_sequence or arguments.sequence)
    if any(length <= 0 for length in lengths):
        raise SystemExit("attention sequence lengths must be positive")
    if arguments.batch_size <= 0 or arguments.heads <= 0:
        raise SystemExit("batch size and heads must be positive")
    kv_heads = arguments.kv_heads or arguments.heads
    if kv_heads <= 0 or arguments.heads % kv_heads:
        raise SystemExit("query heads must be divisible by positive KV heads")
    if arguments.causal and lengths[0] != lengths[1]:
        raise SystemExit("causal attention requires equal query and key/value lengths")
    for flag_name, bound in (
        ("--window-left", getattr(arguments, "window_left", None)),
        ("--window-right", getattr(arguments, "window_right", None)),
    ):
        if bound is not None and bound < 0:
            raise SystemExit(f"{flag_name} must be a nonnegative integer")
    validate_tuning_arguments(arguments)
