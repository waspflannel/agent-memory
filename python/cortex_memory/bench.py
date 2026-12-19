"""Synthetic retrieval benchmarks and write-path profiling utilities."""

from __future__ import annotations

from ._native import (
    benchmark_fetch,
    benchmark_fetch_modes,
    benchmark_gear1,
    reset_write_profile,
    set_write_profiling,
    write_profile_snapshot,
)

__all__ = [
    "benchmark_fetch",
    "benchmark_fetch_modes",
    "benchmark_gear1",
    "reset_write_profile",
    "set_write_profiling",
    "write_profile_snapshot",
]
