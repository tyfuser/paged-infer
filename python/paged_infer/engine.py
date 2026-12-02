"""Python ctypes bindings for the native C++17 paged-infer engine."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import platform
from typing import Sequence


class Policy(IntEnum):
    STATIC_BATCHING = 0
    CONTINUOUS_BATCHING = 1
    CHUNKED_PREFILL = 2


@dataclass(frozen=True)
class SimulationRequest:
    arrival_time_ms: float
    prompt_len: int
    max_new_tokens: int
    shared_prefix_len: int = 0


@dataclass(frozen=True)
class ServingMetrics:
    completed_requests: int
    total_prompt_tokens: int
    total_generated_tokens: int
    total_preemptions: int
    total_wall_time_ms: float
    throughput_tok_per_s: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    peak_kv_utilization: float
    prefix_cache_hit_rate: float


class _CServingSummary(ctypes.Structure):
    _fields_ = [
        ("completed_requests", ctypes.c_int32),
        ("total_prompt_tokens", ctypes.c_int32),
        ("total_generated_tokens", ctypes.c_int32),
        ("total_preemptions", ctypes.c_int32),
        ("total_wall_time_ms", ctypes.c_double),
        ("throughput_tok_per_s", ctypes.c_double),
        ("ttft_p50_ms", ctypes.c_double),
        ("ttft_p95_ms", ctypes.c_double),
        ("tpot_p50_ms", ctypes.c_double),
        ("tpot_p95_ms", ctypes.c_double),
        ("peak_kv_utilization", ctypes.c_double),
        ("prefix_cache_hit_rate", ctypes.c_double),
    ]


def _load_library() -> ctypes.CDLL:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    repo_root = Path(__file__).resolve().parents[2]
    lib_path = repo_root / "build" / f"libpaged_infer.{ext}"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Native library not found at {lib_path}. Run `make lib` first."
        )
    lib = ctypes.CDLL(str(lib_path))
    lib.pi_run_simulation.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.pi_run_simulation.restype = _CServingSummary
    return lib


def run_simulation(
    requests: Sequence[SimulationRequest],
    *,
    policy: Policy = Policy.CHUNKED_PREFILL,
    max_batch_size: int = 16,
    max_num_batched_tokens: int = 384,
    block_size: int = 16,
    total_kv_blocks: int = 512,
    enable_prefix_cache: bool = True,
) -> ServingMetrics:
    """Execute an LLM serving workload on the native C++17 scheduler."""
    lib = _load_library()
    n = len(requests)
    arrivals = (ctypes.c_double * n)(*(r.arrival_time_ms for r in requests))
    prompts = (ctypes.c_int32 * n)(*(r.prompt_len for r in requests))
    outputs = (ctypes.c_int32 * n)(*(r.max_new_tokens for r in requests))
    prefixes = (ctypes.c_int32 * n)(*(r.shared_prefix_len for r in requests))

    raw = lib.pi_run_simulation(
        int(policy),
        max_batch_size,
        max_num_batched_tokens,
        block_size,
        total_kv_blocks,
        1 if enable_prefix_cache else 0,
        n,
        arrivals,
        prompts,
        outputs,
        prefixes,
    )
    return ServingMetrics(
        completed_requests=raw.completed_requests,
        total_prompt_tokens=raw.total_prompt_tokens,
        total_generated_tokens=raw.total_generated_tokens,
        total_preemptions=raw.total_preemptions,
        total_wall_time_ms=raw.total_wall_time_ms,
        throughput_tok_per_s=raw.throughput_tok_per_s,
        ttft_p50_ms=raw.ttft_p50_ms,
        ttft_p95_ms=raw.ttft_p95_ms,
        tpot_p50_ms=raw.tpot_p50_ms,
        tpot_p95_ms=raw.tpot_p95_ms,
        peak_kv_utilization=raw.peak_kv_utilization,
        prefix_cache_hit_rate=raw.prefix_cache_hit_rate,
    )
