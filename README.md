# paged-infer

[![CI](https://github.com/tyfuser/paged-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/paged-infer/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus)](cpp/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](python/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

A from-scratch **C++17 + Python LLM Inference Serving Engine Core** implementing the foundational systems primitives behind modern high-throughput LLM serving frameworks (vLLM / SGLang / Sarathi-Serve):

- **Paged KV-Cache Memory Manager (`KVBlockManager`)**: O(1) physical block allocator, per-sequence `BlockTable`, reference counting, **Copy-on-Write (CoW)** detachment, and **hash-chained Automatic Prefix Caching (APC)** with LRU eviction.
- **GQA PagedAttention Decode Kernel (`paged_attention_decode`)**: Numerically stable online-softmax decode kernel over non-contiguous physical KV blocks (`[num_blocks, num_kv_heads, block_size, head_dim]`), verified to `< 1e-7` max absolute error against dense attention.
- **Iteration-Level Scheduler (`IterationScheduler`)**: Supports **Static Batching**, **Continuous Batching**, **Chunked Prefill** (decode-first token budgeting), and **LIFO Preemption (Recompute)** under KV memory pressure.
- **MoE Top-K Router Diagnostics (`route_moe_tokens`)**: DeepSeek / Qwen-MoE style Top-K softmax gating, capacity-factor drop accounting, load-imbalance ratio, and auxiliary load-balancing loss.
- **Portable CUDA / ROCm-HIP Kernel ([`cuda/paged_attention_kernel.cu`](cuda/paged_attention_kernel.cu))**: Single-source GQA PagedAttention decode kernel with compile-time Warp-32 (CUDA) / Wavefront-64 (ROCm/Hygon DCU HIP) butterfly reductions and bank-conflict-free padded shared memory; see [HIP Wavefront-64 Porting Notes](docs/hip_wavefront64_porting.md).
- **OpenAI-Compatible SSE Server & Prometheus `/metrics` ([`python/paged_infer/server.py`](python/paged_infer/server.py))**: Zero-dependency streaming `/v1/chat/completions`, `/v1/models`, `/health`, and Prometheus exposition metrics backed by the native C++17 engine.
- **Zero-Friction C ABI + Python Bindings**: Compiles to a native shared library (`libpaged_infer.so/.dylib`) invoked directly from Python via `ctypes`.

---

## Architecture

```mermaid
flowchart LR
    Req["Incoming Requests"] --> Sched["IterationScheduler\n(Continuous Batching / Chunked Prefill / Preemption)"]
    Sched <--> KVM["KVBlockManager\n(BlockTable · RefCount · CoW · APC LRU)"]
    Sched --> Attn["PagedAttention Kernel\n(GQA Online Softmax)"]
    Sched --> MoE["MoE Top-K Router\n(Dispatch · Capacity · Aux Loss)"]
    KVM --> Attn
    Sched --> Py["C ABI -> Python API\n(Metrics & Workload Runner)"]
```

---

## Measured Benchmarks

Reproduced via `make bench` (`Apple Clang 21`, `-std=c++17 -O3`, 64 mixed-length requests with a 256-token shared system prompt, `block_size=16`, `total_kv_blocks=512`):

### 1. Serving Policy & Prefix Caching Comparison

| Policy | Throughput (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p95 (ms) | Prefix Hit | Peak KV Util |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Batching (No APC) | 1149.86 | 2124.56 | 5004.85 | 11.58 | 0.00% | 99.80% |
| Continuous Batching (No APC) | 1073.30 | 1357.47 | 2736.65 | 15.83 | 0.00% | 85.94% |
| Chunked Prefill (No APC) | 1064.23 | 1361.47 | 2797.00 | 15.44 | 0.00% | 86.13% |
| **Chunked Prefill + Prefix Cache** | **1798.53** | **592.17** | **1274.08** | **8.87** | **68.57%** | **39.26%** |

Key takeaways:
- **Chunked Prefill + Automatic Prefix Caching** increases decode throughput by **+56.4%** over static batching while cutting **TTFT p95 by 74.5%** (`5004.85 ms -> 1274.08 ms`) and reducing peak KV-cache utilization from **99.80% down to 39.26%**.
- **GQA PagedAttention Verification** (`Q=32, KV=8, D=128, Block=16, seq_len=2048`): `max_abs_err = 8.20e-08` against dense contiguous attention, `3.77 ms` average single-thread CPU decode latency.
- **MoE Top-K Routing** (`64 experts, Top-8, 512 tokens, capacity_factor=1.25`): balanced routing yields `1.22x` imbalance with `0` dropped tokens; skewed logits push imbalance to `1.58x` with `864` capacity-dropped assignments.

---

## Quick Start

```bash
# Build native shared library, C++17 tests, and benchmarks
make all

# Run C++17 unit tests (BlockAllocator/CoW, PagedAttention numerical equivalence, Scheduler, MoE)
make test

# Run reproducible C++17 benchmarks
make bench

# Run Python C-ABI integration tests
PYTHONPATH=python pytest -v
```

### Docker

```bash
docker build -t paged-infer .
docker run --rm paged-infer
```

---

## Repository Layout

```text
paged-infer/
├── cpp/
│   ├── include/          # KVBlockManager, PagedAttention, IterationScheduler, MoERouter headers
│   ├── src/              # C++17 implementations + C ABI (c_api.cpp)
│   ├── tests/            # Standalone C++17 unit tests (test_core.cpp)
│   └── benchmarks/       # Reproducible serving, kernel, and MoE benchmarks
├── python/paged_infer/   # Python ctypes wrapper over libpaged_infer
├── tests/                # Python integration tests
├── Makefile              # Cross-platform build (macOS / Linux)
└── Dockerfile            # Containerized build & verification
```
