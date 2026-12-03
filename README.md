<div align="center">

# paged-infer

**A lightweight, readable C++17 + CUDA/HIP LLM inference engine — built from scratch to run real `Qwen2.5` models end-to-end.**

[![CI](https://github.com/tyfuser/paged-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/paged-infer/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus)](cpp/)
[![CUDA/HIP](https://img.shields.io/badge/CUDA%20%2F%20HIP-Warp32%20%7C%20Wave64-76B900?style=flat-square)](cuda/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](python/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

[Overview](#overview) · [30s Quick Start](#quick-start) · [Real Benchmarks](#real-hardware-benchmarks) · [Architecture](#architecture)

</div>

<p align="center">
  <img src="docs/bench_chart.png" width="96%" alt="NVIDIA A800-SXM4-80GB CUDA latency progression and Apple Silicon Qwen2.5-0.5B-Instruct CPU decode throughput" />
</p>

---

## Overview

`paged-infer` is a readable, zero-PyTorch-runtime C++17 + CUDA/HIP LLM inference engine that executes **real `Qwen2.5-0.5B-Instruct` checkpoints** end-to-end:

- **Paged KV-Cache (`BlockTable` + APC):** Partitions KV memory into fixed 16-token physical pages with two-phase prefix-cache commit and LRU eviction—reusing shared system-prompt KV blocks to cut real TTFT by **2.77x–2.80x**.
- **CUDA/HIP & ARM NEON Kernels:** Portable Warp-32 (`float4`) / Wavefront-64 (`float2`) PagedAttention decode kernels + FP16 Split-KV FlashDecoding on NVIDIA A800, paired with ARM NEON Q8_0/Q4_0 GEMV + persistent ThreadPool on CPU.
- **End-to-End Runtime:** Includes a terminal CLI (`python -m paged_infer.cli`), OpenAI-compatible `/v1/chat/completions` SSE server, built-in Live Web Console (`http://localhost:8080`), and Prometheus `/metrics`.

### Core Capabilities
- **Real End-to-End C++17 Qwen2.5 Transformer Engine ([`qwen_model.cpp`](cpp/src/qwen_model.cpp))**: `mmap` zero-copy `.pinfer` checkpoint loading (**FP32**, group-32 **Q8_0**, and 4-bit **Q4_0** with **ARM NEON SIMD** + persistent worker ThreadPool GEMV), RMSNorm, RoPE (`theta=1e6`), SwiGLU MLP, and GQA PagedAttention writing directly into non-contiguous physical KV blocks.
- **Paged KV-Cache Manager & Automatic Prefix Caching ([`kv_block_manager.cpp`](cpp/src/kv_block_manager.cpp))**: O(1) physical block allocator, per-sequence `BlockTable`, reference counting + Copy-on-Write (CoW), and hash-chained LRU Prefix Caching that **skips prefill forward passes on shared prefix blocks** with exact output equivalence.
- **Portable CUDA / ROCm-HIP Kernels ([`cuda/paged_attention_kernel.cu`](cuda/paged_attention_kernel.cu), [`cuda/bench_a800_rigorous.cu`](cuda/bench_a800_rigorous.cu))**: Single-source GQA PagedAttention decode kernels with full SIMD utilization on both CUDA Warp-32 (`float4`) and ROCm/Hygon DCU Wavefront-64 (`float2`), plus strict Cold-L2 FP16 2-stage FlashDecoding Split-KV; see [HIP Wavefront-64 Porting Notes](docs/hip_wavefront64_porting.md).
- **Serving Scheduler & MoE Router ([`scheduler.cpp`](cpp/src/scheduler.cpp), [`moe_router.cpp`](cpp/src/moe_router.cpp))**: Discrete-event iteration-level Continuous Batching, Chunked Prefill, LIFO Preemption, and DeepSeek/Qwen-MoE Top-K routing diagnostics.
- **CLI, OpenAI-Compatible SSE Server & Prometheus `/metrics` ([`cli.py`](python/paged_infer/cli.py), [`server.py`](python/paged_infer/server.py))**: Streams real Qwen2.5-0.5B tokens over `/v1/chat/completions` (mutex-guarded for concurrent HTTP safety) and exposes `/metrics`.

---

## Architecture

```mermaid
flowchart LR
    HF["HuggingFace Safetensors\n(Qwen2.5-0.5B-Instruct)"] -->|export_qwen.py| Bin[".pinfer mmap\n(FP32 / Q8_0 / Q4_0)"]
    Bin --> Eng["C++17 QwenPagedEngine\n(ARM NEON · ThreadPool · RMSNorm · RoPE)"]
    Eng <--> KVM["KVBlockManager\n(BlockTable · RefCount · CoW · APC LRU)"]
    Eng --> Attn["GQA PagedAttention\n(C++17 CPU / CUDA-HIP Kernel)"]
    KVM --> Attn
    Eng --> Srv["CLI & OpenAI SSE Server\n(/v1/chat/completions · /metrics)"]
```

---

## Real Hardware Benchmarks

### 1. Real `NVIDIA A800-SXM4-80GB` Strict Cold-L2 CUDA PagedAttention (`v5 GQA-Grouped + Split-KV`)

Measured on **`NVIDIA A800-SXM4-80GB` (SM 8.0, 108 SMs, 40 MiB L2, `nvcc 12.6`, `-O3 -arch=sm_80`)** via [`cuda/bench_a800_rigorous.cu`](cuda/bench_a800_rigorous.cu) (`Q=32, KV=8 GQA, D=128, Block=16`, FP16):
- **Benchmark Rigor**: PRNG non-zero FP16 Q/K/V tensors (no zero-page compression), randomly shuffled non-contiguous `block_table`, and a **96 MiB L2 cache flush before every timed iteration**.
- **Kernel Design (`v5`)**: Launches `grid = (batch, num_kv_heads, num_splits)` so each CTA loads each physical KV block **once** for all `G = 4` Q heads (eliminating 4× redundant KV HBM reads) while splitting long sequences across `grid.z` to saturate all 108 SMs (`max_abs_err = 1.977e-05` vs CPU FP32 reference).
- *(Note: `cuda/*.cu` are standalone A800/HIP kernels; `QwenPagedEngine` below executes end-to-end on CPU.)*

| Batch | Seq Len | Splits | Cold-L2 Latency (us) | Effective HBM2e BW (GB/s) | % of A800 Peak (2,039 GB/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 16 | **57.7** | 145.6 | 7.1% |
| 1 | 8192 | 32 | **110.1** | 304.9 | 15.0% |
| 8 | 2048 | 8 | **115.6** | 581.8 | 28.5% |
| 32 | 2048 | 4 | **383.8** | 700.9 | 34.4% |
| 32 | 4096 | 4 | **744.1** | 722.2 | 35.4% |
| 64 | 4096 | 2 | **1,460.3** | **736.0** | **36.1%** |
| 64 | 8192 | 2 | 5,370.6 | 400.1 | 19.6% |

### 2. Real `Qwen2.5-0.5B-Instruct` End-to-End Inference, PyTorch Parity & Prefix Caching (Apple Silicon CPU)

Measured end-to-end on Apple Silicon (`Apple Clang 21`, `-std=c++17 -O3`, zero PyTorch runtime) via [`scripts/verify_qwen_parity.py`](scripts/verify_qwen_parity.py) against a pure PyTorch FP32 reference forward pass:

| Precision / Optimization | Checkpoint Size | PyTorch Logits CosSim | Top-1 Match | Decode Speed (CPU) | Cold TTFT (56 tok) | Warm APC TTFT (32 cached) | Real TTFT Speedup |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **FP32** | 1,884.6 MiB | **1.000000** | Exact (`'P'`) | 18.09 tok/s | 2,647.8 ms | 1,089.0 ms | 2.43x |
| **Q8_0 + ARM NEON** | 530.2 MiB (-71.9%) | 0.999765 | Exact (`'P'`) | 65.43 tok/s (3.62x) | 778.1 ms | 304.3 ms | 2.56x |
| **Q8_0 + ARM NEON + Persistent ThreadPool** | **530.2 MiB (-71.9%)** | **0.999765** | Exact (`'P'`) | **79.94 tok/s (4.42x)** | **674.1 ms** | **243.5 ms** | **2.77x** |
| **Q4_0 (mixed Q8_0 emb) + ARM NEON + ThreadPool** | **359.6 MiB (-80.9%)** | **0.944537** | Exact (`'P'`) | **74.19 tok/s (4.10x)** | 741.8 ms | 269.2 ms | **2.76x** |

Sample real output generated by C++17 `QwenPagedEngine` (Q8_0):
> **Prompt:** `What is PagedAttention?`  
> **Output:** *"PagedAttention is a type of attention mechanism designed for large-scale language models, such as those used in GPT and T5. It uses a memory layout that allows for efficient memory management..."*

---

## Discrete-Event Serving Scheduler Simulation (`make bench`)

Analytical serving policy comparison (`cpp/benchmarks/bench_engine.cpp`, **discrete-event scheduler simulation**, not real Qwen2.5-0.5B throughput) across 64 mixed-length requests with a 256-token shared system prompt (`block_size=16`, `total_kv_blocks=512`):

| Policy | Throughput (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p95 (ms) | Prefix Hit | Peak KV Util |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static Batching (No APC) | 1149.86 | 2124.56 | 5004.85 | 11.58 | 0.00% | 99.80% |
| Continuous Batching (No APC) | 1073.30 | 1357.47 | 2736.65 | 15.83 | 0.00% | 85.94% |
| Chunked Prefill (No APC) | 1064.23 | 1361.47 | 2797.00 | 15.44 | 0.00% | 86.13% |
| **Chunked Prefill + Prefix Cache** | **1798.53** | **592.17** | **1274.08** | **8.87** | **68.57%** | **39.26%** |

---

## Quick Start

```bash
# 1. Build native C++17 engine, tests, and benchmarks
make all && make test

# 2. Run Python C-ABI, QwenPagedEngine APC equivalence, and SSE server tests
PYTHONPATH=python pytest -v

# 3. Export real HuggingFace Qwen2.5-0.5B-Instruct weights to Q8_0 .pinfer
python scripts/export_qwen.py --model-dir /path/to/Qwen2.5-0.5B-Instruct --out qwen2.5-0.5b-q8_0.pinfer --quant q8_0

# 4. Verify PyTorch logits parity and real wall-clock Prefix Caching TTFT speedup
PYTHONPATH=python python scripts/verify_qwen_parity.py \
  --model-dir /path/to/Qwen2.5-0.5B-Instruct \
  --pinfer-q8 qwen2.5-0.5b-q8_0.pinfer

# 5. Start the OpenAI-compatible SSE server backed by real Qwen2.5-0.5B
PAGED_INFER_MODEL=qwen2.5-0.5b-q8_0.pinfer \
PAGED_INFER_TOKENIZER=/path/to/Qwen2.5-0.5B-Instruct/tokenizer.json \
PYTHONPATH=python python -m paged_infer.server
```

---

## Repository Layout

```text
paged-infer/
├── cpp/
│   ├── include/          # QwenPagedEngine, KVBlockManager, PagedAttention, Scheduler, MoERouter
│   ├── src/              # C++17 + ARM NEON SIMD implementations + C ABI (c_api.cpp)
│   ├── tests/            # Standalone C++17 unit tests (test_core.cpp)
│   └── benchmarks/       # Reproducible serving, kernel, and MoE benchmarks
├── cuda/                 # Portable CUDA (Warp-32) / ROCm-HIP (Wavefront-64) PagedAttention kernel
├── docs/                 # CUDA -> HIP Wavefront-64 porting notes
├── python/paged_infer/   # QwenEngine, zero-dep BPE tokenizer, OpenAI SSE server & Prometheus metrics
├── scripts/              # Safetensors -> .pinfer Q8_0/FP32 exporter & PyTorch parity verifier
├── tests/                # Python C-ABI, APC exact-equivalence, and live SSE server tests
├── Makefile              # Cross-platform build (macOS / Linux)
└── Dockerfile            # Containerized build & verification
```
