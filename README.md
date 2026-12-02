<div align="center">

# paged-infer

**A lightweight, readable C++17 + CUDA/HIP LLM inference engine — built from scratch to run real `Qwen2.5` models end-to-end.**

[![CI](https://github.com/tyfuser/paged-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/paged-infer/actions/workflows/ci.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?style=flat-square&logo=cplusplus)](cpp/)
[![CUDA/HIP](https://img.shields.io/badge/CUDA%20%2F%20HIP-Warp32%20%7C%20Wave64-76B900?style=flat-square)](cuda/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](python/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

[Why This Exists](#why-this-exists-in-plain-english) · [30s Quick Start](#quick-start) · [Live Web Console](#live-web-console--cli) · [Real Benchmarks](#real-hardware-benchmarks) · [Architecture](#architecture)

</div>

---

## Why This Exists (In Plain English / 一句话看懂)

Production LLM serving engines like vLLM and SGLang have hundreds of thousands of lines of code, making it hard to see how a prompt actually turns into streamed tokens on hardware. **`paged-infer`** distills the core ideas into a clean, end-to-end C++17 + CUDA/HIP engine that loads **real `Qwen2.5-0.5B-Instruct` weights** with zero PyTorch runtime:

- **Paged KV-Cache (like OS virtual memory for RAM):** Instead of reserving one giant contiguous memory block per user (which wastes memory and causes OOM), we chop KV memory into fixed 16-token pages (`BlockTable`) allocated on demand.
- **Automatic Prefix Caching (don't re-read the same system prompt twice):** When multiple requests share the same system prompt, we reuse the already-computed physical KV blocks — cutting real Time-To-First-Token (TTFT) by **2.77x–2.80x**.
- **End-to-End Usable:** Includes a **Terminal CLI**, an **OpenAI-compatible `/v1/chat/completions` SSE server**, a **built-in Live Web Chat & Metrics Console (`http://localhost:8080`)**, and **Prometheus `/metrics`**.

### Core Capabilities
- **Real End-to-End C++17 Qwen2.5 Transformer Engine ([`qwen_model.cpp`](cpp/src/qwen_model.cpp))**: `mmap` zero-copy `.pinfer` checkpoint loading (**FP32**, group-32 **Q8_0**, and 4-bit **Q4_0** with **ARM NEON SIMD** + persistent worker ThreadPool GEMV), RMSNorm, RoPE (`theta=1e6`), SwiGLU MLP, and GQA PagedAttention writing directly into non-contiguous physical KV blocks.
- **Paged KV-Cache Manager & Automatic Prefix Caching ([`kv_block_manager.cpp`](cpp/src/kv_block_manager.cpp))**: O(1) physical block allocator, per-sequence `BlockTable`, reference counting + Copy-on-Write (CoW), and hash-chained LRU Prefix Caching that **skips prefill forward passes on shared prefix blocks** with exact output equivalence.
- **Portable CUDA / ROCm-HIP Kernels ([`cuda/paged_attention_kernel.cu`](cuda/paged_attention_kernel.cu), [`cuda/bench_cuda_fp16_splitkv.cu`](cuda/bench_cuda_fp16_splitkv.cu))**: Single-source GQA PagedAttention decode kernels with full SIMD utilization on both CUDA Warp-32 (`float4`) and ROCm/Hygon DCU Wavefront-64 (`float2`), plus FP16 2-stage FlashDecoding Split-KV; see [HIP Wavefront-64 Porting Notes](docs/hip_wavefront64_porting.md).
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

### 1. Real `NVIDIA A800-SXM4-80GB` CUDA PagedAttention Kernel Benchmark (v1 vs v2 vs v3)

Measured on **`NVIDIA A800-SXM4-80GB` (SM 8.0, `nvcc 12.6`, `-O3 -arch=sm_80`)** via [`cuda/bench_cuda_paged_attn.cu`](cuda/bench_cuda_paged_attn.cu) (`Q=32, KV=8 GQA, D=128, Block=16`, FP32):
- **v1**: 1-warp (32 threads) per block, scalar KV loads, shared-memory accumulation (`max_abs_err = 6.706e-08`)
- **v2**: 4-warp (128 threads) FlashDecoding block split + **128-bit `float4` vectorized coalesced loads** + pure register accumulation + cross-warp online-softmax merge (`max_abs_err = 4.470e-08`)

| Batch | Seq Len | v1 Latency (us) | v2 Latency (us) | Speedup | v2 Effective HBM BW (GB/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | 1,810.3 | **217.7** | **8.32x** | 77.2 |
| 8 | 2048 | 2,646.8 | **367.9** | **7.20x** | 365.6 |
| 32 | 2048 | 2,771.1 | **523.9** | **5.29x** | **1,026.7** |
| 32 | 4096 | 5,562.4 | **1,059.5** | **5.25x** | **1,014.5** |
| 64 | 4096 | 6,081.0 | **2,723.8** | **2.23x** | 789.2 |
| 32 | 8192 | 11,156.1 | **2,248.8** | **4.96x** | 955.4 |

#### v3 FP16 FlashDecoding Split-KV for Low-Batch Long-Context ([`cuda/bench_cuda_fp16_splitkv.cu`](cuda/bench_cuda_fp16_splitkv.cu))
- Splits KV blocks across `grid.z` (`NUM_SPLITS = 8..16`) with a 2-stage log-sum-exp reduction (`max_abs_err = 1.891e-05` vs CPU FP32 reference), eliminating SM under-utilization at `Batch = 1`:
  - `Batch=1, Seq=2048 (splits=8)`: **`58.4 us`** (**31.0x** faster than v1 `1,810.3 us`, **3.73x** faster than v2 `217.7 us`)
  - `Batch=1, Seq=8192 (splits=16)`: **`203.0 us`**

### 2. Real `Qwen2.5-0.5B-Instruct` End-to-End Inference, PyTorch Parity & Prefix Caching (Apple Silicon CPU)

Measured end-to-end on Apple Silicon (`Apple Clang 21`, `-std=c++17 -O3`, zero PyTorch runtime) via [`scripts/verify_qwen_parity.py`](scripts/verify_qwen_parity.py) against a pure PyTorch FP32 reference forward pass:

| Precision / Optimization | Checkpoint Size | PyTorch Logits CosSim | Top-1 Match | Decode Speed (CPU) | Cold TTFT (56 tok) | Warm APC TTFT (32 cached) | Real TTFT Speedup |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **FP32** | 1,884.6 MiB | **1.000000** | Exact (`'P'`) | 18.09 tok/s | 2,647.8 ms | 1,089.0 ms | 2.43x |
| **Q8_0 + ARM NEON** | 530.2 MiB (-71.9%) | 0.999765 | Exact (`'P'`) | 65.43 tok/s (3.62x) | 778.1 ms | 304.3 ms | 2.56x |
| **Q8_0 + ARM NEON + Persistent ThreadPool** | **530.2 MiB (-71.9%)** | **0.999765** | Exact (`'P'`) | **79.94 tok/s (4.42x)** | **674.1 ms** | **243.5 ms** | **2.77x** |
| **Q4_0 (4-bit) + ARM NEON + ThreadPool** | **294.7 MiB (-84.4%)** | 0.925452 | Exact (`'P'`) | 69.62 tok/s (3.85x) | 767.4 ms | 274.5 ms | **2.80x** |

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
