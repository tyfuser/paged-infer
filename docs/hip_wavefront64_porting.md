# CUDA (Warp-32) to ROCm / HIP (Wavefront-64) Kernel Porting Notes

This document summarizes the key microarchitectural pitfalls addressed in [`cuda/paged_attention_kernel.cu`](../cuda/paged_attention_kernel.cu) when porting attention and MoE kernels from NVIDIA CUDA (Warp Size 32) to AMD ROCm / Hygon DCU HIP (Wavefront Size 64).

## 1. Warp / Wavefront Butterfly Reductions
- **Pitfall**: Hardcoding `offset = 16` or using `0xffffffffu` lane masks breaks on Wavefront-64 hardware because lanes `32..63` are dropped from the reduction.
- **Fix**: Parameterize `PI_WARP_SIZE` (`64` under `__HIP_PLATFORM_AMD__`, `32` under CUDA) and iterate `for (int offset = PI_WARP_SIZE / 2; offset > 0; offset >>= 1)` with `__shfl_xor(..., PI_WARP_SIZE)`.

## 2. Shared Memory Bank Conflicts & Coalesced KV Loads
- **Pitfall**: Strided accesses into `[HEAD_DIM]` shared arrays with power-of-two widths trigger 32-way bank conflicts during accumulation.
- **Fix**: Pad shared buffers (`HEAD_DIM + 1`) and stride threads across `d = lane; d < HEAD_DIM; d += PI_WARP_SIZE` so adjacent lanes read consecutive 4-byte floats from global KV blocks (`k_cache[phys_blk][kv_head][token][d]`).

## 3. Numerical Equivalence Verification
- Always validate ported HIP kernels against both:
  1. The C++17 online-softmax CPU reference (`cpp/src/paged_attention.cpp`)
  2. The dense contiguous baseline (`dense_attention_decode_ref`), verifying `max_abs_err < 1e-5` (FP32) / `< 1e-2` (FP16/BF16) across non-multiple `seq_len` boundaries and scrambled physical `block_table` layouts.

## 4. Stream Synchronization & Collective Deadlocks
- Explicitly synchronize HIP compute streams before multi-card RCCL `AllReduce` / `AllToAll` (especially in MoE token dispatch/combine) to prevent intermittent deadlocks under high-concurrency continuous batching.
