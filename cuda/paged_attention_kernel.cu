/*
 * Portable CUDA / ROCm-HIP PagedAttention Decode Kernel (GQA-aware)
 *
 * Highlights:
 * - Portable Warp-32 (NVIDIA CUDA) / Wavefront-64 (AMD ROCm / Hygon DCU HIP) reduction
 * - Coalesced KV block loads with padded shared memory to avoid bank conflicts
 * - Single-pass numerically stable online softmax across non-contiguous physical KV blocks
 *
 * Build examples:
 *   CUDA: nvcc -O3 -arch=sm_80 -c cuda/paged_attention_kernel.cu -o build/paged_attn_cuda.o
 *   HIP:  hipcc -O3 -c cuda/paged_attention_kernel.cu -o build/paged_attn_hip.o
 */

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
#include <hip/hip_runtime.h>
#define PI_WARP_SIZE 64
#define PI_SHFL_XOR(val, offset) __shfl_xor((val), (offset), PI_WARP_SIZE)
#else
#include <cuda_runtime.h>
#define PI_WARP_SIZE 32
#define PI_SHFL_XOR(val, offset) __shfl_xor_sync(0xffffffffu, (val), (offset), PI_WARP_SIZE)
#endif

#include <cstdint>
#include <float.h>
#include <math.h>

namespace paged_infer {
namespace gpu {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = PI_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += PI_SHFL_XOR(val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = PI_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, PI_SHFL_XOR(val, offset));
    }
    return val;
}

/**
 * Grid:  (num_seqs, num_q_heads)
 * Block: (PI_WARP_SIZE) — one warp/wavefront per (sequence, query_head)
 *
 * Layout:
 *   query:       [num_seqs, num_q_heads, head_dim]
 *   k_cache:     [num_blocks, num_kv_heads, block_size, head_dim]
 *   v_cache:     [num_blocks, num_kv_heads, block_size, head_dim]
 *   block_tables:[num_seqs, max_num_blocks_per_seq]
 *   seq_lens:    [num_seqs]
 *   output:      [num_seqs, num_q_heads, head_dim]
 */
template <int HEAD_DIM, int BLOCK_SIZE>
__global__ void paged_attention_decode_kernel(
    const float* __restrict__ query,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ output,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t max_num_blocks_per_seq,
    float scale) {
    const int32_t seq_idx = blockIdx.x;
    const int32_t q_head_idx = blockIdx.y;
    const int32_t lane = threadIdx.x;

    const int32_t seq_len = seq_lens[seq_idx];
    if (seq_len <= 0) {
        return;
    }

    const int32_t group_size = num_q_heads / num_kv_heads;
    const int32_t kv_head_idx = q_head_idx / group_size;

    // Padded shared memory (+1 float) to eliminate 32-bank conflicts during head accumulation
    __shared__ float smem_q[HEAD_DIM + 1];
    __shared__ float smem_acc[HEAD_DIM + 1];

    const float* q_ptr =
        query + (static_cast<size_t>(seq_idx) * num_q_heads + q_head_idx) * HEAD_DIM;

    for (int d = lane; d < HEAD_DIM; d += PI_WARP_SIZE) {
        smem_q[d] = q_ptr[d];
        smem_acc[d] = 0.0f;
    }
    __syncthreads();

    const int32_t* seq_block_table =
        block_tables + static_cast<size_t>(seq_idx) * max_num_blocks_per_seq;
    const int32_t num_logical_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;

    const size_t block_stride =
        static_cast<size_t>(num_kv_heads) * BLOCK_SIZE * HEAD_DIM;
    const size_t kv_head_stride = static_cast<size_t>(BLOCK_SIZE) * HEAD_DIM;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int32_t lb = 0; lb < num_logical_blocks; ++lb) {
        const int32_t phys_blk = seq_block_table[lb];
        const int32_t tokens_in_blk = min(BLOCK_SIZE, seq_len - lb * BLOCK_SIZE);

        const float* k_blk_base =
            k_cache + static_cast<size_t>(phys_blk) * block_stride +
            static_cast<size_t>(kv_head_idx) * kv_head_stride;
        const float* v_blk_base =
            v_cache + static_cast<size_t>(phys_blk) * block_stride +
            static_cast<size_t>(kv_head_idx) * kv_head_stride;

        for (int32_t t = 0; t < tokens_in_blk; ++t) {
            const float* k_ptr = k_blk_base + static_cast<size_t>(t) * HEAD_DIM;
            const float* v_ptr = v_blk_base + static_cast<size_t>(t) * HEAD_DIM;

            // Coalesced warp/wavefront dot product across HEAD_DIM
            float partial_dot = 0.0f;
            for (int d = lane; d < HEAD_DIM; d += PI_WARP_SIZE) {
                partial_dot += smem_q[d] * k_ptr[d];
            }
            const float score = warp_reduce_sum(partial_dot) * scale;

            // Online softmax update (identical across lanes after warp reduction)
            const float m_new = fmaxf(m_i, score);
            const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
            const float p = expf(score - m_new);

            l_i = l_i * alpha + p;
            for (int d = lane; d < HEAD_DIM; d += PI_WARP_SIZE) {
                smem_acc[d] = smem_acc[d] * alpha + p * v_ptr[d];
            }
            m_i = m_new;
        }
    }

    const float inv_l = 1.0f / fmaxf(l_i, 1e-12f);
    float* out_ptr =
        output + (static_cast<size_t>(seq_idx) * num_q_heads + q_head_idx) * HEAD_DIM;
    for (int d = lane; d < HEAD_DIM; d += PI_WARP_SIZE) {
        out_ptr[d] = smem_acc[d] * inv_l;
    }
}

extern "C" void launch_paged_attention_decode_d128_b16(
    const float* query,
    const float* k_cache,
    const float* v_cache,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    float* output,
    int32_t num_seqs,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t max_num_blocks_per_seq,
    void* stream) {
    dim3 grid(num_seqs, num_q_heads);
    dim3 block(PI_WARP_SIZE);
    const float scale = 1.0f / sqrtf(128.0f);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
    hipLaunchKernelGGL(
        (paged_attention_decode_kernel<128, 16>),
        grid, block, 0, reinterpret_cast<hipStream_t>(stream),
        query, k_cache, v_cache, block_tables, seq_lens, output,
        num_q_heads, num_kv_heads, max_num_blocks_per_seq, scale);
#else
    paged_attention_decode_kernel<128, 16><<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        query, k_cache, v_cache, block_tables, seq_lens, output,
        num_q_heads, num_kv_heads, max_num_blocks_per_seq, scale);
#endif
}

}  // namespace gpu
}  // namespace paged_infer
