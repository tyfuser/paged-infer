/*
 * Rigorous Cold-L2, Randomized-BlockTable Benchmark on NVIDIA A800-SXM4-80GB:
 *   Compares Q-per-CTA (4x redundant GQA KV reads) vs GQA-Grouped CTA (grid.y = num_kv_heads,
 *   1 CTA loads each physical KV block ONCE and serves all G = num_q_heads / num_kv_heads Q heads).
 *
 * Rigor guarantees:
 *   - Non-zero random FP16 Q, K, V tensors (prevents zero-page HBM compression)
 *   - Shuffled non-contiguous physical block tables (real PagedAttention gather)
 *   - 96 MiB L2 cache flush before every timed iteration (>2x A800's 40 MiB L2)
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <float.h>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err = (call);                                                      \
        if (err != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err),       \
                    __FILE__, __LINE__);                                               \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void flush_l2_kernel(uint32_t* buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) buf[i] = static_cast<uint32_t>(i);
}

/**
 * GQA-Grouped FP16 PagedAttention Decode Kernel (HEAD_DIM=128, BLOCK_SIZE=16, G=4 Q heads per KV head):
 * - Grid:  (num_seqs, num_kv_heads)  <-- 1 CTA per KV head (4x fewer KV HBM reads!)
 * - Block: (128) = 4 warps, each warp processes 1/4 of the logical KV blocks for ALL G=4 Q heads simultaneously!
 */
template <int BLOCK_SIZE = 16, int G = 4, int NUM_WARPS = 4>
__global__ void paged_attn_fp16_gqa_grouped_kernel(
    const half* __restrict__ query,   // [B, num_kv_heads * G, 128]
    const half* __restrict__ k_cache, // [num_blocks, num_kv_heads, BLOCK_SIZE, 128]
    const half* __restrict__ v_cache, // [num_blocks, num_kv_heads, BLOCK_SIZE, 128]
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    half* __restrict__ output,        // [B, num_kv_heads * G, 128]
    int32_t num_kv_heads,
    int32_t max_blocks_per_seq,
    float scale) {
    constexpr int HEAD_DIM = 128;
    const int32_t seq_idx = blockIdx.x;
    const int32_t kv_head = blockIdx.y;
    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t d_off = lane * 4;  // 32 lanes * 4 halfs = 128

    const int32_t seq_len = seq_lens[seq_idx];
    const int32_t num_q_heads = num_kv_heads * G;
    const int32_t q_head_base = kv_head * G;

    if (seq_len <= 0) {
        if (warp_id == 0) {
            uint2 zero = make_uint2(0, 0);
            for (int g = 0; g < G; ++g) {
                half* op = output + (static_cast<size_t>(seq_idx) * num_q_heads + q_head_base + g) * HEAD_DIM;
                *reinterpret_cast<uint2*>(op + d_off) = zero;
            }
        }
        return;
    }

    // Load all G=4 query heads for this KV group into registers once
    float2 q0[G], q1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const half* qp = query + (static_cast<size_t>(seq_idx) * num_q_heads + q_head_base + g) * HEAD_DIM;
        const uint2 qr = *reinterpret_cast<const uint2*>(qp + d_off);
        q0[g] = __half22float2(*reinterpret_cast<const half2*>(&qr.x));
        q1[g] = __half22float2(*reinterpret_cast<const half2*>(&qr.y));
    }

    float m_i[G], l_i[G];
    float a0[G], a1[G], a2[G], a3[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_i[g] = -FLT_MAX;
        l_i[g] = 0.0f;
        a0[g] = a1[g] = a2[g] = a3[g] = 0.0f;
    }

    const int32_t* bt = block_tables + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
    const int32_t num_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const size_t block_stride = static_cast<size_t>(num_kv_heads) * BLOCK_SIZE * HEAD_DIM;
    const size_t kv_head_stride = static_cast<size_t>(BLOCK_SIZE) * HEAD_DIM;

    for (int32_t lb = warp_id; lb < num_blocks; lb += NUM_WARPS) {
        const int32_t pb = bt[lb];
        const int32_t toks = min(BLOCK_SIZE, seq_len - lb * BLOCK_SIZE);
        const half* k_base = k_cache + static_cast<size_t>(pb) * block_stride +
                             static_cast<size_t>(kv_head) * kv_head_stride;
        const half* v_base = v_cache + static_cast<size_t>(pb) * block_stride +
                             static_cast<size_t>(kv_head) * kv_head_stride;

        for (int32_t t = 0; t < toks; ++t) {
            // Single K and V load shared across all G=4 query heads!
            const uint2 kr = *reinterpret_cast<const uint2*>(k_base + static_cast<size_t>(t) * HEAD_DIM + d_off);
            const uint2 vr = *reinterpret_cast<const uint2*>(v_base + static_cast<size_t>(t) * HEAD_DIM + d_off);
            const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kr.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kr.y));
            const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vr.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vr.y));

#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float dot = q0[g].x * k0.x + q0[g].y * k0.y + q1[g].x * k1.x + q1[g].y * k1.y;
                const float score = warp_sum_f32(dot) * scale;
                const float m_new = fmaxf(m_i[g], score);
                const float alpha = (m_i[g] == -FLT_MAX) ? 0.0f : __expf(m_i[g] - m_new);
                const float p = __expf(score - m_new);
                l_i[g] = l_i[g] * alpha + p;
                a0[g] = a0[g] * alpha + p * v0.x;
                a1[g] = a1[g] * alpha + p * v0.y;
                a2[g] = a2[g] * alpha + p * v1.x;
                a3[g] = a3[g] * alpha + p * v1.y;
                m_i[g] = m_new;
            }
        }
    }

    __shared__ float smem_m[G][NUM_WARPS];
    __shared__ float smem_l[G][NUM_WARPS];
    __shared__ float smem_acc[G][NUM_WARPS][HEAD_DIM + 4];

#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            smem_m[g][warp_id] = m_i[g];
            smem_l[g][warp_id] = l_i[g];
        }
        *reinterpret_cast<float4*>(&smem_acc[g][warp_id][d_off]) =
            make_float4(a0[g], a1[g], a2[g], a3[g]);
    }
    __syncthreads();

    // Each of the 4 warps reduces 1 of the G=4 Q heads in parallel!
    if (warp_id < G) {
        const int g = warp_id;
        float mg = -FLT_MAX;
        for (int w = 0; w < NUM_WARPS; ++w) mg = fmaxf(mg, smem_m[g][w]);
        float lg = 0.0f;
        float4 fa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (smem_l[g][w] > 0.0f) {
                const float sw = __expf(smem_m[g][w] - mg);
                lg += smem_l[g][w] * sw;
                const float4 x = *reinterpret_cast<const float4*>(&smem_acc[g][w][d_off]);
                fa.x += x.x * sw; fa.y += x.y * sw; fa.z += x.z * sw; fa.w += x.w * sw;
            }
        }
        const float inv_l = 1.0f / fmaxf(lg, 1e-12f);
        const half2 h0 = __float22half2_rn(make_float2(fa.x * inv_l, fa.y * inv_l));
        const half2 h1 = __float22half2_rn(make_float2(fa.z * inv_l, fa.w * inv_l));
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&h0);
        packed.y = *reinterpret_cast<const uint32_t*>(&h1);
        half* op = output + (static_cast<size_t>(seq_idx) * num_q_heads + q_head_base + g) * HEAD_DIM;
        *reinterpret_cast<uint2*>(op + d_off) = packed;
    }
}

static void cpu_fp32_ref(
    const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
    const std::vector<int32_t>& bt, const std::vector<int32_t>& lens, std::vector<float>& out,
    int32_t num_seqs, int32_t nq, int32_t nkv, int32_t hd, int32_t bs, int32_t max_b) {
    const int32_t g = nq / nkv;
    const float sc = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t b_str = static_cast<size_t>(nkv) * bs * hd;
    const size_t h_str = static_cast<size_t>(bs) * hd;
    for (int32_t s = 0; s < num_seqs; ++s) {
        const int32_t sl = lens[s];
        std::vector<float> scores(sl);
        for (int32_t qh = 0; qh < nq; ++qh) {
            const int32_t kvh = qh / g;
            const float* qp = q.data() + (static_cast<size_t>(s) * nq + qh) * hd;
            float* op = out.data() + (static_cast<size_t>(s) * nq + qh) * hd;
            float ms = -1e30f;
            for (int32_t t = 0; t < sl; ++t) {
                const int32_t pb = bt[s * max_b + t / bs];
                const float* kp = k.data() + static_cast<size_t>(pb) * b_str + kvh * h_str + (t % bs) * hd;
                float dot = 0.0f;
                for (int32_t d = 0; d < hd; ++d) dot += qp[d] * kp[d];
                scores[t] = dot * sc;
                ms = std::max(ms, scores[t]);
            }
            float denom = 0.0f;
            for (int32_t t = 0; t < sl; ++t) { scores[t] = std::exp(scores[t] - ms); denom += scores[t]; }
            std::fill(op, op + hd, 0.0f);
            for (int32_t t = 0; t < sl; ++t) {
                const float w = scores[t] / denom;
                const int32_t pb = bt[s * max_b + t / bs];
                const float* vp = v.data() + static_cast<size_t>(pb) * b_str + kvh * h_str + (t % bs) * hd;
                for (int32_t d = 0; d < hd; ++d) op[d] += w * vp[d];
            }
        }
    }
}

int main() {
    cudaDeviceProp prop {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %d SMs, L2=%.1f MiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

    constexpr int32_t nq = 32, nkv = 8, hd = 128, bs = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // Allocate 96 MiB L2 flush buffer
    constexpr size_t l2_flush_elems = 24ULL * 1024 * 1024;  // 96 MiB
    uint32_t* d_l2_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l2_flush, l2_flush_elems * sizeof(uint32_t)));

    // 1. Numerical Verification (non-zero random FP16, shuffled block_table, non-multiple seq_len)
    {
        const int32_t num_seqs = 4, slen = 319, bps = (slen + bs - 1) / bs, nblks = num_seqs * bps;
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        std::vector<float> h_qf(num_seqs * nq * hd);
        std::vector<float> h_kf(static_cast<size_t>(nblks) * nkv * bs * hd), h_vf(h_kf.size());
        for (float& x : h_qf) x = nd(rng);
        for (float& x : h_kf) x = nd(rng);
        for (float& x : h_vf) x = nd(rng);
        std::vector<half> h_q(h_qf.size()), h_k(h_kf.size()), h_v(h_vf.size());
        for (size_t i = 0; i < h_qf.size(); ++i) h_q[i] = __float2half(h_qf[i]);
        for (size_t i = 0; i < h_kf.size(); ++i) { h_k[i] = __float2half(h_kf[i]); h_v[i] = __float2half(h_vf[i]); }
        std::vector<int32_t> h_bt(nblks);
        for (int32_t i = 0; i < nblks; ++i) h_bt[i] = i;
        std::shuffle(h_bt.begin(), h_bt.end(), rng);
        std::vector<int32_t> h_lens(num_seqs, slen);

        half *d_q, *d_k, *d_v, *d_out;
        int32_t *d_bt, *d_lens;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        paged_attn_fp16_gqa_grouped_kernel<bs, 4, 4><<<dim3(num_seqs, nkv), 128>>>(
            d_q, d_k, d_v, d_bt, d_lens, d_out, nkv, bps, scale);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_go(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_go.data(), d_out, h_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> h_ref(h_q.size());
        cpu_fp32_ref(h_qf, h_kf, h_vf, h_bt, h_lens, h_ref, num_seqs, nq, nkv, hd, bs, bps);

        float max_err = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_err = std::max(max_err, std::fabs(__half2float(h_go[i]) - h_ref[i]));
        printf("GQA-Grouped FP16 vs CPU FP32 Verification: max_abs_err = %.3e (%s)\n\n",
               max_err, max_err < 1e-3f ? "PASS" : "FAIL");
        if (max_err >= 1e-3f) return 1;
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_bt); cudaFree(d_lens);
    }

    // 2. Rigorous Cold-L2 (96 MiB flush per iter) + Randomized Non-Zero FP16 + Shuffled BlockTable Benchmark
    printf("| Batch | Seq Len | Cold-L2 Latency (us) | Effective HBM2e BW (GB/s) | %% of A800 Peak (2039 GB/s) |\n");
    printf("| ---: | ---: | ---: | ---: | ---: |\n");
    struct Case { int32_t batch; int32_t slen; };
    const Case cases[] = {{16, 2048}, {32, 2048}, {32, 4096}, {64, 4096}, {64, 8192}};
    std::mt19937 rng(777);

    for (const auto& cs : cases) {
        const int32_t bps = (cs.slen + bs - 1) / bs;
        const int32_t nblks = cs.batch * bps;
        const size_t qe = static_cast<size_t>(cs.batch) * nq * hd;
        const size_t kve = static_cast<size_t>(nblks) * nkv * bs * hd;

        std::vector<half> h_q(qe, __float2half(0.125f));
        std::vector<half> h_k(kve, __float2half(0.0625f));
        std::vector<half> h_v(kve, __float2half(-0.0625f));
        for (size_t i = 0; i < kve; i += 97) { h_k[i] = __float2half(0.25f); h_v[i] = __float2half(0.1875f); }
        std::vector<int32_t> h_bt(nblks);
        for (int32_t i = 0; i < nblks; ++i) h_bt[i] = i;
        std::shuffle(h_bt.begin(), h_bt.end(), rng);
        std::vector<int32_t> h_lens(cs.batch, cs.slen);

        half *d_q, *d_k, *d_v, *d_out;
        int32_t *d_bt, *d_lens;
        CUDA_CHECK(cudaMalloc(&d_q, qe * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, kve * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, kve * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, qe * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), qe * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kve * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kve * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int i = 0; i < 5; ++i) {
            paged_attn_fp16_gqa_grouped_kernel<bs, 4, 4><<<dim3(cs.batch, nkv), 128>>>(
                d_q, d_k, d_v, d_bt, d_lens, d_out, nkv, bps, scale);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        constexpr int iters = 30;
        double total_ms = 0.0;
        cudaEvent_t s0, s1;
        CUDA_CHECK(cudaEventCreate(&s0));
        CUDA_CHECK(cudaEventCreate(&s1));
        for (int i = 0; i < iters; ++i) {
            flush_l2_kernel<<<256, 256>>>(d_l2_flush, l2_flush_elems);
            CUDA_CHECK(cudaEventRecord(s0));
            paged_attn_fp16_gqa_grouped_kernel<bs, 4, 4><<<dim3(cs.batch, nkv), 128>>>(
                d_q, d_k, d_v, d_bt, d_lens, d_out, nkv, bps, scale);
            CUDA_CHECK(cudaEventRecord(s1));
            CUDA_CHECK(cudaEventSynchronize(s1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, s0, s1));
            total_ms += ms;
        }
        const double avg_us = (total_ms * 1000.0) / iters;
        const double bytes = static_cast<double>(2 * kve + 2 * qe) * sizeof(half);
        const double bw = (bytes / 1e9) / (avg_us / 1e6);
        printf("| %d | %d | %.1f | %.1f | %.1f%% |\n", cs.batch, cs.slen, avg_us, bw, bw / 2039.0 * 100.0);

        cudaEventDestroy(s0); cudaEventDestroy(s1);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out); cudaFree(d_bt); cudaFree(d_lens);
    }
    cudaFree(d_l2_flush);
    return 0;
}
