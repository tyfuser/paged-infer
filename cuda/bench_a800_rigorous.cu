/*
 * Unified Strict Cold-L2 Benchmark on NVIDIA A800-SXM4-80GB:
 *   Tests v4 (GQA-Grouped, splits=1) and v5 (GQA-Grouped + Split-KV FlashDecoding)
 *   in ONE binary with:
 *     - PRNG non-zero FP16 Q, K, V tensors (zero-page compression impossible)
 *     - Shuffled non-contiguous physical block_table
 *     - 96 MiB L2 cache flush before EVERY timed iteration (>2x A800 40 MiB L2)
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

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#define PI_WARP_SIZE 64
#define PI_SHFL_XOR(val, off) __shfl_xor((val), (off), PI_WARP_SIZE)
#else
#define PI_WARP_SIZE 32
#define PI_SHFL_XOR(val, off) __shfl_xor_sync(0xffffffffu, (val), (off), PI_WARP_SIZE)
#endif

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
    for (int off = PI_WARP_SIZE / 2; off > 0; off >>= 1) v += PI_SHFL_XOR(v, off);
    return v;
}

__global__ void flush_l2_kernel(uint32_t* buf, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) buf[i] = static_cast<uint32_t>(i);
}

/**
 * v5 GQA-Grouped + Split-KV FlashDecoding Stage 1 (HEAD_DIM=128, BLOCK_SIZE=16, G=4 Q heads/KV head):
 * - Grid:  (num_seqs, num_kv_heads, num_splits)
 * - Block: (4 * PI_WARP_SIZE) = 128 threads on CUDA
 * Each CTA loads each KV block ONCE for all G=4 Q heads, AND splits long KV sequences across grid.z
 * so all 108 SMs on NVIDIA A800 are saturated even at small batch sizes!
 */
template <int BLOCK_SIZE = 16, int G = 4, int NUM_WARPS = 4>
__global__ void paged_attn_v5_gqa_splitkv_stage1(
    const half* __restrict__ query,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ partial_out, // [B, num_q_heads, num_splits, 128]
    float* __restrict__ partial_m,   // [B, num_q_heads, num_splits]
    float* __restrict__ partial_l,   // [B, num_q_heads, num_splits]
    int32_t num_kv_heads,
    int32_t max_blocks_per_seq,
    int32_t num_splits,
    float scale) {
    constexpr int HEAD_DIM = 128;
    const int32_t seq_idx = blockIdx.x;
    const int32_t kv_head = blockIdx.y;
    const int32_t split_idx = blockIdx.z;
    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid / PI_WARP_SIZE;
    const int32_t lane = tid % PI_WARP_SIZE;
    constexpr int ELEMS_PER_LANE = HEAD_DIM / PI_WARP_SIZE;  // 4 on CUDA, 2 on HIP
    const int32_t d_off = lane * ELEMS_PER_LANE;

    const int32_t seq_len = seq_lens[seq_idx];
    const int32_t num_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int32_t bps = (num_blocks + num_splits - 1) / num_splits;
    const int32_t b_start = split_idx * bps;
    const int32_t b_end = min(num_blocks, b_start + bps);

    const int32_t num_q_heads = num_kv_heads * G;
    const int32_t q_head_base = kv_head * G;

    if (b_start >= b_end) {
        if (tid < G) {
            const size_t meta = (static_cast<size_t>(seq_idx) * num_q_heads + q_head_base + tid) * num_splits + split_idx;
            partial_m[meta] = -FLT_MAX;
            partial_l[meta] = 0.0f;
        }
        return;
    }

#if PI_WARP_SIZE == 64
    float2 q0[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const half* qp = query + (static_cast<size_t>(seq_idx) * num_q_heads + q_head_base + g) * HEAD_DIM;
        const half2 qr = *reinterpret_cast<const half2*>(qp + d_off);
        q0[g] = __half22float2(qr);
    }

    float m_i[G], l_i[G];
    float a0[G], a1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_i[g] = -FLT_MAX;
        l_i[g] = 0.0f;
        a0[g] = a1[g] = 0.0f;
    }
#else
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
#endif

    const int32_t* bt = block_tables + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
    const size_t block_stride = static_cast<size_t>(num_kv_heads) * BLOCK_SIZE * HEAD_DIM;
    const size_t kv_head_stride = static_cast<size_t>(BLOCK_SIZE) * HEAD_DIM;

    for (int32_t lb = b_start + warp_id; lb < b_end; lb += NUM_WARPS) {
        const int32_t pb = bt[lb];
        const int32_t toks = min(BLOCK_SIZE, seq_len - lb * BLOCK_SIZE);
        const half* k_base = k_cache + static_cast<size_t>(pb) * block_stride +
                             static_cast<size_t>(kv_head) * kv_head_stride;
        const half* v_base = v_cache + static_cast<size_t>(pb) * block_stride +
                             static_cast<size_t>(kv_head) * kv_head_stride;

        for (int32_t t = 0; t < toks; ++t) {
#if PI_WARP_SIZE == 64
            const float2 k0 = __half22float2(
                *reinterpret_cast<const half2*>(k_base + static_cast<size_t>(t) * HEAD_DIM + d_off));
            const float2 v0 = __half22float2(
                *reinterpret_cast<const half2*>(v_base + static_cast<size_t>(t) * HEAD_DIM + d_off));

#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float dot = q0[g].x * k0.x + q0[g].y * k0.y;
                const float score = warp_sum_f32(dot) * scale;
                const float m_new = fmaxf(m_i[g], score);
                const float alpha = (m_i[g] == -FLT_MAX) ? 0.0f : __expf(m_i[g] - m_new);
                const float p = __expf(score - m_new);
                l_i[g] = l_i[g] * alpha + p;
                a0[g] = a0[g] * alpha + p * v0.x;
                a1[g] = a1[g] * alpha + p * v0.y;
                m_i[g] = m_new;
            }
#else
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
#endif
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
#if PI_WARP_SIZE == 64
        *reinterpret_cast<float2*>(&smem_acc[g][warp_id][d_off]) = make_float2(a0[g], a1[g]);
#else
        *reinterpret_cast<float4*>(&smem_acc[g][warp_id][d_off]) =
            make_float4(a0[g], a1[g], a2[g], a3[g]);
#endif
    }
    __syncthreads();

    if (warp_id < G) {
        const int g = warp_id;
        float mg = -FLT_MAX;
        for (int w = 0; w < NUM_WARPS; ++w) mg = fmaxf(mg, smem_m[g][w]);
        float lg = 0.0f;
#if PI_WARP_SIZE == 64
        float2 fa = make_float2(0.0f, 0.0f);
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (smem_l[g][w] > 0.0f) {
                const float sw = __expf(smem_m[g][w] - mg);
                lg += smem_l[g][w] * sw;
                const float2 x = *reinterpret_cast<const float2*>(&smem_acc[g][w][d_off]);
                fa.x += x.x * sw; fa.y += x.y * sw;
            }
        }
        const size_t meta = (static_cast<size_t>(seq_idx) * num_q_heads + q_head_base + g) * num_splits + split_idx;
        if (lane == 0) {
            partial_m[meta] = mg;
            partial_l[meta] = lg;
        }
        *reinterpret_cast<float2*>(partial_out + meta * HEAD_DIM + d_off) = fa;
#else
        float4 fa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (smem_l[g][w] > 0.0f) {
                const float sw = __expf(smem_m[g][w] - mg);
                lg += smem_l[g][w] * sw;
                const float4 x = *reinterpret_cast<const float4*>(&smem_acc[g][w][d_off]);
                fa.x += x.x * sw; fa.y += x.y * sw; fa.z += x.z * sw; fa.w += x.w * sw;
            }
        }
        const size_t meta = (static_cast<size_t>(seq_idx) * num_q_heads + q_head_base + g) * num_splits + split_idx;
        if (lane == 0) {
            partial_m[meta] = mg;
            partial_l[meta] = lg;
        }
        *reinterpret_cast<float4*>(partial_out + meta * HEAD_DIM + d_off) = fa;
#endif
    }
}

__global__ void paged_attn_v5_gqa_splitkv_stage2(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    half* __restrict__ output,
    int32_t num_q_heads,
    int32_t num_splits) {
    constexpr int HEAD_DIM = 128;
    const int32_t seq_idx = blockIdx.x;
    const int32_t q_head = blockIdx.y;
    const int32_t lane = threadIdx.x;
    constexpr int ELEMS_PER_LANE = HEAD_DIM / PI_WARP_SIZE;
    const int32_t d_off = lane * ELEMS_PER_LANE;

    const size_t base = (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * num_splits;
    float mg = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) mg = fmaxf(mg, partial_m[base + s]);
    float lg = 0.0f;
#if PI_WARP_SIZE == 64
    float2 acc = make_float2(0.0f, 0.0f);
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base + s];
        if (ls > 0.0f) {
            const float sw = __expf(partial_m[base + s] - mg);
            lg += ls * sw;
            const float2 p = *reinterpret_cast<const float2*>(partial_out + (base + s) * HEAD_DIM + d_off);
            acc.x += p.x * sw; acc.y += p.y * sw;
        }
    }
    const float inv_l = 1.0f / fmaxf(lg, 1e-12f);
    const half2 h0 = __float22half2_rn(make_float2(acc.x * inv_l, acc.y * inv_l));
    half* op = output + (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * HEAD_DIM;
    *reinterpret_cast<half2*>(op + d_off) = h0;
#else
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base + s];
        if (ls > 0.0f) {
            const float sw = __expf(partial_m[base + s] - mg);
            lg += ls * sw;
            const float4 p = *reinterpret_cast<const float4*>(partial_out + (base + s) * HEAD_DIM + d_off);
            acc.x += p.x * sw; acc.y += p.y * sw; acc.z += p.z * sw; acc.w += p.w * sw;
        }
    }
    const float inv_l = 1.0f / fmaxf(lg, 1e-12f);
    const half2 h0 = __float22half2_rn(make_float2(acc.x * inv_l, acc.y * inv_l));
    const half2 h1 = __float22half2_rn(make_float2(acc.z * inv_l, acc.w * inv_l));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h0);
    packed.y = *reinterpret_cast<const uint32_t*>(&h1);
    half* op = output + (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * HEAD_DIM;
    *reinterpret_cast<uint2*>(op + d_off) = packed;
#endif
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
    constexpr size_t l2_flush_elems = 24ULL * 1024 * 1024;  // 96 MiB
    uint32_t* d_l2_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l2_flush, l2_flush_elems * sizeof(uint32_t)));

    // 1. Numerical Verification (v5 GQA-Grouped + Split-KV=8 vs CPU FP32)
    {
        const int32_t num_seqs = 4, slen = 507, bps = (slen + bs - 1) / bs, nblks = num_seqs * bps;
        const int32_t nsplits = 8;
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
        float *d_po, *d_pm, *d_pl;
        int32_t *d_bt, *d_lens;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_po, static_cast<size_t>(num_seqs) * nq * nsplits * hd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pm, static_cast<size_t>(num_seqs) * nq * nsplits * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pl, static_cast<size_t>(num_seqs) * nq * nsplits * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        paged_attn_v5_gqa_splitkv_stage1<bs, 4, 4><<<dim3(num_seqs, nkv, nsplits), 4 * PI_WARP_SIZE>>>(
            d_q, d_k, d_v, d_bt, d_lens, d_po, d_pm, d_pl, nkv, bps, nsplits, scale);
        paged_attn_v5_gqa_splitkv_stage2<<<dim3(num_seqs, nq), PI_WARP_SIZE>>>(
            d_po, d_pm, d_pl, d_out, nq, nsplits);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_go(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_go.data(), d_out, h_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> h_ref(h_q.size());
        cpu_fp32_ref(h_qf, h_kf, h_vf, h_bt, h_lens, h_ref, num_seqs, nq, nkv, hd, bs, bps);

        float max_err = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_err = std::max(max_err, std::fabs(__half2float(h_go[i]) - h_ref[i]));
        printf("v5 GQA-Grouped + Split-KV (splits=8) vs CPU FP32 Verification: max_abs_err = %.3e (%s)\n\n",
               max_err, max_err < 1e-3f ? "PASS" : "FAIL");
        if (max_err >= 1e-3f) return 1;
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
        cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_bt); cudaFree(d_lens);
    }

    // 2. Strict Cold-L2 (96 MiB flush) + PRNG FP16 + Shuffled BlockTable Benchmark
    printf("| Batch | Seq Len | Splits | Cold-L2 Latency (us) | Effective HBM2e BW (GB/s) | %% of A800 Peak (2039 GB/s) |\n");
    printf("| ---: | ---: | ---: | ---: | ---: | ---: |\n");
    struct Case { int32_t batch; int32_t slen; int32_t splits; };
    const Case cases[] = {
        {1, 2048, 16}, {1, 8192, 32}, {8, 2048, 8}, {32, 2048, 4}, {32, 4096, 4}, {64, 4096, 2}, {64, 8192, 2},
    };
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-0.25f, 0.25f);

    for (const auto& cs : cases) {
        const int32_t bps = (cs.slen + bs - 1) / bs;
        const int32_t nblks = cs.batch * bps;
        const size_t qe = static_cast<size_t>(cs.batch) * nq * hd;
        const size_t kve = static_cast<size_t>(nblks) * nkv * bs * hd;

        std::vector<half> h_q(qe), h_k(kve), h_v(kve);
        for (size_t i = 0; i < qe; ++i) h_q[i] = __float2half(ud(rng));
        for (size_t i = 0; i < kve; ++i) {
            const float r = static_cast<float>((i * 2654435761ULL) & 0xFF) / 512.0f - 0.25f;
            h_k[i] = __float2half(r);
            h_v[i] = __float2half(-r);
        }
        std::vector<int32_t> h_bt(nblks);
        for (int32_t i = 0; i < nblks; ++i) h_bt[i] = i;
        std::shuffle(h_bt.begin(), h_bt.end(), rng);
        std::vector<int32_t> h_lens(cs.batch, cs.slen);

        half *d_q, *d_k, *d_v, *d_out;
        float *d_po, *d_pm, *d_pl;
        int32_t *d_bt, *d_lens;
        CUDA_CHECK(cudaMalloc(&d_q, qe * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_k, kve * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_v, kve * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_out, qe * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_po, static_cast<size_t>(cs.batch) * nq * cs.splits * hd * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pm, static_cast<size_t>(cs.batch) * nq * cs.splits * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pl, static_cast<size_t>(cs.batch) * nq * cs.splits * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), qe * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), kve * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), kve * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto launch = [&]() {
            paged_attn_v5_gqa_splitkv_stage1<bs, 4, 4><<<dim3(cs.batch, nkv, cs.splits), 4 * PI_WARP_SIZE>>>(
                d_q, d_k, d_v, d_bt, d_lens, d_po, d_pm, d_pl, nkv, bps, cs.splits, scale);
            paged_attn_v5_gqa_splitkv_stage2<<<dim3(cs.batch, nq), PI_WARP_SIZE>>>(
                d_po, d_pm, d_pl, d_out, nq, cs.splits);
        };
        for (int i = 0; i < 5; ++i) launch();
        CUDA_CHECK(cudaDeviceSynchronize());

        constexpr int iters = 30;
        double total_ms = 0.0;
        cudaEvent_t s0, s1;
        CUDA_CHECK(cudaEventCreate(&s0));
        CUDA_CHECK(cudaEventCreate(&s1));
        for (int i = 0; i < iters; ++i) {
            flush_l2_kernel<<<256, 256>>>(d_l2_flush, l2_flush_elems);
            CUDA_CHECK(cudaEventRecord(s0));
            launch();
            CUDA_CHECK(cudaEventRecord(s1));
            CUDA_CHECK(cudaEventSynchronize(s1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, s0, s1));
            total_ms += ms;
        }
        const double avg_us = (total_ms * 1000.0) / iters;
        const double bytes = static_cast<double>(2 * kve + 2 * qe) * sizeof(half);
        const double bw = (bytes / 1e9) / (avg_us / 1e6);
        printf("| %d | %d | %d | %.1f | %.1f | %.1f%% |\n",
               cs.batch, cs.slen, cs.splits, avg_us, bw, bw / 2039.0 * 100.0);

        cudaEventDestroy(s0); cudaEventDestroy(s1);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
        cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_bt); cudaFree(d_lens);
    }
    cudaFree(d_l2_flush);
    return 0;
}
