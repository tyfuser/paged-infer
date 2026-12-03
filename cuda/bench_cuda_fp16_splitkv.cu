/*
 * Legacy v3 FP16 (half) Split-KV PagedAttention Benchmark (NVIDIA sm_80 Warp-32 ONLY).
 *
 * NOTE:
 * - This is an early development microbenchmark using zero-filled warm-L2 buffers.
 * - For rigorous cold-L2 A800 numbers (PRNG data + shuffled block tables + 96 MiB L2 flush)
 *   and Wavefront-64 portability, use `cuda/bench_a800_rigorous.cu` or
 *   `cuda/paged_attention_kernel.cu`.
 */

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#error "Legacy sm_80-only benchmark. Use paged_attention_kernel.cu or bench_a800_rigorous.cu on ROCm/HIP."
#else
constexpr int kCudaWarpSize = 32;
#endif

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

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#ifdef __HIP_PLATFORM_AMD__
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset);
    }
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
#endif
    return val;
}

/**
 * Stage 1 of FlashDecoding Split-KV FP16 PagedAttention (HEAD_DIM=128, BLOCK_SIZE=16, 4 warps).
 * Grid:  (num_seqs, num_q_heads, num_splits)
 * Block: (128) = 4 warps x 32 lanes; each lane owns 4 halfs (half2 x 2 = 64-bit load) -> 32 * 4 = 128 dims!
 */
template <int BLOCK_SIZE, int NUM_WARPS = 4>
__global__ void paged_attention_fp16_splitkv_stage1(
    const half* __restrict__ query,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ partial_out,   // [num_seqs, num_q_heads, num_splits, HEAD_DIM]
    float* __restrict__ partial_m,     // [num_seqs, num_q_heads, num_splits]
    float* __restrict__ partial_l,     // [num_seqs, num_q_heads, num_splits]
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t max_blocks_per_seq,
    int32_t num_splits,
    float scale) {
    constexpr int HEAD_DIM = 128;
    constexpr int ELEMS_PER_LANE = HEAD_DIM / kCudaWarpSize;
    const int32_t seq_idx = blockIdx.x;
    const int32_t q_head = blockIdx.y;
    const int32_t split_idx = blockIdx.z;
    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid / warpSize;
    const int32_t lane = tid & (warpSize - 1);

    const int32_t seq_len = seq_lens[seq_idx];
    const int32_t num_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int32_t blocks_per_split = (num_blocks + num_splits - 1) / num_splits;
    const int32_t b_start = split_idx * blocks_per_split;
    const int32_t b_end = min(num_blocks, b_start + blocks_per_split);

    const size_t split_meta_idx =
        (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * num_splits + split_idx;

    if (b_start >= b_end) {
        if (tid == 0) {
            partial_m[split_meta_idx] = -FLT_MAX;
            partial_l[split_meta_idx] = 0.0f;
        }
        return;
    }

    const int32_t kv_head = q_head / (num_q_heads / num_kv_heads);
    const int32_t d_off = lane * ELEMS_PER_LANE;  // 32 lanes * 4 halfs = 128

    // Load 4 halfs (64-bit uint2) of Q into FP32 registers
    const half* q_ptr = query + (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * HEAD_DIM;
    const uint2 q_raw = *reinterpret_cast<const uint2*>(q_ptr + d_off);
    const half2 qh0 = *reinterpret_cast<const half2*>(&q_raw.x);
    const half2 qh1 = *reinterpret_cast<const half2*>(&q_raw.y);
    const float2 q0 = __half22float2(qh0);
    const float2 q1 = __half22float2(qh1);

    const int32_t* bt = block_tables + static_cast<size_t>(seq_idx) * max_blocks_per_seq;
    const size_t block_stride = static_cast<size_t>(num_kv_heads) * BLOCK_SIZE * HEAD_DIM;
    const size_t kv_head_stride = static_cast<size_t>(BLOCK_SIZE) * HEAD_DIM;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int32_t lb = b_start + warp_id; lb < b_end; lb += NUM_WARPS) {
        const int32_t pb = bt[lb];
        const int32_t toks = min(BLOCK_SIZE, seq_len - lb * BLOCK_SIZE);
        const half* k_base = k_cache + static_cast<size_t>(pb) * block_stride +
                             static_cast<size_t>(kv_head) * kv_head_stride;
        const half* v_base = v_cache + static_cast<size_t>(pb) * block_stride +
                             static_cast<size_t>(kv_head) * kv_head_stride;

        for (int32_t t = 0; t < toks; ++t) {
            const uint2 k_raw = *reinterpret_cast<const uint2*>(k_base + static_cast<size_t>(t) * HEAD_DIM + d_off);
            const uint2 v_raw = *reinterpret_cast<const uint2*>(v_base + static_cast<size_t>(t) * HEAD_DIM + d_off);
            const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&k_raw.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&k_raw.y));
            const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&v_raw.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&v_raw.y));

            const float dot = q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y;
            const float score = warp_reduce_sum_f32(dot) * scale;
            const float m_new = fmaxf(m_i, score);
            const float alpha = (m_i == -FLT_MAX) ? 0.0f : __expf(m_i - m_new);
            const float p = __expf(score - m_new);

            l_i = l_i * alpha + p;
            acc0 = acc0 * alpha + p * v0.x;
            acc1 = acc1 * alpha + p * v0.y;
            acc2 = acc2 * alpha + p * v1.x;
            acc3 = acc3 * alpha + p * v1.y;
            m_i = m_new;
        }
    }

    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_l[NUM_WARPS];
    __shared__ float smem_acc[NUM_WARPS][HEAD_DIM + 4];

    if (lane == 0) {
        smem_m[warp_id] = m_i;
        smem_l[warp_id] = l_i;
    }
    *reinterpret_cast<float4*>(&smem_acc[warp_id][d_off]) = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();

    if (warp_id == 0) {
        float mg = -FLT_MAX;
        for (int w = 0; w < NUM_WARPS; ++w) mg = fmaxf(mg, smem_m[w]);
        float lg = 0.0f;
        float4 fa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (smem_l[w] > 0.0f) {
                const float sw = __expf(smem_m[w] - mg);
                lg += smem_l[w] * sw;
                const float4 a = *reinterpret_cast<const float4*>(&smem_acc[w][d_off]);
                fa.x += a.x * sw;
                fa.y += a.y * sw;
                fa.z += a.z * sw;
                fa.w += a.w * sw;
            }
        }
        if (lane == 0) {
            partial_m[split_meta_idx] = mg;
            partial_l[split_meta_idx] = lg;
        }
        *reinterpret_cast<float4*>(partial_out + split_meta_idx * HEAD_DIM + d_off) = fa;
    }
}

/**
 * Stage 2: Cross-split FlashDecoding log-sum-exp reduction -> final FP16 output.
 * Grid:  (num_seqs, num_q_heads)
 * Block: (32) — one warp reduces all splits across HEAD_DIM=128 in registers
 */
__global__ void paged_attention_fp16_splitkv_stage2(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    half* __restrict__ output,
    int32_t num_q_heads,
    int32_t num_splits) {
    constexpr int HEAD_DIM = 128;
    constexpr int ELEMS_PER_LANE = HEAD_DIM / kCudaWarpSize;
    const int32_t seq_idx = blockIdx.x;
    const int32_t q_head = blockIdx.y;
    const int32_t lane = threadIdx.x;
    const int32_t d_off = lane * ELEMS_PER_LANE;

    const size_t base_meta = (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * num_splits;

    float mg = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        mg = fmaxf(mg, partial_m[base_meta + s]);
    }

    float lg = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base_meta + s];
        if (ls > 0.0f) {
            const float sw = __expf(partial_m[base_meta + s] - mg);
            lg += ls * sw;
            const float4 p = *reinterpret_cast<const float4*>(
                partial_out + (base_meta + s) * HEAD_DIM + d_off);
            acc.x += p.x * sw;
            acc.y += p.y * sw;
            acc.z += p.z * sw;
            acc.w += p.w * sw;
        }
    }

    const float inv_l = 1.0f / fmaxf(lg, 1e-12f);
    const half2 h0 = __float22half2_rn(make_float2(acc.x * inv_l, acc.y * inv_l));
    const half2 h1 = __float22half2_rn(make_float2(acc.z * inv_l, acc.w * inv_l));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h0);
    packed.y = *reinterpret_cast<const uint32_t*>(&h1);

    half* out_ptr = output + (static_cast<size_t>(seq_idx) * num_q_heads + q_head) * HEAD_DIM;
    *reinterpret_cast<uint2*>(out_ptr + d_off) = packed;
}

static void cpu_fp32_ref(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const std::vector<int32_t>& bt,
    const std::vector<int32_t>& lens,
    std::vector<float>& out,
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
    printf("GPU: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    constexpr int32_t nq = 32, nkv = 8, hd = 128, bs = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // 1. Numerical Verification (Split-KV=8 FP16 vs CPU FP32 reference)
    {
        const int32_t num_seqs = 4, slen = 507, bps = (slen + bs - 1) / bs, nblks = num_seqs * bps;
        const int32_t nsplits = 8;
        std::mt19937 rng(7);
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

        paged_attention_fp16_splitkv_stage1<bs, 4><<<dim3(num_seqs, nq, nsplits), 128>>>(
            d_q, d_k, d_v, d_bt, d_lens, d_po, d_pm, d_pl, nq, nkv, bps, nsplits, scale);
        paged_attention_fp16_splitkv_stage2<<<dim3(num_seqs, nq), kCudaWarpSize>>>(
            d_po, d_pm, d_pl, d_out, nq, nsplits);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<half> h_go(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_go.data(), d_out, h_q.size() * sizeof(half), cudaMemcpyDeviceToHost));
        std::vector<float> h_ref(h_q.size());
        cpu_fp32_ref(h_qf, h_kf, h_vf, h_bt, h_lens, h_ref, num_seqs, nq, nkv, hd, bs, bps);

        float max_err = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(__half2float(h_go[i]) - h_ref[i]));
        }
        printf("FP16 Split-KV (splits=8) vs CPU FP32 Verification: max_abs_err = %.3e (%s)\n\n",
               max_err, max_err < 1e-3f ? "PASS" : "FAIL");
        if (max_err >= 1e-3f) return 1;

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
        cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_bt); cudaFree(d_lens);
    }

    // 2. Benchmark FP16 Split-KV FlashDecoding on A800
    printf("| Batch | Seq Len | Splits | Avg Latency (us) | Effective HBM BW (GB/s) |\n");
    printf("| ---: | ---: | ---: | ---: | ---: |\n");
    struct Case { int32_t batch; int32_t slen; int32_t splits; };
    const Case cases[] = {
        {1, 2048, 8}, {1, 8192, 16}, {8, 2048, 4}, {32, 2048, 2}, {32, 4096, 2}, {64, 4096, 1}, {32, 8192, 2},
    };
    for (const auto& cs : cases) {
        const int32_t bps = (cs.slen + bs - 1) / bs;
        const int32_t nblks = cs.batch * bps;
        const size_t qe = static_cast<size_t>(cs.batch) * nq * hd;
        const size_t kve = static_cast<size_t>(nblks) * nkv * bs * hd;
        std::vector<int32_t> h_bt(nblks);
        for (int32_t i = 0; i < nblks; ++i) h_bt[i] = i;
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
        CUDA_CHECK(cudaMemset(d_q, 0, qe * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_k, 0, kve * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_v, 0, kve * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto launch = [&]() {
            paged_attention_fp16_splitkv_stage1<bs, 4><<<dim3(cs.batch, nq, cs.splits), 128>>>(
                d_q, d_k, d_v, d_bt, d_lens, d_po, d_pm, d_pl, nq, nkv, bps, cs.splits, scale);
            paged_attention_fp16_splitkv_stage2<<<dim3(cs.batch, nq), kCudaWarpSize>>>(
                d_po, d_pm, d_pl, d_out, nq, cs.splits);
        };
        for (int i = 0; i < 10; ++i) launch();
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t s0, s1;
        CUDA_CHECK(cudaEventCreate(&s0));
        CUDA_CHECK(cudaEventCreate(&s1));
        constexpr int iters = 100;
        CUDA_CHECK(cudaEventRecord(s0));
        for (int i = 0; i < iters; ++i) launch();
        CUDA_CHECK(cudaEventRecord(s1));
        CUDA_CHECK(cudaEventSynchronize(s1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, s0, s1));
        const double us = (static_cast<double>(ms) * 1000.0) / iters;
        const double bytes = static_cast<double>(2 * kve + 2 * qe) * sizeof(half);
        const double bw = (bytes / 1e9) / (us / 1e6);
        printf("| %d | %d | %d | %.1f | %.1f |\n", cs.batch, cs.slen, cs.splits, us, bw);

        cudaEventDestroy(s0); cudaEventDestroy(s1);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
        cudaFree(d_po); cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_bt); cudaFree(d_lens);
    }
    return 0;
}
