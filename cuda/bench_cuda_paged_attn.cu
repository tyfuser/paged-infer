/*
 * Legacy v1/v2 FP32 CUDA verification & warm-L2 microbenchmark for paged_attention_decode_kernel
 * (NVIDIA sm_80 only; uses zero-filled warm-L2 buffers for quick profiling).
 *
 * For rigorous cold-L2 FP16 A800 benchmarks (PRNG data + shuffled block tables + 96 MiB L2 flush),
 * use `cuda/bench_a800_rigorous.cu`.
 *
 * Build & run on NVIDIA A800/A100 (sm_80):
 *   nvcc -O3 -std=c++17 -arch=sm_80 cuda/bench_cuda_paged_attn.cu -o build/bench_cuda_paged_attn
 *   ./build/bench_cuda_paged_attn
 */

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#error "Legacy sm_80-only benchmark. Use paged_attention_kernel.cu or bench_a800_rigorous.cu on ROCm/HIP."
#endif

#include "paged_attention_kernel.cu"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

static void cpu_reference_decode(
    const float* query,
    const float* k_cache,
    const float* v_cache,
    const int32_t* block_tables,
    const int32_t* seq_lens,
    float* output,
    int32_t num_seqs,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    int32_t max_blocks_per_seq) {
    const int32_t group_size = num_q_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const size_t block_stride = static_cast<size_t>(num_kv_heads) * block_size * head_dim;
    const size_t kv_head_stride = static_cast<size_t>(block_size) * head_dim;

    for (int32_t s = 0; s < num_seqs; ++s) {
        const int32_t slen = seq_lens[s];
        const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
        std::vector<float> scores(slen);
        for (int32_t qh = 0; qh < num_q_heads; ++qh) {
            const int32_t kvh = qh / group_size;
            const float* q = query + (static_cast<size_t>(s) * num_q_heads + qh) * head_dim;
            float* out = output + (static_cast<size_t>(s) * num_q_heads + qh) * head_dim;

            float max_s = -1e30f;
            for (int32_t t = 0; t < slen; ++t) {
                const int32_t pb = bt[t / block_size];
                const int32_t slot = t % block_size;
                const float* k = k_cache + static_cast<size_t>(pb) * block_stride +
                                 static_cast<size_t>(kvh) * kv_head_stride +
                                 static_cast<size_t>(slot) * head_dim;
                float dot = 0.0f;
                for (int32_t d = 0; d < head_dim; ++d) dot += q[d] * k[d];
                scores[t] = dot * scale;
                max_s = std::max(max_s, scores[t]);
            }
            float denom = 0.0f;
            for (int32_t t = 0; t < slen; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                denom += scores[t];
            }
            std::fill(out, out + head_dim, 0.0f);
            for (int32_t t = 0; t < slen; ++t) {
                const float w = scores[t] / denom;
                const int32_t pb = bt[t / block_size];
                const int32_t slot = t % block_size;
                const float* v = v_cache + static_cast<size_t>(pb) * block_stride +
                                 static_cast<size_t>(kvh) * kv_head_stride +
                                 static_cast<size_t>(slot) * head_dim;
                for (int32_t d = 0; d < head_dim; ++d) out[d] += w * v[d];
            }
        }
    }
}

int main() {
    cudaDeviceProp prop {};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (SM %d.%d, %.1f GiB HBM)\n", prop.name, prop.major, prop.minor,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    constexpr int32_t num_q_heads = 32;
    constexpr int32_t num_kv_heads = 8;  // Llama-3 / Qwen2.5-style 4:1 GQA
    constexpr int32_t head_dim = 128;
    constexpr int32_t block_size = 16;

    // 1. Numerical Verification against CPU FP32 reference (scrambled non-contiguous physical blocks)
    {
        const int32_t num_seqs = 4;
        const int32_t seq_len = 251;
        const int32_t blocks_per_seq = (seq_len + block_size - 1) / block_size;
        const int32_t total_blocks = num_seqs * blocks_per_seq;

        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.25f);

        std::vector<float> h_q(num_seqs * num_q_heads * head_dim);
        std::vector<float> h_k(static_cast<size_t>(total_blocks) * num_kv_heads * block_size * head_dim);
        std::vector<float> h_v(h_k.size());
        for (float& x : h_q) x = nd(rng);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);

        std::vector<int32_t> h_bt(total_blocks);
        for (int32_t i = 0; i < total_blocks; ++i) h_bt[i] = total_blocks - 1 - i;
        std::shuffle(h_bt.begin(), h_bt.end(), rng);
        std::vector<int32_t> h_lens(num_seqs, seq_len);

        float *d_q, *d_k, *d_v, *d_out;
        int32_t *d_bt, *d_lens;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, h_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        paged_infer::gpu::launch_paged_attention_decode_v2_d128_b16(
            d_q, d_k, d_v, d_bt, d_lens, d_out, num_seqs, num_q_heads, num_kv_heads, blocks_per_seq, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_gpu_out(h_q.size()), h_cpu_out(h_q.size());
        CUDA_CHECK(cudaMemcpy(h_gpu_out.data(), d_out, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_reference_decode(h_q.data(), h_k.data(), h_v.data(), h_bt.data(), h_lens.data(),
                             h_cpu_out.data(), num_seqs, num_q_heads, num_kv_heads, head_dim, block_size, blocks_per_seq);

        float max_err = 0.0f;
        for (size_t i = 0; i < h_gpu_out.size(); ++i) {
            max_err = std::max(max_err, std::fabs(h_gpu_out[i] - h_cpu_out[i]));
        }
        printf("CUDA v2 (4-Warp float4) vs CPU FP32 Verification: max_abs_err = %.3e (%s)\n\n",
               max_err, max_err < 1e-5f ? "PASS" : "FAIL");
        if (max_err >= 1e-5f) return 1;

        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_bt));
        CUDA_CHECK(cudaFree(d_lens));
    }

    // 2. HBM Bandwidth & Latency Benchmark: v1 (1-warp scalar) vs v2 (4-warp float4 register)
    printf("| Batch | Seq Len | v1 Latency (us) | v2 Latency (us) | Speedup | v2 HBM BW (GB/s) |\n");
    printf("| ---: | ---: | ---: | ---: | ---: | ---: |\n");

    struct Case { int32_t batch; int32_t slen; };
    const Case cases[] = {
        {1, 2048}, {8, 2048}, {32, 2048}, {32, 4096}, {64, 4096}, {32, 8192},
    };

    for (const auto& cs : cases) {
        const int32_t blocks_per_seq = (cs.slen + block_size - 1) / block_size;
        const int32_t total_blocks = cs.batch * blocks_per_seq;
        const size_t q_elems = static_cast<size_t>(cs.batch) * num_q_heads * head_dim;
        const size_t kv_elems = static_cast<size_t>(total_blocks) * num_kv_heads * block_size * head_dim;

        std::vector<int32_t> h_bt(total_blocks);
        for (int32_t i = 0; i < total_blocks; ++i) h_bt[i] = i;
        std::vector<int32_t> h_lens(cs.batch, cs.slen);

        float *d_q, *d_k, *d_v, *d_out;
        int32_t *d_bt, *d_lens;
        CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_k, kv_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_v, kv_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, q_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_lens, h_lens.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_q, 0, q_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_k, 0, kv_elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v, 0, kv_elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lens, h_lens.data(), h_lens.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto bench_fn = [&](bool use_v2) -> double {
            for (int i = 0; i < 10; ++i) {
                if (use_v2)
                    paged_infer::gpu::launch_paged_attention_decode_v2_d128_b16(
                        d_q, d_k, d_v, d_bt, d_lens, d_out, cs.batch, num_q_heads, num_kv_heads, blocks_per_seq, nullptr);
                else
                    paged_infer::gpu::launch_paged_attention_decode_d128_b16(
                        d_q, d_k, d_v, d_bt, d_lens, d_out, cs.batch, num_q_heads, num_kv_heads, blocks_per_seq, nullptr);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            cudaEvent_t ev_start, ev_stop;
            CUDA_CHECK(cudaEventCreate(&ev_start));
            CUDA_CHECK(cudaEventCreate(&ev_stop));
            constexpr int iters = 100;
            CUDA_CHECK(cudaEventRecord(ev_start));
            for (int i = 0; i < iters; ++i) {
                if (use_v2)
                    paged_infer::gpu::launch_paged_attention_decode_v2_d128_b16(
                        d_q, d_k, d_v, d_bt, d_lens, d_out, cs.batch, num_q_heads, num_kv_heads, blocks_per_seq, nullptr);
                else
                    paged_infer::gpu::launch_paged_attention_decode_d128_b16(
                        d_q, d_k, d_v, d_bt, d_lens, d_out, cs.batch, num_q_heads, num_kv_heads, blocks_per_seq, nullptr);
            }
            CUDA_CHECK(cudaEventRecord(ev_stop));
            CUDA_CHECK(cudaEventSynchronize(ev_stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
            CUDA_CHECK(cudaEventDestroy(ev_start));
            CUDA_CHECK(cudaEventDestroy(ev_stop));
            return (static_cast<double>(ms) * 1000.0) / iters;
        };

        const double v1_us = bench_fn(false);
        const double v2_us = bench_fn(true);
        const double bytes = static_cast<double>(2 * kv_elems + 2 * q_elems) * sizeof(float);
        const double v2_bw = (bytes / 1e9) / (v2_us / 1e6);
        printf("| %d | %d | %.1f | %.1f | %.2fx | %.1f |\n",
               cs.batch, cs.slen, v1_us, v2_us, v1_us / v2_us, v2_bw);
        CUDA_CHECK(cudaFree(d_q));
        CUDA_CHECK(cudaFree(d_k));
        CUDA_CHECK(cudaFree(d_v));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_bt));
        CUDA_CHECK(cudaFree(d_lens));
    }
    return 0;
}
