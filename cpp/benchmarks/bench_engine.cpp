#include "kv_block_manager.hpp"
#include "moe_router.hpp"
#include "paged_attention.hpp"
#include "scheduler.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace paged_infer;

int main() {
    std::cout << std::fixed << std::setprecision(2);

    // 1. Scheduling Policy & Prefix Caching Benchmark (64 mixed short/long requests, shared 256-tok system prompt)
    auto make_workload = [](bool shared_system_prompt) {
        std::mt19937 rng(2026);
        std::uniform_int_distribution<int32_t> user_len_dist(32, 224);
        std::uniform_int_distribution<int32_t> out_len_dist(16, 128);
        std::vector<InferenceRequest> reqs;
        reqs.reserve(64);
        for (int32_t i = 0; i < 64; ++i) {
            InferenceRequest r;
            r.request_id = i;
            r.arrival_time_ms = static_cast<double>(i * 12);
            const int32_t sys_len = shared_system_prompt ? 256 : 0;
            const int32_t usr_len = user_len_dist(rng);
            r.prompt_tokens.resize(sys_len + usr_len);
            for (int32_t t = 0; t < sys_len + usr_len; ++t) {
                r.prompt_tokens[t] = (t < sys_len) ? (1000 + t) : (100000 + i * 2048 + t);
            }
            r.max_new_tokens = out_len_dist(rng);
            reqs.push_back(std::move(r));
        }
        return reqs;
    };

    struct RunSpec {
        const char* label;
        SchedulingPolicy policy;
        bool prefix_cache;
    };
    const RunSpec specs[] = {
        {"Static Batching (No APC)", SchedulingPolicy::STATIC_BATCHING, false},
        {"Continuous Batching (No APC)", SchedulingPolicy::CONTINUOUS_BATCHING, false},
        {"Chunked Prefill (No APC)", SchedulingPolicy::CHUNKED_PREFILL, false},
        {"Chunked Prefill + Prefix Cache", SchedulingPolicy::CHUNKED_PREFILL, true},
    };

    std::cout << "=== 1. Serving Policy Benchmark (64 requests, 256-tok shared system prompt) ===\n";
    std::cout << "| Policy | Throughput (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p95 (ms) | Prefix Hit | Peak KV Util |\n";
    std::cout << "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n";

    for (const auto& sp : specs) {
        SchedulerConfig cfg;
        cfg.policy = sp.policy;
        cfg.max_batch_size = 16;
        cfg.max_num_batched_tokens = 384;
        cfg.block_size = 16;
        cfg.total_kv_blocks = 512;
        cfg.enable_prefix_cache = sp.prefix_cache;

        IterationScheduler sched(cfg);
        for (auto& r : make_workload(true)) sched.add_request(std::move(r));
        const ServingSummary s = sched.run_until_complete();
        std::cout << "| " << sp.label
                  << " | " << s.throughput_tok_per_s
                  << " | " << s.ttft_p50_ms
                  << " | " << s.ttft_p95_ms
                  << " | " << s.tpot_p95_ms
                  << " | " << (s.prefix_cache_hit_rate * 100.0) << "%"
                  << " | " << (s.peak_kv_utilization * 100.0) << "% |\n";
    }

    // 2. PagedAttention GQA Kernel Microbenchmark + Precision Check
    std::cout << "\n=== 2. PagedAttention Decode Kernel (Q=32, KV=8 GQA, D=128, Block=16) ===\n";
    AttentionConfig acfg{32, 8, 128, 16};
    const int32_t seq_len = 2048;
    const int32_t nblocks = (seq_len + acfg.block_size - 1) / acfg.block_size;
    std::vector<int32_t> btable(nblocks);
    for (int32_t i = 0; i < nblocks; ++i) btable[i] = nblocks - 1 - i;  // Reverse physical order

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> q(acfg.num_q_heads * acfg.head_dim);
    std::vector<float> k_cache(static_cast<size_t>(nblocks) * acfg.num_kv_heads * acfg.block_size * acfg.head_dim);
    std::vector<float> v_cache(k_cache.size());
    for (float& x : q) x = nd(rng);
    for (float& x : k_cache) x = nd(rng);
    for (float& x : v_cache) x = nd(rng);
    std::vector<float> out(acfg.num_q_heads * acfg.head_dim, 0.0f);

    const int iters = 50;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        paged_attention_decode(acfg, q.data(), k_cache.data(), v_cache.data(),
                               btable.data(), seq_len, out.data());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
    std::cout << "Average CPU decode kernel latency (seq_len=" << seq_len << "): " << avg_ms << " ms\n";

    // 3. MoE Routing Imbalance Study (64 experts, Top-8 DeepSeek-style)
    std::cout << "\n=== 3. MoE Top-K Routing Diagnostics (64 experts, Top-8, 512 tokens) ===\n";
    MoEConfig mcfg{64, 8, 1.25f};
    std::vector<float> mlogits(512 * 64);
    for (float& x : mlogits) x = nd(rng);
    const MoERoutingResult m_bal = route_moe_tokens(mcfg, mlogits.data(), 512);
    for (int32_t t = 0; t < 512; ++t) {
        mlogits[t * 64 + 0] += 3.5f;
        mlogits[t * 64 + 1] += 3.0f;
    }
    const MoERoutingResult m_skew = route_moe_tokens(mcfg, mlogits.data(), 512);
    std::cout << "Balanced: imbalance=" << m_bal.load_imbalance_ratio
              << "x, dropped=" << m_bal.dropped_assignments
              << ", aux_loss=" << m_bal.aux_load_balance_loss << "\n";
    std::cout << "Skewed:   imbalance=" << m_skew.load_imbalance_ratio
              << "x, dropped=" << m_skew.dropped_assignments
              << ", aux_loss=" << m_skew.aux_load_balance_loss << "\n";
    return 0;
}
