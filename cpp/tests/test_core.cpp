#include "kv_block_manager.hpp"
#include "moe_router.hpp"
#include "paged_attention.hpp"
#include "scheduler.hpp"

#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace paged_infer;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            throw std::runtime_error(std::string("CHECK failed: ") + #cond + " at line " +      \
                                     std::to_string(__LINE__));                                 \
        }                                                                                       \
    } while (0)

void test_block_allocator_prefix_cache_and_cow() {
    KVBlockManager mgr(/*num_blocks=*/16, /*block_size=*/4, /*enable_prefix_cache=*/true);

    // Sequence A: 10 tokens -> 2 full blocks (cached) + 1 partial block
    std::vector<int32_t> seq_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    int32_t cached_a = 0;
    auto tbl_a = mgr.allocate_prompt(seq_a, &cached_a);
    CHECK(tbl_a.has_value());
    CHECK(tbl_a->size() == 3);
    CHECK(cached_a == 0);

    // Sequence B shares first 8 tokens (2 full blocks) with A
    std::vector<int32_t> seq_b = {1, 2, 3, 4, 5, 6, 7, 8, 99, 100};
    int32_t cached_b = 0;
    auto tbl_b = mgr.allocate_prompt(seq_b, &cached_b);
    CHECK(tbl_b.has_value());
    CHECK(cached_b == 8);
    CHECK((*tbl_b)[0] == (*tbl_a)[0]);
    CHECK((*tbl_b)[1] == (*tbl_a)[1]);
    CHECK((*tbl_b)[2] != (*tbl_a)[2]);
    CHECK(mgr.ref_count((*tbl_a)[0]) == 2);
    CHECK(mgr.ref_count((*tbl_a)[1]) == 2);

    // Sequence C shares first 8 tokens exactly (2 full blocks, ends at block boundary)
    std::vector<int32_t> seq_c = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t cached_c = 0;
    auto tbl_c = mgr.allocate_prompt(seq_c, &cached_c);
    CHECK(tbl_c.has_value());
    CHECK(cached_c == 8);
    CHECK(mgr.ref_count((*tbl_c)[1]) == 3);

    // Appending a token at non-boundary on a shared tail block triggers Copy-on-Write
    std::vector<int32_t> shared_tail = *tbl_c;
    const int32_t old_tail = shared_tail.back();
    CHECK(mgr.append_token_slot(shared_tail, /*current_seq_len=*/7));
    CHECK(shared_tail.back() != old_tail);
    CHECK(mgr.stats().cow_copies == 1);

    mgr.free_sequence(*tbl_a);
    mgr.free_sequence(*tbl_b);
    mgr.free_sequence(shared_tail);

    // All blocks should now be either free or in evictable LRU cache
    const MemoryStats st = mgr.stats();
    CHECK(st.active_blocks == 0);
    CHECK(st.free_blocks + st.cached_free_blocks == 16);
}

void test_paged_attention_numerical_equivalence() {
    AttentionConfig cfg;
    cfg.num_q_heads = 8;
    cfg.num_kv_heads = 2;  // GQA 4:1
    cfg.head_dim = 64;
    cfg.block_size = 16;

    const int32_t seq_len = 73;  // Non-multiple of block_size
    const int32_t num_logical_blocks = (seq_len + cfg.block_size - 1) / cfg.block_size;
    const int32_t num_phys_blocks = 12;

    // Deliberately non-contiguous, scrambled physical block mapping
    std::vector<int32_t> block_table = {9, 2, 11, 0, 5};
    CHECK(static_cast<int32_t>(block_table.size()) == num_logical_blocks);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> query(cfg.num_q_heads * cfg.head_dim);
    for (float& x : query) x = dist(rng);

    std::vector<float> k_dense(seq_len * cfg.num_kv_heads * cfg.head_dim);
    std::vector<float> v_dense(seq_len * cfg.num_kv_heads * cfg.head_dim);
    for (float& x : k_dense) x = dist(rng);
    for (float& x : v_dense) x = dist(rng);

    const size_t cache_elems =
        static_cast<size_t>(num_phys_blocks) * cfg.num_kv_heads * cfg.block_size * cfg.head_dim;
    std::vector<float> k_cache(cache_elems, 0.0f);
    std::vector<float> v_cache(cache_elems, 0.0f);

    // Scatter dense KV into non-contiguous paged KV blocks
    for (int32_t t = 0; t < seq_len; ++t) {
        const int32_t lb = t / cfg.block_size;
        const int32_t slot = t % cfg.block_size;
        const int32_t pb = block_table[lb];
        for (int32_t kvh = 0; kvh < cfg.num_kv_heads; ++kvh) {
            const size_t dense_off = (static_cast<size_t>(t) * cfg.num_kv_heads + kvh) * cfg.head_dim;
            const size_t paged_off =
                ((static_cast<size_t>(pb) * cfg.num_kv_heads + kvh) * cfg.block_size + slot) *
                cfg.head_dim;
            for (int32_t d = 0; d < cfg.head_dim; ++d) {
                k_cache[paged_off + d] = k_dense[dense_off + d];
                v_cache[paged_off + d] = v_dense[dense_off + d];
            }
        }
    }

    std::vector<float> out_paged(cfg.num_q_heads * cfg.head_dim, 0.0f);
    std::vector<float> out_dense(cfg.num_q_heads * cfg.head_dim, 0.0f);

    paged_attention_decode(cfg, query.data(), k_cache.data(), v_cache.data(),
                           block_table.data(), seq_len, out_paged.data());
    dense_attention_decode_ref(cfg, query.data(), k_dense.data(), v_dense.data(),
                               seq_len, out_dense.data());

    float max_abs_err = 0.0f;
    for (size_t i = 0; i < out_paged.size(); ++i) {
        max_abs_err = std::max(max_abs_err, std::fabs(out_paged[i] - out_dense[i]));
    }
    CHECK(max_abs_err < 1e-5f);
    std::cout << "[PASS] PagedAttention GQA numerical equivalence (max_abs_err=" << max_abs_err << ")\n";
}

void test_scheduler_continuous_vs_static_and_preemption() {
    auto build_workload = []() {
        std::vector<InferenceRequest> reqs;
        for (int32_t i = 0; i < 24; ++i) {
            InferenceRequest r;
            r.request_id = i;
            r.arrival_time_ms = static_cast<double>(i * 8);
            const int32_t plen = (i % 4 == 0) ? 192 : 64;
            r.prompt_tokens.resize(plen);
            for (int32_t t = 0; t < plen; ++t) {
                r.prompt_tokens[t] = (t < 48) ? (500 + t) : (10000 + i * 500 + t);
            }
            r.max_new_tokens = (i % 3 == 0) ? 64 : 16;
            reqs.push_back(std::move(r));
        }
        return reqs;
    };

    SchedulerConfig static_cfg;
    static_cfg.policy = SchedulingPolicy::STATIC_BATCHING;
    static_cfg.max_batch_size = 8;
    static_cfg.total_kv_blocks = 128;
    static_cfg.enable_prefix_cache = false;

    IterationScheduler static_sched(static_cfg);
    for (auto& r : build_workload()) static_sched.add_request(std::move(r));
    const ServingSummary s_static = static_sched.run_until_complete();

    SchedulerConfig chunked_cfg = static_cfg;
    chunked_cfg.policy = SchedulingPolicy::CHUNKED_PREFILL;
    chunked_cfg.max_num_batched_tokens = 256;
    chunked_cfg.enable_prefix_cache = true;

    IterationScheduler chunked_sched(chunked_cfg);
    for (auto& r : build_workload()) chunked_sched.add_request(std::move(r));
    const ServingSummary s_chunked = chunked_sched.run_until_complete();

    CHECK(s_static.completed_requests == 24);
    CHECK(s_chunked.completed_requests == 24);
    CHECK(s_chunked.throughput_tok_per_s > s_static.throughput_tok_per_s);
    CHECK(s_chunked.prefix_cache_hit_rate > 0.3);

    // Tight KV budget to exercise preemption path cleanly without deadlock
    SchedulerConfig tight_cfg = chunked_cfg;
    tight_cfg.total_kv_blocks = 24;
    tight_cfg.max_batch_size = 8;
    IterationScheduler tight_sched(tight_cfg);
    for (auto& r : build_workload()) tight_sched.add_request(std::move(r));
    const ServingSummary s_tight = tight_sched.run_until_complete();
    CHECK(s_tight.completed_requests == 24);
    std::cout << "[PASS] Scheduler Continuous/Chunked vs Static + Preemption safety\n";
}

void test_moe_router_balance_and_skew() {
    MoEConfig cfg{8, 2, 1.5f};
    const int32_t num_tokens = 256;

    // Uniform logits -> balanced routing
    std::mt19937 rng(7);
    std::normal_distribution<float> uniform_logits(0.0f, 1.0f);
    std::vector<float> logits_bal(num_tokens * cfg.num_experts);
    for (float& x : logits_bal) x = uniform_logits(rng);
    const MoERoutingResult r_bal = route_moe_tokens(cfg, logits_bal.data(), num_tokens);

    // Skewed logits -> expert 0 heavily favored
    std::vector<float> logits_skew = logits_bal;
    for (int32_t t = 0; t < num_tokens; ++t) {
        logits_skew[t * cfg.num_experts + 0] += 6.0f;
    }
    const MoERoutingResult r_skew = route_moe_tokens(cfg, logits_skew.data(), num_tokens);

    CHECK(r_bal.load_imbalance_ratio < r_skew.load_imbalance_ratio);
    CHECK(r_skew.dropped_assignments > r_bal.dropped_assignments);
    CHECK(r_skew.aux_load_balance_loss > r_bal.aux_load_balance_loss);
    std::cout << "[PASS] MoE Top-K router load balance & skew diagnostics\n";
}

int main() {
    try {
        test_block_allocator_prefix_cache_and_cow();
        std::cout << "[PASS] KVBlockManager allocation, prefix caching & CoW\n";
        test_paged_attention_numerical_equivalence();
        test_scheduler_continuous_vs_static_and_preemption();
        test_moe_router_balance_and_skew();
        std::cout << "\nAll C++17 core tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << ex.what() << "\n";
        return 1;
    }
}
