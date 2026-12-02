#include "kv_block_manager.hpp"
#include "moe_router.hpp"
#include "paged_attention.hpp"
#include "scheduler.hpp"

#include <cstdint>
#include <vector>

extern "C" {

struct CServingSummary {
    int32_t completed_requests;
    int32_t total_prompt_tokens;
    int32_t total_generated_tokens;
    int32_t total_preemptions;
    double total_wall_time_ms;
    double throughput_tok_per_s;
    double ttft_p50_ms;
    double ttft_p95_ms;
    double tpot_p50_ms;
    double tpot_p95_ms;
    double peak_kv_utilization;
    double prefix_cache_hit_rate;
};

/**
 * Run a serving simulation workload in the native C++17 scheduler.
 * policy: 0=STATIC_BATCHING, 1=CONTINUOUS_BATCHING, 2=CHUNKED_PREFILL
 */
CServingSummary pi_run_simulation(
    int32_t policy,
    int32_t max_batch_size,
    int32_t max_num_batched_tokens,
    int32_t block_size,
    int32_t total_kv_blocks,
    int32_t enable_prefix_cache,
    int32_t num_requests,
    const double* arrival_times_ms,
    const int32_t* prompt_lengths,
    const int32_t* max_new_tokens,
    const int32_t* shared_prefix_len) {
    paged_infer::SchedulerConfig cfg;
    cfg.policy = static_cast<paged_infer::SchedulingPolicy>(policy);
    cfg.max_batch_size = max_batch_size;
    cfg.max_num_batched_tokens = max_num_batched_tokens;
    cfg.block_size = block_size;
    cfg.total_kv_blocks = total_kv_blocks;
    cfg.enable_prefix_cache = (enable_prefix_cache != 0);

    paged_infer::IterationScheduler sched(cfg);
    for (int32_t i = 0; i < num_requests; ++i) {
        paged_infer::InferenceRequest req;
        req.request_id = i;
        req.arrival_time_ms = arrival_times_ms[i];
        req.max_new_tokens = max_new_tokens[i];
        req.prompt_tokens.resize(prompt_lengths[i]);
        const int32_t shared = shared_prefix_len[i];
        for (int32_t t = 0; t < prompt_lengths[i]; ++t) {
            req.prompt_tokens[t] = (t < shared) ? (1000 + t) : (100000 + i * 4096 + t);
        }
        sched.add_request(std::move(req));
    }

    const paged_infer::ServingSummary s = sched.run_until_complete();
    return CServingSummary{
        s.completed_requests,
        s.total_prompt_tokens,
        s.total_generated_tokens,
        s.total_preemptions,
        s.total_wall_time_ms,
        s.throughput_tok_per_s,
        s.ttft_p50_ms,
        s.ttft_p95_ms,
        s.tpot_p50_ms,
        s.tpot_p95_ms,
        s.peak_kv_utilization,
        s.prefix_cache_hit_rate,
    };
}

void pi_paged_attention_decode(
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    const float* query,
    const float* k_cache,
    const float* v_cache,
    const int32_t* block_table,
    int32_t seq_len,
    float* output) {
    paged_infer::AttentionConfig cfg{num_q_heads, num_kv_heads, head_dim, block_size};
    paged_infer::paged_attention_decode(cfg, query, k_cache, v_cache, block_table, seq_len, output);
}

}  // extern "C"
