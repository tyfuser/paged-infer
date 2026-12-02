#pragma once

#include "kv_block_manager.hpp"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace paged_infer {

enum class SchedulingPolicy {
    STATIC_BATCHING,
    CONTINUOUS_BATCHING,
    CHUNKED_PREFILL
};

enum class RequestState {
    WAITING,
    RUNNING,
    PREEMPTED,
    FINISHED
};

struct InferenceRequest {
    int32_t request_id = 0;
    double arrival_time_ms = 0.0;
    std::vector<int32_t> prompt_tokens;
    int32_t max_new_tokens = 32;

    // Runtime state
    RequestState state = RequestState::WAITING;
    int32_t prefill_done = 0;
    int32_t cached_tokens = 0;
    int32_t generated_tokens = 0;
    std::vector<int32_t> block_table;

    // Telemetry
    double first_token_time_ms = -1.0;
    double finish_time_ms = -1.0;
    int32_t preemptions = 0;

    int32_t prompt_len() const noexcept { return static_cast<int32_t>(prompt_tokens.size()); }
    int32_t total_len() const noexcept { return prompt_len() + generated_tokens; }
    bool is_prefill_complete() const noexcept { return prefill_done >= prompt_len(); }
};

struct SchedulerConfig {
    SchedulingPolicy policy = SchedulingPolicy::CHUNKED_PREFILL;
    int32_t max_batch_size = 16;
    int32_t max_num_batched_tokens = 512;  // Token budget per iteration for chunked prefill
    int32_t block_size = 16;
    int32_t total_kv_blocks = 256;
    bool enable_prefix_cache = true;

    // Analytical latency model (calibrated to mid-range GPU/DCU single-node serving)
    double step_overhead_ms = 1.2;
    double prefill_ms_per_token = 0.045;
    double decode_ms_per_token = 0.22;
    double kv_bw_ms_per_block = 0.015;
};

struct ServingSummary {
    int32_t completed_requests = 0;
    int32_t total_prompt_tokens = 0;
    int32_t total_generated_tokens = 0;
    int32_t total_preemptions = 0;
    double total_wall_time_ms = 0.0;
    double throughput_tok_per_s = 0.0;
    double ttft_p50_ms = 0.0;
    double ttft_p95_ms = 0.0;
    double tpot_p50_ms = 0.0;
    double tpot_p95_ms = 0.0;
    double peak_kv_utilization = 0.0;
    double prefix_cache_hit_rate = 0.0;
};

/**
 * Iteration-level LLM serving scheduler supporting:
 * - Static Batching (baseline)
 * - Continuous Batching (Orca / vLLM v0)
 * - Chunked Prefill + Preemption (vLLM v1 / Sarathi-Serve)
 */
class IterationScheduler {
public:
    explicit IterationScheduler(const SchedulerConfig& cfg);

    void add_request(InferenceRequest req);
    ServingSummary run_until_complete();

    const KVBlockManager& kv_manager() const noexcept { return kv_manager_; }

private:
    double estimate_step_latency_ms(int32_t prefill_tokens, int32_t decode_tokens, int32_t active_blocks) const noexcept;
    void preempt_victim();

    SchedulerConfig cfg_;
    KVBlockManager kv_manager_;
    std::vector<InferenceRequest> pending_arrivals_;
    std::deque<InferenceRequest> waiting_queue_;
    std::vector<InferenceRequest> running_;
    std::vector<InferenceRequest> finished_;
};

}  // namespace paged_infer
