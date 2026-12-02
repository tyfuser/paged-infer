#include "scheduler.hpp"

#include <algorithm>
#include <cmath>

namespace paged_infer {

namespace {
double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double idx = (p / 100.0) * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}
}  // namespace

IterationScheduler::IterationScheduler(const SchedulerConfig& cfg)
    : cfg_(cfg), kv_manager_(cfg.total_kv_blocks, cfg.block_size, cfg.enable_prefix_cache) {}

void IterationScheduler::add_request(InferenceRequest req) {
    pending_arrivals_.push_back(std::move(req));
}

double IterationScheduler::estimate_step_latency_ms(
    int32_t prefill_tokens,
    int32_t decode_tokens,
    int32_t active_blocks) const noexcept {
    return cfg_.step_overhead_ms +
           static_cast<double>(prefill_tokens) * cfg_.prefill_ms_per_token +
           static_cast<double>(decode_tokens) * cfg_.decode_ms_per_token +
           static_cast<double>(active_blocks) * cfg_.kv_bw_ms_per_block;
}

void IterationScheduler::preempt_victim() {
    if (running_.empty()) {
        return;
    }
    // Preempt most recently admitted sequence (LIFO, matching vLLM FCFS preemption)
    InferenceRequest victim = std::move(running_.back());
    running_.pop_back();
    kv_manager_.free_sequence(victim.block_table);
    victim.state = RequestState::PREEMPTED;
    victim.prefill_done = 0;  // Recompute strategy
    victim.cached_tokens = 0;
    ++victim.preemptions;
    waiting_queue_.push_front(std::move(victim));
}

ServingSummary IterationScheduler::run_until_complete() {
    std::sort(pending_arrivals_.begin(), pending_arrivals_.end(),
              [](const InferenceRequest& a, const InferenceRequest& b) {
                  return a.arrival_time_ms < b.arrival_time_ms;
              });

    size_t arrival_cursor = 0;
    double now_ms = 0.0;
    double peak_util = 0.0;
    int32_t total_preemptions = 0;

    while (arrival_cursor < pending_arrivals_.size() || !waiting_queue_.empty() || !running_.empty()) {
        // Advance clock to next arrival if idle
        if (waiting_queue_.empty() && running_.empty() && arrival_cursor < pending_arrivals_.size()) {
            now_ms = std::max(now_ms, pending_arrivals_[arrival_cursor].arrival_time_ms);
        }

        // Enqueue newly arrived requests
        while (arrival_cursor < pending_arrivals_.size() &&
               pending_arrivals_[arrival_cursor].arrival_time_ms <= now_ms) {
            waiting_queue_.push_back(std::move(pending_arrivals_[arrival_cursor]));
            ++arrival_cursor;
        }

        // Admission policy
        const bool can_admit =
            (cfg_.policy != SchedulingPolicy::STATIC_BATCHING) || running_.empty();

        if (can_admit) {
            while (!waiting_queue_.empty() &&
                   static_cast<int32_t>(running_.size()) < cfg_.max_batch_size) {
                InferenceRequest& next = waiting_queue_.front();
                int32_t cached_tok = 0;
                auto allocated = kv_manager_.allocate_prompt(next.prompt_tokens, &cached_tok);
                if (!allocated.has_value()) {
                    break;
                }
                next.block_table = std::move(*allocated);
                next.cached_tokens = cached_tok;
                next.prefill_done = cached_tok;
                next.state = RequestState::RUNNING;
                running_.push_back(std::move(next));
                waiting_queue_.pop_front();
            }
        }

        if (running_.empty()) {
            // Avoid livelock if waiting request exceeds total KV blocks
            if (!waiting_queue_.empty()) {
                waiting_queue_.pop_front();
            }
            continue;
        }

        int32_t token_budget =
            (cfg_.policy == SchedulingPolicy::CHUNKED_PREFILL) ? cfg_.max_num_batched_tokens : 1000000;
        int32_t step_prefill_tokens = 0;
        int32_t step_decode_tokens = 0;

        // 1. Decode phase first (protects TPOT under chunked prefill)
        for (size_t i = 0; i < running_.size();) {
            InferenceRequest& req = running_[i];
            if (req.is_prefill_complete()) {
                if (token_budget <= 0) {
                    ++i;
                    continue;
                }
                if (!kv_manager_.append_token_slot(req.block_table, req.total_len())) {
                    if (running_.size() > 1) {
                        preempt_victim();
                        ++total_preemptions;
                        continue;
                    }
                    ++i;
                    continue;
                }
                --token_budget;
                ++step_decode_tokens;
                ++req.generated_tokens;
            }
            ++i;
        }

        // 2. Prefill phase (full or chunked within remaining token budget)
        for (InferenceRequest& req : running_) {
            if (!req.is_prefill_complete()) {
                if (token_budget <= 0) {
                    break;
                }
                const int32_t remaining = req.prompt_len() - req.prefill_done;
                const int32_t chunk = (cfg_.policy == SchedulingPolicy::CHUNKED_PREFILL)
                                          ? std::min(remaining, token_budget)
                                          : remaining;
                req.prefill_done += chunk;
                token_budget -= chunk;
                step_prefill_tokens += chunk;

                if (req.is_prefill_complete()) {
                    // First output token emitted at end of prefill
                    ++req.generated_tokens;
                }
            }
        }

        const MemoryStats mem = kv_manager_.stats();
        peak_util = std::max(peak_util, mem.utilization());

        const double step_ms =
            estimate_step_latency_ms(step_prefill_tokens, step_decode_tokens, mem.active_blocks);
        now_ms += step_ms;

        // Update timestamps & retire completed requests
        if (cfg_.policy == SchedulingPolicy::STATIC_BATCHING) {
            bool all_done = true;
            for (InferenceRequest& req : running_) {
                if (req.is_prefill_complete() && req.first_token_time_ms < 0.0) {
                    req.first_token_time_ms = now_ms;
                }
                if (req.generated_tokens < req.max_new_tokens) {
                    all_done = false;
                }
            }
            if (all_done) {
                for (InferenceRequest& req : running_) {
                    req.finish_time_ms = now_ms;
                    req.state = RequestState::FINISHED;
                    kv_manager_.free_sequence(req.block_table);
                    finished_.push_back(std::move(req));
                }
                running_.clear();
            }
        } else {
            for (size_t i = 0; i < running_.size();) {
                InferenceRequest& req = running_[i];
                if (req.is_prefill_complete() && req.first_token_time_ms < 0.0) {
                    req.first_token_time_ms = now_ms;
                }
                if (req.generated_tokens >= req.max_new_tokens) {
                    req.finish_time_ms = now_ms;
                    req.state = RequestState::FINISHED;
                    kv_manager_.free_sequence(req.block_table);
                    finished_.push_back(std::move(req));
                    running_.erase(running_.begin() + static_cast<ptrdiff_t>(i));
                } else {
                    ++i;
                }
            }
        }
    }

    ServingSummary summary;
    summary.completed_requests = static_cast<int32_t>(finished_.size());
    summary.total_preemptions = total_preemptions;
    summary.total_wall_time_ms = now_ms;
    summary.peak_kv_utilization = peak_util;
    summary.prefix_cache_hit_rate = kv_manager_.stats().prefix_hit_rate();

    std::vector<double> ttfts;
    std::vector<double> tpots;
    ttfts.reserve(finished_.size());
    tpots.reserve(finished_.size());

    for (const InferenceRequest& req : finished_) {
        summary.total_prompt_tokens += req.prompt_len();
        summary.total_generated_tokens += req.generated_tokens;
        const double ttft = std::max(0.0, req.first_token_time_ms - req.arrival_time_ms);
        ttfts.push_back(ttft);
        if (req.generated_tokens > 1) {
            const double decode_span = std::max(0.0, req.finish_time_ms - req.first_token_time_ms);
            tpots.push_back(decode_span / static_cast<double>(req.generated_tokens - 1));
        }
    }

    summary.ttft_p50_ms = percentile(ttfts, 50.0);
    summary.ttft_p95_ms = percentile(ttfts, 95.0);
    summary.tpot_p50_ms = percentile(tpots, 50.0);
    summary.tpot_p95_ms = percentile(tpots, 95.0);
    if (now_ms > 0.0) {
        summary.throughput_tok_per_s =
            static_cast<double>(summary.total_generated_tokens) / (now_ms / 1000.0);
    }
    return summary;
}

}  // namespace paged_infer
