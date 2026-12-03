#include "c_api.h"
#include "kv_block_manager.hpp"
#include "moe_router.hpp"
#include "paged_attention.hpp"
#include "qwen_model.hpp"
#include "scheduler.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {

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

void* pi_qwen_create(
    const char* model_path,
    int32_t num_kv_blocks,
    int32_t block_size,
    int32_t enable_prefix_cache,
    int32_t num_threads) {
    try {
        return new paged_infer::QwenPagedEngine(
            model_path, num_kv_blocks, block_size, enable_prefix_cache != 0, num_threads);
    } catch (...) {
        return nullptr;
    }
}

void pi_qwen_destroy(void* handle) {
    delete static_cast<paged_infer::QwenPagedEngine*>(handle);
}

CGenStats pi_qwen_generate_stream(
    void* handle,
    const int32_t* prompt_tokens,
    int32_t num_prompt_tokens,
    int32_t max_new_tokens,
    const int32_t* eos_tokens,
    int32_t num_eos_tokens,
    int32_t* out_tokens,
    pi_token_callback_t on_token,
    void* user_data) {
    try {
        if (!handle || !prompt_tokens || num_prompt_tokens <= 0 || max_new_tokens <= 0 ||
            (!out_tokens && !on_token)) {
            return CGenStats{-1, 0, 0, 0.0, 0.0, 0.0};
        }
        auto* engine = static_cast<paged_infer::QwenPagedEngine*>(handle);
        std::vector<int32_t> prompt(prompt_tokens, prompt_tokens + num_prompt_tokens);
        std::vector<int32_t> eos =
            (eos_tokens && num_eos_tokens > 0) ? std::vector<int32_t>(eos_tokens, eos_tokens + num_eos_tokens)
                                               : std::vector<int32_t>{};
        std::function<void(int32_t)> cb = nullptr;
        if (on_token) {
            cb = [on_token, user_data](int32_t tok) { on_token(tok, user_data); };
        }
        const auto res = engine->generate(prompt, max_new_tokens, eos, 0.0f, std::move(cb));
        const int32_t n = std::min(max_new_tokens, static_cast<int32_t>(res.generated_tokens.size()));
        if (out_tokens) {
            for (int32_t i = 0; i < n; ++i) {
                out_tokens[i] = res.generated_tokens[i];
            }
        }
        return CGenStats{
            n,
            res.prompt_tokens,
            res.cached_prefix_tokens,
            res.ttft_ms,
            res.total_ms,
            res.decode_tok_per_s,
        };
    } catch (...) {
        return CGenStats{-1, 0, 0, 0.0, 0.0, 0.0};
    }
}

CGenStats pi_qwen_generate(
    void* handle,
    const int32_t* prompt_tokens,
    int32_t num_prompt_tokens,
    int32_t max_new_tokens,
    const int32_t* eos_tokens,
    int32_t num_eos_tokens,
    int32_t* out_tokens) {
    if (!out_tokens) {
        return CGenStats{-1, 0, 0, 0.0, 0.0, 0.0};
    }
    return pi_qwen_generate_stream(
        handle,
        prompt_tokens,
        num_prompt_tokens,
        max_new_tokens,
        eos_tokens,
        num_eos_tokens,
        out_tokens,
        nullptr,
        nullptr);
}

int32_t pi_qwen_vocab_size(void* handle) {
    if (!handle) return 0;
    return static_cast<paged_infer::QwenPagedEngine*>(handle)->config().vocab_size;
}

CKVStats pi_qwen_kv_stats(void* handle) {
    if (!handle) {
        return CKVStats{0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0};
    }
    const auto* engine = static_cast<const paged_infer::QwenPagedEngine*>(handle);
    const paged_infer::MemoryStats s = engine->kv_manager().stats();
    const double occupied_util =
        s.total_blocks > 0
            ? static_cast<double>(s.active_blocks + s.cached_free_blocks) /
                  static_cast<double>(s.total_blocks)
            : 0.0;
    return CKVStats{
        s.total_blocks,
        s.active_blocks,
        s.cached_free_blocks,
        s.free_blocks,
        s.prefix_cache_hits,
        s.prefix_cache_misses,
        s.cow_copies,
        s.evictions,
        occupied_util,
        engine->peak_kv_utilization(),
        s.prefix_hit_rate(),
    };
}

void pi_qwen_prefill_logits(
    void* handle,
    const int32_t* prompt_tokens,
    int32_t num_prompt_tokens,
    float* out_logits) {
    try {
        if (!handle || !prompt_tokens || num_prompt_tokens <= 0 || !out_logits) {
            return;
        }
        auto* engine = static_cast<paged_infer::QwenPagedEngine*>(handle);
        std::vector<int32_t> prompt(prompt_tokens, prompt_tokens + num_prompt_tokens);
        auto& mgr = engine->kv_manager_mut();
        int32_t cached = 0;
        auto tbl = mgr.allocate_prompt(prompt, &cached);
        if (!tbl.has_value()) {
            std::memset(out_logits, 0, static_cast<size_t>(engine->config().vocab_size) * sizeof(float));
            return;
        }
        struct BlockGuard {
            paged_infer::KVBlockManager& m;
            std::vector<int32_t>& t;
            ~BlockGuard() { m.free_sequence(t); }
        } guard{mgr, *tbl};

        for (int32_t pos = 0; pos < num_prompt_tokens; ++pos) {
            const auto& logits = engine->forward_token(prompt[pos], pos, *tbl, pos == num_prompt_tokens - 1);
            if (pos == num_prompt_tokens - 1) {
                std::memcpy(out_logits, logits.data(), logits.size() * sizeof(float));
            }
        }
    } catch (...) {
        if (handle && out_logits) {
            const int32_t v = static_cast<paged_infer::QwenPagedEngine*>(handle)->config().vocab_size;
            std::memset(out_logits, 0, static_cast<size_t>(v) * sizeof(float));
        }
    }
}

}  // extern "C"
