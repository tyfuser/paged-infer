#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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

struct CGenStats {
    int32_t num_generated;
    int32_t prompt_tokens;
    int32_t cached_prefix_tokens;
    double ttft_ms;
    double total_ms;
    double decode_tok_per_s;
};

struct CKVStats {
    int32_t total_blocks;
    int32_t active_blocks;
    int32_t cached_free_blocks;
    int32_t free_blocks;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_misses;
    uint64_t cow_copies;
    uint64_t evictions;
    double utilization;
    double peak_utilization;
    double prefix_hit_rate;
};

typedef void (*pi_token_callback_t)(int32_t token_id, void* user_data);

struct CServingSummary pi_run_simulation(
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
    const int32_t* shared_prefix_len);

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
    float* output);

void* pi_qwen_create(
    const char* model_path,
    int32_t num_kv_blocks,
    int32_t block_size,
    int32_t enable_prefix_cache,
    int32_t num_threads);

void pi_qwen_destroy(void* handle);

struct CGenStats pi_qwen_generate(
    void* handle,
    const int32_t* prompt_tokens,
    int32_t num_prompt_tokens,
    int32_t max_new_tokens,
    const int32_t* eos_tokens,
    int32_t num_eos_tokens,
    int32_t* out_tokens);

struct CGenStats pi_qwen_generate_stream(
    void* handle,
    const int32_t* prompt_tokens,
    int32_t num_prompt_tokens,
    int32_t max_new_tokens,
    const int32_t* eos_tokens,
    int32_t num_eos_tokens,
    int32_t* out_tokens,
    pi_token_callback_t on_token,
    void* user_data);

int32_t pi_qwen_vocab_size(void* handle);

struct CKVStats pi_qwen_kv_stats(void* handle);

void pi_qwen_prefill_logits(
    void* handle,
    const int32_t* prompt_tokens,
    int32_t num_prompt_tokens,
    float* out_logits);

#ifdef __cplusplus
}
#endif
