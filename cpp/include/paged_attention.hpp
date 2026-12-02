#pragma once

#include <cstdint>
#include <vector>

namespace paged_infer {

struct AttentionConfig {
    int32_t num_q_heads = 8;
    int32_t num_kv_heads = 2;  // Supports GQA / MQA / MHA
    int32_t head_dim = 64;
    int32_t block_size = 16;
};

/**
 * PagedAttention single-token decode kernel (GQA-aware, numerically stable online softmax).
 *
 * Layout:
 * - query:      [num_q_heads, head_dim]
 * - k_cache:    [num_blocks, num_kv_heads, block_size, head_dim]
 * - v_cache:    [num_blocks, num_kv_heads, block_size, head_dim]
 * - block_table:[num_logical_blocks]
 * - output:     [num_q_heads, head_dim]
 */
void paged_attention_decode(
    const AttentionConfig& cfg,
    const float* query,
    const float* k_cache,
    const float* v_cache,
    const int32_t* block_table,
    int32_t seq_len,
    float* output);

/**
 * Dense contiguous reference attention for numerical equivalence verification.
 * - k_dense: [seq_len, num_kv_heads, head_dim]
 * - v_dense: [seq_len, num_kv_heads, head_dim]
 */
void dense_attention_decode_ref(
    const AttentionConfig& cfg,
    const float* query,
    const float* k_dense,
    const float* v_dense,
    int32_t seq_len,
    float* output);

}  // namespace paged_infer
