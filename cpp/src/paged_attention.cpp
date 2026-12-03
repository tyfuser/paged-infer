#include "paged_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace paged_infer {

void paged_attention_decode(
    const AttentionConfig& cfg,
    const float* query,
    const float* k_cache,
    const float* v_cache,
    const int32_t* block_table,
    int32_t seq_len,
    float* output) {
    if (cfg.num_q_heads <= 0 || cfg.num_kv_heads <= 0 || cfg.num_q_heads % cfg.num_kv_heads != 0) {
        throw std::invalid_argument("num_q_heads must be a positive multiple of num_kv_heads");
    }
    if (seq_len <= 0) {
        throw std::invalid_argument("seq_len must be positive");
    }

    const int32_t group_size = cfg.num_q_heads / cfg.num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const size_t block_stride =
        static_cast<size_t>(cfg.num_kv_heads) * static_cast<size_t>(cfg.block_size) *
        static_cast<size_t>(cfg.head_dim);
    const size_t kv_head_stride =
        static_cast<size_t>(cfg.block_size) * static_cast<size_t>(cfg.head_dim);

    constexpr int32_t kStackAccMax = 256;
    float stack_acc[kStackAccMax];
    std::vector<float> heap_acc;
    float* acc = stack_acc;
    if (cfg.head_dim > kStackAccMax) {
        heap_acc.resize(cfg.head_dim);
        acc = heap_acc.data();
    }

    for (int32_t qh = 0; qh < cfg.num_q_heads; ++qh) {
        const int32_t kvh = qh / group_size;
        const float* q_ptr = query + static_cast<size_t>(qh) * cfg.head_dim;
        float* out_ptr = output + static_cast<size_t>(qh) * cfg.head_dim;

        // Online softmax state (FlashDecoding / PagedAttention style)
        float m_i = -std::numeric_limits<float>::infinity();
        float l_i = 0.0f;
        std::fill(acc, acc + cfg.head_dim, 0.0f);

        const int32_t num_logical_blocks = (seq_len + cfg.block_size - 1) / cfg.block_size;
        for (int32_t lb = 0; lb < num_logical_blocks; ++lb) {
            const int32_t phys_blk = block_table[lb];
            const int32_t tokens_in_blk = std::min(cfg.block_size, seq_len - lb * cfg.block_size);

            const float* k_blk_base = k_cache + static_cast<size_t>(phys_blk) * block_stride +
                                      static_cast<size_t>(kvh) * kv_head_stride;
            const float* v_blk_base = v_cache + static_cast<size_t>(phys_blk) * block_stride +
                                      static_cast<size_t>(kvh) * kv_head_stride;

            for (int32_t t = 0; t < tokens_in_blk; ++t) {
                const float* k_ptr = k_blk_base + static_cast<size_t>(t) * cfg.head_dim;
                const float* v_ptr = v_blk_base + static_cast<size_t>(t) * cfg.head_dim;

                float dot = 0.0f;
                for (int32_t d = 0; d < cfg.head_dim; ++d) {
                    dot += q_ptr[d] * k_ptr[d];
                }
                const float score = dot * scale;

                const float m_new = std::max(m_i, score);
                const float alpha = (m_i == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_i - m_new);
                const float p = std::exp(score - m_new);

                l_i = l_i * alpha + p;
                for (int32_t d = 0; d < cfg.head_dim; ++d) {
                    acc[d] = acc[d] * alpha + p * v_ptr[d];
                }
                m_i = m_new;
            }
        }

        const float inv_l = 1.0f / l_i;
        for (int32_t d = 0; d < cfg.head_dim; ++d) {
            out_ptr[d] = acc[d] * inv_l;
        }
    }
}

void dense_attention_decode_ref(
    const AttentionConfig& cfg,
    const float* query,
    const float* k_dense,
    const float* v_dense,
    int32_t seq_len,
    float* output) {
    const int32_t group_size = cfg.num_q_heads / cfg.num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    std::vector<float> scores(seq_len, 0.0f);

    for (int32_t qh = 0; qh < cfg.num_q_heads; ++qh) {
        const int32_t kvh = qh / group_size;
        const float* q_ptr = query + static_cast<size_t>(qh) * cfg.head_dim;
        float* out_ptr = output + static_cast<size_t>(qh) * cfg.head_dim;

        float max_s = -std::numeric_limits<float>::infinity();
        for (int32_t t = 0; t < seq_len; ++t) {
            const float* k_ptr = k_dense + (static_cast<size_t>(t) * cfg.num_kv_heads + kvh) * cfg.head_dim;
            float dot = 0.0f;
            for (int32_t d = 0; d < cfg.head_dim; ++d) {
                dot += q_ptr[d] * k_ptr[d];
            }
            scores[t] = dot * scale;
            max_s = std::max(max_s, scores[t]);
        }

        float denom = 0.0f;
        for (int32_t t = 0; t < seq_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            denom += scores[t];
        }

        std::fill(out_ptr, out_ptr + cfg.head_dim, 0.0f);
        for (int32_t t = 0; t < seq_len; ++t) {
            const float w = scores[t] / denom;
            const float* v_ptr = v_dense + (static_cast<size_t>(t) * cfg.num_kv_heads + kvh) * cfg.head_dim;
            for (int32_t d = 0; d < cfg.head_dim; ++d) {
                out_ptr[d] += w * v_ptr[d];
            }
        }
    }
}

}  // namespace paged_infer
