#pragma once

#include "kv_block_manager.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace paged_infer {

struct QwenConfig {
    int32_t quant_type = 1;  // 0 = FP32, 1 = Q8_0 (group_size = 32)
    int32_t hidden_size = 0;
    int32_t intermediate_size = 0;
    int32_t num_layers = 0;
    int32_t num_q_heads = 0;
    int32_t num_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t vocab_size = 0;
    int32_t tie_word_embeddings = 1;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
};

struct MatrixView {
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t quant_type = 0;  // 0 = FP32, 1 = Q8_0, 2 = Q4_0
    const float* fp32_data = nullptr;
    const float* q8_scales = nullptr;
    const int8_t* q8_data = nullptr;
    const uint8_t* q4_data = nullptr;
};

struct QwenLayerWeights {
    const float* input_norm = nullptr;
    MatrixView q_proj;
    const float* q_bias = nullptr;
    MatrixView k_proj;
    const float* k_bias = nullptr;
    MatrixView v_proj;
    const float* v_bias = nullptr;
    MatrixView o_proj;
    const float* post_attn_norm = nullptr;
    MatrixView gate_proj;
    MatrixView up_proj;
    MatrixView down_proj;
};

struct GenerationResult {
    std::vector<int32_t> generated_tokens;
    int32_t prompt_tokens = 0;
    int32_t cached_prefix_tokens = 0;
    double ttft_ms = 0.0;
    double total_ms = 0.0;
    double decode_tok_per_s = 0.0;
};

/**
 * Real end-to-end C++17 Qwen2/Qwen2.5 Transformer Inference Engine backed by:
 * - mmap zero-copy .pinfer checkpoint (FP32 or Q8_0)
 * - KVBlockManager non-contiguous physical KV blocks + Automatic Prefix Caching (APC)
 * - GQA PagedAttention decode kernel across every layer
 * - Multi-threaded GEMV
 */
class QwenPagedEngine {
public:
    QwenPagedEngine(
        const std::string& model_path,
        int32_t num_kv_blocks = 256,
        int32_t block_size = 16,
        bool enable_prefix_cache = true,
        int32_t num_threads = 0);
    ~QwenPagedEngine();

    QwenPagedEngine(const QwenPagedEngine&) = delete;
    QwenPagedEngine& operator=(const QwenPagedEngine&) = delete;

    const QwenConfig& config() const noexcept { return cfg_; }
    const KVBlockManager& kv_manager() const noexcept { return *kv_manager_; }
    KVBlockManager& kv_manager_mut() noexcept { return *kv_manager_; }
    double peak_kv_utilization() const noexcept { return peak_kv_utilization_; }

    /**
     * Copy K/V cache slices for slots `[0..num_slots-1]` from `src_block` to `dst_block`
     * across all layers and KV heads (used during Copy-on-Write block detach).
     */
    void copy_kv_block_prefix(int32_t src_block, int32_t dst_block, int32_t num_slots);

    /**
     * Run a single forward step for `token_id` at `pos`, writing K/V into `block_table`
     * and returning logits [vocab_size] if `compute_logits` is true.
     */
    const std::vector<float>& forward_token(
        int32_t token_id,
        int32_t pos,
        const std::vector<int32_t>& block_table,
        bool compute_logits = true);

    /**
     * Autoregressive generation with real Paged KV Cache and Automatic Prefix Caching.
     * Optional `on_token` callback receives each generated token ID as soon as it is sampled.
     */
    GenerationResult generate(
        const std::vector<int32_t>& prompt_tokens,
        int32_t max_new_tokens,
        const std::vector<int32_t>& eos_token_ids,
        float temperature = 0.0f,
        std::function<void(int32_t)> on_token = nullptr);

private:
    void embed_lookup(int32_t token_id, float* out) const;
    void matvec(const MatrixView& w, const float* x, float* y, const float* bias = nullptr) const;
    void rms_norm(const float* x, const float* weight, float* out, int32_t n) const;
    void apply_rope(float* vec, int32_t num_heads, int32_t pos) const;

    // Move-only RAII wrapper for mmap-backed checkpoint file
    struct MappedFile {
        int fd = -1;
        void* ptr = nullptr;
        size_t size = 0;

        MappedFile() = default;
        explicit MappedFile(const std::string& path);
        ~MappedFile();

        MappedFile(const MappedFile&) = delete;
        MappedFile& operator=(const MappedFile&) = delete;
        MappedFile(MappedFile&& other) noexcept;
        MappedFile& operator=(MappedFile&& other) noexcept;

        void reset() noexcept;
        const uint8_t* bytes() const noexcept { return static_cast<const uint8_t*>(ptr); }
    };

    QwenConfig cfg_;
    int32_t num_threads_ = 4;

    MappedFile mapped_file_;

    // Weight views into mapped_file_
    MatrixView embed_tokens_;
    std::vector<QwenLayerWeights> layers_;
    const float* final_norm_ = nullptr;
    MatrixView lm_head_;

    // Persistent worker pool for zero-spawn-overhead parallel GEMV
    struct ThreadPool;
    std::unique_ptr<ThreadPool> pool_;

    // Precomputed RoPE cos/sin lookup table: [rope_cache_max_pos_, head_dim / 2]
    int32_t rope_cache_max_pos_ = 4096;
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    // Real Paged KV Cache: [num_layers][num_blocks * num_kv_heads * block_size * head_dim]
    std::unique_ptr<KVBlockManager> kv_manager_;
    std::vector<std::vector<float>> k_cache_;
    std::vector<std::vector<float>> v_cache_;
    double peak_kv_utilization_ = 0.0;

    // Reusable activation scratchpads
    std::vector<float> x_;
    std::vector<float> xb_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> attn_out_;
    std::vector<float> proj_out_;
    std::vector<float> gate_;
    std::vector<float> up_;
    std::vector<float> logits_;
};

}  // namespace paged_infer
