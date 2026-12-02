#pragma once

#include <cstdint>
#include <vector>

namespace paged_infer {

struct MoEConfig {
    int32_t num_experts = 8;
    int32_t top_k = 2;
    float capacity_factor = 1.25f;
};

struct MoERoutingResult {
    // Flattened [num_tokens, top_k]
    std::vector<int32_t> expert_indices;
    std::vector<float> expert_weights;

    // Per-expert token counts [num_experts]
    std::vector<int32_t> tokens_per_expert;
    int32_t dropped_assignments = 0;

    // Load-balancing diagnostics
    float load_imbalance_ratio = 1.0f;  // max_load / mean_load
    float aux_load_balance_loss = 0.0f; // Switch/DeepSeek-style aux loss
};

/**
 * Top-K MoE router (DeepSeek-V2/V3 & Qwen-MoE style):
 * - Computes softmax over router logits [num_tokens, num_experts]
 * - Selects top-K experts per token with normalized gating weights
 * - Evaluates expert capacity overflow, load imbalance ratio, and auxiliary balance loss
 */
MoERoutingResult route_moe_tokens(
    const MoEConfig& cfg,
    const float* router_logits,
    int32_t num_tokens);

}  // namespace paged_infer
