#include "moe_router.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace paged_infer {

MoERoutingResult route_moe_tokens(
    const MoEConfig& cfg,
    const float* router_logits,
    int32_t num_tokens) {
    if (cfg.num_experts <= 0 || cfg.top_k <= 0 || cfg.top_k > cfg.num_experts) {
        throw std::invalid_argument("invalid MoEConfig: require 0 < top_k <= num_experts");
    }
    if (num_tokens <= 0) {
        throw std::invalid_argument("num_tokens must be positive");
    }

    MoERoutingResult res;
    res.expert_indices.resize(static_cast<size_t>(num_tokens) * cfg.top_k);
    res.expert_weights.resize(static_cast<size_t>(num_tokens) * cfg.top_k);
    res.tokens_per_expert.assign(cfg.num_experts, 0);

    const int32_t capacity = std::max(
        1,
        static_cast<int32_t>(std::ceil(cfg.capacity_factor *
                                       static_cast<float>(num_tokens * cfg.top_k) /
                                       static_cast<float>(cfg.num_experts))));

    std::vector<float> probs(cfg.num_experts, 0.0f);
    std::vector<double> prob_sum(cfg.num_experts, 0.0);
    std::vector<int32_t> order(cfg.num_experts);

    for (int32_t t = 0; t < num_tokens; ++t) {
        const float* logits = router_logits + static_cast<size_t>(t) * cfg.num_experts;
        float max_l = logits[0];
        for (int32_t e = 1; e < cfg.num_experts; ++e) {
            max_l = std::max(max_l, logits[e]);
        }

        float sum_exp = 0.0f;
        for (int32_t e = 0; e < cfg.num_experts; ++e) {
            probs[e] = std::exp(logits[e] - max_l);
            sum_exp += probs[e];
        }
        for (int32_t e = 0; e < cfg.num_experts; ++e) {
            probs[e] /= sum_exp;
            prob_sum[e] += probs[e];
        }

        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + cfg.top_k, order.end(),
                          [&probs](int32_t a, int32_t b) { return probs[a] > probs[b]; });

        float topk_sum = 0.0f;
        for (int32_t k = 0; k < cfg.top_k; ++k) {
            topk_sum += probs[order[k]];
        }

        for (int32_t k = 0; k < cfg.top_k; ++k) {
            const int32_t e = order[k];
            const size_t slot = static_cast<size_t>(t) * cfg.top_k + k;
            if (res.tokens_per_expert[e] < capacity) {
                res.expert_indices[slot] = e;
                res.expert_weights[slot] = probs[e] / topk_sum;
                ++res.tokens_per_expert[e];
            } else {
                res.expert_indices[slot] = -1;  // Dropped due to expert capacity
                res.expert_weights[slot] = 0.0f;
                ++res.dropped_assignments;
            }
        }
    }

    const float mean_load =
        static_cast<float>(num_tokens * cfg.top_k - res.dropped_assignments) /
        static_cast<float>(cfg.num_experts);
    const int32_t max_load =
        *std::max_element(res.tokens_per_expert.begin(), res.tokens_per_expert.end());
    res.load_imbalance_ratio = mean_load > 0.0f ? static_cast<float>(max_load) / mean_load : 1.0f;

    // Switch Transformer / DeepSeek auxiliary load balancing loss:
    // L_aux = E * sum_i (f_i * P_i)
    double aux = 0.0;
    const double total_assigned = static_cast<double>(std::max(1, num_tokens * cfg.top_k));
    for (int32_t e = 0; e < cfg.num_experts; ++e) {
        const double f_i = static_cast<double>(res.tokens_per_expert[e]) / total_assigned;
        const double p_i = prob_sum[e] / static_cast<double>(num_tokens);
        aux += f_i * p_i;
    }
    res.aux_load_balance_loss = static_cast<float>(aux * cfg.num_experts);
    return res;
}

}  // namespace paged_infer
