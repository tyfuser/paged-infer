#include "kv_block_manager.hpp"

#include <algorithm>
#include <stdexcept>

namespace paged_infer {

KVBlockManager::KVBlockManager(int32_t num_blocks, int32_t block_size, bool enable_prefix_cache)
    : block_size_(block_size), enable_prefix_cache_(enable_prefix_cache), blocks_(num_blocks) {
    if (num_blocks <= 0 || block_size <= 0) {
        throw std::invalid_argument("num_blocks and block_size must be positive");
    }
    free_list_.reserve(num_blocks);
    for (int32_t i = num_blocks - 1; i >= 0; --i) {
        blocks_[i].block_id = i;
        free_list_.push_back(i);
    }
}

int32_t KVBlockManager::num_available_blocks() const noexcept {
    return static_cast<int32_t>(free_list_.size() + evictable_lru_.size());
}

uint64_t KVBlockManager::hash_block_tokens(uint64_t parent_hash, const int32_t* tokens, int32_t count) noexcept {
    // FNV-1a 64-bit chained with parent prefix hash
    uint64_t h = 14695981039346656037ULL ^ parent_hash;
    for (int32_t i = 0; i < count; ++i) {
        const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h ^= v;
        h *= 1099511628211ULL;
    }
    return h;
}

void KVBlockManager::evict_lru_cached_block() {
    if (evictable_lru_.empty()) {
        return;
    }
    const int32_t victim_id = evictable_lru_.front();
    evictable_lru_.pop_front();
    lru_pos_.erase(victim_id);

    PhysicalBlock& blk = blocks_[victim_id];
    if (blk.is_cached) {
        prefix_cache_.erase(blk.cache_key);
        blk.is_cached = false;
        blk.cache_key = {};
    }
    free_list_.push_back(victim_id);
    ++evictions_;
}

int32_t KVBlockManager::allocate_single_block() {
    if (free_list_.empty()) {
        evict_lru_cached_block();
    }
    if (free_list_.empty()) {
        return -1;
    }
    const int32_t id = free_list_.back();
    free_list_.pop_back();
    blocks_[id].ref_count = 1;
    blocks_[id].is_cached = false;
    blocks_[id].cache_key = {};
    ++active_blocks_;
    return id;
}

std::optional<std::vector<int32_t>> KVBlockManager::allocate_prompt(
    const std::vector<int32_t>& token_ids,
    int32_t* out_cached_tokens) {
    const int32_t num_tokens = static_cast<int32_t>(token_ids.size());
    const int32_t num_needed = std::max(1, (num_tokens + block_size_ - 1) / block_size_);

    std::vector<int32_t> table;
    table.reserve(num_needed);
    std::vector<std::pair<int32_t, BlockHashKey>> pending_cache_commits;

    uint64_t parent_hash = 0;
    int32_t cached_tokens = 0;
    bool prefix_chain_intact = enable_prefix_cache_;

    for (int32_t b = 0; b < num_needed; ++b) {
        const int32_t start = b * block_size_;
        const int32_t count = std::min(block_size_, num_tokens - start);
        const bool is_full_block = (count == block_size_);

        int32_t phys_id = -1;
        BlockHashKey key{};

        if (is_full_block && prefix_chain_intact) {
            const uint64_t h = hash_block_tokens(parent_hash, token_ids.data() + start, count);
            key = BlockHashKey{parent_hash, h};
            auto it = prefix_cache_.find(key);
            if (it != prefix_cache_.end()) {
                phys_id = it->second;
                PhysicalBlock& blk = blocks_[phys_id];
                if (blk.ref_count == 0) {
                    auto lru_it = lru_pos_.find(phys_id);
                    if (lru_it != lru_pos_.end()) {
                        evictable_lru_.erase(lru_it->second);
                        lru_pos_.erase(lru_it);
                    }
                    ++active_blocks_;
                }
                ++blk.ref_count;
                ++prefix_cache_hits_;
                cached_tokens += count;
                parent_hash = h;
            } else {
                ++prefix_cache_misses_;
                prefix_chain_intact = false;
                phys_id = allocate_single_block();
                if (phys_id < 0) {
                    free_sequence(table);
                    return std::nullopt;
                }
                pending_cache_commits.emplace_back(phys_id, key);
                parent_hash = h;
            }
        } else {
            if (is_full_block && enable_prefix_cache_) {
                const uint64_t h = hash_block_tokens(parent_hash, token_ids.data() + start, count);
                key = BlockHashKey{parent_hash, h};
                ++prefix_cache_misses_;
                phys_id = allocate_single_block();
                if (phys_id < 0) {
                    free_sequence(table);
                    return std::nullopt;
                }
                pending_cache_commits.emplace_back(phys_id, key);
                parent_hash = h;
            } else {
                phys_id = allocate_single_block();
                if (phys_id < 0) {
                    free_sequence(table);
                    return std::nullopt;
                }
            }
        }

        table.push_back(phys_id);
    }

    // Two-phase commit: only publish new prefix blocks after full prompt allocation succeeds
    for (const auto& [pid, ckey] : pending_cache_commits) {
        blocks_[pid].is_cached = true;
        blocks_[pid].cache_key = ckey;
        prefix_cache_[ckey] = pid;
    }

    if (out_cached_tokens != nullptr) {
        *out_cached_tokens = cached_tokens;
    }
    return table;
}

bool KVBlockManager::detach_shared_tail(
    std::vector<int32_t>& block_table,
    int32_t* out_cow_src_block,
    int32_t* out_cow_dst_block) {
    if (out_cow_src_block != nullptr) {
        *out_cow_src_block = -1;
    }
    if (out_cow_dst_block != nullptr) {
        *out_cow_dst_block = -1;
    }
    if (block_table.empty()) {
        return false;
    }

    const int32_t tail_id = block_table.back();
    PhysicalBlock& tail = blocks_[tail_id];
    if (tail.ref_count > 1) {
        // Copy-on-Write: detach shared block before mutating KV slots
        const int32_t copy_id = allocate_single_block();
        if (copy_id < 0) {
            return false;
        }
        --tail.ref_count;
        block_table.back() = copy_id;
        ++cow_copies_;
        if (out_cow_src_block != nullptr) {
            *out_cow_src_block = tail_id;
        }
        if (out_cow_dst_block != nullptr) {
            *out_cow_dst_block = copy_id;
        }
    }
    return true;
}

bool KVBlockManager::append_token_slot(
    std::vector<int32_t>& block_table,
    int32_t current_seq_len,
    int32_t* out_cow_src_block,
    int32_t* out_cow_dst_block) {
    if (out_cow_src_block != nullptr) {
        *out_cow_src_block = -1;
    }
    if (out_cow_dst_block != nullptr) {
        *out_cow_dst_block = -1;
    }

    const int32_t slot_in_block = current_seq_len % block_size_;
    if (slot_in_block == 0) {
        const int32_t new_blk = allocate_single_block();
        if (new_blk < 0) {
            return false;
        }
        block_table.push_back(new_blk);
        return true;
    }

    return detach_shared_tail(block_table, out_cow_src_block, out_cow_dst_block);
}

void KVBlockManager::free_sequence(std::vector<int32_t>& block_table) {
    for (int32_t phys_id : block_table) {
        PhysicalBlock& blk = blocks_[phys_id];
        if (blk.ref_count <= 0) {
            continue;
        }
        --blk.ref_count;
        if (blk.ref_count == 0) {
            --active_blocks_;
            if (blk.is_cached && enable_prefix_cache_) {
                evictable_lru_.push_back(phys_id);
                lru_pos_[phys_id] = std::prev(evictable_lru_.end());
            } else {
                free_list_.push_back(phys_id);
            }
        }
    }
    block_table.clear();
}

int32_t KVBlockManager::ref_count(int32_t block_id) const {
    if (block_id < 0 || block_id >= static_cast<int32_t>(blocks_.size())) {
        throw std::out_of_range("invalid block_id");
    }
    return blocks_[block_id].ref_count;
}

MemoryStats KVBlockManager::stats() const noexcept {
    MemoryStats s;
    s.total_blocks = static_cast<int32_t>(blocks_.size());
    s.active_blocks = active_blocks_;
    s.cached_free_blocks = static_cast<int32_t>(evictable_lru_.size());
    s.free_blocks = static_cast<int32_t>(free_list_.size());
    s.prefix_cache_hits = prefix_cache_hits_;
    s.prefix_cache_misses = prefix_cache_misses_;
    s.cow_copies = cow_copies_;
    s.evictions = evictions_;
    return s;
}

}  // namespace paged_infer
