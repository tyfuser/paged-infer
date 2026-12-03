#pragma once

#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

namespace paged_infer {

struct BlockHashKey {
    uint64_t parent_hash = 0;
    uint64_t content_hash = 0;

    bool operator==(const BlockHashKey& other) const noexcept {
        return parent_hash == other.parent_hash && content_hash == other.content_hash;
    }
};

struct BlockHashKeyHasher {
    size_t operator()(const BlockHashKey& k) const noexcept {
        return static_cast<size_t>(k.parent_hash ^ (k.content_hash * 0x9e3779b97f4a7c15ULL));
    }
};

struct PhysicalBlock {
    int32_t block_id = -1;
    int32_t ref_count = 0;
    bool is_cached = false;
    BlockHashKey cache_key{};
};

struct MemoryStats {
    int32_t total_blocks = 0;
    int32_t active_blocks = 0;
    int32_t cached_free_blocks = 0;
    int32_t free_blocks = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_misses = 0;
    uint64_t cow_copies = 0;
    uint64_t evictions = 0;

    double utilization() const noexcept {
        return total_blocks > 0 ? static_cast<double>(active_blocks) / total_blocks : 0.0;
    }

    double prefix_hit_rate() const noexcept {
        const uint64_t total = prefix_cache_hits + prefix_cache_misses;
        return total > 0 ? static_cast<double>(prefix_cache_hits) / static_cast<double>(total) : 0.0;
    }
};

/**
 * Physical KV-cache block allocator with:
 * - O(1) free-list allocation & deallocation
 * - Reference counting & Copy-on-Write (CoW) for shared prefix blocks
 * - Hash-chained Automatic Prefix Caching (APC) with LRU eviction
 */
class KVBlockManager {
public:
    KVBlockManager(int32_t num_blocks, int32_t block_size, bool enable_prefix_cache = true);

    int32_t block_size() const noexcept { return block_size_; }
    int32_t num_blocks() const noexcept { return static_cast<int32_t>(blocks_.size()); }
    int32_t num_available_blocks() const noexcept;
    bool prefix_cache_enabled() const noexcept { return enable_prefix_cache_; }

    /**
     * Allocate physical blocks for a prompt token sequence.
     * Full blocks are looked up in the prefix cache (if enabled) and shared via ref-counting.
     * Returns std::nullopt if insufficient free/evictable blocks remain.
     */
    std::optional<std::vector<int32_t>> allocate_prompt(
        const std::vector<int32_t>& token_ids,
        int32_t* out_cached_tokens = nullptr);

    /**
     * Ensure capacity for appending one decode token to an existing sequence block table.
     * Performs Copy-on-Write if the tail block is shared (ref_count > 1).
     * When CoW triggers, writes the source and destination physical block IDs to
     * `out_cow_src_block` and `out_cow_dst_block` (if non-null) so callers can copy
     * the existing K/V prefix slots `[0..slot-1]` across layers.
     */
    bool append_token_slot(
        std::vector<int32_t>& block_table,
        int32_t current_seq_len,
        int32_t* out_cow_src_block = nullptr,
        int32_t* out_cow_dst_block = nullptr);

    /**
     * Copy-on-Write detach the tail block of `block_table` if it is shared (`ref_count > 1`).
     * Writes source and destination physical block IDs to `out_cow_src_block` / `out_cow_dst_block`
     * when a detach occurs (otherwise sets them to -1).
     */
    bool detach_shared_tail(
        std::vector<int32_t>& block_table,
        int32_t* out_cow_src_block = nullptr,
        int32_t* out_cow_dst_block = nullptr);

    /**
     * Release all blocks owned by a finished or preempted sequence.
     * Cached blocks with ref_count == 0 enter the LRU eviction pool rather than being wiped immediately.
     */
    void free_sequence(std::vector<int32_t>& block_table);

    int32_t ref_count(int32_t block_id) const;
    MemoryStats stats() const noexcept;

    static uint64_t hash_block_tokens(uint64_t parent_hash, const int32_t* tokens, int32_t count) noexcept;

private:
    int32_t allocate_single_block();
    void evict_lru_cached_block();

    int32_t block_size_;
    bool enable_prefix_cache_;
    std::vector<PhysicalBlock> blocks_;
    std::vector<int32_t> free_list_;

    // Prefix cache: hash_key -> physical block_id
    std::unordered_map<BlockHashKey, int32_t, BlockHashKeyHasher> prefix_cache_;
    // LRU list of cached blocks whose ref_count == 0 (front = oldest / evict first)
    std::list<int32_t> evictable_lru_;
    std::unordered_map<int32_t, std::list<int32_t>::iterator> lru_pos_;

    int32_t active_blocks_ = 0;
    uint64_t prefix_cache_hits_ = 0;
    uint64_t prefix_cache_misses_ = 0;
    uint64_t cow_copies_ = 0;
    uint64_t evictions_ = 0;
};

}  // namespace paged_infer
