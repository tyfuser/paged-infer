#include "qwen_model.hpp"
#include "paged_attention.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace paged_infer {

namespace {
constexpr int32_t kQ8GroupSize = 32;

struct PinferHeader {
    char magic[4];
    int32_t version;
    int32_t quant_type;
    int32_t hidden_size;
    int32_t intermediate_size;
    int32_t num_layers;
    int32_t num_q_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
    int32_t vocab_size;
    int32_t tie_word_embeddings;
    float rms_norm_eps;
    float rope_theta;
    int32_t embed_quant_encoded;  // 0 = inherit quant_type, 1 = FP32, 2 = Q8_0, 3 = Q4_0
    int32_t pad[2];
};
static_assert(sizeof(PinferHeader) == 64, "PinferHeader must be 64 bytes");

MatrixView consume_matrix(const uint8_t*& ptr, const uint8_t* end, int32_t rows, int32_t cols, int32_t quant_type) {
    if (reinterpret_cast<uintptr_t>(ptr) % alignof(float) != 0) {
        throw std::runtime_error("Misaligned .pinfer matrix pointer (expected 4-byte alignment)");
    }
    if (quant_type != 0 && (cols % kQ8GroupSize != 0)) {
        throw std::runtime_error("Quantized matrix cols must be divisible by group size 32");
    }
    MatrixView mv;
    mv.rows = rows;
    mv.cols = cols;
    mv.quant_type = quant_type;
    size_t bytes = 0;
    if (quant_type == 0) {
        bytes = static_cast<size_t>(rows) * cols * sizeof(float);
        if (static_cast<size_t>(end - ptr) < bytes) throw std::runtime_error("Truncated .pinfer FP32 matrix");
        mv.fp32_data = reinterpret_cast<const float*>(ptr);
        ptr += bytes;
    } else if (quant_type == 1) {
        const size_t num_groups = static_cast<size_t>(rows) * (cols / kQ8GroupSize);
        const size_t scale_bytes = num_groups * sizeof(float);
        const size_t data_bytes = static_cast<size_t>(rows) * cols * sizeof(int8_t);
        if (static_cast<size_t>(end - ptr) < scale_bytes + data_bytes) {
            throw std::runtime_error("Truncated .pinfer Q8_0 matrix");
        }
        mv.q8_scales = reinterpret_cast<const float*>(ptr);
        ptr += scale_bytes;
        mv.q8_data = reinterpret_cast<const int8_t*>(ptr);
        ptr += data_bytes;
    } else {
        const size_t num_groups = static_cast<size_t>(rows) * (cols / kQ8GroupSize);
        const size_t scale_bytes = num_groups * sizeof(float);
        const size_t data_bytes = static_cast<size_t>(rows) * (cols / 2) * sizeof(uint8_t);
        if (static_cast<size_t>(end - ptr) < scale_bytes + data_bytes) {
            throw std::runtime_error("Truncated .pinfer Q4_0 matrix");
        }
        mv.q8_scales = reinterpret_cast<const float*>(ptr);
        ptr += scale_bytes;
        mv.q4_data = reinterpret_cast<const uint8_t*>(ptr);
        ptr += data_bytes;
    }
    return mv;
}

const float* consume_vec(const uint8_t*& ptr, const uint8_t* end, int32_t n) {
    if (reinterpret_cast<uintptr_t>(ptr) % alignof(float) != 0) {
        throw std::runtime_error("Misaligned .pinfer FP32 vector pointer (expected 4-byte alignment)");
    }
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    if (static_cast<size_t>(end - ptr) < bytes) {
        throw std::runtime_error("Truncated .pinfer FP32 vector");
    }
    const float* p = reinterpret_cast<const float*>(ptr);
    ptr += bytes;
    return p;
}
}  // namespace

struct QwenPagedEngine::ThreadPool {
    explicit ThreadPool(int32_t num_workers) : n_workers(std::max(1, num_workers)) {
        for (int32_t i = 0; i < n_workers - 1; ++i) {
            workers.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++generation;
        }
        cv_start.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
    }

    void run(const std::function<void(int32_t, int32_t)>& fn, int32_t total_rows) {
        if (n_workers <= 1 || total_rows < 512) {
            fn(0, total_rows);
            return;
        }
        // Serialize concurrent callers so shared dispatch state and current_fn never race or dangle.
        std::lock_guard<std::mutex> run_lk(run_mu);
        const int32_t chunk = (total_rows + n_workers - 1) / n_workers;
        {
            std::lock_guard<std::mutex> elk(exc_mu);
            first_exc = nullptr;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            current_fn = &fn;
            current_total = total_rows;
            current_chunk = chunk;
            remaining.store(n_workers - 1, std::memory_order_release);
            ++generation;
        }
        cv_start.notify_all();

        // Main thread executes the last slice; catch exceptions so we still join all workers first.
        const int32_t last_s = (n_workers - 1) * chunk;
        if (last_s < total_rows) {
            try {
                fn(last_s, total_rows);
            } catch (...) {
                std::lock_guard<std::mutex> elk(exc_mu);
                if (!first_exc) first_exc = std::current_exception();
            }
        }

        // Wait for all worker threads before returning or rethrowing so `current_fn` never dangles.
        while (remaining.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            current_fn = nullptr;
        }

        std::exception_ptr rethrow_exc = nullptr;
        {
            std::lock_guard<std::mutex> elk(exc_mu);
            rethrow_exc = first_exc;
            first_exc = nullptr;
        }
        if (rethrow_exc) {
            std::rethrow_exception(rethrow_exc);
        }
    }

private:
    void worker_loop(int32_t idx) {
        uint64_t seen_gen = 0;
        while (true) {
            const std::function<void(int32_t, int32_t)>* fn = nullptr;
            int32_t rs = 0;
            int32_t re = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return generation != seen_gen; });
                if (stop) return;
                seen_gen = generation;
                fn = current_fn;
                rs = idx * current_chunk;
                re = std::min(current_total, rs + current_chunk);
            }
            if (rs < re && fn != nullptr) {
                try {
                    (*fn)(rs, re);
                } catch (...) {
                    std::lock_guard<std::mutex> elk(exc_mu);
                    if (!first_exc) first_exc = std::current_exception();
                }
            }
            remaining.fetch_sub(1, std::memory_order_release);
        }
    }

    int32_t n_workers;
    std::vector<std::thread> workers;
    std::mutex run_mu;
    std::mutex mu;
    std::mutex exc_mu;
    std::condition_variable cv_start;
    uint64_t generation = 0;
    bool stop = false;
    const std::function<void(int32_t, int32_t)>* current_fn = nullptr;
    int32_t current_total = 0;
    int32_t current_chunk = 0;
    std::atomic<int32_t> remaining{0};
    std::exception_ptr first_exc = nullptr;
};

QwenPagedEngine::MappedFile::MappedFile(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open model file: " + path);
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(PinferHeader))) {
        reset();
        throw std::runtime_error("Invalid model file size: " + path);
    }
    size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        reset();
        throw std::runtime_error("mmap failed for: " + path);
    }
    ptr = mapped;
}

QwenPagedEngine::MappedFile::~MappedFile() {
    reset();
}

QwenPagedEngine::MappedFile::MappedFile(MappedFile&& other) noexcept
    : fd(other.fd), ptr(other.ptr), size(other.size) {
    other.fd = -1;
    other.ptr = nullptr;
    other.size = 0;
}

QwenPagedEngine::MappedFile& QwenPagedEngine::MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        reset();
        fd = other.fd;
        ptr = other.ptr;
        size = other.size;
        other.fd = -1;
        other.ptr = nullptr;
        other.size = 0;
    }
    return *this;
}

void QwenPagedEngine::MappedFile::reset() noexcept {
    if (ptr != nullptr && ptr != MAP_FAILED) {
        ::munmap(ptr, size);
    }
    ptr = nullptr;
    size = 0;
    if (fd >= 0) {
        ::close(fd);
    }
    fd = -1;
}

QwenPagedEngine::QwenPagedEngine(
    const std::string& model_path,
    int32_t num_kv_blocks,
    int32_t block_size,
    bool enable_prefix_cache,
    int32_t num_threads)
    : mapped_file_(model_path) {
    const auto* hdr = reinterpret_cast<const PinferHeader*>(mapped_file_.ptr);
    if (std::memcmp(hdr->magic, "PINF", 4) != 0 || hdr->version != 1) {
        throw std::runtime_error("Unsupported .pinfer magic or version");
    }

    cfg_.quant_type = hdr->quant_type;
    cfg_.hidden_size = hdr->hidden_size;
    cfg_.intermediate_size = hdr->intermediate_size;
    cfg_.num_layers = hdr->num_layers;
    cfg_.num_q_heads = hdr->num_q_heads;
    cfg_.num_kv_heads = hdr->num_kv_heads;
    cfg_.head_dim = hdr->head_dim;
    cfg_.vocab_size = hdr->vocab_size;
    cfg_.tie_word_embeddings = hdr->tie_word_embeddings;
    cfg_.rms_norm_eps = hdr->rms_norm_eps;
    cfg_.rope_theta = hdr->rope_theta;

    if (cfg_.quant_type < 0 || cfg_.quant_type > 2 ||
        cfg_.hidden_size <= 0 || cfg_.intermediate_size <= 0 || cfg_.num_layers <= 0 ||
        cfg_.num_q_heads <= 0 || cfg_.num_kv_heads <= 0 || cfg_.head_dim <= 0 ||
        (cfg_.head_dim % 2) != 0 || cfg_.vocab_size <= 0 ||
        (cfg_.num_q_heads % cfg_.num_kv_heads) != 0) {
        throw std::runtime_error("Invalid .pinfer model dimensions or quant_type in header");
    }

    const int32_t hw = static_cast<int32_t>(std::thread::hardware_concurrency());
    num_threads_ = (num_threads > 0) ? num_threads : std::max(1, std::min(8, hw));
    pool_ = std::make_unique<ThreadPool>(num_threads_);

    const uint8_t* ptr = mapped_file_.bytes() + sizeof(PinferHeader);
    const uint8_t* end = mapped_file_.bytes() + mapped_file_.size;
    const int32_t q_dim = cfg_.num_q_heads * cfg_.head_dim;
    const int32_t kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

    const int32_t embed_quant_type =
        (hdr->embed_quant_encoded == 0) ? cfg_.quant_type : (hdr->embed_quant_encoded - 1);
    if (embed_quant_type < 0 || embed_quant_type > 2) {
        throw std::runtime_error("Invalid embed_quant_encoded in .pinfer header");
    }

    embed_tokens_ = consume_matrix(ptr, end, cfg_.vocab_size, cfg_.hidden_size, embed_quant_type);
    layers_.resize(cfg_.num_layers);
    for (int32_t l = 0; l < cfg_.num_layers; ++l) {
        auto& lw = layers_[l];
        lw.input_norm = consume_vec(ptr, end, cfg_.hidden_size);
        lw.q_proj = consume_matrix(ptr, end, q_dim, cfg_.hidden_size, cfg_.quant_type);
        lw.q_bias = consume_vec(ptr, end, q_dim);
        lw.k_proj = consume_matrix(ptr, end, kv_dim, cfg_.hidden_size, cfg_.quant_type);
        lw.k_bias = consume_vec(ptr, end, kv_dim);
        lw.v_proj = consume_matrix(ptr, end, kv_dim, cfg_.hidden_size, cfg_.quant_type);
        lw.v_bias = consume_vec(ptr, end, kv_dim);
        lw.o_proj = consume_matrix(ptr, end, cfg_.hidden_size, q_dim, cfg_.quant_type);
        lw.post_attn_norm = consume_vec(ptr, end, cfg_.hidden_size);
        lw.gate_proj = consume_matrix(ptr, end, cfg_.intermediate_size, cfg_.hidden_size, cfg_.quant_type);
        lw.up_proj = consume_matrix(ptr, end, cfg_.intermediate_size, cfg_.hidden_size, cfg_.quant_type);
        lw.down_proj = consume_matrix(ptr, end, cfg_.hidden_size, cfg_.intermediate_size, cfg_.quant_type);
    }
    final_norm_ = consume_vec(ptr, end, cfg_.hidden_size);
    lm_head_ = cfg_.tie_word_embeddings
                   ? embed_tokens_
                   : consume_matrix(ptr, end, cfg_.vocab_size, cfg_.hidden_size, embed_quant_type);

    kv_manager_ = std::make_unique<KVBlockManager>(num_kv_blocks, block_size, enable_prefix_cache);
    const size_t layer_kv_elems =
        static_cast<size_t>(num_kv_blocks) * cfg_.num_kv_heads * block_size * cfg_.head_dim;
    k_cache_.resize(cfg_.num_layers);
    v_cache_.resize(cfg_.num_layers);
    for (int32_t l = 0; l < cfg_.num_layers; ++l) {
        k_cache_[l].assign(layer_kv_elems, 0.0f);
        v_cache_[l].assign(layer_kv_elems, 0.0f);
    }

    // Precompute RoPE cos/sin table up to rope_cache_max_pos_ (default 4096)
    const int32_t half_dim = cfg_.head_dim / 2;
    rope_cos_.resize(static_cast<size_t>(rope_cache_max_pos_) * half_dim);
    rope_sin_.resize(static_cast<size_t>(rope_cache_max_pos_) * half_dim);
    std::vector<float> inv_freq(half_dim);
    for (int32_t i = 0; i < half_dim; ++i) {
        inv_freq[i] =
            1.0f / std::pow(cfg_.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg_.head_dim));
    }
    for (int32_t pos = 0; pos < rope_cache_max_pos_; ++pos) {
        const size_t row = static_cast<size_t>(pos) * half_dim;
        for (int32_t i = 0; i < half_dim; ++i) {
            const float angle = static_cast<float>(pos) * inv_freq[i];
            rope_cos_[row + i] = std::cos(angle);
            rope_sin_[row + i] = std::sin(angle);
        }
    }

    x_.resize(cfg_.hidden_size);
    xb_.resize(cfg_.hidden_size);
    q_.resize(q_dim);
    k_.resize(kv_dim);
    v_.resize(kv_dim);
    attn_out_.resize(q_dim);
    proj_out_.resize(cfg_.hidden_size);
    gate_.resize(cfg_.intermediate_size);
    up_.resize(cfg_.intermediate_size);
    logits_.resize(cfg_.vocab_size);
}

QwenPagedEngine::~QwenPagedEngine() = default;

void QwenPagedEngine::copy_kv_block_prefix(int32_t src_block, int32_t dst_block, int32_t num_slots) {
    if (src_block == dst_block || num_slots <= 0) {
        return;
    }
    const int32_t block_size = kv_manager_->block_size();
    if (src_block < 0 || src_block >= kv_manager_->num_blocks() ||
        dst_block < 0 || dst_block >= kv_manager_->num_blocks()) {
        throw std::out_of_range("CoW physical block id out of KV pool bounds");
    }
    const int32_t slots_to_copy = std::min(num_slots, block_size);
    const size_t block_stride =
        static_cast<size_t>(cfg_.num_kv_heads) * static_cast<size_t>(block_size) *
        static_cast<size_t>(cfg_.head_dim);
    const size_t kv_head_stride =
        static_cast<size_t>(block_size) * static_cast<size_t>(cfg_.head_dim);
    const size_t copy_bytes =
        static_cast<size_t>(slots_to_copy) * static_cast<size_t>(cfg_.head_dim) * sizeof(float);

    for (int32_t l = 0; l < cfg_.num_layers; ++l) {
        for (int32_t kvh = 0; kvh < cfg_.num_kv_heads; ++kvh) {
            const size_t src_off =
                static_cast<size_t>(src_block) * block_stride +
                static_cast<size_t>(kvh) * kv_head_stride;
            const size_t dst_off =
                static_cast<size_t>(dst_block) * block_stride +
                static_cast<size_t>(kvh) * kv_head_stride;
            std::memcpy(k_cache_[l].data() + dst_off, k_cache_[l].data() + src_off, copy_bytes);
            std::memcpy(v_cache_[l].data() + dst_off, v_cache_[l].data() + src_off, copy_bytes);
        }
    }
}

void QwenPagedEngine::embed_lookup(int32_t token_id, float* out) const {
    if (token_id < 0 || token_id >= cfg_.vocab_size) {
        throw std::out_of_range("token_id out of vocab_size bounds");
    }
    const int32_t cols = embed_tokens_.cols;
    if (embed_tokens_.quant_type == 0) {
        const float* row = embed_tokens_.fp32_data + static_cast<size_t>(token_id) * cols;
        std::memcpy(out, row, static_cast<size_t>(cols) * sizeof(float));
    } else if (embed_tokens_.quant_type == 1) {
        const int32_t groups_per_row = cols / kQ8GroupSize;
        const float* scales =
            embed_tokens_.q8_scales + static_cast<size_t>(token_id) * groups_per_row;
        const int8_t* qrow = embed_tokens_.q8_data + static_cast<size_t>(token_id) * cols;
        for (int32_t g = 0; g < groups_per_row; ++g) {
            const float s = scales[g];
            const int32_t base = g * kQ8GroupSize;
            for (int32_t i = 0; i < kQ8GroupSize; ++i) {
                out[base + i] = static_cast<float>(qrow[base + i]) * s;
            }
        }
    } else {
        const int32_t groups_per_row = cols / kQ8GroupSize;
        const float* scales =
            embed_tokens_.q8_scales + static_cast<size_t>(token_id) * groups_per_row;
        const uint8_t* qrow = embed_tokens_.q4_data + static_cast<size_t>(token_id) * (cols / 2);
        for (int32_t g = 0; g < groups_per_row; ++g) {
            const float s = scales[g];
            const int32_t base = g * kQ8GroupSize;
            const int32_t bbase = base / 2;
            for (int32_t i = 0; i < kQ8GroupSize / 2; ++i) {
                const uint8_t byte = qrow[bbase + i];
                out[base + 2 * i] = static_cast<float>(static_cast<int32_t>(byte & 0x0F) - 8) * s;
                out[base + 2 * i + 1] = static_cast<float>(static_cast<int32_t>(byte >> 4) - 8) * s;
            }
        }
    }
}

void QwenPagedEngine::matvec(
    const MatrixView& w,
    const float* x,
    float* y,
    const float* bias) const {
    const int32_t rows = w.rows;
    const int32_t cols = w.cols;

    std::function<void(int32_t, int32_t)> worker_fn = [&](int32_t r_start, int32_t r_end) {
        if (w.quant_type == 0) {
            for (int32_t r = r_start; r < r_end; ++r) {
                const float* wr = w.fp32_data + static_cast<size_t>(r) * cols;
                float acc = bias ? bias[r] : 0.0f;
                for (int32_t c = 0; c < cols; ++c) {
                    acc += wr[c] * x[c];
                }
                y[r] = acc;
            }
        } else if (w.quant_type == 1) {
            const int32_t groups = cols / kQ8GroupSize;
            for (int32_t r = r_start; r < r_end; ++r) {
                const float* sc = w.q8_scales + static_cast<size_t>(r) * groups;
                const int8_t* qr = w.q8_data + static_cast<size_t>(r) * cols;
                float acc = bias ? bias[r] : 0.0f;
                for (int32_t g = 0; g < groups; ++g) {
                    const int32_t base = g * kQ8GroupSize;
#if defined(__ARM_NEON)
                    float32x4_t vsum0 = vdupq_n_f32(0.0f);
                    float32x4_t vsum1 = vdupq_n_f32(0.0f);
                    for (int32_t i = 0; i < kQ8GroupSize; i += 8) {
                        const int8x8_t q8 = vld1_s8(qr + base + i);
                        const int16x8_t q16 = vmovl_s8(q8);
                        const float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
                        const float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
                        const float32x4_t xf0 = vld1q_f32(x + base + i);
                        const float32x4_t xf1 = vld1q_f32(x + base + i + 4);
                        vsum0 = vfmaq_f32(vsum0, qf0, xf0);
                        vsum1 = vfmaq_f32(vsum1, qf1, xf1);
                    }
                    const float gsum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
#else
                    float gsum = 0.0f;
                    for (int32_t i = 0; i < kQ8GroupSize; ++i) {
                        gsum += static_cast<float>(qr[base + i]) * x[base + i];
                    }
#endif
                    acc += gsum * sc[g];
                }
                y[r] = acc;
            }
        } else {
            // Q4_0 4-bit symmetric group-32 GEMV
            const int32_t groups = cols / kQ8GroupSize;
            const int32_t half_cols = cols / 2;
            for (int32_t r = r_start; r < r_end; ++r) {
                const float* sc = w.q8_scales + static_cast<size_t>(r) * groups;
                const uint8_t* qr = w.q4_data + static_cast<size_t>(r) * half_cols;
                float acc = bias ? bias[r] : 0.0f;
                for (int32_t g = 0; g < groups; ++g) {
                    const int32_t base = g * kQ8GroupSize;
                    const int32_t bbase = base / 2;
#if defined(__ARM_NEON)
                    const uint8x16_t packed = vld1q_u8(qr + bbase);
                    const uint8x16_t lo_u8 = vandq_u8(packed, vdupq_n_u8(0x0F));
                    const uint8x16_t hi_u8 = vshrq_n_u8(packed, 4);
                    const int8x16_t lo_s8 = vsubq_s8(vreinterpretq_s8_u8(lo_u8), vdupq_n_s8(8));
                    const int8x16_t hi_s8 = vsubq_s8(vreinterpretq_s8_u8(hi_u8), vdupq_n_s8(8));
                    // Zip low/high nibbles back to interleaved order [lo0, hi0, lo1, hi1, ...]
                    const int8x16x2_t zipped = vzipq_s8(lo_s8, hi_s8);
                    const int8x16_t w0 = zipped.val[0];
                    const int8x16_t w1 = zipped.val[1];

                    float32x4_t vsum0 = vdupq_n_f32(0.0f);
                    float32x4_t vsum1 = vdupq_n_f32(0.0f);

                    int16x8_t q16 = vmovl_s8(vget_low_s8(w0));
                    vsum0 = vfmaq_f32(vsum0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vld1q_f32(x + base));
                    vsum1 = vfmaq_f32(vsum1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(x + base + 4));

                    q16 = vmovl_s8(vget_high_s8(w0));
                    vsum0 = vfmaq_f32(vsum0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vld1q_f32(x + base + 8));
                    vsum1 = vfmaq_f32(vsum1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(x + base + 12));

                    q16 = vmovl_s8(vget_low_s8(w1));
                    vsum0 = vfmaq_f32(vsum0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vld1q_f32(x + base + 16));
                    vsum1 = vfmaq_f32(vsum1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(x + base + 20));

                    q16 = vmovl_s8(vget_high_s8(w1));
                    vsum0 = vfmaq_f32(vsum0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), vld1q_f32(x + base + 24));
                    vsum1 = vfmaq_f32(vsum1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(x + base + 28));

                    const float gsum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
#else
                    float gsum = 0.0f;
                    for (int32_t i = 0; i < kQ8GroupSize / 2; ++i) {
                        const uint8_t byte = qr[bbase + i];
                        gsum += static_cast<float>(static_cast<int32_t>(byte & 0x0F) - 8) * x[base + 2 * i];
                        gsum += static_cast<float>(static_cast<int32_t>(byte >> 4) - 8) * x[base + 2 * i + 1];
                    }
#endif
                    acc += gsum * sc[g];
                }
                y[r] = acc;
            }
        }
    };

    pool_->run(worker_fn, rows);
}

void QwenPagedEngine::rms_norm(const float* x, const float* weight, float* out, int32_t n) const {
    float ss = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + cfg_.rms_norm_eps);
    for (int32_t i = 0; i < n; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void QwenPagedEngine::apply_rope(float* vec, int32_t num_heads, int32_t pos) const {
    // Qwen2 / HuggingFace rotate_half RoPE: pairs (i, i + head_dim/2)
    const int32_t half = cfg_.head_dim / 2;
    if (pos >= 0 && pos < rope_cache_max_pos_) {
        const float* cos_row = rope_cos_.data() + static_cast<size_t>(pos) * half;
        const float* sin_row = rope_sin_.data() + static_cast<size_t>(pos) * half;
        for (int32_t h = 0; h < num_heads; ++h) {
            float* vh = vec + static_cast<size_t>(h) * cfg_.head_dim;
            for (int32_t i = 0; i < half; ++i) {
                const float c = cos_row[i];
                const float s = sin_row[i];
                const float x1 = vh[i];
                const float x2 = vh[i + half];
                vh[i] = x1 * c - x2 * s;
                vh[i + half] = x2 * c + x1 * s;
            }
        }
        return;
    }
    // Fallback for positions beyond precomputed cache table
    for (int32_t i = 0; i < half; ++i) {
        const float freq =
            1.0f / std::pow(cfg_.rope_theta, static_cast<float>(2 * i) / static_cast<float>(cfg_.head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        for (int32_t h = 0; h < num_heads; ++h) {
            float* vh = vec + static_cast<size_t>(h) * cfg_.head_dim;
            const float x1 = vh[i];
            const float x2 = vh[i + half];
            vh[i] = x1 * c - x2 * s;
            vh[i + half] = x2 * c + x1 * s;
        }
    }
}

const std::vector<float>& QwenPagedEngine::forward_token(
    int32_t token_id,
    int32_t pos,
    const std::vector<int32_t>& block_table,
    bool compute_logits) {
    embed_lookup(token_id, x_.data());

    const int32_t block_size = kv_manager_->block_size();
    const int32_t lb = pos / block_size;
    const int32_t slot = pos % block_size;
    if (lb < 0 || lb >= static_cast<int32_t>(block_table.size())) {
        throw std::out_of_range("logical block index out of block_table bounds");
    }
    const int32_t phys_blk = block_table[lb];
    if (phys_blk < 0 || phys_blk >= kv_manager_->num_blocks()) {
        throw std::out_of_range("physical block id out of KV pool bounds");
    }

    const size_t block_stride =
        static_cast<size_t>(cfg_.num_kv_heads) * block_size * cfg_.head_dim;
    const size_t kv_head_stride = static_cast<size_t>(block_size) * cfg_.head_dim;

    AttentionConfig acfg{cfg_.num_q_heads, cfg_.num_kv_heads, cfg_.head_dim, block_size};

    for (int32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        rms_norm(x_.data(), lw.input_norm, xb_.data(), cfg_.hidden_size);

        matvec(lw.q_proj, xb_.data(), q_.data(), lw.q_bias);
        matvec(lw.k_proj, xb_.data(), k_.data(), lw.k_bias);
        matvec(lw.v_proj, xb_.data(), v_.data(), lw.v_bias);

        apply_rope(q_.data(), cfg_.num_q_heads, pos);
        apply_rope(k_.data(), cfg_.num_kv_heads, pos);

        // Scatter K and V into the non-contiguous physical KV block
        for (int32_t kvh = 0; kvh < cfg_.num_kv_heads; ++kvh) {
            const size_t dst_off =
                static_cast<size_t>(phys_blk) * block_stride +
                static_cast<size_t>(kvh) * kv_head_stride +
                static_cast<size_t>(slot) * cfg_.head_dim;
            const size_t src_off = static_cast<size_t>(kvh) * cfg_.head_dim;
            std::memcpy(k_cache_[l].data() + dst_off, k_.data() + src_off,
                        static_cast<size_t>(cfg_.head_dim) * sizeof(float));
            std::memcpy(v_cache_[l].data() + dst_off, v_.data() + src_off,
                        static_cast<size_t>(cfg_.head_dim) * sizeof(float));
        }

        // Real GQA PagedAttention over non-contiguous physical KV blocks
        paged_attention_decode(
            acfg,
            q_.data(),
            k_cache_[l].data(),
            v_cache_[l].data(),
            block_table.data(),
            pos + 1,
            attn_out_.data());

        matvec(lw.o_proj, attn_out_.data(), proj_out_.data());
        for (int32_t i = 0; i < cfg_.hidden_size; ++i) {
            x_[i] += proj_out_[i];
        }

        // SwiGLU MLP
        rms_norm(x_.data(), lw.post_attn_norm, xb_.data(), cfg_.hidden_size);
        matvec(lw.gate_proj, xb_.data(), gate_.data());
        matvec(lw.up_proj, xb_.data(), up_.data());
        for (int32_t i = 0; i < cfg_.intermediate_size; ++i) {
            const float g = gate_[i];
            const float silu = g / (1.0f + std::exp(-g));
            gate_[i] = silu * up_[i];
        }
        matvec(lw.down_proj, gate_.data(), proj_out_.data());
        for (int32_t i = 0; i < cfg_.hidden_size; ++i) {
            x_[i] += proj_out_[i];
        }
    }

    if (compute_logits) {
        rms_norm(x_.data(), final_norm_, xb_.data(), cfg_.hidden_size);
        matvec(lm_head_, xb_.data(), logits_.data());
    }
    return logits_;
}

GenerationResult QwenPagedEngine::generate(
    const std::vector<int32_t>& prompt_tokens,
    int32_t max_new_tokens,
    const std::vector<int32_t>& eos_token_ids,
    float /*temperature*/,
    std::function<void(int32_t)> on_token) {
    if (prompt_tokens.empty()) {
        throw std::invalid_argument("prompt_tokens cannot be empty");
    }

    const auto t_start = std::chrono::steady_clock::now();
    int32_t cached_tokens = 0;
    auto allocated = kv_manager_->allocate_prompt(prompt_tokens, &cached_tokens);
    if (!allocated.has_value()) {
        throw std::runtime_error("Out of KV-cache blocks");
    }
    std::vector<int32_t> block_table = std::move(*allocated);
    struct BlockTableGuard {
        KVBlockManager* mgr;
        std::vector<int32_t>& table;
        ~BlockTableGuard() {
            if (mgr && !table.empty()) {
                mgr->free_sequence(table);
            }
        }
    };
    BlockTableGuard block_guard{kv_manager_.get(), block_table};

    // Real Automatic Prefix Caching: skip prefill for all cached full blocks!
    // Always run at least the last prompt token so we obtain next-token logits.
    const int32_t plen = static_cast<int32_t>(prompt_tokens.size());
    const int32_t start_pos = std::min(cached_tokens, plen - 1);
    const int32_t block_size = kv_manager_->block_size();
    peak_kv_utilization_ = std::max(peak_kv_utilization_, kv_manager_->stats().utilization());

    // If the prompt ends on an exact block boundary and its tail block is shared (ref_count > 1),
    // Copy-on-Write detach before forward_token writes slot `start_pos % block_size`.
    if (plen > 0 && (plen % block_size == 0) && !block_table.empty() &&
        kv_manager_->ref_count(block_table.back()) > 1) {
        int32_t cow_src = -1;
        int32_t cow_dst = -1;
        if (!kv_manager_->detach_shared_tail(block_table, &cow_src, &cow_dst)) {
            throw std::runtime_error("Out of KV-cache blocks during CoW detach");
        }
        if (cow_src >= 0 && cow_dst >= 0 && cow_src != cow_dst) {
            copy_kv_block_prefix(cow_src, cow_dst, start_pos % block_size);
        }
        peak_kv_utilization_ = std::max(peak_kv_utilization_, kv_manager_->stats().utilization());
    }

    for (int32_t pos = start_pos; pos < plen; ++pos) {
        const bool need_logits = (pos == plen - 1);
        forward_token(prompt_tokens[pos], pos, block_table, need_logits);
    }

    auto argmax = [&]() -> int32_t {
        int32_t best = 0;
        float best_val = logits_[0];
        for (int32_t i = 1; i < cfg_.vocab_size; ++i) {
            if (logits_[i] > best_val) {
                best_val = logits_[i];
                best = i;
            }
        }
        return best;
    };

    auto is_eos = [&](int32_t tok) -> bool {
        return std::find(eos_token_ids.begin(), eos_token_ids.end(), tok) != eos_token_ids.end();
    };

    GenerationResult res;
    res.prompt_tokens = plen;
    res.cached_prefix_tokens = start_pos;

    int32_t next_tok = argmax();
    const auto t_first = std::chrono::steady_clock::now();
    res.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();

    int32_t cur_len = plen;
    for (int32_t step = 0; step < max_new_tokens; ++step) {
        if (is_eos(next_tok)) {
            break;
        }
        res.generated_tokens.push_back(next_tok);
        if (on_token) {
            on_token(next_tok);
        }
        if (step + 1 >= max_new_tokens) {
            break;
        }
        int32_t cow_src = -1;
        int32_t cow_dst = -1;
        if (!kv_manager_->append_token_slot(block_table, cur_len, &cow_src, &cow_dst)) {
            break;
        }
        if (cow_src >= 0 && cow_dst >= 0 && cow_src != cow_dst) {
            copy_kv_block_prefix(cow_src, cow_dst, cur_len % block_size);
        }
        peak_kv_utilization_ = std::max(peak_kv_utilization_, kv_manager_->stats().utilization());
        forward_token(next_tok, cur_len, block_table, true);
        ++cur_len;
        next_tok = argmax();
    }

    const auto t_end = std::chrono::steady_clock::now();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_first).count();
    if (res.generated_tokens.size() > 1 && decode_ms > 0.0) {
        res.decode_tok_per_s =
            static_cast<double>(res.generated_tokens.size() - 1) / (decode_ms / 1000.0);
    }

    return res;
}

}  // namespace paged_infer
