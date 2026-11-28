#pragma once

#include "llama-kv-cache.h"

#include <array>
#include <limits>
#include <vector>

//
// llama_kv_cache_dsa
//

// utilizes two instances of llama_kv_cache:
// - the first instance is for caching key tensors of the model,
// - the second instance is for caching lightning indexer key tensors

class llama_kv_cache_dsa : public llama_memory_i {
public:
    llama_kv_cache_dsa(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
        const layer_filter_cb & filter_mla,
        const layer_filter_cb & filter_lid,
        const  layer_reuse_cb & reuse,
                 const char *   mmap_dir = nullptr,
        const layer_filter_cb & filter_mmap = nullptr);

    ~llama_kv_cache_dsa() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache_dsa specific API
    //

    llama_kv_cache * get_mla() const;
    llama_kv_cache * get_lid() const;

    uint32_t get_kpool() const { return kpool; }
    uint32_t get_n_pos_planes() const { return n_pos_planes; }
    ggml_tensor * get_k_pool() const { return k_pool; }

    // pooled keys persist in the lid cache; a sequence edit stales the pools it regroups
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    const stale_pos_t & kpool_stale_get() const { return kpool_stale; }
    void kpool_stale_clear() { kpool_stale.fill(POS_CLEAN); }

private:
    void kpool_stale_set(llama_seq_id seq_id, llama_pos p0);
    llama_pos kpool_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    // we keep indexer KV cache hparams instance here as llama_kv_cache stores only reference to it
    llama_hparams hparams_lid;
    const uint32_t n_stream  = 1;
    const uint32_t kpool;
    const uint32_t n_pos_planes;

    std::unique_ptr<llama_kv_cache> kv_mla;
    std::unique_ptr<llama_kv_cache> kv_lid;

    // compact pooled keys: [n_idx, n_pool_max, n_lid_layers]
    llama_memory_bufs bufs_pool;
    ggml_tensor * k_pool = nullptr;

    stale_pos_t kpool_stale = stale_pos_clean();
};

class llama_kv_cache_dsa_context : public llama_memory_context_i {
public:
    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    llama_kv_cache_dsa_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_dsa_context(
            llama_kv_cache_dsa * kv);

    // used to create an update context
    llama_kv_cache_dsa_context(
            llama_kv_cache_dsa * kv,
            llama_context * lctx,
            bool optimize);

    // used to create a batch processing context from a batch
    llama_kv_cache_dsa_context(
            llama_kv_cache_dsa * kv,
            slot_info_vec_t sinfos_base,
            slot_info_vec_t sinfos_ik,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_dsa_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_dsa_context specific API
    //

    const llama_kv_cache_context * get_mla() const;
    const llama_kv_cache_context * get_lid()  const;

    llama_kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;

    uint32_t get_n_kpool_new() const;

    // fills the regular pool inputs plus the new-pool inputs that refresh the persistent pooled keys
    void set_input_kpool(
            ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
            ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, ggml_tensor * new_pool_pos,
            const llama_ubatch * ubatch, uint32_t kpool) const;

private:
    // the pools this ubatch must re-pool, in graph order
    struct kpool_state {
        std::vector<int32_t> idxs;  // [kpool, n_new_g]
        std::vector<int64_t> rep;   // [n_new_g]
        std::vector<int32_t> pos;   // [n_pos_planes, n_new_g]
        uint32_t n_new = 0;
        uint32_t n_new_g = 1;
    };

    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    llama_kv_cache_dsa * kv = nullptr;

    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    // slot infos of the lid cache, kept before ctx_lid takes its copy
    slot_info_vec_t sinfos_kpool;

    const llama_memory_context_ptr ctx_mla;
    const llama_memory_context_ptr ctx_lid;

    const llama_memory_status status;

    llama_kv_cache_dsa::stale_pos_t kpool_stale_batch = llama_kv_cache_dsa::stale_pos_clean();
    std::unique_ptr<kpool_state> kpool_st;
    size_t i_kpool = SIZE_MAX;
};
