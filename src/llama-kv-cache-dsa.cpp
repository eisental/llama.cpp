#include "llama-kv-cache-dsa.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <iterator>
#include <numeric>
#include <stdexcept>

//
// llama_kv_cache_dsa
//

llama_kv_cache_dsa::llama_kv_cache_dsa(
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
               const char * mmap_dir,
    const layer_filter_cb & filter_mmap) :
    hparams_lid(model.hparams), n_stream(unified ? 1 : n_seq_max),
    kpool(model.hparams.indexer_kpool), n_pos_planes(model.hparams.n_pos_per_embd()),
    bufs_pool(no_alloc) {

    LLAMA_LOG_INFO("%s: creating main KV cache, size = %u cells\n", __func__, kv_size);

    kv_mla = std::make_unique<llama_kv_cache>(
            model, no_alloc, model.hparams, type_k, type_v,
            v_trans, offload, unified, kv_size, n_seq_max,
            n_swa, swa_type, nullptr, filter_mla, reuse, nullptr,
            "", false, mmap_dir, filter_mmap);

    // we use llama_kv_cache for caching indexer keys
    // by hand-tweaking some hparams we fool it to create
    // indexer key cache tensors with correct dimensions
    // https://github.com/ggml-org/llama.cpp/pull/21149#discussion_r3015940823

    // DSA lightning indexer uses MQA with single key head
    std::fill(hparams_lid.n_head_kv_arr.begin(), hparams_lid.n_head_kv_arr.end(), 1);
    hparams_lid.n_embd_head_k_full = model.hparams.indexer_head_size;

    // a pooled indexer (hy_v4_flash) caches the value and the gate of each token
    // the cached rows carry no position, so a K-shift must leave them alone
    if (model.hparams.indexer_kpool > 0) {
        hparams_lid.n_embd_head_k_full *= model.hparams.indexer_kpool_compact ? 2 : model.hparams.indexer_kpool_row;
        std::fill(hparams_lid.rope_pattern.begin(), hparams_lid.rope_pattern.end(), 0);
    }

    // KV sharing applies to the MLA cache only, each indexer owns its keys
    std::iota(hparams_lid.kv_source_impl.begin(), hparams_lid.kv_source_impl.end(), 0);

    LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

    kv_lid = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams_lid, type_k, type_v,
            v_trans, offload, unified, kv_size, n_seq_max,
            n_swa, swa_type, nullptr, filter_lid, nullptr, nullptr, "", true);

    if (model.hparams.indexer_kpool_compact && kpool > 0) {
        int32_t il_lid = -1;
        for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
            if (filter_lid && filter_lid(il)) {
                il_lid = (int32_t) il;
                break;
            }
        }
        GGML_ASSERT(il_lid >= 0);

        auto * buft = ggml_backend_buffer_get_type(kv_lid->get_k_storage(il_lid)->buffer);

        // one row past the graph's pool count, plus one spare row per sequence for padding writes
        const uint64_t n_pool_max = uint64_t(kv_size / kpool)*n_seq_max + 1 + n_seq_max;
        GGML_ASSERT(n_pool_max <= std::numeric_limits<uint32_t>::max());

        ggml_context_ptr ctx_pool { ggml_init({
                /*.mem_size   =*/ 8u*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
        }) };
        GGML_ASSERT(ctx_pool != nullptr);

        k_pool = ggml_new_tensor_3d(ctx_pool.get(), type_k, model.hparams.indexer_head_size, (int64_t) n_pool_max,
                (int64_t) kv_lid->get_n_layers());
        ggml_format_name(k_pool, "cache_pooled");

        auto * buf = bufs_pool.emplace(std::move(ctx_pool), buft, "pooled indexer cache");

        LLAMA_LOG_INFO("%s: %10s pooled indexer KV buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }
}

void llama_kv_cache_dsa::clear(bool data) {
    kv_mla->clear(data);
    kv_lid->clear(data);

    if (data) {
        for (auto & [ctx, buf] : bufs_pool) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    if (kpool > 0) {
        kpool_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_kv_cache_dsa::kpool_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : kpool_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    kpool_stale[seq_id] = std::min(kpool_stale[seq_id], p0);
}

llama_pos llama_kv_cache_dsa::kpool_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= kv_lid->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_kv_cache_dsa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    const llama_pos stale = kpool > 0 ? kpool_stale_pos(seq_id, p0) : POS_CLEAN;

    bool res = true;

    res = res & kv_mla->seq_rm(seq_id, p0, p1);
    res = res & kv_lid->seq_rm(seq_id, p0, p1);

    if (kpool > 0) {
        kpool_stale_set(seq_id, stale);
    }

    return res;
}

void llama_kv_cache_dsa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_mla->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_lid->seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (kpool > 0) {
        // the copied rep rows are shared, so the destination rebuilds its pools into them
        kpool_stale_set(seq_id_dst, 0);
    }
}

void llama_kv_cache_dsa::seq_keep(llama_seq_id seq_id) {
    kv_mla->seq_keep(seq_id);
    kv_lid->seq_keep(seq_id);

    if (kpool > 0) {
        kpool_stale_set(-1, 0);
    }
}

void llama_kv_cache_dsa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // a negative shift moves the cells below p0, so they regroup as well
    const llama_pos stale = kpool > 0 ? kpool_stale_pos(seq_id, shift < 0 ? p0 + shift : p0) : POS_CLEAN;

    kv_mla->seq_add(seq_id, p0, p1, shift);
    kv_lid->seq_add(seq_id, p0, p1, shift);

    if (kpool > 0) {
        kpool_stale_set(seq_id, stale);
    }
}

void llama_kv_cache_dsa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_mla->seq_div(seq_id, p0, p1, d);
    kv_lid->seq_div(seq_id, p0, p1, d);

    if (kpool > 0) {
        kpool_stale_set(seq_id, 0);
    }
}

llama_pos llama_kv_cache_dsa::seq_pos_min(llama_seq_id seq_id) const {
    return kv_mla->seq_pos_min(seq_id);
}

llama_pos llama_kv_cache_dsa::seq_pos_max(llama_seq_id seq_id) const {
    return kv_mla->seq_pos_max(seq_id);
}

uint32_t llama_kv_cache_dsa::n_layers_in_file() const {
    return get_mla()->n_layers_in_file();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_dsa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_mla->memory_breakdown();
    for (const auto & buft_size : kv_lid->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    for (const auto & buft_size : bufs_pool.memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

llama_memory_context_ptr llama_kv_cache_dsa::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    GGML_UNUSED(embd_all);

    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_mla = kv_mla->prepare(ubatches);
        if (sinfos_mla.empty()) {
            break;
        }

        auto sinfos_lid = kv_lid->prepare(ubatches);
        if (sinfos_lid.empty()) {
            break;
        }

        assert(sinfos_mla.size() == sinfos_lid.size());

        return std::make_unique<llama_kv_cache_dsa_context>(
                this, std::move(sinfos_mla), std::move(sinfos_lid), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_dsa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_dsa::init_full() {
    return std::make_unique<llama_kv_cache_dsa_context>(this);
}

llama_memory_context_ptr llama_kv_cache_dsa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_dsa_context>(this, lctx, optimize);
}

bool llama_kv_cache_dsa::get_can_shift() const {
    return kv_mla->get_can_shift() &&
           kv_lid->get_can_shift() &&
           kv_mla->get_size() == kv_lid->get_size();
}

void llama_kv_cache_dsa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    kv_mla->state_write(io, seq_id, flags);
    kv_lid->state_write(io, seq_id, flags);

    if (k_pool != nullptr) {
        const int32_t type_i = (int32_t) k_pool->type;
        const int64_t ne[3] = { k_pool->ne[0], k_pool->ne[1], k_pool->ne[2] };

        io.write(&type_i, sizeof(type_i));
        io.write(ne, sizeof(ne));
        io.write_tensor(k_pool, 0, ggml_nbytes(k_pool));
    }
}

void llama_kv_cache_dsa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    kv_mla->state_read(io, seq_id, flags);

    try {
        kv_lid->state_read(io, seq_id, flags);

        if (k_pool != nullptr) {
            int32_t type_i;
            int64_t ne[3];

            io.read(&type_i, sizeof(type_i));
            io.read(ne, sizeof(ne));

            if (type_i != (int32_t) k_pool->type ||
                ne[0] != k_pool->ne[0] || ne[1] != k_pool->ne[1] || ne[2] != k_pool->ne[2]) {
                throw std::runtime_error("incompatible pooled indexer cache in state");
            }

            io.read_tensor(k_pool, 0, ggml_nbytes(k_pool));
        }
    } catch (...) {
        // the MLA part is already restored - undo it, so that a failed restore leaves nothing behind
        kv_mla->state_clear(seq_id);

        if (k_pool != nullptr) {
            for (auto & [ctx, buf] : bufs_pool) {
                ggml_backend_buffer_clear(buf.get(), 0);
            }
        }

        throw;
    }

    if (kpool > 0) {
        // a checkpoint holds pooled rows for every sequence, so every pool must be rebuilt
        kpool_stale_set(-1, 0);
    }
}

llama_kv_cache * llama_kv_cache_dsa::get_mla() const {
    return kv_mla.get();
}

llama_kv_cache * llama_kv_cache_dsa::get_lid() const {
    return kv_lid.get();
}

//
// llama_kv_cache_dsa_context
//

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(
        llama_kv_cache_dsa * kv) :
    kv(kv),
    ctx_mla(kv->get_mla()->init_full()),
    ctx_lid(kv->get_lid()->init_full()),
    status(llama_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
    if (kv->get_kpool() > 0) {
        auto st = std::make_unique<kpool_state>();

        // a restore can stale every pool, so the reserve graph must fit all of them
        const uint64_t n_pool_max = uint64_t(kv->get_lid()->get_size() / kv->get_kpool()) * kv->get_lid()->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= std::numeric_limits<uint32_t>::max());
        st->n_new_g = std::max<uint32_t>(1, (uint32_t) n_pool_max);

        kpool_st = std::move(st);
        i_kpool  = 0;
    }
}

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(
        llama_kv_cache_dsa * kv,
        llama_context * lctx,
        bool optimize) :
    kv(kv),
    ctx_mla(kv->get_mla()->init_update(lctx, optimize)),
    ctx_lid(kv->get_lid()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
}

llama_kv_cache_dsa_context::llama_kv_cache_dsa_context(
        llama_kv_cache_dsa * kv,
        slot_info_vec_t sinfos_mla,
        slot_info_vec_t sinfos_lid,
        std::vector<llama_ubatch> ubatches) :
    kv(kv),
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    sinfos_kpool(sinfos_lid),
    ctx_mla(new llama_kv_cache_context(kv->get_mla(), std::move(sinfos_mla), this->ubatches)),
    ctx_lid(new llama_kv_cache_context(kv->get_lid(), std::move(sinfos_lid), this->ubatches)),
    status(llama_memory_status_combine(ctx_mla->get_status(), ctx_lid->get_status())) {
    if (kv->get_kpool() > 0) {
        kpool_stale_batch = kv->kpool_stale_get();
    }
}

llama_kv_cache_dsa_context:: ~llama_kv_cache_dsa_context() = default;

bool llama_kv_cache_dsa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    // Clear only after the first ubatch of the batch has been computed.
    if (i_next == 0 && kv != nullptr && kv->get_kpool() > 0 && !ubatches.empty()) {
        kv->kpool_stale_clear();
    }

    ctx_mla->next();
    ctx_lid->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_dsa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_mla->apply();
    res = res & ctx_lid->apply();

    if (res && kv != nullptr && kv->get_kpool() > 0 && !ubatches.empty()) {
        kpool_build_state(get_ubatch());
        i_kpool = i_next;
    }

    return res;
}

llama_memory_status llama_kv_cache_dsa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_dsa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_context * llama_kv_cache_dsa_context::get_mla() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_mla.get());
}

const llama_kv_cache_context * llama_kv_cache_dsa_context::get_lid()  const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_lid.get());
}

llama_kpool_access llama_kv_cache_dsa_context::get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(kv != nullptr);

    ggml_tensor * k = kv->get_lid()->get_k_storage(il);
    if (kv->get_k_pool() == nullptr) {
        return llama_kpool_access(ctx, k, n_embd);
    }

    auto * k_pool = kv->get_k_pool();
    const int64_t i_layer = kv->get_lid()->get_layer_idx(il);
    auto * pooled = ggml_view_2d(ctx, k_pool, n_embd, k_pool->ne[1], k_pool->nb[1], i_layer*k_pool->nb[2]);

    return llama_kpool_access(ctx, k, pooled, n_embd);
}

void llama_kv_cache_dsa_context::kpool_build_state(const llama_ubatch & ubatch) {
    GGML_ASSERT(kv != nullptr && kv->get_kpool() > 0);

    const auto * lid = kv->get_lid();
    GGML_ASSERT(lid->get_n_stream() == 1);

    const uint32_t kpool    = kv->get_kpool();
    const uint32_t n_planes = kv->get_n_pos_planes();
    GGML_ASSERT(n_planes == 1 || n_planes == 4);

    const uint32_t kv_size = lid->get_size();
    const uint32_t n_cells = kv_size;

    GGML_ASSERT(i_next < sinfos_kpool.size());
    const auto & sinfo = sinfos_kpool[i_next];
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch.n_tokens);

    const auto & cells = lid->get_cells(0);

    auto st = std::make_unique<kpool_state>();

    // a cell written by this ubatch completes the pool whose rep it is
    std::vector<uint8_t> touched(n_cells, 0);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        touched[sinfo.idxs[0][i]] = 1;
    }

    // padding entries must not write a cell that holds a pooled key
    std::vector<uint8_t> is_rep(n_cells, 0);
    std::vector<uint8_t> seen_rep(n_cells, 0);

    for (uint32_t is = 0; is < ubatch.n_seqs_unq; ++is) {
        const llama_seq_id seq_id = ubatch.seq_id_unq[is];
        const auto & sp = cells.seq_pos_get(seq_id);
        if (sp.empty()) {
            continue;
        }

        const llama_pos stale = kpool_stale_batch[seq_id];

        std::vector<int32_t> group;
        group.reserve(kpool);

        for (const auto & p : sp) {
            group.push_back((int32_t) p.second);
            if (group.size() < kpool) {
                continue;
            }

            const int32_t rep = group.back();
            is_rep[rep] = 1;

            const bool is_new = touched[rep] || (stale != llama_kv_cache_dsa::POS_CLEAN && cells.pos_get(rep) >= stale);
            if (is_new && !seen_rep[rep]) {
                seen_rep[rep] = 1;

                for (int32_t cell : group) {
                    st->idxs.push_back(cell);
                }
                st->rep.push_back(rep);

                const llama_pos t = cells.pos_get(group.front());
                const auto & e = cells.ext_get(group.front());
                st->pos.push_back((int32_t) t);
                if (n_planes == 4) {
                    st->pos.push_back((int32_t) e.y);
                    st->pos.push_back((int32_t) e.x);
                    st->pos.push_back((int32_t) t);
                }

                ++st->n_new;
            }

            group.clear();
        }
    }

    const uint64_t n_pool_max = uint64_t(kv_size / kpool) * lid->get_n_seq_max();
    GGML_ASSERT(n_pool_max <= std::numeric_limits<uint32_t>::max());
    GGML_ASSERT(st->n_new <= n_pool_max);

    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st->n_new_g = std::max({st->n_new, 1u, std::min(bound, (uint32_t) n_pool_max)});

    // padded entries point at distinct unused cells that are not reps, so the scatter has no write conflicts
    if (st->n_new_g > st->n_new) {
        std::vector<uint8_t> pad_used(n_cells, 0);
        uint32_t pad_cell = 0;
        for (uint32_t i = st->n_new; i < st->n_new_g; ++i) {
            while (pad_cell < n_cells && (is_rep[pad_cell] || pad_used[pad_cell])) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            pad_used[pad_cell] = 1;

            for (uint32_t k = 0; k < kpool; ++k) {
                st->idxs.push_back((int32_t) pad_cell);
            }
            st->rep.push_back(pad_cell);
            for (uint32_t p = 0; p < n_planes; ++p) {
                st->pos.push_back(0);
            }

            ++pad_cell;
        }
    }

    GGML_ASSERT(st->idxs.size() == (size_t) kpool*st->n_new_g);
    GGML_ASSERT(st->rep.size()  == st->n_new_g);
    GGML_ASSERT(st->pos.size()  == (size_t) n_planes*st->n_new_g);

    kpool_st = std::move(st);
}

const llama_kv_cache_dsa_context::kpool_state & llama_kv_cache_dsa_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_next && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_kv_cache_dsa_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_kv_cache_dsa_context::set_input_kpool(
        ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, ggml_tensor * new_pool_pos,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    GGML_ASSERT(kv != nullptr && get_lid() != nullptr);

    const auto & st  = kpool_cur();
    const uint32_t n_planes = kv->get_n_pos_planes();

    get_lid()->set_input_kpool(pool_cells, pool_idxs, pool_pos, pool_mask, tail_idxs, new_pool_rep, st.rep, st.n_new, ubatch, kpool);

    GGML_ASSERT(new_pool_idxs->ne[0] == (int64_t) kpool && new_pool_idxs->ne[1] == st.n_new_g);
    GGML_ASSERT(new_pool_rep->ne[0]  == st.n_new_g);
    GGML_ASSERT(new_pool_pos->ne[0]  == (int64_t) n_planes*st.n_new_g);

    ggml_backend_tensor_set(new_pool_idxs, st.idxs.data(), 0, ggml_nbytes(new_pool_idxs));
    ggml_backend_tensor_set(new_pool_pos,  st.pos.data(),  0, ggml_nbytes(new_pool_pos));
}
