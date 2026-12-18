// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace basalt::models::mistral5 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t dense_bytes(int type, int64_t rows, int64_t K) {
    if (type == kTypeQ8_0) return (uint64_t) rows * (uint64_t) (K / 32) * 34;
    if (type == kTypeBF16) return (uint64_t) rows * (uint64_t) K * 2;
    return (uint64_t) rows * (uint64_t) (K / 128) * 132;
}

float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0) {
        if (m == 0) {
            float r;
            std::memcpy(&r, &s, 4);
            return r;
        }
        while (!(m & 0x400u)) {
            m <<= 1;
            --e;
        }
        ++e;
        m &= 0x3ffu;
    } else if (e == 31u) {
        const uint32_t u = s | 0x7f800000u | (m << 13);
        float r;
        std::memcpy(&r, &u, 4);
        return r;
    }
    const uint32_t u = s | ((e + 112u) << 23) | (m << 13);
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tier_.get(); }

bool Mistral5Model::experts_off() const { return experts_ && experts_->off_card(); }

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    const bool type_ok = t && (t->type == kTypeMxfp8 || t->type == kTypeQ8_0 || t->type == kTypeBF16);
    if (!t || !type_ok || K % 32 || (t->type == kTypeMxfp8 && K % 128) || t->bytes != dense_bytes(t->type, rows, K)) {
        err = name + (t ? " has unexpected type/size for [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    const uint64_t pad = t->type == kTypeQ8_0 ? basalt::prefill::mmq::read_past_bytes(t->type, K) : 0;
    void* p = device_buf(t->bytes + pad);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    if (pad > 0) cudaMemset(static_cast<uint8_t*>(p) + t->bytes, 0, pad);
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K, t->type};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::mx8_concat(const std::vector<std::string>& names, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                               Mx8& m, std::string& err) {
    uint64_t total = 0;
    int ty = -1;
    std::vector<const TensorRef*> refs;
    refs.reserve(names.size());
    for (const std::string& n : names) {
        const TensorRef* t = pack_.find(n);
        if (!t || (t->type != kTypeMxfp8 && t->type != kTypeQ8_0 && t->type != kTypeBF16)) {
            err = n + (t ? " has unsupported dense type" : " is missing");
            return false;
        }
        if (ty < 0) ty = t->type;
        else if (t->type != ty) {
            err = n + " type mismatch in concat";
            return false;
        }
        total += t->bytes;
        refs.push_back(t);
    }
    if (total != dense_bytes(ty, rows, K)) {
        err = names.front() + ".. total bytes mismatch for [" + std::to_string(rows) + "][" + std::to_string(K) + "]";
        return false;
    }
    const uint64_t pad = ty == kTypeQ8_0 ? basalt::prefill::mmq::read_past_bytes(ty, K) : 0;
    void* p = device_buf(total + pad);
    if (!p) {
        err = "out of device memory loading " + names.front();
        return false;
    }
    if (pad > 0) cudaMemset(static_cast<uint8_t*>(p) + total, 0, pad);
    uint64_t dst_off = 0;
    for (const TensorRef* t : refs) {
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = static_cast<uint8_t*>(p) + dst_off;
        it.device = device_;
        reads.add(it);
        dst_off += t->bytes;
    }
    m = {static_cast<const uint8_t*>(p), rows, K, ty};
    weight_bytes_ += total;
    return true;
}

float* Mistral5Model::small_concat(const std::vector<std::string>& names, uint64_t floats, core::LoadPlan& reads, int file,
                                   std::string& err) {
    uint64_t total = 0;
    std::vector<const TensorRef*> refs;
    refs.reserve(names.size());
    for (const std::string& n : names) {
        const TensorRef* t = pack_.find(n);
        if (!t || t->type != kTypeF32) {
            err = n + (t ? " is not F32" : " is missing");
            return nullptr;
        }
        total += t->bytes;
        refs.push_back(t);
    }
    if (total != floats * 4) {
        err = names.front() + ".. byte count is not " + std::to_string(floats) + " F32 values";
        return nullptr;
    }
    void* p = device_buf(total);
    if (!p) {
        err = "out of device memory loading " + names.front();
        return nullptr;
    }
    uint64_t dst_off = 0;
    for (const TensorRef* t : refs) {
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = static_cast<uint8_t*>(p) + dst_off;
        it.device = device_;
        reads.add(it);
        dst_off += t->bytes;
    }
    return static_cast<float*>(p);
}

bool Mistral5Model::bf16_concat(const std::vector<std::string>& names, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                Bf16& m, std::string& err) {
    uint64_t total = 0;
    std::vector<const TensorRef*> refs;
    refs.reserve(names.size());
    for (const std::string& n : names) {
        const TensorRef* t = pack_.find(n);
        if (!t || t->type != kTypeBF16) {
            err = n + (t ? " is not BF16" : " is missing");
            return false;
        }
        total += t->bytes;
        refs.push_back(t);
    }
    if (total != (uint64_t) rows * K * 2) {
        err = names.front() + ".. total bytes is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]";
        return false;
    }
    void* p = device_buf(total);
    if (!p) {
        err = "out of device memory loading " + names.front();
        return false;
    }
    uint64_t dst_off = 0;
    for (const TensorRef* t : refs) {
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = static_cast<uint8_t*>(p) + dst_off;
        it.device = device_;
        reads.add(it);
        dst_off += t->bytes;
    }
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += total;
    return true;
}

bool Mistral5Model::build_idx_kw(const std::string& wk_name, const std::string& weights_name, int64_t kw_rows, int64_t E,
                                 Bf16& m, std::string& err) {
    const Geometry& g = pack_.geo;
    const TensorRef* twk = pack_.find(wk_name);
    const TensorRef* tw = pack_.find(weights_name);
    const int64_t wk_rows = g.idx_dim;
    const int64_t wt_rows = g.idx_heads;
    if (!twk || twk->type != kTypeQ8_0 || twk->bytes != dense_bytes(kTypeQ8_0, wk_rows, E)) {
        err = wk_name + (twk ? " is not Q8_0 [idx_dim][n_embd]" : " is missing");
        return false;
    }
    if (!tw || tw->type != kTypeBF16 || tw->bytes != (uint64_t) wt_rows * E * 2) {
        err = weights_name + (tw ? " is not BF16 [idx_heads][n_embd]" : " is missing");
        return false;
    }
    std::vector<uint8_t> wk_raw(twk->bytes);
    std::vector<uint16_t> out((size_t) kw_rows * E, 0);
    if (!platform::pread_all(fd_, wk_raw.data(), twk->bytes, twk->offset) ||
        !platform::pread_all(fd_, out.data() + (size_t) wk_rows * E, tw->bytes, tw->offset)) {
        err = "reading " + wk_name + " / " + weights_name + " failed";
        return false;
    }
    const int64_t nb = E / 32;
    for (int64_t r = 0; r < wk_rows; ++r) {
        const uint8_t* row = wk_raw.data() + (size_t) r * (size_t) nb * 34;
        uint16_t* dst = out.data() + (size_t) r * E;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * 34;
            uint16_t d16;
            std::memcpy(&d16, blk, 2);
            const float d = fp16_to_f32(d16);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) dst[b * 32 + j] = f32_to_bf16((float) qs[j] * d);
        }
    }
    const uint64_t total = (uint64_t) kw_rows * E * 2;
    void* p = device_buf(total);
    if (!p) {
        err = "out of device memory loading " + wk_name;
        return false;
    }
    if (cudaMemcpy(p, out.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "copying idx_kw to device failed";
        return false;
    }
    m = {static_cast<const uint16_t*>(p), kw_rows, E};
    weight_bytes_ += total;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    const std::string suf = pack_.v5_pack ? ".weight" : "";
    return (p.read = small(n + "_read" + suf, kStreams, reads, file, err)) &&
           (p.write = small(n + "_write" + suf, kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain" + suf, kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    if (pack_.v5_pack) {
        return mx8_concat({b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight"}, qd + 2 * g.head_dim, E, reads, file, w.qkv,
                          err) &&
               mx8(b + "attn_output.weight", E, qd, reads, file, w.out, err) &&
               mx8(b + "idx_wq_b.weight", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
               build_idx_kw(b + "idx_wk.weight", b + "idx_weights.weight", kw_rows, E, w.idx_kw, err) &&
               (w.q_norm = small(b + "idx_q_norm.weight", (uint64_t) E, reads, file, err)) &&
               (w.q_norm_b = small(b + "idx_q_norm.bias", (uint64_t) E, reads, file, err)) &&
               (w.k_norm = small(b + "idx_k_norm.weight", (uint64_t) g.idx_dim, reads, file, err)) &&
               (w.k_norm_b = small(b + "idx_k_norm.bias", (uint64_t) g.idx_dim, reads, file, err));
    }
    return mx8(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, file, w.qkv, err) && mx8(b + "attn_out", E, qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(pack_.v5_pack ? b + "ffn_up_shexp.weight" : b + "shexp_up");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    if (pack_.v5_pack) {
        return (w.norm = small(b + "moe_sc_norm.weight", (uint64_t) E, reads, file, err)) &&
               (w.bias = small(b + "ffn_exp_probs_b", (uint64_t) g.n_expert, reads, file, err)) &&
               (w.lat_norm = small(b + "moe_up_norm.weight", (uint64_t) LT, reads, file, err)) &&
               bf16(b + "ffn_gate_inp.weight", g.n_expert, E, reads, file, w.router, err) &&
               mx8(b + "moe_down_proj.weight", LT, E, reads, file, w.lat_down, err) &&
               mx8(b + "moe_up_proj.weight", E, LT, reads, file, w.lat_up, err) &&
               mx8(b + "ffn_up_shexp.weight", sf, E, reads, file, w.sh_up, err) &&
               mx8(b + "ffn_down_shexp.weight", E, sf, reads, file, w.sh_down, err);
    }
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           mx8(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && mx8(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8(b + "shexp_up", sf, E, reads, file, w.sh_up, err) && mx8(b + "shexp_down", E, sf, reads, file, w.sh_down, err);
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    kv_ = req.kv == "nvfp4" ? KvFmt::Nvfp4 : req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer)
        return fail("a second card runs in --gpu-mode peer only");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
    const int64_t E = g.n_embd, V = g.n_vocab;

    const std::string suf = pack_.v5_pack ? ".weight" : "";
    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd" + suf);
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    if (!mx8("output" + suf, V, E, reads, file, head_, err) ||
        !(output_norm_ = small("output_norm" + suf, (uint64_t) E, reads, file, err)) ||
        !(readout_ = small((pack_.v5_pack ? "output_wide_read.weight" : "readout"), kStreams, reads, file, err)))
        return fail(err);

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n + suf, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !mx8(b + "ffn_up" + suf, g.n_ff, E, reads, file, w.up, err) ||
                !mx8(b + "ffn_down" + suf, E, g.n_ff, reads, file, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (pack_.v5_pack) {
                if (!mx8_concat({b + "gdp_q.weight", b + "gdp_k.weight", b + "gdp_v.weight", b + "gdp_gate.weight"},
                                in_rows, E, reads, file, d.in, err) ||
                    !mx8(b + "gdp_out.weight", E, gs.out_cols(), reads, file, d.out, err) ||
                    !bf16_concat({b + "gdp_decay.weight", b + "gdp_beta.weight"}, (int64_t) gs.heads * (1 + gs.n), E,
                                 reads, file, d.ab, err) ||
                    !(d.conv = small_concat({b + "gdp_q_conv.weight", b + "gdp_k_conv.weight", b + "gdp_v_conv.weight"},
                                            (uint64_t) gs.conv_cols() * gs.conv, reads, file, err)) ||
                    !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                    !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) ||
                    !(d.norm = S("gdp_o_norm", (uint64_t) gs.out_cols())))
                    return fail(err);
            } else {
                if (!mx8(b + "gdp_in", in_rows, E, reads, file, d.in, err) ||
                    !mx8(b + "gdp_out", E, gs.out_cols(), reads, file, d.out, err) ||
                    !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, file, d.ab, err) ||
                    !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) ||
                    !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                    !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) ||
                    !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                    return fail(err);
            }
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S(pack_.v5_pack ? "moe_sc_read" : "moe_read", kStreams)) ||
                !moe(b, w.b.moe, reads, file, w.moe, err))
                return fail(err);
        }
    }
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && req.spec >= 2) {
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n + suf, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) ||
            !(m.norm = S(pack_.v5_pack ? "shared_head_norm" : "norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj" + suf, E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, file, m.moe, err))
            return fail(err);
        mtp_ = true;
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights in page-locked RAM; an encode borrows its buffers from the card's spare
    uint64_t vision_room = 0;
    if (req.vision) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, err)) return fail("vision: " + err);
        vision_room = vis_.region_bytes();
        basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                          "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vision_room / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    program::log_vram_reserve("basalt mistral5", reserve);
    // the reserve is the tier's floor: free beside the tier and the session's bytes for good
    const uint64_t need = session_bytes(g, want, kv_, mtp_) + vision_room;
    reserve_mib_ = reserve.mib;
    if (need + (uint64_t) reserve.mib * kMiB > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) +
                                                            " MiB available; lower --max-context or use --kv int8")};
    ctx_ = want;
    if (!open_tier(req, need, free_b, reads, err)) return fail(err);
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = mtp_ ? (int) pack_.experts.size() : g.n_moe;
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_ == KvFmt::Nvfp4 ? "nvfp4" : kv_ == KvFmt::Fp8 ? "fp8" : "int8",
                      mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads,
                              std::string& err) {
    (void) free_b;
    const Geometry& g = pack_.geo;
    const int layers = mtp_ ? (int) pack_.experts.size() : g.n_moe;
    uint64_t slot = 0;
    for (int l = 0; l < layers; ++l) slot = std::max(slot, (pack_.experts[(size_t) l].blob_bytes + 255) / 256 * 256);
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.n_layers = layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    for (int l = 0; l < layers; ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.relu2 = g.clamp;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.peer_reserves_mib = req.peer_reserves_mib;
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    if (cudaHostAlloc((void**) &tier_rows_, (size_t) kMoePairs * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    core::ExpertTier::Reserve res;
    res.copies = res.homes = res.beside_homes = need;
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, err)))
        return {model::Status::Error, "mistral5: " + err};
    (void) req;
    auto s = make_session(*this, err);
    if (!s) return {model::Status::Error, "mistral5: " + err};
    sessions.push_back(std::move(s));
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    return {};
}

}  // namespace basalt::models::mistral5
