#include "engine/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "engine/ops.h"
#include "quant/quant.h"

#if defined(LEAF_CUDA)
#include "cuda/cuda_ctx.h"
#endif

namespace leaf::engine {

void trace_buf(const char * tag, int layer, const float * v, int64_t n) {
    double ss = 0.0;
    double sa = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        ss += double(v[i]) * v[i];
        sa += std::fabs(double(v[i]));
    }
    std::fprintf(stderr, "%s-%d rms=%.6g absmean=%.6g first=", tag, layer,
                 std::sqrt(ss / double(n)), sa / double(n));
    for (int i = 0; i < 8 && i < n; ++i) std::fprintf(stderr, " %.7g", v[i]);
    std::fprintf(stderr, "\n");

    if (const char * dir = std::getenv("LEAF_DUMP_DIR")) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/%s-%d.bin", dir, tag, layer);
        if (std::FILE * f = std::fopen(path, "wb")) {
            std::fwrite(v, sizeof(float), size_t(n), f);
            std::fclose(f);
        }
    }
}

struct Engine::Impl {
    EngineState st;
    std::vector<float> logits;
    std::vector<float> normbuf;
#if defined(LEAF_CUDA)
    std::unique_ptr<cuda::Context> gpu;
    std::vector<void *> gpu_buffers;

    ~Impl() {
        if (gpu) {
            std::fprintf(stderr, "leaf: gpu gemv %.1f ms / %d calls, matmul %.1f ms / %d calls\n",
                         gpu->gemv_ms(), gpu->gemv_calls(), gpu->matmul_ms(), gpu->matmul_calls());
            for (void * p : gpu_buffers) gpu->release(p);
        }
    }
#endif

    explicit Impl(const format::Model & model, const Config & cfg)
        : st(&model, cfg) {}
};

#if defined(LEAF_CUDA)
namespace {

void upload_tensor(Engine::Impl & impl, const format::TensorRef & ref) {
    if (!ref.valid() || ref.device || !impl.gpu) return;
    const uint64_t in = ref.info->dims[0];
    const uint64_t elems = ref.info->element_count();
    const uint64_t rows = elems / in;
    const uint64_t bytes = elems * sizeof(uint16_t);
    if (impl.gpu->free_bytes() < bytes + 640ull * 1024 * 1024) {
        return;
    }
    void * dev = impl.gpu->alloc(bytes);
    if (!dev) return;

    const uint64_t chunk_rows = std::max<uint64_t>(1, (16ull * 1024 * 1024) / (in * sizeof(float)));
    std::vector<float> fbuf(size_t(std::min<uint64_t>(chunk_rows, rows) * in));
    std::vector<uint16_t> hbuf(size_t(std::min<uint64_t>(chunk_rows, rows) * in));
    for (uint64_t r0 = 0; r0 < rows; r0 += chunk_rows) {
        const uint64_t nr = std::min<uint64_t>(chunk_rows, rows - r0);
        for (uint64_t r = 0; r < nr; ++r) {
            quant::dequantize_row(ref.type, ref.row(r0 + r), fbuf.data() + r * in, int64_t(in));
        }
        for (uint64_t i = 0; i < nr * in; ++i) {
            hbuf[size_t(i)] = quant::float_to_half(fbuf[size_t(i)]);
        }
        impl.gpu->upload(static_cast<uint8_t *>(dev) + r0 * in * sizeof(uint16_t),
                         hbuf.data(), size_t(nr * in * sizeof(uint16_t)));
        impl.gpu->sync();
    }
    ref.device = dev;
    impl.gpu_buffers.push_back(dev);
}
}  // namespace
#endif

Engine::Engine() = default;
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::create(const format::Model & model, const Config & config,
                                       std::string & error) {
    const auto & hp = model.hparams();
    if (config.ctx <= 0) {
        error = "context size must be positive";
        return nullptr;
    }
    if (config.ctx > hp.n_ctx_train) {
        error = "context size exceeds the model limit";
        return nullptr;
    }

    auto engine = std::unique_ptr<Engine>(new Engine());
    engine->impl_ = std::make_unique<Impl>(model, config);
    EngineState & st = engine->impl_->st;
    st.attn_index.assign(size_t(hp.n_layer), -1);
    st.gdn_index.assign(size_t(hp.n_layer), -1);

    const int64_t embd = hp.n_embd;
    const int64_t q_dim = hp.attn_q_dim();
    const int64_t kv_dim = hp.attn_kv_dim();
    const int64_t out_dim = hp.attn_out_dim();
    const int64_t conv_dim = hp.gdn_conv_dim();
    const int64_t value_dim = hp.gdn_value_dim();

    Workspace & ws = st.ws;
    ws.x.assign(embd, 0.0f);
    ws.h.assign(embd, 0.0f);
    ws.h2.assign(embd, 0.0f);
    ws.qg.assign(q_dim, 0.0f);
    ws.kfull.assign(kv_dim, 0.0f);
    ws.vfull.assign(kv_dim, 0.0f);
    ws.attn_ctx.assign(out_dim, 0.0f);
    ws.attn_proj.assign(embd, 0.0f);
    ws.qkv.assign(conv_dim, 0.0f);
    ws.conv.assign(conv_dim, 0.0f);
    ws.z.assign(value_dim, 0.0f);
    ws.gdn_raw.assign(value_dim, 0.0f);
    ws.gdn_y.assign(value_dim, 0.0f);
    ws.proj.assign(embd, 0.0f);
    ws.alpha.assign(hp.ssm_dt_rank, 0.0f);
    ws.beta.assign(hp.ssm_dt_rank, 0.0f);
    ws.gate.assign(hp.ssm_dt_rank, 0.0f);
    ws.beta_sig.assign(hp.ssm_dt_rank, 0.0f);
    ws.router.assign(hp.n_expert, 0.0f);
    ws.moe.assign(embd, 0.0f);
    ws.shared.assign(embd, 0.0f);
    ws.gate_buf.assign(hp.n_ff_shexp, 0.0f);
    ws.up_buf.assign(hp.n_ff_shexp, 0.0f);
    ws.expert_out.assign(embd, 0.0f);
    ws.top_idx.assign(hp.n_expert, 0);
    ws.top_p.assign(hp.n_expert_used, 0.0f);

    const size_t kv_tokens = size_t(config.ctx);
    for (int i = 0; i < hp.n_layer; ++i) {
        const format::Layer & layer = model.layers()[size_t(i)];
        if (layer.full_attn) {
            AttnCache cache;
            cache.k.assign(kv_tokens * size_t(kv_dim), 0);
            cache.v.assign(kv_tokens * size_t(kv_dim), 0);
            st.attn_index[size_t(i)] = int(st.attn.size());
            st.attn.push_back(std::move(cache));
        } else {
            GdnState s;
            // Layout is [value head][state row][state col].
            s.s.assign(size_t(hp.ssm_dt_rank) * size_t(hp.ssm_state) * size_t(hp.ssm_state), 0.0f);
            s.hist.assign(size_t(conv_dim) * size_t(hp.ssm_conv - 1), 0.0f);
            st.gdn_index[size_t(i)] = int(st.gdn.size());
            st.gdn.push_back(std::move(s));
        }
    }

    engine->impl_->logits.assign(size_t(hp.n_vocab), 0.0f);
    engine->impl_->normbuf.assign(size_t(embd), 0.0f);

#if defined(LEAF_CUDA)
    if (config.gpu) {
        engine->impl_->gpu = std::make_unique<cuda::Context>();
        std::string gpu_error;
        if (!engine->impl_->gpu->init(gpu_error)) {
            engine->impl_->gpu.reset();
        } else {
            const bool use_gpu_decode = config.gpu_decode >= 0 ? (config.gpu_decode != 0) : (config.ctx <= 64);
            engine->impl_->gpu->set_decode_enabled(use_gpu_decode);
        }
    }
#endif

    if (config.expert_cache_mb > 0) {
        size_t gate_max = 0, up_max = 0, down_max = 0;
        for (const format::Layer & l : model.layers()) {
            gate_max = std::max(gate_max, size_t(l.gate_exps.info->byte_size() / hp.n_expert));
            up_max = std::max(up_max, size_t(l.up_exps.info->byte_size() / hp.n_expert));
            down_max = std::max(down_max, size_t(l.down_exps.info->byte_size() / hp.n_expert));
        }
        std::string cache_error;
        if (!st.experts.init(size_t(config.expert_cache_mb) * 1024 * 1024, gate_max, up_max,
                             down_max, cache_error)) {
            std::fprintf(stderr, "expert cache disabled: %s\n", cache_error.c_str());
        }
    }
#if defined(LEAF_CUDA)
    if (engine->impl_->gpu && engine->impl_->gpu->ready()) {
        Engine::Impl & impl = *engine->impl_;
        upload_tensor(impl, model.output());
        for (int i = 0; i < hp.n_layer_trunk; ++i) {
            const format::Layer & l = engine->impl_->st.model->layers()[size_t(i)];
            if (l.full_attn) {
                upload_tensor(impl, l.wq);
                upload_tensor(impl, l.wk);
                upload_tensor(impl, l.wv);
                upload_tensor(impl, l.wo);
            } else {
                upload_tensor(impl, l.wqkv);
                upload_tensor(impl, l.wgate);
                upload_tensor(impl, l.ssm_out);
            }
            upload_tensor(impl, l.gate_shexp);
            upload_tensor(impl, l.up_shexp);
            upload_tensor(impl, l.down_shexp);
        }
        std::string moe_error;
        if (!engine->impl_->gpu->moe_init(4096, hp.n_embd, hp.n_ff_exp, moe_error)) {
            std::fprintf(stderr, "leaf: gpu expert path disabled: %s\n", moe_error.c_str());
        }
        int attn_layers = 0;
        for (int i = 0; i < hp.n_layer_trunk; ++i) {
            if (model.layers()[size_t(i)].full_attn) ++attn_layers;
        }
        if (config.gpu_attn && attn_layers > 0 && !engine->impl_->gpu->kv_init(attn_layers, config.ctx, hp.attn_kv_dim())) {
            std::fprintf(stderr, "leaf: gpu kv disabled for ctx=%d\n", config.ctx);
        }
        std::fprintf(stderr, "leaf: gpu=%s uploaded=%.1f MiB free=%.1f MiB expert_path=%d\n",
                     engine->impl_->gpu->device_name().c_str(),
                     (engine->impl_->gpu->total_bytes() - engine->impl_->gpu->free_bytes()) / (1024.0 * 1024.0),
                     engine->impl_->gpu->free_bytes() / (1024.0 * 1024.0),
                     engine->impl_->gpu->moe_ready() ? 1 : 0);
    }
#endif
    return engine;
}

const float * Engine::eval(int32_t token, int32_t pos) {
    Impl & impl = *impl_;
    EngineState & st = impl.st;
    const format::Model & model = *st.model;
    const auto & hp = model.hparams();
    Workspace & ws = st.ws;

    if (pos < 0 || pos >= st.cfg.ctx) {
        return impl.logits.data();
    }
    st.pos = pos;

    // Token embedding.
    quant::dequantize_row(model.token_embd().type, model.token_embd().row(uint64_t(token)),
                          ws.x.data(), hp.n_embd);

    for (int i = 0; i < hp.n_layer_trunk; ++i) {
        const format::Layer & layer = model.layers()[size_t(i)];

        std::copy(ws.x.begin(), ws.x.end(), ws.h.begin());
        rmsnorm_tensor(ws.h.data(), layer.attn_norm, hp.n_embd, hp.eps);
        if (st.cfg.trace) trace_buf("attn_norm", i, ws.h.data(), hp.n_embd);

        if (layer.full_attn) {
            layer_attention(st, layer, i);
        } else {
            layer_gdn(st, layer, i);
        }
        if (st.cfg.trace) trace_buf("attn_out", i, ws.attn_proj.data(), hp.n_embd);
        for (int64_t k = 0; k < hp.n_embd; ++k) {
            ws.x[size_t(k)] += ws.attn_proj[size_t(k)];
        }
        if (st.cfg.trace) trace_buf("attn_residual", i, ws.x.data(), hp.n_embd);

        std::copy(ws.x.begin(), ws.x.end(), ws.h2.begin());
        rmsnorm_tensor(ws.h2.data(), layer.post_attn_norm, hp.n_embd, hp.eps);
        if (st.cfg.trace) trace_buf("attn_post_norm", i, ws.h2.data(), hp.n_embd);

        layer_moe(st, layer, i, ws.h2.data(), ws.moe.data());
        if (st.cfg.trace) trace_buf("ffn_out", i, ws.moe.data(), hp.n_embd);
        for (int64_t k = 0; k < hp.n_embd; ++k) {
            ws.x[size_t(k)] += ws.moe[size_t(k)];
        }
        if (st.cfg.trace) trace_buf("l_out", i, ws.x.data(), hp.n_embd);
    }

    std::copy(ws.x.begin(), ws.x.end(), impl.normbuf.begin());
    rmsnorm_tensor(impl.normbuf.data(), model.output_norm(), hp.n_embd, hp.eps);
    if (st.cfg.trace) trace_buf("result_norm", -1, impl.normbuf.data(), hp.n_embd);

    matvec(st.pool, model.output(), impl.normbuf.data(), impl.logits.data(), hp.n_vocab, hp.n_embd);
    if (st.cfg.trace) trace_buf("result_output", -1, impl.logits.data(), hp.n_vocab);
    return impl.logits.data();
}

const float * Engine::prefill(const int32_t * tokens, int count, int start_pos) {
    Impl & impl = *impl_;
    EngineState & st = impl.st;
    const auto & hp = st.model->hparams();
    if (count <= 0) {
        return impl.logits.data();
    }
    int done = 0;
    while (done < count) {
        const int chunk = std::min(count - done, 4096);
        st.pos = start_pos + done;
        prefill_trunk(st, tokens + done, chunk, impl.normbuf.data());
        done += chunk;
    }
    rmsnorm_tensor(impl.normbuf.data(), st.model->output_norm(), hp.n_embd, hp.eps);
    matvec(st.pool, st.model->output(), impl.normbuf.data(), impl.logits.data(), hp.n_vocab, hp.n_embd);
    if (st.cfg.trace) trace_buf("result_output", -1, impl.logits.data(), hp.n_vocab);
    return impl.logits.data();
}

const std::vector<float> & Engine::logits() const {
    return impl_->logits;
}

void Engine::reset() {
    EngineState & st = impl_->st;
    for (auto & cache : st.attn) {
        std::fill(cache.k.begin(), cache.k.end(), 0);
        std::fill(cache.v.begin(), cache.v.end(), 0);
        cache.len = 0;
    }
    for (auto & g : st.gdn) {
        std::fill(g.s.begin(), g.s.end(), 0.0f);
        std::fill(g.hist.begin(), g.hist.end(), 0.0f);
    }
    st.pos = 0;
}

int32_t Engine::argmax() const {
    const auto & logits = impl_->logits;
    return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

const Config & Engine::config() const {
    return impl_->st.cfg;
}

EngineState & Engine::state() {
    return impl_->st;
}

}  // namespace leaf::engine
