#include "engine/ops.h"
#include "engine/state.h"
#include "os/hw.h"
#include "quant/quant.h"

#if defined(LEAF_CUDA)
#include "cuda/cuda_ctx.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>

namespace leaf::engine {

void layer_attention(EngineState & st, const format::Layer & layer, int layer_index) {
    const format::Hparams & hp = st.model->hparams();
    Workspace & ws = st.ws;
    const int head_dim = hp.head_dim;
    const int n_head = hp.n_head;
    const int n_head_kv = hp.n_head_kv;
    const int kv_dim = hp.attn_kv_dim();
    const int group = n_head / n_head_kv;
    const int pos = st.pos;
    const float scale = 1.0f / std::sqrt(float(head_dim));

    matvec(st.pool, layer.wq, ws.h.data(), ws.qg.data(), hp.attn_q_dim(), hp.n_embd);
    matvec(st.pool, layer.wk, ws.h.data(), ws.kfull.data(), kv_dim, hp.n_embd);
    matvec(st.pool, layer.wv, ws.h.data(), ws.vfull.data(), kv_dim, hp.n_embd);

    const float * q_norm = reinterpret_cast<const float *>(layer.q_norm.data);
    const float * k_norm = reinterpret_cast<const float *>(layer.k_norm.data);

    for (int h = 0; h < n_head; ++h) {
        float * q = ws.qg.data() + int64_t(h) * head_dim * 2;
        rmsnorm(q, q_norm, head_dim, hp.eps);
        rope_text(q, head_dim, hp.n_rot, hp.rope_base, pos);
    }
    for (int h = 0; h < n_head_kv; ++h) {
        float * k = ws.kfull.data() + int64_t(h) * head_dim;
        rmsnorm(k, k_norm, head_dim, hp.eps);
        rope_text(k, head_dim, hp.n_rot, hp.rope_base, pos);
    }

    AttnCache & cache = st.attn[size_t(st.attn_index[size_t(layer_index)])];
    if (pos >= 0 && pos < st.cfg.ctx) {
        uint16_t * kdst = cache.k.data() + int64_t(pos) * kv_dim;
        uint16_t * vdst = cache.v.data() + int64_t(pos) * kv_dim;
        for (int i = 0; i < kv_dim; ++i) {
            kdst[i] = quant::float_to_half(ws.kfull[size_t(i)]);
            vdst[i] = quant::float_to_half(ws.vfull[size_t(i)]);
        }
        cache.len = pos + 1;
    }
    const int n_past = cache.len;
    const int cache_index = st.attn_index[size_t(layer_index)];

#if defined(LEAF_CUDA)
    if (st.cfg.gpu_attn && cuda::gpu_context() && cuda::gpu_context()->kv_ready()) {
        cuda::gpu_context()->kv_append(cache_index, pos, cache.k.data() + int64_t(pos) * kv_dim,
                                       cache.v.data() + int64_t(pos) * kv_dim, kv_dim);
        if (cuda::gpu_context()->attention_decode(cache_index, ws.qg.data(), n_head, n_past, kv_dim,
                                                  head_dim, head_dim * 2, group, scale,
                                                  ws.attn_ctx.data())) {
            for (int h = 0; h < n_head; ++h) {
                const float * gate = ws.qg.data() + int64_t(h) * head_dim * 2 + head_dim;
                float * out = ws.attn_ctx.data() + int64_t(h) * head_dim;
                for (int d = 0; d < head_dim; ++d) out[d] *= sigmoid(gate[d]);
            }
            matvec(st.pool, layer.wo, ws.attn_ctx.data(), ws.attn_proj.data(), hp.n_embd,
                   hp.attn_out_dim());
            return;
        }
    }
#endif

    st.pool.parallel_for(n_head, [&](int64_t h, int) {
        thread_local std::vector<float> scores;
        scores.resize(size_t(n_past));
        const int kvh = int(h) / group;
        const float * q = ws.qg.data() + h * head_dim * 2;
        const float * gate = q + head_dim;

        const bool fast = os::cpu_features().f16c && os::cpu_features().avx2;
        const uint16_t * kbase = cache.k.data() + int64_t(kvh) * head_dim;
        for (int t = 0; t < n_past; ++t) {
            const uint16_t * k = kbase + int64_t(t) * kv_dim;
            if (fast) {
                scores[size_t(t)] = quant::dot_half_f32_fast(k, q, head_dim) * scale;
            } else {
                float s = 0.0f;
                for (int d = 0; d < head_dim; ++d) s += q[d] * quant::half_to_float(k[d]);
                scores[size_t(t)] = s * scale;
            }
        }

        float mx = -INFINITY;
        for (int t = 0; t < n_past; ++t) mx = std::max(mx, scores[size_t(t)]);
        float sum = 0.0f;
        for (int t = 0; t < n_past; ++t) {
            scores[size_t(t)] = std::exp(scores[size_t(t)] - mx);
            sum += scores[size_t(t)];
        }
        const float inv = 1.0f / sum;

        float * out = ws.attn_ctx.data() + h * head_dim;
        std::fill(out, out + head_dim, 0.0f);
        const uint16_t * vbase = cache.v.data() + int64_t(kvh) * head_dim;
        for (int t = 0; t < n_past; ++t) {
            const float p = scores[size_t(t)] * inv;
            if (p == 0.0f) continue;
            const uint16_t * v = vbase + int64_t(t) * kv_dim;
            if (fast) {
                quant::axpy_half_f32_fast(out, v, p, head_dim);
            } else {
                for (int d = 0; d < head_dim; ++d) out[d] += p * quant::half_to_float(v[d]);
            }
        }
        for (int d = 0; d < head_dim; ++d) {
            out[d] *= sigmoid(gate[d]);
        }
    });

    matvec(st.pool, layer.wo, ws.attn_ctx.data(), ws.attn_proj.data(), hp.n_embd, hp.attn_out_dim());
}

}  // namespace leaf::engine
