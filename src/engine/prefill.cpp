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
#include <vector>

namespace leaf::engine {

namespace {

struct Batch {
    int n = 0;
    int embd = 0;
    std::vector<float> x;      // [n][embd]
    std::vector<float> norm;   // [n][embd]
    std::vector<float> ffn;    // [n][embd]
    std::vector<float> qg;     // [n][q_dim]
    std::vector<float> k;      // [n][kv_dim]
    std::vector<float> v;      // [n][kv_dim]
    std::vector<float> ctx;    // [n][out_dim]
    std::vector<float> proj;   // [n][embd]
    std::vector<float> qkv;    // [n][conv_dim]
    std::vector<float> z;      // [n][value_dim]
    std::vector<float> alpha;  // [n][heads]
    std::vector<float> beta;
    std::vector<float> gdn_y;  // [n][value_dim]
    std::vector<float> router; // [n][n_expert]
    std::vector<float> gate;   // [n][ff]
    std::vector<float> up;     // [n][ff]
    std::vector<float> shared; // [n][embd]
    std::vector<float> moe;    // [n][embd]
    std::vector<int32_t> top;  // [n][used]
    std::vector<float> p;      // [n][used]
    std::vector<float> gather;
    std::vector<float> egate;
    std::vector<float> eup;
    std::vector<float> edown;
};

void normalize_rows(Batch & b, const format::Hparams & hp, const format::TensorRef & weight) {
    const int64_t n = b.n;
    std::vector<float> w(size_t(hp.n_embd));
    quant::dequantize_row(weight.type, weight.data, w.data(), hp.n_embd);
    for (int64_t t = 0; t < n; ++t) {
        float * row = b.norm.data() + t * hp.n_embd;
        std::memcpy(row, b.x.data() + t * hp.n_embd, size_t(hp.n_embd) * sizeof(float));
        rmsnorm(row, w.data(), hp.n_embd, hp.eps);
    }
}

void batch_attention(EngineState & st, const format::Layer & layer, int layer_index, Batch & b) {
    const format::Hparams & hp = st.model->hparams();
    const int head_dim = hp.head_dim;
    const int n_head = hp.n_head;
    const int n_head_kv = hp.n_head_kv;
    const int kv_dim = hp.attn_kv_dim();
    const int group = n_head / n_head_kv;
    const int start = st.pos;
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const int64_t T = b.n;

    matmul(st.pool, layer.wq, b.norm.data(), T, b.qg.data(), hp.attn_q_dim(), hp.n_embd);
    matmul(st.pool, layer.wk, b.norm.data(), T, b.k.data(), kv_dim, hp.n_embd);
    matmul(st.pool, layer.wv, b.norm.data(), T, b.v.data(), kv_dim, hp.n_embd);

    const float * q_norm = reinterpret_cast<const float *>(layer.q_norm.data);
    const float * k_norm = reinterpret_cast<const float *>(layer.k_norm.data);
    st.pool.parallel_for(T * n_head, [&](int64_t i, int) {
        const int64_t t = i / n_head;
        const int h = int(i % n_head);
        float * q = b.qg.data() + t * hp.attn_q_dim() + int64_t(h) * head_dim * 2;
        rmsnorm(q, q_norm, head_dim, hp.eps);
        rope_text(q, head_dim, hp.n_rot, hp.rope_base, start + t);
    });
    st.pool.parallel_for(T * n_head_kv, [&](int64_t i, int) {
        const int64_t t = i / n_head_kv;
        const int h = int(i % n_head_kv);
        float * k = b.k.data() + t * kv_dim + int64_t(h) * head_dim;
        rmsnorm(k, k_norm, head_dim, hp.eps);
        rope_text(k, head_dim, hp.n_rot, hp.rope_base, start + t);
    });

    AttnCache & cache = st.attn[size_t(st.attn_index[size_t(layer_index)])];
    for (int64_t t = 0; t < T; ++t) {
        const int pos = start + int(t);
        uint16_t * kdst = cache.k.data() + int64_t(pos) * kv_dim;
        uint16_t * vdst = cache.v.data() + int64_t(pos) * kv_dim;
        for (int i = 0; i < kv_dim; ++i) {
            kdst[i] = quant::float_to_half(b.k[size_t(t) * kv_dim + i]);
            vdst[i] = quant::float_to_half(b.v[size_t(t) * kv_dim + i]);
        }
    }
    const int n_past = start + int(T);
    cache.len = n_past;

#if defined(LEAF_CUDA)
    if (cuda::gpu_context() && cuda::gpu_context()->kv_ready()) {
        cuda::gpu_context()->kv_upload_chunk(st.attn_index[size_t(layer_index)], start, int(T),
                                             cache.k.data() + int64_t(start) * kv_dim,
                                             cache.v.data() + int64_t(start) * kv_dim, kv_dim);
    }
#endif

    st.pool.parallel_for(T * n_head, [&](int64_t i, int) {
        thread_local std::vector<float> scores;
        const int64_t t = i / n_head;
        const int h = int(i % n_head);
        const int kvh = h / group;
        const int pos = start + int(t);
        const int len = pos + 1;
        scores.resize(size_t(len));
        const float * q = b.qg.data() + t * hp.attn_q_dim() + int64_t(h) * head_dim * 2;
        const float * gate = q + head_dim;
        const bool fast = os::cpu_features().f16c && os::cpu_features().avx2;
        const uint16_t * kbase = cache.k.data() + int64_t(kvh) * head_dim;
        for (int u = 0; u < len; ++u) {
            const uint16_t * k = kbase + int64_t(u) * kv_dim;
            if (fast) {
                scores[size_t(u)] = quant::dot_half_f32_fast(k, q, head_dim) * scale;
            } else {
                float s = 0.0f;
                for (int d = 0; d < head_dim; ++d) s += q[d] * quant::half_to_float(k[d]);
                scores[size_t(u)] = s * scale;
            }
        }
        float mx = -INFINITY;
        for (int u = 0; u < len; ++u) mx = std::max(mx, scores[size_t(u)]);
        float sum = 0.0f;
        for (int u = 0; u < len; ++u) {
            scores[size_t(u)] = std::exp(scores[size_t(u)] - mx);
            sum += scores[size_t(u)];
        }
        const float inv = 1.0f / sum;
        float * out = b.ctx.data() + t * hp.attn_out_dim() + int64_t(h) * head_dim;
        std::fill(out, out + head_dim, 0.0f);
        const uint16_t * vbase = cache.v.data() + int64_t(kvh) * head_dim;
        for (int u = 0; u < len; ++u) {
            const float p = scores[size_t(u)] * inv;
            const uint16_t * v = vbase + int64_t(u) * kv_dim;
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

    matmul(st.pool, layer.wo, b.ctx.data(), T, b.proj.data(), hp.n_embd, hp.attn_out_dim());
}

void batch_gdn(EngineState & st, const format::Layer & layer, int layer_index, Batch & b) {
    const format::Hparams & hp = st.model->hparams();
    const int state = hp.ssm_state;
    const int n_v = hp.ssm_dt_rank;
    const int n_k = hp.ssm_group;
    const int key_dim = hp.gdn_key_dim();
    const int conv_dim = hp.gdn_conv_dim();
    const int value_dim = hp.gdn_value_dim();
    const int taps = hp.ssm_conv;
    const int64_t T = b.n;

    matmul(st.pool, layer.wqkv, b.norm.data(), T, b.qkv.data(), conv_dim, hp.n_embd);
    matmul(st.pool, layer.wgate, b.norm.data(), T, b.z.data(), value_dim, hp.n_embd);
    matmul(st.pool, layer.ssm_alpha, b.norm.data(), T, b.alpha.data(), n_v, hp.n_embd);
    matmul(st.pool, layer.ssm_beta, b.norm.data(), T, b.beta.data(), n_v, hp.n_embd);

    GdnState & gs = st.gdn[size_t(st.gdn_index[size_t(layer_index)])];
    const float * conv_w = reinterpret_cast<const float *>(layer.conv1d.data);
    const float * dt = reinterpret_cast<const float *>(layer.ssm_dt.data);
    const float * ssm_a = reinterpret_cast<const float *>(layer.ssm_a.data);
    const float * gamma = reinterpret_cast<const float *>(layer.ssm_norm.data);
    const int hist_n = taps - 1;

    for (int64_t t = 0; t < T; ++t) {
        float * qkv = b.qkv.data() + t * conv_dim;
        st.pool.parallel_for((conv_dim + 255) / 256, [&](int64_t block, int) {
            const int64_t begin = block * 256;
            const int64_t end = std::min<int64_t>(conv_dim, begin + 256);
            for (int64_t c = begin; c < end; ++c) {
                float * h = gs.hist.data() + c * hist_n;
                const float sum = h[0] * conv_w[c * taps + 0] +
                                  h[1] * conv_w[c * taps + 1] +
                                  h[2] * conv_w[c * taps + 2] +
                                  qkv[c] * conv_w[c * taps + 3];
                h[0] = h[1];
                h[1] = h[2];
                h[2] = qkv[c];
                qkv[c] = silu(sum);
            }
        });
        st.pool.parallel_for(2 * n_k, [&](int64_t head, int) {
            const bool is_k = head >= n_k;
            const int64_t hh = is_k ? head - n_k : head;
            const int64_t base = (is_k ? key_dim : 0) + hh * state;
            float sum = 0.0f;
            for (int i = 0; i < state; ++i) sum += qkv[base + i] * qkv[base + i];
            const float scale = 1.0f / std::sqrt(sum + hp.eps);
            for (int i = 0; i < state; ++i) qkv[base + i] *= scale;
        });

        const float * alpha = b.alpha.data() + t * n_v;
        const float * beta = b.beta.data() + t * n_v;
        const float * z = b.z.data() + t * value_dim;
        float * y = b.gdn_y.data() + t * value_dim;
        st.pool.parallel_for(n_v, [&](int64_t hv, int) {
            float sk[128], sq[128], kv[128], delta[128], o[128];
            const int qh = int(hv) % n_k;
            const float * q = qkv + int64_t(qh) * state;
            const float * k = qkv + key_dim + int64_t(qh) * state;
            const float * v = qkv + 2 * key_dim + hv * state;
            const float g = std::exp(softplus(alpha[hv] + dt[hv]) * ssm_a[hv]);
            const float bt = sigmoid(beta[hv]);
            float * s = gs.s.data() + hv * state * state;
            for (int i = 0; i < state; ++i) {
                sk[i] = k[i];
                sq[i] = q[i];
                kv[i] = 0.0f;
            }
            for (int row = 0; row < state; ++row) {
                const float kr = sk[row];
                float * srow = s + int64_t(row) * state;
                for (int col = 0; col < state; ++col) kv[col] += srow[col] * kr;
            }
            for (int col = 0; col < state; ++col) {
                delta[col] = (v[col] - g * kv[col]) * bt;
                o[col] = 0.0f;
            }
            for (int row = 0; row < state; ++row) {
                const float qr = sq[row];
                const float kr = sk[row];
                float * srow = s + int64_t(row) * state;
                for (int col = 0; col < state; ++col) {
                    const float sv = g * srow[col] + kr * delta[col];
                    srow[col] = sv;
                    o[col] += sv * qr;
                }
            }
            const float inv = 1.0f / std::sqrt(float(state));
            float ss = 0.0f;
            for (int col = 0; col < state; ++col) {
                o[col] *= inv;
                ss += o[col] * o[col];
            }
            const float scale = 1.0f / std::sqrt(ss / float(state) + hp.eps);
            for (int col = 0; col < state; ++col) {
                y[hv * state + col] = o[col] * scale * gamma[col] * silu(z[hv * state + col]);
            }
        });
    }

    matmul(st.pool, layer.ssm_out, b.gdn_y.data(), T, b.proj.data(), hp.n_embd, value_dim);
}

void batch_moe(EngineState & st, const format::Layer & layer, int layer_index, Batch & b) {
    const format::Hparams & hp = st.model->hparams();
    const int embd = hp.n_embd;
    const int n_expert = hp.n_expert;
    const int n_used = hp.n_expert_used;
    const int n_ff = hp.n_ff_exp;
    const int64_t T = b.n;

    matmul(st.pool, layer.router, b.norm.data(), T, b.router.data(), n_expert, embd);

    st.pool.parallel_for(T, [&](int64_t t, int) {
        float * r = b.router.data() + t * n_expert;
        softmax_inplace(r, n_expert);
        int32_t top[64];
        for (int i = 0; i < n_used; ++i) top[i] = -1;
        for (int i = 0; i < n_expert; ++i) {
            const float v = r[i];
            int j = n_used - 1;
            while (j > 0 && (top[j - 1] < 0 || r[top[j - 1]] < v)) {
                top[j] = top[j - 1];
                --j;
            }
            if (top[j] < 0 || r[top[j]] < v) {
                top[j] = i;
            }
        }
        float * p = b.p.data() + t * n_used;
        float sum = 0.0f;
        for (int i = 0; i < n_used; ++i) {
            b.top[size_t(t) * n_used + i] = top[i];
            p[i] = r[top[i]];
            sum += p[i];
        }
        sum = std::max(sum, 6.103515625e-5f);
        for (int i = 0; i < n_used; ++i) p[i] /= sum;
    });

    // Shared expert.
    matmul(st.pool, layer.gate_shexp, b.norm.data(), T, b.gate.data(), hp.n_ff_shexp, embd);
    matmul(st.pool, layer.up_shexp, b.norm.data(), T, b.up.data(), hp.n_ff_shexp, embd);
    for (int64_t i = 0; i < T * hp.n_ff_shexp; ++i) {
        b.gate[size_t(i)] = silu(b.gate[size_t(i)]) * b.up[size_t(i)];
    }
    matmul(st.pool, layer.down_shexp, b.gate.data(), T, b.shared.data(), embd, hp.n_ff_shexp);
    st.pool.parallel_for(T, [&](int64_t t, int) {
        const float g = sigmoid(quant::dot_row(layer.router_shexp.type, layer.router_shexp.data,
                                               b.norm.data() + t * embd, embd));
        for (int i = 0; i < embd; ++i) b.shared[size_t(t) * embd + i] *= g;
    });

    // Routed experts, grouped by expert so each weight row is read once.
    std::vector<std::vector<int32_t>> members;
    std::vector<std::vector<float>> probs;
    members.resize(size_t(n_expert));
    probs.resize(size_t(n_expert));
    for (int64_t t = 0; t < T; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int e = b.top[size_t(t) * n_used + k];
            members[size_t(e)].push_back(int32_t(t));
            probs[size_t(e)].push_back(b.p[size_t(t) * n_used + k]);
        }
    }

    const size_t gate_row_bytes = format::tensor_type_row_bytes(layer.gate_exps.type, embd);
    const size_t down_row_bytes = format::tensor_type_row_bytes(layer.down_exps.type, hp.n_ff_exp);
    const size_t gate_expert_bytes = size_t(hp.n_ff_exp) * gate_row_bytes;
    const size_t down_expert_bytes = size_t(embd) * down_row_bytes;

    bool gpu_moe = false;
#if defined(LEAF_CUDA)
    gpu_moe = cuda::gpu_context() && cuda::gpu_context()->moe_ready();
#endif

    for (int e = 0; e < n_expert; ++e) {
        const auto & rows = members[size_t(e)];
        const int64_t ne = int64_t(rows.size());
        if (ne == 0) continue;
        b.gather.resize(size_t(ne) * embd);
        b.egate.resize(size_t(ne) * hp.n_ff_exp);
        b.eup.resize(size_t(ne) * hp.n_ff_exp);
        b.edown.resize(size_t(ne) * embd);
        for (int64_t i = 0; i < ne; ++i) {
            std::memcpy(b.gather.data() + i * embd, b.norm.data() + int64_t(rows[size_t(i)]) * embd,
                        size_t(embd) * sizeof(float));
        }

        TensorRef gate_ref = layer.gate_exps;
        TensorRef up_ref = layer.up_exps;
        TensorRef down_ref = layer.down_exps;
        int64_t row_off_gate = int64_t(e) * hp.n_ff_exp;
        int64_t row_off_down = int64_t(e) * embd;
        const uint8_t * gsrc = layer.gate_exps.data + int64_t(e) * int64_t(gate_expert_bytes);
        const uint8_t * usrc = layer.up_exps.data + int64_t(e) * int64_t(gate_expert_bytes);
        const uint8_t * dsrc = layer.down_exps.data + int64_t(e) * int64_t(down_expert_bytes);
        if (st.experts.enabled()) {
            const auto entry = st.experts.get(layer_index, e, gsrc, gate_expert_bytes,
                                              usrc, gate_expert_bytes, dsrc, down_expert_bytes);
            gate_ref.data = entry.gate;
            up_ref.data = entry.up;
            down_ref.data = entry.down;
            row_off_gate = 0;
            row_off_down = 0;
        }

#if defined(LEAF_CUDA)
        if (gpu_moe && cuda::gpu_context()->moe_run(int(layer.gate_exps.type), layer_index, e, gsrc, usrc, dsrc,
                                                    b.gather.data(), int(ne), b.edown.data())) {
            for (int64_t i = 0; i < ne; ++i) {
                const int32_t t = rows[size_t(i)];
                const float p = probs[size_t(e)][size_t(i)];
                float * dst = b.moe.data() + int64_t(t) * embd;
                const float * src = b.edown.data() + i * embd;
                for (int j = 0; j < embd; ++j) dst[j] += p * src[j];
            }
            continue;
        }
#endif

        matmul(st.pool, gate_ref, b.gather.data(), ne, b.egate.data(), hp.n_ff_exp, embd, row_off_gate);
        matmul(st.pool, up_ref, b.gather.data(), ne, b.eup.data(), hp.n_ff_exp, embd, row_off_gate);
        for (int64_t i = 0; i < ne * hp.n_ff_exp; ++i) {
            b.egate[size_t(i)] = silu(b.egate[size_t(i)]) * b.eup[size_t(i)];
        }
        matmul(st.pool, down_ref, b.egate.data(), ne, b.edown.data(), embd, hp.n_ff_exp, row_off_down);
        for (int64_t i = 0; i < ne; ++i) {
            const int32_t t = rows[size_t(i)];
            const float p = probs[size_t(e)][size_t(i)];
            float * dst = b.moe.data() + int64_t(t) * embd;
            const float * src = b.edown.data() + i * embd;
            for (int j = 0; j < embd; ++j) dst[j] += p * src[j];
        }
    }

    for (int64_t i = 0; i < T * embd; ++i) {
        b.moe[size_t(i)] += b.shared[size_t(i)];
    }
}

}  // namespace

void prefill_trunk(EngineState & st, const int32_t * tokens, int count, float * last_norm) {
    const format::Model & model = *st.model;
    const auto & hp = model.hparams();
    Batch b;
    b.n = count;
    b.embd = hp.n_embd;
    const int64_t T = count;

    b.x.assign(size_t(T) * hp.n_embd, 0.0f);
    b.norm.assign(size_t(T) * hp.n_embd, 0.0f);
    b.qg.assign(size_t(T) * hp.attn_q_dim(), 0.0f);
    b.k.assign(size_t(T) * hp.attn_kv_dim(), 0.0f);
    b.v.assign(size_t(T) * hp.attn_kv_dim(), 0.0f);
    b.ctx.assign(size_t(T) * hp.attn_out_dim(), 0.0f);
    b.proj.assign(size_t(T) * hp.n_embd, 0.0f);
    b.qkv.assign(size_t(T) * hp.gdn_conv_dim(), 0.0f);
    b.z.assign(size_t(T) * hp.gdn_value_dim(), 0.0f);
    b.alpha.assign(size_t(T) * hp.ssm_dt_rank, 0.0f);
    b.beta.assign(size_t(T) * hp.ssm_dt_rank, 0.0f);
    b.gdn_y.assign(size_t(T) * hp.gdn_value_dim(), 0.0f);
    b.router.assign(size_t(T) * hp.n_expert, 0.0f);
    b.gate.assign(size_t(T) * hp.n_ff_shexp, 0.0f);
    b.up.assign(size_t(T) * hp.n_ff_shexp, 0.0f);
    b.shared.assign(size_t(T) * hp.n_embd, 0.0f);
    b.moe.assign(size_t(T) * hp.n_embd, 0.0f);
    b.top.assign(size_t(T) * hp.n_expert_used, 0);
    b.p.assign(size_t(T) * hp.n_expert_used, 0.0f);

    st.pool.parallel_for(T, [&](int64_t t, int) {
        quant::dequantize_row(model.token_embd().type, model.token_embd().row(uint64_t(tokens[t])),
                              b.x.data() + t * hp.n_embd, hp.n_embd);
    });

    for (int li = 0; li < hp.n_layer_trunk; ++li) {
        const format::Layer & layer = model.layers()[size_t(li)];
        normalize_rows(b, hp, layer.attn_norm);
        if (layer.full_attn) {
            batch_attention(st, layer, li, b);
        } else {
            batch_gdn(st, layer, li, b);
        }
        for (int64_t i = 0; i < T * hp.n_embd; ++i) b.x[size_t(i)] += b.proj[size_t(i)];

        normalize_rows(b, hp, layer.post_attn_norm);
        std::fill(b.moe.begin(), b.moe.end(), 0.0f);
        batch_moe(st, layer, li, b);
        for (int64_t i = 0; i < T * hp.n_embd; ++i) b.x[size_t(i)] += b.moe[size_t(i)];
    }

    std::memcpy(last_norm, b.x.data() + (T - 1) * hp.n_embd, size_t(hp.n_embd) * sizeof(float));
    st.pos += count;
}

}  // namespace leaf::engine
