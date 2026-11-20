#include "engine/ops.h"
#include "engine/state.h"
#include "quant/quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace leaf::engine {

void layer_gdn(EngineState & st, const format::Layer & layer, int layer_index) {
    const format::Hparams & hp = st.model->hparams();
    Workspace & ws = st.ws;
    const int state = hp.ssm_state;
    const int n_v = hp.ssm_dt_rank;
    const int n_k = hp.ssm_group;
    const int key_dim = hp.gdn_key_dim();
    const int conv_dim = hp.gdn_conv_dim();
    const int value_dim = hp.gdn_value_dim();
    const int taps = hp.ssm_conv;

    GdnState & gs = st.gdn[size_t(st.gdn_index[size_t(layer_index)])];
    const float * conv_w = reinterpret_cast<const float *>(layer.conv1d.data);
    const float * dt = reinterpret_cast<const float *>(layer.ssm_dt.data);
    const float * ssm_a = reinterpret_cast<const float *>(layer.ssm_a.data);
    const float * gamma = reinterpret_cast<const float *>(layer.ssm_norm.data);
    const int hist_n = taps - 1;

    matvec(st.pool, layer.wqkv, ws.h.data(), ws.qkv.data(), conv_dim, hp.n_embd);
    matvec(st.pool, layer.wgate, ws.h.data(), ws.z.data(), value_dim, hp.n_embd);
    matvec(st.pool, layer.ssm_alpha, ws.h.data(), ws.alpha.data(), n_v, hp.n_embd);
    matvec(st.pool, layer.ssm_beta, ws.h.data(), ws.beta.data(), n_v, hp.n_embd);
    if (st.cfg.trace) trace_buf("linear_attn_qkv_mixed", layer_index, ws.qkv.data(), conv_dim);

    for (int i = 0; i < n_v; ++i) {
        ws.gate[size_t(i)] = softplus(ws.alpha[size_t(i)] + dt[i]) * ssm_a[i];
        ws.beta_sig[size_t(i)] = sigmoid(ws.beta[size_t(i)]);
    }
    if (st.cfg.trace) {
        trace_buf("gate", layer_index, ws.gate.data(), n_v);
        trace_buf("beta_sigmoid", layer_index, ws.beta_sig.data(), n_v);
        trace_buf("z", layer_index, ws.z.data(), value_dim);
        trace_buf("ssm_norm_gamma", layer_index, gamma, state);
    }

    // Depthwise 4-tap convolution, SiLU, then L2 normalization of q and k.
    st.pool.parallel_for((conv_dim + 255) / 256, [&](int64_t block, int) {
        const int64_t begin = block * 256;
        const int64_t end = std::min<int64_t>(conv_dim, begin + 256);
        for (int64_t c = begin; c < end; ++c) {
            float * h = gs.hist.data() + c * hist_n;
            float sum = h[0] * conv_w[c * taps + 0] +
                        h[1] * conv_w[c * taps + 1] +
                        h[2] * conv_w[c * taps + 2] +
                        ws.qkv[size_t(c)] * conv_w[c * taps + 3];
            h[0] = h[1];
            h[1] = h[2];
            h[2] = ws.qkv[size_t(c)];
            ws.conv[size_t(c)] = silu(sum);
        }
    });

    if (st.cfg.trace) trace_buf("conv_output_silu", layer_index, ws.conv.data(), conv_dim);

    const float norm_eps = hp.eps;
    st.pool.parallel_for(2 * n_k, [&](int64_t head, int) {
        const bool is_k = head >= n_k;
        const int64_t hh = is_k ? head - n_k : head;
        const int64_t base = (is_k ? key_dim : 0) + hh * state;
        float sum = 0.0f;
        for (int i = 0; i < state; ++i) {
            const float v = ws.conv[size_t(base + i)];
            sum += v * v;
        }
        const float scale = 1.0f / std::sqrt(sum + norm_eps);
        for (int i = 0; i < state; ++i) {
            ws.conv[size_t(base + i)] *= scale;
        }
    });

    st.pool.parallel_for(n_v, [&](int64_t hv, int) {
        float sk[128];
        float sq[128];
        float kv[128];
        float delta[128];
        float o[128];
        const int qh = int(hv) % n_k;
        const float * q = ws.conv.data() + int64_t(qh) * state;
        const float * k = ws.conv.data() + key_dim + int64_t(qh) * state;
        const float * v = ws.conv.data() + 2 * key_dim + hv * state;

        const float g = std::exp(ws.gate[size_t(hv)]);
        const float b = ws.beta_sig[size_t(hv)];

        float * s = gs.s.data() + hv * state * state;
        for (int i = 0; i < state; ++i) {
            sk[i] = k[i];
            sq[i] = q[i];
            kv[i] = 0.0f;
        }
        for (int row = 0; row < state; ++row) {
            const float kr = sk[row];
            float * srow = s + int64_t(row) * state;
            for (int col = 0; col < state; ++col) {
                kv[col] += srow[col] * kr;
            }
        }
        for (int col = 0; col < state; ++col) {
            delta[col] = (v[col] - g * kv[col]) * b;
            o[col] = 0.0f;
        }
        for (int row = 0; row < state; ++row) {
            const float qr = sq[row];
            float * srow = s + int64_t(row) * state;
            const float kr = sk[row];
            for (int col = 0; col < state; ++col) {
                const float sv = g * srow[col] + kr * delta[col];
                srow[col] = sv;
                o[col] += sv * qr;
            }
        }

        const float inv = 1.0f / std::sqrt(float(state));
        float ss = 0.0f;
        float * raw = ws.gdn_raw.data() + hv * state;
        for (int col = 0; col < state; ++col) {
            o[col] *= inv;
            raw[col] = o[col];
            ss += o[col] * o[col];
        }
        const float scale = 1.0f / std::sqrt(ss / float(state) + norm_eps);
        float * y = ws.gdn_y.data() + hv * state;
        const float * z = ws.z.data() + hv * state;
        for (int col = 0; col < state; ++col) {
            y[col] = o[col] * scale * gamma[col] * silu(z[col]);
        }
    });

    if (st.cfg.trace) {
        trace_buf("attn_output", layer_index, ws.gdn_raw.data(), value_dim);
        trace_buf("gdn_y", layer_index, ws.gdn_y.data(), value_dim);
    }
    matvec(st.pool, layer.ssm_out, ws.gdn_y.data(), ws.attn_proj.data(), hp.n_embd, value_dim);
}

}  // namespace leaf::engine
