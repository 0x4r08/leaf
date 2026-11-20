#include "engine/ops.h"
#include "engine/state.h"
#include "quant/quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace leaf::engine {

void layer_moe(EngineState & st, const format::Layer & layer, int layer_index,
               const float * input, float * output) {
    const format::Hparams & hp = st.model->hparams();
    Workspace & ws = st.ws;
    const int n_expert = hp.n_expert;
    const int n_used = hp.n_expert_used;
    const int n_ff = hp.n_ff_exp;
    const int embd = hp.n_embd;

    matvec(st.pool, layer.router, input, ws.router.data(), n_expert, embd);
    if (st.cfg.trace) trace_buf("ffn_moe_logits", layer_index, ws.router.data(), n_expert);
    softmax_inplace(ws.router.data(), n_expert);

    for (int i = 0; i < n_expert; ++i) {
        ws.top_idx[size_t(i)] = i;
    }
    std::partial_sort(ws.top_idx.begin(), ws.top_idx.begin() + n_used, ws.top_idx.end(),
                      [&](int32_t a, int32_t b) {
                          if (ws.router[size_t(a)] != ws.router[size_t(b)]) {
                              return ws.router[size_t(a)] > ws.router[size_t(b)];
                          }
                          return a < b;
                      });

    float sum = 0.0f;
    for (int i = 0; i < n_used; ++i) {
        ws.top_p[size_t(i)] = ws.router[size_t(ws.top_idx[size_t(i)])];
        sum += ws.top_p[size_t(i)];
    }
    sum = std::max(sum, 6.103515625e-5f);
    for (int i = 0; i < n_used; ++i) {
        ws.top_p[size_t(i)] /= sum;
    }

    // Shared expert with its own sigmoid gate.
    const float shared_gate = sigmoid(quant::dot_row(layer.router_shexp.type, layer.router_shexp.data, input, embd));
    matvec(st.pool, layer.gate_shexp, input, ws.gate_buf.data(), n_ff, embd);
    matvec(st.pool, layer.up_shexp, input, ws.up_buf.data(), n_ff, embd);
    for (int i = 0; i < n_ff; ++i) {
        ws.gate_buf[size_t(i)] = silu(ws.gate_buf[size_t(i)]) * ws.up_buf[size_t(i)];
    }
    matvec(st.pool, layer.down_shexp, ws.gate_buf.data(), ws.shared.data(), embd, n_ff);
    if (st.cfg.trace) {
        trace_buf("ffn_shexp", layer_index, ws.shared.data(), embd);
        std::fprintf(stderr, "shared_expert_gate-%d %.7g\n", layer_index, shared_gate);
    }
    for (int i = 0; i < embd; ++i) {
        ws.shared[size_t(i)] *= shared_gate;
    }

    if (st.cfg.trace) {
        std::fprintf(stderr, "moe-route-%d shared_gate=%.7g", layer_index, shared_gate);
        for (int i = 0; i < n_used; ++i) {
            std::fprintf(stderr, " %d:%.6g", ws.top_idx[size_t(i)], ws.top_p[size_t(i)]);
        }
        std::fprintf(stderr, "\n");
    }

    std::fill(ws.moe.begin(), ws.moe.end(), 0.0f);
    for (int k = 0; k < n_used; ++k) {
        const int32_t e = ws.top_idx[size_t(k)];
        const float p = ws.top_p[size_t(k)];

        matvec(st.pool, layer.gate_exps, input, ws.gate_buf.data(), n_ff, embd, int64_t(e) * n_ff);
        matvec(st.pool, layer.up_exps, input, ws.up_buf.data(), n_ff, embd, int64_t(e) * n_ff);
        for (int i = 0; i < n_ff; ++i) {
            ws.gate_buf[size_t(i)] = silu(ws.gate_buf[size_t(i)]) * ws.up_buf[size_t(i)];
        }
        matvec(st.pool, layer.down_exps, ws.gate_buf.data(), ws.expert_out.data(), embd, n_ff,
               int64_t(e) * embd);
        for (int i = 0; i < embd; ++i) {
            ws.moe[size_t(i)] += p * ws.expert_out[size_t(i)];
        }
    }

    for (int i = 0; i < embd; ++i) {
        output[i] = ws.moe[size_t(i)] + ws.shared[size_t(i)];
    }
    if (st.cfg.trace) trace_buf("shared", layer_index, ws.shared.data(), embd);
}

}  // namespace leaf::engine
