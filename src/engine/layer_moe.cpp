#include "engine/ops.h"
#include "engine/state.h"
#include "quant/quant.h"

#if defined(LEAF_CUDA)
#include "cuda/cuda_ctx.h"
#endif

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

    const size_t gate_row_bytes = format::tensor_type_row_bytes(layer.gate_exps.type, hp.n_embd);
    const size_t down_row_bytes = format::tensor_type_row_bytes(layer.down_exps.type, hp.n_ff_exp);
    const size_t gate_expert_bytes = size_t(n_ff) * gate_row_bytes;
    const size_t down_expert_bytes = size_t(embd) * down_row_bytes;

    std::fill(ws.moe.begin(), ws.moe.end(), 0.0f);
    for (int k = 0; k < n_used; ++k) {
        const int32_t e = ws.top_idx[size_t(k)];
        const float p = ws.top_p[size_t(k)];

        TensorRef gate_ref = layer.gate_exps;
        TensorRef up_ref = layer.up_exps;
        TensorRef down_ref = layer.down_exps;
        int64_t row_off_gate = int64_t(e) * n_ff;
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
        if (cuda::gpu_context() && cuda::gpu_context()->moe_ready()) {
            if (cuda::gpu_context()->moe_run(int(layer.gate_exps.type), layer_index, e, gsrc, usrc, dsrc,
                                             input, 1, ws.expert_out.data())) {
                for (int i = 0; i < embd; ++i) {
                    ws.moe[size_t(i)] += p * ws.expert_out[size_t(i)];
                }
                continue;
            }
        }
#endif

        matvec(st.pool, gate_ref, input, ws.gate_buf.data(), n_ff, embd, row_off_gate);
        matvec(st.pool, up_ref, input, ws.up_buf.data(), n_ff, embd, row_off_gate);
        for (int i = 0; i < n_ff; ++i) {
            ws.gate_buf[size_t(i)] = silu(ws.gate_buf[size_t(i)]) * ws.up_buf[size_t(i)];
        }
        matvec(st.pool, down_ref, ws.gate_buf.data(), ws.expert_out.data(), embd, n_ff, row_off_down);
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
