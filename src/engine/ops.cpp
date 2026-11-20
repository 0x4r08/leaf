#include "engine/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "quant/quant.h"

#if defined(LEAF_CUDA)
#include "cuda/cuda_ctx.h"
#endif

namespace leaf::engine {

float dot_f32(const float * a, const float * b, int64_t n) {
    float s = 0.0f;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s += a[i + 0] * b[i + 0];
        s += a[i + 1] * b[i + 1];
        s += a[i + 2] * b[i + 2];
        s += a[i + 3] * b[i + 3];
        s += a[i + 4] * b[i + 4];
        s += a[i + 5] * b[i + 5];
        s += a[i + 6] * b[i + 6];
        s += a[i + 7] * b[i + 7];
    }
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

void rmsnorm(float * x, const float * weight, int64_t n, float eps) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        sum += x[i] * x[i];
    }
    const float scale = 1.0f / std::sqrt(sum / float(n) + eps);
    if (weight) {
        for (int64_t i = 0; i < n; ++i) {
            x[i] = x[i] * scale * weight[i];
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            x[i] *= scale;
        }
    }
}

void rmsnorm_tensor(float * x, const TensorRef & weight, int64_t n, float eps) {
    if (weight.type == format::TensorType::F32) {
        rmsnorm(x, reinterpret_cast<const float *>(weight.data), n, eps);
        return;
    }
    thread_local std::vector<float> buf;
    buf.resize(size_t(n));
    quant::dequantize_row(weight.type, weight.data, buf.data(), n);
    rmsnorm(x, buf.data(), n, eps);
}

void rmsnorm_gated(float * out, const float * x, const float * z, const float * gamma, int64_t n, float eps) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        sum += x[i] * x[i];
    }
    const float scale = 1.0f / std::sqrt(sum / float(n) + eps);
    for (int64_t i = 0; i < n; ++i) {
        out[i] = x[i] * scale * gamma[i] * sigmoid(z[i]);
    }
}

float softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void softmax_inplace(float * x, int64_t n) {
    float mx = -INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        mx = std::max(mx, x[i]);
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    const float inv = 1.0f / sum;
    for (int64_t i = 0; i < n; ++i) {
        x[i] *= inv;
    }
}

namespace {

constexpr int64_t kRowGrain = 4;

}  // namespace

void matvec(os::ThreadPool & pool, const TensorRef & w, const float * x, float * y,
            int64_t out_dim, int64_t in_dim, int64_t row_offset) {
#if defined(LEAF_CUDA)
    if (w.device && row_offset == 0 && cuda::gpu_context() && cuda::gpu_context()->ready() &&
        cuda::gpu_context()->decode_enabled()) {
        if (cuda::gpu_context()->gemv_f16(w.device, x, y, int(out_dim), int(in_dim))) {
            return;
        }
    }
#endif
    thread_local std::vector<uint8_t> act_storage;
    act_storage.resize(quant::activation_bytes(w.type, in_dim));
    quant::quantize_activation_blocks(w.type, x, act_storage.data(), in_dim);
    const uint8_t * act = act_storage.data();

    const int64_t blocks = (out_dim + kRowGrain - 1) / kRowGrain;
    pool.parallel_for(blocks, [&](int64_t bi, int) {
        const int64_t begin = bi * kRowGrain;
        const int64_t end = std::min(out_dim, begin + kRowGrain);
        for (int64_t r = begin; r < end; ++r) {
            y[r] = quant::dot_quant(w.type, w.row(uint64_t(row_offset + r)), act, in_dim);
        }
    });
}

void matmul(os::ThreadPool & pool, const TensorRef & w, const float * x, int64_t tokens,
            float * y, int64_t out_dim, int64_t in_dim, int64_t row_offset) {
#if defined(LEAF_CUDA)
    if (w.device && row_offset == 0 && cuda::gpu_context() && cuda::gpu_context()->ready()) {
        if (cuda::gpu_context()->matmul_f16(w.device, x, y, int(tokens), int(out_dim), int(in_dim))) {
            return;
        }
    }
#endif
    const size_t act_bytes = quant::activation_bytes(w.type, in_dim);
    thread_local std::vector<uint8_t> act_storage;
    act_storage.resize(size_t(tokens) * act_bytes);
    for (int64_t t = 0; t < tokens; ++t) {
        quant::quantize_activation_blocks(w.type, x + t * in_dim, act_storage.data() + size_t(t) * act_bytes, in_dim);
    }
    const uint8_t * act = act_storage.data();

    const int64_t blocks = (out_dim + kRowGrain - 1) / kRowGrain;
    pool.parallel_for(blocks, [&](int64_t bi, int) {
        const int64_t begin = bi * kRowGrain;
        const int64_t end = std::min(out_dim, begin + kRowGrain);
        for (int64_t r = begin; r < end; ++r) {
            const uint8_t * row = w.row(uint64_t(row_offset + r));
            for (int64_t t = 0; t < tokens; ++t) {
                y[t * out_dim + r] = quant::dot_quant(w.type, row, act + size_t(t) * act_bytes, in_dim);
            }
        }
    });
}

void rope_text(float * v, int64_t head_dim, int64_t n_rot, float base, int64_t pos) {
    (void)head_dim;
    const int64_t half = n_rot / 2;
    const double base_d = double(base);
    for (int64_t i = 0; i < half; ++i) {
        const float theta = float(double(pos) * std::pow(base_d, -2.0 * double(i) / double(n_rot)));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = v[i];
        const float x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

}  // namespace leaf::engine
