#pragma once

#include <cstdint>
#include <vector>

#include "format/model.h"
#include "os/sched.h"

namespace leaf::engine {

using format::TensorRef;

float dot_f32(const float * a, const float * b, int64_t n);
void rmsnorm(float * x, const float * weight, int64_t n, float eps);
void rmsnorm_gated(float * out, const float * x, const float * z, const float * gamma, int64_t n, float eps);
float softplus(float x);
float silu(float x);
float sigmoid(float x);
void softmax_inplace(float * x, int64_t n);

void rmsnorm_tensor(float * x, const TensorRef & weight, int64_t n, float eps);

// One matrix-vector product. row_offset selects an expert slice in 3D tensors.
void matvec(os::ThreadPool & pool, const TensorRef & w, const float * x, float * y,
            int64_t out_dim, int64_t in_dim, int64_t row_offset = 0);

// Matrix-matrix product for a token batch.
void matmul(os::ThreadPool & pool, const TensorRef & w, const float * x, int64_t tokens,
            float * y, int64_t out_dim, int64_t in_dim, int64_t row_offset = 0);

// Interleaved M-RoPE for text: every stream uses the same position.
void rope_text(float * v, int64_t head_dim, int64_t n_rot, float base, int64_t pos);

}  // namespace leaf::engine
