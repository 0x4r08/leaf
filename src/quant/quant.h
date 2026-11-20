#pragma once

#include <cstdint>

#include "format/gguf.h"

namespace leaf::quant {

using format::TensorType;

float half_to_float(uint16_t h);
uint16_t float_to_half(float f);

// Half-precision KV helpers. The fast variants are compiled with F16C and are
// only selected after a runtime CPU check.
bool fast_half_enabled();
float dot_half_f32_fast(const uint16_t * a, const float * b, int64_t n);
void axpy_half_f32_fast(float * out, const uint16_t * v, float scale, int64_t n);

// Decode one row of quantized values into contiguous fp32.
void dequantize_row(TensorType type, const void * src, float * dst, int64_t n);

// Dot product of one quantized row against fp32 activations.
float dot_row(TensorType type, const void * src, const float * x, int64_t n);

// Quantize fp32 activations to the 32-value q8_0 block layout.
void quantize_q8_0(const float * x, int8_t * dst, int64_t n, float * scales);

// Quantize activations the way the weight type expects, then decode them back
// to fp32 so a dequantized row dot sees the same values an integer kernel would.
void quantize_activation(TensorType weight_type, const float * x, float * out, int64_t n);

// Integer activation path: quantize once per matmul, then dot each weight row.
size_t activation_bytes(TensorType weight_type, int64_t n);
void quantize_activation_blocks(TensorType weight_type, const float * x, void * out, int64_t n);
float dot_quant(TensorType weight_type, const void * weight_row, const void * act, int64_t n);

}  // namespace leaf::quant
