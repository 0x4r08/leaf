#pragma once

#include <cstdint>

#include "format/gguf.h"

namespace leaf::quant {

using format::TensorType;

float half_to_float(uint16_t h);
uint16_t float_to_half(float f);

// Decode one row of quantized values into contiguous fp32.
void dequantize_row(TensorType type, const void * src, float * dst, int64_t n);

// Dot product of one quantized row against fp32 activations.
float dot_row(TensorType type, const void * src, const float * x, int64_t n);

// Quantize fp32 activations to the 32-value q8_0 block layout.
void quantize_q8_0(const float * x, int8_t * dst, int64_t n, float * scales);

}  // namespace leaf::quant
