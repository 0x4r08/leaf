#include "quant/quant.h"

#include <immintrin.h>

namespace leaf::quant {

bool fast_half_enabled() {
    return true;
}

float dot_half_f32_fast(const uint16_t * a, const float * b, int64_t n) {
    // Keep the scalar accumulation order so the result is bit-identical to the
    // portable path; only the half-to-float conversion is vectorized.
    float sum = 0.0f;
    alignas(32) float tmp[8];
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i));
        _mm256_store_ps(tmp, _mm256_cvtph_ps(h));
        for (int j = 0; j < 8; ++j) {
            sum += tmp[j] * b[i + j];
        }
    }
    for (; i < n; ++i) {
        sum += half_to_float(a[i]) * b[i];
    }
    return sum;
}

void axpy_half_f32_fast(float * out, const uint16_t * v, float scale, int64_t n) {
    const __m256 s = _mm256_set1_ps(scale);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(v + i));
        const __m256 f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_mul_ps(s, f), _mm256_loadu_ps(out + i)));
    }
    for (; i < n; ++i) {
        out[i] += scale * half_to_float(v[i]);
    }
}

}  // namespace leaf::quant
