#include "quant/quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "quant/iq_tables.h"

namespace leaf::quant {

namespace {

struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3_K) == 110);

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

struct BlockIq3Xxs {
    uint16_t d;
    uint8_t qs[96];
};
static_assert(sizeof(BlockIq3Xxs) == 98);

inline float fp16(uint16_t h) {
    return half_to_float(h);
}

inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

}  // namespace

float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    const uint32_t exp = (h >> 10) & 0x1F;
    const uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -1;
            uint32_t m = mant;
            do {
                e++;
                m <<= 1;
            } while ((m & 0x400) == 0);
            bits = sign | uint32_t(127 - 15 - e) << 23 | ((m & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t float_to_half(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    const float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;

    uint32_t w;
    std::memcpy(&w, &f, 4);
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) {
        bias = 0x71000000u;
    }

    const uint32_t base_bits = (bias >> 1) + 0x07800000u;
    float basef;
    std::memcpy(&basef, &base_bits, 4);
    basef += base;
    uint32_t bits;
    std::memcpy(&bits, &basef, 4);
    const uint32_t exp_bits = (bits >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return uint16_t((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

void dequantize_row(TensorType type, const void * src, float * dst, int64_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(src);
    switch (type) {
        case TensorType::F32: {
            std::memcpy(dst, p, size_t(n) * 4);
            return;
        }
        case TensorType::F16: {
            const uint16_t * h = reinterpret_cast<const uint16_t *>(p);
            for (int64_t i = 0; i < n; ++i) dst[i] = fp16(h[i]);
            return;
        }
        case TensorType::Q4_0: {
            const auto * b = reinterpret_cast<const BlockQ4_0 *>(p);
            for (int64_t i = 0; i < n / 32; ++i) {
                const float d = fp16(b[i].d);
                for (int j = 0; j < 16; ++j) {
                    dst[i * 32 + j] = float(int(b[i].qs[j] & 0x0F) - 8) * d;
                    dst[i * 32 + j + 16] = float(int(b[i].qs[j] >> 4) - 8) * d;
                }
            }
            return;
        }
        case TensorType::Q8_0: {
            const auto * b = reinterpret_cast<const BlockQ8_0 *>(p);
            for (int64_t i = 0; i < n / 32; ++i) {
                const float d = fp16(b[i].d);
                for (int j = 0; j < 32; ++j) dst[i * 32 + j] = float(b[i].qs[j]) * d;
            }
            return;
        }
        case TensorType::Q3_K: {
            const auto * b = reinterpret_cast<const BlockQ3_K *>(p);
            constexpr uint32_t kmask1 = 0x03030303u;
            constexpr uint32_t kmask2 = 0x0f0f0f0fu;
            for (int64_t i = 0; i < n / 256; ++i) {
                const float d_all = fp16(b[i].d);
                const uint8_t * q = b[i].qs;
                const uint8_t * hm = b[i].hmask;
                uint32_t aux[4] = {};
                std::memcpy(aux, b[i].scales, 12);
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const int8_t * scales = reinterpret_cast<const int8_t *>(aux);
                int is = 0;
                uint8_t m = 1;
                float * y = dst + i * 256;
                for (int nn = 0; nn < 256; nn += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * float(int(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * float(int8_t(((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4)));
                        }
                        dl = d_all * float(int(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * float(int8_t(((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4)));
                        }
                        shift += 2;
                        m = uint8_t(m << 1);
                    }
                    q += 32;
                }
            }
            return;
        }
        case TensorType::Q4_K: {
            const auto * b = reinterpret_cast<const BlockQ4_K *>(p);
            for (int64_t i = 0; i < n / 256; ++i) {
                const float d = fp16(b[i].d);
                const float dmin = fp16(b[i].dmin);
                const uint8_t * q = b[i].qs;
                float * y = dst + i * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, b[i].scales, sc, m);
                    const float d1 = d * sc, m1 = dmin * m;
                    get_scale_min_k4(is + 1, b[i].scales, sc, m);
                    const float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * float(q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * float(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case TensorType::Q5_K: {
            const auto * b = reinterpret_cast<const BlockQ5_K *>(p);
            for (int64_t i = 0; i < n / 256; ++i) {
                const float d = fp16(b[i].d);
                const float dmin = fp16(b[i].dmin);
                const uint8_t * ql = b[i].qs;
                const uint8_t * qh = b[i].qh;
                float * y = dst + i * 256;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is + 0, b[i].scales, sc, m);
                    const float d1 = d * sc, m1 = dmin * m;
                    get_scale_min_k4(is + 1, b[i].scales, sc, m);
                    const float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * float((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * float((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32;
                    is += 2;
                    u1 = uint8_t(u1 << 2);
                    u2 = uint8_t(u2 << 2);
                }
            }
            return;
        }
        case TensorType::Q6_K: {
            const auto * b = reinterpret_cast<const BlockQ6_K *>(p);
            for (int64_t i = 0; i < n / 256; ++i) {
                const float d = fp16(b[i].d);
                const uint8_t * ql = b[i].ql;
                const uint8_t * qh = b[i].qh;
                const int8_t * sc = b[i].scales;
                float * y = dst + i * 256;
                for (int nn = 0; nn < 256; nn += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = int8_t((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = int8_t((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = int8_t((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = int8_t((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l + 0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        case TensorType::IQ3_XXS: {
            const auto * b = reinterpret_cast<const BlockIq3Xxs *>(p);
            for (int64_t i = 0; i < n / 256; ++i) {
                const float d = fp16(b[i].d);
                const uint8_t * qs = b[i].qs;
                const uint8_t * signs_and_scales = qs + 64;
                float * y = dst + i * 256;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux;
                    std::memcpy(&aux, signs_and_scales + 4 * ib32, 4);
                    const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = kIq2xsSigns[(aux >> (7 * l)) & 127];
                        const uint8_t * g1 = reinterpret_cast<const uint8_t *>(kIq3xxsGrid + qs[2 * l + 0]);
                        const uint8_t * g2 = reinterpret_cast<const uint8_t *>(kIq3xxsGrid + qs[2 * l + 1]);
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * float(g1[j]) * ((signs & kIq2xsMask[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db * float(g2[j]) * ((signs & kIq2xsMask[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }
        default:
            std::memset(dst, 0, size_t(n) * sizeof(float));
            return;
    }
}

float dot_row(TensorType type, const void * src, const float * x, int64_t n) {
    if (type == TensorType::F32) {
        const float * w = static_cast<const float *>(src);
        float sum = 0.0f;
        for (int64_t j = 0; j < n; ++j) sum += w[j] * x[j];
        return sum;
    }

    const size_t block_elems = format::tensor_type_block_elems(type);
    const size_t block_bytes = format::tensor_type_block_bytes(type);
    const uint8_t * p = static_cast<const uint8_t *>(src);
    alignas(64) float tmp[256];
    float sum = 0.0f;
    int64_t i = 0;
    while (i < n) {
        const int64_t blocks = std::min<int64_t>(int64_t(256 / block_elems), (n - i + int64_t(block_elems) - 1) / int64_t(block_elems));
        dequantize_row(type, p + (i / int64_t(block_elems)) * int64_t(block_bytes), tmp, blocks * int64_t(block_elems));
        const int64_t m = std::min<int64_t>(n - i, blocks * int64_t(block_elems));
        for (int64_t j = 0; j < m; ++j) sum += tmp[j] * x[i + j];
        i += m;
    }
    return sum;
}

namespace {

inline int nearest_int(float v) {
    // Same round-to-nearest-even bit trick used by the reference quantizer.
    const float magic = 12582912.0f;
    float t = v + magic;
    int i;
    std::memcpy(&i, &t, sizeof(int));
    return (i & 0x007FFFFF) - 0x00400000;
}

void quantize_q8_k_roundtrip(const float * x, float * out, int64_t n) {
    for (int64_t b = 0; b < n / 256; ++b) {
        const float * src = x + b * 256;
        float max = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float ax = std::fabs(src[j]);
            if (ax > amax) {
                amax = ax;
                max = src[j];
            }
        }
        if (amax == 0.0f) {
            std::memset(out + b * 256, 0, 256 * sizeof(float));
            continue;
        }
        const float iscale = -127.0f / max;
        const float d = 1.0f / iscale;
        for (int j = 0; j < 256; ++j) {
            int v = nearest_int(iscale * src[j]);
            v = std::min(127, v);
            out[b * 256 + j] = float(v) * d;
        }
    }
}

void quantize_q8_0_roundtrip(const float * x, float * out, int64_t n) {
    for (int64_t b = 0; b < n / 32; ++b) {
        const float * src = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(src[j]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const float dh = half_to_float(float_to_half(d));
        for (int j = 0; j < 32; ++j) {
            out[b * 32 + j] = std::round(src[j] * id) * dh;
        }
    }
}

}  // namespace

void quantize_activation(TensorType weight_type, const float * x, float * out, int64_t n) {
    switch (weight_type) {
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16:
            std::memcpy(out, x, size_t(n) * sizeof(float));
            return;
        case TensorType::Q4_0:
        case TensorType::Q4_1:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q8_0:
        case TensorType::Q8_1:
            quantize_q8_0_roundtrip(x, out, n);
            return;
        default:
            quantize_q8_k_roundtrip(x, out, n);
            return;
    }
}

void quantize_q8_0(const float * x, int8_t * dst, int64_t n, float * scales) {
    const int64_t blocks = n / 32;
    for (int64_t i = 0; i < blocks; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(x[i * 32 + j]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        scales[i] = d;
        for (int j = 0; j < 32; ++j) {
            dst[i * 32 + j] = int8_t(std::lround(x[i * 32 + j] * id));
        }
    }
}

}  // namespace leaf::quant
