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

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct ActQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(ActQ8_0) == 34);

struct ActQ8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(ActQ8_K) == 292);

struct BlockQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};

struct BlockIq3Xxs {
    uint16_t d;
    uint8_t qs[96];
};

inline float fp16(uint16_t h) {
    return half_to_float(h);
}

inline int nearest_int(float v) {
    const float magic = 12582912.0f;
    float t = v + magic;
    int i;
    std::memcpy(&i, &t, sizeof(int));
    return (i & 0x007FFFFF) - 0x00400000;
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

void unpack_q3_scales(const uint8_t scales[12], int8_t out[16]) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4] = {};
    std::memcpy(aux, scales, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    std::memcpy(out, aux, 16);
}

float dot_q4_0_q8_0(const uint8_t * wp, const ActQ8_0 * ap, int64_t n) {
    const auto * w = reinterpret_cast<const BlockQ4_0 *>(wp);
    float sum = 0.0f;
    for (int64_t b = 0; b < n / 32; ++b) {
        int idot = 0;
        for (int j = 0; j < 16; ++j) {
            idot += (int(w[b].qs[j] & 0xF) - 8) * int(ap[b].qs[j]);
            idot += (int(w[b].qs[j] >> 4) - 8) * int(ap[b].qs[j + 16]);
        }
        sum += fp16(w[b].d) * fp16(ap[b].d) * float(idot);
    }
    return sum;
}

float dot_q8_0_q8_0(const uint8_t * wp, const ActQ8_0 * ap, int64_t n) {
    const auto * w = reinterpret_cast<const BlockQ8_0 *>(wp);
    float sum = 0.0f;
    for (int64_t b = 0; b < n / 32; ++b) {
        int idot = 0;
        for (int j = 0; j < 32; ++j) {
            idot += int(w[b].qs[j]) * int(ap[b].qs[j]);
        }
        sum += fp16(w[b].d) * fp16(ap[b].d) * float(idot);
    }
    return sum;
}

float dot_q3_K_q8_K(const uint8_t * wp, const ActQ8_K * ap, int64_t n) {
    const auto * w = reinterpret_cast<const BlockQ3_K *>(wp);
    float sum = 0.0f;
    for (int64_t b = 0; b < n / 256; ++b) {
        const float d_all = fp16(w[b].d);
        int8_t scales[16];
        unpack_q3_scales(w[b].scales, scales);
        const uint8_t * q = w[b].qs;
        const uint8_t * hm = w[b].hmask;
        const int8_t * x = ap[b].qs;
        uint8_t m = 1;
        int is = 0;
        float block_sum = 0.0f;
        for (int half = 0; half < 2; ++half) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                int idot = 0;
                for (int l = 0; l < 16; ++l) {
                    const int qv = int((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
                    idot += qv * int(x[half * 128 + j * 32 + l]);
                }
                block_sum += d_all * float(int(scales[is++]) - 32) * float(idot);

                idot = 0;
                for (int l = 0; l < 16; ++l) {
                    const int qv = int((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
                    idot += qv * int(x[half * 128 + j * 32 + 16 + l]);
                }
                block_sum += d_all * float(int(scales[is++]) - 32) * float(idot);
                shift += 2;
                m = uint8_t(m << 1);
            }
            q += 32;
        }
        sum += block_sum * ap[b].d;
    }
    return sum;
}

float dot_q4_K_q8_K(const uint8_t * wp, const ActQ8_K * ap, int64_t n) {
    const auto * w = reinterpret_cast<const BlockQ4_K *>(wp);
    float sum = 0.0f;
    for (int64_t b = 0; b < n / 256; ++b) {
        const float d = fp16(w[b].d);
        const float dmin = fp16(w[b].dmin);
        const uint8_t * q = w[b].qs;
        const int8_t * x = ap[b].qs;
        int is = 0;
        float block_sum = 0.0f;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, w[b].scales, sc, m);
            int idot = 0, xsum = 0;
            for (int l = 0; l < 32; ++l) {
                idot += int(q[l] & 0xF) * int(x[j + l]);
                xsum += int(x[j + l]);
            }
            block_sum += d * float(sc) * float(idot) - dmin * float(m) * float(xsum);

            get_scale_min_k4(is + 1, w[b].scales, sc, m);
            idot = 0;
            xsum = 0;
            for (int l = 0; l < 32; ++l) {
                idot += int(q[l] >> 4) * int(x[j + 32 + l]);
                xsum += int(x[j + 32 + l]);
            }
            block_sum += d * float(sc) * float(idot) - dmin * float(m) * float(xsum);
            q += 32;
            is += 2;
        }
        sum += block_sum * ap[b].d;
    }
    return sum;
}

float dot_q5_K_q8_K(const uint8_t * wp, const ActQ8_K * ap, int64_t n) {
    const auto * w = reinterpret_cast<const BlockQ5_K *>(wp);
    float sum = 0.0f;
    for (int64_t b = 0; b < n / 256; ++b) {
        const float d = fp16(w[b].d);
        const float dmin = fp16(w[b].dmin);
        const uint8_t * ql = w[b].qs;
        const uint8_t * qh = w[b].qh;
        const int8_t * x = ap[b].qs;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        float block_sum = 0.0f;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, w[b].scales, sc, m);
            int idot = 0, xsum = 0;
            for (int l = 0; l < 32; ++l) {
                const int qv = int(ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                idot += qv * int(x[j + l]);
                xsum += int(x[j + l]);
            }
            block_sum += d * float(sc) * float(idot) - dmin * float(m) * float(xsum);

            get_scale_min_k4(is + 1, w[b].scales, sc, m);
            idot = 0;
            xsum = 0;
            for (int l = 0; l < 32; ++l) {
                const int qv = int(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                idot += qv * int(x[j + 32 + l]);
                xsum += int(x[j + 32 + l]);
            }
            block_sum += d * float(sc) * float(idot) - dmin * float(m) * float(xsum);
            ql += 32;
            is += 2;
            u1 = uint8_t(u1 << 2);
            u2 = uint8_t(u2 << 2);
        }
        sum += block_sum * ap[b].d;
    }
    return sum;
}

float dot_q6_K_q8_K(const uint8_t * wp, const ActQ8_K * ap, int64_t n) {
    const auto * w = reinterpret_cast<const BlockQ6_K *>(wp);
    float sum = 0.0f;
    for (int64_t b = 0; b < n / 256; ++b) {
        const float d = fp16(w[b].d);
        const uint8_t * ql = w[b].ql;
        const uint8_t * qh = w[b].qh;
        const int8_t * sc = w[b].scales;
        const int8_t * x = ap[b].qs;
        float block_sum = 0.0f;
        for (int nn = 0; nn < 256; nn += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const int base = nn + l;
                block_sum += d * float(sc[is + 0]) * float(q1 * int(x[base + 0]));
                block_sum += d * float(sc[is + 2]) * float(q2 * int(x[base + 32]));
                block_sum += d * float(sc[is + 4]) * float(q3 * int(x[base + 64]));
                block_sum += d * float(sc[is + 6]) * float(q4 * int(x[base + 96]));
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += block_sum * ap[b].d;
    }
    return sum;
}

float dot_iq3_xxs_q8_K(const uint8_t * wp, const ActQ8_K * ap, int64_t n) {
    const auto * w = reinterpret_cast<const BlockIq3Xxs *>(wp);
    float sum = 0.0f;
    for (int64_t b = 0; b < n / 256; ++b) {
        const float d = fp16(w[b].d);
        const uint8_t * qs = w[b].qs;
        const uint8_t * signs_and_scales = qs + 64;
        const int8_t * x = ap[b].qs;
        float block_sum = 0.0f;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux;
            std::memcpy(&aux, signs_and_scales + 4 * ib32, 4);
            const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
            int idot = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = kIq2xsSigns[(aux >> (7 * l)) & 127];
                const uint8_t * g1 = reinterpret_cast<const uint8_t *>(kIq3xxsGrid + qs[2 * l + 0]);
                const uint8_t * g2 = reinterpret_cast<const uint8_t *>(kIq3xxsGrid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    idot += int(g1[j]) * ((signs & kIq2xsMask[j + 0]) ? -1 : 1) * int(x[ib32 * 32 + l * 8 + j]);
                    idot += int(g2[j]) * ((signs & kIq2xsMask[j + 4]) ? -1 : 1) * int(x[ib32 * 32 + l * 8 + j + 4]);
                }
            }
            block_sum += db * float(idot);
            qs += 8;
        }
        sum += block_sum * ap[b].d;
    }
    return sum;
}

}  // namespace

size_t activation_bytes(TensorType weight_type, int64_t n) {
    switch (weight_type) {
        case TensorType::Q4_0:
        case TensorType::Q4_1:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q8_0:
        case TensorType::Q8_1:
            return size_t(n / 32) * sizeof(ActQ8_0);
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16:
            return size_t(n) * sizeof(float);
        default:
            return size_t(n / 256) * sizeof(ActQ8_K);
    }
}

void quantize_activation_blocks(TensorType weight_type, const float * x, void * out, int64_t n) {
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
        case TensorType::Q8_1: {
            auto * a = static_cast<ActQ8_0 *>(out);
            for (int64_t b = 0; b < n / 32; ++b) {
                const float * src = x + b * 32;
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(src[j]));
                }
                const float d = amax / 127.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                a[b].d = float_to_half(d);
                for (int j = 0; j < 32; ++j) {
                    a[b].qs[j] = int8_t(std::round(src[j] * id));
                }
            }
            return;
        }
        default: {
            auto * a = static_cast<ActQ8_K *>(out);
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
                    a[b].d = 0.0f;
                    std::memset(a[b].qs, 0, 256);
                    std::memset(a[b].bsums, 0, sizeof(a[b].bsums));
                    continue;
                }
                const float iscale = -127.0f / max;
                for (int j = 0; j < 256; ++j) {
                    int v = nearest_int(iscale * src[j]);
                    a[b].qs[j] = int8_t(std::min(127, v));
                }
                for (int j = 0; j < 16; ++j) {
                    int s = 0;
                    for (int i = 0; i < 16; ++i) {
                        s += int(a[b].qs[j * 16 + i]);
                    }
                    a[b].bsums[j] = int16_t(s);
                }
                a[b].d = 1.0f / iscale;
            }
            return;
        }
    }
}

float dot_quant(TensorType weight_type, const void * weight_row, const void * act, int64_t n) {
    switch (weight_type) {
        case TensorType::Q4_0:
            return dot_q4_0_q8_0(static_cast<const uint8_t *>(weight_row), static_cast<const ActQ8_0 *>(act), n);
        case TensorType::Q8_0:
            return dot_q8_0_q8_0(static_cast<const uint8_t *>(weight_row), static_cast<const ActQ8_0 *>(act), n);
        case TensorType::Q3_K:
            return dot_q3_K_q8_K(static_cast<const uint8_t *>(weight_row), static_cast<const ActQ8_K *>(act), n);
        case TensorType::Q4_K:
            return dot_q4_K_q8_K(static_cast<const uint8_t *>(weight_row), static_cast<const ActQ8_K *>(act), n);
        case TensorType::Q5_K:
            return dot_q5_K_q8_K(static_cast<const uint8_t *>(weight_row), static_cast<const ActQ8_K *>(act), n);
        case TensorType::Q6_K:
            return dot_q6_K_q8_K(static_cast<const uint8_t *>(weight_row), static_cast<const ActQ8_K *>(act), n);
        case TensorType::IQ3_XXS:
            return dot_iq3_xxs_q8_K(static_cast<const uint8_t *>(weight_row), static_cast<const ActQ8_K *>(act), n);
        default:
            return dot_row(weight_type, weight_row, static_cast<const float *>(act), n);
    }
}

}  // namespace leaf::quant
