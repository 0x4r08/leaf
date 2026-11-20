#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

struct BlockQ4_0 { uint16_t d; uint8_t qs[16]; };
struct BlockQ8_0 { uint16_t d; int8_t qs[32]; };
struct BlockQ3_K { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct BlockQ4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct BlockQ5_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct BlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct BlockIq3Xxs { uint16_t d; uint8_t qs[96]; };

__device__ __forceinline__ float h2f(uint16_t v) {
    return __half2float(*reinterpret_cast<const __half *>(&v));
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

__device__ __forceinline__ void unpack_q3_scales(const uint8_t * q, int8_t * out) {
    uint32_t aux[4] = {0, 0, 0, 0};
    for (int i = 0; i < 3; ++i) {
        aux[i] = uint32_t(q[4 * i]) | (uint32_t(q[4 * i + 1]) << 8) |
                 (uint32_t(q[4 * i + 2]) << 16) | (uint32_t(q[4 * i + 3]) << 24);
    }
    constexpr uint32_t k1 = 0x03030303u;
    constexpr uint32_t k2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4);
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
    for (int i = 0; i < 16; ++i) {
        out[i] = int8_t((aux[i / 4] >> (8 * (i % 4))) & 0xFF);
    }
}

__global__ void dequant_kernel(const uint8_t * src, __half * dst, int64_t n, int type,
                               const uint32_t * grid, const uint8_t * signs, const uint8_t * mask) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = 0.0f;
    switch (type) {
        case 2: {  // Q4_0
            const auto * b = reinterpret_cast<const BlockQ4_0 *>(src) + (i / 32);
            const int j = int(i % 32);
            const int q = j < 16 ? (b->qs[j] & 0xF) : (b->qs[j - 16] >> 4);
            v = float(q - 8) * h2f(b->d);
            break;
        }
        case 8: {  // Q8_0
            const auto * b = reinterpret_cast<const BlockQ8_0 *>(src) + (i / 32);
            v = float(b->qs[i % 32]) * h2f(b->d);
            break;
        }
        case 11: {  // Q3_K
            const auto * b = reinterpret_cast<const BlockQ3_K *>(src) + (i / 256);
            int8_t sc[16];
            unpack_q3_scales(b->scales, sc);
            const int within = int(i % 256);
            const int half = within / 128;
            const int j = (within % 128) / 32;
            const int rem = within % 32;
            const int sub = rem / 16;
            const int l = rem % 16;
            const uint8_t q = b->qs[half * 32 + (sub ? 16 : 0) + l];
            const uint8_t m = uint8_t(1u << (half * 4 + j));
            const int qv = int((q >> (2 * j)) & 3) - ((b->hmask[(sub ? 16 : 0) + l] & m) ? 0 : 4);
            v = h2f(b->d) * float(int(sc[half * 8 + j * 2 + sub]) - 32) * float(qv);
            break;
        }
        case 12: {  // Q4_K
            const auto * b = reinterpret_cast<const BlockQ4_K *>(src) + (i / 256);
            const int within = int(i % 256);
            const int group = within / 64;
            const int sub = (within % 64) / 32;
            const int l = within % 32;
            uint8_t sc, m;
            get_scale_min_k4(group * 2 + sub, b->scales, sc, m);
            const uint8_t q = b->qs[group * 32 + l];
            const int qv = sub == 0 ? (q & 0xF) : (q >> 4);
            v = h2f(b->d) * float(sc) * float(qv) - h2f(b->dmin) * float(m);
            break;
        }
        case 13: {  // Q5_K
            const auto * b = reinterpret_cast<const BlockQ5_K *>(src) + (i / 256);
            const int within = int(i % 256);
            const int group = within / 64;
            const int sub = (within % 64) / 32;
            const int l = within % 32;
            uint8_t sc, m;
            get_scale_min_k4(group * 2 + sub, b->scales, sc, m);
            const uint8_t q = b->qs[group * 32 + l];
            const int low = sub == 0 ? (q & 0xF) : (q >> 4);
            const uint8_t bit = uint8_t(1u << (group * 2 + sub));
            const int qv = low + ((b->qh[l] & bit) ? 16 : 0);
            v = h2f(b->d) * float(sc) * float(qv) - h2f(b->dmin) * float(m);
            break;
        }
        case 14: {  // Q6_K
            const auto * b = reinterpret_cast<const BlockQ6_K *>(src) + (i / 256);
            const int within = int(i % 256);
            const int half = within / 128;
            const int rem = within % 128;
            const int group = rem / 32;
            const int l = rem % 32;
            const int is = l / 16;
            const uint8_t * ql = b->ql + half * 64;
            const uint8_t * qh = b->qh + half * 32;
            const int8_t * sc = b->scales + half * 8;
            int qv = 0;
            if (group == 0) qv = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            else if (group == 1) qv = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            else if (group == 2) qv = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            else qv = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            v = h2f(b->d) * float(sc[is + group * 2]) * float(qv);
            break;
        }
        case 18: {  // IQ3_XXS
            const auto * b = reinterpret_cast<const BlockIq3Xxs *>(src) + (i / 256);
            const int within = int(i % 256);
            const int ib32 = within / 32;
            const int r = within % 32;
            const int l = r / 8;
            const int j = r % 8;
            const uint8_t * scales_and_signs = b->qs + 64;
            uint32_t aux = uint32_t(scales_and_signs[4 * ib32]) |
                           (uint32_t(scales_and_signs[4 * ib32 + 1]) << 8) |
                           (uint32_t(scales_and_signs[4 * ib32 + 2]) << 16) |
                           (uint32_t(scales_and_signs[4 * ib32 + 3]) << 24);
            const uint8_t s = signs[(aux >> (7 * l)) & 127];
            const uint32_t g = grid[b->qs[ib32 * 8 + 2 * l + (j >= 4 ? 1 : 0)]];
            const int byte = int((g >> (8 * (j & 3))) & 0xFF);
            const bool neg = (s & mask[j]) != 0;
            const float db = h2f(b->d) * (0.5f + float(aux >> 28)) * 0.5f;
            v = db * float(byte) * (neg ? -1.0f : 1.0f);
            break;
        }
        default:
            v = 0.0f;
            break;
    }
    dst[i] = __float2half(v);
}

}  // namespace

extern "C" void leaf_dequant_to_f16(const void * src, void * dst, int64_t n, int type,
                                    const void * grid, const void * signs, const void * mask,
                                    void * stream) {
    const int threads = 256;
    const int64_t blocks = (n + threads - 1) / threads;
    dequant_kernel<<<unsigned(blocks), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t *>(src), static_cast<__half *>(dst), n, type,
        static_cast<const uint32_t *>(grid), static_cast<const uint8_t *>(signs),
        static_cast<const uint8_t *>(mask));
}
