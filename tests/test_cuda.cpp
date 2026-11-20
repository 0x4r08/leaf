#include "cuda/cuda_ctx.h"
#include "quant/quant.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace leaf;

int main() {
#if !defined(LEAF_CUDA)
    std::printf("cuda backend not built\n");
    return 0;
#else
    cuda::Context gpu;
    std::string error;
    if (!gpu.init(error)) {
        std::printf("cuda unavailable: %s\n", error.c_str());
        return 0;
    }
    const int m = 512;
    const int k = 256;
    const int tokens = 8;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    std::vector<uint16_t> w(size_t(m) * k);
    for (auto & v : w) v = quant::float_to_half(nd(rng));
    void * w_dev = gpu.alloc(w.size() * sizeof(uint16_t));
    if (!w_dev) {
        std::printf("FAIL: allocation\n");
        return 1;
    }
    gpu.upload(w_dev, w.data(), w.size() * sizeof(uint16_t));
    gpu.sync();

    std::vector<float> x(size_t(tokens) * k);
    for (auto & v : x) v = nd(rng);
    std::vector<float> y_gpu(size_t(tokens) * m, 0.0f);
    if (!gpu.matmul_f16(w_dev, x.data(), y_gpu.data(), tokens, m, k)) {
        std::printf("FAIL: matmul dispatch\n");
        return 1;
    }

    double max_diff = 0.0;
    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < m; ++r) {
            const float ref = quant::dot_row(format::TensorType::F16, w.data() + size_t(r) * k,
                                              x.data() + size_t(t) * k, k);
            max_diff = std::max(max_diff, double(std::fabs(ref - y_gpu[size_t(t) * m + r])));
        }
    }
    std::printf("cuda matmul max_abs_diff=%.6g\n", max_diff);
    gpu.release(w_dev);
    if (max_diff > 5e-2) {
        std::printf("cuda tests FAILED\n");
        return 1;
    }
    std::printf("cuda tests passed\n");
    return 0;
#endif
}
