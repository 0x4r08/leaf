#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace leaf::cuda {

class Context {
public:
    Context();
    ~Context();
    Context(const Context &) = delete;
    Context & operator=(const Context &) = delete;

    bool init(std::string & error);
    bool ready() const { return ready_; }
    const std::string & device_name() const { return device_name_; }
    size_t free_bytes() const;
    size_t total_bytes() const;
    size_t used_bytes() const { return used_bytes_; }

    void * alloc(size_t bytes);
    void release(void * ptr);
    void upload(void * dst, const void * src, size_t bytes);
    void download(void * dst, const void * src, size_t bytes);

    // Row-major C[M,N] = A[M,K] * B[K,N] with FP16 inputs and FP32 or FP16 out.
    bool gemm_f16(const void * a, const void * b, void * c, int m, int n, int k, bool c_f32);
    // Row-major y[M] = W[M,K] * x[K] with FP16 weights and FP32 activation/output.
    bool gemv_f16(const void * w, const float * x, float * y, int m, int k);
    // Row-major Y[T,M] = X[T,K] * W[M,K]^T with FP16 weights.
    bool matmul_f16(const void * w, const float * x, float * y, int tokens, int m, int k);

    void sync();
    void set_decode_enabled(bool enabled) { decode_enabled_ = enabled; }
    bool decode_enabled() const { return decode_enabled_; }
    double gemv_ms() const;
    double matmul_ms() const;
    int gemv_calls() const;
    int matmul_calls() const;

private:
    struct Impl;
    Impl * impl_ = nullptr;
    bool ready_ = false;
    bool decode_enabled_ = false;
    size_t used_bytes_ = 0;
    std::string device_name_;
};

Context * gpu_context();
void set_gpu_context(Context * ctx);

}  // namespace leaf::cuda
