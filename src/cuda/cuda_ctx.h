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

    // Routed expert triplet: quantized gate/up/down -> FP16 tensor cores.
    bool moe_init(int max_tokens, int embd, int ff, std::string & error);
    bool moe_ready() const;
    bool moe_run(int type, int layer, int expert, const void * gate, const void * up,
                 const void * down, const float * x, int tokens, float * out);
    bool ecache_init(size_t bytes, size_t slot_bytes);
    size_t ecache_hits() const;
    size_t ecache_misses() const;
    size_t ecache_bytes() const;

    // GPU mirror of the paged KV cache. Returns false when it does not fit.
    bool kv_init(int layers, int ctx, int kv_dim);
    bool kv_ready() const { return kv_ready_; }
    bool kv_append(int layer, int pos, const uint16_t * k, const uint16_t * v, int kv_dim);
    bool kv_upload_chunk(int layer, int start, int count, const uint16_t * k,
                         const uint16_t * v, int kv_dim);
    bool attention_decode(int layer, const float * q, int n_head, int n_past, int kv_dim,
                          int head_dim, int q_stride, int group, float scale, float * out);
    int kv_ctx() const { return kv_ctx_; }

    void sync();
    void set_decode_enabled(bool enabled) { decode_enabled_ = enabled; }
    bool decode_enabled() const { return decode_enabled_; }
    bool moe_enabled() const { return moe_enabled_; }
    double gemv_ms() const;
    double matmul_ms() const;
    int gemv_calls() const;
    int matmul_calls() const;

private:
    struct Impl;
    Impl * impl_ = nullptr;
    bool ready_ = false;
    bool decode_enabled_ = false;
    bool moe_enabled_ = false;
    bool kv_ready_ = false;
    int kv_ctx_ = 0;
    size_t used_bytes_ = 0;
    std::string device_name_;
};

Context * gpu_context();
void set_gpu_context(Context * ctx);

}  // namespace leaf::cuda
