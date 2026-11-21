#include "cuda/cuda_ctx.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "format/gguf.h"
#include "quant/iq_tables.h"
#include "quant/quant.h"

extern "C" void leaf_f32_to_f16(const float * src, void * dst, int n, void * stream);
extern "C" void leaf_dequant_to_f16(const void * src, void * dst, int64_t n, int type,
                                    const void * grid, const void * signs, const void * mask,
                                    void * stream);
extern "C" void leaf_swiglu_f32_to_f16(const float * gate, const float * up, void * out, int n,
                                       void * stream);
extern "C" void leaf_attention_decode(const void * k_cache, const void * v_cache, const float * q,
                                      void * out, int n_head, int n_past, int kv_dim, int head_dim,
                                      int q_stride, int group, float scale, void * stream);

namespace leaf::cuda {

namespace {
Context * g_ctx = nullptr;
}

struct Context::Impl {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    void * workspace = nullptr;
    void * pinned = nullptr;
    size_t pinned_bytes = 0;
    void * x_half = nullptr;
    size_t x_half_bytes = 0;
    void * scratch = nullptr;
    size_t scratch_bytes = 0;
    void * y_dev = nullptr;
    size_t y_bytes = 0;
    double gemv_ms = 0.0;
    double matmul_ms = 0.0;
    int gemv_calls = 0;
    int matmul_calls = 0;

    int moe_max_tokens = 0;
    int moe_embd = 0;
    int moe_ff = 0;
    void * moe_q[3] = {nullptr, nullptr, nullptr};
    size_t moe_q_bytes = 0;
    void * moe_gate_h = nullptr;
    void * moe_up_h = nullptr;
    void * moe_down_h = nullptr;
    void * moe_x_h = nullptr;
    void * moe_gate_out = nullptr;
    void * moe_up_out = nullptr;
    void * moe_act_h = nullptr;
    void * moe_out = nullptr;
    void * iq_grid = nullptr;
    void * iq_signs = nullptr;
    void * iq_mask = nullptr;

    struct ECacheSlot {
        bool used = false;
        int key = -1;
        uint32_t freq = 0;
        size_t off[3] = {0, 0, 0};
    };
    void * ecache_pool = nullptr;
    size_t ecache_slot_bytes = 0;
    std::vector<ECacheSlot> ecache;
    size_t ecache_hits = 0;
    size_t ecache_misses = 0;

    std::vector<void *> kv_k;
    std::vector<void *> kv_v;
    void * attn_q = nullptr;
    size_t attn_q_bytes = 0;
    void * attn_out = nullptr;
    size_t attn_out_bytes = 0;
};

Context::Context() : impl_(new Impl()) {}

Context::~Context() {
    if (impl_) {
        if (impl_->cublas) cublasDestroy(impl_->cublas);
        if (impl_->stream) cudaStreamDestroy(impl_->stream);
        if (impl_->workspace) cudaFree(impl_->workspace);
        if (impl_->pinned) cudaFreeHost(impl_->pinned);
        if (impl_->x_half) cudaFree(impl_->x_half);
        if (impl_->scratch) cudaFree(impl_->scratch);
        if (impl_->y_dev) cudaFree(impl_->y_dev);
        for (void * p : impl_->moe_q) if (p) cudaFree(p);
        if (impl_->moe_gate_h) cudaFree(impl_->moe_gate_h);
        if (impl_->moe_up_h) cudaFree(impl_->moe_up_h);
        if (impl_->moe_down_h) cudaFree(impl_->moe_down_h);
        if (impl_->moe_x_h) cudaFree(impl_->moe_x_h);
        if (impl_->moe_gate_out) cudaFree(impl_->moe_gate_out);
        if (impl_->moe_up_out) cudaFree(impl_->moe_up_out);
        if (impl_->moe_act_h) cudaFree(impl_->moe_act_h);
        if (impl_->moe_out) cudaFree(impl_->moe_out);
        if (impl_->iq_grid) cudaFree(impl_->iq_grid);
        if (impl_->iq_signs) cudaFree(impl_->iq_signs);
        if (impl_->iq_mask) cudaFree(impl_->iq_mask);
        if (impl_->ecache_pool) cudaFree(impl_->ecache_pool);
        for (void * p : impl_->kv_k) if (p) cudaFree(p);
        for (void * p : impl_->kv_v) if (p) cudaFree(p);
        if (impl_->attn_q) cudaFree(impl_->attn_q);
        if (impl_->attn_out) cudaFree(impl_->attn_out);
        delete impl_;
    }
    if (g_ctx == this) g_ctx = nullptr;
}

bool Context::init(std::string & error) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        error = "no CUDA device";
        return false;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        error = "cudaSetDevice failed";
        return false;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    device_name_ = prop.name;

    if (cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking) != cudaSuccess) {
        error = "cudaStreamCreate failed";
        return false;
    }
    if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS) {
        error = "cublasCreate failed";
        return false;
    }
    cublasSetStream(impl_->cublas, impl_->stream);

    const size_t workspace_bytes = 32u * 1024u * 1024u;
    if (cudaMalloc(&impl_->workspace, workspace_bytes) != cudaSuccess) {
        error = "cuBLAS workspace allocation failed";
        return false;
    }
    cublasSetWorkspace(impl_->cublas, impl_->workspace, workspace_bytes);

    impl_->pinned_bytes = 16u * 1024u * 1024u;
    if (cudaMallocHost(&impl_->pinned, impl_->pinned_bytes) != cudaSuccess) {
        impl_->pinned = nullptr;
        impl_->pinned_bytes = 0;
    }

    impl_->x_half_bytes = 32u * 1024u;
    cudaMalloc(&impl_->x_half, impl_->x_half_bytes);

    set_gpu_context(this);
    ready_ = true;
    return true;
}

size_t Context::free_bytes() const {
    size_t free_mem = 0, total = 0;
    cudaMemGetInfo(&free_mem, &total);
    return free_mem;
}

size_t Context::total_bytes() const {
    size_t free_mem = 0, total = 0;
    cudaMemGetInfo(&free_mem, &total);
    return total;
}

void * Context::alloc(size_t bytes) {
    void * ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
        return nullptr;
    }
    used_bytes_ += bytes;
    return ptr;
}

void Context::release(void * ptr) {
    if (ptr) {
        cudaFree(ptr);
    }
}

void Context::upload(void * dst, const void * src, size_t bytes) {
    if (impl_->pinned && bytes <= impl_->pinned_bytes) {
        std::memcpy(impl_->pinned, src, bytes);
        cudaMemcpyAsync(dst, impl_->pinned, bytes, cudaMemcpyHostToDevice, impl_->stream);
    } else {
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, impl_->stream);
    }
}

void Context::download(void * dst, const void * src, size_t bytes) {
    if (impl_->pinned && bytes <= impl_->pinned_bytes) {
        cudaMemcpyAsync(impl_->pinned, src, bytes, cudaMemcpyDeviceToHost, impl_->stream);
        cudaStreamSynchronize(impl_->stream);
        std::memcpy(dst, impl_->pinned, bytes);
    } else {
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, impl_->stream);
        cudaStreamSynchronize(impl_->stream);
    }
}

bool Context::gemm_f16(const void * a, const void * b, void * c, int m, int n, int k, bool c_f32) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cudaDataType_t out_type = c_f32 ? CUDA_R_32F : CUDA_R_16F;
    const cublasStatus_t status = cublasGemmEx(
        impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
        &alpha, a, CUDA_R_16F, k, b, CUDA_R_16F, k, &beta,
        c, out_type, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return status == CUBLAS_STATUS_SUCCESS;
}

bool Context::gemv_f16(const void * w, const float * x, float * y, int m, int k) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Timer {
        std::chrono::steady_clock::time_point t0;
        double * dst;
        int * calls;
        ~Timer() {
            *dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++*calls;
        }
    } timer{t0, &impl_->gemv_ms, &impl_->gemv_calls};
    const size_t need = size_t(k) * sizeof(uint16_t);
    if (need > impl_->x_half_bytes) {
        if (impl_->x_half) cudaFree(impl_->x_half);
        impl_->x_half_bytes = need;
        if (cudaMalloc(&impl_->x_half, need) != cudaSuccess) {
            impl_->x_half = nullptr;
            impl_->x_half_bytes = 0;
            return false;
        }
    }
    std::vector<uint16_t> half;
    half.resize(size_t(k));
    for (int i = 0; i < k; ++i) {
        half[size_t(i)] = quant::float_to_half(x[i]);
    }
    cudaMemcpyAsync(impl_->x_half, half.data(), need, cudaMemcpyHostToDevice, impl_->stream);
    const size_t yb = size_t(m) * sizeof(float);
    if (yb > impl_->y_bytes) {
        if (impl_->y_dev) cudaFree(impl_->y_dev);
        impl_->y_bytes = yb;
        if (cudaMalloc(&impl_->y_dev, yb) != cudaSuccess) {
            impl_->y_dev = nullptr;
            impl_->y_bytes = 0;
            return false;
        }
    }
    if (!gemm_f16(w, impl_->x_half, impl_->y_dev, m, 1, k, true)) {
        return false;
    }
    download(y, impl_->y_dev, yb);
    return true;
}

bool Context::matmul_f16(const void * w, const float * x, float * y, int tokens, int m, int k) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Timer {
        std::chrono::steady_clock::time_point t0;
        double * dst;
        int * calls;
        ~Timer() {
            *dst += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++*calls;
        }
    } timer{t0, &impl_->matmul_ms, &impl_->matmul_calls};
    const size_t xb = size_t(tokens) * size_t(k) * sizeof(uint16_t);
    if (xb > impl_->x_half_bytes) {
        if (impl_->x_half) cudaFree(impl_->x_half);
        impl_->x_half_bytes = xb;
        if (cudaMalloc(&impl_->x_half, xb) != cudaSuccess) {
            impl_->x_half = nullptr;
            impl_->x_half_bytes = 0;
            return false;
        }
    }
    const size_t yb = size_t(tokens) * size_t(m) * sizeof(float);
    if (yb > impl_->y_bytes) {
        if (impl_->y_dev) cudaFree(impl_->y_dev);
        impl_->y_bytes = yb;
        if (cudaMalloc(&impl_->y_dev, yb) != cudaSuccess) {
            impl_->y_dev = nullptr;
            impl_->y_bytes = 0;
            return false;
        }
    }

    static thread_local std::vector<uint16_t> half;
    half.resize(size_t(tokens) * size_t(k));
    for (size_t i = 0; i < half.size(); ++i) {
        half[i] = quant::float_to_half(x[i]);
    }
    cudaMemcpyAsync(impl_->x_half, half.data(), xb, cudaMemcpyHostToDevice, impl_->stream);
    if (!gemm_f16(w, impl_->x_half, impl_->y_dev, m, tokens, k, true)) {
        return false;
    }
    download(y, impl_->y_dev, yb);
    return true;
}

void Context::sync() {
    cudaStreamSynchronize(impl_->stream);
}

bool Context::moe_ready() const {
    return impl_ && impl_->moe_max_tokens > 0;
}

bool Context::ecache_init(size_t bytes, size_t slot_bytes) {
    if (bytes < slot_bytes || slot_bytes == 0) return false;
    size_t slots = bytes / slot_bytes;
    slots = std::max<size_t>(1, std::min<size_t>(slots, 4096));
    if (free_bytes() < slots * slot_bytes + 256ull * 1024 * 1024) {
        return false;
    }
    if (cudaMalloc(&impl_->ecache_pool, slots * slot_bytes) != cudaSuccess) {
        impl_->ecache_pool = nullptr;
        return false;
    }
    impl_->ecache_slot_bytes = slot_bytes;
    impl_->ecache.assign(slots, {});
    return true;
}

size_t Context::ecache_hits() const { return impl_->ecache_hits; }
size_t Context::ecache_misses() const { return impl_->ecache_misses; }
size_t Context::ecache_bytes() const { return impl_->ecache.size() * impl_->ecache_slot_bytes; }

bool Context::kv_init(int layers, int ctx, int kv_dim) {
    const size_t bytes = size_t(ctx) * kv_dim * sizeof(uint16_t);
    if (free_bytes() < size_t(layers) * 2 * bytes + 384ull * 1024 * 1024) {
        return false;
    }
    impl_->kv_k.resize(size_t(layers), nullptr);
    impl_->kv_v.resize(size_t(layers), nullptr);
    for (int i = 0; i < layers; ++i) {
        if (cudaMalloc(&impl_->kv_k[size_t(i)], bytes) != cudaSuccess ||
            cudaMalloc(&impl_->kv_v[size_t(i)], bytes) != cudaSuccess) {
            return false;
        }
    }
    kv_ctx_ = ctx;
    kv_ready_ = true;
    return true;
}

bool Context::kv_append(int layer, int pos, const uint16_t * k, const uint16_t * v, int kv_dim) {
    if (!kv_ready_ || pos < 0 || pos >= kv_ctx_) return false;
    const size_t off = size_t(pos) * kv_dim * sizeof(uint16_t);
    cudaMemcpyAsync(static_cast<uint8_t *>(impl_->kv_k[size_t(layer)]) + off, k,
                    size_t(kv_dim) * sizeof(uint16_t), cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(static_cast<uint8_t *>(impl_->kv_v[size_t(layer)]) + off, v,
                    size_t(kv_dim) * sizeof(uint16_t), cudaMemcpyHostToDevice, impl_->stream);
    return true;
}

bool Context::kv_upload_chunk(int layer, int start, int count, const uint16_t * k,
                              const uint16_t * v, int kv_dim) {
    if (!kv_ready_ || start < 0 || start + count > kv_ctx_) return false;
    const size_t bytes = size_t(count) * kv_dim * sizeof(uint16_t);
    const size_t off = size_t(start) * kv_dim * sizeof(uint16_t);
    cudaMemcpyAsync(static_cast<uint8_t *>(impl_->kv_k[size_t(layer)]) + off, k, bytes,
                    cudaMemcpyHostToDevice, impl_->stream);
    cudaMemcpyAsync(static_cast<uint8_t *>(impl_->kv_v[size_t(layer)]) + off, v, bytes,
                    cudaMemcpyHostToDevice, impl_->stream);
    return true;
}

bool Context::attention_decode(int layer, const float * q, int n_head, int n_past, int kv_dim,
                               int head_dim, int q_stride, int group, float scale, float * out) {
    if (!kv_ready_ || n_past <= 0 || n_past > kv_ctx_) return false;
    const size_t qb = size_t(n_head) * head_dim * sizeof(float);
    const size_t ob = qb;
    if (qb > impl_->attn_q_bytes) {
        if (impl_->attn_q) cudaFree(impl_->attn_q);
        impl_->attn_q_bytes = qb;
        cudaMalloc(&impl_->attn_q, qb);
    }
    if (ob > impl_->attn_out_bytes) {
        if (impl_->attn_out) cudaFree(impl_->attn_out);
        impl_->attn_out_bytes = ob;
        cudaMalloc(&impl_->attn_out, ob);
    }
    cudaMemcpyAsync(impl_->attn_q, q, qb, cudaMemcpyHostToDevice, impl_->stream);
    leaf_attention_decode(impl_->kv_k[size_t(layer)], impl_->kv_v[size_t(layer)], static_cast<const float *>(impl_->attn_q),
                          impl_->attn_out, n_head, n_past, kv_dim, head_dim, q_stride, group, scale,
                          impl_->stream);
    download(out, impl_->attn_out, ob);
    return true;
}

bool Context::moe_init(int max_tokens, int embd, int ff, std::string & error) {
    impl_->moe_max_tokens = max_tokens;
    impl_->moe_embd = embd;
    impl_->moe_ff = ff;
    impl_->moe_q_bytes = 2u * 1024u * 1024u;
    for (int i = 0; i < 3; ++i) {
        if (cudaMalloc(&impl_->moe_q[i], impl_->moe_q_bytes) != cudaSuccess) {
            error = "expert staging allocation failed";
            return false;
        }
    }
    const size_t gate_elems = size_t(ff) * embd;
    const size_t down_elems = size_t(embd) * ff;
    const size_t x_bytes = size_t(max_tokens) * embd * sizeof(uint16_t);
    const size_t act_bytes = size_t(max_tokens) * ff;
    if (cudaMalloc(&impl_->moe_gate_h, gate_elems * 2) != cudaSuccess ||
        cudaMalloc(&impl_->moe_up_h, gate_elems * 2) != cudaSuccess ||
        cudaMalloc(&impl_->moe_down_h, down_elems * 2) != cudaSuccess ||
        cudaMalloc(&impl_->moe_x_h, x_bytes) != cudaSuccess ||
        cudaMalloc(&impl_->moe_gate_out, act_bytes * 4) != cudaSuccess ||
        cudaMalloc(&impl_->moe_up_out, act_bytes * 4) != cudaSuccess ||
        cudaMalloc(&impl_->moe_act_h, act_bytes * 2) != cudaSuccess ||
        cudaMalloc(&impl_->moe_out, size_t(max_tokens) * embd * 4) != cudaSuccess) {
        error = "expert workspace allocation failed";
        return false;
    }
    cudaMalloc(&impl_->iq_grid, sizeof(kIq3xxsGrid));
    cudaMalloc(&impl_->iq_signs, sizeof(kIq2xsSigns));
    cudaMalloc(&impl_->iq_mask, sizeof(kIq2xsMask));
    cudaMemcpy(impl_->iq_grid, kIq3xxsGrid, sizeof(kIq3xxsGrid), cudaMemcpyHostToDevice);
    cudaMemcpy(impl_->iq_signs, kIq2xsSigns, sizeof(kIq2xsSigns), cudaMemcpyHostToDevice);
    cudaMemcpy(impl_->iq_mask, kIq2xsMask, sizeof(kIq2xsMask), cudaMemcpyHostToDevice);
    moe_enabled_ = true;
    return true;
}

bool Context::moe_run(int type, int layer, int expert, const void * gate, const void * up,
                      const void * down, const float * x, int tokens, float * out) {
    if (!moe_enabled_ || tokens <= 0 || tokens > impl_->moe_max_tokens) {
        return false;
    }
    const auto tt = format::TensorType(type);
    const int embd = impl_->moe_embd;
    const int ff = impl_->moe_ff;
    const size_t gate_bytes = format::tensor_type_row_bytes(tt, embd) * size_t(ff);
    const size_t down_bytes = format::tensor_type_row_bytes(tt, ff) * size_t(embd);
    if (impl_->ecache.empty() && (gate_bytes > impl_->moe_q_bytes || down_bytes > impl_->moe_q_bytes)) {
        return false;
    }
    if (!impl_->ecache.empty() && impl_->ecache_slot_bytes < gate_bytes * 2 + down_bytes) {
        return false;
    }

    const void * qptr[3] = {nullptr, nullptr, nullptr};
    const int key = layer * 4096 + expert;
    bool cached = false;
    if (!impl_->ecache.empty()) {
        for (size_t i = 0; i < impl_->ecache.size(); ++i) {
            auto & s = impl_->ecache[i];
            if (s.used && s.key == key) {
                s.freq++;
                cached = true;
                ++impl_->ecache_hits;
                const uint8_t * base = static_cast<const uint8_t *>(impl_->ecache_pool) + i * impl_->ecache_slot_bytes;
                qptr[0] = base + s.off[0];
                qptr[1] = base + s.off[1];
                qptr[2] = base + s.off[2];
                break;
            }
        }
    }
    if (!cached) {
        ++impl_->ecache_misses;
        if (!impl_->ecache.empty()) {
            size_t victim = 0;
            uint32_t best = 0xFFFFFFFFu;
            for (size_t i = 0; i < impl_->ecache.size(); ++i) {
                if (!impl_->ecache[i].used) { victim = i; best = 0; break; }
                if (impl_->ecache[i].freq < best) { best = impl_->ecache[i].freq; victim = i; }
            }
            auto & s = impl_->ecache[victim];
            s.used = true;
            s.key = key;
            s.freq = 1;
            s.off[0] = 0;
            s.off[1] = gate_bytes;
            s.off[2] = gate_bytes * 2;
            uint8_t * base = static_cast<uint8_t *>(impl_->ecache_pool) + victim * impl_->ecache_slot_bytes;
            cudaMemcpyAsync(base + s.off[0], gate, gate_bytes, cudaMemcpyHostToDevice, impl_->stream);
            cudaMemcpyAsync(base + s.off[1], up, gate_bytes, cudaMemcpyHostToDevice, impl_->stream);
            cudaMemcpyAsync(base + s.off[2], down, down_bytes, cudaMemcpyHostToDevice, impl_->stream);
            qptr[0] = base + s.off[0];
            qptr[1] = base + s.off[1];
            qptr[2] = base + s.off[2];
        } else {
            cudaMemcpyAsync(impl_->moe_q[0], gate, gate_bytes, cudaMemcpyHostToDevice, impl_->stream);
            cudaMemcpyAsync(impl_->moe_q[1], up, gate_bytes, cudaMemcpyHostToDevice, impl_->stream);
            cudaMemcpyAsync(impl_->moe_q[2], down, down_bytes, cudaMemcpyHostToDevice, impl_->stream);
            qptr[0] = impl_->moe_q[0];
            qptr[1] = impl_->moe_q[1];
            qptr[2] = impl_->moe_q[2];
        }
    }

    leaf_dequant_to_f16(qptr[0], impl_->moe_gate_h, int64_t(ff) * embd, type,
                        impl_->iq_grid, impl_->iq_signs, impl_->iq_mask, impl_->stream);
    leaf_dequant_to_f16(qptr[1], impl_->moe_up_h, int64_t(ff) * embd, type,
                        impl_->iq_grid, impl_->iq_signs, impl_->iq_mask, impl_->stream);
    leaf_dequant_to_f16(qptr[2], impl_->moe_down_h, int64_t(embd) * ff, type,
                        impl_->iq_grid, impl_->iq_signs, impl_->iq_mask, impl_->stream);

    static thread_local std::vector<uint16_t> xh;
    xh.resize(size_t(tokens) * embd);
    for (size_t i = 0; i < xh.size(); ++i) xh[i] = quant::float_to_half(x[i]);
    cudaMemcpyAsync(impl_->moe_x_h, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice, impl_->stream);

    if (!gemm_f16(impl_->moe_gate_h, impl_->moe_x_h, impl_->moe_gate_out, ff, tokens, embd, true)) return false;
    if (!gemm_f16(impl_->moe_up_h, impl_->moe_x_h, impl_->moe_up_out, ff, tokens, embd, true)) return false;
    leaf_swiglu_f32_to_f16(static_cast<const float *>(impl_->moe_gate_out),
                           static_cast<const float *>(impl_->moe_up_out), impl_->moe_act_h,
                           tokens * ff, impl_->stream);
    if (!gemm_f16(impl_->moe_down_h, impl_->moe_act_h, impl_->moe_out, embd, tokens, ff, true)) return false;
    download(out, impl_->moe_out, size_t(tokens) * embd * sizeof(float));
    return true;
}

double Context::gemv_ms() const { return impl_->gemv_ms; }
double Context::matmul_ms() const { return impl_->matmul_ms; }
int Context::gemv_calls() const { return impl_->gemv_calls; }
int Context::matmul_calls() const { return impl_->matmul_calls; }

Context * gpu_context() {
    return g_ctx;
}

void set_gpu_context(Context * ctx) {
    g_ctx = ctx;
}

}  // namespace leaf::cuda
