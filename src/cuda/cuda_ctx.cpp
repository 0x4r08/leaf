#include "cuda/cuda_ctx.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "quant/quant.h"

extern "C" void leaf_f32_to_f16(const float * src, void * dst, int n, void * stream);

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
