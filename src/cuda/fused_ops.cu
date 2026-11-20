#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cuda/fused_ops.h"

namespace {

__global__ void f32_to_f16_kernel(const float * src, __half * dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2half(src[i]);
    }
}

__global__ void rmsnorm_kernel(float * x, const float * weight, int n, float eps) {
    extern __shared__ float sdata[];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sum += x[i] * x[i];
    }
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(sdata[0] / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        x[i] = x[i] * scale * (weight ? weight[i] : 1.0f);
    }
}

}  // namespace

__global__ void swiglu_kernel(const float * gate, const float * up, __half * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = __float2half((g / (1.0f + __expf(-g))) * up[i]);
    }
}

extern "C" void leaf_swiglu_f32_to_f16(const float * gate, const float * up, void * out, int n,
                                       void * stream) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    swiglu_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<__half *>(out), n);
}

extern "C" void leaf_f32_to_f16(const float * src, void * dst, int n, void * stream) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    f32_to_f16_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        src, static_cast<__half *>(dst), n);
}

namespace leaf::cuda {

void launch_f32_to_f16(const float * src, void * dst, int n, void * stream) {
    leaf_f32_to_f16(src, dst, n, stream);
}

void launch_rmsnorm(float * x, const float * weight, int n, float eps, void * stream) {
    const int threads = 256;
    rmsnorm_kernel<<<1, threads, threads * sizeof(float), static_cast<cudaStream_t>(stream)>>>(x, weight, n, eps);
}

}  // namespace leaf::cuda
