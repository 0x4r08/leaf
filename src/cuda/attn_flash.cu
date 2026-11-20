#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__global__ void attn_decode_kernel(const __half * k_cache, const __half * v_cache,
                                   const float * q, float * out, int n_past, int kv_dim,
                                   int head_dim, int q_stride, int group, float scale) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const int kvh = h / group;
    extern __shared__ float smem[];
    float * qs = smem;                 // head_dim
    float * red = smem + head_dim;     // 32 floats
    qs[d] = q[h * q_stride + d];
    __syncthreads();

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t < n_past; ++t) {
        const __half * k = k_cache + int64_t(t) * kv_dim + kvh * head_dim;
        float prod = qs[d] * __half2float(k[d]);
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xffffffffu, prod, off);
        }
        if ((d & 31) == 0) red[d >> 5] = prod;
        __syncthreads();
        float score = 0.0f;
        if (d == 0) {
            for (int w = 0; w < 8; ++w) score += red[w];
            red[0] = score;
        }
        __syncthreads();
        score = red[0] * scale;

        if (score > running_max) {
            const float corr = __expf(running_max - score);
            running_sum *= corr;
            acc *= corr;
            running_max = score;
        }
        const float p = __expf(score - running_max);
        running_sum += p;
        const __half * v = v_cache + int64_t(t) * kv_dim + kvh * head_dim;
        acc += p * __half2float(v[d]);
        __syncthreads();
    }
    out[h * head_dim + d] = acc / running_sum;
}

}  // namespace

extern "C" void leaf_attention_decode(const void * k_cache, const void * v_cache, const float * q,
                                      void * out, int n_head, int n_past, int kv_dim, int head_dim,
                                      int q_stride, int group, float scale, void * stream) {
    const dim3 grid(n_head);
    const dim3 block(head_dim);
    const int shmem = int(sizeof(float) * (head_dim + 32));
    attn_decode_kernel<<<grid, block, shmem, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __half *>(k_cache), static_cast<const __half *>(v_cache), q,
        static_cast<float *>(out), n_past, kv_dim, head_dim, q_stride, group, scale);
}
