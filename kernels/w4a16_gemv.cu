//Sustained DRAM Bandwidth: 104.77 GB/s which is target roofline.  
//reported stats: 
// Max Absolute Error vs CPU: 0.120541
// Avg Cold-L2 Kernel Time: 21.63 us
// Achieved Cold-L2 Bandwidth: 100.36 GB/s


#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CHECK_CUDA(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                     \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)


__device__ __forceinline__ void unpack_u32_to_half2(uint32_t packed, half2 scale2, half2 dq[4]) {
    const uint32_t magic = 0x64006400u;               // half2(1024.0h, 1024.0h)
    const half2 neg_bias = __float2half2_rn(-1032.0f); // -(1024.0 + 8.0 zero-point)

    uint32_t n01 = ((packed & 0x0000000Fu) | ((packed & 0x000000F0u) << 12)) | magic;
    uint32_t n23 = (((packed >> 8)  & 0x0000000Fu) | ((packed & 0x0000F000u) << 4))  | magic;
    uint32_t n45 = (((packed >> 16) & 0x0000000Fu) | ((packed & 0x00F00000u) >> 4))  | magic;
    uint32_t n67 = (((packed >> 24) & 0x0000000Fu) | ((packed & 0xF0000000u) >> 12)) | magic;

    dq[0] = __hmul2(__hadd2(*reinterpret_cast<half2*>(&n01), neg_bias), scale2);
    dq[1] = __hmul2(__hadd2(*reinterpret_cast<half2*>(&n23), neg_bias), scale2);
    dq[2] = __hmul2(__hadd2(*reinterpret_cast<half2*>(&n45), neg_bias), scale2);
    dq[3] = __hmul2(__hadd2(*reinterpret_cast<half2*>(&n67), neg_bias), scale2);
}


__global__ void __launch_bounds__(256, 6) w4a16_GemV(
    const __half* __restrict__ X,
    const uint4* __restrict__ W,
    const __half* __restrict__ scales,
    __half* __restrict__ y,
    int N
) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int rows = tid / 32;
    int lane_ids = threadIdx.x & 31;

    const uint4* x_u4_ptr = reinterpret_cast<const uint4*>(X);
    
    if (rows >= N) return;

    const uint4* w_row = W + rows * 64;
    uint4 w0 = w_row[lane_ids];
    uint4 w1 = w_row[lane_ids + 32];

    const __half* s_row = scales + rows * 16;
    half2 s0 = __half2half2(s_row[lane_ids >> 2]);
    half2 s1 = __half2half2(s_row[8 + (lane_ids >> 2)]);

    half2 acc = __float2half2_rn(0.0f); 

    uint32_t w0_words[4] = {w0.x, w0.y, w0.z, w0.w};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      half2 dq[4];  
      unpack_u32_to_half2(w0_words[u], s0, dq);  
      uint4 x_u4 = __ldg(&x_u4_ptr[lane_ids * 4 + u]);    

      acc = __hfma2(dq[0],*reinterpret_cast<const half2*>(&x_u4.x), acc);
      acc = __hfma2(dq[1], *reinterpret_cast<const half2*>(&x_u4.y), acc);
      acc = __hfma2(dq[2], *reinterpret_cast<const half2*>(&x_u4.z), acc);
      acc = __hfma2(dq[3], *reinterpret_cast<const half2*>(&x_u4.w), acc);        
    }

    uint32_t w1_words[4] = {w1.x, w1.y, w1.z, w1.w};
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
     half2 dq[4];  
     unpack_u32_to_half2(w1_words[u], s1, dq);   
     uint4 x_u4 = __ldg(&x_u4_ptr[128 + lane_ids * 4 + u]);

     acc = __hfma2(dq[0], *reinterpret_cast<const half2*>(&x_u4.x), acc);
     acc = __hfma2(dq[1], *reinterpret_cast<const half2*>(&x_u4.y), acc);
     acc = __hfma2(dq[2], *reinterpret_cast<const half2*>(&x_u4.z), acc);
     acc = __hfma2(dq[3], *reinterpret_cast<const half2*>(&x_u4.w), acc);
    }
    
    float sum = __low2float(acc) + __high2float(acc); 

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }

    if (lane_ids == 0) {
        y[rows] = __float2half(sum);
    }
}

void cpu_reference(
    const std::vector<__half>& h_X,
    const std::vector<uint32_t>& h_W_u32,
    const std::vector<__half>& h_scales,
    std::vector<float>& h_y_ref,
    int N, int K
) {
    for (int r = 0; r < N; ++r) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            uint32_t word = h_W_u32[r * (K / 8) + (k / 8)];
            uint32_t nibble = (word >> ((k % 8) * 4)) & 0xF;
            float s = __half2float(h_scales[r * (K / 128) + (k / 128)]);
            float w = (float(nibble) - 8.0f) * s;
            sum += w * __half2float(h_X[k]);
        }
        h_y_ref[r] = sum;
    }
}


int main() {
    const int N = 2048;
    const int K = 2048;
    const int group_size = 128;
    const int NUM_BUFS = 16; // 16 * 2.10 MB = 33.6 MB >> 1.00 MB L2 cache

    size_t bytes_X      = K * sizeof(__half);
    size_t bytes_W      = (N * K / 8) * sizeof(uint32_t);
    size_t bytes_scales = (N * (K / group_size)) * sizeof(__half);
    size_t bytes_y      = N * sizeof(__half);
    size_t u4_per_matrix = N * 64; // 131,072 uint4s per weight matrix

    std::vector<__half>   h_X(K);
    std::vector<uint32_t> h_W_u32(N * K / 8);
    std::vector<__half>   h_scales(N * (K / group_size));
    std::vector<__half>   h_y(N);
    std::vector<float>    h_y_ref(N);

    srand(42);
    for (int i = 0; i < K; ++i) {
        h_X[i] = __float2half(((rand() % 100) - 50) / 50.0f);
    }
    for (size_t i = 0; i < h_W_u32.size(); ++i) {
        uint32_t packed = 0;
        for (int b = 0; b < 8; ++b) {
            packed |= (uint32_t(rand() % 16) << (b * 4));
        }
        h_W_u32[i] = packed;
    }
    for (size_t i = 0; i < h_scales.size(); ++i) {
        h_scales[i] = __float2half(((rand() % 50) + 1) / 100.0f);
    }

    __half *d_X, *d_scales, *d_y;
    uint4 *d_W;
    CHECK_CUDA(cudaMalloc(&d_X, bytes_X));
    CHECK_CUDA(cudaMalloc(&d_W, bytes_W * NUM_BUFS));
    CHECK_CUDA(cudaMalloc(&d_scales, bytes_scales));
    CHECK_CUDA(cudaMalloc(&d_y, bytes_y));

    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), bytes_X, cudaMemcpyHostToDevice));
    for (int b = 0; b < NUM_BUFS; ++b) {
        CHECK_CUDA(cudaMemcpy(d_W + b * u4_per_matrix, h_W_u32.data(), bytes_W, cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMemcpy(d_scales, h_scales.data(), bytes_scales, cudaMemcpyHostToDevice));

    dim3 block(128);
    dim3 grid(512);

    // Warmup
    for (int i = 0; i < 20; ++i) {
        const uint4* w_ptr = d_W + (i % NUM_BUFS) * u4_per_matrix;
        w4a16_GemV<<<grid, block>>>(d_X, w_ptr, d_scales, d_y, N);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Verify correctness
    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, bytes_y, cudaMemcpyDeviceToHost));
    cpu_reference(h_X, h_W_u32, h_scales, h_y_ref, N, K);

    float max_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        float err = fabsf(__half2float(h_y[i]) - h_y_ref[i]);
        if (err > max_err) max_err = err;
    }
    printf("Max Absolute Error vs CPU: %f\n", max_err);
    
     cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;

    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < NUM_BUFS; ++i) {
        const uint4* w_ptr = d_W + i * u4_per_matrix;
        w4a16_GemV<<<grid, block, 0, stream>>>(d_X, w_ptr, d_scales, d_y, N);
    }
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Warmup the captured graph
    for (int i = 0; i < 5; ++i) {
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Cold-L2 Benchmark via CUDA Graph (10 graph launches * 16 buffers = 160 kernel executions)
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    const int graph_replays = 10;
    const int total_iters = graph_replays * NUM_BUFS;

    CHECK_CUDA(cudaEventRecord(start, stream));
    for (int i = 0; i < graph_replays; ++i) {
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
    }
    CHECK_CUDA(cudaEventRecord(stop, stream));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));
    float avg_us = (total_ms * 1000.0f) / total_iters;

    double total_bytes = double(bytes_X + bytes_W + bytes_scales + bytes_y);
    double achieved_gbps = (total_bytes / (avg_us * 1e-6)) / 1e9;

    printf("Avg Cold-L2 Kernel Time: %.2f us\n", avg_us);
    printf("Achieved Cold-L2 Bandwidth: %.2f GB/s\n", achieved_gbps);

    // Cleanup
    CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaFree(d_X));
    CHECK_CUDA(cudaFree(d_W));
    CHECK_CUDA(cudaFree(d_scales));
    CHECK_CUDA(cudaFree(d_y));
    return 0;
    
}
   