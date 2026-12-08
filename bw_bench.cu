// bw_bench.cu -> nvcc -O3 -arch=sm_86 bw_bench.cu -o bw_bench && ./bw_bench
#include <cstdio>
#include <cuda_runtime.h>

__global__ void stream_copy(const float4* __restrict__ src, float4* __restrict__ dst, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = src[idx];
}

int main() {
    const size_t N = (256ULL * 1024 * 1024) / sizeof(float4); // 256 MB per buffer
    float4 *d_src, *d_dst;
    cudaMalloc(&d_src, N * sizeof(float4));
    cudaMalloc(&d_dst, N * sizeof(float4));
    cudaMemset(d_src, 1, N * sizeof(float4));

    int threads = 256, blocks = (N + threads - 1) / threads;
    for (int i = 0; i < 20; ++i) stream_copy<<<blocks, threads>>>(d_src, d_dst, N); // Warmup
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    const int iters = 100;

    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) stream_copy<<<blocks, threads>>>(d_src, d_dst, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    double total_bytes = 2.0 * N * sizeof(float4) * iters; // 1 read + 1 write
    printf("Sustained DRAM Bandwidth: %.2f GB/s\n", (total_bytes / 1e9) / (ms / 1e3));
    return 0;
}
