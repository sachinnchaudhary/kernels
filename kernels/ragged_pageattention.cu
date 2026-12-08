//Sustained DRAM Bandwidth: 104.77 GB/s which is target roofline.  
//reported stats: 
// Max Absolute Error vs CPU: 
// Avg Cold-L2 Kernel Time: 
// Achieved Cold-L2 Bandwidth: 

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <numeric>
#include <random>

#define CHECK_CUDA(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                     \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void prefetch_kv_page(
    __half* s_K_stage,
    __half* s_V_stage,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    int phys_page,
    int kv_head
) {
    size_t kv_base = ((size_t)phys_page * 4 + kv_head) * (16 * 128);
    int elem0 = threadIdx.x * 8;
    int elem1 = (threadIdx.x + 128) * 8;
    cp_async_ca_16(s_K_stage + elem0, K_cache + kv_base + elem0);
    cp_async_ca_16(s_K_stage + elem1, K_cache + kv_base + elem1);
    cp_async_ca_16(s_V_stage + elem0, V_cache + kv_base + elem0);
    cp_async_ca_16(s_V_stage + elem1, V_cache + kv_base + elem1);
    cp_async_commit();
}

template <int SPLIT_PAGES>
__global__ void paged_attn_splitkv(
    const __half* __restrict__ Q,          // [B, 16, 128]
    const __half* __restrict__ K_cache,    // [total_pages, 4, 16, 128]
    const __half* __restrict__ V_cache,    // [total_pages, 4, 16, 128]
    const int* __restrict__ block_table,   // [B, max_pages_per_seq]
    const int* __restrict__ seq_lens,      // [B]
    float* __restrict__ partial_m,         // [B, 16, max_splits]
    float* __restrict__ partial_l,         // [B, 16, max_splits]
    float* __restrict__ partial_acc,       // [B, 16, max_splits, 128]
    int max_pages_per_seq,
    int max_splits
) {
    const int req      = blockIdx.x;
    const int kv_head  = blockIdx.y;
    const int split_id = blockIdx.z;

    const int seq_len = seq_lens[req];
    const int total_pages = (seq_len + 15) / 16;
    const int start_page  = split_id * SPLIT_PAGES;
    if (start_page >= total_pages) return; // early exit for short sequences

    const int end_page = min(total_pages, start_page + SPLIT_PAGES);
    const int warp_id  = threadIdx.x >> 5;
    const int lane_id  = threadIdx.x & 31;
    const int q_head   = kv_head * 4 + warp_id;
    const int d_start  = lane_id * 4;

    // 2 stages x (4 KB K + 4 KB V) = 16 KB SMEM per block
    __shared__ __align__(16) __half s_K[2][16 * 128];
    __shared__ __align__(16) __half s_V[2][16 * 128];

    // Load Q into registers once
    uint2 q_u2 = *reinterpret_cast<const uint2*>(Q + (req * 16 + q_head) * 128 + d_start);
    const __half* q_h = reinterpret_cast<const __half*>(&q_u2);
    float q_reg[4] = {
        __half2float(q_h[0]), __half2float(q_h[1]),
        __half2float(q_h[2]), __half2float(q_h[3])
    };

    // Prime Stage 0 with first logical page in this split
    int first_phys = block_table[req * max_pages_per_seq + start_page];
    prefetch_kv_page(s_K[0], s_V[0], K_cache, V_cache, first_phys, kv_head);

    float m = -INFINITY;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float scale = 0.08838834764f; // 1 / sqrt(128)

    int stage = 0;
    for (int p = start_page; p < end_page; ++p) {
      
        if (p + 1 < end_page) {
            int next_phys = block_table[req * max_pages_per_seq + (p + 1)];
            prefetch_kv_page(s_K[stage ^ 1], s_V[stage ^ 1], K_cache, V_cache, next_phys, kv_head);
            cp_async_wait<1>(); 
        } else {
            cp_async_wait<0>(); 
        }
        __syncthreads();

        int valid_tokens = min(16, seq_len - p * 16);
        for (int t = 0; t < valid_tokens; ++t) {
            uint2 k_u2 = *reinterpret_cast<const uint2*>(&s_K[stage][t * 128 + d_start]);
            const __half* k_h = reinterpret_cast<const __half*>(&k_u2);

            float dot = q_reg[0] * __half2float(k_h[0])
                      + q_reg[1] * __half2float(k_h[1])
                      + q_reg[2] * __half2float(k_h[2])
                      + q_reg[3] * __half2float(k_h[3]);

            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
            }

            float score = dot * scale;
            float m_new = fmaxf(m, score);
            float alpha = (m_new == -INFINITY) ? 0.0f : expf(m - m_new);
            float beta  = (m_new == -INFINITY) ? 0.0f : expf(score - m_new);

            l = l * alpha + beta;
            m = m_new;

            uint2 v_u2 = *reinterpret_cast<const uint2*>(&s_V[stage][t * 128 + d_start]);
            const __half* v_h = reinterpret_cast<const __half*>(&v_u2);

            acc[0] = acc[0] * alpha + beta * __half2float(v_h[0]);
            acc[1] = acc[1] * alpha + beta * __half2float(v_h[1]);
            acc[2] = acc[2] * alpha + beta * __half2float(v_h[2]);
            acc[3] = acc[3] * alpha + beta * __half2float(v_h[3]);
        }

        __syncthreads(); 
        stage ^= 1;
    }

    // Store partial Online Softmax state for this split
    size_t split_idx = ((size_t)req * 16 + q_head) * max_splits + split_id;
    if (lane_id == 0) {
        partial_m[split_idx] = m;
        partial_l[split_idx] = l;
    }
    *reinterpret_cast<float4*>(partial_acc + split_idx * 128 + d_start) =
        make_float4(acc[0], acc[1], acc[2], acc[3]);
}

template <int SPLIT_PAGES>
__global__ void paged_attn_reduce(
    const float* __restrict__ partial_m,   // [B, 16, max_splits]
    const float* __restrict__ partial_l,   // [B, 16, max_splits]
    const float* __restrict__ partial_acc, // [B, 16, max_splits, 128]
    const int* __restrict__ seq_lens,      // [B]
    __half* __restrict__ output,           // [B, 16, 128]
    int max_splits
) {
    const int req     = blockIdx.x;
    const int q_head  = blockIdx.y;
    const int lane_id = threadIdx.x;
    const int d_start = lane_id * 4;

    const int seq_len = seq_lens[req];
    if (seq_len <= 0) return;

    const int total_pages = (seq_len + 15) / 16;
    const int num_splits  = (total_pages + SPLIT_PAGES - 1) / SPLIT_PAGES;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = 0; s < num_splits; ++s) {
        size_t split_idx = ((size_t)req * 16 + q_head) * max_splits + s;
        float m_s = partial_m[split_idx];
        float l_s = partial_l[split_idx];
        float4 a_s = *reinterpret_cast<const float4*>(partial_acc + split_idx * 128 + d_start);

        float m_new = fmaxf(m, m_s);
        float alpha = (m_new == -INFINITY) ? 0.0f : expf(m - m_new);
        float beta  = (m_new == -INFINITY) ? 0.0f : expf(m_s - m_new);

        l = l * alpha + l_s * beta;
        acc[0] = acc[0] * alpha + a_s.x * beta;
        acc[1] = acc[1] * alpha + a_s.y * beta;
        acc[2] = acc[2] * alpha + a_s.z * beta;
        acc[3] = acc[3] * alpha + a_s.w * beta;
        m = m_new;
    }

    float inv_l = (l == 0.0f) ? 0.0f : (1.0f / l);
    uint2 out_u2;
    __half* out_h = reinterpret_cast<__half*>(&out_u2);
    out_h[0] = __float2half(acc[0] * inv_l);
    out_h[1] = __float2half(acc[1] * inv_l);
    out_h[2] = __float2half(acc[2] * inv_l);
    out_h[3] = __float2half(acc[3] * inv_l);

    *reinterpret_cast<uint2*>(output + (req * 16 + q_head) * 128 + d_start) = out_u2;
}


void cpu_paged_attn_ref(
    const std::vector<__half>& h_Q,
    const std::vector<__half>& h_K,
    const std::vector<__half>& h_V,
    const std::vector<int>& h_block_table,
    const std::vector<int>& h_seq_lens,
    std::vector<float>& h_out_ref,
    int B, int max_pages_per_seq
) {
    const float scale = 1.0f / sqrtf(128.0f);
    for (int req = 0; req < B; ++req) {
        int seq_len = h_seq_lens[req];
        for (int q_head = 0; q_head < 16; ++q_head) {
            int kv_head = q_head / 4;
            std::vector<float> scores(seq_len);
            float max_s = -INFINITY;

            for (int tok = 0; tok < seq_len; ++tok) {
                int p = tok / 16;
                int t = tok % 16;
                int phys_page = h_block_table[req * max_pages_per_seq + p];
                size_t kv_off = ((size_t)phys_page * 4 + kv_head) * (16 * 128) + t * 128;

                float dot = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    dot += __half2float(h_Q[(req * 16 + q_head) * 128 + d]) *
                           __half2float(h_K[kv_off + d]);
                }
                scores[tok] = dot * scale;
                max_s = std::max(max_s, scores[tok]);
            }

            float sum_exp = 0.0f;
            for (int tok = 0; tok < seq_len; ++tok) {
                scores[tok] = expf(scores[tok] - max_s);
                sum_exp += scores[tok];
            }
            for (int d = 0; d < 128; ++d) {
                float acc = 0.0f;
                for (int tok = 0; tok < seq_len; ++tok) {
                    int p = tok / 16;
                    int t = tok % 16;
                    int phys_page = h_block_table[req * max_pages_per_seq + p];
                    size_t kv_off = ((size_t)phys_page * 4 + kv_head) * (16 * 128) + t * 128;
                    acc += (scores[tok] / sum_exp) * __half2float(h_V[kv_off + d]);
                }
                h_out_ref[(req * 16 + q_head) * 128 + d] = acc;
            }
        }
    }
}

float run_workload(const char* label, const std::vector<int>& seq_lens_vec, bool check_accuracy, float input_scale = 1.0f) {
    const int B = (int)seq_lens_vec.size();
    const int max_pages_per_seq = 256; // supports up to 4096 tokens/req
    constexpr int SPLIT_PAGES = 16;    // 16 pages * 16 tokens = 256 tokens per split
    const int max_splits = (max_pages_per_seq + SPLIT_PAGES - 1) / SPLIT_PAGES; // 16

    int total_pages = 0;
    for (int s : seq_lens_vec) total_pages += (s + 15) / 16;

    // Shuffle physical page IDs so memory accesses are truly non-contiguous
    std::vector<int> free_pages(total_pages);
    std::iota(free_pages.begin(), free_pages.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(free_pages.begin(), free_pages.end(), rng);

    std::vector<int> h_block_table(B * max_pages_per_seq, 0);
    int page_cursor = 0;
    for (int req = 0; req < B; ++req) {
        int np = (seq_lens_vec[req] + 15) / 16;
        for (int p = 0; p < np; ++p) {
            h_block_table[req * max_pages_per_seq + p] = free_pages[page_cursor++];
        }
    }

    size_t q_elems  = (size_t)B * 16 * 128;
    size_t kv_elems = (size_t)total_pages * 4 * 16 * 128;

    std::vector<__half> h_Q(q_elems), h_K(kv_elems), h_V(kv_elems), h_out(q_elems);
    for (size_t i = 0; i < q_elems; ++i)  h_Q[i] = __float2half((((int)(rng() % 100) - 50) / 50.0f) * input_scale);
    for (size_t i = 0; i < kv_elems; ++i) h_K[i] = __float2half((((int)(rng() % 100) - 50) / 50.0f) * input_scale);
    for (size_t i = 0; i < kv_elems; ++i) h_V[i] = __float2half(((int)(rng() % 100) - 50) / 50.0f);

    __half *d_Q, *d_K, *d_V, *d_out;
    int *d_block_table, *d_seq_lens;
    float *d_partial_m, *d_partial_l, *d_partial_acc;

    size_t split_meta_elems = (size_t)B * 16 * max_splits;
    size_t split_acc_elems  = split_meta_elems * 128;

    CHECK_CUDA(cudaMalloc(&d_Q, q_elems * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_K, kv_elems * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_V, kv_elems * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_out, q_elems * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_block_table, h_block_table.size() * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_seq_lens, B * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_partial_m, split_meta_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_partial_l, split_meta_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_partial_acc, split_acc_elems * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_Q, h_Q.data(), q_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_K, h_K.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_V, h_V.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_block_table, h_block_table.data(), h_block_table.size() * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_seq_lens, seq_lens_vec.data(), B * sizeof(int), cudaMemcpyHostToDevice));

    dim3 grid1(B, 4, max_splits); // (8, 4, 16) = 512 blocks across 16 SMs
    dim3 block1(128);             // 4 warps = 4 GQA query heads per KV head
    dim3 grid2(B, 16);            // 1 block per (req, q_head)
    dim3 block2(32);              // 1 warp = 32 lanes * 4 dims = 128 dims

    // Warmup
    for (int i = 0; i < 20; ++i) {
        paged_attn_splitkv<SPLIT_PAGES><<<grid1, block1>>>(
            d_Q, d_K, d_V, d_block_table, d_seq_lens,
            d_partial_m, d_partial_l, d_partial_acc, max_pages_per_seq, max_splits);
        paged_attn_reduce<SPLIT_PAGES><<<grid2, block2>>>(
            d_partial_m, d_partial_l, d_partial_acc, d_seq_lens, d_out, max_splits);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    if (check_accuracy) {
        CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        std::vector<float> h_out_ref(q_elems);
        cpu_paged_attn_ref(h_Q, h_K, h_V, h_block_table, seq_lens_vec, h_out_ref, B, max_pages_per_seq);
        float max_err = 0.0f;
        for (size_t i = 0; i < q_elems; ++i) {
            float val = __half2float(h_out[i]);
            if (isnan(val) || isinf(val)) {
                printf("[%s] ERROR: NaN/Inf detected at index %zu!\n", label, i);
                exit(1);
            }
            max_err = std::max(max_err, fabsf(val - h_out_ref[i]));
        }
        printf("[%s] Max Abs Error vs CPU: %f\n", label, max_err);
    }

    // Benchmark 200 iterations (Split-KV + Online Softmax Merge)
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    const int iters = 200;
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        paged_attn_splitkv<SPLIT_PAGES><<<grid1, block1>>>(
            d_Q, d_K, d_V, d_block_table, d_seq_lens,
            d_partial_m, d_partial_l, d_partial_acc, max_pages_per_seq, max_splits);
        paged_attn_reduce<SPLIT_PAGES><<<grid2, block2>>>(
            d_partial_m, d_partial_l, d_partial_acc, d_seq_lens, d_out, max_splits);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    float avg_us = (ms * 1000.0f) / iters;

    int total_tokens = std::accumulate(seq_lens_vec.begin(), seq_lens_vec.end(), 0);
    double kv_bytes = double(total_tokens) * 4 * 2 * 128 * 2;
    double eff_gbps = (kv_bytes / (avg_us * 1e-6)) / 1e9;
    printf("[%s] Avg Latency: %7.2f us | Effective KV BW: %6.2f GB/s\n", label, avg_us, eff_gbps);

    CHECK_CUDA(cudaFree(d_Q));
    CHECK_CUDA(cudaFree(d_K));
    CHECK_CUDA(cudaFree(d_V));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_block_table));
    CHECK_CUDA(cudaFree(d_seq_lens));
    CHECK_CUDA(cudaFree(d_partial_m));
    CHECK_CUDA(cudaFree(d_partial_l));
    CHECK_CUDA(cudaFree(d_partial_acc));
    return avg_us;
}

int main() {
    printf("=== Build 2 (Pass 2): Split-KV + cp.async + Online Softmax Merge ===\n");

    // 1. Edge cases: seq_len = 1, prime lengths (17, 97, 257), cross-split boundaries
    run_workload("Edge Cases (1, 17, 97, 257)", {1, 17, 97, 257, 16, 31, 63, 129}, true, 1.0f);

    // 2. Adversarial extreme logit magnitudes (tests FP32 Online Softmax overflow/underflow)
    run_workload("Extreme Logits (scale=50.0)", {1, 97, 513, 1024, 16, 33, 257, 4096}, true, 50.0f);

    // 3. Balanced vs. Ragged batch (same 4,544 total tokens)
    float t_balanced = run_workload("Balanced (568 x 8 = 4544)", {568, 568, 568, 568, 568, 568, 568, 568}, false, 1.0f);
    float t_ragged   = run_workload("Ragged (4096 + 64x7 = 4544)", {4096, 64, 64, 64, 64, 64, 64, 64}, true, 1.0f);

    printf("\nRagged vs Balanced Slowdown: %.2fx (Exit Gate Target: <= 1.15x)\n", t_ragged / t_balanced);
    return 0;
}