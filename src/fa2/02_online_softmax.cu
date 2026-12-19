#include "attention.h"

#include <cfloat>

namespace {

constexpr int kBr = 8;
constexpr int kBc = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

// Constant dimensions and unrolled array access let the compiler retain fragments in registers.
template<int d>
__global__ void flash_attention_v2_kernel(const float* __restrict__ Q,
                                          const float* __restrict__ K,
                                          const float* __restrict__ V,
                                          float* __restrict__ O,
                                          int N, float scale, int causal) {
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int q_tile = blockIdx.z;
    const int q_row = q_tile * kBr + warp;
    const int bh = blockIdx.x * gridDim.y + blockIdx.y;
    const long long qkv_off = static_cast<long long>(bh) * N * d;

    extern __shared__ float smem[];
    float* k_tile = smem;
    float* v_tile = k_tile + kBc * d;

    constexpr int fragments = d / 32;
    float q_fragment[fragments]{};
    float o_fragment[fragments]{};
    const bool valid_q = q_row < N;
    if (valid_q) {
        #pragma unroll
        for (int f = 0; f < fragments; ++f) {
            const int x = f * 32 + lane;
            q_fragment[f] = Q[qkv_off + static_cast<long long>(q_row) * d + x];
        }
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    const int k_tiles = (N + kBc - 1) / kBc;

    for (int k_tile_idx = 0; k_tile_idx < k_tiles; ++k_tile_idx) {
        // Cooperatively stage one K/V tile for all eight independent query warps.
        for (int idx = tid; idx < kBc * d; idx += kThreadsPerBlock) {
            const int tile_row = idx / d;
            const int x = idx - tile_row * d;
            const int k_row = k_tile_idx * kBc + tile_row;
            const bool valid_k = k_row < N;
            k_tile[idx] = valid_k ? K[qkv_off + static_cast<long long>(k_row) * d + x] : 0.0f;
            v_tile[idx] = valid_k ? V[qkv_off + static_cast<long long>(k_row) * d + x] : 0.0f;
        }
        __syncthreads();

        float scores[kBc];
        float tile_max = -INFINITY;
        #pragma unroll
        for (int y = 0; y < kBc; ++y) {
            const int k_row = k_tile_idx * kBc + y;
            float dot = 0.0f;
            #pragma unroll
            for (int f = 0; f < fragments; ++f)
                dot += q_fragment[f] * k_tile[y * d + f * 32 + lane];
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffff, dot, 0);

            // The baseline masks every tile elementwise; tile pruning is an optimization.
            const float score = (!valid_q || k_row >= N || (causal && k_row > q_row))
                ? -INFINITY : dot * scale;
            scores[y] = score;
            tile_max = fmaxf(tile_max, score);
        }

        // Use the new maximum to exponentiate each score once.
        const float merged_max = fmaxf(running_max, tile_max);
        const float old_scale = (running_max == -INFINITY) ? 0.0f
            : __expf(running_max - merged_max);

        float tile_sum = 0.0f;
        // Fully masked tiles keep zero weights even when the running maximum is finite.
        if (tile_max != -INFINITY) {
            #pragma unroll
            for (int y = 0; y < kBc; ++y) {
                const float weight = __expf(scores[y] - merged_max);
                scores[y] = weight;
                tile_sum += weight;
            }
        } else {
            #pragma unroll
            for (int y = 0; y < kBc; ++y)
                scores[y] = 0.0f;
        }

        #pragma unroll
        for (int f = 0; f < fragments; ++f) {
            float weighted_v = 0.0f;
            #pragma unroll
            for (int y = 0; y < kBc; ++y)
                weighted_v += scores[y] * v_tile[y * d + f * 32 + lane];
            o_fragment[f] = old_scale * o_fragment[f] + weighted_v;
        }
        running_sum = old_scale * running_sum + tile_sum;
        running_max = merged_max;

        // All warps must finish consuming shared K/V before the next tile overwrites it.
        __syncthreads();
    }

    if (valid_q && running_sum > 0.0f) {
        const float inv_sum = 1.0f / running_sum;
        #pragma unroll
        for (int f = 0; f < fragments; ++f) {
            const int x = f * 32 + lane;
            O[qkv_off + static_cast<long long>(q_row) * d + x] = o_fragment[f] * inv_sum;
        }
    }
}

}  // namespace

bool flash_v2_supported(int d) {
    return d == 32 || d == 64 || d == 128;
}

void launch_flash_attention_v2(const float* dQ, const float* dK, const float* dV,
                               float* dO, const AttnShape& s) {
    if (!flash_v2_supported(s.d)) {
        fprintf(stderr, "flash v2: supported head dimensions are 32, 64, and 128 (got %d).\n", s.d);
        exit(EXIT_FAILURE);
    }

    const int q_tiles = (s.N + kBr - 1) / kBr;
    const size_t smem_bytes = static_cast<size_t>(2 * kBc * s.d) * sizeof(float);
    const dim3 grid(s.B, s.H, q_tiles);
    const dim3 block(kThreadsPerBlock);
    const float scale = 1.0f / sqrtf(static_cast<float>(s.d));

    switch (s.d) {
        case 32:
            flash_attention_v2_kernel<32><<<grid, block, smem_bytes>>>(
                dQ, dK, dV, dO, s.N, scale, s.causal ? 1 : 0);
            break;
        case 64:
            flash_attention_v2_kernel<64><<<grid, block, smem_bytes>>>(
                dQ, dK, dV, dO, s.N, scale, s.causal ? 1 : 0);
            break;
        case 128:
            flash_attention_v2_kernel<128><<<grid, block, smem_bytes>>>(
                dQ, dK, dV, dO, s.N, scale, s.causal ? 1 : 0);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}
