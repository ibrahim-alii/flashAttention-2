#include "attention.h"

#include <cfloat>
#include <cuda_pipeline.h>

namespace {

constexpr int kBc = 32;
// Each half warp owns two query rows.
constexpr int kRowsPerGroup = 2;
constexpr int kLanesPerGroup = 16;
constexpr int kWarpsPerBlock = 8;
constexpr int kBr = kRowsPerGroup * kWarpsPerBlock * (32 / kLanesPerGroup);
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;

// logits use base 2, so the exponential needs no per-weight base conversion.
__device__ float fast_exp2(float value) {
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}

// each half warp reduces its own queries without exchanging values with the other half.
__device__ float group_sum(float value) {
    for (int offset = kLanesPerGroup / 2; offset > 0; offset /= 2)
        value += __shfl_xor_sync(0xffffffff, value, offset, kLanesPerGroup);
    return value;
}

template<int d>
__device__ __forceinline__ void copy_kv_tile_async(Fa2Input* destination,
                                                  const Fa2Input* K, const Fa2Input* V,
                                                  long long offset, int N, int tile_idx) {
    Fa2Input* k_tile = destination;
    Fa2Input* v_tile = destination + kBc * d;
    constexpr int copy_elems = 16 / sizeof(Fa2Input);
    #pragma unroll
    for (int idx = threadIdx.x * copy_elems; idx < kBc * d; idx += kThreadsPerBlock * copy_elems) {
        const int row = tile_idx * kBc + idx / d;
        const int x = idx % d;
        const bool valid = row < N;
        // Invalid rows use a valid source address and zero-fill the whole copy.
        const long long source = valid ? offset + static_cast<long long>(row) * d + x : offset;
        const size_t zero_bytes = valid ? 0 : 16;
        __pipeline_memcpy_async(k_tile + idx, K + source, 16, zero_bytes);
        __pipeline_memcpy_async(v_tile + idx, V + source, 16, zero_bytes);
    }
    __pipeline_commit();
}

// Constant dimensions and unrolled array access let the compiler retain fragments in registers.
template<int d>
__global__ __launch_bounds__(kThreadsPerBlock, 2) void flash_attention_v2_kernel(const Fa2Input* __restrict__ Q,
                                          const Fa2Input* __restrict__ K,
                                          const Fa2Input* __restrict__ V,
                                          float* __restrict__ O,
                                          int N, float scale, int causal) {
    const int tid = threadIdx.x;
    const int group = tid / kLanesPerGroup;
    const int lane = tid % kLanesPerGroup;
    const int q_tile = blockIdx.z;
    const int q_first = q_tile * kBr + group * kRowsPerGroup;
    const int bh = blockIdx.x * gridDim.y + blockIdx.y;
    const long long qkv_off = static_cast<long long>(bh) * N * d;

    constexpr int buffers = d == 128 ? 1 : 2;
    extern __shared__ __align__(16) unsigned char storage[];
    auto* smem = reinterpret_cast<Fa2Input*>(storage);

    constexpr int fragments = d / kLanesPerGroup;
    float q_fragment[kRowsPerGroup][fragments]{};
    float o_fragment[kRowsPerGroup][fragments]{};
    float running_max[kRowsPerGroup];
    float running_sum[kRowsPerGroup]{};
    #pragma unroll
    for (int r = 0; r < kRowsPerGroup; ++r) {
        const int q_row = q_first + r;
        running_max[r] = -INFINITY;
        if (q_row < N) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                const int x = f * kLanesPerGroup + lane;
                q_fragment[r][f] = Q[qkv_off + static_cast<long long>(q_row) * d + x];
            }
        }
    }

    // No query in this block can attend beyond its last valid row.
    const int q_end = min(N, (q_tile + 1) * kBr);
    const int k_end = causal ? q_end : N;
    const int k_tiles = (k_end + kBc - 1) / kBc;

    copy_kv_tile_async<d>(smem, K, V, qkv_off, N, 0);
    for (int k_tile_idx = 0; k_tile_idx < k_tiles; ++k_tile_idx) {
        __pipeline_wait_prior(0);
        __syncthreads();
        Fa2Input* k_tile = smem + (k_tile_idx % buffers) * 2 * kBc * d;
        Fa2Input* v_tile = k_tile + kBc * d;
        if constexpr (buffers == 2) {
            if (k_tile_idx + 1 < k_tiles) {
                // Fetch into the other buffer while this tile is consumed.
                Fa2Input* next = smem + ((k_tile_idx + 1) & 1) * 2 * kBc * d;
                copy_kv_tile_async<d>(next, K, V, qkv_off, N, k_tile_idx + 1);
            }
        }

        float scores[kRowsPerGroup][kBc];
        float tile_max[kRowsPerGroup];
        #pragma unroll
        for (int r = 0; r < kRowsPerGroup; ++r)
            tile_max[r] = -INFINITY;
        #pragma unroll
        for (int y = 0; y < kBc; ++y) {
            const int k_row = k_tile_idx * kBc + y;
            float dot[kRowsPerGroup]{};
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                // Reuse this key value across the warp's query rows.
                const float key = k_tile[y * d + f * kLanesPerGroup + lane];
                #pragma unroll
                for (int r = 0; r < kRowsPerGroup; ++r)
                    dot[r] += q_fragment[r][f] * key;
            }
            #pragma unroll
            for (int r = 0; r < kRowsPerGroup; ++r) {
                const int q_row = q_first + r;
                float score = group_sum(dot[r]);

                // Keep row-level masking for the diagonal and partial tiles.
                score = (q_row >= N || k_row >= N || (causal && k_row > q_row))
                    ? -INFINITY : score * scale;
                scores[r][y] = score;
                tile_max[r] = fmaxf(tile_max[r], score);
            }
        }

        float old_scale[kRowsPerGroup];
        #pragma unroll
        for (int r = 0; r < kRowsPerGroup; ++r) {
            const float merged_max = fmaxf(running_max[r], tile_max[r]);
            old_scale[r] = (running_max[r] == -INFINITY) ? 0.0f
                : fast_exp2(running_max[r] - merged_max);
            float tile_sum = 0.0f;
            // Fully masked rows keep zero weights even when their running maximum is finite.
            if (tile_max[r] != -INFINITY) {
                #pragma unroll
                for (int y = 0; y < kBc; ++y) {
                    const float weight = fast_exp2(scores[r][y] - merged_max);
                    scores[r][y] = weight;
                    tile_sum += weight;
                }
            } else {
                #pragma unroll
                for (int y = 0; y < kBc; ++y)
                    scores[r][y] = 0.0f;
            }
            running_sum[r] = old_scale[r] * running_sum[r] + tile_sum;
            running_max[r] = merged_max;
        }

        float weighted_v[kRowsPerGroup][fragments]{};
        #pragma unroll
        for (int y = 0; y < kBc; ++y) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                // Reuse this value across all output rows owned by the warp.
                const float value = v_tile[y * d + f * kLanesPerGroup + lane];
                #pragma unroll
                for (int r = 0; r < kRowsPerGroup; ++r)
                    weighted_v[r][f] += scores[r][y] * value;
            }
        }
        #pragma unroll
        for (int r = 0; r < kRowsPerGroup; ++r) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f)
                o_fragment[r][f] = old_scale[r] * o_fragment[r][f] + weighted_v[r][f];
        }

        // Finish consuming this buffer before it is reused.
        __syncthreads();
        if constexpr (buffers == 1) {
            // d=128 keeps one buffer after the two-buffer trial regressed.
            if (k_tile_idx + 1 < k_tiles)
                copy_kv_tile_async<d>(smem, K, V, qkv_off, N, k_tile_idx + 1);
        }
    }

    #pragma unroll
    for (int r = 0; r < kRowsPerGroup; ++r) {
        const int q_row = q_first + r;
        if (q_row < N && running_sum[r] > 0.0f) {
            const float inv_sum = 1.0f / running_sum[r];
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                const int x = f * kLanesPerGroup + lane;
                O[qkv_off + static_cast<long long>(q_row) * d + x] = o_fragment[r][f] * inv_sum;
            }
        }
    }
}

}  // namespace

bool flash_v2_supported(int d) {
    return d == 32 || d == 64 || d == 128;
}

void launch_flash_attention_v2(const Fa2Input* dQ, const Fa2Input* dK, const Fa2Input* dV,
                               float* dO, const AttnShape& s) {
    if (!flash_v2_supported(s.d)) {
        fprintf(stderr, "flash v2: supported head dimensions are 32, 64, and 128 (got %d).\n", s.d);
        exit(EXIT_FAILURE);
    }

    const int q_tiles = (s.N + kBr - 1) / kBr;
    const int buffers = s.d == 128 ? 1 : 2;
    const size_t smem_bytes = static_cast<size_t>(buffers * 2 * kBc * s.d) * sizeof(Fa2Input);
    const dim3 grid(s.B, s.H, q_tiles);
    const dim3 block(kThreadsPerBlock);
    const float scale = (1.0f / sqrtf(static_cast<float>(s.d))) * 1.4426950408889634f;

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
