#include "attention.h"

#include <cstring>
#include <cuda_pipeline.h>

namespace {

constexpr int kBc = 16;
constexpr int kThreadsPerBlock = 128;
constexpr int kBr = kThreadsPerBlock / 32 * 16;

__device__ __forceinline__ unsigned pair_bits(__half2 values) {
    const __half2_raw bits = values;
    return static_cast<unsigned>(bits.x) | (static_cast<unsigned>(bits.y) << 16);
}

__device__ __forceinline__ unsigned load_pair(const Fa2Input* values) {
    unsigned bits;
    memcpy(&bits, reinterpret_cast<const __half2*>(values), sizeof(bits));
    return bits;
}

__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    // One warp computes a 16 by 8 output tile from 16 products per entry.
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template<int d>
__device__ __forceinline__ void copy_kv(Fa2Input* tile, const Fa2Input* K, const Fa2Input* V,
                                       int N, int first_key) {
    #pragma unroll
    for (int i = threadIdx.x * 8; i < kBc * d; i += kThreadsPerBlock * 8) {
        const int key = first_key + i / d;
        const bool valid = key < N;
        const long long source = valid ? static_cast<long long>(key) * d + i % d : 0;
        __pipeline_memcpy_async(tile + i, K + source, 16, valid ? 0 : 16);
        __pipeline_memcpy_async(tile + kBc * d + i, V + source, 16, valid ? 0 : 16);
    }
    __pipeline_commit();
}

template<int d>
__global__ __launch_bounds__(kThreadsPerBlock) void flash_attention_v2_kernel(
    const Fa2Input* __restrict__ Q, const Fa2Input* __restrict__ K, const Fa2Input* __restrict__ V,
    float* __restrict__ O, int N, float scale, bool causal) {
    const long long offset = (static_cast<long long>(blockIdx.x) * gridDim.y + blockIdx.y) * N * d;
    Q += offset;
    K += offset;
    V += offset;
    O += offset;

    // Four neighboring lanes share two query rows in the MMA accumulator.
    const int group = (threadIdx.x % 32) / 4;
    const int pair = (threadIdx.x % 4) * 2;
    const int q_first = blockIdx.z * kBr + threadIdx.x / 32 * 16 + group;
    const int q_rows[2] = {q_first, q_first + 8};
    unsigned query[d / 16][4]{};
    #pragma unroll
    for (int part = 0; part < d / 16; ++part) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (q_rows[r] < N) {
                const Fa2Input* q = Q + static_cast<long long>(q_rows[r]) * d + part * 16 + pair;
                query[part][r] = load_pair(q);
                query[part][r + 2] = load_pair(q + 8);
            }
        }
    }

    // Keep one shared K/V buffer at d=128 and two at d=32/64.
    constexpr int buffers = d == 128 ? 1 : 2;
    extern __shared__ __align__(16) unsigned char storage[];
    auto* shared = reinterpret_cast<Fa2Input*>(storage);
    const int end = causal ? min(N, (static_cast<int>(blockIdx.z) + 1) * kBr) : N;
    const int tile_count = (end - 1) / kBc + 1;
    float running_max[2] = {-INFINITY, -INFINITY};
    float running_sum[2]{};
    float output[d / 8][4]{};

    copy_kv<d>(shared, K, V, N, 0);
    for (int tile = 0; tile < tile_count; ++tile) {
        __pipeline_wait_prior(0);
        __syncthreads();
        const Fa2Input* keys = shared + (tile % buffers) * 2 * kBc * d;
        const Fa2Input* values = keys + kBc * d;
        // Prefetch next K/V while the warp uses the current tile.
        if constexpr (buffers == 2) {
            if (tile + 1 < tile_count)
                copy_kv<d>(shared + ((tile + 1) % buffers) * 2 * kBc * d, K, V, N, (tile + 1) * kBc);
        }

        // Q times K transpose: two 8-key score fragments per warp.
        float scores[2][4]{};
        #pragma unroll
        for (int part = 0; part < d / 16; ++part) {
            #pragma unroll
            for (int slice = 0; slice < 2; ++slice) {
                const Fa2Input* k = keys + (slice * 8 + group) * d + part * 16 + pair;
                mma(scores[slice], query[part], load_pair(k), load_pair(k + 8));
            }
        }

        // Fold these scores into the running softmax for each query row.
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float tile_max = -INFINITY;
            #pragma unroll
            for (int slice = 0; slice < 2; ++slice) {
                #pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const int key = tile * kBc + slice * 8 + pair + x;
                    float& score = scores[slice][2 * r + x];
                    score = (q_rows[r] >= N || key >= N || (causal && key > q_rows[r]))
                        ? -INFINITY : score * scale;
                    tile_max = fmaxf(tile_max, score);
                }
            }
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 2, 4));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 1, 4));
            const float merged_max = fmaxf(running_max[r], tile_max);
            const float old_scale = running_max[r] == -INFINITY
                ? 0.0f : exp2f(running_max[r] - merged_max);

            float tile_sum = 0.0f;
            #pragma unroll
            for (int slice = 0; slice < 2; ++slice) {
                #pragma unroll
                for (int x = 0; x < 2; ++x) {
                    float& score = scores[slice][2 * r + x];
                    score = tile_max == -INFINITY ? 0.0f : exp2f(score - merged_max);
                    tile_sum += score;
                }
            }
            tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, 2, 4);
            tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, 1, 4);
            running_sum[r] = old_scale * running_sum[r] + tile_sum;
            running_max[r] = merged_max;

            #pragma unroll
            for (int part = 0; part < d / 8; ++part) {
                output[part][2 * r] *= old_scale;
                output[part][2 * r + 1] *= old_scale;
            }
        }

        // Pack the weights in registers for the tensor-core multiply by V.
        const unsigned weights[4] = {
            pair_bits(__floats2half2_rn(scores[0][0], scores[0][1])),
            pair_bits(__floats2half2_rn(scores[0][2], scores[0][3])),
            pair_bits(__floats2half2_rn(scores[1][0], scores[1][1])),
            pair_bits(__floats2half2_rn(scores[1][2], scores[1][3])),
        };
        #pragma unroll
        for (int part = 0; part < d / 8; ++part) {
            const Fa2Input* v = values + pair * d + part * 8 + group;
            const unsigned b0 = pair_bits(__halves2half2(v[0], v[d]));
            const unsigned b1 = pair_bits(__halves2half2(v[8 * d], v[9 * d]));
            mma(output[part], weights, b0, b1);
        }

        // Finish reading shared K/V before any warp overwrites it.
        __syncthreads();
        if constexpr (buffers == 1) {
            if (tile + 1 < tile_count)
                copy_kv<d>(shared, K, V, N, (tile + 1) * kBc);
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (q_rows[r] < N && running_sum[r] > 0.0f) {
            float* row = O + static_cast<long long>(q_rows[r]) * d + pair;
            const float inv_sum = 1.0f / running_sum[r];
            #pragma unroll
            for (int part = 0; part < d / 8; ++part) {
                row[part * 8] = output[part][2 * r] * inv_sum;
                row[part * 8 + 1] = output[part][2 * r + 1] * inv_sum;
            }
        }
    }
}

}  // namespace

bool flash_v2_supported(int d) {
    return d == 32 || d == 64 || d == 128;
}

void launch_flash_attention_v2(const Fa2Input* Q, const Fa2Input* K, const Fa2Input* V,
                               float* O, const AttnShape& s) {
    const dim3 grid(s.B, s.H, (s.N - 1) / kBr + 1);
    const size_t shared_bytes = (s.d == 128 ? 1 : 2) * 2 * kBc * s.d * sizeof(Fa2Input);
    const float scale = (1.0f / sqrtf(static_cast<float>(s.d))) * 1.4426950408889634f;
    switch (s.d) {
        case 32:
            flash_attention_v2_kernel<32><<<grid, kThreadsPerBlock, shared_bytes>>>(Q, K, V, O, s.N, scale, s.causal);
            break;
        case 64:
            flash_attention_v2_kernel<64><<<grid, kThreadsPerBlock, shared_bytes>>>(Q, K, V, O, s.N, scale, s.causal);
            break;
        case 128:
            flash_attention_v2_kernel<128><<<grid, kThreadsPerBlock, shared_bytes>>>(Q, K, V, O, s.N, scale, s.causal);
            break;
        default:
            fprintf(stderr, "flash v2: supported head dimensions are 32, 64, and 128 (got %d).\n", s.d);
            exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaGetLastError());
}
