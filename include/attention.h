#pragma once

#include "common.h"

#ifdef FA2_FP16_INPUTS
#include <cuda_fp16.h>
using Fa2Input = __half;
#else
using Fa2Input = float;
#endif

void launch_naive_attention(const float* dQ, const float* dK, const float* dV,
                            float* dO, float* S_scratch, const AttnShape& shape);

void launch_flash_attention_v1(const float* dQ, const float* dK, const float* dV,
                               float* dO, float* dl, float* dm, const AttnShape& shape);

bool flash_v1_shared_mem_ok(int d, size_t* bytes_out, size_t* limit_out);

void launch_flash_attention_v2(const Fa2Input* dQ, const Fa2Input* dK, const Fa2Input* dV,
                               float* dO, const AttnShape& shape);

bool flash_v2_supported(int d);
