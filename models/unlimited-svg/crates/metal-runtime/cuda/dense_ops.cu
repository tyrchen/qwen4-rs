#include "common.cuh"

// ============================================================================
// Unlimited-SVG Dense BF16 GEMV/GEMM & Affine Q8/Q4 Quantization/Matvec Kernels
// High-bandwidth vectorized loads + SM80+ Tensor Core mma.sync.m16n8k16
// ============================================================================

struct DenseParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
};

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G; // group size (64)
};

struct RequantParams {
    uint rows;
    uint cols; // multiple of 64
};

namespace usvg_dense_detail {

__device__ __forceinline__ void load_bf16x8(
    const bf16_t* p,
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7
) {
    const float4 a = bf16x4_to_f32x4(p);
    const float4 b = bf16x4_to_f32x4(p + 4);
    v0 = a.x; v1 = a.y; v2 = a.z; v3 = a.w;
    v4 = b.x; v5 = b.y; v6 = b.z; v7 = b.w;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gemm_mma_32x32x32(
    const ushort* sA,
    const ushort* sB,
    uint stride_k,
    uint sg_m,
    uint sg_n,
    uint lane,
    float (&c0)[4],
    float (&c1)[4]
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint a_r0 = sg_m * 16u + gid;
    const uint a_r1 = a_r0 + 8u;
    const uint b_r0 = sg_n * 16u + gid;
    const uint b_r1 = b_r0 + 8u;

#pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 16u) {
        const uint k0 = kk + tid4 * 2u;
        const uint k1 = k0 + 8u;

        uint a[4];
        a[0] = tensa_pack_bf16x2(sA[a_r0 * stride_k + k0], sA[a_r0 * stride_k + k0 + 1u]);
        a[1] = tensa_pack_bf16x2(sA[a_r1 * stride_k + k0], sA[a_r1 * stride_k + k0 + 1u]);
        a[2] = tensa_pack_bf16x2(sA[a_r0 * stride_k + k1], sA[a_r0 * stride_k + k1 + 1u]);
        a[3] = tensa_pack_bf16x2(sA[a_r1 * stride_k + k1], sA[a_r1 * stride_k + k1 + 1u]);

        uint b0[2];
        b0[0] = tensa_pack_bf16x2(sB[b_r0 * stride_k + k0], sB[b_r0 * stride_k + k0 + 1u]);
        b0[1] = tensa_pack_bf16x2(sB[b_r0 * stride_k + k1], sB[b_r0 * stride_k + k1 + 1u]);
        tensa_mma_m16n8k16_bf16(c0, a, b0, c0);

        uint b1[2];
        b1[0] = tensa_pack_bf16x2(sB[b_r1 * stride_k + k0], sB[b_r1 * stride_k + k0 + 1u]);
        b1[1] = tensa_pack_bf16x2(sB[b_r1 * stride_k + k1], sB[b_r1 * stride_k + k1 + 1u]);
        tensa_mma_m16n8k16_bf16(c1, a, b1, c1);
    }
}
#endif

}  // namespace usvg_dense_detail

// ---------------------------------------------------------------------------
// 1. High-bandwidth BF16 GEMV: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    Grid (threads): (32, ceil(N / 4), M), Block: (32, 1..4, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL bf16_gemv(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W,
    const bf16_t* bias,
    bf16_t* Y,
    DenseParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint n0 = gid.y * NR;
    const uint m = gid.z;
    if (n0 >= p.N || m >= p.M) return;

    const bf16_t* xm = X + static_cast<ulong>(m) * static_cast<ulong>(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    const bf16_t* w_rows[NR];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        w_rows[r] = W + static_cast<ulong>(min(n0 + r, p.N - 1u)) * static_cast<ulong>(p.K);
    }

    const bool vec8 = ((p.K & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xm) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(w_rows[0]) & 7u) == 0u);
    const uint k_vec_end = vec8 ? ((p.K / 256u) * 256u) : 0u;

    for (uint k = lane * 8u; k < k_vec_end; k += 256u) {
        float xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7;
        usvg_dense_detail::load_bf16x8(xm + k, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            float wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7;
            usvg_dense_detail::load_bf16x8(w_rows[r] + k, wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7);
            acc[r] = fmaf(xv0, wv0, fmaf(xv1, wv1, fmaf(xv2, wv2,
                     fmaf(xv3, wv3, fmaf(xv4, wv4, fmaf(xv5, wv5,
                     fmaf(xv6, wv6, fmaf(xv7, wv7, acc[r]))))))));
        }
    }

    for (uint k = k_vec_end + lane; k < p.K; k += 32u) {
        const float xv = bf16_to_f32(__ldg(xm + k));
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            acc[r] = fmaf(xv, bf16_to_f32(__ldg(w_rows[r] + k)), acc[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0u && n < p.N) {
            if (p.has_bias != 0u) {
                val += bf16_to_f32(bias[n]);
            }
            Y[static_cast<ulong>(m) * static_cast<ulong>(p.N) + static_cast<ulong>(n)] =
                f32_to_bf16(val);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Tiled BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    SM80+ BF16 Tensor Core MMA (32x32x32) with < SM80 tiled fallback.
//    Grid (blocks): (ceil(N / 32), ceil(M / 32), 1), Block: (32, 4, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL bf16_gemm(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W,
    const bf16_t* bias,
    bf16_t* Y,
    DenseParams p
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 40u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();

    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
#else
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif

    const bool x_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(X) & 15u) == 0u);
    const bool w_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(W) & 15u) == 0u);

    const uint r = tid >> 2;
    const uint c = (tid & 3u) << 3;
    const uint gr = row0 + r;
    const uint gc = col0 + r;

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);

        ushort* dst_a = sA + r * BK_PAD + c;
        if (gr < p.M) {
            const bf16_t* xp = X + static_cast<ulong>(gr) * static_cast<ulong>(p.K) + (k0 + c);
            if (full_k && x_vec) {
                *reinterpret_cast<uint4*>(dst_a) = __ldg(reinterpret_cast<const uint4*>(xp));
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dst_a[i] = (k0 + c + i < p.K) ? __ldg(xp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
        }

        ushort* dst_b = sB + r * BK_PAD + c;
        if (gc < p.N) {
            const bf16_t* wp = W + static_cast<ulong>(gc) * static_cast<ulong>(p.K) + (k0 + c);
            if (full_k && w_vec) {
                *reinterpret_cast<uint4*>(dst_b) = __ldg(reinterpret_cast<const uint4*>(wp));
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    dst_b[i] = (k0 + c + i < p.K) ? __ldg(wp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_b) = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        usvg_dense_detail::gemm_mma_32x32x32(sA, sB, BK_PAD, sg_m, sg_n, lane, c0, c1);
#else
        const uint r_base = (tid / 16u) * 4u;
        const uint c_base = (tid % 16u) * 2u;
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = bf16_to_f32(sB[(c_base + 0u) * BK_PAD + kk]);
            const float b1 = bf16_to_f32(sB[(c_base + 1u) * BK_PAD + kk]);
#pragma unroll
            for (uint dr = 0u; dr < 4u; ++dr) {
                const float av = bf16_to_f32(sA[(r_base + dr) * BK_PAD + kk]);
                acc[dr * 2u + 0u] = fmaf(av, b0, acc[dr * 2u + 0u]);
                acc[dr * 2u + 1u] = fmaf(av, b1, acc[dr * 2u + 1u]);
            }
        }
#endif
        __syncthreads();
    }

    auto write_elem = [&](uint rr, uint cc, float v) {
        if (rr < p.M && cc < p.N) {
            if (p.has_bias != 0u) v += bf16_to_f32(__ldg(bias + cc));
            Y[static_cast<ulong>(rr) * static_cast<ulong>(p.N) + static_cast<ulong>(cc)] =
                f32_to_bf16(v);
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = row0 + sg_m * 16u + gid;
    const uint r1 = r0 + 8u;
    const uint c_base0 = col0 + sg_n * 16u + tid4 * 2u;
    const uint c_base1 = c_base0 + 8u;
    write_elem(r0, c_base0,      c0[0]);
    write_elem(r0, c_base0 + 1u, c0[1]);
    write_elem(r1, c_base0,      c0[2]);
    write_elem(r1, c_base0 + 1u, c0[3]);
    write_elem(r0, c_base1,      c1[0]);
    write_elem(r0, c_base1 + 1u, c1[1]);
    write_elem(r1, c_base1,      c1[2]);
    write_elem(r1, c_base1 + 1u, c1[3]);
#else
    const uint r_base = row0 + (tid / 16u) * 4u;
    const uint c_base = col0 + (tid % 16u) * 2u;
#pragma unroll
    for (uint dr = 0u; dr < 4u; ++dr) {
        write_elem(r_base + dr, c_base + 0u, acc[dr * 2u + 0u]);
        write_elem(r_base + dr, c_base + 1u, acc[dr * 2u + 1u]);
    }
#endif
}

// ---------------------------------------------------------------------------
// 3. Load-time GPU Affine Quantization (group_size = 64)
//    Grid (blocks): (N_groups, N_rows, 1), Block: (32, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL requantize_bf16_q8(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    uchar* q_out,
    bf16_t* scales_out,
    bf16_t* biases_out,
    RequantParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint g = tgid.x;
    const uint r = tgid.y;
    const uint n_groups = p.cols / 64u;
    if (g >= n_groups || r >= p.rows) return;

    const ulong base = static_cast<ulong>(r) * static_cast<ulong>(p.cols) + static_cast<ulong>(g) * 64ull;
    const float v0 = bf16_to_f32(src[base + lane * 2u]);
    const float v1 = bf16_to_f32(src[base + lane * 2u + 1u]);
    const float mn = simd_min(fminf(v0, v1));
    const float mx = simd_max(fmaxf(v0, v1));

    const float scale = (mx - mn) / 255.0f;
    const float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    const uchar q0 = static_cast<uchar>(fminf(fmaxf(rintf((v0 - mn) * inv_scale), 0.0f), 255.0f));
    const uchar q1 = static_cast<uchar>(fminf(fmaxf(rintf((v1 - mn) * inv_scale), 0.0f), 255.0f));

    q_out[base + lane * 2u] = q0;
    q_out[base + lane * 2u + 1u] = q1;
    if (lane == 0u) {
        const ulong gidx = static_cast<ulong>(r) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
        scales_out[gidx] = f32_to_bf16(scale);
        biases_out[gidx] = f32_to_bf16(mn);
    }
}

TENSA_KERNEL requantize_bf16_q4(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    uchar* q_out,
    bf16_t* scales_out,
    bf16_t* biases_out,
    RequantParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint g = tgid.x;
    const uint r = tgid.y;
    const uint n_groups = p.cols / 64u;
    if (g >= n_groups || r >= p.rows) return;

    const ulong base = static_cast<ulong>(r) * static_cast<ulong>(p.cols) + static_cast<ulong>(g) * 64ull;
    const float v0 = bf16_to_f32(src[base + lane * 2u]);
    const float v1 = bf16_to_f32(src[base + lane * 2u + 1u]);
    const float mn = simd_min(fminf(v0, v1));
    const float mx = simd_max(fmaxf(v0, v1));

    const float scale = (mx - mn) / 15.0f;
    const float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    const uchar q0 = static_cast<uchar>(fminf(fmaxf(rintf((v0 - mn) * inv_scale), 0.0f), 15.0f));
    const uchar q1 = static_cast<uchar>(fminf(fmaxf(rintf((v1 - mn) * inv_scale), 0.0f), 15.0f));

    q_out[static_cast<ulong>(r) * static_cast<ulong>(p.cols / 2u) + static_cast<ulong>(g) * 32ull + lane] =
        static_cast<uchar>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    if (lane == 0u) {
        const ulong gidx = static_cast<ulong>(r) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
        scales_out[gidx] = f32_to_bf16(scale);
        biases_out[gidx] = f32_to_bf16(mn);
    }
}

// ---------------------------------------------------------------------------
// 4. High-bandwidth Affine Quantized GEMV (Q8 & Q4, G = 64)
//    Grid (threads): (32, ceil(N / 4), M), Block: (32, 1..4, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL qmv_affine_8b(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* Y,
    QuantParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint n0 = gid.y * NR;
    const uint m = gid.z;
    if (n0 >= p.N || m >= p.M) return;

    const uint n_groups = p.K / 64u;
    const bf16_t* xm = X + static_cast<ulong>(m) * static_cast<ulong>(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint sub = (lane & 7u) * 8u;
        const uint k = g * 64u + sub;
        float xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7;
        usvg_dense_detail::load_bf16x8(xm + k, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
        const float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint row = min(n0 + r, p.N - 1u);
            const uint2 packed = __ldg(reinterpret_cast<const uint2*>(
                W_q + static_cast<ulong>(row) * static_cast<ulong>(p.K) + static_cast<ulong>(k)
            ));
            const float dot = fmaf(xv0, float(packed.x & 0xffu),
                              fmaf(xv1, float((packed.x >> 8) & 0xffu),
                              fmaf(xv2, float((packed.x >> 16) & 0xffu),
                              fmaf(xv3, float(packed.x >> 24),
                              fmaf(xv4, float(packed.y & 0xffu),
                              fmaf(xv5, float((packed.y >> 8) & 0xffu),
                              fmaf(xv6, float((packed.y >> 16) & 0xffu),
                                   xv7 * float(packed.y >> 24))))))));
            const ulong gidx = static_cast<ulong>(row) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
            acc[r] = fmaf(bf16_to_f32(__ldg(scales + gidx)), dot,
                          fmaf(bf16_to_f32(__ldg(biases + gidx)), xsum, acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0u && n < p.N) {
            Y[static_cast<ulong>(m) * static_cast<ulong>(p.N) + static_cast<ulong>(n)] =
                f32_to_bf16(val);
        }
    }
}

TENSA_KERNEL qmv_affine_4b(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* Y,
    QuantParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint n0 = gid.y * NR;
    const uint m = gid.z;
    if (n0 >= p.N || m >= p.M) return;

    const uint n_groups = p.K / 64u;
    const uint k_bytes = p.K / 2u;
    const bf16_t* xm = X + static_cast<ulong>(m) * static_cast<ulong>(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint sub = (lane & 7u) * 8u;
        const uint k = g * 64u + sub;
        float xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7;
        usvg_dense_detail::load_bf16x8(xm + k, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
        const float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint row = min(n0 + r, p.N - 1u);
            const uint packed = __ldg(reinterpret_cast<const uint*>(
                W_q + static_cast<ulong>(row) * static_cast<ulong>(k_bytes) + static_cast<ulong>(k >> 1)
            ));
            const float dot = fmaf(xv0, float( packed        & 0xFu),
                              fmaf(xv1, float((packed >>  4) & 0xFu),
                              fmaf(xv2, float((packed >>  8) & 0xFu),
                              fmaf(xv3, float((packed >> 12) & 0xFu),
                              fmaf(xv4, float((packed >> 16) & 0xFu),
                              fmaf(xv5, float((packed >> 20) & 0xFu),
                              fmaf(xv6, float((packed >> 24) & 0xFu),
                                   xv7 * float((packed >> 28) & 0xFu))))))));
            const ulong gidx = static_cast<ulong>(row) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
            acc[r] = fmaf(bf16_to_f32(__ldg(scales + gidx)), dot,
                          fmaf(bf16_to_f32(__ldg(biases + gidx)), xsum, acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0u && n < p.N) {
            Y[static_cast<ulong>(m) * static_cast<ulong>(p.N) + static_cast<ulong>(n)] =
                f32_to_bf16(val);
        }
    }
}
