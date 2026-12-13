#include "common.cuh"

// ============================================================================
// Shared BF16 Dense, MLX Affine Q8/Q4, Embedding, Norm & Activation Kernels
// High-bandwidth vectorized loads + SM80+ Tensor Core mma.sync.m16n8k16
// ============================================================================

namespace tensa_bf16_detail {

// Shared-memory 32x32 BF16 tile GEMM core: computes Y[M, N] = sA @ sB^T using
// SM80+ BF16 Tensor Cores (mma.sync.m16n8k16) or register-blocked FP32 fallback.
// Caller fills sA[32][36] (BF16) and sB[32][36] (BF16) for each BK=32 tile.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gemm_tile_mma_32x32x32(
    const ushort* sA,
    const ushort* sB,
    uint stride_k,
    uint sg_m,
    uint sg_n,
    uint lane,
    float (&c0)[4],
    float (&c1)[4]
) {
    const uint gid = lane >> 2;        // 0..7
    const uint tid4 = lane & 3u;       // 0..3
    const uint a_r0 = sg_m * 16 + gid;
    const uint a_r1 = a_r0 + 8;
    const uint b_r0 = sg_n * 16 + gid;
    const uint b_r1 = b_r0 + 8;

#pragma unroll
    for (uint kk = 0; kk < 32; kk += 16) {
        const uint k0 = kk + tid4 * 2;
        const uint k1 = k0 + 8;

        uint a[4];
        a[0] = tensa_pack_bf16x2(sA[a_r0 * stride_k + k0], sA[a_r0 * stride_k + k0 + 1]);
        a[1] = tensa_pack_bf16x2(sA[a_r1 * stride_k + k0], sA[a_r1 * stride_k + k0 + 1]);
        a[2] = tensa_pack_bf16x2(sA[a_r0 * stride_k + k1], sA[a_r0 * stride_k + k1 + 1]);
        a[3] = tensa_pack_bf16x2(sA[a_r1 * stride_k + k1], sA[a_r1 * stride_k + k1 + 1]);

        uint b0[2];
        b0[0] = tensa_pack_bf16x2(sB[b_r0 * stride_k + k0], sB[b_r0 * stride_k + k0 + 1]);
        b0[1] = tensa_pack_bf16x2(sB[b_r0 * stride_k + k1], sB[b_r0 * stride_k + k1 + 1]);
        tensa_mma_m16n8k16_bf16(c0, a, b0, c0);

        uint b1[2];
        b1[0] = tensa_pack_bf16x2(sB[b_r1 * stride_k + k0], sB[b_r1 * stride_k + k0 + 1]);
        b1[1] = tensa_pack_bf16x2(sB[b_r1 * stride_k + k1], sB[b_r1 * stride_k + k1 + 1]);
        tensa_mma_m16n8k16_bf16(c1, a, b1, c1);
    }
}

__device__ __forceinline__ void store_mma_32x32_bf16(
    ushort* y,
    const ushort* bias,
    uint row0,
    uint col0,
    uint m_dim,
    uint n_dim,
    uint has_bias,
    uint sg_m,
    uint sg_n,
    uint lane,
    const float (&c0)[4],
    const float (&c1)[4]
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = row0 + sg_m * 16 + gid;
    const uint r1 = r0 + 8;
    const uint c_base0 = col0 + sg_n * 16 + tid4 * 2;
    const uint c_base1 = c_base0 + 8;

    auto write_elem = [&](uint r, uint c, float v) {
        if (r < m_dim && c < n_dim) {
            if (has_bias != 0u) v += bf16_to_f32(bias[c]);
            y[static_cast<ulong>(r) * static_cast<ulong>(n_dim) + static_cast<ulong>(c)] =
                f32_to_bf16(v);
        }
    };
    write_elem(r0, c_base0,     c0[0]);
    write_elem(r0, c_base0 + 1, c0[1]);
    write_elem(r1, c_base0,     c0[2]);
    write_elem(r1, c_base0 + 1, c0[3]);
    write_elem(r0, c_base1,     c1[0]);
    write_elem(r0, c_base1 + 1, c1[1]);
    write_elem(r1, c_base1,     c1[2]);
    write_elem(r1, c_base1 + 1, c1[3]);
}
#else
__device__ __forceinline__ void gemm_tile_fallback_32x32x32(
    const ushort* sA,
    const ushort* sB,
    uint stride_k,
    uint tid,
    float (&acc)[8]
) {
    const uint r_base = (tid / 16) * 4;
    const uint c_base = (tid % 16) * 2;
#pragma unroll
    for (uint kk = 0; kk < 32; ++kk) {
        float b0 = bf16_to_f32(sB[(c_base + 0) * stride_k + kk]);
        float b1 = bf16_to_f32(sB[(c_base + 1) * stride_k + kk]);
#pragma unroll
        for (uint dr = 0; dr < 4; ++dr) {
            float a = bf16_to_f32(sA[(r_base + dr) * stride_k + kk]);
            acc[dr * 2 + 0] = fmaf(a, b0, acc[dr * 2 + 0]);
            acc[dr * 2 + 1] = fmaf(a, b1, acc[dr * 2 + 1]);
        }
    }
}

__device__ __forceinline__ void store_fallback_32x32_bf16(
    ushort* y,
    const ushort* bias,
    uint row0,
    uint col0,
    uint m_dim,
    uint n_dim,
    uint has_bias,
    uint tid,
    const float (&acc)[8]
) {
    const uint r_base = row0 + (tid / 16) * 4;
    const uint c_base = col0 + (tid % 16) * 2;
#pragma unroll
    for (uint dr = 0; dr < 4; ++dr) {
        uint r = r_base + dr;
        if (r >= m_dim) continue;
#pragma unroll
        for (uint dc = 0; dc < 2; ++dc) {
            uint c = c_base + dc;
            if (c >= n_dim) continue;
            float v = acc[dr * 2 + dc];
            if (has_bias != 0u) v += bf16_to_f32(bias[c]);
            y[static_cast<ulong>(r) * static_cast<ulong>(n_dim) + static_cast<ulong>(c)] =
                f32_to_bf16(v);
        }
    }
}
#endif

}  // namespace tensa_bf16_detail

// ---------------------------------------------------------------------------
// 1. Dense BF16 GEMV (M == 1): 4 warps/block = 4 rows/block, 128-bit loads.
//    Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL bf16_gemv(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const bf16_t* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float acc = 0.0f;

    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(x);
        const uint4* wv4 = reinterpret_cast<const uint4*>(w_row);
        for (uint i = tiisg; i < k8; i += 32u) {
            uint4 xr = __ldg(xv4 + i);
            uint4 wr = __ldg(wv4 + i);
            acc = fmaf(bf16_to_f32(xr.x & 0xffffu), bf16_to_f32(wr.x & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xr.x >> 16),     bf16_to_f32(wr.x >> 16),     acc);
            acc = fmaf(bf16_to_f32(xr.y & 0xffffu), bf16_to_f32(wr.y & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xr.y >> 16),     bf16_to_f32(wr.y >> 16),     acc);
            acc = fmaf(bf16_to_f32(xr.z & 0xffffu), bf16_to_f32(wr.z & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xr.z >> 16),     bf16_to_f32(wr.z >> 16),     acc);
            acc = fmaf(bf16_to_f32(xr.w & 0xffffu), bf16_to_f32(wr.w & 0xffffu), acc);
            acc = fmaf(bf16_to_f32(xr.w >> 16),     bf16_to_f32(wr.w >> 16),     acc);
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            acc = fmaf(bf16_to_f32(__ldg(x + i)), bf16_to_f32(__ldg(w_row + i)), acc);
        }
    }

    acc = simd_sum(acc);
    if (tiisg == 0u) {
        if (has_bias != 0u) acc += bf16_to_f32(bias[row]);
        y[row] = f32_to_bf16(acc);
    }
}

// ---------------------------------------------------------------------------
// 2. Dense BF16 GEMM (M >= 2): 32x32x32 Tensor Core (SM80+) / tiled fallback.
//    Grid: (ceil(N / 32), ceil(M / 32), 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void bf16_gemm_impl(
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 40;  // 8-element (16B) stride padding avoids bank conflicts

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;

    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
#else
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
        // 128 threads load 32x32 = 1024 bf16 elems => 8 elems (16 bytes) per thread
        const uint r = tid >> 2;          // 0..31
        const uint c = (tid & 3u) << 3;   // 0, 8, 16, 24
        const uint gr = row0 + r;
        const uint gc = col0 + r;

        ushort* dst_a = sA + r * BK_PAD + c;
        if (gr < m_dim) {
            const bf16_t* xp = x + static_cast<ulong>(gr) * static_cast<ulong>(k_dim) + (k0 + c);
            if (full_k && x_vec) {
                *reinterpret_cast<uint4*>(dst_a) = __ldg(reinterpret_cast<const uint4*>(xp));
            } else {
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
        }

        ushort* dst_b = sB + r * BK_PAD + c;
        if (gc < n_dim) {
            const bf16_t* wp = w + static_cast<ulong>(gc) * static_cast<ulong>(k_dim) + (k0 + c);
            if (full_k && w_vec) {
                *reinterpret_cast<uint4*>(dst_b) = __ldg(reinterpret_cast<const uint4*>(wp));
            } else {
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    dst_b[i] = (k0 + c + i < k_dim) ? __ldg(wp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_b) = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        tensa_bf16_detail::gemm_tile_mma_32x32x32(sA, sB, BK_PAD, sg_m, sg_n, lane, c0, c1);
#else
        tensa_bf16_detail::gemm_tile_fallback_32x32x32(sA, sB, BK_PAD, tid, acc);
#endif
        __syncthreads();
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tensa_bf16_detail::store_mma_32x32_bf16(
        y, bias, row0, col0, m_dim, n_dim, has_bias, sg_m, sg_n, lane, c0, c1
    );
#else
    tensa_bf16_detail::store_fallback_32x32_bf16(
        y, bias, row0, col0, m_dim, n_dim, has_bias, tid, acc
    );
#endif
}

TENSA_KERNEL bf16_gemm(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    bf16_gemm_impl(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid());
}

TENSA_KERNEL bf16_gemm_nax(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    bf16_gemm_impl(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid());
}

// ---------------------------------------------------------------------------
// 3. MLX Affine Q8 / Q4 Matvec (M == 1): 4 rows/warp = 16 rows/block.
//    Grid: (ceil(N / 16), 1, 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL qmv_affine_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 4u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const uint r2 = min(row0 + 2u, n_dim - 1u);
    const uint r3 = min(row0 + 3u, n_dim - 1u);

    const uchar* w0 = wq + static_cast<ulong>(r0) * k_dim;
    const uchar* w1 = wq + static_cast<ulong>(r1) * k_dim;
    const uchar* w2 = wq + static_cast<ulong>(r2) * k_dim;
    const uchar* w3 = wq + static_cast<ulong>(r3) * k_dim;

    const bf16_t* s0 = scales + static_cast<ulong>(r0) * num_groups;
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * num_groups;
    const bf16_t* s2 = scales + static_cast<ulong>(r2) * num_groups;
    const bf16_t* s3 = scales + static_cast<ulong>(r3) * num_groups;

    const bf16_t* z0 = zeros + static_cast<ulong>(r0) * num_groups;
    const bf16_t* z1 = zeros + static_cast<ulong>(r1) * num_groups;
    const bf16_t* z2 = zeros + static_cast<ulong>(r2) * num_groups;
    const bf16_t* z3 = zeros + static_cast<ulong>(r3) * num_groups;

    for (uint g = 0; g < num_groups; ++g) {
        const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
        const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
        const float sc2 = bf16_to_f32(__ldg(s2 + g)), zr2 = bf16_to_f32(__ldg(z2 + g));
        const float sc3 = bf16_to_f32(__ldg(s3 + g)), zr3 = bf16_to_f32(__ldg(z3 + g));
        const uint k0 = g * group_size;

        if (group_size >= 64u) {
            for (uint kk = tiisg * 4u; kk < group_size; kk += 128u) {
                const uint idx = k0 + kk;
                const float4 xv = bf16x4_to_f32x4(x + idx);
                const float xsum = xv.x + xv.y + xv.z + xv.w;

                auto dot_u8x4 = [&](const uchar* wp) -> float {
                    uint packed = __ldg(reinterpret_cast<const uint*>(wp + idx));
                    return fmaf(xv.x, float(packed & 0xffu),
                           fmaf(xv.y, float((packed >> 8) & 0xffu),
                           fmaf(xv.z, float((packed >> 16) & 0xffu),
                                xv.w * float(packed >> 24))));
                };
                acc0 = fmaf(dot_u8x4(w0), sc0, fmaf(xsum, zr0, acc0));
                acc1 = fmaf(dot_u8x4(w1), sc1, fmaf(xsum, zr1, acc1));
                acc2 = fmaf(dot_u8x4(w2), sc2, fmaf(xsum, zr2, acc2));
                acc3 = fmaf(dot_u8x4(w3), sc3, fmaf(xsum, zr3, acc3));
            }
        } else {
            const uint idx = k0 + tiisg;
            const float xv = bf16_to_f32(__ldg(x + idx));
            acc0 = fmaf(xv, fmaf(float(__ldg(w0 + idx)), sc0, zr0), acc0);
            acc1 = fmaf(xv, fmaf(float(__ldg(w1 + idx)), sc1, zr1), acc1);
            acc2 = fmaf(xv, fmaf(float(__ldg(w2 + idx)), sc2, zr2), acc2);
            acc3 = fmaf(xv, fmaf(float(__ldg(w3 + idx)), sc3, zr3), acc3);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0u) {
        if (has_bias != 0u) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
            acc2 += bf16_to_f32(bias[r2]);
            acc3 += bf16_to_f32(bias[r3]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = f32_to_bf16(acc1);
        if (row0 + 2u < n_dim) y[row0 + 2u] = f32_to_bf16(acc2);
        if (row0 + 3u < n_dim) y[row0 + 3u] = f32_to_bf16(acc3);
    }
}

TENSA_KERNEL qmv_affine_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 4u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uint packed_group = group_size >> 1;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;

    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const uint r2 = min(row0 + 2u, n_dim - 1u);
    const uint r3 = min(row0 + 3u, n_dim - 1u);

    const uchar* w0 = wq + static_cast<ulong>(r0) * packed_cols;
    const uchar* w1 = wq + static_cast<ulong>(r1) * packed_cols;
    const uchar* w2 = wq + static_cast<ulong>(r2) * packed_cols;
    const uchar* w3 = wq + static_cast<ulong>(r3) * packed_cols;

    const bf16_t* s0 = scales + static_cast<ulong>(r0) * num_groups;
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * num_groups;
    const bf16_t* s2 = scales + static_cast<ulong>(r2) * num_groups;
    const bf16_t* s3 = scales + static_cast<ulong>(r3) * num_groups;

    const bf16_t* z0 = zeros + static_cast<ulong>(r0) * num_groups;
    const bf16_t* z1 = zeros + static_cast<ulong>(r1) * num_groups;
    const bf16_t* z2 = zeros + static_cast<ulong>(r2) * num_groups;
    const bf16_t* z3 = zeros + static_cast<ulong>(r3) * num_groups;

    for (uint g = 0; g < num_groups; ++g) {
        const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
        const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
        const float sc2 = bf16_to_f32(__ldg(s2 + g)), zr2 = bf16_to_f32(__ldg(z2 + g));
        const float sc3 = bf16_to_f32(__ldg(s3 + g)), zr3 = bf16_to_f32(__ldg(z3 + g));
        const uint k0 = g * group_size;
        const uint p0 = g * packed_group;

        for (uint pb = tiisg; pb < packed_group; pb += 32u) {
            const uint k_idx = k0 + (pb << 1);
            const float x_lo = bf16_to_f32(__ldg(x + k_idx));
            const float x_hi = bf16_to_f32(__ldg(x + k_idx + 1u));
            const float xsum = x_lo + x_hi;

            auto step = [&](const uchar* wp, float sc, float zr, float& acc) {
                uchar b = __ldg(wp + p0 + pb);
                float d = fmaf(x_lo, float(b & 0xFu), x_hi * float(b >> 4));
                acc = fmaf(d, sc, fmaf(xsum, zr, acc));
            };
            step(w0, sc0, zr0, acc0);
            step(w1, sc1, zr1, acc1);
            step(w2, sc2, zr2, acc2);
            step(w3, sc3, zr3, acc3);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0u) {
        if (has_bias != 0u) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
            acc2 += bf16_to_f32(bias[r2]);
            acc3 += bf16_to_f32(bias[r3]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = f32_to_bf16(acc1);
        if (row0 + 2u < n_dim) y[row0 + 2u] = f32_to_bf16(acc2);
        if (row0 + 3u < n_dim) y[row0 + 3u] = f32_to_bf16(acc3);
    }
}

// ---------------------------------------------------------------------------
// 4. MLX Affine Q8 / Q4 Batched GEMM (M >= 2) using Tensor Core mma.sync
//    Grid: (ceil(N / 32), ceil(M / 32), 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

template <int BITS>
__device__ __forceinline__ void qmm_affine_impl(
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 40;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;
    const uint num_groups = k_dim / group_size;
    const uint packed_cols = (BITS == 4) ? (k_dim >> 1) : k_dim;

    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
#else
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
        const uint r = tid >> 2;          // 0..31
        const uint c = (tid & 3u) << 3;   // 0, 8, 16, 24
        const uint gr = row0 + r;
        const uint gc = col0 + r;

        ushort* dst_a = sA + r * BK_PAD + c;
        if (gr < m_dim) {
            const bf16_t* xp = x + static_cast<ulong>(gr) * static_cast<ulong>(k_dim) + (k0 + c);
            if (full_k && x_vec) {
                *reinterpret_cast<uint4*>(dst_a) = __ldg(reinterpret_cast<const uint4*>(xp));
            } else {
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0u;
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_a) = make_uint4(0u, 0u, 0u, 0u);
        }

        ushort* dst_b = sB + r * BK_PAD + c;
        if (gc < n_dim) {
            const uint g = (k0 + c) / group_size;
            const float sc = bf16_to_f32(__ldg(scales + static_cast<ulong>(gc) * num_groups + g));
            const float zr = bf16_to_f32(__ldg(zeros + static_cast<ulong>(gc) * num_groups + g));
            const uchar* w_row = wq + static_cast<ulong>(gc) * packed_cols;
            if constexpr (BITS == 8) {
#pragma unroll
                for (uint i = 0; i < 8; ++i) {
                    uint gk = k0 + c + i;
                    if (gk < k_dim) {
                        uint gi = gk / group_size;
                        float s_i = (gi == g) ? sc : bf16_to_f32(__ldg(scales + static_cast<ulong>(gc) * num_groups + gi));
                        float z_i = (gi == g) ? zr : bf16_to_f32(__ldg(zeros + static_cast<ulong>(gc) * num_groups + gi));
                        dst_b[i] = f32_to_bf16(fmaf(float(__ldg(w_row + gk)), s_i, z_i));
                    } else {
                        dst_b[i] = 0u;
                    }
                }
            } else {
#pragma unroll
                for (uint i = 0; i < 8; i += 2) {
                    uint gk = k0 + c + i;
                    if (gk + 1u < k_dim) {
                        uint gi = gk / group_size;
                        float s_i = (gi == g) ? sc : bf16_to_f32(__ldg(scales + static_cast<ulong>(gc) * num_groups + gi));
                        float z_i = (gi == g) ? zr : bf16_to_f32(__ldg(zeros + static_cast<ulong>(gc) * num_groups + gi));
                        uchar pv = __ldg(w_row + (gk >> 1));
                        dst_b[i]     = f32_to_bf16(fmaf(float(pv & 0xFu), s_i, z_i));
                        dst_b[i + 1] = f32_to_bf16(fmaf(float(pv >> 4),   s_i, z_i));
                    } else if (gk < k_dim) {
                        uchar pv = __ldg(w_row + (gk >> 1));
                        dst_b[i]     = f32_to_bf16(fmaf(float(pv & 0xFu), sc, zr));
                        dst_b[i + 1] = 0u;
                    } else {
                        dst_b[i] = 0u;
                        dst_b[i + 1] = 0u;
                    }
                }
            }
        } else {
            *reinterpret_cast<uint4*>(dst_b) = make_uint4(0u, 0u, 0u, 0u);
        }

        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        tensa_bf16_detail::gemm_tile_mma_32x32x32(sA, sB, BK_PAD, sg_m, sg_n, lane, c0, c1);
#else
        tensa_bf16_detail::gemm_tile_fallback_32x32x32(sA, sB, BK_PAD, tid, acc);
#endif
        __syncthreads();
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    tensa_bf16_detail::store_mma_32x32_bf16(
        y, bias, row0, col0, m_dim, n_dim, has_bias, sg_m, sg_n, lane, c0, c1
    );
#else
    tensa_bf16_detail::store_fallback_32x32_bf16(
        y, bias, row0, col0, m_dim, n_dim, has_bias, tid, acc
    );
#endif
}

TENSA_KERNEL qmm_affine_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias
) {
    qmm_affine_impl<8>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid());
}

TENSA_KERNEL qmm_nax_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias
) {
    qmm_affine_impl<8>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid());
}

TENSA_KERNEL qmm_affine_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias
) {
    qmm_affine_impl<4>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid());
}

TENSA_KERNEL qmm_nax_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias
) {
    qmm_affine_impl<4>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid());
}

// ---------------------------------------------------------------------------
// 5. Embeddings, RMSNorm, SwiGLU, SiLU, AddScaled, Cast
// ---------------------------------------------------------------------------

TENSA_KERNEL embed_lookup_bf16(
    TENSA_GRID_PARAM,
    const int* ids,
    const bf16_t* table,
    bf16_t* out,
    uint seq_len,
    uint embed_dim,
    uint vocab_size,
    float scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && static_cast<uint>(raw_id) < vocab_size) ? static_cast<uint>(raw_id) : 0u;
    float v = bf16_to_f32(table[static_cast<ulong>(id) * embed_dim + col]) * scale;
    out[static_cast<ulong>(row) * embed_dim + col] = f32_to_bf16(v);
}

TENSA_KERNEL embed_lookup_q8(
    TENSA_GRID_PARAM,
    const int* ids,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    bf16_t* out,
    uint seq_len,
    uint embed_dim,
    uint vocab_size,
    uint group_size,
    float scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && static_cast<uint>(raw_id) < vocab_size) ? static_cast<uint>(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint g = col / group_size;
    float sc = bf16_to_f32(scales[static_cast<ulong>(id) * num_groups + g]);
    float zr = bf16_to_f32(zeros[static_cast<ulong>(id) * num_groups + g]);
    uchar q = wq[static_cast<ulong>(id) * embed_dim + col];
    out[static_cast<ulong>(row) * embed_dim + col] = f32_to_bf16(fmaf(float(q), sc, zr) * scale);
}

TENSA_KERNEL embed_lookup_q4(
    TENSA_GRID_PARAM,
    const int* ids,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    bf16_t* out,
    uint seq_len,
    uint embed_dim,
    uint vocab_size,
    uint group_size,
    float scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && static_cast<uint>(raw_id) < vocab_size) ? static_cast<uint>(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint packed_cols = embed_dim >> 1;
    uint g = col / group_size;
    float sc = bf16_to_f32(scales[static_cast<ulong>(id) * num_groups + g]);
    float zr = bf16_to_f32(zeros[static_cast<ulong>(id) * num_groups + g]);
    uchar bv = wq[static_cast<ulong>(id) * packed_cols + (col >> 1)];
    uint q = ((col & 1u) == 0u) ? static_cast<uint>(bv & 0xFu) : static_cast<uint>(bv >> 4);
    out[static_cast<ulong>(row) * embed_dim + col] = f32_to_bf16(fmaf(float(q), sc, zr) * scale);
}

TENSA_KERNEL rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* y,
    uint d_dim,
    float eps
) {
    __shared__ float partial[32];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = blockDim.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const bf16_t* xr = x + static_cast<ulong>(row) * d_dim;
    bf16_t* yr = y + static_cast<ulong>(row) * d_dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < d_dim; i += tg_size) {
        float v = bf16_to_f32(__ldg(xr + i));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) partial[sg] = sum_sq;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrtf(total / float(d_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = partial[0];

    for (uint i = tid; i < d_dim; i += tg_size) {
        yr[i] = f32_to_bf16(bf16_to_f32(__ldg(weight + i)) * (bf16_to_f32(__ldg(xr + i)) * inv_rms));
    }
}

TENSA_KERNEL swiglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    float g = bf16_to_f32(gate[gid]);
    out[gid] = f32_to_bf16(tensa_silu_f32(g) * bf16_to_f32(up[gid]));
}

TENSA_KERNEL silu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = f32_to_bf16(tensa_silu_f32(bf16_to_f32(x[gid])));
}

TENSA_KERNEL add_scaled_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* dst,
    float scale,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(fmaf(scale, bf16_to_f32(b[gid]), bf16_to_f32(a[gid])));
}

TENSA_KERNEL f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* src,
    bf16_t* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(src[gid]);
}

TENSA_KERNEL bf16_to_f32(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = bf16_to_f32(src[gid]);
}
