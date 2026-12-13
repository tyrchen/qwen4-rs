#include "common.cuh"

// SM80+ Marlin-style Zero-SMEM Register-Direct Quantized Tensor Core Kernels (4-bit & 8-bit, G=64/128):
//
// 1. GPU-side load-time weight repacking (~50 ms total for 35B on A100, zero extra VRAM):
//    - marlin_repack_{4,8}b:        [N, K] MLX affine -> [ceil(N/16), K/64, 32 lanes] MMA-order tiles
//    - marlin_repack_gate_up_{4,8}b: paired (gate[E,I,K], up[E,I,K]) -> [E, I/8, K/64, 32 lanes]
//                                    where n0=gate[8] and n1=up[8] live in the SAME uint4 load!
//    - marlin_repack_moe_down_4b:   down[E, D, I] -> [E, D/16, I/64, 32 lanes]
// 2. Dense Zero-SMEM Marlin GEMM (handles M=1..512 with deterministic Split-K):
//    - qmm_marlin{16,32}_{4,8}b:        BN=64, BK=64, cp.async double-buffered sA, zero sB SMEM
//    - qmm_marlin_swiglu{16,32}_{4,8}b: fused shared_gate_up + SwiGLU (eliminates 40 swiglu launches)
// 3. Fused HC Up + Post-Mix + Inject Marlin:
//    - hc_up_post_mix_marlin{16,32}_{4,8}b: 128 blocks (4 warps = 4 HC streams), zero sB SMEM
// 4. Dynamic Non-Empty Task Queue + Persistent Marlin MoE:
//    - moe_build_marlin_tasks_native:    bucket-sort + flat BM=16 non-empty task queue
//    - moe_marlin_gate_up_swiglu_4b:     persistent 432-CTA loop, BN=32 SwiGLU, zero empty blocks
//    - moe_marlin_down_4b:               persistent 432-CTA loop, BN=64, zero empty blocks

namespace marlin_detail {

struct MarlinRepackParams {
    uint N;
    uint K;
    uint G;
    uint E;
};

struct MarlinGemmParams {
    uint M;
    uint N;
    uint K;
    uint split_k;
};

struct MarlinHcUpParams {
    uint S;
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint emit_inject;
};

struct MarlinMoeParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint grid_x;
};

__device__ __forceinline__ uint ctz_u32(uint x) {
    return x == 0u ? 32u : static_cast<uint>(__ffs(static_cast<int>(x)) - 1);
}

__device__ __forceinline__ uint swizzle_c4(uint row, uint c4) {
    return (row << 2) | (c4 ^ (row & 3u));
}

// Extract one 4-bit nibble at column `k` from MLX-packed row `row_w`.
__device__ __forceinline__ uint read_nibble_mlx(const uchar* row_w, uint k) {
    const uchar bv = row_w[k >> 1];
    return (k & 1u) ? static_cast<uint>(bv >> 4) : static_cast<uint>(bv & 0xFu);
}

// Pack 4 nibbles at {k0, k0+1, k0+8, k0+9} from row `row_w` into the low 16 bits.
__device__ __forceinline__ uint pack_4_nibbles_row(const uchar* row_w, uint k_off, uint tid4) {
    const uint k0 = k_off + tid4 * 2u;
    const uint k8 = k0 + 8u;
    const uint v0 = read_nibble_mlx(row_w, k0);
    const uint v1 = read_nibble_mlx(row_w, k0 + 1u);
    const uint v2 = read_nibble_mlx(row_w, k8);
    const uint v3 = read_nibble_mlx(row_w, k8 + 1u);
    return v0 | (v1 << 4) | (v2 << 8) | (v3 << 12);
}

// Pack 4 bytes at {k0, k0+1, k0+8, k0+9} from row `row_w` into one uint32.
__device__ __forceinline__ uint pack_4_bytes_row(const uchar* row_w, uint k_off, uint tid4) {
    const uint k0 = k_off + tid4 * 2u;
    const uint k8 = k0 + 8u;
    const uint v0 = static_cast<uint>(row_w[k0]);
    const uint v1 = static_cast<uint>(row_w[k0 + 1u]);
    const uint v2 = static_cast<uint>(row_w[k8]);
    const uint v3 = static_cast<uint>(row_w[k8 + 1u]);
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

// -----------------------------------------------------------------------------------------------
// 1. GPU-side Repack Kernels (1 warp = 32 lanes per (n_tile=16, k_tile=64) tile)
// -----------------------------------------------------------------------------------------------

__device__ __forceinline__ void repack_4b_tile(
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint n_tile,
    uint k_tile,
    uint e,
    uint N,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint n_tiles = (N + 15u) >> 4;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = static_cast<size_t>(K) >> 1;
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + static_cast<size_t>(n_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r0 = n_tile * 16u + gid;
    const uint r1 = r0 + 8u;
    const uchar* w0 = (r0 < N) ? (w_q + (e_row_base + static_cast<size_t>(r0)) * row_bytes) : nullptr;
    const uchar* w1 = (r1 < N) ? (w_q + (e_row_base + static_cast<size_t>(r1)) * row_bytes) : nullptr;

    uint words[4];
    const uint k_base = k_tile * 64u;
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u;
        const uint lo = (w0 != nullptr) ? pack_4_nibbles_row(w0, k_off, tid4) : 0u;
        const uint hi = (w1 != nullptr) ? pack_4_nibbles_row(w1, k_off, tid4) : 0u;
        words[ks] = lo | (hi << 16);
    }
    out_w[tile_idx * 32u + lane] = make_uint4(words[0], words[1], words[2], words[3]);

    if (lane < 16u) {
        const uint r = n_tile * 16u + lane;
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r < N) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r)) * static_cast<size_t>(n_groups) + g_idx;
            packed_sb = static_cast<uint>(scales[sb_off].bits) | (static_cast<uint>(biases[sb_off].bits) << 16);
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

__device__ __forceinline__ void repack_8b_tile(
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint n_tile,
    uint k_tile,
    uint e,
    uint N,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint n_tiles = (N + 15u) >> 4;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = static_cast<size_t>(K);
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + static_cast<size_t>(n_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r0 = n_tile * 16u + gid;
    const uint r1 = r0 + 8u;
    const uchar* w0 = (r0 < N) ? (w_q + (e_row_base + static_cast<size_t>(r0)) * row_bytes) : nullptr;
    const uchar* w1 = (r1 < N) ? (w_q + (e_row_base + static_cast<size_t>(r1)) * row_bytes) : nullptr;

    const uint k_base = k_tile * 64u;
    uint w_n0[4];
    uint w_n1[4];
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u;
        w_n0[ks] = (w0 != nullptr) ? pack_4_bytes_row(w0, k_off, tid4) : 0u;
        w_n1[ks] = (w1 != nullptr) ? pack_4_bytes_row(w1, k_off, tid4) : 0u;
    }
    out_w[(tile_idx * 2u + 0u) * 32u + lane] = make_uint4(w_n0[0], w_n1[0], w_n0[1], w_n1[1]);
    out_w[(tile_idx * 2u + 1u) * 32u + lane] = make_uint4(w_n0[2], w_n1[2], w_n0[3], w_n1[3]);

    if (lane < 16u) {
        const uint r = n_tile * 16u + lane;
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r < N) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r)) * static_cast<size_t>(n_groups) + g_idx;
            packed_sb = static_cast<uint>(scales[sb_off].bits) | (static_cast<uint>(biases[sb_off].bits) << 16);
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

template <int BITS>
__device__ __forceinline__ void repack_gate_up_tile(
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint pair_tile,
    uint k_tile,
    uint e,
    uint I,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint pair_tiles = (I + 7u) >> 3;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (static_cast<size_t>(K) * static_cast<size_t>(BITS)) >> 3;
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(I);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(pair_tiles) + static_cast<size_t>(pair_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r = pair_tile * 8u + gid;
    const uchar* wg = (r < I) ? (gate_w + (e_row_base + static_cast<size_t>(r)) * row_bytes) : nullptr;
    const uchar* wu = (r < I) ? (up_w + (e_row_base + static_cast<size_t>(r)) * row_bytes) : nullptr;
    const uint k_base = k_tile * 64u;

    if constexpr (BITS == 4) {
        uint words[4];
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u;
            const uint lo = (wg != nullptr) ? pack_4_nibbles_row(wg, k_off, tid4) : 0u;
            const uint hi = (wu != nullptr) ? pack_4_nibbles_row(wu, k_off, tid4) : 0u;
            words[ks] = lo | (hi << 16);
        }
        out_w[tile_idx * 32u + lane] = make_uint4(words[0], words[1], words[2], words[3]);
    } else {
        uint w_g[4];
        uint w_u[4];
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u;
            w_g[ks] = (wg != nullptr) ? pack_4_bytes_row(wg, k_off, tid4) : 0u;
            w_u[ks] = (wu != nullptr) ? pack_4_bytes_row(wu, k_off, tid4) : 0u;
        }
        out_w[(tile_idx * 2u + 0u) * 32u + lane] = make_uint4(w_g[0], w_u[0], w_g[1], w_u[1]);
        out_w[(tile_idx * 2u + 1u) * 32u + lane] = make_uint4(w_g[2], w_u[2], w_g[3], w_u[3]);
    }

    if (lane < 16u) {
        const uint is_up = lane >> 3;
        const uint r_sb = pair_tile * 8u + (lane & 7u);
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r_sb < I) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r_sb)) * static_cast<size_t>(n_groups) + g_idx;
            if (is_up == 0u) {
                packed_sb = static_cast<uint>(gate_s[sb_off].bits) | (static_cast<uint>(gate_b[sb_off].bits) << 16);
            } else {
                packed_sb = static_cast<uint>(up_s[sb_off].bits) | (static_cast<uint>(up_b[sb_off].bits) << 16);
            }
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// -----------------------------------------------------------------------------------------------
// 2. SM80+ Zero-SMEM Register-Direct Dequantization Helpers
// -----------------------------------------------------------------------------------------------

__device__ __forceinline__ void dequant_4b_k16(
    uint w,
    float sc0,
    float bi0_adj,
    float sc1,
    float bi1_adj,
    uint (&b0)[2],
    uint (&b1)[2]
) {
    const float f00 = __uint_as_float(0x41800000u | ((w & 0x0000000Fu) << 19));
    const float f01 = __uint_as_float(0x41800000u | ((w & 0x000000F0u) << 15));
    const float f02 = __uint_as_float(0x41800000u | ((w & 0x00000F00u) << 11));
    const float f03 = __uint_as_float(0x41800000u | ((w & 0x0000F000u) << 7));
    const float f10 = __uint_as_float(0x41800000u | ((w & 0x000F0000u) << 3));
    const float f11 = __uint_as_float(0x41800000u | ((w & 0x00F00000u) >> 1));
    const float f12 = __uint_as_float(0x41800000u | ((w & 0x0F000000u) >> 5));
    const float f13 = __uint_as_float(0x41800000u | ((w & 0xF0000000u) >> 9));
    b0[0] = q4_f32x2_to_bf16x2(fmaf(f00, sc0, bi0_adj), fmaf(f01, sc0, bi0_adj));
    b0[1] = q4_f32x2_to_bf16x2(fmaf(f02, sc0, bi0_adj), fmaf(f03, sc0, bi0_adj));
    b1[0] = q4_f32x2_to_bf16x2(fmaf(f10, sc1, bi1_adj), fmaf(f11, sc1, bi1_adj));
    b1[1] = q4_f32x2_to_bf16x2(fmaf(f12, sc1, bi1_adj), fmaf(f13, sc1, bi1_adj));
}

__device__ __forceinline__ void dequant_8b_row_k16(uint w, float sc, float bi_adj, uint (&b)[2]) {
    const float f0 = __uint_as_float(0x43800000u | ((w & 0x000000FFu) << 15));
    const float f1 = __uint_as_float(0x43800000u | ((w & 0x0000FF00u) << 7));
    const float f2 = __uint_as_float(0x43800000u | ((w & 0x00FF0000u) >> 1));
    const float f3 = __uint_as_float(0x43800000u | ((w & 0xFF000000u) >> 9));
    b[0] = q4_f32x2_to_bf16x2(fmaf(f0, sc, bi_adj), fmaf(f1, sc, bi_adj));
    b[1] = q4_f32x2_to_bf16x2(fmaf(f2, sc, bi_adj), fmaf(f3, sc, bi_adj));
}

template <int BITS, uint M_TILES>
__device__ __forceinline__ void marlin_tile_mma_k64(
    const uint4 (&sA_cur)[2][M_TILES * 16u * 4u],
    const uint4* __restrict__ w_tile_ptr,
    const uint* __restrict__ sb_tile_ptr,
    uint lane,
    uint a_row_off,
    uint a_c4_off,
    float (&c)[M_TILES][2][4]
) {
    const uint gid = lane >> 2;
    const uint sb0 = __ldg(sb_tile_ptr + gid);
    const uint sb1 = __ldg(sb_tile_ptr + 8u + gid);
    const float sc0 = __uint_as_float(sb0 << 16);
    const float bi0 = __uint_as_float(sb0 & 0xffff0000u);
    const float sc1 = __uint_as_float(sb1 << 16);
    const float bi1 = __uint_as_float(sb1 & 0xffff0000u);

    if constexpr (BITS == 4) {
        const float bi0_adj = fmaf(-16.0f, sc0, bi0);
        const float bi1_adj = fmaf(-16.0f, sc1, bi1);
        const uint4 q = __ldg(w_tile_ptr + lane);
        const uint qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            uint b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            dequant_4b_k16(qw[ks * 2u + 0u], sc0, bi0_adj, sc1, bi1_adj, b0_0, b1_0);
            dequant_4b_k16(qw[ks * 2u + 1u], sc0, bi0_adj, sc1, bi1_adj, b0_1, b1_1);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                uint a0[4], a1[4];
                q4_ldmatrix_x4(a0, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, a_c4_off));
                q4_ldmatrix_x4(a1, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, 2u + a_c4_off));
                q4_mma_m16n8k16_bf16(c[mi][0], a0, b0_0, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a0, b1_0, c[mi][1]);
                q4_mma_m16n8k16_bf16(c[mi][0], a1, b0_1, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a1, b1_1, c[mi][1]);
            }
        }
    } else {
        const float bi0_adj = fmaf(-256.0f, sc0, bi0);
        const float bi1_adj = fmaf(-256.0f, sc1, bi1);
        const uint4 q0 = __ldg(w_tile_ptr + lane);
        const uint4 q1 = __ldg(w_tile_ptr + 32u + lane);
        const uint q_n0[4] = {q0.x, q0.z, q1.x, q1.z};
        const uint q_n1[4] = {q0.y, q0.w, q1.y, q1.w};
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            uint b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            dequant_8b_row_k16(q_n0[ks * 2u + 0u], sc0, bi0_adj, b0_0);
            dequant_8b_row_k16(q_n1[ks * 2u + 0u], sc1, bi1_adj, b1_0);
            dequant_8b_row_k16(q_n0[ks * 2u + 1u], sc0, bi0_adj, b0_1);
            dequant_8b_row_k16(q_n1[ks * 2u + 1u], sc1, bi1_adj, b1_1);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                uint a0[4], a1[4];
                q4_ldmatrix_x4(a0, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, a_c4_off));
                q4_ldmatrix_x4(a1, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, 2u + a_c4_off));
                q4_mma_m16n8k16_bf16(c[mi][0], a0, b0_0, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a0, b1_0, c[mi][1]);
                q4_mma_m16n8k16_bf16(c[mi][0], a1, b0_1, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a1, b1_1, c[mi][1]);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 3. Dense Zero-SMEM Marlin GEMM (BN=64, BK=64, BM in {16, 32}, cp.async sA, deterministic Split-K)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void qmm_marlin_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ w_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    __shared__ uint4 sA[2][2][BM * 4u];
    __shared__ uint s_is_last;

    const uint m_block = tgid.y * BM;
    const uint n_block = tgid.x * BN;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }

    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint kt_start = tgid.z * kt_per_split;
    const uint kt_end = min(kt_start + kt_per_split, k_tiles);

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r0 = tid >> 3;      // 0..15
    const uint a_c8 = tid & 7u;      // 0..7
    const uint a_ks = a_c8 >> 2;     // 0 or 1
    const uint a_c4 = a_c8 & 3u;     // 0..3

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint n_tile_warp = tgid.x * 4u + sg_id;
    const uint n_tiles_total = (p.N + 15u) >> 4;
    const bool warp_valid = n_tile_warp < n_tiles_total;
    const size_t warp_tile_base =
        static_cast<size_t>(warp_valid ? n_tile_warp : 0u) * static_cast<size_t>(k_tiles);

    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_load_a = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        if (x_aligned16) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                const bool pred = (gm < p.M);
                const bfloat* src = pred ? (x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a) : x;
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar, a_c4)], src, pred);
            }
            q4_cp_async_commit();
        } else {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gm < p.M) {
                    const bfloat* src = x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a;
                    const uint* up = reinterpret_cast<const uint*>(src);
                    v = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(ar, a_c4)] = v;
            }
        }
    };

    if (kt_start < kt_end) {
        issue_load_a(0u, kt_start);
        if (x_aligned16) {
            q4_cp_async_wait0();
        }
        threadgroup_barrier_all();

        for (uint kt = kt_start; kt < kt_end; ++kt) {
            const uint cur = (kt - kt_start) & 1u;
            const uint nxt = cur ^ 1u;
            if (kt + 1u < kt_end) {
                issue_load_a(nxt, kt + 1u);
            }
            if (warp_valid) {
                const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
                marlin_tile_mma_k64<BITS, M_TILES>(
                    sA[cur],
                    w_marlin + tile_idx * W_STRIDE_U4,
                    sb_marlin + tile_idx * 16u,
                    lane,
                    a_row_off,
                    a_c4_off,
                    c
                );
            }
            if (kt + 1u < kt_end) {
                if (x_aligned16) {
                    q4_cp_async_wait0();
                }
                threadgroup_barrier_all();
            }
        }
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint warp_n = sg_id * 16u;

    auto store_pair = [&](uint r_local, uint col_local, float v0, float v1) {
        const uint gm = m_block + r_local;
        const uint gn = n_block + col_local;
        if (gm >= p.M || gn >= p.N) {
            return;
        }
        bfloat* dst = y + static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn;
        if (gn + 1u < p.N) {
            const uint packed = q4_f32x2_to_bf16x2(v0, v1);
            if (y_aligned4) {
                *reinterpret_cast<uint*>(dst) = packed;
            } else {
                dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                dst[1].bits = static_cast<ushort>(packed >> 16);
            }
        } else {
            dst[0] = bfloat(v0);
        }
    };

    if (split_k == 1u) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                store_pair(r0, col_local, c[mi][ni][0], c[mi][ni][1]);
                store_pair(r1, col_local, c[mi][ni][2], c[mi][ni][3]);
            }
        }
        return;
    }

    // Deterministic Split-K reduction without extra SMEM (direct float2 writes to partial).
    constexpr uint ELEMS = BM * BN;
    const uint grid_x = (p.N + BN - 1u) / BN;
    const uint tile_id = tgid.y * grid_x + tgid.x;
    const size_t split_base = (static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                              static_cast<size_t>(ELEMS);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint col_local = warp_n + ni * 8u + tid4 * 2u;
            *reinterpret_cast<float2*>(partial + split_base + r0 * BN + col_local) =
                make_float2(c[mi][ni][0], c[mi][ni][1]);
            *reinterpret_cast<float2*>(partial + split_base + r1 * BN + col_local) =
                make_float2(c[mi][ni][2], c[mi][ni][3]);
        }
    }
    threadgroup_barrier_all();
    __threadfence();

    if (tid == 0u) {
        const uint prev = atomicAdd(done + tile_id, 1u);
        const uint last = (prev == split_k - 1u) ? 1u : 0u;
        s_is_last = last;
        if (last != 0u) {
            done[tile_id] = 0u;
        }
    }
    threadgroup_barrier_all();

    if (s_is_last != 0u) {
        const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
                for (uint sp = 0u; sp < split_k; ++sp) {
                    const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS);
                    s00 += q4q::q4_ldcg_f32(partial + base + r0 * BN + col_local);
                    s01 += q4q::q4_ldcg_f32(partial + base + r0 * BN + col_local + 1u);
                    s10 += q4q::q4_ldcg_f32(partial + base + r1 * BN + col_local);
                    s11 += q4q::q4_ldcg_f32(partial + base + r1 * BN + col_local + 1u);
                }
                store_pair(r0, col_local, s00, s01);
                store_pair(r1, col_local, s10, s11);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 4. Fused Shared Gate+Up+SwiGLU Marlin (BN_OUT=32 SwiGLU cols, 4 warps x 8 pairs, Split-K)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void qmm_marlin_swiglu_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint BN_OUT = 32u;  // 32 SwiGLU output cols = 4 warps x 8 gate+up pairs
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    __shared__ uint4 sA[2][2][BM * 4u];
    __shared__ uint s_is_last;

    const uint m_block = tgid.y * BM;
    const uint n_block = tgid.x * BN_OUT;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }

    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint kt_start = tgid.z * kt_per_split;
    const uint kt_end = min(kt_start + kt_per_split, k_tiles);

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint pair_warp = tgid.x * 4u + sg_id;
    const uint pair_total = (p.N + 7u) >> 3;
    const bool warp_valid = pair_warp < pair_total;
    const size_t warp_tile_base =
        static_cast<size_t>(warp_valid ? pair_warp : 0u) * static_cast<size_t>(k_tiles);

    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    // c[mi][0] = gate, c[mi][1] = up (in exact same lane & position!)
    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_load_a = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        if (x_aligned16) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                const bool pred = (gm < p.M);
                const bfloat* src = pred ? (x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a) : x;
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar, a_c4)], src, pred);
            }
            q4_cp_async_commit();
        } else {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gm < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a);
                    v = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(ar, a_c4)] = v;
            }
        }
    };

    if (kt_start < kt_end) {
        issue_load_a(0u, kt_start);
        if (x_aligned16) q4_cp_async_wait0();
        threadgroup_barrier_all();

        for (uint kt = kt_start; kt < kt_end; ++kt) {
            const uint cur = (kt - kt_start) & 1u;
            const uint nxt = cur ^ 1u;
            if (kt + 1u < kt_end) {
                issue_load_a(nxt, kt + 1u);
            }
            if (warp_valid) {
                const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
                marlin_tile_mma_k64<BITS, M_TILES>(
                    sA[cur],
                    gu_marlin + tile_idx * W_STRIDE_U4,
                    sb_marlin + tile_idx * 16u,
                    lane,
                    a_row_off,
                    a_c4_off,
                    c
                );
            }
            if (kt + 1u < kt_end) {
                if (x_aligned16) q4_cp_async_wait0();
                threadgroup_barrier_all();
            }
        }
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint col_local = sg_id * 8u + tid4 * 2u;

    auto store_swiglu_pair = [&](uint r_local, float g0, float u0, float g1, float u1) {
        const uint gm = m_block + r_local;
        const uint gn = n_block + col_local;
        if (gm >= p.M || gn >= p.N) return;
        const float o0 = q4_silu(g0) * u0;
        const float o1 = q4_silu(g1) * u1;
        bfloat* dst = y + static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn;
        if (gn + 1u < p.N) {
            const uint packed = q4_f32x2_to_bf16x2(o0, o1);
            if (y_aligned4) {
                *reinterpret_cast<uint*>(dst) = packed;
            } else {
                dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                dst[1].bits = static_cast<ushort>(packed >> 16);
            }
        } else {
            dst[0] = bfloat(o0);
        }
    };

    if (split_k == 1u) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
            store_swiglu_pair(r0, c[mi][0][0], c[mi][1][0], c[mi][0][1], c[mi][1][1]);
            store_swiglu_pair(r1, c[mi][0][2], c[mi][1][2], c[mi][0][3], c[mi][1][3]);
        }
        return;
    }

    // Split-K reduction: store [gate(BM*32), up(BM*32)] = BM*64 floats per split.
    constexpr uint HALF_ELEMS = BM * BN_OUT;
    constexpr uint ELEMS = HALF_ELEMS * 2u;
    const uint grid_x = (p.N + BN_OUT - 1u) / BN_OUT;
    const uint tile_id = tgid.y * grid_x + tgid.x;
    const size_t split_base = (static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                              static_cast<size_t>(ELEMS);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
        *reinterpret_cast<float2*>(partial + split_base + r0 * BN_OUT + col_local) =
            make_float2(c[mi][0][0], c[mi][0][1]);
        *reinterpret_cast<float2*>(partial + split_base + r1 * BN_OUT + col_local) =
            make_float2(c[mi][0][2], c[mi][0][3]);
        *reinterpret_cast<float2*>(partial + split_base + HALF_ELEMS + r0 * BN_OUT + col_local) =
            make_float2(c[mi][1][0], c[mi][1][1]);
        *reinterpret_cast<float2*>(partial + split_base + HALF_ELEMS + r1 * BN_OUT + col_local) =
            make_float2(c[mi][1][2], c[mi][1][3]);
    }
    threadgroup_barrier_all();
    __threadfence();

    if (tid == 0u) {
        const uint prev = atomicAdd(done + tile_id, 1u);
        const uint last = (prev == split_k - 1u) ? 1u : 0u;
        s_is_last = last;
        if (last != 0u) {
            done[tile_id] = 0u;
        }
    }
    threadgroup_barrier_all();

    if (s_is_last != 0u) {
        const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
            float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
            float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
            for (uint sp = 0u; sp < split_k; ++sp) {
                const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS);
                g00 += q4q::q4_ldcg_f32(partial + base + r0 * BN_OUT + col_local);
                g01 += q4q::q4_ldcg_f32(partial + base + r0 * BN_OUT + col_local + 1u);
                g10 += q4q::q4_ldcg_f32(partial + base + r1 * BN_OUT + col_local);
                g11 += q4q::q4_ldcg_f32(partial + base + r1 * BN_OUT + col_local + 1u);
                u00 += q4q::q4_ldcg_f32(partial + base + HALF_ELEMS + r0 * BN_OUT + col_local);
                u01 += q4q::q4_ldcg_f32(partial + base + HALF_ELEMS + r0 * BN_OUT + col_local + 1u);
                u10 += q4q::q4_ldcg_f32(partial + base + HALF_ELEMS + r1 * BN_OUT + col_local);
                u11 += q4q::q4_ldcg_f32(partial + base + HALF_ELEMS + r1 * BN_OUT + col_local + 1u);
            }
            store_swiglu_pair(r0, g00, u00, g01, u01);
            store_swiglu_pair(r1, g10, u10, g11, u11);
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 5. Fused HC scale_silu + Marlin up_proj + post_mix + inject (128 blocks for D=2048, 4 warps = 4 HC streams)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void hc_up_post_mix_marlin_impl(
    const bfloat* __restrict__ down,
    const bfloat* __restrict__ normed,
    const uint4* __restrict__ up_marlin,
    const uint* __restrict__ up_sb,
    bfloat* __restrict__ mixed_out,
    bfloat* __restrict__ inject_out,
    const MarlinHcUpParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    __shared__ uint4 sA[2][2][BM * 4u];
    __shared__ float s_mix[4u][BM * 16u];  // 4 streams x BM x 16 cols (4 KiB for BM=16, 8 KiB for BM=32)

    const uint d_block = tgid.x * 16u;
    const uint m_block = tgid.y * BM;
    if (d_block >= p.D || m_block >= p.S) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();  // 0..3 = HC stream c!
    const uint tid = sg_id * 32u + lane;
    const float inv_hc = 1.0f / static_cast<float>(p.HC);

    // Emit inject[m, c] = 2 * sigmoid(down[m, lowrank + c] / HC) from block 0.
    if (tgid.x == 0u && p.emit_inject != 0u && tid < BM * p.HC) {
        const uint r = tid / p.HC;
        const uint cc = tid - r * p.HC;
        const uint gm = m_block + r;
        if (gm < p.S) {
            const float dv =
                static_cast<float>(down[static_cast<size_t>(gm) * static_cast<size_t>(p.down_dim) + p.lowrank + cc]) *
                inv_hc;
            inject_out[static_cast<size_t>(gm) * static_cast<size_t>(p.HC) + cc] = bfloat(2.0f * q4_sigmoid(dv));
        }
    }

    const uint K = p.lowrank;
    const uint k_tiles = K >> 6;
    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    // Warp sg_id owns HC stream c = sg_id at d_block (rows c * D + d_block .. +15).
    const uint n_tile_warp = (sg_id * p.D + d_block) >> 4;
    const size_t warp_tile_base = static_cast<size_t>(n_tile_warp) * static_cast<size_t>(k_tiles);

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    // Load and apply scale_silu(down[gm, gk] * inv_hc) into sA[stage] (down_dim=260 -> 8B aligned uint2!).
    auto load_a_silu = [&](uint stage, uint kt) {
        const uint gk = kt * BK + (a_c8 << 3);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint ar = mi * 16u + a_r0;
            const uint gm = m_block + ar;
            uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
            if (gm < p.S && gk < K) {
                const bfloat* src = down + static_cast<size_t>(gm) * static_cast<size_t>(p.down_dim) + gk;
                const uint2* p2 = reinterpret_cast<const uint2*>(src);
                const uint2 u0 = __ldg(p2);
                const uint2 u1 = __ldg(p2 + 1);
                const uint raw[4] = {u0.x, u0.y, u1.x, u1.y};
                uint res[4];
#pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const float v0 = __uint_as_float(raw[j] << 16) * inv_hc;
                    const float v1 = __uint_as_float(raw[j] & 0xffff0000u) * inv_hc;
                    res[j] = q4_f32x2_to_bf16x2(q4_silu(v0), q4_silu(v1));
                }
                out_u = make_uint4(res[0], res[1], res[2], res[3]);
            }
            sA[stage][a_ks][swizzle_c4(ar, a_c4)] = out_u;
        }
    };

    if (k_tiles > 0u) {
        load_a_silu(0u, 0u);
        threadgroup_barrier_all();

        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const uint cur = kt & 1u;
            const uint nxt = cur ^ 1u;
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
            marlin_tile_mma_k64<BITS, M_TILES>(
                sA[cur],
                up_marlin + tile_idx * W_STRIDE_U4,
                up_sb + tile_idx * 16u,
                lane,
                a_row_off,
                a_c4_off,
                c
            );
            if (kt + 1u < k_tiles) {
                load_a_silu(nxt, kt + 1u);
                threadgroup_barrier_all();
            }
        }
    }

    // Each warp multiplies sigmoid(up[m, c, d]) * normed[m, c, d] and writes into s_mix[c].
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const size_t hc_d = static_cast<size_t>(p.HC) * static_cast<size_t>(p.D);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
        const uint gm0 = m_block + r0;
        const uint gm1 = m_block + r1;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint cc = ni * 8u + tid4 * 2u;
            const uint gd = d_block + cc;
            if (gm0 < p.S && gd + 1u < p.D) {
                const uint n_pair = *reinterpret_cast<const uint*>(
                    normed + static_cast<size_t>(gm0) * hc_d + static_cast<size_t>(sg_id) * static_cast<size_t>(p.D) + gd);
                const float n0 = __uint_as_float(n_pair << 16);
                const float n1 = __uint_as_float(n_pair & 0xffff0000u);
                s_mix[sg_id][r0 * 16u + cc] = q4_sigmoid(c[mi][ni][0]) * n0;
                s_mix[sg_id][r0 * 16u + cc + 1u] = q4_sigmoid(c[mi][ni][1]) * n1;
            }
            if (gm1 < p.S && gd + 1u < p.D) {
                const uint n_pair = *reinterpret_cast<const uint*>(
                    normed + static_cast<size_t>(gm1) * hc_d + static_cast<size_t>(sg_id) * static_cast<size_t>(p.D) + gd);
                const float n0 = __uint_as_float(n_pair << 16);
                const float n1 = __uint_as_float(n_pair & 0xffff0000u);
                s_mix[sg_id][r1 * 16u + cc] = q4_sigmoid(c[mi][ni][2]) * n0;
                s_mix[sg_id][r1 * 16u + cc + 1u] = q4_sigmoid(c[mi][ni][3]) * n1;
            }
        }
    }
    threadgroup_barrier_all();

    // Reduce the 4 streams across all 128 threads (each thread handles M_TILES pairs of bf16).
    const uint out_r_base = tid >> 3;     // 0..15
    const uint out_c2 = (tid & 7u) * 2u;  // 0, 2, .., 14
    const uint gd = d_block + out_c2;
    if (gd + 1u < p.D) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r = mi * 16u + out_r_base;
            const uint gm = m_block + r;
            if (gm < p.S) {
                const uint idx0 = r * 16u + out_c2;
                const uint idx1 = idx0 + 1u;
                const float sum0 = (s_mix[0][idx0] + s_mix[1][idx0]) + (s_mix[2][idx0] + s_mix[3][idx0]);
                const float sum1 = (s_mix[0][idx1] + s_mix[1][idx1]) + (s_mix[2][idx1] + s_mix[3][idx1]);
                *reinterpret_cast<uint*>(mixed_out + static_cast<size_t>(gm) * static_cast<size_t>(p.D) + gd) =
                    q4_f32x2_to_bf16x2(sum0 * inv_hc, sum1 * inv_hc);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 6. Dynamic Non-Empty Task Queue + Persistent Marlin MoE (Gate+Up+SwiGLU & Down)
// -----------------------------------------------------------------------------------------------

// Builds `expert_offsets[0..E]` + `sorted_slots[0..S*top_k]` + compacted BM=16 task queue
// `tasks[0..total_tasks]` where `tasks[i] = {expert, (m_start << 16) | m_cnt}` and `tasks_meta[0] = total_tasks`.
// Single block of 256 threads.
__device__ __forceinline__ void build_marlin_tasks_impl(
    const int* __restrict__ top_idx,
    uint* __restrict__ expert_offsets,
    uint* __restrict__ sorted_slots,
    uint2* __restrict__ tasks,
    uint* __restrict__ tasks_meta,
    const MarlinMoeParams& p
) {
    constexpr uint CAP = 512u;
    constexpr uint THREADS = 256u;
    __shared__ uint counts[CAP];
    __shared__ uint offsets[CAP];
    __shared__ uint task_cnt[CAP];
    __shared__ uint task_off[CAP];

    const uint tid = thread_index_in_threadgroup();
    const uint total_slots = p.S * p.top_k;

    for (uint e = tid; e < p.E; e += THREADS) {
        counts[e] = 0u;
    }
    threadgroup_barrier_all();

    for (uint slot = tid; slot < total_slots; slot += THREADS) {
        const uint e = static_cast<uint>(top_idx[slot]);
        if (e < p.E) {
            atomicAdd(&counts[e], 1u);
        }
    }
    threadgroup_barrier_all();

    // Exclusive prefix sums for both slot offsets and BM=16 task offsets (E <= 256 -> 1 thread does
    // exact deterministic scan in ~1 us, or 8-warp scan).
    if (tid == 0u) {
        uint running_s = 0u;
        uint running_t = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            const uint c = counts[e];
            offsets[e] = running_s;
            expert_offsets[e] = running_s;
            running_s += c;
            const uint tc = (c + 15u) >> 4;
            task_cnt[e] = tc;
            task_off[e] = running_t;
            running_t += tc;
        }
        expert_offsets[p.E] = running_s;
        tasks_meta[0] = running_t;
    }
    threadgroup_barrier_all();

    for (uint slot = tid; slot < total_slots; slot += THREADS) {
        const uint e = static_cast<uint>(top_idx[slot]);
        if (e < p.E) {
            const uint pos = atomicAdd(&offsets[e], 1u);
            sorted_slots[pos] = slot;
        }
    }

    // Populate flat BM=16 task queue in parallel across all experts.
    for (uint e = tid; e < p.E; e += THREADS) {
        const uint tc = task_cnt[e];
        if (tc != 0u) {
            const uint base_s = expert_offsets[e];
            const uint c = counts[e];
            const uint base_t = task_off[e];
            for (uint j = 0u; j < tc; ++j) {
                const uint m_start = base_s + j * 16u;
                const uint m_cnt = min(16u, c - j * 16u);
                tasks[base_t + j] = make_uint2(e, (m_start << 16) | m_cnt);
            }
        }
    }
}

// Persistent Marlin MoE Gate+Up+SwiGLU: BN_OUT=32 SwiGLU cols (4 warps x 8 gate+up pairs),
// BK=64, cp.async double-buffered sA (4 KiB), ZERO sB SMEM, ZERO intra-CTA K-reduction, ZERO empty blocks!
__device__ __forceinline__ void moe_marlin_gate_up_swiglu_4b_impl(
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    constexpr uint BN_OUT = 32u;
    constexpr uint BK = 64u;
    __shared__ uint4 sA[2][2][16u * 4u];  // 4 KiB
    __shared__ uint s_slots[16u];
    __shared__ uint s_toks[16u];

    const uint num_tasks = tasks_meta[0];
    const uint n_blocks = (p.I + BN_OUT - 1u) / BN_OUT;
    const uint total_work = num_tasks * n_blocks;
    if (tgid_x >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.D;
    const uint k_tiles = K >> 6;
    const uint pair_per_expert = (p.I + 7u) >> 3;
    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool out_aligned4 = ((p.I & 1u) == 0u) && ((reinterpret_cast<size_t>(inter_out) & 3u) == 0u);

    for (uint wid = tgid_x; wid < total_work; wid += p.grid_x) {
        const uint task_idx = wid / n_blocks;
        const uint n_blk = wid - task_idx * n_blocks;
        const uint2 tk = tasks[task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;

        if (tid < m_cnt) {
            const uint slot = sorted_slots[m_start + tid];
            s_slots[tid] = slot;
            s_toks[tid] = slot / p.top_k;
        }
        threadgroup_barrier_all();

        const bfloat* a_row_ptr =
            (a_r0 < m_cnt) ? (x + static_cast<size_t>(s_toks[a_r0]) * static_cast<size_t>(K)) : nullptr;
        const uint pair_warp = n_blk * 4u + sg_id;
        const bool warp_valid = pair_warp < pair_per_expert;
        const size_t warp_tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(pair_per_expert) +
             static_cast<size_t>(warp_valid ? pair_warp : 0u)) *
            static_cast<size_t>(k_tiles);

        float c[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};

        auto issue_load_a = [&](uint stage, uint kt) {
            const uint gk_a = kt * BK + (a_c8 << 3);
            if (x_aligned16) {
                const bool pred = (a_row_ptr != nullptr);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r0, a_c4)], pred ? (a_row_ptr + gk_a) : x, pred);
                q4_cp_async_commit();
            } else {
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (a_row_ptr != nullptr) {
                    const uint* up = reinterpret_cast<const uint*>(a_row_ptr + gk_a);
                    v = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(a_r0, a_c4)] = v;
            }
        };

        issue_load_a(0u, 0u);
        if (x_aligned16) q4_cp_async_wait0();
        threadgroup_barrier_all();

        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const uint cur = kt & 1u;
            const uint nxt = cur ^ 1u;
            if (kt + 1u < k_tiles) {
                issue_load_a(nxt, kt + 1u);
            }
            if (warp_valid) {
                const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
                marlin_tile_mma_k64<4, 1u>(
                    sA[cur],
                    gu_marlin + tile_idx * 32u,
                    sb_marlin + tile_idx * 16u,
                    lane,
                    a_row_off,
                    a_c4_off,
                    c
                );
            }
            if (kt + 1u < k_tiles) {
                if (x_aligned16) q4_cp_async_wait0();
                threadgroup_barrier_all();
            }
        }

        const uint gn = n_blk * BN_OUT + sg_id * 8u + tid4 * 2u;
        if (gn < p.I) {
            const uint r0 = gid;
            const uint r1 = gid + 8u;
            if (r0 < m_cnt) {
                const float o0 = q4_silu(c[0][0][0]) * c[0][1][0];
                const float o1 = q4_silu(c[0][0][1]) * c[0][1][1];
                bfloat* dst = inter_out + static_cast<size_t>(s_slots[r0]) * static_cast<size_t>(p.I) + gn;
                if (gn + 1u < p.I) {
                    const uint packed = q4_f32x2_to_bf16x2(o0, o1);
                    if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                } else {
                    dst[0] = bfloat(o0);
                }
            }
            if (r1 < m_cnt) {
                const float o0 = q4_silu(c[0][0][2]) * c[0][1][2];
                const float o1 = q4_silu(c[0][0][3]) * c[0][1][3];
                bfloat* dst = inter_out + static_cast<size_t>(s_slots[r1]) * static_cast<size_t>(p.I) + gn;
                if (gn + 1u < p.I) {
                    const uint packed = q4_f32x2_to_bf16x2(o0, o1);
                    if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                } else {
                    dst[0] = bfloat(o0);
                }
            }
        }
        threadgroup_barrier_all();
    }
}

// Persistent Marlin MoE Down: BN=64 output cols (4 warps x 16 cols), BK=64, cp.async double-buffered
// sA (4 KiB), ZERO sB SMEM, ZERO empty blocks, scales by top_weights[slot] in registers!
__device__ __forceinline__ void moe_marlin_down_4b_impl(
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ expert_out,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    __shared__ uint4 sA[2][2][16u * 4u];  // 4 KiB
    __shared__ uint s_slots[16u];
    __shared__ float s_w[16u];

    const uint num_tasks = tasks_meta[0];
    const uint n_blocks = (p.D + BN - 1u) / BN;
    const uint total_work = num_tasks * n_blocks;
    if (tgid_x >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.I;
    const uint k_tiles = K >> 6;
    const uint n_tiles_expert = (p.D + 15u) >> 4;
    const bool inter_aligned16 = ((reinterpret_cast<size_t>(inter) & 15u) == 0u);
    const bool out_aligned4 = ((p.D & 1u) == 0u) && ((reinterpret_cast<size_t>(expert_out) & 3u) == 0u);

    for (uint wid = tgid_x; wid < total_work; wid += p.grid_x) {
        const uint task_idx = wid / n_blocks;
        const uint n_blk = wid - task_idx * n_blocks;
        const uint2 tk = tasks[task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;

        if (tid < m_cnt) {
            const uint slot = sorted_slots[m_start + tid];
            s_slots[tid] = slot;
            s_w[tid] = top_weights[slot];
        }
        threadgroup_barrier_all();

        const bfloat* a_row_ptr =
            (a_r0 < m_cnt) ? (inter + static_cast<size_t>(s_slots[a_r0]) * static_cast<size_t>(K)) : nullptr;
        const uint n_tile_warp = n_blk * 4u + sg_id;
        const bool warp_valid = n_tile_warp < n_tiles_expert;
        const size_t warp_tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(n_tiles_expert) +
             static_cast<size_t>(warp_valid ? n_tile_warp : 0u)) *
            static_cast<size_t>(k_tiles);

        float c[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};

        auto issue_load_a = [&](uint stage, uint kt) {
            const uint gk_a = kt * BK + (a_c8 << 3);
            if (inter_aligned16) {
                const bool pred = (a_row_ptr != nullptr);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r0, a_c4)], pred ? (a_row_ptr + gk_a) : inter, pred);
                q4_cp_async_commit();
            } else {
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (a_row_ptr != nullptr) {
                    const uint* up = reinterpret_cast<const uint*>(a_row_ptr + gk_a);
                    v = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(a_r0, a_c4)] = v;
            }
        };

        issue_load_a(0u, 0u);
        if (inter_aligned16) q4_cp_async_wait0();
        threadgroup_barrier_all();

        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const uint cur = kt & 1u;
            const uint nxt = cur ^ 1u;
            if (kt + 1u < k_tiles) {
                issue_load_a(nxt, kt + 1u);
            }
            if (warp_valid) {
                const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
                marlin_tile_mma_k64<4, 1u>(
                    sA[cur],
                    down_marlin + tile_idx * 32u,
                    sb_marlin + tile_idx * 16u,
                    lane,
                    a_row_off,
                    a_c4_off,
                    c
                );
            }
            if (kt + 1u < k_tiles) {
                if (inter_aligned16) q4_cp_async_wait0();
                threadgroup_barrier_all();
            }
        }

        const uint r0 = gid;
        const uint r1 = gid + 8u;
        const uint warp_n = n_blk * BN + sg_id * 16u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint gn = warp_n + ni * 8u + tid4 * 2u;
            if (gn < p.D) {
                if (r0 < m_cnt) {
                    const float wt0 = s_w[r0];
                    bfloat* dst = expert_out + static_cast<size_t>(s_slots[r0]) * static_cast<size_t>(p.D) + gn;
                    if (gn + 1u < p.D) {
                        const uint packed = q4_f32x2_to_bf16x2(c[0][ni][0] * wt0, c[0][ni][1] * wt0);
                        if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                        else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                    } else {
                        dst[0] = bfloat(c[0][ni][0] * wt0);
                    }
                }
                if (r1 < m_cnt) {
                    const float wt1 = s_w[r1];
                    bfloat* dst = expert_out + static_cast<size_t>(s_slots[r1]) * static_cast<size_t>(p.D) + gn;
                    if (gn + 1u < p.D) {
                        const uint packed = q4_f32x2_to_bf16x2(c[0][ni][2] * wt1, c[0][ni][3] * wt1);
                        if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                        else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                    } else {
                        dst[0] = bfloat(c[0][ni][2] * wt1);
                    }
                }
            }
        }
        threadgroup_barrier_all();
    }
}

#endif  // __CUDA_ARCH__ >= 800

}  // namespace marlin_detail

// -----------------------------------------------------------------------------------------------
// Entry points
// -----------------------------------------------------------------------------------------------

Q4_KERNEL marlin_repack_4b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_4b_tile(w_q, scales, biases, out_w, out_sb, tg.x, tg.y, tg.z, p.N, p.K,
                                  marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_8b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_8b_tile(w_q, scales, biases, out_w, out_sb, tg.x, tg.y, tg.z, p.N, p.K,
                                  marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_gate_up_4b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_gate_up_tile<4>(gate_w, gate_s, gate_b, up_w, up_s, up_b, out_w, out_sb,
                                          tg.x, tg.y, tg.z, p.N, p.K, marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_gate_up_8b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_gate_up_tile<8>(gate_w, gate_s, gate_b, up_w, up_s, up_b, out_w, out_sb,
                                          tg.x, tg.y, tg.z, p.N, p.K, marlin_detail::ctz_u32(p.G));
}

#define MARLIN_GEMM_ARGS                                                                               \
    Q4_GRID_PARAM, const bfloat* __restrict__ x, const uint4* __restrict__ w_marlin,                   \
        const uint* __restrict__ sb_marlin, bfloat* __restrict__ y, float* __restrict__ partial,       \
        uint* __restrict__ done, const marlin_detail::MarlinGemmParams p

#define MARLIN_HC_UP_ARGS                                                                              \
    Q4_GRID_PARAM, const bfloat* __restrict__ down, const bfloat* __restrict__ normed,                 \
        const uint4* __restrict__ up_marlin, const uint* __restrict__ up_sb,                           \
        bfloat* __restrict__ mixed_out, bfloat* __restrict__ inject_out,                               \
        const marlin_detail::MarlinHcUpParams p

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

Q4_KERNEL_BOUNDS(128, 6) qmm_marlin16_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmm_marlin32_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmm_marlin16_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<8, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmm_marlin32_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<8, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 6) qmm_marlin_swiglu16_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_swiglu_impl<4, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmm_marlin_swiglu32_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_swiglu_impl<4, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmm_marlin_swiglu16_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_swiglu_impl<8, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmm_marlin_swiglu32_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_swiglu_impl<8, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_marlin16_4b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<4, 16u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_marlin32_4b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<4, 32u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_marlin16_8b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<8, 16u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_marlin32_8b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<8, 32u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}

Q4_KERNEL moe_build_marlin_tasks_native(
    Q4_GRID_PARAM,
    const int* __restrict__ top_idx,
    uint* __restrict__ expert_offsets,
    uint* __restrict__ sorted_slots,
    uint2* __restrict__ tasks,
    uint* __restrict__ tasks_meta,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    (void)q4_block_offset;
    marlin_detail::build_marlin_tasks_impl(top_idx, expert_offsets, sorted_slots, tasks, tasks_meta, p);
}

Q4_KERNEL_BOUNDS(128, 6) moe_marlin_gate_up_swiglu_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_gate_up_swiglu_4b_impl(x, sorted_slots, tasks, tasks_meta, gu_marlin, sb_marlin,
                                                     inter_out, p, threadgroup_position_in_grid().x);
}

Q4_KERNEL_BOUNDS(128, 6) moe_marlin_down_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ expert_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_down_4b_impl(inter, sorted_slots, top_weights, tasks, tasks_meta, down_marlin,
                                           sb_marlin, expert_out, p, threadgroup_position_in_grid().x);
}

#else
// Pre-SM80 stubs so the single CUDA translation unit compiles cleanly on Turing/Volta/Pascal.
#define MARLIN_STUB_GEMM(NAME) \
    Q4_KERNEL NAME(MARLIN_GEMM_ARGS) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)x; (void)w_marlin; (void)sb_marlin; (void)y; (void)partial; (void)done; (void)p; }
#define MARLIN_STUB_HC(NAME) \
    Q4_KERNEL NAME(MARLIN_HC_UP_ARGS) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)down; (void)normed; (void)up_marlin; (void)up_sb; (void)mixed_out; (void)inject_out; (void)p; }

MARLIN_STUB_GEMM(qmm_marlin16_4b)
MARLIN_STUB_GEMM(qmm_marlin32_4b)
MARLIN_STUB_GEMM(qmm_marlin16_8b)
MARLIN_STUB_GEMM(qmm_marlin32_8b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu16_4b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu32_4b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu16_8b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu32_8b)
MARLIN_STUB_HC(hc_up_post_mix_marlin16_4b)
MARLIN_STUB_HC(hc_up_post_mix_marlin32_4b)
MARLIN_STUB_HC(hc_up_post_mix_marlin16_8b)
MARLIN_STUB_HC(hc_up_post_mix_marlin32_8b)

Q4_KERNEL moe_build_marlin_tasks_native(
    Q4_GRID_PARAM, const int* __restrict__ a, uint* __restrict__ b, uint* __restrict__ c,
    uint2* __restrict__ d, uint* __restrict__ e, const marlin_detail::MarlinMoeParams p
) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)a; (void)b; (void)c; (void)d; (void)e; (void)p; }

Q4_KERNEL moe_marlin_gate_up_swiglu_4b(
    Q4_GRID_PARAM, const bfloat* __restrict__ a, const uint* __restrict__ b, const uint2* __restrict__ c,
    const uint* __restrict__ d, const uint4* __restrict__ e, const uint* __restrict__ f,
    bfloat* __restrict__ g, const marlin_detail::MarlinMoeParams p
) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)p; }

Q4_KERNEL moe_marlin_down_4b(
    Q4_GRID_PARAM, const bfloat* __restrict__ a, const uint* __restrict__ b, const float* __restrict__ c,
    const uint2* __restrict__ d, const uint* __restrict__ e, const uint4* __restrict__ f,
    const uint* __restrict__ g, bfloat* __restrict__ h, const marlin_detail::MarlinMoeParams p
) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)p; }

#undef MARLIN_STUB_HC
#undef MARLIN_STUB_GEMM
#endif

#undef MARLIN_HC_UP_ARGS
#undef MARLIN_GEMM_ARGS
