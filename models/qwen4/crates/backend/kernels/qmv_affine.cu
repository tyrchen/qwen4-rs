#include "common.cuh"

// CUDA port of crates/metal-runtime/shaders/qmv_affine.metal: affine (MLX layout) quantized
// matrix-vector / small-M matrix-matrix products y = x @ dequant(W)^T, BITS in {3, 4, 6, 8},
// group size G in {64, 128}.
//
//   - qmv_affine_{8,6,4,3}b / qmv_narrow_{8,6,4,3}b: M == 1, NR = 4 / NR = 1 rows per warp.
//   - qmm_m{2,3,4}_{8,6,4,3}b:                     M fixed at compile time (2, 3, 4).
//   - qmm_small_m_{8,6,4,3}b:                      generic 5 <= M <= 8.
//     All of the above: dispatch_threads((32, grid_y, 1), (32, 4, 1)); thread_position_in_grid.y
//     is the global warp index, each lane covers 8 consecutive K elements per 256-wide K step.
//   - qmm_tiled_{8,6,4,3}b: M >= 9 prefill. Replaces the Apple-only NAX qmm_nax_* kernels with a
//     SIMT shared-memory tiled GEMM: dispatch_threadgroups((ceil(N/64), ceil(M/64), 1), (32, 4, 1)),
//     128 threads per 64x64 output tile, BK = 64.

namespace qmv_detail {

// Byte-identical to QuantParams in crates/metal-runtime/src/quant.rs (#[repr(C)] m, n, k, g).
struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G;  // group size (64 or 128)
};

// log2(G) for the power-of-two group size (Metal: ctz(p.G)).
__device__ __forceinline__ uint group_shift(uint g) { return static_cast<uint>(__ffs(static_cast<int>(g)) - 1); }

// Unpacks 8 quantized weights starting at k_idx (k_idx % 8 == 0). The load widths match the Metal
// kernel, so the same buffer alignment requirements apply.
template <int BITS> __device__ __forceinline__ void load_8_weights(const uchar* row_bytes, uint k_idx, float (&w)[8]);

template <> __device__ __forceinline__ void load_8_weights<8>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    // Metal reads two uchar4 (4-byte aligned): two little-endian 32-bit words.
    const uint* p = reinterpret_cast<const uint*>(row_bytes + k_idx);
    const uint a = p[0];
    const uint b = p[1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] = static_cast<float>((a >> (8 * i)) & 0xFFu);
        w[i + 4] = static_cast<float>((b >> (8 * i)) & 0xFFu);
    }
}

template <> __device__ __forceinline__ void load_8_weights<4>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uint packed = *reinterpret_cast<const uint*>(row_bytes + (k_idx >> 1));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>((packed >> (4 * i)) & 0xFu);
    }
}

template <> __device__ __forceinline__ void load_8_weights<6>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const ushort* p16 = reinterpret_cast<const ushort*>(row_bytes + (k_idx >> 2) * 3);
    const uint w0 = static_cast<uint>(p16[0]);
    const uint w1 = static_cast<uint>(p16[1]);
    const uint w2 = static_cast<uint>(p16[2]);
    w[0] = static_cast<float>(w0 & 0x3Fu);
    w[1] = static_cast<float>((w0 >> 6) & 0x3Fu);
    w[2] = static_cast<float>(((w0 >> 12) | (w1 << 4)) & 0x3Fu);
    w[3] = static_cast<float>((w1 >> 2) & 0x3Fu);
    w[4] = static_cast<float>((w1 >> 8) & 0x3Fu);
    w[5] = static_cast<float>(((w1 >> 14) | (w2 << 2)) & 0x3Fu);
    w[6] = static_cast<float>((w2 >> 4) & 0x3Fu);
    w[7] = static_cast<float>((w2 >> 10) & 0x3Fu);
}

template <> __device__ __forceinline__ void load_8_weights<3>(const uchar* row_bytes, uint k_idx, float (&w)[8]) {
    const uchar* p = row_bytes + (k_idx >> 3) * 3;
    const uint bits24 = static_cast<uint>(p[0]) | (static_cast<uint>(p[1]) << 8) | (static_cast<uint>(p[2]) << 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = static_cast<float>((bits24 >> (3 * i)) & 0x7u);
    }
}

// Loads 8 consecutive bf16 activations as two 8-byte words (Metal: two bfloat4 loads).
__device__ __forceinline__ void load_x8(const bfloat* src, float (&xv)[8]) {
    const uint2* p = reinterpret_cast<const uint2*>(src);
    const uint2 lo = p[0];
    const uint2 hi = p[1];
    const uint words[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xv[2 * i] = q4_bf16_to_f32(static_cast<ushort>(words[i] & 0xFFFFu));
        xv[2 * i + 1] = q4_bf16_to_f32(static_cast<ushort>(words[i] >> 16));
    }
}

__device__ __forceinline__ float sum8(const float (&xv)[8]) {
    return ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
}

// 2-way ILP dot product (same association order as the Metal dot8_ilp).
__device__ __forceinline__ float dot8_ilp(const float (&w)[8], const float (&x)[8]) {
    const float d0 = fmaf(w[0], x[0], fmaf(w[2], x[2], fmaf(w[4], x[4], w[6] * x[6])));
    const float d1 = fmaf(w[1], x[1], fmaf(w[3], x[3], fmaf(w[5], x[5], w[7] * x[7])));
    return d0 + d1;
}

// Per-row base pointers into W, scales and biases (rows past N clamp to N - 1, never written).
template <int BITS> struct RowPtrs {
    const uchar* w;
    const bfloat* s;
    const bfloat* b;

    __device__ __forceinline__ void init(const uchar* w_q, const bfloat* scales, const bfloat* biases,
                                         const QuantParams& p, uint row, uint n_groups) {
        const size_t row_stride_bytes = (static_cast<size_t>(p.K) * static_cast<size_t>(BITS)) >> 3;
        const uint r = min(row, p.N - 1);
        w = w_q + static_cast<size_t>(r) * row_stride_bytes;
        s = scales + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
        b = biases + static_cast<size_t>(r) * static_cast<size_t>(n_groups);
    }
};

// 1. M == 1 QMV and 2. compile-time small-M QMM (M = 2, 3, 4) ------------------------------------
//
// One warp owns NR consecutive output rows; every lane walks K in q4q chunks (16 bytes for 8/4-bit,
// 12 bytes for 6/3-bit) with U chunks in flight per row, so a warp keeps NR * U wide loads
// outstanding instead of one 8-byte load per K step. M activation rows share each weight load.

template <int BITS, uint M, uint NR>
__device__ __forceinline__ void qmv_rows_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                              const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                              bfloat* __restrict__ y, const QuantParams& p, uint lane, uint sg_id) {
    const uint row0 = sg_id * NR;
    // Warp-uniform exit: the whole warp shares sg_id, so the reductions below stay convergent.
    if (row0 >= p.N) {
        return;
    }
    const uint K = p.K;
    const uint g_shift = group_shift(p.G);

    q4q::Row rows[NR];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
        rows[r] = q4q::row_of<BITS>(w_q, scales, biases, min(row0 + r, p.N - 1), K, g_shift);
    }
    q4q::XBf16 xs[M];
#pragma unroll
    for (uint m = 0; m < M; ++m) {
        xs[m] = q4q::XBf16{x + static_cast<size_t>(m) * static_cast<size_t>(K)};
    }
    float acc[NR][M];
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            acc[r][m] = 0.0f;
        }
    }
    q4q::rows_dot_multi<BITS, q4q::DefaultCw<BITS>::value, NR, M, q4q::WarpUnroll<BITS, NR>::value, 32>(rows, xs, K, g_shift,
                                                                                              lane, acc);
#pragma unroll
    for (uint r = 0; r < NR; ++r) {
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float total = q4q::subgroup_sum<32>(acc[r][m]);
            if (lane == 0 && (row0 + r) < p.N) {
                y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + row0 + r] = bfloat(total);
            }
        }
    }
}

template <int BITS, uint NR>
__device__ __forceinline__ void qmv_affine_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                                const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                                bfloat* __restrict__ y, const QuantParams& p, uint lane, uint sg_id) {
    qmv_rows_impl<BITS, 1, NR>(x, w_q, scales, biases, y, p, lane, sg_id);
}

// 1b. Split-K QMV/QMM for M = 1..4 tokens (LaunchTuning::qmv_split_k_warps): one output row per
// block, the block's W warps each covering K / W consecutive inputs (a whole number of quantization
// groups, checked by the launcher), combined through shared memory. Every token's sum runs in the
// same order for every M, so MTP verification (M > 1) reproduces single-token decode bit for bit.
// Launched with dispatch_threadgroups((N, 1, 1), (32, W, 1)), so every thread is inside the grid
// and reaches the barrier.
template <int BITS, uint M>
__device__ __forceinline__ void qmv_splitk_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                                const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                                bfloat* __restrict__ y, const QuantParams& p, uint row) {
    constexpr uint CW = q4q::DefaultCw<BITS>::value;
    __shared__ float partial[M][32];
    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    const uint warps = simdgroups_per_threadgroup();
    const uint g_shift = group_shift(p.G);
    const uint k_len = p.K / warps;
    const uint k0 = warp * k_len;

    q4q::Row rows[1] = {q4q::row_of<BITS>(w_q, scales, biases, row, p.K, g_shift)};
    rows[0].w += (static_cast<size_t>(k0) * BITS) >> 3;
    rows[0].s += k0 >> g_shift;
    rows[0].b += k0 >> g_shift;
    q4q::XBf16 xs[M];
    float acc[1][M];
#pragma unroll
    for (uint m = 0; m < M; ++m) {
        xs[m] = q4q::XBf16{x + static_cast<size_t>(m) * static_cast<size_t>(p.K) + k0};
        acc[0][m] = 0.0f;
    }
    // With 2048+ blocks x 4 warps = 8192+ warps in flight, U = 1 minimizes register pressure and
    // loop overhead while keeping SMs saturated.
    q4q::rows_dot_multi<BITS, CW, 1, M, 1, 32>(rows, xs, k_len, g_shift, lane, acc);
#pragma unroll
    for (uint m = 0; m < M; ++m) {
        const float total = q4q::subgroup_sum<32>(acc[0][m]);
        if (lane == 0) {
            partial[m][warp] = total;
        }
    }
    threadgroup_barrier_all();
    if (warp == 0) {
#pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float sum = simd_sum(lane < warps ? partial[m][lane] : 0.0f);
            if (lane == 0) {
                y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + row] = bfloat(sum);
            }
        }
    }
}

template <int BITS, uint M_FIXED, uint NR>
__device__ __forceinline__ void qmm_fixed_m_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                                 const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                                 bfloat* __restrict__ y, const QuantParams& p, uint lane, uint sg_id) {
    qmv_rows_impl<BITS, M_FIXED, NR>(x, w_q, scales, biases, y, p, lane, sg_id);
}

// Generic small-M / narrow-N kernel on CUDA (NR = 1 row/warp -> N/4 blocks, saturating 108-SM
// GPUs for N = 1024..2048 across M = 5..32). Uses 128-bit q4q::load_raw __ldg chunks so weights
// are read once per 16 tokens in exact q4q summation order.
template <int BITS>
__device__ __forceinline__ void qmm_small_m_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                                 const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                                 bfloat* __restrict__ y, const QuantParams& p, uint lane, uint sg_id) {
    constexpr uint CW = q4q::DefaultCw<BITS>::value;
    constexpr uint STEP = 32u * CW;
    const uint row = sg_id;
    if (row >= p.N) {
        return;
    }
    const uint K = p.K;
    const uint g_shift = group_shift(p.G);
    const q4q::Row rptr = q4q::row_of<BITS>(w_q, scales, biases, row, K, g_shift);

    for (uint m0 = 0u; m0 < p.M; m0 += 16u) {
        const uint m_cnt = min(16u, p.M - m0);
        float acc[16];
#pragma unroll
        for (uint m = 0u; m < 16u; ++m) {
            acc[m] = 0.0f;
        }

        for (uint kb = 0u; kb < K; kb += STEP) {
            const uint k_idx = kb + lane * CW;
            if (k_idx < K) {
                const uint g_idx = k_idx >> g_shift;
                const size_t byte = (static_cast<size_t>(k_idx) * static_cast<size_t>(BITS)) >> 3;
                const q4q::Raw raw = q4q::load_raw<BITS, CW>(rptr.w + byte);
                const float sc = q4q::ldg_bf16(rptr.s + g_idx);
                const float bi = q4q::ldg_bf16(rptr.b + g_idx);
                if (m_cnt <= 8u) {
#pragma unroll
                    for (uint m = 0u; m < 8u; ++m) {
                        if (m < m_cnt) {
                            const q4q::XBf16 xm{x + static_cast<size_t>(m0 + m) * static_cast<size_t>(K)};
                            float dot = 0.0f;
                            float xs = 0.0f;
#pragma unroll
                            for (uint s8 = 0u; s8 < CW / 8u; ++s8) {
                                float xv[8];
                                xs += xm.load8(k_idx + s8 * 8u, xv);
                                dot += q4q::dot8_raw<BITS>(raw, s8, xv);
                            }
                            acc[m] += fmaf(dot, sc, xs * bi);
                        }
                    }
                } else {
#pragma unroll
                    for (uint m = 0u; m < 16u; ++m) {
                        if (m < m_cnt) {
                            const q4q::XBf16 xm{x + static_cast<size_t>(m0 + m) * static_cast<size_t>(K)};
                            float dot = 0.0f;
                            float xs = 0.0f;
#pragma unroll
                            for (uint s8 = 0u; s8 < CW / 8u; ++s8) {
                                float xv[8];
                                xs += xm.load8(k_idx + s8 * 8u, xv);
                                dot += q4q::dot8_raw<BITS>(raw, s8, xv);
                            }
                            acc[m] += fmaf(dot, sc, xs * bi);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (uint m = 0u; m < 16u; ++m) {
            if (m < m_cnt) {
                const float total = q4q::subgroup_sum<32>(acc[m]);
                if (lane == 0u) {
                    y[static_cast<size_t>(m0 + m) * static_cast<size_t>(p.N) + row] = bfloat(total);
                }
            }
        }
    }
}

// Split-K small-M / ultra-narrow-N kernel (N <= 512, e.g. hc.down N=260 K=8192 and shared_gate
// N=1 K=2048): one block per output row, `blockDim.y` warps split K evenly using 128-bit
// q4q::load_raw __ldg chunks in exact q4q summation order.
template <int BITS>
__device__ __forceinline__ void qmm_splitk_small_m_impl(
    const bfloat* __restrict__ x,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    bfloat* __restrict__ y,
    const QuantParams& p,
    uint row
) {
    if (row >= p.N) {
        return;
    }
    constexpr uint CW = q4q::DefaultCw<BITS>::value;
    constexpr uint STEP = 32u * CW;
    __shared__ float partial[16][32];
    const uint warps = blockDim.y;
    const uint warp = threadIdx.y;
    const uint lane = threadIdx.x;
    const uint K = p.K;
    const uint g_shift = group_shift(p.G);
    const uint k_len = K / warps;
    const uint k0 = warp * k_len;

    const q4q::Row rptr = q4q::row_of<BITS>(w_q, scales, biases, row, K, g_shift);

    for (uint m0 = 0u; m0 < p.M; m0 += 16u) {
        const uint m_cnt = min(16u, p.M - m0);
        float acc[16];
#pragma unroll
        for (uint m = 0u; m < 16u; ++m) {
            acc[m] = 0.0f;
        }

        for (uint k_rel = 0u; k_rel < k_len; k_rel += STEP) {
            const uint k_off = k_rel + lane * CW;
            if (k_off < k_len) {
                const uint k_idx = k0 + k_off;
                const uint g_idx = k_idx >> g_shift;
                const size_t byte = (static_cast<size_t>(k_idx) * static_cast<size_t>(BITS)) >> 3;
                const q4q::Raw raw = q4q::load_raw<BITS, CW>(rptr.w + byte);
                const float sc = q4q::ldg_bf16(rptr.s + g_idx);
                const float bi = q4q::ldg_bf16(rptr.b + g_idx);
                if (m_cnt <= 8u) {
#pragma unroll
                    for (uint m = 0u; m < 8u; ++m) {
                        if (m < m_cnt) {
                            const q4q::XBf16 xm{x + static_cast<size_t>(m0 + m) * static_cast<size_t>(K)};
                            float dot = 0.0f;
                            float xs = 0.0f;
#pragma unroll
                            for (uint s8 = 0u; s8 < CW / 8u; ++s8) {
                                float xv[8];
                                xs += xm.load8(k_idx + s8 * 8u, xv);
                                dot += q4q::dot8_raw<BITS>(raw, s8, xv);
                            }
                            acc[m] += fmaf(dot, sc, xs * bi);
                        }
                    }
                } else {
#pragma unroll
                    for (uint m = 0u; m < 16u; ++m) {
                        if (m < m_cnt) {
                            const q4q::XBf16 xm{x + static_cast<size_t>(m0 + m) * static_cast<size_t>(K)};
                            float dot = 0.0f;
                            float xs = 0.0f;
#pragma unroll
                            for (uint s8 = 0u; s8 < CW / 8u; ++s8) {
                                float xv[8];
                                xs += xm.load8(k_idx + s8 * 8u, xv);
                                dot += q4q::dot8_raw<BITS>(raw, s8, xv);
                            }
                            acc[m] += fmaf(dot, sc, xs * bi);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (uint m = 0u; m < 16u; ++m) {
            if (m < m_cnt) {
                const float total = q4q::subgroup_sum<32>(acc[m]);
                if (lane == 0u) {
                    partial[m][warp] = total;
                }
            }
        }
        threadgroup_barrier_all();
        if (warp == 0u) {
#pragma unroll
            for (uint m = 0u; m < 16u; ++m) {
                if (m < m_cnt) {
                    const float sum = simd_sum(lane < warps ? partial[m][lane] : 0.0f);
                    if (lane == 0u) {
                        y[static_cast<size_t>(m0 + m) * static_cast<size_t>(p.N) + row] = bfloat(sum);
                    }
                }
            }
        }
        threadgroup_barrier_all();
    }
}

// 3. Tiled QMM: SM80+ BF16 Tensor Core (`mma.sync.aligned.m16n8k16` + `ldmatrix.x4` + XOR-swizzled
//    SMEM, 8 KiB total SMEM) with dynamic `m_rem <= 16` ultra-fast continuous-batching path
//    (4 warps × 16 cols = 16x64 output tile, zero wasted rows for batch=5..16!) and 64x64 prefill
//    path (2x2 warp grid, 32x32 per warp). Falls back to portable SIMT on < SM80.

constexpr uint TILE_BM = 64;
constexpr uint TILE_BN = 64;
constexpr uint TILE_BK = 64;
constexpr uint TILE_THREADS = 128;
constexpr uint TILE_STRIDE = 65;
constexpr uint MICRO_M = TILE_BM / 8;
constexpr uint MICRO_N = TILE_BN / 16;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint qmm_swizzle_c4(uint r, uint c4) {
    return (r << 2) | (c4 ^ ((r >> 1) & 3u));
}

template <int BITS>
__device__ __forceinline__ uint4 dequant_8_bf16_u4(
    const uchar* w_row,
    uint k_idx,
    float sc,
    float bi
) {
    float wv[8];
    load_8_weights<BITS>(w_row, k_idx, wv);
    return make_uint4(
        q4_f32x2_to_bf16x2(fmaf(wv[0], sc, bi), fmaf(wv[1], sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(wv[2], sc, bi), fmaf(wv[3], sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(wv[4], sc, bi), fmaf(wv[5], sc, bi)),
        q4_f32x2_to_bf16x2(fmaf(wv[6], sc, bi), fmaf(wv[7], sc, bi))
    );
}

template <int BITS>
__device__ __forceinline__ void dequant_16_bf16_u4x2(
    const uchar* w_row,
    uint k_idx,
    float sc,
    float bi,
    uint4& out0,
    uint4& out1
) {
    if constexpr (BITS == 8) {
        const uint4 p = __ldg(reinterpret_cast<const uint4*>(w_row + k_idx));
        out0 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(p.x & 0xffu), sc, bi), fmaf(float((p.x >> 8) & 0xffu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.x >> 16) & 0xffu), sc, bi), fmaf(float(p.x >> 24), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float(p.y & 0xffu), sc, bi), fmaf(float((p.y >> 8) & 0xffu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.y >> 16) & 0xffu), sc, bi), fmaf(float(p.y >> 24), sc, bi))
        );
        out1 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(p.z & 0xffu), sc, bi), fmaf(float((p.z >> 8) & 0xffu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.z >> 16) & 0xffu), sc, bi), fmaf(float(p.z >> 24), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float(p.w & 0xffu), sc, bi), fmaf(float((p.w >> 8) & 0xffu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.w >> 16) & 0xffu), sc, bi), fmaf(float(p.w >> 24), sc, bi))
        );
    } else if constexpr (BITS == 4) {
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(w_row + (k_idx >> 1)));
        out0 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(p.x & 0xfu), sc, bi), fmaf(float((p.x >> 4) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.x >> 8) & 0xfu), sc, bi), fmaf(float((p.x >> 12) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.x >> 16) & 0xfu), sc, bi), fmaf(float((p.x >> 20) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.x >> 24) & 0xfu), sc, bi), fmaf(float(p.x >> 28), sc, bi))
        );
        out1 = make_uint4(
            q4_f32x2_to_bf16x2(fmaf(float(p.y & 0xfu), sc, bi), fmaf(float((p.y >> 4) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.y >> 8) & 0xfu), sc, bi), fmaf(float((p.y >> 12) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.y >> 16) & 0xfu), sc, bi), fmaf(float((p.y >> 20) & 0xfu), sc, bi)),
            q4_f32x2_to_bf16x2(fmaf(float((p.y >> 24) & 0xfu), sc, bi), fmaf(float(p.y >> 28), sc, bi))
        );
    } else {
        out0 = dequant_8_bf16_u4<BITS>(w_row, k_idx, sc, bi);
        out1 = dequant_8_bf16_u4<BITS>(w_row, k_idx + 8u, sc, bi);
    }
}

__device__ __forceinline__ void load_a_u4_checked(
    uint4* dst,
    const bfloat* x,
    uint gm,
    uint gk,
    uint M,
    uint K,
    bool x_aligned16
) {
    if (gm < M && gk + 8u <= K) {
        const bfloat* xp = x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk;
        if (x_aligned16) {
            *dst = __ldg(reinterpret_cast<const uint4*>(xp));
        } else {
            const uint2* p2 = reinterpret_cast<const uint2*>(xp);
            const uint2 a = __ldg(p2);
            const uint2 b = __ldg(p2 + 1);
            *dst = make_uint4(a.x, a.y, b.x, b.y);
        }
    } else if (gm < M && gk < K) {
        ushort tmp[8];
        const bfloat* xp = x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk;
#pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            tmp[i] = (gk + i < K) ? xp[i].bits : 0u;
        }
        *dst = *reinterpret_cast<const uint4*>(tmp);
    } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
    }
}

template <int BITS>
__device__ __forceinline__ void qmm_tiled_sm80_impl(
    const bfloat* __restrict__ x,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    bfloat* __restrict__ y,
    const QuantParams& p,
    uint3 tgid
) {
    constexpr uint TC_BK = 32u;
    __shared__ uint4 sA[TILE_BM * 4];  // 64 rows x 32 bf16 = 4 KiB
    __shared__ uint4 sB[TILE_BN * 4];  // 64 rows x 32 bf16 = 4 KiB

    const uint m_block = tgid.y * TILE_BM;
    const uint n_block = tgid.x * TILE_BN;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }
    const uint m_rem = min(TILE_BM, p.M - m_block);
    const uint K = p.K;
    const uint g_shift = group_shift(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_stride_bytes = (static_cast<size_t>(K) * static_cast<size_t>(BITS)) >> 3;
    const bool x_aligned16 = ((K & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    // W dequant loader mapping: 128 threads load 64 rows x 32 weights = 16 weights (2 uint4) per thread.
    const uint b_row = tid >> 1;          // 0..63
    const uint b_half = tid & 1u;         // 0 -> c4={0,1}, 1 -> c4={2,3}
    const uint gn_b = n_block + b_row;
    const bool b_valid = gn_b < p.N;
    const uchar* b_wr = b_valid ? w_q + static_cast<size_t>(gn_b) * row_stride_bytes : w_q;
    const bfloat* b_sr = b_valid ? scales + static_cast<size_t>(gn_b) * static_cast<size_t>(n_groups) : scales;
    const bfloat* b_br = b_valid ? biases + static_cast<size_t>(gn_b) * static_cast<size_t>(n_groups) : biases;
    const uint b_c4_0 = b_half << 1;
    const uint b_c4_1 = b_c4_0 + 1u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c4_off = mat & 1u;

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    if (m_rem <= 16u) {
        // Ultra-fast continuous-batching path (batch = 5..16): 16x64 output tile.
        // 4 warps each own 16x16 (1 M-tile x 2 N-tiles = 8 floats/thread).
        const uint warp_n = sg_id * 16u;
        float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        const uint a_r = tid >> 2;    // 0..15 for tid < 64
        const uint a_c4 = tid & 3u;   // 0..3

        for (uint k_base = 0u; k_base < K; k_base += TC_BK) {
            if (tid < 64u) {
                load_a_u4_checked(
                    sA + qmm_swizzle_c4(a_r, a_c4),
                    x,
                    m_block + a_r,
                    k_base + (a_c4 << 3),
                    p.M,
                    K,
                    x_aligned16
                );
            }
            const uint gk_b = k_base + (b_half << 4);
            if (b_valid && gk_b < K) {
                const uint g_idx = gk_b >> g_shift;
                const float sc = q4q::ldg_bf16(b_sr + g_idx);
                const float bi = q4q::ldg_bf16(b_br + g_idx);
                uint4 q0, q1;
                dequant_16_bf16_u4x2<BITS>(b_wr, gk_b, sc, bi, q0, q1);
                sB[qmm_swizzle_c4(b_row, b_c4_0)] = q0;
                sB[qmm_swizzle_c4(b_row, b_c4_1)] = q1;
            } else {
                sB[qmm_swizzle_c4(b_row, b_c4_0)] = make_uint4(0u, 0u, 0u, 0u);
                sB[qmm_swizzle_c4(b_row, b_c4_1)] = make_uint4(0u, 0u, 0u, 0u);
            }
            threadgroup_barrier_all();

            uint a0[4], b0[4], a1[4], b1[4];
            q4_ldmatrix_x4(a0, sA + qmm_swizzle_c4(a_row_off, a_c4_off));
            q4_ldmatrix_x4(b0, sB + qmm_swizzle_c4(warp_n + b_row_off, b_c4_off));
            q4_ldmatrix_x4(a1, sA + qmm_swizzle_c4(a_row_off, 2u + a_c4_off));
            q4_ldmatrix_x4(b1, sB + qmm_swizzle_c4(warp_n + b_row_off, 2u + b_c4_off));

            const uint b0_lo[2] = {b0[0], b0[1]};
            const uint b0_hi[2] = {b0[2], b0[3]};
            q4_mma_m16n8k16_bf16(c[0], a0, b0_lo, c[0]);
            q4_mma_m16n8k16_bf16(c[1], a0, b0_hi, c[1]);

            const uint b1_lo[2] = {b1[0], b1[1]};
            const uint b1_hi[2] = {b1[2], b1[3]};
            q4_mma_m16n8k16_bf16(c[0], a1, b1_lo, c[0]);
            q4_mma_m16n8k16_bf16(c[1], a1, b1_hi, c[1]);

            threadgroup_barrier_all();
        }

        const uint r0 = m_block + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint cc = n_block + warp_n + ni * 8u + tid4 * 2u;
            if (cc + 1u < p.N) {
                if (r0 < p.M) {
                    const uint packed = q4_f32x2_to_bf16x2(c[ni][0], c[ni][1]);
                    bfloat* dst = y + static_cast<size_t>(r0) * static_cast<size_t>(p.N) + cc;
                    if (y_aligned4) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                        dst[1].bits = static_cast<ushort>(packed >> 16);
                    }
                }
                if (r1 < p.M) {
                    const uint packed = q4_f32x2_to_bf16x2(c[ni][2], c[ni][3]);
                    bfloat* dst = y + static_cast<size_t>(r1) * static_cast<size_t>(p.N) + cc;
                    if (y_aligned4) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                        dst[1].bits = static_cast<ushort>(packed >> 16);
                    }
                }
            } else if (cc < p.N) {
                if (r0 < p.M) y[static_cast<size_t>(r0) * static_cast<size_t>(p.N) + cc] = bfloat(c[ni][0]);
                if (r1 < p.M) y[static_cast<size_t>(r1) * static_cast<size_t>(p.N) + cc] = bfloat(c[ni][2]);
            }
        }
        return;
    }

    // General 64x64 Tensor Core path (batch > 16 & prefill): 2x2 warp grid, 32x32 per warp.
    const uint warp_m = (sg_id >> 1) * 32u;
    const uint warp_n = (sg_id & 1u) * 32u;
    const bool warp_m_active = warp_m < m_rem;

    float c[2][4][4];
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    for (uint k_base = 0u; k_base < K; k_base += TC_BK) {
#pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            const uint idx = tid + it * TILE_THREADS;
            const uint ar = idx >> 2;
            const uint ac4 = idx & 3u;
            load_a_u4_checked(
                sA + qmm_swizzle_c4(ar, ac4),
                x,
                m_block + ar,
                k_base + (ac4 << 3),
                p.M,
                K,
                x_aligned16
            );
        }
        const uint gk_b = k_base + (b_half << 4);
        if (b_valid && gk_b < K) {
            const uint g_idx = gk_b >> g_shift;
            const float sc = q4q::ldg_bf16(b_sr + g_idx);
            const float bi = q4q::ldg_bf16(b_br + g_idx);
            uint4 q0, q1;
            dequant_16_bf16_u4x2<BITS>(b_wr, gk_b, sc, bi, q0, q1);
            sB[qmm_swizzle_c4(b_row, b_c4_0)] = q0;
            sB[qmm_swizzle_c4(b_row, b_c4_1)] = q1;
        } else {
            sB[qmm_swizzle_c4(b_row, b_c4_0)] = make_uint4(0u, 0u, 0u, 0u);
            sB[qmm_swizzle_c4(b_row, b_c4_1)] = make_uint4(0u, 0u, 0u, 0u);
        }
        threadgroup_barrier_all();

        if (warp_m_active) {
            uint a_cur[2][4], b0_cur[4], b1_cur[4];
            q4_ldmatrix_x4(a_cur[0], sA + qmm_swizzle_c4(warp_m + a_row_off, a_c4_off));
            q4_ldmatrix_x4(a_cur[1], sA + qmm_swizzle_c4(warp_m + 16u + a_row_off, a_c4_off));
            q4_ldmatrix_x4(b0_cur, sB + qmm_swizzle_c4(warp_n + b_row_off, b_c4_off));
            q4_ldmatrix_x4(b1_cur, sB + qmm_swizzle_c4(warp_n + 16u + b_row_off, b_c4_off));

            uint a_nxt[2][4], b0_nxt[4], b1_nxt[4];
            q4_ldmatrix_x4(a_nxt[0], sA + qmm_swizzle_c4(warp_m + a_row_off, 2u + a_c4_off));
            q4_ldmatrix_x4(a_nxt[1], sA + qmm_swizzle_c4(warp_m + 16u + a_row_off, 2u + a_c4_off));
            q4_ldmatrix_x4(b0_nxt, sB + qmm_swizzle_c4(warp_n + b_row_off, 2u + b_c4_off));
            q4_ldmatrix_x4(b1_nxt, sB + qmm_swizzle_c4(warp_n + 16u + b_row_off, 2u + b_c4_off));

            {
                const uint b0[2] = {b0_cur[0], b0_cur[1]};
                const uint b1[2] = {b0_cur[2], b0_cur[3]};
                const uint b2[2] = {b1_cur[0], b1_cur[1]};
                const uint b3[2] = {b1_cur[2], b1_cur[3]};
#pragma unroll
                for (uint mi = 0u; mi < 2u; ++mi) {
                    q4_mma_m16n8k16_bf16(c[mi][0], a_cur[mi], b0, c[mi][0]);
                    q4_mma_m16n8k16_bf16(c[mi][1], a_cur[mi], b1, c[mi][1]);
                    q4_mma_m16n8k16_bf16(c[mi][2], a_cur[mi], b2, c[mi][2]);
                    q4_mma_m16n8k16_bf16(c[mi][3], a_cur[mi], b3, c[mi][3]);
                }
            }
            {
                const uint b0[2] = {b0_nxt[0], b0_nxt[1]};
                const uint b1[2] = {b0_nxt[2], b0_nxt[3]};
                const uint b2[2] = {b1_nxt[0], b1_nxt[1]};
                const uint b3[2] = {b1_nxt[2], b1_nxt[3]};
#pragma unroll
                for (uint mi = 0u; mi < 2u; ++mi) {
                    q4_mma_m16n8k16_bf16(c[mi][0], a_nxt[mi], b0, c[mi][0]);
                    q4_mma_m16n8k16_bf16(c[mi][1], a_nxt[mi], b1, c[mi][1]);
                    q4_mma_m16n8k16_bf16(c[mi][2], a_nxt[mi], b2, c[mi][2]);
                    q4_mma_m16n8k16_bf16(c[mi][3], a_nxt[mi], b3, c[mi][3]);
                }
            }
        }
        threadgroup_barrier_all();
    }

    if (!warp_m_active) {
        return;
    }
#pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        const uint r0 = m_block + warp_m + mi * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            const uint cc = n_block + warp_n + ni * 8u + tid4 * 2u;
            if (cc + 1u < p.N) {
                if (r0 < p.M) {
                    const uint packed = q4_f32x2_to_bf16x2(c[mi][ni][0], c[mi][ni][1]);
                    bfloat* dst = y + static_cast<size_t>(r0) * static_cast<size_t>(p.N) + cc;
                    if (y_aligned4) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                        dst[1].bits = static_cast<ushort>(packed >> 16);
                    }
                }
                if (r1 < p.M) {
                    const uint packed = q4_f32x2_to_bf16x2(c[mi][ni][2], c[mi][ni][3]);
                    bfloat* dst = y + static_cast<size_t>(r1) * static_cast<size_t>(p.N) + cc;
                    if (y_aligned4) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                        dst[1].bits = static_cast<ushort>(packed >> 16);
                    }
                }
            } else if (cc < p.N) {
                if (r0 < p.M) y[static_cast<size_t>(r0) * static_cast<size_t>(p.N) + cc] = bfloat(c[mi][ni][0]);
                if (r1 < p.M) y[static_cast<size_t>(r1) * static_cast<size_t>(p.N) + cc] = bfloat(c[mi][ni][2]);
            }
        }
    }
}
#endif  // __CUDA_ARCH__ >= 800

template <int BITS>
__device__ __forceinline__ void qmm_tiled_impl(const bfloat* __restrict__ x, const uchar* __restrict__ w_q,
                                               const bfloat* __restrict__ scales, const bfloat* __restrict__ biases,
                                               bfloat* __restrict__ y, const QuantParams& p,
                                               uint3 tgid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    qmm_tiled_sm80_impl<BITS>(x, w_q, scales, biases, y, p, tgid);
#else
    __shared__ float As[TILE_BK * TILE_STRIDE];  // As[k][m]
    __shared__ float Bs[TILE_BK * TILE_STRIDE];  // Bs[k][n]

    const uint tid = thread_index_in_threadgroup();  // 0..127
    const uint m_block = tgid.y * TILE_BM;
    const uint n_block = tgid.x * TILE_BN;
    const uint K = p.K;
    const uint g_shift = group_shift(p.G);
    const uint n_groups = K >> g_shift;
    const size_t row_stride_bytes = (static_cast<size_t>(K) * static_cast<size_t>(BITS)) >> 3;

    // W loader mapping (hoisted out of the K loop).
    const uint b_row = tid >> 1;
    const uint b_col0 = (tid & 1u) * 32;
    const uint gn_b = n_block + b_row;
    const bool b_valid = gn_b < p.N;
    const uchar* b_wr = b_valid ? w_q + static_cast<size_t>(gn_b) * row_stride_bytes : w_q;
    const bfloat* b_sr = b_valid ? scales + static_cast<size_t>(gn_b) * static_cast<size_t>(n_groups) : scales;
    const bfloat* b_br = b_valid ? biases + static_cast<size_t>(gn_b) * static_cast<size_t>(n_groups) : biases;

    // Compute mapping.
    const uint tn = tid & 15u;
    const uint tm = tid >> 4;

    float acc[MICRO_M][MICRO_N];
#pragma unroll
    for (uint i = 0; i < MICRO_M; ++i) {
#pragma unroll
        for (uint j = 0; j < MICRO_N; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (uint k_base = 0; k_base < K; k_base += TILE_BK) {
        // Dequantized W tile.
        const uint gk_b = k_base + b_col0;
        if (b_valid && gk_b < K) {
            const uint g_idx = gk_b >> g_shift;
            const float sc = b_sr[g_idx];
            const float bi = b_br[g_idx];
#pragma unroll
            for (uint c8 = 0; c8 < 32; c8 += 8) {
                float wv[8];
                load_8_weights<BITS>(b_wr, gk_b + c8, wv);
#pragma unroll
                for (uint e = 0; e < 8; ++e) {
                    Bs[(b_col0 + c8 + e) * TILE_STRIDE + b_row] = static_cast<float>(bfloat(fmaf(wv[e], sc, bi)));
                }
            }
        } else {
#pragma unroll
            for (uint c = 0; c < 32; ++c) {
                Bs[(b_col0 + c) * TILE_STRIDE + b_row] = 0.0f;
            }
        }

        // Activation tile: 64 rows x 16 words of 4 bf16, 8 words per thread.
#pragma unroll
        for (uint it = 0; it < (TILE_BM * TILE_BK / 4) / TILE_THREADS; ++it) {
            const uint e = tid + it * TILE_THREADS;
            const uint r = e >> 4;
            const uint c4 = (e & 15u) * 4;
            const uint gm = m_block + r;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (gm < p.M && k_base + c4 < K) {
                const uint2 u = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(gm) * static_cast<size_t>(K) +
                                                                k_base + c4);
                v[0] = q4_bf16_to_f32(static_cast<ushort>(u.x & 0xFFFFu));
                v[1] = q4_bf16_to_f32(static_cast<ushort>(u.x >> 16));
                v[2] = q4_bf16_to_f32(static_cast<ushort>(u.y & 0xFFFFu));
                v[3] = q4_bf16_to_f32(static_cast<ushort>(u.y >> 16));
            }
#pragma unroll
            for (uint q = 0; q < 4; ++q) {
                As[(c4 + q) * TILE_STRIDE + r] = v[q];
            }
        }

        threadgroup_barrier_all();

#pragma unroll 8
        for (uint kk = 0; kk < TILE_BK; ++kk) {
            float a[MICRO_M];
            float b[MICRO_N];
#pragma unroll
            for (uint i = 0; i < MICRO_M; ++i) {
                a[i] = As[kk * TILE_STRIDE + tm + 8 * i];
            }
#pragma unroll
            for (uint j = 0; j < MICRO_N; ++j) {
                b[j] = Bs[kk * TILE_STRIDE + tn + 16 * j];
            }
#pragma unroll
            for (uint i = 0; i < MICRO_M; ++i) {
#pragma unroll
                for (uint j = 0; j < MICRO_N; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier_all();
    }

#pragma unroll
    for (uint i = 0; i < MICRO_M; ++i) {
        const uint gm = m_block + tm + 8 * i;
        if (gm < p.M) {
#pragma unroll
            for (uint j = 0; j < MICRO_N; ++j) {
                const uint gn = n_block + tn + 16 * j;
                if (gn < p.N) {
                    y[static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn] = bfloat(acc[i][j]);
                }
            }
        }
    }
#endif
}

}  // namespace qmv_detail

// Entry points ----------------------------------------------------------------------------------
// The warp-per-row kernels are launched with blockDim (32, 4, 1) and a Metal grid whose x extent
// is exactly 32, so a thread outside the grid always belongs to a whole out-of-grid warp: the
// early return is warp-uniform and no barrier is used.

#define QMV_AFFINE_ARGS                                                                                         \
    Q4_GRID_PARAM, const bfloat *__restrict__ x, const uchar *__restrict__ w_q, const bfloat *__restrict__ scales, \
        const bfloat *__restrict__ biases, bfloat *__restrict__ y, const qmv_detail::QuantParams p

#define QMV_AFFINE_WARP_KERNEL(NAME, ...)                                                    \
    Q4_KERNEL NAME(QMV_AFFINE_ARGS) {                                                        \
        if (!q4_in_grid(q4_threads_per_grid)) {                                              \
            return;                                                                          \
        }                                                                                    \
        __VA_ARGS__(x, w_q, scales, biases, y, p, thread_index_in_simdgroup(),               \
                    thread_position_in_grid().y);                                            \
    }

#define QMV_AFFINE_BOUNDED_KERNEL(NAME, ...)                                                 \
    Q4_KERNEL_BOUNDS(128, 8) NAME(QMV_AFFINE_ARGS) {                                         \
        if (!q4_in_grid(q4_threads_per_grid)) {                                              \
            return;                                                                          \
        }                                                                                    \
        __VA_ARGS__(x, w_q, scales, biases, y, p, thread_index_in_simdgroup(),               \
                    thread_position_in_grid().y);                                            \
    }

#define QMV_AFFINE_SPLITK_KERNEL(NAME, BITS, M)                                                    \
    Q4_KERNEL NAME(QMV_AFFINE_ARGS) {                                                              \
        qmv_detail::qmv_splitk_impl<BITS, M>(x, w_q, scales, biases, y, p,                         \
                                             threadgroup_position_in_grid().x);                    \
    }

#define QMV_AFFINE_DEFINE_KERNELS(BITS)                                                            \
    QMV_AFFINE_BOUNDED_KERNEL(qmv_affine_##BITS##b, qmv_detail::qmv_affine_impl<BITS, 4>)          \
    QMV_AFFINE_WARP_KERNEL(qmv_narrow_##BITS##b, qmv_detail::qmv_affine_impl<BITS, 1>)             \
    QMV_AFFINE_WARP_KERNEL(qmm_m2_##BITS##b, qmv_detail::qmm_fixed_m_impl<BITS, 2, 4>)             \
    QMV_AFFINE_WARP_KERNEL(qmm_m3_##BITS##b, qmv_detail::qmm_fixed_m_impl<BITS, 3, 4>)             \
    QMV_AFFINE_WARP_KERNEL(qmm_m4_##BITS##b, qmv_detail::qmm_fixed_m_impl<BITS, 4, 2>)             \
    QMV_AFFINE_BOUNDED_KERNEL(qmm_small_m_##BITS##b, qmv_detail::qmm_small_m_impl<BITS>)           \
    /* dispatch_threadgroups launches: every thread is inside the Metal grid. */                   \
    QMV_AFFINE_SPLITK_KERNEL(qmv_splitk_##BITS##b, BITS, 1)                                        \
    QMV_AFFINE_SPLITK_KERNEL(qmm_splitk_m2_##BITS##b, BITS, 2)                                     \
    QMV_AFFINE_SPLITK_KERNEL(qmm_splitk_m3_##BITS##b, BITS, 3)                                     \
    QMV_AFFINE_SPLITK_KERNEL(qmm_splitk_m4_##BITS##b, BITS, 4)                                     \
    Q4_KERNEL_BOUNDS(128, 8) qmm_splitk_small_m_##BITS##b(QMV_AFFINE_ARGS) {                       \
        qmv_detail::qmm_splitk_small_m_impl<BITS>(x, w_q, scales, biases, y, p,                    \
                                                  threadgroup_position_in_grid().x);               \
    }                                                                                              \
    Q4_KERNEL_BOUNDS(128, 6) qmm_tiled_##BITS##b(QMV_AFFINE_ARGS) {                                \
        qmv_detail::qmm_tiled_impl<BITS>(x, w_q, scales, biases, y, p,                             \
                                         threadgroup_position_in_grid());                          \
    }

QMV_AFFINE_DEFINE_KERNELS(8)
QMV_AFFINE_DEFINE_KERNELS(6)
QMV_AFFINE_DEFINE_KERNELS(4)
QMV_AFFINE_DEFINE_KERNELS(3)

#undef QMV_AFFINE_DEFINE_KERNELS
#undef QMV_AFFINE_SPLITK_KERNEL
#undef QMV_AFFINE_BOUNDED_KERNEL
#undef QMV_AFFINE_WARP_KERNEL
#undef QMV_AFFINE_ARGS
