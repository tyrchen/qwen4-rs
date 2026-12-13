#include "common.cuh"

// ============================================================================
// Shared FP32 Dense, Affine-Q8, Normalization & SwiGLU CUDA Kernels (tensa-ops)
// ============================================================================

TENSA_KERNEL f32_gemv(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const float* w_row = w + static_cast<ulong>(row) * k_dim;
    float acc = 0.0f;

    const bool vec_aligned = ((k_dim & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec_aligned) {
        const uint k4 = k_dim >> 2;
        const float4* xv4 = reinterpret_cast<const float4*>(x);
        const float4* wv4 = reinterpret_cast<const float4*>(w_row);
        for (uint i = tiisg; i < k4; i += 32u) {
            acc += tensa_dot4(__ldg(xv4 + i), __ldg(wv4 + i));
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            acc = fmaf(__ldg(x + i), __ldg(w_row + i), acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0u) {
        if (has_bias != 0u) acc += bias[row];
        y[row] = acc;
    }
}

__device__ __forceinline__ void f32_gemm_impl(
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint r_base = (tid >> 4) << 2;  // 0, 4, ..., 28 (8 rows of 4)
    const uint c_base = (tid & 15u) << 1; // 0, 2, ..., 30 (16 cols of 2)

    __shared__ float sA[BM * BK_PAD];
    __shared__ float sB[BN * BK_PAD];

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool x_vec = ((k_dim & 3u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 3u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
#pragma unroll
        for (uint step = 0; step < 2; ++step) {
            const uint idx = (tid + step * 128u) * 4u;
            const uint r = idx / BK;
            const uint c = idx % BK;
            const uint gr = row0 + r;
            const uint gc = col0 + r;

            float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                const float* xp = x + static_cast<ulong>(gr) * k_dim + (k0 + c);
                if (full_k && x_vec) {
                    *reinterpret_cast<float4*>(dst_a) = __ldg(reinterpret_cast<const float4*>(xp));
                } else {
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0.f;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(dst_a) = make_float4(0.f, 0.f, 0.f, 0.f);
            }

            float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                const float* wp = w + static_cast<ulong>(gc) * k_dim + (k0 + c);
                if (full_k && w_vec) {
                    *reinterpret_cast<float4*>(dst_b) = __ldg(reinterpret_cast<const float4*>(wp));
                } else {
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        dst_b[i] = (k0 + c + i < k_dim) ? __ldg(wp + i) : 0.f;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(dst_b) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0; kk < BK; ++kk) {
            const float b0 = sB[(c_base + 0u) * BK_PAD + kk];
            const float b1 = sB[(c_base + 1u) * BK_PAD + kk];
#pragma unroll
            for (uint dr = 0; dr < 4; ++dr) {
                const float a = sA[(r_base + dr) * BK_PAD + kk];
                acc[dr * 2 + 0] = fmaf(a, b0, acc[dr * 2 + 0]);
                acc[dr * 2 + 1] = fmaf(a, b1, acc[dr * 2 + 1]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint dr = 0; dr < 4; ++dr) {
        const uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
#pragma unroll
        for (uint dc = 0; dc < 2; ++dc) {
            const uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 2 + dc];
            if (has_bias != 0u) v += bias[gc];
            y[static_cast<ulong>(gr) * n_dim + gc] = v;
        }
    }
}

TENSA_KERNEL f32_gemm(
    TENSA_GRID_PARAM,
    const float* x, const float* w, const float* bias, float* y,
    uint m_dim, uint k_dim, uint n_dim, uint has_bias
) {
    f32_gemm_impl(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid());
}

TENSA_KERNEL f32_gemm_nax(
    TENSA_GRID_PARAM,
    const float* x, const float* w, const float* bias, float* y,
    uint m_dim, uint k_dim, uint n_dim, uint has_bias
) {
    f32_gemm_impl(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid());
}

TENSA_KERNEL qmv_affine_8b_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const uchar* wq,
    const float* scales,
    const float* zeros,
    const float* bias,
    float* y,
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

    const float* s0 = scales + static_cast<ulong>(r0) * num_groups;
    const float* s1 = scales + static_cast<ulong>(r1) * num_groups;
    const float* s2 = scales + static_cast<ulong>(r2) * num_groups;
    const float* s3 = scales + static_cast<ulong>(r3) * num_groups;

    const float* z0 = zeros + static_cast<ulong>(r0) * num_groups;
    const float* z1 = zeros + static_cast<ulong>(r1) * num_groups;
    const float* z2 = zeros + static_cast<ulong>(r2) * num_groups;
    const float* z3 = zeros + static_cast<ulong>(r3) * num_groups;

    const bool x_aligned = ((reinterpret_cast<size_t>(x) & 15u) == 0u);

    for (uint g = 0; g < num_groups; ++g) {
        const float sc0 = __ldg(s0 + g), zr0 = __ldg(z0 + g);
        const float sc1 = __ldg(s1 + g), zr1 = __ldg(z1 + g);
        const float sc2 = __ldg(s2 + g), zr2 = __ldg(z2 + g);
        const float sc3 = __ldg(s3 + g), zr3 = __ldg(z3 + g);
        const uint k0 = g * group_size;

        if (group_size >= 64u && x_aligned) {
            for (uint kk = tiisg * 4u; kk < group_size; kk += 128u) {
                const uint idx = k0 + kk;
                const float4 xv = __ldg(reinterpret_cast<const float4*>(x + idx));
                const float xsum = xv.x + xv.y + xv.z + xv.w;
                auto dot_u8x4 = [&](const uchar* wp) -> float {
                    uint p = __ldg(reinterpret_cast<const uint*>(wp + idx));
                    return fmaf(xv.x, float(p & 0xffu),
                           fmaf(xv.y, float((p >> 8) & 0xffu),
                           fmaf(xv.z, float((p >> 16) & 0xffu),
                                xv.w * float(p >> 24))));
                };
                acc0 = fmaf(dot_u8x4(w0), sc0, fmaf(xsum, zr0, acc0));
                acc1 = fmaf(dot_u8x4(w1), sc1, fmaf(xsum, zr1, acc1));
                acc2 = fmaf(dot_u8x4(w2), sc2, fmaf(xsum, zr2, acc2));
                acc3 = fmaf(dot_u8x4(w3), sc3, fmaf(xsum, zr3, acc3));
            }
        } else {
            for (uint kk = tiisg; kk < group_size; kk += 32u) {
                const uint idx = k0 + kk;
                const float xv = __ldg(x + idx);
                acc0 = fmaf(xv, fmaf(float(__ldg(w0 + idx)), sc0, zr0), acc0);
                acc1 = fmaf(xv, fmaf(float(__ldg(w1 + idx)), sc1, zr1), acc1);
                acc2 = fmaf(xv, fmaf(float(__ldg(w2 + idx)), sc2, zr2), acc2);
                acc3 = fmaf(xv, fmaf(float(__ldg(w3 + idx)), sc3, zr3), acc3);
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (tiisg == 0u) {
        if (has_bias != 0u) {
            acc0 += bias[r0];
            acc1 += bias[r1];
            acc2 += bias[r2];
            acc3 += bias[r3];
        }
        y[row0] = acc0;
        if (row0 + 1u < n_dim) y[row0 + 1u] = acc1;
        if (row0 + 2u < n_dim) y[row0 + 2u] = acc2;
        if (row0 + 3u < n_dim) y[row0 + 3u] = acc3;
    }
}

TENSA_KERNEL qmm_affine_8b_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const uchar* wq,
    const float* scales,
    const float* zeros,
    const float* bias,
    float* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 36;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint r_base = (tid >> 4) << 2;
    const uint c_base = (tid & 15u) << 1;
    const uint num_groups = k_dim / group_size;

    __shared__ float sA[BM * BK_PAD];
    __shared__ float sB[BN * BK_PAD];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool x_vec = ((k_dim & 3u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);

    for (uint k0 = 0; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
#pragma unroll
        for (uint step = 0; step < 2; ++step) {
            const uint idx = (tid + step * 128u) * 4u;
            const uint r = idx / BK;
            const uint c = idx % BK;
            const uint gr = row0 + r;
            const uint gc = col0 + r;

            float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                const float* xp = x + static_cast<ulong>(gr) * k_dim + (k0 + c);
                if (full_k && x_vec) {
                    *reinterpret_cast<float4*>(dst_a) = __ldg(reinterpret_cast<const float4*>(xp));
                } else {
#pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0.f;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(dst_a) = make_float4(0.f, 0.f, 0.f, 0.f);
            }

            float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                const uchar* wp = wq + static_cast<ulong>(gc) * k_dim;
#pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    uint gk = k0 + c + i;
                    if (gk < k_dim) {
                        uint g = gk / group_size;
                        float sc = __ldg(scales + static_cast<ulong>(gc) * num_groups + g);
                        float zr = __ldg(zeros + static_cast<ulong>(gc) * num_groups + g);
                        dst_b[i] = fmaf(float(__ldg(wp + gk)), sc, zr);
                    } else {
                        dst_b[i] = 0.f;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(dst_b) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0; kk < BK; ++kk) {
            const float b0 = sB[(c_base + 0u) * BK_PAD + kk];
            const float b1 = sB[(c_base + 1u) * BK_PAD + kk];
#pragma unroll
            for (uint dr = 0; dr < 4; ++dr) {
                const float a = sA[(r_base + dr) * BK_PAD + kk];
                acc[dr * 2 + 0] = fmaf(a, b0, acc[dr * 2 + 0]);
                acc[dr * 2 + 1] = fmaf(a, b1, acc[dr * 2 + 1]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint dr = 0; dr < 4; ++dr) {
        const uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
#pragma unroll
        for (uint dc = 0; dc < 2; ++dc) {
            const uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 2 + dc];
            if (has_bias != 0u) v += bias[gc];
            y[static_cast<ulong>(gr) * n_dim + gc] = v;
        }
    }
}

TENSA_KERNEL layernorm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    uint rows,
    uint cols,
    float eps,
    uint has_affine
) {
    const uint tgid = threadgroup_position_in_grid().x;
    if (tgid >= rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const float* xr = x + static_cast<ulong>(tgid) * cols;
    float* yr = y + static_cast<ulong>(tgid) * cols;

    float local_sum = 0.0f;
    for (uint c = tid; c < cols; c += 128u) {
        local_sum += __ldg(xr + c);
    }
    local_sum = simd_sum(local_sum);
    __shared__ float shared_sum[4];
    __shared__ float shared_var[4];
    if (lane == 0u) shared_sum[sgitg] = local_sum;
    __syncthreads();
    const float mean = (shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]) / float(cols);

    float local_var = 0.0f;
    for (uint c = tid; c < cols; c += 128u) {
        float d = __ldg(xr + c) - mean;
        local_var = fmaf(d, d, local_var);
    }
    local_var = simd_sum(local_var);
    if (lane == 0u) shared_var[sgitg] = local_var;
    __syncthreads();
    const float var = (shared_var[0] + shared_var[1] + shared_var[2] + shared_var[3]) / float(cols);
    const float inv_std = rsqrtf(var + eps);

    if (has_affine != 0u) {
        for (uint c = tid; c < cols; c += 128u) {
            yr[c] = fmaf((__ldg(xr + c) - mean) * inv_std, __ldg(weight + c), __ldg(bias + c));
        }
    } else {
        for (uint c = tid; c < cols; c += 128u) {
            yr[c] = (__ldg(xr + c) - mean) * inv_std;
        }
    }
}

TENSA_KERNEL rmsnorm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    float* y,
    uint rows,
    uint cols,
    float eps,
    uint has_weight
) {
    const uint tgid = threadgroup_position_in_grid().x;
    if (tgid >= rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const float* xr = x + static_cast<ulong>(tgid) * cols;
    float* yr = y + static_cast<ulong>(tgid) * cols;

    float local_sq = 0.0f;
    for (uint c = tid; c < cols; c += 128u) {
        float v = __ldg(xr + c);
        local_sq = fmaf(v, v, local_sq);
    }
    local_sq = simd_sum(local_sq);
    __shared__ float shared[4];
    if (lane == 0u) shared[sgitg] = local_sq;
    __syncthreads();
    const float ms = (shared[0] + shared[1] + shared[2] + shared[3]) / float(cols);
    const float inv_rms = rsqrtf(ms + eps);

    if (has_weight != 0u) {
        for (uint c = tid; c < cols; c += 128u) {
            yr[c] = __ldg(xr + c) * inv_rms * __ldg(weight + c);
        }
    } else {
        for (uint c = tid; c < cols; c += 128u) {
            yr[c] = __ldg(xr + c) * inv_rms;
        }
    }
}

TENSA_KERNEL swiglu_f32(
    TENSA_GRID_PARAM,
    const float* gate,
    const float* up,
    float* y,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    y[gid] = tensa_silu_f32(gate[gid]) * up[gid];
}
