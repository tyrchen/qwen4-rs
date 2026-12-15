// CUDA C++ twin of shaders/fish_audio.metal compiled via NVRTC (`clade:RFC-134`).
// Uses tensa-cuda's Q4_GRID_PARAM / Q4_KERNEL ABI (shared with qwen4-rs-backend common.cuh).

namespace fish_audio_detail {

struct Conv2dParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint h_in;
    uint w_in;
    uint h_out;
    uint w_out;
};

struct ConvPackParams {
    uint num_blocks;
    uint channels;
    uint freq_dim;
    uint t_padded;
};

struct LinearParams {
    uint m;
    uint n;
    uint k;
    uint has_bias;
    uint apply_gelu;
};

struct LayerNormParams {
    uint s;
    uint d;
    float eps;
};

struct AudioRopeParams {
    uint s;
    uint num_heads;
    uint head_dim;
    float log_base_inv;
};

struct AudioSdpaParams {
    uint s;
    uint num_heads;
    uint head_dim;
    int win_left;
    int win_right;
    float scale;
};

struct ElemParams {
    uint s;
    uint d;
    uint apply_gelu;
};

__device__ __forceinline__ float fish_erff(float x) {
    return erff(x);
}

__device__ __forceinline__ float fish_gelu(float x) {
    return 0.5f * x * (1.0f + fish_erff(x * 0.7071067811865475f));
}

} // namespace fish_audio_detail

Q4_KERNEL conv2d_3x3_s2_gelu_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ input,
    const bfloat* __restrict__ weight,
    const bfloat* __restrict__ bias,
    bfloat* __restrict__ output,
    const fish_audio_detail::Conv2dParams p
) {
    uint3 gid = q4_gid();
    uint ow = gid.x;
    uint oh = gid.y;
    uint bc = gid.z;
    if (ow >= p.w_out || oh >= p.h_out || bc >= p.batch * p.c_out) {
        return;
    }
    uint b = bc / p.c_out;
    uint oc = bc - b * p.c_out;

    int ih_base = int(oh * 2u) - 1;
    int iw_base = int(ow * 2u) - 1;

    float acc = float(bias[oc]);
    size_t in_batch_base = size_t(b) * size_t(p.c_in) * size_t(p.h_in) * size_t(p.w_in);
    size_t w_oc_base = size_t(oc) * size_t(p.c_in) * 9u;

    for (uint ic = 0; ic < p.c_in; ++ic) {
        size_t in_c_base = in_batch_base + size_t(ic) * size_t(p.h_in) * size_t(p.w_in);
        size_t w_c_base = w_oc_base + size_t(ic) * 9u;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            int ih = ih_base + kh;
            if (ih < 0 || ih >= int(p.h_in)) {
                continue;
            }
            size_t in_row = in_c_base + size_t(ih) * size_t(p.w_in);
            size_t w_row = w_c_base + size_t(kh) * 3u;
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                int iw = iw_base + kw;
                if (iw >= 0 && iw < int(p.w_in)) {
                    acc = fmaf(float(input[in_row + size_t(iw)]), float(weight[w_row + size_t(kw)]), acc);
                }
            }
        }
    }

    size_t out_idx = (size_t(bc) * size_t(p.h_out) + size_t(oh)) * size_t(p.w_out) + size_t(ow);
    output[out_idx] = bfloat(fish_audio_detail::fish_gelu(acc));
}

Q4_KERNEL conv2d_permute_pack_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ input,
    const uint* __restrict__ block_out_lens,
    const uint* __restrict__ block_out_offs,
    bfloat* __restrict__ output,
    const fish_audio_detail::ConvPackParams p
) {
    uint3 gid = q4_gid();
    uint cf = gid.x;
    uint t = gid.y;
    uint b = gid.z;
    uint feat_dim = p.channels * p.freq_dim;
    if (b >= p.num_blocks || t >= p.t_padded || cf >= feat_dim) {
        return;
    }
    if (t >= block_out_lens[b]) {
        return;
    }
    uint c = cf / p.freq_dim;
    uint f = cf - c * p.freq_dim;
    size_t src_idx = (((size_t(b) * size_t(p.channels) + size_t(c)) * size_t(p.freq_dim) + size_t(f))
        * size_t(p.t_padded)) + size_t(t);
    size_t dst_frame = size_t(block_out_offs[b] + t);
    output[dst_frame * size_t(feat_dim) + size_t(cf)] = input[src_idx];
}

Q4_KERNEL bf16_linear_bias(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ w,
    const bfloat* __restrict__ bias,
    bfloat* __restrict__ out,
    const fish_audio_detail::LinearParams p
) {
    uint lane = q4_lane();
    uint sg_id = q4_sg_id();
    uint3 tgid = q4_tgid();
    uint n = tgid.x * 4u + sg_id;
    uint m = tgid.y;
    if (n >= p.n || m >= p.m) {
        return;
    }

    const bfloat* x_row = x + size_t(m) * size_t(p.k);
    const bfloat* w_row = w + size_t(n) * size_t(p.k);

    float acc = 0.0f;
    uint k4 = p.k >> 2;
    const bfloat4* x4 = reinterpret_cast<const bfloat4*>(x_row);
    const bfloat4* w4 = reinterpret_cast<const bfloat4*>(w_row);
    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(x4[i]);
        float4 wv = float4(w4[i]);
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }
    uint tail_start = k4 << 2;
    for (uint i = tail_start + lane; i < p.k; i += 32u) {
        acc = fmaf(float(x_row[i]), float(w_row[i]), acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (p.has_bias != 0u) {
            sum += float(bias[n]);
        }
        if (p.apply_gelu != 0u) {
            sum = fish_audio_detail::fish_gelu(sum);
        }
        out[size_t(m) * size_t(p.n) + size_t(n)] = bfloat(sum);
    }
}

Q4_KERNEL layernorm_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const bfloat* __restrict__ w,
    const bfloat* __restrict__ b,
    bfloat* __restrict__ out,
    const fish_audio_detail::LayerNormParams p
) {
    uint tid = threadIdx.x;
    uint lane = tid & 31u;
    uint sg_id = tid >> 5;
    uint3 tgid = q4_tgid();
    uint row = tgid.y;
    if (row >= p.s) {
        return;
    }
    const bfloat* xr = x + size_t(row) * size_t(p.d);
    bfloat* orow = out + size_t(row) * size_t(p.d);

    __shared__ float sm_sum[8];
    __shared__ float sm_sq[8];

    float local_sum = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        local_sum += float(xr[i]);
    }
    float sg_s = simd_sum(local_sum);
    if (lane == 0u) {
        sm_sum[sg_id] = sg_s;
    }
    __syncthreads();

    if (sg_id == 0u) {
        float v = (lane < 8u) ? sm_sum[lane] : 0.0f;
        float total_sum = simd_sum(v);
        if (lane == 0u) {
            sm_sum[0] = total_sum / float(p.d);
        }
    }
    __syncthreads();
    float mean = sm_sum[0];

    float local_sq = 0.0f;
    for (uint i = tid; i < p.d; i += 256u) {
        float diff = float(xr[i]) - mean;
        local_sq = fmaf(diff, diff, local_sq);
    }
    float sg_q = simd_sum(local_sq);
    if (lane == 0u) {
        sm_sq[sg_id] = sg_q;
    }
    __syncthreads();

    if (sg_id == 0u) {
        float v = (lane < 8u) ? sm_sq[lane] : 0.0f;
        float var = simd_sum(v) / float(p.d);
        if (lane == 0u) {
            sm_sq[0] = rsqrtf(var + p.eps);
        }
    }
    __syncthreads();
    float inv_std = sm_sq[0];

    for (uint i = tid; i < p.d; i += 256u) {
        float y = (float(xr[i]) - mean) * inv_std * float(w[i]) + float(b[i]);
        orow[i] = bfloat(y);
    }
}

Q4_KERNEL audio_rope_interleaved_bf16(
    Q4_GRID_PARAM,
    bfloat* __restrict__ q,
    bfloat* __restrict__ k,
    const uint* __restrict__ pos_ids,
    const fish_audio_detail::AudioRopeParams p
) {
    uint3 gid = q4_gid();
    uint pair = gid.x;
    uint h = gid.y;
    uint s = gid.z;
    uint half_d = p.head_dim >> 1;
    if (pair >= half_d || h >= p.num_heads || s >= p.s) {
        return;
    }
    float angle = float(pos_ids[s]) * exp2f(float(pair) * p.log_base_inv);
    float s_val, c_val;
    sincosf(angle, &s_val, &c_val);
    float c_bf = float(bfloat(c_val));
    float s_bf = float(bfloat(s_val));

    size_t idx = (size_t(s) * size_t(p.num_heads) + size_t(h)) * size_t(p.head_dim) + size_t(pair * 2u);
    float q0 = float(q[idx]);
    float q1 = float(q[idx + 1u]);
    q[idx] = bfloat(q0 * c_bf - q1 * s_bf);
    q[idx + 1u] = bfloat(q1 * c_bf + q0 * s_bf);

    float k0 = float(k[idx]);
    float k1 = float(k[idx + 1u]);
    k[idx] = bfloat(k0 * c_bf - k1 * s_bf);
    k[idx + 1u] = bfloat(k1 * c_bf + k0 * s_bf);
}

Q4_KERNEL audio_window_sdpa_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ q,
    const bfloat* __restrict__ k,
    const bfloat* __restrict__ v,
    const uint* __restrict__ seg_bounds,
    bfloat* __restrict__ out,
    const fish_audio_detail::AudioSdpaParams p
) {
    uint lane = threadIdx.x & 31u;
    uint3 tgid = q4_tgid();
    uint h = tgid.y;
    uint s = tgid.z;
    if (h >= p.num_heads || s >= p.s) {
        return;
    }

    uint seg_start = seg_bounds[size_t(s) * 2u];
    uint seg_end = seg_bounds[size_t(s) * 2u + 1u];
    int rel_q = int(s) - int(seg_start);
    int k_lo_rel = (p.win_left >= 0) ? max(0, rel_q - p.win_left) : 0;
    int k_hi_rel = (p.win_right >= 0) ? min(int(seg_end - seg_start) - 1, rel_q + p.win_right) : int(seg_end - seg_start) - 1;
    uint k_lo = seg_start + uint(k_lo_rel);
    uint k_hi = seg_start + uint(k_hi_rel);

    size_t row_stride = size_t(p.num_heads) * size_t(p.head_dim);
    const bfloat* q_ptr = q + size_t(s) * row_stride + size_t(h) * size_t(p.head_dim);
    bfloat* o_ptr = out + size_t(s) * row_stride + size_t(h) * size_t(p.head_dim);

    uint elems = p.head_dim >> 5;
    uint d_off = lane * elems;
    float qv[4];
    float ov[4];
    for (uint i = 0; i < elems; ++i) {
        qv[i] = float(q_ptr[d_off + i]) * p.scale;
        ov[i] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = k_lo; t <= k_hi; ++t) {
        const bfloat* k_ptr = k + size_t(t) * row_stride + size_t(h) * size_t(p.head_dim);
        const bfloat* v_ptr = v + size_t(t) * row_stride + size_t(h) * size_t(p.head_dim);
        float dot = 0.0f;
        for (uint i = 0; i < elems; ++i) {
            dot = fmaf(qv[i], float(k_ptr[d_off + i]), dot);
        }
        float score = simd_sum(dot);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        for (uint i = 0; i < elems; ++i) {
            ov[i] = fmaf(beta, float(v_ptr[d_off + i]), ov[i] * alpha);
        }
        m_i = m_new;
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint i = 0; i < elems; ++i) {
        o_ptr[d_off + i] = bfloat(ov[i] * inv_l);
    }
}

Q4_KERNEL bias_gelu_bf16(
    Q4_GRID_PARAM,
    bfloat* __restrict__ x,
    const bfloat* __restrict__ bias,
    const fish_audio_detail::ElemParams p
) {
    uint3 gid = q4_gid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    size_t idx = size_t(s) * size_t(p.d) + size_t(d);
    float v = float(x[idx]) + float(bias[d]);
    if (p.apply_gelu != 0u) {
        v = fish_audio_detail::fish_gelu(v);
    }
    x[idx] = bfloat(v);
}

Q4_KERNEL residual_add_bf16(
    Q4_GRID_PARAM,
    bfloat* __restrict__ dst,
    const bfloat* __restrict__ src,
    const fish_audio_detail::ElemParams p
) {
    uint3 gid = q4_gid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    size_t idx = size_t(s) * size_t(p.d) + size_t(d);
    dst[idx] = bfloat(float(dst[idx]) + float(src[idx]));
}

Q4_KERNEL gather_rows_bf16(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ table,
    const uint* __restrict__ row_ids,
    bfloat* __restrict__ out,
    const fish_audio_detail::ElemParams p
) {
    uint3 gid = q4_gid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint src_row = row_ids[s];
    out[size_t(s) * size_t(p.d) + size_t(d)] = table[size_t(src_row) * size_t(p.d) + size_t(d)];
}

Q4_KERNEL splice_rows_bf16(
    Q4_GRID_PARAM,
    bfloat* __restrict__ dst,
    const bfloat* __restrict__ src,
    const uint* __restrict__ dst_rows,
    const uint* __restrict__ src_rows,
    const fish_audio_detail::ElemParams p
) {
    uint3 gid = q4_gid();
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.d || s >= p.s) {
        return;
    }
    uint dr = dst_rows[s];
    uint sr = src_rows[s];
    dst[size_t(dr) * size_t(p.d) + size_t(d)] = src[size_t(sr) * size_t(p.d) + size_t(d)];
}
