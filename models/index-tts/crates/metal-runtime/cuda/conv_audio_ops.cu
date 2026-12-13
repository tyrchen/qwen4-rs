#include "common.cuh"

// ============================================================================
// IndexTTS-2.5 Audio, Conv1d, Conv2d, ConvTranspose1d, BigVGAN Fused Kaiser-Snake,
// CampPlus Pooling, and BWE Spectrum Head CUDA Kernels (mirrors shaders/conv_audio_ops.metal)
// ============================================================================

namespace itts_audio_detail {

__device__ __forceinline__ int clamp_i32(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__device__ __forceinline__ uint min_u32(uint a, uint b) {
    return (a < b) ? a : b;
}

}  // namespace itts_audio_detail

// Depthwise 1D convolution (groups == channels) with inline zero-padding.
// Grid: (C, T_out, B).
TENSA_KERNEL dw_conv1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint t_in,
    uint t_out,
    uint channels,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint to = gid.y;
    const uint b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(channels);
    const float* w_c = w + static_cast<ulong>(c) * static_cast<ulong>(kernel_size);
    float acc = (has_bias != 0u) ? bias[c] : 0.0f;

    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
        if (ti >= 0 && static_cast<uint>(ti) < t_in) {
            acc = fmaf(xb[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], w_c[k], acc);
        }
    }
    y[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to)) * static_cast<ulong>(channels)
        + static_cast<ulong>(c)] = acc;
}

// General 1D im2col for channel-last [B, T_in, C_in] -> [B * T_out, K * C_in].
// Grid: (K * C_in, T_out, B).
TENSA_KERNEL im2col_1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* col,
    uint batch,
    uint t_in,
    uint t_out,
    uint c_in,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left
) {
    const uint3 gid = thread_position_in_grid();
    const uint kc = gid.x;
    const uint to = gid.y;
    const uint b = gid.z;
    const uint total_kc = kernel_size * c_in;
    if (kc >= total_kc || to >= t_out || b >= batch) return;

    const uint k = kc / c_in;
    const uint c = kc - k * c_in;
    const int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
    float val = 0.0f;
    if (ti >= 0 && static_cast<uint>(ti) < t_in) {
        val = x[(static_cast<ulong>(b) * static_cast<ulong>(t_in) + static_cast<ulong>(ti))
            * static_cast<ulong>(c_in) + static_cast<ulong>(c)];
    }
    col[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to))
        * static_cast<ulong>(total_kc) + static_cast<ulong>(kc)] = val;
}

// General dense or grouped 1D convolution in channel-last layout with inline zero-padding.
// Grid: (ceil(C_out / 4), T_out, B) blocks, Block: (128, 1, 1).
TENSA_KERNEL conv1d_general_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint t_in,
    uint t_out,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint dilation,
    int pad_left,
    uint groups,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint co = tgid.x * 4u + sgitg;
    const uint to = tgid.y;
    const uint b = tgid.z;
    if (co >= c_out || to >= t_out || b >= batch) return;

    const uint c_in_g = c_in / groups;
    const uint c_out_g = c_out / groups;
    const uint g = co / c_out_g;
    const uint ci_base = g * c_in_g;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in_g);
    float acc = 0.0f;

    for (uint k = 0u; k < kernel_size; ++k) {
        int ti = static_cast<int>(to * stride + k * dilation) - pad_left;
        if (ti < 0 || static_cast<uint>(ti) >= t_in) continue;
        const float* x_ti = xb + static_cast<ulong>(ti) * static_cast<ulong>(c_in) + static_cast<ulong>(ci_base);
        const float* w_k = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in_g);

        const bool vec_aligned = ((c_in_g & 3u) == 0u)
            && ((reinterpret_cast<size_t>(x_ti) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(w_k) & 15u) == 0u);
        if (vec_aligned) {
            const uint c4 = c_in_g >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x_ti);
            const float4* w4 = reinterpret_cast<const float4*>(w_k);
            for (uint i = lane; i < c4; i += 32u) {
                acc += tensa_dot4(__ldg(x4 + i), __ldg(w4 + i));
            }
        } else {
            for (uint ci = lane; ci < c_in_g; ci += 32u) {
                acc = fmaf(__ldg(x_ti + ci), __ldg(w_k + ci), acc);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to))
            * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

// 1D transposed convolution with integrated [left_skip .. left_skip + t_out_len) slicing.
// Grid: (ceil(C_out / 4), T_out, B) blocks, Block: (128, 1, 1).
TENSA_KERNEL conv_transpose1d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint t_in,
    uint t_out_len,
    uint left_skip,
    uint c_in,
    uint c_out,
    uint kernel_size,
    uint stride,
    uint has_bias
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint co = tgid.x * 4u + sgitg;
    const uint out_idx = tgid.y;
    const uint b = tgid.z;
    if (co >= c_out || out_idx >= t_out_len || b >= batch) return;

    const uint t_raw = left_skip + out_idx;
    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(c_in);
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kernel_size) * static_cast<ulong>(c_in);
    float acc = 0.0f;

    const uint k_start = t_raw % stride;
    for (uint k = k_start; k < kernel_size; k += stride) {
        if (t_raw < k) continue;
        const uint ti = (t_raw - k) / stride;
        if (ti >= t_in) continue;
        const float* x_ti = xb + static_cast<ulong>(ti) * static_cast<ulong>(c_in);
        const float* w_k = w_co + static_cast<ulong>(k) * static_cast<ulong>(c_in);

        const bool vec_aligned = ((c_in & 3u) == 0u)
            && ((reinterpret_cast<size_t>(x_ti) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(w_k) & 15u) == 0u);
        if (vec_aligned) {
            const uint c4 = c_in >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x_ti);
            const float4* w4 = reinterpret_cast<const float4*>(w_k);
            for (uint i = lane; i < c4; i += 32u) {
                acc += tensa_dot4(__ldg(x4 + i), __ldg(w4 + i));
            }
        } else {
            for (uint i = lane; i < c_in; i += 32u) {
                acc = fmaf(__ldg(x_ti + i), __ldg(w_k + i), acc);
            }
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        if (has_bias != 0u) acc += bias[co];
        y[(static_cast<ulong>(b) * static_cast<ulong>(t_out_len) + static_cast<ulong>(out_idx))
            * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
    }
}

// Fused BigVGAN EdgePad(3, 3) + 6-tap polyphase 2x Kaiser-Sinc upsample + SnakeBeta activation.
// Grid: (C, 2 * T, B).
TENSA_KERNEL kaiser_upsample_2x_snake_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w_up_even,
    const float* w_up_odd,
    const float* exp_alpha,
    const float* inv_beta,
    float* y,
    uint batch,
    uint t_in,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint t_out = gid.y;
    const uint b = gid.z;
    if (c >= channels || t_out >= 2u * t_in || b >= batch) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(channels);
    const uint t_base = t_out >> 1;
    const bool is_odd = (t_out & 1u) != 0u;
    const float* filt = is_odd ? w_up_odd : w_up_even;
    const int start = static_cast<int>(t_base) + (is_odd ? -2 : -3);
    const int max_t = static_cast<int>(t_in) - 1;

    float v = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        int ti = itts_audio_detail::clamp_i32(start + k, 0, max_t);
        v = fmaf(xb[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], filt[k], v);
    }

    const float s = sinf(v * exp_alpha[c]);
    const float act = fmaf(inv_beta[c], s * s, v);
    y[(static_cast<ulong>(b) * static_cast<ulong>(2u * t_in) + static_cast<ulong>(t_out))
        * static_cast<ulong>(channels) + static_cast<ulong>(c)] = act;
}

// Fused BigVGAN EdgePad(5, 6) + 12-tap stride-2 Kaiser-Sinc downsample.
// Grid: (C, T, B).
TENSA_KERNEL kaiser_downsample_2x_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w_dn,
    float* y,
    uint batch,
    uint t_out,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint to = gid.y;
    const uint b = gid.z;
    if (c >= channels || to >= t_out || b >= batch) return;

    const uint t_in = t_out * 2u;
    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(t_in) * static_cast<ulong>(channels);
    const int start = static_cast<int>(to * 2u) - 5;
    const int max_t = static_cast<int>(t_in) - 1;

    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        int ti = itts_audio_detail::clamp_i32(start + k, 0, max_t);
        acc = fmaf(xb[static_cast<ulong>(ti) * static_cast<ulong>(channels) + static_cast<ulong>(c)], w_dn[k], acc);
    }
    y[(static_cast<ulong>(b) * static_cast<ulong>(t_out) + static_cast<ulong>(to))
        * static_cast<ulong>(channels) + static_cast<ulong>(c)] = acc;
}

// General NHWC 2D convolution in native FP32.
// Grid: (C_out, H_out * W_out, B).
TENSA_KERNEL conv2d_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint batch,
    uint h_in,
    uint w_in,
    uint h_out,
    uint w_out,
    uint c_in,
    uint c_out,
    uint kh,
    uint kw,
    uint stride_h,
    uint stride_w,
    int pad_h,
    int pad_w,
    uint has_bias
) {
    const uint3 gid = thread_position_in_grid();
    const uint co = gid.x;
    const uint hw = gid.y;
    const uint b = gid.z;
    if (co >= c_out || hw >= h_out * w_out || b >= batch) return;

    const uint ho = hw / w_out;
    const uint wo = hw % w_out;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(h_in) * static_cast<ulong>(w_in)
        * static_cast<ulong>(c_in);
    const float* w_co = w + static_cast<ulong>(co) * static_cast<ulong>(kh * kw * c_in);
    float acc = (has_bias != 0u) ? bias[co] : 0.0f;

    for (uint ky = 0u; ky < kh; ++ky) {
        int hi = static_cast<int>(ho * stride_h + ky) - pad_h;
        if (hi < 0 || static_cast<uint>(hi) >= h_in) continue;
        for (uint kx = 0u; kx < kw; ++kx) {
            int wi = static_cast<int>(wo * stride_w + kx) - pad_w;
            if (wi < 0 || static_cast<uint>(wi) >= w_in) continue;
            const float* x_px = xb + (static_cast<ulong>(hi) * static_cast<ulong>(w_in)
                + static_cast<ulong>(wi)) * static_cast<ulong>(c_in);
            const float* w_px = w_co + (static_cast<ulong>(ky) * static_cast<ulong>(kw)
                + static_cast<ulong>(kx)) * static_cast<ulong>(c_in);
            for (uint ci = 0u; ci < c_in; ++ci) {
                acc = fmaf(x_px[ci], w_px[ci], acc);
            }
        }
    }
    y[(static_cast<ulong>(b) * static_cast<ulong>(h_out * w_out) + static_cast<ulong>(hw))
        * static_cast<ulong>(c_out) + static_cast<ulong>(co)] = acc;
}

// Fused CampPlus CamLayer context pooling.
// Grid: (C, B, 1).
TENSA_KERNEL campplus_context_pool_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* out,
    uint batch,
    uint time,
    uint channels,
    uint seg_len
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= channels || b >= batch || time == 0u) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    float* ob = out + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);

    float global_sum = 0.0f;
    for (uint t = 0u; t < time; ++t) {
        global_sum += xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    }
    const float global_mean = global_sum / static_cast<float>(time);

    for (uint seg_start = 0u; seg_start < time; seg_start += seg_len) {
        const uint seg_end = itts_audio_detail::min_u32(seg_start + seg_len, time);
        float seg_sum = 0.0f;
        for (uint t = seg_start; t < seg_end; ++t) {
            seg_sum += xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
        }
        const float val = global_mean + seg_sum / static_cast<float>(seg_end - seg_start);
        for (uint t = seg_start; t < seg_end; ++t) {
            ob[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] = val;
        }
    }
}

// CampPlus unbiased StatsPool(ddof=1) over [B, T, C] -> [B, 2 * C] (mean || std).
// Grid: (C, B, 1).
TENSA_KERNEL stats_pool_ddof1_f32(
    TENSA_GRID_PARAM,
    const float* x,
    float* out,
    uint batch,
    uint time,
    uint channels
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= channels || b >= batch || time == 0u) return;

    const float* xb = x + static_cast<ulong>(b) * static_cast<ulong>(time) * static_cast<ulong>(channels);
    float sum = 0.0f;
    for (uint t = 0u; t < time; ++t) {
        sum += xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)];
    }
    const float mean = sum / static_cast<float>(time);

    float sq_sum = 0.0f;
    for (uint t = 0u; t < time; ++t) {
        float d = xb[static_cast<ulong>(t) * static_cast<ulong>(channels) + static_cast<ulong>(c)] - mean;
        sq_sum = fmaf(d, d, sq_sum);
    }
    const float denom = (time > 1u) ? static_cast<float>(time - 1u) : 1.0f;
    const float std_val = sqrtf(fmaxf(sq_sum / denom, 0.0f));

    const ulong base = static_cast<ulong>(b) * static_cast<ulong>(2u * channels);
    out[base + static_cast<ulong>(c)] = mean;
    out[base + static_cast<ulong>(channels + c)] = std_val;
}

// Fused BWE spectrum head: [T, 2 * bins] -> out_real[T, bins], out_imag[T, bins].
// Grid: (bins, T, 1).
TENSA_KERNEL bwe_spec_head_f32(
    TENSA_GRID_PARAM,
    const float* inp,
    float* out_real,
    float* out_imag,
    uint frames,
    uint bins,
    float mag_ceil
) {
    const uint3 gid = thread_position_in_grid();
    const uint bin = gid.x;
    const uint t = gid.y;
    if (bin >= bins || t >= frames) return;

    const ulong in_base = static_cast<ulong>(t) * static_cast<ulong>(2u * bins);
    const float log_mag = inp[in_base + static_cast<ulong>(bin)];
    const float phase = inp[in_base + static_cast<ulong>(bins + bin)];
    const float mag = fminf(expf(fminf(log_mag, 20.0f)), mag_ceil);
    const ulong out_idx = static_cast<ulong>(t) * static_cast<ulong>(bins) + static_cast<ulong>(bin);
    out_real[out_idx] = mag * cosf(phase);
    out_imag[out_idx] = mag * sinf(phase);
}

// CampPlus FCM layout permute: [B, H, T, C] -> [B, T, C * H].
// Grid: (C * H, T, B).
TENSA_KERNEL fcm_flatten_f32(
    TENSA_GRID_PARAM,
    const float* src,
    float* dst,
    uint batch,
    uint h_dim,
    uint t_dim,
    uint c_dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint ch = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    const uint total_ch = c_dim * h_dim;
    if (ch >= total_ch || t >= t_dim || b >= batch) return;

    const uint c = ch / h_dim;
    const uint h = ch % h_dim;
    const ulong src_idx = ((static_cast<ulong>(b) * static_cast<ulong>(h_dim) + static_cast<ulong>(h))
        * static_cast<ulong>(t_dim) + static_cast<ulong>(t))
        * static_cast<ulong>(c_dim) + static_cast<ulong>(c);
    const ulong dst_idx = (static_cast<ulong>(b) * static_cast<ulong>(t_dim) + static_cast<ulong>(t))
        * static_cast<ulong>(total_ch) + static_cast<ulong>(ch);
    dst[dst_idx] = src[src_idx];
}
