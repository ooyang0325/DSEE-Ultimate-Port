// Clean-room Apple Metal Shading Language (MSL) compute kernels for DSEE Ultimate
// Target: macOS (Apple Silicon / Intel Metal 2.4+) and iOS 15+ / iPadOS (A12+ / M-series GPU)
// Compile with: xcrun -sdk macosx metal -c metal/dsee_kernels.metal -o dsee_kernels.air
//               xcrun -sdk iphoneos metal -c metal/dsee_kernels.metal -o dsee_kernels_ios.air

#include <metal_stdlib>
using namespace metal;

struct DeltaParams {
    uint C;
    uint T;
    uint F;
};

// DeltaLayer: (C, T, F) -> (C, T, 3*F) with [x[t], x[t]-x[t-1], x[t]-2*x[t-1]+x[t-2]]
kernel void dsee_delta_features(
    device const float* input   [[buffer(0)]],
    device float*       output  [[buffer(1)]],
    constant DeltaParams& p     [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint f = gid.x;
    uint t = gid.y;
    uint c = gid.z;
    if (f >= p.F || t >= p.T || c >= p.C) return;

    uint base_in = c * p.T * p.F;
    float x0 = input[base_in + t * p.F + f];
    float x1 = (t >= 1) ? input[base_in + (t - 1) * p.F + f] : 0.0f;
    float x2 = (t >= 2) ? input[base_in + (t - 2) * p.F + f] : 0.0f;

    uint out_F = p.F * 3;
    uint base_out = c * p.T * out_F + t * out_F;
    output[base_out + f]           = x0;
    output[base_out + p.F + f]     = x0 - x1;
    output[base_out + 2 * p.F + f] = x0 - 2.0f * x1 + x2;
}

// StandardizingLayer: (x - mean) * inv_std
kernel void dsee_standardize(
    device const float* input   [[buffer(0)]],
    device const float* mean    [[buffer(1)]],
    device const float* inv_std [[buffer(2)]],
    device float*       output  [[buffer(3)]],
    constant uint&      F       [[buffer(4)]],
    constant uint&      total   [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= total) return;
    uint f = gid % F;
    output[gid] = (input[gid] - mean[f]) * inv_std[f];
}

struct Conv1DParams {
    uint C;
    uint T;
    uint in_ch;
    uint out_ch;
    uint k_t;
    uint apply_crelu; // 1 = emit [ReLU(y), ReLU(-y)] (2*out_ch), 0 = linear out_ch
};

// Causal 1D Convolution + fused CReLU for libnn SequentialModel
kernel void dsee_conv1d_crelu(
    device const float* input   [[buffer(0)]],  // (C, T, in_ch)
    device const float* weights [[buffer(1)]],  // (out_ch, k_t, in_ch)
    device const float* bias    [[buffer(2)]],  // (out_ch,)
    device float*       output  [[buffer(3)]],  // (C, T, apply_crelu ? 2*out_ch : out_ch)
    constant Conv1DParams& p    [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint oc = gid.x;
    uint t  = gid.y;
    uint c  = gid.z;
    if (oc >= p.out_ch || t >= p.T || c >= p.C) return;

    float acc = bias[oc];
    uint hist_pad = p.k_t - 1;
    uint base_in = c * p.T * p.in_ch;
    uint base_w  = oc * p.k_t * p.in_ch;

    for (uint k = 0; k < p.k_t; ++k) {
        int ti = int(t) + int(k) - int(hist_pad);
        if (ti < 0 || ti >= int(p.T)) continue;
        uint in_row = base_in + uint(ti) * p.in_ch;
        uint w_row  = base_w  + k * p.in_ch;
        for (uint ic = 0; ic < p.in_ch; ++ic) {
            acc = fma(input[in_row + ic], weights[w_row + ic], acc);
        }
    }

    uint stride_ch = p.apply_crelu ? (p.out_ch * 2) : p.out_ch;
    uint out_idx = (c * p.T + t) * stride_ch;
    if (p.apply_crelu) {
        output[out_idx + oc]            = max(acc, 0.0f);
        output[out_idx + p.out_ch + oc] = max(-acc, 0.0f);
    } else {
        output[out_idx + oc] = acc;
    }
}

struct LinRegParams {
    uint C;
    uint T;
    uint in_ch;
    uint out_ch;
    uint delay;
};

// Fused ResDelay + LinearRegressionLayer + EltWiseLayer(op=2) residual skip addition
kernel void dsee_linreg_residual_add(
    device const float* conv_out [[buffer(0)]], // (C, T, out_ch) [tag=2100]
    device const float* res_src  [[buffer(1)]], // (C, T, in_ch)  [tag=100]
    device const float* weights  [[buffer(2)]], // (out_ch, in_ch)
    device const float* bias     [[buffer(3)]], // (out_ch,)
    device float*       output   [[buffer(4)]], // (C, T, out_ch)
    constant LinRegParams& p     [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint oc = gid.x;
    uint t  = gid.y;
    uint c  = gid.z;
    if (oc >= p.out_ch || t >= p.T || c >= p.C) return;

    float proj = bias[oc];
    if (t >= p.delay) {
        uint src_row = (c * p.T + (t - p.delay)) * p.in_ch;
        uint w_row   = oc * p.in_ch;
        for (uint ic = 0; ic < p.in_ch; ++ic) {
            proj = fma(res_src[src_row + ic], weights[w_row + ic], proj);
        }
    }
    uint idx = (c * p.T + t) * p.out_ch + oc;
    output[idx] = conv_out[idx] + proj;
}
