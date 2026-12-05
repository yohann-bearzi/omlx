# SPDX-License-Identifier: MIT
"""Fused single-token MoE for DeepSeek V4.1 decode: 3 dispatches instead of ~30.

Follows DeepSeek-V4.1-Flash-1017 inference/model.py (Gate, Expert, MoE) and kernel.py:
  gate:    scores = sqrt(softplus(linear(x.float(), W.float()) / gate_temp)), softplus with
           torch's threshold 20; top-k of (scores + bias) picks experts, weights are the
           unbiased scores, w / (sum(w) + 1e-20) * route_scale
  expert:  act_quant(x) -> fp4/fp8/affine GEMM -> bf16 gate, up; clamp(up, +-limit),
           min(gate, limit); silu(gate) * up * weight in fp32 -> bf16 -> act_quant ->
           w2 GEMM -> bf16
  combine: fp32 sum of the routed bf16 outputs plus the shared expert's, stored as bf16
Every bf16/fp8 rounding point above is reproduced exactly. Free (unspecified in the
reference): fp32 accumulation order of each GEMM row and of the expert sum, the order of
tied top-k candidates, and the transcendentals (exp, log1p, sqrt). Weight times activation
products are exact in fp32 (fp4 or fp8 times a power-of-two scale times bf16), so each
GEMM row differs from any other fp32 order by at most gamma_K * sum|x_i w_i| before its
bf16 rounding (K = 5120 or 2304, gamma_K = K 2^-24 / (1 - K 2^-24)). Affine weights (oQ
exports) add scale * sum(q x) + bias * sum(x) per group, the order MLX's qdot uses.

Why this differs from upstream oMLX's decode MoE (language.MoE): same math, but gate, top-k,
quantization, the seven expert GEMMs, SwiGLU and the combine run in three kernels with the
selected experts' packed MXFP4 / MXFP8 / affine weights read in place through their format faces.
"""

from dataclasses import dataclass, replace
from functools import cache
from threading import Lock

import mlx.core as mx
import mlx.nn as nn

from ... import formats
from ...formats.kernels import Matrices, gpu_generation, table_bytes, unrolled_tile_ok
from ...formats.linear import FormatSwitchLinear, _FormatLayer
from ...oqh.modules import OqhSwitchLinear
from ..module_cache import cached_per_module
from .quantization import QuantizedProjection, V41FormatLinear, V41FormatSwitchLinear

_ACT_HEADER = r"""// act_quant scale for an amax already floored at 1e-4 (kernel.py fast_round_scale).
inline float act_scale(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
// E4M3FN round-to-nearest-even of a value already clamped to [-448, 448].
inline float round_e4m3(float v) {
    const float a = abs(v);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}
// One act_quant(inplace) element: x / s clamped, cast to fp8, times s, cast to bf16.
inline bfloat16_t act_quant_value(float x, float s) {
    return bfloat16_t(bfloat16_t(round_e4m3(clamp(x / s, -448.0f, 448.0f)) * s));
}
"""
_TOPK_HEADER = r"""// Top-k of scores + bias with ties to the lower index (any tie order is spec-conformant).
template <int NE, int K>
inline void topk_select(const device float* scores, const device float* bias, threadgroup int* chosen, uint tid) {
    // Simdgroup 0 keeps the biased scores in registers (lane l holds experts l + 32 i) and takes
    // the K maxima in turn, ties to the lower index; taken experts read as -inf.
    constexpr int PER = (NE + 31) / 32;
    if (tid < 32) {
        float v[PER];
        for (int i = 0; i < PER; ++i) {
            const uint e = tid + 32 * i;
            v[i] = e < uint(NE) ? scores[e] + bias[e] : -INFINITY;
        }
        for (int k = 0; k < K; ++k) {
            float best = -INFINITY; int bi = 0x7FFFFFFF;
            for (int i = 0; i < PER; ++i) {
                const int e = int(tid) + 32 * i;
                if (e < NE && (v[i] > best || (v[i] == best && e < bi))) { best = v[i]; bi = e; }
            }
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_xor(best, off); const int oi = simd_shuffle_xor(bi, off);
                if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
            }
            if (tid == 0) chosen[k] = bi;
            for (int i = 0; i < PER; ++i) if (int(tid) + 32 * i == bi) v[i] = -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

# M1: gate scores of NB tokens + act_quant(x) shared by all experts. KS simdgroups split one
# expert row (8 consecutive dims per lane and step, one 16-byte weight load for all NB
# tokens); the KS partial dots are added in a fixed order.
_GATE = r"""
    const uint lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup, part = sgi % KS;
    const uint row = threadgroup_position_in_grid.x * (TPG / 32 / KS) + sgi / KS;
    threadgroup float pdot[TPG / 32][NB];
    if (row < uint(NE)) {
        float dot[NB];
        for (int b = 0; b < NB; ++b) dot[b] = 0.0f;
        const device bfloat16_t* wr = w + row * DIM;
        for (uint k = part * (DIM / KS) + lane * 8; k < (part + 1) * (DIM / KS); k += 256) {
            const float4 w0 = float4(*(const device packed_bfloat4*)(wr + k));
            const float4 w1 = float4(*(const device packed_bfloat4*)(wr + k + 4));
            for (int b = 0; b < NB; ++b) {
                const auto xb = x + b * DIM;
                const float4 a0 = float4(*(const device packed_bfloat4*)(xb + k));
                const float4 a1 = float4(*(const device packed_bfloat4*)(xb + k + 4));
                dot[b] += a0.x * w0.x; dot[b] += a0.y * w0.y; dot[b] += a0.z * w0.z; dot[b] += a0.w * w0.w;
                dot[b] += a1.x * w1.x; dot[b] += a1.y * w1.y; dot[b] += a1.z * w1.z; dot[b] += a1.w * w1.w;
            }
        }
        for (int b = 0; b < NB; ++b) {
            const float dp = simd_sum(dot[b]);
            if (lane == 0) pdot[sgi][b] = dp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < uint(NE) && part == 0 && lane == 0) {
        for (int b = 0; b < NB; ++b) {
            float d = 0.0f;
            for (uint p = 0; p < KS; ++p) d += pdot[sgi + p][b];
            const float raw = d / temp[0];
            // torch F.softplus: x above threshold 20, else log1p(exp(x)) (accurate for tiny exp(x)).
            const float y = metal::precise::exp(raw);
            const float sp = raw > 20.0f ? raw
                : (y < 1e-4f ? y * (1.0f - y * (0.5f - y * (1.0f / 3.0f))) : metal::precise::log(1.0f + y));
            scores[b * NE + row] = metal::precise::sqrt(sp);
        }
    }
    // act_quant(x) for the expert GEMMs: groups of 32, spread over the gate grid.
    const uint group = threadgroup_position_in_grid.x * (TPG / 32) + sgi;
    for (uint gb = group; gb < uint(NB * (DIM / 32)); gb += NGROUPS_STRIDE) {
        const uint b = gb / (DIM / 32), g = gb % (DIM / 32);
        const float v = float(x[b * DIM + g * 32 + lane]);
        const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
        xq[b * DIM + g * 32 + lane] = act_quant_value(v, s);
    }
"""

# M2: up projections of the K routed experts (MXFP4) + shared expert (MXFP8), SwiGLU,
# routing weight, bf16, and act_quant over each 32-row block (= one threadgroup).
_UP = r"""
    threadgroup int chosen[TOPK];
    threadgroup float hblock[32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    topk_select<NE, TOPK>(scores, bias, chosen, tid);
    const uint slot = threadgroup_position_in_grid.y;           // 0..TOPK-1 routed, TOPK shared
    // routing weights (unbiased scores, normalized, scaled) -- identical in every threadgroup
    float wsum = 0.0f;
    for (int j = 0; j < TOPK; ++j) wsum += scores[chosen[j]];
    const float rw = slot < uint(TOPK) ? scores[chosen[slot]] / (wsum + 1e-20f) * route_scale[0] : 1.0f;
    if (tid == 0 && threadgroup_position_in_grid.x == 0 && slot == 0)
        for (int j = 0; j < TOPK; ++j) {
            out_idx[j] = chosen[j];
            out_w[j] = scores[chosen[j]] / (wsum + 1e-20f) * route_scale[0];
        }
    float gate_dot[RPS], up_dot[RPS];
    const uint row0 = threadgroup_position_in_grid.x * 32 + sg * RPS;
    if (slot < uint(TOPK)) {
        const uint e = uint(chosen[slot]);
        v41_up<DIM>(R1, R3, size_t(e) * INTER + row0, R1_X, lane, gate_dot, up_dot);
    } else {
        v41_up<DIM>(S1, S3, row0, xq, lane, gate_dot, up_dot);
    }
    if (lane < RPS) {
        float gate = float(bfloat16_t(gate_dot[lane])), up = float(bfloat16_t(up_dot[lane]));   // bf16 GEMM outputs
        if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
        float h = gate / (1.0f + metal::precise::exp(-gate)) * up;               // F.silu(gate) * up
        if (slot < uint(TOPK)) h = rw * h;                                       // weights * x
        hblock[sg * RPS + lane] = float(bfloat16_t(h));                            // x.to(dtype)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {   // act_quant over this 32-row block (the w2 input's quantization group)
        const float v = hblock[lane];
        const uint at = slot * INTER + threadgroup_position_in_grid.x * 32 + lane;
#if ROTATED_H
        if (slot < uint(TOPK)) hb[at] = bfloat16_t(v);   // oQh w2 reads it rotated, unquantized
        else
#endif
        hq[at] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
    }
"""

# M3: down projections of all K+1 experts per output row, bf16 per expert, fp32 sum, bf16.
_DOWN = r"""
    // simdgroup s computes expert slot s (s == TOPK: shared expert) for two output rows; the
    // per-expert bf16 outputs are then summed in slot order, as in the serial formulation.
    threadgroup float part[(TOPK + 1) * 2];
    const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * 2;
    if (slot <= uint(TOPK)) {
        float acc[2];
        const auto hrow = hq + slot * INTER;
        if (slot < uint(TOPK)) {
            const uint e = uint(idx[slot]);
            v41_rows<INTER>(R2, size_t(e) * DIM + row0, R2_H + slot * INTER, lane, acc);
        } else {
            v41_rows<INTER>(S2, row0, hrow, lane, acc);
        }
        if (lane < 2) part[slot * 2 + lane] = float(bfloat16_t(acc[lane]));   // each expert's w2 output is bf16
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 2) {
        float total = 0.0f;
        for (int s = 0; s <= TOPK; ++s) total += part[s * 2 + lane];
        out[row0 + lane] = bfloat16_t(total);
    }
"""


# ---- batched decode MoE (NB tokens) --------------------------------------------------------
_UP_ROUTED_NB = r"""
    threadgroup int chosen[TOPK];
    threadgroup float hblock[32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint2 group = threadgroup_position_in_grid.xy;
    const uint ys = RPS == 2 ? group.x : group.y, rb = RPS == 2 ? group.y : group.x;
    const uint row0 = rb * 32 + sg * RPS;
    const uint b = ys / TOPK, slot = ys % TOPK;
    const device float* sc_b = scores + b * NE;
    topk_select<NE, TOPK>(sc_b, bias, chosen, tid);
    float wsum = 0.0f;
    for (int j = 0; j < TOPK; ++j) wsum += sc_b[chosen[j]];
    const float rw = sc_b[chosen[slot]] / (wsum + 1e-20f) * route_scale[0];
    if (tid == 0 && rb == 0 && slot == 0)
        for (int j = 0; j < TOPK; ++j) {
            out_idx[b * TOPK + j] = chosen[j];
            out_w[b * TOPK + j] = sc_b[chosen[j]] / (wsum + 1e-20f) * route_scale[0];
        }
    const uint e = uint(chosen[slot]);
    float gate_out[RPS], up_out[RPS];
    v41_up<DIM>(R1, R3, size_t(e) * INTER + row0, R1_X + b * DIM, lane, gate_out, up_out);
    if (lane < RPS) {
        float gate = float(bfloat16_t(gate_out[lane])), up = float(bfloat16_t(up_out[lane]));
        if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
        float h = gate / (1.0f + metal::precise::exp(-gate)) * up;
        h = rw * h;
        hblock[sg * RPS + lane] = float(bfloat16_t(h));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float v = hblock[lane];
        const uint at = (b * TOPK + slot) * INTER + rb * 32 + lane;
#if ROTATED_H
        hb[at] = bfloat16_t(v);
#else
        hq[at] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
#endif
    }
"""

_UP_SHARED_NB = r"""
    threadgroup float hblock[NB][32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, rb = threadgroup_position_in_grid.x;
"""
_UP_NB_TAIL = r"""
    if (lane < 4)
        for (int b = 0; b < NB; ++b) {
            float gate = float(bfloat16_t(g4[b * 4 + lane])), up = float(bfloat16_t(u4[b * 4 + lane]));
            if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
            hblock[b][sg * 4 + lane] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = sg; v < uint(NB); v += 8) {
        const float y = hblock[v][lane];
        const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
        hqs[v * INTER + rb * 32 + lane] = act_quant_value(y, s);
    }
"""
_UP_NB = _UP_SHARED_NB + r"""
    const uint row0 = rb * 32 + sg * 4;
    float g4[4 * NB], u4[4 * NB];
    qmv_shared<T, DIM, NB, 4, S1_VPT, false>(S1, row0, 4, xq, lane, g4);
    qmv_shared<T, DIM, NB, 4, S3_VPT, false>(S3, row0, 4, xq, lane, u4);
""" + _UP_NB_TAIL
_UP_NB_PAIR = _UP_SHARED_NB + r"""
    const uint row0 = rb * 32 + sg * 4;
    float g4[4 * NB], u4[4 * NB];
    if constexpr (NB == 2 && metal::is_same_v<decltype(S1), decltype(S3)>) {
        float r0[8], r1[8];
        qmv_pair_rows<T, DIM, 4>(S1, row0, S3, row0, xq, xq + DIM, lane, r0, r1);
        for (int j = 0; j < 4; ++j) {
            g4[j] = r0[j]; u4[j] = r0[4 + j];
            g4[4 + j] = r1[j]; u4[4 + j] = r1[4 + j];
        }
    } else {
        qmv_shared<T, DIM, NB, 4, S1_VPT, false>(S1, row0, 4, xq, lane, g4);
        qmv_shared<T, DIM, NB, 4, S3_VPT, false>(S3, row0, 4, xq, lane, u4);
    }
""" + _UP_NB_TAIL

_UP_NB_MMA = _UP_SHARED_NB + r"""
    constexpr int CT = (NB + 7) / 8;
    threadgroup float red[4][CT * 2 * 64], tg_g[CT][4][64], tg_u[CT][4][64];
    const uint t = sg / 2, ks = sg % 2, r0 = rb * 32 + t * 8;
    v41_tile<DIM, NB>(S1, r0, xq, lane, ks, red[t], tg_g[0][t], tg_g[CT-1][t]);
    v41_tile<DIM, NB>(S3, r0, xq, lane, ks, red[t], tg_u[0][t], tg_u[CT-1][t]);
    for (uint i = tid; i < uint(32 * NB); i += 256) {
        const uint r = i % 32, b = i / 32;
        const uint e = (r % 8) * 8 + b % 8;
        float gate = float(bfloat16_t(tg_g[b / 8][r / 8][e])), up = float(bfloat16_t(tg_u[b / 8][r / 8][e]));
        if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
        hblock[b][r] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint v = sg; v < uint(NB); v += 8) {
        const float y = hblock[v][lane];
        const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
        hqs[v * INTER + rb * 32 + lane] = act_quant_value(y, s);
    }
"""

# Down, routed: one threadgroup per (token x, 4 output rows y), simdgroup = routed slot; the
# fp32 sum over slots in slot order is kept unrounded for the shared expert's addition.
_DOWN_R_NB = r"""
    threadgroup float part[TOPK * 4];
    const uint lane = thread_index_in_simdgroup, slot = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.x, row0 = threadgroup_position_in_grid.y * 4;
    float acc[4];
    const uint e = uint(idx[b * TOPK + slot]);
    v41_rows<INTER>(R2, size_t(e) * DIM + row0, R2_H + (b * TOPK + slot) * INTER, lane, acc);
    if (lane < 4) part[slot * 4 + lane] = float(bfloat16_t(acc[lane]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane < 4) {
        float total = 0.0f;
        for (int s = 0; s < TOPK; ++s) total += part[s * 4 + lane];
        partial[b * DIM + row0 + lane] = total;
    }
"""
_DOWN_S_NB = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 2 + simdgroup_index_in_threadgroup) * 4;
    float acc[4 * NB];
    qmv_shared<T, INTER, NB, 4, S2_VPT, false>(S2, row0, 4, hqs, lane, acc);
    if (lane < 4)
        for (int b = 0; b < NB; ++b)
            out[b * DIM + row0 + lane] = bfloat16_t(acc[b * 4 + lane]);
"""

# _DOWN_S_NB on simdgroup matrices: one 8-row tile per threadgroup, K split over 2 simdgroups.
_DOWN_S_NB_MMA = r"""
    constexpr int CT = (NB + 7) / 8;
    threadgroup float red[CT * 2 * 64], tile[CT][64];
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
    const uint r0 = threadgroup_position_in_grid.x * 8;
    v41_tile<INTER, NB>(S2, r0, hqs, lane, sg, red, tile[0], tile[CT-1]);
    for (uint i = tid; i < uint(8 * NB); i += 64) {
        const uint r = i % 8, b = i / 8;
        out[b * DIM + r0 + r] = bfloat16_t(tile[b / 8][r * 8 + b % 8]);
    }
"""


MMA_MIN_BATCH = 4


def use_mma(nb):
    return nb >= MMA_MIN_BATCH


_ROWS_HEADER = r"""
template <int K, typename D, typename X, int N>
METAL_FUNC void v41_rows(D m, size_t row, const device X* x, uint lane, thread float (&acc)[N]) {
    qmv_rows<X, K, N, 0>(m, row, m, row, x, lane, acc);
}

template <int K, typename A, typename B, typename X, int N>
METAL_FUNC void v41_up(A a, B b, size_t row, const device X* x, uint lane,
                        thread float (&gate)[N], thread float (&up)[N]) {
    if constexpr (metal::is_same_v<A, B>) {
        float values[2 * N];
        qmv_rows<X, K, N, N>(a, row, b, row, x, lane, values);
        for (int i = 0; i < N; ++i) {
            gate[i] = values[i];
            up[i] = values[N + i];
        }
    } else {
        v41_rows<K>(a, row, x, lane, gate);
        v41_rows<K>(b, row, x, lane, up);
    }
}
"""

_TILE_GROUP_SCALE_HELPERS = r"""template <typename R, typename = void>
struct omlx_v41_group_scale { static constant constexpr bool value = false; };
template <typename R>
struct omlx_v41_group_scale<
    R,
    omlx_void<decltype(R::Staged::HAS_GROUP_SCALE), typename R::Staged::Scale>> {
    static constant constexpr bool value =
        R::Staged::HAS_GROUP_SCALE && (R::GROUP == 32)
        && metal::is_same_v<typename R::Staged::Scale, uchar>;
};

// Post-MMA E8M0 scaling requires 2^-126 <= |w_raw*x| and 32*|w_raw*x| < 2^128.
template <typename R>
METAL_FUNC float v41_scale_fma(float acc, float v, uchar s) {
    const float scale_unit = R::Staged::decode_scale(127u).factor;
    const uint shift = (as_type<uint>(scale_unit) >> 23) - 127u;
    const bool big = uint(s) >= 255u - shift;
    const uint e1 = s == 255u ? 0x7fc00000u : ((uint(s) + (big ? 0u : shift)) << 23);
    const float f2 = big ? scale_unit : 1.0f;
    return metal::fma(v * as_type<float>(e1), f2, acc);
}
"""

_TILE_HEAD = r"""
template <int K, int NB, int KS = 2, int STRIDE = K, bool GROUPED = false, typename F, typename X>
METAL_FUNC void v41_tile(F matrix, uint row, const device X* x, uint lane, uint ks,
                         threadgroup float* red, threadgroup float* t0, threadgroup float* t1) {
    if constexpr (omlx_tile_face<F, K>::value) {
        using R = typename F::template Runs<K>;
        constexpr int CT = (NB + 7) / 8;
        static_assert(NB <= 16 && K % 32 == 0);
        const uint fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const uint fn = (((lane >> 2) & 2) << 1) + ((lane & 1) << 1);
        R r(matrix, row + fm);
        simdgroup_matrix<float, 8, 8> acc[CT], a, b;
        for (int c = 0; c < CT; ++c)
            for (int e = 0; e < 2; ++e) acc[c].thread_elements()[e] = 0;
"""

_TILE_GROUP_SCALE_BODY = r"""        if constexpr (omlx_v41_group_scale<R>::value) {
            bool valid[CT][2];
            const device X* xp[CT][2];
            for (int c = 0; c < CT; ++c)
                for (int e = 0; e < 2; ++e) {
                    const uint v = 8 * c + fn + e;
                    valid[c][e] = v < uint(NB);
                    xp[c][e] = x + size_t(valid[c][e] ? v : 0) * STRIDE + 4 * fm;
                }
            for (uint g = ks * (K / 32) / KS; g < (ks + 1) * (K / 32) / KS; ++g) {
                const uint base = g * 32;
                const auto q = R::Staged::fetch(r, base / 8 + fn / 2);
                const float4 wx = R::Staged::decode4_raw(q, 0);
                const float4 wy = R::Staged::decode4_raw(q, 1);
                float4 xv[CT][2];
                for (int c = 0; c < CT; ++c)
                    for (int e = 0; e < 2; ++e)
                        xv[c][e] = valid[c][e]
                            ? float4(xp[c][e][base], xp[c][e][base + 1], xp[c][e][base + 2], xp[c][e][base + 3])
                            : float4(0.0f);
                simdgroup_matrix<float, 8, 8> part[CT];
                for (int c = 0; c < CT; ++c)
                    for (int e = 0; e < 2; ++e) part[c].thread_elements()[e] = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    a.thread_elements()[0] = wx[j];
                    a.thread_elements()[1] = wy[j];
                    for (int c = 0; c < CT; ++c) {
                        b.thread_elements()[0] = xv[c][0][j];
                        b.thread_elements()[1] = xv[c][1][j];
                        simdgroup_multiply_accumulate(part[c], a, b, part[c]);
                    }
                }
                const uchar se = R::Staged::fetch_scale(r, g);
                for (int c = 0; c < CT; ++c)
                    for (int e = 0; e < 2; ++e)
                        acc[c].thread_elements()[e] = v41_scale_fma<R>(
                            acc[c].thread_elements()[e], part[c].thread_elements()[e], se);
            }
        } else {
"""

_TILE_PLAIN_BODY = r"""        V41_K_LOOP
        for (uint block = ks * (K / 32) / KS; block < (ks + 1) * (K / 32) / KS; ++block) {
            const uint k = 32 * block, run = k / 8 + fn / 2;
            auto p = r.params((8 * run) / R::GROUP);
            auto q = r.fetch(run);
            float w0[4], w1[4];
            for (int j = 0; j < 4; ++j) {
                w0[j] = R::weight(p, q, j);
                w1[j] = R::weight(p, q, j + 4);
            }
            float4 xv[CT][2];
            for (int c = 0; c < CT; ++c)
                for (int e = 0; e < 2; ++e) {
                    uint v = 8 * c + fn + e;
                    const device X* xp = x + (v < NB ? v : 0) * STRIDE + k + 4 * fm;
                    xv[c][e] = v < NB ? float4(xp[0], xp[1], xp[2], xp[3]) : float4(0.0f);
                }
            simdgroup_matrix<float, 8, 8> part[CT];
            for (int c = 0; c < CT; ++c)
                for (int e = 0; e < 2; ++e)
                    part[c].thread_elements()[e] = GROUPED ? 0.0f : acc[c].thread_elements()[e];
            for (int j = 0; j < 4; ++j) {
                a.thread_elements()[0] = w0[j];
                a.thread_elements()[1] = w1[j];
                for (int c = 0; c < CT; ++c) {
                    b.thread_elements()[0] = xv[c][0][j];
                    b.thread_elements()[1] = xv[c][1][j];
                    simdgroup_multiply_accumulate(part[c], a, b, part[c]);
                }
            }
            for (int c = 0; c < CT; ++c)
                for (int e = 0; e < 2; ++e) {
                    const float v = part[c].thread_elements()[e];
                    acc[c].thread_elements()[e] = GROUPED ? acc[c].thread_elements()[e] + v : v;
                }
        }
"""

_TILE_TAIL = r"""        for (int c = 0; c < CT; ++c)
            for (int e = 0; e < 2; ++e) {
                uint i = fm * 8 + fn + e;
                if constexpr (KS == 1)
                    (c ? t1 : t0)[i] = acc[c].thread_elements()[e];
                else red[(c * KS + ks) * 64 + i] = acc[c].thread_elements()[e];
            }
        if constexpr (KS > 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ks == 0)
                for (int c = 0; c < CT; ++c)
                    for (int e = 0; e < 2; ++e) {
                        uint i = fm * 8 + fn + e;
                        float sum = red[c * KS * 64 + i];
                        for (int j = 1; j < KS; ++j) sum += red[(c * KS + j) * 64 + i];
                        (c ? t1 : t0)[i] = sum;
                    }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


@cache
def tile_header(group_scale: bool = False):
    """Build the SIMD-group matrix loop for the active GPU."""
    unroll = "#pragma clang loop unroll_count(4)\n" if gpu_generation() == 15 else ""
    plain = _TILE_PLAIN_BODY.replace("        V41_K_LOOP\n", unroll)
    if not group_scale:
        return "\n#include <metal_simdgroup_matrix>\n" + _TILE_HEAD + plain + _TILE_TAIL
    return (
        "\n#include <metal_simdgroup_matrix>\n"
        + _TILE_GROUP_SCALE_HELPERS
        + _TILE_HEAD
        + _TILE_GROUP_SCALE_BODY
        + plain
        + "        }\n"
        + _TILE_TAIL
    )


_MXFP_TILE_KEYS = ("mxfp4_tile", "mxfp8_tile")


_ROLES = ("R1", "R3", "R2", "S1", "S3", "S2")
_UP_ROLES = ("R1", "R3", "S1", "S3")
_WARM_DOT_SPECS = (
    ("up", _UP_ROLES, False),
    ("down", ("R2", "S2"), False),
    ("up_r_nb", ("R1", "R3"), False),
    ("down_r_nb", ("R2",), False),
    ("up_s_nb", ("S1", "S3"), False),
    ("down_s_nb", ("S2",), False),
    ("up_s_nb", ("S1", "S3"), True),
    ("down_s_nb", ("S2",), True),
)
_WARM_TILE_SPECS = (
    ("up_s_nb_mma", ("S1", "S3"), False),
    ("down_s_nb_mma", ("S2",), False),
)
_PLAN_LOCK = Lock()


@dataclass(frozen=True)
class _Plan:
    single: tuple
    routed: tuple
    routed_rows: int
    single_rows: int
    rows: tuple
    rows_unrolled: tuple
    tiles: tuple
    shared_vpt: int
    rotate_x: bool
    rotate_h: bool
    rot_x: tuple | None = None
    rot_h: tuple | None = None
    dot_faces: tuple = ()
    tile_faces: tuple = ()


@cache
def _build_kernel(kind, bindings, rotate_x, rotate_h, unrolled=False):
    matrices = Matrices(unrolled=unrolled)
    routed_up = kind in ("up", "up_r_nb")
    shared_up = kind.startswith("up_s_nb")
    batched = "nb" in kind
    tile = kind.endswith("mma")
    if routed_up:
        inputs = ["scores", "bias", "route_scale", "limit", "xq"]
        outputs = ["hq", "out_idx", "out_w"]
    elif shared_up:
        inputs, outputs = ["limit", "xq"], ["hqs"]
    elif kind.startswith("down_s"):
        inputs, outputs = ["hqs"], ["out"]
    else:
        inputs, outputs = ["hq", "idx"], ["partial" if batched else "out"]
    source = {
        "up": _UP,
        "down": _DOWN,
        "up_r_nb": _UP_ROUTED_NB,
        "up_s_nb": _UP_NB_PAIR if unrolled else _UP_NB,
        "up_s_nb_mma": _UP_NB_MMA,
        "down_r_nb": _DOWN_R_NB,
        "down_s_nb": _DOWN_S_NB,
        "down_s_nb_mma": _DOWN_S_NB_MMA,
    }[kind]
    for role, face in bindings:
        shared = batched and role.startswith("S") and not tile
        pair = kind == "up_s_nb" and unrolled and role.startswith("S")
        use_staged = tile and face.key in _MXFP_TILE_KEYS
        inputs.extend(
            matrices.add(
                role, face.staged if use_staged else face, shared=shared, pair=pair
            )
        )
        if shared:
            source = source.replace(role + "_VPT", str(face.vpt))
    if rotate_x and routed_up:
        inputs.append("xr")
    if rotate_h:
        if routed_up:
            outputs.append("hb")
        elif kind in ("down", "down_r_nb"):
            inputs.append("hr")
    source = (
        source.replace("R1_X", "xr" if rotate_x else "xq")
        .replace("R2_H", "hr" if rotate_h else "hq")
        .replace("#if ROTATED_H", f"#if {int(rotate_h)}")
    )
    header = matrices.header
    if routed_up or shared_up:
        header += _ACT_HEADER
    if routed_up:
        header += _TOPK_HEADER
    if routed_up or kind in ("down", "down_r_nb"):
        header += _ROWS_HEADER
    if tile:
        header += tile_header(
            group_scale=any(face.key in _MXFP_TILE_KEYS for _, face in bindings)
        )
    return mx.fast.metal_kernel(
        name=f"v41_faces_moe_{kind}{'_u' if unrolled else ''}_"
        + "_".join(face.key for _, face in bindings),
        input_names=inputs,
        output_names=outputs,
        source="using T = bfloat16_t;\n" + matrices.declarations + source,
        header=header,
    )


def _kernel(kind, bindings, rotate_x, rotate_h, unrolled=False):
    return _build_kernel(
        kind,
        bindings,
        rotate_x if kind in ("up", "up_r_nb") else False,
        rotate_h if kind in ("up", "down", "up_r_nb", "down_r_nb") else False,
        unrolled,
    )


_kernel.cache_clear = _build_kernel.cache_clear
_kernel.cache_info = _build_kernel.cache_info
_kernel.__wrapped__ = _build_kernel.__wrapped__


def projection_faces(proj, k, n, *, with_tile=True, dtype=mx.bfloat16):
    """Bind a projection's Dot and optional Tile to their packed operands."""
    if isinstance(proj, (V41FormatLinear, V41FormatSwitchLinear)):
        if "bias" in proj or formats.input_transform(proj):
            return None, None
        reader = proj
    elif isinstance(proj, FormatSwitchLinear):
        if "bias" in proj or formats.input_transform(proj) is None:
            return None, None
        reader = proj
    elif isinstance(proj, (QuantizedProjection, OqhSwitchLinear)):
        reader = nn.Module()
        dict.update(reader, proj)
        if isinstance(proj, OqhSwitchLinear):
            reader.fmt = formats.get("oqh")
            reader.group_size = 0
        else:
            reader.fmt = formats.get(proj.mode)
            reader.group_size = proj.group_size
        reader.bits = proj.bits
    else:
        return None, None

    def bind(face):
        if face is None:
            return None
        if not face.exact_for(dtype):
            if (reader is proj and proj.mode != "oqh") or face.dtypes != (mx.float16,):
                return None
            face = replace(face, type=face.type.replace("<T>", "<half>"))
        names = (formats.tensor_names(proj)[0], *face.tensors)
        return face, tuple(proj[name] for name in names)

    return bind(formats.dot(reader, k, n)), (
        bind(formats.tile(reader, k, n)) if with_tile else None
    )


def dense_faces(proj, dtype=mx.bfloat16):
    """Return the format faces and operands of a dense V4.1 projection."""
    with _PLAN_LOCK:
        return cached_per_module(
            proj,
            "_omlx_v41_projection_faces",
            lambda p: projection_faces(p, p.input_dims, p.output_dims, dtype=dtype),
            flags=(dtype,),
            depth=0,
        )


def _make_plan(moe, dim, inter):
    dots, tiles = {}, {}
    rotations = []
    for role in _ROLES:
        expert = moe.experts if role.startswith("R") else moe.shared_experts
        proj = getattr(expert, "w" + role[1], None)
        k, n = (inter, dim) if role.endswith("2") else (dim, inter)
        is_fmt_rot = (
            isinstance(proj, FormatSwitchLinear)
            and not isinstance(proj, V41FormatSwitchLinear)
            and "bias" not in proj
            and formats.input_transform(proj) is not None
        )
        rotated = isinstance(proj, OqhSwitchLinear) or is_fmt_rot
        rotations.append(rotated)
        if not rotated and not (
            isinstance(
                proj, (V41FormatLinear, V41FormatSwitchLinear, QuantizedProjection)
            )
            and proj.quantize_input
        ):
            return None
        dot, tile = projection_faces(proj, k, n, with_tile=role.startswith("S"))
        if dot is None or (role.startswith("S") and not dot[0].vpt):
            return None
        dots[role] = dot
        if tile is not None:
            tiles[role] = tile

    rotate_x, rotate_h = rotations[0], rotations[2]
    if rotate_x != rotations[1] or any(rotations[3:]):
        return None
    if rotate_x:
        w1, w3 = moe.experts.w1, moe.experts.w3
        if isinstance(w1, OqhSwitchLinear) != isinstance(w3, OqhSwitchLinear):
            return None
        if isinstance(w1, FormatSwitchLinear) and not formats.transforms.same_transform(
            w1, w3
        ):
            return None
        if isinstance(w1, OqhSwitchLinear) and (
            w1.block != w3.block
            or w1.signs.dtype != w3.signs.dtype
            or not mx.array_equal(w1.signs, w3.signs).item()
        ):
            return None

    def fits(found, roles):
        return table_bytes(*(found[role][0] for role in roles)) <= formats.TABLE_BYTES

    if not fits(dots, _UP_ROLES) or not fits(dots, ("R2", "S2")):
        return None

    def bind(kind, roles, unrolled=False):
        bindings, inputs = [], []
        for role in roles:
            selected = tiles if kind.endswith("mma") and role.startswith("S") else dots
            face, tensors = selected[role]
            bindings.append((role, face))
            inputs.extend(tensors)
        return _kernel(kind, tuple(bindings), rotate_x, rotate_h, unrolled), tuple(
            inputs
        )

    def _bind_rot(proj):
        if isinstance(proj, OqhSwitchLinear):
            return (proj.rotate, ())
        tx, tensors = formats.input_transform(proj, refuse=False)
        return (tx.apply, tensors)

    has_tiles = len(tiles) == 3 and fits(tiles, ("S1", "S3"))
    dot_faces = tuple((role, dots[role][0]) for role in _ROLES)
    tile_faces = (
        tuple((role, tiles[role][0]) for role in ("S1", "S3", "S2"))
        if has_tiles
        else ()
    )
    gen = gpu_generation()
    return _Plan(
        (bind("up", _UP_ROLES), bind("down", ("R2", "S2"))),
        (bind("up_r_nb", ("R1", "R3")), bind("down_r_nb", ("R2",))),
        2 if gen == 15 else 4,
        2 if gen == 15 else (1 if gen > 15 else 4),
        (bind("up_s_nb", ("S1", "S3")), bind("down_s_nb", ("S2",))),
        (
            bind("up_s_nb", ("S1", "S3"), unrolled=True),
            bind("down_s_nb", ("S2",), unrolled=True),
        ),
        (
            (bind("up_s_nb_mma", ("S1", "S3")), bind("down_s_nb_mma", ("S2",)))
            if has_tiles
            else ()
        ),
        max(dots[role][0].vpt for role in ("S1", "S3", "S2")),
        rotate_x,
        rotate_h,
        _bind_rot(moe.experts.w1) if rotate_x else None,
        _bind_rot(moe.experts.w2) if rotate_h else None,
        dot_faces,
        tile_faces,
    )


def warm_plan(plan: _Plan | None) -> None:
    """Pre-build face-bound MoE kernel factories for a plan (MSL JIT runs on first mx.eval)."""
    if plan is None:
        return
    dot_by_role = dict(plan.dot_faces)
    for kind, roles, unrolled in _WARM_DOT_SPECS:
        bindings = tuple((role, dot_by_role[role]) for role in roles)
        _kernel(kind, bindings, plan.rotate_x, plan.rotate_h, unrolled)
    if plan.tile_faces:
        tile_by_role = dict(plan.tile_faces)
        for kind, roles, unrolled in _WARM_TILE_SPECS:
            bindings = tuple((role, tile_by_role[role]) for role in roles)
            _kernel(kind, bindings, plan.rotate_x, plan.rotate_h, unrolled)


def _plan(moe, config):
    dim, inter = config.dim, config.moe_inter_dim
    with _PLAN_LOCK:
        return cached_per_module(
            moe,
            "_omlx_v41_moe_plan",
            lambda m: _make_plan(m, dim, inter),
            flags=(dim, inter),
            depth=2,
        )


@cache
def _gate_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_moe_gate",
        input_names=["x", "w", "temp"],
        output_names=["scores", "xq"],
        source=_GATE,
        header=_ACT_HEADER,
    )


def _gate(moe, x, config):
    """Gate scores [NB * n_experts] and act_quant(x) [NB * dim] of x: [NB, dim] bf16."""
    if isinstance(moe.gate, _FormatLayer):
        raise TypeError("MoE gate must not be a format layer")
    nb, dim, ne = x.shape[0], config.dim, config.n_routed_experts
    tpg = 256
    ks = next(k for k in (4, 2, 1) if dim % (256 * k) == 0)
    rows = tpg // 32 // ks
    n_tg = (ne + rows - 1) // rows
    return _gate_kernel()(
        inputs=[x, moe.gate.weight, _const((getattr(config, "gate_temp", 1.0),))],
        template=[
            ("NE", ne),
            ("DIM", dim),
            ("TPG", tpg),
            ("KS", ks),
            ("NGROUPS_STRIDE", n_tg * (tpg // 32)),
            ("NB", nb),
        ],
        grid=(n_tg * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb * ne,), (nb * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16],
    )


def _apply_rot(bound, x):
    fn, args = bound
    return fn(x, *args)


def fused_decode_moe_nb(moe, x, config, mma=None):
    """NB tokens at once. x: [NB, dim] bf16 (ffn_norm outputs). Returns [NB, dim] bf16; each
    token's result equals fused_decode_moe on that token alone, bit for bit without matrix
    tiles (mma=False) and within fp32 summation rounding with them (default: use_mma(NB)).
    Matrix tiles give a token the same result for any NB.
    """
    nb = x.shape[0]
    plan = _plan(moe, config)
    mma = use_mma(nb) if mma is None else mma
    (up_r, up_inputs), (down_r, routed_inputs) = plan.routed
    (up_s, shared_up), (down_s, shared_inputs) = (
        plan.tiles
        if mma and plan.tiles
        else (
            plan.rows_unrolled
            if unrolled_tile_ok(plan.shared_vpt, 4, nb)
            else plan.rows
        )
    )
    dim, inter, ne, topk = (
        config.dim,
        config.moe_inter_dim,
        config.n_routed_experts,
        config.n_activated_experts,
    )
    scores, xq = _gate(moe, x, config)
    rot_h = plan.rotate_h
    limit = _const((config.swiglu_limit,))
    rps = plan.routed_rows
    threads = 32 * 32 // rps
    row_blocks, slots = inter // 32, nb * topk
    grid_x, grid_y = (slots, row_blocks) if rps == 2 else (row_blocks, slots)
    hq, idx, w, *hb = up_r(
        inputs=[
            scores,
            moe.gate.bias,
            _const((config.route_scale,)),
            limit,
            xq,
            *up_inputs,
        ]
        + ([_apply_rot(plan.rot_x, x)] if plan.rot_x is not None else []),
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("DIM", dim),
            ("INTER", inter),
            ("RPS", rps),
        ],
        grid=(grid_x * threads, grid_y, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(nb * topk * inter,), (nb * topk,), (nb * topk,)]
        + [(nb * topk * inter,)] * rot_h,
        output_dtypes=[mx.bfloat16, mx.int32, mx.float32] + [mx.bfloat16] * rot_h,
    )
    hqs = up_s(
        inputs=[limit, xq, *shared_up],
        template=[("DIM", dim), ("INTER", inter), ("NB", nb)],
        grid=(inter // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb * inter,)],
        output_dtypes=[mx.bfloat16],
    )[0]
    partial = down_r(
        inputs=[hq, idx, *routed_inputs]
        + [_apply_rot(plan.rot_h, h.reshape(nb * topk, inter)) for h in hb],
        template=[("TOPK", topk), ("DIM", dim), ("INTER", inter)],
        grid=(nb * topk * 32, dim // 4, 1),
        threadgroup=(topk * 32, 1, 1),
        output_shapes=[(nb * dim,)],
        output_dtypes=[mx.float32],
    )[0]
    shared = down_s(
        inputs=[hqs, *shared_inputs],
        template=[("DIM", dim), ("INTER", inter), ("NB", nb)],
        grid=(dim // 8 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(nb * dim,)],
        output_dtypes=[mx.bfloat16],
    )[0]
    out = (shared + partial).astype(mx.bfloat16)
    return out.reshape(nb, dim), idx.reshape(nb, topk), w.reshape(nb, topk)


@cache
def _const(values):
    """Materialized scalar constant (cached; no per-step array construction)."""
    a = mx.array(list(values), mx.float32)
    mx.eval(a)
    return a


def supported(moe, x, config):
    return (
        x.size == config.dim
        and x.dtype == mx.bfloat16
        and getattr(config, "score_func", "sqrtsoftplus") == "sqrtsoftplus"
        and config.n_activated_experts <= 31
        and config.dim % 256 == 0
        and config.moe_inter_dim % 32 == 0
        and _plan(moe, config) is not None
    )


def fused_decode_moe(moe, x, config):
    """x: [1, 1, dim] bf16 (ffn_norm output). Returns ([1, 1, dim] bf16, idx, weights)."""
    plan = _plan(moe, config)
    (up_k, up_inputs), (down_k, down_inputs) = plan.single
    dim, inter, ne, topk = (
        config.dim,
        config.moe_inter_dim,
        config.n_routed_experts,
        config.n_activated_experts,
    )
    scores, xq = _gate(moe, x.reshape(1, -1), config)
    rot_h = plan.rotate_h
    rps = plan.single_rows
    threads = 1024 // rps
    hq, idx, w, *hb = up_k(
        inputs=[
            scores,
            moe.gate.bias,
            _const((config.route_scale,)),
            _const((config.swiglu_limit,)),
            xq,
            *up_inputs,
        ]
        + (
            [_apply_rot(plan.rot_x, x.reshape(1, -1))] if plan.rot_x is not None else []
        ),
        template=[
            ("NE", ne),
            ("TOPK", topk),
            ("DIM", dim),
            ("INTER", inter),
            ("RPS", rps),
        ],
        grid=(inter // 32 * threads, topk + 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[((topk + 1) * inter,), (topk,), (topk,)]
        + [(topk * inter,)] * rot_h,
        output_dtypes=[mx.bfloat16, mx.int32, mx.float32] + [mx.bfloat16] * rot_h,
    )
    out = down_k(
        inputs=[hq, idx, *down_inputs]
        + [_apply_rot(plan.rot_h, h.reshape(topk, inter)) for h in hb],
        template=[("TOPK", topk), ("DIM", dim), ("INTER", inter)],
        grid=(dim // 2 * (topk + 1) * 32, 1, 1),
        threadgroup=((topk + 1) * 32, 1, 1),
        output_shapes=[(dim,)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out.reshape(x.shape), idx, w
