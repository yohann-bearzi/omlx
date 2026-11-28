# SPDX-License-Identifier: Apache-2.0
"""Frozen oracle tests for DeepSeek V4.1 decode kernels (P1.5a).

Asserts byte-for-byte verbatim equality between ``tests/oracles/deepseek_v41_decode.py``
and the live ``decode_moe``, ``decode_layer``, and ``gemv`` weight-reading Metal sources
while both exist, and compares live vs frozen outputs bit-for-bit across MXFP8, MXFP4,
affine (2/3/4/6/8b), and B=1..8 (single-vector, NB rows, and NB MMA paths).
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.deepseek_v41 import decode_fused as live_fused
from omlx.patches.deepseek_v41 import decode_layer as live_layer
from omlx.patches.deepseek_v41 import decode_moe as live_moe
from omlx.patches.deepseek_v41 import gemv as live_gemv
from omlx.patches.deepseek_v41 import language
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection,
    quantize_activation,
)
from tests.oracles import deepseek_v41_decode as oracle

_GPU = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

_MOE_SOURCES = (
    ("MOE_HEADER", "_HEADER"),
    ("MOE_GATE", "_GATE"),
    ("MOE_UP", "_UP"),
    ("MOE_DOWN", "_DOWN"),
    ("MOE_UP_NB", "_UP_NB"),
    ("MOE_UP_NB_MMA", "_UP_NB_MMA"),
    ("MOE_DOWN_R_NB", "_DOWN_R_NB"),
    ("MOE_DOWN_S_NB", "_DOWN_S_NB"),
    ("MOE_DOWN_S_NB_MMA", "_DOWN_S_NB_MMA"),
)

_LAYER_SOURCES = (
    ("LAYER_HEADER", "_HEADER"),
    ("LAYER_GEMV_FP8", "_GEMV_FP8"),
    ("LAYER_WQB_ROPE", "_WQB_ROPE"),
    ("LAYER_WOA", "_WOA"),
    ("LAYER_GEMV_FP8_NB", "_GEMV_FP8_NB"),
    ("LAYER_WQB_ROPE_NB", "_WQB_ROPE_NB"),
    ("LAYER_WOA_NB", "_WOA_NB"),
    ("LAYER_GEMV_FP8_MMA", "_GEMV_FP8_MMA"),
    ("LAYER_WQB_ROPE_MMA", "_WQB_ROPE_MMA"),
    ("LAYER_WOA_MMA", "_WOA_MMA"),
)

_GEMV_SOURCES = (
    ("GEMV_HEADER", "_HEADER"),
    ("GEMV_ONE_ROW_SOURCE", "_ONE_ROW_SOURCE"),
    ("GEMV_ONE_ROW_EACH_SOURCE", "_ONE_ROW_EACH_SOURCE"),
    ("GEMV_ROWS_SOURCE", "_ROWS_SOURCE"),
)


def _same(a: mx.array, b: mx.array) -> bool:
    """Bit-for-bit equality (distinguishes -0.0 from +0.0)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return mx.array_equal(mx.view(a, mx.uint8), mx.view(b, mx.uint8)).item()


def test_oracle_metal_sources_match_live_verbatim():
    for oracle_name, live_name in _MOE_SOURCES:
        assert getattr(oracle, oracle_name) == getattr(
            live_moe, live_name
        ), f"decode_moe.{live_name}"
    for oracle_name, live_name in _LAYER_SOURCES:
        assert getattr(oracle, oracle_name) == getattr(
            live_layer, live_name
        ), f"decode_layer.{live_name}"
    for oracle_name, live_name in _GEMV_SOURCES:
        assert getattr(oracle, oracle_name) == getattr(
            live_gemv, live_name
        ), f"gemv.{live_name}"

    assert oracle.MMA_MIN_BATCH == live_moe.MMA_MIN_BATCH
    assert oracle.MXFP8 == live_moe.MXFP8
    assert oracle.MXFP4 == live_moe.MXFP4
    assert oracle.MOE_ROLES == live_moe._ROLES

    # Format macro expansion and tags match verbatim across every supported format.
    role_sets = [
        (
            ("R1", oracle.MXFP4),
            ("R3", oracle.MXFP4),
            ("R2", oracle.MXFP4),
            ("S1", oracle.MXFP8),
            ("S3", oracle.MXFP8),
            ("S2", oracle.MXFP8),
        ),
        *(
            (
                ("R1", ("affine", bits, gs)),
                ("R3", ("affine", bits, gs)),
                ("R2", ("affine", bits, gs)),
                ("S1", ("affine", bits, gs)),
                ("S3", ("affine", bits, gs)),
                ("S2", ("affine", bits, gs)),
            )
            for bits in (2, 3, 4, 5, 6, 8)
            for gs in (32, 64, 128)
        ),
        (
            ("R1", ("oqh", 3, 0)),
            ("R3", ("oqh", 3, 0)),
            ("R2", ("oqh", 4, 0)),
            ("S1", oracle.MXFP8),
            ("S3", oracle.MXFP8),
            ("S2", oracle.MXFP8),
        ),
    ]
    for roles in role_sets:
        assert oracle.format_macros(roles) == live_moe.format_macros(roles)
        fmts = tuple(f for _, f in roles)
        assert oracle.format_tag(fmts) == live_moe.format_tag(fmts)

    # Oracle kernel caches are isolated from live module caches.
    assert oracle._gate_kernel is not live_moe._gate_kernel
    assert oracle._moe_kernels is not live_moe._kernels
    assert oracle._moe_kernels_nb is not live_moe._kernels_nb
    assert oracle.layer_kernel is not live_layer.kernel
    assert oracle._gemv_kernel is not live_gemv._kernel


def _quantized_proj(
    shape: tuple[int, ...],
    mode: str,
    bits: int,
    group_size: int,
    seed: int,
) -> QuantizedProjection:
    rng = np.random.default_rng(seed)
    w = mx.array(rng.normal(0.0, 0.04, shape).astype(np.float32)).astype(mx.bfloat16)
    if mode == "affine":
        packed, scales, biases = mx.quantize(
            w, group_size=group_size, bits=bits, mode="affine"
        )
        proj = QuantizedProjection(
            packed, scales, bits, "affine", biases=biases, group_size=group_size
        )
    else:
        packed, scales = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)[:2]
        proj = QuantizedProjection(packed, scales, bits, mode, group_size=group_size)
    mx.eval(proj.parameters())
    return proj


def _make_moe(
    *,
    routed_mode: str,
    routed_bits: int,
    routed_gs: int,
    shared_mode: str,
    shared_bits: int,
    shared_gs: int,
    dim: int = 512,
    inter: int = 256,
    n_experts: int = 8,
    topk: int = 2,
    seed: int = 101,
):
    cfg = ModelConfig(
        dim=dim,
        moe_inter_dim=inter,
        n_layers=1,
        n_routed_experts=n_experts,
        n_activated_experts=topk,
    )
    moe = language.MoE(cfg)
    rng = np.random.default_rng(seed)
    moe.gate.weight = mx.array(
        rng.normal(0.0, 0.05, (n_experts, dim)).astype(np.float32)
    ).astype(mx.bfloat16)
    moe.gate.bias = mx.array(rng.normal(0.0, 0.02, (n_experts,)).astype(np.float32))
    for i, (part, shape) in enumerate(
        (
            ("w1", (n_experts, inter, dim)),
            ("w3", (n_experts, inter, dim)),
            ("w2", (n_experts, dim, inter)),
        )
    ):
        setattr(
            moe.experts,
            part,
            _quantized_proj(shape, routed_mode, routed_bits, routed_gs, seed + 10 + i),
        )
    for i, (part, shape) in enumerate(
        (("w1", (inter, dim)), ("w3", (inter, dim)), ("w2", (dim, inter)))
    ):
        setattr(
            moe.shared_experts,
            part,
            _quantized_proj(shape, shared_mode, shared_bits, shared_gs, seed + 20 + i),
        )
    mx.eval(moe.parameters())
    return moe, cfg


def _act_quant_f32(rows: int, k: int, seed: int) -> mx.array:
    rng = np.random.default_rng(seed)
    x = mx.array(rng.normal(0.0, 0.7, (rows, k)).astype(np.float32)).astype(mx.bfloat16)
    if rows > 1:
        x = mx.concatenate([x[:1], mx.zeros_like(x[1:2]), x[2:]], axis=0)
    xq = quantize_activation(x).astype(mx.float32)
    mx.eval(xq)
    return xq


@_GPU
@pytest.mark.parametrize("inter", [256, 384])
def test_decode_moe_mxfp_matches_oracle(inter):
    """MXFP4 routed + MXFP8 shared MoE across B=1..8 (single, NB rows, and NB MMA)."""
    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
        dim=512,
        inter=inter,
        seed=200 + inter,
    )
    rng = np.random.default_rng(300 + inter)
    x1 = mx.array(rng.normal(0.0, 0.5, (1, 1, cfg.dim)).astype(np.float32)).astype(
        mx.bfloat16
    )
    assert live_moe.supported(moe, x1, cfg)
    assert oracle.supported(moe, x1, cfg)

    got1 = live_moe.fused_decode_moe(moe, x1, cfg)
    ref1 = oracle.fused_decode_moe(moe, x1, cfg)
    for g, r in zip(got1, ref1):
        assert _same(g, r)

    for b in range(1, 9):
        xb = mx.array(rng.normal(0.0, 0.5, (b, cfg.dim)).astype(np.float32)).astype(
            mx.bfloat16
        )
        for mma in (False, True):
            got = live_moe.fused_decode_moe_nb(moe, xb, cfg, mma=mma)
            ref = oracle.fused_decode_moe_nb(moe, xb, cfg, mma=mma)
            for g, r in zip(got, ref):
                assert _same(g, r), f"inter={inter} B={b} mma={mma}"


@_GPU
@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_decode_moe_affine_matches_oracle(bits):
    """Affine 2/3/4/6/8b routed + shared MoE across B=1..8 (single, NB rows, NB MMA)."""
    moe, cfg = _make_moe(
        routed_mode="affine",
        routed_bits=bits,
        routed_gs=64,
        shared_mode="affine",
        shared_bits=bits,
        shared_gs=64,
        dim=512,
        inter=256,
        seed=400 + bits,
    )
    rng = np.random.default_rng(500 + bits)
    x1 = mx.array(rng.normal(0.0, 0.5, (1, 1, cfg.dim)).astype(np.float32)).astype(
        mx.bfloat16
    )
    assert live_moe.supported(moe, x1, cfg)
    assert oracle.supported(moe, x1, cfg)

    for g, r in zip(
        live_moe.fused_decode_moe(moe, x1, cfg),
        oracle.fused_decode_moe(moe, x1, cfg),
    ):
        assert _same(g, r)

    for b in (1, 2, 4, 6, 8):
        xb = mx.array(rng.normal(0.0, 0.5, (b, cfg.dim)).astype(np.float32)).astype(
            mx.bfloat16
        )
        for mma in (False, True):
            got = live_moe.fused_decode_moe_nb(moe, xb, cfg, mma=mma)
            ref = oracle.fused_decode_moe_nb(moe, xb, cfg, mma=mma)
            for g, r in zip(got, ref):
                assert _same(g, r), f"affine bits={bits} B={b} mma={mma}"


@_GPU
def test_decode_layer_gemv_fp8_mxfp8_matches_oracle():
    """MXFP8 single/paired gemv_fp8 and gemv_fp8_nb (rows & MMA) across B=1..8."""
    a = _quantized_proj((256, 512), "mxfp8", 8, 32, seed=601)
    b_proj = _quantized_proj((128, 512), "mxfp8", 8, 32, seed=602)

    x1 = _act_quant_f32(1, 512, seed=610).reshape(-1)
    for second in (None, b_proj):
        ga, gb = live_fused.gemv_fp8(x1, a, second)
        ra, rb = oracle.gemv_fp8(x1, a, second)
        assert _same(ga, ra)
        assert (gb is None and rb is None) or _same(gb, rb)

    for batch in range(1, 9):
        xb = _act_quant_f32(batch, 512, seed=620 + batch)
        for mma in (False, True):
            for second in (None, b_proj):
                ga, gb = live_fused.gemv_fp8_nb(xb, a, second, mma=mma)
                ra, rb = oracle.gemv_fp8_nb(xb, a, second, mma=mma)
                assert _same(ga, ra), f"mxfp8 B={batch} mma={mma}"
                assert (gb is None and rb is None) or _same(gb, rb)


@_GPU
@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_decode_layer_gemv_fp8_affine_matches_oracle(bits):
    """Affine 2/3/4/6/8b single/paired gemv_fp8 (rows & tiles) and gemv_fp8_nb."""
    a = _quantized_proj((256, 512), "affine", bits, 64, seed=700 + bits)
    b_proj = _quantized_proj((128, 512), "affine", bits, 64, seed=750 + bits)

    x1 = _act_quant_f32(1, 512, seed=760 + bits).reshape(-1)
    for tiles in (False, True):
        for second in (None, b_proj):
            ga, gb = live_fused.gemv_fp8(x1, a, second, tiles=tiles)
            ra, rb = oracle.gemv_fp8(x1, a, second, tiles=tiles)
            assert _same(ga, ra)
            assert (gb is None and rb is None) or _same(gb, rb)

    for batch in (1, 2, 4, 6, 8):
        xb = _act_quant_f32(batch, 512, seed=780 + bits * 10 + batch)
        for second in (None, b_proj):
            ga, gb = live_fused.gemv_fp8_nb(xb, a, second)
            ra, rb = oracle.gemv_fp8_nb(xb, a, second)
            assert _same(ga, ra), f"affine bits={bits} B={batch}"
            assert (gb is None and rb is None) or _same(gb, rb)


@_GPU
@pytest.mark.parametrize(
    "mode,bits,gs",
    [
        ("mxfp8", 8, 32),
        ("affine", 2, 64),
        ("affine", 3, 64),
        ("affine", 4, 64),
        ("affine", 6, 64),
        ("affine", 8, 64),
    ],
)
def test_decode_layer_wqb_rope_matches_oracle(mode, bits, gs):
    """wqb_rope and wqb_rope_nb (rows & MMA) across MXFP8 and affine 2/3/4/6/8b."""
    cfg = SimpleNamespace(n_heads=4, head_dim=128, q_lora_rank=256, rope_head_dim=32)
    nq = cfg.n_heads * cfg.head_dim
    wq_b = _quantized_proj((nq, cfg.q_lora_rank), mode, bits, gs, seed=800 + bits)
    att = SimpleNamespace(wq_b=wq_b)

    rng = np.random.default_rng(850 + bits)
    x1 = _act_quant_f32(1, cfg.q_lora_rank, seed=860 + bits).reshape(-1)
    cos1 = mx.array(rng.normal(0.0, 1.0, (cfg.rope_head_dim // 2,)).astype(np.float32))
    sin1 = mx.array(rng.normal(0.0, 1.0, (cfg.rope_head_dim // 2,)).astype(np.float32))
    for tiles in (False, True):
        assert _same(
            live_fused.wqb_rope(att, x1, cos1, sin1, cfg, tiles=tiles),
            oracle.wqb_rope(att, x1, cos1, sin1, cfg, tiles=tiles),
        )

    batches = range(1, 9) if mode == "mxfp8" else (1, 2, 4, 6, 8)
    for batch in batches:
        xb = _act_quant_f32(batch, cfg.q_lora_rank, seed=870 + bits * 10 + batch)
        cos = mx.array(
            rng.normal(0.0, 1.0, (batch, cfg.rope_head_dim // 2)).astype(np.float32)
        )
        sin = mx.array(
            rng.normal(0.0, 1.0, (batch, cfg.rope_head_dim // 2)).astype(np.float32)
        )
        for mma in (False, True):
            assert _same(
                live_fused.wqb_rope_nb(att, xb, cos, sin, cfg, mma),
                oracle.wqb_rope_nb(att, xb, cos, sin, cfg, mma),
            ), f"{mode} bits={bits} B={batch} mma={mma}"


@_GPU
def test_decode_layer_woa_matches_oracle():
    """wo_a grouped MXFP8 GEMV + act_quant across B=1..8 (single, NB rows, NB MMA)."""
    cfg = SimpleNamespace(n_heads=8, head_dim=128, o_groups=2, o_lora_rank=128)
    k = cfg.n_heads * cfg.head_dim // cfg.o_groups
    rows = cfg.o_groups * cfg.o_lora_rank
    rng = np.random.default_rng(901)
    raw = mx.array(rng.normal(0.0, 0.05, (rows, k)).astype(np.float32)).astype(
        mx.bfloat16
    )
    q, s = mx.quantize(raw, group_size=32, bits=8, mode="mxfp8")[:2]
    exact_bf16 = mx.dequantize(
        q, s, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16
    )
    mx.eval(exact_bf16)
    att = SimpleNamespace(wo_a=SimpleNamespace(weight=exact_bf16))

    oq1 = _act_quant_f32(1, cfg.n_heads * cfg.head_dim, seed=910).reshape(-1)
    for tiles in (False, True):
        assert _same(
            live_fused.woa(att, oq1, cfg, tiles=tiles),
            oracle.woa(att, oq1, cfg, tiles=tiles),
        )

    for batch in range(1, 9):
        oqb = _act_quant_f32(batch, cfg.n_heads * cfg.head_dim, seed=920 + batch)
        for mma in (False, True):
            assert _same(
                live_fused.woa_nb(att, oqb, cfg, mma),
                oracle.woa_nb(att, oqb, cfg, mma),
            ), f"woa B={batch} mma={mma}"


@_GPU
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gemv_mxfp8_matches_oracle(dtype):
    """gemv.mxfp8_gemv (rows=1,4,5 + None on 2,3) and mxfp8_gemv_each (B=1..8)."""
    k, n = 4096, 512
    rng = np.random.default_rng(1001 if dtype == mx.bfloat16 else 1002)
    w = mx.array(rng.normal(0.0, 0.03, (n, k)).astype(np.float32)).astype(mx.bfloat16)
    weight, scales = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    mx.eval(weight, scales)

    for rows in (1, 4, 5):
        x = mx.array(rng.normal(0.0, 0.5, (rows, k)).astype(np.float32)).astype(dtype)
        mx.eval(x)
        got = live_gemv.mxfp8_gemv(x, weight, scales)
        ref = oracle.mxfp8_gemv(x, weight, scales)
        assert got is not None and ref is not None
        assert _same(got, ref), f"mxfp8_gemv rows={rows} dtype={dtype}"

    for rows in (2, 3):
        x = mx.zeros((rows, k), dtype=dtype)
        assert live_gemv.mxfp8_gemv(x, weight, scales) is None
        assert oracle.mxfp8_gemv(x, weight, scales) is None

    for rows in range(1, 9):
        x = mx.array(rng.normal(0.0, 0.5, (rows, k)).astype(np.float32)).astype(dtype)
        mx.eval(x)
        got = live_gemv.mxfp8_gemv_each(x, weight, scales)
        ref = oracle.mxfp8_gemv_each(x, weight, scales)
        assert got is not None and ref is not None
        assert _same(got, ref), f"mxfp8_gemv_each rows={rows} dtype={dtype}"
