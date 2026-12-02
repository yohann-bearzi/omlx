# SPDX-License-Identifier: Apache-2.0
"""Frozen oracle tests for DeepSeek V4.1 decode kernels (P1.5a).

Asserts byte-for-byte verbatim equality between ``tests/oracles/deepseek_v41_decode.py``
and the remaining legacy Metal sources. Compares live and frozen outputs across B=1..8
for the row and MMA kernels, including a pre-rounding float64 reference for reordered
affine down projections.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx import formats
from omlx.formats import QuantFormat, debug, testing, tile_gather, transforms, tuning
from omlx.formats.kernels import Matrices
from omlx.formats.linear import FormatLinear
from omlx.formats.mxfp import MXFP4, MXFP8
from omlx.patches.deepseek_v41 import decode_fused as live_fused
from omlx.patches.deepseek_v41 import decode_layer as live_layer
from omlx.patches.deepseek_v41 import decode_moe as live_moe
from omlx.patches.deepseek_v41 import engram, language
from omlx.patches.deepseek_v41 import gemv as live_gemv
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection,
    V41FormatLinear,
    V41FormatSwitchLinear,
    quantize_activation,
)
from tests.oracles import deepseek_v41_decode as oracle

_GPU = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


def _same(a: mx.array, b: mx.array) -> bool:
    """Bit-for-bit equality (distinguishes -0.0 from +0.0)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return mx.array_equal(mx.view(a, mx.uint8), mx.view(b, mx.uint8)).item()


def test_oracle_metal_sources_match_live_verbatim():
    assert live_moe._GATE == oracle.MOE_GATE
    assert live_moe._TOPK_HEADER in oracle.MOE_HEADER
    assert (
        live_moe._ACT_HEADER.replace(
            "bfloat16_t act_quant_value", "float act_quant_value"
        ).replace("return bfloat16_t(bfloat16_t(", "return float(bfloat16_t(")
        in oracle.MOE_HEADER
    )
    assert live_layer._HEADER == live_moe._ACT_HEADER + oracle.LAYER_HEADER_EXTRA
    assert oracle.MMA_MIN_BATCH == live_moe.MMA_MIN_BATCH
    assert oracle.MOE_ROLES == live_moe._ROLES

    # Oracle kernel caches are isolated from live module caches.
    assert oracle._gate_kernel is not live_moe._gate_kernel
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
@pytest.mark.parametrize("inter,routed_bits", [(256, 4), (384, 4), (256, 8)])
def test_decode_moe_mxfp_matches_oracle(inter, routed_bits):
    """MXFP4 or MXFP8 routed and MXFP8 shared, with single, NB rows, and MMA."""
    moe, cfg = _make_moe(
        routed_mode=f"mxfp{routed_bits}",
        routed_bits=routed_bits,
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


def _assert_shared_down_rounding(moe, x, cfg, got, ref, monkeypatch):
    factory = oracle._moe_kernels_nb
    captured = {}

    def kernels(mma, formats):
        up, down_r, down_s = factory(mma, formats)

        def shared(**launch):
            captured["x"], captured["partial"] = launch["inputs"][:2]
            return down_s(**launch)

        return up, down_r, shared

    with monkeypatch.context() as patch:
        patch.setattr(oracle, "_moe_kernels_nb", kernels)
        oracle.fused_decode_moe_nb(moe, x, cfg, mma=True)

    proj = moe.shared_experts.w2
    nb, n = x.shape
    k = cfg.moe_inter_dim
    face = formats.get("affine").tile(proj, k, n)
    matrices = Matrices()
    weight, scale, bias = names = matrices.add("S2", face)
    header = oracle.format_macros([("S2", ("affine", proj.bits, proj.group_size))])
    kernel = mx.fast.metal_kernel(
        name="v41_test_shared_down_fp32",
        input_names=[*names, "h"],
        output_names=["old_dot", "new_dot"],
        header=header + oracle.MOE_HEADER + matrices.header + live_moe.tile_header(),
        source="using T = bfloat16_t;\n" + matrices.declarations + f"""
            threadgroup float red[128], tile[64];
            const uint i = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
            const uint ks = simdgroup_index_in_threadgroup, row = threadgroup_position_in_grid.x * 8;
            S2_MMA8(K, 2, NB, {weight}, {scale}, {bias}, row, h, K, lane, ks, red, tile);
            if (i < 8 * NB) old_dot[(i/8)*N + row + i%8] = tile[(i%8)*8 + i/8];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            v41_tile<K, NB>(S2, row, h, lane, ks, red, tile, tile);
            if (i < 8 * NB) new_dot[(i/8)*N + row + i%8] = tile[(i%8)*8 + i/8];
        """,
    )
    h = captured["x"].reshape(nb, k)
    old, new = kernel(
        inputs=[proj[name] for name in (formats.tensor_names(proj)[0], *face.tensors)]
        + [h.astype(mx.bfloat16)],
        template=[("K", k), ("N", n), ("NB", nb)],
        grid=(n // 8 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(nb, n)] * 2,
        output_dtypes=[mx.float32] * 2,
    )
    w = mx.dequantize(
        proj.weight,
        proj.scales.astype(mx.float32),
        proj.biases.astype(mx.float32),
        bits=proj.bits,
        group_size=proj.group_size,
        dtype=mx.float32,
    )
    exact = (
        np.asarray(h).astype(np.float64) @ np.asarray(w).astype(np.float64).T
    ).astype(np.float32)
    denom = np.linalg.norm(exact)
    assert np.isfinite(np.asarray(new)).all()
    assert np.linalg.norm(np.asarray(new) - exact) / denom <= (
        1.05 * np.linalg.norm(np.asarray(old) - exact) / denom + 1e-6
    )
    partial = captured["partial"].reshape(nb, n)
    for dot, out in ((old, ref), (new, got)):
        assert _same(
            (partial + dot.astype(mx.bfloat16).astype(mx.float32)).astype(mx.bfloat16),
            out,
        )


@_GPU
@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_decode_moe_affine_matches_oracle(bits, monkeypatch):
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

    for b in range(1, 9):
        xb = mx.array(rng.normal(0.0, 0.5, (b, cfg.dim)).astype(np.float32)).astype(
            mx.bfloat16
        )
        for mma in (False, True):
            got = live_moe.fused_decode_moe_nb(moe, xb, cfg, mma=mma)
            ref = oracle.fused_decode_moe_nb(moe, xb, cfg, mma=mma)
            for g, r in zip(got[1:], ref[1:]):
                assert _same(g, r), (bits, b, mma)
            if mma and not _same(got[0], ref[0]):
                _assert_shared_down_rounding(moe, xb, cfg, got[0], ref[0], monkeypatch)
            else:
                assert _same(got[0], ref[0]), (bits, b, mma)


@_GPU
@pytest.mark.parametrize(
    "projection,bias", [(FormatLinear, False), (V41FormatLinear, True)]
)
def test_decode_moe_declines_different_expert_math(projection, bias):
    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
    )
    original = moe.shared_experts.w1
    with testing.verified("deepseek_v41"):
        moe.shared_experts.w1 = projection(
            MXFP8,
            8,
            32,
            cfg.dim,
            {"weight": original.weight, "scales": original.scales},
            bias=mx.ones((cfg.moe_inter_dim,), mx.bfloat16) if bias else None,
        )
    assert not live_moe.supported(moe, mx.ones((1, 1, cfg.dim), mx.bfloat16), cfg)


@_GPU
def test_decode_moe_mixed_matches_oracle():
    moe, cfg = _make_moe(
        routed_mode="affine",
        routed_bits=3,
        routed_gs=64,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
    )
    for b in range(1, 9):
        x = _act_quant_f32(b, cfg.dim, 2000 + b).astype(mx.bfloat16)
        for mma in (False, True):
            for got, ref in zip(
                live_moe.fused_decode_moe_nb(moe, x, cfg, mma=mma),
                oracle.fused_decode_moe_nb(moe, x, cfg, mma=mma),
            ):
                assert _same(got, ref), (b, mma)
        if b == 1:
            for got, ref in zip(
                live_moe.fused_decode_moe(moe, x[:, None], cfg),
                oracle.fused_decode_moe(moe, x[:, None], cfg),
            ):
                assert _same(got, ref)


@_GPU
def test_decode_moe_concurrent_first_call_binds_once(monkeypatch):
    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
    )
    counts = {"dot": 0, "tile": 0}

    def count(fn):
        def wrapped(*args):
            counts[fn.__name__] += 1
            return fn(*args)

        return wrapped

    for name in counts:
        monkeypatch.setattr(formats, name, count(getattr(formats, name)))
    start = Barrier(2)
    inputs = [_act_quant_f32(b, cfg.dim, 313 + b).astype(mx.bfloat16) for b in (1, 4)]
    refs = [
        oracle.fused_decode_moe(moe, inputs[0][:, None], cfg),
        oracle.fused_decode_moe_nb(moe, inputs[1], cfg, mma=True),
    ]
    mx.eval(inputs, refs)

    def run(worker):
        with mx.stream(mx.new_thread_local_stream(mx.gpu)):
            start.wait()
            for _ in range(100):
                if worker:
                    got = live_moe.fused_decode_moe_nb(moe, inputs[1], cfg, mma=True)
                else:
                    got = live_moe.fused_decode_moe(moe, inputs[0][:, None], cfg)
                assert all(_same(g, r) for g, r in zip(got, refs[worker]))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(2)))
    assert counts == {"dot": 6, "tile": 3}


class _ToyMoEFormat(QuantFormat):
    mode = "v41_moe_toy"
    codes_name = "packed"
    tensors = ("gain",)
    contract = 1

    def layout(self, k, n, bits, group_size):
        layout = MXFP4.layout(k, n, bits, group_size)
        return {"packed": layout["weight"], "gain": layout["scales"]}

    def decode(self, tensors, bits, group_size):
        return MXFP4.decode(
            {"weight": tensors["packed"], "scales": tensors["gain"]}, bits, group_size
        )

    def dot(self, layer, k, n):
        stock = QuantizedProjection(layer.packed, layer.gain, 4, "mxfp4")
        return replace(MXFP4.dot(stock, k, n), tensors=self.tensors)

    def tile(self, layer, k, n):
        stock = QuantizedProjection(layer.packed, layer.gain, 4, "mxfp4")
        return replace(MXFP4.tile(stock, k, n), tensors=self.tensors)


@_GPU
@pytest.mark.parametrize("plugin", [False, True], ids=["toy", "oqel"])
def test_moe_format_projections(plugin):
    fmt = pytest.importorskip("omlx_oqel.format").FORMAT if plugin else _ToyMoEFormat()
    cfg = ModelConfig(
        dim=512,
        moe_inter_dim=256,
        n_layers=1,
        n_routed_experts=8,
        n_activated_experts=2,
        swiglu_limit=10.0,
    )
    moe = language.MoE(cfg)
    rng = np.random.default_rng(970)
    moe.gate.weight = mx.array(rng.normal(0, 0.125, (8, 512))).astype(mx.bfloat16)
    moe.gate.bias = mx.zeros((8,), mx.float32)
    with testing.verified("deepseek_v41"):
        for expert, cls, stack in (
            (moe.experts, V41FormatSwitchLinear, (8,)),
            (moe.shared_experts, V41FormatLinear, ()),
        ):
            for role, k, n in (("w1", 512, 256), ("w3", 512, 256), ("w2", 256, 512)):
                bits = 3 if plugin else 4
                tensors = {}
                for name, (dims, dtype) in fmt.layout(k, n, bits, 32).items():
                    shape = (*stack, *dims)
                    if dtype == mx.uint32:
                        data = rng.integers(0, 2**32, shape, dtype=np.uint32)
                    elif name == "gain":
                        data = rng.integers(119, 123, shape)
                    else:
                        data = rng.integers(32, 128, shape)
                    tensors[name] = mx.array(data).astype(dtype)
                setattr(expert, role, cls(fmt, bits, 32, k, tensors))
    x = mx.array(rng.integers(-8, 9, (8, 1, 512))).astype(mx.bfloat16)
    assert live_moe.supported(moe, x[:1], cfg)
    for b in (1, 2, 4, 8):
        ref = moe(x[:b], None).reshape(b, -1)
        assert mx.isfinite(ref).all().item() and mx.max(mx.abs(ref)).item() > 0
        for mma in (False, True):
            got, _, _ = live_moe.fused_decode_moe_nb(moe, x[:b, 0], cfg, mma=mma)
            assert _same(got, ref), (b, mma)
        if b == 1:
            got, _, _ = live_moe.fused_decode_moe(moe, x[:1], cfg)
            assert _same(got.reshape(1, -1), ref)


class _DotOnlyMoEFormat(_ToyMoEFormat):
    mode = "v41_moe_dot_only"

    def tile(self, layer, k, n):
        return None


@_GPU
def test_moe_batched_shared_pair_mixed_and_wide_tile():
    """Verify NB=2 pair/mixed-face shared rows, dot-only NB=8 rolled fallback, and NB=10 CT=2 tile."""
    # 1. Mixed S1 != S3 at NB=2 (takes the non-pair branch of _UP_NB) and NB=10 (CT=2) for MXFP8.
    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
        seed=981,
    )
    x10 = _act_quant_f32(10, cfg.dim, 982).astype(mx.bfloat16)
    got10 = live_moe.fused_decode_moe_nb(moe, x10, cfg, mma=True)
    ref10 = oracle.fused_decode_moe_nb(moe, x10, cfg, mma=True)
    for g, r in zip(got10, ref10):
        assert _same(g, r)

    moe.shared_experts.w1 = _quantized_proj(
        (cfg.moe_inter_dim, cfg.dim), "affine", 4, 64, seed=983
    )
    x2 = x10[:2]
    got2 = live_moe.fused_decode_moe_nb(moe, x2, cfg, mma=False)
    ref2 = oracle.fused_decode_moe_nb(moe, x2, cfg, mma=False)
    for g, r in zip(got2, ref2):
        assert _same(g, r)

    # 2. Dot-only format (no Tile face): NB=2 uses unrolled/pair, NB=8 falls back to rolled rows.
    fmt = _DotOnlyMoEFormat()
    dot_moe = language.MoE(cfg)
    dot_moe.gate.weight = moe.gate.weight
    dot_moe.gate.bias = moe.gate.bias
    rng = np.random.default_rng(984)
    with testing.verified("deepseek_v41"):
        for expert, cls, stack in (
            (dot_moe.experts, V41FormatSwitchLinear, (cfg.n_routed_experts,)),
            (dot_moe.shared_experts, V41FormatLinear, ()),
        ):
            for role, k, n in (
                ("w1", cfg.dim, cfg.moe_inter_dim),
                ("w3", cfg.dim, cfg.moe_inter_dim),
                ("w2", cfg.moe_inter_dim, cfg.dim),
            ):
                tensors = {
                    name: mx.array(
                        rng.integers(0, 2**32, (*stack, *dims), dtype=np.uint32)
                        if dtype == mx.uint32
                        else rng.integers(119, 123, (*stack, *dims))
                    ).astype(dtype)
                    for name, (dims, dtype) in fmt.layout(k, n, 4, 32).items()
                }
                setattr(expert, role, cls(fmt, 4, 32, k, tensors))
    assert live_moe.supported(dot_moe, x10[:1, None], cfg)
    for b in (2, 8):
        ref = dot_moe(x10[:b, None], None).reshape(b, -1)
        got, _, _ = live_moe.fused_decode_moe_nb(dot_moe, x10[:b], cfg, mma=True)
        assert _same(got, ref), b


@_GPU
def test_decode_layer_gemv_fp8_mxfp8_matches_oracle():
    """MXFP8 single/paired gemv_fp8 and gemv_fp8_nb (rows & MMA) across B=1..8."""
    a = _quantized_proj((256, 512), "mxfp8", 8, 32, seed=601)
    b_proj = _quantized_proj((128, 512), "mxfp8", 8, 32, seed=602)

    x1 = _act_quant_f32(1, 512, seed=610).reshape(-1)
    for second in (None, b_proj):
        ga, gb = live_fused.gemv_fp8(x1, live_fused._pair_plan(a, second))
        ra, rb = oracle.gemv_fp8(x1, a, second)
        assert _same(ga, ra)
        assert (gb is None and rb is None) or _same(gb, rb)

    for batch in range(1, 9):
        xb = _act_quant_f32(batch, 512, seed=620 + batch)
        for mma in (False, True):
            for second in (None, b_proj):
                ga, gb = live_fused.gemv_fp8_nb(
                    xb, live_fused._pair_plan(a, second), mma=mma
                )
                ra, rb = oracle.gemv_fp8_nb(xb, a, second, mma=mma)
                assert _same(ga, ra), f"mxfp8 B={batch} mma={mma}"
                assert (gb is None and rb is None) or _same(gb, rb)


@contextmanager
def _unrounded_projections(monkeypatch):
    factories = (live_layer.kernel, oracle.layer_kernel)
    create = mx.fast.metal_kernel

    def unrounded(**spec):
        source = spec["source"]
        assert "bfloat16_t(" in source
        spec["source"] = source.replace("bfloat16_t(", "float(")
        spec["name"] += "_pre_rounding"
        kernel = create(**spec)

        def run(**launch):
            launch["output_dtypes"] = [mx.float32] * len(launch["output_shapes"])
            return kernel(**launch)

        return run

    with monkeypatch.context() as patch:
        for factory in factories:
            factory.cache_clear()
        patch.setattr(mx.fast, "metal_kernel", unrounded)
        try:
            yield
        finally:
            for factory in factories:
                factory.cache_clear()


def _assert_affine_dot(projection, x, actual, legacy):
    w = mx.dequantize(
        projection.weight,
        projection.scales.astype(mx.float32),
        projection.biases.astype(mx.float32),
        group_size=projection.group_size,
        bits=projection.bits,
        dtype=mx.float32,
    )
    exact = (
        np.asarray(x).astype(np.float64) @ np.asarray(w).astype(np.float64).T
    ).astype(np.float32)
    assert actual.shape == legacy.shape == exact.shape
    assert actual.dtype == legacy.dtype == mx.float32
    actual, legacy = np.asarray(actual), np.asarray(legacy)
    assert np.isfinite(actual).all() and np.isfinite(legacy).all()
    norm = np.linalg.norm(exact)
    assert (
        np.linalg.norm(actual - exact) / norm
        <= 1.05 * np.linalg.norm(legacy - exact) / norm + 1e-6
    )


@_GPU
@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_decode_layer_gemv_fp8_affine_matches_oracle(bits, monkeypatch):
    """Affine 2/3/4/6/8b single/paired gemv_fp8 (rows & tiles) and gemv_fp8_nb."""
    a = _quantized_proj((256, 512), "affine", bits, 64, seed=700 + bits)
    b_proj = _quantized_proj((128, 512), "affine", bits, 64, seed=750 + bits)

    x1 = _act_quant_f32(1, 512, seed=760 + bits).reshape(-1)
    for tiles in (False, True):
        for second in (None, b_proj):
            ga, gb = live_fused.gemv_fp8(x1, live_fused._pair_plan(a, second))
            ra, rb = oracle.gemv_fp8(x1, a, second, tiles=tiles)
            assert _same(ga, ra)
            assert (gb is None and rb is None) or _same(gb, rb)

    for batch in range(1, 9):
        xb = _act_quant_f32(batch, 512, seed=780 + bits * 10 + batch)
        for second in (None, b_proj):
            ga, gb = live_fused.gemv_fp8_nb(xb, live_fused._pair_plan(a, second))
            ra, rb = oracle.gemv_fp8_nb(xb, a, second)
            if bits != 8:
                assert _same(ga, ra), f"affine bits={bits} B={batch}"
                assert (gb is None and rb is None) or _same(gb, rb)
                continue
            plan = live_fused._pair_plan(a, second)
            with _unrounded_projections(monkeypatch):
                new = live_fused.gemv_fp8_nb(xb, plan)
                old = oracle.gemv_fp8_nb(xb, a, second)
            for proj, actual, legacy, rounded in zip((a, second), new, old, (ga, gb)):
                if proj is None:
                    assert actual is legacy is rounded is None
                    continue
                _assert_affine_dot(proj, xb, actual, legacy)
                assert _same(rounded, actual.astype(mx.bfloat16))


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
def test_decode_layer_wqb_rope_matches_oracle(mode, bits, gs, monkeypatch):
    """wqb_rope and wqb_rope_nb (rows & MMA) across MXFP8 and affine 2/3/4/6/8b."""
    cfg = SimpleNamespace(n_heads=4, head_dim=128, q_lora_rank=256, rope_head_dim=32)
    nq = cfg.n_heads * cfg.head_dim
    wq_b = _quantized_proj((nq, cfg.q_lora_rank), mode, bits, gs, seed=800 + bits)
    att = SimpleNamespace(wq_b=wq_b)
    faces = live_fused._pair_plan(wq_b)

    rng = np.random.default_rng(850 + bits)
    x1 = _act_quant_f32(1, cfg.q_lora_rank, seed=860 + bits).reshape(-1)
    cos1 = mx.array(rng.normal(0.0, 1.0, (cfg.rope_head_dim // 2,)).astype(np.float32))
    sin1 = mx.array(rng.normal(0.0, 1.0, (cfg.rope_head_dim // 2,)).astype(np.float32))
    for tiles in (False, True):
        assert _same(
            live_fused.wqb_rope(faces, x1, cos1, sin1, cfg),
            oracle.wqb_rope(att, x1, cos1, sin1, cfg, tiles=tiles),
        )

    for batch in range(1, 9):
        xb = _act_quant_f32(batch, cfg.q_lora_rank, seed=870 + bits * 10 + batch)
        cos = mx.array(
            rng.normal(0.0, 1.0, (batch, cfg.rope_head_dim // 2)).astype(np.float32)
        )
        sin = mx.array(
            rng.normal(0.0, 1.0, (batch, cfg.rope_head_dim // 2)).astype(np.float32)
        )
        for mma in (False, True):
            actual = live_fused.wqb_rope_nb(faces, xb, cos, sin, cfg, mma)
            legacy = oracle.wqb_rope_nb(att, xb, cos, sin, cfg, mma)
            if mode != "affine" or bits not in (6, 8):
                assert _same(actual, legacy), (mode, bits, batch, mma)
                continue
            identity = mx.ones_like(cos), mx.zeros_like(sin)
            with _unrounded_projections(monkeypatch):
                new = live_fused.wqb_rope_nb(faces, xb, *identity, cfg, mma)
                old = oracle.wqb_rope_nb(att, xb, *identity, cfg, mma)
            _assert_affine_dot(wq_b, xb, new, old)
            q = new.astype(mx.bfloat16).reshape(batch, cfg.n_heads, cfg.head_dim)
            tail = q[..., -cfg.rope_head_dim :].astype(mx.float32)
            even, odd = tail[..., ::2], tail[..., 1::2]
            cs, sn = cos[:, None], sin[:, None]
            rotated = mx.stack([even * cs - odd * sn, even * sn + odd * cs], -1)
            expected = mx.concatenate(
                [q[..., : -cfg.rope_head_dim], rotated.flatten(-2).astype(q.dtype)], -1
            )
            assert _same(actual, expected.reshape(actual.shape))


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
    att = SimpleNamespace(wo_a=nn.Linear(k, rows, bias=False))
    att.wo_a.weight = exact_bf16
    faces = live_fused._woa_mxfp8(att)

    oq1 = _act_quant_f32(1, cfg.n_heads * cfg.head_dim, seed=910).reshape(-1)
    for tiles in (False, True):
        assert _same(
            (
                live_fused.woa_nb(faces, oq1[None], cfg, True)[0]
                if tiles
                else live_fused.woa(faces, oq1, cfg)
            ),
            oracle.woa(att, oq1, cfg, tiles=tiles),
        )

    for batch in range(1, 9):
        oqb = _act_quant_f32(batch, cfg.n_heads * cfg.head_dim, seed=920 + batch)
        for mma in (False, True):
            assert _same(
                live_fused.woa_nb(faces, oqb, cfg, mma),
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


@_GPU
def test_single_up_threadgroup_by_generation(monkeypatch):
    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
    )
    x = _act_quant_f32(1, cfg.dim, 123).astype(mx.bfloat16)[:, None]
    expected = oracle.fused_decode_moe(moe, x, cfg)
    groups = []
    for gen in (14, 15, 16, 17):
        if hasattr(moe, "_omlx_v41_moe_plan"):
            delattr(moe, "_omlx_v41_moe_plan")
        monkeypatch.setattr(
            live_moe, "gpu_generation", lambda gen=gen: gen, raising=False
        )
        plan = live_moe._plan(moe, cfg)
        (up, tensors), down = plan.single

        def spy(up=up, **kw):
            groups.append(kw["threadgroup"])
            return up(**kw)

        bound = replace(plan, single=((spy, tensors), down))
        monkeypatch.setattr(live_moe, "_plan", lambda *_, bound=bound: bound)
        monkeypatch.setattr(
            live_moe,
            "gpu_generation",
            lambda: (_ for _ in ()).throw(AssertionError("gpu_generation called")),
            raising=False,
        )
        got = live_moe.fused_decode_moe(moe, x, cfg)
        assert all(_same(a, b) for a, b in zip(got, expected))
        monkeypatch.undo()
    assert groups == [(256, 1, 1), (512, 1, 1), (1024, 1, 1), (1024, 1, 1)]


@_GPU
@pytest.mark.parametrize("rows", [2, 4])
def test_routed_up_axes(monkeypatch, rows):
    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
    )
    x = _act_quant_f32(3, cfg.dim, 990).astype(mx.bfloat16)
    plan = replace(live_moe._plan(moe, cfg), routed_rows=rows)
    ref = oracle.fused_decode_moe_nb(moe, x, cfg, mma=False)
    monkeypatch.setattr(live_moe, "_plan", lambda *_: plan)
    got = live_moe.fused_decode_moe_nb(moe, x, cfg, mma=False)
    assert all(_same(a, b) for a, b in zip(got, ref))


@_GPU
def test_routed_up_has_no_batch_template(monkeypatch):
    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
    )
    x = _act_quant_f32(3, cfg.dim, 991).astype(mx.bfloat16)
    plan = live_moe._plan(moe, cfg)
    (up_r, up_inputs), down_r = plan.routed
    seen = []

    def spy(**kw):
        seen.append(dict(kw["template"]))
        return up_r(**kw)

    bound = replace(plan, routed=((spy, up_inputs), down_r))
    monkeypatch.setattr(live_moe, "_plan", lambda *_: bound)
    live_moe.fused_decode_moe_nb(moe, x, cfg, mma=False)
    assert seen and "NB" not in seen[0]


@_GPU
def test_decode_moe_odd_group_split():
    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp8",
        shared_bits=8,
        shared_gs=32,
        inter=288,
    )
    for part, word in ((moe.experts, 0x22222222), (moe.shared_experts, 0x38383838)):
        for name in ("w1", "w2", "w3"):
            p = getattr(part, name)
            p.weight = mx.full(p.weight.shape, word, mx.uint32)
            p.scales = mx.full(p.scales.shape, 120, mx.uint8)
    rng = np.random.default_rng(415)
    x = mx.array(rng.integers(-8, 9, (10, cfg.dim))).astype(mx.bfloat16)
    assert live_moe.supported(moe, x[:1], cfg)
    expected = mx.concatenate(
        [live_moe.fused_decode_moe(moe, v[None, None], cfg)[0][0] for v in x]
    )
    assert mx.max(mx.abs(expected)).item() > 0
    for b in (1, 2, 4, 8, 10):
        for mma in (False, True):
            got = live_moe.fused_decode_moe_nb(moe, x[:b], cfg, mma=mma)[0]
            assert _same(got, expected[:b]), (b, mma)


@_GPU
def test_moe_declines_over_budget_tables():
    class TableFormat(_DotOnlyMoEFormat):
        def dot(self, layer, k, n):
            table = formats.Table(f"t{layer.packed.ndim}", mx.float32, (1.0,) * 600)
            return replace(super().dot(layer, k, n), tables=(table,))

    moe, cfg = _make_moe(
        routed_mode="mxfp4",
        routed_bits=4,
        routed_gs=32,
        shared_mode="mxfp4",
        shared_bits=4,
        shared_gs=32,
    )
    fmt = TableFormat()
    with testing.verified("deepseek_v41"):
        for part, cls in (
            (moe.experts, V41FormatSwitchLinear),
            (moe.shared_experts, V41FormatLinear),
        ):
            p = part.w1
            part.w1 = cls(fmt, 4, 32, cfg.dim, {"packed": p.weight, "gain": p.scales})
    assert not live_moe.supported(moe, mx.zeros((1, cfg.dim), mx.bfloat16), cfg)


@_GPU
def test_moe_kernel_name_includes_faces(monkeypatch):
    p = _quantized_proj((256, 512), "mxfp8", 8, 32, 985)
    face = MXFP8.dot(p, 512, 256)
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda **kw: kw["name"])
    name = live_moe._kernel.__wrapped__(
        "down", (("R2", face), ("S2", face)), False, False
    )
    assert face.key in name


@_GPU
@pytest.mark.parametrize("plugin", [False, True], ids=["toy", "oqel"])
def test_decode_layer_projection_faces(plugin):
    fmt = pytest.importorskip("omlx_oqel.format").FORMAT if plugin else _ToyMoEFormat()
    bits = 3 if plugin else 4
    k, n = 512, 256
    rng = np.random.default_rng(414)
    with testing.verified("deepseek_v41"):
        tensors = {
            name: mx.array(
                rng.integers(0, 2**32, dims, dtype=np.uint32)
                if dtype == mx.uint32
                else rng.integers(119, 123, dims)
            ).astype(dtype)
            for name, (dims, dtype) in fmt.layout(k, n, bits, 32).items()
        }
        proj = V41FormatLinear(fmt, bits, 32, k, tensors)
    x_each = mx.eye(k, dtype=mx.bfloat16)[mx.array([0, 7, 31, 38, 91, 128, 249, k - 1])]
    each = engram._project_each(proj, x_each)
    assert each is not None
    assert _same(each, mx.concatenate([proj(row[None]) for row in x_each]))
    x = (x_each + 2 * mx.roll(x_each, 32, axis=-1)).astype(mx.float32)
    config = SimpleNamespace(n_heads=2, head_dim=128, q_lora_rank=k, rope_head_dim=32)
    faces = live_fused._pair_plan(proj)
    pair = live_fused._pair_plan(proj, proj)
    w = fmt.decode(tensors, bits, 32).astype(mx.float32)
    ref = (x @ w.T).astype(mx.bfloat16)
    for b in (1, 2, 4, 8):
        cos = mx.ones((b, 16))
        sin = mx.zeros_like(cos)
        if b == 1:
            y, z = live_fused.gemv_fp8(x[0], pair)
            q = live_fused.wqb_rope(faces, x[0], cos[0], sin[0], config)
        else:
            y, z = live_fused.gemv_fp8_nb(x[:b], pair)
            q = live_fused.wqb_rope_nb(faces, x[:b], cos, sin, config, mma=b >= 4)
        for value in (y, z, q):
            assert _same(value.reshape(b, n), ref[:b])


@_GPU
@pytest.mark.parametrize(
    "mode,bits,group",
    [
        ("mxfp4", 4, 32),
        ("affine", 2, 64),
        ("affine", 3, 64),
        ("affine", 4, 64),
        ("oqh", 4, 128),
        ("oqel", 4, 64),
    ],
)
def test_sorted_expert_serves_gate_up_and_down(mode, bits, group, monkeypatch):
    fmt = (
        pytest.importorskip("omlx_oqel.format").FORMAT
        if mode == "oqel"
        else debug.load_format(mode)
    )
    rows, experts, k, n = 1024, 384, 256, 128
    chip = tuning.current_chip()
    lookup = tuning.lookup

    def lookup_blocks(route, face, **key):
        if route != "sorted_gather":
            return lookup(route, face, **key)
        if key["rows"] != rows:
            return None
        if chip.startswith("applegpu_g17"):
            params = dict(
                backend="nax", bm=8, bn=16, bk=64, wm=8, wn=1, sched="register"
            )
            if mode == "affine" and bits >= 3:
                params.update(
                    sched="register_fp32", bk=128 if bits == 4 and key["k"] == n else 64
                )
        else:
            params = dict(
                backend="steel",
                bm=8,
                bn=16,
                bk=128,
                wm=2 if bits == 3 else 1,
                wn=1,
                sched="register_fp32",
                compensated_bf16=True,
            )
        return tuning.schema.params_from_json(route, params)

    def projection(width, outputs, seed):
        if mode == "mxfp4":
            w = mx.random.normal((experts, outputs, width), key=mx.random.key(seed))
            packed, scales = mx.quantize(
                w.astype(mx.bfloat16) * 0.025, group_size=group, bits=bits, mode=mode
            )
            data = {"weight": packed, "scales": scales}
        else:
            layer = debug.make_layer(
                fmt,
                bits=bits,
                group_size=group,
                k=width,
                n=outputs,
                experts=experts,
                realistic_weights=True,
                seed=seed,
            )
            data = {
                name: layer[name] for name in fmt.layout(width, outputs, bits, group)
            }
        return V41FormatSwitchLinear(fmt, bits, group, width, data)

    with testing.verified("deepseek_v41"):
        expert = language.Expert.__new__(language.Expert)
        nn.Module.__init__(expert)
        expert._limit = 10
        expert.w1, expert.w3 = projection(k, n, 91), projection(k, n, 175)
        expert.w2 = projection(n, k, 36)
        if mode == "oqh":
            expert.w3["oqh_signs"] = expert.w1["oqh_signs"]
        expert.eval()

    monkeypatch.setattr(tuning, "lookup", lookup_blocks)
    captured = []
    launch = tile_gather.launch_blocks

    def observe(kernel, value, matrices, indices, policy, **kw):
        result = launch(kernel, value, matrices, indices, policy, **kw)
        if value.shape[0] == rows:
            captured.append((len(matrices), value, result))
        return result

    monkeypatch.setattr(tile_gather, "launch_blocks", observe)
    ids = np.sort(np.random.default_rng(85).integers(0, experts, rows, dtype=np.uint32))
    idx = mx.array(ids)
    x = quantize_activation(
        mx.random.normal((rows, 1, k), key=mx.random.key(374)).astype(mx.bfloat16)
    )
    weights = mx.random.uniform(shape=(rows,), key=mx.random.key(809)).astype(
        mx.bfloat16
    )
    result = expert(x, idx, weights, sorted_indices=True, input_quantized=True)
    assert [count for count, _, _ in captured] == [2, 1]
    gate, up = mx.split(captured[0][2], 2, axis=-1)
    activation = language.quantize_swiglu_activation(
        gate, up, weights, x.dtype, expert._limit
    )
    assert _same(result, captured[1][2])
    expert.w2.quantize_input = False
    try:
        unquant_out = expert(x, idx, weights, sorted_indices=True, input_quantized=True)
        g32 = mx.minimum(gate.astype(mx.float32), expert._limit)
        u32 = mx.clip(up.astype(mx.float32), -expert._limit, expert._limit)
        y_unquant = (nn.silu(g32) * u32 * weights[..., None, None]).astype(x.dtype)
        want_unquant = expert.w2(y_unquant, idx, sorted_indices=True)
    finally:
        expert.w2.quantize_input = True
    assert _same(unquant_out, want_unquant)

    for layer, value, served, actual in (
        (expert.w1, x, captured[0][1], gate),
        (expert.w3, x, captured[0][1], up),
        (expert.w2, activation, captured[1][1], result),
    ):
        bound = transforms.bind(layer)
        prepared = value if bound is None else bound[0].apply(value, *bound[1])
        assert _same(prepared, served)
        if mode in ("mxfp4", "affine"):
            args = [layer.weight, layer.scales]
            if mode == "affine":
                args.append(layer.biases)
            stock = mx.gather_qmm(
                prepared,
                *args,
                rhs_indices=idx,
                group_size=group,
                bits=bits,
                mode=mode,
                sorted_indices=True,
            )
            if mode == "affine":
                args = [args[0], *(v.astype(mx.float32) for v in args[1:])]
            physical = mx.dequantize(
                *args, group_size=group, bits=bits, mode=mode, dtype=mx.float32
            )
        else:
            tensors = {
                key: layer[key]
                for key in fmt.layout(layer.input_dims, layer.output_dims, bits, group)
            }
            physical = fmt.decode(tensors, bits, group)
            stock = mx.gather_mm(
                prepared,
                physical.astype(value.dtype).swapaxes(-2, -1),
                rhs_indices=idx,
                sorted_indices=True,
            )
            if mode == "oqh":
                physical = fmt.decode(
                    tensors | {"rscale": tensors["rscale"].astype(mx.float32)},
                    bits,
                    group,
                )
        source = np.asarray(prepared[:, 0].astype(mx.float32)).astype(np.float64)
        matrix = np.asarray(physical.astype(mx.float32))
        exact = np.empty((rows, layer.output_dims), dtype=np.float64)
        for index in np.unique(ids):
            lo, hi = np.searchsorted(ids, [index, index + 1])
            exact[lo:hi] = source[lo:hi] @ matrix[index].astype(np.float64).T
        scale = np.maximum(np.frexp(exact)[1] - 8, -133)
        for reference in (
            exact.astype(np.float32).astype(np.float64),
            np.ldexp(np.rint(np.ldexp(exact, -scale)), scale),
        ):
            denom = np.linalg.norm(reference)
            candidate_error, stock_error = (
                np.linalg.norm(np.asarray(y[:, 0].astype(mx.float32)) - reference)
                / denom
                for y in (actual, stock)
            )
            assert candidate_error <= 1.05 * stock_error + 1e-6
