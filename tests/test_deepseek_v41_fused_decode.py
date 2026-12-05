"""Fused single-token decode (decode_fused) against the unfused DeepSeek V4.1 block.

A five-layer model at the fused kernels' shapes (dim 1024, eight 512-wide heads, MXFP8
attention and shared-expert projections, MXFP4 routed experts, an MXFP8-exact bf16 wo_a, the
checkpoint's parameter dtypes) runs every decode layer with the fused path on and off from the
same input. The fused kernels only change accumulation orders the DeepSeek reference leaves
free, so each layer's output must agree to rounding noise. build(fmt="affine") gives the
projections the affine layouts of oQ2-oQ3 exports instead, and build(fmt="oqh") the same with
oQh routed experts.
"""

import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from omlx.custom_kernels.oqh import fast as oqh_fast
from omlx.formats import affine, mxfp, testing
from omlx.formats.kernels import Matrices
from omlx.formats.linear import FormatSwitchLinear
from omlx.oqh import format as oqh_format
from omlx.oqh import loading as oqh_loading
from omlx.oqh import quantize as oqh_quantize
from omlx.oqh.modules import OqhSwitchLinear
from omlx.patches import module_cache
from omlx.patches.deepseek_v41 import decode_fused, decode_layer, decode_moe, gemv
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.language import Block, Indexer, LanguageModel
from omlx.patches.deepseek_v41.moe_offload import ExpertOffloadPlan, OffloadedExpert
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection,
    V41FormatLinear,
    V41FormatSwitchLinear,
    pack_activation,
)
from tests.test_deepseek_v41 import run_two_ranks
from tests.test_deepseek_v41_attention_rounding import reference as attention_reference
from tests.test_deepseek_v41_oracles import _same, _ToyMoEFormat

_NEEDS_OQH = pytest.mark.skipif(not oqh_fast.has_native(), reason="oQh kernels not built")

pytestmark = pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels are Metal-only"
)


def config():
    return ModelConfig(
        vocab_size=64,
        dim=1024,
        moe_inter_dim=256,
        n_layers=5,
        n_heads=8,
        q_lora_rank=256,
        head_dim=512,
        rope_head_dim=64,
        o_groups=2,
        o_lora_rank=256,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=3,
        n_routed_experts=8,
        n_activated_experts=2,
        window_size=4,
        dtype="bf16",
        expert_dtype=None,
        n_mtp_layers=0,
        max_seq_len=64,
        max_batch_size=1,
        candidate_source_layer=3,
        candidate_block_size=2,
        candidate_topk_blocks=2,
        index_source_layers=(1, 3, 4),
    )


_FP32 = ("hc_", "attn_sink", "gate.bias", "compressor.")


# Every width oQ2-oQ3 exports use: affine attention projections of mixed widths, 2-bit w1 / w3
# and 3-bit w2 routed experts (oQ2.5e), 8-bit shared experts.
_AFFINE_BITS = {"wq_a": 8, "wkv": 4, "wq_b": 4, "wo_b": 6, "w1": 2, "w3": 2, "w2": 3, "shared_experts": 8}


def _oqh_experts(weight, bits, key, row_parallel):
    n_exp, rows, cols = weight.shape
    block = oqh_format.block_for(cols, row_parallel)
    signs = mx.array(oqh_format.make_signs(key, cols)).astype(mx.float32)
    gram = mx.broadcast_to(mx.eye(cols), (n_exp, cols, cols))
    m = OqhSwitchLinear(cols, rows, n_exp, bits, block)
    m.weight, m.rscale, _, _ = oqh_quantize.quantize(weight.astype(mx.float32), gram, bits, signs, block)
    m.oqh_signs = signs.reshape(-1, block).astype(mx.bfloat16)
    return m


@lru_cache(maxsize=None)
def _parameter(seed, name, shape):
    rng = np.random.default_rng(seed + zlib.crc32(name.encode()))
    data = rng.normal(0, 0.03, shape).astype(np.float32)
    if "norm.weight" in name:
        data += 1
    if "weights_proj.weight" in name:
        data = np.abs(data)
    dtype = mx.float32 if any(key in name for key in _FP32) else mx.bfloat16
    return mx.array(data).astype(dtype)


@pytest.fixture(scope="module", autouse=True)
def _release_parameters():
    yield
    _parameter.cache_clear()


def build(seed=4121, fmt="mxfp", **overrides):
    model = LanguageModel(replace(config(), **overrides))
    model.load_weights(
        [(name, _parameter(seed, name, value.shape)) for name, value in tree_flatten(model.parameters())],
        strict=True,
    )

    def quantized(weight, bits, mode):
        if fmt == "oqh" and role in ("w1", "w3", "w2"):
            return _oqh_experts(weight, _AFFINE_BITS[role], role.replace("w3", "w1"), role == "w2")
        if fmt in ("affine", "oqh"):
            bits = _AFFINE_BITS[role]
            packed, scales, biases = mx.quantize(weight.astype(mx.bfloat16), group_size=64, bits=bits)
            return QuantizedProjection(packed, scales, bits, "affine", biases=biases, group_size=64)
        packed, scales = mx.quantize(weight.astype(mx.bfloat16), group_size=32, bits=bits, mode=mode)[:2]
        return QuantizedProjection(packed, scales, bits, mode)

    for layer in model.layers:
        att, ffn = layer.attn, layer.ffn
        for name in ("wq_a", "wkv", "wq_b", "wo_b"):
            role = name
            setattr(att, name, quantized(getattr(att, name).weight, 8, "mxfp8"))
        # convert.py dequantizes the FP8 checkpoint's wo_a to bf16: exactly MXFP8 values
        packed, scales = mx.quantize(att.wo_a.weight, group_size=32, bits=8, mode="mxfp8")[:2]
        att.wo_a.weight = mx.dequantize(packed, scales, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        for name in ("w1", "w2", "w3"):
            role = name
            setattr(ffn.experts, name, quantized(getattr(ffn.experts, name).weight, 4, "mxfp4"))
            role = "shared_experts"
            setattr(ffn.shared_experts, name, quantized(getattr(ffn.shared_experts, name).weight, 8, "mxfp8"))
    mx.eval(model.parameters())
    return model


@pytest.fixture(scope="module")
def shared_build():
    """Cache build() per arguments. Only for tests that read weights through kernels:
    no forward pass, no attribute writes, nothing replaced."""
    models = {}

    def get(fmt="mxfp", **overrides):
        key = (fmt, *sorted(overrides.items()))
        if key not in models:
            models[key] = build(fmt=fmt, **overrides)
        return models[key]

    return get


# 384 is a tensor-parallel expert slice: its down projection ends in a part-lane step.
@pytest.mark.parametrize(
    "fmt,mtp,inter",
    [
        ("mxfp", False, 384),
        ("affine", False, 256),
        ("affine", True, 384),
        pytest.param("oqh", False, 256, marks=_NEEDS_OQH),
        pytest.param("oqh", True, 256, marks=_NEEDS_OQH),
    ],
)
def test_fused_decode_matches_unfused_block(monkeypatch, fmt, mtp, inter):
    model = build(fmt=fmt, moe_inter_dim=inter)
    model.configure_mtp(mtp, verify_only=True)
    c = model._config
    decode_fused._window_idx.cache_clear()
    assert all(decode_fused.supported(layer, c) for layer in model.layers)
    calls = {"fused": 0}
    real = decode_fused.decode_block

    def counted(*args, **kwargs):
        calls["fused"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block", counted)
    supported, fused_on = decode_fused.supported, [False]
    monkeypatch.setattr(decode_fused, "supported", lambda layer, c: fused_on[0] and supported(layer, c))
    ids = np.random.default_rng(3).integers(3, 60, 24).tolist()
    caches = []
    for _ in range(2):
        cache = model.make_cache()
        mx.eval(model(mx.array([ids[:17]]), cache=cache))
        caches.append(cache)
    # The fused pass feeds every layer the unfused layer's input, so rounding differences do
    # not compound through the layers (on this random model a one-ulp change per embedding row
    # moves the logits by 30-50%).
    unfused, worst = [], 0.0
    block_call = Block.__call__

    def layer_by_layer(self, h, pre, *args, **kwargs):
        nonlocal worst
        if not fused_on[0]:
            unfused.append((h, pre, block_call(self, h, pre, *args, **kwargs)))
            return unfused[-1][2]
        h, pre, (expected, _) = unfused.pop(0)
        out = block_call(self, h, pre, *args, **kwargs)
        ref = np.asarray(expected.astype(mx.float32))
        worst = max(worst, float(np.abs(np.asarray(out[0].astype(mx.float32)) - ref).max() / np.abs(ref).max()))
        return out

    monkeypatch.setattr(Block, "__call__", layer_by_layer)
    for token in ids[17:23]:
        for fused_on[0], cache in ((False, caches[0]), (True, caches[1])):
            mx.eval(model(mx.array([[token]]), cache=cache))
        assert not unfused
    assert calls["fused"] == 6 * c.n_layers
    # Full-window steps at six positions share one cached window index array.
    assert decode_fused._window_idx.cache_info().currsize == 1
    # Free-order rounding moves a layer's output by up to ~2.5% of its largest value (2-8 bit
    # affine maps); a wrong layout or kernel selection gives O(1) errors.
    assert worst < 0.05, worst


def test_fused_decode_rejects_unsupported_layouts():
    model = build()
    c = model._config
    layer = model.layers[1]
    assert decode_fused.supported(layer, c)
    att = model.layers[2].attn
    packed, scales = mx.quantize(
        mx.dequantize(att.wq_b.weight, att.wq_b.scales, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16),
        group_size=32, bits=4, mode="mxfp4",
    )
    att.wq_b = QuantizedProjection(packed, scales, 4, "mxfp4", quantize_input=False)
    assert not decode_fused.supported(model.layers[2], c)
    other = layer.attn
    scaled = (other.wo_a.weight.astype(mx.float32) * 1.01).astype(mx.bfloat16)   # off the FP8 grid
    assert not mx.array_equal(scaled, other.wo_a.weight).item()
    other.wo_a.weight = scaled
    assert not decode_fused.supported(layer, c)


def test_offloaded_experts_decode_on_the_unfused_path(tmp_path):
    model = build()
    c = model._config
    specs, tensors = {}, {}
    for i, layer in enumerate(model.layers):
        prefix = f"language_model.layers.{i}.ffn.experts"
        specs.update({f"{prefix}.{proj}": dict(bits=4, mode="mxfp4") for proj in ("w1", "w2", "w3")})
        tensors.update({f"{prefix}.{k}": v for k, v in tree_flatten(layer.ffn.experts.parameters())})
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    raw = {"omlx_deepseek_v41": {"version": 1, "quantized_modules": specs}}
    plan = ExpertOffloadPlan(tmp_path, raw, {k: "model.safetensors" for k in tensors}, c, 0.5)
    try:
        for i, layer in enumerate(model.layers):
            layer.ffn.experts = OffloadedExpert(layer.ffn.experts, plan, f"language_model.layers.{i}.ffn.experts")
        assert not decode_fused.supported(model.layers[0], c)
        # Requests then verify one by one, so the batch policy must not cap their depth.
        assert model.mtp_shared_verify_rows() == 0
        cache = model.make_cache()
        mx.eval(model(mx.array([[1, 2]]), cache=cache))
        assert mx.isfinite(model(mx.array([[3]]), cache=cache)).all().item()
    finally:
        plan.close()


@pytest.mark.parametrize("batch", [8, 12, 16])
def test_batched_index_queries_match_each_request_alone(batch):
    """At the checkpoint's sizes, where MLX takes qmm from 12 rows of a quantized projection."""
    c = replace(config(), dim=5120, q_lora_rank=1280, index_n_heads=32)
    idx = Indexer(c, 0)
    rng = np.random.default_rng(5)
    for name in ("wq_b", "weights_proj"):
        weight = mx.array(rng.normal(0, 0.03, getattr(idx, name).weight.shape), mx.bfloat16)
        packed, scales, biases = mx.quantize(weight, group_size=64, bits=4)
        setattr(idx, name, QuantizedProjection(packed, scales, 4, "affine", biases=biases, group_size=64, quantize_input=True))
    x, qr = (mx.array(rng.normal(size=(1, batch, n)), mx.bfloat16) for n in (c.dim, c.q_lora_rank))
    positions = [9 + r * r % 7 for r in range(batch)]
    q, w = decode_fused._index_queries(idx, x, qr, positions)
    for r, p in enumerate(positions):
        alone = decode_fused._index_queries(idx, x[:, r : r + 1], qr[:, r : r + 1], range(p, p + 1))
        assert mx.array_equal(q[:, r : r + 1], alone[0]).item() and mx.array_equal(w[:, r : r + 1], alone[1]).item()


@pytest.mark.parametrize(
    "lengths,fmt",
    [
        pytest.param([12, 18, 15], "mxfp", id="irregular-mxfp"),
        pytest.param([12, 15, 18], "affine", id="stepped-affine"),
        pytest.param([(12, 18, 15)[r % 3] for r in range(17)], "affine", id="two-chunks-affine"),
    ],
)
def test_batched_decode_matches_single_requests(monkeypatch, lengths, fmt):
    """On the row kernels (below decode_moe.MMA_MIN_BATCH requests without the drafter), B
    single-token requests through decode_block_nb give each request the logits it gets
    decoding alone (per-request arithmetic is the single-request kernels')."""
    from omlx.patches.deepseek_v41 import decode_moe
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    batch = len(lengths)
    monkeypatch.setattr(decode_moe, "use_mma", lambda nb: False)
    model = build(fmt=fmt)
    batches = []
    real = decode_fused.decode_block_nb

    def counted(*args, **kwargs):
        batches.append(args[1].shape[0])
        assert 1 <= batches[-1] <= decode_fused.MAX_BATCH
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block_nb", counted)
    real_attention = decode_fused.batched_attention
    attention = {"batched": 0}

    def counted_attention(*args, **kwargs):
        out = real_attention(*args, **kwargs)
        attention["batched"] += out is not None
        return out

    monkeypatch.setattr(decode_fused, "batched_attention", counted_attention)
    rng = np.random.default_rng(11)
    prompts = [rng.integers(3, 60, n).tolist() for n in lengths]
    singles, rows = [], []
    for p in prompts:
        for target in (singles, rows):
            cache = model.make_cache()
            mx.eval(model(mx.array([p[:-1]]), cache=cache))
            target.append(cache)
    batched = [DeepseekV41Cache.merge([rows[r][i] for r in range(batch)]) for i in range(len(rows[0]))]
    for item in batched:
        item.prepare(lengths=[4] * batch)
    tokens = [p[-1] for p in prompts]
    for step in range(2):
        expected = [np.asarray(model(mx.array([[t]]), cache=c_)[0, -1].astype(mx.float32)) for t, c_ in zip(tokens, singles)]
        got = np.asarray(model(mx.array([[t] for t in tokens]), cache=batched)[:, -1].astype(mx.float32))
        for r in range(batch):
            np.testing.assert_allclose(got[r], expected[r], rtol=0, atol=1e-6 * np.abs(expected[r]).max())
            for i, (item, single) in enumerate(zip(batched, singles[r])):
                row = item.extract(r)
                assert row.size() == single.size()
                assert row._ds41_buffers is rows[r][i]._ds41_buffers
        assert all(item.lengths.tolist() == [3 - step] * batch for item in batched)
        tokens = [int(e.argmax()) for e in expected]
    chunks = [min(decode_fused.MAX_BATCH, batch - start)
              for start in range(0, batch, decode_fused.MAX_BATCH)]
    assert batches == [n for n in chunks for _ in model.layers] * 2
    assert attention["batched"] == len(batches)   # windows are full: request-batched attention


def test_batched_attention_reads_each_requests_selected_rows():
    """window_attention_bq hands the kernels each query's selected compressed rows. With
    requests that hold their own arrays (one has no rows), several queries of one request,
    different selection widths and slots without a row (-1, or past the request's rows),
    every query gets split_attention's result bit for bit."""
    rng = np.random.default_rng(7)
    w, h, d, rd = 4, 8, 512, 64
    c = SimpleNamespace(window_size=w, n_heads=h, head_dim=d, rope_head_dim=rd)
    att = SimpleNamespace(attn_sink=mx.array(rng.normal(0, 1, h).astype(np.float32)))

    def normal(*shape):
        return mx.array(rng.normal(0, 1, shape).astype(np.float32)).astype(mx.bfloat16)

    kvs = [pack_activation(normal(1, n, d), bits=4, group_size=16, e4m3_scale=True) for n in (9, 5, 0, 12)]
    # (request, rows): request 0 has rows 0..8, request 2 has none.
    queries = [(0, [5, 9]), (0, [0, 3, 8]), (0, [-1, 2, 7]), (1, [1, 4]), (2, []), (3, [-1, -1, 11])]
    parts = [(kvs[r], mx.array(ids, mx.int32).reshape(1, 1, -1)) for r, ids in queries]
    b_n = len(queries)
    q = normal(b_n, h * d)
    win = pack_activation(normal(b_n, w, d))
    cos, sin = (mx.array(rng.normal(0, 1, (b_n, rd // 2)).astype(np.float32)) for _ in range(2))
    got = decode_fused.window_attention_bq(att, q, win, parts, {}, cos, sin, c)
    wi = mx.arange(w, dtype=mx.int32).reshape(1, 1, w)
    for b, (kv, ids) in enumerate(parts):
        alone = decode_fused.split_attention(q[b], win[b : b + 1], kv, wi, ids, att.attn_sink, cos[b], sin[b], c)
        assert mx.array_equal(got[b], alone).item(), b


def _aq(rng, nb, k):
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    x = mx.array(rng.normal(0, 1, (nb, k)).astype(np.float32)).astype(mx.bfloat16)
    return quantize_activation(x).astype(mx.float32)


@pytest.mark.parametrize("nb", [4, 5, 8])
def test_batched_fp8_mma_projection_within_fp32_summation_of_exact(
    monkeypatch, shared_build, nb
):
    """Batched projections run on simdgroup matrices from decode_moe.MMA_MIN_BATCH vectors.
    Every product is exact (fp8 weight x act_quant activation), so each output must equal
    the float64 dot product up to fp32 summation rounding (K * 2^-24 * sum|w x|) plus the
    bf16 rounding."""
    from omlx.patches.deepseek_v41 import decode_layer

    names = []
    real_kernel = decode_layer.kernel
    monkeypatch.setattr(decode_layer, "kernel", lambda name, *f: (names.append(name), real_kernel(name, *f))[1])
    att = shared_build().layers[0].attn
    k = att.wq_a.weight.shape[1] * 4
    x = _aq(np.random.default_rng(nb), nb, k)
    ya, yb = decode_fused.gemv_fp8_nb(x, decode_fused._pair_plan(att.wq_a, att.wkv))
    assert names == ["gemv_fp8_mma"]
    X = np.asarray(x).astype(np.float64)
    for proj, y in ((att.wq_a, ya), (att.wkv, yb)):
        W = mx.dequantize(proj.weight, proj.scales, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.float32)
        W = np.asarray(W).astype(np.float64)
        exact = X @ W.T
        bound = k * 2.0**-24 * (np.abs(X) @ np.abs(W).T)
        got = np.asarray(y.astype(mx.float32)).astype(np.float64)
        top = np.maximum(np.abs(got), np.abs(exact))
        half_ulp = 2.0 ** (np.floor(np.log2(np.maximum(top, 2.0**-126))) - 8)
        assert np.all(np.abs(got - exact) <= bound + half_ulp)


@pytest.mark.parametrize("nb", [4, 13])
def test_batched_mma_kernels_match_rows_kernels(monkeypatch, shared_build, nb):
    """Each simdgroup-matrix kernel (wq_b+RoPE, wo_a+act_quant, MoE shared expert) agrees with
    its fp8_rows_nb counterpart up to summation rounding; MoE routing is untouched."""
    from omlx.patches.deepseek_v41 import decode_moe

    model = shared_build()
    c = model._config
    blk = model.layers[0]
    att = blk.attn
    rng = np.random.default_rng(31 + nb)
    nq = c.n_heads * c.head_dim
    qrq = _aq(rng, nb, c.q_lora_rank)
    cos = mx.array(rng.normal(0, 1, (nb, c.rope_head_dim // 2)).astype(np.float32))
    sin = mx.array(rng.normal(0, 1, (nb, c.rope_head_dim // 2)).astype(np.float32))
    q_mma = decode_fused.wqb_rope_nb(
        decode_fused._pair_plan(att.wq_b), qrq, cos, sin, c, True
    )
    q_rows = decode_fused.wqb_rope_nb(
        decode_fused._pair_plan(att.wq_b), qrq, cos, sin, c, False
    )
    np.testing.assert_allclose(q_mma.astype(mx.float32), q_rows.astype(mx.float32), rtol=2**-6, atol=1e-6)
    oq = _aq(rng, nb, nq)
    y_mma = decode_fused.woa_nb(decode_fused._woa_mxfp8(att), oq, c, True)
    y_rows = decode_fused.woa_nb(decode_fused._woa_mxfp8(att), oq, c, False)
    assert np.mean(np.asarray(y_mma) == np.asarray(y_rows)) > 0.99   # act_quant can flip a step at a rounding tie
    x = mx.array(rng.normal(0, 1, (nb, c.dim)).astype(np.float32)).astype(mx.bfloat16)
    out_mma, idx_mma, _ = decode_moe.fused_decode_moe_nb(blk.ffn, x, c)
    monkeypatch.setattr(decode_moe, "use_mma", lambda nb: False)
    out_rows, idx_rows, _ = decode_moe.fused_decode_moe_nb(blk.ffn, x, c)
    np.testing.assert_array_equal(idx_mma, idx_rows)
    np.testing.assert_allclose(out_mma.astype(mx.float32), out_rows.astype(mx.float32), rtol=2**-6, atol=1e-5)


@pytest.mark.parametrize("fmt", ["mxfp", "affine"])
def test_second_column_tile_matches_an_eight_vector_tile(shared_build, fmt):
    """Matrix-tile kernels run vectors 8..15 as a second column tile: every vector gets bit
    for bit what an 8-vector call gives it, so a request's rows do not depend on where they
    sit in a batch (batched decode and shared verify rely on it)."""
    from omlx.patches.deepseek_v41 import decode_moe

    model = shared_build(fmt=fmt)
    c = model._config
    blk = model.layers[0]
    att = blk.attn
    rng = np.random.default_rng(43)
    x = _aq(rng, 16, c.dim)
    halves = (slice(0, 8), slice(8, 16))
    wide = decode_fused.gemv_fp8_nb(
        x, decode_fused._pair_plan(att.wq_a, att.wkv), mma=True
    )
    for half in halves:
        part = decode_fused.gemv_fp8_nb(
            x[half], decode_fused._pair_plan(att.wq_a, att.wkv), mma=True
        )
        assert all(mx.array_equal(w[half], p).item() for w, p in zip(wide, part))
    qrq = _aq(rng, 16, c.q_lora_rank)
    cos = mx.array(rng.normal(0, 1, (16, c.rope_head_dim // 2)).astype(np.float32))
    sin = mx.array(rng.normal(0, 1, (16, c.rope_head_dim // 2)).astype(np.float32))
    wide = decode_fused.wqb_rope_nb(
        decode_fused._pair_plan(att.wq_b), qrq, cos, sin, c, True
    )
    for half in halves:
        assert mx.array_equal(
            wide[half],
            decode_fused.wqb_rope_nb(
                decode_fused._pair_plan(att.wq_b),
                qrq[half],
                cos[half],
                sin[half],
                c,
                True,
            ),
        ).item()
    oq = _aq(rng, 16, c.n_heads * c.head_dim)
    wide = decode_fused.woa_nb(decode_fused._woa_mxfp8(att), oq, c, True)
    for half in halves:
        assert mx.array_equal(
            wide[half],
            decode_fused.woa_nb(decode_fused._woa_mxfp8(att), oq[half], c, True),
        ).item()
    h = mx.array(rng.normal(0, 1, (16, c.dim)).astype(np.float32)).astype(mx.bfloat16)
    wide = decode_moe.fused_decode_moe_nb(blk.ffn, h, c, mma=True)[0]
    for half in halves:
        assert mx.array_equal(wide[half], decode_moe.fused_decode_moe_nb(blk.ffn, h[half], c, mma=True)[0]).item()


def test_small_batches_keep_rows_kernels(monkeypatch, shared_build):
    """Below MMA_MIN_BATCH the fp8_rows_nb kernels stay in use (faster there)."""
    from omlx.patches.deepseek_v41 import decode_layer, decode_moe

    names = []
    real_kernel = decode_layer.kernel
    monkeypatch.setattr(decode_layer, "kernel", lambda name, *f: (names.append(name), real_kernel(name, *f))[1])
    att = shared_build().layers[0].attn
    decode_fused.gemv_fp8_nb(
        _aq(
            np.random.default_rng(3),
            decode_moe.MMA_MIN_BATCH - 1,
            att.wq_a.weight.shape[1] * 4,
        ),
        decode_fused._pair_plan(att.wq_a, att.wkv),
    )
    assert names == ["gemv_fp8_nb"]


@pytest.mark.parametrize("bits", [2, 4])
def test_affine_codes_read_in_place_are_exact(bits):
    """affine_codes_lane leaves 2- and 4-bit codes masked in place (code j * 2^(bits j)); times
    aff_unit(j) = 2^-(bits j) each is its code exactly, at every lane position, so the rows
    kernels' products q * (x * unit) equal code * x bit for bit."""
    from tests.oracles.deepseek_v41_decode import MOE_HEADER

    n = 16 if bits == 2 else 8
    source = f"""
        const uint i = thread_position_in_grid.x;
        float q[{n}];
        affine_codes_lane<{bits}>(reinterpret_cast<const device uchar*>(words + i), q);
        for (int j = 0; j < {n}; ++j) out[i * {n} + j] = q[j] * aff_unit<{bits}>(j);
    """
    kernel = mx.fast.metal_kernel(
        name=f"v41_test_affine_in_place_{bits}",
        input_names=["words"],
        output_names=["out"],
        source=source,
        header=MOE_HEADER,
    )
    rng = np.random.default_rng(bits)
    codes = rng.integers(0, 1 << bits, (64, n))
    codes[0], codes[1] = 0, (1 << bits) - 1   # all-zero and all-max words
    words = np.array([sum(int(c) << (bits * j) for j, c in enumerate(row)) for row in codes], np.uint32)
    out = kernel(inputs=[mx.array(words)], grid=(64, 1, 1), threadgroup=(64, 1, 1),
                 output_shapes=[(64 * n,)], output_dtypes=[mx.float32])[0]
    np.testing.assert_array_equal(np.asarray(out).reshape(64, n), codes.astype(np.float32))


def test_paired_weight_decoders_are_exact():
    """fp8_decode4 / fp4_decode8 give every E4M3 / E2M1 code its value times 2^-8 / 2^-14
    (E4M3FN NaN codes 0x7F / 0xFF read as 480, like the e4m3() helper; weights never hold them)."""
    from omlx.patches.deepseek_v41 import decode_layer

    source = r"""
        const uint i = thread_position_in_grid.x;
        float v[8];
        fp8_decode4(words8[i], v);
        for (int j = 0; j < 4; ++j) out8[i * 4 + j] = v[j] * 256.0f;
        if (i < 2) {
            fp4_decode8(words4[i], v);
            for (int j = 0; j < 8; ++j) out4[i * 8 + j] = v[j] * 16384.0f;
        }
    """
    kernel = mx.fast.metal_kernel(
        name="v41_test_weight_decoders",
        input_names=["words8", "words4"],
        output_names=["out8", "out4"],
        source=source,
        header=decode_layer._READ + decode_layer._KV_RUN,
    )
    codes = np.arange(256, dtype=np.uint8)
    words8 = codes.view(np.uint32)                                   # code 4i + j at bits 8j of word i
    words4 = np.array([sum(n << (4 * j) for j, n in enumerate(range(8 * w, 8 * w + 8))) for w in range(2)], np.uint32)
    out8, out4 = kernel(inputs=[mx.array(words8), mx.array(words4)], grid=(64, 1, 1), threadgroup=(64, 1, 1),
                        output_shapes=[(256,), (16,)], output_dtypes=[mx.float32, mx.float32])
    c = codes.astype(np.int64)
    e, m = (c >> 3) & 15, c & 7
    e4m3 = np.where(e == 0, m * 2.0**-9, 2.0 ** (e - 7.0) * (1 + m / 8)) * np.where(c & 128, -1, 1)
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    np.testing.assert_array_equal(np.asarray(out8), e4m3.astype(np.float32))
    np.testing.assert_array_equal(np.asarray(out4), e2m1.astype(np.float32))
    assert np.array_equal(np.signbit(np.asarray(out8)), codes >= 128)
    assert np.array_equal(np.signbit(np.asarray(out4)), np.arange(16) >= 8)


@pytest.mark.parametrize("fmt", ["mxfp", "affine", pytest.param("oqh", marks=_NEEDS_OQH)])
@pytest.mark.parametrize("nb", [3, 16])
def test_batched_moe_matches_single_token_moe(monkeypatch, shared_build, nb, fmt):
    """Without matrix tiles, each token of the batched MoE gets the single-token kernels'
    output, routing indices and weights bit for bit, also when tokens share experts."""
    from omlx.patches.deepseek_v41 import decode_moe

    monkeypatch.setattr(decode_moe, "use_mma", lambda nb: False)
    model = shared_build(fmt=fmt, n_routed_experts=16, n_activated_experts=4)   # >2 slots: their sum order shows
    c = model._config
    rng = np.random.default_rng(23 + nb)
    x = rng.normal(0, 1, (nb, c.dim)).astype(np.float32)
    x[nb // 2:] = x[: nb - nb // 2] + rng.normal(0, 0.05, (nb - nb // 2, c.dim))   # neighbours share experts
    x = mx.array(x).astype(mx.bfloat16)
    shared = 0
    for layer in model.layers:
        out, idx, w = decode_moe.fused_decode_moe_nb(layer.ffn, x, c)
        for r in range(nb):
            single, single_idx, single_w = decode_moe.fused_decode_moe(layer.ffn, x[r].reshape(1, 1, -1), c)
            assert mx.array_equal(out[r], single.reshape(-1)).item()
            assert mx.array_equal(idx[r], single_idx).item() and mx.array_equal(w[r], single_w).item()
        shared += len(np.unique(np.asarray(idx))) < nb * c.n_activated_experts
    assert shared


@pytest.mark.parametrize("batch", [2, 8, 13])
def test_batched_engram_projects_each_request_like_a_single_request(batch):
    """Batched decode feeds Engram one row per request. Each row gets the one-row arithmetic
    (mxfp8_gemv_each, as when the request decodes alone); a B-row quantized_matmul rounds its
    fp32 sums differently, which made a request's tokens depend on its batch."""
    from test_deepseek_v41 import tiny

    from omlx.patches.deepseek_v41.engram import Engram

    c = tiny(
        dim=512,   # wkv output 2560 wide: there MLX's B-row kernel rounds differently
        engram_layer_ids=(1,),
        engram_num_embeddings=(97,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_compressed_vocab_size=64,
    )
    engram = Engram(c, 0)
    rng = np.random.default_rng(19)   # draws whose B-row projection differs in a few elements
    engram.embed.weight = mx.array(rng.normal(0, 1, engram.embed.weight.shape).astype(np.float32)).astype(mx.bfloat16)
    weight = mx.array(rng.normal(0, 0.02, engram.wkv.weight.shape).astype(np.float32)).astype(mx.bfloat16)
    packed, scales = mx.quantize(weight, group_size=32, bits=8, mode="mxfp8")[:2]
    engram.wkv = QuantizedProjection(packed, scales, 8, "mxfp8")
    ids = rng.integers(0, 97, (batch, 1, 3 * 8))
    ids[-1] = ids[0]   # requests can share an n-gram: their rows must stay one per request
    # Engram computes in fp32 and returns h's dtype: fp32 h keeps every projection bit visible.
    h = mx.array(rng.normal(0, 1, (batch, 1, c.hc_mult, c.dim)).astype(np.float32))
    batched = engram(h, ids)
    single = mx.concatenate([engram(h[r : r + 1], ids[r : r + 1]) for r in range(batch)])
    assert mx.array_equal(batched, single).item()


@pytest.mark.parametrize(
    "rows,accepted,prompt_length,fmt",
    [
        pytest.param(3, 2, 11, "mxfp", id="full-window-3-2-mxfp"),
        pytest.param(6, 3, 11, "mxfp", id="full-window-6-3-mxfp"),
        pytest.param(2, 0, 11, "affine", id="full-window-2-0-affine"),
        pytest.param(2, 0, 2, "mxfp", id="filling-window-2-0-mxfp"),
        pytest.param(6, 3, 2, "affine", id="filling-window-6-3-affine"),
    ],
)
def test_verify_block_matches_token_by_token_decode(
    monkeypatch, rows, accepted, prompt_length, fmt
):
    """An MTP verify block through the fused kernels matches one-token decode
    bitwise for rows < 4 and within FP32 summation rounding (C2) for rows >= 4,
    and after a partial rollback the cache continues accordingly."""
    model = build(
        fmt=fmt, vocab_size=4096
    )  # the vocab head kernel (per-row exact) needs >= 4096 rows
    calls = []
    real = decode_fused.decode_block_verify

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block_verify", counted)
    blocks = []
    real_block = decode_fused.compress_index_block
    monkeypatch.setattr(
        decode_fused,
        "compress_index_block",
        lambda *a: (blocks.append(1), real_block(*a))[1],
    )
    rng = np.random.default_rng(29 + rows)
    prompt = rng.integers(3, 60, prompt_length).tolist()
    tokens = rng.integers(3, 60, rows + 1).tolist()   # confirmed token, drafts, next step
    sequential, verified, accepted_only = (model.make_cache() for _ in range(3))
    for cache in (sequential, verified, accepted_only):
        mx.eval(model(mx.array([prompt]), cache=cache))
    expected = [model(mx.array([[t]]), cache=sequential)[0, -1] for t in tokens[:rows]]
    got = model(mx.array([tokens[:rows]]), cache=verified, n_confirmed=1)
    for j in range(rows):
        if rows < 4:
            assert mx.array_equal(got[0, j], expected[j]).item(), f"row {j}"
        else:
            exp_f = np.asarray(expected[j].astype(mx.float32))
            got_f = np.asarray(got[0, j].astype(mx.float32))
            np.testing.assert_allclose(
                got_f, exp_f, rtol=0, atol=0.05 * float(np.max(np.abs(exp_f)))
            )
    assert len(calls) == model._config.n_layers
    # A full window with enough index keys runs the compressor and indexer once per block.
    assert len(blocks) == (4 if prompt_length == 11 else 0)
    assert model.mtp_partial_rollback(verified, accepted, rows - 1)
    for t in tokens[: accepted + 1]:
        mx.eval(model(mx.array([[t]]), cache=accepted_only))
    assert verified[0].size() == accepted_only[0].size()
    nxt = mx.array([[tokens[accepted + 1]]])
    next_got = model(nxt, cache=verified)
    next_exp = model(nxt, cache=accepted_only)
    if rows < 4:
        assert mx.array_equal(next_got, next_exp).item()
    else:
        exp_f = np.asarray(next_exp.astype(mx.float32))
        got_f = np.asarray(next_got.astype(mx.float32))
        np.testing.assert_allclose(
            got_f, exp_f, rtol=0, atol=0.05 * float(np.max(np.abs(exp_f)))
        )


def test_requests_verified_together_match_their_batched_decode():
    """mtp_verify_rows gives each request logits matching batched decode within
    FP32 summation rounding (C2; kernel choice depends on B*R), and after
    rolling back to the same accepted count the caches continue accordingly."""
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    model = build(vocab_size=4096, dspark_target_layer_ids=(2, 3, 4))
    rng = np.random.default_rng(37)
    # One request with a full window, one still filling it; different positions.
    prompts = [rng.integers(3, 60, 11).tolist(), rng.integers(3, 60, 2).tolist()]
    blocks = [rng.integers(3, 60, 3).tolist() for _ in prompts]

    def prefilled():
        caches = []
        for prompt in prompts:
            cache = model.make_cache()
            mx.eval(model(mx.array([prompt]), cache=cache))
            caches.append(cache)
        return caches

    def batch(rows):
        return [DeepseekV41Cache.merge([rc[i] for rc in rows]) for i in range(len(rows[0]))]

    def decode(cache, column):
        return model(mx.array([[block[column]] for block in blocks]), cache=cache)[:, -1]

    sequential, accepted_only = batch(prefilled()), batch(prefilled())
    expected = [decode(sequential, j) for j in range(3)]
    together = prefilled()
    assert model.mtp_verify_rows_ok(together, 3)
    logits, hidden, together = model.mtp_verify_rows(mx.array(blocks), together)
    assert hidden.shape == (2, 3, 3 * model._config.dim)
    for j, want in enumerate(expected):
        assert mx.array_equal(logits[:, j], want).item(), f"row {j}"
    for cache in together:
        assert model.mtp_partial_rollback(cache, 1, 2)
    for j in range(2):
        decode(accepted_only, j)
    together = batch(together)
    assert all(a.size() == b.size() for a, b in zip(together, accepted_only))
    assert mx.array_equal(decode(together, 2), decode(accepted_only, 2)).item()


def test_mtp_generation_matches_greedy_with_fused_kernels(monkeypatch):
    """DSpark speculation over the fused decode kernels reproduces greedy decoding token for
    token (verify blocks are token-exact, rejected drafts roll back exactly)."""
    from mlx_lm.generate import BatchGenerator

    from omlx.patches.mlx_lm_mtp import batch_generator

    batch_generator.apply()
    model = build(
        vocab_size=4096,
        preserve_mtp=True,
        n_mtp_layers=1,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_markov_rank=32,
    )
    prompt = [3, 4, 5, 6, 7, 8, 9, 10, 11]
    model.configure_mtp(True, 3)
    expected, cache = [], model.make_cache()
    # The generator prefills prompt[:-1] in steps of 4; other prefill chunks round differently.
    for s in range(0, len(prompt) - 1, 4):
        model(mx.array([prompt[s : min(s + 4, len(prompt) - 1)]]), cache=cache)
    ids = mx.array([prompt[-1:]])
    for _ in range(12):
        token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
        expected.append(token)
        ids = mx.array([[token]])
    calls = []
    real = decode_fused.decode_block_verify

    def counted(*args, **kwargs):
        calls.append(args[1].shape[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block_verify", counted)
    generator = BatchGenerator(model, max_tokens=12, prefill_step_size=4, sampler=lambda logits: mx.argmax(logits, -1))
    result = []
    try:
        generator.insert([prompt])
        for _ in range(96):
            _, responses = generator.next()
            result.extend(response.token for response in responses)
            if len(result) >= 12:
                break
    finally:
        generator.close()
    assert calls and max(calls) > 1, "verify blocks must take the fused path"
    assert result[:12] == expected


@pytest.mark.parametrize(
    ("count", "align"),
    [(2, 0), pytest.param(2, 8, id="2-boundary-aligned"), pytest.param(5, 0, id="5-capped-depth")],
)
def test_mtp_generation_of_several_requests_verifies_them_together(monkeypatch, count, align):
    """Each request retains its own anchors and deterministic verify depth in the batch."""
    from mlx_lm.generate import BatchGenerator

    from omlx.patches.mlx_lm_mtp import batch_generator

    batch_generator.apply()
    model = build(
        fmt="affine",
        vocab_size=4096,
        preserve_mtp=True,
        n_mtp_layers=1,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(2, 3, 4),
        dspark_markov_rank=32,
    )
    prompts = [[3 + r + j for j in range(9)] for r in range(0, 9 * count, 9)]
    caches = []
    for prompt in prompts:
        cache = model.make_cache()
        for start in range(0, len(prompt) - 1, 4):
            model(mx.array([prompt[start : start + 4]]), cache=cache)
        caches.append(cache)
    if count == 2:
        expected = []
        for prompt, cache in zip(prompts, caches):
            ids = mx.array([prompt[-1:]])
            tokens = []
            for _ in range(8):
                token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
                tokens.append(token)
                ids = mx.array([[token]])
            expected.append(tokens)
    else:
        batch_cache = [DeepseekV41Cache.merge(list(column)) for column in zip(*caches)]
        logits = model(mx.array([prompt[-1:] for prompt in prompts]), cache=batch_cache)
        first_tokens = mx.argmax(logits[:, -1], axis=-1).tolist()

    model.configure_mtp(True, 3)
    model._omlx_mtp_depth_fixed = True
    together = []
    real = type(model).mtp_verify_rows

    def counted(self, inputs, row_caches):
        together.append(inputs.shape)
        return real(self, inputs, row_caches)

    monkeypatch.setattr(type(model), "mtp_verify_rows", counted)
    model._omlx_mtp_commit_align = align
    anchored = []
    real_jobs = batch_generator._dspark_draft_jobs

    def drafted(jobs):
        anchored.extend(int(state.next_main[0]) == int(committed[-1]) for _, state, _, committed, _ in jobs)
        return real_jobs(jobs)

    monkeypatch.setattr(batch_generator, "_dspark_draft_jobs", drafted)
    def generate(batch):
        together.clear()
        anchored.clear()
        generator = BatchGenerator(
            model,
            max_tokens=8,
            prefill_step_size=4,
            prefill_batch_size=count,
            sampler=lambda logits: mx.argmax(logits, -1),
        )
        try:
            uids = generator.insert(batch)
            result = {uid: [] for uid in uids}
            for _ in range(96):
                _, responses = generator.next()
                for response in responses:
                    result[response.uid].append(response.token)
                if all(len(tokens) >= 8 for tokens in result.values()):
                    break
        finally:
            generator.close()
        assert all(len(result[uid]) == 8 for uid in uids)
        assert any(shape[0] == count for shape in together)
        assert all(rows * width <= decode_fused.MAX_BATCH for rows, width in together)
        assert anchored and all(anchored)
        return [result[uid] for uid in uids], tuple(together)

    tokens, shapes = generate(prompts)
    if count == 2:
        assert tokens == expected
    else:
        assert [row[0] for row in tokens] == first_tokens
        assert (count, decode_fused.MAX_BATCH // count) in shapes
        reversed_tokens, reversed_shapes = generate(prompts[::-1])
        assert reversed_tokens[::-1] == tokens
        assert reversed_shapes == shapes


# Two pipeline ranks run batched Lightning MTP for two requests (rank 0 holds the head and
# the DSpark target layers, rank 1 replays its cycles).
_CLUSTER_MTP_BATCH_RANK = """
import json
import sys

import mlx.core as mx

group = mx.distributed.init(backend="ring", strict=True)
sys.path.insert(0, sys.argv[1])
import test_deepseek_v41_fused_decode as t
from mlx_lm.generate import BatchGenerator
from omlx.cluster.control_plane import RankControlPlane
from omlx.cluster.mtp_sync import ClusterMtpSync
from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan
from omlx.patches.mlx_lm_mtp import batch_generator

batch_generator.apply()
port, rank, limit = int(sys.argv[2]), group.rank(), 12
prompts = [[3 + r + j for j in range(9)] for r in range(0, 18, 9)]

def model():
    return t.build(fmt="affine", vocab_size=4096, preserve_mtp=True, n_mtp_layers=1, dspark_block_size=3,
                   dspark_noise_token_id=2, dspark_target_layer_ids=(3, 4), dspark_markov_rank=32)

full = model()
expected = []
for prompt in prompts:
    tokens, cache = [], full.make_cache()
    full(mx.array([prompt[:-1]]), cache=cache)
    ids = mx.array([prompt[-1:]])
    for _ in range(limit):
        token = int(mx.argmax(full(ids, cache=cache)[0, -1]).item())
        tokens.append(token)
        ids = mx.array([[token]])
    expected.append(tokens)

stage = model()
plan = (PipelineAssignment("a", 0, 3, 5, 1, 0, 0, 1), PipelineAssignment("b", 1, 0, 3, 1, 0, 0, 1))
with install_unequal_pipeline_plan(plan):
    stage.pipeline(group)
stage.configure_mtp(True, 2, verify_only=rank != 0)
together, accepted = [], []
real = type(stage).mtp_verify_rows
def counted(self, inputs, row_caches):
    together.append(int(inputs.shape[0]))
    return real(self, inputs, row_caches)
type(stage).mtp_verify_rows = counted
share_result = ClusterMtpSync.share_cycle_result
def recorded(self, *a):
    out = share_result(self, *a)
    accepted.append(out[0])
    return out
ClusterMtpSync.share_cycle_result = recorded

def oracle_drafts(jobs):
    # Rank 0 drafts each request's true next tokens, with a wrong last draft every third
    # position, so cycles accept and reject.
    for row, state, _, _, _ in jobs:
        i = uids.index(state.uid)
        done = len(row.tokens[0]) - len(prompts[i]) + len(state.queue)
        ids = (expected[i][done : done + state.depth] + [0] * state.depth)[: state.depth]
        if done % 3 == 0:
            ids[-1] = (ids[-1] + 1) % 4096
        state.drafts = mx.array(ids, dtype=mx.uint32)
        state.draft_lps, state.draft_accept_lps = [], []
if rank == 0:
    batch_generator._dspark_draft_jobs = oracle_drafts

with RankControlPlane(rank=rank, world_size=2, host="127.0.0.1", port=port, token="v41-mtp-batch") as plane:
    stage._omlx_cluster_mtp = ClusterMtpSync(rank=rank, control_plane=plane)
    gen = BatchGenerator(stage, max_tokens=limit, prefill_batch_size=len(prompts),
                         sampler=lambda logits: mx.argmax(logits, -1))
    result = {}
    try:
        uids = gen.insert(prompts)
        for _ in range(8 * limit):
            _, responses = gen.next()
            for response in responses:
                result.setdefault(response.uid, []).append(response.token)
            if all(len(result.get(uid, [])) >= limit for uid in uids):
                break
    finally:
        gen.close()
assert [result[uid][:limit] for uid in uids] == expected, (result, expected)
assert together and max(together) == len(prompts), together
assert max(accepted) > 0 and min(accepted) < max(accepted), accepted
print(json.dumps({"rank": rank, "ok": True, "together": len(together)}), flush=True)
"""


@pytest.mark.slow
def test_cluster_mtp_verifies_several_requests_together(tmp_path):
    """Pipeline ranks verify two requests' DSpark blocks in one forward, and each request
    reproduces its own greedy tokens."""
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    run_two_ranks(tmp_path, _CLUSTER_MTP_BATCH_RANK, Path(__file__).parent, port)

# One rank of the cluster decode test below.
_CLUSTER_DECODE_RANK = """
import json
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

group = mx.distributed.init(backend="ring", strict=True)
sys.path.insert(0, sys.argv[1])
import test_deepseek_v41_fused_decode as t
from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan
from omlx.patches.deepseek_v41 import decode_fused, decode_moe
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.language import Block
from omlx.patches.deepseek_v41.loading import tensor_slice
from omlx.patches.deepseek_v41.quantization import QuantizedProjection

rng = np.random.default_rng(11)
prompts = [rng.integers(3, 60, 13 + 2 * r).tolist() for r in range(2)]
x = mx.array(rng.normal(0, 1, (2, 1024)).astype(np.float32)).astype(mx.bfloat16)

def prefill(model):
    rows = []
    for p in prompts:
        cache = model.make_cache()
        mx.eval(model(mx.array([p[:-1]]), cache=cache))
        rows.append(cache)
    return rows

def merged(rows):
    return [DeepseekV41Cache.merge(list(pair)) for pair in zip(*rows)]

# Tensor parallel. Layer 0 sees the same embeddings and KV on every rank, so
# its summed attention output and a MoE fed the same input differ from one
# process only by the summation order. Later layers amplify that rounding on
# this random model.
sums, fused = [], {"decode_block": 0, "decode_block_nb": 0}
real_sum = Block.sum_ranks

def record(self, value):
    out = real_sum(self, value)
    if self.attn._layer == 0:
        sums.append(out.astype(mx.float32).reshape(-1))
    return out

Block.sum_ranks = record
for name in fused:
    def counted(*args, _real=getattr(decode_fused, name), _name=name):
        fused[_name] += 1
        return _real(*args)
    setattr(decode_fused, name, counted)

def tensor_run(model):
    sums.clear()
    singles, batched = prefill(model), merged(prefill(model))
    for token in range(3, 6):
        for cache in singles:
            mx.eval(model(mx.array([[token]]), cache=cache))
        mx.eval(model(mx.array([[token], [token + 1]]), cache=batched))
    block, c = model.layers[0], model._config
    one = decode_moe.fused_decode_moe(block.ffn, x[:1].reshape(1, 1, -1), c)[0]
    both = decode_moe.fused_decode_moe_nb(block.ffn, x, c)[0]
    # Each block sums its attention output, then its MoE output.
    return mx.concatenate(sums[0::2]), block.sum_ranks(one), block.sum_ranks(both)

# 384-wide slices, as 2304-wide experts split over two ranks: not a multiple of 256.
full = t.build(n_heads=16, moe_inter_dim=768)
reference = tensor_run(full)
model = t.build(n_heads=8, o_groups=1, moe_inter_dim=384)
model.load_weights(
    [(k, tensor_slice(k, v, group.rank(), group.size())) for k, v in tree_flatten(full.parameters())],
    strict=True,
)
for block in model.layers:
    block._tensor_group = group
fused = dict.fromkeys(fused, 0)
got = tensor_run(model)
assert fused["decode_block"] and fused["decode_block_nb"], fused
for r, g in zip(reference, got):
    error = (mx.abs(g - r).max() / mx.abs(r.astype(mx.float32)).max()).item()
    assert error < 0.02, error

# Pipeline. Layer 4's MXFP4 wo_b is a layout the fused kernels do not cover,
# so only rank 0's stage [3, 5) lacks fused decode.
def mixed():
    model = t.build()
    att = model.layers[4].attn
    weight = mx.dequantize(
        att.wo_b.weight, att.wo_b.scales, None, group_size=32, bits=8, mode="mxfp8"
    )
    packed, scales = mx.quantize(weight, group_size=32, bits=4, mode="mxfp4")
    att.wo_b = QuantizedProjection(packed, scales, 4, "mxfp4")
    return model

def pipeline_run(model):
    batched = merged(prefill(model))
    outs = []
    for token in range(3, 6):
        outs.append(model(mx.array([[token], [token + 1]]), cache=batched))
        mx.eval(outs[-1])
    return outs

reference = pipeline_run(mixed())
model = mixed()
plan = (
    PipelineAssignment("a", 0, 3, 5, 1, 0, 0, 1),
    PipelineAssignment("b", 1, 0, 3, 1, 0, 0, 1),
)
with install_unequal_pipeline_plan(plan):
    model.pipeline(group)
assert all(mx.array_equal(r, g).item() for r, g in zip(reference, pipeline_run(model)))
print(json.dumps({"rank": group.rank(), "ok": True}), flush=True)
"""


# Two real ranks on one GPU: a rank can hit the Metal timeout on a busy runner.
@pytest.mark.slow
def test_cluster_decode_matches_single_process(tmp_path):
    # Ranks sum their partial outputs, and pipeline stages agree on batched
    # decode even when only one stage's layers support it.
    run_two_ranks(tmp_path, _CLUSTER_DECODE_RANK, Path(__file__).parent)


@_NEEDS_OQH
def test_fp16_oqh_moe():
    model = build(fmt="oqh")
    moe = model.layers[0].ffn
    for role in ("w1", "w2", "w3"):
        proj = getattr(moe.experts, role)
        proj.rscale = proj.rscale.astype(mx.float16)
    c = model._config
    x = mx.array(np.random.default_rng(41).normal(size=(2, c.dim))).astype(mx.bfloat16)
    assert decode_fused.DM.supported(moe, x[:1], c)
    expected = mx.concatenate(
        [decode_fused.DM.fused_decode_moe(moe, row[None, None], c)[0][0] for row in x]
    )
    got = decode_fused.DM.fused_decode_moe_nb(moe, x, c, mma=False)[0]
    assert mx.array_equal(got, expected).item()


@pytest.mark.parametrize("kind", ["toy", "oqel"])
def test_block_faces(kind):
    fmt = (
        pytest.importorskip("omlx_oqel.format").FORMAT
        if kind == "oqel"
        else _ToyMoEFormat()
    )
    bits = 3 if kind == "oqel" else 4
    model = build()
    blk, c = model.layers[0], model._config
    rng = np.random.default_rng(430)
    with testing.verified("deepseek_v41"):
        for mod, cls, stack, roles in (
            (blk.attn, V41FormatLinear, (), ("wq_a", "wkv", "wq_b", "wo_b")),
            (
                blk.ffn.experts,
                V41FormatSwitchLinear,
                (c.n_routed_experts,),
                ("w1", "w2", "w3"),
            ),
            (blk.ffn.shared_experts, V41FormatLinear, (), ("w1", "w2", "w3")),
        ):
            for role in roles:
                p = getattr(mod, role)
                k, n = p.input_dims, p.output_dims
                tensors = {}
                for name, (dims, dtype) in fmt.layout(k, n, bits, 32).items():
                    shape = (*stack, *dims)
                    if dtype == mx.uint32:
                        a = rng.integers(0, 2**32, shape, dtype=np.uint32)
                    elif dtype == mx.bfloat16:
                        a = rng.uniform(0.02, 0.06, shape).astype(np.float32)
                    else:
                        a = rng.integers(118, 124, shape, dtype=np.uint8)
                    tensors[name] = mx.array(a).astype(dtype)
                setattr(mod, role, cls(fmt, bits, 32, k, tensors))
        assert decode_fused.supported(blk, c)
        for cell in ("b1", "b2", "b4", "b8", "r2", "r3", "r4", "r5", "r6"):
            rows = int(cell[1:])
            b, r = (1, rows) if cell[0] == "r" else (rows, 1)
            h = mx.array(
                rng.normal(0, 0.5, (b, r, c.hc_mult, c.dim)).astype(np.float32),
                mx.bfloat16,
            )
            pre = mx.full((b, r, c.hc_mult), 0.25)
            with patch.object(decode_fused, "supported", return_value=False):
                ref = [
                    blk(h[j : j + 1], pre[j : j + 1], DeepseekV41Cache(0), {}, 0, None)
                    for j in range(b)
                ]
                expected = [mx.concatenate(t) for t in zip(*ref)]
            with patch.object(
                decode_fused.DM,
                "dense_faces",
                side_effect=AssertionError("warm block rebound a projection"),
            ):
                if cell == "b1":
                    got = decode_fused.decode_block(
                        blk, h, pre, DeepseekV41Cache(0), {}, 0, c
                    )
                elif cell[0] == "b":
                    got = decode_fused.decode_block_nb(
                        blk,
                        h,
                        pre,
                        [DeepseekV41Cache(0) for _ in range(b)],
                        [{} for _ in range(b)],
                        [0] * b,
                        c,
                    )
                else:
                    ca = DeepseekV41Cache(0)
                    ca._mtp_verify_state = {}
                    got = decode_fused.decode_block_verify(blk, h, pre, ca, {}, 0, c)
            err = []
            for x, y in zip(got, expected):
                assert x.shape == y.shape and x.dtype == y.dtype
                x, y = x.astype(mx.float32), y.astype(mx.float32)
                err.append((mx.max(mx.abs(x - y)) / mx.max(mx.abs(y))).item())
            assert max(err) < 0.05


def test_mtp_does_not_downgrade_single_token_decode():
    model = build(
        preserve_mtp=True,
        n_mtp_layers=1,
        dspark_block_size=5,
        dspark_target_layer_ids=(4,),
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
        dspark_markov_rank=32,
    )
    model.configure_mtp(True)
    blk, c = model.layers[0], model._config
    h = mx.ones((1, 1, c.hc_mult, c.dim), mx.bfloat16)
    pre = mx.full((1, 1, c.hc_mult), 0.25)
    with (
        patch.object(
            decode_fused.DM, "fused_decode_moe", wraps=decode_fused.DM.fused_decode_moe
        ) as single,
        patch.object(
            decode_fused.DM,
            "fused_decode_moe_nb",
            side_effect=AssertionError("batched one-token MoE"),
        ),
    ):
        mx.eval(decode_fused.decode_block(blk, h, pre, DeepseekV41Cache(0), {}, 0, c))
    assert single.call_count == 1


def test_legacy_format_macros_deleted():
    for module, removed in (
        (
            decode_fused.DM,
            (
                "weight_format",
                "format_macros",
                "format_tag",
                "fp8_rows",
                "fp4_rows",
                "aff8_rows",
                "aff16_rows",
                "fp8_mma",
                "aff_mma",
            ),
        ),
        (gemv, ("_HEADER", "_ONE_ROW", "_ROWS_SOURCE")),
    ):
        source = Path(module.__file__).read_text()
        assert [name for name in removed if name in source] == []


def test_block_plan_concurrent_first_launch_and_repeatability():
    model = build()
    blk, c = model.layers[0], model._config
    reference = build().layers[0]
    rng = np.random.default_rng(802)
    h = mx.array(
        rng.normal(size=(8, 1, c.hc_mult, c.dim)).astype(np.float32), mx.bfloat16
    )
    pre = mx.full((8, 1, c.hc_mult), 0.25)
    w = mx.array(rng.normal(size=(256, 4096)).astype(np.float32), mx.bfloat16)
    packed, scales = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")
    x = mx.array(rng.normal(size=(5, 4096)).astype(np.float32), mx.float16)
    mx.eval(h, pre, packed, scales, x)

    def forward(block, b):
        caches = [DeepseekV41Cache(0) for _ in range(b)]
        if b == 1:
            out = decode_fused.decode_block(block, h[:1], pre[:1], caches[0], {}, 0, c)
        else:
            out = decode_fused.decode_block_nb(
                block, h[:b], pre[:b], caches, [{} for _ in caches], [0] * b, c
            )
        y = gemv.mxfp8_gemv(x[:1] if b == 1 else x, packed, scales)
        return (*out, y)

    expected = {b: forward(reference, b) for b in (1, 2, 4, 8)}
    mx.eval(expected)
    barrier = Barrier(2)
    with patch.object(
        decode_fused, "_make_block_plan", wraps=decode_fused._make_block_plan
    ) as bind:

        def worker(batches):
            with mx.stream(mx.new_thread_local_stream(mx.gpu)):
                barrier.wait()
                for _ in range(100):
                    for b in batches:
                        assert all(
                            _same(a, r) for a, r in zip(forward(blk, b), expected[b])
                        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(worker, ((1, 4), (2, 8))))
        assert bind.call_count == 1


@pytest.mark.parametrize("pooled_count", [0, 512, 4096, 32768, 131072])
def test_split_attention_d5(monkeypatch, pooled_count):
    c = config()
    rng = np.random.default_rng(203)
    shape = (1, 1, c.n_heads, c.head_dim)
    q = mx.array(rng.normal(size=shape).astype(np.float32), mx.bfloat16)
    window = pack_activation(
        mx.array(rng.normal(size=(1, 128, c.head_dim)).astype(np.float32))
    )
    # Selection reads a sparse subset of compressed rows at each context length.
    if pooled_count:
        row = mx.array(rng.normal(size=(1, 128, c.head_dim)).astype(np.float32))
        pooled = mx.tile(pack_activation(row, 4, 16, True), (1, pooled_count // 128, 1))
    else:
        pooled = mx.zeros((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8)
    ids = rng.choice(pooled_count, min(97, pooled_count), replace=False).astype(
        np.int32
    )
    wi, ci = mx.arange(128)[None, None], mx.array(ids)[None, None]
    sink = mx.linspace(-3, 3, c.n_heads)
    trig = mx.zeros((c.rope_head_dim // 2,))
    # Observe the attention core just before the BF16, RoPE and act_quant epilogue.
    merge = decode_fused.DL._O_MERGE
    with monkeypatch.context() as patcher:
        patcher.setattr(
            decode_fused.DL,
            "_O_MERGE",
            merge[: merge.index("    float v = float(bfloat16_t(acc / den))")]
            + "    oq[idx] = acc / den;",
        )
        decode_fused.DL.kernel.cache_clear()
        try:
            for mask in (False, True):
                iw = mx.full(wi.shape, -1, mx.int32) if mask else wi
                ic = mx.full(ci.shape, -1, mx.int32) if mask else ci
                got = decode_fused.split_attention(
                    q.flatten(), window, pooled, iw, ic, sink, trig, trig, c
                ).reshape(shape)
                if mask:
                    np.testing.assert_array_equal(
                        np.asarray(got), np.zeros(shape, np.float32)
                    )
                    continue
                args = (
                    q.astype(mx.float32),
                    window,
                    pooled,
                    iw,
                    ic,
                    sink,
                    c.head_dim**-0.5,
                )
                exact = np.asarray(
                    attention_reference(*args, round_probabilities=False)
                )
                rounded = np.asarray(attention_reference(*args))
                norm = np.linalg.norm(exact)
                assert (
                    np.linalg.norm(np.asarray(got) - exact) / norm
                    <= 1.05 * np.linalg.norm(rounded - exact) / norm + 1e-6
                )
        finally:
            decode_fused.DL.kernel.cache_clear()


def test_verify_docs_do_not_promise_exactness():
    import inspect
    from pathlib import Path

    from omlx.patches.deepseek_v41 import language

    for mod in (language, decode_fused):
        text = " ".join(Path(inspect.getfile(mod)).read_text().split())
        assert "token-exactly" not in text
        assert "speculation cannot change greedy output" not in text
        assert "each request gets the result its own" not in text


def test_block_looks_its_plan_up_once(monkeypatch):
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    model = build()
    blk = model.layers[0]
    c = model._config
    h = mx.zeros((1, 1, c.hc_mult, c.dim), mx.bfloat16)
    pre = mx.zeros((1, 1, c.hc_mult), mx.float32)
    mx.eval(blk(h, pre, DeepseekV41Cache(0), {}, 0, None))
    calls = []
    real = decode_fused._block_plan

    def counted(block, cfg):
        calls.append(1)
        return real(block, cfg)

    monkeypatch.setattr(decode_fused, "_block_plan", counted)
    mx.eval(blk(h, pre, DeepseekV41Cache(0), {}, 0, None))
    assert len(calls) == 1


def test_decode_layer_kernel_cache_ignores_rows_within_variant():
    from omlx.formats.mxfp import _dot, _tile
    from omlx.patches.deepseek_v41 import decode_layer

    dot_a, dot_b = _dot(8, 8, 1280), _dot(8, 8, 512)
    tile_a, tile_b = _tile(8), _tile(8)
    dot_bindings = (("A", dot_a), ("B", dot_b))
    tile_bindings = (("A", tile_a), ("B", tile_b))
    k2 = decode_layer.kernel("gemv_fp8_nb", dot_bindings, 2)
    k3 = decode_layer.kernel("gemv_fp8_nb", dot_bindings, 3)
    assert k2 is k3
    k4 = decode_layer.kernel("gemv_fp8_nb", dot_bindings, 4)
    assert k4 is k2
    k5 = decode_layer.kernel("gemv_fp8_nb", dot_bindings, 5)
    k6 = decode_layer.kernel("gemv_fp8_nb", dot_bindings, 6)
    assert k5 is k6
    assert k2 is not k5
    m4 = decode_layer.kernel("gemv_fp8_mma", tile_bindings, 4)
    m5 = decode_layer.kernel("gemv_fp8_mma", tile_bindings, 5)
    m6 = decode_layer.kernel("gemv_fp8_mma", tile_bindings, 6)
    assert m5 is m6
    assert m4 is not m5


def test_mxfp8_face_is_cached():
    from omlx.patches.deepseek_v41 import gemv

    assert gemv._mxfp8_face(512, False) is gemv._mxfp8_face(512, False)
    assert gemv._mxfp8_face(512, True) is gemv._mxfp8_face(512, True)


def test_no_together():
    import inspect

    assert "together" not in inspect.signature(decode_fused.decode_block_nb).parameters


@_NEEDS_OQH
def test_warm_model_warms_decode_moe_and_binds_rotations(monkeypatch):
    model = build(fmt="oqh")
    c = model._config
    # Convert layer 0 routed experts to FormatSwitchLinear(OqhFormat) while
    # leaving layer 1 on legacy OqhSwitchLinear to cover both routes.
    ex0 = model.layers[0].ffn.experts
    with testing.verified("deepseek_v41"):
        for attr in ("w1", "w3", "w2"):
            leg = getattr(ex0, attr)
            mod = oqh_loading.format_module(
                attr,
                {
                    f"{attr}.weight": leg["weight"],
                    f"{attr}.rscale": leg["rscale"],
                    f"{attr}.oqh_signs": leg["oqh_signs"],
                },
            )
            assert isinstance(mod, FormatSwitchLinear)
            setattr(ex0, attr, mod)
        ex0.w3["oqh_signs"] = ex0.w1["oqh_signs"]

    assert all(decode_fused.supported(layer, c) is not None for layer in model.layers)

    # warm_plan(None) is a no-op; warm_plan(plan) warms all 10 face kernels (8 without tiles).
    decode_moe._kernel.cache_clear()
    decode_moe.warm_plan(None)
    assert decode_moe._kernel.cache_info().currsize == 0
    moe_plan0 = decode_moe._plan(model.layers[0].ffn, c)
    assert moe_plan0 is not None
    assert moe_plan0.rot_x is not None and moe_plan0.rot_h is not None
    assert len(moe_plan0.dot_faces) == 6
    assert len(moe_plan0.tile_faces) == 3
    decode_moe.warm_plan(moe_plan0)
    assert decode_moe._kernel.cache_info().currsize == 10
    decode_moe._kernel.cache_clear()
    decode_moe.warm_plan(replace(moe_plan0, tile_faces=()))
    assert decode_moe._kernel.cache_info().currsize == 8

    # Clearing kernel caches on an already-planned model and calling warm_model
    # must re-warm both decode_layer and decode_moe with zero lazy mx.fast.metal_kernel builds.
    decode_fused.DL.kernel.cache_clear()
    decode_moe._kernel.cache_clear()
    decode_fused.warm_model(model)
    assert decode_moe._kernel.cache_info().currsize == 10

    # Rebuilding layer 0's MoE plan plus running B=1 decode, B=2 decode, and
    # B=2 R=3 verify must trigger zero lazy mx.fast.metal_kernel builds and zero
    # per-call formats.input_transform lookups.
    module_cache.clear_cached(model.layers[0].ffn)
    lazy = []
    real_mk = mx.fast.metal_kernel
    prefixes = (
        "v41_faces_",
        "v41_decode_gemv_fp8",
        "v41_decode_wqb_rope",
        "v41_decode_woa",
    )

    def spy_mk(*args, **kwargs):
        name = kwargs.get("name") if "name" in kwargs else (args[0] if args else "")
        if str(name).startswith(prefixes):
            lazy.append(str(name))
        return real_mk(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(mx.fast, "metal_kernel", spy_mk)
        assert decode_moe._plan(model.layers[0].ffn, c) is not None

        it_calls = 0
        real_it = decode_moe.formats.input_transform

        def spy_it(*args, **kwargs):
            nonlocal it_calls
            it_calls += 1
            return real_it(*args, **kwargs)

        mp.setattr(decode_moe.formats, "input_transform", spy_it)
        rng = np.random.default_rng(77)
        h1 = mx.array(
            rng.normal(0, 0.3, (1, 1, c.hc_mult, c.dim)).astype(np.float32), mx.bfloat16
        )
        p1 = mx.full((1, 1, c.hc_mult), 0.25, mx.float32)
        h2 = mx.array(
            rng.normal(0, 0.3, (2, 1, c.hc_mult, c.dim)).astype(np.float32), mx.bfloat16
        )
        p2 = mx.full((2, 1, c.hc_mult), 0.25, mx.float32)
        hv = mx.array(
            rng.normal(0, 0.3, (2, 3, c.hc_mult, c.dim)).astype(np.float32), mx.bfloat16
        )
        pv = mx.full((2, 3, c.hc_mult), 0.25, mx.float32)
        for blk in (model.layers[0], model.layers[1]):
            o1 = decode_fused.decode_block(blk, h1, p1, DeepseekV41Cache(0), {}, 0, c)
            o2 = decode_fused.decode_block_nb(
                blk,
                h2,
                p2,
                [DeepseekV41Cache(0), DeepseekV41Cache(0)],
                [{}, {}],
                [0, 0],
                c,
            )
            ov = decode_fused.decode_block_verify_nb(
                blk,
                hv,
                pv,
                [DeepseekV41Cache(0), DeepseekV41Cache(0)],
                [{}, {}],
                [0, 0],
                c,
            )
            mx.eval(*o1, *o2, *ov)
        assert it_calls == 0
    assert lazy == []

    # Legacy OqhSwitchLinear w1/w3 mismatches (signs, block, dtype) decline _make_plan.
    ffn1 = model.layers[1].ffn
    orig_s3 = ffn1.experts.w3["oqh_signs"]
    try:
        for bad in (
            -orig_s3,
            orig_s3.reshape(-1, 128),
            orig_s3.astype(mx.float16),
        ):
            ffn1.experts.w3.oqh_signs = bad
            assert decode_moe._make_plan(ffn1, c.dim, c.moe_inter_dim) is None
    finally:
        ffn1.experts.w3.oqh_signs = orig_s3
    leg_plan = decode_moe._make_plan(ffn1, c.dim, c.moe_inter_dim)
    assert (
        leg_plan is not None
        and leg_plan.rot_x is not None
        and leg_plan.rot_h is not None
    )


def test_warm_model_handles_none_moe_plan(monkeypatch):
    model = build(fmt="mxfp")
    assert decode_fused.supported(model.layers[0], model._config) is not None
    monkeypatch.setattr(decode_moe, "_plan", lambda *a: None)
    decode_fused.warm_model(model)


@_NEEDS_OQH
def test_warm_model_heterogeneous_moe_key_asymmetric_rot_and_plan_invalidation(
    monkeypatch,
):
    model = build(fmt="oqh")
    c = model._config
    ex0 = model.layers[0].ffn.experts
    with testing.verified("deepseek_v41"):
        for attr in ("w1", "w3", "w2"):
            leg = getattr(ex0, attr)
            mod = oqh_loading.format_module(
                attr,
                {
                    f"{attr}.weight": leg["weight"],
                    f"{attr}.rscale": leg["rscale"],
                    f"{attr}.oqh_signs": leg["oqh_signs"],
                },
            )
            assert isinstance(mod, FormatSwitchLinear)
            setattr(ex0, attr, mod)
        ex0.w3["oqh_signs"] = ex0.w1["oqh_signs"]
    model.layers[1].ffn.experts.w2 = build(fmt="mxfp").layers[1].ffn.experts.w2

    assert all(decode_fused.supported(layer, c) is not None for layer in model.layers)
    decode_moe._kernel.cache_clear()
    decode_fused.warm_model(model)
    assert decode_moe._kernel.cache_info().currsize == 14

    module_cache.clear_cached(model.layers[0].ffn)
    module_cache.clear_cached(model.layers[1].ffn)
    lazy = []
    real_mk = mx.fast.metal_kernel

    def spy_mk(*args, **kwargs):
        name = kwargs.get("name") if "name" in kwargs else (args[0] if args else "")
        if str(name).startswith("v41_faces_"):
            lazy.append(str(name))
        return real_mk(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(mx.fast, "metal_kernel", spy_mk)
        plan0 = decode_moe._plan(model.layers[0].ffn, c)
        plan1 = decode_moe._plan(model.layers[1].ffn, c)
        assert plan0 is not None and plan1 is not None
        assert plan0.rot_x is not None and plan0.rot_h is not None
        assert plan1.rot_x is not None and plan1.rot_h is None
        rng = np.random.default_rng(79)
        x = mx.array(
            rng.normal(0, 0.3, (1, 1, c.dim)).astype(np.float32), mx.bfloat16
        )
        got, _, _ = decode_moe.fused_decode_moe(model.layers[1].ffn, x, c)
        ref = model.layers[1].ffn(x, None)
        mx.eval(got, ref)
        got_f, ref_f = got.astype(mx.float32), ref.astype(mx.float32)
        assert mx.all(mx.isfinite(got_f)).item()
        rel = float(
            mx.linalg.norm(got_f - ref_f) / mx.maximum(mx.linalg.norm(ref_f), 1e-6)
        )
        assert rel < 2e-2
    assert lazy == []

    # Re-aliasing oqh_signs on cached layer 0 ffn must invalidate _plan (depth=2).
    new_s = -ex0.w1["oqh_signs"]
    ex0.w1["oqh_signs"] = new_s
    ex0.w3["oqh_signs"] = new_s
    rebuilt = decode_moe._plan(model.layers[0].ffn, c)
    assert rebuilt is not None and rebuilt.rot_x is not None
    assert rebuilt.rot_x[1][0] is new_s
    ex0.w3["oqh_signs"] = -new_s
    assert decode_moe._plan(model.layers[0].ffn, c) is None


@pytest.mark.parametrize("nb", [4, 10])
@pytest.mark.parametrize("bits", [8, 4])
def test_v41_tile_staged_group_scale_extremes_and_multi_tile(nb, bits):
    k, dim = 128, 16
    # Row 0: s=0 (2^-127), tiny code -> needs unscaled MMA before scaling to avoid FTZ.
    # Rows 1..3: s=254, 246 (8b big=false edge), 247 (8b big=true edge), unit code.
    # Row 4: s=255 (NaN). Row 5: s=127 (1.0).
    # Rows 6..7: s=240 (4b big=false edge), 241 (4b big=true edge), unit code.
    # Row 8: mixed s=[127, 247, 127, 247] within each KS=2 simdgroup (non-zero acc + big=true).
    if bits == 8:
        w_bytes = np.full((dim, k), 0x38, dtype=np.uint8)
        w_bytes[0, :] = 0x01
        row0_expected = float(2.0**-99)
    else:
        w_bytes = np.full((dim, k // 2), 0x22, dtype=np.uint8)
        w_bytes[0, :] = 0x11
        row0_expected = float(2.0**-91)
    w_u32 = mx.array(w_bytes.view(np.uint32))
    sc_np = np.full((dim, k // 32), 127, dtype=np.uint8)
    sc_np[0, :] = 0
    sc_np[1, :] = 254
    sc_np[2, :] = 246
    sc_np[3, :] = 247
    sc_np[4, :] = 255
    sc_np[6, :] = 240
    sc_np[7, :] = 241
    sc_np[8, :] = [127, 247, 127, 247]
    scales = mx.array(sc_np)

    hqs_np = np.ones((nb, k), dtype=np.float32)
    hqs_np[0, :] = float(2.0**30)
    hqs_np[1, :] = float(2.0**-100)
    hqs_np[3, 0:32] = float(2.0**20)
    hqs_np[3, 32:64] = float(2.0**-100)
    hqs_np[3, 64:96] = float(2.0**20)
    hqs_np[3, 96:128] = float(2.0**-100)
    if nb > 8:
        hqs_np[8, :] = float(2.0**30)
        hqs_np[9, :] = float(2.0**-100)
    hqs = mx.array(hqs_np, mx.bfloat16).reshape(nb * k)

    decode_moe._kernel.cache_clear()
    kern = decode_moe._kernel(
        "down_s_nb_mma", (("S2", mxfp._tile(bits)),), False, False, False
    )
    out = kern(
        inputs=[hqs, w_u32, scales],
        template=[("DIM", dim), ("INTER", k), ("NB", nb)],
        grid=(dim // 8 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(nb * dim,)],
        output_dtypes=[mx.bfloat16],
    )[0].reshape(nb, dim)
    mx.eval(out)
    got = np.asarray(out.astype(mx.float32))

    check_hi = (0, 8) if nb > 8 else (0,)
    check_lo = (1, 9) if nb > 8 else (1,)
    for b in check_hi:
        assert got[b, 0] == row0_expected, (bits, nb, b, got[b, 0])
        assert np.isnan(got[b, 4]), (bits, nb, b, got[b, 4])
    for b in check_lo:
        assert got[b, 1] == float(2.0**34), (bits, nb, b, got[b, 1])
        assert got[b, 2] == float(2.0**26), (bits, nb, b, got[b, 2])
        assert got[b, 3] == float(2.0**27), (bits, nb, b, got[b, 3])
        assert got[b, 6] == float(2.0**20), (bits, nb, b, got[b, 6])
        assert got[b, 7] == float(2.0**21), (bits, nb, b, got[b, 7])
    assert got[2, 5] == 128.0
    assert np.isnan(got[2, 4])
    assert got[3, 8] == float(2.0**27), (bits, nb, got[3, 8])


def test_tile_header_omits_group_scale_for_non_mxfp(monkeypatch):
    assert "v41_scale_fma" not in decode_moe.tile_header()
    assert "omlx_v41_group_scale" not in decode_moe.tile_header()
    assert "v41_scale_fma" in decode_moe.tile_header(group_scale=True)

    headers = {}
    real_mk = mx.fast.metal_kernel

    def spy_mk(*args, **kwargs):
        name = kwargs.get("name") if "name" in kwargs else args[0]
        headers[name] = kwargs.get("header", "")
        return real_mk(*args, **kwargs)

    decode_moe._kernel.cache_clear()
    decode_layer.kernel.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(mx.fast, "metal_kernel", spy_mk)
        aff_face = affine.tile_face(4, 64, mx.bfloat16)
        decode_moe._kernel("down_s_nb_mma", (("S2", aff_face),), False, False)
        decode_layer._build_kernel("woa_mma", (("W", mxfp._tile(8)),), False, False, 1)
        decode_moe._kernel("down_s_nb_mma", (("S2", mxfp._tile(8)),), False, False)
        sentinel_face = replace(
            aff_face, key="sentinel_tile", staged_source="// STAGED_SENTINEL"
        )
        decode_moe._kernel("down_s_nb_mma", (("S2", sentinel_face),), False, False)
        decode_moe._kernel(
            "up_s_nb_mma",
            (("S1", mxfp._tile(8)), ("S3", aff_face)),
            False,
            False,
        )

    aff_headers = [
        h for n, h in headers.items() if "down_s_nb_mma_affine_tile" in n
    ]
    dl_headers = [h for n, h in headers.items() if n.startswith("v41_decode_woa_mma")]
    mxfp_headers = [h for n, h in headers.items() if "down_s_nb_mma_mxfp8_tile" in n]
    assert len(aff_headers) == 1 and "v41_scale_fma" not in aff_headers[0]
    assert "omlx_v41_group_scale" not in aff_headers[0]
    assert len(dl_headers) == 1 and "v41_scale_fma" not in dl_headers[0]
    assert len(mxfp_headers) == 1 and "v41_scale_fma" in mxfp_headers[0]
    sentinel_headers = [h for n, h in headers.items() if "sentinel_tile" in n]
    mixed_headers = [
        h
        for n, h in headers.items()
        if "up_s_nb_mma" in n and "mxfp8_tile" in n and "affine_tile" in n
    ]
    assert len(sentinel_headers) == 1 and "STAGED_SENTINEL" not in sentinel_headers[0]
    assert len(mixed_headers) == 1 and "v41_scale_fma" in mixed_headers[0]

    # A Staged face with HAS_GROUP_SCALE=false and no Scale typedef must SFINAE cleanly.
    matrices = Matrices()
    matrices.add("S2", mxfp._tile(8))
    sfinae_decl = """
        struct DummyNoScale {
            static constant constexpr int GROUP = 32;
            struct Staged {
                static constant constexpr bool HAS_GROUP_SCALE = false;
            };
        };
        static_assert(!omlx_v41_group_scale<DummyNoScale>::value, "");
    """
    probe = mx.fast.metal_kernel(
        name="v41_tile_sfinae_no_scale_probe",
        input_names=["x"],
        output_names=["y"],
        header=matrices.header + decode_moe.tile_header(group_scale=True) + sfinae_decl,
        source="y[0] = x[0];",
    )
    out = probe(
        inputs=[mx.array([1.0], mx.float32)],
        grid=(1, 1, 1),
        threadgroup=(1, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(out)
    assert out.item() == 1.0


def test_decode_moe_kernel_ignores_unused_rotation_flags():
    decode_moe._kernel.cache_clear()
    dot_s = mxfp._dot(8, 8, 16)
    dot_r = mxfp._dot(4, 8, 16)
    b_s = (("S1", dot_s), ("S3", dot_s))
    bd_s = (("S2", mxfp._tile(8)),)
    bd = (("R2", dot_r), ("S2", dot_s))
    bd_r = (("R2", dot_r),)
    bu = (("R1", dot_r), ("R3", dot_r), ("S1", dot_s), ("S3", dot_s))
    assert decode_moe._kernel("up_s_nb", b_s, True, True, False) is decode_moe._kernel(
        "up_s_nb", b_s, False, False, False
    )
    assert decode_moe._kernel(
        "down_s_nb_mma", bd_s, True, True, False
    ) is decode_moe._kernel("down_s_nb_mma", bd_s, False, False, False)
    assert decode_moe._kernel("down", bd, True, False, False) is decode_moe._kernel(
        "down", bd, False, False, False
    )
    assert decode_moe._kernel(
        "down_r_nb", bd_r, True, False, False
    ) is decode_moe._kernel("down_r_nb", bd_r, False, False, False)
    assert decode_moe._kernel("down", bd, False, True, False) is not decode_moe._kernel(
        "down", bd, False, False, False
    )
    assert decode_moe._kernel("up", bu, True, False, False) is not decode_moe._kernel(
        "up", bu, False, False, False
    )
