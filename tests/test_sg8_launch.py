# SPDX-License-Identifier: Apache-2.0
"""The stock and bound routes can share launch metadata, but each gets its tensors."""

import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from threading import Barrier
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

from omlx.formats import affine, kernels, testing, transforms
from omlx.formats.linear import FormatLinear, warm_model_dispatch
from omlx.patches import qwen35_verify_qmm as live
from tests.oracles import sg8 as oracle
from tests.test_formats_codes import ByteFormat, _bits_equal, _byte_layer, _layer
from tests.test_formats_tile_dense import _no_decode

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


def _case(
    seed, *, rows=4, k=512, n=1032, bits=4, gs=64, dtype=mx.bfloat16, summed=True
):
    raw = mx.random.normal((n, k), scale=0.08, key=mx.random.key(seed))
    w, s, b = mx.quantize(raw, group_size=gs, bits=bits)
    layer = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(layer)
    layer.group_size, layer.bits, layer.mode = gs, bits, "affine"
    layer.weight = w
    layer.scales, layer.biases = s.astype(mx.float16), b.astype(mx.float32)
    layer.freeze()
    x = mx.random.normal((rows, k), key=mx.random.key(1900 + seed)).astype(dtype)
    sums = oracle.group_sums(x) + seed if summed else None
    expect = oracle.vk_qmm_sg8(
        x, w, layer.scales, layer.biases, group_size=gs, bits=bits, sums=sums
    )
    mx.eval(x, layer.weight, layer.scales, layer.biases, expect)
    if sums is not None:
        mx.eval(sums)
    return layer, x, sums, expect


def _check(route, data):
    layer, x, sums, expect = data
    if route == "stock":
        got = live.run_route(layer, x, "sg8", sums=sums)
    else:
        face = affine.codes_face(
            layer.bits, layer.group_size, layer.scales.dtype, layer.biases.dtype
        )
        got = live.sg8_codes(
            x,
            face,
            (layer.weight, layer.scales, layer.biases),
            n=layer.weight.shape[0],
            group_size=layer.group_size,
            sums=sums,
        )
    assert (got.shape, got.dtype) == (expect.shape, expect.dtype)
    assert mx.array_equal(got.view(mx.uint8), expect.view(mx.uint8)).item()


def test_stock_reuses_warm_geometry_for_new_tensors(monkeypatch):
    a, b = _case(11), _case(12)
    _check("stock", a)

    def repeated(*args):
        pytest.fail("stock recomputed its warm sg8 launch geometry")

    monkeypatch.setattr(live, "_sg8_geometry", repeated)
    _check("stock", b)


@pytest.mark.parametrize("route", ["stock", "bound"])
def test_threaded_sg8_launches_bind_the_actual_arrays_and_geometry(route):
    cases = [
        _case(1),
        _case(2),
        _case(3, summed=False),
        _case(4, rows=5, k=1024, n=1040, bits=5, dtype=mx.float16),
        _case(5, rows=6, gs=32),
    ]
    assert not mx.array_equal(cases[0][-1], cases[1][-1]).item()
    start = Barrier(2)

    def visit(indices):
        start.wait(timeout=20)
        for i in indices:
            _check(route, cases[i])

    with ThreadPoolExecutor(max_workers=2) as workers:
        a = workers.submit(visit, (0, 2, 3, 4, 1, 0))
        b = workers.submit(visit, (1, 4, 3, 2, 0, 1))
        a.result()
        b.result()


def test_stock_launch_constants_and_warm_sources(monkeypatch):
    first, second, other = _case(21), _case(22), _case(23, rows=5, k=1024, n=1040)
    builds, launches, headers = [], [], []
    original_kernel = mx.fast.metal_kernel
    original_header = kernels.Matrices.header.fget

    def header(matrices):
        headers.append(None)
        return original_header(matrices)

    def metal_kernel(**spec):
        kernel = original_kernel(**spec)
        if not spec["name"].startswith("omlx_codes_sg8_"):
            return kernel
        builds.append(spec["source"])

        def record(**launch):
            launches.append(tuple(launch["template"]))
            return kernel(**launch)

        return record

    # Isolate the builders so a warm call from another test cannot hide a build.
    for name, builder in vars(live).items():
        if "sg8" in name and hasattr(builder, "cache_clear"):
            monkeypatch.setattr(live, name, cache(builder.__wrapped__))
    monkeypatch.setattr(kernels, "_FACE_KERNELS", {})
    monkeypatch.setattr(kernels.Matrices, "header", property(header))
    monkeypatch.setattr(mx.fast, "metal_kernel", metal_kernel)

    _check("stock", first)
    first_counts = len(builds), len(headers)
    _check("stock", second)
    assert (len(builds), len(headers)) == first_counts == (1, 1)
    _check("stock", other)
    other_counts = len(builds), len(headers)
    _check("stock", first)
    _check("stock", other)
    assert (len(builds), len(headers)) == other_counts
    assert len(launches) == 5
    assert list(dict(launches[0])) == ["T"], launches[0]
    assert all(args == (("T", first[1].dtype),) for args in launches)
    assert len(builds) == 2


def test_swiglu_reuses_its_warm_launch(monkeypatch):
    """A second swiglu call on new tensors reuses the compiled faces: the
    pair's scalar key (bits, group size, the four dtypes) is cached."""
    gate, up = _case(21)[0], _case(22)[0]
    x = mx.random.normal((4, 512), key=mx.random.key(9021)).astype(mx.bfloat16)
    first = live.vk_swiglu_sg8(x, gate, up)
    mx.eval(first)

    def repeated(*args):
        pytest.fail("swiglu rebuilt the codes faces on a warm launch")

    monkeypatch.setattr(affine, "codes_face", repeated)
    again = live.vk_swiglu_sg8(x, gate, up)
    assert mx.array_equal(first.view(mx.uint8), again.view(mx.uint8)).item()


def test_swiglu_refuses_mismatched_pair():
    """The fused kernel has one bits and group size: a pair that differs is
    refused rather than reading one matrix through the other's face."""
    gate = _case(11)[0]
    up_bits = _case(13, bits=5)[0]
    up_gs = _case(14, gs=32)[0]
    x = mx.ones((4, 512), mx.bfloat16)
    with pytest.raises(ValueError, match="one bits and group size"):
        live.vk_swiglu_sg8(x, gate, up_bits)
    with pytest.raises(ValueError, match="one bits and group size"):
        live.vk_swiglu_sg8(x, gate, up_gs)


def test_verify_swiglu_mixed_format_down_does_not_read_scales(tmp_path):
    import json
    from types import SimpleNamespace

    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    from omlx import formats
    from omlx.formats import testing as fmt_testing
    from omlx.formats.linear import FormatLinear
    from omlx.patches import format_load

    class NoScalesPlugin(formats.QuantFormat):
        mode = "toy_noscales_sg8"
        codes_name = "codes"
        tensors = ("gain",)
        bits = (4,)
        group_sizes = (64,)

        def layout(self, k_dim, n_dim, bits, group_size):
            return {
                "codes": ((n_dim, k_dim * bits // 32), mx.uint32),
                "gain": ((n_dim, k_dim // group_size), None),
            }

        def decode(self, tensors, bits, group_size):
            n_dim = int(tensors["codes"].shape[0])
            k_dim = int(tensors["gain"].shape[1]) * group_size
            return mx.full((n_dim, k_dim), 0.01, dtype=mx.bfloat16)

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "omlx_quant_formats": {NoScalesPlugin.mode: {}},
            }
        )
    )
    k_in, n_mid, n_out = 512, 1024, 256
    gate = nn.QuantizedLinear(k_in, n_mid, bias=False, group_size=64, bits=4)
    up = nn.QuantizedLinear(k_in, n_mid, bias=False, group_size=64, bits=4)
    for idx, layer in enumerate((gate, up)):
        raw = (
            mx.random.normal((n_mid, k_in), key=mx.random.key(50 + idx)) * 0.05
        ).astype(mx.bfloat16)
        w, s, b = mx.quantize(raw, group_size=64, bits=4)
        layer.weight, layer.scales, layer.biases = (
            w,
            s.astype(mx.bfloat16),
            b.astype(mx.bfloat16),
        )
    down_codes = mx.zeros((n_out, n_mid * 4 // 32), dtype=mx.uint32)
    down_gain = mx.ones((n_out, n_mid // 64), dtype=mx.bfloat16)
    mx.eval(gate.parameters(), up.parameters(), down_codes, down_gain)
    with fmt_testing.verified("qwen4_exp"), format_load.loading(tmp_path):
        down = FormatLinear(
            NoScalesPlugin(),
            4,
            64,
            n_mid,
            {"codes": down_codes, "gain": down_gain},
        )
    assert not hasattr(down, "scales")

    live._patch_verify_swiglu()
    verifier = Qwen3_5BatchInvariantForward.__new__(Qwen3_5BatchInvariantForward)
    mlp = SimpleNamespace(gate_proj=gate, up_proj=up, down_proj=down)
    x = (mx.random.normal((1, 4, k_in), key=mx.random.key(99)) * 0.1).astype(
        mx.bfloat16
    )
    mx.eval(x)

    assert live.sg8_swiglu_eligible(gate, up, x) is False
    live.set_verify_qmm_armed(True)
    try:
        assert live.sg8_swiglu_eligible(gate, up, x) is True
        got = verifier._feed_forward(mlp, x)
        mx.eval(got)
    finally:
        live.set_verify_qmm_armed(False)

    expected = down(nn.silu(gate(x)) * up(x))
    mx.eval(expected)
    assert got.shape == expected.shape
    max_diff = mx.abs(got.astype(mx.float32) - expected.astype(mx.float32)).max().item()
    assert max_diff < 1e-2

    x2 = x.reshape(4, k_in)
    with pytest.raises(TypeError):
        live.vk_swiglu_sg8(x2, down, up)
    with pytest.raises(TypeError):
        live.vk_swiglu_sg8(x2, gate, down)
    with pytest.raises(TypeError):
        live.vk_group_sg8(x2, (gate, down))
    assert live.run_route(down, x2, "sg8") is None


def test_warm_model_dispatch_prepares_batched_gdn_verify():
    model = nn.Module()
    model.linear_attn = nn.Module()
    with testing.verified("qwen4_exp"):
        for name, n, bits in (
            ("in_proj_qkv", 4104, 4),
            ("in_proj_z", 1024, 5),
            ("in_proj_b", 48, 5),
            ("in_proj_a", 48, 5),
        ):
            model.linear_attn[name] = _layer(n, 512, bits, 64, mx.bfloat16)
        warm_model_dispatch(
            model,
            dtypes=(mx.bfloat16,),
            prefill_lengths=(),
            decode_batch_sizes=(2, 4),
            mtp_enabled=True,
            verify_rows=(2, 3),
        )
    prefix = "omlx_codes_sg8_k512_n4104_1024_48_48_m"
    assert {
        name
        for (name, *_), kernel in kernels._FACE_KERNELS.items()
        if name.startswith(prefix) and kernel.instances()
    } == {f"{prefix}{m}_g64{s}" for m in (4, 5, 6, 7, 8) for s in ("", "_xs")}


def test_sg8_group_codes_mixed_bits_with_n48(monkeypatch):
    k = 5120
    with testing.verified("qwen4_exp"):
        toy, toy_affine = _byte_layer(k, 48, monkeypatch)
        linears = (
            _layer(10240, k, 4, 64, mx.bfloat16),
            _layer(6144, k, 5, 64, mx.bfloat16),
            _layer(48, k, 5, 64, mx.bfloat16),
            toy,
        )
    x = mx.random.normal((1, 4, k), key=mx.random.key(210)).astype(mx.bfloat16)
    live.set_verify_qmm_armed(True)
    try:
        assert live.sg8_group_eligible(linears, x)
        x2 = x.reshape(4, k)
        operands = [(a.weight, a.scales, a.biases) for a in linears[:-1]]
        for sums in (None, oracle.group_sums(x2) + 1):
            result = live.vk_group_sg8(x2, linears, sums)
            assert len(result) == len(linears)
            for out, layer, op in zip(result, linears, (*operands, toy_affine)):
                expect = oracle.vk_qmm_sg8(
                    x2, *op, group_size=64, bits=layer.bits, sums=sums
                )
                _bits_equal(out, expect)
        live.set_verify_qmm_armed(True, row_exact=True)
        assert not live.sg8_group_eligible(linears, x)
    finally:
        live.set_verify_qmm_armed(False)


@pytest.mark.parametrize("rows", (4, 6, 8))
def test_sg8_swiglu_codes_matches_reference_affine_and_toy_codes(monkeypatch, rows):
    monkeypatch.setattr(FormatLinear, "_decoded", _no_decode)
    k, n = 5120, 1024
    with testing.verified("qwen4_exp"):
        toy, toy_affine = _byte_layer(k, n, monkeypatch)
        gate = _layer(n, k, 5, 64, mx.bfloat16)
    x = mx.random.normal((1, rows, k), key=mx.random.key(42)).astype(mx.bfloat16)
    live.set_verify_qmm_armed(True)
    try:
        assert live.sg8_swiglu_eligible(gate, toy, x)
        x2 = x.reshape(rows, k)
        fused = live.vk_swiglu_sg8(x2, gate, toy)
        live.set_verify_qmm_armed(True, row_exact=True)
        assert not live.sg8_swiglu_eligible(gate, toy, x)
    finally:
        live.set_verify_qmm_armed(False)
    projections = []
    stock = []
    for op, bits in (((gate.weight, gate.scales, gate.biases), 5), (toy_affine, 4)):
        w, s, b = op
        weight = mx.dequantize(
            w, s.astype(mx.float32), b.astype(mx.float32), group_size=64, bits=bits
        )
        projections.append(x2.astype(mx.float32) @ weight.T)
        stock.append(
            mx.quantized_matmul(
                x2, w, s.astype(x.dtype), b.astype(x.dtype), group_size=64, bits=bits
            )
        )
    ref = nn.silu(projections[0]) * projections[1]
    base = nn.silu(stock[0]) * stock[1]
    norm = mx.linalg.norm(ref)
    measured = (mx.linalg.norm(fused.astype(mx.float32) - ref) / norm).item()
    baseline = (mx.linalg.norm(base.astype(mx.float32) - ref) / norm).item()
    assert measured <= 1.05 * baseline + 1e-6


def test_sg8_codes_declines_transformed_format_linear(monkeypatch):
    k, n = 512, 4096
    with testing.verified("qwen4_exp"):
        plain, _ = _byte_layer(k, n, monkeypatch)
        monkeypatch.setattr(
            ByteFormat,
            "input_transform",
            lambda self, layer: transforms.InputTransform(block=64, apply=mx.negative),
        )
        rotated, _ = _byte_layer(k, n, monkeypatch)
    x = mx.ones((1, 4, k), mx.bfloat16)
    live.set_verify_qmm_armed(True)
    try:
        assert live.sg8_swiglu_eligible(plain, plain, x)
        assert live.sg8_group_eligible((plain, plain), x)
        assert not live.sg8_swiglu_eligible(plain, rotated, x)
        assert not live.sg8_group_eligible((rotated, plain), x)
    finally:
        live.set_verify_qmm_armed(False)


def test_sg8_down_consumes_the_group_sums(monkeypatch):
    k, n = 512, 1024
    with testing.verified("qwen4_exp"):
        gate = _layer(n, k, 4, 64, mx.bfloat16)
        down = _layer(n, n, 5, 64, mx.bfloat16)
    x = mx.random.normal((1, 6, k), key=mx.random.key(13)).astype(mx.bfloat16)
    hidden = live.vk_swiglu_sg8(x.reshape(6, k), gate, gate)
    sums = oracle.group_sums(hidden) + 1
    monkeypatch.setattr(live, "group_sums", lambda x: sums)
    want = oracle.vk_qmm_sg8(
        hidden, down.weight, down.scales, down.biases, group_size=64, bits=5, sums=sums
    )
    model = SimpleNamespace(gate_proj=gate, up_proj=gate, down_proj=down)
    live._patch_verify_swiglu()
    verifier = Qwen3_5BatchInvariantForward()
    live.set_verify_qmm_armed(True)
    live.clear_group_sums()
    try:
        got = verifier._feed_forward(model, x)
        _bits_equal(got.reshape(6, n), want)
        assert not getattr(live._ROUTE_ARMED, "sums", None)
    finally:
        live.clear_group_sums()
        live.set_verify_qmm_armed(False)


@pytest.mark.parametrize(
    "nax,rows,sg8",
    [
        (True, 4, False),
        (True, 5, False),
        (True, 6, True),
        (False, 4, True),
        (False, 5, True),
    ],
)
def test_down_sg8_follows_the_nax_row_floor(monkeypatch, nax, rows, sg8):
    k, n = 512, 1024
    with testing.verified("qwen4_exp"):
        gate = _layer(n, k, 4, 64, mx.bfloat16)
        up = _layer(n, k, 4, 64, mx.bfloat16)
        down = _layer(n, n, 5, 64, mx.bfloat16)
    x = mx.random.normal((1, rows, k), key=mx.random.key(31)).astype(mx.bfloat16)
    monkeypatch.setattr(live, "is_nax_available", lambda: nax)
    orig_plan = live._format_sg8_plan
    calls = []

    def spy_plan(linears, x_in, *, grouped, summed):
        calls.append(tuple(linears))
        return orig_plan(linears, x_in, grouped=grouped, summed=summed)

    monkeypatch.setattr(live, "_format_sg8_plan", spy_plan)
    model = SimpleNamespace(gate_proj=gate, up_proj=up, down_proj=down)
    live._patch_verify_swiglu()
    verifier = Qwen3_5BatchInvariantForward()
    live.set_verify_qmm_armed(True)
    try:
        got = verifier._feed_forward(model, x)
        mx.eval(got)
    finally:
        live.set_verify_qmm_armed(False)
    assert got.shape == (1, rows, n)
    assert any(len(call) == 2 and call[0] is gate and call[1] is up for call in calls)
    assert any(len(call) == 1 and call[0] is down for call in calls) is sg8
    hidden = live.vk_swiglu_sg8(x.reshape(rows, k), gate, up)
    want = down(hidden).reshape(got.shape).astype(mx.float32)
    diff = mx.linalg.norm(got.astype(mx.float32) - want)
    assert (diff / mx.linalg.norm(want)).item() < 1e-2


def test_codes_cold_bind_builds_once(monkeypatch):
    k, n = 512, 4120
    with testing.verified("qwen4_exp"):
        a = _layer(n, k, 4, 64, mx.bfloat16)
        b = _layer(1024, k, 5, 64, mx.bfloat16)
    x = mx.ones((4, k), mx.bfloat16)
    monkeypatch.setattr(live, "_codes_graph", cache(live._codes_graph.__wrapped__))
    orig_launch = live._sg8_launch
    calls = []

    def slow_launch(*args, **kwargs):
        calls.append(1)
        time.sleep(0.05)
        return orig_launch(*args, **kwargs)

    monkeypatch.setattr(live, "_sg8_launch", slow_launch)
    start = Barrier(2)

    def bind():
        start.wait(timeout=20)
        return live._format_sg8_plan((a, b), x, grouped=True, summed=False)

    with ThreadPoolExecutor(max_workers=2) as workers:
        f0 = workers.submit(bind)
        f1 = workers.submit(bind)
        res = (f0.result(), f1.result())
    assert len(calls) == 1
    assert res[0] is not None and res[1] is not None
    assert res[0][0] is res[1][0]


def test_warm_prepares_attention_and_swiglu(monkeypatch):
    model = nn.Module()
    model.self_attn = nn.Module()
    model.mlp = nn.Module()
    model.mlp_g128 = nn.Module()
    model.mlp_8b = nn.Module()
    with testing.verified("qwen4_exp"):
        model.self_attn["q_proj"] = _layer(4128, 512, 4, 64, mx.bfloat16)
        model.self_attn["k_proj"] = _layer(1032, 512, 4, 64, mx.bfloat16)
        model.self_attn["v_proj"] = _layer(1032, 512, 4, 64, mx.bfloat16)
        model.mlp["gate_proj"] = _layer(1536, 512, 4, 64, mx.bfloat16)
        model.mlp["up_proj"] = _layer(1536, 512, 4, 64, mx.bfloat16)
        model.mlp["down_proj"] = _layer(1048, 1536, 5, 64, mx.bfloat16)
        model.mlp_g128["gate_proj"] = _layer(1024, 512, 4, 64, mx.bfloat16)
        model.mlp_g128["up_proj"] = _layer(1024, 512, 4, 64, mx.bfloat16)
        model.mlp_g128["down_proj"] = _layer(1064, 1024, 5, 128, mx.bfloat16)
        model.mlp_8b["gate_proj"] = _layer(1536, 512, 8, 64, mx.bfloat16)
        model.mlp_8b["up_proj"] = _layer(1536, 512, 8, 64, mx.bfloat16)
        model.mlp_8b["down_proj"] = _layer(1072, 1536, 5, 64, mx.bfloat16)
        monkeypatch.setattr(live, "is_nax_available", lambda: False)
        warm_model_dispatch(
            model,
            dtypes=(mx.bfloat16,),
            prefill_lengths=(),
            decode_batch_sizes=(2, 4),
            mtp_enabled=True,
            verify_rows=(2, 3),
        )
        nax_model = nn.Module()
        nax_model.mlp = nn.Module()
        nax_model.mlp["gate_proj"] = _layer(1536, 512, 4, 64, mx.bfloat16)
        nax_model.mlp["up_proj"] = _layer(1536, 512, 4, 64, mx.bfloat16)
        nax_model.mlp["down_proj"] = _layer(1056, 1536, 5, 64, mx.bfloat16)
        monkeypatch.setattr(live, "is_nax_available", lambda: True)
        warm_model_dispatch(
            nax_model,
            dtypes=(mx.bfloat16,),
            prefill_lengths=(),
            decode_batch_sizes=(2, 4),
            mtp_enabled=True,
            verify_rows=(2, 3),
        )

    def warmed(prefix):
        return {
            name
            for (name, *_), kernel in kernels._FACE_KERNELS.items()
            if name.startswith(prefix) and kernel.instances()
        }

    qkv = "omlx_codes_sg8_k512_n4128_1032_1032_m"
    assert warmed(qkv) == {
        f"{qkv}{m}_g64{s}" for m in (4, 5, 6, 7, 8) for s in ("", "_xs")
    }
    swiglu = "omlx_codes_sg8_k512_n1536_m"
    assert warmed(swiglu) == {
        f"{swiglu}{m}_g64{s}" for m in (4, 5, 6, 7, 8) for s in ("", "_xs")
    }
    down = "omlx_codes_sg8_k1536_n1048_m"
    assert warmed(down) == {f"{down}{m}_g64_xs" for m in (4, 5, 6, 7, 8)}
    down_nax = "omlx_codes_sg8_k1536_n1056_m"
    assert warmed(down_nax) == {f"{down_nax}{m}_g64_xs" for m in (6, 7, 8)}
    assert not warmed("omlx_codes_sg8_k1024_n1064_m")
    assert not warmed("omlx_codes_sg8_k1536_n1072_m")


def test_warm_skips_groups_without_mtp(monkeypatch):
    model = nn.Module()
    model.mlp = nn.Module()
    with testing.verified("qwen4_exp"):
        model.mlp["gate_proj"] = _layer(1544, 512, 4, 64, mx.bfloat16)
        model.mlp["up_proj"] = _layer(1544, 512, 4, 64, mx.bfloat16)
        monkeypatch.setattr(live, "is_nax_available", lambda: False)
        warm_model_dispatch(
            model,
            dtypes=(mx.bfloat16,),
            prefill_lengths=(),
            decode_batch_sizes=(2, 4),
            mtp_enabled=False,
        )

    warmed = {
        name
        for (name, *_), kernel in kernels._FACE_KERNELS.items()
        if name.startswith("omlx_codes_sg8_k512_n1544_m") and kernel.instances()
    }
    assert not warmed


def test_vk_group_sg8_builds_kernel_once_across_threads(monkeypatch):
    k = 512
    ns = (4136, 1032)
    bits = (4, 5)
    linears = []
    for idx, (n, b) in enumerate(zip(ns, bits)):
        ql = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=b)
        raw = (mx.random.normal((n, k), key=mx.random.key(60 + idx)) * 0.05).astype(
            mx.bfloat16
        )
        w, s, bi = mx.quantize(raw, group_size=64, bits=b)
        ql.weight, ql.scales, ql.biases = (
            w,
            s.astype(mx.bfloat16),
            bi.astype(mx.bfloat16),
        )
        mx.eval(ql.parameters())
        linears.append(ql)
    linears = tuple(linears)
    x2 = mx.random.normal((4, k), key=mx.random.key(65)).astype(mx.bfloat16)
    mx.eval(x2)

    cache_key = ("sg8_group", ns, bits, False, False)
    live._KERNEL_CACHE.pop(cache_key, None)
    orig_mk = mx.fast.metal_kernel
    calls = []

    def slow_mk(*args, **kwargs):
        calls.append(kwargs.get("name") or (args[0] if args else ""))
        time.sleep(0.05)
        return orig_mk(*args, **kwargs)

    monkeypatch.setattr(mx.fast, "metal_kernel", slow_mk)
    start = Barrier(2)

    def run():
        start.wait(timeout=20)
        outs = live.vk_group_sg8(x2, linears)
        mx.eval(*outs)
        return outs

    with ThreadPoolExecutor(max_workers=2) as workers:
        f0 = workers.submit(run)
        f1 = workers.submit(run)
        out0, out1 = f0.result(), f1.result()
    assert len(calls) == 1
    for a, b in zip(out0, out1):
        _bits_equal(a, b)


def test_group_rebinds_changed_sibling():
    k = 512
    with testing.verified("qwen4_exp"):
        linears = (
            _layer(4096, k, 4, 64, mx.bfloat16),
            _layer(1024, k, 5, 64, mx.bfloat16),
        )
    x2 = mx.random.normal((4, k), key=mx.random.key(77)).astype(mx.bfloat16)
    before = live.vk_group_sg8(x2, linears)
    mx.eval(*before)
    linears[1].scales = linears[1].scales * mx.array(2, dtype=linears[1].scales.dtype)
    mx.eval(linears[1].scales)
    after = live.vk_group_sg8(x2, linears)
    mx.eval(*after)
    assert not mx.array_equal(before[1].view(mx.uint8), after[1].view(mx.uint8)).item()
    for out, layer in zip(after, linears):
        expect = oracle.vk_qmm_sg8(
            x2,
            layer.weight,
            layer.scales,
            layer.biases,
            group_size=64,
            bits=layer.bits,
        )
        _bits_equal(out, expect)
