# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx import formats
from omlx.formats import kernels, testing
from omlx.formats.linear import FormatLinear
from omlx.formats.mxfp import MXFP4, MXFP8
from omlx.patches import moe_verify_gather, qwen35_moe_routed_decode, row_exact_qmv
from omlx.patches.deepseek_v41.quantization import quantize_activation

# The grouped wo_a geometry is also in the D4 census (BF16 in the checkpoint).
_SHAPES = [
    (1280, 5120),
    (512, 5120),
    (32768, 1280),
    (1024, 4096),
    (5120, 8192),
    (4096, 1280),
    (2304, 5120),
    (5120, 2304),
    (25600, 6144),
    (5120, 15360),
]


def _layer(bits, weight, scales):
    layer = nn.Module()
    layer.bits = bits
    layer.group_size = 32
    layer.weight = weight
    layer.scales = scales
    return layer


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
@pytest.mark.parametrize("n,k", _SHAPES)
def test_projection_faces(fmt, bits, n, k):
    rng = np.random.default_rng(k + n)
    codes = rng.integers(0, 1 << bits, (32, k), dtype=np.uint8)
    if bits == 8:
        codes[(codes & 127) == 127] -= 1
    else:
        codes = codes[:, ::2] | (codes[:, 1::2] << 4)
    w = mx.array(codes.view(np.uint32))
    s = mx.array(rng.integers(117, 129, (32, k // 32), dtype=np.uint8))
    ids = mx.array(rng.permutation(n) % 32)
    operands = (w[ids], s[ids])
    layer = _layer(bits, *operands)
    dot = fmt.dot(layer, k, n)
    tile = fmt.tile(layer, k, n)
    assert dot.vpt == (16 if bits == 4 and k % 512 == 0 else 8)

    rows = [0, 7, 15, n - 1]
    ref = mx.dequantize(w, s, bits=bits, group_size=32, mode=fmt.mode, dtype=mx.float32)
    expected = ref[ids[mx.array(rows)]]
    raw = mx.array(rng.standard_normal(k).astype(np.float32))
    for dtype in (mx.bfloat16, mx.float16, mx.float32):
        fp32, rounded = testing.tile_rows(tile, operands, k, rows, dtype)
        np.testing.assert_array_equal(fp32.view(mx.uint32), expected.view(mx.uint32))
        assert mx.array_equal(rounded, expected.astype(dtype)).item()

        x = quantize_activation(raw.astype(dtype))
        ref64 = np.array(ref).astype(np.float64) @ np.array(x.astype(mx.float32))
        y = testing.dot_rows(dot, operands, x.astype(mx.float32), n)
        got = np.array(y)
        want = ref64[np.array(ids)]
        assert np.linalg.norm(got - want) <= 1e-6 * np.linalg.norm(want)
        narrow = testing.dot_rows(dot, operands, x, n)
        assert mx.array_equal(narrow, y.astype(dtype)).item()


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
def test_all_scale_and_element_encodings(fmt, bits):
    codes = np.arange(256, dtype=np.uint8)
    if bits == 4:
        codes &= 15
        codes = codes[::2] | (codes[1::2] << 4)
    k = 256
    weight = mx.array(np.tile(codes.view(np.uint32), (256, 1)))
    scales = mx.array(np.repeat(np.arange(256, dtype=np.uint8)[:, None], k // 32, 1))
    layer = _layer(bits, weight, scales)
    tile = fmt.tile(layer, k, 256)
    got, _ = testing.tile_rows(tile, (weight, scales), k, range(256), mx.float32)
    # MLX Metal flushes E8M0 byte zero and subnormal products to signed zero.
    ref = mx.dequantize(
        weight,
        scales,
        bits=bits,
        group_size=32,
        mode=fmt.mode,
        dtype=mx.float32,
        stream=mx.cpu,
    )
    actual, expected = np.array(got), np.array(ref)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    numbers = ~np.isnan(expected)
    np.testing.assert_array_equal(
        actual.view(np.uint32)[numbers], expected.view(np.uint32)[numbers]
    )


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
def test_face_boundaries(fmt, bits):
    layer = _layer(
        bits, mx.zeros((4, 512 * bits // 32), mx.uint32), mx.zeros((4, 16), mx.uint8)
    )
    for key, value in [
        ("bits", 3),
        ("group_size", 64),
        ("biases", mx.zeros((4, 16))),
        ("scales", layer.scales.astype(mx.float16)),
        ("weight", mx.zeros((4, 1), mx.uint32)),
        ("scales", mx.zeros((2, 16), mx.uint8)),
    ]:
        original = getattr(layer, key, None)
        setattr(layer, key, value)
        assert fmt.dot(layer, 512, 4) is None
        assert fmt.tile(layer, 512, 4) is None
        if original is None:
            delattr(layer, key)
        else:
            setattr(layer, key, original)
    assert fmt.layout(512, 4, bits, 64) is None
    assert fmt.layout(511, 4, bits, 32) is None
    layer = _layer(bits, mx.zeros((1, bits), mx.uint32), mx.zeros((1, 1), mx.uint8))
    assert fmt.tile(layer, 32, 1) is None
    assert fmt.dot(layer, 32, 1) is None


@pytest.mark.parametrize(
    "fmt,bits,word", [(MXFP8, 8, 0x38383838), (MXFP4, 4, 0x22222222)]
)
def test_subnormal_partials_reach_the_reduction(fmt, bits, word):
    k, n = 512, 8
    weight = mx.full((n, k * bits // 32), word, mx.uint32)
    scales = mx.zeros((n, k // 32), mx.uint8)
    dot = fmt.dot(_layer(bits, weight, scales), k, n)
    for value in (2.0**-6, -(2.0**-13)):
        x = quantize_activation(mx.full((k,), value, mx.float32))
        got = testing.dot_rows(dot, (weight, scales), x, n)
        expected = np.full(n, k * value * 2.0**-127, dtype=np.float32)
        np.testing.assert_array_equal(got.view(mx.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("n,k", [(2304, 5120), (5120, 2304)])
def test_expert_row_offsets_and_shared_inputs(n, k):
    weights = mx.full((2, n, k // 8), 0x22222222, mx.uint32)
    scales = mx.broadcast_to(
        mx.array([0, 127], mx.uint8)[:, None, None], (2, n, k // 32)
    )
    operands = (weights, scales)
    layer = _layer(4, *operands)
    dot, tile = MXFP4.dot(layer, k, n), MXFP4.tile(layer, k, n)
    fp32, _ = testing.tile_rows(tile, operands, k, (n - 1, n), mx.float32)
    np.testing.assert_array_equal(
        np.array(fp32.view(mx.uint32))[:, 0], [0x400000, 0x3F800000]
    )
    x = mx.full((2, k), 0.25, mx.float32)
    out = testing.shared_rows(dot, operands, x, 2 * n, rps=3)
    ref = np.repeat([[k * 0.25 * 2.0**-127, k * 0.25]], 2, axis=0).astype(np.float32)
    np.testing.assert_array_equal(np.array(out)[:, [n - 1, n]], ref)


@pytest.mark.parametrize(
    "fmt,bits,word", [(MXFP8, 8, 0x7E7E7E7E), (MXFP4, 4, 0x77777777)]
)
def test_finite_products_with_large_activations(fmt, bits, word):
    k, n = 512, 8
    w = mx.full((n, k * bits // 32), word, mx.uint32)
    s = mx.full((n, k // 32), 32, mx.uint8)
    x = quantize_activation(mx.full((k,), 2.0**126, mx.float32))
    dot = fmt.dot(_layer(bits, w, s), k, n)
    got = testing.dot_rows(dot, (w, s), x, n)
    element = 448 if bits == 8 else 6
    expected = k * element * 2.0 ** (32 - 127) * x[0].item()
    np.testing.assert_array_equal(got, np.full(n, expected, np.float32))


def test_mxfp8_last_simd_block_reads_only_live_groups():
    k, n = 288, 5
    w = mx.full((n, k // 4), 0x38383838, mx.uint32)
    s = mx.full((n, k // 32), 127, mx.uint8)
    layer = _layer(8, w, s)
    x = mx.ones((k,), mx.float32)
    out = testing.dot_rows(MXFP8.dot(layer, k, n), (w, s), x, n, packs=(5, 0))
    np.testing.assert_array_equal(out, np.full(n, k, np.float32))
    assert MXFP4.dot(_layer(4, w[:, ::2], s), k, n) is None


def _mlx_layer(k, n, bits, mode):
    """The quantized linear MLX's own quantization builds."""
    mx.random.seed(0)
    weight = (mx.random.normal((n, k)) * 0.05).astype(mx.float32)
    layer = nn.QuantizedLinear(k, n, bias=False, group_size=32, bits=bits, mode=mode)
    layer.weight, layer.scales = mx.quantize(
        weight, group_size=32, bits=bits, mode=mode
    )
    return layer


def _mlx_switch(experts, k, n, bits, mode):
    """The module MLX's switch layer holds: its mode and a stack's tensors."""
    layers = [_mlx_layer(k, n, bits, mode) for _ in range(experts)]
    stack = nn.Module()
    stack.mode, stack.bits, stack.group_size = mode, bits, 32
    stack.weight = mx.stack([layer.weight for layer in layers])
    stack.scales = mx.stack([layer.scales for layer in layers])
    return stack


@pytest.mark.parametrize("fmt,mode,bits", [(MXFP8, "mxfp8", 8), (MXFP4, "mxfp4", 4)])
def test_a_built_in_mxfp_gives_no_face_to_mlx_s_layer(fmt, mode, bits):
    assert formats.get(mode) is fmt
    assert mode in formats._BUILTIN_MODES
    layer = _mlx_layer(512, 8, bits, mode)
    assert type(layer) is nn.QuantizedLinear
    assert formats.dot(layer, 512, 8) is None
    assert formats.tile(layer, 512, 8) is None
    assert row_exact_qmv._face(layer, mx.ones((1, 512), mx.float32)) is None


@pytest.mark.parametrize("mode,bits", [("mxfp8", 8), ("mxfp4", 4)])
def test_a_built_in_mxfp_gives_no_face_to_unported_routes(mode, bits):
    k, n = 5120, 2304
    layer = _mlx_layer(k, n, bits, mode)
    assert formats.get(mode) is not None
    assert qwen35_moe_routed_decode._projection_dot(layer, k, n) is None
    assert moe_verify_gather.projection(_mlx_switch(2, k, n, bits, mode), k) is None


@pytest.mark.parametrize("fmt,mode,bits", [(MXFP8, "mxfp8", 8), (MXFP4, "mxfp4", 4)])
def test_a_built_in_mxfp_runs_the_layer_a_record_builds(fmt, mode, bits):
    k, n = 512, 8
    rng = np.random.default_rng(k + bits)
    codes = rng.integers(0, 1 << bits, (n, k), dtype=np.uint8)
    if bits == 8:
        codes[(codes & 127) == 127] -= 1
    else:
        codes = codes[:, ::2] | (codes[:, 1::2] << 4)
    weight = mx.array(codes.view(np.uint32))
    scales = mx.array(rng.integers(117, 129, (n, k // 32), dtype=np.uint8))
    with testing.verified("deepseek_v41"):
        layer = FormatLinear(fmt, bits, 32, k, {"weight": weight, "scales": scales})
    assert layer.mode == mode
    assert formats.dot(layer, k, n) is not None
    assert formats.tile(layer, k, n) is not None


def test_a_built_in_mxfp4_without_a_dot_face_runs_its_decode():
    # 256 does not divide K, so the layer keeps no MLX matmul to fall back
    # on (that route passes MLX's biases, which its layout does not keep).
    k, n = 288, 8
    rng = np.random.default_rng(k)
    codes = rng.integers(0, 16, (n, k), dtype=np.uint8)
    codes = codes[:, ::2] | (codes[:, 1::2] << 4)
    weight = mx.array(codes.view(np.uint32))
    scales = mx.array(rng.integers(117, 129, (n, k // 32), dtype=np.uint8))
    # A load registers the built-ins before it builds their layers.
    assert formats.get("mxfp4") is MXFP4
    with testing.verified("deepseek_v41"):
        layer = FormatLinear(MXFP4, 4, 32, k, {"weight": weight, "scales": scales})
    assert formats.dot(layer, k, n) is None
    x = mx.random.normal((1, k)).astype(mx.float32)
    decoded = mx.dequantize(weight, scales, bits=4, group_size=32, mode="mxfp4")
    np.testing.assert_allclose(
        np.array(layer(x)), np.array(x @ decoded.astype(x.dtype).T), rtol=1e-5
    )


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
def test_dot_extreme_scales_mixed_rows_and_short_k(fmt, bits):
    """Extreme E8M0 scales (0, 250, 255), unaligned rows, r=4 fallback, and K < BLOCK."""
    # Stacked MXFP4 accepts K % 32 == 0; MXFP8 accepts K % 32 == 0 at 2D too.
    for k, stacked in ((64, bits == 4), (512, False)):
        n = 10
        rng = np.random.default_rng(700 + bits * 10 + k)
        codes = rng.integers(0, 1 << bits, (n, k), dtype=np.uint8)
        if bits == 8:
            codes[(codes & 127) == 127] -= 1
            word_bytes = codes
        else:
            word_bytes = codes[:, ::2] | (codes[:, 1::2] << 4)
        w = mx.array(word_bytes.view(np.uint32))
        s_np = np.full((n, k // 32), 120, dtype=np.uint8)
        # Rows 0..4 (launch 0) and 5..9 (launch 1, row=5 unaligned to 4):
        # 1,5,9: all tiny (s=0, incl. r=4 boundary); 2: group 0 normal, rest 0;
        # 7: group 0 tiny, rest normal; 3,8: high finite (s=250, s+offset>=255);
        # 4: NaN scale (s=255, r=4 fallback).
        s_np[1, :] = 0
        s_np[2, 1:] = 0
        s_np[3, :] = 250
        s_np[4, :] = 255
        s_np[5, :] = 0
        s_np[7, 0] = 0
        s_np[8, :] = 250
        s_np[9, :] = 0
        s = mx.array(s_np)
        operands = (w[None] if stacked else w, s[None] if stacked else s)
        dot = fmt.dot(_layer(bits, *operands), k, n)
        assert dot is not None
        x_small = mx.full((k,), 2.0**-14, mx.float32)
        got = testing.dot_rows(dot, operands, x_small, n, packs=(5, 0))
        ref_codes = mx.dequantize(
            w,
            mx.full(s.shape, 127, mx.uint8),
            bits=bits,
            group_size=32,
            mode=fmt.mode,
            dtype=mx.float32,
            stream=mx.cpu,
        )
        scale_f64 = np.where(
            s_np == 255, np.nan, np.ldexp(1.0, s_np.astype(np.int32) - 127)
        )
        ref_w = np.array(ref_codes, dtype=np.float64) * np.repeat(scale_f64, 32, axis=1)
        ref = ref_w @ np.array(x_small, dtype=np.float64)
        got_np = np.array(got)
        assert np.isnan(got_np[4])
        finite_rows = (0, 1, 2, 3, 5, 6, 7, 8, 9)
        for row in finite_rows:
            np.testing.assert_allclose(
                got_np[row], np.float32(ref[row]), rtol=1e-4, atol=2.0**-146
            )
        # Direct madd (dot_rows) matches decode+apply (shared_rows) bit-for-bit.
        shared = testing.shared_rows(dot, operands, x_small[None], n, rps=4)[0]
        for row in finite_rows:
            assert np.array_equal(
                np.array(got[row : row + 1].view(mx.uint32)),
                np.array(shared[row : row + 1].view(mx.uint32)),
            )


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
def test_dot_distinct_tiny_row_lifts_max_finite_scale_and_tail_guard(fmt, bits):
    """Distinct tiny-row lift packing (r=0..3), s=254 max finite, and row tail."""
    k, n = 512, 11
    rng = np.random.default_rng(910 + bits)
    codes = rng.integers(0, 1 << bits, (n, k), dtype=np.uint8)
    if bits == 8:
        codes[(codes & 127) == 127] -= 1
        codes[5, :] = 0x38
        word_bytes = codes
    else:
        codes[5, :] = 0x02
        word_bytes = codes[:, ::2] | (codes[:, 1::2] << 4)
    w = mx.array(word_bytes.view(np.uint32))
    s_np = np.full((n, k // 32), 120, dtype=np.uint8)
    # Rows 0..3: four distinct tiny scales within one 4-row simdgroup.
    s_np[0, :] = 0
    s_np[1, :] = 10
    s_np[2, :] = 20
    s_np[3, :] = 30
    # Row 4: s=254 max finite E8M0 scale; Row 5: NaN; Row 6: group-0 tiny only;
    # Row 7: group-0 normal, rest tiny; Rows 8..10: tail tile where row+3 >= n
    # (row 9 stays tiny until the last group so scan depth reaches K // 32 - 1).
    s_np[4, :] = 254
    s_np[5, :] = 255
    s_np[6, 0] = 0
    s_np[7, 1:] = 0
    s_np[8, :] = 0
    s_np[9, :-1] = 0
    s_np[9, -1] = 200
    s_np[10, :] = 12
    s = mx.array(s_np)
    dot = fmt.dot(_layer(bits, w, s), k, n)
    assert dot is not None
    x = mx.full((k,), 2.0**-24, mx.float32)
    got_4 = testing.dot_rows(dot, (w, s), x, 8, packs=(4, 0))
    got_1 = testing.dot_rows(dot, (w, s), x, n, packs=(1, 0))
    shared = testing.shared_rows(dot, (w, s), x[None], n, rps=4)[0]
    ref_codes = mx.dequantize(
        w,
        mx.full(s.shape, 127, mx.uint8),
        bits=bits,
        group_size=32,
        mode=fmt.mode,
        dtype=mx.float32,
        stream=mx.cpu,
    )
    scale_f64 = np.where(
        s_np == 255, np.nan, np.ldexp(1.0, s_np.astype(np.int32) - 127)
    )
    ref = (
        np.array(ref_codes, dtype=np.float64) * np.repeat(scale_f64, 32, axis=1)
    ) @ np.array(x, dtype=np.float64)
    got_np = np.array(got_1)
    assert np.isnan(got_np[5])
    assert np.isnan(np.array(got_4)[5])
    assert np.isnan(np.array(shared)[5])
    finite_rows = tuple(r for r in range(n) if r != 5)
    for row in finite_rows:
        np.testing.assert_allclose(
            got_np[row], np.float32(ref[row]), rtol=1e-4, atol=2.0**-146
        )
        assert np.array_equal(
            np.array(got_1[row : row + 1].view(mx.uint32)),
            np.array(shared[row : row + 1].view(mx.uint32)),
        )
        if row < 8:
            assert np.array_equal(
                np.array(got_4[row : row + 1].view(mx.uint32)),
                np.array(shared[row : row + 1].view(mx.uint32)),
            )


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
def test_dot_mixed_zero_scale_and_ftz_headroom(fmt, bits):
    """scaled_dot preserves s=0 (2^-127), FTZ headroom, s+offset==255, s=254, s=255."""
    k, n = 512, 8
    codes = np.full((n, k), 0x38 if bits == 8 else 0x02, dtype=np.uint8)
    word_bytes = codes if bits == 8 else (codes[:, ::2] | (codes[:, 1::2] << 4))
    w = mx.array(word_bytes.view(np.uint32))
    s_np = np.full((n, k // 32), 127, dtype=np.uint8)
    s_np[0, 0] = 0
    s_np[1, :] = 115
    s_np[2, 0] = 10
    s_np[3, :] = 254
    s_np[4, :] = 255
    s_np[5, :] = 255 - (12 if bits == 8 else 14)
    s_np[7, :] = 0
    s = mx.array(s_np)
    dot = fmt.dot(_layer(bits, w, s), k, n)
    assert dot is not None
    cases = (
        (0, [2.0**120] * 32 + [0.0] * (k - 32), 0.25),
        (1, [2.0**-106] * k, 2.0**-109),
        (2, [0.125] * 32 + [0.0] * (k - 32), 2.0**-115),
        (3, [2.0**-10] * k, 2.0**126),
        (4, [0.0] * k, np.nan),
        (4, [1.0] * k, np.nan),
        (5, [2.0**-20] * k, 2.0 ** (105 if bits == 8 else 103)),
        (5, [0.0] * k, 0.0),
        (7, [2.0**-16] * k, 2.0**-134),
    )
    for row, xv, want in cases:
        x = mx.array(xv, mx.float32)
        got_dot = np.array(testing.dot_rows(dot, (w, s), x, n, packs=(4, 0)))[row]
        got_shared = np.array(testing.shared_rows(dot, (w, s), x[None], n, rps=4)[0])[
            row
        ]
        if np.isnan(want):
            assert np.isnan(got_dot) and np.isnan(got_shared)
        else:
            assert got_dot == np.float32(want)
            assert got_shared == np.float32(want)


@pytest.mark.parametrize("fmt,bits,k", [(MXFP8, 8, 512), (MXFP4, 4, 1024)])
def test_dot_lane_parts_tiny_rows_across_blocks(fmt, bits, k):
    """Placed Lanes(m, row, j) matches stepped cursors for j >= 32 on tiny rows."""
    n = 8
    codes = np.full((n, k), 0x38 if bits == 8 else 0x02, dtype=np.uint8)
    word_bytes = codes if bits == 8 else (codes[:, ::2] | (codes[:, 1::2] << 4))
    w = mx.array(word_bytes.view(np.uint32))
    s_np = np.full((n, k // 32), 127, dtype=np.uint8)
    s_np[0, :] = 0
    s = mx.array(s_np)
    dot = fmt.dot(_layer(bits, w, s), k, n)
    assert dot is not None
    for scale in (1.0, 0.0625):
        x = mx.full((k,), scale, mx.float32)
        stepped, placed = testing.lane_parts(dot, (w, s), x, n)
        assert np.array_equal(
            np.array(stepped.view(mx.uint32)),
            np.array(placed.view(mx.uint32)),
        )


@pytest.mark.parametrize("fmt,bits,k", [(MXFP8, 8, 512), (MXFP4, 4, 1024)])
def test_dot_lanes_non_uniform_row_simdgroup(fmt, bits, k):
    """Lanes(m, row, 0) stays row-local when lanes in a simdgroup hold distinct rows."""
    n = 32
    codes = np.full((n, k), 0x38 if bits == 8 else 0x02, dtype=np.uint8)
    word_bytes = codes if bits == 8 else (codes[:, ::2] | (codes[:, 1::2] << 4))
    w = mx.array(word_bytes.view(np.uint32))
    s_np = np.full((n, k // 32), 127, dtype=np.uint8)
    s_np[0, :] = 0
    s_np[1, :] = 0
    s = mx.array(s_np)
    dot = fmt.dot(_layer(bits, w, s), k, n)
    assert dot is not None
    matrices = kernels.Matrices()
    inputs = ["x", *matrices.add("m", dot)]
    kern = mx.fast.metal_kernel(
        name=f"test_mxfp_nonunif_row_{dot.key}_{k}",
        input_names=inputs,
        output_names=["out"],
        header=matrices.header,
        source=matrices.declarations + f"""
        uint lid = thread_position_in_grid.x;
        using L = typename {dot.type}::template Lanes<{k}>;
        float xt[L::VPT];
        L c(m, lid, 0u);
        auto aux = L::load(x, xt);
        out[lid] = c.finish(0, L::madd(0.0f, c.row(0), xt, aux));
        """,
    )
    x = mx.ones((k,), mx.float32)
    out = kern(
        inputs=[x, w, s],
        grid=(n, 1, 1),
        threadgroup=(n, 1, 1),
        output_shapes=[(n,)],
        output_dtypes=[mx.float32],
    )[0]
    vpt = dot.vpt
    want = np.array([vpt * (2.0**-127)] * 2 + [float(vpt)] * (n - 2), dtype=np.float32)
    assert np.array_equal(np.array(out), want)


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
def test_dot_finish_rows_short_k_and_isolated_tiny_lanes(fmt, bits):
    """K < BLOCK finish_rows clamps lanes >= K/VPT, and each isolated r in 0..3 lifts."""
    k64, n = 64, 7
    codes = np.full((n, k64), 0x38 if bits == 8 else 0x02, dtype=np.uint8)
    wb = codes if bits == 8 else (codes[:, ::2] | (codes[:, 1::2] << 4))
    w64 = mx.array(wb.view(np.uint32))
    s64_np = np.full((n, k64 // 32), 127, dtype=np.uint8)
    s64_np[0, :] = 0
    s64_np[n - 1, :] = 0
    s64 = mx.array(s64_np)
    ops64 = (w64[None], s64[None]) if bits == 4 else (w64, s64)
    dot64 = fmt.dot(_layer(bits, *ops64), k64, n)
    assert dot64 is not None
    limit = 127 - (9 if bits == 8 else 3) - (k64 - 1).bit_length()
    sums = mx.array([1.0, -2.0, 0.5, 4.0, 2.0**-20, -0.25, 0.0, 8.0], mx.float32)
    got64 = np.array(testing.finish_rows(dot64, ops64, k64, n, sums, mx.float32))
    want_tiny = np.array(sums, dtype=np.float32) * np.float32(2.0**-limit)
    want_norm = np.array(sums, dtype=np.float32)
    for row in (0, n - 1):
        for lane in range(32):
            np.testing.assert_array_equal(
                got64[row, lane].view(np.uint32), want_tiny.view(np.uint32)
            )
    for row in range(1, n - 1):
        for lane in range(32):
            np.testing.assert_array_equal(
                got64[row, lane].view(np.uint32), want_norm.view(np.uint32)
            )

    # Each isolated tiny row r in 0..3 within a 4-row tile (and tail row n-1) must lift.
    k = 512
    c512 = np.full((n, k), 0x38 if bits == 8 else 0x02, dtype=np.uint8)
    wb512 = c512 if bits == 8 else (c512[:, ::2] | (c512[:, 1::2] << 4))
    w512 = mx.array(wb512.view(np.uint32))
    x = mx.full((k,), 2.0**-24, mx.float32)
    want_sub = np.float32(k * (2.0**-24) * (2.0**-127))
    for tiny_r in (0, 1, 2, 3, n - 1):
        s_np = np.full((n, k // 32), 127, dtype=np.uint8)
        s_np[tiny_r, :] = 0
        s = mx.array(s_np)
        dot = fmt.dot(_layer(bits, w512, s), k, n)
        assert dot is not None
        got_shared = np.array(testing.shared_rows(dot, (w512, s), x[None], n, rps=4)[0])
        np.testing.assert_allclose(
            got_shared[tiny_r], want_sub, rtol=1e-4, atol=2.0**-146
        )
        if tiny_r < 4:
            got_dot = np.array(testing.dot_rows(dot, (w512, s), x, 4, packs=(4, 0)))
            np.testing.assert_allclose(
                got_dot[tiny_r], want_sub, rtol=1e-4, atol=2.0**-146
            )


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
def test_dot_lift_exact_limit_boundary_and_high_scale(fmt, bits):
    """A row at LIMIT stops lifting, one below lifts, and the high-scale edge stays finite."""
    k, n = 256, 4
    limit = 127 - (9 if bits == 8 else 3) - (k - 1).bit_length()
    codes = np.full((n, k), 0x38 if bits == 8 else 0x02, dtype=np.uint8)
    wb = codes if bits == 8 else (codes[:, ::2] | (codes[:, 1::2] << 4))
    w = mx.array(wb.view(np.uint32))
    s_np = np.full((n, k // 32), 127, dtype=np.uint8)
    s_np[0, :] = limit - 1
    s_np[1, :] = limit
    s = mx.array(s_np)
    dot = fmt.dot(_layer(bits, w, s), k, n)
    assert dot is not None
    sums = mx.array([1.0, -2.0, 0.5, 4.0, 2.0**-20, -0.25, 0.0, 8.0], mx.float32)
    got = np.array(testing.finish_rows(dot, (w, s), k, n, sums, mx.float32))
    lifted = (np.array(sums) * np.float32(0.5)).view(np.uint32)
    flat = np.array(sums).view(np.uint32)
    for lane in range(32):
        np.testing.assert_array_equal(got[0, lane].view(np.uint32), lifted)
        np.testing.assert_array_equal(got[1, lane].view(np.uint32), flat)

    # A zero activation keeps the 255-edge row finite; 254-offset is exact.
    offset = 12 if bits == 8 else 14
    k1, n1 = 256, 1
    unit = 0x38 if bits == 8 else 0x02
    codes1 = np.full((n1, k1), unit, dtype=np.uint8)
    wb1 = codes1 if bits == 8 else (codes1[:, ::2] | (codes1[:, 1::2] << 4))
    w1 = mx.array(wb1.view(np.uint32))
    edge_s = mx.full((n1, k1 // 32), 255 - offset, mx.uint8)
    edge = fmt.dot(_layer(bits, w1, edge_s), k1, n1)
    assert edge is not None
    zero = testing.dot_rows(
        edge, (w1, edge_s), mx.zeros((k1,), mx.float32), 1, packs=(1, 0)
    )
    assert np.array_equal(np.array(zero), np.zeros((1,), np.float32))
    scale_s = mx.full((n1, k1 // 32), 254 - offset, mx.uint8)
    scale = fmt.dot(_layer(bits, w1, scale_s), k1, n1)
    assert scale is not None
    half = mx.full((k1,), 2.0**-10, mx.float32)
    scaled = np.array(testing.dot_rows(scale, (w1, scale_s), half, 1, packs=(1, 0)))
    np.testing.assert_array_equal(scaled, np.array([2.0 ** (125 - offset)], np.float32))

    for rows_n in (1, 2, 3, 4, 5):
        s_tail_np = np.full((rows_n, k // 32), 127, dtype=np.uint8)
        s_tail_np[-1, :] = 0
        s_tail = mx.array(s_tail_np)
        tail = np.full((rows_n, k), 0x38 if bits == 8 else 0x02, dtype=np.uint8)
        wb_tail = tail if bits == 8 else (tail[:, ::2] | (tail[:, 1::2] << 4))
        w_tail = mx.array(wb_tail.view(np.uint32))
        dot_tail = fmt.dot(_layer(bits, w_tail, s_tail), k, rows_n)
        assert dot_tail is not None
        x = mx.full((k,), 2.0**-24, mx.float32)
        want_tiny = np.float32(k * (2.0**-24) * (2.0**-127))
        got_shared = np.array(
            testing.shared_rows(dot_tail, (w_tail, s_tail), x[None], rows_n, rps=4)[0]
        )
        np.testing.assert_allclose(got_shared[-1], want_tiny, rtol=1e-4, atol=2.0**-146)
        got_finish = np.array(
            testing.finish_rows(dot_tail, (w_tail, s_tail), k, rows_n, sums, mx.float32)
        )
        tiny = (np.array(sums) * np.float32(2.0**-limit)).view(np.uint32)
        normal = np.array(sums).view(np.uint32)
        for lane in range(32):
            np.testing.assert_array_equal(got_finish[-1, lane].view(np.uint32), tiny)
            for row in range(rows_n - 1):
                np.testing.assert_array_equal(
                    got_finish[row, lane].view(np.uint32), normal
                )


@pytest.mark.parametrize("fmt,bits", [(MXFP8, 8), (MXFP4, 4)])
def test_dot_hot_path_out_of_line_cold_lift_and_branchless_scale(fmt, bits):
    """Dot keeps cold lift/lower out of line, scaled_dot branchless, and s[] probe."""
    k, n = 512, 8
    w = mx.zeros((n, k * bits // 32), mx.uint32)
    s = mx.full((n, k // 32), 127, mx.uint8)
    dot = fmt.dot(_layer(bits, w, s), k, n)
    assert dot is not None
    src = dot.source
    assert "__attribute__((noinline))\nfloat lower_slow(" in src
    assert "__attribute__((noinline, pure))\nuint compute_lifts(" in src
    sd_start = src.index("inline float scaled_dot(")
    sd_body = src[sd_start : src.index("\n}", sd_start) + 2]
    assert "if (" not in sd_body
    ctor_start = src.index("Lanes(Dot m, size_t row, uint lane)")
    ctor_body = src[
        ctor_start : src.index("static constant constexpr uint LIMIT", ctor_start)
    ]
    assert "(lane < uint(K / VPT)) ? s : first" in ctor_body
    assert "compute_lifts(" in ctor_body
    assert "simd_" not in ctor_body
    assert f"row + 3u < size_t({n})" in src
    assert "row + r < rows" in src
    assert f"row + r < size_t({n})" in src
