# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.formats import testing
from omlx.formats.mxfp import MXFP4, MXFP8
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
