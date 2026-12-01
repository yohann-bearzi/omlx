# SPDX-License-Identifier: MIT
"""Short V4.1 projections on format Dot and Tile faces."""

from functools import cache

import mlx.core as mx

from ...formats import tile_wide
from ...formats.kernels import Matrices, unrolled_tile_ok
from ...formats.mxfp import _dot, _tile

_EACH = """
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup;
    float acc[M];
    qmv_shared<T, K, M, 1, VPT, false>(W, row, 1, x, lane, acc);
    if (!lane)
        for (int i = 0; i < M; ++i) y[i * N + row] = T(acc[i]);
"""


@cache
def _kernel(face, unrolled):
    matrices = Matrices(unrolled=unrolled)
    inputs = matrices.add("W", face, shared=True)
    return mx.fast.metal_kernel(
        name=f"v41_gemv_each_{face.key}" + ("" if unrolled else "_rolled"),
        input_names=["x", *inputs],
        output_names=["y"],
        source=matrices.declarations + _EACH,
        header=matrices.header,
    )


def project_rows(x, face, tensors, n, *, wide=False):
    """Apply a bound projection to short rows with the V4.1 reduction order."""
    k = x.shape[-1]
    rows = x.size // k
    kernel = (
        tile_wide.sixteen_lane_kernel(face)
        if wide
        else _kernel(face, unrolled_tile_ok(face.vpt, 1, rows))
    )
    return kernel(
        inputs=[x, *tensors],
        template=[("T", x.dtype), ("K", k), ("N", n), ("M", rows)]
        + ([] if wide else [("VPT", face.vpt)]),
        grid=(32, ((n + 7) // 8 * 2) if wide else n, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(*x.shape[:-1], n)],
        output_dtypes=[x.dtype],
    )[0]


@cache
def _mxfp8_face(k, n, wide):
    return _tile(8) if wide else _dot(8, 8, n)


def mxfp8_gemv(x, weight, scales):
    """Return ``mx.quantized_matmul(x, weight, scales, mode="mxfp8")`` within
    FP32 summation rounding (C2; kernel choice depends on row count) for one,
    four or five rows, or None when MLX would pick another kernel."""
    k = x.shape[-1]
    n = weight.shape[0]
    rows = x.shape[-2] if x.ndim > 1 else 1
    if (
        not k
        or not n
        or x.dtype not in (mx.bfloat16, mx.float16)
        or x.size != rows * k
        or weight.ndim != 2
        or weight.dtype != mx.uint32
        or weight.shape[1] * 4 != k
        or scales.shape != (n, k // 32)
        or k % 256
        or mx.default_device() != mx.gpu
    ):
        return None
    if rows == 1:
        # One row per SIMD group pays off for long rows and few outputs; MLX
        # already fills the GPU when the output is wide.
        if n % 8 or n > 8192 or k < 4096:
            return None
    elif rows not in (4, 5):
        return None
    wide = rows != 1
    face = _mxfp8_face(k, n, wide)
    return project_rows(x, face, (weight, scales), n, wide=wide)


def mxfp8_gemv_each(x, weight, scales):
    """Rows of x ([M, K], M <= 8) projected through the one-row MXFP8 Dot face
    within FP32 summation rounding (C2; kernel choice depends on B*R), while
    weights are read once for all rows. None when the layout does not fit."""
    k = x.shape[-1]
    n = weight.shape[0]
    if (
        not k
        or not n
        or x.ndim != 2
        or not 1 <= x.shape[0] <= 8
        or x.dtype not in (mx.bfloat16, mx.float16)
        or weight.ndim != 2
        or weight.dtype != mx.uint32
        or weight.shape[1] * 4 != k
        or scales.shape != (n, k // 32)
        or k % 256
        or n % 8
        or mx.default_device() != mx.gpu
    ):
        return None
    face = _mxfp8_face(k, n, False)
    return project_rows(x, face, (weight, scales), n)
