# SPDX-License-Identifier: Apache-2.0
"""MLX's steel sorted gather over a format's runs of eight weights."""

from __future__ import annotations

import logging
import threading
from functools import cache

import mlx.core as mx

from ..patches import m5_gather_qmm_nax as nax
from ..patches.m5_gather_qmm_nax import _read_mlx_headers
from . import Tile, kernels, tile_dense, tuning
from .tuning import DenseTilePolicy

logger = logging.getLogger(__name__)
_lock = threading.Lock()


@cache
def _headers():
    text = _read_mlx_headers(
        (
            "mlx/backend/metal/kernels/steel/gemm/gemm.h",
            "mlx/backend/metal/kernels/quantized_utils.h",
        )
    )
    if text is None:
        logger.warning("MLX steel headers unavailable; sorted format layers use rows")
    return text


_HEADER = r"""
namespace omlx_steel_gather {
constexpr constant int BM = 16;
constexpr constant int BN = 32;
constexpr constant int BK = 32;

// Each of the 64 threads writes 16 weights from one matrix row. A thread
// covers two complete groups at GROUP=8 and part or all of one larger group.
template <typename T, typename F, int K, bool ALIGN_N>
struct WeightLoader {
  using R = typename F::template Runs<K>;
  static constant constexpr int values = 16;
  static constant constexpr int group_width = R::GROUP < values ? R::GROUP : values;
  const R runs;
  const short row;
  threadgroup T* dst;
  int col;

  WeightLoader(const F m, size_t first, short columns, threadgroup T* tile,
               ushort simd, ushort lane) thread
      : runs(m, first + ((ALIGN_N || (simd * 32 + lane) / 2 < columns)
                             ? (simd * 32 + lane) / 2 : 0)),
        row((simd * 32 + lane) / 2),
        dst(tile + row * (BK + 16 / sizeof(T)) + (lane % 2) * values),
        col((lane % 2) * values) {}

  METAL_FUNC void load_unsafe() const thread {
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < values / group_width; ++g) {
      const auto p = runs.params((col + g * group_width) / R::GROUP);
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < group_width / R::RUN; ++r) {
        const short j = g * group_width + r * R::RUN;
        const auto codes = runs.fetch((col + j) / R::RUN);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < R::RUN; ++i) {
          dst[j + i] = T(R::weight(p, codes, int(i)));
        }
      }
    }
  }
  METAL_FUNC void load_safe(short2 shape) const thread {
    if (row < shape.y) {
      load_unsafe();
    } else {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < values; ++i) {
        dst[i] = T(0);
      }
    }
  }
  METAL_FUNC void next() thread { col += BK; }
};

template <typename T, int K, bool ALIGN_N, typename F>
METAL_FUNC void gather(
    const device T* x, F matrix, const device int* offsets, device T* y,
    int rows, int n, int experts, threadgroup T* xs, threadgroup T* ws,
    uint3 tile, ushort simd, ushort lane) {
  if constexpr (omlx_tile_face<F, K>::value) {
    static_assert(K > 0 && K % BK == 0, "steel gather: K is whole 32-wide tiles");
    constexpr int stride = BK + 16 / sizeof(T);
    using MMA = mlx::steel::BlockMMA<
        T, T, BM, BN, BK, 1, 2, false, true, stride, stride>;
    using X = mlx::steel::BlockLoader<T, BM, BK, stride, 1, 64>;
    int row, expert;
    short height;
    if (!schedule_row_tile<BM>(offsets, experts, rows, tile.y, lane,
                               row, expert, height)) {
      return;
    }
    const int col = tile.x * BN;
    const short width = ALIGN_N ? BN : min(BN, n - col);
    MMA mma(simd, lane);
    X a(x + size_t(row) * K, K, xs, simd, lane);
    WeightLoader<T, F, K, ALIGN_N> b(
        matrix, size_t(expert) * n + col, width, ws, simd, lane);
    y += size_t(row) * n + col;
    if (height == BM && (ALIGN_N || width == BN)) {
      gemm_loop_aligned(xs, ws, mma, a, b, K / BK);
      mma.store_result(y, n);
    } else if (ALIGN_N || width == BN) {
      gemm_loop_unaligned<false, true, true>(
          xs, ws, mma, a, b, K / BK, height, width, short(BK));
      mma.store_result_safe(y, n, short2(BN, height));
    } else if (height == BM) {
      gemm_loop_unaligned<true, false, true>(
          xs, ws, mma, a, b, K / BK, height, width, short(BK));
      mma.store_result_safe(y, n, short2(width, BM));
    } else {
      gemm_loop_unaligned<false, false, true>(
          xs, ws, mma, a, b, K / BK, height, width, short(BK));
      mma.store_result_safe(y, n, short2(width, height));
    }
  }
}
}  // namespace omlx_steel_gather
"""

_SOURCE = """
    constexpr int stride = omlx_steel_gather::BK + 16 / sizeof(T);
    threadgroup T xs[omlx_steel_gather::BM * stride];
    threadgroup T ws[omlx_steel_gather::BN * stride];
    omlx_steel_gather::gather<T, K, ALIGN_N>(
        x, w, offsets, y, meta[0], meta[1], meta[2], xs, ws,
        threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""


@cache
def _build(face: Tile):
    header = _headers()
    if header is None:
        return None
    matrices = kernels.Matrices()
    inputs = ["x", *matrices.add("w", face), "offsets", "meta"]
    return mx.fast.metal_kernel(
        name=f"omlx_steel_gather_{face.key}",
        input_names=inputs,
        output_names=["y"],
        header=header + matrices.header + _HEADER,
        source=matrices.declarations + _SOURCE,
    )


def kernel(face: Tile):
    """Build the kernel once, even when two engine threads first need it."""
    with _lock:
        return _build(face)


def launch(mm, x, operands, indices):
    """One 16 × 32 tile per group; MLX schedules rows from expert offsets."""
    rows, _, k = x.shape
    experts, n = operands[0].shape[:2]
    counts = mx.zeros((max(8, experts),), mx.int32).at[indices].add(1)
    offsets = mx.cumsum(counts, inclusive=False)
    meta = mx.array([rows, n, experts], dtype=mx.int32)
    return mm(
        inputs=[x, *operands, offsets, meta],
        template=[("T", x.dtype), ("K", k), ("ALIGN_N", n % 32 == 0)],
        grid=(
            64 * ((n + 31) // 32),
            (rows + 15) // 16 + min(experts, rows),
            1,
        ),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, 1, n)],
        output_dtypes=[x.dtype],
    )[0]


_EXPERT_MATRIX = """
template <typename F>
struct ExpertMatrix {
  static constant constexpr int CONTRACT = F::CONTRACT;
  F matrix;
  size_t first_row;

  template <int K> struct Runs {
    using Reader = typename F::template Runs<K>;
    using Codes = typename Reader::Codes;
    using P = typename Reader::P;
    static constant constexpr int RUN = Reader::RUN, GROUP = Reader::GROUP;
    const Reader reader;

    Runs(ExpertMatrix m, size_t row) : reader(m.matrix, m.first_row + row) {}
    P params(int group) const { return reader.params(group); }
    Codes fetch(int run) const { return reader.fetch(run); }
    static float weight(thread const P& p, thread const Codes& q, int i) {
      return Reader::weight(p, q, i);
    }
  };
};
"""

_BLOCK_SOURCE = """
    const uint2 pos = threadgroup_position_in_grid.xy;
    constexpr uint columns = N / BN * MATRICES;
    const uint block = GX ? pos.y / columns * GX + pos.x : pos.y;
    if (block >= count[0]) return;
    const uint tile = GX ? pos.y % columns : pos.x;
    const uint side = tile / (N / BN);
    const uint4 desc = ((const device uint4*)tiles)[block];
    const uint3 gid = uint3(tile % (N / BN), 0, 0);
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    ExpertMatrix<FACE> matrix = {MATRIX, size_t(desc.y) * N};
    const device T* xp = x + size_t(desc.x) * K;
    device T* yp = y + size_t(desc.x) * (N * MATRICES) + side * N;
"""

_BLOCK_STEEL_SETUP = """
    constexpr int stride = BK + 16 / sizeof(T);
    threadgroup T xs[BM * stride], ws[BN * stride];
"""

_BLOCK_STEEL_PROJECT = """    omlx_steel_dense::dense_steel<T, T, K, BM, BN, BK, WM, WN, true, false, true, READS>(
        xp, matrix, yp, desc.z, N * MATRICES, 0, K / BK, xs, ws, gid, sg, lane);
"""

_BLOCK_STEEL = _BLOCK_STEEL_SETUP + _BLOCK_STEEL_PROJECT
_BLOCK_SHORT_ROWS = "".join(f"""
    if constexpr (BM > {height} && {height} % (8 * WM) == 0 &&
                  {height} % (32 * WM * WN / (BK / READS)) == 0) {{
      if (desc.z <= {height}) {{
{_BLOCK_STEEL_PROJECT.replace("K, BM,", f"K, {height},")}        return;
      }}
    }}
""" for height in (8, 16))

_BLOCK_STEEL_REGISTER = """
    threadgroup float parts[(WM > 1 ? WM - 1 : 1) * BM * BN];
    omlx_steel_dense::register_mma_fp32<T, K, BM, BN, WM>(
        matrix, xp, yp, desc.z, N * MATRICES, parts, gid, sg, lane);
"""

_BLOCK_STEEL_REPLAY_HEADER = (
    tile_dense._COMPENSATED_BF16_HEADER
    + r"""
template <typename T, typename R, int K>
inline bfloat recompute_bf16_dot(thread const R& weights, const device T* x, uint lane) {
  float hi = 0.f, lo = 0.f;
  for (int run = lane; run < K / R::RUN; run += 32) {
    const auto scale = weights.params(run * R::RUN / R::GROUP);
    const auto codes = weights.fetch(run);
    #pragma unroll
    for (int i = 0; i < R::RUN; i++) {
      float a = float(x[run * R::RUN + i]);
      float b = R::weight(scale, codes, i);
      volatile float prod = a * b;
      volatile float total = hi + prod;
      lo += omlx_sum_error(hi, prod, total) + metal::fma(a, b, -prod);
      hi = total;
    }
  }
  #pragma unroll
  for (ushort off = 16; off; off >>= 1) {
    float h = simd_shuffle_xor(hi, off);
    float l = simd_shuffle_xor(lo, off);
    volatile float t = hi + h;
    lo = (lo + l) + omlx_sum_error(hi, h, t);
    hi = t;
  }
  volatile float t = hi + lo;
  uint word = as_type<uint>(float(t));
  if ((word & 0xffffu) == 0x8000u) {
    float err = omlx_sum_error(hi, lo, t);
    if (err != 0.f) return as_type<bfloat>(ushort((word >> 16) + ((word >> 31) == (as_type<uint>(err) >> 31))));
  }
  return bfloat(t);
}
"""
    + tile_dense._STEEL_REGISTER_FUNCTION.substitute(store=r"""      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; ++t) {
        int col = y_col + fm + 8 * t;
        float value = C[t][mt][j];
        float midpoint = as_type<float>((as_type<uint>(value) & 0xffff0000u) | 0x8000u);
        bool near = r < rows && value == midpoint;
        T rounded = T(value);
        uint mask = simd_or(near ? (1u << lane) : 0u);
        while (mask) {
          uint src = ctz(mask);
          R reader(w, size_t(simd_shuffle(col, src)));
          int rr = simd_shuffle(r, src);
          T exact = recompute_bf16_dot<T, R, K>(reader, x + size_t(rr) * K, lane);
          if (lane == src) rounded = exact;
          mask &= mask - 1;
        }
        if (r < rows) y[size_t(r) * n + col] = rounded;
      }""")
)

_BLOCK_PREFETCH = """
    threadgroup T ws[2 * BN * STRIDE];
    omlx_nax_dense::prefetch_tile<T, T, K, BM, BN, BK, WM, STRIDE, 1>(
        matrix, xp, yp, desc.z, N * MATRICES, ws, gid, sg, lane);
"""

_BLOCK_REGISTER_TEMPLATE = """
    threadgroup float4 partials[8 * BM * (BN / 4)];
    omlx_nax_dense::register_tile<T, K, BM, BN, BK, 8, RESIDUAL>(
        matrix, xp, yp, desc.z, N * MATRICES, partials, gid, sg, lane);
"""


_BLOCK_REGISTER = _BLOCK_REGISTER_TEMPLATE.replace("RESIDUAL", "false")
_BLOCK_REGISTER_FP32 = _BLOCK_REGISTER_TEMPLATE.replace("RESIDUAL", "true")


def _block_matrix_source(face_type: str, paired: bool) -> str:
    return _BLOCK_SOURCE.replace("FACE", face_type).replace(
        "{MATRIX,", "{side ? up : gate," if paired else "{gate,"
    )


_BLOCK_SKELETON_TEXT = "\0".join(
    (
        nax._SCAN_HEADER,
        nax._SCAN_SOURCE,
        _EXPERT_MATRIX,
        _block_matrix_source("F", False),
        _block_matrix_source("F", True),
        tile_dense._STEEL_HEADER,
        _BLOCK_STEEL,
        _BLOCK_SHORT_ROWS,
        tile_dense._nax_body(True)[1],
        _BLOCK_PREFETCH,
        _BLOCK_REGISTER,
    )
)
tuning.register_skeleton("sorted_gather", _BLOCK_SKELETON_TEXT)
_BLOCK_STEEL_REGISTER_TEXT = "\0".join(
    (_BLOCK_SKELETON_TEXT, tile_dense._STEEL_REGISTER_HEADER, _BLOCK_STEEL_REGISTER)
)
tuning.register_skeleton(
    "sorted_gather", _BLOCK_STEEL_REGISTER_TEXT, variant="steel_register_fp32"
)
_BLOCK_STEEL_REPLAY_TEXT = "\0".join(
    (_BLOCK_SKELETON_TEXT, _BLOCK_STEEL_REPLAY_HEADER, _BLOCK_STEEL_REGISTER)
)
tuning.register_skeleton(
    "sorted_gather", _BLOCK_STEEL_REPLAY_TEXT, variant="steel_register_replay"
)
_BLOCK_BF16_TEXT = _BLOCK_SKELETON_TEXT + "\0" + tile_dense._NAX_BF16_HEADER
tuning.register_skeleton("sorted_gather", _BLOCK_BF16_TEXT, variant="register_bf16")
_BLOCK_FP32_TEXT = _BLOCK_BF16_TEXT + "\0" + _BLOCK_REGISTER_FP32
tuning.register_skeleton("sorted_gather", _BLOCK_FP32_TEXT, variant="register_fp32")


def _block_name(
    face: Tile, schedule: str, interleaved: bool, paired: bool, short_rows: bool
) -> str:
    tag = "_short" if short_rows else ""
    return (
        f"omlx_gather_block_{schedule}_{int(interleaved)}_{int(paired)}"
        f"_{face.key}{tag}"
    )


def _block_schedule(policy: DenseTilePolicy) -> str:
    schedule = policy.skeleton_variant or policy.sched
    if policy.backend == "steel" and schedule not in (
        "steel_register_fp32",
        "steel_register_replay",
    ):
        return "steel"
    return schedule


def block_kernel_name(face: Tile, policy: DenseTilePolicy, paired: bool) -> str:
    """Return the Metal kernel name for a sorted block gather launch."""
    schedule = _block_schedule(policy)
    short = schedule == "steel" and policy.bm > 8
    return _block_name(face, schedule, policy.interleaved_weights, paired, short)


@cache
def _build_blocks(face, schedule, interleaved, paired, short_rows):
    matrices = kernels.Matrices()
    inputs = ["x", *matrices.add("gate", face)]
    if paired:
        inputs.extend(matrices.add("up", face))
    if schedule in ("steel_register_fp32", "steel_register_replay"):
        headers = _headers()
        body = (
            _BLOCK_STEEL_REPLAY_HEADER
            if schedule == "steel_register_replay"
            else tile_dense._STEEL_REGISTER_HEADER
        )
        call = _BLOCK_STEEL_REGISTER
    elif schedule == "steel":
        headers = _headers()
        body = tile_dense._STEEL_HEADER
        call = (
            _BLOCK_STEEL_SETUP + _BLOCK_SHORT_ROWS + _BLOCK_STEEL_PROJECT
            if short_rows
            else _BLOCK_STEEL
        )
    else:
        headers = tile_dense._nax_headers()
        reduction = "register_bf16" if schedule == "register_fp32" else schedule
        _, body = tile_dense._nax_body(interleaved, reduction)
        call = {
            "prefetch": _BLOCK_PREFETCH,
            "register": _BLOCK_REGISTER,
            "register_bf16": _BLOCK_REGISTER,
            "register_fp32": _BLOCK_REGISTER_FP32,
        }[schedule]
    if headers is None:
        return None
    source = _block_matrix_source(face.type, paired)
    return mx.fast.metal_kernel(
        name=_block_name(face, schedule, interleaved, paired, short_rows),
        input_names=[*inputs, "tiles", "count"],
        output_names=["y"],
        header=headers + matrices.header + body + _EXPERT_MATRIX,
        source=matrices.declarations + source + call,
    )


def block_kernel(face: Tile, policy: DenseTilePolicy, paired: bool):
    """Build a sorted block projection over one matrix or a gate/up pair."""
    schedule = _block_schedule(policy)
    with _lock:
        return _build_blocks(
            face,
            schedule,
            policy.interleaved_weights,
            paired,
            schedule == "steel" and policy.bm > 8,
        )


def launch_blocks(mm, x, operands, indices, policy: DenseTilePolicy, *, stream=None):
    """Project sorted expert blocks into one or two adjacent output matrices."""
    if not 1 <= len(operands) <= 2 or not operands[0] or operands[0][0].ndim != 3:
        raise ValueError("sorted gather requires one or two expert matrices")
    if len(operands) == 2 and any(
        a.shape != b.shape or a.dtype != b.dtype for a, b in zip(*operands, strict=True)
    ):
        raise ValueError("paired expert matrices must have the same layout")
    if x.ndim != 3 or x.shape[1] != 1 or indices.shape != (x.shape[0],):
        raise ValueError("sorted gather requires one input row per expert index")
    rows, _, k = x.shape
    experts, n = operands[0][0].shape[:2]
    bm, bn, bk = policy.bm, policy.bn, policy.bk
    if (
        indices.dtype != mx.uint32
        or x.dtype not in (mx.bfloat16, mx.float16)
        or not 8 <= rows < 2**31
        or not 1 <= experts <= nax._MAX_EXPERTS
        or not n
        or not k
        or n % bn
        or k % bk
        or policy.split_k != 1
    ):
        raise ValueError("unsupported sorted gather geometry")
    kw = {} if stream is None else {"stream": stream}
    tiles, count, max_tiles = nax._tiles(
        nax._get_kernel("scan"), indices, experts, bm, kw
    )
    columns = n // bn * len(operands)
    gx = policy.gx
    threads = 32 * policy.wm * policy.wn
    grid_y = (max_tiles + gx - 1) // gx * columns if gx else max_tiles
    return mm(
        inputs=[x, *(array for matrix in operands for array in matrix), tiles, count],
        template=[
            ("T", x.dtype),
            ("K", k),
            ("N", n),
            ("BM", bm),
            ("BN", bn),
            ("BK", bk),
            ("WM", policy.wm),
            ("WN", policy.wn),
            ("READS", policy.x_nreads),
            ("GX", gx),
            ("MATRICES", len(operands)),
            ("STRIDE", bk + policy.row_pad),
        ],
        grid=((gx or columns) * threads, grid_y, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, 1, n * len(operands))],
        output_dtypes=[x.dtype],
        **kw,
    )[0]
