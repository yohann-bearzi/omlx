# SPDX-License-Identifier: Apache-2.0
"""Unified parameterized direct dense prefill skeleton over a format's tile face.

One steel emitter (Apple GPU without tensor units, e.g. M3 Ultra) and one NAX
emitter (Apple GPU with tensor units, e.g. M5 Max), together with the wide and
verify MMA/MSG routes, serve every dense matrix for rows >= 2. There is no MoE
schedule, no expert offsets buffer, and no per-call policy lookup: ``build_plan``
resolves the layer's per-chip schedule once from ``omlx.formats.tuning`` at
construction time.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from dataclasses import replace
from functools import cache, partial
from string import Template
from typing import Any, NamedTuple

import mlx.core as mx

from .. import formats
from ..patches.m5_gather_qmm_nax import _read_mlx_headers
from . import Tile, affine, kernels, tile_wide, tuning, verify_skeleton
from .tuning import DenseTilePolicy, MmaTilePolicy, MsgTilePolicy, ParamStaging

logger = logging.getLogger(__name__)
_lock = threading.Lock()


@cache
def _steel_headers() -> str | None:
    text = _read_mlx_headers(
        (
            "mlx/backend/metal/kernels/steel/gemm/gemm.h",
            "mlx/backend/metal/kernels/quantized_utils.h",
        )
    )
    if text is None:
        logger.warning("MLX steel headers unavailable; dense format prefill decodes")
    return text


@cache
def _nax_headers() -> str | None:
    text = _read_mlx_headers(("mlx/backend/metal/kernels/steel/gemm/nax.h",))
    if text is None:
        logger.warning("MLX NAX headers unavailable; dense format prefill decodes")
    return text


_STEEL_HEADER = r"""
namespace omlx_steel_dense {

template <
    typename T,
    typename F,
    int K,
    int BN,
    int BK,
    int TGP_SIZE,
    bool ALIGN_N,
    bool VEC_STORE,
    bool CACHE_P>
struct WeightLoader {
  using R = typename F::template Runs<K>;
  using P = typename R::P;
  static constant constexpr int values = (BN * BK) / TGP_SIZE;
  static constant constexpr int tpr = values > 0 ? (BK / values) : 1;
  static constant constexpr int group_width =
      R::GROUP < values ? R::GROUP : values;
  static constant constexpr int n_groups =
      group_width > 0 ? (values / group_width) : 0;
  static constant constexpr int runs_per_group = group_width / R::RUN;
  static_assert(
      values > 0 && values * TGP_SIZE == BN * BK && tpr * values == BK,
      "steel loader tile split");
  static_assert(
      n_groups * group_width == values && runs_per_group > 0 &&
          runs_per_group * R::RUN == group_width,
      "steel loader group split");
  static constant constexpr bool can_cache_p =
      CACHE_P && (n_groups == 1) && (R::GROUP > BK) && (R::GROUP % BK == 0);
  static constant constexpr int group_steps =
      R::GROUP > BK ? (R::GROUP / BK) : 1;

  const R runs;
  const short row;
  threadgroup T* dst;
  uint col;
  P cached_p;
  short step_cnt;

  WeightLoader(
      const F m,
      size_t first,
      short columns,
      threadgroup T* tile,
      ushort simd,
      ushort lane,
      int k_start = 0) thread
      : runs(
            m,
            first +
                ((ALIGN_N || int(simd * 32 + lane) / tpr < int(columns))
                     ? int(simd * 32 + lane) / tpr
                     : 0)),
        row(short(int(simd * 32 + lane) / tpr)),
        dst(tile + row * (BK + 16 / sizeof(T)) +
            (int(simd * 32 + lane) % tpr) * values),
        col(uint(k_start) + uint((int(simd * 32 + lane) % tpr) * values)),
        step_cnt(short((k_start % R::GROUP) / BK)) {
    if constexpr (can_cache_p) {
      if (col < uint(K)) {
        cached_p = runs.params(int(col / uint(R::GROUP)));
      }
    }
  }

  template <int... I>
  METAL_FUNC static void store_vec_(
      threadgroup T* p_dst,
      thread const P& p,
      const typename R::Codes codes,
      omlx_ints<I...>) {
    metal::vec<T, R::RUN> v;
    ((v[I] = static_cast<T>(R::weight(p, codes, int(I)))), ...);
    *(threadgroup metal::vec<T, R::RUN>*)p_dst = v;
  }

  METAL_FUNC void load_unsafe() const thread {
    if constexpr (can_cache_p) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < runs_per_group; ++r) {
        const short j = r * R::RUN;
        const auto codes = runs.fetch(int((col + uint(j)) / uint(R::RUN)));
        if constexpr (VEC_STORE) {
          store_vec_(dst + j, cached_p, codes, omlx_iota<R::RUN>());
        } else {
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < R::RUN; ++i) {
            dst[j + i] = T(R::weight(cached_p, codes, int(i)));
          }
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short g = 0; g < n_groups; ++g) {
        const auto p =
            runs.params(int((col + uint(g * group_width)) / uint(R::GROUP)));
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < runs_per_group; ++r) {
          const short j = g * group_width + r * R::RUN;
          const auto codes = runs.fetch(int((col + uint(j)) / uint(R::RUN)));
          if constexpr (VEC_STORE) {
            store_vec_(dst + j, p, codes, omlx_iota<R::RUN>());
          } else {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < R::RUN; ++i) {
              dst[j + i] = T(R::weight(p, codes, int(i)));
            }
          }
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

  METAL_FUNC void next() thread {
    col += uint(BK);
    if constexpr (can_cache_p) {
      ++step_cnt;
      if (step_cnt == group_steps) {
        step_cnt = 0;
        if (col < uint(K)) {
          cached_p = runs.params(int(col / uint(R::GROUP)));
        }
      }
    }
  }
};

template <
    typename T,
    typename U,
    int K,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool ALIGN_N,
    bool VEC_STORE,
    bool CACHE_P,
    int X_NREADS,
    typename F>
METAL_FUNC void dense_steel(
    const device T* x,
    const F matrix,
    device U* y,
    int rows,
    int n,
    int k_start,
    int k_iters,
    threadgroup T* xs,
    threadgroup T* ws,
    uint3 tile,
    ushort simd,
    ushort lane) {
  if constexpr (omlx_tile_face<F, K>::value) {
    static_assert(K > 0 && K % BK == 0, "steel dense: K is whole BK tiles");
    constexpr int TGP = WM * WN * 32;
    constexpr int stride = BK + 16 / sizeof(T);
    using MMA = mlx::steel::BlockMMA<
        T, U, BM, BN, BK, WM, WN, false, true, stride, stride>;
    constexpr short n_reads =
        X_NREADS > 0 ? short(X_NREADS) : short((BM * BK) / TGP);
    constexpr short tcols = n_reads > 0 ? short(BK / n_reads) : short(0);
    constexpr short trows = tcols > 0 ? short(TGP / tcols) : short(0);
    static_assert(
        n_reads > 0 && tcols > 0 && tcols * n_reads == BK,
        "steel loader column tile");
    static_assert(
        trows > 0 && trows * tcols == TGP && BM % trows == 0,
        "steel loader row tile");
    using X = mlx::steel::BlockLoader<T, BM, BK, stride, 1, TGP, 1, n_reads>;
    const int row = int(tile.y) * BM;
    const int col = int(tile.x) * BN;
    const short height = short(metal::min(BM, rows - row));
    const short width = ALIGN_N ? short(BN) : short(metal::min(BN, n - col));
    MMA mma(simd, lane);
    X a(x + size_t(row) * K + k_start, K, xs, simd, lane);
    WeightLoader<T, F, K, BN, BK, TGP, ALIGN_N, VEC_STORE, CACHE_P> b(
        matrix, size_t(col), width, ws, simd, lane, k_start);
    y += size_t(row) * n + col;
    if (height == BM && (ALIGN_N || width == BN)) {
      gemm_loop_aligned(xs, ws, mma, a, b, k_iters);
      mma.store_result(y, n);
    } else if (ALIGN_N || width == BN) {
      gemm_loop_unaligned<false, true, true>(
          xs, ws, mma, a, b, k_iters, height, width, short(BK));
      mma.store_result_safe(y, n, short2(BN, height));
    } else if (height == BM) {
      gemm_loop_unaligned<true, false, true>(
          xs, ws, mma, a, b, k_iters, height, width, short(BK));
      mma.store_result_safe(y, n, short2(width, BM));
    } else {
      gemm_loop_unaligned<false, false, true>(
          xs, ws, mma, a, b, k_iters, height, width, short(BK));
      mma.store_result_safe(y, n, short2(width, height));
    }
  }
}

template <
    typename T,
    int K,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool ALIGN_N,
    bool VEC_STORE,
    bool CACHE_P,
    int X_NREADS,
    int SPLIT_K,
    int K_PART,
    typename F,
    typename U>
METAL_FUNC void dense_entry(
    const device T* x,
    const F matrix,
    device U* y,
    int rows,
    int n,
    threadgroup T* xs,
    threadgroup T* ws,
    uint3 tile,
    ushort simd,
    ushort lane) {
  if constexpr (SPLIT_K > 1) {
    static_assert(
        K > 0 && K % BK == 0 && K_PART > 0 && K_PART % BK == 0,
        "steel dense split_k: K and K_PART are whole BK tiles");
    const int part = int(tile.z);
    const int k_start = part * K_PART;
    const int k_rem = metal::max(0, metal::min(K_PART, K - k_start));
    if (k_rem <= 0) {
      return;
    }
    const size_t out_stride = size_t(rows) * size_t(n);
    dense_steel<
        T, U, K, BM, BN, BK, WM, WN, ALIGN_N, VEC_STORE, CACHE_P, X_NREADS>(
        x, matrix, y + size_t(part) * out_stride, rows, n, k_start, k_rem / BK,
        xs, ws, tile, simd, lane);
  } else {
    dense_steel<
        T, U, K, BM, BN, BK, WM, WN, ALIGN_N, VEC_STORE, CACHE_P, X_NREADS>(
        x, matrix, y, rows, n, 0, K / BK, xs, ws, tile, simd, lane);
  }
}

}  // namespace omlx_steel_dense
"""

_STEEL_SOURCE = """
    int rows = 1;
    for (int d = 0; d < x_ndim - 1; ++d) {
      rows *= x_shape[d];
    }
    constexpr int stride = BK + 16 / sizeof(T);
    threadgroup T xs[BM * stride];
    threadgroup T ws[BN * stride];
    omlx_steel_dense::dense_entry<
        T, K, BM, BN, BK, WM, WN, ALIGN_N, VEC_STORE, CACHE_P, X_NREADS,
        SPLIT_K, K_PART>(
        x, w, y, rows, int(w_weight_shape[0]), xs, ws,
        threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""

_STEEL_REGISTER_FUNCTION = Template(r"""
namespace omlx_steel_dense {
template <typename R, bool GROUPED, typename = void>
struct SteelRunStorage {
  using type = typename R::Codes;
  static constant constexpr bool grouped = false;
};

template <typename R>
struct SteelRunStorage<
    R,
    true,
    omlx_void<decltype(omlx_lvalue<R>().fetch_four(0))>> {
  using type = decltype(omlx_lvalue<R>().fetch_four(0));
  static constant constexpr bool grouped = true;
};

template <typename T>
METAL_FUNC metal::vec<T, 8> load_activation8(const device T* p) {
  const metal::packed_ushort4 lo = *(const device metal::packed_ushort4*)p;
  const metal::packed_ushort4 hi = *(const device metal::packed_ushort4*)(p + 4);
  const metal::vec<T, 4> vlo = as_type<metal::vec<T, 4>>(metal::ushort4(lo));
  const metal::vec<T, 4> vhi = as_type<metal::vec<T, 4>>(metal::ushort4(hi));
  metal::vec<T, 8> out;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 4; ++i) {
    out[i] = vlo[i];
    out[i + 4] = vhi[i];
  }
  return out;
}

template <typename T, int K, int BM, int BN, int WK, typename F>
METAL_FUNC void register_mma_fp32(
    const F w,
    const device T* x,
    device T* y,
    const int rows,
    const int n,
    threadgroup float* Ps,
    const uint3 tile,
    const ushort sg,
    const ushort lane) {
  using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
  using frag_t = typename Frag::frag_type;
  using R = typename F::template Runs<K>;
  using P = typename R::P;
  using Storage = SteelRunStorage<R, R::RUN == 8>;
  constexpr int param_count = R::GROUP < 32 ? 32 / R::GROUP : 1;
  constexpr int BK = 128;
  constexpr short TM = BM / 8;
  constexpr short TN = BN / 8;
  static_assert(TM == 1 || TM == 2, "steel register_fp32: BM is 8 or 16");

  const int row0 = int(tile.y) * BM;
  const int live_rows = metal::min(BM, rows - row0);
  if (live_rows <= 0) {
    return;
  }
  const int y_col = int(tile.x) * BN;
  const short2 coord = Frag::get_coord(lane);
  const short fn = coord.x;
  const short fm = coord.y;

  const device T* xp[TM][2];
  frag_t C[TN][TM];
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; ++mt) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; ++j) {
      const int r = row0 + metal::min(int(8 * mt + fn + j), live_rows - 1);
      xp[mt][j] = x + size_t(r) * size_t(K) + 16 * fm;
    }
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; ++t) {
      C[t][mt] = frag_t(0);
    }
  }
  const bool aligned_x = __builtin_is_aligned(x, sizeof(metal::vec<T, 8>));

  for (int k = int(sg) * BK; k < K; k += WK * BK) {
    typename Storage::type ws[TN][Storage::grouped ? 1 : 4];
    P ps[TN][param_count];
    const uint k_lane = uint(k + 16 * fn);
    const int run0 = int(k_lane >> 3);
    const int grp0 = int(k_lane / uint(R::GROUP));
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; ++t) {
      const R reader(w, size_t(y_col + 8 * t + fm));
      if constexpr (Storage::grouped) {
        ws[t][0] = reader.fetch_four(run0 >> 2);
      } else {
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 4; ++r) ws[t][r] = reader.fetch(run0 + r);
      }
      STEEL_PRAGMA_UNROLL
      for (short g = 0; g < param_count; ++g) ps[t][g] = reader.params(grp0 + g);
    }

    metal::vec<T, 8> xs[TM][2][2];
    if (aligned_x) {
      STEEL_PRAGMA_UNROLL
      for (short mt = 0; mt < TM; ++mt) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 2; ++j) {
          const device T* xr = xp[mt][j] + k;
          xs[mt][j][0] = *(const device metal::vec<T, 8>*)(xr);
          xs[mt][j][1] = *(const device metal::vec<T, 8>*)(xr + 8);
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short mt = 0; mt < TM; ++mt) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 2; ++j) {
          const device T* xr = xp[mt][j] + k;
          xs[mt][j][0] = load_activation8<T>(xr);
          xs[mt][j][1] = load_activation8<T>(xr + 8);
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; ++h) {
      STEEL_PRAGMA_UNROLL
      for (short g = 0; g < 2; ++g) {
        frag_t b[4][TM];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; ++i) {
          const short idx = g * 4 + i;
          STEEL_PRAGMA_UNROLL
          for (short mt = 0; mt < TM; ++mt) {
            b[i][mt] =
                frag_t(float(xs[mt][0][h][idx]), float(xs[mt][1][h][idx]));
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; ++t) {
          const auto c_lo = [&]() {
            if constexpr (Storage::grouped) {
              return ws[t][0].run(h);
            } else {
              return ws[t][h];
            }
          }();
          const auto c_hi = [&]() {
            if constexpr (Storage::grouped) {
              return ws[t][0].run(h + 2);
            } else {
              return ws[t][h + 2];
            }
          }();
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 4; ++i) {
            const short idx = g * 4 + i;
            frag_t a(R::weight(ps[t][8 * h / R::GROUP], c_lo, idx),
                     R::weight(ps[t][8 * (h + 2) / R::GROUP], c_hi, idx));
            STEEL_PRAGMA_UNROLL
            for (short mt = 0; mt < TM; ++mt) {
              Frag::mma(C[t][mt], a, b[i][mt], C[t][mt]);
            }
          }
        }
      }
    }
  }

  if constexpr (WK > 1) {
    constexpr int tile_elems = TN * TM * 2;
    if (sg > 0) {
      threadgroup float* p = Ps + (int(sg) - 1) * tile_elems * 32 + int(lane);
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; ++t) {
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; ++mt) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 2; ++j) {
            p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) {
      return;
    }
    for (int s = 0; s < WK - 1; ++s) {
      const threadgroup float* p = Ps + s * tile_elems * 32 + int(lane);
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; ++t) {
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; ++mt) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 2; ++j) {
            C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
          }
        }
      }
    }
  }

  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; ++mt) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; ++j) {
      const int r = row0 + int(8 * mt + fn + j);
$store
    }
  }
}
}
""")

_STEEL_REGISTER_HEADER = _STEEL_REGISTER_FUNCTION.substitute(
    store=r"""      if (r < rows) {
        device T* yr = y + size_t(r) * size_t(n) + y_col + fm;
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; ++t) {
          yr[8 * t] = static_cast<T>(C[t][mt][j]);
        }
      }"""
)

_STEEL_REGISTER_SOURCE = """
    int rows = 1;
    for (int d = 0; d < x_ndim - 1; ++d) rows *= x_shape[d];
    if constexpr (omlx_tile_face<decltype(w), K>::value) {
      threadgroup float ps[(WM > 1 ? WM - 1 : 1) * BM * BN];
      omlx_steel_dense::register_mma_fp32<T, K, BM, BN, WM>(
          w, x, y, rows, int(w_weight_shape[0]), ps, threadgroup_position_in_grid,
          simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
    }
"""

_STEEL_QMV_HEADER = r"""
namespace omlx_steel_dense {
template <
    typename T,
    int K,
    int BM,
    int BN,
    int BK,
    int WK,
    bool ALIGN_N,
    bool EXACT_M,
    bool PARTIAL_M,
    typename F>
METAL_FUNC void register_qmv_fp32(
    const F w,
    const device T* x,
    device T* y,
    const int rows,
    const constant int* w_shape,
    threadgroup float* sm,
    const uint3 tile,
    const ushort sg,
    const ushort lane) {
  using R = typename F::template Runs<K>;
  constexpr int RPL = BK / 64;
  constexpr int VPT = RPL * 8;
  constexpr int BLOCK = 32 * VPT;
  constexpr int CHUNK = (((K + WK - 1) / WK + BLOCK - 1) / BLOCK) * BLOCK;
  static_assert(
      BM >= 2 && BM <= 4 && (BK == 64 || BK == 128) && WK >= 1 && R::RUN == 8,
      "steel register_qmv_fp32: 2..4 rows, 8-run coalesced block");

  const int n_sg = (WK > 1) ? (int(sg) / WK) : int(sg);
  const int k_sg = (WK > 1) ? (int(sg) % WK) : 0;
  const int col = int(tile.y) * BN + n_sg;
  int row_w = col;
  if constexpr (!ALIGN_N) {
    const int n0 = int(w_shape[0]);
    row_w = (col < n0) ? col : (n0 - 1);
  }
  const R runs(w, size_t(row_w));

  int first = 0;
  int rem = BM;
  if constexpr (!EXACT_M) {
    first = int(tile.x) * BM;
    if constexpr (PARTIAL_M) {
      if (first >= rows) {
        return;
      }
      rem = rows - first;
    }
  }
  const device T* x_base = EXACT_M ? x : (x + size_t(first) * size_t(K));
  const int s1 = PARTIAL_M ? ((1 < rem ? 1 : (rem - 1)) * K) : K;
  const int s2 = (BM >= 3)
      ? (PARTIAL_M ? ((2 < rem ? 2 : (rem - 1)) * K) : (2 * K))
      : 0;
  const int s3 = (BM >= 4)
      ? (PARTIAL_M ? ((3 < rem ? 3 : (rem - 1)) * K) : (3 * K))
      : 0;
  typedef metal::vec<T, 8> Vec8U __attribute__((aligned(alignof(T))));
  float r0 = 0.0f;
  float r1 = 0.0f;
  float r2 = 0.0f;
  float r3 = 0.0f;
  const int lane_k = int(lane) * VPT;
  const int k_start = (WK > 1) ? (k_sg * CHUNK) : 0;
  const int k_end = (WK > 1) ? metal::min(k_start + CHUNK, K) : K;

  for (int k = k_start; k < k_end; k += BLOCK) {
    const int kb = k + lane_k;
    if constexpr (WK > 1 || K % BLOCK != 0) {
      if (kb >= K) {
        break;
      }
    }
    const int run0 = kb >> 3;
    const auto p0 = runs.params(kb / R::GROUP);
    typename R::Codes c[RPL];
    #pragma unroll
    for (int j = 0; j < RPL; ++j) {
      c[j] = runs.fetch(run0 + j);
    }
    #pragma unroll
    for (int j = 0; j < RPL; ++j) {
      typename R::P p = p0;
      if constexpr (R::GROUP < VPT) {
        if (j > 0) {
          p = runs.params((kb + j * 8) / R::GROUP);
        }
      }
      float w8[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        w8[i] = R::weight(p, c[j], i);
      }
      const Vec8U vx0 = *(const device Vec8U*)(x_base + kb + j * 8);
      const Vec8U vx1 = *(const device Vec8U*)(
          PARTIAL_M ? (x_base + s1 + kb + j * 8) : (x_base + K + kb + j * 8));
      Vec8U vx2, vx3;
      if constexpr (BM >= 3) {
        vx2 = *(const device Vec8U*)(
            PARTIAL_M ? (x_base + s2 + kb + j * 8)
                      : (x_base + 2 * K + kb + j * 8));
      }
      if constexpr (BM >= 4) {
        vx3 = *(const device Vec8U*)(
            PARTIAL_M ? (x_base + s3 + kb + j * 8)
                      : (x_base + 3 * K + kb + j * 8));
      }
      float a0 = 0.0f;
      float a1 = 0.0f;
      float a2 = 0.0f;
      float a3 = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        a0 += float(vx0[i]) * w8[i];
        a1 += float(vx1[i]) * w8[i];
        if constexpr (BM >= 3) {
          a2 += float(vx2[i]) * w8[i];
        }
        if constexpr (BM >= 4) {
          a3 += float(vx3[i]) * w8[i];
        }
      }
      r0 += a0;
      r1 += a1;
      if constexpr (BM >= 3) {
        r2 += a2;
      }
      if constexpr (BM >= 4) {
        r3 += a3;
      }
    }
  }

  r0 = metal::simd_sum(r0);
  r1 = metal::simd_sum(r1);
  if constexpr (BM >= 3) {
    r2 = metal::simd_sum(r2);
  }
  if constexpr (BM >= 4) {
    r3 = metal::simd_sum(r3);
  }
  if constexpr (WK == 1) {
    if (lane == 0) {
      const int n = int(w_shape[0]);
      if (ALIGN_N || col < n) {
        const size_t y0 = EXACT_M ? size_t(col) : (size_t(first) * size_t(n) + col);
        y[y0] = static_cast<T>(r0);
        if (!PARTIAL_M || first + 1 < rows) {
          y[y0 + size_t(n)] = static_cast<T>(r1);
        }
        if constexpr (BM >= 3) {
          if (!PARTIAL_M || first + 2 < rows) {
            y[y0 + size_t(2) * size_t(n)] = static_cast<T>(r2);
          }
        }
        if constexpr (BM >= 4) {
          if (!PARTIAL_M || first + 3 < rows) {
            y[y0 + size_t(3) * size_t(n)] = static_cast<T>(r3);
          }
        }
      }
    }
  } else {
    if (lane == 0) {
      const int base = (n_sg * WK + k_sg) * BM;
      sm[base] = r0;
      sm[base + 1] = r1;
      if constexpr (BM >= 3) {
        sm[base + 2] = r2;
      }
      if constexpr (BM >= 4) {
        sm[base + 3] = r3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_sg == 0 && lane == 0) {
      const int n = int(w_shape[0]);
      if (ALIGN_N || col < n) {
        const int base = (n_sg * WK) * BM;
        float t0 = sm[base];
        float t1 = sm[base + 1];
        float t2 = (BM >= 3) ? sm[base + 2] : 0.0f;
        float t3 = (BM >= 4) ? sm[base + 3] : 0.0f;
        #pragma unroll
        for (int s = 1; s < WK; ++s) {
          t0 += sm[base + s * BM];
          t1 += sm[base + s * BM + 1];
          if constexpr (BM >= 3) {
            t2 += sm[base + s * BM + 2];
          }
          if constexpr (BM >= 4) {
            t3 += sm[base + s * BM + 3];
          }
        }
        const size_t y0 = EXACT_M ? size_t(col) : (size_t(first) * size_t(n) + col);
        y[y0] = static_cast<T>(t0);
        if (!PARTIAL_M || first + 1 < rows) {
          y[y0 + size_t(n)] = static_cast<T>(t1);
        }
        if constexpr (BM >= 3) {
          if (!PARTIAL_M || first + 2 < rows) {
            y[y0 + size_t(2) * size_t(n)] = static_cast<T>(t2);
          }
        }
        if constexpr (BM >= 4) {
          if (!PARTIAL_M || first + 3 < rows) {
            y[y0 + size_t(3) * size_t(n)] = static_cast<T>(t3);
          }
        }
      }
    }
  }
}

}  // namespace omlx_steel_dense
"""

_STEEL_QMV_SOURCE = """
    if constexpr (omlx_tile_face<decltype(w), K>::value) {
      int rows = BM;
      if constexpr (CACHE_P) {
        rows = 1;
        for (int d = 0; d < x_ndim - 1; ++d) {
          rows *= x_shape[d];
        }
      }
      threadgroup float sm[(WM > 1 ? BN * WM * BM : 1)];
      omlx_steel_dense::register_qmv_fp32<
          T, K, BM, BN, BK, WM, ALIGN_N, VEC_STORE, CACHE_P>(
          w, x, y, rows, w_weight_shape, sm,
          threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
          thread_index_in_simdgroup);
    }
"""

_NAX_PLAIN_HEAD = r"""
using namespace metal;
namespace omlx_nax_dense {
using namespace mlx::steel;

#ifdef OMLX_INTERLEAVED_WEIGHTS
// Group the eight-code runs of 16 output channels contiguously for NAX B reads.
template <int BK>
METAL_FUNC int interleaved_offset(int row, int k) {
  return (row / 16) * (16 * BK) + (k / 8) * (16 * 8) + (row % 16) * 8 + k % 8;
}
#endif

template <typename R, bool GROUPED, typename = void>
struct NaxRunStorage {
  using type = typename R::Codes;
  static constant constexpr bool grouped = false;
};

template <typename R>
struct NaxRunStorage<R, true, omlx_void<decltype(omlx_lvalue<R>().fetch_four(0))>> {
  using type = decltype(omlx_lvalue<R>().fetch_four(0));
  static constant constexpr bool grouped = true;
};

template <typename R, bool PAIRED, typename = void>
struct NaxPairStorage {
  using type = typename R::Codes;
  static constant constexpr bool paired = false;
};

template <typename R>
struct NaxPairStorage<R, true, omlx_void<decltype(omlx_lvalue<R>().fetch_two(0))>> {
  using type = decltype(omlx_lvalue<R>().fetch_two(0));
  static constant constexpr bool paired = true;
};

template <
    typename T,
    typename F,
    int K,
    int BN,
    int BK,
    int LT,
    bool ALIGN_N,
    int STRIDE = BK + 16 / sizeof(T),
    bool GROUPED = false>
struct NaxWeightLoader {
  using R = typename F::template Runs<K>;
  using P = typename R::P;
  using Codes = typename R::Codes;
  static constant constexpr int kTPR = LT / BN;
  static constant constexpr int kVPT = BK / kTPR;
  static constant constexpr int kRuns = kVPT / R::RUN;
  static constant constexpr int kGV = kVPT < R::GROUP ? kVPT : R::GROUP;
  static constant constexpr int kNG = kVPT / kGV;
  static constant constexpr int kRPG = kGV / R::RUN;
  static constant constexpr int kBKP = STRIDE;
  static_assert(LT % BN == 0 && BK % kTPR == 0, "nax loader tile split");
  static_assert(kRuns * R::RUN == kVPT && kNG * kRPG == kRuns, "nax group split");

  const R runs;
  const short row;
  const short col;
  using Storage = NaxRunStorage<R, GROUPED && kRuns % 4 == 0>;
  typename Storage::type codes[Storage::grouped ? kRuns / 4 : kRuns];
  P p[kNG];

  METAL_FUNC NaxWeightLoader(
      const F m,
      const size_t w_row,
      const short tgp_bn,
      const uint lid) thread
      : runs(
            m,
            w_row + size_t((lid < uint(LT) && (ALIGN_N || int(lid / kTPR) < int(tgp_bn)))
                               ? int(lid / kTPR)
                               : 0)),
        row(short(lid / kTPR)),
        col(short((lid % kTPR) * kVPT)) {}

  template <int... Rn, int... Gn>
  METAL_FUNC void fetch_(omlx_ints<Rn...>, omlx_ints<Gn...>, const int kb) thread {
    if constexpr (Storage::grouped) {
      const int run0 = (kb * BK + col) / R::RUN;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kRuns / 4; ++i) {
        codes[i] = runs.fetch_four(run0 / 4 + i);
      }
      ((p[Gn] = runs.params((kb * BK + col + Gn * kGV) / R::GROUP)), ...);
    } else {
      const uint k0 = uint(kb * BK + col);
      const uint run0 = k0 / uint(R::RUN);
      ((codes[Rn] = runs.fetch(int(run0) + Rn)), ...);
      ((p[Gn] = runs.params(int((k0 + uint(Gn * kGV)) / uint(R::GROUP)))), ...);
    }
  }

  template <int... Rn, int... Gn>
  METAL_FUNC void fetch_tail_(
      omlx_ints<Rn...>, omlx_ints<Gn...>, const int kb, const int k_valid) thread {
    const int run0 = (kb * BK + col) / R::RUN;
    ((col + Rn * R::RUN < k_valid ? void(codes[Rn] = runs.fetch(run0 + Rn))
                                  : void()),
     ...);
    ((col + Gn * kGV < k_valid
          ? void(p[Gn] = runs.params((kb * BK + col + Gn * kGV) / R::GROUP))
          : void()),
     ...);
  }

  template <int r, int... I>
  METAL_FUNC void store_run_(threadgroup T* dst, omlx_ints<I...>) const thread {
    vec<T, R::RUN> v;
    const Codes run = [&]() {
      if constexpr (Storage::grouped) {
        return codes[r / 4].run(r % 4);
      } else {
        return codes[r];
      }
    }();
    ((v[I] = static_cast<T>(R::weight(p[r / kRPG], run, int(I)))), ...);
#ifdef OMLX_INTERLEAVED_WEIGHTS
    *(threadgroup vec<T, R::RUN>*)(dst + interleaved_offset<BK>(row, col + r * R::RUN)) = v;
#else
    *(threadgroup vec<T, R::RUN>*)(dst + r * R::RUN) = v;
#endif
  }

  template <int... Rn>
  METAL_FUNC void store_(
      omlx_ints<Rn...>, threadgroup T* dst, const int k_valid) const thread {
    ((col + Rn * R::RUN < k_valid
          ? store_run_<Rn>(dst, omlx_iota<R::RUN>())
          : void()),
     ...);
  }

  METAL_FUNC void fetch(const int kb) thread {
    fetch_(omlx_iota<kRuns>(), omlx_iota<kNG>(), kb);
  }

  METAL_FUNC void fetch_tail(const int kb, const int k_valid) thread {
    fetch_tail_(omlx_iota<kRuns>(), omlx_iota<kNG>(), kb, k_valid);
  }

  METAL_FUNC void store_words(threadgroup T* Ws, const int k_valid) const thread {
#ifdef OMLX_INTERLEAVED_WEIGHTS
    store_(omlx_iota<kRuns>(), Ws, k_valid);
#else
    store_(omlx_iota<kRuns>(), Ws + row * kBKP + col, k_valid);
#endif
  }

  METAL_FUNC void store(threadgroup T* Ws) const thread {
    store_words(Ws, BK);
  }

  template <int... I>
  METAL_FUNC void zero_(omlx_ints<I...>, threadgroup T* dst) const thread {
    ((dst[I] = T(0)), ...);
  }

  METAL_FUNC void zero(threadgroup T* Ws) const thread {
    zero_(omlx_iota<kVPT>(), Ws + row * kBKP + col);
  }
};

"""

_NAX_PACKED_HEAD = r"""
using namespace metal;
namespace omlx_nax_dense {
using namespace mlx::steel;

#ifdef OMLX_INTERLEAVED_WEIGHTS
// Group the eight-code runs of 16 output channels contiguously for NAX B reads.
template <int BK>
METAL_FUNC int interleaved_offset(int row, int k) {
  return (row / 16) * (16 * BK) + (k / 8) * (16 * 8) + (row % 16) * 8 + k % 8;
}
#endif


template <typename...> using run_void = void;
template <typename R> struct DefaultRun {
  using Codes = typename R::Codes;
  using Scale = typename R::P;
  static Codes fetch(thread const R& src, int run) { return src.fetch(run); }
  static Scale fetch_scale(thread const R& src, int g) { return src.params(g); }
  static typename R::P decode_scale(Scale s) { return s; }
  static bool is_slow(thread const typename R::P&) { return false; }
  template <typename T> static void store_fast(
      threadgroup T* dst, thread const typename R::P& p, thread const Codes& codes) {
    vec<T, R::RUN> v;
    for (int i=0;i<R::RUN;++i) v[i]=T(R::weight(p,codes,i));
    *(threadgroup vec<T,R::RUN>*)dst=v;
  }
  template <typename T> static void store(
      threadgroup T* dst, thread const typename R::P& p, thread const Codes& codes) {
    store_fast(dst, p, codes);
  }
};
template <typename R, typename = void> struct SelectRun { using type = DefaultRun<R>; };
template <typename R> struct SelectRun<R, run_void<typename R::Staged>> { using type = typename R::Staged; };
template <typename R> using StagedRun = typename SelectRun<R>::type;
template <
    typename T,
    typename F,
    int K,
    int BN,
    int BK,
    int LT,
    bool ALIGN_N,
    int STRIDE = BK + 16 / sizeof(T)>
struct NaxWeightLoader {
  using R = typename F::template Runs<K>;
  using P = typename R::P;
  using Reader = StagedRun<R>;
  using Codes = typename Reader::Codes;
  using Scale = typename Reader::Scale;
  static constant constexpr int kTPR = LT / BN;
  static constant constexpr int kVPT = BK / kTPR;
  static constant constexpr int kRuns = kVPT / R::RUN;
  static constant constexpr int kGV = kVPT < R::GROUP ? kVPT : R::GROUP;
  static constant constexpr int kNG = kVPT / kGV;
  static constant constexpr int kRPG = kGV / R::RUN;
  static constant constexpr int kBKP = STRIDE;
  static_assert(LT % BN == 0 && BK % kTPR == 0, "nax loader tile split");
  static_assert(kRuns * R::RUN == kVPT && kNG * kRPG == kRuns, "nax group split");

  const R runs;
  const short row;
  const short col;
  Codes codes[kRuns];
  Scale sc[kNG];

  METAL_FUNC NaxWeightLoader(
      const F m,
      const size_t w_row,
      const short tgp_bn,
      const uint lid) thread
      : runs(
            m,
            w_row + size_t((lid < uint(LT) && (ALIGN_N || int(lid / kTPR) < int(tgp_bn)))
                               ? int(lid / kTPR)
                               : 0)),
        row(short(lid / kTPR)),
        col(short((lid % kTPR) * kVPT)) {}

  template <int... Rn, int... Gn>
  METAL_FUNC void fetch_(omlx_ints<Rn...>, omlx_ints<Gn...>, const int kb) thread {
    const int run0 = (kb * BK + col) / R::RUN;
    ((codes[Rn] = Reader::fetch(runs, run0 + Rn)), ...);
    ((sc[Gn] = Reader::fetch_scale(runs, (kb * BK + col + Gn * kGV) / R::GROUP)), ...);
  }

  template <int... Rn, int... Gn>
  METAL_FUNC void fetch_tail_(
      omlx_ints<Rn...>, omlx_ints<Gn...>, const int kb, const int k_valid) thread {
    const int run0 = (kb * BK + col) / R::RUN;
    ((col + Rn * R::RUN < k_valid ? void(codes[Rn] = Reader::fetch(runs, run0 + Rn))
                                  : void()),
     ...);
    ((col + Gn * kGV < k_valid
          ? void(sc[Gn] = Reader::fetch_scale(runs, (kb * BK + col + Gn * kGV) / R::GROUP))
          : void()),
     ...);
  }

  template <int r, bool SLOW>
  METAL_FUNC void store_one_(threadgroup T* dst, const P pg) const thread {
#ifdef OMLX_INTERLEAVED_WEIGHTS
    dst += interleaved_offset<BK>(row, col + r * R::RUN);
#else
    dst += r * R::RUN;
#endif
    if constexpr (SLOW) {
      Reader::store(dst, pg, codes[r]);
    } else {
      Reader::store_fast(dst, pg, codes[r]);
    }
  }

  template <int g, int... Rn>
  METAL_FUNC void store_group_(
      threadgroup T* dst, const int k_valid, omlx_ints<Rn...>) const thread {
    const P pg = Reader::decode_scale(sc[g]);
    if (__builtin_expect(Reader::is_slow(pg), 0)) {
      ((col + (g * kRPG + Rn) * R::RUN < k_valid
            ? store_one_<g * kRPG + Rn, true>(dst, pg)
            : void()),
       ...);
    } else {
      ((col + (g * kRPG + Rn) * R::RUN < k_valid
            ? store_one_<g * kRPG + Rn, false>(dst, pg)
            : void()),
       ...);
    }
  }

  template <int... Gn>
  METAL_FUNC void store_(
      omlx_ints<Gn...>, threadgroup T* dst, const int k_valid) const thread {
    (store_group_<Gn>(dst, k_valid, omlx_iota<kRPG>()), ...);
  }

  METAL_FUNC void fetch(const int kb) thread {
    fetch_(omlx_iota<kRuns>(), omlx_iota<kNG>(), kb);
  }

  METAL_FUNC void fetch_tail(const int kb, const int k_valid) thread {
    fetch_tail_(omlx_iota<kRuns>(), omlx_iota<kNG>(), kb, k_valid);
  }

  METAL_FUNC void store_words(threadgroup T* Ws, const int k_valid) const thread {
#ifdef OMLX_INTERLEAVED_WEIGHTS
    store_(omlx_iota<kNG>(), Ws, k_valid);
#else
    store_(omlx_iota<kNG>(), Ws + row * kBKP + col, k_valid);
#endif
  }

  METAL_FUNC void store(threadgroup T* Ws) const thread {
    store_words(Ws, BK);
  }

  template <int... I>
  METAL_FUNC void zero_(omlx_ints<I...>, threadgroup T* dst) const thread {
    ((dst[I] = T(0)), ...);
  }

  METAL_FUNC void zero(threadgroup T* Ws) const thread {
    zero_(omlx_iota<kVPT>(), Ws + row * kBKP + col);
  }
};

"""

_NAX_DENSE_CORE = r"""template <typename T>
METAL_FUNC void mma_2m1n(
    thread BaseNAXFrag::dtype_frag_t<float>& Cm0,
    thread BaseNAXFrag::dtype_frag_t<float>& Cm1,
    const thread BaseNAXFrag::dtype_frag_t<T>& Am0,
    const thread BaseNAXFrag::dtype_frag_t<T>& Am1,
    const thread BaseNAXFrag::dtype_frag_t<T>& B) {
  // MLX's nax.h 2M x 1N BaseNAXFrag::mma declares matmul2d_descriptor(16, 32,
  // 16) instead of (32, 16, 16), zeroing Cm1; issue the 32x16x16 op directly.
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32,
      16,
      16,
      false,
      true,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
  auto ct_a =
      gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b =
      gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = gemm_op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      float>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemsPerFrag; i++) {
    ct_a[i] = Am0[i];
    ct_a[BaseNAXFrag::kElemsPerFrag + i] = Am1[i];
    ct_b[i] = B[i];
    ct_c[i] = Cm0[i];
    ct_c[BaseNAXFrag::kElemsPerFrag + i] = Cm1[i];
  }
  gemm_op.run(ct_a, ct_b, ct_c);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < BaseNAXFrag::kElemsPerFrag; i++) {
    Cm0[i] = ct_c[i];
    Cm1[i] = ct_c[BaseNAXFrag::kElemsPerFrag + i];
  }
}

template <typename T, short kTM, short kTN, int BKP, bool FULL>
METAL_FUNC void sub_step(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xn,
    const threadgroup T* ws,
    const int K,
    const short sgp_sm) {
  constexpr short kSK = 32;
  constexpr short kTK = 2;
  NAXTile<T, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;
    volatile int compiler_barrier;
    Atile.load(xn, K);
    Btile.template load<T, BKP, 1>(ws);
    if constexpr (kTN == 1) {
      STEEL_PRAGMA_UNROLL
      for (short mm = 0; mm < kTM; mm += 2) {
        STEEL_PRAGMA_UNROLL
        for (short kk = 0; kk < kTK; kk++) {
          mma_2m1n<T>(
              Dtile.frag_at(mm, 0),
              Dtile.frag_at(mm + 1, 0),
              Atile.frag_at(mm, kk),
              Atile.frag_at(mm + 1, kk),
              Btile.frag_at(0, kk));
        }
      }
    } else {
      tile_matmad_nax(
          Dtile,
          Atile,
          metal::bool_constant<false>{},
          Btile,
          metal::bool_constant<true>{});
    }
    (void)compiler_barrier;
  } else {
    Btile.template load<T, BKP, 1>(ws);
    if constexpr (kTN == 1) {
      STEEL_PRAGMA_UNROLL
      for (short mm = 0; mm < kTM; mm += 2) {
        if (mm * 16 < sgp_sm) {
          NAXTile<T, 2, kTK> Apair;
          Apair.load_safe(xn + mm * 16 * K, K, short2(kSK, sgp_sm - mm * 16));
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            mma_2m1n<T>(
                Dtile.frag_at(mm, 0),
                Dtile.frag_at(mm + 1, 0),
                Apair.frag_at(0, kk),
                Apair.frag_at(1, kk),
                Btile.frag_at(0, kk));
          }
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short mm = 0; mm < kTM; mm++) {
        if (mm * 16 < sgp_sm) {
          NAXTile<T, 1, kTK> Arow;
          Arow.load_safe(xn + mm * 16 * K, K, short2(kSK, sgp_sm - mm * 16));
          STEEL_PRAGMA_UNROLL
          for (short nn = 0; nn < kTN; nn += 2) {
            STEEL_PRAGMA_UNROLL
            for (short kk = 0; kk < kTK; kk++) {
              BaseNAXFrag::mma(
                  Dtile.frag_at(mm, nn),
                  Dtile.frag_at(mm, nn + 1),
                  Arow.frag_at(0, kk),
                  metal::bool_constant<false>{},
                  Btile.frag_at(nn, kk),
                  Btile.frag_at(nn + 1, kk),
                  metal::bool_constant<true>{});
            }
          }
        }
      }
    }
  }
}

template <
    typename T,
    typename U,
    int K,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    bool ALIGN_N,
    int SCHED,
    int GX,
    int SPLIT_K,
    int K_PART,
    typename F>
METAL_FUNC void dense_nax(
    const device T* x,
    const F w,
    device U* y,
    const int rows,
    const int n,
    threadgroup T* Ws,
    const uint3 group,
    const uint sgid,
    const uint lane) {
  if constexpr (omlx_tile_face<F, K>::value) {
    constexpr int kSK = 32;
    constexpr int kTGP = WM * WN * 32;
    constexpr int kSM = BM / WM;
    constexpr int kSN = BN / WN;
    constexpr short kTM = kSM / 16;
    constexpr short kTN = kSN / 16;
    constexpr int kBKP = BK + 16 / sizeof(T);
    constexpr int kLT = (kTGP >= BN * 4 && BK >= 128)
        ? (BN * 4)
        : ((kTGP >= BN * 2) ? (BN * 2) : BN);
    constexpr bool ALIGN_K = (K % BK == 0);
    static_assert(K > 0 && K % kSK == 0, "nax dense: K is whole 32-deep steps");
    static_assert(
        BM % (16 * WM) == 0 && BN % (16 * WN) == 0 && kTM > 0 && kTN > 0,
        "nax dense: whole 16x16 warp tiles");
    static_assert(
        kTN % 2 == 0 || (kTN == 1 && kTM % 2 == 0),
        "nax dense: tile_matmad_nax TN/TM parity");
    static_assert(
        SCHED == 0 || (ALIGN_N && ALIGN_K && kTN % 2 == 0),
        "nax db requires aligned N, K and even TN");
    static_assert(
        kLT <= kTGP,
        "nax dense: loader threads exceed threadgroup size");

    int k_start = 0;
    int kb_start = 0;
    int kb_end = K / BK;
    bool has_tail = !ALIGN_K;
    if constexpr (SPLIT_K > 1) {
      static_assert(
          K_PART > 0 && K_PART % BK == 0,
          "nax dense split_k: K_PART is whole BK tiles");
      const int part = int(group.z);
      k_start = part * K_PART;
      if (k_start >= K) {
        return;
      }
      const int k_end = min(K, k_start + K_PART);
      kb_start = k_start / BK;
      kb_end = k_end / BK;
      has_tail = (!ALIGN_K) && (k_end == K);
      y += size_t(part) * size_t(rows) * size_t(n);
    }

    uint tile_m = group.y;
    uint tile_n = group.x;
    const uint n_rows = (uint(rows) + uint(BM) - 1u) / uint(BM);
    if constexpr (GX > 0) {
      const uint n_cols = (uint(n) + uint(BN) - 1u) / uint(BN);
      tile_m = (group.y / n_cols) * uint(GX) + group.x;
      tile_n = group.y % n_cols;
      if (tile_m >= n_rows) {
        return;
      }
    }
    const int row0 = int(tile_m) * BM;
    const int col0 = int(tile_n) * BN;
    const int tile_rows = min(BM, rows - row0);
    const short tgp_bn = ALIGN_N ? short(BN) : short(min(BN, n - col0));

    const uint lid = sgid * 32u + lane;
    NaxWeightLoader<T, F, K, BN, BK, kLT, ALIGN_N> loader(
        w, size_t(col0), tgp_bn, lid);
    const bool loads = (kLT == kTGP) || (lid < uint(kLT));
    const bool row_live = ALIGN_N || (loader.row < tgp_bn);

    const short tm = short(kSM * int(sgid / uint(WN)));
    const short tn = short(kSN * int(sgid % uint(WN)));
    const short sgp_sm = short(min(int(kSM), max(0, tile_rows - int(tm))));
    const short sgp_sn =
        ALIGN_N ? short(kSN) : short(min(int(kSN), max(0, n - (col0 + int(tn)))));
    const bool sg_active = (sgp_sm > 0) && (ALIGN_N || sgp_sn > 0);

    if constexpr (SCHED == 1) {
      constexpr int kTile = BN * kBKP;
      const int k_iters = kb_end - kb_start;
      const int m0 = int(tm);
      const int rows_sg = min(int(kSM), tile_rows - m0);
      const device T* xs =
          x + size_t(row0 + max(0, min(m0, tile_rows - 1))) * K + size_t(k_start);
      const short2 sc = BaseNAXFrag::get_coord();
      int x_off[kTM][2];
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          const int r = min(int(i * 16 + sc.y + h * 8), max(rows_sg, 1) - 1);
          x_off[i][h] = r * K + sc.x;
        }
      }
      const short m_frags = rows_sg > 0 ? short((rows_sg + 15) / 16) : short(0);
      const threadgroup T* wsg = Ws + int(tn) * kBKP;
      NAXTile<float, kTM, kTN> D;
      D.clear();
      if (loads && k_iters > 0) {
        loader.fetch(kb_start);
        loader.store(Ws);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int kb = 0; kb < k_iters; kb++) {
        const bool more = (kb + 1) < k_iters;
        threadgroup T* next = Ws + ((kb + 1) & 1) * kTile;
        if (more && loads) {
          loader.fetch(kb_start + kb + 1);
        }
        const threadgroup T* wb = wsg + (kb & 1) * kTile;
        STEEL_PRAGMA_UNROLL
        for (short kk1 = 0; kk1 < BK; kk1 += kSK) {
          NAXTile<T, kTN, 2> Btile;
          Btile.template load<T, kBKP, 1>(wb + kk1);
          const int k = kb * BK + kk1;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kTM; i++) {
            if (i < m_frags) {
              NAXTile<T, 1, 2> Atile;
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; h++) {
                const device T* xp = xs + x_off[i][h] + k;
                const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
                const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                  Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
                  Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short kk = 0; kk < 2; kk++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kTN; j += 2) {
                  BaseNAXFrag::mma(
                      D.frag_at(i, j),
                      D.frag_at(i, j + 1),
                      Atile.frag_at(0, kk),
                      metal::bool_constant<false>{},
                      Btile.frag_at(j, kk),
                      Btile.frag_at(j + 1, kk),
                      metal::bool_constant<true>{});
                }
              }
            }
          }
        }
        if (more && loads) {
          loader.store(next);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      device U* yb = y + size_t(row0 + m0) * n + col0 + int(tn);
      if (rows_sg >= kSM) {
        D.store(yb, n);
      } else if (rows_sg > 0) {
        D.store_safe(yb, n, short2(kSN, short(rows_sg)));
      }
    } else {
      x += size_t(row0) * K + size_t(k_start);
      y += size_t(row0) * n + col0;
      NAXTile<float, kTM, kTN> Dtile;
      Dtile.clear();
      const device T* xn = x + int(tm) * K;
      const threadgroup T* ws = Ws + int(tn) * kBKP;
      const bool sg_full = sg_active && (sgp_sm == kSM);
      for (int kb = kb_start; kb < kb_end; kb++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (loads) {
          if (row_live) {
            loader.fetch(kb);
            loader.store(Ws);
          } else {
            loader.zero(Ws);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_full) {
          STEEL_PRAGMA_NO_UNROLL
          for (int kk1 = 0; kk1 < BK; kk1 += kSK) {
            sub_step<T, kTM, kTN, kBKP, true>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        } else if (sg_active) {
          STEEL_PRAGMA_NO_UNROLL
          for (int kk1 = 0; kk1 < BK; kk1 += kSK) {
            sub_step<T, kTM, kTN, kBKP, false>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
        xn += BK;
      }
      if constexpr (!ALIGN_K) {
        if (has_tail) {
          constexpr int k_rem = K - (K / BK) * BK;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (loads) {
            if (row_live) {
              loader.fetch_tail(K / BK, k_rem);
              loader.store_words(Ws, k_rem);
            } else {
              loader.zero(Ws);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg_full) {
            STEEL_PRAGMA_NO_UNROLL
            for (int kk1 = 0; kk1 < k_rem; kk1 += kSK) {
              sub_step<T, kTM, kTN, kBKP, true>(
                  Dtile, xn + kk1, ws + kk1, K, sgp_sm);
            }
          } else if (sg_active) {
            STEEL_PRAGMA_NO_UNROLL
            for (int kk1 = 0; kk1 < k_rem; kk1 += kSK) {
              sub_step<T, kTM, kTN, kBKP, false>(
                  Dtile, xn + kk1, ws + kk1, K, sgp_sm);
            }
          }
        }
      }
      if (sg_full && sgp_sn == kSN) {
        Dtile.store(y + size_t(tm) * n + int(tn), n);
      } else if (sg_active) {
        Dtile.store_safe(y + size_t(tm) * n + int(tn), n, short2(sgp_sn, sgp_sm));
      }
    }
  }
}

"""

_NAX_PLAIN_TAIL = r"""// Contiguous MLX views may begin at any element offset. packed_ushort4 has
// 2-byte alignment matching 16-bit elements, avoiding memcpy overhead on N=8.
template <typename T, ushort N>
METAL_FUNC vec<T, N> load_activation(const device T* p) {
  if constexpr (sizeof(T) == 2 && N == 8) {
    const packed_ushort4 lo = *(const device packed_ushort4*)p;
    const packed_ushort4 hi = *(const device packed_ushort4*)(p + 4);
    const vec<T, 4> vlo = as_type<vec<T, 4>>(ushort4(lo));
    const vec<T, 4> vhi = as_type<vec<T, 4>>(ushort4(hi));
    vec<T, 8> out;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 4; ++i) {
      out[i] = vlo[i];
      out[i + 4] = vhi[i];
    }
    return out;
  } else {
    vec<T, N> value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
  }
}

// An eight-code run fills one lane of a 16 x BN x 32 cooperative operation.
// The K permutation is shared by both operands and all row fragments.
template <typename T, int K, int BM, int BN, int BK, int WK, bool COMPENSATE,
          typename W = T, typename F>
METAL_FUNC void register_tile(
    const F w, const device T* x, device T* y, int rows, int n,
    threadgroup float4* partials, uint3 group, uint sg, uint lane) {
  using R = typename F::template Runs<K>;
  constexpr int tiles = BN / 16, values = BK / 4;
  constexpr short runs_per_lane = values / R::RUN;
  const short2 sc = BaseNAXFrag::get_coord();
  const int row0 = group.y * BM, col0 = group.x * BN;
  const int live = min(BM, rows - row0);
  const int lane_offset = (int(sc.x) / 4) * values;
  const device T* x_base[BM / 8];
  STEEL_PRAGMA_UNROLL
  for (short h = 0; h < BM / 8; ++h)
    x_base[h] = x + size_t(row0 + min(8 * h + int(sc.y), live - 1)) * K + lane_offset;

  if constexpr (
      !COMPENSATE && sizeof(W) == sizeof(T) && BN == 32 &&
      (BM >= 32 || (BM == 16 && BK == 64 && WK != 8))) {
    constexpr short tk = BK / 16;
    NAXTile<float, BM / 16, tiles> d;
    d.clear();
    using PairStore = NaxPairStorage<R, runs_per_lane == 2 && R::RUN == 8>;
    constexpr bool pair_rows = BM == 32 && BK == 64;
    constexpr bool compact_red = BK == 64 && WK > 1;
    constexpr bool stream_a = BM == 16 && BK == 64;
    constexpr short buffers =
        (BM == 32 && BK == 64 && WK <= 4 && sizeof(typename R::Codes) <= 4) ? 2 : 1;
    constexpr short groups = (values + R::GROUP - 1) / R::GROUP;
    using CodeSlot = metal::conditional_t<
        PairStore::paired,
        typename PairStore::type,
        typename R::Codes>;
    const bool x_aligned =
        __builtin_is_aligned(x, stream_a ? sizeof(vec<T, 4>) : sizeof(vec<T, 8>));
    const R rh0(w, size_t(col0 + int(sc.y)));
    const R rh1(w, size_t(col0 + 8 + int(sc.y)));
    const R rh2(w, size_t(col0 + 16 + int(sc.y)));
    const R rh3(w, size_t(col0 + 24 + int(sc.y)));
    CodeSlot codes[buffers][2 * tiles][PairStore::paired ? 1 : runs_per_lane];
    typename R::P params[buffers][2 * tiles][groups];
    auto load_one = [&](auto slot_c, short wr, const R reader, int kb) {
      constexpr int slot = decltype(slot_c)::value;
      const uint k = uint(kb + lane_offset);
      if constexpr (PairStore::paired) {
        codes[slot][wr][0] = reader.fetch_two(k / uint(2 * R::RUN));
      } else if constexpr (NaxRunStorage<R, runs_per_lane == 4 && R::RUN == 8>::grouped) {
        const auto packet = reader.fetch_four(k / uint(4 * R::RUN));
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; ++i) codes[slot][wr][i] = packet.run(i);
      } else {
        const int r0 = int(k / uint(R::RUN));
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < runs_per_lane; ++i)
          codes[slot][wr][i] = reader.fetch(r0 + i);
      }
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < groups; ++i)
        params[slot][wr][i] = reader.params(int(k / uint(R::GROUP)) + i);
    };
    auto load_weights = [&](auto slot_c, int kb) {
      load_one(slot_c, 0, rh0, kb);
      load_one(slot_c, 1, rh1, kb);
      load_one(slot_c, 2, rh2, kb);
      load_one(slot_c, 3, rh3, kb);
    };
    auto accumulate = [&](auto buffer, int kb) {
      constexpr int slot = decltype(buffer)::value;
      vec<T, 8> xs[stream_a ? 1 : (BM / 8)][stream_a ? 1 : runs_per_lane];
      if constexpr (!stream_a) {
        if (x_aligned) {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < BM / 8; ++h) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < runs_per_lane; ++i) {
              xs[h][i] = *(const device vec<T, 8>*)(x_base[h] + kb + 8 * i);
            }
          }
        } else {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < BM / 8; ++h) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < runs_per_lane; ++i) {
              xs[h][i] = load_activation<T, 8>(x_base[h] + kb + 8 * i);
            }
          }
        }
      }
      if constexpr (buffers == 2) {
        if (kb + WK * BK < K) load_weights(Int<1 - slot>{}, kb + WK * BK);
      }
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < tk; ++f) {
        BaseNAXFrag::dtype_frag_t<T> b[tiles];
        const short run = f / 2;
        const short base_i = 4 * (f % 2);
        const short gi = (run * 8) / R::GROUP;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < tiles; ++j) {
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; ++h) {
            const short wr = 2 * j + h;
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) {
              if constexpr (PairStore::paired) {
                b[j][4 * h + c] = static_cast<T>(
                    R::weight_two(
                        params[slot][wr][gi], codes[slot][wr][0], 8 * run + base_i + c));
              } else {
                b[j][4 * h + c] = static_cast<T>(
                    R::weight(params[slot][wr][gi], codes[slot][wr][run], base_i + c));
              }
            }
          }
        }
        if constexpr (pair_rows) {
          BaseNAXFrag::dtype_frag_t<T> a[2];
          STEEL_PRAGMA_UNROLL
          for (short t = 0; t < 2; ++t) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; ++h) {
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; ++c)
                a[t][4 * h + c] = xs[2 * t + h][run][base_i + c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < tiles; ++j)
            mma_2m1n<T>(d.frag_at(0, j), d.frag_at(1, j), a[0], a[1], b[j]);
        } else {
          STEEL_PRAGMA_UNROLL
          for (short t = 0; t < BM / 16; ++t) {
            BaseNAXFrag::dtype_frag_t<T> a;
            if constexpr (stream_a) {
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; ++h) {
                const vec<T, 4> xv = x_aligned
                    ? *(const device vec<T, 4>*)(x_base[h] + kb + 4 * f)
                    : load_activation<T, 4>(x_base[h] + kb + 4 * f);
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c) a[4 * h + c] = xv[c];
              }
            } else {
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; ++h) {
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c)
                  a[4 * h + c] = xs[2 * t + h][run][base_i + c];
              }
            }
            BaseNAXFrag::mma(
                d.frag_at(t, 0), d.frag_at(t, 1), a,
                metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
          }
        }
      }
    };
    if constexpr (buffers == 2) {
      if (int(sg) * BK < K) load_weights(Int<0>{}, int(sg) * BK);
      for (int first = int(sg) * BK; first < K; first += buffers * WK * BK) {
        const_for_loop<0, buffers, 1>([&](auto slot) {
          const int kb = first + int(slot) * WK * BK;
          if (kb < K) accumulate(slot, kb);
        });
      }
    } else {
      for (int kb = int(sg) * BK; kb < K; kb += WK * BK) {
        load_weights(Int<0>{}, kb);
        accumulate(Int<0>{}, kb);
      }
    }
    if constexpr (compact_red) {
      threadgroup float* red = (threadgroup float*)partials;
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < BM / 16; ++t) {
        if (t > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg > 0) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < tiles; ++j) {
            STEEL_PRAGMA_UNROLL
            for (short e = 0; e < 8; ++e) {
              red[(((sg - 1) * tiles + j) * 8 + e) * 32 + lane] = d.frag_at(t, j)[e];
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          STEEL_PRAGMA_UNROLL
          for (short s = 1; s < WK; ++s) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < tiles; ++j) {
              STEEL_PRAGMA_UNROLL
              for (short e = 0; e < 8; ++e) {
                d.frag_at(t, j)[e] += red[(((s - 1) * tiles + j) * 8 + e) * 32 + lane];
              }
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; ++h) {
            const int r = row0 + 16 * t + h * 8 + int(sc.y);
            if (r < rows) {
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < tiles; ++j) {
                vec<T, 4> result;
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c) result[c] = T(d.frag_at(t, j)[4 * h + c]);
                *(device vec<T, 4>*)(y + size_t(r) * n + col0 + j * 16 + sc.x) = result;
              }
            }
          }
        }
      }
      return;
    }
    threadgroup float* ps = (threadgroup float*)partials;
    d.template store<float, BN, 1>(ps + sg * BM * BN);
  } else if constexpr (
      !COMPENSATE && sizeof(W) > sizeof(T) && BM == 16 && BN == 32 && BK == 64 &&
      WK <= 4) {
    using PairStore = NaxPairStorage<R, runs_per_lane == 2 && R::RUN == 8>;
    constexpr short groups = (values + R::GROUP - 1) / R::GROUP;
    using CodeSlot = metal::conditional_t<
        PairStore::paired,
        typename PairStore::type,
        typename R::Codes>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a0 = op.template get_left_input_cooperative_tensor<T, W, float>();
    auto a1 = op.template get_left_input_cooperative_tensor<T, W, float>();
    auto b = op.template get_right_input_cooperative_tensor<T, W, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b)>, float>();
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8; ++i) {
      acc0[i] = 0.f;
      acc1[i] = 0.f;
    }
    CodeSlot codes[2][2][PairStore::paired ? 1 : runs_per_lane];
    typename R::P params[2][2][groups];
    auto load_sub = [&](auto slot_c, int kb, int part) {
      constexpr int slot = decltype(slot_c)::value;
      const uint k = uint(kb + lane_offset);
      const int pcol = col0 + part * 16;
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h) {
        const R reader(w, size_t(pcol + 8 * h + int(sc.y)));
        if constexpr (PairStore::paired) {
          codes[slot][h][0] = reader.fetch_two(k / uint(2 * R::RUN));
        } else {
          const int r0 = int(k / uint(R::RUN));
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < runs_per_lane; ++i)
            codes[slot][h][i] = reader.fetch(r0 + i);
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < groups; ++i)
          params[slot][h][i] = reader.params(int(k / uint(R::GROUP)) + i);
      }
    };
    auto fill_a = [&](auto& dst_a, int kb, short run) {
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h) {
        const vec<T, 8> xv = load_activation<T, 8>(x_base[h] + kb + run * 8);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) dst_a[(i / 4) * 8 + h * 4 + i % 4] = xv[i];
      }
    };
    auto fill_b = [&](auto slot_c, short run) {
      constexpr int slot = decltype(slot_c)::value;
      const short gi = (run * 8) / R::GROUP;
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          const float weight = [&]() {
            if constexpr (PairStore::paired) {
              return R::weight_two(params[slot][h][gi], codes[slot][h][0], 8 * run + i);
            } else {
              return R::weight(params[slot][h][gi], codes[slot][h][run], i);
            }
          }();
          b[(i / 4) * 8 + h * 4 + i % 4] = static_cast<W>(weight);
        }
      }
    };
    const int kb0 = int(sg) * BK;
    if (kb0 < K) {
      load_sub(Int<0>{}, kb0, 0);
      for (int kb = kb0; kb < K; kb += WK * BK) {
        fill_a(a0, kb, 0);
        fill_b(Int<0>{}, 0);
        load_sub(Int<1>{}, kb, 1);
        op.run(a0, b, acc0);
        fill_a(a1, kb, 1);
        fill_b(Int<0>{}, 1);
        op.run(a1, b, acc0);
        fill_b(Int<1>{}, 0);
        if (kb + WK * BK < K) load_sub(Int<0>{}, kb + WK * BK, 0);
        op.run(a0, b, acc1);
        fill_b(Int<1>{}, 1);
        op.run(a1, b, acc1);
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; ++h) {
      float4 v0, v1;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; ++i) {
        v0[i] = acc0[4 * h + i];
        v1[i] = acc1[4 * h + i];
      }
      partials[(sg * 16 + h * 8 + sc.y) * 8 + sc.x / 4] = v0;
      partials[(sg * 16 + h * 8 + sc.y) * 8 + 4 + sc.x / 4] = v1;
    }
  } else if constexpr (!COMPENSATE && BM == 16) {
    using PairStore = NaxPairStorage<R, runs_per_lane == 2 && R::RUN == 8>;
    constexpr short buffers =
        (BN == 16 && sizeof(typename R::Codes) <= 4) ? 2 : 1;
    constexpr bool compact_w2 =
        sizeof(W) == sizeof(T) && BN == 32 && BK == 128 && WK == 2;
    constexpr short groups = (values + R::GROUP - 1) / R::GROUP;
    using CodeSlot = metal::conditional_t<
        PairStore::paired,
        typename PairStore::type,
        typename R::Codes>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BN, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<T, W, float>();
    auto b = op.template get_right_input_cooperative_tensor<T, W, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8 * tiles; ++i) acc[i] = 0.f;

    CodeSlot codes[buffers][2 * tiles][PairStore::paired ? 1 : runs_per_lane];
    typename R::P params[buffers][2 * tiles][groups];

    auto load_row = [&](auto slot_c, short h, const R reader, uint k) {
      constexpr int slot = decltype(slot_c)::value;
      if constexpr (PairStore::paired) {
        codes[slot][h][0] = reader.fetch_two(k / uint(2 * R::RUN));
      } else if constexpr (NaxRunStorage<R, runs_per_lane == 4 && R::RUN == 8>::grouped) {
        const auto packet = reader.fetch_four(k / uint(4 * R::RUN));
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; ++i) codes[slot][h][i] = packet.run(i);
      } else {
        const int r0 = int(k / uint(R::RUN));
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < runs_per_lane; ++i)
          codes[slot][h][i] = reader.fetch(r0 + i);
      }
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < groups; ++i)
        params[slot][h][i] = reader.params(int(k / uint(R::GROUP)) + i);
    };

    auto run_body = [&](auto load_weights, auto align_c) {
      constexpr bool ax = decltype(align_c)::value != 0;
      auto step = [&](auto slot_c, int kb) {
        constexpr int slot = decltype(slot_c)::value;
        if constexpr (buffers == 2) {
          if (kb + WK * BK < K) load_weights(Int<1 - slot>{}, kb + WK * BK);
        }
        STEEL_PRAGMA_UNROLL
        for (short run = 0; run < runs_per_lane; ++run) {
          const short gi = (run * 8) / R::GROUP;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; ++h) {
            const vec<T, 8> xv = ax
                ? *(const device vec<T, 8>*)(x_base[h] + kb + run * 8)
                : load_activation<T, 8>(x_base[h] + kb + run * 8);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 8; ++i) {
              const short e = (i / 4) * 8 + h * 4 + i % 4;
              a[e] = xv[i];
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < tiles; ++j) {
                const short wr = 2 * j + h;
                const short out_slot = (i / 4 * tiles + j) * 8 + h * 4 + i % 4;
                if constexpr (PairStore::paired) {
                  b[out_slot] = static_cast<W>(
                      R::weight_two(params[slot][wr][gi], codes[slot][wr][0], 8 * run + i));
                } else {
                  b[out_slot] = static_cast<W>(
                      R::weight(params[slot][wr][gi], codes[slot][wr][run], i));
                }
              }
            }
          }
          op.run(a, b, acc);
        }
      };
      if constexpr (buffers == 2) {
        if (int(sg) * BK < K) load_weights(Int<0>{}, int(sg) * BK);
        for (int first = int(sg) * BK; first < K; first += buffers * WK * BK) {
          const_for_loop<0, buffers, 1>([&](auto slot) {
            const int kb = first + int(slot) * WK * BK;
            if (kb < K) step(slot, kb);
          });
        }
      } else {
        for (int kb = int(sg) * BK; kb < K; kb += WK * BK) {
          load_weights(Int<0>{}, kb);
          step(Int<0>{}, kb);
        }
      }
    };

    if constexpr (tiles == 1) {
      const R r_hoist0(w, size_t(col0 + int(sc.y)));
      const R r_hoist1(w, size_t(col0 + 8 + int(sc.y)));
      run_body(
          [&](auto slot_c, int kb) {
            const uint k = uint(kb + lane_offset);
            load_row(slot_c, 0, r_hoist0, k);
            load_row(slot_c, 1, r_hoist1, k);
          },
          Int<0>{});
    } else {
      auto load_weights = [&](auto slot_c, int kb) {
        const uint k = uint(kb + lane_offset);
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2 * tiles; ++h) {
          const R reader(w, size_t(col0 + 8 * h + int(sc.y)));
          load_row(slot_c, h, reader, k);
        }
      };
      if constexpr (compact_w2) {
        if (__builtin_is_aligned(x, sizeof(vec<T, 8>))) {
          run_body(load_weights, Int<1>{});
        } else {
          run_body(load_weights, Int<0>{});
        }
      } else {
        run_body(load_weights, Int<0>{});
      }
    }
    if constexpr (compact_w2) {
      threadgroup float* red = (threadgroup float*)partials;
      if (sg == 1) {
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 8 * tiles; ++e) red[e * 32 + lane] = acc[e];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 8 * tiles; ++e) acc[e] += red[e * 32 + lane];
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h) {
          const int r = row0 + h * 8 + int(sc.y);
          if (r < rows) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < tiles; ++j) {
              vec<T, 4> res;
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; ++c) res[c] = T(acc[8 * j + 4 * h + c]);
              *(device vec<T, 4>*)(y + size_t(r) * n + col0 + j * 16 + sc.x) = res;
            }
          }
        }
      }
      return;
    }
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; ++h) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < tiles; ++j) {
        float4 v;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; ++i) v[i] = acc[8 * j + 4 * h + i];
        partials[(sg * 16 + h * 8 + sc.y) * (BN / 4) + j * 4 + sc.x / 4] = v;
      }
    }
  } else {
    using PairStore = NaxPairStorage<R, runs_per_lane == 2 && R::RUN == 8>;
    constexpr short groups = (values + R::GROUP - 1) / R::GROUP;
    using CodeSlot = metal::conditional_t<
        PairStore::paired,
        typename PairStore::type,
        typename R::Codes>;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, BN, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<T, W, float>();
    auto b = op.template get_right_input_cooperative_tensor<T, W, float>();
    auto residual = op.template get_right_input_cooperative_tensor<T, W, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 8 * tiles; ++i) acc[i] = 0.f;

    for (int kb = int(sg) * BK; kb < K; kb += WK * BK) {
      const uint k = uint(kb + lane_offset);
      CodeSlot codes[2 * tiles][PairStore::paired ? 1 : runs_per_lane];
      typename R::P params[2 * tiles][groups];
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2 * tiles; ++h) {
        const R reader(w, size_t(col0 + 8 * h + int(sc.y)));
        if constexpr (PairStore::paired) {
          codes[h][0] = reader.fetch_two(k / uint(2 * R::RUN));
        } else if constexpr (NaxRunStorage<R, runs_per_lane == 4 && R::RUN == 8>::grouped) {
          const auto packet = reader.fetch_four(k / uint(4 * R::RUN));
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 4; ++i) codes[h][i] = packet.run(i);
        } else {
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < runs_per_lane; ++i)
            codes[h][i] = reader.fetch(int(k / uint(R::RUN)) + i);
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < groups; ++i)
          params[h][i] = reader.params(int(k / uint(R::GROUP)) + i);
      }
      constexpr bool hoist_x = BM == 8 && BN == 16;
      vec<T, 8> xs[hoist_x ? runs_per_lane : 1];
      if constexpr (hoist_x) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < runs_per_lane; ++i) {
          xs[i] = load_activation<T, 8>(x_base[0] + kb + i * 8);
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short run = 0; run < runs_per_lane; ++run) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h) {
          vec<T, 8> xv;
          if constexpr (hoist_x) {
            xv = (h == 0) ? xs[run] : vec<T, 8>(0);
          } else if constexpr (BM == 8) {
            xv = (h == 0) ? load_activation<T, 8>(x_base[0] + kb + run * 8) : vec<T, 8>(0);
          } else {
            xv = load_activation<T, 8>(x_base[h] + kb + run * 8);
          }
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 8; ++i) {
            const short e = (i / 4) * 8 + h * 4 + i % 4;
            a[e] = xv[i];
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < tiles; ++j) {
              const short wr = 2 * j + h;
              const short out_slot = (i / 4 * tiles + j) * 8 + h * 4 + i % 4;
              const float weight = [&]() {
                if constexpr (PairStore::paired) {
                  return R::weight_two(
                      params[wr][run * 8 / R::GROUP], codes[wr][0], 8 * run + i);
                } else {
                  return R::weight(params[wr][run * 8 / R::GROUP], codes[wr][run], i);
                }
              }();
              const W high = W(weight);
              b[out_slot] = high;
              if constexpr (COMPENSATE) residual[out_slot] = T(weight - float(high));
            }
          }
        }
        op.run(a, b, acc);
        if constexpr (COMPENSATE) op.run(a, residual, acc);
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < BM / 8; ++h) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < tiles; ++j) {
        float4 v;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; ++i) v[i] = acc[8 * j + 4 * h + i];
        partials[(sg * BM + h * 8 + sc.y) * (BN / 4) + j * 4 + sc.x / 4] = v;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint v = sg * 32 + lane; v < uint(live * (BN / 4)); v += WK * 32) {
"""

_NAX_PACKED_TAIL = r"""// Contiguous MLX views may begin at any element offset. A vector-pointer
// cast promises vector alignment to Metal, even when the buffer is a view.
template <typename T, ushort N>
METAL_FUNC vec<T, N> load_activation(const device T* p) {
  vec<T, N> value;
  __builtin_memcpy(&value, p, sizeof(value));
  return value;
}

// An eight-code run fills one lane of a 16 x BN x 32 cooperative operation.
// All lanes apply the same K permutation to both operands. Eight SIMD groups
// cover disjoint K blocks and reduce FP32 fragments before the output cast.
template <typename T, int K, int BM, int BN, int BK, bool COMPENSATE, typename F>
METAL_FUNC void register_tile(
    const F w, const device T* x, device T* y, int rows, int n,
    threadgroup float4* partials, uint3 group, uint sg, uint lane) {
  using R = typename F::template Runs<K>;
  constexpr int tiles = BN / 16, WK = 8, values = BK / 4;
  static_assert(BM == 8 || BM == 16, "one row fragment");
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, BN, 32, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto residual = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8 * tiles; ++i) acc[i] = 0.f;

  const short2 sc = BaseNAXFrag::get_coord();
  const int row0 = group.y * BM, col0 = group.x * BN;
  const int live = min(BM, rows - row0);
  const int lane_offset = (sc.x / 4) * values;
  for (int kb = int(sg) * BK; kb < K; kb += WK * BK) {
    const int k = kb + lane_offset;
    typename R::Codes codes[2 * tiles][values / R::RUN];
    constexpr short groups = (values + R::GROUP - 1) / R::GROUP;
    typename R::P params[2 * tiles][groups];
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2 * tiles; ++h) {
      const R reader(w, size_t(col0 + 8 * h + sc.y));
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < values / R::RUN; ++i)
        codes[h][i] = reader.fetch(k / R::RUN + i);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < groups; ++i)
        params[h][i] = reader.params(k / R::GROUP + i);
    }
    STEEL_PRAGMA_UNROLL
    for (short run = 0; run < values / R::RUN; ++run) {
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h) {
        const int row = 8 * h + sc.y;
        const vec<T, 8> xv = (8 * h < BM && row < live)
            ? load_activation<T, 8>(x + size_t(row0 + row) * K + k + run * 8)
            : vec<T, 8>(0);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          const short e = (i / 4) * 8 + h * 4 + i % 4;
          a[e] = xv[i];
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < tiles; ++j) {
            const short wr = 2 * j + h;
            const short slot = (i / 4 * tiles + j) * 8 + h * 4 + i % 4;
            const float weight = R::weight(params[wr][run * 8 / R::GROUP], codes[wr][run], i);
            const T high = T(weight);
            b[slot] = high;
            if constexpr (COMPENSATE) residual[slot] = T(weight - float(high));
          }
        }
      }
      op.run(a, b, acc);
      if constexpr (COMPENSATE) op.run(a, residual, acc);
    }
  }

  STEEL_PRAGMA_UNROLL
  for (short h = 0; h < BM / 8; ++h) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < tiles; ++j) {
      float4 v;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; ++i) v[i] = acc[8 * j + 4 * h + i];
      partials[(sg * BM + h * 8 + sc.y) * (BN / 4) + j * 4 + sc.x / 4] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint v = sg * 32 + lane;
  if (v < uint(live * (BN / 4))) {
"""

_NAX_REGISTER_PREFIX = _NAX_PLAIN_HEAD + _NAX_DENSE_CORE + _NAX_PLAIN_TAIL
_NAX_PACKED_PREFIX = _NAX_PACKED_HEAD + _NAX_DENSE_CORE + _NAX_PACKED_TAIL

_NAX_REGISTER_SUM = r"""    float4 sum = 0;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < WK; ++i) sum += partials[i * BM * (BN / 4) + v];
    *(device vec<T, 4>*)(y + size_t(row0 + v / (BN / 4)) * n + col0 + (v % (BN / 4)) * 4) =
        vec<T, 4>(sum);"""

_NAX_REGISTER_SUFFIX = r"""
  }
}

// Each SIMD group owns 16 rows and the full width of the threadgroup tile.
// Overlap next-step activation loads with NAX MMA while dequantizing into the
// alternate shared buffer.
template <typename T, typename U, int K, int BM, int BN, int BK, int WM,
          int STRIDE, int SPLIT_K, typename F>
METAL_FUNC void prefetch_tile(
    const F w, const device T* x, device U* y, int rows, int n,
    threadgroup T* ws, uint3 group, uint sg, uint lane) {
  constexpr int blocks = K / (SPLIT_K * BK), tile_size = BN * STRIDE;
  constexpr int threads = WM * 32;
  constexpr short fragments = BK / 16;
  const int row0 = int(group.y) * BM, col0 = int(group.x) * BN;
  const int tile_rows = min(BM, rows - row0);
  const int live = min(16, tile_rows - int(sg) * 16);
  const short2 sc = BaseNAXFrag::get_coord();
#ifdef OMLX_INTERLEAVED_WEIGHTS
  const int w_base = (int(sc.x) >> 3) * 128 + int(sc.y) * 8 + (int(sc.x) & 7);
#endif
  const int start = int(group.z) * blocks;
  NaxWeightLoader<T, F, K, BN, BK, threads, true, STRIDE, true> reader(
      w, size_t(col0), BN, sg * 32 + lane);
  const device T* xp[2];
  STEEL_PRAGMA_UNROLL
  for (short h = 0; h < 2; ++h) {
    const int r = int(sg) * 16 + h * 8 + int(sc.y);
    const int row = min(r, tile_rows - 1);
    xp[h] = x + size_t(row0 + row) * K + start * BK + sc.x;
  }

  NAXTile<float, 1, BN / 16> d;
  d.clear();
  vec<T, 4> current[fragments][2];
  reader.fetch(start);
  reader.store(ws);
  if (live > 0) {
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < fragments; ++f) {
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h)
        current[f][h] = load_activation<T, 4>(xp[h] + 16 * f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  STEEL_PRAGMA_NO_UNROLL
  for (int step = 0; step < blocks; ++step) {
    const bool more = step + 1 < blocks;
    if (more) reader.fetch(start + step + 1);
    if (live > 0) {
      const int next_k = (step + int(more)) * BK;
#ifdef OMLX_INTERLEAVED_WEIGHTS
      const threadgroup T* weights = ws + (step & 1) * tile_size + w_base;
#else
      const threadgroup T* weights = ws + (step & 1) * tile_size + sc.y * STRIDE + sc.x;
#endif
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < fragments; ++f) {
        BaseNAXFrag::dtype_frag_t<T> a;
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h) {
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; ++c) a[h * 4 + c] = current[f][h][c];
        }
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h)
          current[f][h] = load_activation<T, 4>(xp[h] + next_k + 16 * f);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BN / 16; j += 2) {
          BaseNAXFrag::dtype_frag_t<T> b[2];
          STEEL_PRAGMA_UNROLL
          for (short col = 0; col < 2; ++col) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; ++h) {
#ifdef OMLX_INTERLEAVED_WEIGHTS
              const vec<T, 4> v = *(const threadgroup vec<T, 4>*)(
                  weights + (j + col) * (16 * BK) + h * 64 + f * 256);
#else
              const vec<T, 4> v = *(const threadgroup vec<T, 4>*)(
                  weights + ((j + col) * 16 + h * 8) * STRIDE + 16 * f);
#endif
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; ++c) b[col][h * 4 + c] = v[c];
            }
          }
          BaseNAXFrag::mma(d.frag_at(0, j), d.frag_at(0, j + 1),
              a, metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
        }
      }
    }
    if (more) reader.store(ws + ((step + 1) & 1) * tile_size);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (live > 0) {
    device U* out = y + (size_t(group.z) * rows + row0 + sg * 16) * n + col0;
    if (live == 16) {
      d.store(out, n);
    } else {
      d.store_rows(out, n, live);
    }
  }
}

}  // namespace omlx_nax_dense
"""

_NAX_PACKED_SUFFIX = r"""
  }
}

// Each SIMD group owns 16 rows and the full width of the threadgroup tile.
// Keep two generations of A in registers. Dequantize the prefetched packed
// weights into the alternate shared buffer while the current tile is in use.
template <typename T, typename U, int K, int BM, int BN, int BK, int WM,
          int STRIDE, int SPLIT_K, bool ALIGN_X, typename F>
METAL_FUNC void prefetch_tile(
    const F w, const device T* x, device U* y, int rows, int n,
    threadgroup T* ws, uint3 group, uint sg, uint lane) {
  constexpr int blocks = K / (SPLIT_K * BK), tile_size = BN * STRIDE;
  constexpr int threads = WM * 32;
  constexpr short fragments = BK / 16;
  const int row0 = int(group.y) * BM, col0 = int(group.x) * BN;
  const int tile_rows = min(BM, rows - row0);
  const int live = min(16, tile_rows - int(sg) * 16);
  const short2 sc = BaseNAXFrag::get_coord();
  const int start = int(group.z) * blocks;
  NaxWeightLoader<T, F, K, BN, BK, threads, true, STRIDE> reader(
      w, size_t(col0), BN, sg * 32 + lane);
  const device T* xp[2];
  STEEL_PRAGMA_UNROLL
  for (short h = 0; h < 2; ++h) {
    const int r = int(sg) * 16 + h * 8 + int(sc.y);
    const int row = min(r, tile_rows - 1);
    xp[h] = x + size_t(row0 + row) * K + start * BK + sc.x;
  }

  NAXTile<float, 1, BN / 16> d;
  d.clear();
  vec<T, 4> current[fragments][2], next[fragments][2];
  reader.fetch(start);
  reader.store(ws);
  if (live > 0) {
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < fragments; ++f) {
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h)
        current[f][h] = ALIGN_X ? *(const device vec<T, 4>*)(xp[h] + 16 * f) : load_activation<T, 4>(xp[h] + 16 * f);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  STEEL_PRAGMA_NO_UNROLL
  for (int step = 0; step < blocks; ++step) {
    const bool more = step + 1 < blocks;
    if (more) reader.fetch(start + step + 1);
    if (live > 0) {
      const int next_k = (step + int(more)) * BK;
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < fragments; ++f) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h)
          next[f][h] = ALIGN_X ? *(const device vec<T, 4>*)(xp[h] + next_k + 16 * f) : load_activation<T, 4>(xp[h] + next_k + 16 * f);
      }
#ifdef OMLX_INTERLEAVED_WEIGHTS
      const threadgroup T* weights = ws + (step & 1) * tile_size;
#else
      const threadgroup T* weights = ws + (step & 1) * tile_size + sc.y * STRIDE + sc.x;
#endif
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < fragments; ++f) {
        BaseNAXFrag::dtype_frag_t<T> a;
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h) {
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; ++c) a[h * 4 + c] = current[f][h][c];
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BN / 16; j += 2) {
          BaseNAXFrag::dtype_frag_t<T> b[2];
          STEEL_PRAGMA_UNROLL
          for (short col = 0; col < 2; ++col) {
            STEEL_PRAGMA_UNROLL
            for (short h = 0; h < 2; ++h) {
#ifdef OMLX_INTERLEAVED_WEIGHTS
              const vec<T, 4> v = *(const threadgroup vec<T, 4>*)(
                  weights + interleaved_offset<BK>(sc.y + (j + col) * 16 + h * 8, sc.x + 16 * f));
#else
              const vec<T, 4> v = *(const threadgroup vec<T, 4>*)(
                  weights + ((j + col) * 16 + h * 8) * STRIDE + 16 * f);
#endif
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; ++c) b[col][h * 4 + c] = v[c];
            }
          }
          BaseNAXFrag::mma(d.frag_at(0, j), d.frag_at(0, j + 1),
              a, metal::bool_constant<false>{}, b[0], b[1], metal::bool_constant<true>{});
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < fragments; ++f) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h) current[f][h] = next[f][h];
      }
    }
    if (more) reader.store(ws + ((step + 1) & 1) * tile_size);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (live > 0) {
    device U* out = y + (size_t(group.z) * rows + row0 + sg * 16) * n + col0;
    d.store_rows(out, n, live);
  }
}

}  // namespace omlx_nax_dense
"""

_NAX_HEADER = _NAX_REGISTER_PREFIX + _NAX_REGISTER_SUM + _NAX_REGISTER_SUFFIX
_NAX_PACKED_HEADER = _NAX_PACKED_PREFIX + _NAX_REGISTER_SUM + _NAX_PACKED_SUFFIX

_NAX_SOURCE = """
    int rows = 1;
    for (int d = 0; d < x_ndim - 1; ++d) {
      rows *= x_shape[d];
    }
    if constexpr (SCHED == 2 || SCHED == 4) {
      constexpr bool compact_red =
          SCHED == 2 && BN == 32 && WM > 1 &&
          ((BK == 64 && (BM >= 32 || (BM == 16 && WM != 8))) ||
           (BK == 128 && BM == 16 && WM == 2));
      constexpr int partial_slots =
          compact_red ? ((WM - 1) * 16 * (BN / 4)) : (WM * BM * (BN / 4));
      threadgroup float4 partials[partial_slots];
      if constexpr (omlx_tile_face<decltype(w), K>::value) {
        // Upstream's unaligned few-row matvec decodes weights in FP32.
        // Retain the rounding residual for that input layout.
        if constexpr (SCHED == 4) {
          omlx_nax_dense::register_tile<T, K, BM, BN, BK, WM, false, float>(
              w, x, y, rows, int(w_weight_shape[0]), partials, threadgroup_position_in_grid,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        } else if constexpr (BM == 8) {
          if (rows < 8 &&
              (!__builtin_is_aligned(x, 16) || !__builtin_is_aligned(w_weight, 16))) {
            omlx_nax_dense::register_tile<T, K, BM, BN, BK, WM, true>(
                w, x, y, rows, int(w_weight_shape[0]), partials, threadgroup_position_in_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
          } else {
            omlx_nax_dense::register_tile<T, K, BM, BN, BK, WM, false>(
                w, x, y, rows, int(w_weight_shape[0]), partials, threadgroup_position_in_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
          }
        } else {
          omlx_nax_dense::register_tile<T, K, BM, BN, BK, WM, false>(
              w, x, y, rows, int(w_weight_shape[0]), partials, threadgroup_position_in_grid,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        }
      }
    } else if constexpr (SCHED == 3) {
      constexpr int stride = BK + ROW_PAD;
      threadgroup T ws[2 * BN * stride + PAD / sizeof(T)];
      uint3 gid = threadgroup_position_in_grid;
      if constexpr (GX > 0) {
        const uint cols = uint(w_weight_shape[0]) / BN;
        const uint m = gid.y / cols * GX + gid.x;
        gid = uint3(gid.y % cols, m, gid.z);
        if (m * BM >= uint(rows)) return;
      }
      if constexpr (omlx_tile_face<decltype(w), K>::value) {
        omlx_nax_dense::prefetch_tile<
            T, metal::conditional_t<(SPLIT_K > 1), float, T>, K, BM, BN, BK,
            WM, stride, SPLIT_K>(w, x, y, rows, int(w_weight_shape[0]), ws,
                gid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
      }
    } else {
      constexpr int kBKP = BK + 16 / sizeof(T);
      threadgroup T Ws[(SCHED == 1 ? 2 : 1) * BN * kBKP + PAD / sizeof(T)];
      omlx_nax_dense::dense_nax<
          T, metal::conditional_t<(SPLIT_K > 1), float, T>,
          K, BM, BN, BK, WM, WN, ALIGN_N, SCHED, GX, SPLIT_K, K_PART>(
          x, w, y, rows, int(w_weight_shape[0]), Ws,
          threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
          thread_index_in_simdgroup);
    }
"""


_NAX_PACKED_SOURCE = """
    int rows = 1;
    for (int d = 0; d < x_ndim - 1; ++d) {
      rows *= x_shape[d];
    }
    if constexpr (SCHED == 2) {
      threadgroup float4 partials[8 * BM * (BN / 4)];
      if constexpr (omlx_tile_face<decltype(w), K>::value) {
        // Upstream's unaligned few-row matvec decodes weights in FP32.
        // Retain the rounding residual for that input layout.
        if (BM == 8 && rows < 8 &&
            (!__builtin_is_aligned(x, 16) || !__builtin_is_aligned(w_weight, 16))) {
          omlx_nax_dense::register_tile<T, K, BM, BN, BK, true>(
              w, x, y, rows, int(w_weight_shape[0]), partials, threadgroup_position_in_grid,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        } else {
          omlx_nax_dense::register_tile<T, K, BM, BN, BK, false>(
              w, x, y, rows, int(w_weight_shape[0]), partials, threadgroup_position_in_grid,
              simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        }
      }
    } else if constexpr (SCHED == 3) {
      constexpr int stride = BK + ROW_PAD;
      threadgroup T ws[2 * BN * stride + PAD / sizeof(T)];
      uint3 gid = threadgroup_position_in_grid;
      if constexpr (GX > 0) {
        const uint cols = uint(w_weight_shape[0]) / BN;
        const uint m = gid.y / cols * GX + gid.x;
        gid = uint3(gid.y % cols, m, gid.z);
        if (m * BM >= uint(rows)) return;
      }
      if constexpr (omlx_tile_face<decltype(w), K>::value) {
        if (__builtin_is_aligned(x, sizeof(metal::vec<T, 4>))) {
          omlx_nax_dense::prefetch_tile<
              T, metal::conditional_t<(SPLIT_K > 1), float, T>, K, BM, BN, BK,
              WM, stride, SPLIT_K, true>(w, x, y, rows, int(w_weight_shape[0]), ws,
                  gid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        } else {
          omlx_nax_dense::prefetch_tile<
              T, metal::conditional_t<(SPLIT_K > 1), float, T>, K, BM, BN, BK,
              WM, stride, SPLIT_K, false>(w, x, y, rows, int(w_weight_shape[0]), ws,
                  gid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        }
      }
    } else {
      constexpr int kBKP = BK + 16 / sizeof(T);
      threadgroup T Ws[(SCHED == 1 ? 2 : 1) * BN * kBKP + PAD / sizeof(T)];
      omlx_nax_dense::dense_nax<
          T, metal::conditional_t<(SPLIT_K > 1), float, T>,
          K, BM, BN, BK, WM, WN, ALIGN_N, SCHED, GX, SPLIT_K, K_PART>(
          x, w, y, rows, int(w_weight_shape[0]), Ws,
          threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
          thread_index_in_simdgroup);
    }
"""

_SKELETON_TEXT = (
    _STEEL_HEADER + "\0" + _STEEL_SOURCE + "\0" + _NAX_HEADER + "\0" + _NAX_SOURCE
)
tuning.register_skeleton("dense_tile", _SKELETON_TEXT)
_NAX_PACKED_TEXT = _NAX_PACKED_HEADER + "\0" + _NAX_PACKED_SOURCE
tuning.register_skeleton("dense_tile", _NAX_PACKED_TEXT, variant="packed_prefetch")
_STEEL_REGISTER_TEXT = _STEEL_REGISTER_HEADER + "\0" + _STEEL_REGISTER_SOURCE
tuning.register_skeleton("dense_tile", _STEEL_REGISTER_TEXT, variant="register_fp32")
_STEEL_QMV_TEXT = _STEEL_QMV_HEADER + "\0" + _STEEL_QMV_SOURCE
tuning.register_skeleton("dense_tile", _STEEL_QMV_TEXT, variant="register_qmv_fp32")

_SPLITK_ACCUM_SOURCE = """
    using Idx = metal::conditional_t<IDX64, size_t, uint>;
    const Idx gid = Idx(thread_position_in_grid.x);
    const Idx stride = Idx(part_strides[0]);
    float acc = part[gid];
    int i = 1;
    #pragma unroll
    for (; i + 3 < SPLIT_K; i += 4) {
      const float a0 = part[gid + Idx(i) * stride];
      const float a1 = part[gid + Idx(i + 1) * stride];
      const float a2 = part[gid + Idx(i + 2) * stride];
      const float a3 = part[gid + Idx(i + 3) * stride];
      acc = (((acc + a0) + a1) + a2) + a3;
    }
    #pragma unroll
    for (; i < SPLIT_K; ++i) {
      acc += part[gid + Idx(i) * stride];
    }
    y[gid] = static_cast<T>(acc);
"""

_COMPENSATED_BF16_HEADER = """
// Metal fast math must round each step of TwoSum before its error is recovered.
inline float omlx_sum_error(float a, float b, float total) {
    volatile float b_approx = total - a;
    volatile float a_approx = total - b_approx;
    volatile float a_error = a - a_approx;
    volatile float b_error = b - b_approx;
    return a_error + b_error;
}
"""

_BF16_SUM = Template("""    $initial
    #pragma unroll
    for (int i = 1; i < $parts; ++i) {
        const float value = $value;
        sum += value;
        magnitude += abs(value);
    }
    const uint bits = as_type<uint>(sum);
    const float midpoint = as_type<float>((bits & 0xffff0000u) | 0x8000u);
    if (abs(sum - midpoint) > magnitude * (float($parts) * 0x1p-23f)) {
        $fast
    }

    sum = $first;
    float correction = 0.0f;
    #pragma unroll
    for (int i = 1; i < $parts; ++i) {
        const float value = $value;
        volatile float total = sum + value;
        correction += omlx_sum_error(sum, value, total);
        sum = total;
    }
    volatile float total = sum + correction;
    const uint word = as_type<uint>(float(total));
    if ((word & 0xffffu) == 0x8000u) {
        const float error = omlx_sum_error(sum, correction, total);
        if (error != 0.0f) {
            const uint away = (word >> 31) == (as_type<uint>(error) >> 31);
            $tie
        }
    }
    $rounded
""")

_COMPENSATED_BF16_SOURCE = """
    static_assert(metal::is_same_v<T, bfloat16_t>, "compensated BF16 output");
    using Idx = metal::conditional_t<IDX64, size_t, uint>;
    const Idx gid = Idx(thread_position_in_grid.x);
    const Idx stride = Idx(part_strides[0]);
""" + _BF16_SUM.substitute(
    initial="float sum = part[gid], magnitude = abs(sum);",
    parts="SPLIT_K",
    value="part[gid + Idx(i) * stride]",
    first="part[gid]",
    fast="y[gid] = T(sum);\n        return;",
    tie="y[gid] = as_type<bfloat>(ushort((word >> 16) + away));\n            return;",
    rounded="y[gid] = T(total);",
)

_SKELETON_SPLITK_BF16_TEXT = (
    _SKELETON_TEXT + "\0" + _COMPENSATED_BF16_HEADER + "\0" + _COMPENSATED_BF16_SOURCE
)
tuning.register_skeleton(
    "dense_tile", _SKELETON_SPLITK_BF16_TEXT, variant="splitk_bf16"
)
_NAX_PACKED_SPLITK_BF16_TEXT = (
    _NAX_PACKED_TEXT + "\0" + _COMPENSATED_BF16_HEADER + "\0" + _COMPENSATED_BF16_SOURCE
)
tuning.register_skeleton(
    "dense_tile",
    _NAX_PACKED_SPLITK_BF16_TEXT,
    variant="packed_prefetch/splitk_bf16",
)

_REGISTER_BF16_REDUCER = """template <int PARTITIONS, typename Pointer, typename Index>
inline bfloat omlx_sum_bf16(Pointer parts, Index stride) {
""" + _BF16_SUM.substitute(
    initial="float sum = parts[0];\n    float magnitude = abs(sum);",
    parts="PARTITIONS",
    value="parts[Index(i) * stride]",
    first="parts[0]",
    fast="return bfloat(sum);",
    tie="return as_type<bfloat>(ushort((word >> 16) + away));",
    rounded="return bfloat(total);",
)

_NAX_BF16_HEADER = (
    _COMPENSATED_BF16_HEADER
    + _REGISTER_BF16_REDUCER
    + "}\n"
    + _NAX_REGISTER_PREFIX
    + """    if constexpr (metal::is_same_v<T, bfloat16_t>) {
    const threadgroup float* parts = (const threadgroup float*)(partials + v);
    vec<T, 4> sum;
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < 4; ++c) {
      sum[c] = omlx_sum_bf16<WK>(parts + c, BM * BN);
    }
    *(device vec<T, 4>*)(y + size_t(row0 + v / (BN / 4)) * n + col0 + (v % (BN / 4)) * 4) = sum;
    } else {
"""
    + _NAX_REGISTER_SUM
    + "\n    }"
    + _NAX_REGISTER_SUFFIX
)
_NAX_BF16_TEXT = _NAX_BF16_HEADER + "\0" + _NAX_SOURCE
tuning.register_skeleton("dense_tile", _NAX_BF16_TEXT, variant="register_bf16")

_PACKED_RUN_TRAITS = r"""
template <typename...>
using omlx_packed_void = void;

template <typename R>
struct DefaultPackedRun {
  using Codes = typename R::Codes;
  using Scale = typename R::P;
  static constant constexpr bool HAS_GROUP_SCALE = false;
  static Codes fetch(thread const R& src, int run) { return src.fetch(run); }
  static Scale fetch_scale(thread const R& src, int g) { return src.params(g); }
  static typename R::P decode_scale(Scale s) { return s; }
  static bool is_slow(thread const typename R::P&) { return false; }
  static float4 decode4(
      thread const typename R::P& p, thread const Codes& q, short g) {
    return float4(
        R::weight(p, q, 4 * g),
        R::weight(p, q, 4 * g + 1),
        R::weight(p, q, 4 * g + 2),
        R::weight(p, q, 4 * g + 3));
  }
  static float4 decode4_fast(
      thread const typename R::P& p, thread const Codes& q, short g) {
    return decode4(p, q, g);
  }
  static float4 decode4_raw(thread const Codes&, short) { return float4(0.0f); }
  static float scale_group(thread const typename R::P&, float acc) {
    return acc;
  }
};

template <typename R, typename = void>
struct SelectPackedRun {
  using type = DefaultPackedRun<R>;
};

template <typename R>
struct SelectPackedRun<
    R,
    omlx_packed_void<decltype(&R::Staged::decode4)>> {
  using type = typename R::Staged;
};

template <typename R>
using PackedRun = typename SelectPackedRun<R>::type;
"""

_STEEL_PACKED_REGISTER_HEADER = (
    r"""
namespace omlx_steel_packed_register {
"""
    + _PACKED_RUN_TRAITS
    + r"""
template <typename T, int K, int BM, int BN, int WK, typename F>
METAL_FUNC void packed_register_mma_fp32(
    const F w,
    const device T* x,
    device T* y,
    const int rows,
    const int n,
    threadgroup float* Ps,
    const uint3 tile,
    const ushort sg,
    const ushort lane) {
  using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
  using frag_t = typename Frag::frag_type;
  using R = typename F::template Runs<K>;
  using P = typename R::P;
  using S = PackedRun<R>;
  using Codes = typename S::Codes;
  constexpr int param_count = R::GROUP < 32 ? 32 / R::GROUP : 1;
  constexpr int BK = 128;
  constexpr short TM = BM / 8;
  constexpr short TN = BN / 8;
  static_assert(TM == 1 || TM == 2, "steel packed_register_fp32: BM is 8 or 16");

  const int row0 = int(tile.y) * BM;
  const int live_rows = metal::min(BM, rows - row0);
  if (live_rows <= 0) {
    return;
  }
  const int y_col = int(tile.x) * BN;
  const short2 coord = Frag::get_coord(lane);
  const short fn = coord.x;
  const short fm = coord.y;

  const device T* xp[TM][2];
  frag_t C[TN][TM];
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; ++mt) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; ++j) {
      const int r = row0 + metal::min(int(8 * mt + fn + j), live_rows - 1);
      xp[mt][j] = x + size_t(r) * size_t(K) + 16 * fm;
    }
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; ++t) {
      C[t][mt] = frag_t(0);
    }
  }
  const bool aligned_x = __builtin_is_aligned(x, sizeof(metal::vec<T, 8>));

  for (int k = int(sg) * BK; k < K; k += WK * BK) {
    Codes ws[TN][4];
    P ps[TN][param_count];
    const uint k_lane = uint(k + 16 * fn);
    const int run0 = int(k_lane >> 3);
    const int grp0 = int(k_lane / uint(R::GROUP));
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; ++t) {
      const R reader(w, size_t(y_col + 8 * t + fm));
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 4; ++r) {
        ws[t][r] = S::fetch(reader, run0 + r);
      }
      STEEL_PRAGMA_UNROLL
      for (short g = 0; g < param_count; ++g) {
        ps[t][g] = reader.params(grp0 + g);
      }
    }

    metal::vec<T, 8> xs[TM][2][2];
    if (aligned_x) {
      STEEL_PRAGMA_UNROLL
      for (short mt = 0; mt < TM; ++mt) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 2; ++j) {
          const device T* xr = xp[mt][j] + k;
          xs[mt][j][0] = *(const device metal::vec<T, 8>*)(xr);
          xs[mt][j][1] = *(const device metal::vec<T, 8>*)(xr + 8);
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short mt = 0; mt < TM; ++mt) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 2; ++j) {
          const device T* xr = xp[mt][j] + k;
          __builtin_memcpy(&xs[mt][j][0], xr, sizeof(xs[mt][j][0]));
          __builtin_memcpy(&xs[mt][j][1], xr + 8, sizeof(xs[mt][j][1]));
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; ++h) {
      STEEL_PRAGMA_UNROLL
      for (short g = 0; g < 2; ++g) {
        frag_t b[4][TM];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; ++i) {
          const short idx = g * 4 + i;
          STEEL_PRAGMA_UNROLL
          for (short mt = 0; mt < TM; ++mt) {
            b[i][mt] =
                frag_t(float(xs[mt][0][h][idx]), float(xs[mt][1][h][idx]));
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; ++t) {
          const float4 w0 = S::decode4(ps[t][8 * h / R::GROUP], ws[t][h], g);
          const float4 w1 =
              S::decode4(ps[t][8 * (h + 2) / R::GROUP], ws[t][h + 2], g);
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 4; ++i) {
            frag_t a(w0[i], w1[i]);
            STEEL_PRAGMA_UNROLL
            for (short mt = 0; mt < TM; ++mt) {
              Frag::mma(C[t][mt], a, b[i][mt], C[t][mt]);
            }
          }
        }
      }
    }
  }

  if constexpr (WK > 1) {
    constexpr int tile_elems = TN * TM * 2;
    if (sg > 0) {
      threadgroup float* p = Ps + (int(sg) - 1) * tile_elems * 32 + int(lane);
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; ++t) {
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; ++mt) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 2; ++j) {
            p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) {
      return;
    }
    for (int s = 0; s < WK - 1; ++s) {
      const threadgroup float* p = Ps + s * tile_elems * 32 + int(lane);
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; ++t) {
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; ++mt) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 2; ++j) {
            C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
          }
        }
      }
    }
  }

  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; ++mt) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; ++j) {
      const int r = row0 + int(8 * mt + fn + j);
      if (r < rows) {
        device T* yr = y + size_t(r) * size_t(n) + y_col + fm;
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; ++t) {
          yr[8 * t] = static_cast<T>(C[t][mt][j]);
        }
      }
    }
  }
}
}
"""
)

_STEEL_PACKED_REGISTER_SOURCE = """
    int rows = 1;
    for (int d = 0; d < x_ndim - 1; ++d) rows *= x_shape[d];
    if constexpr (omlx_tile_face<decltype(w), K>::value) {
      threadgroup float ps[(WM > 1 ? WM - 1 : 1) * BM * BN];
      omlx_steel_packed_register::packed_register_mma_fp32<T, K, BM, BN, WM>(
          w, x, y, rows, int(w_weight_shape[0]), ps, threadgroup_position_in_grid,
          simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
    }
"""
_STEEL_PACKED_REGISTER_TEXT = (
    _STEEL_PACKED_REGISTER_HEADER + "\0" + _STEEL_PACKED_REGISTER_SOURCE
)
tuning.register_skeleton(
    "dense_tile", _STEEL_PACKED_REGISTER_TEXT, variant="packed_register_fp32"
)

_STEEL_PACKED_WIDE_HEADER = (
    r"""
namespace omlx_steel_packed_wide {
"""
    + _PACKED_RUN_TRAITS
    + r"""
template <typename T>
METAL_FUNC float4 load_x4(const device T* ptr, bool aligned) {
  if (aligned) {
    return float4(*(const device metal::vec<T, 4>*)(ptr));
  }
  metal::vec<T, 4> tmp;
  __builtin_memcpy(&tmp, ptr, sizeof(tmp));
  return float4(tmp);
}

template <typename T, int K, int BM, int R_SLOT, int NSG, typename F>
METAL_FUNC void packed_wide_fp32(
    const F w,
    const device T* x,
    device T* y,
    const int rows,
    const int n,
    const uint3 tid,
    const uint sg,
    const uint lane) {
  using R = typename F::template Runs<K>;
  using P = typename R::P;
  using S = PackedRun<R>;
  using Q = typename S::Codes;
  constexpr int K_LANES = 16;
  constexpr int G = K / 32;
  constexpr int ROWS_TG = NSG * 2 * R_SLOT;
  constexpr bool GROUP_SCALE = S::HAS_GROUP_SCALE && (R::GROUP == 32);

  const short k_lane = short(lane % K_LANES);
  const short slot = short(lane / K_LANES);
  const int row0 =
      int(tid.y) * ROWS_TG + int(sg) * (2 * R_SLOT) + int(slot) * R_SLOT;
  const int x0 = int(tid.x) * BM;
  const bool full_m = (x0 + BM <= rows);
  const bool aligned_x = __builtin_is_aligned(x, sizeof(metal::vec<T, 4>));

  const device T* xv[BM];
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < BM; ++m) {
    const int r = (x0 + m < rows) ? (x0 + m) : (rows - 1);
    xv[m] = x + size_t(r) * size_t(K);
  }
  const int wr0 = metal::min(row0, n - 1);
  const int wr1 = metal::min(row0 + (R_SLOT > 1 ? 1 : 0), n - 1);

  float result[R_SLOT][BM];
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < R_SLOT; ++r) {
    STEEL_PRAGMA_UNROLL
    for (short m = 0; m < BM; ++m) {
      result[r][m] = 0.0f;
    }
  }

  const R r0(w, size_t(wr0));
  const R r1(w, size_t(wr1));

  for (int g = int(k_lane); g < G; g += K_LANES) {
    const int k0 = g * 32;
    P p0;
    P p1;
    if constexpr (R::GROUP >= 32) {
      p0 = r0.params(k0 / R::GROUP);
      if constexpr (R_SLOT > 1) {
        p1 = r1.params(k0 / R::GROUP);
      }
    }

    float acc[R_SLOT][BM];
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < R_SLOT; ++r) {
      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < BM; ++m) {
        acc[r][m] = 0.0f;
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < 4; ++s) {
      const int run = g * 4 + int(s);
      if constexpr (R::GROUP < 32) {
        p0 = r0.params((k0 + 8 * int(s)) / R::GROUP);
        if constexpr (R_SLOT > 1) {
          p1 = r1.params((k0 + 8 * int(s)) / R::GROUP);
        }
      }
      if constexpr (R_SLOT > 1) {
        float4 xq0[BM];
        float4 xq1[BM];
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < BM; ++m) {
          const device T* xp = xv[m] + k0 + 8 * int(s);
          xq0[m] = load_x4(xp, aligned_x);
          xq1[m] = load_x4(xp + 4, aligned_x);
        }
        {
          Q q = S::fetch(r0, run);
          float4 w0 = GROUP_SCALE ? S::decode4_raw(q, 0) : S::decode4(p0, q, 0);
          float4 w1 = GROUP_SCALE ? S::decode4_raw(q, 1) : S::decode4(p0, q, 1);
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < BM; ++m) {
            acc[0][m] += metal::dot(w0, xq0[m]);
            acc[0][m] += metal::dot(w1, xq1[m]);
          }
        }
        {
          Q q = S::fetch(r1, run);
          float4 w0 = GROUP_SCALE ? S::decode4_raw(q, 0) : S::decode4(p1, q, 0);
          float4 w1 = GROUP_SCALE ? S::decode4_raw(q, 1) : S::decode4(p1, q, 1);
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < BM; ++m) {
            acc[1][m] += metal::dot(w0, xq0[m]);
            acc[1][m] += metal::dot(w1, xq1[m]);
          }
        }
      } else {
        Q q0 = S::fetch(r0, run);
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h) {
          float4 xq[BM];
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < BM; ++m) {
            xq[m] = load_x4(xv[m] + k0 + 8 * int(s) + 4 * int(h), aligned_x);
          }
          float4 w4 = GROUP_SCALE ? S::decode4_raw(q0, h) : S::decode4(p0, q0, h);
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < BM; ++m) {
            acc[0][m] += metal::dot(w4, xq[m]);
          }
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short m = 0; m < BM; ++m) {
      if constexpr (GROUP_SCALE) {
        result[0][m] += S::scale_group(p0, acc[0][m]);
        if constexpr (R_SLOT > 1) {
          result[1][m] += S::scale_group(p1, acc[1][m]);
        }
      } else {
        result[0][m] += acc[0][m];
        if constexpr (R_SLOT > 1) {
          result[1][m] += acc[1][m];
        }
      }
    }
  }

  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < R_SLOT; ++r) {
    STEEL_PRAGMA_UNROLL
    for (short m = 0; m < BM; ++m) {
      result[r][m] += metal::simd_shuffle_down(result[r][m], 8);
      result[r][m] += metal::simd_shuffle_down(result[r][m], 4);
      result[r][m] += metal::simd_shuffle_down(result[r][m], 2);
      result[r][m] += metal::simd_shuffle_down(result[r][m], 1);
    }
  }

  if (k_lane == 0) {
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < R_SLOT; ++r) {
      if (row0 + int(r) < n) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < BM; ++m) {
          if (full_m || x0 + m < rows) {
            y[size_t(x0 + m) * size_t(n) + size_t(row0 + r)] =
                static_cast<T>(result[r][m]);
          }
        }
      }
    }
  }
}
}
"""
)

_STEEL_PACKED_WIDE_SOURCE = """
    int rows = 1;
    for (int d = 0; d < x_ndim - 1; ++d) rows *= x_shape[d];
    if constexpr (omlx_tile_face<decltype(w), K>::value) {
      omlx_steel_packed_wide::packed_wide_fp32<T, K, BM, R_SLOT, NSG>(
          w, x, y, rows, int(w_weight_shape[0]),
          threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
          thread_index_in_simdgroup);
    }
"""
_STEEL_PACKED_WIDE_TEXT = _STEEL_PACKED_WIDE_HEADER + "\0" + _STEEL_PACKED_WIDE_SOURCE
tuning.register_skeleton("dense_tile", _STEEL_PACKED_WIDE_TEXT, variant="packed_wide")

_NAX_PACKED_REGISTER_HEADER = (
    _COMPENSATED_BF16_HEADER
    + _REGISTER_BF16_REDUCER
    + "}\n"
    + r"""
using namespace metal;
namespace omlx_nax_packed_register {
using namespace mlx::steel;
"""
    + _PACKED_RUN_TRAITS
    + r"""
template <typename T, ushort N>
METAL_FUNC vec<T, N> load_act(const device T* p, bool aligned) {
  if (aligned) {
    return *(const device vec<T, N>*)(p);
  }
  vec<T, N> value;
  __builtin_memcpy(&value, p, sizeof(value));
  return value;
}

template <
    typename T,
    int K,
    int BM,
    int BN,
    int BK,
    int WK,
    bool COMPENSATE,
    bool COMP_BF16,
    typename F>
METAL_FUNC void packed_register_tile(
    const F w,
    const device T* x,
    device T* y,
    int rows,
    int n,
    threadgroup float4* partials,
    uint3 group,
    uint sg,
    uint lane) {
  using R = typename F::template Runs<K>;
  using S = PackedRun<R>;
  using Codes = typename S::Codes;
  constexpr int tiles = BN / 16, values = BK / 4;
  static_assert(BM == 8 || BM == 16, "one row fragment");
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      BN,
      32,
      false,
      true,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto residual = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a)>,
      metal::remove_addrspace_t<decltype(b)>,
      float>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8 * tiles; ++i) {
    acc[i] = 0.f;
  }

  const short2 sc = BaseNAXFrag::get_coord();
  const int row0 = group.y * BM, col0 = group.x * BN;
  const int live = min(BM, rows - row0);
  const int lane_offset = (sc.x / 4) * values;
  const bool aligned_x = __builtin_is_aligned(x, sizeof(vec<T, 8>));

  for (int kb = int(sg) * BK; kb < K; kb += WK * BK) {
    const int k = kb + lane_offset;
    Codes codes[2 * tiles][values / R::RUN];
    constexpr short groups = (values + R::GROUP - 1) / R::GROUP;
    typename R::P params[2 * tiles][groups];
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2 * tiles; ++h) {
      const R reader(w, size_t(col0 + 8 * h + sc.y));
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < values / R::RUN; ++i) {
        codes[h][i] = S::fetch(reader, k / R::RUN + i);
      }
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < groups; ++i) {
        params[h][i] = reader.params(k / R::GROUP + i);
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short run = 0; run < values / R::RUN; ++run) {
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h) {
        const int row = 8 * h + sc.y;
        const vec<T, 8> xv = (8 * h < BM && row < live)
            ? load_act<T, 8>(
                  x + size_t(row0 + row) * K + k + run * 8, aligned_x)
            : vec<T, 8>(0);
        STEEL_PRAGMA_UNROLL
        for (short g = 0; g < 2; ++g) {
          STEEL_PRAGMA_UNROLL
          for (short c = 0; c < 4; ++c) {
            a[g * 8 + h * 4 + c] = xv[g * 4 + c];
          }
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < tiles; ++j) {
            const short wr = 2 * j + h;
            const float4 w4 = S::decode4(
                params[wr][run * 8 / R::GROUP], codes[wr][run], g);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) {
              const short slot = (g * tiles + j) * 8 + h * 4 + c;
              const T high = T(w4[c]);
              b[slot] = high;
              if constexpr (COMPENSATE) {
                residual[slot] = T(w4[c] - float(high));
              }
            }
          }
        }
      }
      op.run(a, b, acc);
      if constexpr (COMPENSATE) {
        op.run(a, residual, acc);
      }
    }
  }

  STEEL_PRAGMA_UNROLL
  for (short h = 0; h < BM / 8; ++h) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < tiles; ++j) {
      float4 v;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; ++i) {
        v[i] = acc[8 * j + 4 * h + i];
      }
      partials[(sg * BM + h * 8 + sc.y) * (BN / 4) + j * 4 + sc.x / 4] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint v = sg * 32 + lane;
  if (v < uint(live * (BN / 4))) {
    if constexpr (COMP_BF16 && metal::is_same_v<T, bfloat16_t>) {
      const threadgroup float* parts = (const threadgroup float*)(partials + v);
      vec<T, 4> sum;
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) {
        sum[c] = omlx_sum_bf16<WK>(parts + c, BM * BN);
      }
      *(device vec<T, 4>*)(y + size_t(row0 + v / (BN / 4)) * n + col0 +
                           (v % (BN / 4)) * 4) = sum;
    } else {
      float4 sum = 0;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < WK; ++i) {
        sum += partials[i * BM * (BN / 4) + v];
      }
      *(device vec<T, 4>*)(y + size_t(row0 + v / (BN / 4)) * n + col0 +
                           (v % (BN / 4)) * 4) = vec<T, 4>(sum);
    }
  }
}
}
"""
)

_NAX_PACKED_REGISTER_SOURCE = """
    int rows = 1;
    for (int d = 0; d < x_ndim - 1; ++d) {
      rows *= x_shape[d];
    }
    threadgroup float4 partials[WM * BM * (BN / 4)];
    if constexpr (omlx_tile_face<decltype(w), K>::value) {
      if (BM == 8 && rows < 8 &&
          (!__builtin_is_aligned(x, 16) || !__builtin_is_aligned(w_weight, 16))) {
        omlx_nax_packed_register::packed_register_tile<
            T, K, BM, BN, BK, WM, true, COMP_BF16>(
            w, x, y, rows, int(w_weight_shape[0]), partials,
            threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
      } else {
        omlx_nax_packed_register::packed_register_tile<
            T, K, BM, BN, BK, WM, false, COMP_BF16>(
            w, x, y, rows, int(w_weight_shape[0]), partials,
            threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
      }
    }
"""
_NAX_PACKED_REGISTER_TEXT = (
    _NAX_PACKED_REGISTER_HEADER + "\0" + _NAX_PACKED_REGISTER_SOURCE
)
tuning.register_skeleton(
    "dense_tile", _NAX_PACKED_REGISTER_TEXT, variant="packed_register"
)

_NAX_PACKED_QMV_HEADER = (
    r"""
using namespace metal;
namespace omlx_nax_packed_qmv {
using namespace mlx::steel;
"""
    + _PACKED_RUN_TRAITS
    + r"""
template <typename T, ushort N, bool ALIGN_X>
METAL_FUNC vec<T, N> load_act(const device T* p) {
  if constexpr (ALIGN_X) {
    return *(const device vec<T, N>*)(p);
  }
  vec<T, N> value;
  __builtin_memcpy(&value, p, sizeof(value));
  return value;
}

template <typename T, int K, int BN, int WK, bool ALIGN_X, typename F>
METAL_FUNC void packed_qmv_nax_tile(
    const F w,
    const device T* x,
    device T* y,
    const int rows,
    const int n,
    threadgroup float* Ps,
    const uint3 group,
    const uint sg,
    const uint lane) {
  (void)lane;
  using Frag = BaseNAXFrag;
  using R = typename F::template Runs<K>;
  using P = typename R::P;
  using S = PackedRun<R>;
  using Codes = typename S::Codes;
  using Scale = typename S::Scale;
  constexpr int BK = 128;
  constexpr short TK = BK / 16;
  constexpr short TN = BN / 16;
  constexpr short groups = R::GROUP < 32 ? 32 / R::GROUP : 1;
  static_assert(BN % 32 == 0, "packed_qmv_nax: BN is a multiple of 32");

  const short2 coord = Frag::get_coord();
  const short fm = coord.y;
  const int k_lane = 8 * int(coord.x);
  const int row0 = int(group.y) * 16;
  const int live = min(16, rows - row0);
  if (live <= 0) {
    return;
  }
  const int y_col = int(group.x) * BN;
  const bool x_rows[2] = {int(fm) < live, int(fm) + 8 < live};
  const device T* x0 =
      x + size_t(row0 + min(int(fm), live - 1)) * size_t(K) + k_lane;
  const device T* x1 =
      x + size_t(row0 + min(int(fm) + 8, live - 1)) * size_t(K) + k_lane;

  NAXTile<float, 1, TN> Dtile;
  Dtile.clear();

  for (int k = int(sg) * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[2][4];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 4; ++i) {
      xs[0][i] = x_rows[0] ? load_act<T, 8, ALIGN_X>(x0 + k + 8 * i) : vec<T, 8>(0);
      xs[1][i] = x_rows[1] ? load_act<T, 8, ALIGN_X>(x1 + k + 8 * i) : vec<T, 8>(0);
    }
    Codes ws[TN][2][4];
    Scale ss[TN][2][groups];
    const int run0 = (k + k_lane) / R::RUN;
    const int grp0 = (k + k_lane) / R::GROUP;
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; ++t) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; ++r) {
        const R reader(w, size_t(y_col + 16 * t + 8 * r + int(fm)));
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; ++i) {
          ws[t][r][i] = S::fetch(reader, run0 + i);
        }
        STEEL_PRAGMA_UNROLL
        for (short g = 0; g < groups; ++g) {
          ss[t][r][g] = S::fetch_scale(reader, grp0 + g);
        }
      }
    }

    P ps[TN][2][groups];
    bool any_slow = false;
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; ++t) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; ++r) {
        STEEL_PRAGMA_UNROLL
        for (short g = 0; g < groups; ++g) {
          ps[t][r][g] = S::decode_scale(ss[t][r][g]);
          any_slow = any_slow || S::is_slow(ps[t][r][g]);
        }
      }
    }

    if (__builtin_expect(!metal::simd_any(any_slow), 1)) {
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < TK; ++f) {
        typename Frag::template dtype_frag_t<T> a;
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
          }
        }
        typename Frag::template dtype_frag_t<T> b[TN];
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; ++t) {
          STEEL_PRAGMA_UNROLL
          for (short r = 0; r < 2; ++r) {
            const float4 w4 = S::decode4_fast(
                ps[t][r][(4 * f) / R::GROUP], ws[t][r][f / 2], f % 2);
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              b[t][4 * r + j] = T(w4[j]);
            }
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; t += 2) {
          Frag::mma(
              Dtile.frag_at(0, t),
              Dtile.frag_at(0, t + 1),
              a,
              metal::bool_constant<false>{},
              b[t],
              b[t + 1],
              metal::bool_constant<true>{});
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short f = 0; f < TK; ++f) {
        typename Frag::template dtype_frag_t<T> a;
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
          }
        }
        typename Frag::template dtype_frag_t<T> b[TN];
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; ++t) {
          STEEL_PRAGMA_UNROLL
          for (short r = 0; r < 2; ++r) {
            const float4 w4 = S::decode4(
                ps[t][r][(4 * f) / R::GROUP], ws[t][r][f / 2], f % 2);
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              b[t][4 * r + j] = T(w4[j]);
            }
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; t += 2) {
          Frag::mma(
              Dtile.frag_at(0, t),
              Dtile.frag_at(0, t + 1),
              a,
              metal::bool_constant<false>{},
              b[t],
              b[t + 1],
              metal::bool_constant<true>{});
        }
      }
    }
  }

  if constexpr (WK > 1) {
    if (sg > 0) {
      Dtile.template store<float, BN, 1>(Ps + (int(sg) - 1) * 16 * BN);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) {
      return;
    }
    for (int i = 0; i < WK - 1; ++i) {
      NAXTile<float, 1, TN> Ptile;
      Ptile.template load<float, BN, 1>(Ps + i * 16 * BN);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < Dtile.kNumFrags; ++j) {
        Dtile.val_frags[j] += Ptile.val_frags[j];
      }
    }
  }
  Dtile.store_rows(y + size_t(row0) * size_t(n) + y_col, n, live);
}
}
"""
)

_NAX_PACKED_QMV_SOURCE = """
    int rows = 1;
    for (int d = 0; d < x_ndim - 1; ++d) {
      rows *= x_shape[d];
    }
    threadgroup float ps[(WM > 1 ? WM - 1 : 1) * 16 * BN];
    if constexpr (omlx_tile_face<decltype(w), K>::value) {
      if (__builtin_is_aligned(x, sizeof(metal::vec<T, 8>))) {
        omlx_nax_packed_qmv::packed_qmv_nax_tile<T, K, BN, WM, true>(
            w, x, y, rows, int(w_weight_shape[0]), ps,
            threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
      } else {
        omlx_nax_packed_qmv::packed_qmv_nax_tile<T, K, BN, WM, false>(
            w, x, y, rows, int(w_weight_shape[0]), ps,
            threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
      }
    }
"""
_NAX_PACKED_QMV_TEXT = _NAX_PACKED_QMV_HEADER + "\0" + _NAX_PACKED_QMV_SOURCE
tuning.register_skeleton("dense_tile", _NAX_PACKED_QMV_TEXT, variant="packed_qmv_nax")


class _WideBinding(NamedTuple):
    kernel: Any
    operands: tuple


class DenseRoute(NamedTuple):
    """One construction-time schedule bucket: every row count up to ``hi``
    (None = the tail) takes ``backend``'s route with ``policy`` (None for an
    unmeasured Dot fallback). Backends: dot, mlx, wide, steel, nax, mma, msg."""

    hi: int | None
    backend: str
    policy: object


class DensePlan(NamedTuple):
    """Construction-time dense prefill plan for one FormatLinear layer."""

    face: Tile
    operands: tuple
    proof: kernels.Proof
    said: tuple[str, str]
    schedule: tuple[DenseRoute, ...]
    schedules: dict[mx.Dtype, tuple[DenseRoute, ...]]
    k: int
    n: int
    bits: int
    group_size: int
    row_limit: int
    binding: kernels.ProofBinding


_NAX_VARIANTS = frozenset(
    {
        "nax",
        "register_bf16",
        "packed_prefetch",
        "packed_register",
        "packed_qmv_nax",
    }
)
_STEEL_VARIANTS = frozenset(
    {
        "steel",
        "register_fp32",
        "register_qmv_fp32",
        "packed_register_fp32",
        "packed_wide",
    }
)
_PACKED_VARIANTS = frozenset(
    {
        "packed_prefetch",
        "packed_register",
        "packed_qmv_nax",
        "packed_register_fp32",
        "packed_wide",
    }
)


def _nax_body(interleaved_weights: bool, variant: str | None = None):
    if variant == "register_bf16":
        return "omlx_nax_dense_bf16", _NAX_BF16_HEADER
    if variant == "packed_register":
        return "omlx_nax_packed_register", _NAX_PACKED_REGISTER_HEADER
    if variant == "packed_qmv_nax":
        return "omlx_nax_packed_qmv", _NAX_PACKED_QMV_HEADER
    if variant == "packed_prefetch":
        header = _NAX_PACKED_HEADER
        if interleaved_weights:
            header = "#define OMLX_INTERLEAVED_WEIGHTS 1\n" + header
        return "omlx_nax_packed_dense", header
    if interleaved_weights:
        return (
            "omlx_nax_interleaved_dense",
            "#define OMLX_INTERLEAVED_WEIGHTS 1\n" + _NAX_HEADER,
        )
    return "omlx_nax_dense", _NAX_HEADER


def _nax_source(variant: str | None = None) -> str:
    if variant == "packed_register":
        return _NAX_PACKED_REGISTER_SOURCE
    if variant == "packed_qmv_nax":
        return _NAX_PACKED_QMV_SOURCE
    if variant == "packed_prefetch":
        return _NAX_PACKED_SOURCE
    return _NAX_SOURCE


def _steel_body(schedule: str):
    if schedule == "register_fp32":
        return "omlx_steel_register", _STEEL_REGISTER_HEADER, _STEEL_REGISTER_SOURCE
    if schedule == "register_qmv_fp32":
        return "omlx_steel_register_qmv", _STEEL_QMV_HEADER, _STEEL_QMV_SOURCE
    if schedule == "packed_register_fp32":
        return (
            "omlx_steel_packed_register",
            _STEEL_PACKED_REGISTER_HEADER,
            _STEEL_PACKED_REGISTER_SOURCE,
        )
    if schedule == "packed_wide":
        return (
            "omlx_steel_packed_wide",
            _STEEL_PACKED_WIDE_HEADER,
            _STEEL_PACKED_WIDE_SOURCE,
        )
    return "omlx_steel_dense", _STEEL_HEADER, _STEEL_SOURCE


def _build_impl(face: Tile, backend: str, interleaved_weights: bool = False):
    if backend in _NAX_VARIANTS:
        header = _nax_headers()
        prefix, body_hdr = _nax_body(interleaved_weights, backend)
        body_src = _nax_source(backend)
    elif backend in _STEEL_VARIANTS:
        header = _steel_headers()
        prefix, body_hdr, body_src = _steel_body(backend)
    else:
        raise ValueError(f"unsupported dense tile backend: {backend!r}")
    if header is None:
        return None
    matrices = kernels.Matrices()
    if backend in _PACKED_VARIANTS:
        face = face.staged
    inputs = ["x", *matrices.add("w", face)]
    source = matrices.declarations + body_src
    staged = matrices.staged_bytes
    if backend in ("nax", "packed_prefetch") and staged:
        # Staged tables occupy threadgroup memory: subtract them from PAD so
        # the occupancy budget stays unchanged (owner rule 20).
        source = source.replace(
            "PAD / sizeof(T)];",
            f"(PAD > {staged} ? PAD - {staged} : 0) / sizeof(T)];",
        )
    return mx.fast.metal_kernel(
        name=f"{prefix}_{face.key}",
        input_names=inputs,
        output_names=["y"],
        header=header + matrices.header + body_hdr,
        source=source,
    )


_build_cached = cache(_build_impl)


def _build(face: Tile, backend: str, interleaved_weights: bool = False):
    """Build (once) the steel or NAX dense kernel with normalized cache keys."""
    return _build_cached(
        face,
        backend,
        (bool(interleaved_weights) if backend in ("nax", "packed_prefetch") else False),
    )


_build.__wrapped__ = _build_impl
_build.cache_clear = _build_cached.cache_clear
_build.cache_info = _build_cached.cache_info


def _kernel(face: Tile, policy: DenseTilePolicy):
    """Build (once) the unified steel or NAX dense kernel for ``face``."""
    with _lock:
        if policy.backend == "nax" and policy.interleaved_weights:
            return _build(face, policy.skeleton_variant or policy.backend, True)
        if policy.skeleton_variant:
            return _build(face, policy.skeleton_variant)
        return _build(face, policy.backend)


@cache
def _build_splitk_accum(compensated_bf16: bool = False):
    name = "omlx_dense_splitk_bf16" if compensated_bf16 else "omlx_dense_splitk_accum"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["part"],
        output_names=["y"],
        header=_COMPENSATED_BF16_HEADER if compensated_bf16 else "",
        source=_COMPENSATED_BF16_SOURCE if compensated_bf16 else _SPLITK_ACCUM_SOURCE,
    )


def _splitk_accum_kernel(compensated_bf16: bool = False):
    """Build (once) the fused single-pass split-K FP32 reduce + cast kernel."""
    with _lock:
        return _build_splitk_accum(compensated_bf16)


def _splitk_accum(
    part: mx.array,
    out_shape: tuple[int, ...],
    dtype: mx.Dtype,
    *,
    compensated_bf16: bool = False,
) -> mx.array:
    """Single-pass FP32 split-K accumulation in ascending partition order."""
    split_k = part.shape[0]
    total = part.size // split_k
    if total == 0:
        return mx.zeros(out_shape, dtype=dtype)
    tg = 128 if total <= 32768 else 256
    idx64 = part.size >= (1 << 32)
    return _splitk_accum_kernel(compensated_bf16)(
        inputs=[part],
        template=[("T", dtype), ("SPLIT_K", split_k), ("IDX64", idx64)],
        grid=(total, 1, 1),
        threadgroup=(min(tg, total), 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )[0]


def source_digest() -> str:
    """CPU-only SHA-256 digest of the unified steel and NAX dense Metal text
    over every table-free affine tile face plus the fused split-K accumulate
    (owner rule 20)."""
    digest = hashlib.sha256()
    count = 0
    for prefix, body_hdr, body_src in (
        ("omlx_steel_dense", _STEEL_HEADER, _STEEL_SOURCE),
        (*_nax_body(False), _NAX_SOURCE),
        (*_nax_body(True), _NAX_SOURCE),
    ):
        for bits in (2, 3, 4, 5, 6, 8):
            for gs in (32, 64, 128):
                for dtype in (mx.bfloat16, mx.float16):
                    face = affine.tile_face(bits, gs, dtype)
                    matrices = kernels.Matrices()
                    matrices.add("w", face)
                    for part in (
                        f"{prefix}_{face.key}",
                        matrices.header + body_hdr,
                        matrices.declarations + body_src,
                    ):
                        digest.update(part.encode() + b"\0")
                    count += 1
    digest.update(b"splitk_accum\0" + _SPLITK_ACCUM_SOURCE.encode() + b"\0")
    count += 1
    return f"{count} {digest.hexdigest()}"


def _default_steel_policy(rows: int, n: int, k: int) -> DenseTilePolicy:
    """Measured M3 Ultra (applegpu_g15d) steel parity floor."""
    align_n = n % 32 == 0
    if rows <= 32:
        return DenseTilePolicy(
            "steel",
            32,
            32,
            32,
            2,
            2,
            align_n,
            x_nreads=8,
            param_staging=ParamStaging.PER_STEP,
        )
    if rows <= 48:
        return DenseTilePolicy(
            "steel",
            16,
            32,
            32,
            1,
            2,
            align_n,
            x_nreads=4,
            param_staging=ParamStaging.PER_STEP,
        )
    if n < 320:
        if n <= 32 and rows >= 1025:
            return DenseTilePolicy(
                "steel",
                16,
                32,
                32,
                1,
                2,
                align_n,
                x_nreads=4,
                param_staging=ParamStaging.PER_STEP,
            )
        return DenseTilePolicy(
            "steel",
            32,
            32,
            32,
            2,
            2,
            align_n,
            x_nreads=8,
            param_staging=ParamStaging.PER_STEP,
        )
    if n <= 512 and rows <= 512:
        return DenseTilePolicy(
            "steel",
            32,
            32,
            32,
            2,
            2,
            align_n,
            x_nreads=8,
            param_staging=ParamStaging.PER_STEP,
        )
    if rows <= 64 and n < 2560:
        return DenseTilePolicy(
            "steel",
            32,
            32,
            32,
            2,
            2,
            align_n,
            x_nreads=8,
            param_staging=ParamStaging.PER_STEP,
        )
    return DenseTilePolicy(
        "steel",
        64,
        32,
        32,
        2,
        2,
        align_n,
        x_nreads=8,
        param_staging=ParamStaging.PER_STEP,
    )


def _default_nax_policy(bits: int, rows: int, n: int, k: int) -> DenseTilePolicy:
    """Measured M5 Max (applegpu_g17s) NAX parity floor."""
    if bits == 4 and n == k and n in (2048, 2560) and 4 <= rows <= 512:
        if rows <= 16:
            return DenseTilePolicy(
                "nax",
                8 if rows <= 8 else 16,
                32 if n == 2048 and rows > 8 else 16,
                128 if n == 2048 else 64,
                8,
                1,
                sched="register",
            )
        if rows <= 128:
            split = 2 if rows <= 64 else 1
            return DenseTilePolicy(
                "nax", 64, 32, 64, 4, 1, split_k=split, sched="prefetch"
            )
        if n == 2048:
            if rows <= 224:
                return DenseTilePolicy(
                    "nax",
                    32,
                    32,
                    64,
                    2,
                    1,
                    gx=32,
                    sched="prefetch",
                    row_pad=0,
                    interleaved_weights=True,
                )
            bm, bn = (128, 64) if rows <= 256 else (64, 32)
            return DenseTilePolicy(
                "nax", bm, bn, 64, bm // 16, 1, gx=32, sched="prefetch"
            )
        if rows <= 320:
            return DenseTilePolicy(
                "nax",
                64,
                64,
                64,
                4,
                1,
                sched="prefetch",
                row_pad=0,
                interleaved_weights=True,
            )
        return DenseTilePolicy(
            "nax", 64, 64, 64, 4, 1, sched="prefetch", row_pad=16, gx=32, pad_bytes=4096
        )
    align_n = n % 64 == 0
    align_k64 = k % 64 == 0
    if rows <= 32:
        sched = "db" if (align_n and align_k64) else "seg"
        return DenseTilePolicy(
            "nax", 32, 64, 64, 2, 2, align_n, gx=0, pad_bytes=0, sched=sched
        )
    n_cols = (n + 63) // 64
    tgs_128 = ((rows + 127) // 128) * n_cols
    if k % 128 == 0 and k >= 640 and rows >= 128:
        if tgs_128 >= 160:
            return DenseTilePolicy(
                "nax",
                128,
                64,
                128,
                4,
                2,
                align_n,
                gx=32,
                pad_bytes=8192,
                sched="seg",
            )
        if rows > 320 and tgs_128 >= 80:
            return DenseTilePolicy(
                "nax",
                128,
                64,
                128,
                4,
                2,
                align_n,
                gx=32,
                pad_bytes=0,
                sched="seg",
            )
    if k % 128 == 0 and k >= 1024 and (bits <= 4 or rows <= 128):
        return DenseTilePolicy(
            "nax", 64, 64, 128, 2, 2, align_n, gx=32, pad_bytes=0, sched="seg"
        )
    return DenseTilePolicy(
        "nax", 64, 64, 64, 2, 2, align_n, gx=0, pad_bytes=0, sched="seg"
    )


def _default_policy(
    tensor_units: bool, bits: int, rows: int, n: int, k: int
) -> DenseTilePolicy:
    """The skeleton's parity floor when the per-chip tuning table has no entry."""
    if tensor_units:
        return _default_nax_policy(bits, rows, n, k)
    return _default_steel_policy(rows, n, k)


_CHIP_RE = re.compile(r"^applegpu_g\d+[a-z]?(?:_|$)")


def _chip_recognized(chip: str) -> bool:
    """Whether the row schedule knows this host's chip family."""
    return bool(_CHIP_RE.match(chip or ""))


def _wide_legal(face: Tile, k: int, chip: str) -> bool:
    """The wide route's construction-time legality (rule 25: format faces
    only, no stock-only gate)."""
    return (
        _chip_recognized(chip)
        and k > 0
        and k % 8 == 0
        and kernels.table_bytes(face) <= 32768
    )


_UNSET = object()


def table_group(fmt, group_size: int) -> int:
    """The tuning-table group: a row-scale format declares its own."""
    return group_size or getattr(fmt, "row_tile_group", 128)


def _dot_ungrouped_dram_bound(bound: int, dot_vpt: int, k: int, n: int) -> bool:
    if bound < 3 or dot_vpt < 1 or k < 4096 or n < 256:
        return False
    limit = kernels.ROW_VALUES_BUDGET // dot_vpt
    return not any(g <= limit and bound % g == 0 for g in (4, 3, 2))


def _small_register_multitile(pol: DenseTilePolicy, bound: int) -> bool:
    return (
        pol.backend == "steel"
        and pol.sched == "register_fp32"
        and pol.bm <= 4
        and pol.bm < bound
    )


def _lookup_steel_register_fallback(
    table_face: Tile,
    face: Tile,
    dtype: mx.Dtype,
    bits: int,
    group: int,
    k: int,
    n: int,
    lo: int,
    bound: int,
    *,
    tensor_units: bool,
    chip: str,
) -> DenseTilePolicy | None:
    if tensor_units or not (3 <= lo <= bound < 8) or k < 4096 or n < 256:
        return None
    for probe in (4, 8):
        if probe <= bound:
            continue
        up = tuning.lookup(
            "dense_tile",
            table_face,
            dtype=dtype,
            bits=bits,
            group=group,
            n=n,
            k=k,
            rows=probe,
            chip=chip,
        )
        if (
            isinstance(up, DenseTilePolicy)
            and up.backend == "steel"
            and up.sched == "register_fp32"
            and up.bm >= bound
            and up.is_legal(face, k, n, bound, chip, dtype)
        ):
            return up
    return None


def _resolve_cell(
    layer,
    face: Tile,
    dtype: mx.Dtype,
    lo: int,
    hi: int | None,
    sample: int,
    *,
    tensor_units: bool,
    chip: str,
    dot_ok: bool = True,
    dot_vpt: int = 0,
) -> DenseRoute:
    """One schedule bucket's route, resolved from the DATA once (rule 28).

    Measured entries win across dense_tile, mma_tile, and msg_tile (ranked by
    tuning.match_rank). At the measured M5 q4 widths the register schedule
    also serves faces without a table entry. Other small buckets retain
    their affine, wide, or Dot fallback.
    """
    k, n = layer.input_dims, layer.output_dims
    bound = sample if hi is None else hi
    candidates: list[tuple[int, str, str, object]] = []
    table_face = (
        affine.tile_face(layer.bits, layer.group_size, dtype)
        if layer.mode == "oqh_affine"
        else face
    )
    group = table_group(layer.fmt, layer.group_size)
    # Stock affine keeps its tuned small-M entries and mlx fallback.
    steel_fb = (
        None
        if layer.mode == "affine"
        else _lookup_steel_register_fallback(
            table_face,
            face,
            dtype,
            layer.bits,
            group,
            k,
            n,
            lo,
            bound,
            tensor_units=tensor_units,
            chip=chip,
        )
    )
    pol = tuning.lookup(
        "dense_tile",
        table_face,
        dtype=dtype,
        bits=layer.bits,
        group=group,
        n=n,
        k=k,
        rows=sample,
        chip=chip,
    )
    if (
        isinstance(pol, DenseTilePolicy)
        and not (
            pol.backend == "nax"
            and (not tensor_units or pol.wm * pol.wn * 32 < 2 * pol.bn)
        )
        and not (pol.backend == "mlx" and layer.mode != "affine")
        and not (pol.backend == "wide" and not _wide_legal(face, k, chip))
        and not (
            pol.backend == "dot"
            and (
                not dot_ok
                or bound > tuning.schema._DOT_MAX_ROWS
                or (
                    steel_fb is not None
                    and _dot_ungrouped_dram_bound(bound, dot_vpt, k, n)
                )
            )
        )
        and not (steel_fb is not None and _small_register_multitile(pol, bound))
    ):
        candidates.append((2, "dense_tile", pol.backend, pol))
    for prio, route_name, backend, cls in (
        (1, "mma_tile", "mma", MmaTilePolicy),
        (0, "msg_tile", "msg", MsgTilePolicy),
    ):
        data = tuning.lookup(
            route_name,
            table_face,
            dtype=dtype,
            bits=layer.bits,
            group=group,
            n=n,
            k=k,
            rows=sample,
            chip=chip,
        )
        if isinstance(data, cls) and data.is_legal(face, k, n, bound, chip, dtype):
            candidates.append((prio, route_name, backend, data))
    if len(candidates) == 1:
        _, _, backend, chosen = candidates[0]
        return DenseRoute(hi, backend, chosen)
    if candidates:
        _, _, backend, chosen = max(
            candidates,
            key=lambda item: (
                tuning.match_rank(
                    item[1],
                    table_face,
                    dtype=dtype,
                    bits=layer.bits,
                    group=group,
                    n=n,
                    k=k,
                    rows=sample,
                    chip=chip,
                ),
                item[0],
            ),
        )
        return DenseRoute(hi, backend, chosen)
    if tensor_units and 4 <= lo <= bound <= 16:
        default = _default_nax_policy(layer.bits, sample, n, k)
        if default.sched == "register" and default.is_legal(
            face, k, n, bound, chip, dtype
        ):
            return DenseRoute(hi, "nax", default)
    if hi is not None and hi <= 16:
        # Rule 28 / lead H4: unmeasured below-17 rows take MLX's matmul for
        # an affine face, the format-generic wide route for a plugin when
        # legal, else the Dot plan; never the prefill default tiles.
        if layer.mode == "affine":
            return DenseRoute(hi, "mlx", DenseTilePolicy("mlx"))
        if steel_fb is not None:
            return DenseRoute(hi, "steel", steel_fb)
        if _wide_legal(face, k, chip):
            return DenseRoute(hi, "wide", DenseTilePolicy("wide"))
        return DenseRoute(hi, "dot", None)
    default = _default_policy(tensor_units, layer.bits, sample, n, k)
    if default.is_legal(face, k, n, bound, chip, dtype, tail=True):
        return DenseRoute(hi, default.backend, default)
    if layer.mode == "affine":
        return DenseRoute(hi, "mlx", DenseTilePolicy("mlx"))
    return DenseRoute(hi, "dot", None)


def _build_schedule(
    layer,
    face: Tile,
    dtype: mx.Dtype,
    *,
    tensor_units: bool,
    chip: str,
    dot_ok: bool = True,
    dot_vpt: int = 0,
) -> tuple[DenseRoute, ...]:
    cuts = tuple(
        sorted(
            {
                1,
                16,
                *tuning.row_bounds("dense_tile", chip=chip),
                *tuning.row_bounds("mma_tile", chip=chip),
                *tuning.row_bounds("msg_tile", chip=chip),
            }
        )
    )
    schedule: list[DenseRoute] = [DenseRoute(1, "dot", None)]
    lo = 2
    for top in cuts:
        if top < 2:
            continue
        route = _resolve_cell(
            layer,
            face,
            dtype,
            lo,
            top,
            top,
            tensor_units=tensor_units,
            chip=chip,
            dot_ok=dot_ok,
            dot_vpt=dot_vpt,
        )
        last = schedule[-1]
        if last.backend == route.backend and last.policy == route.policy:
            schedule[-1] = DenseRoute(top, route.backend, route.policy)
        else:
            schedule.append(DenseRoute(top, route.backend, route.policy))
        lo = top + 1
    tail_sample = max(4096, (cuts[-1] + 1) if cuts else 4096)
    tail = _resolve_cell(
        layer,
        face,
        dtype,
        lo,
        None,
        tail_sample,
        tensor_units=tensor_units,
        chip=chip,
        dot_ok=dot_ok,
        dot_vpt=dot_vpt,
    )
    last = schedule[-1]
    if last.backend == tail.backend and last.policy == tail.policy:
        schedule[-1] = DenseRoute(None, tail.backend, tail.policy)
    else:
        schedule.append(DenseRoute(None, tail.backend, tail.policy))
    return tuple(schedule)


def build_plan(
    layer,
    *,
    tensor_units: bool,
    chip: str | None = None,
    dot_face: Any = _UNSET,
    _schedule_cache: dict | None = None,
) -> DensePlan | None:
    """Build a layer's construction-time dense prefill plan once."""
    k, n = layer.input_dims, layer.output_dims
    face = formats.tile(layer, k, n)
    if face is None:
        return None
    if chip == "":
        raise ValueError("tuning: a dense plan names its chip")
    chip_id = tuning.current_chip() if chip is None else chip
    if dot_face is _UNSET:
        dot_face = None if k < 8 else formats.dot(layer, k, n)
        if dot_face is not None and n % 8 and dot_face.vpt < 1:
            dot_face = None
    plan_dtypes = tuple(
        dt for dt in (mx.bfloat16, mx.float16) if face.exact_for(dt)
    ) or (mx.bfloat16, mx.float16)
    if _schedule_cache is not None:
        schedules = {}
        for dt in plan_dtypes:
            dot_ok = dot_face is not None and dot_face.exact_for(dt)
            dot_vpt = dot_face.vpt if dot_ok else 0
            cache_key = (
                layer.mode,
                face,
                dt,
                layer.bits,
                layer.group_size,
                k,
                n,
                tensor_units,
                chip_id,
                dot_ok,
                dot_vpt,
            )
            sched = _schedule_cache.get(cache_key)
            if sched is None:
                sched = _build_schedule(
                    layer,
                    face,
                    dt,
                    tensor_units=tensor_units,
                    chip=chip_id,
                    dot_ok=dot_ok,
                    dot_vpt=dot_vpt,
                )
                _schedule_cache[cache_key] = sched
            schedules[dt] = sched
    else:
        schedules = {}
        for dt in plan_dtypes:
            dot_ok = dot_face is not None and dot_face.exact_for(dt)
            schedules[dt] = _build_schedule(
                layer,
                face,
                dt,
                tensor_units=tensor_units,
                chip=chip_id,
                dot_ok=dot_ok,
                dot_vpt=dot_face.vpt if dot_ok else 0,
            )
    schedule = schedules[plan_dtypes[0]]
    route = "format_linear_tile_nax" if tensor_units else "format_linear_tile_steel"
    packed = layer.fmt.codes_name
    operands = tuple(layer[name] for name in (packed, *face.tensors))
    dtypes = tuple(a.dtype for a in operands)
    proof = kernels.proof(route, face, dtypes)
    said = (
        f"quant format face {face.key}: tile kernel engaged",
        f"quant format face {face.key}: tile kernel failed; decode fallback",
    )
    return DensePlan(
        face=face,
        operands=operands,
        proof=proof,
        said=said,
        schedule=schedule,
        schedules=schedules,
        k=k,
        n=n,
        bits=layer.bits,
        group_size=layer.group_size,
        row_limit=2**31 if tensor_units else 2**30,
        binding=proof.bind(),
    )


def _route_for_rows(schedule: tuple[DenseRoute, ...], rows: int) -> DenseRoute:
    for route in schedule:
        if route.hi is None or rows <= route.hi:
            return route
    return schedule[-1]


def route_for(
    plan: DensePlan | None, rows: int, dtype: mx.Dtype | None = None
) -> DenseRoute:
    """The plan's constructed route for this many rows (rule 28)."""
    if plan is None:
        return DenseRoute(None, "dot", None)
    schedule = (
        plan.schedules.get(dtype, plan.schedule) if dtype is not None else plan.schedule
    )
    return _route_for_rows(schedule, rows)


def policy_for(
    plan: DensePlan | None, rows: int, dtype: mx.Dtype | None = None
) -> DenseTilePolicy | MmaTilePolicy | MsgTilePolicy | None:
    """The plan's constructed policy for this many rows (rule 28)."""
    return route_for(plan, rows, dtype).policy


def _split_k_geometry(k: int, bk: int, requested: int) -> tuple[int, int]:
    """Effective (split_k, k_part) with k_part a multiple of bk and no empty
    trailing partitions."""
    if requested <= 1:
        return 1, k
    total_bk = (k + bk - 1) // bk
    k_part = ((total_bk + requested - 1) // requested) * bk
    return (k + k_part - 1) // k_part, k_part


def _nax_spec(policy, k, n, rows, dtype):
    bm, bn, bk = policy.bm, policy.bn, policy.bk
    wm, wn = policy.wm, policy.wn
    n_rows, n_cols = (rows + bm - 1) // bm, (n + bn - 1) // bn
    if policy.sched == "packed_qmv_nax":
        threads = 32 * wm
        grid, tg = (n_cols * threads, n_rows, 1), (threads, 1, 1)
        template = [
            ("T", dtype),
            ("K", k),
            ("BN", bn),
            ("WM", wm),
        ]
        return template, grid, tg
    if policy.sched == "packed_register":
        threads = 32 * wm
        grid, tg = (n_cols * threads, n_rows, 1), (threads, 1, 1)
        template = [
            ("T", dtype),
            ("K", k),
            ("BM", bm),
            ("BN", bn),
            ("BK", bk),
            ("WM", wm),
            ("COMP_BF16", policy.compensated_bf16),
        ]
        return template, grid, tg
    aligned = policy.align_n and n % bn == 0
    split, part = _split_k_geometry(k, bk, policy.split_k)
    sched = {
        "seg": 0,
        "db": 1,
        "register": 2,
        "prefetch": 3,
        "packed_prefetch": 3,
        "register_fp32": 4,
    }[policy.sched]
    if sched == 1 and (not aligned or k % bk or (bn // (16 * wn)) % 2):
        sched = 0
    gx = policy.gx
    if gx:
        x = min(gx, n_rows)
        y = (n_rows + x - 1) // x * n_cols
    else:
        x, y = n_cols, n_rows
    if sched in (2, 3, 4):
        threads = 32 * wm
        grid, tg = (x * threads, y, split), (threads, 1, 1)
    else:
        grid, tg = (x * 32, y * wn, wm * split), (32, wn, wm)
    template = [
        ("T", dtype),
        ("K", k),
        ("BM", bm),
        ("BN", bn),
        ("BK", bk),
        ("WM", wm),
        ("WN", wn),
        ("ALIGN_N", aligned),
        ("SCHED", sched),
        ("GX", gx),
        ("PAD", policy.pad_bytes),
        ("SPLIT_K", split),
        ("K_PART", part),
        ("ROW_PAD", policy.row_pad),
    ]
    return template, grid, tg


def _qmv_row_mode(policy: DenseTilePolicy, rows: int) -> tuple[bool, bool] | None:
    if policy.backend == "steel" and policy.sched == "register_fp32" and policy.bm <= 4:
        return (rows == policy.bm, rows % policy.bm != 0)
    return None


def _steel_spec(policy, k, n, rows, dtype):
    bm, bn, bk = policy.bm, policy.bn, policy.bk
    wm, wn = policy.wm, policy.wn
    n_cols = (n + bn - 1) // bn
    n_rows = (rows + bm - 1) // bm
    if policy.sched == "packed_wide":
        template = [
            ("T", dtype),
            ("K", k),
            ("BM", bm),
            ("R_SLOT", wn),
            ("NSG", wm),
        ]
        return template, (32 * n_rows, wm * n_cols, 1), (32, wm, 1), 1
    align_n = policy.align_n and (n % bn == 0)
    cache_p = policy.param_staging is ParamStaging.GROUP_STEPS_COUNTER
    vec_store = policy.vec_store
    split_k, k_part = _split_k_geometry(k, bk, policy.split_k)
    qmv_mode = _qmv_row_mode(policy, rows)
    if qmv_mode is not None:
        vec_store, cache_p = qmv_mode
        tot_sg = bn * wm
        grid = (32 * n_rows, tot_sg * n_cols, 1)
        tg = (32, tot_sg, 1)
    else:
        tgp = wm * wn * 32
        grid = (tgp * n_cols, n_rows, split_k)
        tg = (tgp, 1, 1)
    template = [
        ("T", dtype),
        ("K", k),
        ("BM", bm),
        ("BN", bn),
        ("BK", bk),
        ("WM", wm),
        ("WN", wn),
        ("ALIGN_N", align_n),
        ("VEC_STORE", vec_store),
        ("CACHE_P", cache_p),
        ("X_NREADS", policy.x_nreads),
        ("SPLIT_K", split_k),
        ("K_PART", k_part),
    ]
    return template, grid, tg, split_k


def _launch(mm, policy: DenseTilePolicy, x: mx.array, operands: tuple) -> mx.array:
    """Launch the unified steel or NAX dense kernel with zero meta/params."""
    k = x.shape[-1]
    n = operands[0].shape[0]
    rows = x.size // k
    dtype = x.dtype
    out_shape = (*x.shape[:-1], n)
    if policy.backend == "nax":
        template, grid, threadgroup = _nax_spec(policy, k, n, rows, dtype)
        split_k, _ = _split_k_geometry(k, policy.bk, policy.split_k)
    else:
        template, grid, threadgroup, split_k = _steel_spec(policy, k, n, rows, dtype)
    out = mm(
        inputs=[x, *operands],
        template=template,
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(split_k, rows, n) if split_k > 1 else out_shape],
        output_dtypes=[mx.float32 if split_k > 1 else dtype],
    )[0]
    if split_k > 1:
        return _splitk_accum(
            out, out_shape, dtype, compensated_bf16=policy.compensated_bf16
        )
    return out


def _keep_local(plan: DensePlan, sig: tuple[tuple[int, ...], mx.Dtype], graph) -> None:
    with kernels._KEEPING:
        kept = plan.binding.kept
        if plan.proof.failed or kept is None:
            return
        if len(kept.graphs) >= kernels.MAX_GRAPHS:
            kept.graphs = {}
            kept._replays = None
        elif kept._replays is not None:
            kept._replays.pop(sig, None)
        kept.graphs[sig] = graph


def _metal_key(plan, x, policy) -> tuple:
    """What one launch's Metal is built from: MLX binds an operand smaller
    than 8 elements, or a 0-d one, as a constant buffer (its address baked
    into the source), so those prove as a different Metal."""
    op_flags = tuple((a.size < 8, a.ndim == 0) for a in plan.operands)
    qmv_mode = _qmv_row_mode(policy, x.size // plan.k)
    if qmv_mode is not None:
        return (x.dtype, plan.k, policy, op_flags, qmv_mode)
    return (x.dtype, plan.k, policy, op_flags)


def _effective_policy(policy: DenseTilePolicy, k: int, n: int) -> DenseTilePolicy:
    if policy.sched in (
        "prefetch",
        "packed_prefetch",
        "register",
        "packed_register",
        "packed_qmv_nax",
        "register_fp32",
        "packed_register_fp32",
        "packed_wide",
    ):
        return policy
    align_n = policy.align_n and (n % policy.bn == 0)
    even_tn = policy.backend == "nax" and (policy.bn // (16 * policy.wn)) % 2 == 0
    sched_eff = (
        "db"
        if (
            policy.backend == "nax"
            and policy.sched == "db"
            and align_n
            and k % policy.bk == 0
            and even_tn
        )
        else "seg"
    )
    split_eff = _split_k_geometry(k, policy.bk, policy.split_k)[0]
    if (
        align_n == policy.align_n
        and sched_eff == policy.sched
        and split_eff == policy.split_k
    ):
        return policy
    return replace(policy, align_n=align_n, split_k=split_eff, sched=sched_eff)


def _stand_in_operands(
    operands: tuple, n: int, need_rows: int, *, align: int = 1, stackable: bool = False
) -> tuple[int, tuple[tuple[tuple[int, ...], mx.Dtype], ...]]:
    """Smallest safe operand (shape, dtype) specs preserving MLX input binding."""
    if not stackable or not all(a.shape and a.shape[0] == n for a in operands):
        return n, tuple((a.shape, a.dtype) for a in operands)
    min_rows = max(
        need_rows,
        *(
            (-(-8 * a.shape[0] // a.size)) if a.size >= 8 else a.shape[0]
            for a in operands
        ),
    )
    if align > 1:
        min_rows = -(-min_rows // align) * align
    stand_n = min(n, min_rows)
    return stand_n, tuple(((stand_n, *a.shape[1:]), a.dtype) for a in operands)


def _mma_msg_spec(face: Tile, backend: str, k: int, n: int, m: int, pol):
    """Build the face kernel and launch grid for an mma or msg verify route."""
    if backend == "mma":
        ops = verify_skeleton.tile_mma_ops(face, policy=pol)
        kernel = kernels.face_kernel(
            f"omlx_fl_mma_rt{m // 8}_k{k}",
            ("x", "w", "N_size"),
            {"w": face},
            ("y",),
            ops.header,
            verify_skeleton.emit_mma_source(ops, m // 8, k),
        )
        grid = (32 * pol.nsg, n // pol.bn, 1)
    else:
        lifetime = getattr(pol, "load_lifetime", None)
        lifetime = getattr(lifetime, "value", lifetime) or "batch"
        ops = verify_skeleton.msg_tile_ops(face, m, pol.nsg, lifetime)
        kernel = verify_skeleton.msg_tile_kernel(ops)
        cols = 4 * pol.nsg
        grid = (32 * pol.nsg, (n + cols - 1) // cols, 1)
    return kernel, grid


def _make_mma_msg_graph(
    m: int,
    kernel,
    grid: tuple[int, int, int],
    k: int,
    n: int,
    is_mma: bool,
    nsg: int,
):
    """Compiled graph body for mma/msg: binds only scalars and the face kernel
    so global _PROOFS never pins a layer's DensePlan or GPU weights."""

    def graph(
        z,
        *tensors,
        _m=m,
        _kernel=kernel,
        _grid=grid,
        _k=k,
        _n=n,
        _is_mma=is_mma,
        _nsg=nsg,
    ):
        zz = z.reshape(-1, _k)
        if zz.shape[0] < _m:
            pad = mx.zeros((_m - zz.shape[0], _k), dtype=z.dtype)
            zz = mx.concatenate([zz, pad], axis=0)
        n_size = mx.array(_n, dtype=mx.uint32)
        (y,) = _kernel(
            inputs=[zz, *tensors, n_size],
            # The mma skeleton bakes K into its source; the msg skeleton
            # takes it as a template value.
            template=[("T", z.dtype)] + ([] if _is_mma else [("K", _k)]),
            grid=_grid,
            threadgroup=(32 * _nsg, 1, 1),
            output_shapes=[(_m, _n)],
            output_dtypes=[z.dtype],
        )
        return y[: z.size // _k].reshape(*z.shape[:-1], _n)

    return graph


def warm_specs(
    layer,
    dtypes: tuple[mx.Dtype, ...],
    *,
    tensor_units: bool,
    stackable: bool = False,
    dot_face: Any = _UNSET,
    plan: DensePlan | None = None,
) -> tuple[dict, dict]:
    """Plan load-time ``(instances, proofs)`` for every dense schedule bucket.

    Covers wide, mma, msg, steel, and NAX routes (dot is warmed by linear's
    rows/shared planner; mlx needs no custom Metal). Returns
    ``({instance: recipe}, {instance: [(proof, metal), ...]})``. Closures
    capture only plain shapes, dtypes and ints — never ``mx.array``.
    """
    if layer.input_dims <= 0 or layer.output_dims <= 0:
        return {}, {}
    if plan is None:
        plan = build_plan(layer, tensor_units=tensor_units, dot_face=dot_face)
    if plan is None:
        return {}, {}
    instances: dict = {}
    proofs: dict = {}
    op_flags = tuple((a.size < 8, a.ndim == 0) for a in plan.operands)
    stand_rows = 16
    for dtype in dtypes:
        if not plan.face.exact_for(dtype):
            continue
        schedule = plan.schedules.get(dtype, plan.schedule)
        lo = 1
        for route in schedule:
            hi, backend, policy = route
            bucket_lo = lo
            lo = (hi + 1) if hi is not None else lo
            if backend in ("dot", "mlx"):
                continue
            if backend == "wide":
                mm_wide = tile_wide.kernel(plan.face)
                if mm_wide is None:
                    continue
                _, wide_ops = _stand_in_operands(
                    plan.operands, plan.n, min(plan.n, 8), stackable=stackable
                )
                wide_shapes = tuple(s for s, _ in wide_ops)
                hi_row = min(hi, 64) if hi is not None else max(bucket_lo + 4, 32)
                modes = {
                    tile_wide.layout(rows)
                    for rows in range(max(2, bucket_lo), hi_row + 1)
                }
                for vectors, partial_m, exact_rows in sorted(modes):
                    rows = exact_rows or (2 * vectors - 1 if partial_m else vectors)
                    tiles = (rows + vectors - 1) // vectors
                    metal = (dtype, plan.k, plan.n, vectors, partial_m, exact_rows)
                    inst = kernels.planned(
                        mm_wide,
                        (((rows, plan.k), dtype), *wide_ops),
                        [dtype],
                        template=tile_wide.template(*metal),
                    )
                    in_shapes = ((rows, plan.k), *wide_shapes)
                    out_shapes = ((rows, plan.n),)
                    grid = (32 * tiles, 2, 1)

                    def wide_recipe(
                        in_shapes=in_shapes, out_shapes=out_shapes, grid=grid
                    ):
                        return kernels.StandIn(
                            input_shapes=in_shapes,
                            output_shapes=out_shapes,
                            grid=grid,
                            threadgroup=(32, 2, 1),
                        )

                    instances.setdefault(inst, wide_recipe)
                    proofs.setdefault(inst, []).append(
                        (
                            plan.proof,
                            ("wide", *metal),
                        )
                    )
                continue
            if backend == "mma":
                pol = policy
                hi_row = hi if hi is not None else max(bucket_lo, 24)
                m_vals = sorted(
                    {
                        ((rows + 7) // 8) * 8
                        for rows in range(max(2, bucket_lo), hi_row + 1)
                    }
                )
                stand_n, op_specs = _stand_in_operands(
                    plan.operands,
                    plan.n,
                    min(plan.n, pol.bn),
                    align=pol.bn,
                    stackable=stackable,
                )
                op_shapes = tuple(s for s, _ in op_specs)
                tg = (32 * pol.nsg, 1, 1)
                for m in m_vals:
                    kernel, _ = _mma_msg_spec(plan.face, "mma", plan.k, plan.n, m, pol)
                    inst = kernels.planned(
                        kernel,
                        (((m, plan.k), dtype), *op_specs, ((), mx.uint32)),
                        [dtype],
                        template=[("T", dtype)],
                    )
                    in_shapes = ((m, plan.k), *op_shapes, ())

                    def mma_recipe(
                        in_shapes=in_shapes,
                        out_shapes=((m, stand_n),),
                        grid=tg,
                        threadgroup=tg,
                    ):
                        return kernels.StandIn(
                            input_shapes=in_shapes,
                            output_shapes=out_shapes,
                            grid=grid,
                            threadgroup=threadgroup,
                        )

                    instances.setdefault(inst, mma_recipe)
                    proofs.setdefault(inst, []).append(
                        (plan.proof, ("mma", dtype, plan.k, m, pol, op_flags))
                    )
                continue
            if backend == "msg":
                pol = policy
                hi_row = min(hi, 8) if hi is not None else 8
                m_vals = sorted(
                    {
                        4 if rows <= 4 else 6 if rows <= 6 else 8
                        for rows in range(max(2, bucket_lo), hi_row + 1)
                    }
                )
                cols = 4 * pol.nsg
                stand_n, op_specs = _stand_in_operands(
                    plan.operands,
                    plan.n,
                    min(plan.n, cols),
                    align=cols,
                    stackable=stackable,
                )
                op_shapes = tuple(s for s, _ in op_specs)
                tg = (32 * pol.nsg, 1, 1)
                for m in m_vals:
                    kernel, _ = _mma_msg_spec(plan.face, "msg", plan.k, plan.n, m, pol)
                    inst = kernels.planned(
                        kernel,
                        (((m, plan.k), dtype), *op_specs, ((), mx.uint32)),
                        [dtype],
                        template=[("T", dtype), ("K", plan.k)],
                    )
                    in_shapes = ((m, plan.k), *op_shapes, ())

                    def msg_recipe(
                        in_shapes=in_shapes,
                        out_shapes=((m, stand_n),),
                        grid=tg,
                        threadgroup=tg,
                    ):
                        return kernels.StandIn(
                            input_shapes=in_shapes,
                            output_shapes=out_shapes,
                            grid=grid,
                            threadgroup=threadgroup,
                        )

                    instances.setdefault(inst, msg_recipe)
                    proofs.setdefault(inst, []).append(
                        (plan.proof, ("msg", dtype, plan.k, m, pol, op_flags))
                    )
                continue
            if backend not in ("steel", "nax"):
                continue
            eff = _effective_policy(policy, plan.k, plan.n)
            mm = _kernel(plan.face, eff)
            if mm is None:
                continue
            bn, bk = eff.bn, eff.bk
            split_k, _ = _split_k_geometry(plan.k, bk, eff.split_k)
            stand_n, op_specs = _stand_in_operands(
                plan.operands,
                plan.n,
                min(plan.n, bn),
                align=bn if eff.align_n else 1,
                stackable=stackable,
            )
            op_shapes = tuple(s for s, _ in op_specs)
            if eff.backend == "steel" and eff.sched == "register_fp32" and eff.bm <= 4:
                hi_row = (
                    min(hi, max(bucket_lo, 2 * eff.bm + 1))
                    if hi is not None
                    else max(bucket_lo, 2 * eff.bm + 1)
                )
                qmv_modes: dict[tuple[bool, bool], int] = {}
                for rows_cand in range(max(2, bucket_lo), hi_row + 1):
                    mode = _qmv_row_mode(eff, rows_cand)
                    if mode is not None:
                        qmv_modes.setdefault(mode, rows_cand)
                warm_items = [
                    (rows_rep, (dtype, plan.k, eff, op_flags, mode))
                    for mode, rows_rep in sorted(qmv_modes.items())
                ]
            else:
                warm_items = [(stand_rows, (dtype, plan.k, eff, op_flags))]
            for warm_rows, proof_key in warm_items:
                out_shape = (
                    (split_k, warm_rows, stand_n)
                    if split_k > 1
                    else (warm_rows, stand_n)
                )
                out_dtype = mx.float32 if split_k > 1 else dtype
                if eff.backend == "nax":
                    template, grid, threadgroup = _nax_spec(
                        eff, plan.k, stand_n, warm_rows, dtype
                    )
                else:
                    template, grid, threadgroup, _ = _steel_spec(
                        eff, plan.k, stand_n, warm_rows, dtype
                    )
                inst = kernels.planned(
                    mm,
                    (((warm_rows, plan.k), dtype), *op_specs),
                    [out_dtype],
                    template=template,
                )
                in_shapes = ((warm_rows, plan.k), *op_shapes)

                def dense_recipe(
                    in_shapes=in_shapes,
                    out_shapes=(out_shape,),
                    grid=grid,
                    threadgroup=threadgroup,
                ):
                    return kernels.StandIn(
                        input_shapes=in_shapes,
                        output_shapes=out_shapes,
                        grid=grid,
                        threadgroup=threadgroup,
                    )

                instances.setdefault(inst, dense_recipe)
                proofs.setdefault(inst, []).append((plan.proof, proof_key))
            if split_k > 1:
                accum_k = _splitk_accum_kernel(eff.compensated_bf16)
                stand_total = stand_rows * stand_n
                accum_inst = kernels.planned(
                    accum_k,
                    (((split_k, stand_rows, stand_n), mx.float32),),
                    [dtype],
                    template=[
                        ("T", dtype),
                        ("SPLIT_K", split_k),
                        ("IDX64", False),
                    ],
                )
                accum_tg = (min(128, stand_total), 1, 1)

                def accum_recipe(
                    in_shapes=((split_k, stand_rows, stand_n),),
                    out_shapes=((stand_rows, stand_n),),
                    grid=(stand_total, 1, 1),
                    threadgroup=accum_tg,
                ):
                    return kernels.StandIn(
                        input_shapes=in_shapes,
                        output_shapes=out_shapes,
                        grid=grid,
                        threadgroup=threadgroup,
                    )

                instances.setdefault(accum_inst, accum_recipe)
    return instances, proofs


def _make_mlx_route(bits: int, gs: int):
    # Keep a C-level partial over mx.quantized_matmul directly (no mx.compile
    # wrapper around a single C++ primitive, which adds ~0.3 us per launch on
    # short rows), while still replaying natively via FormatLinearFast and
    # retiring cleanly on Proof.fail().
    return partial(
        mx.quantized_matmul,
        transpose=True,
        group_size=gs,
        bits=bits,
        mode="affine",
    )


def warm_graph(
    plan: DensePlan | None, x_shape: tuple[int, ...], dtype: mx.Dtype
) -> bool:
    """Pre-compile and keep this thread's dense graph for ``(x_shape, dtype)``.

    Traces on a lazy zero array (never evaluates a GPU kernel) and inserts into
    ``plan.proof.graphs`` / ``plan.binding.kept.graphs`` ONLY when the target
    Metal is already warmed in ``plan.proof.ran`` (or the backend is ``mlx``).
    Returns True when ``sig`` is populated on this thread and ready for fast
    dispatch, False otherwise.
    """
    if plan is None or plan.proof.failed or not plan.face.exact_for(dtype):
        return False
    if len(x_shape) < 2 or x_shape[-1] != plan.k:
        return False
    rows = math.prod(x_shape[:-1])
    if rows <= 0 or rows >= plan.row_limit:
        return False
    sig = (x_shape, dtype)
    kept = plan.binding.kept
    if kept is None:
        return False
    if sig in kept.graphs:
        return True
    route = _route_for_rows(plan.schedules.get(dtype, plan.schedule), rows)
    if route.backend == "dot":
        return False

    if route.backend in ("mma", "msg"):
        pol = route.policy
        if route.backend == "mma":
            m = ((rows + 7) // 8) * 8
        else:
            m = 4 if rows <= 4 else 6 if rows <= 6 else 8
        shared_key = (route.backend, x_shape, dtype, plan.n, m, pol)
        graph = plan.proof.graphs.get(shared_key)
        if graph is not None:
            _keep_local(plan, sig, graph)
            return True
        metal = (
            route.backend,
            dtype,
            plan.k,
            m,
            pol,
            tuple((a.size < 8, a.ndim == 0) for a in plan.operands),
        )
        if metal not in plan.proof.ran:
            return False
        kernel, grid = _mma_msg_spec(plan.face, route.backend, plan.k, plan.n, m, pol)
        graph_fn = _make_mma_msg_graph(
            m, kernel, grid, plan.k, plan.n, route.backend == "mma", pol.nsg
        )
        x_dummy = mx.zeros(x_shape, dtype)
        compiled = mx.compile(graph_fn)
        compiled(x_dummy, *plan.operands)
        plan.proof.keep(shared_key, compiled)
        _keep_local(plan, sig, compiled)
        return True

    policy = route.policy

    if policy.backend == "mlx":
        shared_key = ("mlx", plan.bits, plan.group_size)
        graph = plan.proof.graphs.get(shared_key)
        if graph is None:
            graph = _make_mlx_route(plan.bits, plan.group_size)
            plan.proof.keep(shared_key, graph)
        _keep_local(plan, sig, graph)
        return True

    if policy.backend == "wide":
        shared_key = ("wide", x_shape, dtype, plan.n)
        graph = plan.proof.graphs.get(shared_key)
        if graph is not None:
            _keep_local(plan, sig, graph)
            return True
        mm = tile_wide.kernel(plan.face)
        if mm is None:
            return False
        binding = _WideBinding(mm, plan.operands)
        x_dummy = mx.zeros(x_shape, dtype)
        metal, graph = tile_wide.describe(binding, x_dummy)
        if ("wide", *metal) not in plan.proof.ran:
            return False
        compiled = mx.compile(graph)
        compiled(x_dummy, *plan.operands)
        plan.proof.keep(shared_key, compiled)
        _keep_local(plan, sig, compiled)
        return True

    if policy.backend not in ("steel", "nax"):
        return False

    eff_policy = _effective_policy(policy, plan.k, plan.n)
    shared_key = (x_shape, dtype, plan.n, eff_policy)
    graph = plan.proof.graphs.get(shared_key)
    if graph is not None:
        _keep_local(plan, sig, graph)
        return True
    mm = _kernel(plan.face, eff_policy)
    if mm is None:
        return False
    x_dummy = mx.zeros(x_shape, dtype)
    metal = _metal_key(plan, x_dummy, eff_policy)
    if metal not in plan.proof.ran:
        return False

    def graph_fn(z, *operands):
        return _launch(mm, eff_policy, z, operands)

    compiled = mx.compile(graph_fn)
    compiled(x_dummy, *plan.operands)
    plan.proof.keep(shared_key, compiled)
    _keep_local(plan, sig, compiled)
    return True


def _project_cold(
    plan: DensePlan, x: mx.array, sig: tuple[tuple[int, ...], mx.Dtype]
) -> mx.array | None:
    if plan.proof.failed:
        return None
    if not plan.face.exact_for(x.dtype):
        return None
    rows = x.size // plan.k
    route = _route_for_rows(plan.schedules.get(x.dtype, plan.schedule), rows)
    if route.backend == "dot":
        return None
    if route.backend in ("mma", "msg"):
        pol = route.policy
        if route.backend == "mma":
            m = ((rows + 7) // 8) * 8
        else:
            m = 4 if rows <= 4 else 6 if rows <= 6 else 8
        shared_key = (route.backend, x.shape, x.dtype, plan.n, m, pol)
        graph = plan.proof.graphs.get(shared_key)
        if graph is not None:
            _keep_local(plan, sig, graph)
            return graph(x, *plan.operands)
        kernel, grid = _mma_msg_spec(plan.face, route.backend, plan.k, plan.n, m, pol)
        graph = _make_mma_msg_graph(
            m, kernel, grid, plan.k, plan.n, route.backend == "mma", pol.nsg
        )

        metal = (
            route.backend,
            x.dtype,
            plan.k,
            m,
            pol,
            tuple((a.size < 8, a.ndim == 0) for a in plan.operands),
        )

        def stand_in():
            arrays = kernels.zeros(
                ((m, plan.k), x.dtype),
                *((a.shape, a.dtype) for a in plan.operands),
            )
            return arrays, graph

        if not plan.proof.prove(metal, stand_in, logger, *plan.said):
            return None
        compiled = mx.compile(graph)
        result = compiled(x, *plan.operands)
        plan.proof.keep(shared_key, compiled)
        _keep_local(plan, sig, compiled)
        return result
    policy = route.policy

    if policy.backend == "mlx":
        shared_key = ("mlx", plan.bits, plan.group_size)
        graph = plan.proof.graphs.get(shared_key)
        if graph is not None:
            _keep_local(plan, sig, graph)
            return graph(x, *plan.operands)
        mlx_route = _make_mlx_route(plan.bits, plan.group_size)
        result = mlx_route(x, *plan.operands)
        plan.proof.keep(shared_key, mlx_route)
        _keep_local(plan, sig, mlx_route)
        return result

    if policy.backend == "wide":
        shared_key = ("wide", x.shape, x.dtype, plan.n)
        graph = plan.proof.graphs.get(shared_key)
        if graph is not None:
            _keep_local(plan, sig, graph)
            return graph(x, *plan.operands)
        mm = tile_wide.kernel(plan.face)
        if mm is None:
            return None
        binding = _WideBinding(mm, plan.operands)
        metal, graph = tile_wide.describe(binding, x)
        if not plan.proof.prove(
            ("wide", *metal),
            lambda: tile_wide.stand_in(binding, metal),
            logger,
            *plan.said,
        ):
            return None
        compiled = mx.compile(graph)
        result = compiled(x, *plan.operands)
        plan.proof.keep(shared_key, compiled)
        _keep_local(plan, sig, compiled)
        return result

    if policy.backend not in ("steel", "nax"):
        return None

    eff_policy = _effective_policy(policy, plan.k, plan.n)
    shared_key = (x.shape, x.dtype, plan.n, eff_policy)
    graph = plan.proof.graphs.get(shared_key)
    if graph is not None:
        _keep_local(plan, sig, graph)
        return graph(x, *plan.operands)

    mm = _kernel(plan.face, eff_policy)
    if mm is None:
        return None
    metal = _metal_key(plan, x, eff_policy)

    def graph(z, *operands):
        return _launch(mm, eff_policy, z, operands)

    def stand_in():
        operands = ((a.shape, a.dtype) for a in plan.operands)
        stand_rows = rows if _qmv_row_mode(eff_policy, rows) is not None else 16
        return kernels.zeros(((stand_rows, plan.k), x.dtype), *operands), graph

    if not plan.proof.prove(metal, stand_in, logger, *plan.said):
        return None
    compiled = mx.compile(graph)
    result = compiled(x, *plan.operands)
    plan.proof.keep(shared_key, compiled)
    _keep_local(plan, sig, compiled)
    return result


def project(plan: DensePlan | None, x: mx.array) -> mx.array | None:
    """Replay this thread's compiled dense graph, proving once on cold miss.

    Every scheduled dense route (including mma/msg, which inline ``N_size``
    inside their compiled graph) takes ``plan.operands`` alone."""
    if plan is None:
        return None
    sig = (x.shape, x.dtype)
    if x.size > plan.k:
        kept = plan.binding.kept
        graph = None if kept is None else kept.graphs.get(sig)
        if graph is not None:
            return graph(x, *plan.operands)
    return _project_cold(plan, x, sig)
