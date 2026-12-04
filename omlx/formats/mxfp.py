# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 E4M3 and E2M1 weights with E8M0 per-group scales."""

from functools import cache

import mlx.core as mx

from . import ApplyRead, Dot, DotReads, LoadRead, MaddRead, QuantFormat, Tile, TileReads

_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
_TENSORS = ("scales",)

# Two codes sixteen bits apart become the halves of one half2. For E4M3FN
# the carry from magnitude 127 sets the missing half exponent bit (NaN).
_PAIR = {
    8: """uint mag = q & 0x007f007fu;
    uint nan = ((mag + 0x00010001u) & 0x00800080u) << 7;
    return float2(as_type<half2>(((q & 0x00800080u) << 8) | (mag << 7) | nan));""",
    4: """return float2(as_type<half2>(((q & 0x00080008u) << 12) |
                                 ((q & 0x00070007u) << 9)));""",
}


def _metal(bits):
    shift = 8 if bits == 8 else 14
    return f"""
inline float2 pair(uint q) {{
    {_PAIR[bits]}
}}
constant constexpr int BITS = {bits};
constant constexpr int SHIFT = {shift};
constant constexpr int HALF_WORD = 16 / BITS;

"""


_DOT = """
// Shift the result back even when it is subnormal. Metal arithmetic would
// flush that result; the discarded significand bits round to nearest even.
__attribute__((noinline))
float lower_slow(float v, uint shift) {
    uint raw = as_type<uint>(v), mag = raw & 0x7fffffffu;
    if (mag >= 0x7f800000u) return v;
    int e = int(mag >> 23) - int(shift);
    if (e > 0) return as_type<float>(raw - (shift << 23));
    uint sign = raw & 0x80000000u;
    if (!mag || e < -23) return as_type<float>(sign);
    uint m = 0x800000u | (mag & 0x7fffffu), r = uint(1 - e);
    uint rounded = (m + ((1u << (r - 1u)) - 1u) + ((m >> r) & 1u)) >> r;
    return as_type<float>(sign | rounded);
}

inline float lower(float v, uint shift) {
    return __builtin_expect(!shift, 1) ? v : lower_slow(v, shift);
}

// Eight raw E4M3 halves can sum to fourteen. Reserve four exponent bits
// in load() so their partial dot stays finite for finite FP32 activations.
constant constexpr int RESERVE = BITS == 8 ? 4 : 0;

inline float scaled_dot(float acc, float v, uint s) {
    constexpr uint offset = SHIFT + RESERVE;
    const bool big = s >= 255u - offset;
    const uint e1 = s == 255u ? 0x7fc00000u : ((s + (big ? 0u : offset)) << 23);
    const float f2 = big ? float(1u << offset) : 1.0f;
    return fma(v * as_type<float>(e1), f2, acc);
}

inline uint scan_row_lift(const device uchar* groups, int n_groups, uint limit) {
    uint peak = groups[0];
    if (peak >= limit) return 0;
    for (int g = 1; g < n_groups; ++g) {
        peak = max(peak, uint(groups[g]));
        if (peak >= limit) return 0;
    }
    return limit - peak;
}

__attribute__((noinline, pure))
uint compute_lifts(
    const device uchar* first, size_t row, int n_groups, uint limit, size_t rows) {
    uint out = 0;
    for (uint r = 0; r < 4u; ++r)
        if (row + r < rows)
            out |= scan_row_lift(first + r * n_groups, n_groups, limit) << (8 * r);
    return out;
}

struct Dot {
  static constant constexpr int CONTRACT = 1;
  const device uchar* codes;
  const device uchar* scales;

  template <int K> struct Lanes {
    static constant constexpr int VPT = __VPT__;
    static constant constexpr int BLOCK = 32 * VPT;
    static_assert(K % 32 == 0);
    const device uint* w;
    const device uchar* s;
    const device uchar* first;
    uint lifts;
    Lanes(Dot m, size_t row, uint lane)
      : w((const device uint*)m.codes + (row * K + lane * VPT) / (32 / BITS)),
        s(m.scales + row * (K / 32) + lane * VPT / 32),
        first(m.scales + row * (K / 32)), lifts(0) {
      // Lane scale bounds row peak from below and shares the k=0 cache line.
      const device uchar* p = (lane < uint(K / VPT)) ? s : first;
      uint lo = 255u;
      if (__builtin_expect(row + 3u < size_t(__ROWS__), 1)) {
        lo = min(min(uint(p[0]), uint(p[K / 32])),
                 min(uint(p[2 * (K / 32)]), uint(p[3 * (K / 32)])));
      } else {
        for (uint r = 0; r < 4u; ++r)
          if (row + r < size_t(__ROWS__)) lo = min(lo, uint(p[r * (K / 32)]));
      }
      if (__builtin_expect(lo < LIMIT, 0)) {
        lifts = compute_lifts(first, row, K / 32, LIMIT, __ROWS__);
      }
    }
    static constant constexpr uint LIMIT =
        127 - (BITS == 8 ? 9 : 3) - (32 - __builtin_clz(K - 1));
    uint row_lift(int r) const {
      // Scale a tiny row before reduction to keep its lane partials normal.
      // LIMIT leaves enough exponent bits for K maximum-magnitude codes.
      return scan_row_lift(first + r * (K / 32), K / 32, LIMIT);
    }
    uint lift(int r) const {
      return uint(r) < 4u ? ((lifts >> (8 * r)) & 0xffu) : row_lift(r);
    }
    struct Row { const device uint* w; uint s; };
    Row row(int r) const {
      uint scale = s[r * (K / 32)];
      scale += lift(r);
      return {w + r * (K / (32 / BITS)), scale};
    }
    void step() { w += BLOCK / (32 / BITS); s += BLOCK / 32; }
    __OMLX_READ_LOAD__ {
      for (int i = 0; i < VPT; ++i) xt[i] = float(x[i]) * (1.0f / float(1u << RESERVE));
      return 0.0f;
    }
    struct Decoded { float v[VPT]; uint s; };
    static Decoded decode(Row r) {
      Decoded d;
      d.s = r.s;
      __LOAD_WORDS__
      for (int i = 0; i < VPT; i += 2 * HALF_WORD) {
        uint word = __WORD__;
        for (int j = 0; j < HALF_WORD; ++j) {
          float2 p = pair(word >> (BITS * j));
          d.v[i + j] = p.x;
          d.v[i + j + HALF_WORD] = p.y;
        }
      }
      return d;
    }
    __OMLX_READ_APPLY__ {
      float v = 0;
      for (int i = 0; i < VPT; ++i) v += xt[i] * d.v[i];
      return scaled_dot(acc, v, d.s);
    }
    __OMLX_READ_MADD__ {
      float v = 0;
      __LOAD_WORDS__
      for (int i = 0; i < VPT; i += 2 * HALF_WORD) {
        uint word = __WORD__;
        float wv[2 * HALF_WORD];
        for (int j = 0; j < HALF_WORD; ++j) {
          float2 p = pair(word >> (BITS * j));
          wv[j] = p.x;
          wv[j + HALF_WORD] = p.y;
        }
        for (int j = 0; j < 2 * HALF_WORD; ++j) v += xt[i + j] * wv[j];
      }
      return scaled_dot(acc, v, r.s);
    }
    float finish(int r, float v) const { return lower(v, lift(r)); }
  };
};
"""

_DECODE4_RAW = {
    8: """float2 p0 = pair(q[g]);
        float2 p1 = pair(q[g] >> 8);
        return float4(p0.x, p1.x, p0.y, p1.y);""",
    4: """float2 p0 = pair(q);
        float2 p1 = pair(q >> 4);
        float2 p2 = pair(q >> 8);
        float2 p3 = pair(q >> 12);
        return g == 0 ? float4(p0.x, p1.x, p2.x, p3.x)
                      : float4(p0.y, p1.y, p2.y, p3.y);""",
}

_STAGED_RUN = """
    struct Staged {
      using Codes = Packed;
      using Scale = uchar;
      static constant constexpr bool HAS_GROUP_SCALE = true;
      static Codes fetch(thread const Runs& src, int run) { return src.w[run]; }
      static Scale fetch_scale(thread const Runs& src, int g) { return src.s[g]; }
      static P decode_scale(Scale e) {
        uchar slow = e < 10u ? 1 : (e >= 255u - SHIFT ? 2 : 0);
        uint bits = e == 255u
            ? 0x7fc00000u
            : ((slow == 0 ? e + SHIFT : slow == 1 ? e + SHIFT + 16u : e) << 23);
        return {as_type<float>(bits), slow};
      }
      static bool is_slow(P p) { return bool(p.slow); }
      static float4 decode4_raw(Packed q, short g) {
        __DECODE4_RAW__
      }
      static float4 decode4_fast(P p, Packed q, short g) {
        return decode4_raw(q, g) * p.factor;
      }
      static float scale_group(P p, float acc) {
        if (__builtin_expect(bool(p.slow), 0)) {
          return tile_slow(acc * p.factor, p.slow);
        }
        return acc * p.factor;
      }
      static float4 decode4(P p, Packed q, short g) {
        float4 v = decode4_raw(q, g);
        if (__builtin_expect(bool(p.slow), 0)) {
          return float4(
              tile_slow(v.x * p.factor, p.slow),
              tile_slow(v.y * p.factor, p.slow),
              tile_slow(v.z * p.factor, p.slow),
              tile_slow(v.w * p.factor, p.slow));
        }
        return v * p.factor;
      }
      template <typename T> __attribute__((noinline)) static void rare(
          threadgroup T* dst, P p, Packed q) {
        vec<T, RUN> v;
        for (int i=0;i<RUN;++i) {
          uint word=__WORD__;
          float a=pair(word >> (BITS*(i%HALF_WORD)))[(i/HALF_WORD)%2];
          v[i]=T(tile_slow(a*p.factor,p.slow));
        }
        *(threadgroup vec<T,RUN>*)dst=v;
      }
      template <typename T> static void store_fast(threadgroup T* dst, P p, Packed q) {
        float4 a = decode4_raw(q, 0) * p.factor;
        float4 b = decode4_raw(q, 1) * p.factor;
        vec<T, RUN> v = {T(a.x), T(a.y), T(a.z), T(a.w), T(b.x), T(b.y), T(b.z), T(b.w)};
        *(threadgroup vec<T, RUN>*)dst = v;
      }
      template <typename T> static void store(threadgroup T* dst,P p,Packed q) {
        if (__builtin_expect(bool(p.slow),0)) { rare(dst,p,q); return; }
        store_fast(dst, p, q);
      }
    };
"""

_TILE = """
__attribute__((noinline))
float tile_slow(float w, uchar slow) {
  if (slow == 2) return w * float(1u << SHIFT);
  uint raw = as_type<uint>(w), mag = raw & 0x7fffffffu;
  if (mag >= 0x7f800000u) return w;
  // At 2^-110 one ULP is 2^16 times the smallest FP32 subnormal.
  constexpr float floor = 0x1p-110f;
  uint normal = mag - (16u << 23);
  uint sub = as_type<uint>(as_type<float>(mag) + floor) - as_type<uint>(floor);
  return as_type<float>((raw & 0x80000000u) |
                        (mag < as_type<uint>(floor) ? sub : normal));
}

struct Tile {
  static constant constexpr int CONTRACT = 1;
  const device uchar* codes;
  const device uchar* scales;

  template <int K> struct Runs {
    static constant constexpr int RUN = 8, GROUP = 32;
    static_assert(K % GROUP == 0);
    using Packed = __CODES__;
    struct Codes { float values[8]; };
    struct P { float factor; uchar slow; };
    const device Packed* w;
    const device uchar* s;
    Runs(Tile m, size_t row)
      : w((const device Packed*)m.codes + row * (K / RUN)),
        s(m.scales + row * (K / GROUP)) {}
    P params(int g) const {
      uint e = s[g];
      uchar slow = e < 10u ? 1 : (e >= 255u - SHIFT ? 2 : 0);
      uint bits = e == 255u
          ? 0x7fc00000u
          : ((slow == 0 ? e + SHIFT : slow == 1 ? e + SHIFT + 16u : e) << 23);
      return {as_type<float>(bits), slow};
    }
__STAGED_RUN__    static void unpack(Packed q, thread Codes& out) {
      for (int i = 0; i < RUN; ++i) {
        uint word = __WORD__;
        out.values[i] = pair(word >> (BITS * (i % HALF_WORD)))[(i / HALF_WORD) % 2];
      }
    }
    __attribute__((noinline)) static Codes slow_run(P p, Packed q) {
      Codes out;
      unpack(q, out);
      for (int i = 0; i < RUN; ++i) out.values[i] = tile_slow(out.values[i] * p.factor, p.slow);
      return out;
    }
    Codes fetch(int run) const {
      P p = params(run / (GROUP / RUN));
      Packed q = w[run];
      if (__builtin_expect(bool(p.slow), 0)) return slow_run(p, q);
      Codes out;
      unpack(q, out);
      for (int i = 0; i < RUN; ++i) out.values[i] *= p.factor;
      return out;
    }
    __OMLX_READ_WEIGHT__ { return q.values[i]; }
  };
};
"""


@cache
def _dot(bits, vpt, rows):
    key = f"mxfp{bits}_dot_v{vpt}_n{rows}"
    code = _DOT.replace("__VPT__", str(vpt)).replace("__ROWS__", str(rows))
    two_words = vpt * bits == 64
    code = code.replace(
        "__LOAD_WORDS__",
        "uint2 words = *(const device uint2*)r.w;" if two_words else "",
    ).replace("__WORD__", "words[i / (2 * HALF_WORD)]" if two_words else "r.w[0]")
    return Dot(
        key,
        f"namespace {key} {{\n{_metal(bits)}{code}}}",
        f"{key}::Dot",
        _TENSORS,
        _DTYPES,
        vpt=vpt,
        reads=DotReads(load=LoadRead(), madd=MaddRead(), apply=ApplyRead()),
    )


@cache
def _tile(bits):
    key = f"mxfp{bits}_tile"
    word = "q[i / 4]" if bits == 8 else "q"
    code = _TILE.replace("__CODES__", "uint2" if bits == 8 else "uint").replace(
        "__WORD__", word
    )
    source = f"namespace {key} {{\n{_metal(bits)}{code}}}"
    return Tile(
        key,
        source.replace("__STAGED_RUN__", ""),
        f"{key}::Tile",
        _TENSORS,
        _DTYPES,
        reads=TileReads(),
        staged_source=source.replace(
            "__STAGED_RUN__",
            _STAGED_RUN.replace("__WORD__", word).replace(
                "__DECODE4_RAW__", _DECODE4_RAW[bits]
            ),
        ),
    )


class _MxfpFormat(QuantFormat):
    tensors = _TENSORS
    contract = 1
    bits: int

    def layout(self, k, n, bits, group_size):
        if bits != self.bits or group_size != 32 or k <= 0 or n <= 0 or k % 32:
            return None
        return {
            "weight": ((n, k // (32 // bits)), mx.uint32),
            "scales": ((n, k // 32), mx.uint8),
        }

    def _valid(self, layer, k, n):
        layout = self.layout(k, n, layer.bits, layer.group_size)
        if layout is None or "biases" in layer:
            return False
        weight, scales = layer.get("weight"), layer.get("scales")
        return (
            isinstance(weight, mx.array)
            and isinstance(scales, mx.array)
            and weight.ndim in (2, 3)
            and weight.shape[:-2] == scales.shape[:-2]
            and weight.size >= 8
            and scales.size >= 8
            and (weight.shape[-2:], weight.dtype) == layout["weight"]
            and (scales.shape[-2:], scales.dtype) == layout["scales"]
        )

    def dot(self, layer, k, n):
        if not self._valid(layer, k, n):
            return None
        if self.bits == 4 and k % 256 and layer["weight"].ndim == 2:
            return None
        return _dot(
            self.bits,
            16 if self.bits == 4 and k % 512 == 0 else 8,
            layer["scales"].size // (k // 32),
        )

    def tile(self, layer, k, n):
        if self._valid(layer, k, n):
            return _tile(self.bits)
        return None

    def decode(self, tensors, bits, group_size):
        return mx.dequantize(
            tensors["weight"],
            tensors["scales"],
            bits=bits,
            group_size=group_size,
            mode=self.mode,
        )


class Mxfp8Format(_MxfpFormat):
    mode = "mxfp8"
    bits = 8


class Mxfp4Format(_MxfpFormat):
    mode = "mxfp4"
    bits = 4


MXFP8 = Mxfp8Format()
MXFP4 = Mxfp4Format()
