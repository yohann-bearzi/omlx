# SPDX-License-Identifier: MIT
"""Decode paths for DeepSeek V4.1 built from the fused kernels.

Mirror language.Block.__call__ / Attention.__call__ for one decoded token (decode_block),
for one token of each of B requests (decode_block_nb) and for an MTP verify block of R
consecutive tokens of one request (decode_block_verify); never for CED or image spans.
Compressor, indexer and cache bookkeeping are the existing implementations; the
hyper-connection, projection, norm, RoPE, quantization, attention and MoE stages run as
fused kernels (decode_layer.py, decode_moe.py), each of which documents its rounding points
against the DeepSeek-V4.1-Flash-1017 reference.
"""

from functools import lru_cache
from threading import Lock
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ... import formats
from ...formats.kernels import table_bytes
from ...formats.mxfp import MXFP8
from ..module_cache import cached_per_module
from . import decode_layer as DL
from . import decode_moe as DM
from . import gemv, growth
from .kernels import (
    index_select,
    index_select_rows,
    packed_index_scores,
    packed_index_scores_rows,
    packed_index_topk,
)
from .quantization import (
    QuantizedProjection,
    V41FormatLinear,
    pack_activation,
    quantize_activation,
)


def _cos_sin(c, compressed, start):
    from .language import _rope_table

    params = (
        c.rope_head_dim,
        c.compress_rope_theta if compressed else c.rope_theta,
        c.original_seq_len if compressed else 0,
        c.rope_factor,
        c.beta_fast,
        c.beta_slow,
    )
    cos, sin = _rope_table(params, (start, start + 1, 1))
    return cos.reshape(-1), sin.reshape(-1)


@lru_cache(maxsize=None)
def _window_idx(window, old_len):
    """Attention.__call__ window indices for one query after old_len window rows (host-side,
    cached). They do not depend on the position, so the cache holds at most window + 1 arrays."""
    idx = old_len - window + 1 + np.arange(window)
    return mx.array(np.where(idx >= 0, idx, -1).astype(np.int32)[None, None])


@lru_cache(maxsize=None)
def _const(values, dtype=mx.float32):
    """Small materialized constant (cached): a lazy mx.zeros / mx.full would cost a fill
    dispatch on every decode step."""
    a = mx.array(list(values), dtype)
    mx.eval(a)
    return a


@lru_cache(maxsize=None)
def _empty(shape, dtype):
    a = mx.zeros(shape, dtype)
    mx.eval(a)
    return a


def _dummy(dtype):
    # 8 elements: smaller inputs are passed in constant address space.
    return _const((0,) * 8, dtype)


def _scalars(c):
    return _const((c.norm_eps,)), _const((c.hc_eps,))


_BLOCK_PLAN_LOCK = Lock()


class _Pair(NamedTuple):
    k: int
    na: int
    nb: int
    dots: tuple
    tiles: tuple
    split: int


class _BlockPlan(NamedTuple):
    qkv: _Pair
    query: _Pair
    wo_a: tuple
    output: _Pair


def _woa_mxfp8(att):
    if not isinstance(att.wo_a, nn.Linear):
        return None
    w = att.wo_a.weight
    if w.dtype != mx.bfloat16 or w.shape[-1] % 32:
        return None
    q, s = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")
    back = MXFP8.decode({"weight": q, "scales": s}, 8, 32).astype(w.dtype)
    if not mx.array_equal(back, w).item():
        return None
    projection = QuantizedProjection(q, s, 8, "mxfp8")
    return DM.projection_faces(
        projection, projection.input_dims, projection.output_dims
    )


def _fused_projection(p):
    if (
        not isinstance(p, (V41FormatLinear, QuantizedProjection))
        or not p.quantize_input
    ):
        return None
    dot, tile = DM.dense_faces(p)
    if dot is None or not dot[0].vpt or p.output_dims % 4:
        return None
    return dot, tile


def _pair_plan(a, b=None):
    first = _fused_projection(a)
    second = first if b is None else _fused_projection(b)
    if first is None or second is None:
        return None
    da, ta = first
    db, tb = second
    if table_bytes(da[0], db[0]) > formats.TABLE_BYTES:
        return None
    k, na, nb = a.input_dims, a.output_dims, 0 if b is None else b.output_dims
    tiles = ()
    if (
        ta
        and tb
        and na % 8 == nb % 8 == 0
        and table_bytes(ta[0], tb[0]) <= formats.TABLE_BYTES
    ):
        tiles = (ta, tb)
    return _Pair(k, na, nb, (da, db), tiles, _mma_split((na + nb) // 8, k // 32))


def mix(blk, kind, c, res, pre_in, sub=None, post=None, comb=None):
    """(optional hc_post of the previous sublayer) + hc_mixes + hc_pre + RMSNorm + act_quant.
    Returns (coefficients[24] = pre, post, comb), normed input bf16, its act_quant, h."""
    coef, xn, xq, h = mix_nb(blk, kind, c, res.reshape(1, -1), pre_in.reshape(1, -1),
                             *(x.reshape(1, -1) if x is not None else None for x in (sub, post, comb)))
    return coef.reshape(-1), xn.reshape(-1), xq.reshape(-1), h.reshape(-1)


def gemv_fp8(x, plan):
    """Project one activation through one or two matrices."""
    k, na, nb, (da, db), _, _ = plan
    ya, yb = DL.kernel("gemv_fp8", (("A", da[0]), ("B", db[0])))(
        inputs=[x, *da[1], *db[1]],
        template=[("NA", na), ("NB", nb), ("K", k)],
        grid=((na + nb + 7) // 8 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(na,), (max(nb, 1),)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return ya, (yb if nb else None)


def attn_mid(att, qa, kv_in, cos, sin, c):
    eps, _ = _scalars(c)
    return DL.kernel("attn_mid")(
        inputs=[qa, kv_in, att.q_norm.weight, att.kv_norm.weight, cos, sin, eps],
        template=[("QR", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
        grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(c.q_lora_rank,), (c.q_lora_rank,), (c.head_dim + c.head_dim // 32,)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.uint8])


def wqb_rope(plan, qrq, cos, sin, c):
    nq = plan.na
    face, tensors = plan.dots[0]
    return DL.kernel("wqb_rope", (("W", face),))(
        inputs=[qrq, *tensors, cos, sin],
        template=[
            ("N", nq),
            ("K", plan.k),
            ("HD", c.head_dim),
            ("RD", c.rope_head_dim),
        ],
        grid=(nq // 8 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(nq,)],
        output_dtypes=[mx.bfloat16],
    )[0]


def woa(faces, oq, c):
    (face, (wq, ws)), _ = faces
    rows = c.o_groups * c.o_lora_rank
    return DL.kernel("woa", (("W", face),))(
        inputs=[oq, wq, ws],
        template=[("R", c.o_lora_rank), ("K", c.n_heads * c.head_dim // c.o_groups)],
        grid=(rows // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.float32],
    )[0]


def hc_post(f, h, post, comb, c):
    hc, dim = c.hc_mult, c.dim
    return DL.kernel("hc_post")(
        inputs=[f, h, post, comb], template=[("HC", hc), ("DIM", dim)],
        grid=(hc * dim, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(hc * dim,)], output_dtypes=[mx.bfloat16])[0]


def split_attention(q, window, pooled, wi, ci, sink, cos, sin, c):
    """Single-query sparse attention + o epilogue (see decode_layer._ATTN_SCORES / _ATTN_PV /
    _O_MERGE). q: [H*D] bf16; window / pooled: packed rows; wi / ci: [1, 1, W] / [1, 1, C]."""
    h, d = c.n_heads, c.head_dim
    nw, nc, w, cc = window.shape[1], pooled.shape[1], wi.shape[-1], ci.shape[-1]
    nb = max(1, (w + cc + 63) // 64)
    wi = wi.reshape(-1).astype(mx.int32) if wi.size else _dummy(mx.int32)
    ci = ci.reshape(-1).astype(mx.int32) if ci.size else _dummy(mx.int32)
    window = window.reshape(-1) if window.size else _dummy(mx.uint8)
    pooled = pooled.reshape(-1) if pooled.size else _dummy(mx.uint8)
    meta = mx.array([w, cc, nw, nc, nb], mx.int32)
    grid = (h // 8 * 1024, nb, 1)
    s, bmax = DL.kernel("attn_scores")(
        inputs=[q, window, pooled, wi, ci, meta, _const((d**-0.5,))],
        template=[("D", d)], grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(h * nb * 64,), (h * nb,)], output_dtypes=[mx.float32, mx.float32])
    pv, den = DL.kernel("attn_pv")(
        inputs=[window, pooled, wi, ci, meta, s, bmax],
        template=[("D", d)], grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(h * nb * d,), (h * nb,)], output_dtypes=[mx.float32, mx.float32])
    return DL.kernel("o_merge")(
        inputs=[pv, den, bmax, sink, meta, cos, sin],
        template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 1024)],
        grid=((h * d // 32 + 31) // 32 * 1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(h * d,)], output_dtypes=[mx.float32])[0]


def compress_index(att, x, qr, cache, shared, start, c):
    """Compressor and indexer bookkeeping of one request at `start` (the compressed part of
    Attention.__call__). Returns its compressed rows and selected compressed indices."""
    layer = att._layer
    ratio = c.compress_ratios[layer]
    if not ratio:
        return _empty((1, 0, c.head_dim // 2 + c.head_dim // 16), mx.uint8), _empty((1, 1, 0), mx.int32)
    x3 = x.reshape(1, 1, -1)
    latent = None
    if layer in c.kv_source_layers:
        latent = att.compressor(x3, cache, start)
        if cache[2] is None:
            cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
        shared["kv"] = cache[2][:, : start // ratio]
    if layer in c.index_source_layers:
        shared["idx"] = att.indexer(x3, qr.reshape(1, 1, -1), latent, cache, shared, start, ratio)
    if latent is not None:
        from .language import rope

        compressed = rope(latent, range(start // ratio * ratio, (start + 1) // ratio * ratio, ratio), c, True)
        compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
        shared["kv"] = cache[2] = growth.append(cache, 2, shared["kv"], compressed, start // ratio)
    return shared["kv"], shared["idx"]


def compress_index_nb(att, x, qr, caches, shareds, starts, c):
    """compress_index for B decode requests (x [B, dim], qr [B, q_lora]; row r at starts[r]):
    each request's compressor, key bookkeeping and query projections, then one scoring and
    one selection kernel for the batch. Returns per request (its compressed rows, its
    selected indices), compress_index's for that request."""
    from .language import rope

    layer = att._layer
    ratio = c.compress_ratios[layer]
    b_n = len(starts)
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return [(s["kv"], s["idx"]) for s in shareds]
    latents = [None] * b_n
    if kv_source:
        xs = mx.split(x, b_n)
        for r in range(b_n):
            cache = caches[r]
            latents[r] = att.compressor(xs[r].reshape(1, 1, -1), cache, starts[r])
            if cache[2] is None:
                cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
            shareds[r]["kv"] = cache[2][:, : starts[r] // ratio]
    if index_source:
        idx = att.indexer
        for r in range(b_n):
            idx.update_keys(latents[r], caches[r], shareds[r], starts[r], starts[r] + 1, ratio, x.dtype)
        q, w = _index_queries(idx, x[None], qr[None], list(starts))
        for r, ids in enumerate(_index_select_nb(idx, q, w, shareds, starts, ratio, c)):
            shareds[r]["idx"] = ids
    for r in range(b_n):
        if latents[r] is not None:
            first = starts[r] // ratio
            compressed = rope(latents[r], range(first * ratio, (starts[r] + 1) // ratio * ratio, ratio), c, True)
            compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
            shareds[r]["kv"] = caches[r][2] = growth.append(caches[r], 2, shareds[r]["kv"], compressed, first)
    return [(s["kv"], s["idx"]) for s in shareds]


# A request's single query scans its visible keys in one tile up to this many (packed_index_topk).
_INDEX_TILE_KEYS = 524288


def _index_select_nb(idx, q, w, shareds, starts, ratio, c):
    """Indexer.select for B decode requests (q [1, B, H, D], w [1, B, H]): one row-batched
    scoring and selection kernel, each row over its own request's keys or candidates, or
    per request where those kernels do not apply (the candidate-source layer, which also
    picks candidate blocks; a geometry without the MMA scorer; an empty or multi-tile scan)."""
    layer, b_n = idx._layer, len(starts)
    keys = [s["index_k"] for s in shareds]
    candidates = None
    if layer == c.candidate_source_layer or not (q.shape[-1] <= 128 and q.shape[2] >= 8):
        widths = None
    elif 0 <= c.candidate_source_layer < layer:
        blocks = [s["candidates"] for s in shareds]
        widths = [b.shape[-1] * c.candidate_block_size for b in blocks]
        counts = [min(c.index_topk, n) for n in widths]
        most = max(b.shape[-1] for b in blocks)
        blocks = mx.concatenate([b if b.shape[-1] == most else mx.pad(b, [(0, 0), (0, 0), (0, most - b.shape[-1])], constant_values=-1)
                                 for b in blocks], 1)
        candidates = idx.candidate_rows(blocks)
    else:
        widths = [min(k.shape[1], (s + 1) // ratio) for k, s in zip(keys, starts)]
        counts = [min(c.index_topk, k.shape[1]) for k in keys]
        if max(widths) > _INDEX_TILE_KEYS:
            widths = None
    if widths is None or not min(widths) or not min(counts):
        return [idx.select(q[:, r : r + 1], w[:, r : r + 1], shareds[r], starts[r], ratio) for r in range(b_n)]
    scores = packed_index_scores_rows(q, keys, w, starts, ratio, widths, candidates)
    return index_select_rows(scores, widths, counts, candidates)


def _rows(p, v):
    """p applied to each row of v ([1, R, K]) on its own, as when each token decodes alone
    (a multi-row MLX GEMV rounds its fp32 sums differently, and from 12 rows a wide quantized
    projection runs as qmm, which rounds the dequantized weights to the activation dtype)."""
    return mx.concatenate([p(v[:, j : j + 1]) for j in range(v.shape[1])], 1)


def _index_queries(idx, x, qr, positions):
    """The indexer's query and head weights of the rows x [1, R, dim], qr [1, R, q_lora] at
    positions, each row as when it decodes alone."""
    from .language import rope

    c = idx._config
    q = _rows(idx.wq_b, qr).reshape(1, x.shape[1], c.index_n_heads, c.index_head_dim)
    q = quantize_activation(rope(q, positions, c, True), bits=4)
    weights = (
        _rows(idx.weights_proj, x)
        * mx.array(c.index_head_dim**-0.5 * c.index_n_heads**-0.5, mx.float32)
    ).astype(x.dtype).astype(mx.float32)
    return q, weights


def block_index_ok(c, start):
    """Whether compress_index_block applies to a verify block from `start`: every token
    then selects index_topk keys in every compressed layer, so the per-token selections
    have the same width (the -1 padding of a narrower one would move its keys)."""
    for r in {r for r in c.compress_ratios[: c.n_layers] if r}:
        if (start + 1) // r < c.index_topk:
            return False
    src = c.candidate_source_layer
    if src >= 0:
        visible = (start + 1) // c.compress_ratios[src]
        blocks = min(c.candidate_topk_blocks, -(-visible // c.candidate_block_size))
        if blocks * c.candidate_block_size < c.index_topk:
            return False
    return True


def _compress_block(comp, x, cache, start):
    """Compressor.__call__ for the R tokens x [1, R, dim] at once."""
    r = comp.ratio
    if r == 1:
        return comp.norm(_rows(comp.wkv, x))
    x32 = x.astype(mx.float32)
    kv, gate = _rows(comp.wkv, x32), _rows(comp.wgate, x32)
    rem = start % r
    if rem:
        kv = mx.concatenate([cache[4][:, :rem], kv], 1)
        gate = mx.concatenate([cache[5][:, :rem], gate], 1)
    verify_state = getattr(cache, "_mtp_verify_state", None)
    if verify_state is not None:
        verify_state["compressor"] = (kv, gate)
    cutoff = kv.shape[1] // r * r
    cache[4], cache[5] = kv[:, cutoff:], gate[:, cutoff:]
    if not cutoff:
        return None
    pooled = mx.sum(
        kv[:, :cutoff].reshape(1, -1, r, kv.shape[-1])
        * mx.softmax(gate[:, :cutoff].reshape(1, -1, r, gate.shape[-1]), axis=2),
        axis=2,
    )
    return comp.norm(pooled.astype(x.dtype))


def _index_block(idx, x, qr, latent, cache, shared, start, ratio):
    """Indexer.__call__ for the R tokens x [1, R, dim], qr [1, R, q_lora] at once."""
    from .language import rope

    c, layer = idx._config, idx._layer
    r_n = x.shape[1]
    end = start + r_n
    if layer in c.kv_source_layers:
        previous = cache[3]
        previous = (
            previous[:, : start // ratio]
            if previous is not None
            else pack_activation(mx.zeros((1, 0, c.index_head_dim), x.dtype), bits=4)
        )
        if latent is not None:
            pos = range(start // ratio * ratio, end // ratio * ratio, ratio)
            key = pack_activation(rope(idx.k_norm(_rows(idx.wk, latent)), pos, c, True), bits=4)
            previous = growth.append(cache, 3, previous, key, start // ratio)
        shared["block_index_k"] = cache[3] = previous
    key = shared["block_index_k"]
    q, weights = _index_queries(idx, x, qr, range(start, end))
    if not 0 <= c.candidate_source_layer < layer:
        ids, blocks = packed_index_topk(
            q, key, weights, start, ratio, c.index_topk,
            block_count=c.candidate_topk_blocks if layer == c.candidate_source_layer else 0,
            block_size=c.candidate_block_size,
        )
        if layer == c.candidate_source_layer:
            # A token that sees fewer blocks than the block gets leading -1 slots; they
            # only add -inf candidates and keep the order of the others.
            shared["block_candidates"] = blocks
        return ids
    candidates = idx.candidate_rows(shared["block_candidates"])
    scores = packed_index_scores(q, key, weights, start, ratio, candidates)
    return index_select(scores, c.index_topk, candidates)


def compress_index_block(att, x, qr, cache, shared, start, c):
    """compress_index for the R tokens of a verify block at once (x: [R, dim], qr:
    [R, q_lora]; requires block_index_ok), with the cache updates and per-token indices of R
    compress_index calls. Returns per token (the block's compressed rows, its indices)."""
    from .language import rope

    layer = att._layer
    ratio = c.compress_ratios[layer]
    kv_source, index_source = layer in c.kv_source_layers, layer in c.index_source_layers
    if not (kv_source or index_source):
        return shared["block_parts"]
    r_n = x.shape[0]
    x3 = x.reshape(1, r_n, -1)
    latent = None
    if kv_source:
        latent = _compress_block(att.compressor, x3, cache, start)
        if cache[2] is None:
            cache[2] = pack_activation(mx.zeros((1, 0, c.head_dim), x.dtype), bits=4, group_size=16, e4m3_scale=True)
        shared["block_kv"] = cache[2][:, : start // ratio]
    if index_source:
        shared["block_idx"] = _index_block(att.indexer, x3, qr.reshape(1, r_n, -1), latent, cache, shared, start, ratio)
    if latent is not None:
        first = start // ratio
        compressed = rope(latent, range(first * ratio, (start + r_n) // ratio * ratio, ratio), c, True)
        compressed = pack_activation(compressed, bits=4, group_size=16, e4m3_scale=True)
        shared["block_kv"] = cache[2] = growth.append(cache, 2, shared["block_kv"], compressed, first)
    kv, idx = shared["block_kv"], shared["block_idx"]
    shared["block_parts"] = [(kv, idx[:, j : j + 1]) for j in range(r_n)]
    return shared["block_parts"]


def attention_core(att, x, qr, q, packed, cache, shared, start, cos, sin, c):
    """One request's attention after its projections: window KV update, compressor, indexer,
    sparse attention and o epilogue. x: [dim] bf16, qr: [q_lora] bf16, q: [H*D] bf16 (RoPE'd),
    packed: the new window row. Returns act_quant(o) [H*D] fp32 (the wo_a input)."""
    new = packed.reshape(1, 1, -1)
    old = cache[1]
    old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
    kv = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
    cache[1] = kv[:, -c.window_size:]
    idx = _window_idx(c.window_size, old_len)
    pooled, ci = compress_index(att, x, qr, cache, shared, start, c)
    return split_attention(q.reshape(-1), kv, pooled, idx, ci, att.attn_sink, cos, sin, c)


def decode_attention(att, plan, x, xq, cache, shared, start, c):
    """Attention.__call__ for one token. x: [dim] bf16 (attn_norm output), xq: act_quant(x)."""
    ratio = c.compress_ratios[att._layer]
    qa, kv_in = gemv_fp8(xq, plan.qkv)
    cos, sin = _cos_sin(c, bool(ratio), start)
    qr, qrq, packed = attn_mid(att, qa, kv_in, cos, sin, c)
    q = wqb_rope(plan.query, qrq, cos, sin, c)
    oq = attention_core(att, x, qr, q, packed, cache, shared, start, cos, sin, c)
    yq = woa(plan.wo_a, oq, c)
    return gemv_fp8(yq, plan.output)[0]


# ---- batched decode: B requests, one token each --------------------------------------------
MAX_BATCH = 16


def mix_nb(blk, kind, c, res, pre_in, sub=None, post=None, comb=None):
    """mix() for B requests (rows of res [B, hc*dim], pre_in [B, hc], sub [B, dim], post [B, hc],
    comb [B, hc*hc]); each request runs the kernels on its own slice."""
    b_n = res.shape[0]
    hc, dim = c.hc_mult, c.dim
    n = hc * dim
    nparts = dim // 64
    mixw = (2 + hc) * hc
    eps, hc_eps = _scalars(c)
    dummy = _dummy(mx.float32)
    posted = sub is not None
    partial, hout, xpre = DL.kernel("mix_partial_b")(
        inputs=[res, blk[f"hc_{kind}_fn"], sub if posted else dummy, post if posted else dummy,
                comb if posted else dummy, pre_in],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("POST", posted)],
        grid=(nparts * 64, b_n, 1), threadgroup=(64, 1, 1),
        output_shapes=[(b_n * nparts * (mixw + 2),), (b_n * n if posted else 1,), (b_n * dim,)],
        output_dtypes=[mx.float32, mx.bfloat16, mx.bfloat16])
    h = hout.reshape(b_n, n) if posted else res
    norm = blk.attn_norm if kind == "attn" else blk.ffn_norm
    coef, xn, xq = DL.kernel("mix_final_b")(
        inputs=[partial, xpre, norm.weight, blk[f"hc_{kind}_scale"], blk[f"hc_{kind}_base"], eps, hc_eps],
        template=[("HC", hc), ("DIM", dim), ("MIX", mixw), ("NPART", nparts), ("ITERS", c.hc_sinkhorn_iters),
                  ("TPG", 1024)],
        grid=((dim // 1024 + 1) * 1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * mixw,), (b_n * dim,), (b_n * dim,)], output_dtypes=[mx.float32, mx.bfloat16, mx.float32])
    return coef.reshape(b_n, mixw), xn.reshape(b_n, dim), xq.reshape(b_n, dim), h


def _mma_split(tiles, groups):
    """K split for fp8_mma8: enough threadgroups to fill the GPU, whole scale groups each."""
    for ks in ((1,) if tiles >= 2048 else (2, 1) if tiles >= 512 else (4, 2, 1)):
        if groups % ks == 0:
            return ks
    return 1


def gemv_fp8_nb(x, plan, mma=None):
    """Project several activation rows through one or two matrices."""
    b_n = x.shape[0]
    k, na, nb, (da, db), tiles, ks = plan
    tmpl = [("NA", na), ("NB_ROWS", nb), ("K", k), ("NB", b_n)]
    if tiles and (DM.use_mma(b_n) if mma is None else mma):
        da, db = tiles
        name = "gemv_fp8_mma"
        groups = (na + nb) // 8
        tmpl.append(("KS", ks))
        threads = ks * 32
    else:
        name = "gemv_fp8_nb"
        groups, threads = (na + nb + 7) // 8, 64
    ya, yb = DL.kernel(name, (("A", da[0]), ("B", db[0])), b_n)(
        inputs=[x, *da[1], *db[1]],
        template=tmpl,
        grid=(groups * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(b_n, na), (b_n, max(nb, 1))],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    return ya, (yb if nb else None)


def _cos_sin_nb(c, compressed, starts):
    trig = [_cos_sin(c, compressed, s) for s in starts]
    return mx.stack([t[0] for t in trig]), mx.stack([t[1] for t in trig])


def attn_mid_nb(att, qa, kv_in, cos, sin, c):
    """attn_mid for B rows (each row: the single-row kernel)."""
    b_n = qa.shape[0]
    eps, _ = _scalars(c)
    qr, qrq, packed = DL.kernel("attn_mid_b")(
        inputs=[qa, kv_in, att.q_norm.weight, att.kv_norm.weight, cos, sin, eps],
        template=[("QR", c.q_lora_rank), ("HD", c.head_dim), ("RD", c.rope_head_dim)],
        grid=(1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * c.q_lora_rank,), (b_n * c.q_lora_rank,), (b_n * (c.head_dim + c.head_dim // 32),)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.uint8])
    return qr.reshape(b_n, -1), qrq.reshape(b_n, -1), packed.reshape(b_n, -1)


def wqb_rope_nb(plan, qrq, cos, sin, c, mma):
    b_n = qrq.shape[0]
    nq = plan.na
    tmpl = [
        ("N", nq),
        ("K", plan.k),
        ("HD", c.head_dim),
        ("RD", c.rope_head_dim),
        ("NB", b_n),
    ]
    if mma and plan.tiles:
        name, (face, tensors) = "wqb_rope_mma", plan.tiles[0]
        ks = plan.split
        tmpl.append(("KS", ks))
        threads = ks * 32
    else:
        name, (face, tensors), threads = "wqb_rope_nb", plan.dots[0], 64
    return DL.kernel(name, (("W", face),), b_n)(
        inputs=[qrq, *tensors, cos, sin],
        template=tmpl,
        grid=(nq // 8 * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(b_n, nq)],
        output_dtypes=[mx.bfloat16],
    )[0]


def woa_nb(faces, oq, c, mma):
    """woa (with act_quant) for B rows: bit for bit per row without matrix tiles (mma=False)."""
    b_n = oq.shape[0]
    face, (wq, ws) = faces[int(bool(mma))]
    rows = c.o_groups * c.o_lora_rank
    tmpl = [("R", c.o_lora_rank), ("K", c.n_heads * c.head_dim // c.o_groups), ("G", c.o_groups), ("NB", b_n)]
    name, tmpl = ("woa_mma", tmpl + [("KS", 2)]) if mma else ("woa_nb", tmpl)
    input_groups = 1 if mma else c.o_groups
    return DL.kernel(name, (("W", face),), b_n, input_groups=input_groups)(
        inputs=[oq, wq, ws],
        template=tmpl,
        grid=(rows // 32 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_n * rows,)],
        output_dtypes=[mx.float32],
    )[0].reshape(b_n, rows)


def hc_post_nb(f, h, post, comb, c):
    b_n = f.shape[0]
    hc, dim = c.hc_mult, c.dim
    return DL.kernel("hc_post_b")(
        inputs=[f, h, post, comb], template=[("HC", hc), ("DIM", dim)],
        grid=(hc * dim, b_n, 1), threadgroup=(256, 1, 1),
        output_shapes=[(b_n * hc * dim,)], output_dtypes=[mx.bfloat16])[0]


@lru_cache(maxsize=None)
def _arange_i32(n):
    a = mx.arange(n, dtype=mx.int32)
    mx.eval(a)
    return a


def batched_attention(att, q, packed, x, qr, caches, shareds, starts, cos, sin, c):
    """Attention for B requests whose windows are full (start >= window_size): one window
    shift for the batch, compress_index_nb, then the split attention with a
    request grid axis. Each request's keys, their order and the arithmetic are those of
    attention_core (window rows old[1:] + new are exactly the rows it attends to). Returns
    act_quant(o) [B, H*D], or None when a request's window is not full yet."""
    b_n, w = q.shape[0], c.window_size
    if any(
        s < w or caches[r][1] is None or caches[r][1].shape[1] != w for r, s in enumerate(starts)
    ):
        return None
    old = mx.concatenate([caches[r][1] for r in range(b_n)], 0)
    win = mx.concatenate([old[:, 1:], packed[:, None, :]], 1)
    for r in range(b_n):
        caches[r][1] = win[r : r + 1]
    parts = compress_index_nb(att, x, qr, caches, shareds, starts, c) if c.compress_ratios[att._layer] else None
    return window_attention_bq(att, q, win, parts, shareds[0], cos, sin, c)


def window_attention_bq(att, q, win, parts, memo, cos, sin, c):
    """Split attention of B queries with a query grid axis: query b attends to the full
    window win[b] ([B, window_size, row bytes], oldest first) and to its compressed rows and
    selected indices parts[b] (None for a layer without compression). Per query the keys,
    their order and the arithmetic are attention_core's. memo (a dict that lives for the
    forward) keeps the kernels' compressed rows for the layers that reuse a source layer's
    arrays. Returns act_quant(o) [B, H*D]."""
    b_n, w = q.shape[0], c.window_size
    h, d = c.n_heads, c.head_dim
    if parts is not None:
        # Layers that reuse a source layer's rows get the same arrays back: build once.
        # The entry holds those arrays, so an identity match can never be a recycled id().
        key = [a for p in parts for a in p]
        cat = memo.get("_batched_compressed")
        if cat is None or len(cat[0]) != len(key) or any(a is not b for a, b in zip(cat[0], key)):
            ncs = [int(p.shape[1]) for p, _ in parts]
            cs_ = [int(i.shape[-1]) for _, i in parts]
            cmax = max(max(cs_), 1)
            ci = mx.concatenate([mx.pad(i.reshape(1, -1).astype(mx.int32), [(0, 0), (0, cmax - i.shape[-1])], constant_values=-1)
                                 if i.shape[-1] < cmax else i.reshape(1, -1).astype(mx.int32) for _, i in parts], 0)
            if all(p is parts[0][0] for p, _ in parts):
                # One array for the block (compress_index_block): a query's indices stay below
                # its own row count, so all queries can read the block's rows.
                offs = [0] * b_n
                pooled = parts[0][0].reshape(-1, parts[0][0].shape[-1]) if ncs[0] else _dummy(mx.uint8)
            else:
                # Each query's selected rows (slot j reads row j): whole arrays grow with the context.
                # Consecutive queries of one request share a gather.
                valid = (ci >= 0) & (ci < mx.array(ncs, mx.int32)[:, None])
                slots = mx.where(valid, ci, 0)
                rows, offs, total, r = [], [], 0, 0
                while r < b_n:
                    p, cnt = parts[r][0], cs_[r]
                    end = r + 1
                    while end < b_n and parts[end][0] is p and cs_[end] == cnt:
                        end += 1
                    if ncs[r] and cnt:
                        rows.append(mx.take(p.reshape(-1, p.shape[-1]), slots[r:end, :cnt].reshape(-1), axis=0))
                        offs += [total + j * cnt for j in range(end - r)]
                        total += (end - r) * cnt
                    else:
                        offs += [total] * (end - r)
                    r = end
                ncs = [cs_[r] if ncs[r] else 0 for r in range(b_n)]
                pooled = mx.concatenate(rows, 0) if rows else _dummy(mx.uint8)
                # Power-of-two lengths bound the cached aranges while the selection width grows.
                ci = mx.where(valid, _arange_i32(1 << (cmax - 1).bit_length())[:cmax], -1)
            cat = (key, pooled, ncs, cs_, offs, ci, cmax)
            memo["_batched_compressed"] = cat
        _, pooled, ncs, cs_, offs, ci, cmax = cat
    else:
        pooled, ncs, cs_, offs, ci, cmax = _dummy(mx.uint8), [0] * b_n, [0] * b_n, [0] * b_n, _dummy(mx.int32), 1
    nbs = [max(1, (w + cr + 63) // 64) for cr in cs_]
    nbmax = max(nbs)
    # Slots 6 and 7 are the kernels' slice strides: ci's column count and the output block count.
    meta = mx.array([[w, cs_[r], w, ncs[r], nbs[r], offs[r], cmax, nbmax] for r in range(b_n)], mx.int32)
    tmpl = [("D", d), ("H", h), ("WSTRIDE", w * (d + d // 32)), ("WIS", 0)]
    grid = (h // 8 * 1024, nbmax, b_n)
    s, bmax = DL.kernel("attn_scores_bq")(
        inputs=[q, win, pooled, _arange_i32(w), ci, meta, _const((d**-0.5,))],
        template=tmpl, grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * nbmax * 64,), (b_n * h * nbmax,)], output_dtypes=[mx.float32, mx.float32])
    pv, den = DL.kernel("attn_pv_bq")(
        inputs=[win, pooled, _arange_i32(w), ci, meta, s, bmax],
        template=tmpl, grid=grid, threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * nbmax * d,), (b_n * h * nbmax,)], output_dtypes=[mx.float32, mx.float32])
    return DL.kernel("o_merge_bq")(
        inputs=[pv, den, bmax, att.attn_sink, meta, cos, sin],
        template=[("NH", h), ("HD", d), ("RD", c.rope_head_dim), ("TPG", 1024)],
        grid=((h * d // 32 + 31) // 32 * 1024, b_n, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * d,)], output_dtypes=[mx.float32])[0].reshape(b_n, h * d)


def decode_block_nb(blk, h, pre, caches, shareds, starts, c):
    """decode_block for B requests at their own positions. h: [B, 1, hc, dim] bf16, pre:
    [B, 1, hc]; caches / shareds / starts: per request. Weight-streaming kernels run once for
    the batch; window, compressor, indexer and attention run per request."""
    b_n = h.shape[0]
    hc, dim = c.hc_mult, c.dim
    plan = _block_plan(blk, c)
    att = blk.attn
    ratio = c.compress_ratios[att._layer]
    hf = h.reshape(b_n, hc * dim)
    coef_a, x, xq, _ = mix_nb(blk, "attn", c, hf, pre.reshape(b_n, hc))
    ap, ao, ac = coef_a[:, :hc], coef_a[:, hc:2 * hc], coef_a[:, 2 * hc:]
    tiles = DM.use_mma(b_n)
    qa, kv_in = gemv_fp8_nb(xq, plan.qkv, mma=tiles)
    cos, sin = _cos_sin_nb(c, bool(ratio), starts)
    qr, qrq, packed = attn_mid_nb(att, qa, kv_in, cos, sin, c)
    q = wqb_rope_nb(plan.query, qrq, cos, sin, c, tiles)
    oq = batched_attention(att, q, packed, x, qr, caches, shareds, starts, cos, sin, c)
    if oq is None:   # a request still filling its window: per-request attention
        xs, qrs, qs, ps = mx.split(x, b_n), mx.split(qr, b_n), mx.split(q, b_n), mx.split(packed, b_n)
        cs, ss = mx.split(cos, b_n), mx.split(sin, b_n)
        oq = mx.concatenate([attention_core(att, xs[r].reshape(-1), qrs[r].reshape(-1), qs[r].reshape(-1), ps[r].reshape(-1),
                                            caches[r], shareds[r], starts[r], cs[r].reshape(-1), ss[r].reshape(-1), c)[None]
                             for r in range(b_n)])
    yq = woa_nb(plan.wo_a, oq, c, tiles)
    a = blk.sum_ranks(gemv_fp8_nb(yq, plan.output, mma=tiles)[0])
    coef_f, x2, _, h2 = mix_nb(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:, :hc], coef_f[:, hc:2 * hc], coef_f[:, 2 * hc:]
    f = blk.sum_ranks(DM.fused_decode_moe_nb(blk.ffn, x2, c, mma=tiles)[0])
    h3 = hc_post_nb(f, h2, fo, fc, c)
    return h3.reshape(b_n, 1, hc, dim), fp.reshape(b_n, 1, hc)


def decode_block_verify(blk, h, pre, cache, shared, start, c):
    """Block.__call__ for an MTP verify block: R consecutive tokens of one request at
    positions start .. start + R - 1 (h: [1, R, hc, dim] bf16, pre: [1, R, hc]).

    Weight projections share a batch launch. Each causal query attends only to its
    own window and the compressed keys available at that token.
    The verify rollback states that Attention and Compressor record for a block
    (DSparkMixin.mtp_partial_rollback) are rebuilt from the same rows.
    """
    h3, fp = decode_block_verify_nb(blk, h, pre, [cache], [shared], [start], c)
    return h3, fp


def _verify_attention(att, x, qr, q, packed, cos, sin, cache, shared, start, c):
    """The per-request part of a verify block (decode_block_verify): window, compressor,
    indexer and sparse attention of R consecutive tokens from `start`, with the rollback
    states. Returns act_quant(o) [R, H*D]."""
    prepared = _verify_prepare(att, x, qr, q, packed, cos, sin, cache, shared, start, c)
    if prepared[0] == "done":
        return prepared[1]
    _, win, parts, memo = prepared
    return window_attention_bq(att, q, win, parts, memo, cos, sin, c)


def _verify_prepare(att, x, qr, q, packed, cos, sin, cache, shared, start, c):
    """_verify_attention up to the split attention. With a full window returns ("bq",
    per-token windows, per-token compressed parts or None, the request's memo) for
    window_attention_bq, which several requests' queries can share; else ("done", oq)."""
    r_n = x.shape[0]
    layer = att._layer
    ratio = c.compress_ratios[layer]
    state = getattr(cache, "_mtp_verify_state", None)
    old = cache[1]
    old_len = min(start, c.window_size, 0 if old is None else int(old.shape[1]))
    pooling = state is not None and ratio > 1 and layer in c.kv_source_layers
    if pooling:
        rem = start % ratio
        pending = [(cache[4][:, :rem], cache[5][:, :rem])] if rem else []
    tokens = shared.setdefault("_verify_tokens", [{} for _ in range(r_n)])
    w = c.window_size
    if old_len == w:
        # Full window: token j attends to rows j+1 .. j+w of (kept window + block rows), the
        # window attention_core builds for it; one dispatch set serves the whole block.
        full = mx.concatenate([old[:, :old_len], packed.reshape(1, r_n, -1)], 1)
        win = mx.concatenate([full[:, j + 1 : j + 1 + w] for j in range(r_n)], 0)
        cache[1] = full[:, -w:]
        parts = None
        if ratio and block_index_ok(c, start):
            # Records the compressor's verify state itself.
            parts = compress_index_block(att, x, qr, cache, tokens[0], start, c)
            pooling = False
        elif ratio:
            parts = []
            for j in range(r_n):
                parts.append(compress_index(att, x[j], qr[j], cache, tokens[j], start + j, c))
                if pooling:
                    # Compressor.__call__ recorded (pending rows + this token's projection).
                    kv, gate = state["compressor"]
                    pending.append((kv[:, -1:], gate[:, -1:]))
        result = ("bq", win, parts, tokens[0])
    else:
        oq = []
        for j in range(r_n):
            oq.append(attention_core(att, x[j], qr[j], q[j], packed[j], cache, tokens[j], start + j, cos[j], sin[j], c))
            if pooling:
                kv, gate = state["compressor"]
                pending.append((kv[:, -1:], gate[:, -1:]))
        result = ("done", mx.stack(oq))
    if state is not None:
        # Attention.__call__'s verify-block window: the kept rows, then the block's rows.
        new = packed.reshape(1, r_n, -1)
        state["window"] = mx.concatenate([old[:, :old_len], new], 1) if old_len else new
        if pooling:
            state["compressor"] = tuple(mx.concatenate([p[i] for p in pending], 1) for i in (0, 1))
    return result


def decode_block_verify_nb(blk, h, pre, caches, shareds, starts, c):
    """decode_block_verify for B requests' verify blocks of R tokens each (h: [B, R, hc,
    dim], pre: [B, R, hc]; caches / shareds / starts per request). The weight-streaming
    kernels run once for all B * R rows; logits match one-token decode within FP32
    summation rounding (C2); kernel choice depends on B*R. The window, compressor,
    indexer and attention run per request."""
    b_n, r_n = h.shape[0], h.shape[1]
    t_n = b_n * r_n
    hc, dim = c.hc_mult, c.dim
    plan = _block_plan(blk, c)
    att = blk.attn
    ratio = c.compress_ratios[att._layer]
    hf = h.reshape(t_n, hc * dim)
    coef_a, x, xq, _ = mix_nb(blk, "attn", c, hf, pre.reshape(t_n, hc))
    ap, ao, ac = coef_a[:, :hc], coef_a[:, hc:2 * hc], coef_a[:, 2 * hc:]
    tiles = DM.use_mma(b_n * r_n)
    qa, kv_in = gemv_fp8_nb(xq, plan.qkv, mma=tiles)
    positions = [s + j for s in starts for j in range(r_n)]
    cos, sin = _cos_sin_nb(c, bool(ratio), positions)
    qr, qrq, packed = attn_mid_nb(att, qa, kv_in, cos, sin, c)
    q = wqb_rope_nb(plan.query, qrq, cos, sin, c, tiles)
    if b_n == 1:
        oq = _verify_attention(att, x, qr, q, packed, cos, sin, caches[0], shareds[0], starts[0], c)
    else:
        rows = [slice(r * r_n, (r + 1) * r_n) for r in range(b_n)]
        prepared = [
            _verify_prepare(att, x[sl], qr[sl], q[sl], packed[sl], cos[sl], sin[sl],
                            caches[r], shareds[r], starts[r], c)
            for r, sl in enumerate(rows)
        ]
        if all(p[0] == "bq" for p in prepared):
            # Every request's window is full: one split attention for all B * R queries,
            # each over its own window and compressed rows (window_attention_bq is per query).
            win = mx.concatenate([p[1] for p in prepared], 0)
            parts = None if prepared[0][2] is None else [part for p in prepared for part in p[2]]
            memo = shareds[0].setdefault("_verify_batch", {})
            oq = window_attention_bq(att, q, win, parts, memo, cos, sin, c)
        else:
            oq = mx.concatenate([
                p[1] if p[0] == "done" else window_attention_bq(att, q[sl], p[1], p[2], p[3], cos[sl], sin[sl], c)
                for p, sl in zip(prepared, rows)
            ], 0)
    yq = woa_nb(plan.wo_a, oq, c, tiles)
    a = blk.sum_ranks(gemv_fp8_nb(yq, plan.output, mma=tiles)[0])
    coef_f, x2, _, h2 = mix_nb(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:, :hc], coef_f[:, hc:2 * hc], coef_f[:, 2 * hc:]
    f = blk.sum_ranks(DM.fused_decode_moe_nb(blk.ffn, x2, c, mma=tiles)[0])
    h3 = hc_post_nb(f, h2, fo, fc, c)
    return h3.reshape(b_n, r_n, hc, dim), fp.reshape(b_n, r_n, hc)


def _make_block_plan(blk, c):
    if c.hc_mult != 4 or c.dim % 1024 or c.head_dim % 256 or c.n_heads % 8:
        return None
    att = blk.attn
    qkv = _pair_plan(att.wq_a, att.wkv)
    query = _pair_plan(att.wq_b)
    output = _pair_plan(att.wo_b)
    if not (qkv and query and output):
        return None
    if not DM.supported(blk.ffn, _empty((1, 1, c.dim), mx.bfloat16), c):
        return None
    wo_a = _woa_mxfp8(att)
    return _BlockPlan(qkv, query, wo_a, output) if wo_a else None


def _block_plan(blk, c):
    with _BLOCK_PLAN_LOCK:
        return cached_per_module(
            blk,
            "_omlx_v41_block_plan",
            lambda block: _make_block_plan(block, c),
            flags=(c,),
            depth=3,
        )


def supported(blk, c):
    """Return the block's fused projection plan, or None when unsupported."""
    return _block_plan(blk, c)


def warm_model(language_model) -> None:
    """Pre-build face-bound decode and Engram kernels for a loaded V4.1 model."""
    c = language_model._config
    seen_pair = set()
    seen_wqb = set()
    seen_woa = set()
    seen_moe = set()
    seen_engram = set()
    for blk in language_model.pipeline_layers:
        plan = _block_plan(blk, c)
        if plan is not None:
            for pair in (plan.qkv, plan.output):
                dots = (("A", pair.dots[0][0]), ("B", pair.dots[1][0]))
                if dots not in seen_pair:
                    seen_pair.add(dots)
                    DL._build_kernel("gemv_fp8", dots, False, False, 1)
                    DL._build_kernel("gemv_fp8_nb", dots, True, False, 1)
                    DL._build_kernel("gemv_fp8_nb", dots, False, False, 1)
                if pair.tiles:
                    tiles = (("A", pair.tiles[0][0]), ("B", pair.tiles[1][0]))
                    if tiles not in seen_pair:
                        seen_pair.add(tiles)
                        DL._build_kernel("gemv_fp8_mma", tiles, False, True, 1)
                        DL._build_kernel("gemv_fp8_mma", tiles, False, False, 1)
            q_dots = (("W", plan.query.dots[0][0]),)
            if q_dots not in seen_wqb:
                seen_wqb.add(q_dots)
                DL._build_kernel("wqb_rope", q_dots, False, False, 1)
                DL._build_kernel("wqb_rope_nb", q_dots, True, False, 1)
                DL._build_kernel("wqb_rope_nb", q_dots, False, False, 1)
            if plan.query.tiles:
                q_tiles = (("W", plan.query.tiles[0][0]),)
                if q_tiles not in seen_wqb:
                    seen_wqb.add(q_tiles)
                    DL._build_kernel("wqb_rope_mma", q_tiles, False, True, 1)
                    DL._build_kernel("wqb_rope_mma", q_tiles, False, False, 1)
            dot_woa, tile_woa = plan.wo_a
            w_dots = (("W", dot_woa[0]),)
            woa_key = (w_dots, c.o_groups)
            if woa_key not in seen_woa:
                seen_woa.add(woa_key)
                DL._build_kernel("woa", w_dots, False, False, 1)
                DL._build_kernel("woa_nb", w_dots, True, False, c.o_groups)
                DL._build_kernel("woa_nb", w_dots, False, False, c.o_groups)
            if tile_woa is not None:
                w_tiles = (("W", tile_woa[0]),)
                if w_tiles not in seen_woa:
                    seen_woa.add(w_tiles)
                    DL._build_kernel("woa_mma", w_tiles, False, True, 1)
                    DL._build_kernel("woa_mma", w_tiles, False, False, 1)
            moe_plan = DM._plan(blk.ffn, c)
            if moe_plan is not None:
                moe_key = (
                    moe_plan.dot_faces,
                    moe_plan.tile_faces,
                    moe_plan.rotate_x,
                    moe_plan.rotate_h,
                )
                if moe_key not in seen_moe:
                    seen_moe.add(moe_key)
                    DM.warm_plan(moe_plan)
        if "engram" in blk:
            wkv = blk.engram.wkv
            if isinstance(wkv, (QuantizedProjection, V41FormatLinear)):
                dot, _ = DM.dense_faces(wkv, mx.bfloat16)
                if dot is not None and dot[0].vpt and wkv.output_dims % 2 == 0:
                    face = dot[0]
                    if face not in seen_engram:
                        seen_engram.add(face)
                        gemv._kernel(face, True)
                        gemv._kernel(face, False)


def decode_block(blk, h, pre, cache, shared, start, c, plan=None):
    """Block.__call__ for one token. h: [1, 1, hc, dim] bf16, pre: [1, 1, hc] fp32."""
    if plan is None:
        plan = _block_plan(blk, c)
    hc, dim = c.hc_mult, c.dim
    hf = h.reshape(-1)
    coef_a, x, xq, _ = mix(blk, "attn", c, hf, pre.reshape(-1))
    ap, ao, ac = coef_a[:hc], coef_a[hc:2 * hc], coef_a[2 * hc:]
    a = blk.sum_ranks(decode_attention(blk.attn, plan, x, xq, cache, shared, start, c))
    coef_f, x2, _, h2 = mix(blk, "ffn", c, hf, ap, sub=a, post=ao, comb=ac)
    fp, fo, fc = coef_f[:hc], coef_f[hc:2 * hc], coef_f[2 * hc:]
    f = DM.fused_decode_moe(blk.ffn, x2.reshape(1, 1, -1), c)[0].reshape(-1)
    f = blk.sum_ranks(f)
    h3 = hc_post(f, h2, fo, fc, c)
    return h3.reshape(1, 1, hc, dim), fp.reshape(1, 1, hc)
