# SPDX-License-Identifier: Apache-2.0
"""Decline tests for DeepSeek V4.1 readers on plugin format layers and D6a router ties."""

from __future__ import annotations

import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx import formats
from omlx.formats import FormatRefusedError, QuantFormat, testing
from omlx.formats.linear import FormatLinear, FormatSwitchLinear
from omlx.patches.deepseek_v41 import (
    a8,
    decode_fused,
    decode_moe,
    engram,
    language,
    loading,
    moe_offload,
)
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41_mlx_lm import model as cluster_model
from omlx.patches.moe_offload_compat import IN_QUANT_FORMAT, moe_offload_compatibility


class _ToyPluginFormat(QuantFormat):
    mode = "toy_v41_decline"
    codes_name = "codes"
    tensors = ("gains",)

    def layout(self, k: int, n: int, bits: int, group_size: int):
        if bits != 4 or group_size != 32 or k <= 0 or n <= 0 or k % 32:
            return None
        return {
            "codes": ((n, k // 8), mx.uint32),
            "gains": ((n, k // 32), mx.bfloat16),
        }

    def decode(self, tensors, bits: int, group_size: int) -> mx.array:
        codes = tensors["codes"]
        gains = tensors["gains"]
        n, packed_k = codes.shape[-2], codes.shape[-1]
        k = packed_k * 8
        lead = codes.shape[:-2]
        out = mx.ones((*lead, n, k), dtype=mx.float32) * 0.01
        return out * mx.repeat(gains.astype(mx.float32), 32, axis=-1)


_TOY = _ToyPluginFormat()


def _make_format_linear(n: int = 64, k: int = 64) -> FormatLinear:
    with testing.verified("deepseek_v41"):
        return FormatLinear(
            _TOY,
            4,
            32,
            k,
            {
                "codes": mx.zeros((n, k // 8), dtype=mx.uint32),
                "gains": mx.ones((n, k // 32), dtype=mx.bfloat16),
            },
        )


def _make_format_switch(e: int = 4, n: int = 64, k: int = 64) -> FormatSwitchLinear:
    with testing.verified("deepseek_v41"):
        return FormatSwitchLinear(
            _TOY,
            4,
            32,
            k,
            {
                "codes": mx.zeros((e, n, k // 8), dtype=mx.uint32),
                "gains": mx.ones((e, n, k // 32), dtype=mx.bfloat16),
            },
        )


def test_a8_readers_decline_format_layers():
    lin = _make_format_linear(64, 64)
    sw = _make_format_switch(4, 64, 64)
    x = mx.ones((1, 128, 64), dtype=mx.bfloat16)

    assert not a8._mx(lin, "mxfp8", 2)
    assert not a8._affine_gs64(lin, (4, 5, 6, 8), 2)
    assert not a8._mx(sw, "mxfp4", 3)
    assert not a8._affine_gs64(sw, (2, 3, 4), 3)

    layer = SimpleNamespace(named_modules=lambda: [("wq_a", lin), ("experts.w1", sw)])
    assert a8.tag_dense_a8(SimpleNamespace(layers=[layer]), 128) == 0

    # Even if a stale plan attribute were present on a format layer, _plan must decline.
    object.__setattr__(lin, a8._PLAN, (a8._MXFP8, 1))
    assert a8._plan(lin, x) is None
    assert a8.dense_a8(lin, x) is None
    assert a8.dense_a8_pair(lin, lin, x) is None
    shared = SimpleNamespace(w1=lin, w3=lin, w2=lin, _limit=0.0)
    assert a8.shared_expert_a8(shared, x) is None

    routed = SimpleNamespace(w1=sw, w3=sw, w2=sw, _limit=0.0)
    flat = mx.zeros((256,), dtype=mx.int32)
    order = mx.argsort(flat)
    weights = mx.ones((1, 128, 2), dtype=mx.float32)
    assert a8.routed_experts_a8(routed, x, flat, order, weights, 128) is None


def test_decode_and_engram_readers_decline_format_layers():
    lin = _make_format_linear(64, 64)
    sw = _make_format_switch(4, 64, 64)
    cfg = ModelConfig(
        dim=256,
        moe_inter_dim=64,
        n_layers=1,
        n_routed_experts=4,
        n_activated_experts=2,
    )

    assert decode_moe.projection_faces(lin, 64, 64) == (None, None)
    assert decode_moe.projection_faces(sw, 64, 64) == (None, None)
    with testing.verified("deepseek_v41"):
        mxfp_sw = FormatSwitchLinear(
            formats.get("mxfp4"),
            4,
            32,
            256,
            {
                "weight": mx.zeros((2, 64, 32), dtype=mx.uint32),
                "scales": mx.full((2, 64, 8), 127, dtype=mx.uint8),
            },
            placeholders=False,
        )
    assert decode_moe.projection_faces(mxfp_sw, 256, 64) == (None, None)
    moe = language.MoE(cfg)
    moe.experts.w1 = _make_format_switch(4, 64, 256)
    moe.experts.w3 = _make_format_switch(4, 64, 256)
    moe.experts.w2 = _make_format_switch(4, 256, 64)
    assert not decode_moe.supported(moe, mx.ones((1, 1, 256), mx.bfloat16), cfg)

    assert not decode_fused._fused_projection(lin)
    att = SimpleNamespace(wo_a=lin)
    assert decode_fused._woa_mxfp8(att) is None

    blk = language.Block(cfg, 0)
    blk.attn.wq_a = _make_format_linear(cfg.q_lora_rank, cfg.dim)
    assert not decode_fused.supported(blk, cfg)

    assert engram._project_each(lin, mx.ones((2, 64), mx.bfloat16)) is None


def test_expert_native_paths_decline_format_switch_linear():
    cfg = ModelConfig(
        dim=64,
        moe_inter_dim=64,
        n_layers=1,
        n_routed_experts=4,
        n_activated_experts=2,
    )
    expert = language.Expert(cfg, switched=True)
    expert.w1 = _make_format_switch(4, 64, 64)
    expert.w3 = _make_format_switch(4, 64, 64)
    expert.w2 = _make_format_switch(4, 64, 64)

    assert not expert.quantizes_input

    # Unsorted short path (grouped_expert guard): falls through to FormatSwitchLinear.
    x = mx.ones((1, 2, 1, 1, 64), dtype=mx.bfloat16)
    idx = mx.array([[[0, 1], [2, 3]]], dtype=mx.int32)
    weights = mx.full((1, 2, 2), 0.5, dtype=mx.float32)
    out = expert(x, idx, weights, sorted_indices=False)
    mx.eval(out)
    assert out.shape == (1, 2, 2, 1, 64)
    assert mx.all(mx.isfinite(out)).item()

    # Sorted path (native mxfp4/affine block-list guard): falls through cleanly.
    xs = mx.ones((8, 1, 64), dtype=mx.bfloat16)
    sidx = mx.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=mx.int32)
    sw = mx.full((8,), 0.5, dtype=mx.float32)
    out_s = expert(xs, sidx, sw, sorted_indices=True)
    mx.eval(out_s)
    assert out_s.shape == (8, 1, 64)
    assert mx.all(mx.isfinite(out_s)).item()


def _write_plugin_marked_v41_checkpoint(tmp_path):
    ckpt = tmp_path / "v41_plugin"
    ckpt.mkdir()
    tensors = {
        "language_model.layers.0.ffn.experts.w1.codes": mx.zeros(
            (4, 64, 8), dtype=mx.uint32
        ),
        "language_model.layers.0.ffn.experts.w1.gains": mx.ones(
            (4, 64, 2), dtype=mx.bfloat16
        ),
        "language_model.layers.0.ffn.experts.w3.codes": mx.zeros(
            (4, 64, 8), dtype=mx.uint32
        ),
        "language_model.layers.0.ffn.experts.w3.gains": mx.ones(
            (4, 64, 2), dtype=mx.bfloat16
        ),
        "language_model.layers.0.ffn.experts.w2.codes": mx.zeros(
            (4, 64, 8), dtype=mx.uint32
        ),
        "language_model.layers.0.ffn.experts.w2.gains": mx.ones(
            (4, 64, 2), dtype=mx.bfloat16
        ),
    }
    mx.save_safetensors(str(ckpt / "model.safetensors"), tensors)
    weight_map = {k: "model.safetensors" for k in tensors}
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    config = {
        "model_type": "deepseek_v41",
        "text_config": {
            "model_type": "deepseek_v41_text",
            "dim": 64,
            "moe_inter_dim": 64,
            "n_layers": 1,
            "n_routed_experts": 4,
            "n_activated_experts": 2,
            "vocab_size": 64,
            "n_heads": 2,
            "head_dim": 32,
            "q_lora_rank": 32,
            "o_groups": 2,
            "o_lora_rank": 16,
            "rope_head_dim": 8,
            "index_n_heads": 8,
            "index_head_dim": 32,
            "index_topk": 3,
            "window_size": 4,
            "engram_layer_ids": [],
            "engram_num_embeddings": [],
        },
        "omlx_quant_formats": {
            "toy_v41_decline": {"plugin": "toy-plugin", "contract": formats.CONTRACT}
        },
        "omlx_deepseek_v41": {
            "version": 1,
            "quantized_modules": {
                f"language_model.layers.0.ffn.experts.{p}": {
                    "bits": 4,
                    "group_size": 32,
                    "mode": "toy_v41_decline",
                }
                for p in ("w1", "w3", "w2")
            },
            "engram_tables": {},
            "preserve_mtp": False,
        },
    }
    (ckpt / "config.json").write_text(json.dumps(config))
    return ckpt, config, weight_map


def test_moe_offload_and_cluster_loaders_refuse_plugin_format(tmp_path):
    ckpt, raw, mapping = _write_plugin_marked_v41_checkpoint(tmp_path)
    cfg = ModelConfig.from_dict(raw)

    # ExpertOffloadPlan fails closed with FormatRefusedError on plugin-mode experts.
    with pytest.raises(FormatRefusedError):
        moe_offload.ExpertOffloadPlan(ckpt, raw, mapping, cfg, 0.5)

    # B14r: zero savings, full admission size, compatibility declined cleanly.
    assert moe_offload.estimate_expert_savings(ckpt, 0.5) == 0
    full_size = moe_offload.admission_bytes(ckpt, 0.5)
    assert full_size > 0
    assert moe_offload.admission_bytes(ckpt, 1.0) == full_size
    ok, reason = moe_offload_compatibility(ckpt)
    assert not ok
    assert reason == IN_QUANT_FORMAT

    # Cluster loaders refuse plugin checkpoints before touching shards.
    dummy_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    with pytest.raises(FormatRefusedError):
        cluster_model.load_pipeline_stage(ckpt, dummy_group)
    with pytest.raises(FormatRefusedError):
        cluster_model.load_tensor_shard(ckpt, dummy_group)

    # Loading with a8_prefill=True on a plugin-marked checkpoint fails closed.
    with pytest.raises(FormatRefusedError):
        loading.load(ckpt, a8_prefill=True)


def test_router_ties_go_to_lower_expert_id():
    cfg = ModelConfig(
        dim=256,
        moe_inter_dim=64,
        n_layers=1,
        n_routed_experts=384,
        n_activated_experts=6,
    )
    gate = language.Gate(cfg)
    # Zero weights so raw = 0 and scores are identical across all 384 experts.
    gate.weight = mx.zeros((384, 256), dtype=mx.bfloat16)
    x = mx.ones((1, 2, 256), dtype=mx.bfloat16)

    # Case 1: all 384 experts tied identically -> lowest 6 ids [0..5].
    gate.bias = mx.zeros((384,), dtype=mx.float32)
    idx, _ = gate(x, None)
    mx.eval(idx)
    expected_all = np.tile(np.arange(6, dtype=np.int32), (1, 2, 1))
    np.testing.assert_array_equal(np.asarray(idx), expected_all)

    # Case 2: two clear winners (300, 100) + a 10-way tie at cutoff (ids 5, 17, 42, 88, 123, 200, ...).
    bias = np.full((384,), -10.0, dtype=np.float32)
    bias[[300, 100]] = 5.0
    tied_ids = [5, 17, 42, 88, 123, 200, 250, 310, 350, 383]
    bias[tied_ids] = 2.0
    gate.bias = mx.array(bias)
    idx2, _ = gate(x, None)
    mx.eval(idx2)
    # Winners: 100, 300 (tie at 5.0 -> 100 before 300), then 5, 17, 42, 88 (lowest 4 of tie at 2.0).
    expected_tie = np.tile(
        np.array([100, 300, 5, 17, 42, 88], dtype=np.int32), (1, 2, 1)
    )
    np.testing.assert_array_equal(np.asarray(idx2), expected_tie)


def test_fused_decode_moe_ties_go_to_lower_expert_id():
    if mx.default_device() != mx.gpu:
        pytest.skip("fused decode MoE kernel requires GPU")

    from omlx.patches.deepseek_v41.quantization import QuantizedProjection

    cfg = ModelConfig(
        dim=256,
        moe_inter_dim=64,
        n_layers=1,
        n_routed_experts=384,
        n_activated_experts=6,
    )
    moe = language.MoE(cfg)
    moe.gate.weight = mx.zeros((384, 256), dtype=mx.bfloat16)

    for part, shape in (
        ("w1", (384, 64, 256)),
        ("w3", (384, 64, 256)),
        ("w2", (384, 256, 64)),
    ):
        w = mx.zeros(shape, dtype=mx.bfloat16)
        packed, scales = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")[:2]
        setattr(moe.experts, part, QuantizedProjection(packed, scales, 4, "mxfp4"))
    for part, shape in (("w1", (64, 256)), ("w3", (64, 256)), ("w2", (256, 64))):
        w = mx.zeros(shape, dtype=mx.bfloat16)
        packed, scales = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
        setattr(
            moe.shared_experts, part, QuantizedProjection(packed, scales, 8, "mxfp8")
        )
    mx.eval(moe.parameters())

    x = mx.ones((1, 1, 256), dtype=mx.bfloat16)
    if not decode_moe.supported(moe, x, cfg):
        pytest.skip("decode_moe not supported for synthetic MoE geometry")

    bias_cases = [
        np.zeros((384,), dtype=np.float32),
        np.full((384,), -10.0, dtype=np.float32),
    ]
    bias_cases[1][[300, 100]] = 5.0
    bias_cases[1][[5, 17, 42, 88, 123, 200, 250, 310, 350, 383]] = 2.0

    for bias in bias_cases:
        moe.gate.bias = mx.array(bias)
        gate_idx, _ = moe.gate(x, None)
        _, fused_idx, _ = decode_moe.fused_decode_moe(moe, x, cfg)
        _, fused_nb_idx, _ = decode_moe.fused_decode_moe_nb(
            moe, x.reshape(1, -1), cfg, mma=False
        )
        mx.eval(gate_idx, fused_idx, fused_nb_idx)
        ref = np.asarray(gate_idx).reshape(-1)
        got = np.asarray(fused_idx).reshape(-1)
        got_nb = np.asarray(fused_nb_idx).reshape(-1)
        np.testing.assert_array_equal(np.sort(got), np.sort(ref))
        np.testing.assert_array_equal(got, ref)
        np.testing.assert_array_equal(got_nb, ref)
