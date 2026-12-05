# SPDX-License-Identifier: Apache-2.0
"""Tests for DeepSeek V4.1 format loading, V41FormatLinear, and D2b act_quant seam."""

import json
import shutil
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from test_deepseek_v41 import write_affine_checkpoint, write_checkpoint

from omlx import formats
from omlx.custom_kernels.oqh import fast as oqh_fast
from omlx.formats import (
    FormatRefusedError,
    QuantFormat,
    kernels,
    testing,
    transforms,
    tuning,
)
from omlx.formats.affine import AffineFormat
from omlx.formats.linear import FormatSwitchLinear
from omlx.formats.mxfp import Mxfp4Format, Mxfp8Format
from omlx.formats.oqh import OqhAffineFormat, OqhFormat
from omlx.formats.tuning.schema import SortedGatherPolicy
from omlx.oqh.modules import OqhSwitchLinear
from omlx.patches import format_load, module_cache
from omlx.patches.deepseek_v41 import (
    decode_fused,
    decode_layer,
    decode_moe,
    gemv,
)
from omlx.patches.deepseek_v41 import quantization as v41_quant
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.language import Expert
from omlx.patches.deepseek_v41.loading import load
from omlx.patches.deepseek_v41.oq import quantize
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection,
    V41FormatLinear,
    V41FormatSwitchLinear,
)
from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding


class _ToyV41Format(QuantFormat):
    mode = "toy_v41"
    codes_name = "codes"
    tensors = ("gains",)
    contract = 1

    def layout(self, k, n, bits, group_size):
        if bits != 4 or group_size != 32 or k <= 0 or n <= 0 or k % 32 != 0:
            return None
        return {
            "codes": ((n, k // 2), mx.uint8),
            "gains": ((n, k // 32), mx.bfloat16),
        }

    def encode(self, w, bits=4, group_size=32):
        *stack, n, k = w.shape
        grouped = w.astype(mx.float32).reshape(*stack, n, k // group_size, group_size)
        amax = mx.maximum(mx.max(mx.abs(grouped), axis=-1), 1e-6)
        gains = (amax / 7.0).astype(mx.bfloat16)
        q = mx.clip(
            mx.round(grouped / gains.astype(mx.float32)[..., None]), -7.0, 7.0
        ).astype(mx.int32)
        u = (q + 8).astype(mx.uint8).reshape(*stack, n, k)
        codes = u[..., ::2] | (u[..., 1::2] << 4)
        return {"codes": codes, "gains": gains}

    def decode(self, tensors, bits, group_size):
        codes = tensors["codes"]
        gains = tensors["gains"].astype(mx.float32)
        lo = (codes & 0x0F).astype(mx.int32) - 8
        hi = (codes >> 4).astype(mx.int32) - 8
        unpacked = mx.stack([lo, hi], axis=-1).reshape(*codes.shape[:-1], -1)
        grouped = unpacked.astype(mx.float32).reshape(*codes.shape[:-1], -1, group_size)
        return (
            (grouped * gains[..., None])
            .reshape(*codes.shape[:-1], -1)
            .astype(mx.bfloat16)
        )


@contextmanager
def _registered(fmt: QuantFormat):
    formats.register(fmt)
    try:
        yield fmt
    finally:
        formats._FORMATS.pop(fmt.mode, None)


def _write_converted_mixed_checkpoint(tmp_path: Path, *, include_toy: bool) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    source, _ = write_checkpoint(
        tmp_path,
        vision=False,
        dim=64,
        moe_inter_dim=64,
        engram_layer_ids=(1,),
        engram_num_embeddings=(72,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
    )
    out = tmp_path / "converted"
    quantize(source, out, oq_level=4, target_bpw=32, hard_cap_bpw=32)

    config = json.loads((out / "config.json").read_text())
    index = json.loads((out / "model.safetensors.index.json").read_text())
    weight_map = dict(index["weight_map"])
    engram_files = {
        spec["weight_file"]
        for spec in config["omlx_deepseek_v41"]["engram_tables"].values()
    }
    shard_tensors = {}
    for fname in set(weight_map.values()) - engram_files:
        shard_tensors[fname] = dict(mx.load(str(out / fname)))

    qmods = config["omlx_deepseek_v41"]["quantized_modules"]
    toy = _ToyV41Format()

    # Replace specific projections with mxfp8, affine, mxfp4, and optionally toy_v41.
    def _replace(mod_name, mode, bits, group_size, quantize_input=True):
        w_key = f"{mod_name}.weight"
        fname = weight_map[w_key]
        tensors = shard_tensors[fname]
        w = tensors.pop(w_key).astype(mx.bfloat16)
        weight_map.pop(w_key)
        if mode in ("mxfp8", "mxfp4"):
            packed, scales = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
            tensors[f"{mod_name}.weight"] = packed
            tensors[f"{mod_name}.scales"] = scales
            weight_map[f"{mod_name}.weight"] = fname
            weight_map[f"{mod_name}.scales"] = fname
        elif mode == "affine":
            packed, scales, biases = mx.quantize(
                w, group_size=group_size, bits=bits, mode="affine"
            )
            tensors[f"{mod_name}.weight"] = packed
            tensors[f"{mod_name}.scales"] = scales
            tensors[f"{mod_name}.biases"] = biases
            weight_map[f"{mod_name}.weight"] = fname
            weight_map[f"{mod_name}.scales"] = fname
            weight_map[f"{mod_name}.biases"] = fname
        else:
            encoded = toy.encode(w, bits=bits, group_size=group_size)
            for t_name, arr in encoded.items():
                tensors[f"{mod_name}.{t_name}"] = arr
                weight_map[f"{mod_name}.{t_name}"] = fname
        qmods[mod_name] = {
            "bits": bits,
            "group_size": group_size,
            "mode": mode,
            "quantize_input": quantize_input,
        }

    _replace("language_model.layers.0.attn.wq_a", "mxfp8", 8, 32, quantize_input=True)
    _replace("language_model.layers.0.attn.wkv", "affine", 4, 64, quantize_input=True)
    _replace(
        "language_model.layers.0.ffn.shared_experts.w1",
        "mxfp8",
        8,
        32,
        quantize_input=False,
    )
    _replace(
        "language_model.layers.0.ffn.experts.w1",
        "toy_v41" if include_toy else "mxfp4",
        4,
        32,
        quantize_input=True,
    )
    _replace(
        "language_model.layers.0.ffn.experts.w3",
        "mxfp4",
        4,
        32,
        quantize_input=True,
    )
    _replace(
        "language_model.layers.0.ffn.experts.w2",
        "toy_v41" if include_toy else "mxfp4",
        4,
        32,
        quantize_input=True,
    )
    if include_toy:
        _replace(
            "language_model.layers.1.attn.wq_a",
            "toy_v41",
            4,
            32,
            quantize_input=True,
        )
        config["omlx_quant_formats"] = {
            "toy_v41": {"plugin": "omlx-toy-v41", "contract": 1, "record": {}}
        }

    for fname, tensors in shard_tensors.items():
        mx.eval(list(tensors.values()))
        mx.save_safetensors(str(out / fname), tensors)
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    (out / "config.json").write_text(json.dumps(config))
    return out


def test_v41_loader_builds_format_layers_for_mxfp_affine_and_toy_plugin(
    tmp_path, monkeypatch
):
    assert "deepseek_v41" in format_load.PORTED

    ckpt = _write_converted_mixed_checkpoint(tmp_path, include_toy=True)
    stock_ckpt = _write_converted_mixed_checkpoint(
        tmp_path / "stock", include_toy=False
    )

    # Stock checkpoint with PORTED enabled matches legacy QuantizedProjection within D4.
    with monkeypatch.context() as unported:
        unported.setattr(
            format_load, "PORTED", format_load.PORTED - frozenset({"deepseek_v41"})
        )
        stock_ref, _ = load(stock_ckpt, engram_ssd_offload=True)
    try:
        tokens = mx.array([[3, 4, 5, 6]])
        ref_logits = stock_ref(tokens).astype(mx.float32)
        mx.eval(ref_logits)
    finally:
        stock_ref.close()

    ported_stock, _ = load(stock_ckpt, engram_ssd_offload=True)
    try:
        assert isinstance(
            ported_stock.language_model.layers[0].attn.wq_a, V41FormatLinear
        )
        assert isinstance(
            ported_stock.language_model.layers[0].attn.wkv, V41FormatLinear
        )
        assert isinstance(
            ported_stock.language_model.layers[0].ffn.experts.w1, V41FormatSwitchLinear
        )
        assert isinstance(
            ported_stock.language_model.layers[1].engram.embed, DiskEngramEmbedding
        )
        for _, module in ported_stock.named_modules():
            assert not isinstance(module, QuantizedProjection)
        ported_logits = ported_stock(tokens).astype(mx.float32)
        mx.eval(ported_logits)
        rel_l2 = float(
            mx.linalg.norm(ported_logits - ref_logits)
            / mx.maximum(mx.linalg.norm(ref_logits), 1e-6)
        )
        assert rel_l2 < 5e-2
    finally:
        ported_stock.close()

    with _registered(_ToyV41Format()), testing.verified("deepseek_v41"):
        model, _ = load(ckpt, engram_ssd_offload=True)
        try:
            wq_a_mxfp8 = model.language_model.layers[0].attn.wq_a
            wkv_affine = model.language_model.layers[0].attn.wkv
            w1_no_aq = model.language_model.layers[0].ffn.shared_experts.w1
            w1_toy_switch = model.language_model.layers[0].ffn.experts.w1
            w3_mxfp4_switch = model.language_model.layers[0].ffn.experts.w3
            wq_a_toy = model.language_model.layers[1].attn.wq_a

            assert isinstance(wq_a_mxfp8, V41FormatLinear)
            assert wq_a_mxfp8.mode == "mxfp8" and wq_a_mxfp8.quantize_input is True
            assert isinstance(wkv_affine, V41FormatLinear)
            assert wkv_affine.mode == "affine" and wkv_affine.quantize_input is True
            assert isinstance(w1_no_aq, V41FormatLinear)
            assert w1_no_aq.quantize_input is False
            assert isinstance(w1_toy_switch, V41FormatSwitchLinear)
            assert (
                w1_toy_switch.mode == "toy_v41" and w1_toy_switch.quantize_input is True
            )
            assert isinstance(w3_mxfp4_switch, V41FormatSwitchLinear)
            assert w3_mxfp4_switch.mode == "mxfp4"
            assert isinstance(wq_a_toy, V41FormatLinear)
            assert wq_a_toy.mode == "toy_v41" and wq_a_toy.quantize_input is True
            assert isinstance(
                model.language_model.layers[1].engram.embed, DiskEngramEmbedding
            )
            for _, module in model.named_modules():
                assert not isinstance(module, QuantizedProjection)

            # D2b census: quantize_activation runs on every quantize_input=True
            # projection regardless of weight format, and NOT when quantize_input=False
            # or when project_quantized() is called directly.
            calls = []
            real_qa = v41_quant.quantize_activation

            def spy_qa(x, *args, **kwargs):
                calls.append(tuple(x.shape))
                return real_qa(x, *args, **kwargs)

            monkeypatch.setattr(v41_quant, "quantize_activation", spy_qa)

            x2 = mx.ones((2, 64), mx.bfloat16)
            x3 = mx.ones((2, 1, 64), mx.bfloat16)
            idx = mx.array([0, 1], mx.uint32)

            for layer in (wq_a_mxfp8, wkv_affine, wq_a_toy):
                calls.clear()
                y = layer(x2)
                mx.eval(y)
                assert len(calls) == 1, f"act_quant missed on {layer.mode}"
                calls.clear()
                y_pre = layer.project_quantized(real_qa(x2))
                mx.eval(y_pre)
                assert calls == []
                np.testing.assert_allclose(
                    y.astype(mx.float32), y_pre.astype(mx.float32), atol=1e-5
                )

            calls.clear()
            mx.eval(w1_no_aq(x2))
            assert calls == []

            for layer in (w1_toy_switch, w3_mxfp4_switch):
                calls.clear()
                y = layer(x3, idx)
                mx.eval(y)
                assert len(calls) == 1, f"act_quant missed on switch {layer.mode}"
                calls.clear()
                y_pre = layer.project_quantized(real_qa(x3), idx)
                mx.eval(y_pre)
                assert calls == []
                np.testing.assert_allclose(
                    y.astype(mx.float32), y_pre.astype(mx.float32), atol=1e-5
                )

            # End-to-end forward pass succeeds with finite logits.
            logits = model(tokens).astype(mx.float32)
            mx.eval(logits)
            assert mx.all(mx.isfinite(logits)).item()
        finally:
            model.close()


def test_v41_loader_without_ported_keeps_stock_quantized_projection(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        format_load, "PORTED", format_load.PORTED - frozenset({"deepseek_v41"})
    )
    assert "deepseek_v41" not in format_load.PORTED
    stock_ckpt = _write_converted_mixed_checkpoint(tmp_path, include_toy=False)
    model, _ = load(stock_ckpt, engram_ssd_offload=True)
    try:
        assert isinstance(model.language_model.layers[0].attn.wq_a, QuantizedProjection)
        assert isinstance(
            model.language_model.layers[0].ffn.experts.w1, QuantizedProjection
        )
        assert not isinstance(model.language_model.layers[0].attn.wq_a, V41FormatLinear)
    finally:
        model.close()


def test_v41_loader_refuses_missing_plugin_and_bad_shapes(tmp_path):
    ckpt = _write_converted_mixed_checkpoint(tmp_path, include_toy=True)

    # 1. Missing plugin refuses with plugin name from omlx_quant_formats.
    with (
        testing.verified("deepseek_v41"),
        pytest.raises(FormatRefusedError, match="omlx-toy-v41"),
    ):
        load(ckpt, engram_ssd_offload=True)

    # 2. Non-MLX mode declared ONLY in omlx_deepseek_v41.quantized_modules is caught.
    implicit_only = tmp_path / "implicit"
    shutil.copytree(ckpt, implicit_only)
    cfg = json.loads((implicit_only / "config.json").read_text())
    cfg.pop("omlx_quant_formats", None)
    (implicit_only / "config.json").write_text(json.dumps(cfg))
    assert format_load._format_mode(cfg) == "toy_v41"
    with pytest.raises(FormatRefusedError):
        load(implicit_only, engram_ssd_offload=True)

    # 3. a8_prefill=True fails closed on plugin format even when verified.
    with (
        _registered(_ToyV41Format()),
        testing.verified("deepseek_v41"),
        pytest.raises(FormatRefusedError, match="A8 prefill"),
    ):
        load(ckpt, engram_ssd_offload=True, a8_prefill=True)

    # 4. Wrong tensor shape raises ValueError.
    bad_shape = tmp_path / "bad_shape"
    shutil.copytree(ckpt, bad_shape)
    index = json.loads((bad_shape / "model.safetensors.index.json").read_text())
    target_key = "language_model.layers.1.attn.wq_a.gains"
    fname = index["weight_map"][target_key]
    tensors = dict(mx.load(str(bad_shape / fname)))
    tensors[target_key] = mx.zeros((1, 1), mx.bfloat16)
    mx.eval(list(tensors.values()))
    mx.save_safetensors(str(bad_shape / fname), tensors)
    with (
        _registered(_ToyV41Format()),
        testing.verified("deepseek_v41"),
        pytest.raises(ValueError, match="shape"),
    ):
        load(bad_shape, engram_ssd_offload=True)

    # 5. Missing side tensor raises ValueError.
    missing_side = tmp_path / "missing_side"
    shutil.copytree(ckpt, missing_side)
    index = json.loads((missing_side / "model.safetensors.index.json").read_text())
    fname = index["weight_map"].pop(target_key)
    tensors = dict(mx.load(str(missing_side / fname)))
    tensors.pop(target_key)
    mx.eval(list(tensors.values()))
    mx.save_safetensors(str(missing_side / fname), tensors)
    (missing_side / "model.safetensors.index.json").write_text(json.dumps(index))
    with (
        _registered(_ToyV41Format()),
        testing.verified("deepseek_v41"),
        pytest.raises(ValueError, match="one shard|missing"),
    ):
        load(missing_side, engram_ssd_offload=True)


def test_attention_input_projections_quantizes_v41_format_linear_once(monkeypatch):
    from omlx.patches.deepseek_v41 import language
    from omlx.patches.deepseek_v41.config import ModelConfig

    cfg = ModelConfig(
        dim=64,
        moe_inter_dim=64,
        n_layers=1,
        n_heads=2,
        head_dim=32,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=16,
        rope_head_dim=8,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=3,
        n_routed_experts=4,
        n_activated_experts=2,
        window_size=4,
        engram_layer_ids=(),
        engram_num_embeddings=(),
    )
    toy = _ToyV41Format()
    with _registered(toy), testing.verified("deepseek_v41"):
        att = language.Attention(cfg, 0)
        att.wq_a = V41FormatLinear(
            toy,
            4,
            32,
            64,
            toy.encode(mx.ones((32, 64), mx.bfloat16)),
            quantize_input=True,
        )
        att.wkv = V41FormatLinear(
            toy,
            4,
            32,
            64,
            toy.encode(mx.ones((32, 64), mx.bfloat16)),
            quantize_input=True,
        )
        x = mx.ones((1, 2, 64), mx.bfloat16)

        calls = []
        real_qa = v41_quant.quantize_activation

        def spy_qa(arr, *args, **kwargs):
            calls.append(tuple(arr.shape))
            return real_qa(arr, *args, **kwargs)

        monkeypatch.setattr(v41_quant, "quantize_activation", spy_qa)
        monkeypatch.setattr(language, "quantize_activation", spy_qa)

        q, kv = att._input_projections(x)
        mx.eval(q, kv)
        assert len(calls) == 1
        np.testing.assert_allclose(
            q.astype(mx.float32), att.wq_a(x).astype(mx.float32), atol=1e-5
        )
        np.testing.assert_allclose(
            kv.astype(mx.float32), att.wkv(x).astype(mx.float32), atol=1e-5
        )


def test_mtp_warm_uses_topk_fallback(tmp_path, monkeypatch):
    from test_deepseek_v41 import write_affine_checkpoint

    from omlx.patches.deepseek_v41 import loading

    def _collect_per_rows(subdir, dspark_topk):
        root = tmp_path / subdir
        root.mkdir()
        ckpt, _ = write_affine_checkpoint(
            root,
            vision=False,
            preserve_mtp=True,
            n_mtp_layers=1,
            dspark_block_size=3,
            dspark_noise_token_id=2,
            dspark_target_layer_ids=(0, 1, 2),
            n_activated_experts=2,
            dspark_n_routed_experts=4,
            dspark_n_activated_experts=dspark_topk,
            dspark_markov_rank=32,
        )
        seen = {}
        real_build = loading._build_format_layer

        def spy_build(name, *args, per_rows=(1,), **kwargs):
            seen[name] = per_rows
            return real_build(name, *args, per_rows=per_rows, **kwargs)

        monkeypatch.setattr(loading, "_build_format_layer", spy_build)
        model, _ = load(ckpt, engram_ssd_offload=True, preserve_mtp=True)
        model.close()
        return seen

    fallback = _collect_per_rows("fallback", 0)
    draft_w1 = [k for k in fallback if ".mtp." in k and k.endswith(".w1")]
    assert draft_w1
    assert all(fallback[k] == (1, 2) for k in draft_w1)

    explicit = _collect_per_rows("explicit", 1)
    draft_w1_ex = [k for k in explicit if ".mtp." in k and k.endswith(".w1")]
    backbone_w1_ex = [
        k
        for k in explicit
        if ".mtp." not in k and ".experts." in k and k.endswith(".w1")
    ]
    assert draft_w1_ex and backbone_w1_ex
    assert all(explicit[k] == (1,) for k in draft_w1_ex)
    assert all(explicit[k] == (1, 2) for k in backbone_w1_ex)


def test_v41_quant_format_ignores_moe_offload_and_loads_resident(tmp_path):
    builtin_ckpt = _write_converted_mixed_checkpoint(
        tmp_path / "builtin", include_toy=False
    )
    cfg = json.loads((builtin_ckpt / "config.json").read_text())
    cfg["omlx_quant_formats"] = {"mxfp4": {"contract": 1, "record": {}}}
    (builtin_ckpt / "config.json").write_text(json.dumps(cfg))
    model, _ = load(
        builtin_ckpt,
        engram_ssd_offload=True,
        moe_expert_offload_resident_fraction=0.5,
    )
    try:
        assert getattr(model, "_moe_offload_plan", None) is None
        assert isinstance(
            model.language_model.layers[0].ffn.experts.w1, V41FormatSwitchLinear
        )
    finally:
        model.close()

    plugin_ckpt = _write_converted_mixed_checkpoint(
        tmp_path / "plugin", include_toy=True
    )
    with _registered(_ToyV41Format()), testing.verified("deepseek_v41"):
        model, _ = load(
            plugin_ckpt,
            engram_ssd_offload=True,
            moe_expert_offload_resident_fraction=0.5,
        )
        try:
            assert getattr(model, "_moe_offload_plan", None) is None
            assert isinstance(
                model.language_model.layers[0].ffn.experts.w1, V41FormatSwitchLinear
            )
        finally:
            model.close()

    mtp_root = tmp_path / "mtp"
    mtp_root.mkdir()
    mtp_ckpt, _ = write_affine_checkpoint(
        mtp_root,
        vision=False,
        preserve_mtp=True,
        n_mtp_layers=1,
        dspark_block_size=3,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(0, 1, 2),
        n_activated_experts=2,
        dspark_n_routed_experts=4,
        dspark_n_activated_experts=2,
        dspark_markov_rank=32,
    )
    mtp_cfg = json.loads((mtp_ckpt / "config.json").read_text())
    mtp_cfg["omlx_quant_formats"] = {"affine": {"contract": 1, "record": {}}}
    (mtp_ckpt / "config.json").write_text(json.dumps(mtp_cfg))
    model, _ = load(
        mtp_ckpt,
        engram_ssd_offload=True,
        preserve_mtp=True,
        moe_expert_offload_resident_fraction=0.5,
    )
    try:
        assert getattr(model, "_moe_offload_plan", None) is None
        assert model.config.preserve_mtp is True
        assert isinstance(
            model.language_model.layers[0].ffn.experts.w1, V41FormatSwitchLinear
        )
    finally:
        model.close()


def test_deepseek_v41_load_refuses_non_dict_config(tmp_path):
    (tmp_path / "config.json").write_text('[{"omlx_quant_formats": {"toy": {}}}]')
    with pytest.raises(FormatRefusedError):
        load(tmp_path)

    (tmp_path / "config.json").write_text("[]")
    with pytest.raises(ValueError, match="must be a JSON object"):
        load(tmp_path)


@pytest.fixture(scope="module")
def tiny_v41_oq3h_checkpoint(tmp_path_factory):
    from omlx import oq

    root = tmp_path_factory.mktemp("v41_oq3h")
    source, _ = write_checkpoint(root, vision=False, dim=256, moe_inter_dim=256)
    # Match real V4.1 checkpoints: BF16 activations (keep FP32-only norms/gates/hc).
    fp32_markers = ("hc_", "attn_sink", "gate.bias", "compressor.")
    src_path = source / "model.safetensors"
    src_weights = dict(mx.load(str(src_path)))
    for key, arr in list(src_weights.items()):
        if arr.dtype == mx.float32 and not any(m in key for m in fp32_markers):
            src_weights[key] = arr.astype(mx.bfloat16)
    mx.eval(list(src_weights.values()))
    mx.save_safetensors(str(src_path), src_weights)

    tokens = mx.array([[3, 4, 5, 6, 7, 8, 9, 10], [9, 8, 7, 6, 5, 4, 3, 11]])
    mp = pytest.MonkeyPatch()
    mp.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    out = root / "oq3h"
    try:
        quantize(
            source,
            out,
            oq_level=3,
            enhanced=True,
            hadamard=True,
            target_bpw=32,
            hard_cap_bpw=32,
            imatrix_num_samples=2,
            imatrix_seq_length=8,
            sensitivity_map_override={i: 1.0 for i in range(5)},
        )
    finally:
        mp.undo()
    return source, out


def test_v41_oq3h_loads_routed_experts_as_format_switch_linear_no_act_quant(
    tiny_v41_oq3h_checkpoint, tmp_path, monkeypatch
):
    from omlx.formats import transforms
    from omlx.formats.linear import FormatSwitchLinear
    from omlx.oqh.modules import OqhSwitchLinear
    from omlx.patches.deepseek_v41 import activation as v41_act
    from omlx.patches.deepseek_v41 import language

    _, src_out = tiny_v41_oq3h_checkpoint
    # Set quantize_input=True on trunk/shared quantized_modules (as real FP8-source
    # V4.1 checkpoints store) while routed experts come from omlx_oqh.
    out = tmp_path / "oq3h_qi"
    shutil.copytree(src_out, out)
    cfg = json.loads((out / "config.json").read_text())
    for spec in cfg["omlx_deepseek_v41"]["quantized_modules"].values():
        spec["quantize_input"] = True
    (out / "config.json").write_text(json.dumps(cfg))

    model, _ = load(out, engram_ssd_offload=True)
    try:
        lm = model.language_model
        routed_count = 0
        for layer in lm.layers:
            assert layer.ffn.experts.quantizes_input is False
            assert layer.ffn.shared_experts.quantizes_input is True
            for attr, expected_block in (("w1", 256), ("w3", 256), ("w2", 128)):
                proj = getattr(layer.ffn.experts, attr)
                assert isinstance(proj, FormatSwitchLinear)
                assert not isinstance(proj, V41FormatSwitchLinear)
                assert not isinstance(proj, OqhSwitchLinear)
                assert proj.mode == "oqh"
                assert proj.bits in (2, 3, 4, 5, 6, 8)
                assert proj.group_size == 0
                assert proj.fmt.block == expected_block
                assert not hasattr(proj, "quantize_input")
                bound = formats.input_transform(proj)
                assert bound is not None
                tx, tx_tensors = bound
                assert isinstance(tx, transforms.InputTransform)
                assert tx.kind == "signed_wht"
                assert tx.version == transforms.TRANSFORM_VERSION
                assert tx.block == expected_block
                assert tx.tensors == ("oqh_signs",)
                assert len(tx_tensors) == 1 and tx_tensors[0] is proj["oqh_signs"]
                assert tx.inverse_weight is not None
                routed_count += 1
        assert routed_count == 15

        for _, module in model.named_modules():
            assert not isinstance(module, QuantizedProjection)
            assert not isinstance(module, OqhSwitchLinear)
            if isinstance(module, V41FormatLinear):
                assert module.quantize_input is True

        # Spy act_quant: direct routed experts(x, idx, weights) uses 0 act_quant calls,
        # while ffn(x, None) runs quantize_activation for shared_experts only.
        qa_calls = []
        swiglu_calls = []
        real_qa = v41_quant.quantize_activation
        real_swiglu = v41_act.quantize_swiglu_activation

        def spy_qa(arr, *args, **kwargs):
            qa_calls.append(tuple(arr.shape))
            return real_qa(arr, *args, **kwargs)

        def spy_swiglu(gate, up, *args, **kwargs):
            swiglu_calls.append(tuple(gate.shape))
            return real_swiglu(gate, up, *args, **kwargs)

        monkeypatch.setattr(v41_quant, "quantize_activation", spy_qa)
        monkeypatch.setattr(v41_act, "quantize_swiglu_activation", spy_swiglu)
        monkeypatch.setattr(language, "quantize_activation", spy_qa)
        monkeypatch.setattr(language, "quantize_swiglu_activation", spy_swiglu)

        ffn = lm.layers[0].ffn
        x_exp = mx.random.normal((1, 4, 1, 1, 256)).astype(mx.bfloat16)
        idx = mx.array([[[0, 1], [2, 3], [1, 2], [3, 0]]], dtype=mx.uint32)
        weights = mx.full((1, 4, 2), 0.5, dtype=mx.bfloat16)
        out_exp = ffn.experts(x_exp, idx, weights)
        mx.eval(out_exp)
        assert mx.all(mx.isfinite(out_exp)).item()
        assert qa_calls == []
        assert swiglu_calls == []

        qa_calls.clear()
        swiglu_calls.clear()
        x_ffn = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
        out_ffn = ffn(x_ffn, None)
        mx.eval(out_ffn)
        assert mx.all(mx.isfinite(out_ffn)).item()
        assert len(qa_calls) == 1
        assert len(swiglu_calls) == 1

        # Confirm rotation is actually applied on experts.w1 (matches plain basis, not rotated).
        w1 = ffn.experts.w1
        tx, tx_tensors = formats.input_transform(w1)
        x_tok = mx.random.normal((4, 1, 256)).astype(mx.bfloat16)
        sel = mx.array([0, 1, 2, 3], dtype=mx.uint32)
        got = w1(x_tok, sel).astype(mx.float32)
        w_rot = w1._decoded().astype(mx.float32)
        w_plain = transforms.inverse_weight(w_rot, tx, tx_tensors).astype(mx.float32)
        want_plain = mx.matmul(
            x_tok.astype(mx.float32), mx.swapaxes(w_plain[sel], -1, -2)
        )
        want_rot = mx.matmul(x_tok.astype(mx.float32), mx.swapaxes(w_rot[sel], -1, -2))
        mx.eval(got, want_plain, want_rot)
        rel_plain = float(
            mx.linalg.norm(got - want_plain)
            / mx.maximum(mx.linalg.norm(want_plain), 1e-6)
        )
        rel_rot = float(
            mx.linalg.norm(got - want_rot) / mx.maximum(mx.linalg.norm(want_rot), 1e-6)
        )
        assert rel_plain < 1e-2
        assert rel_rot > 0.1
    finally:
        model.close()


def test_v41_oq3h_zero_decode_and_zero_lazy_compiles_after_load(
    tiny_v41_oq3h_checkpoint, tmp_path, monkeypatch
):
    from omlx.formats import kernels
    from omlx.formats.affine import AffineFormat
    from omlx.formats.linear import FormatSwitchLinear
    from omlx.formats.mxfp import Mxfp4Format, Mxfp8Format
    from omlx.formats.oqh import OqhFormat

    _, src_out = tiny_v41_oq3h_checkpoint
    # Real V4.1 checkpoints keep compressor projections dense (Compressor runs FP32).
    out = tmp_path / "oq3h_warm"
    shutil.copytree(src_out, out)
    cfg_path = out / "config.json"
    idx_path = out / "model.safetensors.index.json"
    cfg = json.loads(cfg_path.read_text())
    index = json.loads(idx_path.read_text())
    wmap = index["weight_map"]
    qmods = cfg["omlx_deepseek_v41"]["quantized_modules"]
    comp_mods = [m for m in list(qmods) if ".compressor." in m]
    shards = {}
    if comp_mods:
        for m in comp_mods:
            spec = qmods.pop(m)
            fname = wmap[f"{m}.weight"]
            if fname not in shards:
                shards[fname] = dict(mx.load(str(out / fname)))
            st = shards[fname]
            w = mx.dequantize(
                st[f"{m}.weight"],
                st.pop(f"{m}.scales"),
                st.pop(f"{m}.biases", None),
                group_size=spec.get("group_size", 32),
                bits=spec["bits"],
                mode=spec["mode"],
            ).astype(mx.float32)
            st[f"{m}.weight"] = w
            wmap.pop(f"{m}.scales", None)
            wmap.pop(f"{m}.biases", None)
    # Give layer 0 w3 a distinct bit-width unused by any w1 so w3 warming
    # per_rows=(1, topk) is exercised independently of w1.
    oqh_tensors = cfg["omlx_oqh"]["tensors"]
    w1_bits = {
        spec["bits"] for name, spec in oqh_tensors.items() if name.endswith(".w1")
    }
    alt_bits = next(b for b in (2, 3, 4, 5) if b not in w1_bits)
    w3_name = "language_model.layers.0.ffn.experts.w3"
    w3_key = f"{w3_name}.weight"
    w3_fname = wmap[w3_key]
    if w3_fname not in shards:
        shards[w3_fname] = dict(mx.load(str(out / w3_fname)))
    w3_old = shards[w3_fname][w3_key]
    shards[w3_fname][w3_key] = mx.zeros(
        (w3_old.shape[0], w3_old.shape[1], 256 * alt_bits // 32), mx.uint32
    )
    oqh_tensors[w3_name]["bits"] = alt_bits
    for fname, st in shards.items():
        mx.eval(list(st.values()))
        mx.save_safetensors(str(out / fname), st)
    cfg_path.write_text(json.dumps(cfg))
    idx_path.write_text(json.dumps(index))

    monkeypatch.setattr(kernels, "_PROOFS", {})
    monkeypatch.setattr(kernels, "_RAW_KERNELS", {})

    model, _ = load(out, engram_ssd_offload=True)
    try:
        lm = model.language_model
        assert all(
            isinstance(getattr(layer.ffn.experts, a), FormatSwitchLinear)
            for layer in lm.layers
            for a in ("w1", "w2", "w3")
        )
        for cls in (OqhFormat, AffineFormat, Mxfp8Format, Mxfp4Format):
            monkeypatch.setattr(
                cls,
                "decode",
                lambda *a, **kw: pytest.fail("format.decode() called after load"),
            )

        lazy_format_compiles = []
        real_metal_kernel = mx.fast.metal_kernel
        format_prefixes = (
            "omlx_format_",
            "omlx_steel_",
            "omlx_nax_",
            "omlx_gather_",
            "omlx_dense_",
            "omlx_gqmm_",
            "omlx_verify_",
            "v41_faces_",
            "v41_decode_gemv_fp8",
            "v41_decode_wqb_rope",
            "v41_decode_woa",
            "v41_gemv_each_",
        )

        def spy_metal_kernel(*args, **kwargs):
            name = kwargs.get("name") if "name" in kwargs else (args[0] if args else "")
            if str(name).startswith(format_prefixes):
                lazy_format_compiles.append(str(name))
            return real_metal_kernel(*args, **kwargs)

        monkeypatch.setattr(mx.fast, "metal_kernel", spy_metal_kernel)
        proofs_after_load = kernels.proof_count()

        # (a) Short prefill (T=8)
        cache = lm.make_cache()
        logits_short = lm(mx.array([[3, 4, 5, 6, 7, 8, 9, 10]]), cache=cache)
        mx.eval(logits_short)
        assert mx.all(mx.isfinite(logits_short)).item()

        # (b) Long sorted prefill (T=64 -> sorted_indices=True -> OqhFormat.tile())
        long_cache = lm.make_cache()
        logits_long = lm(mx.array([[3 + i % 60 for i in range(64)]]), cache=long_cache)
        mx.eval(logits_long)
        assert mx.all(mx.isfinite(logits_long)).item()

        # (c) Single-token decode (T=1, B=1)
        logits_dec1 = lm(mx.array([[11]]), cache=cache)
        mx.eval(logits_dec1)
        assert mx.all(mx.isfinite(logits_dec1)).item()

        # (d) Batched decode (T=1, B=2)
        batch_cache = lm.make_cache()
        logits_b2_pre = lm(mx.array([[3, 4, 5, 6], [7, 8, 9, 10]]), cache=batch_cache)
        mx.eval(logits_b2_pre)
        logits_b2 = lm(mx.array([[11], [12]]), cache=batch_cache)
        mx.eval(logits_b2)
        assert mx.all(mx.isfinite(logits_b2)).item()

        assert kernels.proof_count() == proofs_after_load
        assert lazy_format_compiles == []
    finally:
        model.close()


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("wrong_version", "oQh format version"),
        ("non_dict_oqh_block", "oQh format version"),
        ("missing_native", "native kernels"),
        ("empty_tensors_map", "Empty or invalid omlx_oqh"),
        ("non_dict_tensors_map", "Empty or invalid omlx_oqh"),
        ("overlap_quantized_modules", "overlap"),
        ("missing_signs_in_shard", "one shard"),
        ("split_across_shards", "one shard"),
        ("extra_sibling_tensor", "Unexpected oQh"),
        ("duplicate_across_shards", "Duplicate oQh module across shards"),
        ("corrupt_signs_ndim", "oqh_signs"),
        ("corrupt_weight_dtype", "weight"),
        ("corrupt_rscale_shape", "rscale"),
        ("config_drift_bits", "mismatch"),
        ("config_drift_block", "mismatch"),
        ("config_group_size", "Invalid oQh config"),
        ("missing_all_tensors", "Incomplete"),
        ("unloaded_oqh_entry", "Incomplete"),
    ],
)
def test_v41_oq3h_corrupt_and_missing_tensors_fail_closed(
    tiny_v41_oq3h_checkpoint, tmp_path, monkeypatch, case, match
):
    from omlx.custom_kernels.oqh import fast as oqh_fast

    _, src_out = tiny_v41_oq3h_checkpoint
    ckpt = tmp_path / case
    shutil.copytree(src_out, ckpt)
    cfg_path = ckpt / "config.json"
    idx_path = ckpt / "model.safetensors.index.json"
    cfg = json.loads(cfg_path.read_text())
    index = json.loads(idx_path.read_text())
    weight_map = index["weight_map"]
    target = "language_model.layers.0.ffn.experts.w1"

    def _edit_shard(fname, fn):
        tensors = dict(mx.load(str(ckpt / fname)))
        fn(tensors)
        mx.eval(list(tensors.values()))
        mx.save_safetensors(str(ckpt / fname), tensors)

    if case == "wrong_version":
        cfg["omlx_oqh"]["version"] = 99
        cfg_path.write_text(json.dumps(cfg))
    elif case == "non_dict_oqh_block":
        cfg["omlx_oqh"] = "invalid"
        cfg_path.write_text(json.dumps(cfg))
    elif case == "missing_native":
        monkeypatch.setattr(oqh_fast, "has_native", lambda: False)
    elif case == "empty_tensors_map":
        cfg["omlx_oqh"]["tensors"] = {}
        cfg_path.write_text(json.dumps(cfg))
    elif case == "non_dict_tensors_map":
        cfg["omlx_oqh"]["tensors"] = ["bad"]
        cfg_path.write_text(json.dumps(cfg))
    elif case == "overlap_quantized_modules":
        cfg["omlx_deepseek_v41"]["quantized_modules"][target] = {
            "bits": 4,
            "group_size": 32,
            "mode": "mxfp4",
        }
        cfg_path.write_text(json.dumps(cfg))
    elif case == "missing_signs_in_shard":
        key = f"{target}.oqh_signs"
        fname = weight_map.pop(key)
        _edit_shard(fname, lambda t: t.pop(key))
        idx_path.write_text(json.dumps(index))
    elif case == "split_across_shards":
        key = f"{target}.oqh_signs"
        fname = weight_map[key]
        moved = {}

        def _pop_sign(t):
            moved[key] = t.pop(key)

        _edit_shard(fname, _pop_sign)
        split_file = "model-split-signs.safetensors"
        mx.save_safetensors(str(ckpt / split_file), moved)
        weight_map[key] = split_file
        idx_path.write_text(json.dumps(index))
    elif case == "extra_sibling_tensor":
        fname = weight_map[f"{target}.weight"]
        extra_key = f"{target}.scales"
        _edit_shard(
            fname,
            lambda t: t.__setitem__(extra_key, mx.ones((4, 256, 8), mx.bfloat16)),
        )
        weight_map[extra_key] = fname
        idx_path.write_text(json.dumps(index))
    elif case == "duplicate_across_shards":
        dup_file = "model-dup.safetensors"
        extra_key = f"{target}.extra"
        mx.save_safetensors(
            str(ckpt / dup_file),
            {extra_key: mx.zeros((1,), mx.bfloat16)},
        )
        weight_map[extra_key] = dup_file
        idx_path.write_text(json.dumps(index))
    elif case == "corrupt_signs_ndim":
        key = f"{target}.oqh_signs"
        fname = weight_map[key]
        _edit_shard(fname, lambda t: t.__setitem__(key, t[key].reshape(-1)))
    elif case == "corrupt_weight_dtype":
        key = f"{target}.weight"
        fname = weight_map[key]
        _edit_shard(fname, lambda t: t.__setitem__(key, t[key].astype(mx.int32)))
    elif case == "corrupt_rscale_shape":
        key = f"{target}.rscale"
        fname = weight_map[key]
        _edit_shard(fname, lambda t: t.__setitem__(key, mx.ones((4, 255), mx.bfloat16)))
    elif case == "config_drift_bits":
        cur_bits = cfg["omlx_oqh"]["tensors"][target]["bits"]
        cfg["omlx_oqh"]["tensors"][target]["bits"] = 4 if cur_bits != 4 else 3
        cfg_path.write_text(json.dumps(cfg))
    elif case == "config_drift_block":
        cfg["omlx_oqh"]["tensors"][target]["block"] = 128
        cfg_path.write_text(json.dumps(cfg))
    elif case == "config_group_size":
        cfg["omlx_oqh"]["tensors"][target]["group_size"] = 128
        cfg_path.write_text(json.dumps(cfg))
    elif case == "missing_all_tensors":
        by_file = {}
        for suffix in ("weight", "rscale", "oqh_signs"):
            key = f"{target}.{suffix}"
            by_file.setdefault(weight_map.pop(key), []).append(key)
        for fname, keys in by_file.items():
            _edit_shard(fname, lambda t, ks=keys: [t.pop(k) for k in ks])
        idx_path.write_text(json.dumps(index))
    elif case == "unloaded_oqh_entry":
        cfg["omlx_oqh"]["tensors"]["language_model.layers.0.ffn.experts.missing"] = {
            "bits": 3,
            "block": 256,
        }
        cfg_path.write_text(json.dumps(cfg))

    with pytest.raises(ValueError, match=match):
        load(ckpt, engram_ssd_offload=True)


def test_v41_oq3h_refuses_moe_expert_offload(tiny_v41_oq3h_checkpoint):
    _, out = tiny_v41_oq3h_checkpoint
    with pytest.raises(FormatRefusedError, match="oQh"):
        load(
            out,
            engram_ssd_offload=True,
            moe_expert_offload_resident_fraction=0.5,
        )


def test_v41_oq3h_plugin_guard_stays_closed(tiny_v41_oq3h_checkpoint, tmp_path):
    from omlx import oq

    source, out = tiny_v41_oq3h_checkpoint
    assert "deepseek_v41" not in oq._QUANT_FORMAT_VERIFIED
    assert "deepseek_v41_text" not in oq._QUANT_FORMAT_VERIFIED
    assert "deepseek_v41" not in {fam for fam, _ in format_load.PLUGIN_ALLOWLIST}

    with _registered(_ToyV41Format()), pytest.raises(FormatRefusedError):
        oq.quantize_oq_streaming(
            str(source),
            str(tmp_path / "plugin_out"),
            3,
            enhanced=True,
            quant_format="toy_v41",
        )

    plugin_oqh = tmp_path / "plugin_oqh"
    shutil.copytree(out, plugin_oqh)
    cfg = json.loads((plugin_oqh / "config.json").read_text())
    cfg["omlx_quant_formats"] = {"dummy_plugin": {"contract": 1, "record": {}}}
    (plugin_oqh / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(FormatRefusedError):
        load(plugin_oqh, engram_ssd_offload=True)


def test_v41_oq3h_tp_rank_keeps_legacy_oqh_switch_linear(tiny_v41_oq3h_checkpoint):
    from types import SimpleNamespace

    from omlx.formats.linear import FormatSwitchLinear
    from omlx.oqh.modules import OqhSwitchLinear

    _, out = tiny_v41_oq3h_checkpoint
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    tp_model, _ = load(out, tensor=group, engram_ssd_offload=True)
    try:
        for layer in tp_model.language_model.layers:
            for attr in ("w1", "w3"):
                proj = getattr(layer.ffn.experts, attr)
                assert isinstance(proj, OqhSwitchLinear)
                assert not isinstance(proj, FormatSwitchLinear)
                assert proj["weight"].shape == (4, 128, 256 * proj.bits // 32)
                assert proj["rscale"].shape == (4, 128)
                assert proj["oqh_signs"].shape == (1, 256)
            w2 = layer.ffn.experts.w2
            assert isinstance(w2, OqhSwitchLinear)
            assert not isinstance(w2, FormatSwitchLinear)
            assert w2["weight"].shape == (4, 256, 128 * w2.bits // 32)
            assert w2["rscale"].shape == (4, 256)
            assert w2["oqh_signs"].shape == (1, 128)
    finally:
        tp_model.close()

    single_model, _ = load(out, engram_ssd_offload=True)
    try:
        for layer in single_model.language_model.layers:
            for attr in ("w1", "w2", "w3"):
                proj = getattr(layer.ffn.experts, attr)
                assert isinstance(proj, FormatSwitchLinear)
                assert proj.mode == "oqh"
    finally:
        single_model.close()


def test_float_experts_slices_oqh_format_switch_linear_and_inverts_rotation(
    tiny_v41_oq3h_checkpoint, monkeypatch
):
    from omlx.formats import transforms
    from omlx.oqh import quantize as oqh_quantize
    from omlx.patches.deepseek_v41 import oqh as v41_oqh

    _, out = tiny_v41_oq3h_checkpoint
    model, _ = load(out, engram_ssd_offload=True)
    try:
        experts = model.language_model.layers[0].ffn.experts
        for proj, first, stop in ((experts.w1, 1, 3), (experts.w2, 0, 2)):
            got = v41_oqh.float_experts(proj, first, stop)
            mx.eval(got)
            assert got.dtype == mx.float32
            assert got.shape == (stop - first, 256, 256)

            want = oqh_quantize.dequantize(
                proj["weight"][first:stop],
                proj["rscale"][first:stop],
                proj.bits,
                proj["oqh_signs"].reshape(-1).astype(mx.float32),
                proj.fmt.block,
            ).astype(mx.float32)
            raw_rot = proj.fmt.decode(
                {
                    "weight": proj["weight"][first:stop],
                    "rscale": proj["rscale"][first:stop],
                    "oqh_signs": proj["oqh_signs"],
                },
                proj.bits,
                proj.group_size,
            )
            tx, tx_tensors = formats.input_transform(proj)
            exact_inv = transforms.inverse_weight(raw_rot, tx, tx_tensors).astype(
                mx.float32
            )
            mx.eval(want, raw_rot, exact_inv)
            assert float(mx.max(mx.abs(got - exact_inv)).item()) < 1e-6
            assert float(mx.max(mx.abs(got - want)).item()) < 1e-3
            assert float(mx.max(mx.abs(got - raw_rot.astype(mx.float32))).item()) > 1e-2

        # Non-transformed FormatSwitchLinear whose fmt.decode returns bfloat16
        # must still be returned as float32.
        from omlx.formats.linear import FormatSwitchLinear

        toy = _ToyV41Format()
        with _registered(toy), testing.verified("deepseek_v41"):
            w_toy = mx.random.normal((4, 64, 64)).astype(mx.bfloat16)
            enc = toy.encode(w_toy, bits=4, group_size=32)
            toy_switch = FormatSwitchLinear(toy, 4, 32, 64, enc, placeholders=False)
            got_toy = v41_oqh.float_experts(toy_switch, 1, 3)
            want_toy = toy.decode({k: v[1:3] for k, v in enc.items()}, 4, 32).astype(
                mx.float32
            )
            mx.eval(got_toy, want_toy)
            assert got_toy.dtype == mx.float32
            assert mx.array_equal(got_toy, want_toy).item()

        # Fail closed when input_transform lacks inverse_weight.
        no_inv_tx = transforms.InputTransform(
            version=transforms.TRANSFORM_VERSION,
            kind="no_inv_test",
            tensors=("oqh_signs",),
            block=256,
            apply=lambda x, s: x,
            inverse_weight=None,
        )
        monkeypatch.setattr(
            formats,
            "input_transform",
            lambda _m, **_kw: (no_inv_tx, (experts.w1["oqh_signs"],)),
        )
        with pytest.raises(ValueError, match="inverse_weight"):
            v41_oqh.float_experts(experts.w1, 0, 1)
    finally:
        model.close()


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("weight_int32", "Invalid oQh weight tensor"),
        ("weight_2d", "Invalid oQh weight tensor"),
        ("weight_wrong_shape", "Invalid oQh weight tensor"),
        ("signs_int8", "Invalid oQh signs tensor"),
        ("signs_1d", "Invalid oQh signs tensor"),
        ("signs_wrong_block", "Invalid oQh signs tensor"),
        ("rscale_int32", "Invalid oQh rscale tensor"),
        ("rscale_wrong_shape", "Invalid oQh rscale tensor"),
    ],
)
def test_v41_oq3h_tp_rank_refuses_corrupt_tensors(
    tiny_v41_oq3h_checkpoint, tmp_path, case, match
):
    from types import SimpleNamespace

    _, src_out = tiny_v41_oq3h_checkpoint
    ckpt = tmp_path / f"tp_{case}"
    shutil.copytree(src_out, ckpt)
    idx_path = ckpt / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text())
    weight_map = index["weight_map"]
    target = "language_model.layers.0.ffn.experts.w1"

    def _edit_shard(key, fn):
        fname = weight_map[key]
        tensors = dict(mx.load(str(ckpt / fname)))
        fn(tensors, key)
        mx.eval(list(tensors.values()))
        mx.save_safetensors(str(ckpt / fname), tensors)

    if case == "weight_int32":
        _edit_shard(
            f"{target}.weight", lambda t, k: t.__setitem__(k, t[k].astype(mx.int32))
        )
    elif case == "weight_2d":
        _edit_shard(f"{target}.weight", lambda t, k: t.__setitem__(k, t[k][0]))
    elif case == "weight_wrong_shape":
        _edit_shard(
            f"{target}.weight",
            lambda t, k: t.__setitem__(k, mx.zeros((4, 256, 8), mx.uint32)),
        )
    elif case == "signs_int8":
        _edit_shard(
            f"{target}.oqh_signs",
            lambda t, k: t.__setitem__(k, mx.ones(t[k].shape, mx.int8)),
        )
    elif case == "signs_1d":
        _edit_shard(
            f"{target}.oqh_signs",
            lambda t, k: t.__setitem__(k, t[k].reshape(-1)),
        )
    elif case == "signs_wrong_block":
        _edit_shard(
            f"{target}.oqh_signs",
            lambda t, k: t.__setitem__(k, mx.ones((2, 128), mx.bfloat16)),
        )
    elif case == "rscale_int32":
        _edit_shard(
            f"{target}.rscale",
            lambda t, k: t.__setitem__(k, mx.ones(t[k].shape, mx.int32)),
        )
    elif case == "rscale_wrong_shape":
        _edit_shard(
            f"{target}.rscale",
            lambda t, k: t.__setitem__(k, mx.ones((4, 254), mx.bfloat16)),
        )

    group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    with pytest.raises(ValueError, match=match):
        load(ckpt, tensor=group, engram_ssd_offload=True)


def test_v41_oq3h_w1_w3_share_rotation_memo(
    tiny_v41_oq3h_checkpoint, tmp_path, monkeypatch
):
    from omlx.custom_kernels.oqh import fast as oqh_fast
    from omlx.formats import transforms

    _, src_out = tiny_v41_oq3h_checkpoint
    model, _ = load(src_out, engram_ssd_offload=True)
    try:
        lm = model.language_model
        for layer in lm.layers:
            assert (
                layer.ffn.experts.w1["oqh_signs"] is layer.ffn.experts.w3["oqh_signs"]
            )

        calls = []
        real_rotate = oqh_fast.rotate

        def spy_rotate(x, signs, block):
            calls.append((tuple(x.shape), int(block)))
            return real_rotate(x, signs, block)

        monkeypatch.setattr(oqh_fast, "rotate", spy_rotate)
        transforms.clear()
        x_exp = mx.random.normal((1, 4, 1, 1, 256)).astype(mx.bfloat16)
        idx = mx.array([[[0, 1], [2, 3], [1, 2], [3, 0]]], dtype=mx.uint32)
        weights = mx.full((1, 4, 2), 0.5, dtype=mx.bfloat16)
        out_exp = lm.layers[0].ffn.experts(x_exp, idx, weights)
        mx.eval(out_exp)
        assert mx.all(mx.isfinite(out_exp)).item()
        assert len(calls) == 2
    finally:
        model.close()

    # Unequal w1/w3 oqh_signs must not be aliased.
    diff_ckpt = tmp_path / "oq3h_diff_signs"
    shutil.copytree(src_out, diff_ckpt)
    index = json.loads((diff_ckpt / "model.safetensors.index.json").read_text())
    w3_key = "language_model.layers.0.ffn.experts.w3.oqh_signs"
    fname = index["weight_map"][w3_key]
    tensors = dict(mx.load(str(diff_ckpt / fname)))
    tensors[w3_key] = -tensors[w3_key]
    mx.eval(list(tensors.values()))
    mx.save_safetensors(str(diff_ckpt / fname), tensors)
    diff_model, _ = load(diff_ckpt, engram_ssd_offload=True)
    try:
        ex0 = diff_model.language_model.layers[0].ffn.experts
        assert ex0.w1["oqh_signs"] is not ex0.w3["oqh_signs"]
        assert mx.array_equal(ex0.w3["oqh_signs"], -ex0.w1["oqh_signs"]).item()
    finally:
        diff_model.close()

    # Equal-value w1/w3 oqh_signs with mismatched floating dtypes must not alias.
    dtype_ckpt = tmp_path / "oq3h_mixed_dtype_signs"
    shutil.copytree(src_out, dtype_ckpt)
    dtype_index = json.loads((dtype_ckpt / "model.safetensors.index.json").read_text())
    dtype_fname = dtype_index["weight_map"][w3_key]
    dtype_tensors = dict(mx.load(str(dtype_ckpt / dtype_fname)))
    dtype_tensors[w3_key] = dtype_tensors[w3_key].astype(mx.float16)
    mx.eval(list(dtype_tensors.values()))
    mx.save_safetensors(str(dtype_ckpt / dtype_fname), dtype_tensors)
    dtype_model, _ = load(dtype_ckpt, engram_ssd_offload=True)
    try:
        ex0 = dtype_model.language_model.layers[0].ffn.experts
        assert ex0.w1["oqh_signs"] is not ex0.w3["oqh_signs"]
        assert ex0.w1["oqh_signs"].dtype == mx.bfloat16
        assert ex0.w3["oqh_signs"].dtype == mx.float16
        assert mx.array_equal(ex0.w1["oqh_signs"], ex0.w3["oqh_signs"]).item()
    finally:
        dtype_model.close()


def test_float_experts_refuses_placeholder_before_decode():
    from omlx.formats.linear import FormatSwitchLinear
    from omlx.patches.deepseek_v41 import oqh as v41_oqh

    class _RaisingDecodeFormat(_ToyV41Format):
        mode = "toy_v41_placeholder"

        def decode(self, tensors, bits, group_size):
            raise RuntimeError("decode must not run on placeholders")

    fmt = _RaisingDecodeFormat()
    with _registered(fmt), testing.verified("deepseek_v41"):
        tensors = {
            "codes": mx.zeros((2, 64, 32), mx.uint8),
            "gains": mx.ones((2, 64, 2), mx.bfloat16),
        }
        layer = FormatSwitchLinear(fmt, 4, 32, 64, tensors, placeholders=True)
        with pytest.raises(ValueError, match="placeholder"):
            v41_oqh.float_experts(layer, 0, 1)


def test_v41_oq3h_fused_decode_and_batched_verify_supported(tmp_path, monkeypatch):
    if mx.default_device() != mx.gpu:
        pytest.skip("fused decode kernels are Metal-only")

    from omlx import oq

    source, _ = write_checkpoint(
        tmp_path,
        vision=False,
        dim=1024,
        moe_inter_dim=256,
        n_layers=5,
        n_heads=8,
        head_dim=256,
        q_lora_rank=256,
        o_groups=2,
        o_lora_rank=128,
        rope_head_dim=32,
        index_head_dim=64,
        n_routed_experts=8,
        n_activated_experts=2,
    )
    fp32_markers = ("hc_", "attn_sink", "gate.bias", "compressor.")
    src_path = source / "model.safetensors"
    src_weights = dict(mx.load(str(src_path)))
    for key, arr in list(src_weights.items()):
        if arr.dtype == mx.float32 and not any(m in key for m in fp32_markers):
            arr = arr.astype(mx.bfloat16)
            if key.endswith("wo_a.weight"):
                packed, scales = mx.quantize(arr, group_size=32, bits=8, mode="mxfp8")[
                    :2
                ]
                arr = mx.dequantize(
                    packed,
                    scales,
                    None,
                    group_size=32,
                    bits=8,
                    mode="mxfp8",
                    dtype=mx.bfloat16,
                )
            src_weights[key] = arr
    mx.eval(list(src_weights.values()))
    mx.save_safetensors(str(src_path), src_weights)

    tokens = mx.array([[3, 4, 5, 6, 7, 8, 9, 10], [9, 8, 7, 6, 5, 4, 3, 11]])
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    out = tmp_path / "oq3h_1024"
    quantize(
        source,
        out,
        oq_level=3,
        enhanced=True,
        hadamard=True,
        target_bpw=32,
        hard_cap_bpw=32,
        imatrix_num_samples=2,
        imatrix_seq_length=8,
        sensitivity_map_override={i: 1.0 for i in range(5)},
    )

    # Match real FP8-source V4.1 checkpoints: quantize_input=True on quantized_modules,
    # and compressor kept dense FP32.
    cfg_path = out / "config.json"
    idx_path = out / "model.safetensors.index.json"
    cfg = json.loads(cfg_path.read_text())
    index = json.loads(idx_path.read_text())
    wmap = index["weight_map"]
    qmods = cfg["omlx_deepseek_v41"]["quantized_modules"]
    shards = {}
    for mod_name in [m for m in list(qmods) if ".compressor." in m]:
        spec = qmods.pop(mod_name)
        fname = wmap[f"{mod_name}.weight"]
        if fname not in shards:
            shards[fname] = dict(mx.load(str(out / fname)))
        st = shards[fname]
        st[f"{mod_name}.weight"] = mx.dequantize(
            st[f"{mod_name}.weight"],
            st.pop(f"{mod_name}.scales"),
            st.pop(f"{mod_name}.biases", None),
            group_size=spec.get("group_size", 32),
            bits=spec["bits"],
            mode=spec["mode"],
        ).astype(mx.float32)
        wmap.pop(f"{mod_name}.scales", None)
        wmap.pop(f"{mod_name}.biases", None)
    for spec in qmods.values():
        spec["quantize_input"] = True
    for fname, st in shards.items():
        mx.eval(list(st.values()))
        mx.save_safetensors(str(out / fname), st)
    cfg_path.write_text(json.dumps(cfg))
    idx_path.write_text(json.dumps(index))

    format_prefixes = (
        "omlx_format_",
        "omlx_steel_",
        "omlx_nax_",
        "omlx_gather_",
        "omlx_dense_",
        "omlx_gqmm_",
        "omlx_verify_",
        "v41_faces_",
        "v41_decode_gemv_fp8",
        "v41_decode_wqb_rope",
        "v41_decode_woa",
        "v41_gemv_each_",
    )

    def _verify_model(ckpt_dir, *, expect_rscale_dtype):
        decode_layer.kernel.cache_clear()
        decode_moe._kernel.cache_clear()
        gemv._kernel.cache_clear()
        with testing.fresh_proofs(), monkeypatch.context() as mp:
            mp.setattr(kernels, "_RAW_KERNELS", {})
            model, _ = load(ckpt_dir, engram_ssd_offload=True)
            try:
                lm = model.language_model
                ex0 = lm.layers[0].ffn.experts
                assert isinstance(ex0.w1, FormatSwitchLinear)
                assert not isinstance(ex0.w1, OqhSwitchLinear)
                assert ex0.w1["rscale"].dtype == expect_rscale_dtype
                assert decode_fused.supported(lm.layers[0], lm._config) is not None
                assert all(
                    decode_fused.supported(layer, lm._config) is not None
                    for layer in lm.layers
                )
                assert decode_moe._kernel.cache_info().currsize > 0

                # Re-running warm_model on already-planned layers must re-warm
                # decode_moe (v41_faces_moe_*) as well as decode_layer.
                if expect_rscale_dtype == mx.bfloat16:
                    decode_layer.kernel.cache_clear()
                    decode_moe._kernel.cache_clear()
                    decode_fused.warm_model(lm)
                    assert decode_moe._kernel.cache_info().currsize > 0

                c = lm._config
                ffn = lm.layers[0].ffn
                x1 = mx.random.normal((1, 1, c.dim)).astype(mx.bfloat16) * 0.5
                x2 = mx.random.normal((2, c.dim)).astype(mx.bfloat16) * 0.5
                x4 = mx.random.normal((4, c.dim)).astype(mx.bfloat16) * 0.5

                # For fp16 rscale with bf16 activations, unfused FormatSwitchLinear
                # intentionally uses _through_decode (exact_for(bf16) is False);
                # run unfused references and prefill first, then verify zero decode()
                # and zero lazy mx.fast.metal_kernel builds on fused decode/verify.
                if expect_rscale_dtype != mx.bfloat16:
                    u1 = ffn(x1, None)
                    u2 = ffn(x2[:, None, :], None).reshape(2, c.dim)
                    u4 = ffn(x4[:, None, :], None).reshape(4, c.dim)
                    c_fused = lm.make_cache()
                    mx.eval(u1, u2, u4, lm(mx.array([[3, 4, 5, 6]]), cache=c_fused))
                    c0, c1 = lm.make_cache(), lm.make_cache()
                    mx.eval(
                        lm(mx.array([[3, 4, 5, 6]]), cache=c0),
                        lm(mx.array([[7, 8, 9, 10]]), cache=c1),
                    )

                for cls in (OqhFormat, AffineFormat, Mxfp8Format, Mxfp4Format):
                    mp.setattr(
                        cls,
                        "decode",
                        lambda *a, **kw: pytest.fail(
                            "format.decode() called after load"
                        ),
                    )
                lazy_format_compiles = []
                real_metal_kernel = mx.fast.metal_kernel

                def spy_metal_kernel(*args, **kwargs):
                    name = (
                        kwargs.get("name")
                        if "name" in kwargs
                        else (args[0] if args else "")
                    )
                    if str(name).startswith(format_prefixes):
                        lazy_format_compiles.append(str(name))
                    return real_metal_kernel(*args, **kwargs)

                mp.setattr(mx.fast, "metal_kernel", spy_metal_kernel)
                proofs_after_load = kernels.proof_count()

                if expect_rscale_dtype == mx.bfloat16:
                    module_cache.clear_cached(ffn)
                    u1 = ffn(x1, None)
                    u2 = ffn(x2[:, None, :], None).reshape(2, c.dim)
                    u4 = ffn(x4[:, None, :], None).reshape(4, c.dim)

                # Single-token, batched non-MMA (bitwise vs per-row), and batched MMA
                # fused MoE match unfused MoE.
                f1, _, _ = decode_moe.fused_decode_moe(ffn, x1, c)
                f2, _, _ = decode_moe.fused_decode_moe_nb(ffn, x2, c, mma=False)
                per_row = mx.concatenate(
                    [
                        decode_moe.fused_decode_moe(ffn, row[None, None], c)[0][0]
                        for row in x2
                    ]
                )
                f4, _, _ = decode_moe.fused_decode_moe_nb(ffn, x4, c, mma=True)
                mx.eval(f1, u1, f2, per_row, u2, f4, u4)
                assert (
                    f2.shape == per_row.shape
                    and f2.dtype == per_row.dtype
                    and mx.array_equal(
                        mx.view(f2, mx.uint8), mx.view(per_row, mx.uint8)
                    ).item()
                )
                for got, ref in ((f1, u1), (f2, u2), (f4, u4)):
                    got_f, ref_f = got.astype(mx.float32), ref.astype(mx.float32)
                    assert mx.all(mx.isfinite(got_f)).item()
                    rel_l2 = float(
                        mx.linalg.norm(got_f - ref_f)
                        / mx.maximum(mx.linalg.norm(ref_f), 1e-6)
                    )
                    assert rel_l2 < 1e-2

                # Rotation callable/tensors are bound once per _Plan (zero per-call
                # formats.input_transform lookups during decode/verify).
                with monkeypatch.context() as rot_mp:
                    it_calls = 0
                    real_it = decode_moe.formats.input_transform

                    def spy_it(*args, **kwargs):
                        nonlocal it_calls
                        it_calls += 1
                        return real_it(*args, **kwargs)

                    rot_mp.setattr(decode_moe.formats, "input_transform", spy_it)
                    r1 = decode_moe.fused_decode_moe(ffn, x1, c)[0]
                    r2 = decode_moe.fused_decode_moe_nb(ffn, x2, c, mma=False)[0]
                    r4 = decode_moe.fused_decode_moe_nb(ffn, x4, c, mma=True)[0]
                    mx.eval(r1, r2, r4)
                    assert it_calls == 0

                # Single-token full fused decode (B=1) succeeds with 0 lazy mx.fast.metal_kernel builds.
                if expect_rscale_dtype == mx.bfloat16:
                    c_fused = lm.make_cache()
                    mx.eval(lm(mx.array([[3, 4, 5, 6]]), cache=c_fused))
                logits_fused = lm(mx.array([[11]]), cache=c_fused)
                mx.eval(logits_fused)
                assert logits_fused.shape == (1, 1, c.vocab_size)
                assert mx.all(mx.isfinite(logits_fused)).item()

                # Batched B=2 mtp_verify_states succeeds with 0 lazy mx.fast.metal_kernel builds/proofs.
                if expect_rscale_dtype == mx.bfloat16:
                    c0 = lm.make_cache()
                    c1 = lm.make_cache()
                    mx.eval(lm(mx.array([[3, 4, 5, 6]]), cache=c0))
                    mx.eval(lm(mx.array([[7, 8, 9, 10]]), cache=c1))
                assert lm.mtp_verify_rows_ok([c0, c1], 3)
                merged = [DeepseekV41Cache.merge([a, b]) for a, b in zip(c0, c1)]
                logits_v = lm(
                    mx.array([[11, 12, 13], [14, 15, 16]]),
                    cache=merged,
                    target_verify=True,
                )
                mx.eval(logits_v)
                assert logits_v.shape == (2, 3, lm._config.vocab_size)
                assert mx.all(mx.isfinite(logits_v)).item()

                assert kernels.proof_count() == proofs_after_load
                assert lazy_format_compiles == []

                if expect_rscale_dtype == mx.bfloat16:
                    # Mismatched w1/w3 oqh_signs must decline the shared fused MoE plan.
                    orig_s3 = ex0.w3["oqh_signs"]
                    ex0.w3["oqh_signs"] = -orig_s3
                    try:
                        assert (
                            decode_moe._make_plan(ffn, c.dim, c.moe_inter_dim) is None
                        )
                    finally:
                        ex0.w3["oqh_signs"] = orig_s3
                    assert (
                        decode_moe._make_plan(ffn, c.dim, c.moe_inter_dim) is not None
                    )

                    # Mixing OqhSwitchLinear w1 with FormatSwitchLinear w3 declines.
                    orig_w1, orig_w3 = ex0.w1, ex0.w3
                    leg1 = OqhSwitchLinear(c.dim, c.moe_inter_dim, 8, orig_w1.bits, 256)
                    leg1.weight = orig_w1["weight"]
                    leg1.rscale = orig_w1["rscale"]
                    leg1.oqh_signs = orig_w1["oqh_signs"]
                    ex0.w1 = leg1
                    try:
                        assert (
                            decode_moe._make_plan(ffn, c.dim, c.moe_inter_dim) is None
                        )
                    finally:
                        ex0.w1 = orig_w1

                    # Mismatched OqhSwitchLinear w1/w3 signs, block, or dtype decline.
                    leg3 = OqhSwitchLinear(c.dim, c.moe_inter_dim, 8, orig_w3.bits, 256)
                    leg3.weight = orig_w3["weight"]
                    leg3.rscale = orig_w3["rscale"]
                    ex0.w1, ex0.w3 = leg1, leg3
                    try:
                        for bad_signs in (
                            -orig_w3["oqh_signs"],
                            orig_w3["oqh_signs"].reshape(-1, 128),
                            orig_w3["oqh_signs"].astype(mx.float16),
                        ):
                            leg3.oqh_signs = bad_signs
                            assert (
                                decode_moe._make_plan(ffn, c.dim, c.moe_inter_dim)
                                is None
                            )
                        leg3.oqh_signs = orig_w3["oqh_signs"]
                        leg_plan = decode_moe._make_plan(ffn, c.dim, c.moe_inter_dim)
                        assert leg_plan is not None
                        assert leg_plan.rot_x is not None
                        assert leg_plan.rot_h is not None
                    finally:
                        ex0.w1, ex0.w3 = orig_w1, orig_w3

                    # Bias on a FormatSwitchLinear declines projection_faces and _make_plan.
                    ex0.w1["bias"] = mx.zeros((8, c.moe_inter_dim), mx.bfloat16)
                    try:
                        assert decode_moe.projection_faces(
                            ex0.w1, c.dim, c.moe_inter_dim
                        ) == (None, None)
                        assert (
                            decode_moe._make_plan(ffn, c.dim, c.moe_inter_dim) is None
                        )
                    finally:
                        ex0.w1.pop("bias")
            finally:
                model.close()

    _verify_model(out, expect_rscale_dtype=mx.bfloat16)

    # Also verify fp16 rscale takes the <half> face rewrite and passes B=2 verify.
    fp16_out = tmp_path / "oq3h_1024_fp16"
    shutil.copytree(out, fp16_out)
    fp16_idx = json.loads((fp16_out / "model.safetensors.index.json").read_text())
    rscale_files = {
        fname
        for key, fname in fp16_idx["weight_map"].items()
        if key.endswith(".rscale")
    }
    for fname in rscale_files:
        st = dict(mx.load(str(fp16_out / fname)))
        for key in list(st):
            if key.endswith(".rscale"):
                st[key] = st[key].astype(mx.float16)
        mx.eval(list(st.values()))
        mx.save_safetensors(str(fp16_out / fname), st)
    _verify_model(fp16_out, expect_rscale_dtype=mx.float16)


def test_projection_faces_declines_non_oqh_fp16_format_switch():
    fmt = OqhAffineFormat()
    weight = mx.zeros((2, 64, 32), mx.uint32)
    signs = mx.ones((2, 128), mx.bfloat16)
    with testing.verified("deepseek_v41"):
        fp16_sw = FormatSwitchLinear(
            fmt,
            4,
            64,
            256,
            {
                "weight": weight,
                "oqh_scales": mx.ones((2, 64, 4), mx.float16),
                "oqh_biases": mx.zeros((2, 64, 4), mx.float16),
                "oqh_signs": signs,
            },
            placeholders=False,
        )
        bf16_sw = FormatSwitchLinear(
            fmt,
            4,
            64,
            256,
            {
                "weight": weight,
                "oqh_scales": mx.ones((2, 64, 4), mx.bfloat16),
                "oqh_biases": mx.zeros((2, 64, 4), mx.bfloat16),
                "oqh_signs": signs,
            },
            placeholders=False,
        )
    assert decode_moe.projection_faces(fp16_sw, 256, 64) == (None, None)
    dot, _ = decode_moe.projection_faces(bf16_sw, 256, 64)
    assert dot is not None


def test_v41_oq3h_sorted_prefill_rotates_once_and_matches_reference(
    tiny_v41_oq3h_checkpoint, monkeypatch
):
    if not mx.metal.is_available() or not oqh_fast.has_native():
        pytest.skip("requires Metal and oQh native kernels")

    _, out = tiny_v41_oq3h_checkpoint
    policy = SortedGatherPolicy("steel", 8, 32, 64, 1, 2, sched="seg")
    seen_groups = []
    real_lookup = tuning.lookup
    real_bounds = tuning.row_bounds

    def fake_bounds(route, **kw):
        if route == "sorted_gather":
            return (1024,)
        return real_bounds(route, **kw)

    def fake_lookup(route, face, **kw):
        if route == "sorted_gather" and face.key.startswith("oqh_tile_"):
            seen_groups.append(kw["group"])
            return policy if kw["group"] == 128 else None
        return real_lookup(route, face, **kw)

    format_prefixes = (
        "omlx_format_",
        "omlx_steel_",
        "omlx_nax_",
        "omlx_gather_",
        "omlx_dense_",
        "omlx_gqmm_",
        "omlx_verify_",
        "v41_faces_",
    )

    def _unfused_moe_ref(ffn, x_in):
        idx, weights = ffn.gate(x_in, None)
        shape = idx.shape
        flat = idx.reshape(-1)
        order = mx.argsort(flat)
        inverse = mx.argsort(order)
        selected = x_in.reshape(-1, x_in.shape[-1])[order // shape[-1]][:, None, :]
        s_idx = flat[order]
        s_w = weights.reshape(-1)[order]
        g = ffn.experts.w1(selected, s_idx, sorted_indices=True).astype(mx.float32)
        u = ffn.experts.w3(selected, s_idx, sorted_indices=True).astype(mx.float32)
        lim = ffn.experts._limit
        if lim:
            g = mx.minimum(g, lim)
            u = mx.clip(u, -lim, lim)
        y = (nn.silu(g) * u * s_w[..., None, None]).astype(x_in.dtype)
        routed = ffn.experts.w2(y, s_idx, sorted_indices=True)
        routed = routed[inverse].reshape(*shape, x_in.shape[-1])
        shared = ffn.shared_experts(x_in)
        return (routed.astype(mx.float32).sum(-2) + shared.astype(mx.float32)).astype(
            x_in.dtype
        )

    with testing.fresh_proofs(), monkeypatch.context() as mp:
        mp.setattr(kernels, "_RAW_KERNELS", {})
        mp.setattr(tuning, "row_bounds", fake_bounds)
        mp.setattr(tuning, "lookup", fake_lookup)
        model, _ = load(out, engram_ssd_offload=True)
        try:
            assert seen_groups and set(seen_groups) == {128}
            ffn = model.language_model.layers[0].ffn
            ffn.experts._limit = 7.0
            mx.random.seed(2201)
            x = (mx.random.normal((1, 64, 256)) * 0.5).astype(mx.bfloat16)
            mx.eval(x)

            ref = _unfused_moe_ref(ffn, x)
            mx.eval(ref)

            for cls in (OqhFormat, AffineFormat, Mxfp8Format, Mxfp4Format):
                mp.setattr(
                    cls,
                    "decode",
                    lambda *a, **kw: pytest.fail("format.decode() called after load"),
                )
            lazy_compiles = []
            real_mk = mx.fast.metal_kernel

            def spy_mk(*args, **kwargs):
                name = (
                    kwargs.get("name")
                    if "name" in kwargs
                    else (args[0] if args else "")
                )
                if str(name).startswith(format_prefixes):
                    lazy_compiles.append(str(name))
                return real_mk(*args, **kwargs)

            mp.setattr(mx.fast, "metal_kernel", spy_mk)
            proofs_after_load = kernels.proof_count()

            rot_calls = []
            split_calls = []
            real_rot = oqh_fast.rotate
            real_split = oqh_fast.act_split_had

            def spy_rot(inp, signs, block, *args, **kwargs):
                rot_calls.append((tuple(inp.shape), block))
                return real_rot(inp, signs, block, *args, **kwargs)

            def spy_split(inp, signs, block, limit=None, *args, **kwargs):
                split_calls.append((tuple(inp.shape), block, limit))
                return real_split(inp, signs, block, limit, *args, **kwargs)

            mp.setattr(oqh_fast, "rotate", spy_rot)
            mp.setattr(oqh_fast, "act_split_had", spy_split)

            got1 = ffn(x, None)
            mx.eval(got1)
            assert mx.all(mx.isfinite(got1)).item()
            rel = float(
                mx.linalg.norm((got1 - ref).astype(mx.float32))
                / mx.maximum(mx.linalg.norm(ref.astype(mx.float32)), 1e-6)
            )
            assert rel < 2e-2
            assert rot_calls == [((1, 64, 256), 256)]
            assert split_calls == [((128, 1, 512), 128, 7.0)]

            # Second call reuses the cached transform plan (zero input_transform lookups).
            transforms.clear()
            rot_calls.clear()
            split_calls.clear()
            it_calls = 0
            real_it = formats.input_transform

            def spy_it(*args, **kwargs):
                nonlocal it_calls
                it_calls += 1
                return real_it(*args, **kwargs)

            mp.setattr(formats, "input_transform", spy_it)
            got2 = ffn(x, None)
            mx.eval(got2)
            assert it_calls == 0
            assert rot_calls == [((1, 64, 256), 256)]
            assert split_calls == [((128, 1, 512), 128, 7.0)]
            assert kernels.proof_count() == proofs_after_load
            assert lazy_compiles == []

            # Direct Expert(..., sorted_indices=True, input_prepared=False) prepares input once;
            # non-finite limit skips apply_split_swiglu; pair=None with input_prepared=True avoids
            # double-rotating.
            idx_e, w_e = ffn.gate(x, None)
            flat_e = idx_e.reshape(-1)
            order_e = mx.argsort(flat_e)
            sel_plain = x.reshape(-1, 256)[order_e // idx_e.shape[-1]][:, None, :]
            s_idx_e = flat_e[order_e]
            s_w_e = w_e.reshape(-1)[order_e]
            g_ref = ffn.experts.w1(sel_plain, s_idx_e, sorted_indices=True).astype(
                mx.float32
            )
            u_ref = ffn.experts.w3(sel_plain, s_idx_e, sorted_indices=True).astype(
                mx.float32
            )
            y_ref = (
                nn.silu(mx.minimum(g_ref, 7.0))
                * mx.clip(u_ref, -7.0, 7.0)
                * s_w_e[..., None, None]
            ).astype(mx.bfloat16)
            ex_ref = ffn.experts.w2(y_ref, s_idx_e, sorted_indices=True)
            orig_s3_alias = ffn.experts.w3["oqh_signs"]
            ffn.experts.w3["oqh_signs"] = mx.array(orig_s3_alias)
            try:
                split_calls.clear()
                ex_unprep = ffn.experts(
                    sel_plain,
                    s_idx_e,
                    s_w_e,
                    sorted_indices=True,
                    input_prepared=False,
                )
                mx.eval(ex_ref, ex_unprep)
                assert len(split_calls) == 1
            finally:
                ffn.experts.w3["oqh_signs"] = orig_s3_alias
            rel_unprep = float(
                mx.linalg.norm((ex_unprep - ex_ref).astype(mx.float32))
                / mx.maximum(mx.linalg.norm(ex_ref.astype(mx.float32)), 1e-6)
            )
            assert rel_unprep < 2e-2

            ffn.experts._limit = float("inf")
            split_calls.clear()
            ex_inf = ffn.experts(
                sel_plain, s_idx_e, s_w_e, sorted_indices=True, input_prepared=False
            )
            mx.eval(ex_inf)
            assert split_calls == []
            ffn.experts._limit = 7.0

            gu_plan = ffn.experts._transform_plan()[0]
            assert gu_plan is not None
            sel_rot = transforms.prepare_bound(gu_plan, sel_plain)
            with monkeypatch.context() as no_pair_mp:
                no_pair_mp.setattr(
                    ffn.experts.w1, "_sorted_blocks", lambda *a, **kw: None
                )
                ex_fallback = ffn.experts(
                    sel_rot, s_idx_e, s_w_e, sorted_indices=True, input_prepared=True
                )
                mx.eval(ex_fallback)
            rel_fb = float(
                mx.linalg.norm((ex_fallback - ex_ref).astype(mx.float32))
                / mx.maximum(mx.linalg.norm(ex_ref.astype(mx.float32)), 1e-6)
            )
            assert rel_fb < 2e-2

            # Mutating w3 oqh_signs invalidates the cached plan and falls back safely.
            mp.setattr(formats, "input_transform", real_it)
            ffn.experts.w3["oqh_signs"] = -ffn.experts.w3["oqh_signs"]
            rot_calls.clear()
            split_calls.clear()
            ref_mis = _unfused_moe_ref(ffn, x)
            mx.eval(ref_mis)
            rot_calls.clear()
            split_calls.clear()
            got_mis = ffn(x, None)
            mx.eval(got_mis)
            rel_mis = float(
                mx.linalg.norm((got_mis - ref_mis).astype(mx.float32))
                / mx.maximum(mx.linalg.norm(ref_mis.astype(mx.float32)), 1e-6)
            )
            assert rel_mis < 2e-2
            assert split_calls == []
            assert len(rot_calls) == 3
            with pytest.raises(ValueError, match="Pre-rotated"):
                ffn.experts(
                    x.reshape(-1, 1, 256),
                    mx.zeros((64,), mx.uint32),
                    mx.ones((64,), mx.float32),
                    sorted_indices=True,
                    input_prepared=True,
                )
        finally:
            model.close()


def test_expert_transform_plan_refuses_placeholder_w2():
    fmt = OqhFormat()
    cfg = ModelConfig(
        dim=256,
        moe_inter_dim=128,
        n_routed_experts=4,
        n_activated_experts=2,
        n_layers=1,
    )
    expert = Expert(cfg, switched=True)
    l_up = fmt.layout(256, 128, 3, 0)
    t_up = {
        "weight": mx.zeros((4, *l_up["weight"][0]), mx.uint32),
        "rscale": mx.ones((4, *l_up["rscale"][0]), mx.bfloat16),
        "oqh_signs": mx.ones(l_up["oqh_signs"][0], mx.bfloat16),
    }
    l_dn = fmt.layout(128, 256, 3, 0)
    t_dn = {
        "weight": mx.zeros((4, *l_dn["weight"][0]), mx.uint32),
        "rscale": mx.ones((4, *l_dn["rscale"][0]), mx.bfloat16),
        "oqh_signs": mx.ones(l_dn["oqh_signs"][0], mx.bfloat16),
    }
    with testing.verified("deepseek_v41"):
        expert.w1 = FormatSwitchLinear(fmt, 3, 0, 256, dict(t_up), placeholders=False)
        expert.w3 = FormatSwitchLinear(fmt, 3, 0, 256, dict(t_up), placeholders=False)
        expert.w2 = FormatSwitchLinear(fmt, 3, 0, 128, dict(t_dn), placeholders=True)
        with pytest.raises(ValueError, match="placeholder"):
            expert._transform_plan()
