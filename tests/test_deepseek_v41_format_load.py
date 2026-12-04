# SPDX-License-Identifier: Apache-2.0
"""Tests for DeepSeek V4.1 format loading, V41FormatLinear, and D2b act_quant seam."""

import json
import shutil
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from test_deepseek_v41 import write_affine_checkpoint, write_checkpoint

from omlx import formats
from omlx.formats import FormatRefusedError, QuantFormat, testing
from omlx.patches import format_load
from omlx.patches.deepseek_v41 import quantization as v41_quant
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
