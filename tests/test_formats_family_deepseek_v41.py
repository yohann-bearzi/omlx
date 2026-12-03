# SPDX-License-Identifier: Apache-2.0
"""C9g family CI test for DeepSeek V4.1 stock/oQe format admission (Phase 1)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from omlx import formats, oq
from omlx.formats import FormatRefusedError, kernels, testing
from omlx.formats.affine import AffineFormat
from omlx.formats.mxfp import Mxfp4Format, Mxfp8Format
from omlx.patches import format_load
from omlx.patches.deepseek_v41 import decode_fused, decode_layer, decode_moe, gemv
from omlx.patches.deepseek_v41 import quantization as v41_quant
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.loading import load
from omlx.patches.deepseek_v41.oq import quantize
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection,
    V41FormatLinear,
    V41FormatSwitchLinear,
)
from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding
from tests.test_deepseek_v41 import write_checkpoint
from tests.test_deepseek_v41_format_load import (
    _ToyV41Format,
    _write_converted_mixed_checkpoint,
)


def _write_c9g_v41_checkpoint(tmp_path: Path) -> Path:
    """Build a tiny 6-layer CED + Engram V4.1 checkpoint with mxfp8/mxfp4/affine."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    source, _ = write_checkpoint(
        tmp_path,
        vision=False,
        vocab_size=64,
        dim=1024,
        moe_inter_dim=256,
        n_layers=6,
        n_heads=8,
        q_lora_rank=256,
        head_dim=256,
        rope_head_dim=64,
        o_groups=2,
        o_lora_rank=256,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=3,
        n_routed_experts=8,
        n_activated_experts=2,
        window_size=4,
        compress_ratios=(0, 2, 2, 1, 1, 1),
        kv_source_layers=(1, 3),
        index_source_layers=(1, 3, 4, 5),
        candidate_source_layer=3,
        engram_layer_ids=(1,),
        engram_num_embeddings=(72,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
        dtype="bf16",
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
    shard_tensors = {
        fname: dict(mx.load(str(out / fname)))
        for fname in set(weight_map.values()) - engram_files
    }
    fp32_markers = ("hc_", "attn_sink", "gate.bias", "compressor.")
    for tensors in shard_tensors.values():
        for k_name, arr in list(tensors.items()):
            if arr.dtype == mx.float32 and not any(m in k_name for m in fp32_markers):
                tensors[k_name] = arr.astype(mx.bfloat16)
    qmods = config["omlx_deepseek_v41"]["quantized_modules"]

    def pack(mod_name: str, mode: str, bits: int, group_size: int) -> None:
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
        else:
            packed, scales, biases = mx.quantize(
                w, group_size=group_size, bits=bits, mode="affine"
            )
            tensors[f"{mod_name}.weight"] = packed
            tensors[f"{mod_name}.scales"] = scales
            tensors[f"{mod_name}.biases"] = biases
            weight_map[f"{mod_name}.weight"] = fname
            weight_map[f"{mod_name}.scales"] = fname
            weight_map[f"{mod_name}.biases"] = fname
        qmods[mod_name] = {
            "bits": bits,
            "group_size": group_size,
            "mode": mode,
            "quantize_input": True,
        }

    for i in range(6):
        prefix = f"language_model.layers.{i}"
        dense_mode = ("affine", 4, 64) if i == 5 else ("mxfp8", 8, 32)
        for role in (
            "attn.wq_a",
            "attn.wkv",
            "attn.wq_b",
            "attn.wo_b",
            "ffn.shared_experts.w1",
            "ffn.shared_experts.w3",
            "ffn.shared_experts.w2",
        ):
            pack(f"{prefix}.{role}", *dense_mode)
        if f"{prefix}.attn.indexer.wq_b.weight" in weight_map:
            pack(f"{prefix}.attn.indexer.wq_b", "mxfp8", 8, 32)
        if f"{prefix}.engram.wkv.weight" in weight_map:
            pack(f"{prefix}.engram.wkv", "mxfp8", 8, 32)
        expert_mode = ("affine", 4, 64) if i == 5 else ("mxfp4", 4, 32)
        for part in ("w1", "w3", "w2"):
            pack(f"{prefix}.ffn.experts.{part}", *expert_mode)
        # Real checkpoints store wo_a as BF16 values lossless under MXFP8 round-trip.
        wo_a_key = f"{prefix}.attn.wo_a.weight"
        wo_a_fname = weight_map[wo_a_key]
        wo_a_bf16 = shard_tensors[wo_a_fname][wo_a_key].astype(mx.bfloat16)
        q_wo, s_wo = mx.quantize(wo_a_bf16, group_size=32, bits=8, mode="mxfp8")
        shard_tensors[wo_a_fname][wo_a_key] = mx.dequantize(
            q_wo, s_wo, group_size=32, bits=8, mode="mxfp8"
        ).astype(mx.bfloat16)

    for fname, tensors in shard_tensors.items():
        mx.eval(list(tensors.values()))
        mx.save_safetensors(str(out / fname), tensors)
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    (out / "config.json").write_text(json.dumps(config))
    return out


def test_deepseek_v41_in_ported_loads_stock_as_format_layers(tmp_path):
    assert "deepseek_v41" in format_load.PORTED
    stock_ckpt = _write_converted_mixed_checkpoint(tmp_path, include_toy=False)
    model, _ = load(stock_ckpt, engram_ssd_offload=True)
    try:
        assert isinstance(model.language_model.layers[0].attn.wq_a, V41FormatLinear)
        assert isinstance(model.language_model.layers[0].attn.wkv, V41FormatLinear)
        assert isinstance(
            model.language_model.layers[0].ffn.experts.w1, V41FormatSwitchLinear
        )
        assert isinstance(
            model.language_model.layers[1].engram.embed, DiskEngramEmbedding
        )
        for _, module in model.named_modules():
            assert not isinstance(module, QuantizedProjection)
    finally:
        model.close()


def test_deepseek_v41_plugin_still_refused_in_phase1(tmp_path):
    assert all(fam != "deepseek_v41" for fam, _ in format_load.PLUGIN_ALLOWLIST)
    assert ("deepseek_v41", "deepseek_v41_text") not in oq._QUANT_FORMAT_VERIFIED
    assert format_load.ported_family(
        {
            "model_type": "DeepSeek-V41",
            "text_config": {"model_type": "deepseek_v41_text"},
        }
    )
    assert not format_load.ported_family(
        {"model_type": "deepseek_v41", "model_file": "custom.py"}
    )
    assert not format_load.ported_family(
        {"model_type": "deepseek_v41", "text_config": {"model_type": "other"}}
    )

    plugin_ckpt = _write_converted_mixed_checkpoint(
        tmp_path / "plugin", include_toy=True
    )
    with pytest.raises(FormatRefusedError):
        load(plugin_ckpt, engram_ssd_offload=True)

    oqel_ckpt = tmp_path / "oqel"
    shutil.copytree(plugin_ckpt, oqel_ckpt)
    cfg = json.loads((oqel_ckpt / "config.json").read_text())
    cfg["omlx_quant_formats"] = {
        "oqel": {"plugin": "omlx-oqel", "contract": 1, "record": {}}
    }
    (oqel_ckpt / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(FormatRefusedError):
        load(oqel_ckpt, engram_ssd_offload=True)

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    toy = _ToyV41Format()
    formats.register(toy)
    try:
        with pytest.raises(FormatRefusedError):
            oq.quantize_oq_streaming(
                str(source),
                str(tmp_path / "out"),
                3,
                enhanced=True,
                quant_format=toy.mode,
            )
    finally:
        formats._FORMATS.pop(toy.mode, None)


def test_deepseek_v41_family_ci_decode_verify_prefill_ced_rollback(
    tmp_path, monkeypatch
):
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    ckpt = _write_c9g_v41_checkpoint(tmp_path)
    decode_layer.kernel.cache_clear()
    decode_moe._kernel.cache_clear()
    gemv._kernel.cache_clear()
    with testing.fresh_proofs(), testing.no_dot_defects():
        model, _ = load(ckpt, engram_ssd_offload=True, ced_prefill=True)
        try:
            lm = model.language_model
            assert lm._config.ced_prefill is True
            assert isinstance(lm.layers[1].engram.embed, DiskEngramEmbedding)
            format_layers = []
            for _, module in model.named_modules():
                assert not isinstance(module, QuantizedProjection)
                if isinstance(module, (V41FormatLinear, V41FormatSwitchLinear)):
                    format_layers.append(module)
            assert len(format_layers) == 65

            # Zero format.decode() calls permitted after load.
            for cls in (AffineFormat, Mxfp8Format, Mxfp4Format):
                monkeypatch.setattr(
                    cls,
                    "decode",
                    lambda *a, **kw: pytest.fail("format.decode() called after load"),
                )

            # Zero lazy format/face mx.fast.metal_kernel builds permitted after load.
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
                name = (
                    kwargs.get("name")
                    if "name" in kwargs
                    else (args[0] if args else "")
                )
                if str(name).startswith(format_prefixes):
                    lazy_format_compiles.append(str(name))
                return real_metal_kernel(*args, **kwargs)

            monkeypatch.setattr(mx.fast, "metal_kernel", spy_metal_kernel)
            assert all(decode_fused.supported(layer, lm._config) for layer in lm.layers)

            # Zero lazy Metal proof compilations on the first served request.
            proofs_after_load = kernels.proof_count()

            # 1. Standard prefill + CED prefill.
            prompt = mx.array([[3, 4, 5, 6, 7, 8, 9, 10]])
            cache = lm.make_cache()
            logits_prefill = lm(prompt, cache=cache)
            mx.eval(logits_prefill)
            assert mx.all(mx.isfinite(logits_prefill)).item()

            ced_cache = lm.make_cache()
            logits_ced = lm._omlx_prefill(prompt, cache=ced_cache)
            mx.eval(logits_ced)
            assert mx.all(mx.isfinite(logits_ced)).item()
            assert ced_cache[0].size() == prompt.shape[1]

            long_prompt = mx.array([[3 + i % 60 for i in range(64)]])
            long_cache = lm.make_cache()
            logits_long = lm(long_prompt, cache=long_cache)
            mx.eval(logits_long)
            assert mx.all(mx.isfinite(logits_long)).item()

            # 2. Single-token fused decode (B=1) + batched fused decode (B=2).
            decode_calls = []
            real_decode = decode_fused.decode_block
            monkeypatch.setattr(
                decode_fused,
                "decode_block",
                lambda *a, **kw: (decode_calls.append(1), real_decode(*a, **kw))[1],
            )
            step1 = lm(mx.array([[11]]), cache=cache)
            mx.eval(step1)
            assert mx.all(mx.isfinite(step1)).item()
            assert len(decode_calls) == lm._config.n_layers

            c1, c2 = lm.make_cache(), lm.make_cache()
            mx.eval(lm(prompt, cache=c1), lm(prompt, cache=c2))
            merged = [
                DeepseekV41Cache.merge([a, b]) for a, b in zip(c1, c2, strict=True)
            ]
            step_b2 = lm(mx.array([[11], [12]]), cache=merged)
            mx.eval(step_b2)
            assert mx.all(mx.isfinite(step_b2)).item()

            # 3. MTP verify blocks (R=3 rows, R=4 tile4 MMA, R=5 MMA) + rollback.
            for rows, keep in ((3, 2), (4, 2), (5, 2)):
                vcache = lm.make_cache()
                mx.eval(lm(prompt, cache=vcache))
                vtokens = mx.array([[13 + j for j in range(rows)]])
                vlogits = lm(vtokens, cache=vcache, n_confirmed=1)
                mx.eval(vlogits)
                assert mx.all(mx.isfinite(vlogits)).item()
                assert lm.mtp_partial_rollback(vcache, keep, rows - 1)
                assert vcache[0].size() == prompt.shape[1] + keep + 1
                after_rb = lm(mx.array([[21]]), cache=vcache)
                mx.eval(after_rb)
                assert mx.all(mx.isfinite(after_rb)).item()

            assert kernels.proof_count() == proofs_after_load, (
                f"lazy Metal proofs fired after load: "
                f"{proofs_after_load} -> {kernels.proof_count()}"
            )
            assert not lazy_format_compiles, (
                "lazy format/face mx.fast.metal_kernel builds fired after load: "
                f"{lazy_format_compiles}"
            )

            # 4. D2b act_quant census across all loaded mxfp8/mxfp4/affine layers.
            aq_calls = []
            real_qa = v41_quant.quantize_activation

            def spy_qa(x, *args, **kwargs):
                aq_calls.append(tuple(x.shape))
                return real_qa(x, *args, **kwargs)

            monkeypatch.setattr(v41_quant, "quantize_activation", spy_qa)
            sample_layers = (
                lm.layers[0].attn.wq_a,
                lm.layers[5].attn.wq_a,
                lm.layers[0].ffn.experts.w1,
                lm.layers[5].ffn.experts.w1,
            )
            idx = mx.array([0, 1], mx.uint32)
            for layer in sample_layers:
                assert layer.quantize_input is True
                aq_calls.clear()
                if isinstance(layer, V41FormatSwitchLinear):
                    out = layer(mx.ones((2, 1, layer.input_dims), mx.bfloat16), idx)
                else:
                    out = layer(mx.ones((2, layer.input_dims), mx.bfloat16))
                mx.eval(out)
                assert len(aq_calls) == 1, f"act_quant missed on {layer.mode}"
                assert mx.all(mx.isfinite(out)).item()
            assert np.isfinite(np.asarray(logits_prefill.astype(mx.float32))).all()
        finally:
            model.close()


def test_v41_verifying_load_skips_warm_model(tmp_path, monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    ckpt = _write_c9g_v41_checkpoint(tmp_path / "ckpt")
    calls = []
    monkeypatch.setattr(decode_fused, "warm_model", lambda lm: calls.append(lm))
    with format_load.verifying(ckpt):
        model, _ = load(ckpt, engram_ssd_offload=True)
        model.close()
    assert calls == []
