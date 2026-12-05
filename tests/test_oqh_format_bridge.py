# SPDX-License-Identifier: Apache-2.0
"""Stock oQh checkpoint bridge and generalized producer fusion.

Covers:
1. Ported D10-verified family (qwen4_exp) stock oQh checkpoint loads routed
   switch_mlp stacks as FormatSwitchLinear(OqhAffineFormat) AND trunk affine
   layers as FormatLinear(AffineFormat), builds hc_fused plans, fuses
   qwen35_moe_gate_up, engages qwen35_moe_routed_decode, and matches upstream
   OqhAffineSwitchLinear outputs.
2. Non-verified/TP family (glm5_next), sharded loads, and disallowed stock
   switch stay on upstream OQH_MODULES + oqh.runtime.install.
3. Generalized producer fusion (transforms.install_producers /
   release_producers): _DualNorm (RMSNorm + memo hit with zero fast.rotate),
   _DualGatedNorm (GDN gated norm + handoff hit), _FusedMLP (act_pair_had +
   _call_prepared), SwitchGLU untouched, release_producers & LoRA release,
   and thread-local isolation.
4. Format-written oQh checkpoints (config["omlx_quant_formats"]) run
   transforms.install_producers automatically without corrupting checkpoint
   placeholders when oqh.loading's load hook is installed, and plain stock
   loads do not walk the model.
5. Both hook installation orders (format_load <-> oqh.loading) work cleanly.
6. Refusals: tampered/missing oqh_signs/oqh_biases/rscale, unknown
   omlx_oqh.version, and missing native fast kernels raise ValueError.
"""

from __future__ import annotations

import copy
import importlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from omlx import formats, lora_adapters, oq
from omlx.custom_kernels.oqh import fast
from omlx.custom_kernels.quant_matmul import fast as qm_fast
from omlx.formats import affine, kernels, linear, oqh, testing, transforms
from omlx.formats.linear import FormatLinear, FormatSwitchLinear
from omlx.oqh import loading as oqh_loading
from omlx.oqh.loading import _verified_format_family, install_load_hook
from omlx.oqh.modules import OQH_MODULES, OqhAffineLinear
from omlx.patches import (
    format_load,
    qwen35_moe_gate_up,
    qwen35_moe_router,
)
from omlx.patches import qwen35_moe_routed_decode as routed
from tests.test_formats_oqh import _group_case, _row_case

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


def _oqh_linear(k: int, n: int, bits=4, gs=128, block=256, seed=0, signs=None):
    tensors, _ = _group_case(k, n, bits, gs, seed=seed, block=block)
    if signs is not None:
        tensors["oqh_signs"] = mx.array(signs)
    reader = copy.copy(oqh.OQH_AFFINE)
    reader.block = block
    with testing.verified("example"):
        return FormatLinear(reader, bits, gs, k, tensors)


@pytest.fixture(scope="module")
def oqh_checkpoint(tmp_path_factory):
    from dataclasses import asdict

    from mlx.utils import tree_flatten

    from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config

    tmp_path = tmp_path_factory.mktemp("oqh_bridge")
    with pytest.MonkeyPatch.context() as mp:
        cfg = _tiny_config()
        from mlx_vlm.models.qwen4_exp.language import configure_ple_runtime
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

        # hc_count=4 and hc_lowrank=64 match Flash-Next's HC geometry so
        # hc_fused builds real FormatLinear plans on the bridged checkpoint.
        cfg.text_config.hidden_size = 256
        cfg.text_config.moe_intermediate_size = 384
        cfg.text_config.linear_key_head_dim = 32
        cfg.text_config.linear_value_head_dim = 32
        cfg.text_config.hc_count = 4
        cfg.text_config.hc_lowrank = 64
        source = tmp_path / "source"
        source.mkdir()
        configure_ple_runtime(source, mode="resident")
        mx.random.seed(7)
        model = Model(cfg)
        model.eval()
        weights = {
            k: v.astype(mx.bfloat16) if v.dtype == mx.float32 else v
            for k, v in tree_flatten(model.parameters())
        }
        config = asdict(cfg)
        config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
        (source / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(str(source / "model.safetensors"), weights)
        (source / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "model.safetensors" for k in weights}})
        )
        tokens = mx.array([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], dtype=mx.int32)
        mp.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        mp.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
        out = tmp_path / "oqh"
        oq.quantize_oq_streaming(
            str(source),
            str(out),
            4,
            hadamard=True,
            stream_calibration=True,
            imatrix_num_samples=2,
            imatrix_seq_length=6,
            sensitivity_map_override={0: 1, 1: 1},
        )
    return out, tokens


def _load_oqh(out, *, allow_stock_switch=True):
    from mlx_vlm.utils import load_model

    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

    format_load.apply_format_load_patch()
    install_load_hook()
    configure_qwen4_exp_runtime(out, mode="resident", mtp_enabled=False)
    with format_load.loading(out, by_loader=True) as checkpoint:
        if not allow_stock_switch:
            checkpoint._allow_stock_switch = False
            checkpoint.verified = False
            checkpoint.verified_modes = frozenset()
        model = load_model(out, lazy=False, strict=True)
    return model


def test_qwen4_exp_stock_oqh_bridges_experts_and_trunk_format_layers(oqh_checkpoint):
    out, tokens = oqh_checkpoint
    model = _load_oqh(out, allow_stock_switch=True)

    switches = [
        m for _, m in model.named_modules() if isinstance(m, FormatSwitchLinear)
    ]
    assert len(switches) == 6  # two decoder layers, gate/up/down
    assert all((m.fmt.mode, m.group_size) == ("oqh_affine", 128) for m in switches)
    assert all(m["oqh_signs"].ndim == 2 for m in switches)

    # Trunk affine layers load as FormatLinear (enabling hc_fused, GDN prework, etc.)
    trunk_linears = [m for _, m in model.named_modules() if isinstance(m, FormatLinear)]
    assert trunk_linears, "expected trunk affine layers to load as FormatLinear"
    assert all(isinstance(m.fmt, affine.AffineFormat) for m in trunk_linears)
    assert not any(isinstance(m, nn.QuantizedLinear) for _, m in model.named_modules())

    # Gate+up fusion shares readers and fuses both SwitchGLUs.
    switch_glus = [
        m
        for _, m in model.named_modules()
        if hasattr(m, "gate_proj") and isinstance(m.gate_proj, FormatSwitchLinear)
    ]
    assert len(switch_glus) == 2
    for glu in switch_glus:
        assert glu.gate_proj.fmt is glu.up_proj.fmt
    assert qwen35_moe_gate_up.apply_qwen35_moe_gate_up_fusion(model) == 2

    # Forward matches upstream OqhAffineSwitchLinear cleanly.
    upstream = _load_oqh(out, allow_stock_switch=False)
    assert not any(
        isinstance(m, FormatSwitchLinear) for _, m in upstream.named_modules()
    )
    assert sum(isinstance(m, OQH_MODULES) for _, m in upstream.named_modules()) == 6

    logits_if = model(tokens).logits
    logits_up = upstream(tokens).logits
    mx.eval(logits_if, logits_up)
    assert mx.isfinite(logits_if).all().item()
    diff = mx.abs(logits_if.astype(mx.float32) - logits_up.astype(mx.float32))
    scale = max(float(mx.abs(logits_up.astype(mx.float32)).max().item()), 1e-6)
    assert float(diff.max().item()) / scale < 2e-2


def test_qwen4_exp_stock_oqh_engages_hc_fused_and_routed_decode(oqh_checkpoint):
    from mlx_vlm.models.qwen4_exp import hc_fused

    out, tokens = oqh_checkpoint
    qwen35_moe_router.apply_qwen35_moe_router_patch()
    routed.apply_qwen35_moe_routed_decode_patch()

    model = _load_oqh(out, allow_stock_switch=True)
    # HC layers built FormatLinear hc_fused plans.
    assert hc_fused.rebuild_plans(model) > 0
    assert qwen35_moe_gate_up.apply_qwen35_moe_gate_up_fusion(model) == 2

    # Single-token decode runs cleanly through the bridged model.
    logits = model(tokens[:, :1]).logits
    mx.eval(logits)
    assert mx.isfinite(logits).all().item()


def test_bridged_oqh_layers_recast_to_float16_without_prior_formats_load(
    tmp_path, monkeypatch
):
    pure = tmp_path / "pure_oqh"
    pure.mkdir()
    (pure / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {"model_type": "qwen4_exp_text"},
                "omlx_oqh": {"version": 1},
            }
        )
    )
    tensors, _ = _group_case(256, 64, 4, 128, seed=0)
    weights = {f"proj.{k}": v for k, v in tensors.items()}

    class _Pure(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 64, bias=False)

    monkeypatch.setattr(formats, "_loaded", False)
    monkeypatch.setattr(formats, "_BUILTIN_MODES", set())
    monkeypatch.setattr(formats, "_FORMATS", {})
    monkeypatch.setattr(formats, "_ORIGINS", {})
    monkeypatch.setattr(formats, "_SKIPPED", {})

    install_load_hook()
    model = _Pure()
    with format_load.loading(pure):
        model.load_weights(list(weights.items()), strict=True)
    assert isinstance(model.proj, FormatLinear)
    model.set_dtype(mx.float16)
    assert model.proj["oqh_scales"].dtype == mx.float16
    assert model.proj["oqh_biases"].dtype == mx.float16
    assert model.proj["oqh_signs"].dtype == mx.float16


def test_sharded_load_and_non_verified_family_stay_on_upstream(
    oqh_checkpoint, tmp_path, monkeypatch
):
    from mlx_vlm.utils import load_model

    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    from tests.test_oqh import _tiny_glm5_next

    assert _verified_format_family({"model_type": " Qwen4-Exp "})
    assert _verified_format_family({"text_config": {"model_type": " Qwen4-Exp-Text "}})
    assert not _verified_format_family({"model_type": "glm5_next"})

    out, _ = oqh_checkpoint
    install_load_hook()
    configure_qwen4_exp_runtime(out, mode="resident", mtp_enabled=False)

    monkeypatch.setattr(format_load._SHARDED, "entry", ("s", "sharded"), raising=False)
    with format_load.loading(out):
        sharded_model = load_model(out, lazy=False, strict=True)
    assert not any(
        isinstance(m, FormatSwitchLinear) for _, m in sharded_model.named_modules()
    )
    assert (
        sum(isinstance(m, OQH_MODULES) for _, m in sharded_model.named_modules()) == 6
    )

    monkeypatch.setattr(format_load._SHARDED, "entry", None, raising=False)
    with format_load.loading(out, by_loader=True):
        cp = format_load._current()
        load_model(out, lazy=False, strict=True)
        assert cp.verified_modes == frozenset({"affine", "oqh", "oqh_affine"})

    # Non-verified / TP family (glm5_next) stays on upstream OQH_MODULES.
    glm_src, _ = _tiny_glm5_next(tmp_path, monkeypatch)
    glm_out = tmp_path / "glm_oqh"
    oq.quantize_oq_streaming(
        str(glm_src),
        str(glm_out),
        4,
        hadamard=True,
        imatrix_num_samples=2,
        imatrix_seq_length=6,
        sensitivity_map_override={0: 1},
    )
    with format_load.loading(glm_out, by_loader=True):
        glm_model = load_model(glm_out, lazy=False, strict=True)
    assert not any(
        isinstance(m, FormatSwitchLinear) for _, m in glm_model.named_modules()
    )
    assert any(isinstance(m, OQH_MODULES) for _, m in glm_model.named_modules())


def test_generalized_producer_fusion_norm_gated_norm_and_dense_mlp(monkeypatch):
    class _GatedNorm(nn.Module):
        def __init__(self, dim=128):
            super().__init__()
            self.weight = mx.ones((dim,), mx.bfloat16)
            self.eps = 1e-6

        def __call__(self, x, gate=None):
            y = mx.fast.rms_norm(x, self.weight, self.eps)
            return y if gate is None else y * nn.silu(gate)

    class _LinearAttn(nn.Module):
        def __init__(self, signs_in):
            super().__init__()
            self.in_proj_qkv = _oqh_linear(256, 64, block=256, seed=1, signs=signs_in)
            self.in_proj_z = _oqh_linear(256, 64, block=256, seed=2, signs=signs_in)
            self.norm = _GatedNorm(128)
            self.out_proj = _oqh_linear(256, 256, block=128, seed=3)

    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP

    def _make_qwen_mlp(signs_mlp):
        mlp = Qwen3_5MLP(256, 128)
        mlp.gate_proj = _oqh_linear(256, 128, block=256, seed=4, signs=signs_mlp)
        mlp.up_proj = _oqh_linear(256, 128, block=256, seed=5, signs=signs_mlp)
        mlp.down_proj = _oqh_linear(128, 256, block=128, seed=6)
        return mlp

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            signs_in = _group_case(256, 64, 4, 128, seed=10, block=256)[0]["oqh_signs"]
            signs_mlp = _group_case(256, 128, 4, 128, seed=20, block=256)[0][
                "oqh_signs"
            ]
            self.input_layernorm = nn.RMSNorm(256)
            self.input_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.linear_attn = _LinearAttn(signs_in)
            self.post_attention_layernorm = nn.RMSNorm(256)
            self.post_attention_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.mlp = _make_qwen_mlp(signs_mlp)

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = _Layer()

    model = _Model()
    mx.eval(model.parameters())
    mx.random.seed(99)
    x = (mx.random.normal((1, 2, 256)) * 0.5).astype(mx.bfloat16)
    g = (mx.random.normal((1, 2, 2, 128)) * 0.5).astype(mx.bfloat16)
    h = (mx.random.normal((1, 2, 2, 128)) * 0.5).astype(mx.bfloat16)
    mx.eval(x, g, h)

    # Reference outputs before producer fusion.
    transforms.clear()
    n1_ref = model.layer.input_layernorm(x)
    qkv_ref = model.layer.linear_attn.in_proj_qkv(n1_ref)
    z_ref = model.layer.linear_attn.in_proj_z(n1_ref)
    gn_ref = model.layer.linear_attn.norm(h, g).reshape(1, 2, 256)
    out_ref = model.layer.linear_attn.out_proj(gn_ref)
    n2_ref = model.layer.post_attention_layernorm(x)
    mlp_ref = model.layer.mlp(n2_ref)
    mx.eval(qkv_ref, z_ref, out_ref, mlp_ref)

    installed = transforms.install_producers(model)
    assert installed >= 3
    assert isinstance(model.layer.input_layernorm, transforms._DualNorm)
    assert isinstance(model.layer.post_attention_layernorm, transforms._DualNorm)
    assert isinstance(model.layer.linear_attn.norm, transforms._DualGatedNorm)
    assert isinstance(model.layer.mlp, transforms._FusedMLP)

    # Spy on fast.rotate: every consumer must hit memo/handoff/act_pair_had with ZERO rotate calls!
    rotate_calls = []
    orig_rotate = fast.rotate
    monkeypatch.setattr(
        fast, "rotate", lambda *a, **kw: rotate_calls.append(a) or orig_rotate(*a, **kw)
    )

    transforms.clear()
    n1 = model.layer.input_layernorm(x)
    qkv = model.layer.linear_attn.in_proj_qkv(n1)
    z = model.layer.linear_attn.in_proj_z(n1)
    gn = model.layer.linear_attn.norm(h, g).reshape(1, 2, 256)
    out = model.layer.linear_attn.out_proj(gn)
    n2 = model.layer.post_attention_layernorm(x)
    mlp = model.layer.mlp(n2)
    mx.eval(qkv, z, out, mlp)

    assert not rotate_calls, f"expected 0 fast.rotate calls, got {len(rotate_calls)}"
    for got, ref, name in (
        (qkv, qkv_ref, "qkv"),
        (z, z_ref, "z"),
        (out, out_ref, "out_proj"),
        (mlp, mlp_ref, "mlp"),
    ):
        err = float(
            mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()
        )
        scale = max(float(mx.abs(ref.astype(mx.float32)).max().item()), 1e-6)
        assert err / scale < 5e-2, f"{name} err/scale={err / scale}"

    # Thread-local memo isolation across concurrent threads.
    def worker(seed):
        mx.random.seed(seed)
        xw = (mx.random.normal((1, 2, 256)) * 0.5).astype(mx.bfloat16)
        nw = model.layer.post_attention_layernorm(xw)
        yw = model.layer.mlp(nw)
        mx.eval(yw)
        return yw

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1, f2 = pool.submit(worker, 101), pool.submit(worker, 202)
        assert mx.isfinite(f1.result()).all().item()
        assert mx.isfinite(f2.result()).all().item()

    # wrapped_only release restores wrapped _FusedMLP and _DualGatedNorm while
    # keeping _DualNorm.
    model.layer.mlp.gate_proj = lora_adapters.LoRALinear(
        model.layer.mlp.gate_proj,
        mx.zeros((4, 256), mx.bfloat16),
        mx.zeros((128, 4), mx.bfloat16),
    )
    model.layer.linear_attn.out_proj = lora_adapters.LoRALinear(
        model.layer.linear_attn.out_proj,
        mx.zeros((4, 256), mx.bfloat16),
        mx.zeros((256, 4), mx.bfloat16),
    )
    released = transforms.release_producers(model, wrapped_only=True)
    assert released == 2
    assert not isinstance(model.layer.mlp, transforms._FusedMLP)
    assert not isinstance(model.layer.linear_attn.norm, transforms._DualGatedNorm)
    assert isinstance(model.layer.post_attention_layernorm, transforms._DualNorm)
    # Full release restores every remaining producer wrapper.
    released_all = transforms.release_producers(model)
    assert released_all >= 2
    assert not isinstance(model.layer.input_layernorm, transforms._DualNorm)
    assert not isinstance(model.layer.post_attention_layernorm, transforms._DualNorm)
    assert not isinstance(model.layer.linear_attn.norm, transforms._DualGatedNorm)


def test_dual_gated_norm_skips_sigmoid_and_mismatched_dtypes():
    class _SigmoidNorm(nn.Module):
        def __init__(self, dim=128, activation="sigmoid"):
            super().__init__()
            self.weight = mx.ones((dim,), mx.bfloat16)
            self.eps = 1e-6
            self.activation = activation

        def __call__(self, x, gate=None):
            y = mx.fast.rms_norm(x, self.weight, self.eps)
            if gate is None:
                return y
            return y * (
                mx.sigmoid(gate) if self.activation == "sigmoid" else nn.silu(gate)
            )

    class Glm5NextRMSNormGated(nn.Module):
        def __init__(self, dim=128):
            super().__init__()
            self.weight = mx.ones((dim,), mx.bfloat16)
            self.eps = 1e-6

        def __call__(self, x, gate=None):
            y = mx.fast.rms_norm(x, self.weight, self.eps)
            return y if gate is None else y * mx.sigmoid(gate)

    class _Block(nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.linear_attn = nn.Module()
            self.linear_attn.norm = norm
            self.linear_attn.out_proj = _oqh_linear(256, 256, block=128, seed=3)

    # Sigmoid-gated norms (Qwen4ExpRMSNormGated default & Glm5NextRMSNormGated)
    # must NOT be rebased onto the SiLU-only fast.gnorm_had kernel.
    sig_model = _Block(_SigmoidNorm(128, activation="sigmoid"))
    assert transforms.install_producers(sig_model) == 0
    assert not isinstance(sig_model.linear_attn.norm, transforms._DualGatedNorm)

    glm_model = _Block(Glm5NextRMSNormGated(128))
    assert transforms.install_producers(glm_model) == 0
    assert not isinstance(glm_model.linear_attn.norm, transforms._DualGatedNorm)

    # SiLU gated norm rebases, and falls back cleanly on fp32 gate or wrong head_dim.
    silu_model = _Block(_SigmoidNorm(128, activation="silu"))
    assert transforms.install_producers(silu_model) == 1
    assert isinstance(silu_model.linear_attn.norm, transforms._DualGatedNorm)
    mx.random.seed(12)
    x_bf = (mx.random.normal((1, 2, 2, 128)) * 0.5).astype(mx.bfloat16)
    g_f32 = (mx.random.normal((1, 2, 2, 128)) * 0.5).astype(mx.float32)
    ref_f32 = mx.fast.rms_norm(
        x_bf, silu_model.linear_attn.norm.weight, 1e-6
    ) * nn.silu(g_f32)
    got_f32 = silu_model.linear_attn.norm(x_bf, g_f32)
    mx.eval(ref_f32, got_f32)
    assert mx.array_equal(got_f32, ref_f32).item()

    # Wrong head dim (4 x 64 == 256 != head_dim 128) also falls back safely.
    silu_model.linear_attn.norm.weight = mx.ones((64,), mx.bfloat16)
    x_64 = (mx.random.normal((1, 2, 4, 64)) * 0.5).astype(mx.bfloat16)
    g_64 = (mx.random.normal((1, 2, 4, 64)) * 0.5).astype(mx.bfloat16)
    got_64 = silu_model.linear_attn.norm(x_64, g_64)
    mx.eval(got_64)
    assert got_64.shape == (1, 2, 4, 64)


def test_fused_mlp_allowlists_qwen3_5_and_qwen3_next_mlps(monkeypatch):
    from mlx_lm.models import qwen3_5 as qwen3_5_lm
    from mlx_lm.models.qwen3_next import Qwen3NextMLP
    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeMLP

    assert Qwen3_5MoeMLP is Qwen3_5MLP
    assert qwen3_5_lm.MLP is Qwen3NextMLP

    for idx, mlp_cls in enumerate((Qwen3_5MLP, Qwen3NextMLP)):
        signs = _group_case(256, 128, 4, 128, seed=31 + idx, block=256)[0]["oqh_signs"]
        mlp = mlp_cls(256, 128)
        mlp.gate_proj = _oqh_linear(256, 128, block=256, seed=32 + idx, signs=signs)
        mlp.up_proj = _oqh_linear(256, 128, block=256, seed=33 + idx, signs=signs)
        mlp.down_proj = _oqh_linear(128, 256, block=128, seed=34 + idx)
        mx.eval(mlp.parameters())
        mx.random.seed(55 + idx)
        x_bf = (mx.random.normal((1, 2, 256)) * 0.5).astype(mx.bfloat16)
        x_f32 = x_bf.astype(mx.float32)
        ref_bf = mlp(x_bf)
        ref_f32 = mlp(x_f32)
        mx.eval(ref_bf, ref_f32)

        assert transforms.install_producers(mlp) == 1
        assert isinstance(mlp, transforms._FusedMLP)

        # Standalone MLP (no preceding _DualNorm): gate and up share one
        # block-256 rotation while down_proj fuses into act_pair_had (0
        # block-128 rotate calls).
        rotate_calls = []
        orig_rotate = fast.rotate
        monkeypatch.setattr(
            fast,
            "rotate",
            lambda *a, _c=rotate_calls, _fn=orig_rotate, **kw: _c.append(a)
            or _fn(*a, **kw),
        )
        transforms.clear()
        got_bf = mlp(x_bf)
        mx.eval(got_bf)
        assert len(rotate_calls) == 1 and rotate_calls[0][2] == 256
        monkeypatch.undo()

        got_f32 = mlp(x_f32)
        mx.eval(got_f32)
        for got, ref in ((got_bf, ref_bf), (got_f32, ref_f32)):
            err = float(
                mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()
            )
            scale = max(float(mx.abs(ref.astype(mx.float32)).max().item()), 1e-6)
            assert err / scale < 5e-2

        # Empty activation guard returns cleanly without calling _omlx_tx_act_pair.
        act_calls = []
        orig_act = mlp._omlx_tx_act_pair
        object.__setattr__(
            mlp,
            "_omlx_tx_act_pair",
            lambda *a, _c=act_calls, _fn=orig_act, **kw: _c.append(a) or _fn(*a, **kw),
        )
        empty = mx.zeros((0, 256), mx.bfloat16)
        out_empty = mlp(empty)
        mx.eval(out_empty)
        assert out_empty.shape == (0, 256)
        assert not act_calls

        # Release restores the exact concrete class so re-install succeeds.
        assert transforms.release_producers(mlp) == 1
        assert type(mlp) is mlp_cls
        assert transforms.install_producers(mlp) == 1
        assert isinstance(mlp, transforms._FusedMLP)


def test_dual_norm_skips_custom_rmsnorm_subclass():
    class _CenteredNorm(nn.RMSNorm):
        def __call__(self, x):
            return mx.fast.rms_norm(x, 1.0 + self.weight, self.eps)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 64, 4, 128, seed=41, block=256)[0]["oqh_signs"]
            self.input_layernorm = _CenteredNorm(256)
            self.input_layernorm.weight = mx.zeros((256,), mx.bfloat16)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = _oqh_linear(
                256, 64, block=256, seed=42, signs=signs
            )

    layer = _Layer()
    assert transforms.install_producers(layer) == 0
    assert not isinstance(layer.input_layernorm, transforms._DualNorm)


def test_install_load_hook_thread_safe(monkeypatch):
    def fresh_load(self, file_or_weights, strict: bool = True):
        return (self, file_or_weights, strict)

    monkeypatch.setattr(nn.Module, "load_weights", fresh_load)
    monkeypatch.setattr(oqh_loading, "_installed", False)

    # Confirm the lock exists and protects concurrent callers from double-wrapping.
    assert hasattr(oqh_loading, "_INSTALL_LOCK")
    barrier = threading.Barrier(4)

    def worker():
        barrier.wait()
        oqh_loading.install_load_hook()

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert getattr(fresh_load, "_omlx_oqh_load_hook", False)
    assert (
        fresh_load.__wrapped__.__code__
        is not oqh_loading._through_load_weights.__code__
    )


def test_format_written_oqh_runs_install_producers_and_stock_load_is_not_walked(
    tmp_path, monkeypatch
):
    ckpt_dir = tmp_path / "fmt_oqh"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {"model_type": "qwen4_exp_text"},
                "quantization": {"bits": 4, "group_size": 128, "mode": "oqh_affine"},
                "omlx_verification": {"version": 1, "verified": True},
                "omlx_quant_formats": {
                    "oqh_affine": {
                        "plugin": None,
                        "contract": 1,
                        "record": {
                            "transform": {
                                "version": 1,
                                "kind": "signed_wht",
                                "block": 256,
                            }
                        },
                    }
                },
            }
        )
    )
    tensors, _ = _group_case(256, 64, 4, 128, seed=7, block=256)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(256)
            self.input_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(256, 64, bias=False)
            self.post_attention_layernorm = nn.RMSNorm(256)
            self.post_attention_layernorm.weight = mx.ones((256,), mx.bfloat16)

    def fake_load(path):
        model = _Block()
        model.self_attn.q_proj = model.self_attn.q_proj.to_quantized(
            group_size=128, bits=4, mode="oqh_affine"
        )
        weights = [(f"self_attn.q_proj.{k}", v) for k, v in tensors.items()]
        model.load_weights(weights, strict=False)
        return model

    format_load.apply_format_load_patch()
    fake_mod = SimpleNamespace(__name__="mlx_vlm.utils", load_model=fake_load)
    install_load_hook()
    format_load._wrap_loader(fake_mod, "load_model")

    # Format-written oQh load keeps checkpoint.built intact (oqh.loading does NOT
    # overwrite FormatLinear) and automatically installs producers.
    model = fake_mod.load_model(ckpt_dir)
    assert isinstance(model.self_attn.q_proj, FormatLinear)
    assert isinstance(model.input_layernorm, transforms._DualNorm)

    # Plain stock checkpoint load does NOT call install_producers.
    stock_dir = tmp_path / "plain_stock"
    stock_dir.mkdir()
    (stock_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "llama", "quantization": {"bits": 4, "group_size": 64}}
        )
    )
    called = []
    monkeypatch.setattr(
        transforms, "install_producers", lambda m: called.append(m) or 0
    )

    def fake_stock_load(path):
        return _Block()

    stock_mod = SimpleNamespace(__name__="mlx_vlm.utils", load_model=fake_stock_load)
    format_load._wrap_loader(stock_mod, "load_model")
    stock_mod.load_model(stock_dir)
    assert not called


def test_oqh_refusals_bad_version_missing_native_and_tampered_tensors(
    tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="version 99"):
        oqh_loading.require_native({"omlx_oqh": {"version": 99}})

    monkeypatch.setattr(fast, "has_native", lambda: False)
    with pytest.raises(ValueError, match="native kernels"):
        oqh_loading.require_native({"omlx_oqh": {"version": 1}})
    monkeypatch.undo()

    pure = tmp_path / "bad_oqh"
    pure.mkdir()
    (pure / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {"model_type": "qwen4_exp_text"},
                "omlx_oqh": {"version": 1},
            }
        )
    )
    tensors, _ = _group_case(256, 64, 4, 128, seed=0)

    class _Pure(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 64, bias=False)

    install_load_hook()
    # Missing oqh_biases
    missing_biases = {f"proj.{k}": v for k, v in tensors.items() if k != "oqh_biases"}
    with format_load.loading(pure), pytest.raises(ValueError, match="oqh_biases"):
        _Pure().load_weights(list(missing_biases.items()), strict=True)

    # Tampered oqh_signs shape (invalid block 7)
    bad_signs = {f"proj.{k}": v for k, v in tensors.items()}
    bad_signs["proj.oqh_signs"] = mx.ones((3, 7), mx.bfloat16)
    with format_load.loading(pure), pytest.raises(ValueError):
        _Pure().load_weights(list(bad_signs.items()), strict=True)


def test_both_hook_installation_orders_bridge_and_fuse_identically(
    oqh_checkpoint, monkeypatch
):
    from mlx_vlm.utils import load_model

    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

    out, tokens = oqh_checkpoint
    configure_qwen4_exp_runtime(out, mode="resident", mtp_enabled=False)

    # Order 1: format_load already installed, then reinstall oqh load hook.
    format_load.apply_format_load_patch()
    orig_load_weights = nn.Module.load_weights
    monkeypatch.setattr(oqh_loading, "_installed", False)
    try:
        install_load_hook()
        m1 = load_model(out, lazy=False, strict=True)
        assert qwen35_moe_gate_up.apply_qwen35_moe_gate_up_fusion(m1) == 2

        # Order 2: oqh load hook already installed, then re-run format_load.
        install_load_hook()
        format_load.apply_format_load_patch()
        m2 = load_model(out, lazy=False, strict=True)
        assert qwen35_moe_gate_up.apply_qwen35_moe_gate_up_fusion(m2) == 2
    finally:
        nn.Module.load_weights = orig_load_weights

    for m in (m1, m2):
        assert sum(isinstance(x, FormatSwitchLinear) for _, x in m.named_modules()) >= 6
    l1, l2 = m1(tokens).logits, m2(tokens).logits
    mx.eval(l1, l2)
    assert mx.array_equal(l1, l2).item()


def test_stock_oqh_bridge_warms_format_linear_at_load(tmp_path, monkeypatch):
    monkeypatch.setattr(kernels, "_PROOFS", {})
    monkeypatch.setattr(kernels, "_RAW_KERNELS", {})
    pure = tmp_path / "stock_oqh_warm"
    pure.mkdir()
    (pure / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "dtype": "bfloat16",
                },
                "omlx_oqh": {"version": 1},
            }
        )
    )
    aff_t, _ = _group_case(256, 64, 4, 128, seed=11)
    row_t, _ = _row_case(256, 64, 4, seed=12)
    parts = [_group_case(256, 64, 4, 128, seed=20 + e)[0] for e in range(8)]
    sw_t = {
        "weight": mx.stack([p["weight"] for p in parts]),
        "oqh_scales": mx.stack([p["oqh_scales"] for p in parts]),
        "oqh_biases": mx.stack([p["oqh_biases"] for p in parts]),
        "oqh_signs": parts[0]["oqh_signs"],
    }
    weights = {
        **{f"dense.{k}": v for k, v in aff_t.items()},
        **{f"dense_row.{k}": v for k, v in row_t.items()},
        **{f"switch.{k}": v for k, v in sw_t.items()},
    }

    class _StockOqh(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = nn.Linear(256, 64, bias=False)
            self.dense_row = nn.Linear(256, 64, bias=False)
            self.switch = nn.Linear(256, 64, bias=False)

    install_load_hook()
    model = _StockOqh()
    with format_load.loading(pure):
        model.load_weights(list(weights.items()), strict=True)

    assert isinstance(model.dense, FormatLinear) and model.dense.mode == "oqh_affine"
    assert isinstance(model.dense_row, FormatLinear) and model.dense_row.mode == "oqh"
    assert (
        isinstance(model.switch, FormatSwitchLinear)
        and model.switch.mode == "oqh_affine"
    )

    linear.warm_model_dispatch(model, prefill_lengths=(32,), mtp_enabled=True)
    before = kernels.proof_count()

    for shape in ((1, 1, 256), (1, 4, 256), (1, 32, 256)):
        x = mx.zeros(shape, mx.bfloat16)
        y1 = model.dense(x)
        y2 = model.dense_row(x)
        mx.eval(y1, y2)
    ys = model.switch(
        mx.zeros((1, 1, 1, 256), mx.bfloat16), mx.zeros((1, 1), mx.uint32)
    )
    ys_sorted = model.switch(
        mx.zeros((32, 1, 256), mx.bfloat16),
        mx.zeros((32,), mx.uint32),
        sorted_indices=True,
    )
    mx.eval(ys, ys_sorted)
    assert kernels.proof_count() == before

    # Load-time warm failure must fail closed rather than silently swallowing.
    monkeypatch.setattr(
        format_load,
        "warm_layer",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("oqh warm boom")),
    )
    with (
        pytest.raises(RuntimeError, match="oqh warm boom"),
        format_load.loading(pure),
    ):
        _StockOqh().load_weights(list(weights.items()), strict=True)


def test_stock_oqh_bridge_survives_benign_model_config_override(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {"model_type": "qwen4_exp_text"},
                "omlx_oqh": {"version": 1},
            }
        )
    )
    with format_load.loading(tmp_path) as cp:
        cp.apply_model_config({"max_position_embeddings": 4096})
        assert cp._allow_stock_switch
        assert cp.verified
        assert cp.verified_modes == frozenset({"affine"})
        assert format_load._ported(cp)
        cp.apply_model_config({"omlx_oqh": {"version": 99}})
        assert not cp._allow_stock_switch
        assert not cp.verified
        assert cp.verified_modes == frozenset()
        assert not format_load._ported(cp)
    with format_load.loading(tmp_path) as cp:
        cp.apply_model_config({"model_type": "glm5_next"})
        assert not cp._allow_stock_switch
        assert not cp.verified
        assert cp.verified_modes == frozenset()
        assert not format_load._ported(cp)


def _assert_close_to_ref(got: mx.array, ref: mx.array, tol: float = 5e-2) -> None:
    mx.eval(got, ref)
    err = float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item())
    scale = max(float(mx.abs(ref.astype(mx.float32)).max().item()), 1e-6)
    assert err / scale < tol


def test_install_dense_mlp_skips_direct_array_param_mlp():
    """Review MEDIUM-1: single-arg MLP with direct mx.array param stays unfused."""

    class _ScaledDenseMLP(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=61, block=256)[0]["oqh_signs"]
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=62, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=63, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=64)
            self.global_scale = mx.full((1,), 0.5, mx.bfloat16)

        def __call__(self, x):
            return (
                self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
                * self.global_scale
            )

    mlp = _ScaledDenseMLP()
    mx.eval(mlp.parameters())
    assert transforms.install_producers(mlp) == 0
    assert not isinstance(mlp, transforms._FusedMLP)

    mx.random.seed(65)
    x_bf = (mx.random.normal((1, 2, 256)) * 0.5).astype(mx.bfloat16)
    got = mlp(x_bf)
    ref = (
        transforms.transform_reference(
            mlp.down_proj,
            nn.silu(transforms.transform_reference(mlp.gate_proj, x_bf))
            * transforms.transform_reference(mlp.up_proj, x_bf),
        )
        * mlp.global_scale
    )
    _assert_close_to_ref(got, ref)


def test_install_dense_mlp_skips_bailing_omlx_swiglu_limit():
    """Review MEDIUM-2: bailing_hybrid _omlx_swiglu_limit MLP stays unfused."""

    def clamped_swiglu(gate, up, limit):
        return mx.minimum(nn.silu(gate), limit) * mx.clip(up, -limit, limit)

    class _BailingMLP(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=66, block=256)[0]["oqh_signs"]
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=67, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=68, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=69)
            self._omlx_swiglu_limit = 5.0

        def __call__(self, x):
            return self.down_proj(
                clamped_swiglu(
                    self.gate_proj(x), self.up_proj(x), self._omlx_swiglu_limit
                )
            )

    mlp = _BailingMLP()
    mx.eval(mlp.parameters())
    assert transforms.install_producers(mlp) == 0
    assert not isinstance(mlp, transforms._FusedMLP)

    mx.random.seed(70)
    x_bf = (mx.random.normal((1, 2, 256)) * 5.0).astype(mx.bfloat16)
    got = mlp(x_bf)
    ref = transforms.transform_reference(
        mlp.down_proj,
        clamped_swiglu(
            transforms.transform_reference(mlp.gate_proj, x_bf),
            transforms.transform_reference(mlp.up_proj, x_bf),
            mlp._omlx_swiglu_limit,
        ),
    )
    _assert_close_to_ref(got, ref)


def test_install_dense_mlp_skips_negative_and_clamped_limits():
    """Review LOW-1 & allowlist ruling: negative, invalid, and clamped MLPs stay unfused."""

    class SwiGLU:
        def __init__(self, limit):
            self.limit = limit

        def __call__(self, x, gate):
            g = mx.minimum(gate, mx.array(self.limit, gate.dtype))
            u = mx.clip(
                x, -mx.array(self.limit, x.dtype), mx.array(self.limit, x.dtype)
            )
            return nn.silu(g) * u

    class _Glm5NextMLP(nn.Module):
        def __init__(self, limit):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=61, block=256)[0]["oqh_signs"]
            self.limit = limit
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=62, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=63, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=64)

        def __call__(self, x):
            gate = self.gate_proj(x)
            up = self.up_proj(x)
            if self.limit is not None:
                lim = mx.array(self.limit, gate.dtype)
                gate = mx.minimum(gate, lim)
                up = mx.clip(up, -lim, lim)
            return self.down_proj(nn.silu(gate) * up)

    for bad_limit in (
        -1.0,
        True,
        False,
        float("nan"),
        float("inf"),
        -float("inf"),
        "1",
    ):
        bad_mlp = _Glm5NextMLP(bad_limit)
        assert transforms.install_producers(bad_mlp) == 0
        assert not isinstance(bad_mlp, transforms._FusedMLP)
        bad_act_mlp = _Glm5NextMLP(None)
        bad_act_mlp.activation = SwiGLU(bad_limit)
        assert transforms.install_producers(bad_act_mlp) == 0
        assert not isinstance(bad_act_mlp, transforms._FusedMLP)

    # Even valid positive limit on non-allowlisted Glm5NextMLP stays unfused and exact.
    glm = _Glm5NextMLP(1.0)
    mx.eval(glm.parameters())
    assert transforms.install_producers(glm) == 0
    assert not isinstance(glm, transforms._FusedMLP)

    mx.random.seed(77)
    x_bf = (mx.random.normal((1, 2, 256)) * 5.0).astype(mx.bfloat16)
    g_ref = transforms.transform_reference(glm.gate_proj, x_bf)
    u_ref = transforms.transform_reference(glm.up_proj, x_bf)
    lim = mx.array(1.0, g_ref.dtype)
    ref_bf = transforms.transform_reference(
        glm.down_proj, nn.silu(mx.minimum(g_ref, lim)) * mx.clip(u_ref, -lim, lim)
    )
    _assert_close_to_ref(glm(x_bf), ref_bf)


def test_install_dense_mlp_skips_zero_and_nonzero_swiglu_limit():
    """Review LOW-2: swiglu_limit == 0.0 (falsy) and non-zero stay unfused."""

    class _VisionLikeMLP(nn.Module):
        def __init__(self, swiglu_limit):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=71, block=256)[0]["oqh_signs"]
            self.swiglu_limit = swiglu_limit
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=72, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=73, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=74)

        def __call__(self, x):
            gate = self.gate_proj(x)
            up = self.up_proj(x)
            if self.swiglu_limit is not None:
                lim = mx.array(self.swiglu_limit, up.dtype)
                up = mx.clip(up, -lim, lim)
            return self.down_proj(nn.silu(gate) * up)

    for limit in (0.0, 7.0):
        vision_like = _VisionLikeMLP(limit)
        assert transforms.install_producers(vision_like) == 0
        assert not isinstance(vision_like, transforms._FusedMLP)


def test_install_dense_mlp_skips_subclasses_and_spoofed_names():
    """Lead ruling: exact type match only; subclasses and name-spoofed classes stay unfused."""
    from mlx_lm.models.qwen3_next import Qwen3NextMLP
    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP

    def _wire(mlp, seed):
        signs = _group_case(256, 128, 4, 128, seed=seed, block=256)[0]["oqh_signs"]
        mlp.gate_proj = _oqh_linear(256, 128, block=256, seed=seed + 1, signs=signs)
        mlp.up_proj = _oqh_linear(256, 128, block=256, seed=seed + 2, signs=signs)
        mlp.down_proj = _oqh_linear(128, 256, block=128, seed=seed + 3)
        return mlp

    class _SubQwen35MLP(Qwen3_5MLP):
        pass

    class _ScaledSubQwen35MLP(Qwen3_5MLP):
        def __init__(self, dim, hidden_dim):
            super().__init__(dim, hidden_dim)
            self.global_scale = mx.full((1,), 0.25, mx.bfloat16)

        def __call__(self, x):
            return super().__call__(x) * self.global_scale

    class _SubQwen3NextMLP(Qwen3NextMLP):
        pass

    class _SpoofedMLP(nn.Module):
        def __init__(self):
            super().__init__()
            _wire(self, 120)

        def __call__(self, x):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    _SpoofedMLP.__module__ = Qwen3_5MLP.__module__
    _SpoofedMLP.__qualname__ = Qwen3_5MLP.__qualname__

    for sub in (
        _wire(_SubQwen35MLP(256, 128), 110),
        _wire(_SubQwen3NextMLP(256, 128), 115),
        _SpoofedMLP(),
    ):
        assert transforms.install_producers(sub) == 0
        assert not isinstance(sub, transforms._FusedMLP)

    scaled_sub = _wire(_ScaledSubQwen35MLP(256, 128), 125)
    mx.eval(scaled_sub.parameters())
    assert transforms.install_producers(scaled_sub) == 0
    assert not isinstance(scaled_sub, transforms._FusedMLP)

    mx.random.seed(129)
    x_bf = (mx.random.normal((1, 2, 256)) * 0.5).astype(mx.bfloat16)
    ref_scaled = (
        transforms.transform_reference(
            scaled_sub.down_proj,
            nn.silu(transforms.transform_reference(scaled_sub.gate_proj, x_bf))
            * transforms.transform_reference(scaled_sub.up_proj, x_bf),
        )
        * scaled_sub.global_scale
    )
    _assert_close_to_ref(scaled_sub(x_bf), ref_scaled)


def test_install_dense_mlp_drops_attribute_heuristics_and_dead_act_fn():
    """Review NIT & allowlist ruling: dead act_fn heuristic removed; custom act_fn stays unfused."""
    assert not hasattr(transforms, "_DENSE_MLP_CHILDREN")
    assert not hasattr(transforms, "_is_single_arg_swiglu_mlp")

    class _ActFnMLP(nn.Module):
        def __init__(self, act_fn):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=81, block=256)[0]["oqh_signs"]
            self.act_fn = act_fn
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=82, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=83, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=84)

        def __call__(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    silu_attr = _ActFnMLP(nn.silu)
    mx.eval(silu_attr.parameters())
    assert transforms.install_producers(silu_attr) == 0
    assert not isinstance(silu_attr, transforms._FusedMLP)

    mx.random.seed(85)
    x_bf = (mx.random.normal((1, 2, 256)) * 0.5).astype(mx.bfloat16)
    ref_silu = transforms.transform_reference(
        silu_attr.down_proj,
        nn.silu(transforms.transform_reference(silu_attr.gate_proj, x_bf))
        * transforms.transform_reference(silu_attr.up_proj, x_bf),
    )
    _assert_close_to_ref(silu_attr(x_bf), ref_silu)


def test_install_dense_mlp_skips_multi_arg_merger_bare_and_gelu():
    """Non-allowlisted multi-arg, merger, bare, and GELU MLPs stay unfused and exact."""

    class _InklingSharedExpertsDense(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=71, block=256)[0]["oqh_signs"]
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=72, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=73, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=74)

        def __call__(self, x, gamma):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x) * gamma)

    class _ActFnMLP(nn.Module):
        def __init__(self, act_fn):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=81, block=256)[0]["oqh_signs"]
            self.act_fn = act_fn
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=82, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=83, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=84)

        def __call__(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _HardcodedGeluMLP(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=85, block=256)[0]["oqh_signs"]
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=86, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=87, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=88)

        def __call__(self, x):
            return self.down_proj(nn.gelu(self.gate_proj(x)) * self.up_proj(x))

    class _DefaultExtraArgMLP(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=89, block=256)[0]["oqh_signs"]
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=90, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=91, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=92)

        def __call__(self, x, mask=None):
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _VarArgsMLP(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=93, block=256)[0]["oqh_signs"]
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=94, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=95, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=96)

        def __call__(self, *args):
            x = args[0]
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MergerMLP(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 128, 4, 128, seed=97, block=256)[0]["oqh_signs"]
            self.proj = nn.Linear(256, 256, bias=False)
            self.gate_proj = _oqh_linear(256, 128, block=256, seed=98, signs=signs)
            self.up_proj = _oqh_linear(256, 128, block=256, seed=99, signs=signs)
            self.down_proj = _oqh_linear(128, 256, block=128, seed=100)

        def __call__(self, x):
            x = self.proj(x)
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    mx.random.seed(77)
    x_bf = (mx.random.normal((1, 2, 256)) * 5.0).astype(mx.bfloat16)

    # Multi-arg InklingSharedExpertsDense stays unfused while preserving norm readers.
    class _BlockWithInkling(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(256)
            self.post_attention_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.mlp = _InklingSharedExpertsDense()

    blk = _BlockWithInkling()
    mx.eval(blk.parameters())
    assert transforms.install_producers(blk) == 1
    assert isinstance(blk.post_attention_layernorm, transforms._DualNorm)
    assert not isinstance(blk.mlp, transforms._FusedMLP)
    gamma = mx.full((1, 2, 128), 0.5, mx.bfloat16)
    y_ink = blk.mlp(x_bf, gamma)
    ref_ink = transforms.transform_reference(
        blk.mlp.down_proj,
        nn.silu(transforms.transform_reference(blk.mlp.gate_proj, x_bf))
        * transforms.transform_reference(blk.mlp.up_proj, x_bf)
        * gamma,
    )
    assert y_ink.shape == (1, 2, 256)
    _assert_close_to_ref(y_ink, ref_ink)

    for skipped in (_DefaultExtraArgMLP(), _VarArgsMLP()):
        assert transforms.install_producers(skipped) == 0
        assert not isinstance(skipped, transforms._FusedMLP)

    merger = _MergerMLP()
    mx.eval(merger.parameters())
    assert transforms.install_producers(merger) == 0
    assert not isinstance(merger, transforms._FusedMLP)
    x_proj = merger.proj(x_bf)
    ref_merger = transforms.transform_reference(
        merger.down_proj,
        nn.silu(transforms.transform_reference(merger.gate_proj, x_proj))
        * transforms.transform_reference(merger.up_proj, x_proj),
    )
    _assert_close_to_ref(merger(x_bf), ref_merger)

    bare = nn.Module()
    signs = _group_case(256, 128, 4, 128, seed=101, block=256)[0]["oqh_signs"]
    bare.gate_proj = _oqh_linear(256, 128, block=256, seed=102, signs=signs)
    bare.up_proj = _oqh_linear(256, 128, block=256, seed=103, signs=signs)
    bare.down_proj = _oqh_linear(128, 256, block=128, seed=104)
    assert transforms.install_producers(bare) == 0
    assert not isinstance(bare, transforms._FusedMLP)

    for gelu_mlp in (_ActFnMLP(nn.gelu), _HardcodedGeluMLP()):
        mx.eval(gelu_mlp.parameters())
        assert transforms.install_producers(gelu_mlp) == 0
        assert not isinstance(gelu_mlp, transforms._FusedMLP)
        ref_gelu = transforms.transform_reference(
            gelu_mlp.down_proj,
            nn.gelu(transforms.transform_reference(gelu_mlp.gate_proj, x_bf))
            * transforms.transform_reference(gelu_mlp.up_proj, x_bf),
        )
        _assert_close_to_ref(gelu_mlp(x_bf), ref_gelu)


def test_dual_norms_skip_empty_and_clear_stale_handoff_on_fallback():
    class _GatedNorm(nn.Module):
        def __init__(self, dim=128):
            super().__init__()
            self.weight = mx.ones((dim,), mx.bfloat16)
            self.eps = 1e-6

        def __call__(self, x, gate=None):
            y = mx.fast.rms_norm(x, self.weight, self.eps)
            return y if gate is None else y * nn.silu(gate)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            signs = _group_case(256, 64, 4, 128, seed=111, block=256)[0]["oqh_signs"]
            self.input_layernorm = nn.RMSNorm(256)
            self.input_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = _oqh_linear(
                256, 64, block=256, seed=112, signs=signs
            )
            self.linear_attn.norm = _GatedNorm(128)
            self.linear_attn.out_proj = _oqh_linear(256, 256, block=128, seed=113)

    blk = _Block()
    mx.eval(blk.parameters())
    assert transforms.install_producers(blk) == 2
    norm = blk.input_layernorm
    gnorm = blk.linear_attn.norm
    assert isinstance(norm, transforms._DualNorm)
    assert isinstance(gnorm, transforms._DualGatedNorm)

    # _DualNorm skips empty inputs without calling _omlx_tx_rmsnorm.
    rms_calls = []
    orig_rms = norm._omlx_tx_rmsnorm
    object.__setattr__(
        norm,
        "_omlx_tx_rmsnorm",
        lambda *a, **kw: rms_calls.append(a) or orig_rms(*a, **kw),
    )
    empty_norm = norm(mx.zeros((0, 256), mx.bfloat16))
    mx.eval(empty_norm)
    assert empty_norm.shape == (0, 256)
    assert not rms_calls

    # _DualGatedNorm skips empty inputs without calling _omlx_tx_gated_norm.
    gnorm_calls = []
    orig_gnorm = gnorm._omlx_tx_gated_norm
    object.__setattr__(
        gnorm,
        "_omlx_tx_gated_norm",
        lambda *a, **kw: gnorm_calls.append(a) or orig_gnorm(*a, **kw),
    )
    empty_x = mx.zeros((0, 1, 2, 128), mx.bfloat16)
    empty_g = mx.zeros((0, 1, 2, 128), mx.bfloat16)
    empty_out = gnorm(empty_x, empty_g)
    mx.eval(empty_out)
    assert empty_out.shape == (0, 1, 2, 128)
    assert not gnorm_calls

    # Stale matching handoff is cleared on fallback (gate=None, mismatched dtype,
    # and empty input), while an unrelated handoff key stays intact.
    mx.random.seed(114)
    h = (mx.random.normal((1, 2, 2, 128)) * 0.5).astype(mx.bfloat16)
    g = (mx.random.normal((1, 2, 2, 128)) * 0.5).astype(mx.bfloat16)
    key = gnorm._omlx_tx_handoff_key

    for fallback_call in (
        lambda: gnorm(h, None),
        lambda: gnorm(h, g.astype(mx.float32)),
        lambda: gnorm(empty_x, empty_g),
    ):
        transforms.clear()
        plain = gnorm(h, g)
        mx.eval(plain)
        fallback_out = fallback_call()
        mx.eval(fallback_out)
        assert transforms.take(key, plain.reshape(1, 2, 256)) is None

    transforms.clear()
    # Value-equal but distinct tuple object must still clear stale handoff (==, not is).
    equal_key = tuple(list(key))
    assert equal_key == key and equal_key is not key
    transforms.hand_off(equal_key, mx.ones((1, 2, 256), mx.bfloat16))
    gnorm(h, None)
    assert transforms.take(key, mx.zeros((1, 2, 256), mx.bfloat16)) is None

    transforms.clear()
    other_key = ("unrelated_handoff",)
    transforms.hand_off(other_key, mx.ones((1, 2, 256), mx.bfloat16))
    gnorm(h, None)
    assert transforms.take(other_key, mx.zeros((1, 2, 256), mx.bfloat16)) is not None
    transforms.clear()


def test_stock_oqh_qwen35_dense_loads_format_layers_and_installs_transforms(tmp_path):
    """P2.3: stock oQh4 (oqh_affine) and oQh3 (oqh row-scale) dense qwen3_5
    checkpoints load oQh targets as FormatLinear + transforms.install_producers
    and affine siblings as FormatLinear/FormatEmbedding (P2.3 evidence; the
    family is verified in P3.2)."""
    from mlx_vlm.models.qwen3_5 import language as q35

    from omlx.formats.linear import FormatEmbedding

    assert isinstance(oqh_loading.OQH_PORTED, frozenset)
    assert set(oqh_loading.OQH_PORTED) == {"qwen4_exp", "qwen3_5"}
    format_load.apply_format_load_patch()
    install_load_hook()

    gdn_args = SimpleNamespace(
        hidden_size=256,
        linear_num_value_heads=8,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )

    class _DenseQ35(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(256)
            self.input_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.linear_attn = q35.Qwen3_5GatedDeltaNet(gdn_args)
            self.linear_attn.set_dtype(mx.bfloat16)
            self.post_attention_layernorm = nn.RMSNorm(256)
            self.post_attention_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.mlp = q35.Qwen3_5MLP(256, 256)

    def _make_tensors(k_dim, n_dim, bits, gs, seed, signs=None):
        if gs:
            t, _ = _group_case(k_dim, n_dim, bits, gs, seed=seed, block=256)
        else:
            t, _ = _row_case(k_dim, n_dim, bits, seed=seed, block=256)
        if signs is not None:
            t["oqh_signs"] = mx.array(signs)
        return t

    cases = (
        ("oqh4", "oqh_affine", 4, 128),
        ("oqh3", "oqh", 3, 0),
    )
    for tag, expected_mode, bits, gs in cases:
        ckpt_dir = tmp_path / f"qwen35_dense_{tag}"
        ckpt_dir.mkdir()
        cfg = {
            "model_type": "qwen3_5",
            "text_config": {"model_type": "qwen3_5_text"},
            "omlx_oqh": {"version": 1},
            "quantization": {"bits": 4, "group_size": 64},
        }
        (ckpt_dir / "config.json").write_text(json.dumps(cfg))
        assert format_load.ported_family(cfg) is True
        assert _verified_format_family(cfg) is True
        assert oq._unverified_family(cfg) is None

        in_signs = _make_tensors(256, 256, bits, gs, seed=101)["oqh_signs"]
        post_signs = _make_tensors(256, 256, bits, gs, seed=102)["oqh_signs"]

        model = _DenseQ35()
        mx.eval(model.parameters())
        base_weights = dict(tree_flatten(model.parameters()))

        target_specs = (
            ("linear_attn.in_proj_qkv", 103, in_signs),
            ("linear_attn.in_proj_z", 104, in_signs),
            ("linear_attn.in_proj_b", 105, in_signs),
            ("linear_attn.in_proj_a", 106, in_signs),
            ("linear_attn.out_proj", 107, None),
            ("mlp.gate_proj", 108, post_signs),
            ("mlp.up_proj", 109, post_signs),
            ("mlp.down_proj", 110, None),
        )
        for prefix, seed, signs in target_specs:
            orig_w = base_weights.pop(f"{prefix}.weight")
            n_dim, k_dim = int(orig_w.shape[0]), int(orig_w.shape[1])
            tensors = _make_tensors(k_dim, n_dim, bits, gs, seed, signs)
            for k_name, val in tensors.items():
                base_weights[f"{prefix}.{k_name}"] = val

        with format_load.loading(ckpt_dir) as cp:
            assert format_load._ported(cp) is True
            cp.apply_model_config({"max_position_embeddings": 4096})
            assert cp._allow_stock_switch is True
            assert cp.verified is True
            lm_head = nn.Linear(256, 64, bias=False).to_quantized(group_size=64, bits=4)
            embed = nn.Embedding(64, 256).to_quantized(group_size=64, bits=4)
            model.load_weights(list(base_weights.items()), strict=True)
            assert cp.verified_modes == frozenset({"affine", "oqh", "oqh_affine"})

        assert type(lm_head) is FormatLinear
        assert isinstance(lm_head.fmt, affine.AffineFormat)
        assert type(embed) is FormatEmbedding
        assert not any(isinstance(m, OQH_MODULES) for _, m in model.named_modules())

        for target in (
            model.linear_attn.in_proj_qkv,
            model.linear_attn.in_proj_z,
            model.linear_attn.in_proj_b,
            model.linear_attn.in_proj_a,
            model.linear_attn.out_proj,
            model.mlp.gate_proj,
            model.mlp.up_proj,
            model.mlp.down_proj,
        ):
            assert isinstance(target, FormatLinear)
            assert target.fmt.mode == expected_mode
            assert target.bits == bits
            assert target.group_size == gs

        assert isinstance(model.input_layernorm, transforms._DualNorm)
        assert isinstance(model.post_attention_layernorm, transforms._DualNorm)
        assert isinstance(model.linear_attn.norm, transforms._DualGatedNorm)
        assert isinstance(model.mlp, transforms._FusedMLP)

        x = (mx.random.normal((1, 2, 256)) * 0.25).astype(mx.bfloat16)
        transforms.clear()
        y_mlp = model.mlp(model.post_attention_layernorm(x))
        mx.eval(y_mlp)
        assert y_mlp.shape == (1, 2, 256)
        assert mx.isfinite(y_mlp).all().item()
        transforms.clear()


def test_stock_oqh_qwen35_moe_stays_on_upstream_oqh_modules(tmp_path):
    """P2.3: qwen3_5_moe and non-ported qwen3_5 variants stay on upstream
    OqhAffineLinear."""
    assert "qwen3_5_moe" not in oqh_loading.OQH_PORTED
    tensors, _ = _group_case(256, 64, 4, 128, seed=17)
    weights = [(f"proj.{k}", v) for k, v in tensors.items()]

    class _StockSingle(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 64, bias=False)

    install_load_hook()
    configs = (
        ("moe_plain", {"model_type": "qwen3_5_moe", "omlx_oqh": {"version": 1}}),
        (
            "moe_vlm",
            {
                "model_type": "qwen3_5_moe",
                "text_config": {"model_type": "qwen3_5_moe_text"},
                "omlx_oqh": {"version": 1},
            },
        ),
        (
            "mismatched_text",
            {
                "model_type": "qwen3_5",
                "text_config": {"model_type": "qwen3_5_moe_text"},
                "omlx_oqh": {"version": 1},
            },
        ),
        (
            "custom_model_file",
            {
                "model_type": "qwen3_5",
                "model_file": "custom.py",
                "omlx_oqh": {"version": 1},
            },
        ),
    )
    for tag, cfg in configs:
        ckpt_dir = tmp_path / f"stock_{tag}"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text(json.dumps(cfg))
        assert format_load.ported_family(cfg) is False
        if tag.startswith("moe_"):
            assert _verified_format_family(cfg) is False

        model = _StockSingle()
        with format_load.loading(ckpt_dir) as cp:
            model.load_weights(weights, strict=True)
            assert cp.verified is False
        assert isinstance(model.proj, OqhAffineLinear)
        assert not isinstance(model.proj, FormatLinear)


def test_format_module_public_validation_refuses_corrupt_tensors():
    assert not hasattr(oqh_loading, "_format_module")
    row_tensors, _ = _row_case(256, 64, 3, seed=21, block=256)
    grp_tensors, _ = _group_case(256, 64, 4, 128, seed=22)

    with testing.verified("qwen4_exp"):
        valid_row = oqh_loading.format_module(
            "proj", {f"proj.{k}": v for k, v in row_tensors.items()}
        )
        assert isinstance(valid_row, FormatLinear)
        assert valid_row.mode == "oqh"
        assert valid_row.fmt.block == 256
        assert valid_row._placeholders == {}

        valid_grp = oqh_loading.format_module(
            "proj", {f"proj.{k}": v for k, v in grp_tensors.items()}
        )
        assert isinstance(valid_grp, FormatLinear)
        assert valid_grp.mode == "oqh_affine"
        assert valid_grp.fmt.block == 128
        assert valid_grp._placeholders == {}

        base_row = {f"proj.{k}": v for k, v in row_tensors.items()}
        base_grp = {f"proj.{k}": v for k, v in grp_tensors.items()}
        base_row_3d = {
            "proj.weight": mx.stack([base_row["proj.weight"], base_row["proj.weight"]]),
            "proj.rscale": mx.stack([base_row["proj.rscale"], base_row["proj.rscale"]]),
            "proj.oqh_signs": base_row["proj.oqh_signs"],
        }

        valid_row_bias = oqh_loading.format_module(
            "proj", {**base_row, "proj.bias": mx.zeros((64,), mx.bfloat16)}
        )
        assert isinstance(valid_row_bias, FormatLinear)
        assert valid_row_bias["bias"].shape == (64,)

        valid_3d_bias = oqh_loading.format_module(
            "proj", {**base_row_3d, "proj.bias": mx.zeros((2, 64), mx.bfloat16)}
        )
        assert isinstance(valid_3d_bias, FormatSwitchLinear)
        assert valid_3d_bias["bias"].shape == (2, 64)

        bad_cases = [
            (
                "missing_signs",
                {k: v for k, v in base_row.items() if k != "proj.oqh_signs"},
            ),
            ("signs_1d", {**base_row, "proj.oqh_signs": mx.ones((256,), mx.bfloat16)}),
            (
                "signs_3d",
                {**base_row, "proj.oqh_signs": mx.ones((1, 1, 256), mx.bfloat16)},
            ),
            (
                "signs_block_7",
                {**base_row, "proj.oqh_signs": mx.ones((3, 7), mx.bfloat16)},
            ),
            (
                "signs_block_64",
                {**base_row, "proj.oqh_signs": mx.ones((4, 64), mx.bfloat16)},
            ),
            ("signs_int8", {**base_row, "proj.oqh_signs": mx.ones((1, 256), mx.int8)}),
            (
                "weight_non_uint32",
                {
                    **base_row,
                    "proj.weight": mx.zeros(base_row["proj.weight"].shape, mx.int32),
                },
            ),
            (
                "weight_4d",
                {**base_row, "proj.weight": base_row["proj.weight"][None, None]},
            ),
            (
                "weight_zero_experts",
                {
                    **base_row,
                    "proj.weight": mx.zeros((0, 64, 24), mx.uint32),
                    "proj.rscale": mx.zeros((0, 64), mx.bfloat16),
                },
            ),
            (
                "unsupported_bits_7",
                {**base_row, "proj.weight": mx.zeros((64, 256 * 7 // 32), mx.uint32)},
            ),
            (
                "rscale_wrong_shape",
                {**base_row, "proj.rscale": mx.ones((63,), mx.bfloat16)},
            ),
            ("rscale_int32", {**base_row, "proj.rscale": mx.ones((64,), mx.int32)}),
            (
                "missing_rscale",
                {k: v for k, v in base_row.items() if k != "proj.rscale"},
            ),
            (
                "mixed_rscale_and_scales",
                {**base_grp, "proj.rscale": base_row["proj.rscale"]},
            ),
            (
                "missing_oqh_biases",
                {k: v for k, v in base_grp.items() if k != "proj.oqh_biases"},
            ),
            (
                "biases_without_scales",
                {**base_row, "proj.oqh_biases": base_grp["proj.oqh_biases"]},
            ),
            (
                "scales_zero_last_dim",
                {**base_grp, "proj.oqh_scales": mx.zeros((64, 0), mx.bfloat16)},
            ),
            (
                "bias_wrong_shape",
                {**base_row, "proj.bias": mx.zeros((63,), mx.bfloat16)},
            ),
            (
                "bias_int32",
                {**base_row, "proj.bias": mx.zeros((64,), mx.int32)},
            ),
            (
                "bias_non_array",
                {**base_row, "proj.bias": [0.0] * 64},
            ),
            (
                "bias_3d_wrong_rank",
                {**base_row_3d, "proj.bias": mx.zeros((64,), mx.bfloat16)},
            ),
        ]
        for _label, tensors in bad_cases:
            with pytest.raises(ValueError), testing.no_dot_defects():
                oqh_loading.format_module("proj", tensors)


def test_verified_format_family_single_node_v41_and_tp_isolation(tmp_path):
    assert set(oqh_loading.OQH_PORTED) == {"qwen4_exp", "qwen3_5"}
    assert set(oqh_loading.OQH_SINGLE_NODE_PORTED) == {"deepseek_v41"}
    assert _verified_format_family({"model_type": "deepseek_v41"}) is False
    assert (
        _verified_format_family({"model_type": "deepseek_v41"}, single_node=True)
        is True
    )
    assert (
        _verified_format_family(
            {"text_config": {"model_type": "deepseek_v41_text"}}, single_node=True
        )
        is True
    )
    assert _verified_format_family({"model_type": "glm5_next"}) is False
    assert (
        _verified_format_family({"model_type": "glm5_next"}, single_node=True) is False
    )
    assert _verified_format_family({"model_type": "qwen4_exp"}) is True
    assert _verified_format_family({"model_type": "qwen3_5"}) is True
    assert _verified_format_family({"model_type": "qwen3_5_moe"}) is False
    assert (
        _verified_format_family({"model_type": "qwen3_5_moe"}, single_node=True)
        is False
    )
    v41_oqh = {"model_type": "deepseek_v41", "omlx_oqh": {"version": 1}}
    assert format_load._oqh_stock_allowed(v41_oqh, None) is True
    assert format_load._oqh_stock_allowed(v41_oqh, "mxfp8") is False
    with format_load.sharded_loading(tmp_path, "tp"):
        assert format_load._oqh_stock_allowed(v41_oqh, None) is False
    assert (
        format_load._oqh_stock_allowed(
            {"model_type": "qwen3_5_moe", "omlx_oqh": {"version": 1}}, None
        )
        is False
    )
    assert (
        format_load._oqh_stock_allowed(
            {"model_type": "glm5_next", "omlx_oqh": {"version": 1}}, None
        )
        is False
    )
    assert "deepseek_v41" not in oq._QUANT_FORMAT_VERIFIED
    assert "deepseek_v41_text" not in oq._QUANT_FORMAT_VERIFIED
    assert "deepseek_v41" not in {fam for fam, _ in format_load.PLUGIN_ALLOWLIST}


def test_qwen35_plugin_admitted_and_decision_models_stay_off_oqh_bridge(tmp_path):
    """P3.2: qwen3_5+oqel is admitted at load (PLUGIN_ALLOWLIST and
    _QUANT_FORMAT_VERIFIED), while clef/d3/openjev decision models stay off
    both the stock switch and the oQh format bridge."""
    from omlx.model_discovery import (
        CLEF_HEAD_CONFIG,
        CLEF_HEAD_WEIGHTS,
        D3_DECISION_CONFIG,
        D3_FORMAT_ID,
        D3_READOUT_WEIGHTS,
    )

    assert set(format_load.PORTED) == {"qwen4_exp", "qwen3_5", "deepseek_v41"}
    assert set(format_load.PLUGIN_ALLOWLIST) == {
        ("qwen4_exp", "oqel"),
        ("qwen3_5", "oqel"),
    }
    assert set(oq._QUANT_FORMAT_VERIFIED) == {
        ("qwen4_exp", "qwen4_exp_text"),
        ("qwen3_5", "qwen3_5_text"),
        ("qwen3_5",),
    }

    plugin_cfg = {
        "model_type": "qwen3_5",
        "text_config": {"model_type": "qwen3_5_text"},
        "omlx_quant_formats": {"oqel": {}},
    }
    assert oq._unverified_family(plugin_cfg) is None
    plugin_dir = tmp_path / "qwen35_plugin"
    plugin_dir.mkdir()
    (plugin_dir / "config.json").write_text(json.dumps(plugin_cfg))
    for loader in ("vlm", "batched"):
        format_load.check_engine_loader(plugin_dir, loader)
        with format_load.loading(plugin_dir) as checkpoint:
            assert checkpoint.verified is True

    tensors, _ = _group_case(256, 64, 4, 128, seed=29)
    weights = [(f"proj.{k}", v) for k, v in tensors.items()]

    class _StockSingle(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(256, 64, bias=False)

    oqh_cfg = {
        "model_type": "qwen3_5",
        "omlx_oqh": {"version": 1},
        "quantization": {"bits": 4, "group_size": 64},
    }
    clef = tmp_path / "clef_oqh"
    clef.mkdir()
    (clef / "config.json").write_text(json.dumps(oqh_cfg))
    (clef / CLEF_HEAD_WEIGHTS).write_bytes(b"")
    (clef / CLEF_HEAD_CONFIG).write_text("{}")

    d3 = tmp_path / "d3_oqh"
    d3.mkdir()
    (d3 / "config.json").write_text(json.dumps(oqh_cfg))
    (d3 / D3_READOUT_WEIGHTS).write_bytes(b"")
    (d3 / D3_DECISION_CONFIG).write_text(json.dumps({"format_id": D3_FORMAT_ID}))

    openjev = tmp_path / "openjev_oqh"
    (openjev / "helper").mkdir(parents=True)
    (openjev / "config.json").write_text(json.dumps(oqh_cfg))
    (openjev / "helper" / "shim.py").write_text("")

    openjev_hyphen = tmp_path / "openjev_oqh_hyphen"
    (openjev_hyphen / "helper").mkdir(parents=True)
    (openjev_hyphen / "config.json").write_text(
        json.dumps({**oqh_cfg, "model_type": "Qwen3-5"})
    )
    (openjev_hyphen / "helper" / "shim.py").write_text("")

    install_load_hook()
    for decision_dir in (clef, d3, openjev, openjev_hyphen):
        assert format_load._ported(format_load._Checkpoint(decision_dir)) is False
        model = _StockSingle()
        with format_load.loading(decision_dir) as cp:
            assert cp.verified is False
            model.load_weights(weights, strict=True)
            assert cp.verified is False
        assert isinstance(model.proj, OqhAffineLinear)
        assert not isinstance(model.proj, FormatLinear)

    # suspend_stock_switch also keeps plain qwen3_5 oQh on upstream modules.
    plain = tmp_path / "plain_oqh_suspended"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps(oqh_cfg))
    model = _StockSingle()
    with format_load.suspend_stock_switch(), format_load.loading(plain) as cp:
        assert cp.verified is False
        model.load_weights(weights, strict=True)
        assert cp.verified is False
    assert isinstance(model.proj, OqhAffineLinear)
    assert not isinstance(model.proj, FormatLinear)

    named = tmp_path / "openjev-oqh-4bit"
    named.mkdir()
    (named / "config.json").write_text(json.dumps(oqh_cfg))
    model = _StockSingle()
    with format_load.loading(named) as cp:
        assert cp.verified is True
        assert format_load._ported(cp) is True
        model.load_weights(weights, strict=True)
    assert isinstance(model.proj, FormatLinear)


def _fast_oqh_linear(
    fmt, k: int, n: int, bits: int, gs: int, block: int, seed: int, signs=None
):
    from omlx.oqh import format as oqh_format

    mx.random.seed(seed)
    packed = mx.random.randint(0, 1 << 30, (n, k * bits // 32), dtype=mx.uint32)
    if signs is None:
        signs = (
            mx.array(oqh_format.make_signs(f"w_{seed}_{k}_{n}", k))
            .reshape(-1, block)
            .astype(mx.bfloat16)
        )
    else:
        signs = mx.array(signs)
    if fmt is oqh.OQH_AFFINE:
        scales = mx.random.uniform(0.01, 0.04, (n, k // gs)).astype(mx.bfloat16)
        biases = mx.random.uniform(-0.04, 0.04, (n, k // gs)).astype(mx.bfloat16)
        tensors = {
            "weight": packed,
            "oqh_scales": scales,
            "oqh_biases": biases,
            "oqh_signs": signs,
        }
    else:
        rscale = mx.random.uniform(0.01, 0.04, (n,)).astype(mx.bfloat16)
        tensors = {
            "weight": packed,
            "rscale": rscale,
            "oqh_signs": signs,
        }
    reader = copy.copy(fmt)
    reader.block = block
    with testing.verified("example"):
        return FormatLinear(reader, bits, gs, k, tensors)


def _fp32_plain_linear_ref(layer, x):
    bound = transforms.bind(layer)
    assert bound is not None
    w_plain = transforms.inverse_weight(layer._decoded(), *bound)
    return x.astype(mx.float32) @ w_plain.T


@pytest.mark.parametrize(
    "order",
    [("transforms", "swiglu"), ("swiglu", "transforms")],
)
def test_verify_feed_forward_runs_transforms_fused_mlp_and_skips_extra_rotate(
    monkeypatch, order
):
    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    from omlx.patches import qwen35_verify_qmm

    # Unwrap to the base class method so both patch orders start clean.
    base_ff = Qwen3_5BatchInvariantForward._feed_forward
    while hasattr(base_ff, "__wrapped__"):
        base_ff = base_ff.__wrapped__
    monkeypatch.setattr(Qwen3_5BatchInvariantForward, "_feed_forward", base_ff)

    signs_mlp = _group_case(256, 128, 4, 128, seed=41, block=256)[0]["oqh_signs"]
    mlp = Qwen3_5MLP(256, 128)
    mlp.gate_proj = _oqh_linear(256, 128, block=256, seed=42, signs=signs_mlp)
    mlp.up_proj = _oqh_linear(256, 128, block=256, seed=43, signs=signs_mlp)
    mlp.down_proj = _oqh_linear(128, 256, block=128, seed=44)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(256)
            self.post_attention_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.mlp = mlp

    block = _Block()
    mx.eval(block.parameters())

    for step in order:
        if step == "transforms":
            assert transforms.install_producers(block) == 2
            assert transforms._patch_verify_feed_forward() is True
        else:
            qwen35_verify_qmm._patch_verify_swiglu()

    patched_ff = Qwen3_5BatchInvariantForward._feed_forward
    assert getattr(patched_ff, "_omlx_formats_fused_mlp", False) is True
    assert getattr(patched_ff, "_omlx_sg8_swiglu", False) is True
    # Idempotence after both patches are installed in either order.
    assert transforms._patch_verify_feed_forward() is True
    qwen35_verify_qmm._patch_verify_swiglu()
    assert Qwen3_5BatchInvariantForward._feed_forward is patched_ff

    assert isinstance(block.post_attention_layernorm, transforms._DualNorm)
    assert isinstance(block.mlp, transforms._FusedMLP)

    mx.random.seed(51)
    x = (mx.random.normal((1, 4, 256)) * 0.5).astype(mx.bfloat16)
    mx.eval(x)

    normed_ref = mx.fast.rms_norm(
        x.astype(mx.float32),
        block.post_attention_layernorm.weight.astype(mx.float32),
        block.post_attention_layernorm.eps,
    )
    g_ref = _fp32_plain_linear_ref(block.mlp.gate_proj, normed_ref)
    u_ref = _fp32_plain_linear_ref(block.mlp.up_proj, normed_ref)
    w_down = transforms.inverse_weight(
        block.mlp.down_proj._decoded(), *transforms.bind(block.mlp.down_proj)
    )
    want = (nn.silu(g_ref) * u_ref) @ w_down.T
    mx.eval(want)

    rotate_calls = []
    orig_rotate = fast.rotate
    monkeypatch.setattr(
        fast, "rotate", lambda *a, **kw: rotate_calls.append(a) or orig_rotate(*a, **kw)
    )

    qwen35_verify_qmm.set_verify_qmm_armed(True)
    try:
        transforms.clear()
        normed = block.post_attention_layernorm(x)
        got = Qwen3_5BatchInvariantForward()._feed_forward(block.mlp, normed)
        mx.eval(got)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
        transforms.clear()

    assert rotate_calls == []
    diff = mx.abs(got.astype(mx.float32) - want)
    scale = max(float(mx.abs(want).max().item()), 1e-6)
    assert float(diff.max().item()) / scale < 5e-2


def test_patch_verify_feed_forward_is_thread_safe(monkeypatch):
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    def bare(self, feed_forward, x):
        return "stock"

    monkeypatch.setattr(Qwen3_5BatchInvariantForward, "_feed_forward", bare)
    barrier = threading.Barrier(4)

    def worker():
        barrier.wait()
        return transforms._patch_verify_feed_forward()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [f.result() for f in [pool.submit(worker) for _ in range(4)]]
    assert results == [True, True, True, True]
    wrapped = Qwen3_5BatchInvariantForward._feed_forward
    assert getattr(wrapped, "_omlx_formats_fused_mlp", False) is True
    assert wrapped.__wrapped__ is bare
    assert wrapped(None, lambda x: "called", None) == "stock"


@pytest.mark.parametrize(
    "patcher_name",
    ["moe_router", "verify_qmm", "routed_decode", "oqh_runtime", "transforms"],
)
def test_verify_patchers_share_one_lock(monkeypatch, patcher_name):
    importlib.import_module("mlx_vlm.models.qwen3_5_moe.language")
    importlib.import_module("omlx.patches.row_exact_qmv")
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    from omlx.oqh import runtime as oqh_runtime
    from omlx.patches import qwen35_moe_routed_decode as routed
    from omlx.patches import qwen35_moe_router, qwen35_verify_qmm

    def bare_ff(self, feed_forward, x):
        return feed_forward(x)

    monkeypatch.setattr(Qwen3_5BatchInvariantForward, "_feed_forward", bare_ff)
    if patcher_name == "oqh_runtime":
        monkeypatch.setattr(
            Qwen3_5BatchInvariantForward, "__call__", lambda self, *a, **kw: None
        )
        monkeypatch.setattr(
            Qwen3_5BatchInvariantForward,
            "_switch_glu",
            lambda self, m, x, idx: None,
        )

    def _run_routed_decode():
        routed._ensure_verify_window_patch(object)

    if patcher_name == "moe_router":
        patcher = qwen35_moe_router._ensure_vlm_verify_patch
    elif patcher_name == "verify_qmm":
        patcher = qwen35_verify_qmm._patch_verify_swiglu
    elif patcher_name == "routed_decode":
        patcher = _run_routed_decode
    elif patcher_name == "oqh_runtime":
        patcher = oqh_runtime._patch_verifier
    else:
        patcher = transforms._patch_verify_feed_forward
    errors: list[Exception] = []

    def run():
        try:
            patcher()
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=run)
    with transforms._VERIFY_PATCH_LOCK:
        t.start()
        t.join(0.5)
        assert t.is_alive(), f"{patcher_name} bypassed _VERIFY_PATCH_LOCK"
        assert Qwen3_5BatchInvariantForward._feed_forward is bare_ff

        def other_ff(self, feed_forward, x):
            return "other"

        Qwen3_5BatchInvariantForward._feed_forward = other_ff
    t.join(5.0)
    assert not t.is_alive()
    assert errors == []
    assert Qwen3_5BatchInvariantForward._feed_forward.__wrapped__ is other_ff


def test_gdn_verify_fused_keeps_recurrence_with_dual_gated_norm(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5 import language as q35
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    from omlx.patches import qwen35_gdn_prework, qwen35_gdn_verify_fused

    args = SimpleNamespace(
        hidden_size=256,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
    )
    mx.random.seed(77)
    gdn = q35.Qwen3_5GatedDeltaNet(args)
    gdn.set_dtype(mx.bfloat16)
    gdn.out_proj = _oqh_linear(512, 256, bits=4, gs=128, block=256, seed=78)
    gdn.eval()

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = gdn

    wrapper = _Layer()
    assert transforms.install_producers(wrapper) == 1
    assert isinstance(gdn.norm, transforms._DualGatedNorm)
    assert isinstance(gdn.norm, q35.Qwen3_5RMSNormGated)
    mx.eval(wrapper.parameters())

    cls = q35.Qwen3_5GatedDeltaNet
    _restore_gdn_prework_hooks(
        monkeypatch, cls, Qwen3_5BatchInvariantForward, qwen35_gdn_prework
    )
    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()

    seq = 4
    mx.random.seed(79)
    blocks = [
        (mx.random.normal((1, seq, 256)) * 0.25).astype(mx.bfloat16) for _ in range(2)
    ]
    init_conv = (mx.random.normal((1, 3, gdn.conv_dim)) * 0.25).astype(mx.bfloat16)
    init_state = mx.random.normal((1, 4, 128, 128)) * 0.01
    mx.eval(*blocks, init_conv, init_state)

    # Eligibility split: _DualGatedNorm declines fused norm-gate, keeps recurrence.
    probe_cache = ArraysCache(size=2)
    probe_cache[0], probe_cache[1] = init_conv, init_state
    probe_tx = start_speculative_cache([probe_cache], seq)
    try:
        q_probe = mx.zeros((1, seq, 2, 128), mx.bfloat16)
        assert qwen35_gdn_verify_fused.recurrence_eligible(
            gdn, q_probe, probe_cache, seq
        )
        assert not qwen35_gdn_verify_fused.fused_eligible(
            gdn, q_probe, probe_cache, seq
        )
    finally:
        probe_tx.abort()

    # Serial 1-token reference across block 0 (keep 2) then block 1 (keep 3).
    serial_cache = ArraysCache(size=2)
    serial_cache[0], serial_cache[1] = init_conv, init_state
    serial_outs = []
    for block_idx, keep in ((0, 2), (1, 3)):
        step_outs = []
        step_cache = copy.deepcopy(serial_cache)
        for t in range(seq):
            transforms.clear()
            y_t = gdn(blocks[block_idx][:, t : t + 1, :], cache=step_cache)
            mx.eval(y_t, step_cache.state)
            step_outs.append(y_t)
            if t + 1 == keep:
                serial_cache = copy.deepcopy(step_cache)
        serial_outs.append(mx.concatenate(step_outs, axis=1))

    replays = []
    orig_kernel = qwen35_gdn_verify_fused._kernel
    monkeypatch.setattr(
        qwen35_gdn_verify_fused,
        "_kernel",
        lambda main, replay: replays.append((main, replay))
        or orig_kernel(main, replay),
    )
    norm_gate_calls = []
    orig_norm_gate = qwen35_gdn_verify_fused._norm_gate_kernel
    monkeypatch.setattr(
        qwen35_gdn_verify_fused,
        "_norm_gate_kernel",
        lambda eps: norm_gate_calls.append(eps) or orig_norm_gate(eps),
    )
    rotate_calls = []
    orig_rotate = fast.rotate
    monkeypatch.setattr(
        fast, "rotate", lambda *a, **kw: rotate_calls.append(a) or orig_rotate(*a, **kw)
    )

    cache = ArraysCache(size=2)
    cache[0], cache[1] = init_conv, init_state
    verifier = Qwen3_5BatchInvariantForward()

    replay_eligible_calls = []
    orig_replay_eligible = qwen35_gdn_verify_fused.replay_eligible

    def _count_replay_eligible(*a, **kw):
        replay_eligible_calls.append(1)
        return orig_replay_eligible(*a, **kw)

    monkeypatch.setattr(
        qwen35_gdn_verify_fused, "replay_eligible", _count_replay_eligible
    )

    # Rollback test (keep 0) restores conv and recurrent state bit-for-bit.
    transforms.clear()
    tx_rb = start_speculative_cache([cache], seq)
    out_rb = verifier._gated_delta(gdn, blocks[0], None, cache)
    mx.eval(out_rb)
    tx_rb.commit([0])
    mx.eval(cache[0], cache[1])
    assert mx.array_equal(cache[0].view(mx.uint16), init_conv.view(mx.uint16)).item()
    assert mx.array_equal(cache[1].view(mx.uint32), init_state.view(mx.uint32)).item()

    # Two chained verify blocks: block 1 folds block 0's pending replay in registers.
    for block_idx, keep in ((0, 2), (1, 3)):
        transforms.clear()
        tx = start_speculative_cache([cache], seq)
        got = verifier._gated_delta(gdn, blocks[block_idx], None, cache)
        mx.eval(got)
        tx.commit([keep])
        mx.eval(cache[0], cache[1])
        diff = mx.abs(
            got.astype(mx.float32) - serial_outs[block_idx].astype(mx.float32)
        )
        scale = max(
            float(mx.abs(serial_outs[block_idx].astype(mx.float32)).max().item()), 1e-6
        )
        assert float(diff.max().item()) / scale < 5e-2

    assert len(replay_eligible_calls) == 3
    assert (True, False) in replays
    assert (True, True) in replays
    assert norm_gate_calls == []
    assert rotate_calls == []
    assert mx.array_equal(
        cache[0].view(mx.uint16), serial_cache[0].view(mx.uint16)
    ).item()
    assert mx.array_equal(
        cache[1].view(mx.uint32), serial_cache[1].view(mx.uint32)
    ).item()
    transforms.clear()


@pytest.mark.parametrize(
    "fmt,bits,gs",
    [(oqh.OQH_AFFINE, 4, 128), (oqh.OQH_AFFINE, 5, 128), (oqh.OQH, 3, 0)],
)
def test_27b_n48_and_k6144_k17408_dual_norm_and_gated_norm_exactness(
    monkeypatch, fmt, bits, gs
):
    from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP, Qwen3_5RMSNormGated
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    from omlx.oqh import format as oqh_format

    def _assert_close(got, want, label):
        mx.eval(got, want)
        diff = mx.abs(got.astype(mx.float32) - want.astype(mx.float32))
        scale = max(float(mx.abs(want.astype(mx.float32)).max().item()), 1e-6)
        assert (
            float(diff.max().item()) / scale < 5e-2
        ), f"{label}: rel_err={float(diff.max().item()) / scale:.4f}"

    signs_5120 = (
        mx.array(oqh_format.make_signs("27b_5120", 5120))
        .reshape(-1, 256)
        .astype(mx.bfloat16)
    )
    signs_6144 = (
        mx.array(oqh_format.make_signs("27b_6144", 6144))
        .reshape(-1, 256)
        .astype(mx.bfloat16)
    )
    signs_17408 = (
        mx.array(oqh_format.make_signs("27b_17408", 17408))
        .reshape(-1, 256)
        .astype(mx.bfloat16)
    )

    # Group 1: GDN input_layernorm -> in_proj_{qkv,z,b,a} (incl. N=48) + GDN norm -> out_proj (K=6144)
    class _GdnMixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkv = _fast_oqh_linear(
                fmt, 5120, 10240, bits, gs, 256, 101, signs_5120
            )
            self.in_proj_z = _fast_oqh_linear(
                fmt, 5120, 6144, bits, gs, 256, 102, signs_5120
            )
            self.in_proj_b = _fast_oqh_linear(
                fmt, 5120, 48, bits, gs, 256, 103, signs_5120
            )
            self.in_proj_a = _fast_oqh_linear(
                fmt, 5120, 48, bits, gs, 256, 104, signs_5120
            )
            self.norm = Qwen3_5RMSNormGated(128, eps=1e-6)
            self.norm.weight = mx.ones((128,), mx.bfloat16)
            self.out_proj = _fast_oqh_linear(
                fmt, 6144, 5120, bits, gs, 256, 105, signs_6144
            )

    class _GdnBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(5120)
            self.input_layernorm.weight = mx.ones((5120,), mx.bfloat16)
            self.linear_attn = _GdnMixer()

    gdn_blk = _GdnBlock()
    assert transforms.install_producers(gdn_blk) == 2
    assert isinstance(gdn_blk.input_layernorm, transforms._DualNorm)
    assert isinstance(gdn_blk.linear_attn.norm, transforms._DualGatedNorm)

    rotate_calls = []
    orig_rotate = fast.rotate
    monkeypatch.setattr(
        fast, "rotate", lambda *a, **kw: rotate_calls.append(a) or orig_rotate(*a, **kw)
    )

    mx.random.seed(201)
    for rows in (1, 4):
        x = (mx.random.normal((1, rows, 5120)) * 0.25).astype(mx.bfloat16)
        h = (mx.random.normal((1, rows, 48, 128)) * 0.25).astype(mx.bfloat16)
        z = (mx.random.normal((1, rows, 48, 128)) * 0.25).astype(mx.bfloat16)
        mx.eval(x, h, z)

        transforms.clear()
        normed = gdn_blk.input_layernorm(x)
        normed_fp32 = mx.fast.rms_norm(
            x.astype(mx.float32),
            gdn_blk.input_layernorm.weight.astype(mx.float32),
            gdn_blk.input_layernorm.eps,
        )
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
            proj = getattr(gdn_blk.linear_attn, name)
            _assert_close(
                proj(normed),
                _fp32_plain_linear_ref(proj, normed_fp32),
                f"{name}_m{rows}",
            )
        gn_out = gdn_blk.linear_attn.norm(h, z).reshape(1, rows, 6144)
        gn_ref = (
            mx.fast.rms_norm(
                h.astype(mx.float32),
                gdn_blk.linear_attn.norm.weight.astype(mx.float32),
                gdn_blk.linear_attn.norm.eps,
            )
            * nn.silu(z.astype(mx.float32))
        ).reshape(1, rows, 6144)
        _assert_close(
            gdn_blk.linear_attn.out_proj(gn_out),
            _fp32_plain_linear_ref(gdn_blk.linear_attn.out_proj, gn_ref),
            f"out_proj_m{rows}",
        )
    assert rotate_calls == []
    del gdn_blk

    # Group 2: Attn input_layernorm -> q/k/v_proj (K=5120) + o_proj (K=6144, standalone rotate)
    class _AttnMixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = _fast_oqh_linear(
                fmt, 5120, 12288, bits, gs, 256, 106, signs_5120
            )
            self.k_proj = _fast_oqh_linear(
                fmt, 5120, 1024, bits, gs, 256, 107, signs_5120
            )
            self.v_proj = _fast_oqh_linear(
                fmt, 5120, 1024, bits, gs, 256, 108, signs_5120
            )
            self.o_proj = _fast_oqh_linear(
                fmt, 6144, 5120, bits, gs, 256, 109, signs_6144
            )

    class _AttnBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(5120)
            self.input_layernorm.weight = mx.ones((5120,), mx.bfloat16)
            self.self_attn = _AttnMixer()

    attn_blk = _AttnBlock()
    assert transforms.install_producers(attn_blk) == 1
    assert isinstance(attn_blk.input_layernorm, transforms._DualNorm)

    x_attn = (mx.random.normal((1, 2, 5120)) * 0.25).astype(mx.bfloat16)
    x_o = (mx.random.normal((1, 2, 6144)) * 0.25).astype(mx.bfloat16)
    mx.eval(x_attn, x_o)
    transforms.clear()
    normed_a = attn_blk.input_layernorm(x_attn)
    normed_a_fp32 = mx.fast.rms_norm(
        x_attn.astype(mx.float32),
        attn_blk.input_layernorm.weight.astype(mx.float32),
        attn_blk.input_layernorm.eps,
    )
    for name in ("q_proj", "k_proj", "v_proj"):
        proj = getattr(attn_blk.self_attn, name)
        _assert_close(proj(normed_a), _fp32_plain_linear_ref(proj, normed_a_fp32), name)
    assert rotate_calls == []
    _assert_close(
        attn_blk.self_attn.o_proj(x_o),
        _fp32_plain_linear_ref(attn_blk.self_attn.o_proj, x_o),
        "o_proj",
    )
    assert len(rotate_calls) == 1
    rotate_calls.clear()
    del attn_blk

    # Group 3: MLP post_attention_layernorm -> gate/up (17408x5120) + down (5120x17408, b=256)
    mlp = Qwen3_5MLP(5120, 17408)
    mlp.gate_proj = _fast_oqh_linear(fmt, 5120, 17408, bits, gs, 256, 110, signs_5120)
    mlp.up_proj = _fast_oqh_linear(fmt, 5120, 17408, bits, gs, 256, 111, signs_5120)
    mlp.down_proj = _fast_oqh_linear(fmt, 17408, 5120, bits, gs, 256, 112, signs_17408)

    class _MlpBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(5120)
            self.post_attention_layernorm.weight = mx.ones((5120,), mx.bfloat16)
            self.mlp = mlp

    mlp_blk = _MlpBlock()
    assert transforms.install_producers(mlp_blk) == 2
    assert isinstance(mlp_blk.post_attention_layernorm, transforms._DualNorm)
    assert isinstance(mlp_blk.mlp, transforms._FusedMLP)

    x_mlp = (mx.random.normal((1, 2, 5120)) * 0.25).astype(mx.bfloat16)
    mx.eval(x_mlp)
    transforms.clear()
    normed_m = mlp_blk.post_attention_layernorm(x_mlp)
    got_mlp = Qwen3_5BatchInvariantForward()._feed_forward(mlp_blk.mlp, normed_m)
    normed_m_fp32 = mx.fast.rms_norm(
        x_mlp.astype(mx.float32),
        mlp_blk.post_attention_layernorm.weight.astype(mx.float32),
        mlp_blk.post_attention_layernorm.eps,
    )
    g_fp32 = _fp32_plain_linear_ref(mlp_blk.mlp.gate_proj, normed_m_fp32)
    u_fp32 = _fp32_plain_linear_ref(mlp_blk.mlp.up_proj, normed_m_fp32)
    want_mlp = _fp32_plain_linear_ref(mlp_blk.mlp.down_proj, nn.silu(g_fp32) * u_fp32)
    _assert_close(got_mlp, want_mlp, "mlp_27b")
    assert rotate_calls == []
    transforms.clear()


@pytest.mark.parametrize(
    "fmt,bits,gs",
    [(oqh.OQH_AFFINE, 4, 128), (oqh.OQH, 3, 0)],
)
def test_transformed_format_linear_fast_matches_reference_and_uses_memo(
    monkeypatch, fmt, bits, gs
):
    from omlx.custom_kernels.quant_matmul import fast as qm_fast
    from omlx.formats import linear as format_linear

    if not qm_fast.has_symbol("FormatLinearFast"):
        pytest.skip("requires native FormatLinearFast")

    k, n = 256, 64
    if gs > 0:
        tensors, _ = _group_case(k, n, bits, gs, seed=41, block=256)
    else:
        tensors, _ = _row_case(k, n, bits, seed=42, block=256)
    with testing.verified("example"):
        layer = FormatLinear(fmt, bits, gs, k, tensors)
    assert type(layer) is format_linear._TransformedFormatLinear

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(k)
            self.input_layernorm.weight = mx.ones((k,), mx.bfloat16)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = layer

    blk = _Block()
    assert transforms.install_producers(blk) == 1
    assert isinstance(blk.input_layernorm, transforms._DualNorm)
    mx.eval(blk.parameters())

    mx.random.seed(91)
    x1 = (mx.random.normal((1, 1, k)) * 0.25).astype(mx.bfloat16)
    x4 = (mx.random.normal((1, 4, k)) * 0.25).astype(mx.bfloat16)
    mx.eval(x1, x4)

    # Warm both 1-row and multi-row routes and capture unaccelerated references.
    transforms.clear()
    n1 = blk.input_layernorm(x1)
    n4 = blk.input_layernorm(x4)
    y1_cold = layer(n1)
    y4_cold = layer(n4)
    mx.eval(y1_cold, y4_cold)

    kept = layer.__dict__[format_linear._KEPT]
    assert layer._fast is None and layer._fast2 is None
    assert kept._tx_dot is not None
    assert kept._tx_dense is not None

    # Unaccelerated reference with fast dispatchers cleared.
    saved_dot, saved_dense = kept._tx_dot, kept._tx_dense
    kept._tx_dot = None
    kept._tx_dense = None
    transforms.clear()
    unaccel1 = FormatLinear.__call__(layer, transforms.prepare_bound(kept.tx, n1))
    unaccel4 = FormatLinear.__call__(layer, transforms.prepare_bound(kept.tx, n4))
    mx.eval(unaccel1, unaccel4)
    kept._tx_dot, kept._tx_dense = saved_dot, saved_dense

    # Warm calls must replay via FormatLinearFast without entering FormatLinear.__call__,
    # hit _DualNorm's memo with zero fast.rotate calls, and still rotate un-memoized inputs.
    rotate_calls = []
    orig_rotate = fast.rotate

    def _spy_rotate(*a, **kw):
        rotate_calls.append(a)
        return orig_rotate(*a, **kw)

    monkeypatch.setattr(fast, "rotate", _spy_rotate)
    with monkeypatch.context() as patch:
        patch.setattr(
            FormatLinear,
            "__call__",
            lambda self, z: pytest.fail(
                "warm transformed call missed FormatLinearFast"
            ),
        )
        transforms.clear()
        n1_m = blk.input_layernorm(x1)
        got1_memo = layer(n1_m)
        n4_m = blk.input_layernorm(x4)
        got4_memo = layer(n4_m)
        rx1 = transforms.recall(n1_m, kept.tx[2])
        rx4 = transforms.recall(n4_m, kept.tx[2])
        assert rx1 is not None and rx4 is not None
        got1_prep = layer._call_prepared(rx1)
        got4_prep = layer._call_prepared(rx4)
        mx.eval(got1_memo, got4_memo, got1_prep, got4_prep)
        assert rotate_calls == []

        # Standalone input (no memo) must still run prepare_bound -> fast.rotate.
        recall_calls = []
        orig_recall = transforms.recall

        def _spy_recall(*a, **kw):
            recall_calls.append(a)
            return orig_recall(*a, **kw)

        patch.setattr(transforms, "recall", _spy_recall)
        transforms.clear()
        got1_plain = layer(x1)
        mx.eval(got1_plain)
        assert len(rotate_calls) == 1
        assert len(recall_calls) == 1
        got1_again = layer(x1)
        mx.eval(got1_again)
        assert len(rotate_calls) == 1
        recall_calls.clear()
        transforms.clear()
        got4_plain = layer(x4)
        mx.eval(got4_plain)
        assert len(rotate_calls) == 2
        assert len(recall_calls) == 1

    assert mx.array_equal(got1_memo.view(mx.uint16), unaccel1.view(mx.uint16)).item()
    assert mx.array_equal(got1_prep.view(mx.uint16), unaccel1.view(mx.uint16)).item()
    assert mx.array_equal(got4_memo.view(mx.uint16), unaccel4.view(mx.uint16)).item()
    assert mx.array_equal(got4_prep.view(mx.uint16), unaccel4.view(mx.uint16)).item()
    ref1 = transforms.transform_reference(layer, x1)
    mx.eval(ref1)
    diff = mx.abs(got1_plain.astype(mx.float32) - ref1.astype(mx.float32))
    scale = max(float(mx.abs(ref1.astype(mx.float32)).max().item()), 1e-6)
    assert float(diff.max().item()) / scale < 5e-2

    # Concurrent threads hitting 1-row and 4-row shapes match bit-for-bit.
    def _worker(idx):
        transforms.clear()
        out = layer(x1 if idx % 2 == 0 else x4)
        mx.eval(out)
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = [f.result() for f in [pool.submit(_worker, i) for i in range(8)]]
    ref_x4 = layer(x4)
    mx.eval(ref_x4)
    for i, res in enumerate(results):
        expected_out = got1_plain if i % 2 == 0 else ref_x4
        assert mx.array_equal(res.view(mx.uint16), expected_out.view(mx.uint16)).item()

    # Mutating oqh_signs retires _KEPT and updates the served output.
    new_signs = -layer["oqh_signs"]
    layer["oqh_signs"] = new_signs
    assert format_linear._KEPT not in layer.__dict__
    transforms.clear()
    got_neg = layer(x1)
    ref_neg = transforms.transform_reference(layer, x1)
    mx.eval(got_neg, ref_neg)
    diff_neg = mx.abs(got_neg.astype(mx.float32) - ref_neg.astype(mx.float32))
    scale_neg = max(float(mx.abs(ref_neg.astype(mx.float32)).max().item()), 1e-6)
    assert float(diff_neg.max().item()) / scale_neg < 5e-2
    transforms.clear()

    # A dense-routed layer must bind _tx_dense even if the shared dot proof
    # already cached the same (shape, dtype) from another dot-routed layer.
    with testing.verified("qwen4_exp"):
        sibling = FormatLinear(fmt, bits, gs, k, dict(layer))
    sibling_kept = sibling._keep()
    sig4 = (x4.shape, x4.dtype)
    had_prev = (
        sibling_kept.plan is not None
        and sibling_kept.plan.proof._kept is not None
        and sig4 in sibling_kept.plan.proof._kept.graphs
    )
    prev_graph = (
        sibling_kept.plan.proof._kept.graphs.get(sig4)
        if sibling_kept.plan is not None and sibling_kept.plan.proof._kept is not None
        else None
    )
    try:
        if sibling_kept.plan is not None and sibling_kept.plan.proof._kept is not None:
            sibling_kept.plan.proof._kept.graphs[sig4] = lambda z, *ops: mx.zeros(
                (*z.shape[:-1], n), z.dtype
            )
        got_sib = sibling._call_prepared(x4)
        mx.eval(got_sib)
        assert sibling_kept._tx_dense is not None
        assert sibling_kept._tx_dot is None
    finally:
        if sibling_kept.plan is not None and sibling_kept.plan.proof._kept is not None:
            if had_prev:
                sibling_kept.plan.proof._kept.graphs[sig4] = prev_graph
            else:
                sibling_kept.plan.proof._kept.graphs.pop(sig4, None)


def test_transformed_sibling_binds_dot_replay():
    if not qm_fast.has_symbol("FormatLinearFast"):
        pytest.skip("requires native FormatLinearFast")

    k, n = 256, 64
    tensors, _ = _group_case(k, n, 4, 128, seed=43, block=256)
    with testing.fresh_proofs():
        with testing.verified("example"):
            a = FormatLinear(oqh.OQH_AFFINE, 4, 128, k, dict(tensors))
            b = FormatLinear(oqh.OQH_AFFINE, 4, 128, k, dict(tensors))
        x = (mx.random.normal((1, k)) * 0.25).astype(mx.bfloat16)
        mx.eval(x)
        mx.eval(a(x))
        mx.eval(b(x))
        assert b.__dict__[linear._KEPT]._tx_dot is not None


def _restore_gdn_prework_hooks(monkeypatch, cls, verifier, prework):
    monkeypatch.setattr(cls, "__call__", cls.__call__, raising=False)
    monkeypatch.setattr(cls, "_normalize_qk", cls._normalize_qk)
    monkeypatch.setattr(
        verifier,
        "_gated_delta",
        verifier._gated_delta,
        raising=False,
    )
    monkeypatch.setattr(
        verifier,
        "_normalize_gated_delta_qk",
        verifier.__dict__["_normalize_gated_delta_qk"],
    )
    monkeypatch.setattr(
        cls,
        "_omlx_gdn_prework_patched",
        getattr(cls, "_omlx_gdn_prework_patched", False),
        raising=False,
    )
    monkeypatch.setattr(prework, "_PATCHED", False)


def _restore_arrays_cache_replay_hooks(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache

    from omlx.patches import qwen35_gdn_verify_fused

    monkeypatch.setattr(ArraysCache, "_recorded_length", ArraysCache._recorded_length)
    monkeypatch.setattr(
        ArraysCache, "commit_speculation", ArraysCache.commit_speculation
    )
    monkeypatch.setattr(
        qwen35_gdn_verify_fused, "_PATCHED", qwen35_gdn_verify_fused._PATCHED
    )
    monkeypatch.setattr(
        qwen35_gdn_verify_fused, "_NORM_CLASS", qwen35_gdn_verify_fused._NORM_CLASS
    )


def test_apply_gdn_prework_patch_is_idempotent(monkeypatch):
    from mlx_vlm.models.qwen3_5 import language as q35
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    from omlx.patches import qwen35_gdn_prework

    cls = q35.Qwen3_5GatedDeltaNet
    verifier = Qwen3_5BatchInvariantForward
    _restore_gdn_prework_hooks(monkeypatch, cls, verifier, qwen35_gdn_prework)

    orig_call = getattr(cls.__call__, "_omlx_gdn_prework_original", cls.__call__)
    stock_verify = getattr(
        verifier._gated_delta, "_omlx_gdn_prework_original", verifier._gated_delta
    )
    cls.__call__ = orig_call
    verifier._gated_delta = stock_verify
    cls._omlx_gdn_prework_patched = False

    if cls.__dict__.get("_normalize_qk") is qwen35_gdn_prework._qwen35_normalize_qk:

        def _stock_norm(self, q, k):
            return q, k

        def _stock_verify_norm(layer, q, k):
            return q, k

        monkeypatch.setattr(cls, "_normalize_qk", _stock_norm)
        monkeypatch.setattr(
            verifier, "_normalize_gated_delta_qk", staticmethod(_stock_verify_norm)
        )

    orig_norm = cls._normalize_qk
    orig_verify_norm = verifier.__dict__["_normalize_gated_delta_qk"]
    with monkeypatch.context() as ctx:
        _restore_gdn_prework_hooks(ctx, cls, verifier, qwen35_gdn_prework)
        assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
        assert cls._normalize_qk is qwen35_gdn_prework._qwen35_normalize_qk
    assert cls._normalize_qk is orig_norm
    assert verifier.__dict__["_normalize_gated_delta_qk"] is orig_verify_norm
    assert cls.__call__ is orig_call
    assert verifier._gated_delta is stock_verify
    assert cls._omlx_gdn_prework_patched is False

    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    wrapped = cls.__call__
    wrapped_verify = verifier._gated_delta
    assert wrapped is not orig_call
    assert getattr(wrapped, "_omlx_gdn_prework_original", None) is orig_call
    assert wrapped_verify is not stock_verify
    assert getattr(wrapped_verify, "_omlx_gdn_prework_original", None) is stock_verify
    assert cls._omlx_gdn_prework_patched is True
    assert qwen35_gdn_prework._PATCHED is True

    replay_calls = []
    log_calls = []
    orig_replay = (
        qwen35_gdn_prework.qwen35_gdn_verify_fused.apply_arrays_cache_replay_patch
    )
    with monkeypatch.context() as spy:
        spy.setattr(
            qwen35_gdn_prework.qwen35_gdn_verify_fused,
            "apply_arrays_cache_replay_patch",
            lambda: (replay_calls.append(1), orig_replay())[1],
        )
        spy.setattr(
            qwen35_gdn_prework.logger,
            "info",
            lambda *a, **kw: log_calls.append(a),
        )
        cls._omlx_gdn_prework_patched = False
        spy.setattr(qwen35_gdn_prework, "_PATCHED", False)
        assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
        assert qwen35_gdn_prework._PATCHED is True
        assert cls._omlx_gdn_prework_patched is True
        assert replay_calls == [1]
        assert log_calls == []
    assert cls.__call__ is wrapped
    assert verifier._gated_delta is wrapped_verify

    verifier._gated_delta = stock_verify
    monkeypatch.setattr(qwen35_gdn_prework, "_PATCHED", False)
    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    assert qwen35_gdn_prework._PATCHED is True
    assert cls.__call__ is wrapped
    repaired_verify = verifier._gated_delta
    assert repaired_verify is not stock_verify
    assert getattr(repaired_verify, "_omlx_gdn_prework_original", None) is stock_verify

    cls.__call__ = orig_call
    cls._omlx_gdn_prework_patched = True
    monkeypatch.setattr(qwen35_gdn_prework, "_PATCHED", False)
    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    assert qwen35_gdn_prework._PATCHED is True
    assert cls.__call__ is not orig_call
    assert getattr(cls.__call__, "_omlx_gdn_prework_original", None) is orig_call
    assert verifier._gated_delta is repaired_verify
    assert (
        getattr(verifier._gated_delta, "_omlx_gdn_prework_original", None)
        is stock_verify
    )


def _unwrap_callable(fn):
    seen = set()
    while id(fn) not in seen:
        seen.add(id(fn))
        inner = getattr(fn, "__wrapped__", None)
        if inner is not None:
            fn = inner
            continue
        inner = getattr(fn, "_omlx_gdn_prework_original", None)
        if inner is not None:
            fn = inner
            continue
        break
    return fn


def test_gdn_call_wrappers_preserve_markers_and_idempotence(monkeypatch):
    from mlx_vlm.models.qwen3_5 import language as q35
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    from omlx.patches import qwen35_gdn_prework, qwen35_q4_mlp
    from omlx.prefill import packed

    cls = q35.Qwen3_5GatedDeltaNet
    verifier = Qwen3_5BatchInvariantForward
    _restore_gdn_prework_hooks(monkeypatch, cls, verifier, qwen35_gdn_prework)
    _restore_arrays_cache_replay_hooks(monkeypatch)

    orig_call = _unwrap_callable(cls.__call__)
    stock_verify = _unwrap_callable(verifier._gated_delta)

    def _reset():
        cls.__call__ = orig_call
        verifier._gated_delta = stock_verify
        cls._omlx_gdn_prework_patched = False
        qwen35_gdn_prework._PATCHED = False

    # (a) prework -> projection_hook -> reset _PATCHED -> prework
    _reset()
    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    prework_call = cls.__call__
    prework_verify = verifier._gated_delta
    assert getattr(prework_call, "__wrapped__", None) is orig_call
    assert getattr(prework_verify, "__wrapped__", None) is stock_verify

    qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook()
    hook_over_prework = cls.__call__
    assert hook_over_prework is not prework_call
    assert getattr(hook_over_prework, "__wrapped__", None) is prework_call
    assert getattr(hook_over_prework.__wrapped__, "__wrapped__", None) is orig_call
    assert hook_over_prework.__dict__.get("_omlx_gdn_projection_hook") is True
    assert hook_over_prework.__dict__.get("_omlx_gdn_prework_original") is orig_call

    qwen35_gdn_prework._PATCHED = False
    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    assert qwen35_gdn_prework._PATCHED is True
    assert cls.__call__ is hook_over_prework
    assert verifier._gated_delta is prework_verify

    # (b) projection_hook -> prework -> projection_hook
    _reset()
    qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook()
    hook_call = cls.__call__
    assert getattr(hook_call, "__wrapped__", None) is orig_call

    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    prework_over_hook = cls.__call__
    assert prework_over_hook is not hook_call
    assert getattr(prework_over_hook, "__wrapped__", None) is hook_call
    assert getattr(prework_over_hook.__wrapped__, "__wrapped__", None) is orig_call
    assert prework_over_hook.__dict__.get("_omlx_gdn_prework_original") is hook_call
    assert prework_over_hook.__dict__.get("_omlx_gdn_projection_hook") is True

    qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook()
    assert cls.__call__ is prework_over_hook

    # (c) prework -> _wrap_mixer(cls, ...) -> reset _PATCHED -> prework
    _reset()
    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    prework_call = cls.__call__
    prework_verify = verifier._gated_delta

    packed._wrap_mixer(cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs")
    packed_over_prework = cls.__call__
    assert packed_over_prework is not prework_call
    assert getattr(packed_over_prework, "__wrapped__", None) is prework_call
    assert getattr(packed_over_prework.__wrapped__, "__wrapped__", None) is orig_call
    assert packed_over_prework.__dict__.get("_omlx_packed_mixer") is True
    assert packed_over_prework.__dict__.get("_omlx_gdn_prework_original") is orig_call

    qwen35_gdn_prework._PATCHED = False
    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    assert qwen35_gdn_prework._PATCHED is True
    assert cls.__call__ is packed_over_prework
    assert verifier._gated_delta is prework_verify

    # Reverse packed order: _wrap_mixer -> prework -> _wrap_mixer
    _reset()
    packed._wrap_mixer(cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs")
    packed_call = cls.__call__
    assert getattr(packed_call, "__wrapped__", None) is orig_call

    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    prework_over_packed = cls.__call__
    assert prework_over_packed is not packed_call
    assert getattr(prework_over_packed, "__wrapped__", None) is packed_call
    assert prework_over_packed.__dict__.get("_omlx_packed_mixer") is True

    packed._wrap_mixer(cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs")
    assert cls.__call__ is prework_over_packed

    # (d) projection_hook -> _wrap_mixer -> projection_hook
    _reset()
    qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook()
    hook_call = cls.__call__
    assert getattr(hook_call, "__wrapped__", None) is orig_call

    packed._wrap_mixer(cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs")
    packed_over_hook = cls.__call__
    assert packed_over_hook is not hook_call
    assert getattr(packed_over_hook, "__wrapped__", None) is hook_call
    assert getattr(packed_over_hook.__wrapped__, "__wrapped__", None) is orig_call
    assert packed_over_hook.__dict__.get("_omlx_gdn_projection_hook") is True
    assert packed_over_hook.__dict__.get("_omlx_packed_mixer") is True

    qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook()
    assert cls.__call__ is packed_over_hook

    # (e) _wrap_mixer -> projection_hook -> _wrap_mixer
    _reset()
    packed._wrap_mixer(cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs")
    packed_call = cls.__call__
    assert getattr(packed_call, "__wrapped__", None) is orig_call

    qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook()
    hook_over_packed = cls.__call__
    assert hook_over_packed is not packed_call
    assert getattr(hook_over_packed, "__wrapped__", None) is packed_call
    assert getattr(hook_over_packed.__wrapped__, "__wrapped__", None) is orig_call
    assert hook_over_packed.__dict__.get("_omlx_gdn_projection_hook") is True
    assert hook_over_packed.__dict__.get("_omlx_packed_mixer") is True

    packed._wrap_mixer(cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs")
    assert cls.__call__ is hook_over_packed

    # Concurrent multi-thread application across all three patchers + replay patch.
    from mlx_vlm.models.cache import ArraysCache

    from omlx.patches import qwen35_gdn_verify_fused

    _reset()
    orig_recorded = _unwrap_callable(ArraysCache._recorded_length)
    orig_commit = _unwrap_callable(ArraysCache.commit_speculation)
    ArraysCache._recorded_length = orig_recorded
    ArraysCache.commit_speculation = orig_commit
    qwen35_gdn_verify_fused._PATCHED = False
    barrier = threading.Barrier(4)

    def _run(fn):
        barrier.wait(timeout=5.0)
        return fn()

    tasks = (
        qwen35_gdn_prework.apply_qwen35_gdn_prework_patch,
        qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook,
        lambda: packed._wrap_mixer(cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs"),
        qwen35_gdn_prework.apply_qwen35_gdn_prework_patch,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run, fn) for fn in tasks]
        for fut in futs:
            fut.result(timeout=10.0)

    final_call = cls.__call__
    assert final_call.__dict__.get("_omlx_gdn_prework_original") is not None
    assert final_call.__dict__.get("_omlx_gdn_projection_hook") is True
    assert final_call.__dict__.get("_omlx_packed_mixer") is True
    depth = 0
    cur = final_call
    while cur is not orig_call:
        depth += 1
        assert depth <= 3
        cur = cur.__wrapped__
    assert depth == 3
    assert verifier._gated_delta.__wrapped__ is stock_verify
    assert ArraysCache._recorded_length.__wrapped__ is orig_recorded
    assert ArraysCache.commit_speculation.__wrapped__ is orig_commit
    qwen35_gdn_prework._PATCHED = False
    assert qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook()
    packed._wrap_mixer(cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs")
    assert cls.__call__ is final_call


def test_apply_arrays_cache_replay_patch_is_idempotent(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5.language import Qwen3_5RMSNormGated

    from omlx.patches import qwen35_gdn_verify_fused

    monkeypatch.setattr(ArraysCache, "_recorded_length", ArraysCache._recorded_length)
    monkeypatch.setattr(
        ArraysCache, "commit_speculation", ArraysCache.commit_speculation
    )
    monkeypatch.setattr(qwen35_gdn_verify_fused, "_PATCHED", False)
    monkeypatch.setattr(
        qwen35_gdn_verify_fused, "_NORM_CLASS", qwen35_gdn_verify_fused._NORM_CLASS
    )

    orig_recorded = _unwrap_callable(ArraysCache._recorded_length)
    orig_commit = _unwrap_callable(ArraysCache.commit_speculation)
    ArraysCache._recorded_length = orig_recorded
    ArraysCache.commit_speculation = orig_commit
    qwen35_gdn_verify_fused._NORM_CLASS = None

    assert qwen35_gdn_verify_fused.apply_arrays_cache_replay_patch()
    wrapped_recorded = ArraysCache._recorded_length
    wrapped_commit = ArraysCache.commit_speculation
    assert wrapped_recorded is not orig_recorded
    assert wrapped_commit is not orig_commit
    assert getattr(wrapped_recorded, "_omlx_arrays_cache_replay", False) is True
    assert getattr(wrapped_commit, "_omlx_arrays_cache_replay", False) is True
    assert getattr(wrapped_recorded, "__wrapped__", None) is orig_recorded
    assert getattr(wrapped_commit, "__wrapped__", None) is orig_commit
    assert qwen35_gdn_verify_fused._PATCHED is True
    assert qwen35_gdn_verify_fused._NORM_CLASS is Qwen3_5RMSNormGated

    log_calls = []
    with monkeypatch.context() as spy:
        spy.setattr(
            qwen35_gdn_verify_fused.logger,
            "info",
            lambda *a, **kw: log_calls.append(a),
        )
        qwen35_gdn_verify_fused._PATCHED = False
        qwen35_gdn_verify_fused._NORM_CLASS = None
        assert qwen35_gdn_verify_fused.apply_arrays_cache_replay_patch()
        assert log_calls == []
    assert ArraysCache._recorded_length is wrapped_recorded
    assert ArraysCache.commit_speculation is wrapped_commit
    assert qwen35_gdn_verify_fused._PATCHED is True
    assert qwen35_gdn_verify_fused._NORM_CLASS is Qwen3_5RMSNormGated

    ArraysCache._recorded_length = orig_recorded
    qwen35_gdn_verify_fused._PATCHED = False
    assert qwen35_gdn_verify_fused.apply_arrays_cache_replay_patch()
    repaired_recorded = ArraysCache._recorded_length
    assert repaired_recorded is not orig_recorded
    assert getattr(repaired_recorded, "__wrapped__", None) is orig_recorded
    assert ArraysCache.commit_speculation is wrapped_commit
    assert qwen35_gdn_verify_fused._PATCHED is True

    ArraysCache.commit_speculation = orig_commit
    qwen35_gdn_verify_fused._PATCHED = False
    assert qwen35_gdn_verify_fused.apply_arrays_cache_replay_patch()
    assert ArraysCache._recorded_length is repaired_recorded
    assert ArraysCache.commit_speculation is not orig_commit
    assert getattr(ArraysCache.commit_speculation, "__wrapped__", None) is orig_commit
    assert qwen35_gdn_verify_fused._PATCHED is True


def test_apply_gdn_prework_patch_holds_verify_patch_lock(monkeypatch):
    from mlx_vlm.models.qwen3_5 import language as q35
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    from omlx.patches import qwen35_gdn_prework, qwen35_gdn_verify_fused

    cls = q35.Qwen3_5GatedDeltaNet
    verifier = Qwen3_5BatchInvariantForward
    _restore_gdn_prework_hooks(monkeypatch, cls, verifier, qwen35_gdn_prework)
    _restore_arrays_cache_replay_hooks(monkeypatch)
    qwen35_gdn_verify_fused.apply_arrays_cache_replay_patch()

    def sentinel_call(self, inputs, mask=None, cache=None):
        return inputs

    def sentinel_verify(v, layer, inputs, mask, cache):
        return inputs

    cls.__call__ = _unwrap_callable(cls.__call__)
    verifier._gated_delta = _unwrap_callable(verifier._gated_delta)
    cls._omlx_gdn_prework_patched = False
    qwen35_gdn_prework._PATCHED = False

    errors = []

    def _worker():
        try:
            qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
        except BaseException as exc:
            errors.append(exc)

    with transforms._VERIFY_PATCH_LOCK:
        t = threading.Thread(target=_worker)
        t.start()
        t.join(0.25)
        assert t.is_alive()
        cls.__call__ = sentinel_call
        verifier._gated_delta = sentinel_verify
    t.join(5.0)
    assert not t.is_alive()
    assert not errors
    assert getattr(cls.__call__, "_omlx_gdn_prework_original", None) is sentinel_call
    assert (
        getattr(verifier._gated_delta, "_omlx_gdn_prework_original", None)
        is sentinel_verify
    )


@pytest.mark.parametrize(
    "target", ["projection_hook", "packed_mixer", "arrays_cache_replay"]
)
def test_gdn_and_replay_patchers_hold_verify_patch_lock(monkeypatch, target):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5 import language as q35

    from omlx.patches import qwen35_gdn_verify_fused, qwen35_q4_mlp
    from omlx.prefill import packed

    cls = q35.Qwen3_5GatedDeltaNet
    errors = []

    if target in ("projection_hook", "packed_mixer"):
        monkeypatch.setattr(cls, "__call__", cls.__call__)
        cls.__call__ = _unwrap_callable(cls.__call__)

        def sentinel_call(self, inputs, mask=None, cache=None):
            return inputs

        def _worker():
            try:
                if target == "projection_hook":
                    qwen35_q4_mlp.apply_qwen35_vlm_gdn_projection_hook()
                else:
                    packed._wrap_mixer(
                        cls, q35._create_qwen3_5_ssm_mask, x_arg="inputs"
                    )
            except BaseException as exc:
                errors.append(exc)

        with transforms._VERIFY_PATCH_LOCK:
            t = threading.Thread(target=_worker)
            t.start()
            t.join(0.25)
            alive = t.is_alive()
            cls.__call__ = sentinel_call
        t.join(5.0)
        assert alive, f"{target} bypassed _VERIFY_PATCH_LOCK"
        assert not t.is_alive()
        assert not errors
        assert getattr(cls.__call__, "__wrapped__", None) is sentinel_call
        return

    monkeypatch.setattr(ArraysCache, "_recorded_length", ArraysCache._recorded_length)
    monkeypatch.setattr(
        ArraysCache, "commit_speculation", ArraysCache.commit_speculation
    )
    monkeypatch.setattr(
        qwen35_gdn_verify_fused, "_PATCHED", qwen35_gdn_verify_fused._PATCHED
    )
    monkeypatch.setattr(
        qwen35_gdn_verify_fused, "_NORM_CLASS", qwen35_gdn_verify_fused._NORM_CLASS
    )
    ArraysCache._recorded_length = _unwrap_callable(ArraysCache._recorded_length)
    ArraysCache.commit_speculation = _unwrap_callable(ArraysCache.commit_speculation)
    qwen35_gdn_verify_fused._PATCHED = False

    def sentinel_recorded(self, index):
        return 0

    def sentinel_commit(self, lengths, generation=None):
        return None

    def _worker():
        try:
            qwen35_gdn_verify_fused.apply_arrays_cache_replay_patch()
        except BaseException as exc:
            errors.append(exc)

    with transforms._VERIFY_PATCH_LOCK:
        t = threading.Thread(target=_worker)
        t.start()
        t.join(0.25)
        alive = t.is_alive()
        ArraysCache._recorded_length = sentinel_recorded
        ArraysCache.commit_speculation = sentinel_commit
    t.join(5.0)
    assert alive, "arrays_cache_replay bypassed _VERIFY_PATCH_LOCK"
    assert not t.is_alive()
    assert not errors
    assert (
        getattr(ArraysCache._recorded_length, "__wrapped__", None) is sentinel_recorded
    )
    assert (
        getattr(ArraysCache.commit_speculation, "__wrapped__", None) is sentinel_commit
    )


def test_wrap_mixer_fast_path_skips_lock_when_already_wrapped():
    from omlx.prefill import packed

    class DummyMixer:
        def __call__(self, inputs, mask=None, cache=None):
            return inputs

    packed._wrap_mixer(DummyMixer, lambda x, c: None, x_arg="inputs")
    wrapped = DummyMixer.__call__
    assert getattr(wrapped, "_omlx_packed_mixer", False) is True

    errors = []

    def _worker():
        try:
            packed._wrap_mixer(DummyMixer, lambda x, c: None, x_arg="inputs")
        except BaseException as exc:
            errors.append(exc)

    with transforms._VERIFY_PATCH_LOCK:
        t = threading.Thread(target=_worker)
        t.start()
        t.join(1.0)
        alive = t.is_alive()
    t.join(5.0)
    assert not alive, "_wrap_mixer acquired _VERIFY_PATCH_LOCK when already wrapped"
    assert not t.is_alive()
    assert not errors
    assert DummyMixer.__call__ is wrapped


def test_wrap_mixer_inner_recheck_skips_double_wrap():
    from omlx.prefill import packed

    class DummyMixer:
        def __call__(self, inputs, mask=None, cache=None):
            return inputs

    def marked_call(self, inputs, mask=None, cache=None):
        return inputs

    marked_call._omlx_packed_mixer = True

    started = threading.Event()
    errors = []

    def _worker():
        try:
            started.set()
            packed._wrap_mixer(DummyMixer, lambda x, c: None, x_arg="inputs")
        except BaseException as exc:
            errors.append(exc)

    with transforms._VERIFY_PATCH_LOCK:
        t = threading.Thread(target=_worker)
        t.start()
        assert started.wait(timeout=5.0)
        t.join(0.25)
        alive = t.is_alive()
        DummyMixer.__call__ = marked_call
    t.join(5.0)
    assert alive, "_wrap_mixer did not wait on _VERIFY_PATCH_LOCK after fast-path miss"
    assert not t.is_alive()
    assert not errors
    assert DummyMixer.__call__ is marked_call


def test_gdn_prework_tests_restore_arrays_cache_hooks(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache

    from omlx.patches import qwen35_gdn_verify_fused

    _restore_arrays_cache_replay_hooks(monkeypatch)
    orig_recorded = _unwrap_callable(ArraysCache._recorded_length)
    orig_commit = _unwrap_callable(ArraysCache.commit_speculation)
    for fn in (
        test_gdn_call_wrappers_preserve_markers_and_idempotence,
        test_apply_gdn_prework_patch_holds_verify_patch_lock,
    ):
        ArraysCache._recorded_length = orig_recorded
        ArraysCache.commit_speculation = orig_commit
        qwen35_gdn_verify_fused._PATCHED = False
        qwen35_gdn_verify_fused._NORM_CLASS = None
        with monkeypatch.context() as ctx:
            fn(ctx)
        assert ArraysCache._recorded_length is orig_recorded
        assert ArraysCache.commit_speculation is orig_commit
        assert qwen35_gdn_verify_fused._PATCHED is False
        assert qwen35_gdn_verify_fused._NORM_CLASS is None
