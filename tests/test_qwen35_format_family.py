# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.5/3.6 MoE family: not shipped; a test block admits a tiny one."""

import json

import pytest

from omlx import formats, oq
from omlx.formats import testing
from omlx.model_discovery import detect_model_type
from omlx.patches import format_load

_PAIRS = [
    ({"model_type": "qwen3_5_moe_text"}, "batched"),
    ({"model_type": "qwen3_5_moe"}, "batched"),
    (
        {
            "model_type": "qwen3_5_moe",
            "text_config": {"model_type": "qwen3_5_moe_text"},
            "vision_config": {"depth": 1},
        },
        "vlm",
    ),
]


@pytest.mark.parametrize(("config", "loader"), _PAIRS)
def test_the_shipped_gate_refuses_the_qwen35_family(tmp_path, config, loader):
    config = {**config, "omlx_quant_formats": {"example": {}}}
    assert oq._unverified_family(config) is not None
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(formats.FormatRefusedError):
        format_load.check_engine_loader(tmp_path, loader)


@pytest.mark.parametrize(("config", "loader"), _PAIRS)
def test_a_test_block_admits_the_qwen35_family(tmp_path, config, loader):
    config = {**config, "omlx_quant_formats": {"example": {}}}
    with testing.verified("qwen3_5_moe", "qwen3_5_moe_text"):
        assert oq._unverified_family(config) is None
        (tmp_path / "config.json").write_text(json.dumps(config))
        format_load.check_engine_loader(tmp_path, loader)
        assert detect_model_type(tmp_path) == ("vlm" if loader == "vlm" else "llm")
        with format_load.loading(tmp_path) as checkpoint:
            assert checkpoint.verified
        if loader == "vlm":
            with pytest.raises(formats.FormatRefusedError, match="embedding"):
                format_load.check_engine_loader(tmp_path, "embedding")


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "qwen3_5_moe_text", "text_config": {"model_type": "other"}},
        {"model_type": "other", "text_config": {"model_type": "qwen3_5_moe_text"}},
        {
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "model_file": "custom.py",
            },
        },
        {"model_type": "qwen3_5_moe", "text_config": {}},
        {"model_type": "qwen3_5_moe", "text_config": {"model_type": " "}},
        {"model_type": "qwen3_5_moe", "model_file": "custom.py"},
    ],
)
def test_only_the_stock_qwen35_pair_is_admitted(tmp_path, config):
    config = {**config, "omlx_quant_formats": {"example": {}}}
    assert oq._unverified_family(config) is not None
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(formats.FormatRefusedError):
        format_load.check_engine_loader(tmp_path, "vlm")


def _make_toy_plugin_linear(tmp_path, k=256, n=128):
    import mlx.core as mx

    from omlx.formats.linear import FormatLinear

    class ToyPlugin(formats.QuantFormat):
        mode = "toy_p11_plugin"
        codes_name = "codes"
        tensors = ("gain",)
        bits = (4,)
        group_sizes = (64,)

        def layout(self, k_dim, n_dim, bits, group_size):
            return {
                "codes": ((n_dim, k_dim * bits // 32), mx.uint32),
                "gain": ((n_dim, k_dim // group_size), None),
            }

        def decode(self, tensors, bits, group_size):
            return mx.zeros((tensors["codes"].shape[0], k), dtype=mx.bfloat16)

    cfg = {
        "model_type": "qwen4_exp",
        "omlx_quant_formats": {"affine": {}, ToyPlugin.mode: {}},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    w = mx.zeros((n, k), dtype=mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    mx.eval(wq, sc, bi)
    with testing.verified("qwen4_exp"), format_load.loading(tmp_path):
        plugin_lin = FormatLinear(ToyPlugin(), 4, 64, k, {"codes": wq, "gain": sc})
        affine_lin = FormatLinear(
            "affine", 4, 64, k, {"weight": wq, "scales": sc, "biases": bi}
        )
    return plugin_lin, affine_lin


def test_decision_model_with_qwen35_backbone_stays_off_stock_switch(
    tmp_path, monkeypatch
):
    from omlx.model_discovery import (
        CLEF_HEAD_CONFIG,
        CLEF_HEAD_WEIGHTS,
        D3_DECISION_CONFIG,
        D3_FORMAT_ID,
        D3_READOUT_WEIGHTS,
    )

    q35_cfg = {
        "model_type": "qwen3_5",
        "quantization": {"bits": 4, "group_size": 64},
    }

    plain = tmp_path / "plain_qwen35"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps(q35_cfg))

    clef = tmp_path / "clef_qwen35"
    clef.mkdir()
    (clef / "config.json").write_text(json.dumps(q35_cfg))
    (clef / CLEF_HEAD_WEIGHTS).write_bytes(b"")
    (clef / CLEF_HEAD_CONFIG).write_text("{}")

    d3 = tmp_path / "d3_qwen35"
    d3.mkdir()
    (d3 / "config.json").write_text(json.dumps(q35_cfg))
    (d3 / D3_READOUT_WEIGHTS).write_bytes(b"")
    (d3 / D3_DECISION_CONFIG).write_text(json.dumps({"format_id": D3_FORMAT_ID}))

    openjev = tmp_path / "openjev_qwen35"
    (openjev / "helper").mkdir(parents=True)
    (openjev / "config.json").write_text(json.dumps(q35_cfg))
    (openjev / "helper" / "shim.py").write_text("")

    monkeypatch.setattr(format_load, "PORTED", format_load.PORTED | {"qwen3_5"})

    assert format_load._ported(format_load._Checkpoint(plain)) is True
    for decision_dir in (clef, d3, openjev):
        assert format_load._ported(format_load._Checkpoint(decision_dir)) is False
        with format_load.loading(decision_dir) as cp:
            assert cp.verified is False
            assert cp.verified_modes == frozenset()


def test_suspend_stock_switch_and_decision_backbone_load(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from omlx.models import decision as decision_mod

    q35_cfg = {
        "model_type": "qwen3_5",
        "quantization": {"bits": 4, "group_size": 64},
    }
    plain = tmp_path / "plain_qwen35"
    plain.mkdir()
    (plain / "config.json").write_text(json.dumps(q35_cfg))

    monkeypatch.setattr(format_load, "PORTED", format_load.PORTED | {"qwen3_5"})
    assert format_load._ported(format_load._Checkpoint(plain)) is True

    with format_load.suspend_stock_switch():
        assert format_load._ported(format_load._Checkpoint(plain)) is False
        with format_load.loading(plain) as cp:
            assert cp.verified is False
        with format_load.suspend_stock_switch():
            assert format_load._ported(format_load._Checkpoint(plain)) is False
        assert format_load._ported(format_load._Checkpoint(plain)) is False
    assert format_load._ported(format_load._Checkpoint(plain)) is True

    seen_ported = []

    def fake_lm_load(model_path, trust_remote_code=False):
        seen_ported.append(format_load._ported(format_load._Checkpoint(model_path)))
        lm = SimpleNamespace(
            model=SimpleNamespace(embed_tokens=object()), lm_head=object()
        )
        return SimpleNamespace(language_model=lm), SimpleNamespace(_tokenizer=object())

    monkeypatch.setattr(decision_mod, "_vision_weight_bytes", lambda _p: 0)
    monkeypatch.setattr(
        decision_mod, "maybe_apply_pre_load_patches", lambda *_a, **_k: None
    )
    monkeypatch.setattr(decision_mod, "lm_load_compat", fake_lm_load)
    monkeypatch.setattr(decision_mod, "materialize_lazy_state", lambda _m: None)

    backbone = decision_mod.DecisionBackbone(str(plain), family="openjev")
    backbone.load()
    assert seen_ported == [False]
    assert format_load._ported(format_load._Checkpoint(plain)) is True


def test_qwen35_patches_and_vlm_guard_format_linear(tmp_path):
    from types import SimpleNamespace

    import mlx.core as mx
    import mlx.nn as nn

    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.patches import qwen35_oq_a8, qwen35_packed_linear, qwen35_q4_mlp

    plugin_lin, affine_lin = _make_toy_plugin_linear(tmp_path)

    assert qwen35_packed_linear.eligible(plugin_lin) is False
    assert qwen35_packed_linear.eligible(affine_lin) is False
    with pytest.raises(TypeError):
        qwen35_packed_linear._pack([plugin_lin])
    with pytest.raises(TypeError):
        qwen35_packed_linear._pack([affine_lin])

    x = mx.zeros((1, 4, 256), dtype=mx.bfloat16)
    y_plugin = qwen35_q4_mlp._linear_qmm(plugin_lin, x, 8)
    mx.eval(y_plugin)
    assert y_plugin.shape == (1, 4, 128)

    with pytest.raises(TypeError):
        qwen35_oq_a8._prepared_weights(plugin_lin)
    w, sc, bi = qwen35_oq_a8._prepared_weights(affine_lin)
    assert w.shape == affine_lin.weight.shape
    assert sc.shape == (affine_lin.scales.shape[1], affine_lin.scales.shape[0])
    assert bi.shape == (affine_lin.biases.shape[1], affine_lin.biases.shape[0])

    # VLM vision patch_embed.proj guard: dense Conv3d passes, FormatLinear refuses.
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    conv_proj = nn.Conv3d(3, 8, kernel_size=1)
    expected = mx.ones((2, 8), dtype=mx.float32)

    class _Tower:
        def __init__(self, proj):
            self.patch_embed = SimpleNamespace(proj=proj)

        def __call__(self, pv, grid):
            return expected, None

    eng._vlm_model = SimpleNamespace(
        vision_tower=_Tower(conv_proj), config=SimpleNamespace(model_type="qwen3_5")
    )
    out = eng._compute_vision_features(
        mx.zeros((1, 1, 1, 1, 3), dtype=mx.float32),
        {"image_grid_thw": mx.array([[1, 1, 1]])},
    )
    assert out is expected

    eng._vlm_model = SimpleNamespace(
        vision_tower=_Tower(plugin_lin), config=SimpleNamespace(model_type="qwen3_5")
    )
    with pytest.raises(TypeError):
        eng._compute_vision_features(
            mx.zeros((1, 1, 1, 1, 3), dtype=mx.float32),
            {"image_grid_thw": mx.array([[1, 1, 1]])},
        )
