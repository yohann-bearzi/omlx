"""V4.1 layer sensitivity preserves the full-forward cache and weights."""

import gc
import inspect
import weakref
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.deepseek_v41 import sensitivity as v41_sensitivity
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.loading import load
from omlx.patches.deepseek_v41.quantization import V41FormatSwitchLinear
from omlx.patches.deepseek_v41.sensitivity import _quantized_block, measure_sensitivity
from tests.test_deepseek_v41 import write_affine_checkpoint


class Block(nn.Module):
    calls = []

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 64, bias=False)
        self.proj.weight = mx.sin(mx.arange(4096).reshape(64, 64)).astype(mx.bfloat16)

    def __call__(self, h, pre, cache, shared, start, image_mask, ced_tail=None):
        Block.calls.append((id(self), ced_tail))
        if ced_tail is not None:
            # Like a CED tail layer, only the last ced_tail positions run.
            h = h[:, -ced_tail:]
        old = cache[1]
        if old is not None:
            h = h + old
        h = h + shared.get("h", mx.zeros_like(h))[:, -h.shape[1] :]
        value = self.proj(h)
        cache[1] = value
        shared["h"] = value
        return value, pre


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [Block(), Block()]

    def make_cache(self):
        return [DeepseekV41Cache(), DeepseekV41Cache()]

    def __call__(self, x, cache):
        h = mx.sin(x[..., None] + mx.arange(64)).astype(mx.bfloat16)
        pre = mx.ones_like(h)
        shared = {}
        for index, (block, state) in enumerate(zip(self.layers, cache)):
            tail = 1 if index == 1 else None
            h, pre = block(h, pre, state, shared, 0, None, ced_tail=tail)
        return h


@pytest.mark.parametrize("cancel_phase", [None, "capture", "measure"])
def test_measure_sensitivity_restores_layers_weights_and_snapshots(
    monkeypatch, cancel_phase
):
    import omlx.oq as oq

    with mx.stream(mx.cpu):
        model = SimpleNamespace(language_model=Core())
        core = model.language_model
        originals = list(core.layers)
        projections = [layer.proj for layer in originals]
        tokens = mx.array([[1, 2], [3, 4]])
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *args: tokens)
        expected = core(tokens, cache=core.make_cache())
        mx.eval(expected)

        def progress(phase, done, total):
            if phase == cancel_phase:
                raise RuntimeError("cancelled")

        if cancel_phase:
            with pytest.raises(RuntimeError, match="cancelled"):
                measure_sensitivity(
                    model, None, num_samples=2, seq_length=2, progress=progress
                )
        else:
            scores = measure_sensitivity(model, None, num_samples=2, seq_length=2)
            repeated = measure_sensitivity(model, None, num_samples=2, seq_length=2)
            assert scores == repeated
            assert set(scores) == {0, 1}
            assert all(0 < value < 1 for value in scores.values())
        assert all(a is b for a, b in zip(core.layers, originals))
        assert all(layer.proj is proj for layer, proj in zip(core.layers, projections))
        actual = core(tokens, cache=core.make_cache())
        assert mx.array_equal(actual, expected).item()


def test_measure_sensitivity_replays_each_layers_ced_tail(monkeypatch):
    import omlx.oq as oq

    with mx.stream(mx.cpu):
        model = SimpleNamespace(language_model=Core())
        first, second = model.language_model.layers
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a: mx.array([[1, 2]]))
        Block.calls.clear()
        measure_sensitivity(model, None, num_samples=1, seq_length=2)
        # Capture, baseline and quantized replays must all see the same tail.
        assert {tail for block, tail in Block.calls if block == id(first)} == {None}
        assert {tail for block, tail in Block.calls if block == id(second)} == {1}
        assert sum(block == id(second) for block, _ in Block.calls) == 3


def test_cancellation_during_second_projection_restores_first():
    with mx.stream(mx.cpu):
        block = nn.Module()
        block.first = nn.Linear(64, 64, bias=False)
        block.second = nn.Linear(64, 64, bias=False)
        original = (block.first, block.second)
        calls = []

        def cancel(done, total):
            calls.append((done, total))
            if len(calls) == 2:
                assert block.first is not original[0]
                raise RuntimeError("cancelled")

        with (
            pytest.raises(RuntimeError, match="cancelled"),
            _quantized_block(block, 3, progress=cancel),
        ):
            raise AssertionError("Cancelled quantization must not enter the body")
        assert block.first is original[0]
        assert block.second is original[1]
        assert len(calls) == 2


def test_measure_sensitivity_releases_temporary_quantized_projections(
    tmp_path, monkeypatch
):
    source = write_affine_checkpoint(tmp_path, vision=False, bits=4)[0]
    model, processor = load(source, engram_ssd_offload=True)
    refs = []
    orig_qp = v41_sensitivity.QuantizedProjection

    class TrackedProjection(orig_qp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            refs.append(weakref.ref(self))

    monkeypatch.setattr(v41_sensitivity, "QuantizedProjection", TrackedProjection)
    try:
        layer0 = model.language_model.layers[0]
        assert isinstance(layer0.ffn.experts.w1, V41FormatSwitchLinear)
        probe = mx.array([[3, 4, 5, 6]])
        before = model.language_model(probe, cache=model.language_model.make_cache())
        mx.eval(before)

        scores = measure_sensitivity(
            model, processor.tokenizer, bits=3, num_samples=2, seq_length=64
        )
        assert len(scores) == len(model.language_model.layers)
        assert refs
        gc.collect()
        alive = sum(ref() is not None for ref in refs)
        assert alive == 0

        after = model.language_model(probe, cache=model.language_model.make_cache())
        mx.eval(after)
        assert mx.array_equal(after, before).item()
    finally:
        model.close()


def _assert_sensitivity_frame_released(frame):
    assert frame is not None and frame.f_code is measure_sensitivity.__code__
    locals_map = frame.f_locals
    for name in ("baseline", "row", "reference", "actual", "original", "converted"):
        assert name in frame.f_code.co_varnames, name
        assert locals_map.get(name) is None, name


def test_measure_sensitivity_clears_metal_cache_per_layer(tmp_path, monkeypatch):
    source = write_affine_checkpoint(tmp_path, vision=False, bits=4)[0]
    model, processor = load(source, engram_ssd_offload=True)
    real_clear = mx.clear_cache
    orig_capture = v41_sensitivity._CaptureBlock
    orig_qp = v41_sensitivity.QuantizedProjection
    layers = len(model.language_model.layers)
    captured_refs = []
    temp_refs = []
    events = []

    class TrackedCapture(orig_capture):
        def __init__(self, block, samples):
            super().__init__(block, samples)
            self._refs = []
            captured_refs.append(self._refs)

        def __call__(self, *args, **kwargs):
            out = super().__call__(*args, **kwargs)
            self._refs.append(weakref.ref(self.samples[-1][2]))
            return out

    class TrackedProjection(orig_qp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            temp_refs.append(weakref.ref(self))

    def progress(phase, done, total):
        if phase == "measure":
            events.append(("progress", done))

    def counted():
        _assert_sensitivity_frame_released(inspect.currentframe().f_back)
        layer_idx = sum(1 for kind, _ in events if kind == "clear")
        gc.collect()
        next_alive = (
            all(ref() is not None for ref in captured_refs[layer_idx + 1])
            if layer_idx + 1 < layers
            else True
        )
        events.append(
            (
                "clear",
                (
                    layer_idx,
                    all(ref() is None for ref in captured_refs[layer_idx]),
                    all(ref() is None for ref in temp_refs),
                    next_alive,
                ),
            )
        )
        real_clear()

    monkeypatch.setattr(v41_sensitivity, "_CaptureBlock", TrackedCapture)
    monkeypatch.setattr(v41_sensitivity, "QuantizedProjection", TrackedProjection)
    monkeypatch.setattr(v41_sensitivity.mx, "clear_cache", counted)
    try:
        scores = measure_sensitivity(
            model,
            processor.tokenizer,
            bits=3,
            num_samples=2,
            seq_length=64,
            progress=progress,
        )
    finally:
        model.close()
    assert len(scores) == layers
    assert [len(refs) for refs in captured_refs] == [2] * layers
    expected_clears = [(i, True, True, True) for i in range(layers)]
    assert [info for kind, info in events if kind == "clear"] == expected_clears
    for i in range(layers):
        clear_pos = events.index(("clear", (i, True, True, True)))
        assert clear_pos > 0
        assert events[clear_pos - 1] == ("progress", i)
        assert events[clear_pos + 1] == ("progress", i + 1)


def test_quantized_block_releases_temporaries_on_exception(tmp_path, monkeypatch):
    source = write_affine_checkpoint(tmp_path, vision=False, bits=4)[0]
    model, _ = load(source, engram_ssd_offload=True)
    refs = []
    orig_qp = v41_sensitivity.QuantizedProjection

    class TrackedProjection(orig_qp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            refs.append(weakref.ref(self))

    monkeypatch.setattr(v41_sensitivity, "QuantizedProjection", TrackedProjection)
    try:
        block = model.language_model.layers[0]
        experts = block.ffn.experts
        orig_w1 = experts.w1
        assert isinstance(orig_w1, V41FormatSwitchLinear)
        orig_clear = v41_sensitivity.clear_cached

        def clear_then_read(module):
            orig_clear(module)
            if module is experts:
                experts._transform_plan()

        monkeypatch.setattr(v41_sensitivity, "clear_cached", clear_then_read)
        with (
            pytest.raises(RuntimeError, match="boom"),
            _quantized_block(block, 3),
        ):
            assert type(experts.w1) is TrackedProjection
            experts._transform_plan()
            raise RuntimeError("boom")
        assert refs
        assert experts.w1 is orig_w1
        gc.collect()
        assert all(ref() is None for ref in refs)
    finally:
        model.close()


def test_assert_sensitivity_frame_released_rejects_wrong_frame():
    with pytest.raises(AssertionError):
        _assert_sensitivity_frame_released(inspect.currentframe())
