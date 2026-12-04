# SPDX-License-Identifier: MIT
"""Stream original or converted V4.1 weights; Engram is resident or mmap-backed."""

import fcntl
import json
import logging
from contextlib import ExitStack, closing, nullcontext
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.generate import wired_limit
from transformers import PreTrainedTokenizerFast

from omlx.custom_kernels.quant_matmul import fast as quant_fast

from ... import formats
from ...formats import FormatRefusedError
from ...formats.linear import FormatSwitchLinear
from ...oqh import format as oqh_format
from ...oqh import loading as oqh_loading
from ...oqh.modules import from_tensors as oqh_module
from .. import format_load
from ..format_load import _format_mode, refuse_format_checkpoint
from ..mlx_lm_mtp import get_mtp_depth
from . import decode_fused
from .a8 import MIN_TOKENS_FLOOR, tag_dense_a8
from .config import ModelConfig
from .convert import iter_source_weights, source_engram_tables
from .dspark import make_stages
from .model import Model
from .processing import Processor
from .quantization import (
    QuantizedProjection,
    V41FormatLinear,
    V41FormatSwitchLinear,
)
from .storage import DiskEngramEmbedding, EngramPrefetch, TensorFile, decode_array

logger = logging.getLogger(__name__)


def _load_shard(path):
    # The model retains a full Metal copy. Avoid filling the unified file cache
    # with a second copy of hundreds of GiB of ordinary checkpoint weights.
    with Path(path).open("rb") as reader:
        nocache = getattr(fcntl, "F_NOCACHE", None)
        if nocache is not None:
            fcntl.fcntl(reader.fileno(), nocache, 1)
        values = mx.load(reader)
        # File-object reads must finish before the descriptor is closed.
        mx.eval(values)
    # CPU file reads alone do not submit GPU work. Establish Metal residency
    # while shards accumulate, before loading another large host-visible buffer.
    # Only a bounded slice is reduced; the checkpoint tensors remain unchanged.
    value = next((value for value in values.values() if value.size), None)
    if value is not None:
        mx.eval(mx.sum(value.reshape(-1)[:32].astype(mx.float32)))
        mx.synchronize()
    return values


# A tensor-parallel rank splits these projections: rows hold whole heads,
# output groups or expert neurons, and columns their partial sums. Everything
# else, Engram included, is replicated.
_TENSOR_ROWS = ("attn.wq_b", "attn.wo_a", "experts.w1", "experts.w3")
_TENSOR_COLUMNS = ("attn.wo_b", "experts.w2")


_EXPERT_PROJECTIONS = ("experts.w1", "experts.w2", "experts.w3")


def tensor_slice(key, value, rank, size, split=None):
    """This rank's part of checkpoint tensor ``key``.

    oQh experts split their row scales with the rows of w1 / w3; w2 keeps
    every row scale, and each rank takes whole rotation blocks of its signs.
    ``split`` (a ``TensorSplit``) gives each rank its own share of the
    attention and expert axes instead of an equal one.
    """
    module, _, name = key.rpartition(".")
    if key.endswith("attn.attn_sink"):
        axis = 0
    elif module.endswith(_TENSOR_ROWS):
        if name == "oqh_signs":
            return value
        axis = -1 if name == "rscale" else -2
    elif module.endswith(_TENSOR_COLUMNS):
        if name == "rscale":
            return value
        axis = 0 if name == "oqh_signs" else -1
    else:
        return value
    if split is None:
        return mx.contiguous(mx.split(value, size, axis=axis)[rank])
    kind = "experts" if module.endswith(_EXPERT_PROJECTIONS) else "attention"
    start, end = split.bounds(kind, rank, value.shape[axis])
    view = [slice(None)] * value.ndim
    view[axis] = slice(start, end)
    return mx.contiguous(value[tuple(view)])


def set_module(model, path, module):
    parent = model
    parts = path.split(".")
    for part in parts[:-1]:
        parent = (
            parent[int(part)] if isinstance(parent, list) else getattr(parent, part)
        )
    if isinstance(parent, list):
        parent[int(parts[-1])] = module
    else:
        setattr(parent, parts[-1], module)


def _build_format_layer(
    name, spec, values, expected_shapes, reader, checkpoint, per_rows=(1,)
):
    all_names = formats.all_tensor_names(reader)
    missing = [t for t in all_names if f"{name}.{t}" not in values]
    if missing:
        raise ValueError(
            f"Quantized projection must be stored in one shard: {name} "
            f"(missing {', '.join(missing)})"
        )
    allowed_keys = {f"{name}.{t}" for t in all_names}
    has_bias = f"{name}.bias" in expected_shapes
    if has_bias:
        allowed_keys.add(f"{name}.bias")
    extras = [
        k for k in values if k.rsplit(".", 1)[0] == name and k not in allowed_keys
    ]
    if extras:
        raise ValueError(
            f"Unexpected quantized projection tensors for {name}: {extras}"
        )
    logical = expected_shapes[f"{name}.weight"]
    *stack, n, k = logical
    if len(stack) > 1:
        raise ValueError(f"Unsupported projection rank for {name}: {logical}")
    bits = spec["bits"]
    group_size = spec.get("group_size", 32)
    layout = reader.layout(k, n, bits, group_size)
    if layout is None:
        raise ValueError(
            f"Format {reader.mode!r} does not lay out ({n}, {k}) at "
            f"{bits} bits, group_size={group_size} for {name}"
        )
    formats.check_layout(reader, n, k, layout)
    shared = set(getattr(reader, "shared_tensors", ()))
    layer_tensors = {}
    for t_name in all_names:
        arr = values[f"{name}.{t_name}"]
        exp_shape, exp_dtype = layout[t_name]
        expected_shape = exp_shape if t_name in shared else (*stack, *exp_shape)
        if arr.shape != expected_shape:
            raise ValueError(
                f"Invalid {reader.mode} tensor shape for {name}.{t_name}: "
                f"got {arr.shape}, expected {expected_shape}"
            )
        if exp_dtype is None:
            if not mx.issubdtype(arr.dtype, mx.floating):
                raise ValueError(
                    f"Invalid {reader.mode} tensor dtype for {name}.{t_name}: "
                    f"got {arr.dtype}, expected floating"
                )
        elif arr.dtype != exp_dtype:
            raise ValueError(
                f"Invalid {reader.mode} tensor dtype for {name}.{t_name}: "
                f"got {arr.dtype}, expected {exp_dtype}"
            )
        layer_tensors[t_name] = arr
    bias = values.get(f"{name}.bias") if has_bias else None
    if bias is not None and bias.shape != expected_shapes[f"{name}.bias"]:
        raise ValueError(f"Unexpected target tensor shape: {name}.bias")
    layer_cls = V41FormatSwitchLinear if stack else V41FormatLinear
    layer = layer_cls(
        reader,
        bits,
        group_size,
        k,
        layer_tensors,
        bias=bias,
        quantize_input=spec.get("quantize_input", True),
        placeholders=False,
        _load_layout=layout,
    )
    layer.refuse_placeholders()
    format_load._warm_layer(
        layer,
        reader,
        layout,
        k,
        layer_tensors,
        checkpoint,
        per_rows=per_rows if stack else (1,),
    )
    return layer


def load(
    path,
    *,
    engram_ssd_offload=False,
    preserve_mtp=None,
    moe_expert_offload_resident_fraction=None,
    ced_prefill=False,
    a8_prefill=False,
    a8_prefill_min_tokens=128,
    stage=None,
    tensor=None,
    mtp_head=False,
    tensor_split=None,
):
    """Load a converted or source checkpoint.

    ``stage`` makes a cluster rank: it is called with the language model to
    keep one pipeline stage, and only that stage's text weights are read.
    ``tensor`` (a distributed group) makes a tensor-parallel rank that reads
    only its slice of the split projections. ``mtp_head`` keeps the DSpark
    stages on the cluster rank that drafts; a tensor-parallel rank holds them
    whole, since drafting runs there alone. ``tensor_split`` (a
    ``TensorSplit``) gives the tensor-parallel ranks uneven shares.
    """
    path = Path(path)
    if (path / "conversion.inprogress.json").exists():
        raise ValueError("DeepSeek V4.1 checkpoint conversion is still in progress")
    raw = json.loads((path / "config.json").read_text())
    if (
        stage is not None
        or tensor is not None
        or not isinstance(raw, dict)
        or (raw.get("model_type") != "deepseek_v41" and "omlx_deepseek_v41" not in raw)
    ):
        refuse_format_checkpoint(path, "DeepSeek V4.1", config=raw)
    if not isinstance(raw, dict):
        raise ValueError(f"DeepSeek V4.1 config.json must be a JSON object: {path}")
    format_spec = raw.get("omlx_deepseek_v41")
    if format_spec is not None and format_spec.get("version") != 1:
        raise ValueError("Unsupported DeepSeek V4.1 converted checkpoint version")
    source_checkpoint = format_spec is None
    if source_checkpoint and raw.get("model_type") != "deepseek_v41":
        raise ValueError("Expected a DeepSeek V4.1 checkpoint")
    load_ctx = (
        format_load.loading(path)
        if stage is None and tensor is None
        else nullcontext(None)
    )
    with load_ctx as checkpoint:
        mapping = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        if source_checkpoint:
            format_spec = {"engram_tables": source_engram_tables(mapping, raw)}
        verified_modes = (
            checkpoint.verified_modes if checkpoint is not None else frozenset()
        )
        format_readers = {}

        def format_reader(mode):
            if mode not in verified_modes:
                return None
            reader = format_readers.get(mode)
            if reader is not None:
                return reader
            fmt = formats.get(mode)
            if fmt is None:
                raise format_load._refused(
                    format_load._not_installed(mode, checkpoint), mode, checkpoint
                )
            reader = checkpoint.read(fmt)
            format_readers[mode] = reader
            return reader

        recorded_modes = raw.get("omlx_quant_formats")
        if checkpoint is not None and isinstance(recorded_modes, dict):
            for mode in recorded_modes:
                format_reader(mode)
        if checkpoint is not None:
            for spec in format_spec.get("quantized_modules", {}).values():
                if isinstance(spec, dict) and spec.get("mode") in verified_modes:
                    format_reader(spec["mode"])

        if oqh_format.is_oqh_config(raw):
            oqh_loading.require_native(raw)
            raw_oqh_tensors = raw[oqh_format.CONFIG_KEY].get("tensors")
            if not isinstance(raw_oqh_tensors, dict) or not raw_oqh_tensors:
                raise ValueError("Empty or invalid omlx_oqh tensors map")
            oqh = oqh_format.oqh_paths(raw)
            if not oqh:
                raise ValueError("Empty or invalid omlx_oqh tensors map")
        else:
            oqh = {}
        overlap = set(oqh) & set(format_spec.get("quantized_modules", {}))
        if overlap:
            raise ValueError(
                f"oQh modules overlap quantized_modules: {sorted(overlap)[:8]}"
            )
        if oqh and moe_expert_offload_resident_fraction is not None:
            raise FormatRefusedError(
                "MoE expert offload does not support oQh experts",
                mode="oqh",
                path=path,
            )
        use_oqh_format = (
            bool(oqh)
            and stage is None
            and tensor is None
            and checkpoint is not None
            and checkpoint.verified
            and oqh_loading._verified_format_family(raw, single_node=True)
        )
        if use_oqh_format:
            formats.load()
            checkpoint.verified_modes = checkpoint.verified_modes | frozenset({"oqh"})

        config = ModelConfig.from_dict(raw)
        whole_config = None
        if stage is not None or tensor is not None:
            if source_checkpoint:
                raise ValueError(
                    "DeepSeek V4.1 cluster ranks load converted checkpoints only"
                )
            if mtp_head and not config.preserve_mtp:
                raise ValueError("This DeepSeek V4.1 checkpoint has no DSpark stages")
            if mtp_head and tensor is not None:
                whole_config = replace(config, vision_n_layers=0)
            # Only the drafting rank keeps the draft heads.
            config.preserve_mtp = bool(mtp_head and stage is not None)
            config.vision_n_layers = 0
        if tensor is not None:
            config = config.tensor_shard(tensor.size(), tensor.rank(), tensor_split)
        elif tensor_split is not None:
            raise ValueError(
                "A DeepSeek V4.1 tensor split needs a tensor-parallel group"
            )
        if source_checkpoint and preserve_mtp is None:
            from ..mlx_lm_mtp import is_mtp_active

            preserve_mtp = is_mtp_active()
        if preserve_mtp is not None:
            if not source_checkpoint and preserve_mtp != config.preserve_mtp:
                raise ValueError("Converted checkpoint MTP layout cannot be overridden")
            config.preserve_mtp = bool(preserve_mtp)
        if (
            moe_expert_offload_resident_fraction is not None
            and _format_mode(raw) is not None
        ):
            moe_expert_offload_resident_fraction = None
        if moe_expert_offload_resident_fraction is not None:
            from ..mlx_lm_mtp import is_mtp_active

            # Drop unused draft weights to keep the offload memory saving.
            if not is_mtp_active():
                config.preserve_mtp = False
        if ced_prefill:
            if config.ced_layout_supported():
                config.ced_prefill = True
                logger.info(
                    "DeepSeek V4.1 CED prefill enabled: decoder tail %d",
                    config.window_size,
                )
            else:
                config.ced_prefill = False
                logger.warning(
                    "DeepSeek V4.1 CED prefill requested but layer layout is "
                    "unsupported; falling back to full decoder prefill"
                )
        if a8_prefill:
            fmt_mode = _format_mode(raw)
            if fmt_mode is not None:
                raise FormatRefusedError(
                    "DeepSeek V4.1 A8 prefill does not support quant format checkpoints",
                    mode=fmt_mode,
                    path=path,
                )
            config.a8_prefill = quant_fast.oq_a8_available()
            config.a8_prefill_min_tokens = max(
                int(a8_prefill_min_tokens), MIN_TOKENS_FLOOR
            )
            if config.a8_prefill:
                logger.info("DeepSeek V4.1 A8 prefill enabled")
            else:
                logger.warning(
                    "DeepSeek V4.1 A8 prefill requested but this GPU has no INT8 "
                    "tensor kernels; keeping the A16 path"
                )
        model = Model(config)
        if whole_config is not None:
            # Draft stages built from the unsharded shapes; Block._tensor_group
            # stays None on them, so they never all-reduce.
            model.language_model.mtp = make_stages(whole_config)
            config.preserve_mtp = True
            model.language_model.configure_mtp(True, get_mtp_depth())
        held = None
        if stage is not None:
            stage(model.language_model)
        if stage is not None or tensor is not None:
            held = {name for name, _ in tree_flatten(model.parameters())}
        if tensor is not None:
            for block in model.language_model.layers:
                block._tensor_group = tensor

        siblings = frozenset(
            (
                "scales",
                "biases",
                "rscale",
                "oqh_signs",
                *(
                    tensor_name
                    for reader in format_readers.values()
                    for tensor_name in formats.all_tensor_names(reader)
                ),
            )
        )

        def in_scope(key):
            module, _, name = key.rpartition(".")
            return (
                held is None
                or key in held
                or (name in siblings and f"{module}.weight" in held)
            )

        if config.engram_layer_ids:
            logger.info(
                "DeepSeek V4.1 Engram mode: %s",
                "SSD offload" if engram_ssd_offload else "host RAM",
            )
        memory_scope = ExitStack()
        offload = None
        try:
            if not engram_ssd_offload and config.engram_layer_ids:
                # Include packed Engram storage in the normal MLX residency budget
                # during loading, before BatchGenerator takes ownership.
                memory_scope.enter_context(wired_limit(model))
            engram_keys = set()
            for module, spec in format_spec.get("engram_tables", {}).items():
                # Converted tables may live in their own file under another key.
                if not in_scope(f"{module}.weight"):
                    continue
                for key_field, file_field in (
                    ("weight_key", "weight_file"),
                    ("scale_key", "scale_file"),
                    ("bias_key", "scale_file"),
                ):
                    key = spec.get(key_field)
                    if key is None:
                        continue
                    engram_keys.add(key)
                    if format_spec.get("engram_in_index") and mapping.get(key) != (
                        spec.get(file_field) or spec["weight_file"]
                    ):
                        raise ValueError(
                            f"Missing or misplaced indexed Engram tensor: {key}"
                        )
                set_module(
                    model,
                    module,
                    DiskEngramEmbedding(
                        path / spec["weight_file"],
                        spec["weight_key"],
                        spec.get("scale_key"),
                        path / spec["scale_file"] if spec.get("scale_file") else None,
                        bias_key=spec.get("bias_key"),
                        bits=spec.get("bits"),
                        group_size=spec.get("group_size", 32),
                    ),
                )
            if format_spec.get("engram_tables"):
                # Keep the GPU submission boundaries in both modes. Resident tables
                # are excluded by submit(), so RAM mode schedules no disk reads.
                model.language_model._engram_prefetch = EngramPrefetch()
                model.language_model._engram_next_prefetch = EngramPrefetch()
            expected_shapes = {
                name: value.shape for name, value in tree_flatten(model.parameters())
            }

            if moe_expert_offload_resident_fraction is not None:
                from .moe_offload import ExpertOffloadPlan, OffloadedExpert

                offload = ExpertOffloadPlan(
                    path,
                    raw,
                    mapping,
                    config,
                    moe_expert_offload_resident_fraction,
                    mtp_resident=config.preserve_mtp,
                )
                model._moe_offload_plan = offload
                # The banks the scheduler's sized release/restore hooks act on.
                model._moe_offload_slots = []
                for layer_id, layer in enumerate(model.language_model.layers):
                    prefix = f"language_model.layers.{layer_id}.ffn.experts"
                    layer.ffn.experts = OffloadedExpert(
                        layer.ffn.experts, offload, prefix
                    )
                    model._moe_offload_slots.append(layer.ffn.experts.slots)
                logger.info(
                    "DeepSeek V4.1 MoE offload: %d/%d experts resident per layer "
                    "(%.2f GiB -> %.2f GiB expert weights)%s",
                    offload.capacity,
                    offload.count,
                    offload.full_bytes / 1024**3,
                    offload.resident_bytes / 1024**3,
                    ", DSpark draft head resident" if config.preserve_mtp else "",
                )
            offload_keys = set(offload.excluded_keys) if offload is not None else set()
            if offload is not None and not source_checkpoint and not config.preserve_mtp:
                offload_keys.update(
                    k for k in mapping if k.startswith("language_model.mtp.")
                )

            def codes_name_for(spec):
                reader = format_reader(spec["mode"])
                return reader.codes_name if reader is not None else "weight"

            def batches():
                if source_checkpoint:
                    yield from iter_source_weights(
                        path,
                        raw,
                        {k: v for k, v in mapping.items() if k not in offload_keys},
                        preserve_mtp=config.preserve_mtp,
                    )
                else:
                    for filename in dict.fromkeys(mapping.values()):
                        keys = {
                            key for key, file in mapping.items() if file == filename
                        }
                        normal_keys = {
                            key
                            for key in keys - engram_keys - offload_keys
                            if in_scope(key)
                        }
                        if not normal_keys:
                            continue
                        if keys - normal_keys:
                            # Shared shards must not pull SSD-offloaded tables onto
                            # the GPU when loading their ordinary projections, nor
                            # another stage's layers onto this rank.
                            reader = TensorFile(path / filename)
                            try:
                                values = {
                                    key: decode_array(*reader.read(key))
                                    for key in normal_keys
                                }
                            finally:
                                reader.close()
                        else:
                            values = _load_shard(path / filename)
                        if tensor is not None:
                            values = {
                                key: (
                                    value
                                    if key.startswith("language_model.mtp.")
                                    else tensor_slice(
                                        key,
                                        value,
                                        tensor.rank(),
                                        tensor.size(),
                                        tensor_split,
                                    )
                                )
                                for key, value in values.items()
                            }
                        for key in values:
                            if mapping.get(key) != filename:
                                raise ValueError(
                                    f"Unexpected or misplaced weight: {key}"
                                )
                        yield values, {
                            name: spec
                            for name, spec in format_spec.get(
                                "quantized_modules", {}
                            ).items()
                            if f"{name}.{codes_name_for(spec)}" in values
                        }

            seen, replaced, all_quantized = set(), set(), {}
            oqh_replaced = set()
            oqh_readers: dict[tuple[str, int], object] = {}
            built_modes = set()
            loaded_bytes = 0
            with closing(batches()) as stream:
                for number, (values, quantized) in enumerate(stream):
                    if seen.intersection(values):
                        raise ValueError("Duplicate V4.1 target tensors")
                    all_quantized.update(quantized)
                    for name, spec in quantized.items():
                        reader = format_reader(spec["mode"])
                        if reader is not None:
                            if f"{name}.{reader.codes_name}" in values:
                                topk = config.get_moe_config(
                                    config.n_layers if ".mtp." in name else 0
                                )[1]
                                per_rows = (
                                    (1, topk)
                                    if name.endswith((".w1", ".w3")) and topk > 1
                                    else (1,)
                                )
                                layer = _build_format_layer(
                                    name,
                                    spec,
                                    values,
                                    expected_shapes,
                                    reader,
                                    checkpoint,
                                    per_rows=per_rows,
                                )
                                set_module(model, name, layer)
                                replaced.add(name)
                                built_modes.add(reader.mode)
                            continue
                        if name + ".weight" in values:
                            if name + ".scales" not in values:
                                raise ValueError(
                                    f"Quantized projection must be stored in one shard: {name}"
                                )
                            logical = expected_shapes[name + ".weight"]
                            packed = (*logical[:-1], logical[-1] * spec["bits"] // 32)
                            scales = (
                                *logical[:-1],
                                logical[-1] // spec.get("group_size", 32),
                            )
                            if (
                                values[name + ".weight"].shape != packed
                                or values[name + ".scales"].shape != scales
                            ):
                                raise ValueError(
                                    f"Invalid packed projection shape: {name}"
                                )
                            biases = values.get(name + ".biases")
                            if spec["mode"] == "affine" and (
                                biases is None or biases.shape != scales
                            ):
                                raise ValueError(
                                    f"Missing or invalid affine biases: {name}"
                                )
                            if spec["mode"] != "affine" and biases is not None:
                                raise ValueError(f"Unexpected MXFP biases: {name}")
                            set_module(
                                model,
                                name,
                                QuantizedProjection(
                                    values[name + ".weight"],
                                    values[name + ".scales"],
                                    biases=biases,
                                    **spec,
                                ),
                            )
                            replaced.add(name)
                    shard_oqh = {k.rsplit(".", 1)[0] for k in values} & oqh.keys()
                    for name in sorted(shard_oqh):
                        if name in oqh_replaced:
                            raise ValueError(
                                f"Duplicate oQh module across shards: {name}"
                            )
                        spec = oqh[name]
                        if (
                            not isinstance(spec, dict)
                            or "group_size" in spec
                            or type(spec.get("bits")) is not int
                            or spec["bits"] not in oqh_format.SUPPORTED_BITS
                            or type(spec.get("block")) is not int
                            or spec["block"] not in (128, 256)
                        ):
                            raise ValueError(
                                f"Invalid oQh config entry for {name}: {spec!r}"
                            )
                        weight_key = f"{name}.weight"
                        required = {
                            weight_key,
                            f"{name}.rscale",
                            f"{name}.oqh_signs",
                        }
                        missing = sorted(k for k in required if k not in values)
                        if missing:
                            raise ValueError(
                                f"oQh projection must be stored in one shard: {name} "
                                f"(missing {', '.join(missing)})"
                            )
                        extras = sorted(
                            k
                            for k in values
                            if k.rsplit(".", 1)[0] == name and k not in required
                        )
                        if extras:
                            raise ValueError(
                                f"Unexpected oQh projection tensors for {name}: {extras}"
                            )
                        if weight_key not in expected_shapes:
                            raise ValueError(f"Unexpected oQh target module: {name}")
                        logical = expected_shapes[weight_key]
                        if len(logical) != 3:
                            raise ValueError(
                                f"Unsupported oQh projection rank for {name}: {logical}"
                            )
                        if use_oqh_format:
                            mod = oqh_loading.format_module(name, values, oqh_readers)
                            if (
                                not isinstance(mod, FormatSwitchLinear)
                                or mod.mode != "oqh"
                            ):
                                raise ValueError(
                                    f"Unexpected oQh format layer for {name}: "
                                    f"{type(mod).__name__}"
                                )
                            if (
                                (mod.num_experts, mod.output_dims, mod.input_dims)
                                != logical
                                or mod.bits != spec["bits"]
                                or mod.fmt.block != spec["block"]
                            ):
                                raise ValueError(
                                    f"oQh tensor metadata mismatch for {name}: "
                                    f"got shape={(mod.num_experts, mod.output_dims, mod.input_dims)}, "
                                    f"bits={mod.bits}, block={mod.fmt.block}; "
                                    f"expected shape={logical}, bits={spec['bits']}, "
                                    f"block={spec['block']}"
                                )
                            mod.refuse_placeholders()
                            topk = config.get_moe_config(
                                config.n_layers if ".mtp." in name else 0
                            )[1]
                            per_rows = (
                                (1, topk)
                                if name.endswith((".w1", ".w3")) and topk > 1
                                else (1,)
                            )
                            layout = mod.fmt.layout(
                                mod.input_dims,
                                mod.output_dims,
                                mod.bits,
                                mod.group_size,
                            )
                            format_load._warm_layer(
                                mod,
                                mod.fmt,
                                layout,
                                mod.input_dims,
                                {t: mod[t] for t in formats.all_tensor_names(mod.fmt)},
                                checkpoint,
                                per_rows=per_rows,
                            )
                            built_modes.add("oqh")
                        else:
                            w_arr = values[weight_key]
                            rs_arr = values[f"{name}.rscale"]
                            sg_arr = values[f"{name}.oqh_signs"]
                            n_exp, out_dim, in_dim = logical
                            bits = spec["bits"]
                            block = spec["block"]
                            if (
                                sg_arr.ndim != 2
                                or sg_arr.size == 0
                                or in_dim % block != 0
                                or sg_arr.shape != (in_dim // block, block)
                                or not mx.issubdtype(sg_arr.dtype, mx.floating)
                            ):
                                raise ValueError(
                                    f"Invalid oQh signs tensor for {name}: "
                                    f"shape={sg_arr.shape}, dtype={sg_arr.dtype}"
                                )
                            if (
                                w_arr.ndim != 3
                                or w_arr.dtype != mx.uint32
                                or w_arr.shape != (n_exp, out_dim, in_dim * bits // 32)
                            ):
                                raise ValueError(
                                    f"Invalid oQh weight tensor for {name}: "
                                    f"shape={w_arr.shape}, dtype={w_arr.dtype}"
                                )
                            if rs_arr.shape != (
                                n_exp,
                                out_dim,
                            ) or not mx.issubdtype(rs_arr.dtype, mx.floating):
                                raise ValueError(
                                    f"Invalid oQh rscale tensor for {name}: "
                                    f"shape={rs_arr.shape}, dtype={rs_arr.dtype}"
                                )
                            mod = oqh_module(name, values)
                        set_module(model, name, mod)
                        oqh_replaced.add(name)
                    for key, value in values.items():
                        module_name = key.rsplit(".", 1)[0]
                        if module_name in oqh:
                            continue
                        if module_name not in quantized and (
                            key not in expected_shapes
                            or value.shape != expected_shapes[key]
                        ):
                            raise ValueError(f"Unexpected target tensor shape: {key}")
                    model.load_weights(list(values.items()), strict=False)
                    mx.eval(values)
                    if tensor is not None:
                        # Release the whole tensors this rank sliced its part from.
                        mx.clear_cache()
                    seen.update(values)
                    loaded_bytes += sum(value.nbytes for value in values.values())
                    if number % 25 == 0:
                        logger.info(
                            "DeepSeek V4.1 loaded %d tensor groups (%.1f GiB tensors, %.1f GiB active, %.1f GiB cached)",
                            number + 1,
                            loaded_bytes / 1024**3,
                            mx.get_active_memory() / 1024**3,
                            mx.get_cache_memory() / 1024**3,
                        )
            expected = {name for name, _ in tree_flatten(model.parameters())}
            scope_keys = {key for key in mapping if in_scope(key)}
            oqh_expected = {
                name
                for name in oqh
                if name + ".weight" not in offload_keys and in_scope(name + ".weight")
            }
            if (
                seen != expected
                or replaced != set(all_quantized)
                or oqh_replaced != oqh_expected
                or (
                    not source_checkpoint
                    and (
                        seen != scope_keys - engram_keys - offload_keys
                        or replaced
                        != {
                            name
                            for name in format_spec.get("quantized_modules", {})
                            if name + ".weight" not in offload_keys
                            and in_scope(name + ".weight")
                        }
                    )
                )
            ):
                raise ValueError(
                    f"Incomplete V4.1 checkpoint; missing={sorted(expected-seen)[:8]}, extra={sorted(seen-expected)[:8]}"
                )
            if (
                checkpoint is not None
                and isinstance(recorded_modes, dict)
                and offload is None
            ):
                for mode in recorded_modes:
                    if mode not in built_modes:
                        raise format_load._refused(
                            "its config records the format but the load built no layer of it",
                            mode,
                            checkpoint,
                        )
            tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
            from .tool_parser import parse_tool_call, tool_call_end, tool_call_start

            tokenizer.has_tool_calling = True
            tokenizer.tool_call_start = tool_call_start
            tokenizer.tool_call_end = tool_call_end
            tokenizer.tool_parser = parse_tool_call
            processor = Processor(tokenizer, model.config)
            if model.config.engram_layer_ids:
                model.language_model.set_tokenizer(tokenizer)
            # Load the backbone before reserving RAM for large Engram tables.
            if not engram_ssd_offload:
                for layer in model.language_model.pipeline_layers:
                    if "engram" in layer and isinstance(
                        layer.engram.embed, DiskEngramEmbedding
                    ):
                        layer.engram.embed.make_resident()
            if use_oqh_format:
                for layer in model.language_model.pipeline_layers:
                    w1 = layer.ffn.experts.w1
                    w3 = layer.ffn.experts.w3
                    if (
                        isinstance(w1, FormatSwitchLinear)
                        and isinstance(w3, FormatSwitchLinear)
                        and "oqh_signs" in w1
                        and "oqh_signs" in w3
                    ):
                        s1, s3 = w1["oqh_signs"], w3["oqh_signs"]
                        if (
                            s1.shape == s3.shape
                            and s1.dtype == s3.dtype
                            and mx.array_equal(s1, s3).item()
                        ):
                            w3["oqh_signs"] = s1
            mx.eval(model.parameters())
            if config.a8_prefill:
                tagged = tag_dense_a8(model.language_model, config.a8_prefill_min_tokens)
                logger.info("DeepSeek V4.1 dense A8 prefill on %d projections", tagged)
            model.eval()
            if (
                built_modes
                and checkpoint is not None
                and not format_load._is_verifying(checkpoint.shown)
                and mx.default_device() == mx.gpu
            ):
                decode_fused.warm_model(model.language_model)
            return model, processor
        except BaseException:
            model.close()
            raise
        finally:
            memory_scope.close()
