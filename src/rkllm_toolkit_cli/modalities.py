from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union
import gc
import inspect
import json
import math
import tempfile

SUPPORTED_VISION_FAMILIES = (
    "qwen2-vl",
    "qwen2_5-vl",
    "qwen3-vl",
    "qwen3.5",
    "gemma-4",
    "smolvlm",
    "minicpm-v-2_6",
    "internvl3",
    "deepseekocr",
)

SUPPORTED_AUDIO_FAMILIES = ("gemma-4",)

_ARCHITECTURE_TO_VISION_FAMILY = {
    "Qwen2VLForConditionalGeneration": "qwen2-vl",
    "Qwen2_5_VLForConditionalGeneration": "qwen2_5-vl",
    "Qwen3VLForConditionalGeneration": "qwen3-vl",
    "Qwen3VLMoeForConditionalGeneration": "qwen3-vl",
    "Qwen3_5ForConditionalGeneration": "qwen3.5",
    "Qwen3_5MoeForConditionalGeneration": "qwen3.5",
    "Gemma4ForConditionalGeneration": "gemma-4",
    "SmolVLMForConditionalGeneration": "smolvlm",
    "MiniCPMV": "minicpm-v-2_6",
    "InternVLChatModel": "internvl3",
    "DeepseekOCRForCausalLM": "deepseekocr",
}

_MODEL_TYPE_TO_VISION_FAMILY = {
    "qwen2_vl": "qwen2-vl",
    "qwen2_5_vl": "qwen2_5-vl",
    "qwen3_vl": "qwen3-vl",
    "qwen3_vl_moe": "qwen3-vl",
    "qwen3_5": "qwen3.5",
    "qwen3_5_moe": "qwen3.5",
    "gemma4": "gemma-4",
    "smolvlm": "smolvlm",
    "minicpmv": "minicpm-v-2_6",
    "internvl_chat": "internvl3",
    "deepseekocr": "deepseekocr",
}


@dataclass(frozen=True)
class ModalityInfo:
    model_type: str
    architectures: Tuple[str, ...]
    has_vision: bool
    has_audio: bool
    vision_family: Optional[str] = None
    audio_family: Optional[str] = None
    unsupported_reasons: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EncoderExportResult:
    modality: str
    family: str
    rknn_path: Path
    onnx_path: Optional[Path] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def load_model_config(model_path: Union[str, Path]) -> Dict[str, Any]:
    config_path = Path(model_path) / "config.json"
    with config_path.open(encoding="utf-8") as config_file:
        return json.load(config_file)


def detect_modalities(model_config: Dict[str, Any]) -> ModalityInfo:
    model_type = str(model_config.get("model_type") or "").lower()
    architectures = tuple(
        str(arch) for arch in (model_config.get("architectures") or ())
    )

    has_vision_config = bool(model_config.get("vision_config"))
    has_audio_config = bool(model_config.get("audio_config"))

    vision_family: Optional[str] = None
    audio_family: Optional[str] = None
    unsupported_reasons: Dict[str, str] = {}

    is_gemma4_unified = (
        model_type == "gemma4_unified"
        or "Gemma4UnifiedForConditionalGeneration" in architectures
    )
    if is_gemma4_unified:
        if has_vision_config:
            unsupported_reasons["vision"] = (
                "gemma4_unified models use an integrated vision_embedder instead of a "
                "standalone vision_tower; standalone RKNN vision export is not supported."
            )
        if has_audio_config:
            unsupported_reasons["audio"] = (
                "gemma4_unified models do not provide a standalone audio_tower; "
                "standalone RKNN audio export is not supported."
            )
        return ModalityInfo(
            model_type=model_type,
            architectures=architectures,
            has_vision=has_vision_config,
            has_audio=has_audio_config,
            vision_family=None,
            audio_family=None,
            unsupported_reasons=unsupported_reasons,
        )

    matched_vision_family: Optional[str] = None
    for arch in architectures:
        if arch in _ARCHITECTURE_TO_VISION_FAMILY:
            matched_vision_family = _ARCHITECTURE_TO_VISION_FAMILY[arch]
            break
    if matched_vision_family is None and model_type in _MODEL_TYPE_TO_VISION_FAMILY:
        matched_vision_family = _MODEL_TYPE_TO_VISION_FAMILY[model_type]

    has_vision = has_vision_config or (
        matched_vision_family is not None and matched_vision_family != "gemma-4"
    )
    if has_vision:
        if matched_vision_family is not None:
            vision_family = matched_vision_family
        else:
            unsupported_reasons["vision"] = (
                f"No built-in RKNN vision exporter for model_type={model_type!r} "
                f"(architectures={list(architectures)!r})."
            )

    has_audio = has_audio_config
    if has_audio:
        if "Gemma4ForConditionalGeneration" in architectures or model_type == "gemma4":
            audio_family = "gemma-4"
        else:
            unsupported_reasons["audio"] = (
                f"No built-in RKNN audio exporter for model_type={model_type!r} "
                f"(architectures={list(architectures)!r})."
            )

    return ModalityInfo(
        model_type=model_type,
        architectures=architectures,
        has_vision=has_vision,
        has_audio=has_audio,
        vision_family=vision_family,
        audio_family=audio_family,
        unsupported_reasons=unsupported_reasons,
    )


def default_vision_dimensions(vision_family: str) -> Tuple[int, int]:
    if vision_family == "qwen2-vl":
        return (392, 392)
    return (448, 448)


def parse_vision_size_spec(spec: str) -> Tuple[int, int]:
    raw = spec.strip().lower()
    if not raw:
        raise ValueError("Vision size specification cannot be empty.")
    parts = raw.split("x")
    if len(parts) == 1:
        try:
            size = int(parts[0])
        except ValueError as exc:
            raise ValueError(
                f"Invalid vision size {spec!r}: expected '<size>' or '<height>x<width>'."
            ) from exc
        height, width = size, size
    elif len(parts) == 2:
        try:
            height = int(parts[0])
            width = int(parts[1])
        except ValueError as exc:
            raise ValueError(
                f"Invalid vision size {spec!r}: expected '<size>' or '<height>x<width>'."
            ) from exc
    else:
        raise ValueError(
            f"Invalid vision size {spec!r}: expected '<size>' or '<height>x<width>'."
        )
    if height < 1 or width < 1:
        raise ValueError(
            f"Vision size must be positive (got {height}x{width} from {spec!r})."
        )
    return (height, width)


def parse_vision_sizes(specs: Sequence[str]) -> List[Tuple[int, int]]:
    parsed: List[Tuple[int, int]] = []
    seen = set()
    for entry in specs:
        for token in entry.split(","):
            dims = parse_vision_size_spec(token)
            if dims not in seen:
                seen.add(dims)
                parsed.append(dims)
    if not parsed:
        raise ValueError("At least one vision size must be specified.")
    return parsed


def format_vision_size_tag(height: int, width: int) -> str:
    if height == width:
        return f"{height}"
    return f"{height}x{width}"


def resolve_vision_geometry(
    vision_family: str,
    model_config: Dict[str, Any],
    batch_size: int = 1,
    height: Optional[int] = None,
    width: Optional[int] = None,
) -> Dict[str, int]:
    if vision_family not in SUPPORTED_VISION_FAMILIES:
        raise ValueError(
            f"Unsupported vision family: {vision_family!r}. "
            f"Supported: {', '.join(SUPPORTED_VISION_FAMILIES)}"
        )

    default_h, default_w = default_vision_dimensions(vision_family)
    resolved_h = default_h if height is None else height
    resolved_w = default_w if width is None else width

    if min(batch_size, resolved_h, resolved_w) < 1:
        raise ValueError(
            f"Vision batch_size, height, and width must be positive (got "
            f"batch_size={batch_size}, height={resolved_h}, width={resolved_w})."
        )

    vision_cfg = model_config.get("vision_config") or {}

    if vision_family in ("qwen2-vl", "qwen2_5-vl"):
        patch_size = int(vision_cfg.get("patch_size", 14))
        spatial_merge = int(vision_cfg.get("spatial_merge_size", 2))
        divisor = patch_size * spatial_merge
        if resolved_h % divisor != 0 or resolved_w % divisor != 0:
            raise ValueError(
                f"{vision_family} requires height and width divisible by {divisor} "
                f"(got {resolved_h}x{resolved_w})."
            )
        return {
            "batch_size": batch_size,
            "height": resolved_h,
            "width": resolved_w,
            "patch_size": patch_size,
        }

    if vision_family in ("qwen3-vl", "qwen3.5"):
        patch_size = int(vision_cfg.get("patch_size", 16))
        spatial_merge = int(vision_cfg.get("spatial_merge_size", 2))
        divisor = patch_size * spatial_merge
        if resolved_h % divisor != 0 or resolved_w % divisor != 0:
            raise ValueError(
                f"{vision_family} requires height and width divisible by {divisor} "
                f"(got {resolved_h}x{resolved_w})."
            )
        return {
            "batch_size": batch_size,
            "height": resolved_h,
            "width": resolved_w,
            "patch_size": patch_size,
        }

    if vision_family == "gemma-4":
        patch_size = int(vision_cfg.get("patch_size", 16))
        pooling_kernel_size = int(vision_cfg.get("pooling_kernel_size", 3))
        align_size = patch_size * pooling_kernel_size
        align_h = ((resolved_h + align_size - 1) // align_size) * align_size
        align_w = ((resolved_w + align_size - 1) // align_size) * align_size
        return {
            "batch_size": batch_size,
            "height": align_h,
            "width": align_w,
            "requested_height": resolved_h,
            "requested_width": resolved_w,
            "patch_size": patch_size,
            "align_size": align_size,
        }

    return {
        "batch_size": batch_size,
        "height": resolved_h,
        "width": resolved_w,
    }


def build_vision_rknn_params(
    vision_family: str,
    geometry: Dict[str, int],
) -> Dict[str, Any]:
    import numpy as np

    batch_size = geometry["batch_size"]
    height = geometry["height"]
    width = geometry["width"]

    if vision_family in ("qwen2-vl", "qwen2_5-vl"):
        mean_values = [[0.48145466 * 255, 0.4578275 * 255, 0.40821073 * 255]]
        std_values = [[0.26862954 * 255, 0.26130258 * 255, 0.27577711 * 255]]
    elif vision_family == "internvl3":
        mean_values = [[0.485 * 255, 0.456 * 255, 0.406 * 255]]
        std_values = [[0.229 * 255, 0.224 * 255, 0.225 * 255]]
    elif vision_family == "gemma-4":
        mean_values = [[0, 0, 0]]
        std_values = [[255, 255, 255]]
    else:
        mean_values = [[0.5 * 255, 0.5 * 255, 0.5 * 255]]
        std_values = [[0.5 * 255, 0.5 * 255, 0.5 * 255]]

    op_target: Optional[Dict[str, str]] = None
    disable_rules: List[str] = []
    input_initial_val: Optional[List[Any]] = None

    if vision_family == "qwen2_5-vl":
        patch_size = geometry.get("patch_size", 14)
        grid_t = (batch_size + 1) // 2
        inputs = ["pixel", "grid_thw"]
        input_size_list = [[batch_size, 3, height, width], [1, 3]]
        input_initial_val = [
            None,
            np.array(
                [[grid_t, height // patch_size, width // patch_size]], dtype=np.int64
            ),
        ]
        op_target = {"/vpm/patch_embed/proj/Conv_output_0_conv_tp_sw": "cpu"}
    elif vision_family in ("qwen3-vl", "qwen3.5"):
        patch_size = geometry.get("patch_size", 16)
        grid_t = (batch_size + 1) // 2
        inputs = ["pixel", "grid_thw"]
        input_size_list = [[batch_size, 3, height, width], [1, 3]]
        input_initial_val = [
            None,
            np.array(
                [[grid_t, height // patch_size, width // patch_size]], dtype=np.int64
            ),
        ]
    elif vision_family == "gemma-4":
        patch_size = geometry.get("patch_size", 16)
        num_patches_h = height // patch_size
        num_patches_w = width // patch_size
        num_patches = num_patches_h * num_patches_w
        y, x = np.meshgrid(
            np.arange(num_patches_h), np.arange(num_patches_w), indexing="ij"
        )
        pos_ids = np.stack([x, y], axis=-1).reshape(1, -1, 2).astype(np.int64)
        inputs = ["pixel", "pixel_position_ids"]
        input_size_list = [[batch_size, 3, height, width], [1, num_patches, 2]]
        input_initial_val = [None, pos_ids]
    else:
        inputs = ["pixel"]
        input_size_list = [[batch_size, 3, height, width]]

    if vision_family == "deepseekocr":
        disable_rules = ["convert_rs_add_rs_to_rs_gather_elements"]

    return {
        "mean_values": mean_values,
        "std_values": std_values,
        "inputs": inputs,
        "input_size_list": input_size_list,
        "input_initial_val": input_initial_val,
        "op_target": op_target,
        "disable_rules": disable_rules,
    }


@contextmanager
def _patch_transformers_sdpa_mask_for_onnx():
    """Avoid Transformers 5.x sdpa_mask treating 0-D traced shape tensors as 1-D cache_position."""
    import torch

    try:
        from transformers import masking_utils
    except ImportError:
        yield
        return

    original_sdpa_mask = getattr(masking_utils, "sdpa_mask", None)
    if original_sdpa_mask is None:
        yield
        return

    def _safe_sdpa_mask(batch_size, q_length, kv_length, *args, **kwargs):
        if isinstance(batch_size, torch.Tensor) and batch_size.ndim == 0:
            batch_size = int(batch_size.item())
        if isinstance(q_length, torch.Tensor) and q_length.ndim == 0:
            q_length = int(q_length.item())
        if isinstance(kv_length, torch.Tensor) and kv_length.ndim == 0:
            kv_length = int(kv_length.item())
        # torch.vmap fails inside TorchScript ONNX tracing (_Map_base::at);
        # Transformers' non-vmap broadcasting path produces the identical mask.
        kwargs["use_vmap"] = False
        return original_sdpa_mask(batch_size, q_length, kv_length, *args, **kwargs)

    masking_utils.sdpa_mask = _safe_sdpa_mask
    try:
        yield
    finally:
        masking_utils.sdpa_mask = original_sdpa_mask


def _torch_onnx_export(model, args, savepath: Path, **kwargs) -> None:
    import torch

    export_sig = inspect.signature(torch.onnx.export)
    if "dynamo" in export_sig.parameters and "dynamo" not in kwargs:
        kwargs["dynamo"] = False

    savepath.parent.mkdir(parents=True, exist_ok=True)
    with _patch_transformers_sdpa_mask_for_onnx(), torch.no_grad():
        torch.onnx.export(model, args, str(savepath), **kwargs)


def _load_safetensors_prefixes(
    model_path: Path, prefixes: Tuple[str, ...]
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Load only tensors matching given prefixes from safetensors shards in float32.

    Returns None if the checkpoint does not contain safetensors files so callers
    can fall back to full HuggingFace from_pretrained() loading.
    """
    from safetensors import safe_open
    import torch

    index_path = model_path / "model.safetensors.index.json"
    single_path = model_path / "model.safetensors"
    if index_path.is_file():
        with index_path.open(encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        files_to_keys: Dict[Path, List[str]] = {}
        for key, filename in weight_map.items():
            if any(key.startswith(prefix) for prefix in prefixes):
                files_to_keys.setdefault(model_path / filename, []).append(key)
        if not files_to_keys:
            return None
    elif single_path.is_file():
        files_to_keys = {single_path: []}
    else:
        return None

    grouped: Dict[str, Dict[str, Any]] = {prefix: {} for prefix in prefixes}
    for shard_path, keys in files_to_keys.items():
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            target_keys = keys if keys else f.keys()
            for key in target_keys:
                for prefix in prefixes:
                    if key.startswith(prefix):
                        grouped[prefix][key[len(prefix) :]] = f.get_tensor(key).to(
                            dtype=torch.float32
                        )
                        break

    if not all(grouped[prefix] for prefix in prefixes):
        return None
    return grouped


@contextmanager
def _patch_gemma4_for_onnx():
    """Patch Gemma 4 vision/audio ops for TorchScript ONNX & RKNN compatibility.

    1. Gemma4ClippableLinear: dynamic clamp bounds (matches Rockchip's upstream
       modeling_gemma4.py workaround for RKNN Clip conversion).
    2. Gemma4AudioAttention._extract_block_context: replace tensor.unfold() with
       an equivalent index_select + reshape (TorchScript ONNX cannot export
       Unfold when input shape comes from Pad).
    """
    from transformers.models.gemma4 import modeling_gemma4
    import torch
    import torch.nn.functional as F

    clip_cls = getattr(modeling_gemma4, "Gemma4ClippableLinear", None)
    attn_cls = getattr(modeling_gemma4, "Gemma4AudioAttention", None)
    orig_clip_forward = clip_cls.forward if clip_cls is not None else None
    orig_extract_block_context = (
        attn_cls._extract_block_context if attn_cls is not None else None
    )

    if clip_cls is not None:

        def _dynamic_clamp(hidden_states, min_value, max_value):
            zero = hidden_states.sum() * 0.0
            min_val = (
                min_value.to(dtype=hidden_states.dtype, device=hidden_states.device)
                + zero
            )
            max_val = (
                max_value.to(dtype=hidden_states.dtype, device=hidden_states.device)
                + zero
            )
            return torch.clamp(hidden_states, min=min_val, max=max_val)

        def _patched_clip_forward(self, hidden_states):
            if self.use_clipped_linears:
                hidden_states = _dynamic_clamp(
                    hidden_states, self.input_min, self.input_max
                )
            hidden_states = self.linear(hidden_states)
            if self.use_clipped_linears:
                hidden_states = _dynamic_clamp(
                    hidden_states, self.output_min, self.output_max
                )
            return hidden_states

        clip_cls.forward = _patched_clip_forward

    if attn_cls is not None:

        def _patched_extract_block_context(self, hidden_states):
            batch_size, seq_len, num_heads, head_dim = hidden_states.shape
            padded = F.pad(
                hidden_states,
                (
                    0,
                    0,
                    0,
                    0,
                    self.max_past_horizon,
                    self.max_future_horizon + self.chunk_size - 1,
                ),
            )
            num_blocks = (seq_len + self.chunk_size - 1) // self.chunk_size
            block_starts = (
                torch.arange(num_blocks, device=hidden_states.device) * self.chunk_size
            )
            offsets = torch.arange(self.context_size, device=hidden_states.device)
            indices = (block_starts[:, None] + offsets[None, :]).reshape(-1)
            gathered = torch.index_select(padded, 1, indices)
            return gathered.reshape(
                batch_size, num_blocks, self.context_size, num_heads, head_dim
            ).contiguous()

        attn_cls._extract_block_context = _patched_extract_block_context

    try:
        yield
    finally:
        if clip_cls is not None and orig_clip_forward is not None:
            clip_cls.forward = orig_clip_forward
        if attn_cls is not None and orig_extract_block_context is not None:
            attn_cls._extract_block_context = orig_extract_block_context


def _export_vision_to_onnx(
    model_path: Path,
    onnx_path: Path,
    vision_family: str,
    geometry: Dict[str, int],
    device: str = "cpu",
) -> None:
    import torch

    batch_size = geometry["batch_size"]
    height = geometry["height"]
    width = geometry["width"]
    path_str = str(model_path)

    if vision_family == "qwen2-vl":
        from transformers import Qwen2VLForConditionalGeneration

        patch_size = geometry["patch_size"]
        vlm = Qwen2VLForConditionalGeneration.from_pretrained(
            path_str, dtype=torch.float32, attn_implementation="eager"
        )
        visual = vlm.model.visual.eval().to(device)
        del vlm
        gc.collect()

        grid = ((batch_size + 1) // 2, height // patch_size, width // patch_size)
        t, h, w = grid
        rotary = visual.rot_pos_emb(torch.tensor([grid], device=device))
        lengths = torch.arange(t + 1, dtype=torch.int32, device=device) * (h * w)

        class _Qwen2VisionWrapper(torch.nn.Module):
            def __init__(self, visual_mod, grid_shape, batch, rot, seqlens, patch):
                super().__init__()
                self.visual = visual_mod
                self.grid = grid_shape
                self.pad_frames = grid_shape[0] * 2 - batch
                self.patch_size = patch
                angles = torch.cat((rot, rot), dim=-1)
                self.register_buffer("cos", angles.cos())
                self.register_buffer("sin", angles.sin())
                self.register_buffer("cu_seqlens", seqlens)

            def forward(self, pixel):
                if self.pad_frames:
                    pixel = torch.cat((pixel, pixel[-1:]), dim=0)
                gt, gh, gw = self.grid
                p = self.patch_size
                patches = pixel.reshape(gt, 2, 3, gh // 2, 2, p, gw // 2, 2, p)
                patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
                hidden = self.visual.patch_embed(
                    patches.reshape(gt * gh * gw, 3 * 2 * p * p)
                )
                for block in self.visual.blocks:
                    hidden = block(
                        hidden,
                        cu_seqlens=self.cu_seqlens,
                        position_embeddings=(self.cos, self.sin),
                    )
                return self.visual.merger(hidden)

        wrapper = _Qwen2VisionWrapper(
            visual, grid, batch_size, rotary, lengths, patch_size
        ).eval()
        pixel = torch.randn(batch_size, 3, height, width, device=device)
        _torch_onnx_export(
            wrapper,
            pixel,
            onnx_path,
            input_names=["pixel"],
            output_names=["image_embeddings"],
            opset_version=18,
        )
        del wrapper, visual
        gc.collect()
        return

    if vision_family in ("qwen2_5-vl", "qwen3-vl", "qwen3.5"):
        from transformers import AutoConfig
        from transformers import AutoModel
        from transformers import Qwen2_5_VLForConditionalGeneration
        from transformers import Qwen3VLForConditionalGeneration

        patch_size = geometry["patch_size"]
        model_class = {
            "qwen2_5-vl": Qwen2_5_VLForConditionalGeneration,
            "qwen3-vl": Qwen3VLForConditionalGeneration,
            "qwen3.5": AutoModel,
        }[vision_family]

        class _QwenVisionWrapper(torch.nn.Module):
            def __init__(self, visual_mod, batch, patch):
                super().__init__()
                self.vpm = visual_mod
                self.patch_size = patch
                self.pad_last_frame = batch % 2 != 0

            def forward(self, pixel, grid_thw):
                if self.pad_last_frame:
                    pixel = torch.cat((pixel, pixel[-1:]), dim=0)
                t, h, w = grid_thw[0].unbind()
                p = self.patch_size
                patches = pixel.reshape(t, 2, 3, h // 2, 2, p, w // 2, 2, p)
                patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
                output = self.vpm(
                    patches.reshape(t * h * w, 3 * 2 * p * p), grid_thw=grid_thw
                )
                if hasattr(output, "pooler_output"):
                    features = getattr(output, "deepstack_features", None)
                    if features:
                        return (output.pooler_output, *features)
                    return output.pooler_output
                return output

        visual_mod = None
        if vision_family == "qwen3.5":
            sub_weights = _load_safetensors_prefixes(model_path, ("model.visual.",))
            if sub_weights is not None:
                try:
                    config = AutoConfig.from_pretrained(path_str)
                    vision_cfg = getattr(config, "vision_config", None)
                    if vision_cfg is not None:
                        vision_cfg._attn_implementation = "eager"
                        if getattr(config, "model_type", "") == "qwen3_5_moe":
                            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
                                Qwen3_5MoeVisionModel as qwen35_visual_cls,
                            )
                        else:
                            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                                Qwen3_5VisionModel as qwen35_visual_cls,
                            )
                        candidate = qwen35_visual_cls(vision_cfg).to(
                            dtype=torch.float32
                        )
                        candidate.load_state_dict(
                            sub_weights["model.visual."], strict=True
                        )
                        visual_mod = candidate
                except Exception as exc:
                    print(
                        f"Warning: Fast vision-only load failed ({exc}); "
                        "falling back to full model load."
                    )
                finally:
                    del sub_weights
                    gc.collect()

        if visual_mod is None:
            vlm = model_class.from_pretrained(
                path_str,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
            visual_mod = getattr(vlm, "model", vlm).visual
            del vlm
            gc.collect()

        wrapper = (
            _QwenVisionWrapper(visual_mod, batch_size, patch_size).eval().to(device)
        )
        del visual_mod
        gc.collect()

        pixel = torch.randn(batch_size, 3, height, width, device=device)
        grid_thw = torch.tensor(
            [[(batch_size + 1) // 2, height // patch_size, width // patch_size]],
            dtype=torch.int64,
            device=device,
        )
        _torch_onnx_export(
            wrapper,
            (pixel, grid_thw),
            onnx_path,
            input_names=["pixel", "grid_thw"],
            dynamic_axes={"pixel": {2: "height", 3: "width"}},
            opset_version=15,
        )
        del wrapper
        gc.collect()
        return

    if vision_family == "gemma-4":
        from transformers import AutoConfig
        from transformers import Gemma4ForConditionalGeneration
        from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

        patch_size = geometry["patch_size"]

        class _Gemma4VisionWrapper(torch.nn.Module):
            def __init__(self, vision_tower, embed_vision, patch):
                super().__init__()
                self.vision_tower = vision_tower
                self.embed_vision = embed_vision
                self.patch_size = patch

            def forward(self, pixel, pixel_position_ids):
                pixel = pixel.float()
                b, c, h, w = pixel.shape
                num_patches_h = h // self.patch_size
                num_patches_w = w // self.patch_size
                patched = pixel.reshape(
                    b, c, num_patches_h, self.patch_size, num_patches_w, self.patch_size
                )
                patched = patched.permute(0, 2, 4, 3, 5, 1).contiguous()
                patched = patched.reshape(b, num_patches_h * num_patches_w, -1)
                last_hidden = self.vision_tower(
                    patched, pixel_position_ids
                ).last_hidden_state
                return self.embed_vision(inputs_embeds=last_hidden)

        sub_weights = _load_safetensors_prefixes(
            model_path, ("model.vision_tower.", "model.embed_vision.")
        )
        if sub_weights is not None:
            config = AutoConfig.from_pretrained(path_str, trust_remote_code=True)
            config.vision_config._attn_implementation = "eager"
            vision_tower = Gemma4VisionModel(config.vision_config).to(
                dtype=torch.float32
            )
            embed_vision = Gemma4MultimodalEmbedder(
                config.vision_config, config.text_config
            ).to(dtype=torch.float32)
            vision_tower.load_state_dict(
                sub_weights["model.vision_tower."], strict=True
            )
            embed_vision.load_state_dict(
                sub_weights["model.embed_vision."], strict=True
            )
            vision_tower = vision_tower.eval().to(device)
            embed_vision = embed_vision.eval().to(device)
            del sub_weights
            gc.collect()
        else:
            vlm = Gemma4ForConditionalGeneration.from_pretrained(
                path_str,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            ).eval()
            vision_tower = vlm.model.vision_tower.eval().to(device)
            embed_vision = vlm.model.embed_vision.eval().to(device)
            del vlm
            gc.collect()

        wrapper = _Gemma4VisionWrapper(vision_tower, embed_vision, patch_size).eval()
        num_patches_h = height // patch_size
        num_patches_w = width // patch_size
        fake_input = torch.randint(
            0, 255, (batch_size, 3, height, width), dtype=torch.float32, device=device
        )
        y, x = torch.meshgrid(
            torch.arange(num_patches_h, device=device),
            torch.arange(num_patches_w, device=device),
            indexing="ij",
        )
        fake_pos_ids = torch.stack([x, y], dim=-1).reshape(1, -1, 2).to(torch.int64)

        with _patch_gemma4_for_onnx():
            _torch_onnx_export(
                wrapper,
                (fake_input, fake_pos_ids),
                onnx_path,
                input_names=["pixel", "pixel_position_ids"],
                output_names=["last_hidden_state"],
                dynamic_axes={
                    "pixel": {2: "height", 3: "width"},
                    "pixel_position_ids": {1: "max_patches"},
                },
                opset_version=19,
            )
        del wrapper, vision_tower, embed_vision
        gc.collect()
        return

    if vision_family == "smolvlm":
        from transformers import SmolVLMForConditionalGeneration

        class _SmolVLMVisionWrapper(torch.nn.Module):
            def __init__(self, vision_model, connector):
                super().__init__()
                self.vpm = vision_model
                self.connector = connector

            def forward(self, pixel_values):
                hidden = self.vpm(pixel_values).last_hidden_state
                return self.connector(hidden)

        vlm = SmolVLMForConditionalGeneration.from_pretrained(
            path_str,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        ).eval()
        wrapper = (
            _SmolVLMVisionWrapper(vlm.model.vision_model, vlm.model.connector)
            .to(device=device, dtype=torch.float32)
            .eval()
        )
        del vlm
        gc.collect()

        pixel = torch.randn(
            batch_size, 3, height, width, device=device, dtype=torch.float32
        )
        _torch_onnx_export(
            wrapper,
            pixel,
            onnx_path,
            input_names=["pixel"],
            dynamic_axes={"pixel": {2: "height", 3: "width"}},
            opset_version=15,
        )
        del wrapper
        gc.collect()
        return

    if vision_family == "minicpm-v-2_6":
        from transformers import AutoModel

        class _MiniCPMV26VisionWrapper(torch.nn.Module):
            def __init__(self, vlm_mod, batch, in_h, in_w):
                super().__init__()
                self.vpm = vlm_mod.vpm
                self.resampler = vlm_mod.resampler
                patch_size = vlm_mod.config.patch_size
                num_patches_per_side = vlm_mod.vpm.embeddings.num_patches_per_side
                tgt_sizes = torch.tensor(
                    [[in_h // patch_size, math.ceil(in_w / patch_size)]],
                    dtype=torch.int32,
                )
                patch_attention_mask = torch.ones(
                    size=(batch, in_h // patch_size, in_w // patch_size),
                    dtype=torch.bool,
                    device=vlm_mod.device,
                )
                max_nb_patches_h = in_h // patch_size
                max_nb_patches_w = in_w // patch_size
                boundaries = torch.arange(
                    1 / num_patches_per_side, 1.0, 1 / num_patches_per_side
                )
                position_ids = torch.full(
                    size=(batch, max_nb_patches_h * max_nb_patches_w),
                    fill_value=0,
                )
                for batch_idx, p_attn_mask in enumerate(patch_attention_mask):
                    nb_patches_h = tgt_sizes[batch_idx][0]
                    nb_patches_w = tgt_sizes[batch_idx][1]
                    fractional_coords_h = torch.arange(0, 1 - 1e-6, 1 / nb_patches_h)
                    fractional_coords_w = torch.arange(0, 1 - 1e-6, 1 / nb_patches_w)
                    bucket_coords_h = torch.bucketize(
                        fractional_coords_h, boundaries, right=True
                    )
                    bucket_coords_w = torch.bucketize(
                        fractional_coords_w, boundaries, right=True
                    )
                    pos_ids = (
                        bucket_coords_h[:, None] * num_patches_per_side
                        + bucket_coords_w
                    ).flatten()
                    position_ids[batch_idx][p_attn_mask.view(-1).cpu()] = pos_ids
                self.register_buffer("position_ids", position_ids.to(vlm_mod.device))

                pos_embed = []
                for i in range(batch):
                    tgt_h, tgt_w = tgt_sizes[i]
                    pos_embed.append(
                        self.resampler.pos_embed[:tgt_h, :tgt_w, :]
                        .reshape((tgt_h * tgt_w, -1))
                        .to(torch.float32)
                    )
                self.register_buffer(
                    "pos_embed",
                    torch.nn.utils.rnn.pad_sequence(
                        pos_embed, batch_first=True, padding_value=0.0
                    ).permute(1, 0, 2),
                )

            def forward(self, pixel_values):
                bs = pixel_values.size(0)
                patch_embeds = self.vpm.embeddings.patch_embedding(pixel_values)
                embeddings = patch_embeds.flatten(2).transpose(1, 2)
                hidden_states = embeddings + self.vpm.embeddings.position_embedding(
                    self.position_ids
                )
                last_hidden = self.vpm.encoder(inputs_embeds=hidden_states)[0]
                last_hidden = self.vpm.post_layernorm(last_hidden)
                x = self.resampler.kv_proj(last_hidden)
                x = self.resampler.ln_kv(x).permute(1, 0, 2)
                q = self.resampler.ln_q(self.resampler.query)
                out = self.resampler.attn(
                    self.resampler._repeat(q, bs), x + self.pos_embed, x
                )[0]
                x = out.permute(1, 0, 2)
                x = self.resampler.ln_post(x)
                return x @ self.resampler.proj

        vlm = (
            AutoModel.from_pretrained(
                path_str, trust_remote_code=True, dtype=torch.float32
            )
            .to(device=device, dtype=torch.float32)
            .eval()
        )
        wrapper = _MiniCPMV26VisionWrapper(vlm, batch_size, height, width).eval()
        del vlm
        gc.collect()

        pixel = torch.randn(
            batch_size, 3, height, width, device=device, dtype=torch.float32
        )
        _torch_onnx_export(
            wrapper,
            pixel,
            onnx_path,
            input_names=["pixel"],
            opset_version=15,
        )
        del wrapper
        gc.collect()
        return

    if vision_family == "internvl3":
        from transformers import AutoModel

        model = (
            AutoModel.from_pretrained(
                path_str,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            .to(device=device, dtype=torch.float32)
            .eval()
        )
        model.forward = model.extract_feature
        pixel = torch.randn(
            batch_size, 3, height, width, device=device, dtype=torch.float32
        )
        _torch_onnx_export(model, pixel, onnx_path, input_names=["pixel"])
        del model
        gc.collect()
        return

    if vision_family == "deepseekocr":
        from transformers import AutoModel

        class _DeepSeekOCRVisionWrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.sam_model = inner.sam_model
                self.vision_model = inner.vision_model
                self.view_seperator = inner.view_seperator
                self.image_newline = inner.image_newline
                self.projector = inner.projector

            def forward(self, pixel_value):
                global_features_1 = self.sam_model(pixel_value)
                global_features_2 = self.vision_model(pixel_value, global_features_1)
                global_features = torch.cat(
                    (
                        global_features_2[:, 1:],
                        global_features_1.flatten(2).permute(0, 2, 1),
                    ),
                    dim=-1,
                )
                global_features = self.projector(global_features)
                _, hw, n_dim = global_features.shape
                h = w = int(hw**0.5)
                global_features = global_features.view(h, w, n_dim)
                global_features = torch.cat(
                    [
                        global_features,
                        self.image_newline[None, None, :].expand(h, 1, n_dim),
                    ],
                    dim=1,
                )
                global_features = global_features.view(-1, n_dim)
                return torch.cat([global_features, self.view_seperator[None, :]], dim=0)

        vlm = (
            AutoModel.from_pretrained(
                path_str,
                attn_implementation="eager",
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            .to(device=device, dtype=torch.float32)
            .eval()
        )
        wrapper = _DeepSeekOCRVisionWrapper(vlm.model).to(torch.float32).eval()
        del vlm
        gc.collect()

        pixel = torch.randn(
            batch_size, 3, height, width, device=device, dtype=torch.float32
        )
        _torch_onnx_export(
            wrapper,
            pixel,
            onnx_path,
            input_names=["pixel"],
            opset_version=18,
        )
        del wrapper
        gc.collect()
        return

    raise ValueError(f"Unsupported vision family: {vision_family!r}")


def _export_audio_to_onnx(
    model_path: Path,
    onnx_path: Path,
    audio_family: str,
    batch_size: int = 1,
    max_mel_frames: int = 756,
    mel_bins: int = 128,
    device: str = "cpu",
) -> None:
    if audio_family != "gemma-4":
        raise ValueError(
            f"Unsupported audio family: {audio_family!r}. "
            f"Supported: {', '.join(SUPPORTED_AUDIO_FAMILIES)}"
        )

    from transformers import AutoConfig
    from transformers import Gemma4ForConditionalGeneration
    from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder
    import torch

    class _Gemma4AudioWrapper(torch.nn.Module):
        def __init__(self, audio_tower, embed_audio):
            super().__init__()
            self.audio_tower = audio_tower
            self.embed_audio = embed_audio

        def forward(self, input_features, input_features_mask):
            outputs = self.audio_tower(
                input_features=input_features,
                attention_mask=input_features_mask,
                return_dict=True,
            )
            return self.embed_audio(outputs.last_hidden_state)

    path_str = str(model_path)
    config = AutoConfig.from_pretrained(path_str, trust_remote_code=True)
    # RKNN runs the audio tower internally in FP16; stock -1e9 overflows FP16 to -inf.
    config.audio_config.attention_invalid_logits_value = -3e4

    sub_weights = _load_safetensors_prefixes(
        model_path, ("model.audio_tower.", "model.embed_audio.")
    )
    if sub_weights is not None:
        config.audio_config._attn_implementation = "eager"
        audio_tower = Gemma4AudioModel(config.audio_config).to(dtype=torch.float32)
        embed_audio = Gemma4MultimodalEmbedder(
            config.audio_config, config.text_config
        ).to(dtype=torch.float32)
        audio_tower.load_state_dict(sub_weights["model.audio_tower."], strict=True)
        embed_audio.load_state_dict(sub_weights["model.embed_audio."], strict=True)
        audio_tower = audio_tower.eval().to(device)
        embed_audio = embed_audio.eval().to(device)
        del sub_weights
        gc.collect()
    else:
        vlm = Gemma4ForConditionalGeneration.from_pretrained(
            path_str,
            config=config,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        ).eval()
        audio_tower = vlm.model.audio_tower.eval().to(device)
        embed_audio = vlm.model.embed_audio.eval().to(device)
        del vlm
        gc.collect()

    wrapper = _Gemma4AudioWrapper(audio_tower, embed_audio).eval()
    input_features = torch.zeros(
        batch_size, max_mel_frames, mel_bins, dtype=torch.float32, device=device
    )
    input_features_mask = torch.ones(
        batch_size, max_mel_frames, dtype=torch.float32, device=device
    )

    with _patch_gemma4_for_onnx():
        _torch_onnx_export(
            wrapper,
            (input_features, input_features_mask),
            onnx_path,
            input_names=["input_features", "input_features_mask"],
            output_names=["hidden_states"],
            opset_version=19,
        )

    del wrapper, audio_tower, embed_audio
    gc.collect()


def compile_onnx_to_rknn(
    onnx_path: Union[str, Path],
    output_path: Union[str, Path],
    platform: str,
    *,
    mean_values: Optional[List[List[float]]] = None,
    std_values: Optional[List[List[float]]] = None,
    inputs: Optional[List[str]] = None,
    input_size_list: Optional[List[List[int]]] = None,
    input_initial_val: Optional[List[Any]] = None,
    op_target: Optional[Dict[str, str]] = None,
    disable_rules: Optional[List[str]] = None,
) -> Path:
    from rknn.api import RKNN  # type: ignore

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    config_kwargs: Dict[str, Any] = {"target_platform": platform}
    if disable_rules:
        config_kwargs["disable_rules"] = disable_rules
    if mean_values is not None:
        config_kwargs["mean_values"] = mean_values
    if std_values is not None:
        config_kwargs["std_values"] = std_values
    if op_target is not None:
        config_kwargs["op_target"] = op_target

    load_kwargs: Dict[str, Any] = {}
    if inputs is not None:
        load_kwargs["inputs"] = inputs
    if input_size_list is not None:
        load_kwargs["input_size_list"] = input_size_list
    if input_initial_val is not None:
        load_kwargs["input_initial_val"] = input_initial_val

    rknn = RKNN(verbose=False)
    try:
        status = rknn.config(**config_kwargs)
        if status != 0:
            raise RuntimeError(f"RKNN config failed with status {status}")
        status = rknn.load_onnx(str(onnx_path), **load_kwargs)
        if status != 0:
            raise RuntimeError(f"RKNN load_onnx failed with status {status}")
        status = rknn.build(do_quantization=False, dataset=None)
        if status != 0:
            raise RuntimeError(f"RKNN build failed with status {status}")
        status = rknn.export_rknn(str(output))
        if status != 0:
            raise RuntimeError(f"RKNN export_rknn failed with status {status}")
    finally:
        rknn.release()

    return output


def export_vision_rknn(
    model_path: Union[str, Path],
    output_path: Union[str, Path],
    platform: str,
    *,
    model_config: Optional[Dict[str, Any]] = None,
    vision_family: Optional[str] = None,
    batch_size: int = 1,
    height: Optional[int] = None,
    width: Optional[int] = None,
    device: str = "cpu",
    onnx_path: Optional[Union[str, Path]] = None,
) -> EncoderExportResult:
    source_dir = Path(model_path)
    config = model_config if model_config is not None else load_model_config(source_dir)
    if vision_family is None:
        modality = detect_modalities(config)
        if modality.vision_family is None:
            reason = modality.unsupported_reasons.get(
                "vision", "Model does not declare a supported vision encoder."
            )
            raise ValueError(reason)
        vision_family = modality.vision_family

    geometry = resolve_vision_geometry(
        vision_family,
        config,
        batch_size=batch_size,
        height=height,
        width=width,
    )
    if "requested_height" in geometry and (
        geometry["requested_height"] != geometry["height"]
        or geometry["requested_width"] != geometry["width"]
    ):
        print(
            f"Aligned {vision_family} vision size from "
            f"{geometry['requested_height']}x{geometry['requested_width']} to "
            f"{geometry['height']}x{geometry['width']} "
            f"(multiple of {geometry['align_size']})."
        )

    rknn_params = build_vision_rknn_params(vision_family, geometry)

    if onnx_path is not None:
        target_onnx = Path(onnx_path)
        print(
            f"Exporting {vision_family} vision encoder ONNX ({geometry['height']}x{geometry['width']}) "
            f"to {target_onnx}..."
        )
        _export_vision_to_onnx(
            source_dir, target_onnx, vision_family, geometry, device=device
        )
        print(f"Compiling vision ONNX to RKNN for {platform} -> {output_path}...")
        rknn_file = compile_onnx_to_rknn(
            target_onnx, output_path, platform, **rknn_params
        )
        saved_onnx: Optional[Path] = target_onnx
    else:
        with tempfile.TemporaryDirectory(prefix="rkllm-vision-onnx-") as tmp_dir:
            temp_onnx = Path(tmp_dir) / f"{source_dir.name}-vision.onnx"
            print(
                f"Exporting {vision_family} vision encoder ONNX ({geometry['height']}x{geometry['width']})..."
            )
            _export_vision_to_onnx(
                source_dir, temp_onnx, vision_family, geometry, device=device
            )
            print(f"Compiling vision ONNX to RKNN for {platform} -> {output_path}...")
            rknn_file = compile_onnx_to_rknn(
                temp_onnx, output_path, platform, **rknn_params
            )
        saved_onnx = None

    print(f"Vision encoder exported successfully to {rknn_file}!")
    return EncoderExportResult(
        modality="vision",
        family=vision_family,
        rknn_path=rknn_file,
        onnx_path=saved_onnx,
        metadata={
            "batch_size": geometry["batch_size"],
            "height": geometry["height"],
            "width": geometry["width"],
        },
    )


def export_audio_rknn(
    model_path: Union[str, Path],
    output_path: Union[str, Path],
    platform: str,
    *,
    model_config: Optional[Dict[str, Any]] = None,
    audio_family: Optional[str] = None,
    batch_size: int = 1,
    max_mel_frames: int = 756,
    mel_bins: int = 128,
    device: str = "cpu",
    onnx_path: Optional[Union[str, Path]] = None,
) -> EncoderExportResult:
    if min(batch_size, max_mel_frames, mel_bins) < 1:
        raise ValueError(
            f"Audio batch_size, max_mel_frames, and mel_bins must be positive (got "
            f"batch_size={batch_size}, max_mel_frames={max_mel_frames}, mel_bins={mel_bins})."
        )

    source_dir = Path(model_path)
    config = model_config if model_config is not None else load_model_config(source_dir)
    if audio_family is None:
        modality = detect_modalities(config)
        if modality.audio_family is None:
            reason = modality.unsupported_reasons.get(
                "audio", "Model does not declare a supported audio encoder."
            )
            raise ValueError(reason)
        audio_family = modality.audio_family

    if onnx_path is not None:
        target_onnx = Path(onnx_path)
        print(
            f"Exporting {audio_family} audio encoder ONNX "
            f"({max_mel_frames}x{mel_bins}) to {target_onnx}..."
        )
        _export_audio_to_onnx(
            source_dir,
            target_onnx,
            audio_family,
            batch_size=batch_size,
            max_mel_frames=max_mel_frames,
            mel_bins=mel_bins,
            device=device,
        )
        print(f"Compiling audio ONNX to RKNN for {platform} -> {output_path}...")
        rknn_file = compile_onnx_to_rknn(target_onnx, output_path, platform)
        saved_onnx: Optional[Path] = target_onnx
    else:
        with tempfile.TemporaryDirectory(prefix="rkllm-audio-onnx-") as tmp_dir:
            temp_onnx = Path(tmp_dir) / f"{source_dir.name}-audio.onnx"
            print(
                f"Exporting {audio_family} audio encoder ONNX ({max_mel_frames}x{mel_bins})..."
            )
            _export_audio_to_onnx(
                source_dir,
                temp_onnx,
                audio_family,
                batch_size=batch_size,
                max_mel_frames=max_mel_frames,
                mel_bins=mel_bins,
                device=device,
            )
            print(f"Compiling audio ONNX to RKNN for {platform} -> {output_path}...")
            rknn_file = compile_onnx_to_rknn(temp_onnx, output_path, platform)
        saved_onnx = None

    print(f"Audio encoder exported successfully to {rknn_file}!")
    return EncoderExportResult(
        modality="audio",
        family=audio_family,
        rknn_path=rknn_file,
        onnx_path=saved_onnx,
        metadata={
            "batch_size": batch_size,
            "max_mel_frames": max_mel_frames,
            "mel_bins": mel_bins,
        },
    )
