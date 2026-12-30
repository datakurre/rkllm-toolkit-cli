from pathlib import Path
from rkllm_toolkit_cli import cli
from rkllm_toolkit_cli import HubHelpers
from rkllm_toolkit_cli import RKLLMRemotePipeline
from rkllm_toolkit_cli.modalities import build_vision_rknn_params
from rkllm_toolkit_cli.modalities import default_vision_dimensions
from rkllm_toolkit_cli.modalities import detect_modalities
from rkllm_toolkit_cli.modalities import EncoderExportResult
from rkllm_toolkit_cli.modalities import format_vision_size_tag
from rkllm_toolkit_cli.modalities import parse_vision_size_spec
from rkllm_toolkit_cli.modalities import parse_vision_sizes
from rkllm_toolkit_cli.modalities import resolve_vision_geometry
from typer.testing import CliRunner
import json
import pytest


def test_detect_modalities_text_only():
    info = detect_modalities(
        {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}
    )
    assert not info.has_vision
    assert not info.has_audio
    assert info.vision_family is None
    assert info.audio_family is None
    assert info.unsupported_reasons == {}


@pytest.mark.parametrize(
    ("config", "expected_vision", "expected_audio"),
    [
        (
            {
                "model_type": "qwen2_vl",
                "architectures": ["Qwen2VLForConditionalGeneration"],
                "vision_config": {"patch_size": 14},
            },
            "qwen2-vl",
            None,
        ),
        (
            {
                "model_type": "qwen2_5_vl",
                "architectures": ["Qwen2_5_VLForConditionalGeneration"],
                "vision_config": {"patch_size": 14},
            },
            "qwen2_5-vl",
            None,
        ),
        (
            {
                "model_type": "qwen3_vl",
                "architectures": ["Qwen3VLForConditionalGeneration"],
                "vision_config": {"patch_size": 16},
            },
            "qwen3-vl",
            None,
        ),
        (
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "vision_config": {"patch_size": 16, "spatial_merge_size": 2},
            },
            "qwen3.5",
            None,
        ),
        (
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "vision_config": {"patch_size": 16, "pooling_kernel_size": 3},
                "audio_config": {"model_type": "gemma4_audio"},
            },
            "gemma-4",
            "gemma-4",
        ),
        (
            {
                "model_type": "smolvlm",
                "architectures": ["SmolVLMForConditionalGeneration"],
                "vision_config": {"patch_size": 14},
            },
            "smolvlm",
            None,
        ),
        (
            {
                "model_type": "minicpmv",
                "architectures": ["MiniCPMV"],
                "vision_config": {"patch_size": 14},
            },
            "minicpm-v-2_6",
            None,
        ),
        (
            {
                "model_type": "internvl_chat",
                "architectures": ["InternVLChatModel"],
                "vision_config": {"patch_size": 14},
            },
            "internvl3",
            None,
        ),
        (
            {
                "model_type": "deepseekocr",
                "architectures": ["DeepseekOCRForCausalLM"],
                "vision_config": {},
            },
            "deepseekocr",
            None,
        ),
    ],
)
def test_detect_modalities_supported_families(config, expected_vision, expected_audio):
    info = detect_modalities(config)
    assert info.has_vision is (expected_vision is not None)
    assert info.has_audio is (expected_audio is not None)
    assert info.vision_family == expected_vision
    assert info.audio_family == expected_audio
    assert info.unsupported_reasons == {}


def test_detect_modalities_gemma4_unified_is_reported_unsupported():
    info = detect_modalities(
        {
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "vision_config": {"model_type": "gemma4_unified_vision"},
            "audio_config": {"model_type": "gemma4_unified_audio"},
        }
    )
    assert info.has_vision
    assert info.has_audio
    assert info.vision_family is None
    assert info.audio_family is None
    assert "vision" in info.unsupported_reasons
    assert "audio" in info.unsupported_reasons


def test_detect_modalities_unknown_vision_arch():
    info = detect_modalities(
        {
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "vision_config": {"patch_size": 14},
        }
    )
    assert info.has_vision
    assert info.vision_family is None
    assert "vision" in info.unsupported_reasons


def test_resolve_vision_geometry_defaults_and_validation():
    assert default_vision_dimensions("qwen2-vl") == (392, 392)
    assert default_vision_dimensions("qwen3.5") == (448, 448)

    q35_geom = resolve_vision_geometry(
        "qwen3.5", {"vision_config": {"patch_size": 16, "spatial_merge_size": 2}}
    )
    assert q35_geom == {"batch_size": 1, "height": 448, "width": 448, "patch_size": 16}

    with pytest.raises(ValueError, match="divisible by 32"):
        resolve_vision_geometry("qwen3.5", {}, height=450, width=448)

    with pytest.raises(ValueError, match="divisible by 28"):
        resolve_vision_geometry("qwen2-vl", {}, height=400, width=392)

    g4_geom = resolve_vision_geometry(
        "gemma-4", {"vision_config": {"patch_size": 16, "pooling_kernel_size": 3}}
    )
    assert g4_geom["height"] == 480
    assert g4_geom["width"] == 480
    assert g4_geom["requested_height"] == 448
    assert g4_geom["align_size"] == 48


def test_build_vision_rknn_params():
    q35_params = build_vision_rknn_params(
        "qwen3.5", {"batch_size": 1, "height": 448, "width": 448, "patch_size": 16}
    )
    assert q35_params["inputs"] == ["pixel", "grid_thw"]
    assert q35_params["input_size_list"] == [[1, 3, 448, 448], [1, 3]]
    assert q35_params["input_initial_val"][1].tolist() == [[1, 28, 28]]
    assert q35_params["op_target"] is None

    q25_params = build_vision_rknn_params(
        "qwen2_5-vl", {"batch_size": 1, "height": 448, "width": 448, "patch_size": 14}
    )
    assert q25_params["input_initial_val"][1].tolist() == [[1, 32, 32]]
    assert q25_params["op_target"] == {
        "/vpm/patch_embed/proj/Conv_output_0_conv_tp_sw": "cpu"
    }

    g4_params = build_vision_rknn_params(
        "gemma-4", {"batch_size": 1, "height": 480, "width": 480, "patch_size": 16}
    )
    assert g4_params["mean_values"] == [[0, 0, 0]]
    assert g4_params["std_values"] == [[255, 255, 255]]
    assert g4_params["inputs"] == ["pixel", "pixel_position_ids"]
    assert g4_params["input_size_list"] == [[1, 3, 480, 480], [1, 900, 2]]
    assert g4_params["input_initial_val"][1].shape == (1, 900, 2)

    ocr_params = build_vision_rknn_params(
        "deepseekocr", {"batch_size": 1, "height": 448, "width": 448}
    )
    assert ocr_params["disable_rules"] == ["convert_rs_add_rs_to_rs_gather_elements"]


def test_local_model_pipeline_exports_encoders_only(tmp_path, monkeypatch):
    model_dir = tmp_path / "gemma-4-E4B-it"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "vision_config": {"patch_size": 16, "pooling_kernel_size": 3},
                "audio_config": {"model_type": "gemma4_audio"},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_vision(model_path, output_path, platform, **kwargs):
        calls.append(("vision", Path(model_path), Path(output_path), platform, kwargs))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"rknn-vision")
        return EncoderExportResult(
            modality="vision",
            family="gemma-4",
            rknn_path=Path(output_path),
            metadata={"batch_size": 1, "height": 480, "width": 480},
        )

    def fake_audio(model_path, output_path, platform, **kwargs):
        calls.append(("audio", Path(model_path), Path(output_path), platform, kwargs))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"rknn-audio")
        return EncoderExportResult(
            modality="audio",
            family="gemma-4",
            rknn_path=Path(output_path),
            metadata={"batch_size": 1, "max_mel_frames": 756, "mel_bins": 128},
        )

    monkeypatch.setattr("rkllm_toolkit_cli.export_vision_rknn", fake_vision)
    monkeypatch.setattr("rkllm_toolkit_cli.export_audio_rknn", fake_audio)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            str(model_dir),
            "--no-export-llm",
            "--no-upload",
            "--qtypes",
            "w8a8",
            "--qtypes",
            "w4a8",
        ],
    )
    assert result.exit_code == 0, result.output
    assert [c[0] for c in calls] == ["vision", "audio"]
    assert (
        tmp_path / "models/gemma-4-E4B-it-rk3588/gemma-4-E4B-it-vision-rk3588.rknn"
    ).exists()
    assert (
        tmp_path / "models/gemma-4-E4B-it-rk3588/gemma-4-E4B-it-audio-rk3588.rknn"
    ).exists()


def test_cli_exports_encoders_once_across_multiple_qtypes(tmp_path, monkeypatch):
    model_dir = tmp_path / "Qwen3.5-4B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "vision_config": {"patch_size": 16, "spatial_merge_size": 2},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    llm_calls = []
    vision_calls = []

    def fake_llm(self, model_config):
        llm_calls.append(self.qtype)

    def fake_vision(model_path, output_path, platform, **kwargs):
        vision_calls.append(Path(output_path))
        return EncoderExportResult(
            modality="vision",
            family="qwen3.5",
            rknn_path=Path(output_path),
            metadata={"batch_size": 1, "height": 448, "width": 448},
        )

    monkeypatch.setattr(RKLLMRemotePipeline, "_export_llm_component", fake_llm)
    monkeypatch.setattr("rkllm_toolkit_cli.export_vision_rknn", fake_vision)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [str(model_dir), "--no-upload", "--qtypes", "w8a8", "--qtypes", "w4a8"],
    )
    assert result.exit_code == 0, result.output
    assert llm_calls == ["w8a8", "w4a8"]
    assert len(vision_calls) == 1


def test_cli_rejects_disabling_all_exports(tmp_path):
    model_dir = tmp_path / "dummy"
    model_dir.mkdir()
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            str(model_dir),
            "--no-export-llm",
            "--no-export-vision",
            "--no-export-audio",
            "--no-upload",
        ],
    )
    assert result.exit_code != 0


def test_build_card_lists_exported_rknn_encoders(tmp_path, monkeypatch):
    export_dir = tmp_path / "export"
    export_dir.mkdir()

    class _FakeData:
        def to_yaml(self):
            return "license: apache-2.0"

    class _FakeCard:
        data = _FakeData()
        text = "Original model card"

    saved = {}

    def fake_save(content, path):
        saved["content"] = content
        Path(path).write_text(content, encoding="utf-8")

    monkeypatch.setattr("rkllm_toolkit_cli.ModelCard.load", lambda _id: _FakeCard())
    monkeypatch.setattr("rkllm_toolkit_cli.ModelCard.save", fake_save)

    helpers = HubHelpers("rk3588", "google/gemma-4-E4B-it", "", "w8a8", "2.0.0")
    helpers.build_card(
        f"{export_dir}/",
        exported_encoders=[
            EncoderExportResult(
                modality="vision",
                family="gemma-4",
                rknn_path=export_dir / "gemma-4-E4B-it-vision-rk3588.rknn",
                metadata={"batch_size": 1, "height": 480, "width": 480},
            ),
            EncoderExportResult(
                modality="audio",
                family="gemma-4",
                rknn_path=export_dir / "gemma-4-E4B-it-audio-rk3588.rknn",
                metadata={"batch_size": 1, "max_mel_frames": 756, "mel_bins": 128},
            ),
        ],
    )
    card_text = saved["content"]
    assert "gemma-4-E4B-it-vision-rk3588.rknn" in card_text
    assert "480x480" in card_text
    assert "gemma-4-E4B-it-audio-rk3588.rknn" in card_text
    assert "mel_frames=756" in card_text


def test_patch_gemma4_for_onnx_equivalence_and_restore():
    from rkllm_toolkit_cli.modalities import _patch_gemma4_for_onnx
    from transformers.models.gemma4 import configuration_gemma4
    from transformers.models.gemma4 import modeling_gemma4
    import torch

    audio_cfg = configuration_gemma4.Gemma4AudioConfig(
        hidden_size=32,
        num_attention_heads=4,
        attention_chunk_size=12,
        attention_context_left=13,
        attention_context_right=0,
    )
    attn = modeling_gemma4.Gemma4AudioAttention(audio_cfg, layer_idx=0).eval()
    sample = torch.randn(1, 189, 4, 8)
    expected = attn._extract_block_context(sample)

    orig_clip = modeling_gemma4.Gemma4ClippableLinear.forward
    orig_extract = modeling_gemma4.Gemma4AudioAttention._extract_block_context
    with _patch_gemma4_for_onnx():
        actual = attn._extract_block_context(sample)
        assert torch.equal(actual, expected)
    assert modeling_gemma4.Gemma4ClippableLinear.forward is orig_clip
    assert modeling_gemma4.Gemma4AudioAttention._extract_block_context is orig_extract


def test_patch_transformers_sdpa_mask_normalizes_scalar_tensors():
    from rkllm_toolkit_cli.modalities import _patch_transformers_sdpa_mask_for_onnx
    from transformers import masking_utils
    import torch

    orig = masking_utils.sdpa_mask
    with _patch_transformers_sdpa_mask_for_onnx():
        mask = masking_utils.sdpa_mask(
            batch_size=torch.tensor(1),
            q_length=torch.tensor(8),
            kv_length=torch.tensor(8),
            mask_function=masking_utils.bidirectional_mask_function,
            attention_mask=torch.ones(1, 8, dtype=torch.bool),
            allow_is_causal_skip=False,
            allow_is_bidirectional_skip=False,
            use_vmap=True,
        )
        assert mask.shape == (1, 1, 8, 8)
    assert masking_utils.sdpa_mask is orig


def test_parse_and_format_vision_sizes():
    assert parse_vision_size_spec("768") == (768, 768)
    assert parse_vision_size_spec("896x640") == (896, 640)
    assert parse_vision_size_spec(" 640X896 ") == (640, 896)
    assert parse_vision_sizes(["448,672", "768,672", "896x640"]) == [
        (448, 448),
        (672, 672),
        (768, 768),
        (896, 640),
    ]
    assert format_vision_size_tag(768, 768) == "768"
    assert format_vision_size_tag(896, 640) == "896x640"

    for bad in ("", "0", "-32", "448x", "448x448x448", "abc"):
        with pytest.raises(ValueError):
            parse_vision_size_spec(bad)


def test_cli_vision_sizes_exports_tagged_rknn_variants(tmp_path, monkeypatch):
    model_dir = tmp_path / "Qwen3.5-9B"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "vision_config": {"patch_size": 16, "spatial_merge_size": 2},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    recorded = []

    def fake_vision(model_path, output_path, platform, **kwargs):
        recorded.append((Path(output_path), kwargs["height"], kwargs["width"]))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(b"rknn")
        return EncoderExportResult(
            modality="vision",
            family="qwen3.5",
            rknn_path=Path(output_path),
            metadata={
                "batch_size": kwargs.get("batch_size", 1),
                "height": kwargs["height"],
                "width": kwargs["width"],
            },
        )

    monkeypatch.setattr("rkllm_toolkit_cli.export_vision_rknn", fake_vision)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            str(model_dir),
            "--no-export-llm",
            "--no-export-audio",
            "--no-upload",
            "--vision-sizes",
            "448,768",
            "--vision-sizes",
            "896x640",
        ],
    )
    assert result.exit_code == 0, result.output
    assert [(p.name, h, w) for p, h, w in recorded] == [
        ("Qwen3.5-9B-vision-448-rk3588.rknn", 448, 448),
        ("Qwen3.5-9B-vision-768-rk3588.rknn", 768, 768),
        ("Qwen3.5-9B-vision-896x640-rk3588.rknn", 896, 640),
    ]


def test_cli_vision_sizes_uses_aligned_dimensions_in_tag(tmp_path, monkeypatch):
    model_dir = tmp_path / "gemma-4-E4B-it"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "vision_config": {"patch_size": 16, "pooling_kernel_size": 3},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    recorded = []

    def fake_vision(model_path, output_path, platform, **kwargs):
        recorded.append(Path(output_path).name)
        return EncoderExportResult(
            modality="vision",
            family="gemma-4",
            rknn_path=Path(output_path),
            metadata={"batch_size": 1, "height": 480, "width": 480},
        )

    monkeypatch.setattr("rkllm_toolkit_cli.export_vision_rknn", fake_vision)

    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            str(model_dir),
            "--no-export-llm",
            "--no-export-audio",
            "--no-upload",
            "--vision-sizes",
            "448",
        ],
    )
    assert result.exit_code == 0, result.output
    assert recorded == ["gemma-4-E4B-it-vision-480-rk3588.rknn"]


def test_cli_rejects_vision_sizes_combined_with_height_or_width(tmp_path):
    model_dir = tmp_path / "dummy"
    model_dir.mkdir()
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            str(model_dir),
            "--no-export-llm",
            "--no-upload",
            "--vision-sizes",
            "448,768",
            "--vision-height",
            "448",
        ],
    )
    assert result.exit_code != 0
