```console
$ nix run github:datakurre/rkllm-toolkit-cli

 Usage: rkllm-toolkit [OPTIONS] MODEL_IDS...

╭─ Arguments ───────────────────────────────────────────────────────────────────────────────────────────────╮
│ *    model_ids      MODEL_IDS...  HuggingFace model IDs or local model directories [required]             │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Options ─────────────────────────────────────────────────────────────────────────────────────────────────╮
│ --qtypes                                     TEXT             Quantization types [default: w8a8]          │
│ --hybrid-rates                               FLOAT            Hybrid rates [default: 0.0]                 │
│ --optimization          --no-optimization                     Optimization level [default: optimization]  │
│ --platform                                   [rk3588|rk3576]  Target platform [default: rk3588]           │
│ --export-llm            --no-export-llm                       Export language model (.rkllm) [default]    │
│ --export-vision         --no-export-vision                    Export vision encoder (.rknn) [default]     │
│ --export-audio          --no-export-audio                     Export audio encoder (.rknn) [default]      │
│ --vision-height                              INTEGER          Vision input height (392 Qwen2-VL, 448 etc) │
│ --vision-width                               INTEGER          Vision input width (392 Qwen2-VL, 448 etc)  │
│ --vision-sizes                               TEXT             Vision size(s) (e.g. 448,672,768,1024)      │
│ --vision-batch-size                          INTEGER          Vision batch size / frames [default: 1]     │
│ --audio-max-mel-frames                       INTEGER          Audio Mel frame length [default: 756]       │
│ --audio-mel-bins                             INTEGER          Audio Mel frequency bins [default: 128]     │
│ --keep-onnx             --no-keep-onnx                        Keep intermediate ONNX files [default: no]  │
│ --upload                --no-upload                           Upload to HuggingFace Hub [default: upload] │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

This CLI uses RKLLM-Toolkit 2.0.0 and RKNN-Toolkit2 2.5.0. Exported `.rkllm`
models require RKLLM Runtime 2.0.0; models converted with RKLLM-Toolkit 1.x must
be reconverted. On RK3588, `w4a8` and `w4a16` are also available quantization
types.

The development environment uses Python 3.12 and sets `BUILD_CUDA_EXT=0` as
required by RKLLM-Toolkit.

## Multimodal Vision & Audio `.rknn` Export

For multimodal models, the language backbone is compiled with RKLLM-Toolkit to
`.rkllm`, while supported vision and audio encoders are automatically detected
from `config.json`, exported to ONNX, and compiled with RKNN-Toolkit2 to FP16
`.rknn` files in the same export directory:

- Vision encoders (`<model>-vision-<platform>.rknn`):
  - `Qwen2-VL` (default `392x392`, multiples of `28`)
  - `Qwen2.5-VL` (default `448x448`, multiples of `28`)
  - `Qwen3-VL` and `Qwen3.5` (default `448x448`, multiples of `32`)
  - `Gemma 4` (`Gemma4ForConditionalGeneration`, e.g. `gemma-4-E2B-it` /
    `gemma-4-E4B-it`; default `448x448`, auto-aligned to multiples of `48`)
  - `SmolVLM`, `MiniCPM-V 2.6`, `InternVL3`, and `DeepSeek-OCR` (default `448x448`)
- Audio encoders (`<model>-audio-<platform>.rknn`):
  - `Gemma 4` (`Gemma4ForConditionalGeneration`, default `756x128` Mel features)

Unified Gemma 4 checkpoints (`gemma4_unified`, e.g. `gemma-4-12B-it`) do not use
standalone `vision_tower`/`audio_tower` modules; the CLI logs a warning and
exports only the `.rkllm` language model.

To export only the vision/audio `.rknn` encoders for an already-downloaded local
model without reconverting the `.rkllm` file or uploading to Hugging Face:

```console
rkllm-toolkit ./models/Qwen3.5-4B --no-export-llm --no-upload
rkllm-toolkit ./models/Qwen3.5-9B --no-export-llm --no-upload --vision-sizes 448,672,768,1024
rkllm-toolkit ./models/gemma-4-E4B-it --no-export-llm --no-upload
```

Passing `--vision-sizes` (comma-separated and/or repeated, accepting `<size>` or
`<height>x<width>`) exports resolution-tagged files such as
`<model>-vision-768-<platform>.rknn` and `<model>-vision-896x640-<platform>.rknn`.

## Advanced RKLLM-Toolkit 2.0.0 Options

RKLLM-Toolkit 2.0.0 options include batched calibration, saved quantization
parameters for mixed-precision builds, custom model layer mappings, and
exporting without `lm_head`. For Hugging Face custom architectures, keep the
referenced model code in the downloaded model repository and pass the Toolkit
mapping file when needed:

```console
rkllm-toolkit org/model \
  --qtypes w4a8 \
  --hybrid-rates 0.5 \
  --custom-config ./rknn-llm/rkllm-toolkit/examples/config_custom.json \
  --dataset ./calibration.json \
  --calib-batch-size 4 \
  --qparams ./mixed-precision.qparams \
  --no-export-lm-head
```

`--dataset` should use the calibration format required by the Toolkit (for
multimodal models, precomputed `inputs_embeds` manifests such as those produced
by upstream `make_input_embeds_for_quantize.py`). The `--qparams` file is
optional and is for builds using saved quantization parameters. Runtime-only
2.0.0 settings such as `max_context_len` are configured when initializing RKLLM
Runtime, not during conversion.

Based on https://github.com/c0zaut/ez-er-rkllm-toolkit
