```console
$ nix run github:datakurre/rkllm-toolkit-cli

 Usage: rkllm-toolkit [OPTIONS] MODEL_IDS...

╭─ Arguments ───────────────────────────────────────────────────────────────────────────────────────────────╮
│ *    model_ids      MODEL_IDS...  HuggingFace model IDs [default: None] [required]                        │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Options ─────────────────────────────────────────────────────────────────────────────────────────────────╮
│ --qtypes                                     TEXT             Quantization types [default: w8a8]          │
│ --hybrid-rates                               FLOAT            Hybrid rates [default: 0.0]                 │
│ --optimization          --no-optimization                     Optimization level [default: optimization]  │
│ --platform                                   [rk3588|rk3576]  Target platform [default: rk3588]           │
╰───────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

This CLI uses RKLLM-Toolkit 2.0.0. Exported models require RKLLM Runtime 2.0.0;
models converted with RKLLM-Toolkit 1.x must be reconverted. On RK3588, `w4a8`
and `w4a16` are also available quantization types.

The development environment uses Python 3.12 and sets `BUILD_CUDA_EXT=0` as
required by RKLLM-Toolkit.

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

`--dataset` should use the calibration format required by the Toolkit. The
`--qparams` file is optional and is for builds using saved quantization
parameters. Runtime-only 2.0.0 settings such as `max_context_len` are configured
when initializing RKLLM Runtime, not during conversion.

Based on https://github.com/c0zaut/ez-er-rkllm-toolkit
