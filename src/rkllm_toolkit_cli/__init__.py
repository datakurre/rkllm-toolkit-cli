# Based on https://github.com/c0zaut/ez-er-rkllm-toolkit/blob/5d752cfa008071cc1f50a43dbe06e28b65ae5312/docker-noninteractive/noninteractive_pipeline.py
from enum import Enum
from huggingface_hub import auth_check
from huggingface_hub import HfApi
from huggingface_hub import login
from huggingface_hub import ModelCard
from huggingface_hub import snapshot_download
from huggingface_hub import whoami
from huggingface_hub.utils import GatedRepoError  # type: ignore
from huggingface_hub.utils import RepositoryNotFoundError  # type: ignore
from pathlib import Path
from rkllm_toolkit_cli.modalities import detect_modalities
from rkllm_toolkit_cli.modalities import EncoderExportResult
from rkllm_toolkit_cli.modalities import export_audio_rknn
from rkllm_toolkit_cli.modalities import export_vision_rknn
from rkllm_toolkit_cli.modalities import format_vision_size_tag
from rkllm_toolkit_cli.modalities import load_model_config
from rkllm_toolkit_cli.modalities import ModalityInfo
from rkllm_toolkit_cli.modalities import parse_vision_sizes
from rkllm_toolkit_cli.modalities import resolve_vision_geometry
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union
import copy
import gc
import inquirer
import os
import shutil
import tempfile
import typer


class RKLLMRemotePipeline:
    def __init__(
        self,
        model_id="",
        lora_id="",
        platform="rk3588",
        qtype="w8a8",
        hybrid_rate="0.0",
        library_type="HF",
        optimization=1,
        dataset=None,
        qparams=None,
        custom_config=None,
        calib_batch_size=None,
        export_lm_head=True,
        export_llm=True,
        export_vision=True,
        export_audio=True,
        vision_height=None,
        vision_width=None,
        vision_sizes: Optional[List[Tuple[int, int]]] = None,
        vision_batch_size=1,
        audio_max_mel_frames=756,
        audio_mel_bins=128,
        keep_onnx=False,
    ):
        """
        Initialize primary values for pipeline class.

        :param model_id: HuggingFace repository ID or local directory path for model (required)
        :param lora_id: Same as model_id, but for LoRA (optional)
        :param platform: CPU type of target platform. Must be rk3588 or rk3576
        :param optimization: 1 means "optimize model" and 0 means "don't optimize" - may increase performance,
            at the expense of accuracy
        :param qtype: either a string or list of quantization types
        :param hybrid_rate: block(group-wise quantization) ratio, whose value is between
            0 and 1, 0 indicating the disable of mixed quantization
        """
        self.model_id = model_id
        self.lora_id = lora_id
        self.platform = platform.value if isinstance(platform, Enum) else platform
        self.qtype = qtype
        self.hybrid_rate = hybrid_rate
        self.library_type = library_type
        self.optimization = optimization
        self.dataset = str(dataset) if dataset is not None else None
        self.qparams = str(qparams) if qparams is not None else None
        self.custom_config = str(custom_config) if custom_config is not None else None
        self.calib_batch_size = calib_batch_size
        self.export_lm_head = export_lm_head
        self.export_llm = export_llm
        self.export_vision = export_vision
        self.export_audio = export_audio
        self.vision_height = vision_height
        self.vision_width = vision_width
        self.vision_sizes = list(vision_sizes) if vision_sizes is not None else None
        self.vision_batch_size = vision_batch_size
        self.audio_max_mel_frames = audio_max_mel_frames
        self.audio_mel_bins = audio_mel_bins
        self.keep_onnx = keep_onnx
        self.modality_info: Optional[ModalityInfo] = None
        self.exported_encoders: List[EncoderExportResult] = []
        self.rkllm = None

    @staticmethod
    def mkpath(path):
        """
        HuggingFace Hub will just fail if the local_dir you are downloading to does not exist
        RKLLM will also fail to export if the directory does not already exist.

        :param paths: a list of paths (as strings) to check and create
        """
        try:
            if not os.path.exists(path):
                os.makedirs(path)
                print(f"mkdir'd {path}")
            else:
                print(f"Path {path} already exists! Great job!")
        except RuntimeError as e:
            print(f"Can't create paths for importing and exporting model.\n{e}")

    @staticmethod
    def cleanup_models(path=Path("./models")):
        print("Cleaning up model directory...")
        shutil.rmtree(path)

    def materialize_gemma4_k_eq_v_projections(self, model_config):
        text_config = model_config.get("text_config", model_config)
        if not text_config.get("attention_k_eq_v"):
            return 0

        rkllm_base = getattr(self.rkllm, "base", None)
        if rkllm_base is None:
            print(
                "Warning: Could not inspect RKLLM base instance to materialize v_proj for attention_k_eq_v."
            )
            return 0

        candidates = []
        for attr in ("model", "base_model"):
            candidate = getattr(rkllm_base, attr, None)
            if candidate is not None:
                candidates.append(candidate)
        if hasattr(rkllm_base, "__dict__"):
            candidates.extend(vars(rkllm_base).values())

        patched = 0
        seen_modules = set()
        for candidate in candidates:
            modules_fn = getattr(candidate, "modules", None)
            if not callable(modules_fn):
                continue
            for module in modules_fn():
                module_id = id(module)
                if module_id in seen_modules:
                    continue
                seen_modules.add(module_id)
                if (
                    module.__class__.__name__ == "Gemma4TextAttention"
                    and getattr(module, "k_proj", None) is not None
                    and getattr(module, "v_proj", None) is None
                ):
                    module.v_proj = copy.deepcopy(module.k_proj)
                    patched += 1

        if patched:
            print(
                f"Materialized v_proj from k_proj on {patched} Gemma4TextAttention layers for attention_k_eq_v compatibility."
            )
        else:
            print(
                "Warning: attention_k_eq_v is enabled, but no Gemma4TextAttention layers with missing v_proj were found."
            )
        return patched

    def build_vars(self):
        if self.platform == "rk3588":
            self.npu_cores = 3
        elif self.platform == "rk3576":
            self.npu_cores = 2
        else:
            raise ValueError(f"Unsupported target platform: {self.platform}")
        self.device = "cpu"
        local_candidate = Path(self.model_id)
        self.is_local_model = local_candidate.is_dir()
        if self.is_local_model:
            self.model_name = local_candidate.resolve().name
            self.model_dir = str(local_candidate)
        else:
            if "/" not in self.model_id:
                raise ValueError(
                    f"Model ID must be a HuggingFace repo ID ('org/model') or an existing local directory: {self.model_id}"
                )
            self.model_name = self.model_id.split("/", 1)[1]
            self.model_dir = f"./models/{self.model_name}/"

        self.name_suffix = f"{self.platform}-{self.qtype}-opt-{self.optimization}-hybrid-ratio-{self.hybrid_rate}"
        if self.lora_id == "":
            self.lora_name = None
            self.lora_dir = None
            self.lorapath = None
            self.export_name = f"{self.model_name}-{self.name_suffix}"
            self.export_path = f"./models/{self.model_name}-{self.platform}/"
        else:
            self.lora_name = self.lora_id.split("/", 1)[1]
            self.lora_dir = f"./models/{self.lora_name}/"
            self.export_name = f"{self.model_name}-{self.lora_name}-{self.name_suffix}"
            self.export_path = (
                f"./models/{self.model_name}-{self.lora_name}-{self.platform}/"
            )
        self.onnx_dir = Path(f"./models/{self.model_name}-onnx/")
        self.vision_export_path = (
            Path(self.export_path) / f"{self.model_name}-vision-{self.platform}.rknn"
        )
        self.audio_export_path = (
            Path(self.export_path) / f"{self.model_name}-audio-{self.platform}.rknn"
        )
        self.rkllm_version = "2.0.0"

    def _export_llm_component(self, model_config):
        print("Initializing RKLLM class...")
        from rkllm.api import RKLLM  # type: ignore

        self.rkllm = RKLLM()
        temp_llm_dir = None
        try:
            if self.library_type == "HF":
                architectures = model_config.get("architectures", [])
                if "Gemma3ForConditionalGeneration" in architectures:
                    from transformers import Gemma3ForConditionalGeneration
                    from transformers import Gemma3Processor

                    temp_llm_dir = tempfile.TemporaryDirectory(
                        prefix="rkllm-gemma3-llm-"
                    )
                    model = Gemma3ForConditionalGeneration.from_pretrained(
                        self.modelpath, device_map="cpu"
                    ).eval()
                    processor = Gemma3Processor.from_pretrained(
                        self.modelpath, use_fast=True
                    )
                    model.language_model.save_pretrained(temp_llm_dir.name)
                    processor.tokenizer.save_pretrained(temp_llm_dir.name)
                    del model
                    del processor
                    gc.collect()
                    model_path = temp_llm_dir.name
                else:
                    model_path = self.modelpath

                status = self.rkllm.load_huggingface(
                    model=model_path,
                    model_lora=self.lorapath,
                    device=self.device,
                    dtype="float32",
                    custom_config=self.custom_config,
                    load_weight=True,
                )
                if status != 0:
                    raise RuntimeError(f"Failed to load model: {status}")
                print(f"{self.model_name} loaded successfully!")
                self.materialize_gemma4_k_eq_v_projections(model_config)
            elif self.library_type == "GGUF":
                print("Have to load model for each config")
                status = self.rkllm.load_gguf(model=self.modelpath)
                if status != 0:
                    raise RuntimeError(f"Failed to load model: {status}")
                print(f"{self.model_name} loaded successfully!")
            else:
                print("Model must be of type HF (HuggingFace) or GGUF.")
                raise RuntimeError(
                    "Must be something wrong with the selector! Try again!"
                )

            print(
                f"Building {self.model_name} with {self.qtype} quantization and optimization level {self.optimization}"
            )
            status = self.rkllm.build(
                do_quantization=True,
                optimization_level=self.optimization,
                quantized_dtype=self.qtype,
                quantized_algorithm="normal",
                target_platform=self.platform,
                num_npu_core=self.npu_cores,
                extra_qparams=self.qparams,
                dataset=self.dataset,
                hybrid_rate=float(self.hybrid_rate),
                calib_batch_size=self.calib_batch_size,
            )
            if status != 0:
                raise RuntimeError(f"Failed to build model: {status}")
            print(f"{self.model_name} built successfully!")

            status = self.rkllm.export_rkllm(
                f"{self.export_path}{self.export_name}.rkllm",
                export_lm_head=self.export_lm_head,
            )
            if status != 0:
                raise RuntimeError(f"Failed to export model: {status}")
            print(f"{self.model_name} exported successfully to {self.export_path}!")
        finally:
            if temp_llm_dir is not None:
                temp_llm_dir.cleanup()
            self.rkllm = None
            gc.collect()

    def _export_modality_encoders(self, model_config):
        self.exported_encoders = []
        modality = detect_modalities(model_config)
        self.modality_info = modality

        detected_parts = ["text"]
        if modality.has_vision:
            label = (
                f"vision ({modality.vision_family})"
                if modality.vision_family
                else "vision (unsupported)"
            )
            detected_parts.append(label)
        if modality.has_audio:
            label = (
                f"audio ({modality.audio_family})"
                if modality.audio_family
                else "audio (unsupported)"
            )
            detected_parts.append(label)
        print(f"Detected modalities for {self.model_name}: {', '.join(detected_parts)}")

        if self.export_vision:
            if modality.vision_family is not None:
                if self.vision_sizes:
                    for req_height, req_width in self.vision_sizes:
                        geometry = resolve_vision_geometry(
                            modality.vision_family,
                            model_config,
                            batch_size=self.vision_batch_size,
                            height=req_height,
                            width=req_width,
                        )
                        size_tag = format_vision_size_tag(
                            geometry["height"], geometry["width"]
                        )
                        vision_output_path = (
                            Path(self.export_path)
                            / f"{self.model_name}-vision-{size_tag}-{self.platform}.rknn"
                        )
                        vision_onnx = (
                            self.onnx_dir / f"{self.model_name}-vision-{size_tag}.onnx"
                            if self.keep_onnx
                            else None
                        )
                        result = export_vision_rknn(
                            self.modelpath,
                            vision_output_path,
                            self.platform,
                            model_config=model_config,
                            vision_family=modality.vision_family,
                            batch_size=self.vision_batch_size,
                            height=req_height,
                            width=req_width,
                            device=self.device,
                            onnx_path=vision_onnx,
                        )
                        self.exported_encoders.append(result)
                else:
                    vision_onnx = (
                        self.onnx_dir / f"{self.model_name}-vision.onnx"
                        if self.keep_onnx
                        else None
                    )
                    result = export_vision_rknn(
                        self.modelpath,
                        self.vision_export_path,
                        self.platform,
                        model_config=model_config,
                        vision_family=modality.vision_family,
                        batch_size=self.vision_batch_size,
                        height=self.vision_height,
                        width=self.vision_width,
                        device=self.device,
                        onnx_path=vision_onnx,
                    )
                    self.exported_encoders.append(result)
            elif modality.has_vision:
                print(
                    f"Warning: Skipping vision .rknn export for {self.model_name}: "
                    f"{modality.unsupported_reasons.get('vision', 'unsupported architecture')}"
                )

        if self.export_audio:
            if modality.audio_family is not None:
                audio_onnx = (
                    self.onnx_dir / f"{self.model_name}-audio.onnx"
                    if self.keep_onnx
                    else None
                )
                result = export_audio_rknn(
                    self.modelpath,
                    self.audio_export_path,
                    self.platform,
                    model_config=model_config,
                    audio_family=modality.audio_family,
                    batch_size=1,
                    max_mel_frames=self.audio_max_mel_frames,
                    mel_bins=self.audio_mel_bins,
                    device=self.device,
                    onnx_path=audio_onnx,
                )
                self.exported_encoders.append(result)
            elif modality.has_audio:
                print(
                    f"Warning: Skipping audio .rknn export for {self.model_name}: "
                    f"{modality.unsupported_reasons.get('audio', 'unsupported architecture')}"
                )

        return self.exported_encoders

    def remote_pipeline_to_local(self):
        """
        Full conversion pipeline
        Downloads the chosen model from HuggingFace to a local destination (or uses
        a local directory directly), exports the requested LLM (.rkllm) and/or
        vision/audio (.rknn) encoders.
        """
        print(f"Checking if {self.model_dir} and {self.export_path} exist...")
        if not self.is_local_model:
            self.mkpath(self.model_dir)
        self.mkpath(self.export_path)

        if self.is_local_model:
            print(f"Using local base model directory {self.model_dir}")
            self.modelpath = self.model_dir
        else:
            print(
                f"Loading base model {self.model_id} from HuggingFace and downloading to {self.model_dir}"
            )
            self.modelpath = snapshot_download(
                repo_id=self.model_id, local_dir=self.model_dir
            )

        if not self.lora_id:
            print(f"LoRA is {self.lora_id} - skipping download")
        else:
            print(
                f"Downloading LoRA: {self.lora_id} from HuggingFace to {self.lora_dir}"
            )
            try:
                self.lorapath = snapshot_download(
                    repo_id=self.lora_id, local_dir=self.lora_dir
                )
            except Exception:
                print("Downloading LoRA failed. Omitting from export.")
                self.lorapath = None

        model_config = None
        if self.library_type == "HF":
            model_config = load_model_config(self.modelpath)

        if self.export_llm:
            self._export_llm_component(model_config)

        if self.library_type == "HF" and (self.export_vision or self.export_audio):
            self._export_modality_encoders(model_config)

        if not self.export_llm and not self.exported_encoders:
            raise RuntimeError(
                f"No artifacts exported for {self.model_name}: --no-export-llm was set "
                "and no supported vision/audio encoders were exported."
            )


# Don't trust super().__init__ here
class HubHelpers:
    def __init__(self, platform, model_id, lora_id, qtype, rkllm_version):
        """
        Collection of helpers for interacting with HuggingFace.
        Due to some weird memory leak-y behaviors observed, would rather pass down
        parameters from the pipeline class then try to do something with super().__init__

        :param platform: CPU type of target platform. Must be rk3588 or rk3576
        :param model_id: HuggingFace repository ID for model (required)
        :param lora_id: Same as model_id, but for LoRA (optional)
        :param rkllm_version: version of RKLLM used for conversion.
        """
        self.model_id = model_id
        self.lora_id = lora_id
        self.platform = platform
        self.qtype = qtype
        self.models = {"base": model_id, "lora": lora_id}
        self.rkllm_version = rkllm_version
        self.home_dir = os.environ["HOME"]
        # Use Rust implementation of transfer for moar speed
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    @staticmethod
    def repo_check(model):
        """
        Checks if a HuggingFace repo exists and is gated
        """
        try:
            auth_check(model)
        except GatedRepoError:
            # Handle gated repository error
            print(
                f"{model} is a gated repo.\nYou do not have permission to access it.\n \
                  Please authenticate.\n"
            )
        except RepositoryNotFoundError:
            # Handle repository not found error
            print(f"{model} not found.")
        else:
            print(f"Model repo {model} has been validated!")
            return True

    def login_to_hf(self):
        """
        Helper function to authenticate with HuggingFace.
        Necessary for downloading gated repositories, and uploading.
        """
        self.token_path = f"{self.home_dir}/.cache/huggingface/token"
        if os.path.exists(self.token_path):
            with open(self.token_path, "r") as token_file:
                self.hf_token = token_file.read().strip()
        else:
            self.hf_input = [
                inquirer.Text(
                    "token", message="Please enter your Hugging Face token", default=""
                )
            ]
            self.hf_token = inquirer.prompt(self.hf_input)["token"]
        try:
            login(token=self.hf_token)
        except Exception as e:
            print(
                f"Login failed: {e}\nGated models will be inaccessible, and you "
                + "will not be able to upload to HuggingFace."
            )
        else:
            print("Logged into HuggingFace!")
        self.hf_username = whoami(self.hf_token)["name"]
        print(self.hf_username)

    def build_card(
        self,
        export_path,
        exported_encoders: Optional[List[EncoderExportResult]] = None,
        modality_info: Optional[ModalityInfo] = None,
        export_llm: bool = True,
    ):
        """
        Inserts text into the README.md file of the original model, after the model data.
        Using the HF built-in functions kept omitting the card's model data,
        so gonna do this old school.
        """
        self.model_name = (
            Path(self.model_id).resolve().name
            if Path(self.model_id).is_dir()
            else self.model_id.split("/", 1)[1]
        )
        self.card_in = ModelCard.load(self.model_id)
        self.card_out = export_path + "README.md"

        modality_lines: List[str] = []
        if exported_encoders:
            modality_lines.append("## Multimodal RKNN encoders:\n")
            for enc in exported_encoders:
                if enc.modality == "vision":
                    dims = (
                        f"{enc.metadata.get('height')}x{enc.metadata.get('width')}, "
                        f"batch={enc.metadata.get('batch_size', 1)}"
                    )
                    modality_lines.append(
                        f"- Vision (`{enc.family}`): `{enc.rknn_path.name}` (FP16 RKNN, {dims})\n"
                    )
                elif enc.modality == "audio":
                    dims = (
                        f"mel_frames={enc.metadata.get('max_mel_frames')}, "
                        f"mel_bins={enc.metadata.get('mel_bins')}"
                    )
                    modality_lines.append(
                        f"- Audio (`{enc.family}`): `{enc.rknn_path.name}` (FP16 RKNN, {dims})\n"
                    )
            modality_lines.append("\n")
        elif modality_info is not None and (
            modality_info.has_vision or modality_info.has_audio
        ):
            modality_lines.append(
                "Note: Only the language model (`.rkllm`) component was exported; "
                "no standalone `.rknn` vision/audio encoders are included in this export.\n\n"
            )

        summary_line = (
            f"This version of {self.model_name} has been converted to run on the {self.platform.upper()} NPU using {self.qtype} quantization.\n\n"
            if export_llm
            else f"Multimodal RKNN encoder(s) for {self.model_name} have been converted to run on the {self.platform.upper()} NPU.\n\n"
        )

        self.template = (
            "---\n"
            + f"{self.card_in.data.to_yaml()}\n"
            + "---\n"
            + f"# {self.model_name}-{self.platform.upper()}-{self.rkllm_version}\n\n"
            + summary_line
            + "".join(modality_lines)
            + f"This model has been optimized with the following LoRA: {self.lora_id}\n\n"
            + f"Compatible with RKLLM version: {self.rkllm_version}\n\n"
            + "## Useful links:\n"
            + "[Official RKLLM GitHub](https://github.com/airockchip/rknn-llm) \n\n"
            + "[RockhipNPU Reddit](https://reddit.com/r/RockchipNPU) \n\n"
            + "[EZRKNN-LLM](https://github.com/Pelochus/ezrknn-llm/) \n\n"
            + "Pretty much anything by these folks: [marty1885](https://github.com/marty1885) and [happyme531](https://huggingface.co/happyme531) \n\n"
            + "Converted using https://github.com/c0zaut/ez-er-rkllm-toolkit \n\n"
            + f"# Original Model Card for base model, {self.model_name}, below:\n\n"
            + f"{self.card_in.text}"
        )
        try:
            ModelCard.save(self.template, self.card_out)
        except RuntimeError as e:
            print(f"Runtime Error: {e}")
        except RuntimeWarning as w:
            print(f"Runtime Warning: {w}")
        else:
            print(f"Model card successfully exported to {self.card_out}!")
            with open(self.card_out, "r") as c:
                print(c.read())

    def upload_to_repo(
        self,
        model,
        import_path,
        export_path,
        exported_encoders: Optional[List[EncoderExportResult]] = None,
        modality_info: Optional[ModalityInfo] = None,
        export_llm: bool = True,
    ):
        self.hf_api = HfApi(token=self.hf_token)
        self.repo_id = (
            f"{self.hf_username}/{model}-{self.platform}-{self.rkllm_version}"
        )

        print("Creating repo if it does not already exist")
        try:
            self.repo_url = self.hf_api.create_repo(exist_ok=True, repo_id=self.repo_id)
        except Exception:
            print(f"Create repo for {model} failed!")
        else:
            print(f"Repo created! URL: {self.repo_url}")

        print("Generating model card and copying configs")
        self.build_card(
            export_path,
            exported_encoders=exported_encoders,
            modality_info=modality_info,
            export_llm=export_llm,
        )
        self.import_path = Path(import_path)
        self.export_path = Path(export_path)
        shutil.copytree(
            self.import_path,
            self.export_path,
            ignore=shutil.ignore_patterns(
                "*.safetensors", "*.pt*", "*.bin", "*.gguf", "*.onnx", "README*"
            ),
            copy_function=shutil.copy2,
            dirs_exist_ok=True,
        )
        self.hf_api.upload_folder(repo_id=self.repo_id, folder_path=export_path)


class Platform(str, Enum):
    rk3588 = "rk3588"
    rk3576 = "rk3576"


class QTypesRk3588(str, Enum):
    w8a8 = "w8a8"
    w8a8_g128 = "w8a8_g128"
    w8a8_g256 = "w8a8_g256"
    w8a8_g512 = "w8a8_g512"
    w4a8 = "w4a8"
    w4a16 = "w4a16"


class QTypesRk3576(str, Enum):
    w8a8 = "w8a8"
    w4a16 = "w4a16"
    w4a16_g32 = "w4a16_g32"
    w4a16_g64 = "w4a16_g64"
    w4a16_g128 = "w4a16_g128"


cli = typer.Typer()


@cli.command(no_args_is_help=True)
def convert(
    model_ids: List[str] = typer.Argument(
        ..., help="HuggingFace model IDs or local model directories"
    ),
    qtypes: List[str] = typer.Option(default=["w8a8"], help="Quantization types"),
    hybrid_rates: List[float] = typer.Option(default=[0.0], help="Hybrid rates"),
    optimization: bool = typer.Option(default=True, help="Optimization level"),
    platform: Platform = typer.Option(default=Platform.rk3588, help="Target platform"),
    dataset: Optional[Path] = typer.Option(
        default=None, help="Calibration dataset JSON"
    ),
    qparams: Optional[Path] = typer.Option(
        default=None, help="Saved quantization parameters for mixed precision"
    ),
    custom_config: Optional[Path] = typer.Option(
        default=None, help="RKLLM custom layer configuration JSON"
    ),
    calib_batch_size: Optional[int] = typer.Option(
        default=None, min=1, help="Calibration samples processed per batch"
    ),
    export_lm_head: bool = typer.Option(
        default=True, help="Include the lm_head layer in the exported model"
    ),
    export_llm: bool = typer.Option(
        default=True, help="Export the language model component (.rkllm)"
    ),
    export_vision: bool = typer.Option(
        default=True,
        help="Automatically export supported vision encoders (.rknn)",
    ),
    export_audio: bool = typer.Option(
        default=True,
        help="Automatically export supported audio encoders (.rknn)",
    ),
    vision_height: Optional[int] = typer.Option(
        default=None,
        min=1,
        help="Vision encoder input height (default: 392 for Qwen2-VL, 448 for others)",
    ),
    vision_width: Optional[int] = typer.Option(
        default=None,
        min=1,
        help="Vision encoder input width (default: 392 for Qwen2-VL, 448 for others)",
    ),
    vision_sizes: Optional[List[str]] = typer.Option(
        default=None,
        help="Vision encoder size(s) to export (e.g. '448,672,768,1024' or '896x640'); repeatable. Saves resolution-tagged .rknn files.",
    ),
    vision_batch_size: int = typer.Option(
        default=1, min=1, help="Vision encoder batch size (number of frames)"
    ),
    audio_max_mel_frames: int = typer.Option(
        default=756, min=1, help="Audio encoder Mel spectrogram frame length"
    ),
    audio_mel_bins: int = typer.Option(
        default=128, min=1, help="Audio encoder Mel frequency bins"
    ),
    keep_onnx: bool = typer.Option(
        default=False,
        help="Keep intermediate vision/audio ONNX files under ./models/<model>-onnx/",
    ),
    upload: bool = typer.Option(
        default=True, help="Upload converted models to HuggingFace Hub"
    ),
):
    # Validate
    if not (export_llm or export_vision or export_audio):
        raise typer.BadParameter(
            "At least one of --export-llm, --export-vision, or --export-audio must be enabled."
        )
    parsed_vision_sizes: Optional[List[Tuple[int, int]]] = None
    if vision_sizes is not None:
        if vision_height is not None or vision_width is not None:
            raise typer.BadParameter(
                "Use either --vision-sizes or --vision-height/--vision-width, not both."
            )
        try:
            parsed_vision_sizes = parse_vision_sizes(vision_sizes)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--vision-sizes") from exc
    if platform == Platform.rk3588:
        assert all(QTypesRk3588(qtype) in QTypesRk3588 for qtype in qtypes)
    elif platform == Platform.rk3576:
        assert all(QTypesRk3576(qtype) in QTypesRk3576 for qtype in qtypes)
    assert all(0 <= hybrid_rate <= 1 for hybrid_rate in hybrid_rates)

    # Convert
    for model in model_ids:
        combinations = (
            [(qtype, hybrid_rate) for qtype in qtypes for hybrid_rate in hybrid_rates]
            if export_llm
            else [(qtypes[0], hybrid_rates[0])]
        )
        exported_encoders_for_model: List[EncoderExportResult] = []
        modality_info_for_model: Optional[ModalityInfo] = None

        for idx, (qtype, hybrid_rate) in enumerate(combinations):
            # Vision/audio .rknn encoders are FP16 and independent of LLM qtype/hybrid_rate;
            # export them once per model on the first pass.
            run_vision = export_vision and idx == 0
            run_audio = export_audio and idx == 0

            rk = RKLLMRemotePipeline(
                model_id=f"{model}",
                lora_id="",
                platform=platform,
                qtype=f"{qtype}",
                hybrid_rate=f"{hybrid_rate}",
                library_type="HF",
                optimization=1 if optimization else 0,
                dataset=dataset,
                qparams=qparams,
                custom_config=custom_config,
                calib_batch_size=calib_batch_size,
                export_lm_head=export_lm_head,
                export_llm=export_llm,
                export_vision=run_vision,
                export_audio=run_audio,
                vision_height=vision_height,
                vision_width=vision_width,
                vision_sizes=parsed_vision_sizes,
                vision_batch_size=vision_batch_size,
                audio_max_mel_frames=audio_max_mel_frames,
                audio_mel_bins=audio_mel_bins,
                keep_onnx=keep_onnx,
            )
            rk.build_vars()

            hf = None
            if upload:
                hf = HubHelpers(
                    platform=rk.platform,
                    model_id=model,
                    lora_id=rk.lora_id,
                    qtype=qtype,
                    rkllm_version=rk.rkllm_version,
                )
                hf.login_to_hf()
                if not rk.is_local_model:
                    hf.repo_check(rk.model_id)

            try:
                rk.remote_pipeline_to_local()
                if idx == 0:
                    exported_encoders_for_model = list(rk.exported_encoders)
                    modality_info_for_model = rk.modality_info
                if upload and hf is not None:
                    hf.upload_to_repo(
                        model=rk.model_name,
                        import_path=rk.model_dir,
                        export_path=rk.export_path,
                        exported_encoders=exported_encoders_for_model,
                        modality_info=modality_info_for_model,
                        export_llm=export_llm,
                    )
            except (RuntimeError, ValueError) as e:
                print(f"Model conversion failed: {e}")


def main() -> None:
    cli()
