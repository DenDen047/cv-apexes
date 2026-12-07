"""GPU side of Omni-Reason-1: upstream's CUDA pipeline runs on Modal, the answer video comes back."""

from typing import Any

import modal

REPO = "https://github.com/hokindeng/omni-reason"
REVISION = "1bd15db51f69e215bd903d4873ffe41cc9b9bf03"
CODE_DIR = "/opt/omni-reason"
# Upstream's runner downloads the pinned model (Hugging Face revision ad7ecff, 56 GB, 27 files)
# and checks each file's size and SHA-256; here that runs once while the image is built.
ASSETS_DIR = "/weights/omni-reason-1"
EXAMPLES = ("robot", "colorization")

# Upstream's CUDA environment: Python 3.13, PyTorch 2.11 + CUDA 13.0 and model/cuda-requirements.txt
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git", "ffmpeg")
    .pip_install(
        "torch==2.11.0+cu130",
        "torchvision==0.26.0+cu130",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .run_commands(
        f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}",
        f"cd {CODE_DIR} && pip install -r model/cuda-requirements.txt && pip install -e .",
    )
    .env({"HF_HUB_DISABLE_TELEMETRY": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
    .run_commands(
        *(
            f"cd {CODE_DIR} && python model/run.py --download-only --example {example} "
            f"--assets {ASSETS_DIR}"
            for example in EXAMPLES
        )
    )
    # no downloads at run time: everything above is in the image
    .env({"HF_HUB_OFFLINE": "1"})
)

app = modal.App("cv-apexes-omni-reason", image=image)


def _example(name: str) -> tuple[str, list[str], list[str]]:
    """Return the instruction, inputs and references of one of upstream's included examples."""
    from omni_reason import assets

    example = assets.resource("examples.json")[name]
    files = example["files"]
    return (
        example["prompt"],
        [f"{ASSETS_DIR}/{f['path']}" for f in files if f["role"] == "input"],
        [f"{ASSETS_DIR}/{f['path']}" for f in files if f["role"] == "reference"],
    )


def _generate(
    prompt: str,
    inputs: list[tuple[bytes, str]],
    references: list[tuple[bytes, str]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Generate one answer video, as upstream's ``model/run.py`` does on CUDA.

    The weights were checked when the image was built, so they are not hashed again here:
    upstream's runner would read all 56 GB on every start of a new container.
    """
    import json
    import tempfile
    import time
    from pathlib import Path

    import torch
    from omni_reason import settings as defaults
    from omni_reason.media_plan import check_capacity
    from omni_reason.pipeline import OmniReasonPipeline

    with tempfile.TemporaryDirectory() as tmp:
        if settings["example"]:
            prompt, sources, refs = _example(settings["example"])
        else:
            sources, refs = [], []
            for role, items, paths in (("input", inputs, sources), ("reference", references, refs)):
                for index, (content, suffix) in enumerate(items):
                    path = Path(tmp) / f"{role}_{index}{suffix}"
                    path.write_bytes(content)
                    paths.append(str(path))
        frames, height, width = settings["frames"], settings["height"], settings["width"]
        windows = {
            key: settings[key]
            for key in ("source_frames", "reference_frames", "source_start", "reference_start")
            if settings.get(key) is not None
        }
        defaults.validate(frames, height, width, settings["steps"], settings["cfg_scale"])
        tokens = check_capacity(frames, height, width, sources, refs, **windows)

        begin = time.perf_counter()
        pipe = OmniReasonPipeline.from_pretrained(
            ASSETS_DIR, torch_dtype=torch.bfloat16, local_files_only=True
        )
        if settings["resident"]:
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()
        load_seconds = time.perf_counter() - begin
        out = Path(tmp) / "out"
        begin = time.perf_counter()
        result = pipe(
            prompt,
            sources,
            refs,
            num_frames=frames,
            height=height,
            width=width,
            num_inference_steps=settings["steps"],
            guidance_scale=settings["cfg_scale"],
            seed=settings["seed"],
            output_dir=out,
            optimization=settings["optimization"],
            **windows,
        )
        seconds = time.perf_counter() - begin
        config = {
            "model_format": "components",
            "prompt": prompt,
            "sources": [Path(p).name for p in sources],
            "references": [Path(p).name for p in refs],
            "frames": frames,
            "height": height,
            "width": width,
            "steps": settings["steps"],
            "cfg_scale": settings["cfg_scale"],
            "seed": settings["seed"],
            "fps": pipe.config.fps,
            "dtype": "bfloat16",
            "sampling_state_dtype": "float32",
            "model_cpu_offload": not settings["resident"],
            "optimization": settings["optimization"],
            **windows,
        }
        files = {Path(p).name: Path(p).read_bytes() for p in result.paths}
        files["inference-config.json"] = (json.dumps(config, indent=2) + "\n").encode()
        if settings["example"]:
            for path in sources + refs:
                files[f"example_{Path(path).parent.name}_{Path(path).name}"] = Path(
                    path
                ).read_bytes()
    stats = {
        "prompt": prompt,
        "tokens": tokens,
        "fps": float(pipe.config.fps),
        "gpu": torch.cuda.get_device_name(),
        "memory_gib": round(torch.cuda.max_memory_reserved() / 2**30, 1),
        "load_seconds": load_seconds,
        "seconds": seconds,
    }
    return {"files": files, "stats": stats}


# Upstream's default: the text encoder and the transformer take turns on the GPU (CPU offload),
# tested on a 48 GB L40S with 64 GiB of host memory
@app.function(gpu="L40S", cpu=8.0, memory=65536, timeout=3600)
def predict(
    prompt: str,
    inputs: list[tuple[bytes, str]],
    references: list[tuple[bytes, str]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Generate an answer video from videos, an instruction and optional references.

    Parameters
    ----------
    prompt
        The task instruction; ignored when ``settings["example"]`` names an included example.
    inputs, references
        ``(content, suffix)`` of each input video and each reference image or video.
    settings
        ``example`` (``None`` or one of ``EXAMPLES``), ``frames``, ``height``, ``width``,
        ``steps``, ``cfg_scale``, ``seed``, ``optimization``, ``resident`` and optionally
        ``source_frames``, ``reference_frames``, ``source_start`` and ``reference_start``,
        as upstream's options of the same names.

    Returns
    -------
    dict[str, Any]
        ``files``: ``sample_000.mp4``, ``inference-config.json`` and, for an example, its
        inputs. ``stats``: ``prompt``, ``tokens``, ``fps``, ``gpu``, ``memory_gib``,
        ``load_seconds`` and ``seconds``.
    """
    return _generate(prompt, inputs, references, settings)


# Resident: every model stays on the GPU, faster; upstream measured about 55 GB reserved
@app.function(gpu=["H100", "A100-80GB"], cpu=8.0, memory=65536, timeout=3600)
def predict_resident(
    prompt: str,
    inputs: list[tuple[bytes, str]],
    references: list[tuple[bytes, str]],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """``predict`` with every model kept on an 80 GB GPU."""
    return _generate(prompt, inputs, references, settings)
