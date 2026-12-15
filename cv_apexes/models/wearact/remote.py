"""GPU side of WearAct: upstream's inference/main.py runs on Modal, its videos come back."""

import json
import subprocess
from typing import Any

import modal

REPO = "https://github.com/TaobaoTmall-AlgorithmProducts/WearAct"
REVISION = "ad677e4549c1ab64da1b2f99315313d883143bf7"  # the commit of the trial
CODE_DIR = "/opt/WearAct"
WEIGHTS_DIR = "/opt/weights"
# The weights of the trial: the base model's text encoder, VAE and tokenizer (the transformer
# comes from WearAct's checkpoint, so its shards are not fetched), as upstream's
# scripts/download_weights.py picks them, and the WearAct-480p checkpoint
BASE_REPO = "Wan-AI/Wan2.2-TI2V-5B"
BASE_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
BASE_FILES = [
    "config.json",
    "Wan2.2_VAE.pth",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "google/umt5-xxl/*",
]
MODEL_REPO = "TaobaoTmall-AlgorithmProducts/WearAct-480p"
MODEL_REVISION = "d2548274eb0c05e4fd96fc7572f617a56b3de994"
# SHA256 of the large files, as Hugging Face lists them
WEIGHTS = {
    "Wan2.2-TI2V-5B/Wan2.2_VAE.pth": (
        "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"
    ),
    "Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth": (
        "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d"
    ),
    "WearAct-480p/model.safetensors": (
        "a6b70792b44a83b48ee7de91f9b7d9a691422ee9937ef38ac93e391b2a2224a0"
    ),
}

# The five 480p sizes WearAct was trained and evaluated on, as (height, width); without a size,
# upstream takes the one closest to the video's aspect ratio and crops the video to it
BUCKETS = {
    "9:16 portrait": (832, 480),
    "3:4 portrait": (736, 544),
    "1:1 square": (640, 640),
    "4:3 landscape": (544, 736),
    "16:9 landscape": (480, 832),
}
# Upstream's DEFAULT_CONFIG (inference/pipeline_wan.py): 4 steps on the first chunk, 2 after it
FIRST_CHUNK_STEPS = (1000, 750, 500, 250)
LATER_STEPS = (1000, 500)
TIMESTEP_SHIFT = 5.0
DEFAULT_SEED = 42

# Python 3.11 and torch 2.6.0+cu124 as upstream's README asks, and the versions the trial's
# pixi.lock resolved from requirements.txt; the web demo's server packages and decord are left
# out, since inference/main.py does not use them. flash-attn is optional upstream: without it the
# pipeline falls back to PyTorch's SDPA, as in the trial.
PACKAGES = [
    "diffusers==0.43.0",
    "transformers==5.27.1",
    "tokenizers==0.23.3",
    "accelerate==1.16.0",
    "safetensors==0.8.0",
    "einops==0.8.2",
    "omegaconf==2.4.0",
    "ftfy==6.3.1",
    "sentencepiece==0.2.3",
    "regex==2026.12.10",
    "tqdm==4.70.1",
    "numpy==2.4.6",
    "pillow==13.0.0",
    "opencv-python-headless==5.1.0.95",
    "imageio==2.38.2",
    "imageio-ffmpeg==0.8.2",
    "av==18.1.1",
    "huggingface_hub==2.7.0",
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124"
    )
    .pip_install(*PACKAGES)
    .run_commands(f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}")
    .run_commands(
        'python -c "from huggingface_hub import snapshot_download; '
        f"snapshot_download('{BASE_REPO}', revision='{BASE_REVISION}', "
        f"local_dir='{WEIGHTS_DIR}/Wan2.2-TI2V-5B', allow_patterns={BASE_FILES!r}); "
        f"snapshot_download('{MODEL_REPO}', revision='{MODEL_REVISION}', "
        f"local_dir='{WEIGHTS_DIR}/WearAct-480p')\"",
        *(f"echo '{sha}  {WEIGHTS_DIR}/{rel}' | sha256sum -c" for rel, sha in WEIGHTS.items()),
        f"cd {CODE_DIR} && python scripts/download_weights.py --verify-only --output {WEIGHTS_DIR}",
    )
)

app = modal.App("cv-apexes-wearact", image=image)

# Runs inference/main.py as the command line does, and records what it prints only in part: the
# time to load the pipeline and to stream all chunks, the per-chunk encode, denoise and decode
# times, the size the video was cropped to and the peak GPU memory (after the trial's
# tools/telemetry_run.py)
DRIVER = """
import json, runpy, sys, time
from pathlib import Path

sys.path.insert(0, "inference")
import torch
import pipeline_wan

out, argv = Path(sys.argv[1]), sys.argv[2:]
stats = {"frames": 0, "chunks": 0, "encode_s": 0.0, "denoise_s": 0.0, "decode_s": 0.0}
cls = pipeline_wan.WanVideoEditPipeline
from_pretrained, stream = cls.from_pretrained.__func__, cls.stream


def timed_from_pretrained(klass, *args, **kwargs):
    start = time.perf_counter()
    pipe = from_pretrained(klass, *args, **kwargs)
    stats["load_s"] = time.perf_counter() - start
    return pipe


def timed_stream(self, *args, **kwargs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for chunk in stream(self, *args, **kwargs):
        stats["frames"] += len(chunk.frames)
        stats["chunks"] += 1
        stats["height"], stats["width"] = (int(n) for n in chunk.frames.shape[1:3])
        for stage in ("encode", "denoise", "decode"):
            stats[f"{stage}_s"] += getattr(chunk, f"{stage}_ms") / 1000
        yield chunk
    torch.cuda.synchronize()
    stats["stream_s"] = time.perf_counter() - start


cls.from_pretrained = classmethod(timed_from_pretrained)
cls.stream = timed_stream
torch.cuda.reset_peak_memory_stats()
sys.argv = ["inference/main.py", *argv]
runpy.run_path("inference/main.py", run_name="__main__")
stats["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
stats["gpu"] = torch.cuda.get_device_name()
out.write_text(json.dumps(stats))
"""


def _run(args: list[str]) -> None:
    """Run ``args`` in WearAct's folder, printing its output as it comes; raise with its tail."""
    lines: list[str] = []
    with subprocess.Popen(
        args, cwd=CODE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line.rstrip())
    if process.returncode != 0:
        tail = "\n".join(lines[-25:])
        raise RuntimeError(f"WearAct failed:\n{tail}")


@app.function(gpu=["L40S", "A100-80GB"], cpu=4.0, memory=32768, timeout=3600)
def predict(
    video_bytes: bytes,
    video_suffix: str,
    reference_bytes: bytes,
    reference_suffix: str,
    prompt: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Dress the person in a video in the garment of a picture, as ``inference/main.py``.

    Parameters
    ----------
    video_bytes, video_suffix
        The video file and its extension, such as ``.mp4``.
    reference_bytes, reference_suffix
        The garment picture and its extension.
    prompt
        The instruction, naming the garment and referring to the picture as ``[image1]``.
    settings
        main.py's options: ``height`` and ``width`` (both ``None`` for the nearest 480p size),
        ``max_frames`` (``None`` for all), ``seed``, ``compare`` (also the side-by-side video),
        ``showcase`` (also the chunk-by-chunk video), ``chunks`` (also each chunk as a clip),
        ``strict`` (require the architecture in the checkpoint's metadata) and ``config``
        (overrides of the pipeline's DEFAULT_CONFIG, or ``None``).

    Returns
    -------
    dict[str, Any]
        ``files``: file name to content: ``tryon.mp4`` and, as asked, ``compare.mp4``,
        ``showcase.mp4`` and ``chunks.zip``. ``stats``: ``frames``, ``chunks``, ``height``,
        ``width``, ``fps`` (of the input, kept by the output), ``load_s``, ``stream_s``,
        ``encode_s``, ``denoise_s``, ``decode_s``, ``peak_memory_gb``, ``gpu`` and ``seconds``
        (main.py from start to end).
    """
    import shutil
    import tempfile
    import time
    from pathlib import Path

    import cv2

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        video = work / f"input{video_suffix}"
        video.write_bytes(video_bytes)
        reference = work / f"reference{reference_suffix}"
        reference.write_bytes(reference_bytes)
        capture = cv2.VideoCapture(str(video))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 16.0)
        capture.release()

        args = [
            "--model-path", f"{WEIGHTS_DIR}/Wan2.2-TI2V-5B",
            "--checkpoint", f"{WEIGHTS_DIR}/WearAct-480p/model.safetensors",
            "--input-video", str(video),
            "--reference-image", str(reference),
            "--prompt", prompt,
            "--output-video", str(work / "tryon.mp4"),
            "--seed", str(settings["seed"]),
        ]  # fmt: skip
        if settings["height"] is not None:
            args += ["--height", str(settings["height"]), "--width", str(settings["width"])]
        if settings["max_frames"] is not None:
            args += ["--max-frames", str(settings["max_frames"])]
        if settings["compare"]:
            args += ["--save-compare-video", str(work / "compare.mp4")]
        if settings["showcase"]:
            args += ["--save-stream-showcase", str(work / "showcase.mp4")]
        if settings["chunks"]:
            args += ["--stream-chunks-dir", str(work / "chunks")]
        if settings["strict"]:
            args.append("--strict-checkpoint-metadata")
        if settings["config"]:
            (work / "config.json").write_text(json.dumps(settings["config"]))
            args += ["--config", str(work / "config.json")]

        print("python inference/main.py " + " ".join(args), flush=True)
        begin = time.perf_counter()
        _run(["python", "-c", DRIVER, str(work / "stats.json"), *args])
        seconds = time.perf_counter() - begin

        files = {
            name: (work / name).read_bytes()
            for name in ("tryon.mp4", "compare.mp4", "showcase.mp4")
            if (work / name).exists()
        }
        if settings["chunks"]:
            shutil.make_archive(str(work / "chunks"), "zip", work / "chunks")
            files["chunks.zip"] = (work / "chunks.zip").read_bytes()
        stats = json.loads((work / "stats.json").read_text())
    stats |= {"fps": fps, "seconds": seconds}
    return {"files": files, "stats": stats}
