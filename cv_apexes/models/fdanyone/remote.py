"""GPU side of 4DAnyone: upstream's inference.py runs on Modal, its files stream back."""

from collections.abc import Iterator

import modal

from cv_apexes.assets import MOUNT_PATH, SMPLX_ZIP, volume
from cv_apexes.models.depth_pro_2 import remote as depth_pro_2_remote

REPO = "https://github.com/ant-research/4DAnyone"
# The trial ran 87ebcf3; this later commit adds 4DGS reconstruction and leaves inference unchanged
REVISION = "9a3b3caa0ca48629ec6d269bba5b842ad83c3ed0"
CODE_DIR = "/opt/4DAnyone"
# Upstream's defaults, as inference.py's arguments. The trial kept them, except a pitch of 10° to
# match its multi-camera data; its other runs used 15°.
DEFAULT_VIEWS_PER_LAYER = 24
DEFAULT_PITCHES = "[15]"
DEFAULT_SEED = 42
MIN_FRAMES = 121  # the model generates 121 frames; shorter inputs are refused
VIEWS_PER_GROUP = 6  # the total number of views must be a multiple of this
PITCH_RANGE = (-15, 45)
MAX_REFERENCES = 4

# Everything is downloaded while the image is built (CPU), so GPU time is spent only on the
# video: the 4DAnyone, Wan2.2 VAE, GVHMR, ViTPose, YOLO and BiRefNet files from Hugging Face at the
# revisions upstream pins, and SMPL-X from the registration-only zip on the assets volume
# (upstream's installer asks for it interactively otherwise). git stays in the image: 4DAnyone
# reads GVHMR's revision with `git rev-parse` at run time.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .run_commands(
        f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION} "
        "&& git submodule update --init third_party/GVHMR",
        f"cd {CODE_DIR} && pip install -r requirements.txt",
    )
    .run_commands(f"cd {CODE_DIR} && python scripts/download_model.py")
    .run_commands(
        f"cd {CODE_DIR} && python scripts/download_smplx.py "
        f"--archive_path {MOUNT_PATH}/{SMPLX_ZIP}",
        volumes={MOUNT_PATH: volume()},
    )
    # GVHMR's body model starts with a stray `from turtle import forward`, which loads tkinter
    .apt_install("libtk8.6")
    # this module imports cv_apexes.assets, which imports cv_apexes.config
    .pip_install("pydantic==2.14.4")
)

app = modal.App("cv-apexes-4danyone", image=image)

with image.imports():
    import json
    import os
    import subprocess
    import tempfile
    import time
    from pathlib import Path


def _lines(stream: "subprocess.IO[str]") -> Iterator[str]:
    """Lines of a text stream, split at carriage returns too, so tqdm's bar comes line by line."""
    buffer = ""
    while chunk := stream.read(1):
        if chunk in "\r\n":
            if buffer.strip():
                yield buffer.strip()
            buffer = ""
        else:
            buffer += chunk
    if buffer.strip():
        yield buffer.strip()


# The time is 30 to 60 min for 24 views on an A100 in the trial, with a peak of 22 GB allocated
# and 37 GB reserved; an H100 or an 80 GB A100 keeps the run short and clear of memory limits.
@app.function(gpu=["H100", "A100-80GB"], cpu=8.0, memory=65536, timeout=4 * 3600)
def generate(
    video_bytes: bytes,
    suffix: str,
    references: list[tuple[bytes, str]],
    settings: dict,
) -> Iterator[dict]:
    """Generate synchronized videos of the person from many viewpoints, as ``inference.py``.

    Parameters
    ----------
    video_bytes
        The source video, at least ``MIN_FRAMES`` frames from ``start_time``.
    suffix
        File extension of the video, such as ``.mp4``.
    references
        ``(bytes, suffix)`` of 0 to ``MAX_REFERENCES`` synchronized videos of the same
        performance from other angles.
    settings
        Arguments of upstream's ``inference``, which checks them: ``views_per_layer``,
        ``layer_pitches`` (a list), ``start_yaw``, ``yaw_span``, ``enable_rcp``, ``enable_tcr``,
        ``enable_turbo``, ``target_fps`` (``"auto"`` or a number), ``start_time`` and ``seed``.

    Yields
    ------
    dict
        ``{"kind": "log", "line": ...}`` for each line upstream prints, then
        ``{"kind": "file", "name": ..., "data": ...}`` for each output file (``metadata.json``,
        ``cameras.json``, ``gvhmr/...``, ``skeletons/NN.mp4`` and ``videos/NN.mp4``), last
        ``{"kind": "done", "seconds": ..., "gpu": ...}``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / f"source{suffix}"
        source.write_bytes(video_bytes)
        reference_paths = []
        for index, (data, ref_suffix) in enumerate(references):
            path = Path(tmp) / f"reference_{index}{ref_suffix}"
            path.write_bytes(data)
            reference_paths.append(str(path))
        out_dir = Path(tmp) / "out"
        args = ["python", "inference.py", "--video_path", str(source), "--output_dir", str(out_dir)]
        for key, value in settings.items():
            # Fire reads lists and booleans from their Python literals
            args += [f"--{key}", json.dumps(value) if isinstance(value, list) else str(value)]
        if reference_paths:
            args += ["--reference_video_paths", json.dumps(reference_paths)]
        yield {"kind": "log", "line": " ".join(args)}

        begin = time.perf_counter()
        process = subprocess.Popen(
            args,
            cwd=CODE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        assert process.stdout is not None
        tail: list[str] = []
        for line in _lines(process.stdout):
            print(line, flush=True)
            tail = (tail + [line])[-20:]
            yield {"kind": "log", "line": line}
        if process.wait() != 0:
            raise RuntimeError("4DAnyone failed:\n" + "\n".join(tail))
        seconds = time.perf_counter() - begin

        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        for path in sorted(out_dir.rglob("*")):
            relative = path.relative_to(out_dir)
            if path.is_file() and not relative.parts[0].startswith("."):
                yield {"kind": "file", "name": str(relative), "data": path.read_bytes()}
    yield {"kind": "done", "seconds": seconds, "gpu": gpu}


# Camera preview: metric depth of one frame from Depth Pro 2 and the person's mask from BiRefNet,
# the foreground model upstream uses, at upstream's pinned revision. The image is Depth Pro 2's,
# with its weights already baked in, plus BiRefNet.
PREVIEW_DEPTH_MODEL = "depthpro2-l"
BIREFNET_REPO = "ZhengPeng7/BiRefNet"
BIREFNET_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
BIREFNET_FILES = ["BiRefNet_config.py", "birefnet.py", "config.json", "model.safetensors"]
BIREFNET_DIR = "/weights/birefnet"
BIREFNET_SIZE = (1024, 1024)


def _download_birefnet() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        BIREFNET_REPO,
        revision=BIREFNET_REVISION,
        allow_patterns=BIREFNET_FILES,
        local_dir=BIREFNET_DIR,
    )


preview_image = depth_pro_2_remote.image.pip_install(
    "transformers>=5.17,<5.18",
    "kornia>=0.7,<1",
    "einops>=0.8,<1",
    "huggingface_hub",
    "pydantic==2.14.4",
).run_function(_download_birefnet)

preview_app = modal.App("cv-apexes-4danyone-preview", image=preview_image)


@preview_app.function(gpu=["L4", "A10"], timeout=600)
def estimate(image_bytes: bytes) -> dict:
    """Estimate metric depth and the person's mask for one frame.

    Parameters
    ----------
    image_bytes
        The frame as a PNG.

    Returns
    -------
    dict
        ``depth`` (meters, float32 ``(H, W)``), ``focallength_px``, ``mask`` (uint8 ``(H, W)``,
        255 on the person), ``seconds`` and ``gpu``.
    """
    import tempfile
    import time

    import numpy as np
    import torch
    from depth_pro_2 import create_model_and_transforms, load_rgb
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms.functional import to_pil_image
    from transformers import AutoModelForImageSegmentation

    begin = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".png") as file:
        file.write(image_bytes)
        file.flush()
        rgb, _ = load_rgb(file.name)
    model, transform = create_model_and_transforms(PREVIEW_DEPTH_MODEL, precision=torch.bfloat16)
    with torch.inference_mode():
        prediction = model.infer(transform(rgb))
    depth = prediction["depth"].float().cpu().numpy()
    focal = float(prediction["focallength_px"])
    del model

    # as upstream's iter_foreground_masks
    segmenter = AutoModelForImageSegmentation.from_pretrained(
        BIREFNET_DIR, local_files_only=True, trust_remote_code=True
    )
    segmenter = segmenter.eval().half().to("cuda")
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    normalize = transforms.Compose(
        [
            transforms.Resize(BIREFNET_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    inputs = normalize(image).unsqueeze(0).to(device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        prediction = segmenter(inputs)[-1].sigmoid().cpu()[0]
    mask = np.asarray(to_pil_image(prediction).resize(image.size).convert("L"), dtype=np.uint8)
    return {
        "depth": depth,
        "focallength_px": focal,
        "mask": mask,
        "seconds": time.perf_counter() - begin,
        "gpu": torch.cuda.get_device_name(),
    }
