"""GPU side of 4DAnyone: upstream's inference.py runs on Modal, its files stream back."""

from collections.abc import Iterator

import modal

from cv_apexes.assets import MOUNT_PATH, SMPLX_ZIP, volume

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
