"""GPU side of Depth Pro 2: only the network runs on Modal."""

from pathlib import Path

import modal

REPO = "https://github.com/apple-aiml-research/ml-depth-pro-2"
REVISION = "aa389cbb0b74341664ed663a0966c859905cd6c0"
MODEL_NAMES = ("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h")
CHECKPOINT_ROOT = "https://ml-site.cdn-apple.com/models/depth-pro-2"
CHECKPOINTS = (
    "depthpro2-s-bgcc6f8bg3.pt",
    "depthpro2-b-xb7m9egktw.pt",
    "depthpro2-l-tegstu7fim.pt",
    "depthpro2-h-eivtm5w7m5.pt",
    "depthpro2-fov-ew55zg4kq7.pt",
)
CHECKPOINT_DIR = "/weights/torch/hub/checkpoints"  # where depth_pro_2 looks under TORCH_HOME
# Autocast dtype of the backbones and the decoder, as upstream's --precision; bf16 is upstream's
# default on a GPU and what the paper trained and evaluated with
PRECISIONS = ("bf16", "fp16", "fp32")
# Video: buffered predicts overlapping clips of WINDOW frames, unbuffered each frame from itself
# and the frames before it; defaults as upstream's DEFAULT_WINDOW and DEFAULT_OVERLAP
VIDEO_MODES = ("buffered", "unbuffered")
DEFAULT_WINDOW = 16
DEFAULT_OVERLAP = 4


def _check_weights() -> None:
    from depth_pro_2 import create_model_and_transforms

    for name in MODEL_NAMES:
        create_model_and_transforms(name, device="cpu")


# Weights are baked into the image at build time (CPU), so GPU time is not spent downloading.
# curl resumes and retries, because a plain download of the 3.5 GB file was cut short once.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"depth_pro_2 @ git+{REPO}@{REVISION}")
    .run_commands(
        f"mkdir -p {CHECKPOINT_DIR}",
        *(
            f"curl -fL --retry 5 --retry-all-errors -C - -o {CHECKPOINT_DIR}/{name} "
            f"{CHECKPOINT_ROOT}/{name}"
            for name in CHECKPOINTS
        ),
    )
    .env({"TORCH_HOME": "/weights/torch"})
    .run_function(_check_weights)
)

app = modal.App("cv-apexes-depth-pro-2", image=image)

with image.imports():
    import tempfile
    import time
    from collections.abc import Iterator

    import av
    import torch
    from depth_pro_2 import create_model_and_transforms, load_rgb, upright
    from depth_pro_2.cli import VideoWriter, color_scale, colorize, inverse_metric_depth


def _load(model_name: str, precision: str) -> tuple:
    """Load the model onto the GPU with the autocast dtype named ``precision``."""
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    torch.cuda.reset_peak_memory_stats()
    return create_model_and_transforms(model_name, precision=dtype)


def _gpu_stats() -> dict:
    """Name of the GPU and the peak memory PyTorch allocated on it, in GB."""
    return {
        "gpu": torch.cuda.get_device_name(),
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
    }


@app.function(gpu=["L4", "A10"], timeout=600)
def predict(
    image_bytes: bytes,
    suffix: str,
    model_name: str,
    f_px: float | None,
    precision: str = "bf16",
) -> dict:
    """Estimate metric depth for one photo.

    Parameters
    ----------
    image_bytes
        The photo file as uploaded, so its EXIF focal length can be read.
    suffix
        File extension of the photo, such as ``.jpg``.
    model_name
        One of ``MODEL_NAMES``.
    f_px
        Focal length in pixels. ``None`` uses the EXIF value, or the built-in estimator.
    precision
        One of ``PRECISIONS``.

    Returns
    -------
    dict
        ``depth`` (meters, float32 ``(H, W)``), ``focallength_px``, ``focal_source``,
        ``timings`` (seconds of ``load`` and ``infer``), ``gpu`` and ``peak_memory_gb``.
    """
    with tempfile.NamedTemporaryFile(suffix=suffix) as file:
        file.write(image_bytes)
        file.flush()
        rgb, exif_f_px = load_rgb(file.name)

    if f_px is not None:
        focal_source = "given"
    elif exif_f_px is not None:
        f_px, focal_source = exif_f_px, "EXIF"
    else:
        focal_source = "estimated"

    start = time.perf_counter()
    model, transform = _load(model_name, precision)
    loaded = time.perf_counter()
    with torch.inference_mode():
        prediction = model.infer(transform(rgb), f_px=f_px)
        depth = prediction["depth"].float().cpu().numpy()
    return {
        "depth": depth,
        "focallength_px": float(prediction["focallength_px"]),
        "focal_source": focal_source,
        "timings": {"load": loaded - start, "infer": time.perf_counter() - loaded},
        **_gpu_stats(),
    }


@app.function(gpu=["L4", "A10"], timeout=1800)
def predict_video(
    video_bytes: bytes,
    suffix: str,
    model_name: str,
    f_px: float | None,
    precision: str,
    mode: str,
    window: int,
    overlap: int,
) -> Iterator[dict]:
    """Estimate metric depth for every frame of a video, as upstream's ``predict`` command does.

    The frames are predicted jointly with ``infer_video``. The colored depth video is encoded
    here with upstream's writer and color scale, fixed on the first frame.

    Parameters
    ----------
    video_bytes
        The video file as uploaded.
    suffix
        File extension of the video, such as ``.mp4``.
    model_name
        One of ``MODEL_NAMES``.
    f_px
        Focal length in pixels for all frames. ``None`` takes the median estimate over the first
        ``window`` frames.
    precision
        One of ``PRECISIONS``.
    mode
        One of ``VIDEO_MODES``.
    window
        Frames attended together: the clip length (buffered) or the cache size, the current
        frame included (unbuffered). At least 1.
    overlap
        Frames shared by consecutive clips, from 0 to ``window - 1``. Buffered only.

    Yields
    ------
    dict
        First ``{"kind": "info"}`` with ``fps`` and ``expected_frames`` (0 if unknown); then one
        ``{"kind": "frame"}`` per frame with ``index``, ``depth`` (meters, float32 ``(H, W)``),
        ``focallength_px`` and ``scale``, the inverse depth at the top of the color map; last
        ``{"kind": "done"}`` with ``video`` (MP4 bytes), ``frames``, ``focal_source``,
        ``timings`` (seconds of ``load`` and ``infer``, the latter with decoding and encoding),
        ``gpu`` and ``peak_memory_gb``.
    """
    if mode not in VIDEO_MODES:
        raise ValueError(f"mode must be one of {VIDEO_MODES}, got {mode!r}.")
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}.")
    if mode == "buffered" and not 0 <= overlap < window:
        raise ValueError(f"overlap must be from 0 to window - 1 = {window - 1}, got {overlap}.")

    start = time.perf_counter()
    model, transform = _load(model_name, precision)
    loaded = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        video_in = f"{tmp}/input{suffix}"
        video_out = f"{tmp}/depth.mp4"
        with open(video_in, "wb") as file:
            file.write(video_bytes)
        scale = None
        count = 0
        # infer_video runs under no_grad itself, step by step, as a generator needs
        with av.open(video_in) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            fps = float(stream.average_rate or 30.0)
            expected = stream.frames or round((container.duration or 0) / av.time_base * fps)
            yield {"kind": "info", "fps": fps, "expected_frames": int(expected)}
            frames = (transform(upright(frame)) for frame in container.decode(stream))
            predictions = model.infer_video(frames, window, overlap, f_px=f_px, mode=mode)
            with VideoWriter(Path(video_out), fps) as writer:
                for prediction in predictions:
                    inverse_depth = inverse_metric_depth(prediction)
                    if scale is None:
                        scale = color_scale(inverse_depth)
                    writer.write(colorize(inverse_depth, scale))
                    yield {
                        "kind": "frame",
                        "index": count,
                        "depth": prediction["depth"].float().cpu().numpy(),
                        "focallength_px": float(prediction["focallength_px"]),
                        "scale": scale,
                    }
                    count += 1
        if count == 0:
            raise ValueError("No frames could be decoded from the video.")
        video = Path(video_out).read_bytes()
    focal_source = "given" if f_px is not None else f"estimated, first {min(window, count)} frames"
    yield {
        "kind": "done",
        "video": video,
        "frames": count,
        "focal_source": focal_source,
        "timings": {"load": loaded - start, "infer": time.perf_counter() - loaded},
        **_gpu_stats(),
    }
