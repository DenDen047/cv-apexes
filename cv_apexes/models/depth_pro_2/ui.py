"""Local side of Depth Pro 2: upload, call Modal, color and save the depth."""

import json
import re
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageOps

from cv_apexes.config import load_config
from cv_apexes.depth_mesh import depth_to_glb
from cv_apexes.models.depth_pro_2 import remote
from cv_apexes.remote import run_remote
from cv_apexes.theme import (
    VIEWER_CLEAR,
    model_header,
    saved_html,
    section_label,
    stats_html,
    timing_html,
)

TASK = "image-to-depth"
NAME = "Depth Pro 2"
PAPER = "https://arxiv.org/abs/2611.26603"
CODE = "https://github.com/apple-aiml-research/ml-depth-pro-2"
ACCENT = ("#2D4F8E", "#8FB0EA")  # deep blue, the far end of the depth colors

INPUT_TYPES = ("Image", "Video")
# Room above the nearest point that fixes the 16-bit PNG's scale, as upstream's COLOR_HEADROOM
PNG16_HEADROOM = 0.2
# Pixel stride of the depth sampled from each video frame for the near and far percentiles
VIDEO_SAMPLE_STRIDE = 8
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 45%, transparent)",
    "var(--accent)",
]

# Legend of ``colorize``: red near on the left, blue far on the right
_TURBO = ",".join(
    "#{:02x}{:02x}{:02x}".format(*(int(c * 255) for c in colormaps["turbo"](t)[:3]))
    for t in np.linspace(1, 0, 9)
)


def scale_html(near: str = "near", far: str = "far") -> str:
    """Color bar under the depth image."""
    return (
        f'<div class="scale"><div class="bar" style="background:linear-gradient(90deg,{_TURBO})">'
        f'</div><div class="ends"><span>{near}</span><span>{far}</span></div></div>'
    )


def colorize(depth: np.ndarray) -> np.ndarray:
    """Color depth red near and blue far, ignoring infinite depth such as sky."""
    inverse = np.where(np.isfinite(depth) & (depth > 0), 1.0 / depth, 0.0)
    valid = inverse[inverse > 0]
    if valid.size == 0:
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    low, high = np.percentile(valid, [1, 99])
    normalized = np.clip((inverse - low) / max(high - low, 1e-12), 0, 1)
    return (colormaps["turbo"](normalized)[..., :3] * 255).astype(np.uint8)


def inverse_depth(depth: np.ndarray) -> np.ndarray:
    """``1 / depth`` in 1/m, zero where the depth is infinite or invalid."""
    with np.errstate(divide="ignore"):
        return np.where(np.isfinite(depth) & (depth > 0), 1.0 / depth, 0.0).astype(np.float32)


def png16_scale(depth: np.ndarray) -> float:
    """Inverse depth mapped to white in the 16-bit PNG, as upstream's ``color_scale``."""
    high = float(inverse_depth(depth).max())
    return high * (1.0 + PNG16_HEADROOM) if high > 0 else 1.0


def save_png16(depth: np.ndarray, scale: float, path: Path) -> None:
    """Write inverse depth as 16-bit grayscale, as upstream's ``--save-png16``.

    Parameters
    ----------
    depth
        Depth in meters, ``(H, W)``.
    scale
        Inverse depth (1/m) written as white, 65535; zero, infinitely far, is black.
    path
        The PNG to write. Depth in meters is ``65535 / scale / value``.
    """
    values = (np.clip(inverse_depth(depth) / scale, 0, 1) * 65535).round().astype(np.uint16)
    Image.fromarray(values).save(path, compress_level=1)


def file_stem(path: Path) -> str:
    """Name of an uploaded file, safe for file systems, for naming its outputs."""
    return re.sub(r"[^\w.-]+", "_", path.stem).strip("._") or "input"


def new_out_dir() -> Path:
    """Make a fresh, timestamped folder under the configured output folder.

    Two runs in the same second get ``-2``, ``-3`` and so on, so they never share a folder.
    """
    root = load_config().paths.output_dir / "depth_pro_2"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for attempt in range(1, 1000):
        out_dir = root / (stamp if attempt == 1 else f"{stamp}-{attempt}")
        try:
            out_dir.mkdir()
        except FileExistsError:
            continue
        return out_dir
    raise gr.Error(f"Too many runs in one second under {root}.")


def run_details(result: dict, wall: float) -> tuple[list[tuple[str, str, str, str]], str]:
    """Stats cells for the GPU and the timing bar, shared by images and videos."""
    times = result["timings"]
    cells = [
        ("GPU memory", f"{result['peak_memory_gb']:.1f}", "GB", f"peak on {result['gpu']}"),
    ]
    timing = timing_html(
        [
            ("Start-up", max(wall - times["load"] - times["infer"], 0.0)),
            ("Model load", times["load"]),
            ("Inference", times["infer"]),
        ],
        TIMING_COLORS,
    )
    return cells, timing


def run_image(
    image_path: str | None,
    model_name: str,
    f_px: float | None,
    precision: str,
    write_png16: bool,
) -> tuple[np.ndarray, str, str, list[str], gr.Model3D]:
    """Estimate depth for one photo and save the results.

    Returns
    -------
    tuple[np.ndarray, str, str, list[str], gr.Model3D]
        The colored depth, the color bar, the HTML summary, the saved files and the 3D view.
    """
    if image_path is None:
        raise gr.Error("Upload a photo first.")
    path = Path(image_path)
    name = file_stem(path)
    start = time.perf_counter()
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(path.read_bytes(), path.suffix, model_name, f_px, precision),
    )
    wall = time.perf_counter() - start
    depth = result["depth"]
    colored = colorize(depth)

    out_dir = new_out_dir()
    png_path = out_dir / f"{name}-depth.png"
    Image.fromarray(colored).save(png_path)
    npz_path = out_dir / f"{name}-depth.npz"
    np.savez_compressed(npz_path, depth=depth, focallength_px=result["focallength_px"])
    files = [npz_path, png_path]
    k = None
    if write_png16:
        scale = png16_scale(depth)
        save_png16(depth, scale, out_dir / f"{name}-depth16.png")
        files.append(out_dir / f"{name}-depth16.png")
        k = 65535 / scale

    with Image.open(path) as photo:
        rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    if rgb.shape[:2] != depth.shape:
        rgb = np.asarray(Image.fromarray(rgb).resize(depth.shape[::-1]))
    glb_path, view_distance = depth_to_glb(
        rgb, depth, result["focallength_px"], out_dir / f"{name}-mesh.glb"
    )
    files.append(glb_path)

    near, far = np.percentile(depth[np.isfinite(depth)], [1, 99])
    record = {
        "input": path.name,
        "input_type": "image",
        "model": model_name,
        "precision": precision,
        "focal_length_px_given": f_px,
        "focallength_px": result["focallength_px"],
        "focal_source": result["focal_source"],
        "save_png16": write_png16,
        "png16_depth_m_is_k_over_value": k,
        "depth_m_p1": float(near),
        "depth_m_p99": float(far),
        "shape": list(depth.shape),
        "gpu": result["gpu"],
        "peak_memory_gb": result["peak_memory_gb"],
        "timings_s": result["timings"],
        "wall_s": wall,
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    files.append(out_dir / "run.json")

    details, timing = run_details(result, wall)
    summary = stats_html(
        [
            ("Focal length", f"{result['focallength_px']:.1f}", "px", result["focal_source"]),
            ("Near", f"{near:.2f}", "m", "1st percentile"),
            ("Far", f"{far:.2f}", "m", "99th percentile"),
            *details,
        ],
    )
    summary += timing + saved_html(out_dir)
    scale_bar = scale_html(f"{near:.2f} m", f"{far:.2f} m")
    mesh = gr.Model3D(value=str(glb_path), camera_position=(None, None, view_distance))
    return colored, scale_bar, summary, [str(file) for file in files], mesh


def receive_video(
    messages: Iterator[dict],
    out_dir: Path,
    name: str,
    write_png16: bool,
    progress: gr.Progress,
) -> tuple[dict, dict, np.ndarray]:
    """Save each frame's depth as it streams in from Modal.

    Parameters
    ----------
    messages
        What ``remote.predict_video`` yields.
    out_dir
        Folder to write ``NAME-depth/`` (one ``.npz`` per frame), ``NAME-depth16/`` and the MP4.
    name
        Stem of the output names.
    write_png16
        Also write each frame's inverse depth as a 16-bit PNG.
    progress
        Gradio progress tracker, advanced per frame.

    Returns
    -------
    tuple[dict, dict, np.ndarray]
        The first message (``fps``), the last one (the video and the run's stats), and a strided
        sample of the finite depth of all frames.
    """
    npz_dir = out_dir / f"{name}-depth"
    png16_dir = out_dir / f"{name}-depth16"
    npz_dir.mkdir()
    if write_png16:
        png16_dir.mkdir()
    info: dict = {}
    done: dict = {}
    samples = []
    for message in messages:
        if message["kind"] == "info":
            info = message
        elif message["kind"] == "frame":
            index, depth = message["index"], message["depth"]
            np.savez(
                npz_dir / f"{index:06d}.npz",
                depth=depth,
                focallength_px=np.float32(message["focallength_px"]),
            )
            if write_png16:
                save_png16(depth, message["scale"], png16_dir / f"{png16_dir.name}.{index:06d}.png")
            sample = depth[::VIDEO_SAMPLE_STRIDE, ::VIDEO_SAMPLE_STRIDE]
            samples.append(sample[np.isfinite(sample)])
            info["scale"] = message["scale"]
            info["focallength_px"] = message["focallength_px"]
            expected = info.get("expected_frames") or 0
            if expected:
                progress(min((index + 1) / expected, 1.0), desc=f"Frame {index + 1} of {expected}")
        else:
            done = message
    (out_dir / f"{name}-depth.mp4").write_bytes(done["video"])
    return info, done, np.concatenate(samples) if samples else np.zeros(0, np.float32)


def run_video(
    video_path: str | None,
    model_name: str,
    f_px: float | None,
    precision: str,
    write_png16: bool,
    mode: str,
    window: int,
    overlap: int,
    progress: gr.Progress,
) -> tuple[str, str, str, list[str]]:
    """Estimate depth for every frame of a video and save the results.

    Returns
    -------
    tuple[str, str, str, list[str]]
        The colored depth video, the color bar, the HTML summary and the saved files.
    """
    if video_path is None:
        raise gr.Error("Upload a video first.")
    if window < 1:
        raise gr.Error("Window must be at least 1.")
    if mode == "buffered" and not 0 <= overlap < window:
        raise gr.Error(f"Overlap must be from 0 to window - 1 = {window - 1}.")
    path = Path(video_path)
    name = file_stem(path)
    out_dir = new_out_dir()
    start = time.perf_counter()
    info, done, sample = run_remote(
        remote.app,
        lambda: receive_video(
            remote.predict_video.remote_gen(
                path.read_bytes(),
                path.suffix,
                model_name,
                f_px,
                precision,
                mode,
                window,
                overlap,
            ),
            out_dir,
            name,
            write_png16,
            progress,
        ),
    )
    wall = time.perf_counter() - start
    video_path_out = out_dir / f"{name}-depth.mp4"
    near, far = np.percentile(sample, [1, 99]) if sample.size else (np.nan, np.nan)
    scale = info["scale"]
    frames, fps = done["frames"], info["fps"]

    record = {
        "input": path.name,
        "input_type": "video",
        "model": model_name,
        "precision": precision,
        "mode": mode,
        "window": window,
        "overlap": overlap if mode == "buffered" else None,  # unbuffered has no clips to overlap
        "focal_length_px_given": f_px,
        "focallength_px": info["focallength_px"],
        "focal_source": done["focal_source"],
        "save_png16": write_png16,
        "png16_depth_m_is_k_over_value": 65535 / scale if write_png16 else None,
        "color_scale_inverse_depth": scale,
        "frames": frames,
        "fps": fps,
        "depth_m_p1": float(near),
        "depth_m_p99": float(far),
        "gpu": done["gpu"],
        "peak_memory_gb": done["peak_memory_gb"],
        "timings_s": done["timings"],
        "wall_s": wall,
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))

    details, timing = run_details(done, wall)
    summary = stats_html(
        [
            ("Frames", f"{frames:,}", "", f"{fps:.2f} fps, {mode}"),
            ("Focal length", f"{info['focallength_px']:.1f}", "px", done["focal_source"]),
            ("Near", f"{near:.2f}", "m", "1st percentile, all frames"),
            ("Far", f"{far:.2f}", "m", "99th percentile, all frames"),
            *details,
        ],
    )
    summary += timing + saved_html(out_dir)
    # upstream's video colors run linearly in inverse depth, from infinity to the first frame's
    # nearest point plus headroom; nearer points later on stay red
    scale_bar = scale_html(f"{1 / scale:.2f} m", "infinitely far")
    return str(video_path_out), scale_bar, summary, [str(video_path_out), str(out_dir / "run.json")]


def run(
    input_type: str,
    image_path: str | None,
    video_path: str | None,
    model_name: str,
    f_px: float | None,
    precision: str,
    write_png16: bool,
    mode: str,
    window: float | None,
    overlap: float | None,
    progress: gr.Progress = gr.Progress(),  # noqa: B008 - Gradio injects the tracker this way
) -> tuple[np.ndarray | None, str | None, str, str, gr.File, gr.Model3D | None]:
    """Run the image or the video path, by the chosen input type.

    Parameters
    ----------
    input_type
        One of ``INPUT_TYPES``.
    image_path, video_path
        The uploaded photo and video; only the one of ``input_type`` is used.
    model_name
        One of ``remote.MODEL_NAMES``.
    f_px
        Focal length in pixels; 0 or empty lets the model find it.
    precision
        One of ``remote.PRECISIONS``.
    write_png16
        Also save inverse depth as 16-bit PNG.
    mode, window, overlap
        Video only: see ``remote.predict_video``.
    progress
        Gradio progress tracker.

    Returns
    -------
    tuple
        Depth image, depth video, color bar, HTML summary, saved files and 3D view; the ones of
        the other input type are empty.
    """
    f_px = f_px or None  # Gradio sends 0 or None for an empty number box
    if input_type == "Video":
        video, scale_bar, summary, files = run_video(
            video_path,
            model_name,
            f_px,
            precision,
            write_png16,
            mode,
            int(window or 0),
            int(overlap or 0),
            progress,
        )
        return None, video, scale_bar, summary, gr.File(files, visible=True), None
    colored, scale_bar, summary, files, mesh = run_image(
        image_path, model_name, f_px, precision, write_png16
    )
    return colored, None, scale_bar, summary, gr.File(files, visible=True), mesh


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(
        TASK,
        NAME,
        "Metric depth in meters and the focal length, from one photo or a video.",
        PAPER,
        CODE,
        "Research use only",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            input_type = gr.Radio(list(INPUT_TYPES), value="Image", label="Input")
            image = gr.Image(type="filepath", label="Photo", height=320)
            video = gr.Video(sources=["upload"], label="Video", height=320, visible=False)
            model_name = gr.Dropdown(
                list(remote.MODEL_NAMES),
                value="depthpro2-h",
                label="Model size",
                info="S, B, L, H+. H+ is the most accurate; S is the fastest.",
            )
            f_px = gr.Number(
                value=None,
                label="Focal length (px, optional)",
                info="Give the real value when known: depth scales with it, 10% too long is "
                "10% too far. Empty: EXIF, else the estimator (a video: one estimate from the "
                "first window).",
            )
            mode = gr.Radio(
                list(remote.VIDEO_MODES),
                value="buffered",
                label="Video mode",
                info="buffered: overlapping clips, each frame also sees later ones; steadiest. "
                "unbuffered: each frame from itself and the frames before it, as a live feed.",
                visible=False,
            )
            with gr.Accordion("More options", open=False):
                precision = gr.Radio(
                    list(remote.PRECISIONS),
                    value="bf16",
                    label="Precision",
                    info="Autocast dtype. bf16: as trained and evaluated. fp16: closer to fp32. "
                    "fp32: no autocast, slowest.",
                )
                write_png16 = gr.Checkbox(
                    value=True,
                    label="Save 16-bit inverse depth PNG",
                    info="White near, black infinitely far; run.json holds k for "
                    "depth in meters = k / value.",
                )
                with gr.Row(visible=False) as video_options:
                    window = gr.Number(
                        value=remote.DEFAULT_WINDOW,
                        minimum=1,
                        precision=0,
                        label="Window (frames)",
                        info="Clip length, or cache size if unbuffered. Longer: steadier, slower.",
                    )
                    overlap = gr.Number(
                        value=remote.DEFAULT_OVERLAP,
                        minimum=0,
                        precision=0,
                        label="Overlap (frames)",
                        info="Frames shared by consecutive clips, fewer than the window.",
                    )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output", "red near, blue far")
            depth = gr.Image(label="Depth", height=320, interactive=False)
            depth_video = gr.Video(label="Depth", height=320, interactive=False, visible=False)
            scale = gr.HTML(scale_html(), padding=False)
            summary = gr.HTML(padding=False)
            files = gr.File(label="Saved files", file_count="multiple", visible=False)
    with gr.Column() as view_3d:
        section_label("3D", "drag to rotate, scroll to zoom")
        mesh = gr.Model3D(
            label="Mesh",
            show_label=False,
            height=600,
            clear_color=VIEWER_CLEAR,
            elem_classes=["viewer"],
        )

    def show_input(kind: str, video_mode: str) -> tuple:
        """Show the inputs, options and outputs of the chosen input type."""
        is_video = kind == "Video"
        return (
            gr.Image(visible=not is_video),
            gr.Video(visible=is_video),
            gr.Radio(visible=is_video),
            gr.Row(visible=is_video),
            gr.Number(visible=video_mode == "buffered"),
            gr.Image(visible=not is_video),
            gr.Video(visible=is_video),
            gr.Column(visible=not is_video),
        )

    input_type.change(
        show_input,
        inputs=[input_type, mode],
        outputs=[image, video, mode, video_options, overlap, depth, depth_video, view_3d],
    )
    mode.change(
        lambda video_mode: gr.Number(visible=video_mode == "buffered"),
        inputs=mode,
        outputs=overlap,
    )
    button.click(
        run,
        inputs=[
            input_type,
            image,
            video,
            model_name,
            f_px,
            precision,
            write_png16,
            mode,
            window,
            overlap,
        ],
        outputs=[depth, depth_video, scale, summary, files, mesh],
    )
