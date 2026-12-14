"""Local side of ExMR: upload the video, call Modal, save and show the results."""

import json
import re
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from cv_apexes import runs
from cv_apexes.models.exmr import remote
from cv_apexes.remote import run_remote
from cv_apexes.teasers import Teaser
from cv_apexes.theme import VIEWER_CLEAR, model_header, saved_files, section_label, stats_html

TASK = "video-to-human-motion"
NAME = "ExMR"
PAPER = "https://arxiv.org/abs/2610.26213"
CODE = "https://github.com/twehrbein/ExMR"
ACCENT = ("#35624A", "#7DBE98")  # moss green
OUTPUT_FOLDER = "exmr"
LEDE = "SMPL-X body, hand and foot motion of the main person in a video."
TEASER = Teaser(
    "https://raw.githubusercontent.com/twehrbein/ExMR/HEAD/assets/teaser.jpg",
    crop=(0.0, 0.29, 0.87, 1.0),
)

# The defaults are the setup of the owner's trial: balanced, which gave the most accurate motion he
# had seen (the other modes were compared on time only: on an A100 fast took 84 s, balanced 100 s,
# accurate 223 s). Everything else stays at ExMR's defaults.
DEFAULT_MODE = "balanced"
# The first choice of each part of the mode: keep what the mode uses
FROM_MODE = "From mode"
# Readable names of the parts' choices, for the setup line
SHOWN = {
    "yolo11m": "YOLO11m",
    "yolo11x": "YOLO11x",
    "rtmw": "RTMW-x",
    "simplevo": "SimpleVO",
    "dpvo": "DPVO",
}


def mode_parts(
    mode: str, detector: str, pose_backend: str, sapiens2_resolution: str, vo: str
) -> dict[str, str]:
    """Apply the overrides to the parts of ``mode``.

    Parameters
    ----------
    mode
        A key of ``remote.MODES``.
    detector, pose_backend, sapiens2_resolution, vo
        ``FROM_MODE`` or one of the choices in ``remote.PARTS``.

    Returns
    -------
    dict[str, str]
        The person detector, 2D keypoints, Sapiens2 resolution and camera motion to use.
    """
    overrides = {
        "detector": detector,
        "pose_backend": pose_backend,
        "sapiens2_resolution": sapiens2_resolution,
        "vo": vo,
    }
    return {
        part: chosen if chosen != FROM_MODE else remote.MODES[mode][part]
        for part, chosen in overrides.items()
    }


def setup_text(parts: dict[str, str], static_cam: bool) -> str:
    """One line naming the detector, keypoints and camera motion, such as ``YOLO11m, ...``."""
    keypoints = (
        f"Sapiens2-1B {parts['sapiens2_resolution']}"
        if parts["pose_backend"] == "sapiens2"
        else SHOWN[parts["pose_backend"]]
    )
    camera = "static camera" if static_cam else SHOWN[parts["vo"]]
    return f"{SHOWN[parts['detector']]}, {keypoints}, {camera}"


def setup_hint(
    mode: str,
    detector: str,
    pose_backend: str,
    sapiens2_resolution: str,
    vo: str,
    static_cam: bool,
) -> str:
    """Markdown line under the mode: what the run will use."""
    parts = mode_parts(mode, detector, pose_backend, sapiens2_resolution, vo)
    return f"Uses {setup_text(parts, static_cam)}."


def run(
    video_path: str | None,
    mode: str,
    static_cam: bool,
    detector: str,
    pose_backend: str,
    sapiens2_resolution: str,
    vo: str,
    smoothing: str,
    fps30: bool,
    export_fps: float | None,
    snap_to_ground: bool,
    f_mm: float | None,
    start: float | None,
    end: float | None,
) -> tuple[str, str, str, gr.File, str]:
    """Reconstruct the motion in the uploaded video and save the results.

    Parameters
    ----------
    video_path
        The uploaded video.
    mode
        A key of ``remote.MODES``.
    static_cam
        The camera does not move: no camera motion is estimated.
    detector, pose_backend, sapiens2_resolution, vo
        ``FROM_MODE`` to keep the mode's choice, or one of the choices in ``remote.PARTS``.
    smoothing
        One of ``remote.SMOOTHING``.
    fps30
        Resample the video to 30 fps first.
    export_fps
        Frame rate of the AMASS and BVH files. Empty or 0: the video's.
    snap_to_ground
        Keep the world-frame motion on a single flat ground.
    f_mm
        Focal length in mm, 35 mm equivalent. Empty or 0: a 53 degree diagonal field of view.
    start, end
        Only the part of the video between these times in seconds. Empty or 0: its start or end.

    Returns
    -------
    tuple[str, str, str, gr.File, str]
        As ``show``.
    """
    if video_path is None:
        raise gr.Error("Upload a video first.")
    # Gradio sends 0 for an empty number box; 0 means "not set" for all four
    f_mm, start, end, export_fps = f_mm or None, start or None, end or None, export_fps or None
    if start is not None and end is not None and end <= start:
        raise gr.Error("End must be after start.")
    if (f_mm is not None and f_mm < 0) or (export_fps is not None and export_fps < 0):
        raise gr.Error("Focal length and export frame rate must be positive.")
    path = Path(video_path)
    # the outputs are named after the video, so keep the name safe for file systems and ffmpeg
    name = re.sub(r"[^\w.-]+", "_", path.stem).strip("._") or "video"
    parts = mode_parts(mode, detector, pose_backend, sapiens2_resolution, vo)
    settings: dict[str, Any] = {
        **parts,
        "static_cam": static_cam,
        "snap_to_ground": snap_to_ground,
        "f_mm": f_mm,
        "start": start,
        "end": end,
        "fps30": fps30,
        "export_fps": export_fps,
        "smoothing": smoothing,
    }
    begin = time.perf_counter()
    result = run_remote(
        remote.app, lambda: remote.predict.remote(path.read_bytes(), name, path.suffix, settings)
    )
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, content in result["files"].items():
        (out_dir / file).write_bytes(content)
    overrides = {"detector": detector, "pose_backend": pose_backend}
    overrides |= {"sapiens2_resolution": sapiens2_resolution, "vo": vo}
    record = {
        "input": path.name,
        "mode": mode,
        "overrides": {part: value for part, value in overrides.items() if value != FROM_MODE},
        "options": settings,
        "wall_s": wall,
        **result["stats"],
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir)


def show(out_dir: Path) -> tuple[str, str, str, gr.File, str]:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Returns
    -------
    tuple[str, str, str, gr.File, str]
        The camera-view video, the world-view video, the animated GLB, the downloadable files and
        an HTML summary.
    """
    record = runs.read_record(out_dir)
    name = re.sub(r"[^\w.-]+", "_", Path(record["input"]).stem).strip("._") or "video"
    options, wall = record["options"], record["wall_s"]
    with np.load(out_dir / "results.npz") as results:
        frames, fps = len(results["smplx_global_transl"]), float(results["fps"])
    summary = stats_html(
        [
            ("Mode", record["mode"], "", setup_text(options, options["static_cam"])),
            ("Frames", f"{frames:,}", "", f"{frames / fps:.1f} s at {fps:.2f} fps"),
            ("GPU time", f"{record['seconds']:.0f}", "s", f"{wall:.0f} s in all, {record['gpu']}"),
            ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", "PyTorch peak"),
        ],
        saved=out_dir,
    )
    downloads = [
        str(out_dir / file) for file in ("results.npz", f"{name}_amass.npz", f"{name}.bvh")
    ]
    return (
        str(out_dir / f"{name}_incam.mp4"),
        str(out_dir / f"{name}_global.mp4"),
        str(out_dir / f"{name}_global.glb"),
        gr.File(downloads, visible=True),
        summary,
    )


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(
        TASK,
        NAME,
        LEDE,
        PAPER,
        CODE,
        "Non-commercial research only",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            video = gr.Video(sources=["upload"], label="Video", height=300)
            mode = gr.Radio(
                list(remote.MODES),
                value=DEFAULT_MODE,
                label="Mode",
                info="balanced was the most accurate in the trial. accurate takes about twice as "
                "long; ExMR found Sapiens2 about as accurate at 448x336 as at 1024x768.",
            )
            static_cam = gr.Checkbox(
                value=False,
                label="Static camera",
                info="Check if the camera does not move: gives the best world trajectory.",
            )
            setup = gr.Markdown(
                setup_hint(DEFAULT_MODE, FROM_MODE, FROM_MODE, FROM_MODE, FROM_MODE, False),
                elem_classes=["hint"],
            )
            with gr.Accordion("More options", open=False):
                gr.Markdown(
                    f"{FROM_MODE} keeps the part the mode uses; any other choice overrides it.",
                    elem_classes=["hint"],
                )
                detector = gr.Radio(
                    [FROM_MODE, *remote.PARTS["detector"]],
                    value=FROM_MODE,
                    label="Person detector",
                    info="yolo11x is larger and slower.",
                )
                pose_backend = gr.Radio(
                    [FROM_MODE, *remote.PARTS["pose_backend"]],
                    value=FROM_MODE,
                    label="2D keypoints",
                    info="rtmw is faster and slightly less accurate, mostly for the feet.",
                )
                sapiens2_resolution = gr.Radio(
                    [FROM_MODE, *remote.PARTS["sapiens2_resolution"]],
                    value=FROM_MODE,
                    label="Sapiens2 input (height x width)",
                    info="Only with sapiens2 keypoints. Lower is faster.",
                )
                vo = gr.Radio(
                    [FROM_MODE, *remote.PARTS["vo"]],
                    value=FROM_MODE,
                    label="Camera motion",
                    info="Only without a static camera. dpvo is learned, tracks every frame on the "
                    "GPU and varies slightly between runs; try it if the world motion looks wrong.",
                )
                smoothing = gr.Radio(
                    list(remote.SMOOTHING),
                    value=remote.SMOOTHING[0],
                    label="Smoothing",
                    info="global: the world-frame motion only. both: also the camera-frame motion, "
                    "smoother but less close to fast feet in the image. none: raw output.",
                )
                fps30 = gr.Checkbox(
                    value=False,
                    label="Resample to 30 fps",
                    info="ExMR is trained on 30 fps. Try it for 50 fps or more; also faster then.",
                )
                export_fps = gr.Number(
                    value=None,
                    minimum=0,
                    label="Export frame rate (fps, optional)",
                    info="Of the AMASS and BVH files, e.g. 24 or 60. 0: the video's.",
                )
                snap_to_ground = gr.Checkbox(
                    value=False,
                    label="Snap to ground",
                    info="Single flat ground and nothing to stand on: removes vertical drift.",
                )
                f_mm = gr.Number(
                    value=None,
                    label="Focal length (mm, 35 mm equivalent, optional)",
                    info="Phones: about 13 (0.5x), 24-26 (1x), 48 (2x), 77 (3x). 0: 53° FOV.",
                )
                with gr.Row():
                    start = gr.Number(
                        value=None, minimum=0, label="Start (s)", info="0: from the beginning"
                    )
                    end = gr.Number(value=None, minimum=0, label="End (s)", info="0: to the end")
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            with gr.Row():
                incam = gr.Video(label="Camera view", height=300, min_width=200)
                world = gr.Video(label="World view", height=300, min_width=200)
            summary = gr.HTML(padding=False)
            files = saved_files("Saved files: results.npz, AMASS npz, BVH")
    section_label("3D", "world view, drag to orbit")
    mesh = gr.Model3D(
        label="Motion",
        show_label=False,
        height=560,
        clear_color=VIEWER_CLEAR,
        elem_classes=["viewer"],
    )
    setup_inputs = [mode, detector, pose_backend, sapiens2_resolution, vo, static_cam]
    for control in setup_inputs:
        control.change(setup_hint, inputs=setup_inputs, outputs=setup, show_progress="hidden")
    run_event = button.click(
        run,
        inputs=[
            video,
            mode,
            static_cam,
            detector,
            pose_backend,
            sapiens2_resolution,
            vo,
            smoothing,
            fps30,
            export_fps,
            snap_to_ground,
            f_mm,
            start,
            end,
        ],
        outputs=[incam, world, mesh, files, summary],
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, [incam, world, mesh, files, summary], run_event)
