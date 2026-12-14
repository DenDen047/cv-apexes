"""Local side of 4K4World: upload the photos, call Modal, save the files and show the Gaussians."""

import json
import time
from pathlib import Path

import gradio as gr

from cv_apexes import runs, splat_view
from cv_apexes.models.fk4world import remote
from cv_apexes.remote import run_remote
from cv_apexes.teasers import Teaser
from cv_apexes.theme import (
    model_header,
    saved_files,
    saved_html,
    section_label,
    stats_html,
    timing_html,
)

TASK = "images-to-3DGS"
NAME = "4K4World"
PAPER = "https://arxiv.org/abs/2612.01299"
CODE = "https://github.com/weiyixue999/4K4World"
ACCENT = ("#A3243F", "#F0899D")  # crimson
OUTPUT_FOLDER = "fk4world"
LEDE = "3D Gaussians of a scene at 4K from 3 to 9 photos taken from the front, in seconds."
TEASER = Teaser(
    "https://raw.githubusercontent.com/weiyixue999/4K4World/HEAD/support/assets/five-photos-to-3d-preview.gif",
    crop=(0.0, 0.0, 0.84, 1.0),
)
CSS = splat_view.CSS

INPUT_MODES = ("Photos", "Photos and cameras")
POSE_LABELS = {
    "COLMAP, DA3 if it fails": "colmap",
    "DA3": "da3",
    "Pi3X": "pi3x",
}
POSE_NAMES = {"colmap": "COLMAP", "da3": "DA3", "pi3x": "Pi3X", "provided": "scene.json"}
DEPTH_LABELS = {"UniMatch (ReSplat)": "unimatch", "DA3": "da3", "Pi3X": "pi3x"}
FOV_LABELS = {
    "Three bases": "three-base",
    "None": "none",
    "Expand": "expand",
    "Folded": "folded",
}
AUTOMATIC = "Automatic"
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 30%, transparent)",
    "color-mix(in srgb, var(--accent) 55%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 75%, transparent)",
]


def photo_list(files: list[str] | None) -> tuple[gr.Gallery, gr.Dropdown]:
    """Show the uploaded photos and offer them as the base view."""
    paths = [Path(f) for f in files or []]
    names = [p.name for p in paths]
    return (
        gr.Gallery([(str(p), p.name) for p in paths], visible=bool(paths)),
        gr.Dropdown(choices=[AUTOMATIC, *names], value=AUTOMATIC),
    )


def run(
    files: list[str] | None,
    input_mode: str,
    scene_file: str | None,
    pose_label: str,
    config: str,
    depth_label: str,
    iterations: float,
    fov_label: str,
    expand_factor: float | None,
    base: str | None,
    image_mode: str,
    frames: float | None,
    fps: float | None,
    threads: float | None,
    skip_video: bool,
) -> tuple:
    """Reconstruct the scene and save the results.

    Parameters
    ----------
    files
        The uploaded photos.
    input_mode
        A key of ``INPUT_MODES``.
    scene_file
        Upstream's ``scene.json``, for ``"Photos and cameras"``.
    pose_label, depth_label, fov_label
        Keys of ``POSE_LABELS``, ``DEPTH_LABELS`` and ``FOV_LABELS``.
    config
        A key of ``remote.CONFIGS``: the resolution of the Gaussians and the videos.
    iterations
        Error-refinement iterations, 0 to 3.
    expand_factor
        Width and height multiplier of the expanded grid.
    base
        The photo to build from, or ``AUTOMATIC`` for the one in the middle of the path.
    image_mode
        ``resize`` or ``crop``, as upstream's ``--image-mode``.
    frames, fps
        Length and rate of each video.
    threads
        CPU threads for COLMAP and OpenCV.
    skip_video
        Only the Gaussians, without the videos.

    Returns
    -------
    tuple
        As ``show``.
    """
    paths = [Path(f) for f in files or []]
    paths = [p for p in paths if p.suffix.lower() in remote.IMAGE_SUFFIXES]
    if len(paths) < 2:
        raise gr.Error("Upload at least two photos of the same scene (3 to 9; 5 work best).")
    if not 3 <= len(paths) <= 9:
        gr.Warning(f"{len(paths)} photos: 4K4World is made for 3 to 9 (5 work best).")
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        raise gr.Error("Two photos have the same file name; rename one.")
    posed = input_mode == "Photos and cameras"
    scene_json = None
    if posed:
        if scene_file is None:
            raise gr.Error("Upload the scene.json that holds the cameras.")
        scene_json = Path(scene_file).read_bytes()
        try:
            frames_in_scene = set(json.loads(scene_json)["frames"])
        except (ValueError, KeyError, TypeError) as error:
            raise gr.Error("scene.json has no frames; see upstream's README.") from error
        missing = sorted(frames_in_scene - {f"context/{name}" for name in names})
        if missing:
            raise gr.Error(
                f"scene.json names photos that were not uploaded: {', '.join(missing)}. Its "
                "frames name the photos as context/<file name>."
            )
    fov_mode = FOV_LABELS[fov_label]
    chosen_base = None if base in (None, AUTOMATIC) else base
    if chosen_base and fov_mode == "three-base":
        raise gr.Error(
            "Three bases picks its own middle and end views: choose Automatic for the base view, "
            "or another field of view."
        )
    # Gradio sends 0 for an empty number box; 0 means "not set" for these
    settings = {
        "config": config,
        "pose_model": POSE_LABELS[pose_label],
        "depth_model": DEPTH_LABELS[depth_label],
        "iterations": int(iterations),
        "base": chosen_base,
        "fov_mode": fov_mode,
        "expand_factor": expand_factor or remote.DEFAULT_EXPAND_FACTOR,
        "image_mode": image_mode,
        "frames": int(frames or remote.DEFAULT_FRAMES),
        "fps": int(fps or remote.DEFAULT_FPS),
        "threads": int(threads or remote.DEFAULT_THREADS),
        "skip_video": skip_video,
    }
    images = {p.name: p.read_bytes() for p in paths}
    begin = time.perf_counter()
    result = run_remote(remote.app, lambda: remote.predict.remote(images, scene_json, settings))
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, content in result["files"].items():
        (out_dir / file).write_bytes(content)
    # the photos, for showing a loaded run; the cameras and the view's start, for its 3D view
    (out_dir / "input").mkdir()
    for name, content in images.items():
        (out_dir / "input" / name).write_bytes(content)
    if scene_json is not None:
        (out_dir / "input" / "scene.json").write_bytes(scene_json)
    (out_dir / "viewer.json").write_text(json.dumps(result["viewer"]))
    stats = result["stats"]
    record = {
        "input": f"{len(paths)} photos" + (" and cameras" if posed else ""),
        "model": f"{config} · {fov_label}",
        "options": settings,
        "photos": names,
        "result": result["result"],
        "count": stats["count"],
        "gpu": stats["gpu"],
        "peak_memory_gb": stats["peak_memory_gb"],
        "timings_s": stats["timings"],
        "wall_s": wall,
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir)


def show(out_dir: Path) -> tuple:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Returns
    -------
    tuple
        The two videos, the HTML summary, the saved files and the 3D view's value.
    """
    record = runs.read_record(out_dir)
    result = record["result"]
    options = record["options"]
    times = record["timings_s"]
    pose = result.get("pose_model") or options["pose_model"]
    # COLMAP hands over to DA3 when it cannot place every photo
    fallback = pose not in ("provided", options["pose_model"])
    height, width = result.get("image_hw") or (0, 0)
    voxels = result.get("voxels")
    summary = stats_html(
        [
            (
                "Gaussians",
                f"{record['count'] / 1e6:.2f}",
                "M",
                f"{voxels:,} voxels" if voxels else "",
            ),
            ("Cameras", POSE_NAMES.get(pose, pose), "", "COLMAP failed" if fallback else ""),
            ("Base view", result.get("base_image", "?"), "", "the videos start here"),
            ("Video", f"{width}×{height}", "", options["config"]),
            ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
        ],
    )
    cameras = times.get("cameras", 0.0)
    load = times.get("load", 0.0)
    videos = times.get("videos", 0.0)
    total = times.get("total", 0.0)
    summary += timing_html(
        [
            ("Start-up and transfer", max(record["wall_s"] - total, 0.0)),
            ("Cameras", cameras),
            ("Model load", load),
            ("Reconstruction", max(total - cameras - load - videos, 0.0)),
            ("Videos", videos),
        ],
        TIMING_COLORS,
    ) + saved_html(out_dir)
    downloads = [
        str(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name not in ("viewer.json", "run.json")
    ]
    camera = json.loads((out_dir / "viewer.json").read_text())
    view = splat_view.value(
        out_dir / "gaussians.splat",
        camera,
        record["count"],
        "without the view-dependent color of gaussians.ply",
    )
    videos_out = [out_dir / name for name in ("interpolation.mp4", "spiral.mp4")]
    return (
        *(gr.Video(str(p) if p.exists() else None, visible=p.exists()) for p in videos_out),
        summary,
        gr.File(downloads, visible=True),
        view,
    )


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(
        TASK,
        NAME,
        LEDE,
        PAPER,
        CODE,
        "CC BY-NC 4.0",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            files = gr.File(
                label="Photos (3 to 9 of one scene; 5 work best)",
                file_count="multiple",
                file_types=["image"],
            )
            gr.Markdown(
                "Walk sideways around the subject and keep it near the middle: each camera turns "
                "at most 35° from the middle one. Use the photos as taken, or cropped around "
                "their center; 16:9 landscape works best.",
                elem_classes=["hint"],
            )
            photos = gr.Gallery(
                label="Photos", columns=5, height=150, visible=False, interactive=False
            )
            input_mode = gr.Radio(
                list(INPUT_MODES),
                value="Photos",
                label="Cameras",
                info="Photos: estimated from the photos. Photos and cameras: from a scene.json.",
            )
            scene_file = gr.File(
                label="scene.json (OpenCV camera-to-world poses, intrinsics in pixels)",
                file_types=[".json"],
                visible=False,
            )
            pose_label = gr.Radio(
                list(POSE_LABELS),
                value="COLMAP, DA3 if it fails",
                label="Camera estimation",
                info="COLMAP falls back to DA3 when it cannot place every photo.",
            )
            config = gr.Radio(
                list(remote.CONFIGS),
                value="4K",
                label="Resolution",
                info="Of the Gaussians and the videos; 2K skips the 4K stage.",
            )
            with gr.Accordion("More options", open=False):
                depth_label = gr.Radio(
                    list(DEPTH_LABELS), value="UniMatch (ReSplat)", label="Depth model"
                )
                fov_label = gr.Radio(
                    list(FOV_LABELS),
                    value="Three bases",
                    label="Field of view",
                    info="Three bases: builds from the middle and both end photos and merges them "
                    "(3 runs). Expand: a grid twice as wide and tall. Folded: a facet on each "
                    "side. None: the base photo's frustum only.",
                )
                expand_factor = gr.Number(
                    value=remote.DEFAULT_EXPAND_FACTOR,
                    minimum=1,
                    label="Expand factor",
                    info="Width and height of the grid, for Expand.",
                    visible=False,
                )
                iterations = gr.Slider(
                    0,
                    3,
                    value=0,
                    step=1,
                    label="Refinement iterations",
                    info="Corrects the Gaussians from their rendering error. The paper's table "
                    "used 2; about 2 s more each. With three bases, only the middle one.",
                )
                base = gr.Dropdown(
                    [AUTOMATIC],
                    value=AUTOMATIC,
                    label="Base view",
                    info="Automatic: the photo in the middle of the path. Not with three bases.",
                )
                image_mode = gr.Radio(
                    list(remote.IMAGE_MODES),
                    value="resize",
                    label="Image mode",
                    info="resize: keeps the whole photo and its aspect ratio. crop: cuts the "
                    "middle 1.875:1.",
                )
                with gr.Row():
                    frames = gr.Number(
                        value=remote.DEFAULT_FRAMES, minimum=2, precision=0, label="Video frames"
                    )
                    fps = gr.Number(value=remote.DEFAULT_FPS, minimum=1, precision=0, label="fps")
                    threads = gr.Number(
                        value=remote.DEFAULT_THREADS, minimum=1, precision=0, label="CPU threads"
                    )
                skip_video = gr.Checkbox(value=False, label="Skip the videos")
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            with gr.Row():
                interpolation = gr.Video(
                    label="Between the input cameras", height=260, interactive=False, min_width=200
                )
                spiral = gr.Video(
                    label="Spiral around the base view",
                    height=260,
                    interactive=False,
                    min_width=200,
                )
            summary = gr.HTML(padding=False)
            saved = saved_files()
    with gr.Row(elem_classes=["viewer-head"]):
        splat_view.head()
    view = splat_view.viewer()

    files.change(photo_list, inputs=files, outputs=[photos, base], show_progress="hidden")
    input_mode.change(
        lambda mode: (
            gr.File(visible=mode == "Photos and cameras"),
            gr.Radio(visible=mode == "Photos"),
        ),
        inputs=input_mode,
        outputs=[scene_file, pose_label],
        show_progress="hidden",
    )
    fov_label.change(
        lambda label: gr.Number(visible=label == "Expand"),
        inputs=fov_label,
        outputs=expand_factor,
        show_progress="hidden",
    )
    outputs = [interpolation, spiral, summary, saved, view]
    run_event = button.click(
        run,
        inputs=[
            files,
            input_mode,
            scene_file,
            pose_label,
            config,
            depth_label,
            iterations,
            fov_label,
            expand_factor,
            base,
            image_mode,
            frames,
            fps,
            threads,
            skip_video,
        ],
        outputs=outputs,
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, outputs, run_event)
