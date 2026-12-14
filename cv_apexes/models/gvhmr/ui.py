"""Local side of GVHMR: upload the video, call Modal, save and show the results."""

import json
import re
import time
from pathlib import Path
from typing import Any

import gradio as gr

from cv_apexes import runs
from cv_apexes.models.gvhmr import remote
from cv_apexes.remote import run_remote
from cv_apexes.teasers import Teaser
from cv_apexes.theme import VIEWER_CLEAR, model_header, saved_files, section_label, stats_html

TASK = "video-to-human-motion"
NAME = "GVHMR"
PAPER = "https://arxiv.org/abs/2409.06662"
CODE = "https://github.com/zju3dv/GVHMR"
ACCENT = ("#5B4E8C", "#B3A6E6")  # violet
OUTPUT_FOLDER = "gvhmr"
LEDE = "SMPL-X body motion of the main person in a video, in the camera and on the ground."
TEASER = Teaser("https://zju3dv.github.io/gvhmr/img/teaser_v1.png", crop=(0.15, 0.0, 0.7, 1.0))

# The camera motion choices: upstream's three paths through tools/demo/demo.py. The default is
# upstream's (SimpleVO, its argparse default since 2025-03); the trial ran static and SimpleVO.
CAMERAS = {
    "SimpleVO": "Moving camera, tracked by SIFT features on the CPU (upstream's default).",
    "DPVO": "Moving camera, tracked by the learned DPVO on the GPU; try it if SimpleVO drifts.",
    "Static": "The camera does not move: no tracking, the best world trajectory then.",
}
DEFAULT_CAMERA = "SimpleVO"


def run(
    video_path: str | None, camera: str, f_mm: float | None, verbose: bool
) -> tuple[str, str, str, gr.File, str]:
    """Recover the motion of the main person in the uploaded video and save the results.

    Parameters
    ----------
    video_path
        The uploaded video.
    camera
        A key of ``CAMERAS``.
    f_mm
        Full-frame focal length in mm. Empty or 0: estimated from the image size.
    verbose
        Also save the tracked box and the 2D keypoints drawn over the video.

    Returns
    -------
    tuple[str, str, str, gr.File, str]
        As ``show``.
    """
    if video_path is None:
        raise gr.Error("Upload a video first.")
    f_mm = f_mm or None  # Gradio sends 0 for an empty number box
    if f_mm is not None and f_mm < 0:
        raise gr.Error("Focal length must be positive.")
    path = Path(video_path)
    # demo.py names its folder and last video after the file: keep the name safe for ffmpeg
    name = re.sub(r"[^\w.-]+", "_", path.stem).strip("._") or "video"
    settings: dict[str, Any] = {
        "static_cam": camera == "Static",
        "use_dpvo": camera == "DPVO",
        "f_mm": f_mm,
        "verbose": verbose,
    }
    begin = time.perf_counter()
    result = run_remote(
        remote.app, lambda: remote.predict.remote(path.read_bytes(), name, path.suffix, settings)
    )
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, content in result["files"].items():
        (out_dir / file).write_bytes(content)
    record = {
        "input": path.name,
        "camera": camera,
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
    f_mm, frames, wall = record["options"]["f_mm"], record["frames"], record["wall_s"]
    summary = stats_html(
        [
            (
                "Camera",
                record["camera"],
                "",
                f"f = {f_mm:g} mm" if f_mm else "focal length estimated",
            ),
            (
                "Frames",
                f"{frames:,}",
                "",
                f"{frames / remote.GVHMR_FPS:.1f} s at {remote.GVHMR_FPS} fps",
            ),
            ("GPU time", f"{record['seconds']:.0f}", "s", f"{wall:.0f} s in all, {record['gpu']}"),
        ],
        saved=out_dir,
    )
    downloads = [
        str(p)
        for p in sorted(out_dir.iterdir())
        if p.name.endswith((".pt", ".npz", ".glb", "overlay.mp4"))
    ]
    downloads.append(str(out_dir / f"{name}_3_incam_global_horiz.mp4"))
    return (
        str(out_dir / "1_incam.mp4"),
        str(out_dir / "2_global.mp4"),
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
            gr.Markdown(
                "GVHMR treats every video as 30 fps: other rates play at the wrong speed in the "
                "world view and the 3D motion.",
                elem_classes=["hint"],
            )
            camera = gr.Radio(
                list(CAMERAS),
                value=DEFAULT_CAMERA,
                label="Camera motion",
                info=" ".join(f"{key}: {text}" for key, text in CAMERAS.items()),
            )
            with gr.Accordion("More options", open=False):
                f_mm = gr.Number(
                    value=None,
                    minimum=0,
                    label="Focal length (mm, 35 mm equivalent, optional)",
                    info="Phones: about 13 (0.5x), 24-26 (1x), 48 (2x), 77 (3x). 0: estimated "
                    "from the image size.",
                )
                verbose = gr.Checkbox(
                    value=False,
                    label="Save the tracking overlays",
                    info="The person box and the 2D keypoints drawn over the video; slower.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            with gr.Row():
                incam = gr.Video(label="Camera view", height=300, min_width=200)
                world = gr.Video(label="World view", height=300, min_width=200)
            summary = gr.HTML(padding=False)
            files = saved_files("Saved files: hmr4d_results.pt, smpl_params.npz, GLB, videos")
    section_label("3D", "world view, drag to orbit")
    mesh = gr.Model3D(
        label="Motion",
        show_label=False,
        height=560,
        clear_color=VIEWER_CLEAR,
        elem_classes=["viewer"],
    )
    run_event = button.click(
        run,
        inputs=[video, camera, f_mm, verbose],
        outputs=[incam, world, mesh, files, summary],
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, [incam, world, mesh, files, summary], run_event)
