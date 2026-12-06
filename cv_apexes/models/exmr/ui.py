"""Local side of ExMR: upload the video, call Modal, save and show the results."""

import re
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np

from cv_apexes.config import load_config
from cv_apexes.models.exmr import remote
from cv_apexes.remote import run_remote

TASK = "Human motion"
NAME = "ExMR"
PAPER = "https://arxiv.org/abs/2610.26213"
CODE = "https://github.com/twehrbein/ExMR"


def run(
    video_path: str | None,
    mode: str,
    static_cam: bool,
    snap_to_ground: bool,
    f_mm: float | None,
    start: float | None,
    end: float | None,
) -> tuple[str, str, str, list[str], str]:
    """Reconstruct the motion in the uploaded video and save the results."""
    if video_path is None:
        raise gr.Error("Upload a video first.")
    # Gradio sends 0 for an empty number box; 0 means "not set" for all three
    f_mm, start, end = f_mm or None, start or None, end or None
    if start is not None and end is not None and end <= start:
        raise gr.Error("End must be after start.")
    path = Path(video_path)
    # the outputs are named after the video, so keep the name safe for file systems and ffmpeg
    name = re.sub(r"[^\w.-]+", "_", path.stem).strip("._") or "video"
    files = run_remote(
        remote.app,
        lambda: remote.predict.remote(
            path.read_bytes(),
            name,
            path.suffix,
            mode,
            static_cam,
            snap_to_ground,
            f_mm,
            start,
            end,
        ),
    )

    out_dir = load_config().paths.output_dir / "exmr" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    for file, content in files.items():
        (out_dir / file).write_bytes(content)

    with np.load(out_dir / "results.npz") as results:
        frames, fps = len(results["smplx_global_transl"]), float(results["fps"])
    summary = f"{frames} frames at {fps:.2f} fps ({frames / fps:.1f} s)  \nSaved to `{out_dir}`"
    downloads = [
        str(out_dir / file) for file in ("results.npz", f"{name}_amass.npz", f"{name}.bvh")
    ]
    return (
        str(out_dir / f"{name}_incam.mp4"),
        str(out_dir / f"{name}_global.mp4"),
        str(out_dir / f"{name}_global.glb"),
        downloads,
        summary,
    )


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    gr.Markdown(
        f"SMPL-X body, hand and foot motion of the main person in a video. [Paper]({PAPER}) · "
        f"[Code]({CODE}) · Code and weights are for non-commercial research only."
    )
    with gr.Row():
        with gr.Column():
            video = gr.Video(sources=["upload"], label="Video")
            mode = gr.Radio(
                list(remote.MODES),
                value="balanced",
                label="Mode",
                info="fast: RTMW keypoints. balanced: Sapiens2 keypoints, better feet.",
            )
            static_cam = gr.Checkbox(
                value=False,
                label="Static camera",
                info="Check if the camera does not move: gives the best world trajectory.",
            )
            snap_to_ground = gr.Checkbox(
                value=False,
                label="Snap to ground",
                info="Single flat ground and nothing to stand on: removes vertical drift.",
            )
            f_mm = gr.Number(
                value=None,
                label="Focal length (mm, 35 mm equivalent, optional)",
                info="Phones: about 13 (0.5x), 24-26 (1x), 48 (2x), 77 (3x). Empty: 53° FOV.",
            )
            with gr.Row():
                start = gr.Number(
                    value=None, minimum=0, label="Start (s, optional)", info="0: from the beginning"
                )
                end = gr.Number(
                    value=None, minimum=0, label="End (s, optional)", info="0: to the end"
                )
            button = gr.Button("Run", variant="primary")
        with gr.Column():
            incam = gr.Video(label="Camera view")
            world = gr.Video(label="World view")
            mesh = gr.Model3D(label="World view, 3D (drag to orbit)")
            summary = gr.Markdown()
            files = gr.File(label="results.npz, AMASS npz, BVH", file_count="multiple")
    button.click(
        run,
        inputs=[video, mode, static_cam, snap_to_ground, f_mm, start, end],
        outputs=[incam, world, mesh, files, summary],
    )
