"""Local side of Face Anything: upload a photo or a video, call Modal, save and show the results."""

import json
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from cv_apexes import runs, view3d
from cv_apexes.models.face_anything import remote
from cv_apexes.remote import run_remote
from cv_apexes.teasers import Teaser
from cv_apexes.theme import model_header, saved_files, section_label, stats_html

TASK = "image-to-4d-face"
NAME = "Face Anything"
PAPER = "https://arxiv.org/abs/2604.19702"
CODE = "https://github.com/kocasariumut/FaceAnything"
ACCENT = ("#8C6D1F", "#E3C46B")  # ochre
OUTPUT_FOLDER = "face_anything"
LEDE = (
    "Depth, normals and canonical coordinates of a face, consistent over time, from one "
    "photo or a video."
)
TEASER = Teaser(
    "https://raw.githubusercontent.com/kocasariumut/FaceAnything/HEAD/assets/teaser.gif",
    crop=(0.0, 0.5, 1.0, 1.0),
)

# Every default is upstream's run_inference.py's, which the trial ran: all outputs, the
# background removed, 504 px all at once
OUTPUT_INFO = {
    "pointcloud": "orbit video of the colored points",
    "depth": "depth, as an orbit video and per-frame maps",
    "normals": "normals, the same",
    "canonical": "canonical coordinates, the same; needed for tracks",
    "tracks": "points of the first frame followed through the sequence",
    "grandtour": "one video morphing through the above",
    "ply": "per-frame point clouds (ply.zip)",
    "raw": "depth, cameras, canonical and confidence (raw_predictions.npz)",
}
# The video shown first, in this order of preference
SHOWN_VIDEOS = ("grand_tour.mp4", "pointcloud.mp4", "depth.mp4", "normals.mp4")


def run(
    media_path: str | None,
    outputs: list[str],
    background: bool,
    process_res: float,
    process_mode: str,
    max_frames: float | None,
    stride: float,
    use_predicted_poses: bool,
    conf_percentile: float,
    fps: float,
    orbit: str,
    orbit_amplitude: float,
    orbit_frames: float,
    render_size: float,
    point_size: float,
    supersample: float,
    max_render_points: float,
    grand_frames: float,
    n_tracks: float,
    track_k: float,
    track_threshold: float,
) -> tuple[str | None, gr.File, str, dict[str, Any] | None]:
    """Reconstruct the face in the uploaded photo or video and save the results.

    Parameters
    ----------
    media_path
        The uploaded photo or video.
    outputs
        Which of ``remote.ALL_OUTPUTS`` to write.
    background
        Remove the background with Robust Video Matting first.
    process_res, process_mode, max_frames, stride, use_predicted_poses, conf_percentile, fps,
    orbit, orbit_amplitude, orbit_frames, render_size, point_size, supersample,
    max_render_points, grand_frames, n_tracks, track_k, track_threshold
        run_inference.py's options of the same names; ``max_frames`` empty or 0 keeps every
        frame.

    Returns
    -------
    tuple
        As ``show``.
    """
    if media_path is None:
        raise gr.Error("Upload a photo or a video first.")
    if not outputs:
        raise gr.Error("Choose at least one output.")
    if "tracks" in outputs and "canonical" not in outputs:
        outputs = [*outputs, "canonical"]
    path = Path(media_path)
    settings: dict[str, Any] = {
        "outputs": outputs,
        "background": background,
        "process_res": process_res,
        "process_mode": process_mode,
        "max_frames": max_frames or None,
        "stride": stride,
        "use_predicted_poses": use_predicted_poses,
        "conf_percentile": conf_percentile,
        "fps": fps,
        "orbit": orbit,
        "orbit_amplitude": orbit_amplitude,
        "orbit_frames": orbit_frames,
        "render_size": render_size,
        "point_size": point_size,
        "supersample": supersample,
        "max_render_points": max_render_points,
        "grand_frames": grand_frames,
        "n_tracks": n_tracks,
        "track_k": track_k,
        "track_threshold": track_threshold,
    }
    begin = time.perf_counter()
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(path.read_bytes(), path.suffix.lower(), settings),
    )
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, content in result["files"].items():
        (out_dir / file).write_bytes(content)
    viewer = result["viewer"]
    frames = [int(n) for n in np.asarray(viewer["frames"])]
    view3d.points_value(out_dir / "points.bin", viewer, frames=frames, fps=fps)
    # what the 3D view needs besides points.bin, for a loaded run
    view = {
        "frames": frames,
        "fps": fps,
        "fov": round(float(viewer["fov_y"]), 3),
        "target": [round(float(x), 4) for x in np.asarray(viewer["target"])],
    }
    (out_dir / "viewer.json").write_text(json.dumps(view))
    record = {"input": path.name, "options": settings, "wall_s": wall, **result["stats"]}
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir)


def show(out_dir: Path) -> tuple[str | None, gr.File, str, dict[str, Any] | None]:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Returns
    -------
    tuple
        The first video to show, the downloadable files, an HTML summary and the 3D view's value
        (``None`` for runs saved before ``viewer.json`` was kept).
    """
    record = runs.read_record(out_dir)
    view = None
    frames: list[int] = []
    if (out_dir / "viewer.json").exists():
        saved = json.loads((out_dir / "viewer.json").read_text())
        frames = saved["frames"]
        view = view3d.saved_points_value(out_dir / "points.bin", frames, saved["fps"])
        view |= {"fov": saved["fov"], "target": saved["target"]}
    wall, process_res = record["wall_s"], int(record["options"]["process_res"])
    items = [("Frames", f"{record['frames']:,}", "", f"processed at {process_res} px")]
    if frames:
        items.append(("Points", f"{sum(frames):,}", "", "in the 3D view, all frames"))
    items.append(
        ("GPU time", f"{record['seconds']:.0f}", "s", f"{wall:.0f} s in all, {record['gpu']}")
    )
    summary = stats_html(items, saved=out_dir)
    shown = next((out_dir / f for f in SHOWN_VIDEOS if (out_dir / f).exists()), None)
    # upstream's files, not the 3D view's
    downloads = [
        str(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name not in ("run.json", "points.bin", "viewer.json")
    ]
    return (
        str(shown) if shown else None,
        gr.File(downloads, visible=True),
        summary,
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
        "CC BY-NC 4.0, non-commercial",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            media = gr.File(
                label="Photo or video",
                file_types=[*remote_types()],
                height=130,
            )
            outputs = gr.CheckboxGroup(
                remote.ALL_OUTPUTS,
                value=list(remote.ALL_OUTPUTS),
                label="Outputs",
                info="; ".join(f"{key}: {text}" for key, text in OUTPUT_INFO.items()) + ".",
            )
            background = gr.Checkbox(
                value=True,
                label="Remove the background",
                info="With Robust Video Matting. Off: the whole frame is reconstructed.",
            )
            with gr.Row():
                process_res = gr.Number(
                    value=504,
                    precision=0,
                    minimum=112,
                    label="Processing resolution (px)",
                    info="Higher: more detail, more memory.",
                )
                max_frames = gr.Number(
                    value=None,
                    precision=0,
                    minimum=0,
                    label="Max frames",
                    info="Of a video. 0: all.",
                )
            with gr.Accordion("More options", open=False):
                process_mode = gr.Radio(
                    ["all-at-once", "one-by-one"],
                    value="all-at-once",
                    label="Processing mode",
                    info="one-by-one: one frame at a time, less memory and higher resolutions, "
                    "less consistent over time.",
                )
                stride = gr.Number(
                    value=1, precision=0, minimum=1, label="Frame stride", info="Every n-th frame."
                )
                use_predicted_poses = gr.Checkbox(
                    value=False,
                    label="Use predicted camera poses",
                    info="All frames in one world frame instead of each in its own camera.",
                )
                conf_percentile = gr.Slider(
                    0,
                    99,
                    value=0,
                    step=1,
                    label="Drop the least confident pixels (percentile)",
                )
                with gr.Row():
                    fps = gr.Number(value=10, precision=0, minimum=1, label="Video fps")
                    render_size = gr.Number(
                        value=1024, precision=0, minimum=64, label="Render height (px)"
                    )
                orbit = gr.Radio(
                    ["sway", "turntable", "none"], value="sway", label="Camera path of the videos"
                )
                with gr.Row():
                    orbit_amplitude = gr.Number(value=80, label="Sway amplitude (°)")
                    orbit_frames = gr.Number(
                        value=80, precision=0, minimum=1, label="Orbit frames (one photo)"
                    )
                with gr.Row():
                    point_size = gr.Number(
                        value=0, minimum=0, label="Video point size", info="0: automatic."
                    )
                    supersample = gr.Number(value=2, precision=0, minimum=1, label="Supersample")
                with gr.Row():
                    max_render_points = gr.Number(
                        value=250000, precision=0, minimum=1000, label="Max points per video frame"
                    )
                    grand_frames = gr.Number(
                        value=160, precision=0, minimum=2, label="Grand tour frames"
                    )
                with gr.Row():
                    n_tracks = gr.Number(value=100, precision=0, minimum=1, label="Tracks")
                    track_k = gr.Number(value=25, precision=0, minimum=1, label="Track neighbors")
                    track_threshold = gr.Number(value=0.01, minimum=0, label="Track threshold")
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            video = gr.Video(label="Result", height=420, interactive=False)
            summary = gr.HTML(padding=False)
            files = saved_files()
    section_label("3D", "every frame's points, drag to rotate, scroll to zoom")
    view = view3d.viewer()
    run_event = button.click(
        run,
        inputs=[
            media,
            outputs,
            background,
            process_res,
            process_mode,
            max_frames,
            stride,
            use_predicted_poses,
            conf_percentile,
            fps,
            orbit,
            orbit_amplitude,
            orbit_frames,
            render_size,
            point_size,
            supersample,
            max_render_points,
            grand_frames,
            n_tracks,
            track_k,
            track_threshold,
        ],
        outputs=[video, files, summary, view],
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, [video, files, summary, view], run_event)


def remote_types() -> list[str]:
    """File extensions run_inference.py accepts: photos and videos."""
    return [".png", ".jpg", ".jpeg", ".bmp", ".webp", ".mp4", ".mov", ".avi", ".mkv", ".webm"]
