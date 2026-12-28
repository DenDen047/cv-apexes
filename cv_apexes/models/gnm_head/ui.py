"""Local side of GNM Head: upload a photo or a video, call Modal, save the head, show it in 3D."""

import json
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from cv_apexes import runs, view3d
from cv_apexes.animated_glb import animated_glb
from cv_apexes.models.gnm_head import remote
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

TASK = "image-to-head-mesh"
NAME = "GNM Head"
PAPER = "https://arxiv.org/abs/2607.23687"
CODE = "https://github.com/google/GNM"
ACCENT = ("#2F7A2A", "#86DB7C")  # leaf green, the color of the landmarks in upstream's figure
OUTPUT_FOLDER = "gnm_head"
LEDE = "A 3D head mesh with eyes, teeth and tongue that follows the face in a photo or a video."
# Landmarks and fitted head of the first example in upstream's figure
TEASER = Teaser(
    "https://raw.githubusercontent.com/google/GNM/HEAD/gnm/prediction/assets/teaser.png",
    crop=(0.2645, 0.0675, 0.7355, 0.506),
)

LANDMARK_MODELS = dict(zip(("Large", "Small"), remote.LANDMARK_PRESETS, strict=True))
SKIN = (0.62, 0.56, 0.52, 1.0)  # the GLB's one color
DOWNLOADS = ("head.glb", "gnm.npz", "openxr.csv", "overlay.jpg", "overlay.mp4")
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 45%, transparent)",
    "color-mix(in srgb, var(--accent) 70%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 25%, transparent)",
]


def _framing(vertices: np.ndarray) -> dict[str, Any]:
    """Aim the 3D view from the camera's position so that the whole motion fits, however small."""
    points = vertices.reshape(-1, 3)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    cosines = points @ center / (np.linalg.norm(points, axis=1) * np.linalg.norm(center))
    widest = np.degrees(np.arccos(cosines.min()))
    return {"center": center.tolist(), "view_fov": float(min(2.1 * widest, 120.0))}


def run(
    media_path: str | None,
    max_frames: float | None,
    landmark_model: str,
    fov: float | None,
    steps: float | None,
    fps: float | None,
) -> tuple:
    """Fit the head in the uploaded photo or video and save the results.

    Parameters
    ----------
    media_path
        The photo or the video.
    max_frames
        How many frames of a video to use, from its start; empty or 0 for all.
    landmark_model
        A key of ``LANDMARK_MODELS``.
    fov
        Field of view along the longer side in degrees that the fit starts from; empty or 0 for
        upstream's guess.
    steps
        Optimization steps of each fitting stage; empty or 0 for upstream's 2,000.
    fps
        Frame rate of the results; empty or 0 for the video's own.

    Returns
    -------
    tuple
        As ``show``.
    """
    if media_path is None:
        raise gr.Error("Upload a photo or a video first.")
    path = Path(media_path)
    if path.suffix.lower() not in remote.IMAGE_TYPES + remote.VIDEO_TYPES:
        raise gr.Error(f"{path.suffix or 'This file type'} is not supported.")
    if fov and not 0 < fov < 180:
        raise gr.Error("The field of view must be between 0 and 180 degrees.")
    # Gradio sends 0 for an empty number box; 0 means "not set" for these
    settings: dict[str, Any] = {
        "max_frames": int(max_frames or 0) or None,
        "landmark_preset": LANDMARK_MODELS[landmark_model],
        "fov": fov or None,
        "steps": int(steps or remote.DEFAULT_STEPS),
        "fps": fps or None,
    }
    begin = time.perf_counter()
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(path.read_bytes(), path.suffix.lower(), settings),
    )
    wall = time.perf_counter() - begin
    if not result["files"]:
        raise gr.Error("No landmarks were found. Crop closer to the face and try again.")

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, content in result["files"].items():
        (out_dir / file).write_bytes(content)
    with np.load(out_dir / "gnm.npz") as arrays:
        faces, colors = arrays["faces"], arrays["colors"]
        vertices = arrays["vertices"] * np.array([1, -1, -1], np.float32)  # y up, for glTF
    stats = result["stats"]
    (out_dir / "head.glb").write_bytes(
        animated_glb(vertices, faces, stats["fps"] or 1.0, ground=False, color=SKIN)
    )
    view3d.write_moving_mesh(out_dir / "head.bin", vertices, faces, colors)
    record = {
        "input": path.name,
        "options": settings,
        "wall_s": wall,
        **stats,
        "mesh": [*vertices.shape[:2], len(faces)],
        **_framing(vertices),
        "distance_m": float(-np.median(vertices[..., 2])),
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir)


def show(out_dir: Path) -> tuple:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Returns
    -------
    tuple
        The side-by-side picture and video (one of them hidden), the HTML summary, the saved
        files and the 3D view's value.
    """
    record = runs.read_record(out_dir)
    options, times, video = record["options"], record["timings"], record["video"]
    stats = [
        (
            "Landmark error",
            f"{record['landmark_error_px']:.1f}",
            "px",
            f"mean distance to the mesh, in a {record['width']} × {record['height']} image",
        ),
        ("Distance", f"{record['distance_m']:.2f}", "m", "from the camera"),
        (
            "Focal length",
            f"{record['focal_px']:.0f}",
            "px",
            "fitted, starting from "
            + ("the field of view" if options["fov"] else "the longer side"),
        ),
        ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
    ]
    if video:
        frames, tracked = record["frames"], record["tracked"]
        note = f"at {record['fps']:g} fps"
        if tracked < frames:
            note += f", landmarks in {tracked:,}"
        stats.insert(0, ("Frames", f"{frames:,}", "", note))
    summary = stats_html(stats)
    summary += timing_html(
        [
            ("Start-up", max(record["wall_s"] - sum(times.values()), 0.0)),
            ("Model load", times["load"]),
            ("Landmarks and first guess", times["landmarks"]),
            ("Fitting", times["fit"]),
            ("Overlay and files", times["render"]),
        ],
        TIMING_COLORS,
    ) + saved_html(out_dir)
    view = view3d.moving_mesh_value(
        out_dir / "head.bin",
        tuple(record["mesh"]),
        record["fps"],
        record["view_fov"],
        np.array(record["center"]),
        "GNM Head in the camera frame, in meters",
    )
    downloads = [str(out_dir / name) for name in DOWNLOADS if (out_dir / name).exists()]
    return (
        gr.Image(None if video else str(out_dir / "overlay.jpg"), visible=not video),
        gr.Video(str(out_dir / "overlay.mp4") if video else None, visible=video),
        summary,
        gr.File(downloads, visible=True),
        view,
    )


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(TASK, NAME, LEDE, PAPER, CODE, "Apache 2.0")
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            media = gr.File(
                label="Photo or video of one face",
                file_types=[*remote.IMAGE_TYPES, *remote.VIDEO_TYPES],
                height=130,
            )
            gr.Markdown(
                "Only one person is fitted. With several faces in the picture, crop it around "
                "the one you want. A head is fitted even where there is no face, so check the "
                "landmarks in the result.",
                elem_classes=["hint"],
            )
            max_frames = gr.Number(
                value=0,
                minimum=0,
                precision=0,
                label="Frames at most",
                info="Of a video, from its start. 0: all. 100 frames take about 5 minutes.",
            )
            with gr.Accordion("More options", open=False):
                landmark_model = gr.Radio(
                    list(LANDMARK_MODELS),
                    value=next(iter(LANDMARK_MODELS)),
                    label="Landmark model",
                    info="Finds the 729 points on the face that the mesh is fitted to. Large is "
                    "upstream's default; Small is lighter and less accurate.",
                )
                fov = gr.Number(
                    value=0,
                    minimum=0,
                    maximum=179,
                    label="Field of view (degrees, optional)",
                    info="Along the longer side of the image. The fit starts from it and "
                    "refines it. 0: about 53.",
                )
                steps = gr.Number(
                    value=remote.DEFAULT_STEPS,
                    minimum=0,
                    precision=0,
                    label="Fitting steps",
                    info="For a video, once for the shape of the head and again for every 64 "
                    "frames. Fewer is faster.",
                )
                fps = gr.Number(
                    value=0,
                    minimum=0,
                    label="Frame rate of the results (fps, optional)",
                    info="Playback only. 0: the same as the video.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            title = "Input, landmarks and mesh"
            picture = gr.Image(label=title, height=420, interactive=False)
            video = gr.Video(label=title, height=420, interactive=False, visible=False)
            summary = gr.HTML(padding=False)
            files = saved_files("Saved files: head.glb, gnm.npz (parameters), openxr.csv, overlay")
    section_label("3D", "from the camera's viewpoint; drag to rotate, scroll to zoom")
    view = view3d.viewer()
    outputs = [picture, video, summary, files, view]
    run_event = button.click(
        run, inputs=[media, max_frames, landmark_model, fov, steps, fps], outputs=outputs
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, outputs, run_event)
