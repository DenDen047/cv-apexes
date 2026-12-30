"""Local side of WorldMirror 3: upload photos or a video, call Modal, save and show the scene."""

import io
import json
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from cv_apexes import runs, view3d
from cv_apexes.models.worldmirror_3 import remote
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

TASK = "images-to-point-cloud"
NAME = "WorldMirror 3"
PAPER = "https://arxiv.org/abs/2612.30758"
CODE = "https://github.com/Wang-pengfei/WorldMirror-3"
ACCENT = ("#1F6F8B", "#7CC4DE")  # lake blue
OUTPUT_FOLDER = "worldmirror_3"
LEDE = (
    "Cameras, depth and one colored point cloud of a scene, from up to 400 unordered photos or a "
    "video, without any camera data."
)
TEASER = Teaser(f"{CODE}/raw/{remote.REVISION}/assets/worldmirror3/wm3-residence.webp")

FORMAT_INFO = {
    "frames": "image, depth and confidence of each frame (about 4 MB each)",
    "ply": "the point cloud",
    "svg": "the camera path from above",
    "colmap": "cameras, images and points for 3DGS training",
    "npz": "all frames in one file",
    "glb": "the point cloud as GLB",
    "depth_vis": "colored depth images",
    "video": "input and depth side by side",
}
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 30%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 75%, transparent)",
    "color-mix(in srgb, var(--accent) 50%, transparent)",
]


def is_video(path: Path) -> bool:
    """Whether upstream samples frames from this file."""
    return path.suffix.lower() in remote.VIDEO_SUFFIXES


def preview(files: list[str] | None) -> tuple[gr.Gallery, gr.Video]:
    """Show the uploaded photos, or the video."""
    paths = sorted((Path(f) for f in files or []), key=lambda p: p.name)
    videos = [p for p in paths if is_video(p) and p.suffix.lower() != ".gif"]
    photos = [p for p in paths if p not in videos]
    return (
        gr.Gallery([(str(p), p.name) for p in photos], visible=bool(photos)),
        gr.Video(str(videos[0]) if videos else None, visible=bool(videos)),
    )


def model_size(size: tuple[int, int], target: int) -> tuple[int, int]:
    """Width and height the model gets for a photo, as upstream resizes it."""
    scale = target / max(size)
    width, height = (
        max(round(x * scale / remote.PATCH) * remote.PATCH, remote.PATCH) for x in size
    )
    return width, height


def read_photos(
    paths: list[Path], target_size: int, pad: bool
) -> tuple[dict[str, bytes], list[tuple[float, float, float, float]] | None]:
    """Read the photos upright and check that upstream can stack them.

    Upstream ignores the EXIF orientation and needs one shape for all photos. A photo that is
    already upright is sent as it is, unless it is padded.

    Parameters
    ----------
    paths
        The photos, in the order of their names.
    target_size
        Upstream's ``target_size``.
    pad
        Pad every photo to a square with black.

    Returns
    -------
    tuple
        The photos by name, and when they are padded, where each one lies in its square (left,
        top, right and bottom as fractions), so that the padding can be left out of the cloud.
    """
    boxes: list[tuple[float, float, float, float]] = []
    photos: dict[str, bytes] = {}
    shapes: dict[tuple[int, int], str] = {}
    target = 0
    for path in paths:
        content = path.read_bytes()
        with Image.open(io.BytesIO(content)) as image:
            upright = image.getexif().get(0x0112, 1) == 1
            size = image.size
            if pad or not upright:
                fixed = ImageOps.exif_transpose(image).convert("RGBA")
                # on white, as upstream does with transparent pictures
                white = Image.new("RGBA", fixed.size, "white")
                fixed = Image.alpha_composite(white, fixed).convert("RGB")
                if pad:
                    side = max(fixed.size)
                    x, y = ((1 - length / side) / 2 for length in fixed.size)
                    boxes.append((x, y, 1 - x, 1 - y))
                    fixed = ImageOps.pad(fixed, (side, side), color=(0, 0, 0))
                size = fixed.size
                buffer = io.BytesIO()
                fixed.save(buffer, "PNG" if path.suffix.lower() == ".png" else "JPEG", quality=95)
                content = buffer.getvalue()
        if not target:  # upstream takes the first photo's size when it is smaller
            target = max(
                min(max(size), target_size) // remote.PATCH * remote.PATCH, 2 * remote.PATCH
            )
        shapes.setdefault(model_size(size, target), path.name)
        photos[path.name] = content
    if len(shapes) > 1:
        (_, one), (_, other) = list(shapes.items())[:2]
        raise gr.Error(
            f"The photos have different aspect ratios (such as {one} and {other}). Tick "
            "“Pad to squares”, or crop them to one shape."
        )
    return photos, boxes or None


def run(
    files: list[str] | None,
    pad: bool,
    fps: float | None,
    max_frames: float | None,
    sky_filter: bool,
    target_size: float,
    align: bool,
    chunk_size: float | None,
    overlap: float | None,
    edge_threshold: float | None,
    visibility_filter: bool,
    visibility_conflict_ratio: float | None,
    voxel_size: float | None,
    max_points: float | None,
    formats: list[str],
) -> tuple:
    """Reconstruct the scene and save the results.

    Parameters
    ----------
    files
        The uploaded photos, or one video.
    pad
        Pad the photos to squares, for photos of different shapes.
    fps, max_frames, sky_filter, target_size, align, chunk_size, overlap, edge_threshold,
    visibility_filter, visibility_conflict_ratio, voxel_size, max_points
        Upstream's options of the same names.
    formats
        Which of ``remote.FORMATS`` to save.

    Returns
    -------
    tuple
        As ``show``.
    """
    paths = sorted((Path(f) for f in files or []), key=lambda p: p.name)
    if not paths:
        raise gr.Error("Upload photos of one scene, or a video.")
    video = is_video(paths[0])
    if len(paths) > 1 and any(is_video(p) for p in paths):
        raise gr.Error("Upload either photos or a single video.")
    if len({p.name for p in paths}) != len(paths):
        raise gr.Error("Two photos have the same file name; rename one.")
    # Gradio sends 0 for an empty number box; 0 means "off" for the edge threshold and the voxels
    defaults = remote.DEFAULTS
    settings: dict[str, Any] = {
        "target_size": int(target_size),
        "fps": float(fps or defaults["fps"]),
        "max_frames": int(max_frames or defaults["max_frames"]),
        "align": align,
        "chunk_size": int(chunk_size or defaults["chunk_size"]),
        "overlap": int(overlap or defaults["overlap"]),
        "sky_filter": sky_filter,
        "edge_threshold": float(edge_threshold or 0),
        "visibility_filter": visibility_filter,
        "visibility_conflict_ratio": float(
            visibility_conflict_ratio or defaults["visibility_conflict_ratio"]
        ),
        "voxel_size": float(voxel_size or 0),
        "max_points": int(max_points or defaults["max_points"]),
        "export_format": formats,
    }
    if settings["overlap"] >= settings["chunk_size"]:
        raise gr.Error("The overlap must be smaller than the chunk size.")
    boxes = None
    if video:
        content = {paths[0].name: paths[0].read_bytes()}
    else:
        if len(paths) > settings["max_frames"]:
            gr.Warning(f"Only the first {settings['max_frames']} of {len(paths)} photos are used.")
            paths = paths[: settings["max_frames"]]
        content, boxes = read_photos(paths, settings["target_size"], pad)
    begin = time.perf_counter()
    result = run_remote(remote.app, lambda: remote.predict.remote(content, settings, boxes))
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, data in result["files"].items():
        (out_dir / file).write_bytes(data)
    (out_dir / "previews").mkdir()
    for index, data in enumerate(result["previews"]):
        (out_dir / "previews" / f"{index:04d}.jpg").write_bytes(data)
    viewer = result["viewer"]
    view3d.points_value(out_dir / "points.bin", viewer)
    # what the 3D view needs besides points.bin, for a loaded run
    view = {
        "fov": round(float(viewer["fov_y"]), 3),
        "target": [round(float(x), 4) for x in viewer["target"]],
        "cameras": [float(f"{x:.5g}") for x in np.asarray(viewer["cameras"]).ravel()],
    }
    (out_dir / "viewer.json").write_text(json.dumps(view))
    record = {
        "input": paths[0].name if video or len(paths) == 1 else f"{len(paths)} photos",
        "options": {**settings, "pad": pad and not video},
        "photos": [] if video else [p.name for p in paths],
        "wall_s": wall,
        **result["stats"],
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir)


def show(out_dir: Path) -> tuple:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Returns
    -------
    tuple
        The frames next to their depth, the HTML summary, the saved files and the 3D view's value.
    """
    record = runs.read_record(out_dir)
    alignment, times = record["alignment"], record["timings"]
    width, height = record["size"]
    chunks = alignment["num_chunks"]
    loops = alignment.get("num_loop_edges", 0)
    summary = stats_html(
        [
            ("Frames", f"{record['frames']:,}", "", f"processed at {width}×{height}"),
            ("Points", f"{record['points'] / 1e6:.2f}", "M", "scale is not metric"),
            ("Field of view", f"{record['fov_x']:.0f}", "°", "horizontal, first frame"),
            (
                "Chunks",
                str(chunks),
                "",
                f"aligned, {loops} loop closures" if chunks > 1 else "all frames at once",
            ),
            ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
        ]
    )
    summary += timing_html(
        [
            ("Start-up and transfer", max(record["wall_s"] - sum(times.values()), 0.0)),
            ("Model load", times["load"]),
            ("Inference", times["inference"]),
            ("Point cloud and files", times["cloud"]),
            ("3D view and previews", times["packing"]),
        ],
        TIMING_COLORS,
    ) + saved_html(out_dir)
    names = record["photos"] or [f"Frame {i + 1}" for i in range(record["frames"])]
    pairs = [(str(p), n) for p, n in zip(sorted((out_dir / "previews").iterdir()), names)]
    downloads = [
        str(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name not in ("run.json", "points.bin", "viewer.json")
    ]
    view = view3d.saved_points_value(out_dir / "points.bin")
    view |= json.loads((out_dir / "viewer.json").read_text())
    return gr.Gallery(pairs, selected_index=0), summary, gr.File(downloads, visible=True), view


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(TASK, NAME, LEDE, PAPER, CODE, "Apache 2.0 (code); none stated for the weights")
    defaults = remote.DEFAULTS
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            files = gr.File(
                label="Photos of one scene (1 to 400), or one video",
                file_count="multiple",
                file_types=sorted(remote.IMAGE_SUFFIXES | remote.VIDEO_SUFFIXES),
                height=200,
            )
            gr.Markdown(
                "Photos can be in any order but should overlap; the first by name sets the "
                "starting viewpoint. Scenes with a real background work best.",
                elem_classes=["hint"],
            )
            photos = gr.Gallery(
                label="Photos", columns=4, height=150, visible=False, interactive=False
            )
            clip = gr.Video(label="Video", height=200, visible=False, interactive=False)
            with gr.Row():
                fps = gr.Number(
                    value=defaults["fps"],
                    minimum=0,
                    maximum=120,
                    label="Frames per second",
                    info="Taken from a video, up to 200 s.",
                )
                max_frames = gr.Number(
                    value=defaults["max_frames"],
                    precision=0,
                    minimum=0,
                    maximum=remote.MAX_VIEWS,
                    label="Max frames",
                    info="The first ones are used.",
                )
            sky_filter = gr.Checkbox(
                value=defaults["sky_filter"],
                label="Remove the sky",
                info="From the point cloud, with a sky segmentation model.",
            )
            pad = gr.Checkbox(
                value=False,
                label="Pad to squares",
                info="For photos of different aspect ratios, which the model cannot mix: adds "
                "black borders, which stay out of the point cloud.",
            )
            with gr.Accordion("More options", open=False):
                target_size = gr.Slider(
                    32,
                    768,
                    value=defaults["target_size"],
                    step=remote.PATCH,
                    label="Processing size (px)",
                    info="Longest side; smaller photos are not enlarged.",
                )
                align = gr.Checkbox(
                    value=defaults["align"],
                    label="Split long inputs into chunks",
                    info="Overlapping chunks are aligned and loops closed. Off: all frames at "
                    "once, which needs more GPU memory.",
                )
                with gr.Row():
                    chunk_size = gr.Number(
                        value=defaults["chunk_size"],
                        precision=0,
                        minimum=0,
                        maximum=remote.MAX_CHUNK,
                        label="Chunk size (frames)",
                    )
                    overlap = gr.Number(
                        value=defaults["overlap"], precision=0, minimum=0, label="Overlap (frames)"
                    )
                visibility_filter = gr.Checkbox(
                    value=defaults["visibility_filter"],
                    label="Remove points that other views see through",
                )
                with gr.Row():
                    visibility_conflict_ratio = gr.Number(
                        value=defaults["visibility_conflict_ratio"],
                        minimum=0,
                        label="Conflict ratio",
                        info="Of the filter above.",
                    )
                    edge_threshold = gr.Number(
                        value=defaults["edge_threshold"],
                        minimum=0,
                        label="Depth edge threshold",
                        info="Drops points at depth jumps. 0: off.",
                    )
                with gr.Row():
                    voxel_size = gr.Number(
                        value=defaults["voxel_size"],
                        minimum=0,
                        label="Voxel size",
                        info="Merges points this close. 0: off.",
                    )
                    max_points = gr.Number(
                        value=defaults["max_points"], precision=0, minimum=0, label="Max points"
                    )
                formats = gr.CheckboxGroup(
                    list(remote.FORMATS),
                    value=list(remote.DEFAULT_FORMATS),
                    label="Files to save",
                    info="; ".join(f"{key}: {text}" for key, text in FORMAT_INFO.items())
                    + ". The cameras are always saved.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            pairs = gr.Gallery(
                label="Input and depth (red: near, blue: far, scaled per frame)",
                columns=3,
                height=420,
                object_fit="contain",
                interactive=False,
            )
            summary = gr.HTML(padding=False)
            saved = saved_files()
    view3d.head()
    view = view3d.viewer()

    files.change(preview, inputs=files, outputs=[photos, clip], show_progress="hidden")
    outputs = [pairs, summary, saved, view]
    run_event = button.click(
        run,
        inputs=[
            files,
            pad,
            fps,
            max_frames,
            sky_filter,
            target_size,
            align,
            chunk_size,
            overlap,
            edge_threshold,
            visibility_filter,
            visibility_conflict_ratio,
            voxel_size,
            max_points,
            formats,
        ],
        outputs=outputs,
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, outputs, run_event)
