"""Local side of MoGe-4D: upload a video or photos, call Modal, save and show the scene."""

import io
import json
import shlex
import time
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from cv_apexes import runs, view3d
from cv_apexes.models.moge_4d import remote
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

TASK = "video-to-4d-scene"
NAME = "MoGe-4D"
PAPER = "https://arxiv.org/abs/2611.32198"
CODE = "https://github.com/microsoft/MoGe-4D"
ACCENT = ("#4A5B6E", "#AABBCD")  # slate
OUTPUT_FOLDER = "moge_4d"
LEDE = (
    "Metric 3D points that follow the motion in a video, with cameras and depth; or one point "
    "cloud of a still scene from unordered photos."
)
TEASER = Teaser(
    "https://microsoft.github.io/MoGe-4D/assets/gallery/swing_warp.mp4",
    frame=36,
    crop=(0.28, 0.34, 1.0, 1.0),
)

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MODES = {
    "Auto": "",
    "Moving scene (4D)": "4d",
    "Still scene (3D)": "3d",
}
FORMAT_INFO = {
    "depth": "metric depth of each frame (16-bit logarithmic PNG, for upstream's read_depth)",
    "ply": "the merged point cloud, filtered and whole (3D)",
    "maps": "points, normals, uncertainty and masks of each frame (3D)",
    "tracks": "where every 4th pixel of the source frames is in each frame (4D, npz, large)",
    "views": "each panel of the overview as its own video (4D)",
    "map_video": "normals, uncertainty and masks as videos (4D)",
}
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 35%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 65%, transparent)",
]


def is_video(path: Path) -> bool:
    """Whether the file is a video rather than a photo."""
    return path.suffix.lower() in remote.VIDEO_SUFFIXES


def preview(files: list[str] | None) -> tuple[gr.Gallery, gr.Video]:
    """Show the uploaded photos, or the video."""
    paths = sorted((Path(f) for f in files or []), key=lambda p: p.name)
    videos = [p for p in paths if is_video(p)]
    photos = [p for p in paths if p not in videos]
    return (
        gr.Gallery([(str(p), p.name) for p in photos], visible=bool(photos)),
        gr.Video(str(videos[0]) if videos else None, visible=bool(videos)),
    )


def read_photos(paths: list[Path]) -> tuple[dict[str, bytes], set[tuple[int, int]]]:
    """Read the photos in order, as the JPEG and PNG files upstream accepts.

    Returns
    -------
    tuple
        Numbered file name to content, so that upstream keeps the order, and the photos' upright
        sizes.
    """
    photos: dict[str, bytes] = {}
    sizes: set[tuple[int, int]] = set()
    for index, path in enumerate(paths):
        content, suffix = path.read_bytes(), path.suffix.lower()
        with Image.open(io.BytesIO(content)) as image:
            sizes.add(ImageOps.exif_transpose(image).size)
            if suffix not in (".jpg", ".jpeg", ".png"):
                buffer = io.BytesIO()
                ImageOps.exif_transpose(image).convert("RGB").save(buffer, "PNG")
                content, suffix = buffer.getvalue(), ".png"
        photos[f"{index:04d}{suffix}"] = content
    return photos, sizes


def run(
    files: list[str] | None,
    mode: str,
    max_frames: float | None,
    stride: float | None,
    start: float | None,
    fov_x: float | None,
    render_mode: str,
    confidence: float,
    formats: list[str],
    resize: float | None,
    output_fps: float | None,
    num_tokens_context: float | None,
    num_tokens_query: float | None,
    source: str | None,
    max_support_frames: float | None,
    freeze_background: bool,
    view_mode: str,
    trajectory_length: float | None,
    remove_dynamic: bool,
    voxel_num_samples: float | None,
    input_fps: float | None,
    precision: str,
    pose_graph_robust: bool,
    pose_graph_edge_budget: float | None,
    extra: str | None,
) -> tuple:
    """Reconstruct the scene and save the results.

    Parameters
    ----------
    files
        The uploaded photos, or one video.
    mode
        A key of ``MODES``; Auto is 4D for a video and 3D for photos.
    max_frames, stride, start
        Which frames of a video to use: at most ``max_frames``, every ``stride``-th one from frame
        ``start`` on.
    fov_x
        Horizontal field of view in degrees; 0 or empty lets the model estimate it.
    formats
        Which of ``remote.FORMATS`` to save; those of the other mode are ignored.
    render_mode, confidence, resize, output_fps, num_tokens_context, num_tokens_query, source,
    max_support_frames, freeze_background, view_mode, trajectory_length, remove_dynamic,
    voxel_num_samples, input_fps, precision, pose_graph_robust, pose_graph_edge_budget
        Upstream's options of the same names; 0 or empty is the default.
    extra
        More options for upstream's ``recon4d`` or ``recon3d``, as on its command line.

    Returns
    -------
    tuple
        As ``show``.
    """
    paths = sorted((Path(f) for f in files or []), key=lambda p: p.name)
    if not paths:
        raise gr.Error("Upload a video, or photos of one scene.")
    video = is_video(paths[0])
    if len(paths) > 1 and any(is_video(p) for p in paths):
        raise gr.Error("Upload either photos or a single video.")
    chosen = MODES[mode] or ("4d" if video else "3d")
    try:
        extra_args = shlex.split(extra or "")
    except ValueError as error:
        raise gr.Error(f"The extra options could not be read: {error}") from error
    source = (source or "").replace(" ", "")
    if source not in ("", "support_frames", "all_frames") and not all(
        part.isdecimal() for part in source.split(",")
    ):
        raise gr.Error("Source frames: numbers separated by commas, such as 0,20,40.")
    if source == "all_frames" and chosen == "4d":
        raise gr.Error("all_frames works for still scenes only; name the source frames instead.")
    if fov_x and not 0 < fov_x < 180:
        raise gr.Error("The field of view must be between 0 and 180 degrees.")

    frame_slice = ""
    if video:
        content = {f"video{paths[0].suffix.lower()}": paths[0].read_bytes()}
        # upstream takes the multiples of the stride, so the first one is moved onto it
        every = int(stride or 1)
        first = -(-int(start or 0) // every) * every
        count = int(max_frames or remote.DEFAULTS["max_frames"])
        frame_slice = f"{first}:{first + count * every}:{every}"
    else:
        content, sizes = read_photos(paths)
        if chosen == "4d" and len(sizes) > 1:
            raise gr.Error("A moving scene needs photos of one size; use a still scene instead.")
    defaults = remote.DEFAULTS
    # Gradio sends 0 for an empty number box; 0 means "default" for all but the trajectories
    settings: dict[str, Any] = {
        "mode": chosen,
        "slice": frame_slice,
        "fov_x": float(fov_x) if fov_x else None,
        "render_mode": render_mode,
        "confidence": float(confidence),
        "formats": [
            f
            for f in formats
            if f not in (remote.FORMATS_3D if chosen == "4d" else remote.FORMATS_4D)
        ],
        "resize": int(resize or defaults["resize"]),
        # a few photos would flash by at upstream's 12
        "output_fps": int(output_fps or (12 if video else 3)),
        "num_tokens_context": int(num_tokens_context or defaults["num_tokens_context"]),
        "num_tokens_query": int(num_tokens_query or defaults["num_tokens_query"]),
        "source": source,
        "max_support_frames": int(max_support_frames or defaults["max_support_frames"]),
        "freeze_background": freeze_background,
        "view_mode": view_mode,
        "trajectory_length": int(trajectory_length or 0),
        "remove_dynamic": remove_dynamic,
        "voxel_num_samples": int(voxel_num_samples or defaults["voxel_num_samples"]),
        "input_fps": int(input_fps) if input_fps else None,
        "precision": precision,
        "pose_graph_robust": pose_graph_robust,
        "pose_graph_edge_budget": int(pose_graph_edge_budget) if pose_graph_edge_budget else None,
        "extra": extra_args,
    }
    begin = time.perf_counter()
    result = run_remote(remote.app, lambda: remote.predict.remote(content, settings))
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, data in result["files"].items():
        (out_dir / file).write_bytes(data)
    if result["previews"]:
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
    frames = result["stats"]["frames"]
    if viewer["moving"] and frames > 1:
        view |= {
            "still": int(viewer["still"]),
            "frames": [int(viewer["moving"])] * frames,
            "fps": result["stats"]["fps"] or 3,
        }
    (out_dir / "viewer.json").write_text(json.dumps(view))
    record = {
        "input": paths[0].name if len(paths) == 1 else f"{len(paths)} photos",
        "options": settings,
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
        Upstream's overview video, the frames next to their depth (3D only), the HTML summary, the
        saved files and the 3D view's value.
    """
    record = runs.read_record(out_dir)
    times, options = record["timings"], record["options"]
    width, height = record["size"]
    moving = options["mode"] == "4d"
    sources = len(record["sources"])
    summary = stats_html(
        [
            ("Frames", f"{record['frames']:,}", "", f"processed at {width}×{height}"),
            (
                "Source frames",
                f"{sources:,}",
                "",
                "followed through all frames" if moving else "each at its own time",
            ),
            (
                "Distance",
                f"{record['distance']:.1f}",
                "m",
                "to what moves, or the middle of the first frame"
                if moving
                else "to the middle of the first frame",
            ),
            (
                "Field of view",
                f"{record['fov_x']:.1f}",
                "°",
                "horizontal, " + ("as given" if options["fov_x"] else "estimated, first frame"),
            ),
            ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
        ]
    )
    summary += timing_html(
        [
            ("Start-up and transfer", max(record["wall_s"] - sum(times.values()), 0.0)),
            ("Model load", times["load"]),
            ("Reconstruction and video", times["reconstruction"]),
            ("3D view and files", times["packing"]),
        ],
        TIMING_COLORS,
    ) + saved_html(out_dir)
    names = record["photos"] or [f"Frame {i + 1}" for i in range(record["frames"])]
    previews = sorted((out_dir / "previews").glob("*.jpg"))
    pairs = [(str(p), n) for p, n in zip(previews, names)]
    downloads = [
        str(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name not in ("run.json", "points.bin", "viewer.json")
    ]
    view = view3d.saved_points_value(out_dir / "points.bin")
    view |= json.loads((out_dir / "viewer.json").read_text())
    return (
        str(out_dir / "overview.mp4"),
        gr.Gallery(pairs, selected_index=0 if pairs else None, visible=bool(pairs)),
        summary,
        gr.File(downloads, visible=True),
        view,
    )


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(TASK, NAME, LEDE, PAPER, CODE, "CC BY-NC 4.0, non-commercial (weights)")
    defaults = remote.DEFAULTS
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            files = gr.File(
                label="One video, or photos of one scene",
                file_count="multiple",
                file_types=sorted(PHOTO_SUFFIXES | remote.VIDEO_SUFFIXES),
                height=200,
            )
            gr.Markdown(
                "Works best when the subject stays in the picture and there is a real background. "
                "Photos can be in any order but should overlap.",
                elem_classes=["hint"],
            )
            photos = gr.Gallery(
                label="Photos", columns=4, height=150, visible=False, interactive=False
            )
            clip = gr.Video(label="Video", height=200, visible=False, interactive=False)
            mode = gr.Radio(
                list(MODES),
                value="Auto",
                label="Scene",
                info="Auto: moving for a video, still for photos.",
            )
            with gr.Row():
                max_frames = gr.Number(
                    value=defaults["max_frames"],
                    precision=0,
                    minimum=0,
                    label="Max frames",
                    info="Of a video. More take longer.",
                )
                stride = gr.Number(
                    value=1, precision=0, minimum=0, label="Frame stride", info="Every n-th frame."
                )
                start = gr.Number(
                    value=0, precision=0, minimum=0, label="First frame", info="Counted from 0."
                )
            fov_x = gr.Number(
                value=None,
                minimum=0,
                maximum=179,
                label="Horizontal field of view (°)",
                info="0: estimated. In trials, the estimate put telephoto shots several "
                "times too close.",
            )
            formats = gr.CheckboxGroup(
                list(remote.FORMATS),
                value=list(remote.DEFAULT_FORMATS),
                label="Files to save",
                info="; ".join(f"{key}: {text}" for key, text in FORMAT_INFO.items())
                + ". The overview video and the cameras are always saved.",
            )
            with gr.Accordion("More options", open=False):
                render_mode = gr.Radio(
                    [("Gaussians", "gs"), ("Points", "pcd")],
                    value="gs",
                    label="Look of the overview video",
                    info="Gaussians are smoother, points faster.",
                )
                confidence = gr.Slider(
                    0,
                    1,
                    value=defaults["confidence"],
                    step=0.01,
                    label="Share of points to keep",
                    info="In the video and the PLYs, the most certain first.",
                )
                with gr.Row():
                    resize = gr.Number(
                        value=defaults["resize"],
                        precision=0,
                        minimum=0,
                        label="Processing size (px)",
                        info="Longest side.",
                    )
                    output_fps = gr.Number(
                        value=None,
                        precision=0,
                        minimum=0,
                        label="Overview fps",
                        info="0: 12 for a video, 3 for photos.",
                    )
                with gr.Row():
                    num_tokens_context = gr.Number(
                        value=defaults["num_tokens_context"],
                        precision=0,
                        minimum=0,
                        label="Context tokens",
                        info="Per frame.",
                    )
                    num_tokens_query = gr.Number(
                        value=defaults["num_tokens_query"],
                        precision=0,
                        minimum=0,
                        label="Query tokens",
                        info="Moving scenes: more, finer.",
                    )
                source = gr.Textbox(
                    label="Source frames",
                    placeholder="support_frames",
                    info="Whose pixels are shown, such as 0,20,40. Empty: chosen by visibility for "
                    "a moving scene, all frames for a still one.",
                )
                gr.Markdown("**Moving scenes**", elem_classes=["hint"])
                with gr.Row():
                    max_support_frames = gr.Number(
                        value=defaults["max_support_frames"],
                        precision=0,
                        minimum=0,
                        label="Max source frames",
                        info="When chosen automatically.",
                    )
                    trajectory_length = gr.Number(
                        value=defaults["trajectory_length"],
                        precision=0,
                        minimum=0,
                        label="Trail length (frames)",
                        info="In the video. 0: none.",
                    )
                view_mode = gr.Radio(
                    [("Around the scene", "bird"), ("Follow the camera", "follow")],
                    value="bird",
                    label="Viewpoint of the overview",
                )
                freeze_background = gr.Checkbox(
                    value=False,
                    label="Freeze the background",
                    info="Still pixels keep their position in the video; the 3D view always does.",
                )
                gr.Markdown("**Still scenes**", elem_classes=["hint"])
                remove_dynamic = gr.Checkbox(value=False, label="Remove what moves")
                voxel_num_samples = gr.Number(
                    value=defaults["voxel_num_samples"],
                    precision=0,
                    minimum=0,
                    label="Points of the merged cloud",
                )
                gr.Markdown("**Model and cameras**", elem_classes=["hint"])
                with gr.Row():
                    input_fps = gr.Number(
                        value=None,
                        precision=0,
                        minimum=0,
                        label="Input fps",
                        info="0: the video's own.",
                    )
                    pose_graph_edge_budget = gr.Number(
                        value=None,
                        precision=0,
                        minimum=0,
                        label="Pose graph edges",
                        info="Per frame. 0: 2.",
                    )
                pose_graph_robust = gr.Checkbox(value=False, label="Robust pose graph")
                precision = gr.Radio(["bf16", "fp16", "fp32"], value="bf16", label="Precision")
                extra = gr.Textbox(
                    label="Extra options",
                    placeholder="--azimuth -40 40 --zoom 1.8",
                    info="For upstream's recon4d or recon3d command, such as the camera path.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            overview = gr.Video(label="Overview", height=420, interactive=False)
            pairs = gr.Gallery(
                label="Input and depth (scaled per frame)",
                columns=3,
                height=380,
                object_fit="contain",
                interactive=False,
                visible=False,
            )
            summary = gr.HTML(padding=False)
            saved = saved_files()
    view3d.head()
    view = view3d.viewer()

    files.change(preview, inputs=files, outputs=[photos, clip], show_progress="hidden")
    outputs = [overview, pairs, summary, saved, view]
    run_event = button.click(
        run,
        inputs=[
            files,
            mode,
            max_frames,
            stride,
            start,
            fov_x,
            render_mode,
            confidence,
            formats,
            resize,
            output_fps,
            num_tokens_context,
            num_tokens_query,
            source,
            max_support_frames,
            freeze_background,
            view_mode,
            trajectory_length,
            remove_dynamic,
            voxel_num_samples,
            input_fps,
            precision,
            pose_graph_robust,
            pose_graph_edge_budget,
            extra,
        ],
        outputs=outputs,
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, outputs, run_event)
