"""Local side of MoGe-3: upload, call Modal, save the maps and build the 3D view.

The MoGe-2 page is this page with MoGe-2's checkpoints and without the refinement options.
"""

import json
import math
import re
import time
from functools import partial
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from cv_apexes import runs, view3d
from cv_apexes.models.moge_3 import remote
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

TASK = "image-to-depth"
NAME = "MoGe-3"
PAPER = "https://arxiv.org/abs/2607.17967"
CODE = "https://github.com/microsoft/MoGe"
ACCENT = ("#8A4B1F", "#E3A877")  # burnt orange
OUTPUT_FOLDER = "moge_3"
LEDE = "Metric point map, depth, normals and field of view from one photo, with fine detail."
TEASER = Teaser(
    "https://microsoft.github.io/MoGe-3/static/videos/teaser/moge3video.mp4",
    frame=1280,
    crop=(0.0, 0.17, 1.0, 1.0),
)

# The 3D view: the photo's colors, or gray lit by the predicted normals
LOOKS = ("Photo", "Shaded")
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 35%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 65%, transparent)",
]


def viewer_scene(
    photo: Path, viewer: dict, threshold: float, out_dir: Path, name: str
) -> view3d.Scene:
    """Collect the subsampled point map of a run for the 3D view.

    Parameters
    ----------
    photo
        The photo, for the colors.
    viewer
        ``remote.predict``'s ``viewer``, as saved in ``viewer.npz``.
    threshold
        Upstream's edge threshold: corners of a surface triangle may differ in depth by this
        ratio per pixel of the full map, so the subsampled surface cuts about the same edges.
    out_dir, name
        Where the GLBs go.
    """
    with Image.open(photo) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    step, height, width = int(viewer["step"]), int(viewer["height"]), int(viewer["width"])
    rows, cols = viewer["mask"].shape
    v, u = np.mgrid[0:rows, 0:cols].astype(np.float32) * step
    return view3d.Scene(
        rgb=rgb,
        points=viewer["points"],
        valid=viewer["mask"],
        pixels=(u, v, width, height),
        out_dir=out_dir,
        name=name,
        max_depth_ratio=(1 + threshold) ** step if math.isfinite(threshold) else math.inf,
        # moge-2-vitl predicts no normals; the shaded look then keeps the photo's colors
        normals=viewer.get("normal"),
    )


def run(
    output_folder: str,
    image_path: str | None,
    model_name: str,
    fov_x: float | None,
    resolution_level: float,
    num_tokens: float | None,
    refine_steps: float | None,
    use_fp16: bool,
    resize: float | None,
    threshold: float | None,
    save_glb: bool,
    save_ply: bool,
    per_step: bool,
) -> tuple:
    """Estimate the geometry of one photo and save the results.

    Parameters
    ----------
    output_folder
        The page's folder under the output folder: ``moge_3`` or ``moge_2``.
    image_path
        The uploaded photo.
    model_name
        A key of ``remote.CHECKPOINTS``.
    fov_x
        Horizontal field of view in degrees; 0 or empty lets the model estimate it.
    resolution_level
        0 to 9: how many tokens the network sees.
    num_tokens
        Tokens, overriding the level; 0 or empty follows the level.
    refine_steps
        Sparse refinement steps; 0 is the coarse prediction alone. MoGe-2 has none.
    use_fp16
        Mixed precision.
    resize
        Longer side in pixels of the image and the maps; 0 or empty keeps the photo's size.
    threshold
        Relative depth step that cuts the mesh at edges; 0 or empty keeps every edge.
    save_glb, save_ply
        Also save upstream's full-resolution mesh and point cloud.
    per_step
        Also save the depth after each refinement step.

    Returns
    -------
    tuple
        As ``show``.
    """
    if image_path is None:
        raise gr.Error("Upload a photo first.")
    # Gradio sends 0 for an empty number box; 0 means "not set" for these
    settings = {
        "fov_x": fov_x or None,
        "resize": int(resize) if resize else None,
        "resolution_level": int(resolution_level),
        "num_tokens": int(num_tokens) if num_tokens else None,
        "refine_steps": int(refine_steps or 0),
        "use_fp16": use_fp16,
        "threshold": threshold or math.inf,
        "save_glb": save_glb,
        "save_ply": save_ply,
        "per_step": per_step and bool(refine_steps),
    }
    if settings["fov_x"] is not None and not 0 < settings["fov_x"] < 180:
        raise gr.Error("Field of view must be between 0 and 180 degrees.")
    path = Path(image_path)
    begin = time.perf_counter()
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(path.read_bytes(), path.suffix, model_name, settings),
    )
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(output_folder)
    for file, content in result["files"].items():
        (out_dir / file).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / file).write_bytes(content)
    # the photo and the subsampled point map, for the 3D view of a loaded run
    (out_dir / f"input{path.suffix.lower()}").write_bytes(path.read_bytes())
    viewer = result["viewer"]
    np.savez_compressed(out_dir / "viewer.npz", **viewer)
    stats = result["stats"]
    record = {
        "input": path.name,
        "model": model_name,
        "options": {**settings, "threshold": threshold or None},
        "maps_shape": [viewer["height"], viewer["width"]],
        **{k: v for k, v in stats.items() if k != "timings"},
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
        Depth image, normal image, HTML summary, saved files, the steps gallery and the scene
        for the 3D view (``None`` for runs saved before ``viewer.npz`` was kept).
    """
    record = runs.read_record(out_dir)
    name = re.sub(r"[^\w.-]+", "_", Path(record["input"]).stem).strip("._") or "input"
    photo = next(out_dir.glob("input.*"), None)
    scene = None
    if photo is not None and (out_dir / "viewer.npz").exists():
        with np.load(out_dir / "viewer.npz") as saved:
            viewer = dict(saved)
        threshold = record["options"]["threshold"] or math.inf
        scene = viewer_scene(photo, viewer, threshold, out_dir, name)

    times = record["timings_s"]
    wall = record["wall_s"]
    given = record["options"]["fov_x"] is not None
    summary = stats_html(
        [
            ("Field of view", f"{record['fov_x']:.1f}", "°", f"vertical {record['fov_y']:.1f}°"),
            ("Focal length", f"{record['focal_px']:.0f}", "px", "given" if given else "estimated"),
            ("Near", f"{record['depth_p1']:.2f}", "m", "1st percentile"),
            ("Far", f"{record['depth_p99']:.2f}", "m", "99th percentile"),
            ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
        ],
    )
    summary += timing_html(
        [
            ("Start-up", max(wall - sum(times.values()), 0.0)),
            ("Model load", times["load"]),
            ("Inference", times["infer"]),
            ("Maps and files", times["export"]),
        ],
        TIMING_COLORS,
    ) + saved_html(out_dir)
    steps = sorted(out_dir.glob("steps/depth_vis_*.png"), key=lambda p: int(p.stem.split("_")[-1]))
    gallery = [
        (str(p), "initial" if p.stem.endswith("_0") else f"step {p.stem.split('_')[-1]}")
        for p in steps
    ]
    # upstream's files and the 3D view's, not the copies kept for loading the run
    downloads = [
        str(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and not p.name.startswith(("input.", "viewer."))
    ]
    normal = out_dir / "normal.png"
    return (
        str(out_dir / "depth_vis.png"),
        gr.Image(str(normal) if normal.exists() else None, visible=normal.exists()),
        summary,
        gr.File(downloads, visible=True),
        gr.Gallery(gallery, visible=bool(gallery)),
        scene,
    )


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(TASK, NAME, LEDE, PAPER, CODE, "CC BY-NC-SA 4.0, non-commercial")
    page(
        OUTPUT_FOLDER,
        "v3",
        "moge-3-vitg",
        "ViT-G (1.25B) was used in the trial; ViT-L (370M) is faster and lighter.",
        "Overrides the level; MoGe-3 spans 1200 (level 0) to 3600 (level 9).",
    )


def page(output_folder: str, version: str, default: str, model_info: str, tokens_info: str) -> None:
    """Lay out the controls and results of the MoGe-3 or the MoGe-2 page, under its header.

    Parameters
    ----------
    output_folder
        The page's folder under the output folder.
    version
        ``"v3"`` or ``"v2"``: the checkpoints listed, and whether the refinement options show.
    default
        The checkpoint chosen at first.
    model_info, tokens_info
        Help under the checkpoint choice and the token count.
    """
    refine = version == "v3"
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            image = gr.Image(type="filepath", label="Photo", height=320)
            model_name = gr.Radio(
                [name for name, (*_, v) in remote.CHECKPOINTS.items() if v == version],
                value=default,
                label="Model",
                info=model_info,
            )
            fov_x = gr.Number(
                value=None,
                label="Horizontal field of view (degrees, optional)",
                info="Give the real value when known. Empty: the model estimates it.",
            )
            with gr.Accordion("More options", open=False):
                resolution_level = gr.Slider(
                    0,
                    9,
                    value=remote.DEFAULT_RESOLUTION_LEVEL,
                    step=1,
                    label="Resolution level",
                    info="More tokens: finer detail, slower. The output keeps the input size.",
                )
                num_tokens = gr.Number(
                    value=None,
                    minimum=0,
                    precision=0,
                    label="Tokens (optional)",
                    info=tokens_info,
                )
                refine_steps = gr.Number(
                    value=remote.DEFAULT_REFINE_STEPS if refine else 0,
                    visible=refine,
                    minimum=0,
                    precision=0,
                    label="Refinement steps",
                    info="Sparse 3D refinement of the coarse map. 0: the coarse map alone.",
                )
                use_fp16 = gr.Checkbox(
                    value=False,
                    label="fp16",
                    info="Mixed precision: faster. The trial and upstream's default use fp32.",
                )
                resize = gr.Number(
                    value=None,
                    minimum=0,
                    precision=0,
                    label="Resize (px, optional)",
                    info="Longer side of the image and the maps. Empty: the photo's size.",
                )
                threshold = gr.Number(
                    value=remote.DEFAULT_THRESHOLD,
                    minimum=0,
                    label="Edge threshold",
                    info="Cuts the mesh where depth jumps by more than this ratio. Smaller cuts "
                    "more; 0 keeps every edge.",
                )
                save_glb = gr.Checkbox(
                    value=True,
                    label="Save full-resolution mesh (GLB)",
                    info="One vertex per pixel; can be over 100 MB for a phone photo.",
                )
                save_ply = gr.Checkbox(value=True, label="Save point cloud (PLY)")
                per_step = gr.Checkbox(
                    value=False,
                    visible=refine,
                    label="Save the depth after each refinement step",
                    info="To see what the refinement changes.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(output_folder)
            with gr.Row():
                depth = gr.Image(label="Depth", height=300, interactive=False, min_width=200)
                normal = gr.Image(label="Normals", height=300, interactive=False, min_width=200)
            steps = gr.Gallery(
                label="Depth per refinement step",
                columns=4,
                height=200,
                visible=False,
                interactive=False,
            )
            summary = gr.HTML(padding=False)
            files = saved_files()
    with gr.Row(elem_classes=["viewer-head"]):
        view3d.head()
        display = view3d.view_controls()
        look = gr.Radio(list(LOOKS), value="Photo", show_label=False, container=False)
    view = view3d.viewer()
    scene = gr.State()
    run_event = button.click(
        partial(run, output_folder),
        inputs=[
            image,
            model_name,
            fov_x,
            resolution_level,
            num_tokens,
            refine_steps,
            use_fp16,
            resize,
            threshold,
            save_glb,
            save_ply,
            per_step,
        ],
        outputs=[depth, normal, summary, files, steps, scene],
    )
    view3d.wire(run_event, scene, display, view, look)
    loaded = runs.wire(
        saved_runs, output_folder, show, [depth, normal, summary, files, steps, scene], run_event
    )
    view3d.wire(loaded, scene, display, view, look)
