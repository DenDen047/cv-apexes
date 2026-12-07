"""Local side of MoGe-3: upload, call Modal, save the maps and build the 3D view."""

import json
import math
import re
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from cv_apexes.config import load_config
from cv_apexes.depth_mesh import points_to_glb
from cv_apexes.models.moge_3 import remote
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
NAME = "MoGe-3"
PAPER = "https://arxiv.org/abs/2607.17967"
CODE = "https://github.com/microsoft/MoGe"
ACCENT = ("#8A4B1F", "#E3A877")  # burnt orange

# The 3D view: the photo on the surface, or a gray surface lit by the predicted normals
LOOKS = ("Photo", "Shaded")
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 35%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 65%, transparent)",
]


def new_out_dir() -> Path:
    """Make a fresh, timestamped folder under the configured output folder."""
    root = load_config().paths.output_dir / "moge_3"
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


def viewer_meshes(
    photo: Path, viewer: dict, threshold: float, out_dir: Path, name: str
) -> tuple[dict[str, str], float]:
    """Write the photo-textured and the shaded GLB of the subsampled point map.

    Parameters
    ----------
    photo
        The uploaded photo, for the texture.
    viewer
        ``remote.predict``'s ``viewer``.
    threshold
        Upstream's edge threshold: corners of a triangle may differ in depth by this ratio per
        pixel of the full map, so the subsampled mesh cuts about the same edges.
    out_dir, name
        Where to write ``NAME-view.glb`` and ``NAME-view-shaded.glb``.

    Returns
    -------
    tuple[dict[str, str], float]
        The GLB path of each of ``LOOKS``, and the camera distance for the viewer.
    """
    with Image.open(photo) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    step, height, width = viewer["step"], viewer["height"], viewer["width"]
    rows, cols = viewer["mask"].shape
    v, u = np.mgrid[0:rows, 0:cols].astype(np.float32) * step
    ratio = (1 + threshold) ** step if math.isfinite(threshold) else math.inf
    photo_glb, distance = points_to_glb(
        rgb,
        viewer["points"],
        viewer["mask"],
        out_dir / f"{name}-view.glb",
        max_depth_ratio=ratio,
        pixels=(u, v, width, height),
    )
    shaded_glb, _ = points_to_glb(
        rgb,
        viewer["points"],
        viewer["mask"],
        out_dir / f"{name}-view-shaded.glb",
        max_depth_ratio=ratio,
        normals=viewer["normal"],
    )
    return {"Photo": str(photo_glb), "Shaded": str(shaded_glb)}, distance


def run(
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
    look: str,
) -> tuple:
    """Estimate the geometry of one photo and save the results.

    Parameters
    ----------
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
        Sparse refinement steps; 0 is the coarse prediction alone.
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
    look
        One of ``LOOKS``, shown first in the 3D view.

    Returns
    -------
    tuple
        Depth image, normal image, HTML summary, saved files, the steps gallery, the 3D view and
        the GLB of each look.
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
    name = re.sub(r"[^\w.-]+", "_", path.stem).strip("._") or "input"
    begin = time.perf_counter()
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(path.read_bytes(), path.suffix, model_name, settings),
    )
    wall = time.perf_counter() - begin

    out_dir = new_out_dir()
    for file, content in result["files"].items():
        (out_dir / file).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / file).write_bytes(content)
    viewer = result["viewer"]
    glbs, distance = viewer_meshes(path, viewer, settings["threshold"], out_dir, name)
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

    times = stats["timings"]
    summary = stats_html(
        [
            ("Field of view", f"{stats['fov_x']:.1f}", "°", f"vertical {stats['fov_y']:.1f}°"),
            ("Focal length", f"{stats['focal_px']:.0f}", "px", "given" if fov_x else "estimated"),
            ("Near", f"{stats['depth_p1']:.2f}", "m", "1st percentile"),
            ("Far", f"{stats['depth_p99']:.2f}", "m", "99th percentile"),
            ("GPU memory", f"{stats['peak_memory_gb']:.1f}", "GB", f"peak on {stats['gpu']}"),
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
    downloads = [str(p) for p in sorted(out_dir.iterdir()) if p.is_file()]
    return (
        str(out_dir / "depth_vis.png"),
        str(out_dir / "normal.png"),
        summary,
        gr.File(downloads, visible=True),
        gr.Gallery(gallery, visible=bool(gallery)),
        gr.Model3D(value=glbs[look], camera_position=(None, None, distance)),
        {"glbs": glbs, "distance": distance},
    )


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(
        TASK,
        NAME,
        "Metric point map, depth, normals and field of view from one photo, with fine detail.",
        PAPER,
        CODE,
        "MIT",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            image = gr.Image(type="filepath", label="Photo", height=320)
            model_name = gr.Radio(
                list(remote.CHECKPOINTS),
                value="moge-3-vitg",
                label="Model",
                info="ViT-G (1.25B) was used in the trial; ViT-L (370M) is faster and lighter.",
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
                    info="Overrides the level; MoGe-3 spans 1200 (level 0) to 3600 (level 9).",
                )
                refine_steps = gr.Number(
                    value=remote.DEFAULT_REFINE_STEPS,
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
                    label="Save the depth after each refinement step",
                    info="To see what the refinement changes.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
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
            files = gr.File(label="Saved files", file_count="multiple", visible=False)
    with gr.Row(elem_classes=["viewer-head"]):
        section_label("3D", "drag to rotate, scroll to zoom")
        look = gr.Radio(list(LOOKS), value="Photo", show_label=False, container=False)
    mesh = gr.Model3D(
        label="Mesh",
        show_label=False,
        height=600,
        clear_color=VIEWER_CLEAR,
        elem_classes=["viewer"],
    )
    meshes = gr.State()

    def show_look(chosen: str, state: dict | None) -> gr.Model3D:
        """Show the GLB of the chosen look, once a run has made them."""
        if not state:
            return gr.Model3D()
        return gr.Model3D(
            value=state["glbs"][chosen], camera_position=(None, None, state["distance"])
        )

    look.change(show_look, inputs=[look, meshes], outputs=mesh, show_progress="hidden")
    button.click(
        run,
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
            look,
        ],
        outputs=[depth, normal, summary, files, steps, mesh, meshes],
    )
