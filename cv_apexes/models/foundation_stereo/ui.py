"""Local side of FoundationStereo and Fast-FoundationStereo: one page for both families."""

import json
import re
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from cv_apexes import runs, view3d
from cv_apexes.models.foundation_stereo import remote
from cv_apexes.remote import run_remote
from cv_apexes.teasers import Teaser
from cv_apexes.theme import (
    icon,
    model_header,
    saved_files,
    saved_html,
    section_label,
    stats_html,
    timing_html,
)

TASK = "stereo-to-depth"
NAME = "FoundationStereo"
PAPER = "https://arxiv.org/abs/2501.09898"
CODE = "https://github.com/NVlabs/FoundationStereo"
FAST_PAPER = "https://arxiv.org/abs/2512.11130"
FAST_CODE = "https://github.com/NVlabs/Fast-FoundationStereo"
ACCENT = ("#1F6B5C", "#7FCDB8")  # teal
OUTPUT_FOLDER = "foundation_stereo"
LEDE = (
    "Disparity, metric depth and a point cloud from a rectified stereo pair, zero-shot. "
    "Also runs Fast-FoundationStereo, its distilled real-time version."
)
TEASER = Teaser(
    "https://raw.githubusercontent.com/NVlabs/FoundationStereo/website/static/images/intro.jpg",
    crop=(0.215, 0.0, 0.625, 1.0),
)

DEFAULT_CHECKPOINT = "FoundationStereo ViT-L (23-51-11)"
# corners of a surface triangle may differ in depth by this ratio per pixel: cuts it at edges
MAX_DEPTH_RATIO = 1.1
# the second family's links, under the header's
CSS = """
.also { display: flex; align-items: center; justify-content: flex-end; gap: 8px; margin-top: -4px;
  font-size: 13px; color: var(--body-text-color-subdued); }
.also .chip { height: 26px; }
.stereo-note { font-size: 13px; color: var(--body-text-color-subdued); margin: 8px 0 0; }
"""
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 35%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 65%, transparent)",
]


def parse_k(text: str) -> list[float] | None:
    """Read K from text: 9 numbers, row by row, separated by spaces, commas or new lines."""
    numbers = [float(n) for n in re.split(r"[\s,;\[\]]+", text.strip()) if n]
    if not numbers:
        return None
    if len(numbers) != 9:
        raise gr.Error(f"K needs 9 numbers, row by row; got {len(numbers)}.")
    return numbers


def read_k_file(path: str | None) -> tuple:
    """Fill K and the baseline from upstream's ``K.txt``: K on line 1, baseline (m) on line 2."""
    if path is None:
        return gr.Textbox(), gr.Number()
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    if len(lines) < 2:
        raise gr.Error("K.txt has K (9 numbers) on line 1 and the baseline in meters on line 2.")
    parse_k(lines[0])
    return gr.Textbox(value=lines[0].strip()), gr.Number(value=float(lines[1].split()[0]))


def family_defaults(checkpoint: str) -> tuple:
    """Set the options whose upstream defaults differ between the two families."""
    family = remote.CHECKPOINTS[checkpoint][0]
    d = remote.DEFAULTS[family]
    fast = family == remote.FAST_FOUNDATION_STEREO
    return (
        gr.Number(value=d["valid_iters"]),
        gr.Number(value=d["max_disp"], interactive=fast),
        gr.Number(value=d["z_far"]),
        gr.Checkbox(value=d["remove_invisible"]),
        gr.Checkbox(value=d["denoise_cloud"]),
    )


def run(
    left_path: str | None,
    right_path: str | None,
    checkpoint: str,
    k_text: str,
    baseline: float | None,
    scale: float,
    hiera: bool,
    valid_iters: float,
    max_disp: float,
    z_far: float,
    remove_invisible: bool,
    denoise_cloud: bool,
    denoise_nb_points: float,
    denoise_radius: float,
) -> tuple:
    """Run one rectified stereo pair and save the results.

    Parameters
    ----------
    left_path, right_path
        The uploaded left and right images of a rectified pair.
    checkpoint
        A key of ``remote.CHECKPOINTS``.
    k_text
        K of the left camera, 9 numbers row by row, at the uploaded size; empty gives the
        disparity alone.
    baseline
        Distance between the cameras in meters.
    scale
        Resize factor of both images, at most 1.
    hiera
        Hierarchical inference: a coarse pass at half size first, for images over 1000 px.
    valid_iters
        Refinement iterations.
    max_disp
        Largest disparity in pixels; Fast-FoundationStereo only.
    z_far
        Points farther than this (m) are dropped from the clouds and the 3D view.
    remove_invisible
        Drop pixels of the left image the right camera cannot see.
    denoise_cloud, denoise_nb_points, denoise_radius
        Also save a cloud without points that have fewer than ``denoise_nb_points`` neighbors
        within ``denoise_radius`` meters.

    Returns
    -------
    tuple
        As ``show``.
    """
    if left_path is None or right_path is None:
        raise gr.Error("Upload both the left and the right image.")
    if not 0 < scale <= 1:
        raise gr.Error("Scale must be above 0 and at most 1.")
    intrinsics = parse_k(k_text or "")
    if intrinsics is not None and not baseline:
        raise gr.Error("Give the baseline in meters with K, or clear K for the disparity alone.")
    family = remote.CHECKPOINTS[checkpoint][0]
    settings = {
        "checkpoint": checkpoint,
        "scale": float(scale),
        "hiera": hiera,
        "valid_iters": int(valid_iters),
        "max_disp": int(max_disp),
        "remove_invisible": remove_invisible,
        "intrinsics": intrinsics,
        "baseline": float(baseline) if intrinsics and baseline else None,
        "z_far": float(z_far),
        "denoise_cloud": denoise_cloud,
        "denoise_nb_points": int(denoise_nb_points),
        "denoise_radius": float(denoise_radius),
    }
    left, right = Path(left_path), Path(right_path)
    function = remote.predict_fs if family == remote.FOUNDATION_STEREO else remote.predict_ffs
    begin = time.perf_counter()
    result = run_remote(
        remote.app, lambda: function.remote(left.read_bytes(), right.read_bytes(), settings)
    )
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, content in result["files"].items():
        (out_dir / file).write_bytes(content)
    stats = result["stats"]
    viewer = result["viewer"]
    if viewer is not None:  # the subsampled point map, for the 3D view of a loaded run
        np.savez_compressed(out_dir / "viewer.npz", **viewer)
    record = {
        "left": left.name,
        "right": right.name,
        "family": family,
        "options": settings,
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
        Disparity image, HTML summary, saved files and the scene for the 3D view (``None``
        without K, and for runs saved before ``viewer.npz`` was kept).
    """
    record = runs.read_record(out_dir)
    options = record["options"]
    has_depth = options["intrinsics"] is not None
    scene = None
    if (out_dir / "viewer.npz").exists():
        with np.load(out_dir / "viewer.npz") as saved:
            viewer = dict(saved)
        rgb = np.asarray(Image.open(out_dir / "left.png").convert("RGB"))
        step = int(viewer["step"])
        rows, cols = viewer["mask"].shape
        v, u = np.mgrid[0:rows, 0:cols].astype(np.float32) * step
        scene = view3d.Scene(
            rgb=rgb,
            points=viewer["points"],
            valid=viewer["mask"],
            pixels=(u, v, int(viewer["width"]), int(viewer["height"])),
            out_dir=out_dir,
            name=re.sub(r"[^\w.-]+", "_", Path(record["left"]).stem).strip("._") or "left",
            max_depth_ratio=MAX_DEPTH_RATIO**step,
        )

    height, width = record["shape"]
    scale, hiera = options["scale"], options["hiera"]
    items = [
        ("Size", f"{width}×{height}", "", f"scale {scale:g}" + (", hierarchical" if hiera else "")),
        ("Disparity", f"{record['disp_p1']:.0f}–{record['disp_p99']:.0f}", "px", "1st–99th pct."),
        ("Valid", f"{record['valid'] * 100:.0f}", "%", "pixels with a match"),
    ]
    if has_depth:
        items.append(
            ("Depth", f"{record['depth_p1']:.2f}–{record['depth_p99']:.2f}", "m", "1st–99th pct.")
        )
    items.append(
        ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}")
    )
    times, wall = record["timings_s"], record["wall_s"]
    summary = stats_html(items) + timing_html(
        [
            ("Start-up", max(wall - sum(times.values()), 0.0)),
            ("Model load", times["load"]),
            ("Inference", times["infer"]),
            ("Clouds and files", times["export"]),
        ],
        TIMING_COLORS,
    )
    if not has_depth:
        summary += (
            "<p class='stereo-note'>No K and baseline were given, so there is no depth or 3D view: "
            "only the disparity.</p>"
        )
    summary += saved_html(out_dir)
    downloads = [
        str(p) for p in sorted(out_dir.iterdir()) if p.is_file() and p.name != "viewer.npz"
    ]
    return str(out_dir / "disparity.png"), summary, gr.File(downloads, visible=True), scene


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(
        TASK,
        NAME,
        LEDE,
        PAPER,
        CODE,
        "NVIDIA non-commercial",
    )
    gr.HTML(
        '<nav class="also">Fast-FoundationStereo'
        f'<a class="chip" href="{FAST_PAPER}" target="_blank" rel="noopener">{icon("paper")}Paper</a>'
        f'<a class="chip" href="{FAST_CODE}" target="_blank" rel="noopener">{icon("code")}Code</a>'
        "</nav>",
        padding=False,
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            with gr.Row():
                left = gr.Image(type="filepath", label="Left image", height=220, min_width=140)
                right = gr.Image(type="filepath", label="Right image", height=220, min_width=140)
            checkpoint = gr.Dropdown(
                list(remote.CHECKPOINTS),
                value=DEFAULT_CHECKPOINT,
                label="Model",
                info="FoundationStereo ViT-L was used in its trial: accurate, about 1 s per "
                "megapixel. Fast-FoundationStereo runs in real time but needs enough disparity; "
                "its checkpoints go from most accurate to fastest.",
            )
            k_file = gr.File(
                label="K.txt (optional)",
                file_types=[".txt"],
                height=130,
            )
            k_text = gr.Textbox(
                label="Intrinsics K of the left camera",
                placeholder="fx 0 cx 0 fy cy 0 0 1",
                info="9 numbers, row by row, at the uploaded size. Empty: disparity only, no "
                "depth or 3D view.",
            )
            baseline = gr.Number(
                value=None,
                minimum=0,
                label="Baseline (m)",
                info="Distance between the two cameras' centers.",
            )
            scale = gr.Slider(
                0.1,
                1.0,
                value=1.0,
                step=0.05,
                label="Scale",
                info="Resizes both images. For a 4K pair, 0.5 was as accurate as full size with "
                "hierarchical inference in the trial, at a quarter of the time.",
            )
            hiera = gr.Checkbox(
                value=False,
                label="Hierarchical inference",
                info="A coarse pass at half size first; upstream advises it above 1000 px.",
            )
            with gr.Accordion("More options", open=False):
                fs = remote.DEFAULTS[remote.FOUNDATION_STEREO]
                valid_iters = gr.Number(
                    value=fs["valid_iters"],
                    minimum=1,
                    precision=0,
                    label="Refinement iterations",
                    info="Upstream: 32 for FoundationStereo, 8 for Fast-FoundationStereo.",
                )
                max_disp = gr.Number(
                    value=fs["max_disp"],
                    minimum=1,
                    precision=0,
                    interactive=False,
                    label="Max disparity (px)",
                    info="Fast-FoundationStereo only; FoundationStereo is fixed at 416.",
                )
                z_far = gr.Number(
                    value=fs["z_far"],
                    minimum=0,
                    label="Far limit (m)",
                    info="Points farther than this leave the clouds and the 3D view.",
                )
                remove_invisible = gr.Checkbox(
                    value=fs["remove_invisible"],
                    label="Drop pixels the right camera cannot see",
                    info="Their depth is a guess. Upstream keeps them in Fast-FoundationStereo.",
                )
                denoise_cloud = gr.Checkbox(
                    value=fs["denoise_cloud"],
                    label="Also save a denoised cloud",
                    info="Drops points with few neighbors (radius outlier removal).",
                )
                denoise_nb_points = gr.Number(
                    value=remote.DEFAULT_DENOISE_NB_POINTS,
                    minimum=1,
                    precision=0,
                    label="Denoise: neighbors",
                )
                denoise_radius = gr.Number(
                    value=remote.DEFAULT_DENOISE_RADIUS,
                    minimum=0,
                    label="Denoise: radius (m)",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            disparity = gr.Image(label="Disparity", height=320, interactive=False)
            summary = gr.HTML(padding=False)
            files = saved_files()
    with gr.Row(elem_classes=["viewer-head"]):
        view3d.head()
        display = view3d.view_controls()
    view = view3d.viewer()
    scene = gr.State()

    k_file.change(read_k_file, inputs=k_file, outputs=[k_text, baseline])
    checkpoint.change(
        family_defaults,
        inputs=checkpoint,
        outputs=[valid_iters, max_disp, z_far, remove_invisible, denoise_cloud],
    )
    run_event = button.click(
        run,
        inputs=[
            left,
            right,
            checkpoint,
            k_text,
            baseline,
            scale,
            hiera,
            valid_iters,
            max_disp,
            z_far,
            remove_invisible,
            denoise_cloud,
            denoise_nb_points,
            denoise_radius,
        ],
        outputs=[disparity, summary, files, scene],
    )
    view3d.wire(run_event, scene, display, view)
    loaded = runs.wire(
        saved_runs, OUTPUT_FOLDER, show, [disparity, summary, files, scene], run_event
    )
    view3d.wire(loaded, scene, display, view)
