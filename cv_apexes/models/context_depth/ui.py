"""Local side of ContextDepth: upload, call Modal, save the predictions and build the 3D view."""

import json
import re
import time
from pathlib import Path

import gradio as gr
import numpy as np
from matplotlib import colormaps
from PIL import Image

from cv_apexes import runs, view3d
from cv_apexes.models.context_depth import remote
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
NAME = "ContextDepth"
PAPER = "https://arxiv.org/abs/2612.15290"
CODE = "https://github.com/Zeyu-Xiao/contextdepth"
ACCENT = ("#5E6B16", "#C2D16E")  # olive
OUTPUT_FOLDER = "context_depth"
LEDE = (
    "Metric depth of a photo and of outpaintings that widen it, with MoGe-2; optionally "
    "one prediction picked with a reference image."
)
TEASER = Teaser(
    "https://zeyu-xiao.github.io/contextdepth/static/images/social.jpg",
    crop=(0.0, 0.0, 0.84, 1.0),
)

# Longer side of the 3D view's point grid
VIEWER_MAX_SIDE = 640
ORIGINAL = "Original"
SELECTED = "Selected"
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 45%, transparent)",
    "var(--accent)",
]


def colorize(depth: np.ndarray, low: float, high: float) -> np.ndarray:
    """Color depth red near and blue far on the inverse-depth range ``low`` to ``high``."""
    inverse = np.where(np.isfinite(depth) & (depth > 0), 1.0 / np.maximum(depth, 1e-12), 0.0)
    normalized = np.clip((inverse - low) / max(high - low, 1e-12), 0, 1)
    return (colormaps["turbo"](normalized)[..., :3] * 255).astype(np.uint8)


def inverse_range(depth: np.ndarray) -> tuple[float, float]:
    """1st and 99th percentile of inverse depth, so every map of a run shares one color scale."""
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return 0.0, 1.0
    low, high = np.percentile(1.0 / depth[valid], [1, 99])
    return float(low), float(high)


def parse_seeds(text: str) -> list[int]:
    """Read seeds written as ``0, 1, 2``; each one gives one outpainted candidate."""
    try:
        seeds = [int(s) for s in re.split(r"[\s,]+", text.strip()) if s]
    except ValueError as error:
        raise gr.Error("Seeds must be whole numbers, such as 0, 1, 2.") from error
    if not seeds or len(set(seeds)) != len(seeds):
        raise gr.Error("Give at least one seed, all different.")
    return seeds


def predictions(out_dir: Path) -> dict[str, tuple[str, str]]:
    """Return the run's predictions for the 3D view: label to ``(npz name, image name)``."""
    record = runs.read_record(out_dir)
    found = {ORIGINAL: ("direct.npz", "query.png")}
    for i, seed in enumerate(record["options"]["seeds"]):
        if (out_dir / f"candidate{i}.npz").exists():
            found[f"Seed {seed}"] = (f"candidate{i}.npz", f"candidate{i}.png")
    if (out_dir / "selected.npz").exists():
        found[SELECTED] = ("selected.npz", "query.png")
    return found


def scene(out_dir: Path, choice: str) -> view3d.Scene:
    """Collect the points of one prediction, from its depth and pixel intrinsics."""
    npz, picture = predictions(out_dir)[choice]
    key = Path(npz).stem
    with np.load(out_dir / npz) as saved:
        depth = saved["depth"].astype(np.float32)
    K = np.asarray(json.loads((out_dir / "cameras.json").read_text())[key], dtype=np.float64)
    with Image.open(out_dir / picture) as image:
        rgb = np.asarray(image.convert("RGB"))
    height, width = depth.shape
    step = max(1, int(np.ceil(max(height, width) / VIEWER_MAX_SIDE)))
    d = depth[::step, ::step]
    v, u = np.mgrid[0 : d.shape[0], 0 : d.shape[1]].astype(np.float32) * step
    # pixel centers, as MoGe's intrinsics put the principal point at half the width
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * d
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * d
    points = np.stack([x, y, d], axis=-1).astype(np.float32)
    valid = np.isfinite(d) & (d > 0)
    name = re.sub(r"[^\w.-]+", "_", f"{key}").strip("._")
    return view3d.Scene(rgb, points, valid, (u, v, width, height), out_dir, name)


def run(
    image_path: str | None,
    fx: float | None,
    reference_bank: bool,
    max_side: float | None,
    expansion: float,
    top: float | None,
    bottom: float | None,
    left: float | None,
    right: float | None,
    seeds_text: str,
    fy: float | None,
    cx: float | None,
    cy: float | None,
    offload: bool,
    depth_batch_size: float | None,
) -> tuple:
    """Outpaint the photo, estimate every depth and save the results.

    Parameters
    ----------
    image_path
        The uploaded photo.
    fx
        Horizontal focal length in pixels of the uploaded photo; 0 or empty lets the model
        estimate the camera.
    reference_bank
        Select one prediction with the DIODE reference bank.
    max_side
        The photo is shrunk to this longer side first; 0 or empty keeps its size.
    expansion
        Fraction of the photo's size added on each side.
    top, bottom, left, right
        Per-side fractions overriding ``expansion``; empty follows it.
    seeds_text
        One seed per outpainted candidate.
    fy, cx, cy
        The rest of the camera, with ``fx``: empty is ``fy = fx`` and the photo's center.
    offload
        OneReward's model CPU offload, for GPUs with less memory.
    depth_batch_size
        Most images per depth model call.

    Returns
    -------
    tuple
        As ``show``.
    """
    if image_path is None:
        raise gr.Error("Upload a photo first.")
    path = Path(image_path)
    camera = None
    if fx:
        with Image.open(path) as photo:
            width, height = photo.size
        camera = [
            [fx, 0.0, cx if cx else width / 2],
            [0.0, fy or fx, cy if cy else height / 2],
            [0.0, 0.0, 1.0],
        ]
    sides = (top, bottom, left, right)
    # Gradio sends 0 for an empty number box; 0 means "not set" for these
    per_side = [s if s else expansion for s in sides] if any(s for s in sides) else expansion
    settings = {
        "max_side": int(max_side) if max_side else None,
        "expansion": per_side,
        "seeds": parse_seeds(seeds_text),
        "reference_bank": reference_bank,
        "offload": offload,
        "depth_batch_size": int(depth_batch_size or remote.DEFAULT_DEPTH_BATCH_SIZE),
    }
    begin = time.perf_counter()
    result = run_remote(
        remote.app, lambda: remote.predict.remote(path.read_bytes(), camera, settings)
    )
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for name, content in result["files"].items():
        (out_dir / name).write_bytes(content)
    # depth images on one color scale, that of the original photo's prediction
    with np.load(out_dir / "direct.npz") as saved:
        low, high = inverse_range(saved["depth"])
    for npz in out_dir.glob("*.npz"):
        with np.load(npz) as saved:
            depth = saved["depth"]
        Image.fromarray(colorize(depth, low, high)).save(out_dir / f"{npz.stem}-depth.png")
    stats = result["stats"]
    record = {
        "input": path.name,
        "model": "OneReward + MoGe-2",
        "options": {**settings, "camera": camera},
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
        Original depth, the outpaintings and their depths, the selected depth, HTML summary,
        saved files, the prediction choice, the run folder and the scene of the original.
    """
    record = runs.read_record(out_dir)
    seeds = record["options"]["seeds"]
    with np.load(out_dir / "direct.npz") as saved:
        depth = saved["depth"]
    K = json.loads((out_dir / "cameras.json").read_text())["direct"]
    valid = depth[np.isfinite(depth) & (depth > 0)]
    near, far = np.percentile(valid, [1, 99]) if valid.size else (np.nan, np.nan)
    width, height = record["size"]
    selection = record["selection"]
    chosen = "—"
    if selection is not None:
        arm = selection["arm"]
        chosen = (
            ORIGINAL if arm == "direct" else f"Seed {seeds[int(arm.removeprefix('candidate'))]}"
        )
    given = record["options"]["camera"] is not None
    items = [
        (
            "Size",
            f"{width}×{height}",
            "px",
            f"shrunk ×{record['scale']:.2f}" if record["scale"] < 1 else "as uploaded",
        ),
        ("Focal length", f"{K[0][0]:.0f}" if K else "—", "px", "given" if given else "estimated"),
        ("Near", f"{near:.2f}", "m", "original, 1st percentile"),
        ("Far", f"{far:.2f}", "m", "original, 99th percentile"),
        ("Selected", chosen, "", "DIODE reference" if selection else "reference bank off"),
        ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
    ]
    times = record["timings_s"]
    summary = stats_html(items)
    summary += timing_html(
        [
            ("Start-up", max(record["wall_s"] - sum(times.values()), 0.0)),
            ("Outpainting (with loading)", times["outpainting"]),
            ("Depth and selection", times["depth"]),
        ],
        TIMING_COLORS,
    ) + saved_html(out_dir)
    candidates = [
        (str(out_dir / f"candidate{i}.png"), f"Seed {seed}")
        for i, seed in enumerate(seeds)
        if (out_dir / f"candidate{i}.png").exists()
    ]
    depths = [
        (str(out_dir / f"candidate{i}-depth.png"), f"Seed {seed}")
        for i, seed in enumerate(seeds)
        if (out_dir / f"candidate{i}-depth.png").exists()
    ]
    selected = out_dir / "selected-depth.png"
    downloads = [str(p) for p in sorted(out_dir.iterdir()) if p.is_file()]
    choices = list(predictions(out_dir))
    return (
        str(out_dir / "direct-depth.png"),
        candidates,
        depths,
        gr.Image(str(selected) if selected.exists() else None, visible=selected.exists()),
        summary,
        gr.File(downloads, visible=True),
        gr.Radio(choices, value=ORIGINAL),
        str(out_dir),
        scene(out_dir, ORIGINAL),
    )


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(
        TASK,
        NAME,
        LEDE,
        PAPER,
        CODE,
        "MIT; FLUX.1 dev non-commercial",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            image = gr.Image(type="filepath", label="Photo", height=320)
            fx = gr.Number(
                value=None,
                minimum=0,
                label="Focal length fx (px, optional)",
                info="Of the photo as uploaded. Empty: the model estimates the camera.",
            )
            reference_bank = gr.Checkbox(
                value=False,
                label="Select with the DIODE reference bank",
                info="Picks one of the predictions using the most similar DIODE image. Off in "
                "upstream's default and in the trial.",
            )
            with gr.Accordion("More options", open=False):
                max_side = gr.Number(
                    value=remote.DEFAULT_MAX_SIDE,
                    minimum=0,
                    precision=0,
                    label="Shrink to (px, longer side)",
                    info="The trial used about 1024; larger photos take much longer. "
                    "Empty or 0: the photo's size.",
                )
                expansion = gr.Slider(
                    0.0,
                    0.5,
                    value=remote.DEFAULT_EXPANSION,
                    step=0.01,
                    label="Expansion per side",
                    info="Fraction of the photo's size outpainted on each side.",
                )
                with gr.Row():
                    top = gr.Number(value=None, minimum=0, label="Top", min_width=80)
                    bottom = gr.Number(value=None, minimum=0, label="Bottom", min_width=80)
                    left = gr.Number(value=None, minimum=0, label="Left", min_width=80)
                    right = gr.Number(value=None, minimum=0, label="Right", min_width=80)
                gr.Markdown(
                    "Per-side expansion, overriding the slider for the sides given.",
                    elem_classes=["hint"],
                )
                seeds = gr.Textbox(
                    value=", ".join(str(s) for s in remote.DEFAULT_SEEDS),
                    label="Seeds",
                    info="One outpainted candidate per seed, all different.",
                )
                with gr.Row():
                    fy = gr.Number(value=None, minimum=0, label="fy (px)", min_width=80)
                    cx = gr.Number(value=None, label="cx (px)", min_width=80)
                    cy = gr.Number(value=None, label="cy (px)", min_width=80)
                gr.Markdown(
                    "The rest of the camera, with fx: empty is fy = fx and the photo's center.",
                    elem_classes=["hint"],
                )
                offload = gr.Checkbox(
                    value=False,
                    label="Offload OneReward to the CPU",
                    info="Less GPU memory (about 24 instead of 35 GB), slower.",
                )
                depth_batch_size = gr.Number(
                    value=remote.DEFAULT_DEPTH_BATCH_SIZE,
                    minimum=1,
                    precision=0,
                    label="Depth batch size",
                    info="Most images per MoGe-2 call; results may differ slightly from 1.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            with gr.Row():
                direct = gr.Image(
                    label="Depth of the photo", height=260, interactive=False, min_width=200
                )
                selected = gr.Image(
                    label="Selected depth",
                    height=260,
                    interactive=False,
                    visible=False,
                    min_width=200,
                )
            outpaintings = gr.Gallery(
                label="Outpaintings", columns=3, height=200, interactive=False
            )
            depths = gr.Gallery(
                label="Depth of each outpainting", columns=3, height=200, interactive=False
            )
            summary = gr.HTML(padding=False)
            files = saved_files()
    with gr.Row(elem_classes=["viewer-head"]):
        view3d.head()
        display = view3d.view_controls()
        choice = gr.Radio([ORIGINAL], value=ORIGINAL, show_label=False, container=False)
    view = view3d.viewer()
    state = gr.State()
    run_dir = gr.State()
    outputs = [direct, outpaintings, depths, selected, summary, files, choice, run_dir, state]
    run_event = button.click(
        run,
        inputs=[
            image,
            fx,
            reference_bank,
            max_side,
            expansion,
            top,
            bottom,
            left,
            right,
            seeds,
            fy,
            cx,
            cy,
            offload,
            depth_batch_size,
        ],
        outputs=outputs,
    )
    view3d.wire(run_event, state, display, view)
    loaded = runs.wire(saved_runs, OUTPUT_FOLDER, show, outputs, run_event)
    view3d.wire(loaded, state, display, view)

    def switch(folder: str | None, chosen: str, shown: str) -> tuple:
        if not folder:
            return None, None
        current = scene(Path(folder), chosen)
        return current, view3d.render(current, shown)

    choice.input(
        switch, inputs=[run_dir, choice, display], outputs=[state, view], show_progress="hidden"
    )
