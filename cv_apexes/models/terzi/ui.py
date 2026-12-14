"""Local side of TERZI: upload, call Modal, save the garment and show it in 3D."""

import io
import json
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from cv_apexes import runs
from cv_apexes.models.terzi import remote
from cv_apexes.remote import run_remote
from cv_apexes.teasers import Teaser
from cv_apexes.theme import (
    VIEWER_CLEAR,
    model_header,
    saved_files,
    saved_html,
    section_label,
    stats_html,
    timing_html,
)

TASK = "image-to-garment-mesh"
NAME = "TERZI"
PAPER = "https://arxiv.org/abs/2611.38028"
CODE = "https://github.com/emirhanbilgic/TERZI"
ACCENT = ("#B4472C", "#E8866A")  # terracotta, close to the garment color in the 3D view
OUTPUT_FOLDER = "terzi"
LEDE = "A separate 3D mesh of the clothes from one photo of a clothed person."
TEASER = Teaser(
    "https://raw.githubusercontent.com/emirhanbilgic/TERZI/HEAD/assets/teaser.jpg",
    crop=(0.0, 0.0, 0.5, 1.0),
)

# Mesh colors set in remote.py; the layer toggles over the 3D view use them as their swatches
GARMENT_COLOR = "#D66040"
BODY_COLOR = "#C8C8C8"
# Start-up (container, upload), then the GPU stages: neutral first, then the accent getting darker
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 25%, transparent)",
    "color-mix(in srgb, var(--accent) 40%, transparent)",
    "color-mix(in srgb, var(--accent) 55%, transparent)",
    "color-mix(in srgb, var(--accent) 75%, transparent)",
    "var(--accent)",
]
CSS = f"""
.layer-toggle label:nth-of-type(1) {{ --checkbox-background-color-selected: {GARMENT_COLOR};
  --checkbox-border-color-selected: {GARMENT_COLOR}; }}
.layer-toggle label:nth-of-type(2) {{ --checkbox-background-color-selected: {BODY_COLOR};
  --checkbox-border-color-selected: {BODY_COLOR}; }}
"""

# The garment choice and the sampling make up the model name (see remote.MODEL_NAMES). The
# defaults are the best setup of the owner's trial: the masked model with the automatic mask and
# a PromptHMR body (X-Humans: 12.3 mm Chamfer, 0.15% of the body poking through the garment).
AUTO, PAINT, WHOLE = "Auto mask (SAM)", "Paint the mask", "No mask (base model)"
PARTS = ("Top", "Bottom")
FULL, FAST = "Full (12 + 12 steps)", "Fast (1 step, distilled)"
# Body choice -> remote.BODY_SOURCES
BODIES = {"PromptHMR": "prompthmr", "SAM 3D Body": "sam3dbody", "Upload (.npz)": "uploaded"}
LAYERS = ("Garment", "Body")

# Saved file name -> key in the result of remote.predict
SAVED_FILES = {
    "garment.glb": "garment_glb",
    "garment.obj": "garment_obj",
    "body.glb": "body_glb",
    "scene.glb": "scene_glb",
    "scene_garment.glb": "scene_garment_glb",
    "scene_body.glb": "scene_body_glb",
    "cond.png": "cond_png",
    "person_mask.png": "mask_png",
}


def model_name(garments: str, sampling: str) -> str:
    """TERZI model for the chosen garments and sampling, one of ``remote.MODEL_NAMES``."""
    name = "terzi" if garments == WHOLE else "terzi_masked"
    return name + "_student" if sampling == FAST else name


def mask_overlay(image_path: str | Path, mask_png: bytes) -> Image.Image:
    """Tint the garment mask over the upright photo, in the garment color."""
    with Image.open(image_path) as photo:
        rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB")).astype(np.float32)
    mask = np.asarray(Image.open(io.BytesIO(mask_png)).convert("L")) > 127
    tint = np.array([int(GARMENT_COLOR[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
    rgb[mask] = 0.45 * rgb[mask] + 0.55 * tint
    return Image.fromarray(rgb.astype(np.uint8))


def garment_mask(editor: dict | None, image_path: str) -> bytes:
    """PNG of the painted strokes (white = garment), the size of the upright photo."""
    layers = [layer for layer in (editor or {}).get("layers") or [] if layer is not None]
    if not layers:
        raise gr.Error("Paint over the garments to generate first.")
    mask = np.any([np.asarray(layer)[..., 3] > 0 for layer in layers], axis=0)
    if not mask.any():
        raise gr.Error("Paint over the garments to generate first.")
    with Image.open(image_path) as photo:
        size = ImageOps.exif_transpose(photo).size
    painted = Image.fromarray(mask.astype(np.uint8) * 255)
    if painted.size != size:
        painted = painted.resize(size, Image.Resampling.NEAREST)
    buffer = io.BytesIO()
    painted.save(buffer, format="PNG")
    return buffer.getvalue()


def shown_scene(layers: list[str], scenes: dict[str, str] | None) -> str | None:
    """Viewer GLB for the layers switched on."""
    if not scenes or not layers:
        return None
    if len(layers) == len(LAYERS):
        return scenes["both"]
    return scenes[layers[0].lower()]


def run(
    image_path: str | None,
    garments: str,
    parts: list[str],
    editor: dict | None,
    sampling: str,
    seed: float,
    holes: str,
    body_choice: str,
    body_path: str | None,
    focal_px: float | None,
    layers: list[str],
) -> tuple[str | None, dict[str, str], gr.Image, gr.File, str]:
    """Generate the garment of the person in the uploaded photo and save the results.

    Parameters
    ----------
    image_path
        The photo of a clothed person.
    garments
        ``AUTO`` or ``PAINT`` for the masked model with that garment mask, ``WHOLE`` for the base
        model.
    parts
        With ``AUTO``: the parts of ``PARTS`` the mask covers.
    editor
        Value of the image editor; its layers hold the painted strokes.
    sampling
        ``FULL`` or ``FAST``.
    seed
        Sampling seed.
    holes
        One of ``remote.HOLES``.
    body_choice
        A key of ``BODIES``.
    body_path
        With the upload choice: an ``.npz`` with SMPL-X ``vertices`` in the camera frame.
    focal_px
        Focal length in pixels. Required for an uploaded body; otherwise optional.
    layers
        Layers switched on in the viewer.

    Returns
    -------
    tuple[str | None, dict[str, str], gr.Image, gr.File, str]
        As ``show``.
    """
    if image_path is None:
        raise gr.Error("Upload a photo first.")
    body_source = BODIES[body_choice]
    if body_source == "uploaded" and not body_path:
        raise gr.Error("Upload a body file, or choose an estimator.")
    if body_source == "uploaded" and not focal_px:
        raise gr.Error("Give the focal length the body was estimated with.")
    if garments == AUTO and not parts:
        raise gr.Error("Pick at least one part for the automatic mask.")
    path = Path(image_path)
    name = model_name(garments, sampling)
    mask_png = garment_mask(editor, image_path) if garments == PAINT else None
    auto_parts = tuple(part.lower() for part in parts) if garments == AUTO else ()
    body_npz = Path(body_path).read_bytes() if body_source == "uploaded" and body_path else None
    start = time.perf_counter()
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(
            path.read_bytes(),
            name,
            int(seed),
            body_source,
            body_npz,
            focal_px or None,
            mask_png,
            auto_parts,
            holes,
        ),
    )
    wall = time.perf_counter() - start

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, key in SAVED_FILES.items():
        (out_dir / file).write_bytes(result[key])
    # the photo too, for the mask overlay of a loaded run
    (out_dir / f"input{path.suffix.lower()}").write_bytes(path.read_bytes())
    used_mask = result["garment_mask_png"]
    if used_mask is not None:
        (out_dir / "garment_mask.png").write_bytes(used_mask)
    np.savez(out_dir / "body.npz", vertices=result["body_vertices"], K=result["K"])
    stats = result["stats"]
    record = {
        "input": path.name,
        "model": name,
        "garment_mask": stats["garment_mask_source"],
        "body": stats["body_source"],
        "seed": int(seed),
        "holes": holes,
        "wall_s": wall,
        **stats,
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir, layers)


def show(
    out_dir: Path, layers: list[str]
) -> tuple[str | None, dict[str, str], gr.Image, gr.File, str]:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Parameters
    ----------
    out_dir
        The run's folder.
    layers
        Layers switched on in the viewer.

    Returns
    -------
    tuple[str | None, dict[str, str], gr.Image, gr.File, str]
        The GLB to show, the viewer GLB of each layer choice, the garment mask over the photo
        (hidden without a mask, and for runs saved before the photo was kept), the downloadable
        files and an HTML summary.
    """
    record = runs.read_record(out_dir)
    times, wall, holes = record["timings"], record["wall_s"], record["holes"]
    with np.load(out_dir / "body.npz") as body:
        focal = float(body["K"][0, 0])
    summary = stats_html(
        [
            (
                "Model",
                record["model"],
                "",
                f"mask: {record['garment_mask_source'] or 'none'}, holes: {holes}",
            ),
            ("Body", record["body_source"], "", "SMPL-X in the camera frame"),
            ("Vertices", f"{record['vertices']:,}", "", f"{record['faces']:,} faces"),
            ("Focal length", f"{focal:.0f}", "px", record["focal_source"]),
            ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
        ],
    )
    summary += timing_html(
        [
            ("Start-up", max(wall - times["total"], 0.0)),
            ("Person mask", times["mask"]),
            (f"Body ({record['body_source']})", times["body"]),
            ("Garment mask", times["garment_mask"]),
            ("Model load", times["load"]),
            ("Generation", times["generate"]),
        ],
        TIMING_COLORS,
    )
    summary += saved_html(out_dir)
    scenes = {
        "both": str(out_dir / "scene.glb"),
        "garment": str(out_dir / "scene_garment.glb"),
        "body": str(out_dir / "scene_body.glb"),
    }
    downloads = [str(out_dir / file) for file in ("garment.glb", "garment.obj", "body.npz")]
    mask, photo = out_dir / "garment_mask.png", next(out_dir.glob("input.*"), None)
    overlay = (
        gr.Image(mask_overlay(photo, mask.read_bytes()), visible=True)
        if mask.exists() and photo is not None
        else gr.Image(None, visible=False)
    )
    return (
        shown_scene(layers, scenes),
        scenes,
        overlay,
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
        "CC BY-NC 4.0",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            image = gr.Image(type="filepath", label="Photo of a clothed person", height=360)
            garments = gr.Radio(
                [AUTO, PAINT, WHOLE],
                value=AUTO,
                label="Garments",
                info="Auto and Paint use the masked model, which makes only the masked garments. "
                "Auto prompts SAM with the body's joints; it was the best in the trial.",
            )
            parts = gr.CheckboxGroup(list(PARTS), value=list(PARTS), label="Auto mask covers")
            editor = gr.ImageEditor(
                type="numpy",
                label="Paint over the garments to generate",
                sources=[],
                transforms=[],
                layers=False,
                brush=gr.Brush(colors=[GARMENT_COLOR], default_color=GARMENT_COLOR),
                height=360,
                visible=False,
            )
            sampling = gr.Radio(
                [FULL, FAST],
                value=FULL,
                label="Sampling",
                info="Fast uses the distilled student: much quicker, about as accurate.",
            )
            body_choice = gr.Radio(
                list(BODIES),
                value="PromptHMR",
                label="Body (SMPL-X)",
                info="TERZI dresses the body it is given, so the body sets the accuracy. "
                "PromptHMR is what the paper and the trial used.",
            )
            body = gr.File(
                file_types=[".npz"],
                type="filepath",
                label="Body (.npz with SMPL-X vertices in the camera frame, meters)",
                visible=False,
            )
            focal_px = gr.Number(
                value=None,
                label="Focal length (px)",
                info="The real one gives a better body. Required for an uploaded body; "
                "empty uses the image diagonal.",
            )
            with gr.Accordion("More options", open=False):
                seed = gr.Number(value=0, precision=0, label="Seed")
                holes = gr.Radio(
                    list(remote.HOLES),
                    value="patch",
                    label="Hole filling",
                    info="patch: every hole, large ones guided by the body. "
                    "fast: holes below 10 cm, as in the paper.",
                )
            gr.Markdown(
                "The person mask comes from RMBG-2.0. PromptHMR and SAM 3D Body are prompted "
                "with its box.",
                elem_classes=["hint"],
            )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output", "drag to rotate, scroll to zoom")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            layers = gr.CheckboxGroup(
                list(LAYERS),
                value=list(LAYERS),
                show_label=False,
                container=False,
                elem_classes=["layer-toggle"],
            )
            scene = gr.Model3D(
                label="Garment on the body",
                show_label=False,
                height=600,
                clear_color=VIEWER_CLEAR,
                elem_classes=["viewer"],
                camera_position=(None, None, 2.4),  # far enough to show raised hands (meters)
            )
            summary = gr.HTML(padding=False)
            overlay = gr.Image(
                label="Garment mask used", height=320, interactive=False, visible=False
            )
            files = saved_files(
                "Saved files: garment.glb / garment.obj (camera frame, meters), body.npz"
            )
    scenes = gr.State()

    image.change(
        lambda path: {"background": path, "layers": [], "composite": None} if path else None,
        inputs=image,
        outputs=editor,
    )
    garments.change(
        lambda choice: (
            gr.CheckboxGroup(visible=choice == AUTO),
            gr.ImageEditor(visible=choice == PAINT),
        ),
        garments,
        [parts, editor],
    )
    body_choice.change(
        lambda choice: gr.File(visible=BODIES[choice] == "uploaded"), body_choice, body
    )
    layers.change(shown_scene, inputs=[layers, scenes], outputs=scene)
    run_event = button.click(
        run,
        inputs=[
            image,
            garments,
            parts,
            editor,
            sampling,
            seed,
            holes,
            body_choice,
            body,
            focal_px,
            layers,
        ],
        outputs=[scene, scenes, overlay, files, summary],
    )
    runs.wire(
        saved_runs,
        OUTPUT_FOLDER,
        show,
        [scene, scenes, overlay, files, summary],
        run_event,
        inputs=[layers],
    )
