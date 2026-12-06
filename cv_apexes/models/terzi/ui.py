"""Local side of TERZI: upload, call Modal, save the garment and show it in 3D."""

import json
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np

from cv_apexes.config import load_config
from cv_apexes.models.terzi import remote
from cv_apexes.remote import run_remote

TASK = "Garment"
NAME = "TERZI"
PAPER = "https://arxiv.org/abs/2611.38028"
CODE = "https://github.com/emirhanbilgic/TERZI"

# Saved file name -> key in the result of remote.predict
SAVED_FILES = {
    "garment.glb": "garment_glb",
    "garment.obj": "garment_obj",
    "body.glb": "body_glb",
    "scene.glb": "scene_glb",
    "cond.png": "cond_png",
    "person_mask.png": "mask_png",
}


def run(
    image_path: str | None,
    model_name: str,
    seed: float,
    body_path: str | None,
    focal_px: float | None,
) -> tuple[str, list[str], str]:
    """Generate the garment of the person in the uploaded photo and save the results.

    Parameters
    ----------
    image_path
        The photo of a clothed person.
    model_name
        One of ``remote.MODEL_NAMES``.
    seed
        Sampling seed.
    body_path
        Optional ``.npz`` with SMPL-X ``vertices`` in the camera frame, which skips the body
        estimate.
    focal_px
        Focal length in pixels. Required with ``body_path``; otherwise optional.

    Returns
    -------
    tuple[str, list[str], str]
        The viewer GLB, the downloadable files and a Markdown summary.
    """
    if image_path is None:
        raise gr.Error("Upload a photo first.")
    if body_path and not focal_px:
        raise gr.Error("Give the focal length the body was estimated with.")
    path = Path(image_path)
    body_npz = Path(body_path).read_bytes() if body_path else None
    start = time.perf_counter()
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(
            path.read_bytes(), model_name, int(seed), body_npz, focal_px or None
        ),
    )
    wall = time.perf_counter() - start

    out_dir = load_config().paths.output_dir / "terzi" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, key in SAVED_FILES.items():
        (out_dir / name).write_bytes(result[key])
    np.savez(out_dir / "body.npz", vertices=result["body_vertices"], K=result["K"])
    stats = result["stats"]
    record = {"input": path.name, "model": model_name, "seed": int(seed), "wall_s": wall, **stats}
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))

    times = stats["timings"]
    focal = result["K"][0, 0]
    summary = (
        f"Body: {stats['body_source']}, focal length {focal:.0f} px ({stats['focal_source']})  \n"
        f"Garment: {stats['vertices']:,} vertices, {stats['faces']:,} faces  \n"
        f"Time: {wall:.0f} s in all, {times['total']:.0f} s on the GPU "
        f"(mask {times['mask']:.1f}, body {times['body']:.1f}, model load {times['load']:.1f}, "
        f"generation {times['generate']:.1f}) on {stats['gpu']}, "
        f"peak {stats['peak_memory_gb']:.1f} GB  \n"
        f"Saved to `{out_dir}`"
    )
    downloads = [str(out_dir / name) for name in ("garment.glb", "garment.obj", "body.npz")]
    return str(out_dir / "scene.glb"), downloads, summary


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    gr.Markdown(
        "A separate 3D mesh of the clothes from one photo of a clothed person. The person mask "
        "(RMBG-2.0) and the SMPL-X body (SAM 3D Body) are estimated from the photo. "
        f"[Paper]({PAPER}) · [Code]({CODE}) · "
        "Weights are for non-commercial research use only (CC BY-NC 4.0)."
    )
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="filepath", label="Photo of a clothed person")
            model_name = gr.Dropdown(
                list(remote.MODEL_NAMES),
                value="terzi",
                label="Model",
                info="terzi_student is the one-step distilled model: faster, about as accurate.",
            )
            seed = gr.Number(value=0, precision=0, label="Seed")
            with gr.Accordion("Advanced: use your own body", open=False):
                body = gr.File(
                    file_types=[".npz"],
                    type="filepath",
                    label="Body (.npz with SMPL-X vertices in the camera frame, meters)",
                )
                focal_px = gr.Number(
                    value=None,
                    label="Focal length (px)",
                    info="Required with a body. Without one it is used for the body estimate; "
                    "leave empty to use the image diagonal.",
                )
            button = gr.Button("Run", variant="primary")
        with gr.Column():
            scene = gr.Model3D(
                label="Garment (orange) on the body (gray)",
                height=600,
                camera_position=(None, None, 2.4),  # far enough to show raised hands (meters)
            )
            summary = gr.Markdown()
            files = gr.File(
                file_count="multiple",
                label="garment.glb / garment.obj (camera frame, meters), body.npz",
            )
    button.click(
        run, inputs=[image, model_name, seed, body, focal_px], outputs=[scene, files, summary]
    )
