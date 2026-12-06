"""Local side of Depth Pro 2: upload, call Modal, color and save the depth."""

from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageOps

from cv_apexes.config import load_config
from cv_apexes.depth_mesh import depth_to_glb
from cv_apexes.models.depth_pro_2 import remote
from cv_apexes.remote import run_remote

TASK = "Depth"
NAME = "Depth Pro 2"
PAPER = "https://arxiv.org/abs/2611.26603"
CODE = "https://github.com/apple-aiml-research/ml-depth-pro-2"


def colorize(depth: np.ndarray) -> np.ndarray:
    """Color depth red near and blue far, ignoring infinite depth such as sky."""
    inverse = np.where(np.isfinite(depth) & (depth > 0), 1.0 / depth, 0.0)
    valid = inverse[inverse > 0]
    if valid.size == 0:
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    low, high = np.percentile(valid, [1, 99])
    normalized = np.clip((inverse - low) / max(high - low, 1e-12), 0, 1)
    return (colormaps["turbo"](normalized)[..., :3] * 255).astype(np.uint8)


def run(
    image_path: str | None, model_name: str, f_px: float | None
) -> tuple[np.ndarray, str, str, gr.Model3D]:
    """Estimate depth for the uploaded photo and save the results."""
    if image_path is None:
        raise gr.Error("Upload a photo first.")
    path = Path(image_path)
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(path.read_bytes(), path.suffix, model_name, f_px or None),
    )
    depth = result["depth"]
    colored = colorize(depth)

    out_dir = (
        load_config().paths.output_dir / "depth_pro_2" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colored).save(out_dir / f"{path.stem}-depth.png")
    npz_path = out_dir / f"{path.stem}-depth.npz"
    np.savez_compressed(npz_path, depth=depth, focallength_px=result["focallength_px"])

    with Image.open(path) as photo:
        rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    if rgb.shape[:2] != depth.shape:
        rgb = np.asarray(Image.fromarray(rgb).resize(depth.shape[::-1]))
    glb_path, view_distance = depth_to_glb(
        rgb, depth, result["focallength_px"], out_dir / f"{path.stem}-mesh.glb"
    )

    near, far = np.percentile(depth[np.isfinite(depth)], [1, 99])
    summary = (
        f"Focal length: {result['focallength_px']:.1f} px ({result['focal_source']})  \n"
        f"Depth (1st–99th percentile): {near:.2f} – {far:.2f} m  \n"
        f"Saved to `{out_dir}`"
    )
    mesh = gr.Model3D(value=str(glb_path), camera_position=(None, None, view_distance))
    return colored, summary, str(npz_path), mesh


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    gr.Markdown(
        f"Metric depth (meters) from one photo. [Paper]({PAPER}) · [Code]({CODE}) · "
        "Weights are for research use only."
    )
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="filepath", label="Photo")
            model_name = gr.Dropdown(
                list(remote.MODEL_NAMES), value="depthpro2-h", label="Model size"
            )
            f_px = gr.Number(
                value=None,
                label="Focal length (px, optional)",
                info="0 or empty: use EXIF or the built-in estimator.",
            )
            button = gr.Button("Run", variant="primary")
        with gr.Column():
            depth = gr.Image(label="Depth (red near, blue far)")
            summary = gr.Markdown()
            npz = gr.File(label="depth.npz (meters)")
    mesh = gr.Model3D(label="3D (drag to rotate, scroll to zoom)", height=600)
    button.click(run, inputs=[image, model_name, f_px], outputs=[depth, summary, npz, mesh])
