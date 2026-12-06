"""GPU side of Depth Pro 2: only the network runs on Modal."""

import modal

REPO = "https://github.com/apple-aiml-research/ml-depth-pro-2"
REVISION = "aa389cbb0b74341664ed663a0966c859905cd6c0"
MODEL_NAMES = ("depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h")
CHECKPOINT_ROOT = "https://ml-site.cdn-apple.com/models/depth-pro-2"
CHECKPOINTS = (
    "depthpro2-s-bgcc6f8bg3.pt",
    "depthpro2-b-xb7m9egktw.pt",
    "depthpro2-l-tegstu7fim.pt",
    "depthpro2-h-eivtm5w7m5.pt",
    "depthpro2-fov-ew55zg4kq7.pt",
)
CHECKPOINT_DIR = "/weights/torch/hub/checkpoints"  # where depth_pro_2 looks under TORCH_HOME


def _check_weights() -> None:
    from depth_pro_2 import create_model_and_transforms

    for name in MODEL_NAMES:
        create_model_and_transforms(name, device="cpu")


# Weights are baked into the image at build time (CPU), so GPU time is not spent downloading.
# curl resumes and retries, because a plain download of the 3.5 GB file was cut short once.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(f"depth_pro_2 @ git+{REPO}@{REVISION}")
    .run_commands(
        f"mkdir -p {CHECKPOINT_DIR}",
        *(
            f"curl -fL --retry 5 --retry-all-errors -C - -o {CHECKPOINT_DIR}/{name} "
            f"{CHECKPOINT_ROOT}/{name}"
            for name in CHECKPOINTS
        ),
    )
    .env({"TORCH_HOME": "/weights/torch"})
    .run_function(_check_weights)
)

app = modal.App("cv-apexes-depth-pro-2", image=image)

with image.imports():
    import tempfile

    import torch
    from depth_pro_2 import create_model_and_transforms, load_rgb


@app.function(gpu=["L4", "A10"], timeout=600)
def predict(image_bytes: bytes, suffix: str, model_name: str, f_px: float | None) -> dict:
    """Estimate metric depth for one photo.

    Parameters
    ----------
    image_bytes
        The photo file as uploaded, so its EXIF focal length can be read.
    suffix
        File extension of the photo, such as ``.jpg``.
    model_name
        One of ``MODEL_NAMES``.
    f_px
        Focal length in pixels. ``None`` uses the EXIF value, or the built-in estimator.

    Returns
    -------
    dict
        ``depth`` (meters, float32 ``(H, W)``), ``focallength_px`` and ``focal_source``.
    """
    with tempfile.NamedTemporaryFile(suffix=suffix) as file:
        file.write(image_bytes)
        file.flush()
        rgb, exif_f_px = load_rgb(file.name)

    if f_px is not None:
        focal_source = "given"
    elif exif_f_px is not None:
        f_px, focal_source = exif_f_px, "EXIF"
    else:
        focal_source = "estimated"

    model, transform = create_model_and_transforms(model_name)
    with torch.inference_mode():
        prediction = model.infer(transform(rgb), f_px=f_px)
    return {
        "depth": prediction["depth"].float().cpu().numpy(),
        "focallength_px": float(prediction["focallength_px"]),
        "focal_source": focal_source,
    }
