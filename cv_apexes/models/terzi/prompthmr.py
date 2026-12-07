"""PromptHMR, the SMPL-X body estimator of TERZI's paper and of the owner's trial.

It needs torch 2.6 and xformers, so it runs in its own image; ``remote.py`` registers ``estimate``
as a function of the TERZI app. The call matches the trial (``phmr_body.py``): the prompt is the
tight box of the person mask, the camera is the given K, and the result is the SMPL-X mesh in that
camera's frame.
"""

import modal

from cv_apexes.assets import MOUNT_PATH, PROMPTHMR_DIR, SMPL_ZIP, SMPLX_ZIP

REPO = "https://github.com/yufu-wang/PromptHMR"
REVISION = "3b566b7dbb28ce506c7ea972c18693f4c705ce8c"  # the commit of the owner's trial
REPO_DIR = "/opt/PromptHMR"
# The code reads data/pretrain and data/body_models relative to the repo. Both are links into this
# folder, which is filled from the assets volume on first use: the licensed body models cannot be
# baked into the image. (data/ itself is in the repo and holds the examples.)
DATA_DIR = "/tmp/prompthmr-data"
# Loads the chumpy objects in the SMPL pickle; this fork works with current numpy (PromptHMR's
# scripts/install.sh uses it)
CHUMPY = "git+https://github.com/Arthur151/chumpy@ec5a20f3adc1a105c7a907cfed9a33d7dccbe95f"
IMG_SIZE = 896  # MODEL.IMG_SIZE of the released config
HF_HOME = "/weights/hf"


def _download_clip() -> None:
    """Fetch the CLIP text encoder of the prompt encoder, and check the code imports."""
    import open_clip

    open_clip.create_model("ViT-L-14-quickgelu", pretrained="metaclip_fullcc")
    import prompt_hmr.models  # noqa: F401


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    # Versions of PromptHMR's scripts/install.sh --pt_version=2.6 and requirements.txt
    .pip_install(
        "torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu126"
    )
    .pip_install(
        "xformers==0.0.29.post2",
        index_url="https://download.pytorch.org/whl/cu126",
        extra_options="--no-deps",
    )
    .pip_install(
        "numpy==1.26.4",
        "scipy==1.15.3",
        "pytorch-lightning==2.4.0",
        "yacs==0.1.8",
        "einops==0.8.0",
        "open_clip_torch==2.32.0",
        "smplx==0.1.28",
        "opencv-python-headless==4.10.0.84",
        "scikit-image==0.24.0",
        "omegaconf==2.3.0",
        "loguru==0.7.2",
        "setuptools==78.1.1",
        # cv_apexes.config, imported through cv_apexes.assets
        "pydantic==2.11.9",
    )
    .run_commands(
        f"pip install --no-build-isolation {CHUMPY}",
        f"git clone {REPO} {REPO_DIR} && cd {REPO_DIR} && git checkout {REVISION}",
        f"ln -s {DATA_DIR}/pretrain {REPO_DIR}/data/pretrain",
        f"ln -s {DATA_DIR}/body_models {REPO_DIR}/data/body_models",
    )
    .env({"PYTHONPATH": REPO_DIR, "HF_HOME": HF_HOME})
    .run_function(_download_clip)
    .env({"HF_HUB_OFFLINE": "1"})
)

with image.imports():
    import io
    import os
    import time
    import zipfile
    from pathlib import Path

    import numpy as np
    import torch
    from PIL import Image


def _fill_data_dir() -> None:
    """Lay out ``data/`` as PromptHMR expects, from the files on the assets volume."""
    data = Path(DATA_DIR)
    if (data / "ready").exists():
        return
    source = Path(MOUNT_PATH) / PROMPTHMR_DIR
    (data / "pretrain").mkdir(parents=True, exist_ok=True)
    (data / "pretrain" / "phmr").symlink_to(source / "pretrain" / "phmr")
    body = data / "body_models"
    for folder in ("smplx", "smpl"):
        (body / folder).mkdir(parents=True, exist_ok=True)
    for file in (source / "body_models").rglob("*"):
        if file.is_file():
            (body / file.relative_to(source / "body_models")).symlink_to(file)
    with zipfile.ZipFile(f"{MOUNT_PATH}/{SMPLX_ZIP}") as archive:
        (body / "smplx" / "SMPLX_NEUTRAL.npz").write_bytes(
            archive.read("models/smplx/SMPLX_NEUTRAL.npz")
        )
    # The SMPL decoder looks in body_models/smplx/models/smplx, the rest in body_models/smplx
    (body / "smplx" / "models").mkdir(exist_ok=True)
    (body / "smplx" / "models" / "smplx").symlink_to("..")
    with zipfile.ZipFile(f"{MOUNT_PATH}/{SMPL_ZIP}") as archive:
        (body / "smpl" / "SMPL_NEUTRAL.pkl").write_bytes(
            archive.read(
                "SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl"
            )
        )
    (data / "ready").touch()


def estimate(image_png: bytes, box: list[float], K: list[list[float]]) -> dict:
    """SMPL-X body of the person in ``box``, in the frame of the camera ``K``.

    Parameters
    ----------
    image_png
        The upright RGB photo as PNG.
    box
        ``[x0, y0, x1, y1]`` in pixels, the tight box of the person mask.
    K
        3x3 camera intrinsics of the photo.

    Returns
    -------
    dict
        ``vertices`` (10475, 3) float32 in meters (x right, y down, z forward), the SMPL-X
        parameters ``betas``, ``pose`` and ``transl``, and ``seconds`` spent on loading and
        inference.
    """
    from prompt_hmr import load_model_from_folder
    from prompt_hmr.models.inference import prepare_batch

    _fill_data_dir()
    os.chdir(REPO_DIR)
    start = time.perf_counter()
    model = load_model_from_folder("data/pretrain/phmr")
    loaded = time.perf_counter()
    rgb = np.asarray(Image.open(io.BytesIO(image_png)).convert("RGB")).copy()
    inputs = [
        {
            "image_cv": rgb,
            "boxes": torch.tensor([[*box, 1.0]], dtype=torch.float32),
            "text": None,
            "masks": None,
            "cam_int": torch.tensor(K, dtype=torch.float32)[None],
        }
    ]
    with torch.no_grad(), torch.autocast("cuda"):
        batch = prepare_batch(inputs, img_size=IMG_SIZE, interaction=False)
        out = model(batch, use_mean_hands=True)[0]
    torch.cuda.synchronize()
    done = time.perf_counter()
    result = {
        key: out[key][0].detach().float().cpu().numpy()
        for key in ("vertices", "betas", "pose", "transl")
        if key in out
    }
    result["vertices"] = result["vertices"].astype(np.float32)
    result["seconds"] = {"load": loaded - start, "inference": done - loaded}
    return result
