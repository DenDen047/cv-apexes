"""GPU side of UniBody: people detection, the meshes and upstream's overlay run on Modal."""

import modal

REPO = "https://github.com/DaraVaram/UniBody"
REVISION = "8f81570ebe1da5763a367a349b0b275a2cc33414"  # same inference code as in the trial
CODE_DIR = "/opt/UniBody"
# The DINOv3 model code, which the network loads through torch.hub: a copy in the folder where it
# looks before going to GitHub
DINOV3_REPO = "https://github.com/facebookresearch/dinov3"
DINOV3_REVISION = "6876159a11b4df116f30f667f8c9888617df0751"
DINOV3_DIR = "/root/.cache/torch/hub/facebookresearch_dinov3_main"

WEIGHTS_DIR = "/weights"
UNIBODY_WEIGHTS = f"{WEIGHTS_DIR}/unibody.pt"
SAM3D_DIR = f"{WEIGHTS_DIR}/sam-3d-body-dinov3"
YOLO_WEIGHTS = f"{WEIGHTS_DIR}/yolo11m-pose.pt"
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-pose.pt"
# Hugging Face repo, pinned revision, files and target folder. UniBody's weights load on top of
# Meta's SAM 3D Body, which is gated.
HF_FILES = [
    ("DaraV/UniBody", "f1a4a776a048c06cfff8372b71a78474fdf7a230", ["unibody.pt"], WEIGHTS_DIR),
    (
        "facebook/sam-3d-body-dinov3",
        "11aaa346c7204874a1cbafe3d39a979080b2c55a",
        ["model.ckpt", "model_config.yaml", "assets/mhr_model.pt"],
        SAM3D_DIR,
    ),
]
SHA256 = {
    UNIBODY_WEIGHTS: "516214028e22243da8e9cb4662765086fb60aff2869e117e22b069d1bf934088",
    f"{SAM3D_DIR}/model.ckpt": "b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf",
    f"{SAM3D_DIR}/assets/mhr_model.pt": (
        "352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc"
    ),
    YOLO_WEIGHTS: "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2",
}

# Upstream's defaults, as demo.py's options; the trial used them, with 0.3 for its crowd photo
DEFAULT_CONFIDENCE = 0.5
DEFAULT_MAX_PEOPLE = 16
DEFAULT_TIMED_CALLS = 20
# The decoder has six layers. UniBody was trained to predict the body after each of the first
# three too, so it can stop there (upstream's ``exit_after``; 0 runs them all).
EXIT_LAYERS = (0, 3, 2, 1)

# The versions of the trial's pixi.lock
PACKAGES = [
    "numpy==1.26.4",
    "opencv-python==4.10.0.84",
    "ultralytics==8.4.232",
    "timm==1.0.32",
    "pytorch-lightning==2.6.6",
    "einops==0.8.2",
    "yacs==0.1.8",
    "omegaconf==2.4.0",
    "roma==1.8.1",
    "braceexpand==0.1.7",
    "termcolor==3.4.0",
    "huggingface_hub==2.8.0",
]


def _download_weights() -> None:
    from huggingface_hub import hf_hub_download

    for repo, revision, files, folder in HF_FILES:
        for file in files:
            hf_hub_download(repo, file, revision=revision, local_dir=folder)


def _check_install() -> None:
    """Load the network once on the CPU, so that a missing piece fails the build."""
    from unibody import UniBody

    UniBody(UNIBODY_WEIGHTS, dev="cpu", pair_hands=True)


# libgl1 and libglib2.0-0 are for the desktop OpenCV that ultralytics asks for; torch.compile
# (the fast mode) needs a C compiler
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "build-essential", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.7.1", "torchvision==0.22.1", index_url="https://download.pytorch.org/whl/cu126"
    )
    .pip_install(*PACKAGES)
    .run_commands(
        f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}",
        f"git clone {DINOV3_REPO} {DINOV3_DIR} && cd {DINOV3_DIR} "
        f"&& git checkout {DINOV3_REVISION}",
        f"mkdir -p {WEIGHTS_DIR} && curl -fL --retry 5 --retry-all-errors -o {YOLO_WEIGHTS} "
        f"{YOLO_URL}",
        "yolo settings sync=False",  # no usage reports to Ultralytics
    )
    .run_function(_download_weights, secrets=[modal.Secret.from_name("huggingface")], timeout=3600)
    .run_commands(*(f"echo '{sha}  {path}' | sha256sum -c" for path, sha in SHA256.items()))
    .env({"PYTHONPATH": CODE_DIR, "UNIBODY_SAM3DB": SAM3D_DIR})
    .run_function(_check_install, memory=16384)
)

app = modal.App("cv-apexes-unibody", image=image)

with image.imports():
    import io
    import logging
    import time

    import cv2
    import numpy as np
    import torch
    import unibody  # sets the inference flags: before anything from sam_3d_body
    from demo import compile_fast, overlay


@app.function(gpu=["L4", "A10"], cpu=4.0, memory=16384, timeout=900)
def predict(image_bytes: bytes, settings: dict) -> dict:
    """Recover a body mesh with hands for each person in one photo, as upstream's ``demo.py``.

    Parameters
    ----------
    image_bytes
        The photo file as uploaded.
    settings
        ``focal_px`` (pixels, with the principal point at the image center; ``None`` for the
        image diagonal), ``confidence`` (person detection threshold), ``max_people`` (the largest
        ones are kept), ``exit_after`` (one of ``EXIT_LAYERS``), ``fast`` (compile the network and
        run the decoder in bf16, as in the paper's timings) and ``timed_calls`` (extra calls to
        measure the network's time; 0 for none).

    Returns
    -------
    dict
        ``files``: file name to content, empty when no person was found: upstream's
        ``unibody.npz`` (``verts`` ``(people, 18439, 3)`` in meters in the camera frame, x right,
        y down, z forward; ``faces``, ``cam_t``, ``keypoints_3d``, ``keypoints_2d``, ``boxes``,
        ``kps17`` and ``K``) and ``overlay.jpg`` (the photo next to the photo with the meshes over
        it). ``stats``: ``detected`` and ``people`` (before and after ``max_people``), ``width``,
        ``height``, ``focal_px``, ``network_ms`` (median of the timed calls, or ``None``),
        ``timings`` (seconds of ``detect``, ``load``, ``infer``, ``measure`` and ``render``),
        ``gpu`` and ``peak_memory_gb``.
    """
    # the loaders list the weights that come from another file, as demo.py also hides
    for name in ("sam_3d_body", "dinov3"):
        logging.getLogger(name).setLevel(logging.ERROR)
    timings: dict[str, float] = {}
    start = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal start
        torch.cuda.synchronize()
        now = time.perf_counter()
        timings[stage] = now - start
        start = now

    bgr = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("The photo could not be read; use a JPEG or PNG file.")
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    height, width = rgb.shape[:2]
    K = unibody.default_K(width, height)
    if settings["focal_px"]:
        K[0, 0] = K[1, 1] = settings["focal_px"]
    boxes, keypoints = unibody.detect_people(bgr, YOLO_WEIGHTS, settings["confidence"], "cuda")
    stats = {
        "detected": len(boxes),
        "people": min(len(boxes), settings["max_people"]),
        "width": width,
        "height": height,
        "focal_px": float(K[0, 0]),
        "gpu": torch.cuda.get_device_name(),
    }
    boxes, keypoints = boxes[: stats["people"]], keypoints[: stats["people"]]
    lap("detect")
    if not len(boxes):
        return {"files": {}, "stats": stats}

    model = unibody.UniBody(
        UNIBODY_WEIGHTS, dev="cuda", exit_after=settings["exit_after"], pair_hands=True
    )
    if settings["fast"]:
        compile_fast(model)
    lap("load")

    samples = [
        model.sample(rgb, box, points, K) for box, points in zip(boxes, keypoints, strict=True)
    ]
    batch = {key: torch.from_numpy(np.stack([s[key] for s in samples])) for key in samples[0]}
    calls = []
    with torch.inference_mode():
        out = model.forward(batch)
        lap("infer")
        if settings["timed_calls"]:
            for _ in range(3):  # warm-up, as demo.py
                model.forward(batch)
            for _ in range(settings["timed_calls"]):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                model.forward(batch)
                torch.cuda.synchronize()
                calls.append((time.perf_counter() - begin) * 1000)
    lap("measure")

    def numpy(tensor: "torch.Tensor") -> "np.ndarray":
        return tensor.detach().float().cpu().numpy()

    cam_t = numpy(out["pred_cam_t"])
    verts = numpy(out["pred_vertices"]) + cam_t[:, None]
    faces = model.model.head_pose.faces.detach().cpu().numpy().astype(np.int32)
    arrays = io.BytesIO()
    np.savez_compressed(
        arrays,
        verts=verts,
        faces=faces,
        cam_t=cam_t,
        keypoints_3d=numpy(out["pred_keypoints_3d"]),
        keypoints_2d=numpy(out["pred_keypoints_2d"]),
        boxes=boxes,
        kps17=keypoints,
        K=K,
    )
    drawn = overlay(rgb, verts, faces, K)[:, :, ::-1]
    jpeg = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    lap("render")
    return {
        "files": {"unibody.npz": arrays.getvalue(), "overlay.jpg": jpeg},
        "stats": {
            **stats,
            "network_ms": float(np.median(calls)) if calls else None,
            "timings": timings,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        },
    }
