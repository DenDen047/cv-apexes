"""GPU side of FoundationStereo and Fast-FoundationStereo: one app, a function and image for each.

Both follow their upstream ``scripts/run_demo.py`` step by step, without its windows: the
disparity, ``vis.png``, ``depth_meter.npy`` and the colored point clouds.
"""

from typing import Any

import modal
import numpy as np

from cv_apexes.assets import FAST_FOUNDATION_STEREO_DIR, FOUNDATION_STEREO_DIR, MOUNT_PATH, volume

FS_REPO = "https://github.com/NVlabs/FoundationStereo"
FS_REVISION = "6e8806816b533e4d13ddbb95ffa907b797060a62"  # the code of the trial (b41d0d8)
FFS_REPO = "https://github.com/NVlabs/Fast-FoundationStereo"
FFS_REVISION = "476f4249561f7c79ca707326954f9255643412a6"  # the trial's code plus TensorRT paths
# FoundationStereo's network loads DINOv2's code through torch.hub (the main branch, unpinned);
# this commit is stored where torch.hub looks, so every build gets the same code
DINOV2_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
FS_DIR, FFS_DIR = "/opt/FoundationStereo", "/opt/Fast-FoundationStereo"
WEIGHTS_DIR = "/weights"
TORCH_HOME = f"{WEIGHTS_DIR}/torch"
HF_HOME = f"{WEIGHTS_DIR}/hf"

# Checkpoints as shown in the UI: (family, folder, file). The ViT-L FoundationStereo is the
# trial's; the Fast-FoundationStereo ones go from most accurate to fastest, as in its README.
FOUNDATION_STEREO = "FoundationStereo"
FAST_FOUNDATION_STEREO = "Fast-FoundationStereo"
CHECKPOINTS = {
    "FoundationStereo ViT-L (23-51-11)": (FOUNDATION_STEREO, "23-51-11", "model_best_bp2.pth"),
    "FoundationStereo ViT-S (11-33-40)": (FOUNDATION_STEREO, "11-33-40", "model_best_bp2.pth"),
    "Fast-FoundationStereo 23-36-37": (
        FAST_FOUNDATION_STEREO,
        "23-36-37",
        "model_best_bp2_serialize.pth",
    ),
    "Fast-FoundationStereo 20-26-39": (
        FAST_FOUNDATION_STEREO,
        "20-26-39",
        "model_best_bp2_serialize.pth",
    ),
    "Fast-FoundationStereo 20-30-48": (
        FAST_FOUNDATION_STEREO,
        "20-30-48",
        "model_best_bp2_serialize.pth",
    ),
    "Fast-FoundationStereo 15-44-51": (
        FAST_FOUNDATION_STEREO,
        "15-44-51",
        "model_best_bp2_serialize.pth",
    ),
}
# Upstream's defaults per family: FoundationStereo's run_demo.py arguments, and the command in
# Fast-FoundationStereo's README (it keeps the hidden points and denoises the cloud, unlike its
# run_demo.py's own defaults); the trials ran both that way
DEFAULTS: dict[str, dict[str, Any]] = {
    FOUNDATION_STEREO: {
        "valid_iters": 32,
        "max_disp": 416,  # from cfg.yaml; not an option of FoundationStereo's run_demo.py
        "z_far": 10.0,
        "remove_invisible": True,
        "denoise_cloud": True,
    },
    FAST_FOUNDATION_STEREO: {
        "valid_iters": 8,
        "max_disp": 192,
        "z_far": 100.0,
        "remove_invisible": False,
        "denoise_cloud": True,
    },
}
DEFAULT_DENOISE_NB_POINTS = 30
DEFAULT_DENOISE_RADIUS = 0.03
# Longer side of the depth sent back for the 3D viewer; the files keep the full resolution
VIEWER_MAX_SIDE = 1024

APT = ("git", "libgl1", "libglib2.0-0", "libgomp1")
# the versions of the trials' pixi.lock files; open3d writes and denoises the point clouds
COMMON = (
    "einops==0.8.2",
    "imageio==2.37.4",
    "open3d==0.19.0",
    "pyyaml==6.0.3",
    "scikit-image==0.26.0",
    "scipy==1.17.1",
    "pydantic==2.14.4",  # this module imports cv_apexes.assets, which imports cv_apexes.config
)

# torch 2.4.1 (its default CUDA 12.1 build) and xformers as upstream's environment.yml. The
# network builds EdgeNeXt through timm with pretrained=True, so timm's weights are fetched here.
fs_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(*APT)
    .pip_install("torch==2.4.1", "torchvision==0.19.1", "xformers==0.0.28.post1")
    .pip_install(
        *COMMON,
        "huggingface-hub==0.36.0",
        "joblib==1.6.0",  # imported by its Utils.py, as are pandas and trimesh
        "omegaconf==2.3.1",
        "opencv-contrib-python-headless==4.12.0.88",
        "pandas==3.0.6",
        "timm==1.0.30",
        "trimesh==5.1.0",
    )
    .run_commands(
        f"git clone {FS_REPO} {FS_DIR} && git -C {FS_DIR} checkout {FS_REVISION}",
        f"git clone https://github.com/facebookresearch/dinov2 {TORCH_HOME}/hub/"
        f"facebookresearch_dinov2_main && git -C {TORCH_HOME}/hub/facebookresearch_dinov2_main "
        f"checkout {DINOV2_REVISION}",
    )
    .env({"TORCH_HOME": TORCH_HOME, "HF_HOME": HF_HOME})
    .run_commands("python -c \"import timm; timm.create_model('edgenext_small', pretrained=True)\"")
    .run_commands(
        f"mkdir -p {WEIGHTS_DIR} && cp -r {MOUNT_PATH}/{FOUNDATION_STEREO_DIR} {WEIGHTS_DIR}/",
        volumes={MOUNT_PATH: volume()},
    )
)

# torch 2.6.0 with CUDA 12.4 and xformers as its README; its Triton kernel builds a small
# launcher with the host C compiler on first use, hence build-essential
ffs_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*APT, "build-essential")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "xformers==0.0.29.post3",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        *COMMON,
        "omegaconf==2.3.0",
        "opencv-contrib-python-headless==4.12.0.88",
        "timm==1.0.26",
    )
    .run_commands(f"git clone {FFS_REPO} {FFS_DIR} && git -C {FFS_DIR} checkout {FFS_REVISION}")
    .run_commands(
        f"mkdir -p {WEIGHTS_DIR} && cp -r {MOUNT_PATH}/{FAST_FOUNDATION_STEREO_DIR} {WEIGHTS_DIR}/",
        volumes={MOUNT_PATH: volume()},
    )
)

app = modal.App("cv-apexes-foundation-stereo")


def _rgb(data: bytes) -> np.ndarray:
    """Decode an uploaded image as ``(H, W, 3)`` uint8 RGB; gray and alpha become RGB."""
    import io

    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def _run(family: str, left_bytes: bytes, right_bytes: bytes, settings: dict) -> dict:
    """Shared body of both functions; see ``predict_fs``."""
    import json
    import logging
    import os
    import sys
    import tempfile
    import time
    from pathlib import Path

    import cv2
    import open3d as o3d
    import torch

    code_dir = FS_DIR if family == FOUNDATION_STEREO else FFS_DIR
    sys.path.insert(0, code_dir)
    from core.utils.utils import InputPadder
    from Utils import depth2xyzmap, set_seed, toOpen3dCloud, vis_disparity

    logging.basicConfig(level=logging.INFO)
    set_seed(0)
    torch.autograd.set_grad_enabled(False)
    _, folder, file = CHECKPOINTS[settings["checkpoint"]]
    family_dir = (
        FOUNDATION_STEREO_DIR if family == FOUNDATION_STEREO else FAST_FOUNDATION_STEREO_DIR
    )
    ckpt = f"{WEIGHTS_DIR}/{family_dir}/{folder}/{file}"

    start = time.perf_counter()
    if family == FOUNDATION_STEREO:
        from core.foundation_stereo import FoundationStereo
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(f"{os.path.dirname(ckpt)}/cfg.yaml")
        if "vit_size" not in cfg:
            cfg["vit_size"] = "vitl"
        cfg["valid_iters"] = settings["valid_iters"]
        model = FoundationStereo(cfg)
        model.load_state_dict(torch.load(ckpt, weights_only=False)["model"])
        autocast = torch.cuda.amp.autocast(True)
        forward_kwargs = {}
    else:
        from Utils import AMP_DTYPE

        model = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.args.valid_iters = settings["valid_iters"]
        model.args.max_disp = settings["max_disp"]
        autocast = torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE)
        forward_kwargs = {"optimize_build_volume": "pytorch1"}
    model.cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    loaded = time.perf_counter()

    scale = settings["scale"]
    img0, img1 = _rgb(left_bytes), _rgb(right_bytes)
    img0 = cv2.resize(img0, fx=scale, fy=scale, dsize=None)
    img1 = cv2.resize(img1, dsize=(img0.shape[1], img0.shape[0]))
    height, width = img0.shape[:2]
    t0 = torch.as_tensor(img0).cuda().float()[None].permute(0, 3, 1, 2)
    t1 = torch.as_tensor(img1).cuda().float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(t0.shape, divis_by=32, force_square=False)
    t0, t1 = padder.pad(t0, t1)
    with autocast:
        if settings["hiera"]:
            disp = model.run_hierachical(
                t0, t1, iters=settings["valid_iters"], test_mode=True, small_ratio=0.5
            )
        else:
            disp = model.forward(
                t0, t1, iters=settings["valid_iters"], test_mode=True, **forward_kwargs
            )
    disp = padder.unpad(disp.float()).data.cpu().numpy().reshape(height, width)
    if family == FAST_FOUNDATION_STEREO:
        disp = disp.clip(0, None)
    torch.cuda.synchronize()
    inferred = time.perf_counter()

    files: dict[str, bytes] = {}

    def png(name: str, image: np.ndarray) -> None:
        files[name] = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))[1].tobytes()

    vis = vis_disparity(disp)
    png("disparity.png", vis)
    # upstream's own figure: the left image (and the right, in Fast-FoundationStereo) beside it
    if family == FOUNDATION_STEREO:
        png("vis.png", np.concatenate([img0, vis], axis=1))
    else:
        png("disp_vis.png", np.concatenate([img0, img1, vis], axis=1))
    with tempfile.TemporaryDirectory() as tmp:
        np.save(Path(tmp) / "disparity.npy", disp)
        files["disparity.npy"] = (Path(tmp) / "disparity.npy").read_bytes()

    if settings["remove_invisible"]:
        _, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        disp[xx - disp < 0] = np.inf
    valid = np.isfinite(disp) & (disp > 0)
    stats = {
        "disp_p1": float(np.percentile(disp[valid], 1)) if valid.any() else float("nan"),
        "disp_p99": float(np.percentile(disp[valid], 99)) if valid.any() else float("nan"),
        "valid": float(valid.mean()),
        "shape": [height, width],
    }
    viewer = None
    if settings["intrinsics"] is not None:
        K = np.array(settings["intrinsics"], dtype=np.float32).reshape(3, 3)
        baseline = settings["baseline"]
        K[:2] *= scale
        with np.errstate(divide="ignore"):
            depth = K[0, 0] * baseline / disp
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "depth_meter.npy", depth)
            files["depth_meter.npy"] = (Path(tmp) / "depth_meter.npy").read_bytes()
            xyz = depth2xyzmap(depth, K)
            pcd = toOpen3dCloud(xyz.reshape(-1, 3), img0.reshape(-1, 3))
            z = np.asarray(pcd.points)[:, 2]
            pcd = pcd.select_by_index(np.flatnonzero((z > 0) & (z <= settings["z_far"])))
            o3d.io.write_point_cloud(f"{tmp}/cloud.ply", pcd)
            files["cloud.ply"] = Path(f"{tmp}/cloud.ply").read_bytes()
            stats["points"] = len(pcd.points)
            if settings["denoise_cloud"]:
                if family == FAST_FOUNDATION_STEREO:
                    pcd = pcd.voxel_down_sample(voxel_size=0.001)
                _, kept = pcd.remove_radius_outlier(
                    nb_points=settings["denoise_nb_points"], radius=settings["denoise_radius"]
                )
                pcd = pcd.select_by_index(kept)
                o3d.io.write_point_cloud(f"{tmp}/cloud_denoise.ply", pcd)
                files["cloud_denoise.ply"] = Path(f"{tmp}/cloud_denoise.ply").read_bytes()
                stats["points_denoised"] = len(pcd.points)
        # depth2xyzmap drops points nearer than 10 cm, as upstream
        depth_valid = valid & (depth >= 0.1) & (depth <= settings["z_far"])
        stats["depth_p1"] = float(np.percentile(depth[depth_valid], 1)) if depth_valid.any() else 0
        stats["depth_p99"] = (
            float(np.percentile(depth[depth_valid], 99)) if depth_valid.any() else 0
        )
        step = max(1, int(np.ceil(max(height, width) / VIEWER_MAX_SIDE)))
        viewer = {
            "points": xyz[::step, ::step].astype(np.float32),
            "mask": depth_valid[::step, ::step],
            "step": step,
            "height": height,
            "width": width,
        }
    png("left.png", img0)
    files["run_args.json"] = json.dumps({"checkpoint": ckpt, **settings}, indent=1).encode()
    stats |= {
        "timings": {
            "load": loaded - start,
            "infer": inferred - loaded,
            "export": time.perf_counter() - inferred,
        },
        "gpu": torch.cuda.get_device_name(),
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    return {"files": files, "viewer": viewer, "stats": stats}


# 4K images with hierarchical inference took 39 GiB in the trial; 48 GB keeps them clear. Open3D's
# denoising runs on the CPU: on Modal's default share of a core it took 2 minutes for 1 megapixel.
@app.function(image=fs_image, gpu=["L40S", "A100-80GB"], cpu=8.0, timeout=900)
def predict_fs(left_bytes: bytes, right_bytes: bytes, settings: dict) -> dict:
    """Disparity, depth and point cloud of one rectified stereo pair, as ``run_demo.py``.

    Parameters
    ----------
    left_bytes, right_bytes
        The image files as uploaded; the right one is resized to the left one's size.
    settings
        ``checkpoint`` (a key of ``CHECKPOINTS``), ``scale`` (at most 1), ``hiera``,
        ``valid_iters``, ``max_disp`` (Fast-FoundationStereo only), ``remove_invisible``,
        ``intrinsics`` (9 numbers of K, row by row, or ``None`` for the disparity alone),
        ``baseline`` (meters), ``z_far``, ``denoise_cloud``, ``denoise_nb_points`` and
        ``denoise_radius``.

    Returns
    -------
    dict
        ``files``: file name to content: ``disparity.png`` and ``disparity.npy`` (pixels of the
        scaled left image), upstream's figure (``vis.png`` or ``disp_vis.png``), ``left.png``,
        ``run_args.json`` and, with intrinsics, ``depth_meter.npy``, ``cloud.ply`` and
        ``cloud_denoise.ply``. ``viewer``: with intrinsics, the camera-frame points subsampled
        to at most ``VIEWER_MAX_SIDE`` (``points``, ``mask``, ``step``, ``height``,
        ``width``), else ``None``. ``stats``: ``disp_p1``, ``disp_p99``, ``valid``, ``shape``,
        with intrinsics ``depth_p1``, ``depth_p99``, ``points`` and ``points_denoised``, and
        ``timings`` (``load``, ``infer``, ``export``), ``gpu`` and ``peak_memory_gb``.
    """
    return _run(FOUNDATION_STEREO, left_bytes, right_bytes, settings)


@app.function(image=ffs_image, gpu=["L4", "A10"], cpu=8.0, timeout=900)
def predict_ffs(left_bytes: bytes, right_bytes: bytes, settings: dict) -> dict:
    """Run ``predict_fs``'s steps with a Fast-FoundationStereo checkpoint."""
    return _run(FAST_FOUNDATION_STEREO, left_bytes, right_bytes, settings)
