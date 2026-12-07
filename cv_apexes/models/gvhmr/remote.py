"""GPU side of GVHMR: upstream's tools/demo/demo.py runs on Modal, its files come back."""

import subprocess
from typing import Any

import modal
import numpy as np

from cv_apexes.animated_glb import animated_glb
from cv_apexes.assets import MOUNT_PATH, SMPL_ZIP, SMPLX_ZIP, volume

REPO = "https://github.com/zju3dv/GVHMR"
REVISION = "ee960bb6e2ea2d381aa97f08e9b71ef320b624b1"  # the commit of the trial
CODE_DIR = "/opt/GVHMR"
CHECKPOINT_DIR = f"{CODE_DIR}/inputs/checkpoints"
# Upstream's checkpoints are on a Google Drive that hits its download quota; this Hugging Face
# mirror holds the same files, checked against these SHA256 (the trial's copies matched them)
WEIGHTS_HF = (
    "https://huggingface.co/camenduru/GVHMR/resolve/21b32d5389e2e59c0737d4c4095bbc0b8c23f66b"
)
WEIGHTS = {
    "gvhmr/gvhmr_siga24_release.ckpt": (
        "4fae7da2de388d5da3514cb27a2d003f364dacb280e9cf88972b710e589c6b91"
    ),
    "hmr2/epoch=10-step=25000.ckpt": (
        "2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e"
    ),
    "vitpose/vitpose-h-multi-coco.pth": (
        "50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc"
    ),
    "yolo/yolov8x.pt": "c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b",
    "dpvo/dpvo.pth": "30d02dc2b88a321cf99aad8e4ea1152a44d791b5b65bf95ad036922819c0ff12",
}
# SMPL-X predicts the body, SMPL draws it; GVHMR wants them as SMPLX_{GENDER}.npz and
# SMPL_{GENDER}.pkl. Paths inside the registration-only zips on the assets volume.
SMPLX_FILES = {
    f"SMPLX_{g}.npz": f"models/smplx/SMPLX_{g}.npz" for g in ("NEUTRAL", "MALE", "FEMALE")
}
SMPL_FILES = {
    f"SMPL_{gender}.pkl": f"SMPL_python_v.1.1.0/smpl/models/basicmodel_{key}_lbs_10_207_0_v1.1.0.pkl"
    for gender, key in (("NEUTRAL", "neutral"), ("MALE", "m"), ("FEMALE", "f"))
}
# DPVO, the optional camera tracker, from the submodule GVHMR pins, built as its docs/INSTALL.md:
# Eigen 3.4.0, torch-scatter, numba and pypose, with nvcc 12.1 to match torch 2.3.0+cu121
EIGEN = "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip"
EIGEN_SHA256 = "eba3f3d414d2f8cba2919c78ec6daab08fc71ba2ba4ae502b7e5d4d99fc02cda"
TORCH_SCATTER = (
    "https://data.pyg.org/whl/torch-2.3.0%2Bcu121/"
    "torch_scatter-2.1.2%2Bpt23cu121-cp311-cp311-linux_x86_64.whl"
    "#sha256=3d2b08965ce0a7832ca0b27130ff20052d1b7ea6bdb5037350bf8fd37df6d189"
)
# Upstream pins Meta's PyTorch3D 0.7.6 wheel for Python 3.10, which Modal no longer runs; Meta has
# none for 3.11, so this is the same version built for torch 2.3.0 + CUDA 12.1 and Python 3.11 by
# MiroPsota/torch_packages_builder (as ExMR's nvdiffrast). pip checks the hash.
PYTORCH3D = (
    "https://github.com/MiroPsota/torch_packages_builder/releases/download/pytorch3d-0.7.6/"
    "pytorch3d-0.7.6%2Bpt2.3.0cu121-cp311-cp311-linux_x86_64.whl"
    "#sha256=2ca4047dcfa9eabde603c673a480a5d7493c40329efe1efaf023464e5282bdf7"
)
CUDA_ARCHS = "8.6;8.9"  # A10 and L4, the GPUs of predict below

# The 3D viewer's animation: the world-frame mesh at about this frame rate, at most this many frames
GLB_FPS = 15
GLB_MAX_FRAMES = 150
# GVHMR treats every video as 30 fps: demo.py copies the frames into a 30 fps video first
GVHMR_FPS = 30

# The CUDA 12.1 development image has the nvcc that DPVO needs (NVIDIA's Debian 12 repository
# starts at 12.3). Python is 3.11, as 4DAnyone runs GVHMR: Modal 1.7 dropped 3.10, upstream's.
# chumpy, which reads SMPL's pickles, still calls inspect.getargspec, gone in 3.11: it becomes
# getfullargspec, which returns the same first fields. The pins are those of upstream's
# requirements.txt (PyTorch3D aside), plus what the trial needed:
# packaging<25 and setuptools<70 for lightning 2.3.0 (it imports pkg_resources), pycolmap 3.11.1
# (SimpleVO gets None from 3.12 on), and chumpy and cython-bbox built without isolation, since
# they import numpy and Cython in their setup.py. libtk8.6: GVHMR's body model starts with a stray
# `from turtle import forward`, which loads tkinter.
image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    # tzdata, pulled in by ffmpeg, otherwise asks for a time zone and the build hangs; Modal's
    # Python was built with clang and names it for C extensions, but the image has gcc
    .env({"DEBIAN_FRONTEND": "noninteractive", "TZ": "Etc/UTC", "CC": "gcc", "CXX": "g++"})
    .apt_install(
        "git", "curl", "unzip", "ffmpeg", "libgl1", "libglib2.0-0", "libtk8.6", "build-essential"
    )
    .pip_install(
        "torch==2.3.0", "torchvision==0.18.0", index_url="https://download.pytorch.org/whl/cu121"
    )
    .run_commands(
        f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}",
        "pip install numpy==1.23.5 Cython==3.0.12 wheel==0.45.1 'setuptools>=68,<70' 'packaging<25'",
        f"cd {CODE_DIR} && grep -v -E '^(chumpy|cython_bbox|pycolmap|pytorch3d)' requirements.txt "
        f"> /tmp/req.txt && pip install -r /tmp/req.txt '{PYTORCH3D}' pycolmap==3.11.1 "
        "'setuptools>=68,<70' 'packaging<25'",
        "pip install --no-build-isolation chumpy==0.70 cython_bbox==0.1.5",
        "sed -i 's/inspect.getargspec/inspect.getfullargspec/' "
        "$(python -c 'import site; print(site.getsitepackages()[0])')/chumpy/ch.py "
        "&& python -c 'import chumpy, pytorch3d.renderer'",
        f"pip install --no-deps -e {CODE_DIR}",
    )
    .run_commands(
        *(
            f"mkdir -p $(dirname '{CHECKPOINT_DIR}/{rel}') && curl -fsSL --retry 5 "
            f"--retry-all-errors -C - -o '{CHECKPOINT_DIR}/{rel}' '{WEIGHTS_HF}/{rel}' "
            f"&& echo '{sha}  {CHECKPOINT_DIR}/{rel}' | sha256sum -c"
            for rel, sha in WEIGHTS.items()
        )
    )
    .run_commands(
        f"mkdir -p {CHECKPOINT_DIR}/body_models/smplx {CHECKPOINT_DIR}/body_models/smpl",
        *(
            f"unzip -p {MOUNT_PATH}/{SMPLX_ZIP} '{src}' > {CHECKPOINT_DIR}/body_models/smplx/{dst}"
            for dst, src in SMPLX_FILES.items()
        ),
        *(
            f"unzip -p {MOUNT_PATH}/{SMPL_ZIP} '{src}' > {CHECKPOINT_DIR}/body_models/smpl/{dst}"
            for dst, src in SMPL_FILES.items()
        ),
        volumes={MOUNT_PATH: volume()},
    )
    .run_commands(
        f"cd {CODE_DIR} && git submodule update --init third-party/DPVO",
        f"curl -fsSL --retry 5 -o /tmp/eigen.zip {EIGEN} "
        f"&& echo '{EIGEN_SHA256}  /tmp/eigen.zip' | sha256sum -c "
        f"&& unzip -q /tmp/eigen.zip -d {CODE_DIR}/third-party/DPVO/thirdparty && rm /tmp/eigen.zip",
        f"pip install '{TORCH_SCATTER}' numba==0.58.1 llvmlite==0.41.1 pypose==0.7.2 ninja==1.13.0",
        f"cd {CODE_DIR}/third-party/DPVO && CUDA_HOME=/usr/local/cuda "
        f"TORCH_CUDA_ARCH_LIST='{CUDA_ARCHS}' pip install --no-build-isolation --no-deps -e .",
        # import the compiled extensions once, so a broken build fails here
        'python -c "import torch, cuda_corr, cuda_ba, lietorch_backends, dpvo.net"',
    )
    # this module imports cv_apexes.assets, which imports cv_apexes.config
    .pip_install("pydantic==2.14.4")
)

app = modal.App("cv-apexes-gvhmr", image=image)

# Run after demo.py in its folder: the SMPL vertices of the world view, placed exactly as demo.py
# places them for its 2_global.mp4 (start at the origin, feet on the ground, facing +z), at the
# frames given, and the predicted parameters as plain arrays
EXPORT = """
import sys, numpy as np, torch
from pathlib import Path
from einops import einsum
from hmr4d.utils.smplx_utils import make_smplx
from hmr4d.utils.geo_transform import apply_T_on_points, compute_T_ayfz2ay
out, frames = Path(sys.argv[1]), [int(f) for f in sys.argv[2].split(",")]
pred = torch.load(out / "hmr4d_results.pt")
np.savez(out / "smpl_params.npz", K_fullimg=pred["K_fullimg"].numpy(),
         **{f"{space}_{key}": value.numpy() for space in ("global", "incam")
            for key, value in pred[f"smpl_params_{space}"].items()})
smplx = make_smplx("supermotion")
smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt")
J_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt")
with torch.no_grad():
    verts = smplx(**pred["smpl_params_global"]).vertices
    verts = torch.stack([torch.matmul(smplx2smpl, v) for v in verts])
    offset = einsum(J_regressor, verts[0], "j v, v i -> j i")[0]
    offset[1] = verts[:, :, [1]].min()
    verts = verts - offset
    T = compute_T_ayfz2ay(einsum(J_regressor, verts[[0]], "j v, l v i -> l j i"), inverse=True)
    verts = apply_T_on_points(verts, T)
np.savez(out / "world_verts.npz", verts=verts[frames].numpy().astype(np.float32),
         faces=np.asarray(make_smplx("smpl").faces, dtype=np.int64))
"""


def _run(args: list[str], what: str) -> None:
    """Run ``args`` in GVHMR's folder, printing its output; raise with its tail if it fails."""
    process = subprocess.run(
        args, check=False, cwd=CODE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    print(process.stdout, flush=True)
    if process.returncode != 0:
        tail = "\n".join(process.stdout.splitlines()[-25:])
        raise RuntimeError(f"{what} failed:\n{tail}")


@app.function(gpu=["L4", "A10"], cpu=4.0, timeout=1800)
def predict(video_bytes: bytes, name: str, suffix: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Recover the SMPL-X motion of the main person in a video, as ``tools/demo/demo.py``.

    Parameters
    ----------
    video_bytes
        The video file as uploaded.
    name
        Video name without extension; demo.py names its last video after it.
    suffix
        File extension of the video, such as ``.mp4``.
    settings
        demo.py's options: ``static_cam`` (skip camera tracking), ``use_dpvo`` (DPVO instead of
        SimpleVO), ``f_mm`` (full-frame focal length in mm, or ``None`` to estimate it) and
        ``verbose`` (also draw the tracked box and the 2D keypoints).

    Returns
    -------
    dict[str, Any]
        ``files``: file name to content: ``hmr4d_results.pt`` (upstream's predictions),
        ``smpl_params.npz`` (the same as arrays), ``1_incam.mp4`` (camera view),
        ``2_global.mp4`` (world view), ``<name>_3_incam_global_horiz.mp4`` (both),
        ``<name>_global.glb`` (the world-view mesh, animated, for a 3D viewer) and, with
        ``verbose``, ``bbx_xyxy_video_overlay.mp4`` and ``vitpose_video_overlay.mp4``.
        ``stats``: ``frames``, ``gpu``, ``seconds`` (demo.py, from loading to the rendered videos)
        and ``export_seconds``.
    """
    import tempfile
    import time
    from pathlib import Path

    import torch

    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / f"{name}{suffix}"
        video.write_bytes(video_bytes)
        args = ["python", "tools/demo/demo.py", "--video", str(video), "--output_root", tmp]
        if settings["static_cam"]:
            args.append("--static_cam")
        if settings["use_dpvo"]:
            args.append("--use_dpvo")
        if settings["f_mm"]:
            args += ["--f_mm", str(int(settings["f_mm"]))]
        if settings["verbose"]:
            args.append("--verbose")
        print(" ".join(args), flush=True)
        begin = time.perf_counter()
        _run(args, "GVHMR")
        seconds = time.perf_counter() - begin

        out = Path(tmp) / name
        num_frames = len(torch.load(out / "hmr4d_results.pt")["smpl_params_global"]["transl"])
        count = int(
            np.clip(round(num_frames / GVHMR_FPS * GLB_FPS), 1, min(GLB_MAX_FRAMES, num_frames))
        )
        frames = np.linspace(0, num_frames - 1, count).round().astype(int)
        _run(["python", "-c", EXPORT, str(out), ",".join(map(str, frames))], "Export")
        world = np.load(out / "world_verts.npz")
        files = {
            file: (out / file).read_bytes()
            for file in (
                "hmr4d_results.pt",
                "smpl_params.npz",
                "1_incam.mp4",
                "2_global.mp4",
                f"{name}_3_incam_global_horiz.mp4",
            )
        }
        for file in ("bbx_xyxy_video_overlay.mp4", "vitpose_video_overlay.mp4"):
            if (out / "preprocess" / file).exists():
                files[file] = (out / "preprocess" / file).read_bytes()
        files[f"{name}_global.glb"] = animated_glb(
            world["verts"], world["faces"], count * GVHMR_FPS / num_frames
        )
        export_seconds = time.perf_counter() - begin - seconds
    stats = {
        "frames": num_frames,
        "gpu": torch.cuda.get_device_name(),
        "seconds": seconds,
        "export_seconds": export_seconds,
    }
    return {"files": files, "stats": stats}
