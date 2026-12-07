"""GPU side of ExMR: only the reconstruction runs on Modal."""

import json
from typing import Any

import modal
import numpy as np

from cv_apexes.assets import MANO_ZIP, MOUNT_PATH, SMPLX_ZIP, volume

REPO = "https://github.com/twehrbein/ExMR"
REVISION = "eac72e47339b404c0443f5fb323412e2ce432410"  # v0.1.5 plus a README-only commit
CODE_DIR = "/opt/ExMR"
CHECKPOINT_DIR = "/weights/exmr"
# HaMeR and Sapiens2 at the versions ExMR was evaluated with, installed without their training
# dependencies as in ExMR's docs/INSTALL.md
HAMER = "git+https://github.com/geopavlakos/hamer.git@3a01849f4148352e9260b69bf28b65d1671a4905"
SAPIENS2 = (
    "git+https://github.com/facebookresearch/sapiens2.git@7e5bae88456ac418ff0e58e74106c9fe192055d4"
)
# nvdiffrast 0.4.0 prebuilt for exactly torch 2.8.0 + CUDA 12.8 (MiroPsota/torch_packages_builder,
# as the ExMR Hugging Face Space uses). The ExMR authors' wheel needs a newer libstdc++ than
# Debian bookworm's (CXXABI_1.3.15). pip checks the hash.
NVDIFFRAST = (
    "https://github.com/MiroPsota/torch_packages_builder/releases/download/"
    "nvdiffrast-0.4.0%2B253ac4f/nvdiffrast-0.4.0%2B253ac4fpt2.8.0cu128-cp312-cp312-linux_x86_64.whl"
    "#sha256=28ae76fa980d835cd08a841ffc647ced890539c0e336a3cd9e7f3e77e2fc15d7"
)

# Model files at the revisions of ExMR's tools/download_models.py: (URL, path in CHECKPOINT_DIR).
# YOLO11x and DPVO, which only the "accurate" mode uses by default, are added further down.
EXMR_HF = "https://huggingface.co/twehrbein/ExMR/resolve/8debd2e34262fcc63384f7e04d39ca784b0aec21"
SAPIENS2_HF = (
    "https://huggingface.co/facebook/sapiens2-pose-1b/resolve/"
    "f5fed8b97b99698d5eea1d14ff0855d0b4c3f000"
)
HAMER_HF = (
    "https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/"
    "aabc78ee4fd1f1ccf1a55fdd4225bf84df0e680a/_DATA"
)
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0"
PUBLIC_FILES = (
    (f"{EXMR_HF}/exmr.safetensors", "exmr/exmr.safetensors"),
    (f"{EXMR_HF}/config.json", "exmr/config.json"),
    (f"{EXMR_HF}/rtmw-x_384x288_fp16.onnx", "rtmw/rtmw-x_384x288_fp16.onnx"),
    (f"{SAPIENS2_HF}/sapiens2_1b_pose.safetensors", "sapiens2/sapiens2_1b_pose.safetensors"),
    (f"{HAMER_HF}/hamer_ckpts/checkpoints/hamer.ckpt", "hamer/hamer_ckpts/checkpoints/hamer.ckpt"),
    (f"{HAMER_HF}/hamer_ckpts/model_config.yaml", "hamer/hamer_ckpts/model_config.yaml"),
    (f"{HAMER_HF}/hamer_ckpts/dataset_config.yaml", "hamer/hamer_ckpts/dataset_config.yaml"),
    (f"{HAMER_HF}/data/mano_mean_params.npz", "hamer/data/mano_mean_params.npz"),
    (f"{YOLO_URL}/yolo11m.pt", "yolo/yolo11m.pt"),
)
YOLO11M_SHA256 = "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"
# SAM 3D Body is gated: the Hugging Face token of an approved account is needed
SAM3D_HF = (
    "https://huggingface.co/facebook/sam-3d-body-dinov3/resolve/"
    "11aaa346c7204874a1cbafe3d39a979080b2c55a"
)
GATED_FILES = tuple(
    (f"{SAM3D_HF}/{name}", f"sam-3d-body-dinov3/{name}")
    for name in ("model.ckpt", "model_config.yaml", "assets/mhr_model.pt")
)

# The modes of ExMR's tools/demo.py: person detector, 2D keypoints and camera motion
MODES = {
    "fast": {
        "detector": "yolo11m",
        "pose_backend": "rtmw",
        "sapiens2_resolution": "448x336",
        "vo": "simplevo",
    },
    "balanced": {
        "detector": "yolo11m",
        "pose_backend": "sapiens2",
        "sapiens2_resolution": "448x336",
        "vo": "simplevo",
    },
    "accurate": {
        "detector": "yolo11x",
        "pose_backend": "sapiens2",
        "sapiens2_resolution": "1024x768",
        "vo": "dpvo",
    },
}
# The choices for each part of a mode, as ExMR's Options checks them; the first is its default
PARTS = {
    "detector": ("yolo11m", "yolo11x"),
    "pose_backend": ("sapiens2", "rtmw"),
    "sapiens2_resolution": ("448x336", "576x432", "1024x768"),
    "vo": ("simplevo", "dpvo"),
}
SMOOTHING = ("global", "both", "none")  # temporal smoothing of the output; "global" is the default

# YOLO11x and DPVO. DPVO is built from the submodule pinned in ExMR, with ExMR's patch for torch
# >= 2.7, following ExMR's docs/INSTALL.md: Eigen 3.4.0, torch-scatter, numba and pypose, compiled
# with nvcc 12.8 from NVIDIA's Debian 12 repository at the CUDA versions torch 2.8.0+cu128 ships.
# The dev packages provide the cuBLAS, cuSPARSE and cuSOLVER headers that torch's own headers include.
YOLO11X_SHA256 = "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24"
CUDA_KEYRING = (
    "https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/"
    "cuda-keyring_1.1-1_all.deb"
)
CUDA_KEYRING_SHA256 = "e7f219eab6fe4819cdb5c15b98233dc3420302d9c00883219cd3d896857cf48d"
CUDA_PACKAGES = (
    "cuda-nvcc-12-8=12.8.93-1",
    "cuda-nvvm-12-8=12.8.93-1",
    "cuda-crt-12-8=12.8.93-1",
    "cuda-cudart-dev-12-8=12.8.90-1",
    "cuda-cudart-12-8=12.8.90-1",
    "cuda-driver-dev-12-8=12.8.90-1",
    "cuda-cccl-12-8=12.8.90-1",
    "libcublas-dev-12-8=12.8.4.1-1",
    "libcublas-12-8=12.8.4.1-1",
    "libcusparse-dev-12-8=12.5.8.93-1",
    "libcusparse-12-8=12.5.8.93-1",
    "libcusolver-dev-12-8=11.7.3.90-1",
    "libcusolver-12-8=11.7.3.90-1",
)
CUDA_HOME = "/usr/local/cuda-12.8"
CUDA_ARCHS = "8.6;8.9"  # A10 and L4, the GPUs of predict below
EIGEN = "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip"
EIGEN_SHA256 = "eba3f3d414d2f8cba2919c78ec6daab08fc71ba2ba4ae502b7e5d4d99fc02cda"
TORCH_SCATTER = (
    "https://data.pyg.org/whl/torch-2.8.0%2Bcu128/"
    "torch_scatter-2.1.2%2Bpt28cu128-cp312-cp312-linux_x86_64.whl"
    "#sha256=372005c58c8ab7a96c8e971abe008bfbe5933f5c526d5d3419a48482381d1d47"
)
DPVO_DIR = f"{CODE_DIR}/third_party/DPVO"


def _curl(url: str, rel: str, header: str = "") -> str:
    """Shell command that downloads ``url`` to ``CHECKPOINT_DIR/rel``, resuming and retrying."""
    dest = f"{CHECKPOINT_DIR}/{rel}"
    return (
        f"mkdir -p $(dirname {dest}) && "
        f"curl -fsSL --retry 5 --retry-all-errors -C - {header} -o {dest} '{url}'"
    )


# Everything is downloaded and checked while the image is built (CPU), so GPU time is spent only
# on the video. curl resumes and retries, because a plain download of a large file was cut short
# once. download_models.py then checks every file against the SHA256 that ExMR was tested with,
# unpacks SMPL-X and converts MANO from the registration-only zips on the assets volume, and
# stores the pinned DINOv3 code that SAM 3D Body loads through torch.hub.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ffmpeg", "libturbojpeg0", "libgl1", "libegl1")
    .pip_install(
        "torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION} "
        "&& git submodule update --init third_party/sam-3d-body",
        # Debian's libjpeg-turbo is 2.1, which PyTurboJPEG 2.x refuses; 1.8.3 has the same API
        # for what ExMR uses (as in the ExMR Hugging Face Space)
        f"cd {CODE_DIR} && sed -i '/^PyTurboJPEG==/d' requirements.txt constraints.txt "
        "&& pip install -r requirements.txt -c constraints.txt PyTurboJPEG==1.8.3",
        f"pip install --no-deps {HAMER} {SAPIENS2} '{NVDIFFRAST}'",
        f"pip install --no-deps -e {CODE_DIR}",
        # ONNX Runtime's exhaustive cuDNN search for RTMW ("fast" mode) can collide with the
        # tracker's CUDA stream capture and crash; the heuristic search avoids it
        f"cd {CODE_DIR}/exmr/preprocessing/keypoints && sed -i "
        """'s/{"device_id": device_id}/{"device_id": device_id, "cudnn_conv_algo_search": """
        """"HEURISTIC"}/' rtmw.py && grep -q HEURISTIC rtmw.py""",
    )
    .run_commands(
        *(_curl(url, rel) for url, rel in PUBLIC_FILES),
        f"echo '{YOLO11M_SHA256}  {CHECKPOINT_DIR}/yolo/yolo11m.pt' | sha256sum -c",
    )
    .run_commands(
        *(_curl(url, rel, '-H "Authorization: Bearer $HF_TOKEN"') for url, rel in GATED_FILES),
        secrets=[modal.Secret.from_name("huggingface")],
    )
    .env(
        {
            "EXMR_CHECKPOINT_DIR": CHECKPOINT_DIR,
            "TORCH_HOME": "/weights/torch",
            "PYOPENGL_PLATFORM": "egl",  # HaMeR imports pyrender; nothing is drawn with OpenGL
        }
    )
    .run_commands(
        f"cd {CODE_DIR} && python tools/download_models.py --verify "
        "--only exmr smplx mano sapiens2 rtmw sam3d hamer "
        f"--smplx_zip {MOUNT_PATH}/{SMPLX_ZIP} --mano_zip {MOUNT_PATH}/{MANO_ZIP}",
        volumes={MOUNT_PATH: volume()},
    )
    # YOLO11x and DPVO come after the rest, so that adding them left the layers above cached
    .run_commands(
        f"curl -fsSL -o /tmp/keyring.deb {CUDA_KEYRING} "
        f"&& echo '{CUDA_KEYRING_SHA256}  /tmp/keyring.deb' | sha256sum -c "
        "&& dpkg -i /tmp/keyring.deb && rm /tmp/keyring.deb",
        "apt-get update && apt-get install -y --no-install-recommends " + " ".join(CUDA_PACKAGES),
    )
    .run_commands(
        f"cd {CODE_DIR} && git submodule update --init third_party/DPVO "
        "&& git -C third_party/DPVO apply ../patches/DPVO-torch2.7.patch",
        f"curl -fsSL --retry 5 -o /tmp/eigen.zip {EIGEN} "
        f"&& echo '{EIGEN_SHA256}  /tmp/eigen.zip' | sha256sum -c "
        f"&& python -m zipfile -e /tmp/eigen.zip {DPVO_DIR}/thirdparty && rm /tmp/eigen.zip",
        f"pip install '{TORCH_SCATTER}' numba==0.68.0 llvmlite==0.50.0 pypose==0.7.2 "
        f"ninja==1.13.0 -c {CODE_DIR}/constraints.txt",
        f"cd {CODE_DIR} && CUDA_HOME={CUDA_HOME} TORCH_CUDA_ARCH_LIST='{CUDA_ARCHS}' "
        "pip install --no-build-isolation --no-deps -e third_party/DPVO",
        # import the compiled extensions and DPVO's network once, so a broken build fails here
        # (dpvo.dpvo itself puts a tensor on the GPU when imported; the builder has none)
        'python -c "import torch, cuda_corr, cuda_ba, lietorch_backends, dpvo.net"',
    )
    .run_commands(
        _curl(f"{YOLO_URL}/yolo11x.pt", "yolo/yolo11x.pt"),
        f"echo '{YOLO11X_SHA256}  {CHECKPOINT_DIR}/yolo/yolo11x.pt' | sha256sum -c",
        # DPVO's weights come from a zip on Dropbox; the script checks them (and both YOLO files)
        f"cd {CODE_DIR} && python tools/download_models.py --verify --only yolo dpvo",
    )
    # this module imports cv_apexes.assets, which imports cv_apexes.config
    .pip_install("pydantic==2.14.4")
)

# The 3D viewer's animation: the world-frame mesh at about this frame rate, at most this many frames
# (about 250 kB each), so that the GLB of a 10 s clip stays under 40 MB
GLB_FPS = 15
GLB_MAX_FRAMES = 150
ARRAY_BUFFER, ELEMENT_BUFFER = 34962, 34963  # glTF buffer view targets
# scale of the hidden frames: Babylon.js (gr.Model3D) drops a node animated to exactly 0 for good
HIDDEN = 1e-5


def animated_glb(verts: np.ndarray, faces: np.ndarray, fps: float) -> bytes:
    """Write a mesh sequence as a looping glTF animation (binary GLB) on a ground plane.

    Each frame is its own mesh node; a step animation of the node scales shows one at a time
    (the others shrink to ``HIDDEN``), which glTF viewers play more reliably than hundreds of
    morph targets.

    Parameters
    ----------
    verts
        ``(T, V, 3)`` vertices in a y-up frame with the ground at y = 0, in meters.
    faces
        ``(F, 3)`` triangle vertex indices.
    fps
        Frame rate of ``verts``.

    Returns
    -------
    bytes
        The GLB file.
    """
    verts = np.ascontiguousarray(verts, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.uint32)
    num_frames = len(verts)
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def add(array: np.ndarray, kind: str, target: int | None = None, bounds: bool = False) -> int:
        component = 5125 if array.dtype == np.uint32 else 5126  # UNSIGNED_INT or FLOAT
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": array.nbytes}
        if target is not None:
            view["target"] = target
        blob.extend(array.tobytes())
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append(view)
        accessor = {
            "bufferView": len(views) - 1,
            "componentType": component,
            "count": len(array),
            "type": kind,
        }
        if bounds:  # required for positions and animation times
            accessor["min"] = np.atleast_1d(array.min(axis=0)).tolist()
            accessor["max"] = np.atleast_1d(array.max(axis=0)).tolist()
        accessors.append(accessor)
        return len(accessors) - 1

    # per-vertex normals: the area-weighted normals of the faces around each vertex
    corners = verts[:, faces]  # (T, F, 3, 3)
    face_normals = np.cross(
        corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0]
    )
    normals = np.zeros((verts.shape[1], num_frames, 3), dtype=np.float32)  # vertex axis first
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals.transpose(1, 0, 2))
    normals = normals.transpose(1, 0, 2)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)

    indices = add(faces.reshape(-1), "SCALAR", ELEMENT_BUFFER)
    meshes, nodes = [], []
    for t in range(num_frames):
        position = add(verts[t], "VEC3", ARRAY_BUFFER, bounds=True)
        normal = add(normals[t], "VEC3", ARRAY_BUFFER)
        primitive = {"attributes": {"POSITION": position, "NORMAL": normal}, "indices": indices}
        meshes.append({"primitives": [{**primitive, "material": 0}]})
        nodes.append({"mesh": t, "scale": [1.0 if t == 0 else HIDDEN] * 3})

    # a ground square under the whole motion, facing up
    low, high = verts[..., [0, 2]].min(axis=(0, 1)) - 1.0, verts[..., [0, 2]].max(axis=(0, 1)) + 1.0
    ground = np.array(
        [[low[0], 0, low[1]], [low[0], 0, high[1]], [high[0], 0, high[1]], [high[0], 0, low[1]]],
        dtype=np.float32,
    )
    ground_position = add(ground, "VEC3", ARRAY_BUFFER, bounds=True)
    ground_normal = add(np.array([[0, 1, 0]] * 4, dtype=np.float32), "VEC3", ARRAY_BUFFER)
    ground_indices = add(np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32), "SCALAR", ELEMENT_BUFFER)
    meshes.append(
        {
            "primitives": [
                {
                    "attributes": {"POSITION": ground_position, "NORMAL": ground_normal},
                    "indices": ground_indices,
                    "material": 1,
                }
            ]
        }
    )
    nodes.append({"mesh": num_frames})

    # frame t is shown from t / fps to (t + 1) / fps: one more key holds the last frame
    times = add(np.arange(num_frames + 1, dtype=np.float32) / fps, "SCALAR", bounds=True)
    samplers, channels = [], []
    for t in range(num_frames):
        scale = np.full((num_frames + 1, 3), HIDDEN, dtype=np.float32)
        scale[t] = 1.0
        if t == num_frames - 1:
            scale[num_frames] = 1.0
        samplers.append({"input": times, "output": add(scale, "VEC3"), "interpolation": "STEP"})
        channels.append({"sampler": t, "target": {"node": t, "path": "scale"}})

    def material(name: str, color: list[float]) -> dict:
        pbr = {"baseColorFactor": color, "metallicFactor": 0.0, "roughnessFactor": 0.8}
        return {"name": name, "pbrMetallicRoughness": pbr, "doubleSided": True}

    gltf = {
        "asset": {"version": "2.0", "generator": "cv-apexes"},
        "scene": 0,
        "scenes": [{"nodes": list(range(num_frames + 1))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [
            material("body", [0.3, 0.5, 0.85, 1.0]),
            material("ground", [0.35] * 3 + [1.0]),
        ],
        "animations": [{"name": "motion", "samplers": samplers, "channels": channels}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    header = json.dumps(gltf, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    length = 12 + 8 + len(header) + 8 + len(blob)
    return b"".join(
        [
            np.array([0x46546C67, 2, length], dtype="<u4").tobytes(),  # "glTF", version 2
            np.array([len(header), 0x4E4F534A], dtype="<u4").tobytes(),  # JSON chunk
            header,
            np.array([len(blob), 0x004E4942], dtype="<u4").tobytes(),  # BIN chunk
            bytes(blob),
        ]
    )


app = modal.App("cv-apexes-exmr", image=image)

with image.imports():
    import logging
    import tempfile
    import time
    from pathlib import Path

    import torch
    from exmr.assets import Assets
    from exmr.body_models.smplx_model import SmplxModel
    from exmr.pipeline import Options, run_video


@app.function(gpu=["L4", "A10"], cpu=4.0, timeout=1800)
def predict(video_bytes: bytes, name: str, suffix: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the SMPL-X body, hand and foot motion of the main person in a video.

    Parameters
    ----------
    video_bytes
        The video file as uploaded.
    name
        Video name without extension; the output files are named after it.
    suffix
        File extension of the video, such as ``.mp4``.
    settings
        Keyword arguments of ExMR's ``Options``, which checks them: the parts of a mode
        (``detector``, ``pose_backend``, ``sapiens2_resolution``, ``vo``; see ``PARTS``),
        ``static_cam``, ``snap_to_ground``, ``f_mm``, ``start``, ``end``, ``fps30``,
        ``export_fps`` and ``smoothing``. The videos are always rendered and the frames not kept.

    Returns
    -------
    dict[str, Any]
        ``files``: file name to content for ``results.npz``, ``<name>_amass.npz``,
        ``<name>.bvh``, ``<name>_incam.mp4`` (camera view), ``<name>_global.mp4`` (world view)
        and ``<name>_global.glb`` (the world-frame mesh, animated, for a 3D viewer).
        ``stats``: ``gpu``, ``seconds`` (ExMR's run, from model loading to the rendered videos)
        and ``peak_memory_gb`` (PyTorch's peak; RTMW runs in ONNX Runtime, outside of it).
    """
    logging.basicConfig(format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("exmr").setLevel(logging.INFO)
    options = Options(**settings, render=True, keep_frames=False)
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / f"{name}{suffix}"
        video.write_bytes(video_bytes)
        out_dir = Path(tmp) / "out"
        begin = time.perf_counter()
        results = run_video(video, out_dir, options)
        seconds = time.perf_counter() - begin
        names = ["results.npz", f"{name}_amass.npz", f"{name}.bvh"]
        names += [f"{name}_incam.mp4", f"{name}_global.mp4"]
        files = {file: (out_dir / file).read_bytes() for file in names}
    stats = {
        "gpu": torch.cuda.get_device_name(),
        "seconds": seconds,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
    }

    # the world-frame mesh for the 3D viewer, at about GLB_FPS
    num_frames, fps = len(results["smplx_global"]["transl"]), results["fps"]
    count = int(np.clip(round(num_frames / fps * GLB_FPS), 1, min(GLB_MAX_FRAMES, num_frames)))
    frames = np.linspace(0, num_frames - 1, count).round().astype(int)
    smplx = SmplxModel(Assets().smplx)
    with torch.no_grad():
        verts = smplx(**{k: v[frames] for k, v in results["smplx_global"].items()})
    files[f"{name}_global.glb"] = animated_glb(
        verts.numpy(), smplx.faces.numpy(), count * fps / num_frames
    )
    return {"files": files, "stats": stats}
