"""GPU side of 4K4World: upstream's infer.py runs on Modal, its files come back."""

import modal
import numpy as np

from cv_apexes.config import load_config

REPO = "https://github.com/weiyixue999/4K4World"
REVISION = "5ae653ca08d6b80abd1c52471e689e86fdcb83f0"  # the commit of the trial
CODE_DIR = "/opt/4K4World"
# The released configuration and the 17 module checkpoints, checked by upstream's
# checkpoint_manifest.json below
WEIGHTS_REPO = "WEIYIXUE/4K4World"
WEIGHTS_REVISION = "e077b30e44c0ffd9e7de98e0a2c36d885e86424b"
# FlexGEMM, the sparse convolution, at the commit upstream's installer pins
FLEX_GEMM = "https://github.com/JeffreyXiang/FlexGEMM.git"
FLEX_GEMM_REVISION = "6dd94a859c26ee8246888502eada3dd8ad85532e"
CUDA_ARCHS = "8.0;8.9;9.0"  # A100, L40S and H100

# Upstream's options and defaults (infer.py and README.md); the trial ran all of them as they are
POSE_MODELS = ("colmap", "da3", "pi3x")
DEPTH_MODELS = ("unimatch", "da3", "pi3x")
FOV_MODES = ("three-base", "none", "expand", "folded")
IMAGE_MODES = ("resize", "crop")
CONFIGS = {"4K": "configs/4k.json", "2K": "configs/2k.json"}
DEFAULT_EXPAND_FACTOR = 2.0
DEFAULT_FRAMES = 120
DEFAULT_FPS = 24
DEFAULT_THREADS = 4
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}

# The 3D view gets the Gaussians as a .splat file (32 bytes each, without the view-dependent
# color): about 50 MB for the 1.6 million of the trial, where gaussians.ply is about 400 MB
VIEWER_MAX_SPLATS = 3_000_000
SH_C0 = 0.28209479177387814

# Triton compiles and FlexGEMM autotunes its kernels for each new resolution (about a minute in
# the trial), and torch builds the refinement's CUDA kernel on first use; all three are kept on
# this volume across runs
CACHE_DIR = "/cache"
cache = modal.Volume.from_name(
    "cv-apexes-fk4world-cache",
    create_if_missing=True,
    environment_name=load_config().modal.environment,
)

# Upstream validated Python 3.10, torch 2.6.0+cu124 and requirements-4k.txt; Modal 1.7 no longer
# builds 3.10, so this is 3.11 with the same pins, and huggingface_hub 1.33.0 as in the trial.
# gsplat's PyPI wheel compiles its CUDA code at the first render, and its prebuilt wheels stop at
# torch 2.4, so it is built here from the source release, as FlexGEMM is, with the nvcc of the
# CUDA 12.4 development image. Weights go into the image: 4K4World's from Hugging Face, and
# UniMatch (ReSplat), DA3 and Pi3X with upstream's support/download_pretrained.py, which pins each
# revision and checks each SHA256.
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    # tzdata, pulled in by ffmpeg, otherwise asks for a time zone and the build hangs; Modal's
    # Python was built with clang and names it for C extensions, but the image has gcc
    .env({"DEBIAN_FRONTEND": "noninteractive", "TZ": "Etc/UTC", "CC": "gcc", "CXX": "g++"})
    .apt_install("git", "curl", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential")
    .pip_install(
        "torch==2.6.0", "torchvision==0.21.0", index_url="https://download.pytorch.org/whl/cu124"
    )
    .run_commands(
        f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}",
        f"pip install -r {CODE_DIR}/support/environment/requirements-4k.txt "
        "huggingface_hub==1.33.0 'setuptools>=68' wheel",
    )
    .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": CUDA_ARCHS, "MAX_JOBS": "8"})
    .run_commands(
        "pip uninstall -y gsplat && pip install --no-build-isolation --no-binary gsplat "
        "gsplat==1.5.3",
        f"git clone {FLEX_GEMM} /opt/FlexGEMM && cd /opt/FlexGEMM && git checkout "
        f"{FLEX_GEMM_REVISION} && pip install --no-build-isolation /opt/FlexGEMM",
        f"pip install --no-deps -e {CODE_DIR}",
        # a broken build fails here; importing them needs a GPU, so the compiled extensions are
        # only looked for
        "cd $(python -c 'import site; print(site.getsitepackages()[0])') "
        "&& ls gsplat/csrc*.so flex_gemm/kernels/cuda*.so",
    )
    .run_commands(
        f'cd {CODE_DIR} && python -c "from huggingface_hub import snapshot_download; '
        f"snapshot_download('{WEIGHTS_REPO}', revision='{WEIGHTS_REVISION}', local_dir='.', "
        "allow_patterns=['config.json', 'checkpoint_manifest.json', 'weights/reconstruction/*', "
        "'third_party/weights/unimatch/*', 'third_party_checkpoints.json'])\"",
        f'cd {CODE_DIR} && python -c "import hashlib, json; from pathlib import Path; '
        "bad = [p for p, e in json.loads(Path('checkpoint_manifest.json').read_text()).items() "
        "if hashlib.sha256(Path(p).read_bytes()).hexdigest() != e['sha256']]; "
        'assert not bad, bad"',
        f"cd {CODE_DIR} && python support/download_pretrained.py --all",
    )
    .env(
        {
            "TRITON_CACHE_DIR": f"{CACHE_DIR}/triton",
            "FLEX_GEMM_AUTOTUNE_CACHE_PATH": f"{CACHE_DIR}/flex_gemm_autotune.json",
            "TORCH_EXTENSIONS_DIR": f"{CACHE_DIR}/torch_extensions",
        }
    )
    # this module imports cv_apexes.config
    .pip_install("pydantic==2.14.4")
)

app = modal.App("cv-apexes-fk4world", image=image)

# Runs infer.py's main() as the command line does, and records what infer.py computes but does
# not save: every input camera as the reconstruction placed it (the frame of gaussians.ply), the
# base view the videos render from, and the time of each stage
DRIVER = """
import json, sys, time
from importlib import import_module
from pathlib import Path

import torch

sys.path.insert(0, ".")
import infer

out, argv = Path(sys.argv[1]), sys.argv[2:]
record = {"timings": {}}
timings = record["timings"]


def timed(name, function):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            timings[name] = timings.get(name, 0.0) + time.perf_counter() - start
    return wrapper


def capture(batch, scene, view, resolution, image_mode):
    intrinsic, height, width = render_camera(batch, scene, view, resolution, image_mode)
    record.update(
        c2w=batch["x_c2w"][0].float().cpu().tolist(),
        base=int(view),
        intrinsic=intrinsic.float().cpu().reshape(-1).tolist(),
        height=int(height),
        width=int(width),
        names=[frame["original_filename"] for frame in scene.frames],
        yaw=[float(y) for y in scene.context_yaw_degrees],
    )
    return intrinsic, height, width


preprocess = import_module("4k4World.datasets.preprocess_images")
preprocess.prepare_scene = timed("cameras", preprocess.prepare_scene)
infer.build_engine = timed("load", infer.build_engine)
infer.write_video = timed("videos", infer.write_video)
render_camera = infer.render_camera
infer.render_camera = capture
torch.cuda.reset_peak_memory_stats()
sys.argv = ["infer.py", *argv]
start = time.perf_counter()
infer.main()
timings["total"] = time.perf_counter() - start
record["gpu"] = torch.cuda.get_device_name()
record["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
(out / "cameras.json").write_text(json.dumps(record))
"""


def ply_to_splat(ply: bytes, max_splats: int = VIEWER_MAX_SPLATS) -> tuple[bytes, np.ndarray]:
    """Convert a 3D Gaussian PLY to the .splat format, most visible Gaussians first.

    Parameters
    ----------
    ply
        A binary little-endian PLY of float properties, as upstream's ``save_ply`` writes:
        position, normal, ``f_dc_*``, ``f_rest_*``, logit opacity, log scales and a ``wxyz``
        rotation.
    max_splats
        Keep at most this many, the largest and most opaque.

    Returns
    -------
    tuple[bytes, np.ndarray]
        The .splat file (per Gaussian: float32 position and scale, uint8 RGBA and rotation) and
        the positions ``(N, 3)`` of all Gaussians.
    """
    end = ply.index(b"end_header\n") + len(b"end_header\n")
    header = ply[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError("Expected a binary little-endian PLY.")
    count = next(int(line.split()[2]) for line in header if line.startswith("element vertex"))
    names = [line.split()[2] for line in header if line.startswith("property float")]
    data = np.frombuffer(ply, dtype=np.float32, count=count * len(names), offset=end)
    data = data.reshape(count, len(names))
    column = {name: i for i, name in enumerate(names)}

    def take(*keys: str) -> np.ndarray:
        return data[:, [column[k] for k in keys]]

    xyz = take("x", "y", "z")
    scale = np.exp(take("scale_0", "scale_1", "scale_2"))
    alpha = 1 / (1 + np.exp(-take("opacity")[:, 0]))
    rgb = 0.5 + SH_C0 * take("f_dc_0", "f_dc_1", "f_dc_2")
    rotation = take("rot_0", "rot_1", "rot_2", "rot_3")
    rotation /= np.linalg.norm(rotation, axis=1, keepdims=True).clip(1e-12)
    keep = np.isfinite(xyz).all(1) & np.isfinite(scale).all(1) & np.isfinite(alpha)
    order = np.flatnonzero(keep)
    importance = scale[order].prod(1) * alpha[order]
    order = order[np.argsort(-importance, kind="stable")][:max_splats]

    splat = np.zeros(
        len(order), dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)]
    )
    splat["p"] = xyz[order]
    splat["s"] = scale[order]
    color = np.concatenate([rgb[order], alpha[order, None]], axis=1)
    splat["c"] = (color * 255).round().clip(0, 255)
    splat["r"] = (rotation[order] * 128 + 128).round().clip(0, 255)
    return splat.tobytes(), xyz


def viewer_camera(cameras: dict, xyz: np.ndarray) -> dict:
    """Place the 3D view's camera at the base view, looking at the middle of the scene.

    The view draws the Gaussians turned half a circle about x, from upstream's OpenCV convention
    (y down, z forward) to three.js's (y up, the camera looking down -z), so the camera is turned
    the same way.

    Returns
    -------
    dict
        ``position``, ``target`` and ``up`` in the view's frame, and ``fov`` (vertical, degrees).
    """
    c2w = np.asarray(cameras["c2w"])[cameras["base"]]
    rotation, center = c2w[:3, :3], c2w[:3, 3]
    intrinsic = np.asarray(cameras["intrinsic"])
    fy = intrinsic[4] if len(intrinsic) == 9 else intrinsic[1]
    # the median depth of the Gaussians in front of the camera, along its axis
    depth = (xyz - center) @ rotation[:, 2]
    ahead = depth[np.isfinite(depth) & (depth > 0)]
    distance = float(np.median(ahead)) if ahead.size else 1.0
    flip = np.array([1.0, -1.0, -1.0])
    return {
        "position": (center * flip).round(5).tolist(),
        "target": ((center + rotation[:, 2] * distance) * flip).round(5).tolist(),
        "up": ((rotation @ [0.0, -1.0, 0.0]) * flip).round(5).tolist(),
        "fov": round(float(np.degrees(2 * np.arctan(cameras["height"] / (2 * fy)))), 3),
    }


@app.function(
    gpu=["L40S", "A100-80GB"], cpu=8, memory=65536, timeout=1800, volumes={CACHE_DIR: cache}
)
def predict(images: dict[str, bytes], scene_json: bytes | None, settings: dict) -> dict:
    """Reconstruct 3D Gaussians from 3 to 9 photos of one scene, as upstream's infer.py.

    Parameters
    ----------
    images
        File name to the photo's bytes.
    scene_json
        For posed input: upstream's ``scene.json``, whose frames name the photos as
        ``context/<file name>``. ``None`` estimates the cameras from the photos.
    settings
        infer.py's options: ``config`` (a key of ``CONFIGS``), ``pose_model``, ``depth_model``,
        ``iterations``, ``base`` (a file name or ``None``), ``fov_mode``, ``expand_factor``,
        ``image_mode``, ``frames``, ``fps``, ``threads`` and ``skip_video``.

    Returns
    -------
    dict
        ``files``: ``gaussians.ply``, ``interpolation.mp4`` and ``spiral.mp4`` (unless skipped),
        ``gaussians.splat`` for the 3D view, ``cameras.json`` and ``log.txt``. ``result``:
        infer.py's summary line (voxels, the pose model it used, the base image and so on).
        ``viewer``: the 3D view's camera, as ``viewer_camera``. ``stats``: ``count`` (Gaussians),
        ``timings``, ``gpu`` and ``peak_memory_gb``.
    """
    import json
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        out = work / "out"
        out.mkdir()
        if scene_json is None:
            source = work / "images"
            source.mkdir()
            for name, content in images.items():
                (source / name).write_bytes(content)
            mode = ["--input-mode", "unposed", "--pose-model", settings["pose_model"]]
        else:
            source = work / "scene"
            (source / "context").mkdir(parents=True)
            for name, content in images.items():
                (source / "context" / name).write_bytes(content)
            (source / "scene.json").write_bytes(scene_json)
            mode = ["--input-mode", "posed"]
        argv = [
            "--input",
            str(source),
            "--output",
            str(out),
            "--config",
            CONFIGS[settings["config"]],
            *mode,
            "--depth-model",
            settings["depth_model"],
            "--iterations",
            str(settings["iterations"]),
            "--fov-mode",
            settings["fov_mode"],
            "--expand-factor",
            str(settings["expand_factor"]),
            "--image-mode",
            settings["image_mode"],
            "--frames",
            str(settings["frames"]),
            "--fps",
            str(settings["fps"]),
            "--threads",
            str(settings["threads"]),
            *(["--base", settings["base"]] if settings["base"] else []),
            *(["--skip-video"] if settings["skip_video"] else []),
        ]
        (work / "driver.py").write_text(DRIVER)
        process = subprocess.Popen(
            ["python", str(work / "driver.py"), str(out), *argv],
            cwd=CODE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines = []
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
        process.wait()
        cache.commit()
        log = "".join(lines)
        if process.returncode:
            # the last lines hold the error
            raise RuntimeError("infer.py failed:\n" + "".join(lines[-30:]))

        result = next(
            (json.loads(line) for line in reversed(lines) if line.startswith('{"scene"')), {}
        )
        cameras = json.loads((out / "cameras.json").read_text())
        ply = (out / "gaussians.ply").read_bytes()
        splat, xyz = ply_to_splat(ply)
        files = {
            "gaussians.ply": ply,
            "gaussians.splat": splat,
            "cameras.json": (out / "cameras.json").read_bytes(),
            "log.txt": log.encode(),
        }
        for video in ("interpolation.mp4", "spiral.mp4"):
            if (out / video).exists():
                files[video] = (out / video).read_bytes()
        return {
            "files": files,
            "result": result,
            "viewer": viewer_camera(cameras, xyz),
            "stats": {
                "count": len(xyz),
                "timings": cameras["timings"],
                "gpu": cameras["gpu"],
                "peak_memory_gb": cameras["peak_memory_gb"],
            },
        }
