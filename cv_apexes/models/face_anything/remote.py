"""GPU side of Face Anything: upstream's run_inference.py runs on Modal, its files come back."""

import io
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import modal
import numpy as np

REPO = "https://github.com/kocasariumut/FaceAnything"
REVISION = "2fb31d11cfa0d750e53c2acaf2c2fda469704ee7"  # the trial's code; later commits: README
CODE_DIR = "/opt/FaceAnything"
CHECKPOINT = f"{CODE_DIR}/checkpoints/checkpoint.pt"
# Upstream's install.sh fetches the checkpoint from Google Drive; the authors' Hugging Face repo
# holds the same file, which the trial used. 15 GB; fetched with huggingface_hub, since plain
# downloads of it got 502 from the Xet bridge.
CHECKPOINT_REPO = "UmutKocasari/FaceAnything"
CHECKPOINT_REVISION = "e8ef3d6fd1d5049b801cfced29421b8611aaabef"
CHECKPOINT_SHA256 = "b563aec09dc8401d8270ed41c89e69e4c765f3806255607cae420af6d80efb1a"
# The Depth Anything 3 backbone gives the network's config (its weights are replaced by the
# checkpoint's); passed to --base-model as a folder, so nothing is fetched at run time
BASE_MODEL = "depth-anything/DA3-GIANT-1.1"
BASE_REVISION = "72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19"
BASE_DIR = "/weights/DA3-GIANT-1.1"
# Robust Video Matting, which removes the background, comes through torch.hub: fetched once here
HUB_DIR = "/weights/torch/hub"

ALL_OUTPUTS = ["pointcloud", "depth", "normals", "canonical", "tracks", "grandtour", "ply", "raw"]
# The 3D viewer gets at most this many points over all frames, every frame thinned alike
VIEWER_MAX_POINTS = 3_000_000

# torch 2.9.0 + CUDA 12.8 and the pins of upstream's requirements.txt, the versions the authors
# tested; plus what the trial needed: addict, evo, moviepy and pycolmap, which Depth Anything 3
# imports. Open3D is left out as in the trial, so points render with upstream's torch renderer.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.9.0", "torchvision==0.24.0", index_url="https://download.pytorch.org/whl/cu128"
    )
    .run_commands(f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}")
    .run_commands(
        f"pip install -r {CODE_DIR}/requirements.txt moviepy==1.0.3 pycolmap==4.1.0 "
        "addict==2.4.0 evo==1.36.5",
        f"pip install --no-deps -e {CODE_DIR}",
    )
    .env({"TORCH_HOME": "/weights/torch", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .run_commands(
        'python -c "from huggingface_hub import hf_hub_download; hf_hub_download('
        f"'{CHECKPOINT_REPO}', 'checkpoint.pt', revision='{CHECKPOINT_REVISION}', "
        f"local_dir='{CODE_DIR}/checkpoints')\" "
        f"&& echo '{CHECKPOINT_SHA256}  {CHECKPOINT}' | sha256sum -c",
        'python -c "from huggingface_hub import snapshot_download; snapshot_download('
        f"'{BASE_MODEL}', revision='{BASE_REVISION}', local_dir='{BASE_DIR}')\"",
        'python -c "import torch; torch.hub.load('
        "'PeterL1n/RobustVideoMatting', 'resnet50', trust_repo=True)\"",
    )
    # no downloads at run time: everything above is in the image
    .env({"HF_HUB_OFFLINE": "1"})
)

app = modal.App("cv-apexes-face-anything", image=image)


def _zip(folder: Path) -> bytes:
    """Zip every file under ``folder``, with paths relative to it."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(folder))
    return buffer.getvalue()


def _read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Points ``(N, 3)`` and colors ``(N, 3)`` uint8 of a PLY written by upstream's save_ply."""
    from plyfile import PlyData

    vertex = PlyData.read(str(path))["vertex"]
    points = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float32)
    colors = np.stack([vertex["red"], vertex["green"], vertex["blue"]], axis=1).astype(np.uint8)
    return points, colors


def viewer_cloud(out: Path) -> dict[str, np.ndarray]:
    """Thin and pack the per-frame point clouds of ``out`` for the point viewer.

    Each point's footprint is the width one pixel covers at its depth in the camera, so the
    viewer's points just touch at size 1, as for the depth models.

    Returns
    -------
    dict[str, np.ndarray]
        ``positions`` ``(N, 3)`` float32 in the viewer's frame (y up, looking down -z),
        ``footprints`` ``(N,)`` float32, ``colors`` ``(N, 3)`` uint8, ``frames``: the number of
        points of each frame, one after the other, ``fov_y`` in degrees and ``target`` ``(3,)``.
    """
    cameras = np.load(out / "cameras.npz")
    plys = sorted((out / "ply" / "geometry").glob("frame_*.ply"))
    budget = max(1, VIEWER_MAX_POINTS // max(1, len(plys)))
    rng = np.random.default_rng(0)
    parts: dict[str, list[np.ndarray]] = {"positions": [], "footprints": [], "colors": []}
    counts = []
    for index, ply in enumerate(plys):
        points, colors = _read_ply(ply)
        # back to the frame's camera, for the depth; the identity unless predicted poses are used
        w2c = cameras["extrinsics"][index]
        z = points @ w2c[:3, :3].T[:, 2] + w2c[2, 3]
        footprint = z / cameras["intrinsics"][index][0, 0]
        if len(points) > budget:
            keep = np.sort(rng.choice(len(points), budget, replace=False))
            footprint = footprint * np.sqrt(len(points) / budget)  # sparser: larger points
            points, colors, footprint = points[keep], colors[keep], footprint[keep]
        parts["positions"].append(points * np.array([1, -1, -1], dtype=np.float32))
        parts["footprints"].append(footprint.astype(np.float32))
        parts["colors"].append(colors)
        counts.append(len(points))
    positions = np.concatenate(parts["positions"])
    first = positions[: counts[0]] if counts and counts[0] else positions
    height, fy = float(cameras["image_height"]), float(cameras["intrinsics"][0][1, 1])
    return {
        "positions": positions,
        "footprints": np.concatenate(parts["footprints"]),
        "colors": np.concatenate(parts["colors"]),
        "frames": np.array(counts, dtype=np.int64),
        "fov_y": np.array(np.degrees(2 * np.arctan(height / 2 / fy)), dtype=np.float32),
        "target": np.median(first, axis=0).astype(np.float32),
    }


@app.function(gpu=["L40S", "A100-80GB"], cpu=8.0, timeout=3600)
def predict(input_bytes: bytes, suffix: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the face in a photo or a video, as upstream's ``run_inference.py``.

    Parameters
    ----------
    input_bytes
        The photo or the video file as uploaded.
    suffix
        Its extension, such as ``.jpg`` or ``.mp4``: run_inference.py tells them apart by it.
    settings
        run_inference.py's options by their names with underscores, such as ``process_res``;
        ``outputs`` is a list of ``ALL_OUTPUTS``, ``max_frames`` may be ``None`` and
        ``background`` and ``use_predicted_poses`` are booleans.

    Returns
    -------
    dict[str, Any]
        ``files``: file name to content: the chosen videos (``<modality>.mp4``,
        ``<modality>_2d.mp4``, ``grand_tour.mp4``, ``grand_tour_2d.mp4``), ``cameras.npz`` and
        ``cameras.json``, and as chosen ``raw_predictions.npz``, ``ply.zip`` (per-frame PLYs)
        and ``maps.zip`` (per-frame 2D maps). ``viewer``: as ``viewer_cloud``. ``stats``:
        ``frames``, ``gpu``, ``seconds`` and ``log`` (the last lines of upstream's output).
    """
    import tempfile
    import time

    import torch

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / f"input{suffix}"
        source.write_bytes(input_bytes)
        out = Path(tmp) / "out"
        # the PLYs feed the 3D viewer, so they are always written; returned only when chosen
        outputs = sorted(set(settings["outputs"]) | {"ply"}, key=ALL_OUTPUTS.index)
        args = [
            "python", "run_inference.py",
            "--input", str(source),
            "--output", str(out),
            "--checkpoint", CHECKPOINT,
            "--base-model", BASE_DIR,
            "--outputs", ",".join(outputs),
            "--stride", str(int(settings["stride"])),
            "--process-res", str(int(settings["process_res"])),
            "--process-mode", settings["process_mode"],
            "--render-size", str(int(settings["render_size"])),
            "--fps", str(int(settings["fps"])),
            "--orbit", settings["orbit"],
            "--orbit-amplitude", str(float(settings["orbit_amplitude"])),
            "--orbit-frames", str(int(settings["orbit_frames"])),
            "--point-size", str(float(settings["point_size"])),
            "--supersample", str(int(settings["supersample"])),
            "--render-backend", "torch",
            "--max-render-points", str(int(settings["max_render_points"])),
            "--grand-frames", str(int(settings["grand_frames"])),
            "--conf-percentile", str(float(settings["conf_percentile"])),
            "--n-tracks", str(int(settings["n_tracks"])),
            "--track-k", str(int(settings["track_k"])),
            "--track-threshold", str(float(settings["track_threshold"])),
        ]  # fmt: skip
        if settings["max_frames"]:
            args += ["--max-frames", str(int(settings["max_frames"]))]
        if not settings["background"]:
            args.append("--no-background-removal")
        if settings["use_predicted_poses"]:
            args.append("--use-predicted-poses")
        print(" ".join(args), flush=True)
        begin = time.perf_counter()
        process = subprocess.run(
            args,
            check=False,
            cwd=CODE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        seconds = time.perf_counter() - begin
        print(process.stdout, flush=True)
        lines = process.stdout.splitlines()
        if process.returncode != 0:
            raise RuntimeError("Face Anything failed:\n" + "\n".join(lines[-25:]))

        files = {path.name: path.read_bytes() for path in sorted((out / "videos").glob("*.mp4"))}
        for name in ("cameras.npz", "cameras.json", "raw_predictions.npz"):
            if (out / name).exists():
                files[name] = (out / name).read_bytes()
        if "ply" in settings["outputs"]:
            files["ply.zip"] = _zip(out / "ply")
        if (out / "maps").exists():
            files["maps.zip"] = _zip(out / "maps")
        viewer = viewer_cloud(out)
    stats = {
        "frames": len(viewer["frames"]),
        "gpu": torch.cuda.get_device_name(),
        "seconds": seconds,
        "log": [line for line in lines if line.startswith("[faceanything]")][-12:],
    }
    return {"files": files, "viewer": viewer, "stats": stats}
