"""GPU side of WorldMirror 3: upstream's pipeline runs on Modal, its files come back."""

import io
import zipfile
from pathlib import Path
from typing import Any

import modal
import numpy as np

REPO = "https://github.com/Wang-pengfei/WorldMirror-3"
# The inference code is the same as in the trial (574e1fa); later commits changed the training data
REVISION = "cc92d018affc119ef533aa238e97f6fec87d0e70"
CODE_DIR = "/opt/WorldMirror-3"
# Upstream looks here before Hugging Face
CHECKPOINT_DIR = f"{CODE_DIR}/worldmirror3/checkpoints"
# (repository, revision, file, SHA256); the revisions are the ones upstream's weights.py pins
WEIGHTS = (
    (
        "wangpengfeiatpolyu/WorldMirror-3",
        "b74bbf7a835b70f58b1a5287170463f69bd1c26b",
        "model.safetensors",
        "a3f169669270ba0c1cd02ee3639eb8fe510a15c07daf8fb8816ea7e9cfe49ff9",
    ),
    (
        "JianyuanWang/skyseg",
        "3ba8c6df1d9ba9ff26f637c7ba9568ac11a9aa7f",
        "skyseg.onnx",
        "ab9c34c64c3d821220a2886a4a06da4642ffa14d5b30e8d5339056a089aa1d39",
    ),
)

# Upstream's InferenceConfig: its defaults, which the trial ran, and its limits
DEFAULTS: dict[str, Any] = {
    "target_size": 768,
    "fps": 2.0,
    "max_frames": 400,
    "align": True,
    "chunk_size": 64,
    "overlap": 16,
    "sky_filter": True,
    "edge_threshold": 0.03,
    "visibility_filter": True,
    "visibility_conflict_ratio": 1.0,
    "voxel_size": 0.002,
    "max_points": 2_000_000,
}
MAX_VIEWS = 400
MAX_CHUNK = 120
PATCH = 16
FORMATS = ("frames", "ply", "svg", "colmap", "npz", "glb", "depth_vis", "video")
DEFAULT_FORMATS = ("frames", "ply", "svg")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".webm", ".gif"}

# The 3D view gets at most this many points
VIEWER_MAX_POINTS = 3_000_000

# Python 3.11 and torch 2.7.1 + CUDA 12.6 as upstream pins them. Attention runs on PyTorch's own
# kernels, as in the trial: upstream's faster ones are optional and only for Hopper GPUs. The
# visibility filter is a Triton kernel, which needs a C compiler; ffmpeg decodes WebM.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential")
    .run_commands(
        f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}",
        f"pip install -r {CODE_DIR}/requirements/torch.txt",
        f"pip install -e '{CODE_DIR}[glb]' "
        "--extra-index-url https://download.pytorch.org/whl/cu126",
    )
    .run_commands(
        *(
            'python -c "from huggingface_hub import hf_hub_download; hf_hub_download('
            f"'{repo}', '{file}', revision='{revision}', local_dir='{CHECKPOINT_DIR}')\" "
            f"&& echo '{sha256}  {CHECKPOINT_DIR}/{file}' | sha256sum -c"
            for repo, revision, file, sha256 in WEIGHTS
        )
    )
    # no downloads at run time: everything above is in the image
    .env({"HF_HUB_OFFLINE": "1"})
)

app = modal.App("cv-apexes-worldmirror-3", image=image)


def _zip(folder: Path) -> bytes:
    """Zip every file under ``folder``, with paths relative to it."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(folder))
    return buffer.getvalue()


def _read_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Points ``(N, 3)`` and colors ``(N, 3)`` uint8 of the PLY upstream's exporter writes."""
    data = path.read_bytes()
    start = data.index(b"end_header\n") + len(b"end_header\n")
    vertices = np.frombuffer(data, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)], offset=start)
    return vertices["xyz"], vertices["rgb"]


def viewer_scene(
    points: np.ndarray,
    colors: np.ndarray,
    c2w: np.ndarray,
    intrinsics: np.ndarray,
    size: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Put the cloud and the cameras in the 3D view's frame, seen from the first camera.

    Parameters
    ----------
    points, colors
        The cloud ``(N, 3)`` in the world frame, and its uint8 colors.
    c2w
        ``(S, 4, 4)`` OpenCV camera-to-world poses.
    intrinsics
        ``(S, 3, 3)`` in pixels of the processed frames.
    size
        Width and height of the processed frames.

    Returns
    -------
    dict[str, np.ndarray]
        ``positions`` ``(N, 3)`` float32 (y up, the first camera at the origin looking down -z),
        ``footprints`` ``(N,)`` float32: the distance to the neighboring points, ``colors``,
        ``fov_y`` in degrees, ``target`` ``(3,)`` on the first camera's axis, and ``cameras``
        ``(S, 5, 3)``: each camera's center and the corners of its frame.
    """
    from scipy.spatial import cKDTree

    if len(points) > VIEWER_MAX_POINTS:
        keep = np.random.default_rng(0).choice(len(points), VIEWER_MAX_POINTS, replace=False)
        points, colors = points[keep], colors[keep]
    flip = np.array([1.0, -1.0, -1.0])
    w2c = np.linalg.inv(c2w[0].astype(np.float64))
    local = points @ w2c[:3, :3].T + w2c[:3, 3]  # the first camera's OpenCV frame
    width, height = size

    # look at the middle of what the first camera sees, or of everything in front of it
    ahead = local[local[:, 2] > 0]
    pixels = ahead @ intrinsics[0].T
    u, v = (pixels[:, :2] / pixels[:, 2:]).T
    seen = ahead[(u >= 0) & (u < width) & (v >= 0) & (v < height)]
    depths = (seen if len(seen) else ahead)[:, 2]
    distance = float(np.median(depths)) if len(depths) else 1.0

    # the cloud is merged from all frames, so a point's size comes from its neighbors, not from
    # one camera's pixels; stray points far from any other stay small
    footprints = np.zeros(len(local), dtype=np.float32)
    if len(local) > 4:
        near, _ = cKDTree(local).query(local, k=5, workers=-1)
        footprints = near[:, 1:].mean(axis=1)
        footprints = np.minimum(footprints, np.percentile(footprints, 98)).astype(np.float32)

    # each camera as a small pyramid: its center and the corners of its frame a little ahead
    corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], float)
    rays = np.einsum("sij,kj->ski", np.linalg.inv(intrinsics.astype(np.float64)), corners)
    pyramid = np.concatenate([np.zeros((len(c2w), 1, 3)), rays * 0.03 * distance], axis=1)
    to_first = w2c @ c2w
    cameras = np.einsum("sij,skj->ski", to_first[:, :3, :3], pyramid) + to_first[:, None, :3, 3]
    return {
        "positions": (local * flip).astype(np.float32),
        "footprints": footprints,
        "colors": colors,
        "fov_y": np.degrees(2 * np.arctan(height / 2 / intrinsics[0][1, 1])),
        "target": np.array([0.0, 0.0, -distance]),
        "cameras": (cameras * flip).astype(np.float32),
    }


def inside_boxes(
    boxes: list[tuple[float, float, float, float]], size: tuple[int, int]
) -> np.ndarray:
    """Masks ``(S, H, W)`` that are true where each frame shows its photo, not the padding.

    Parameters
    ----------
    boxes
        Left, top, right and bottom of each photo, as fractions of its padded frame.
    size
        Width and height of the processed frames.
    """
    width, height = size
    inside = np.zeros((len(boxes), height, width), dtype=bool)
    for mask, (left, top, right, bottom) in zip(inside, boxes):
        # two pixels less at a padded side, where resizing mixes the photo with the padding
        x0 = int(np.ceil(left * width)) + 2 if left > 0 else 0
        y0 = int(np.ceil(top * height)) + 2 if top > 0 else 0
        x1 = int(right * width) - 2 if right < 1 else width
        y1 = int(bottom * height) - 2 if bottom < 1 else height
        mask[y0:y1, x0:x1] = True
    return inside


@app.function(gpu=["L40S", "A100-80GB"], cpu=8.0, memory=32768, timeout=3600)
def predict(
    files: dict[str, bytes],
    settings: dict[str, Any],
    boxes: list[tuple[float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """Reconstruct a scene from photos or a video, as upstream's ``worldmirror3.pipeline``.

    Parameters
    ----------
    files
        File name to content: photos of one shape, used in the order of their names, or one video.
    settings
        Upstream's ``InferenceConfig`` by its field names; ``export_format`` is a list of
        ``FORMATS``.
    boxes
        For padded photos, as ``inside_boxes``, in the order of ``files``: the padding is left
        out of the point cloud.

    Returns
    -------
    dict[str, Any]
        ``files``: ``cameras.npz``, ``trajectory.txt``, ``metadata.json``, ``alignment.json`` and
        ``frame_metadata.json``, and what ``export_format`` chose: ``pointcloud.ply``,
        ``trajectory.svg``, ``reconstruction.glb``, ``reconstruction.mp4``, ``predictions.npz``,
        and zipped ``frames``, ``colmap`` and ``depth_vis``. ``previews``: a JPEG of each frame
        next to its depth. ``viewer``: as ``viewer_scene``. ``stats``: ``frames``, ``size``,
        ``points``, ``alignment``, ``fov_x`` (the first camera's horizontal field of view in
        degrees), ``timings``, ``gpu`` and ``peak_memory_gb``.
    """
    import json
    import tempfile
    import time

    import torch
    from PIL import Image
    from wm_common.utils.export import depth_preview
    from worldmirror3.pipeline import WorldMirrorPipeline
    from worldmirror3.runtime import masks
    from worldmirror3.runtime.config import InferenceConfig

    chosen = set(settings["export_format"])
    # the 3D view needs the cloud and the previews need the frames; returned only when chosen
    config = InferenceConfig(**{**settings, "export_format": tuple(chosen | {"frames", "ply"})})
    begin = time.perf_counter()
    pipeline = WorldMirrorPipeline.from_pretrained(config=config)
    load = time.perf_counter() - begin
    if boxes:
        # upstream looks this function up on every call and drops the points its mask leaves out
        upstream_mask = masks.compute_filter_mask

        def filter_mask(
            depth: np.ndarray, sky_mask: np.ndarray | None, edge_threshold: float
        ) -> np.ndarray:
            inside = inside_boxes(boxes, (depth.shape[2], depth.shape[1]))
            return upstream_mask(depth, sky_mask, edge_threshold) & inside

        masks.compute_filter_mask = filter_mask
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input"
        source.mkdir()
        for name, content in files.items():
            (source / name).write_bytes(content)
        first = next(iter(files))
        if Path(first).suffix.lower() in VIDEO_SUFFIXES:
            source /= first
        out = Path(tmp) / "out"
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        pipeline(source, out)
        seconds = time.perf_counter() - begin
        peak = torch.cuda.max_memory_allocated() / 1e9

        cameras = np.load(out / "cameras.npz")
        points, colors = _read_ply(out / "pointcloud.ply")
        width, height = (int(x) for x in cameras["image_size"][0])
        begin = time.perf_counter()
        viewer = viewer_scene(
            points, colors, cameras["c2w"], cameras["intrinsics"], (width, height)
        )
        previews = []
        for path in sorted((out / "frames").glob("*.npz")):
            frame = np.load(path)
            pair = np.hstack([frame["image"], depth_preview(frame["depth"])[:, :, ::-1]])
            buffer = io.BytesIO()
            Image.fromarray(pair).save(buffer, "JPEG", quality=88)
            previews.append(buffer.getvalue())

        names = ["cameras.npz", "trajectory.txt", "metadata.json", "alignment.json"]
        names += ["frame_metadata.json", "predictions.npz"]
        names += ["pointcloud.ply"] if "ply" in chosen else []
        paths = [out / name for name in names]
        paths += [p for p in (out / "visualization").glob("*") if p.is_file()]
        result = {path.name: path.read_bytes() for path in paths if path.exists()}
        folders = {"frames": "frames", "colmap": "colmap", "depth_vis": "visualization/depth"}
        for name, folder in folders.items():
            if name in chosen:
                result[f"{name}.zip"] = _zip(out / folder)
        alignment = json.loads((out / "alignment.json").read_text())
        packing = time.perf_counter() - begin
    inference = alignment["inference_seconds"]
    return {
        "files": result,
        "previews": previews,
        "viewer": viewer,
        "stats": {
            "frames": len(previews),
            "size": [width, height],
            "points": len(points),
            "alignment": alignment,
            "fov_x": float(np.degrees(2 * np.arctan(width / 2 / cameras["intrinsics"][0][0, 0]))),
            "timings": {
                "load": load,
                "inference": inference,
                "cloud": seconds - inference,
                "packing": packing,
            },
            "gpu": torch.cuda.get_device_name(),
            "peak_memory_gb": peak,
        },
    }
