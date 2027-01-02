"""GPU side of MoGe-4D: upstream's command line runs on Modal, its files and a 3D view come back."""

import io
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import modal
import numpy as np

if TYPE_CHECKING:
    import torch

REPO = "https://github.com/microsoft/MoGe-4D"
REVISION = "ff3f68e39437e48695cad18ed9729fa5e33c7ddc"
# Upstream's pyproject.toml takes the latest commit of this one
UTILS3D = "https://github.com/EasternJournalist/utils3d_moge4d"
UTILS3D_REVISION = "46a6c04158eeae6aab391ff295ce54fec3aef722"
WEIGHTS_REPO = "microsoft/MoGe-4D"
WEIGHTS_REVISION = "fd96a459dbddc8b2d231bec7386e6d02ed9cc378"
WEIGHTS_SHA256 = "dba32fbe62c785eb793460d4df3805d10158f034732653ad76fe2f8bec550adf"
WEIGHTS_DIR = "/weights"
CUDA_ARCHS = "8.0;8.9"  # A100 and L40S

# Upstream's command line defaults, which the trial ran, by the names of its options
DEFAULTS: dict[str, Any] = {
    "max_frames": 100,  # the README's --slice 0:100:1
    "resize": 640,
    "num_tokens_context": 500,
    "num_tokens_query": 1200,
    "max_support_frames": 16,
    "confidence": 1.0,
    "trajectory_length": 20,
    "voxel_num_samples": 3_000_000,
}
FORMATS_4D = ("tracks", "views", "map_video")
FORMATS_3D = ("ply", "maps")
FORMATS = ("depth", *FORMATS_3D, *FORMATS_4D)
DEFAULT_FORMATS = ("ply",)
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Upstream keeps the maps of every source frame at every time on the GPU, which overflows with many
# of both. What would leave less than this many times the first batch's peak waits in main memory.
GPU_RESERVE = 2
MAP_BATCH = 256  # pairs, upstream's max_chunk_frames

# The 3D view: points that stay still are stored once, moving ones once per frame
VIEWER_MAX_STILL = 1_500_000
VIEWER_MAX_MOVING = 3_000_000
# As upstream's --freeze-background and --remove-dynamic: below this, a pixel stays still
DYNAMIC_THRESHOLD = 0.1
SKY_THRESHOLD = 0.5
# tracks.npz holds every n-th row and column of the source frames
TRACK_STRIDE = 4

# torch 2.14.1 for CUDA 12.6 and gsplat 1.5.3 as in the trial. gsplat has no prebuilt extension
# for this torch and would compile at the first render, so it is built here with the image's nvcc.
image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    # Modal's Python was built with clang and names it for C extensions, but the image has gcc
    .env({"DEBIAN_FRONTEND": "noninteractive", "TZ": "Etc/UTC", "CC": "gcc", "CXX": "g++"})
    .apt_install("git", "build-essential")
    .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install(
        "numpy",
        "scipy",
        "opencv-python-headless==4.10.0.84",  # 5.0 and later cannot write the EXR maps
        "pillow",
        "click",
        "tqdm",
        "huggingface-hub",
        "safetensors",
        "imageio[ffmpeg]",
        "matplotlib",
        "trimesh",
        "setuptools<81",
        "wheel",
        "ninja",
        f"utils3d_moge4d @ git+{UTILS3D}@{UTILS3D_REVISION}",
    )
    .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": CUDA_ARCHS, "MAX_JOBS": "8"})
    .run_commands(
        # its setup.py asks nvcc for C++17, but this torch's headers need C++20
        "pip download --no-deps --no-build-isolation --no-binary gsplat -d /tmp gsplat==1.5.3 "
        "&& cd /tmp && tar xzf gsplat-1.5.3.tar.gz && cd gsplat-1.5.3 "
        "&& sed -i 's/-std=c++17/-std=c++20/' setup.py && grep -q 'std=c++20' setup.py "
        "&& pip install --no-build-isolation .",
        f"pip install --no-deps git+{REPO}@{REVISION}",
        # a broken build fails here
        "ls $(python -c 'import site; print(site.getsitepackages()[0])')/gsplat/csrc*.so",
    )
    .run_commands(
        *(
            'python -c "from huggingface_hub import hf_hub_download; hf_hub_download('
            f"'{WEIGHTS_REPO}', '{file}', revision='{WEIGHTS_REVISION}', "
            f"local_dir='{WEIGHTS_DIR}')\""
            for file in ("config.json", "model.safetensors")
        ),
        f"echo '{WEIGHTS_SHA256}  {WEIGHTS_DIR}/model.safetensors' | sha256sum -c",
    )
)

app = modal.App("cv-apexes-moge-4d", image=image)


def _zip(paths: list[Path], root: Path) -> bytes:
    """Zip files, with paths relative to ``root``."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root))
    return buffer.getvalue()


def command(settings: dict[str, Any], source: str, out: str) -> list[str]:
    """Arguments of ``moge4d.scripts.infer`` for a run.

    Parameters
    ----------
    settings
        As for ``predict``.
    source
        The video, or the folder of photos.
    out
        The output folder.
    """
    formats = set(settings["formats"])
    args = ["--output", out, "--output-fps", str(settings["output_fps"])]
    args += ["--precision", settings["precision"], "input", "--path", source]
    args += ["--resize", str(settings["resize"])]
    args += ["--num-tokens-context", str(settings["num_tokens_context"])]
    if settings["slice"]:
        args += ["--slice", settings["slice"]]
    if settings["input_fps"]:
        args += ["--input-fps", str(settings["input_fps"])]
    if settings["pose_graph_robust"]:
        args.append("--pose-graph-robust")
    if settings["pose_graph_edge_budget"]:
        args += ["--pose-graph-edge-budget", str(settings["pose_graph_edge_budget"])]
    if settings["mode"] == "4d":
        args += ["recon4d", "--num-tokens-query", str(settings["num_tokens_query"])]
        args += ["--max-support-frames", str(settings["max_support_frames"])]
        args += ["--view-mode", settings["view_mode"]]
        args += ["--trajectory-length", str(settings["trajectory_length"])]
        args += ["--freeze-background"] if settings["freeze_background"] else []
        args += ["--save-all-views"] if "views" in formats else []
        args += ["--map-video"] if "map_video" in formats else []
    else:
        args += ["recon3d", "--render-video"]
        args += ["--voxel-num-samples", str(settings["voxel_num_samples"])]
        args += ["--remove-dynamic"] if settings["remove_dynamic"] else []
        args += ["--ply"] if "ply" in formats else []
        args += ["--maps"] if "maps" in formats else []
    args += ["--render-mode", settings["render_mode"]]
    args += ["--confidence", str(settings["confidence"])]
    if settings["source"]:
        args += ["--source", settings["source"]]
    args += settings["extra"]
    if "depth" in formats:
        args += ["depth", "--maps"]
    return args


def _subsample(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], limit: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Join ``(positions, footprints, colors)`` parts and keep at most ``limit`` random points.

    Positions may have a leading time axis. Fewer points get larger footprints, so they still touch.
    """
    positions = np.concatenate([p for p, _, _ in parts], axis=-2)
    footprints = np.concatenate([f for _, f, _ in parts])
    colors = np.concatenate([c for _, _, c in parts])
    count = len(footprints)
    if count > limit:
        keep = np.sort(rng.choice(count, limit, replace=False))
        positions = positions[..., keep, :]
        footprints, colors = footprints[keep] * np.sqrt(count / limit), colors[keep]
    return positions, footprints, colors


def spill_tracking_maps(settings: dict[str, Any]) -> None:
    """Make upstream's ``recon4d`` move maps to main memory when the GPU fills up.

    The pairs of frames go through the model in the same batches as before, so the maps are the
    same; maps that no output needs are dropped.
    """
    from types import SimpleNamespace

    import torch
    from moge4d.scripts import infer

    upstream = infer._get_tracking_maps
    # --freeze-background edits all maps, and other commands' options may read any of them
    used = {"point_map_world", "tangent_map_world", "normal_map_world"}
    used |= {"sky_mask", "visibility_mask"}
    if settings["confidence"] < 1:
        used.add("uncertainty_map_world")
    if "map_video" in settings["formats"]:
        used |= {"uncertainty_map_ego", "dynamic_mask", "normal_map_ego"}
    keep_all = settings["freeze_background"] or bool(settings["extra"])

    class SpilledMaps(dict):
        """Maps in main memory that are copied to the GPU each time one is read."""

        def __getitem__(self, name: str) -> torch.Tensor:
            return super().__getitem__(name).cuda()

        def __setitem__(self, name: str, value: torch.Tensor) -> None:
            super().__setitem__(name, value.cpu())

    def tracking_maps(session: Any, queries: list[tuple[int, int]], **options: Any) -> dict:  # noqa: ANN401
        def predict_maps(queries: list[tuple[int, int]], **options: Any) -> dict:  # noqa: ANN401
            results: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
            spilled = reserve = 0
            batches = torch.arange(len(queries)).tensor_split(-(-len(queries) // MAP_BATCH))
            for batch in batches:
                maps = session.predict_maps([queries[i] for i in batch.tolist()], **options)
                for pair, own in maps.items():
                    if not keep_all:
                        maps[pair] = {name: own[name] for name in used if name in own}
                        if pair[0] == pair[1]:  # a copy, as the map is a part of its whole batch
                            maps[pair]["point_map_ego"] = own["point_map_ego"].clone()
                del own
                torch.cuda.empty_cache()
                reserve = reserve or GPU_RESERVE * torch.cuda.max_memory_allocated()
                if torch.cuda.mem_get_info()[0] < reserve:
                    spilled += len(maps)
                    maps = {
                        pair: SpilledMaps({name: value.cpu() for name, value in own.items()})
                        for pair, own in maps.items()
                    }
                results |= maps
            print(f"Maps in main memory: {spilled} of {len(results)}", flush=True)
            return results

        return upstream(SimpleNamespace(predict_maps=predict_maps), queries, **options)

    infer._get_tracking_maps = tracking_maps


def viewer_scene(
    session: Any,  # noqa: ANN401 - upstream's InferenceSession, which exists only in the image
    images: list[np.ndarray],
    sources: list[int],
    settings: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Query the points for the 3D view, in the first camera's frame.

    Parameters
    ----------
    session
        Upstream's session of the run.
    images
        The uint8 frames as the model saw them.
    sources
        The frames whose pixels are shown. In 4D each pixel is followed through all frames; in 3D
        it stays where it was in its own frame.
    settings
        As for ``predict``.

    Returns
    -------
    tuple
        The view: ``positions`` ``(N, 3)``, ``footprints`` and ``colors``, first the ``still``
        points and then ``moving`` points for each frame; ``fov_y`` in degrees, ``target`` and
        ``cameras`` ``(T, 5, 3)``, each camera's center and the corners of its frame. And in 4D
        when asked for, the arrays of ``tracks.npz``.
    """
    import torch
    from moge4d.utils.geometry_torch import point_map_edge

    moving_scene = settings["mode"] == "4d"
    frames = session.num_frames
    w2c = session.predict_camera_extrinsics(return_tensor=True).double().cpu().numpy()
    intrinsics = session.predict_camera_intrinsics(return_tensor=True).double().cpu().numpy()
    tokens = {"num_tokens_query": settings["num_tokens_query"]} if moving_scene else {}
    rng = np.random.default_rng(0)
    per_frame = VIEWER_MAX_MOVING // frames
    still: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    moving: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    tracks: dict[str, list[np.ndarray]] = {"points": [], "visibility": [], "dynamic": []}

    def first_camera(points: "torch.Tensor") -> np.ndarray:
        rotation, shift = (points.new_tensor(x) for x in (w2c[0, :3, :3], w2c[0, :3, 3]))
        return (points @ rotation.T + shift).cpu().numpy()

    for source in sources:
        # the source's own time first: it gives the depth and the edges
        times = [source, *(t for t in range(frames) if t != source)] if moving_scene else [source]
        maps = session.predict_maps(
            [(source, t) for t in times],
            return_point_map_ego=True,
            return_point_map_world=True,
            return_dynamic_mask=True,
            return_visibility_mask=True,
            return_sky_mask=True,
            **tokens,
        )
        own = maps[(source, source)]
        points = own["point_map_ego"].float()
        finite = torch.isfinite(points).all(dim=-1)
        # upstream's renderers drop the same pixels, with these tolerances
        edge = point_map_edge(points, rtol=0.1, ltol=0.01, kernel_size=3, mask=finite)
        shown = finite & ~edge & (own["sky_mask"] <= SKY_THRESHOLD)
        order = range(frames) if moving_scene else [source]
        dynamic = torch.stack([maps[(source, t)]["dynamic_mask"] for t in order]).amax(dim=0)
        moves = dynamic >= DYNAMIC_THRESHOLD
        if settings["remove_dynamic"] and not moving_scene:
            shown &= ~moves
        footprint = points[..., 2] / (intrinsics[source, 0, 0] * points.shape[1])
        colors = torch.as_tensor(images[source], device=points.device)

        fixed = shown & ~moves if moving_scene else shown
        part = (
            first_camera(own["point_map_world"].float()[fixed]),
            footprint[fixed].cpu().numpy(),
            colors[fixed].cpu().numpy(),
        )
        # one source never needs more than the whole limit; this bounds the memory for long videos
        still.append(part if moving_scene else _subsample([part], VIEWER_MAX_STILL, rng))
        if moving_scene and (shown & moves).any():
            chosen = shown & moves
            path = torch.stack([maps[(source, t)]["point_map_world"][chosen] for t in order])
            whole = torch.isfinite(path).all(dim=-1).all(dim=0)
            part = (
                first_camera(path[:, whole].float()),
                footprint[chosen][whole].cpu().numpy(),
                colors[chosen][whole].cpu().numpy(),
            )
            moving.append(_subsample([part], per_frame, rng))
        if "tracks" in settings["formats"] and moving_scene:
            grid = (slice(None, None, TRACK_STRIDE),) * 2
            for key, name in (
                ("points", "point_map_world"),
                ("visibility", "visibility_mask"),
                ("dynamic", "dynamic_mask"),
            ):
                stacked = torch.stack([maps[(source, t)][name][grid] for t in order]).float()
                tracks[key].append(stacked.cpu().numpy())

    positions, footprints, colors = _subsample(still, VIEWER_MAX_STILL, rng)
    count = 0
    if moving:
        path, sizes, shades = _subsample(moving, per_frame, rng)
        count = len(sizes)
        positions = np.concatenate([positions, path.reshape(-1, 3)])
        footprints = np.concatenate([footprints, np.tile(sizes, frames)])
        colors = np.concatenate([colors, np.tile(shades, (frames, 1))])

    # look at what moves in the first frame, or at the middle of everything in it
    first = session.predict_maps(
        [(0, 0)], return_depth_map=True, return_dynamic_mask=True, return_sky_mask=True, **tokens
    )[(0, 0)]
    depth = first["depth_map"].float()
    seen = torch.isfinite(depth) & (depth > 0) & (first["sky_mask"] <= SKY_THRESHOLD)
    acting = seen & (first["dynamic_mask"] >= 0.5)
    subject = acting if moving_scene and acting.float().mean() > 0.005 else seen
    distance = float(depth[subject].median()) if subject.any() else 1.0

    # each camera as a small pyramid: its center and the corners of its frame a little ahead
    corners = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    rays = np.einsum("tij,kj->tki", np.linalg.inv(intrinsics), corners) * 0.03 * distance
    pyramids = np.concatenate([np.zeros((frames, 1, 3)), rays], axis=1)
    to_first = w2c[0] @ np.linalg.inv(w2c)
    cameras = np.einsum("tij,tkj->tki", to_first[:, :3, :3], pyramids) + to_first[:, None, :3, 3]
    flip = np.array([1.0, -1.0, -1.0])
    view = {
        "positions": (positions * flip).astype(np.float32),
        "footprints": footprints.astype(np.float32),
        "colors": colors,
        "still": len(footprints) - count * frames,
        "moving": count,
        "fov_y": float(np.degrees(2 * np.arctan(0.5 / intrinsics[0, 1, 1]))),
        "target": np.array([0.0, 0.0, -distance]),
        "cameras": (cameras * flip).astype(np.float32),
    }
    if not tracks["points"]:
        return view, None
    arrays: dict[str, Any] = {key: np.stack(value) for key, value in tracks.items()}
    arrays["colors"] = np.stack([images[s][::TRACK_STRIDE, ::TRACK_STRIDE] for s in sources])
    arrays |= {"sources": np.array(sources), "stride": np.array(TRACK_STRIDE)}
    return view, arrays


@app.function(gpu="A100-80GB", cpu=8.0, memory=(65536, 262144), timeout=3600)
def predict(files: dict[str, bytes], settings: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct a moving or a still scene, as ``moge4d.scripts.infer``.

    Parameters
    ----------
    files
        File name to content: photos (JPEG or PNG), used in the order of their names, or one video.
    settings
        ``mode``: ``"4d"`` runs upstream's ``recon4d``, ``"3d"`` its ``recon3d``. ``fov_x``: the
        horizontal field of view in degrees, or ``None`` to estimate it. ``formats``: a list of
        ``FORMATS``. ``extra``: more arguments for the chosen command. The others are upstream's
        options by their names; ``slice``, ``source``, ``input_fps`` and
        ``pose_graph_edge_budget`` may be empty.

    Returns
    -------
    dict[str, Any]
        ``files``: ``overview.mp4`` and ``cameras.npz`` (``intrinsics``, normalized,
        ``extrinsics``, world to camera in OpenCV axes with the world's +z up, and ``names``), and
        what ``formats`` chose. ``previews``: in 3D, a JPEG of each frame next to its depth.
        ``viewer``: as ``viewer_scene``. ``stats``: ``frames``, ``size``, ``sources``, ``fps``
        (of the frames used, 0 for photos), ``distance`` (meters to what the 3D view looks at),
        ``fov_x``, ``timings``, ``gpu`` and ``peak_memory_gb``.
    """
    import gc
    import math
    import tempfile
    import time
    from functools import partial

    import click
    import cv2
    import torch
    import utils3d_moge4d as utils3d
    from moge4d.model import MoGe4DModel
    from moge4d.scripts.infer import cli

    begin = time.perf_counter()
    model = MoGe4DModel.from_pretrained(WEIGHTS_DIR).cuda().eval()
    if settings["precision"] != "fp32":
        model.enable_mixed_precision(settings["precision"], inference=True)
    if settings["fov_x"]:  # the model takes it, the command line has no option for it
        model.infer = partial(model.infer, fov=math.radians(settings["fov_x"]))
    load = time.perf_counter() - begin
    torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "input"
        source.mkdir()
        for name, content in files.items():
            (source / name).write_bytes(content)
        first = next(iter(files))
        video = Path(first).suffix.lower() in VIDEO_SUFFIXES
        fps = 0.0
        if video:
            source /= first
            fps = settings["input_fps"] or cv2.VideoCapture(str(source)).get(cv2.CAP_PROP_FPS)
            fps /= int((settings["slice"] or "::1").split(":")[2] or 1)
        args = command(settings, str(source), str(Path(tmp) / "out"))
        print(" ".join(args), flush=True)
        if settings["mode"] == "4d":
            spill_tracking_maps(settings)
        # the commands of one call share this dictionary, and it still holds the session afterwards
        state: dict[str, Any] = {"model": model}
        begin = time.perf_counter()
        try:
            cli.main(args=args, obj=state, standalone_mode=False)
        except click.ClickException as error:
            raise ValueError(error.format_message()) from None
        reconstruction = time.perf_counter() - begin
        gc.collect()
        torch.cuda.empty_cache()

        begin = time.perf_counter()
        session, images = state["session"], list(state["input_images_np_u8"])
        names, out = state["input_images_names"], state["save_path"]
        if settings["source"] and settings["source"] not in ("support_frames", "all_frames"):
            sources = [int(s) for s in settings["source"].split(",")]
        elif settings["source"] == "support_frames" or (
            settings["mode"] == "4d" and not settings["source"]
        ):
            sources = session.predict_support_frame_indices()  # the ones the command chose
        else:
            sources = list(range(session.num_frames))
        viewer, tracks = viewer_scene(session, images, sources, settings)

        previews = []
        if settings["mode"] == "3d":
            for index, frame in enumerate(images):
                maps = session.predict_maps(
                    [(index, index)], return_depth_map=True, return_sky_mask=True
                )[(index, index)]
                depth = maps["depth_map"].float()
                depth = torch.where(maps["sky_mask"] <= SKY_THRESHOLD, depth, torch.inf)
                pair = np.hstack([frame, utils3d.np.colorize_depth_map(depth.cpu().numpy())])
                encoded = cv2.imencode(".jpg", pair[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
                previews.append(encoded[1].tobytes())

        intrinsics = session.predict_camera_intrinsics(return_tensor=True).cpu().numpy()
        cameras = io.BytesIO()
        np.savez(
            cameras,
            intrinsics=intrinsics,
            extrinsics=session.predict_camera_extrinsics(return_tensor=True).cpu().numpy(),
            names=np.array(names),
        )
        result = {"cameras.npz": cameras.getvalue()}
        folder = out / ("recon4d" if settings["mode"] == "4d" else "reconstruction")
        maps_files = []
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            if path.parent != folder:  # recon3d's --maps go in a folder of their own
                maps_files.append(path)
            elif path.suffix == ".mp4" and settings["mode"] == "3d":
                result["overview.mp4"] = path.read_bytes()
            elif not path.name.startswith("recon_source"):  # the merged clouds hold these points
                result[path.name] = path.read_bytes()
        if maps_files:
            result["maps.zip"] = _zip(maps_files, folder)
        if "depth" in settings["formats"]:
            result["depth.zip"] = _zip(sorted((out / "depth").glob("*.png")), out / "depth")
        if tracks:
            buffer = io.BytesIO()
            np.savez(buffer, **tracks)
            result["tracks.npz"] = buffer.getvalue()
        packing = time.perf_counter() - begin
    height, width = images[0].shape[:2]
    return {
        "files": result,
        "previews": previews,
        "viewer": viewer,
        "stats": {
            "frames": len(images),
            "size": [width, height],
            "sources": sources,
            "fps": float(fps),
            "distance": float(-viewer["target"][2]),
            "fov_x": float(np.degrees(2 * np.arctan(0.5 / intrinsics[0, 0, 0]))),
            "timings": {"load": load, "reconstruction": reconstruction, "packing": packing},
            "gpu": torch.cuda.get_device_name(),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        },
    }
