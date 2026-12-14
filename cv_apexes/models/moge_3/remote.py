"""GPU side of MoGe-3 and MoGe-2: the network, and the upstream maps and mesh files, on Modal.

Both come from the same release of microsoft/MoGe, so one image holds both versions' weights and
the MoGe-2 page runs this app too.
"""

import modal

from cv_apexes.config import load_config

REPO = "https://github.com/microsoft/MoGe"
REVISION = "74fbce054ebed49800de42d0ad0e83495065719a"  # "V3", the MoGe-3 release
# Hugging Face repo, pinned revision and model version of each checkpoint (one model.pt each).
# The weights moved from Ruicheng/ to microsoft/ on 2026-12-11; MoGe-3's are the same files.
CHECKPOINTS = {
    "moge-3-vitg": ("microsoft/moge-3-vitg", "338f3b634fe6f67af2481d74e923542ff994c57d", "v3"),
    "moge-3-vitl": ("microsoft/moge-3-vitl", "cad1078e31a8f138e2d36af43f456832294eb814", "v3"),
    "moge-2-vitl-normal": (
        "microsoft/moge-2-vitl-normal",
        "645fabb53d03bef4aba84af20855c47b5dc0fe50",
        "v2",
    ),
    "moge-2-vitl": ("microsoft/moge-2-vitl", "5d29d9b5bfe84bf9bb6426e0222894818865d5a8", "v2"),
    "moge-2-vitb-normal": (
        "microsoft/moge-2-vitb-normal",
        "a32d7d4f2bfc13a25229a5a660683971ba5d51b7",
        "v2",
    ),
    "moge-2-vits-normal": (
        "microsoft/moge-2-vits-normal",
        "3e105a1bb4e1b8e432f7533703854b9397fd8905",
        "v2",
    ),
}
WEIGHTS_DIR = "/weights"
# Upstream's defaults, as moge infer's options; the owner's trial used all of them, with ViT-G
DEFAULT_RESOLUTION_LEVEL = 9
DEFAULT_REFINE_STEPS = 3
DEFAULT_THRESHOLD = 0.04
# Longer side of the point map sent back for the 3D viewer; the files keep the full resolution
VIEWER_MAX_SIDE = 1024
# Triton compiles and FlexGEMM autotunes the sparse refinement's kernels on first use. Both caches
# are kept on this volume across runs.
CACHE_DIR = "/cache"
cache = modal.Volume.from_name(
    "cv-apexes-moge-3-cache",
    create_if_missing=True,
    environment_name=load_config().modal.environment,
)


def _download_weights() -> None:
    from huggingface_hub import hf_hub_download

    for name, (repo, revision, _) in CHECKPOINTS.items():
        hf_hub_download(repo, "model.pt", revision=revision, local_dir=f"{WEIGHTS_DIR}/{name}")


# torch 2.13 and torchvision 0.28 as upstream's uv.lock; the CUDA 12.6 build, as in the trial,
# runs on Modal's drivers. Triton builds a small launcher with the host C compiler at the first
# kernel launch, hence build-essential. opencv 4.10.0.84 is upstream's suggested pin; the trial
# found that 5.0's wheel cannot write the EXR maps.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch==2.13.0", "torchvision==0.28.0", index_url="https://download.pytorch.org/whl/cu126"
    )
    .pip_install(f"moge @ git+{REPO}@{REVISION}", "opencv-python-headless==4.10.0.84")
    .run_function(_download_weights)
    .env(
        {
            "OPENCV_IO_ENABLE_OPENEXR": "1",
            "TRITON_CACHE_DIR": f"{CACHE_DIR}/triton",
            "FLEX_GEMM_AUTOTUNE_CACHE_PATH": f"{CACHE_DIR}/flex_gemm_autotune.json",
        }
    )
    # this module imports cv_apexes.config
    .pip_install("pydantic==2.14.4")
)

app = modal.App("cv-apexes-moge-3", image=image)

with image.imports():
    import json
    import tempfile
    import time
    from pathlib import Path

    import cv2
    import numpy as np
    import torch
    import utils3d_moge as utils3d
    from moge.model.v2 import MoGeModel as MoGeModelV2
    from moge.model.v3 import MoGeModel as MoGeModelV3
    from moge.utils.io import save_glb, save_ply
    from moge.utils.vis import colorize_depth, colorize_normal


def _png(image: "np.ndarray") -> bytes:
    """PNG bytes of an RGB or single-channel uint8 image."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".png", image)[1].tobytes()


def _exr(array: "np.ndarray") -> bytes:
    """32-bit float EXR bytes, as upstream writes ``depth.exr`` and ``points.exr``."""
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    flags = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT]
    return cv2.imencode(".exr", array.astype(np.float32), flags)[1].tobytes()


@app.function(gpu=["L4", "A10"], memory=32768, timeout=900, volumes={CACHE_DIR: cache})
def predict(image_bytes: bytes, suffix: str, model_name: str, settings: dict) -> dict:
    """Estimate the point map, depth, normals and field of view of one photo, as ``moge infer``.

    MoGe-2 has no refinement, so ``refine_steps`` and ``per_step`` are ignored for it, and
    ``moge-2-vitl`` has no normal head, so its run has no normal map, as upstream.

    Parameters
    ----------
    image_bytes
        The photo file as uploaded.
    suffix
        File extension of the photo, such as ``.jpg``.
    model_name
        A key of ``CHECKPOINTS``.
    settings
        ``fov_x`` (degrees or ``None`` to estimate it), ``resize`` (pixels or ``None``),
        ``resolution_level`` (0 to 9), ``num_tokens`` (``None`` to follow the level),
        ``refine_steps``, ``use_fp16``, ``threshold`` (relative depth step that cuts the mesh at
        edges; ``inf`` keeps them), ``save_glb``, ``save_ply`` and ``per_step`` (also keep the
        depth after each refinement step).

    Returns
    -------
    dict
        ``files``: file name to content, upstream's ``--maps`` (``depth_vis.png``, ``depth.exr``,
        ``mask.png``, ``points.exr``, ``normal.png`` if the model predicts normals, ``fov.json``), its ``mesh.glb`` and
        ``pointcloud.ply`` when asked for, and per step ``steps/depth_vis_<i>.png`` and
        ``steps/depth_<i>.exr`` (0 is the initial prediction). ``viewer``: the point map,
        normals and edge-cleaned mask subsampled to at most ``VIEWER_MAX_SIDE`` on the longer
        side (``points``, ``normal`` if predicted, ``mask``) with ``step``, ``height`` and ``width`` of the
        full map. ``stats``: ``fov_x``, ``fov_y``, ``focal_px`` (horizontal, in pixels of the
        maps), ``depth_p1``, ``depth_p99``, ``valid`` (fraction of pixels), ``timings`` (seconds
        of ``load``, ``infer`` and ``export``), ``gpu`` and ``peak_memory_gb``.
    """
    start = time.perf_counter()
    version = CHECKPOINTS[model_name][2]
    model_class = MoGeModelV3 if version == "v3" else MoGeModelV2
    model = model_class.from_pretrained(f"{WEIGHTS_DIR}/{model_name}/model.pt").cuda().eval()
    if version == "v2" and settings["use_fp16"]:  # as moge infer does for v1 and v2
        model.half()
    torch.cuda.reset_peak_memory_stats()
    loaded = time.perf_counter()

    with tempfile.NamedTemporaryFile(suffix=suffix) as file:
        file.write(image_bytes)
        file.flush()
        bgr = cv2.imread(file.name)
    if bgr is None:
        raise ValueError("The photo could not be read; use a JPEG or PNG file.")
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    resize = settings["resize"]
    if resize is not None:  # as moge infer's --resize: the longer side becomes ``resize``
        height = min(resize, int(resize * height / width))
        width = min(resize, int(resize * width / height))
        image = cv2.resize(image, (width, height), cv2.INTER_AREA)
    tensor = torch.tensor(image / 255, dtype=torch.float32, device="cuda").permute(2, 0, 1)

    options = {
        "fov_x": settings["fov_x"],
        "resolution_level": settings["resolution_level"],
        "num_tokens": settings["num_tokens"],
        "use_fp16": settings["use_fp16"],
    }
    per_step = version == "v3" and settings["per_step"]
    if version == "v3":
        options |= {"refine_steps": settings["refine_steps"], "return_per_step": per_step}
    with torch.inference_mode():
        output = model.infer(tensor, **options)
    torch.cuda.synchronize()
    inferred = time.perf_counter()
    # fp32 even when the model ran in half precision
    points = output["points"].float().cpu().numpy()
    depth = output["depth"].float().cpu().numpy()
    mask = output["mask"].cpu().numpy()
    intrinsics = output["intrinsics"].float().cpu().numpy()
    normal = output["normal"].float().cpu().numpy() if "normal" in output else None

    # upstream's --maps
    fov_x, fov_y = (float(np.rad2deg(a)) for a in utils3d.np.intrinsics_to_fov(intrinsics))
    files = {
        "depth_vis.png": _png(colorize_depth(depth)),
        "depth.exr": _exr(depth),
        "mask.png": _png((mask * 255).astype(np.uint8)),
        "points.exr": _exr(points),
        "fov.json": json.dumps({"fov_x": round(fov_x, 2), "fov_y": round(fov_y, 2)}).encode(),
    }
    if normal is not None:
        files["normal.png"] = _png(colorize_normal(normal))
    if per_step:
        for i, step_depth in enumerate(output["depth_per_step"]):
            step_depth = step_depth.cpu().numpy()
            files[f"steps/depth_vis_{i}.png"] = _png(colorize_depth(step_depth))
            files[f"steps/depth_{i}.exr"] = _exr(step_depth)

    # upstream's mesh and point cloud, in its OpenGL convention (y up, z backward)
    mask_cleaned = mask & ~utils3d.np.depth_map_edge(depth, rtol=settings["threshold"])
    if settings["save_glb"] or settings["save_ply"]:
        # without normals, as upstream: the mesh has none, and build_mesh_from_map returns four
        maps = [points, image.astype(np.float32) / 255, utils3d.np.uv_map(height, width)]
        if normal is None:
            faces, vertices, vertex_colors, vertex_uvs = utils3d.np.build_mesh_from_map(
                *maps, mask=mask_cleaned, tri=True
            )
            vertex_normals = None
        else:
            faces, vertices, vertex_colors, vertex_uvs, vertex_normals = (
                utils3d.np.build_mesh_from_map(*maps, normal, mask=mask_cleaned, tri=True)
            )
            vertex_normals = vertex_normals * [1, -1, -1]
        vertices, vertex_uvs = vertices * [1, -1, -1], vertex_uvs * [1, -1] + [0, 1]
        with tempfile.TemporaryDirectory() as tmp:
            if settings["save_glb"]:
                save_glb(Path(tmp) / "mesh.glb", vertices, faces, vertex_uvs, image, vertex_normals)
                files["mesh.glb"] = (Path(tmp) / "mesh.glb").read_bytes()
            if settings["save_ply"]:
                no_faces = np.zeros((0, 3), dtype=np.int32)
                save_ply(
                    Path(tmp) / "pointcloud.ply", vertices, no_faces, vertex_colors, vertex_normals
                )
                files["pointcloud.ply"] = (Path(tmp) / "pointcloud.ply").read_bytes()
    cache.commit()

    step = max(1, int(np.ceil(max(height, width) / VIEWER_MAX_SIDE)))
    finite = depth[mask & np.isfinite(depth)]
    p1, p99 = np.percentile(finite, [1, 99]) if finite.size else (np.nan, np.nan)
    viewer = {
        "points": points[::step, ::step].astype(np.float32),
        "mask": mask_cleaned[::step, ::step],
        "step": step,
        "height": height,
        "width": width,
    }
    if normal is not None:
        viewer["normal"] = normal[::step, ::step].astype(np.float32)
    return {
        "files": files,
        "viewer": viewer,
        "stats": {
            "fov_x": fov_x,
            "fov_y": fov_y,
            "focal_px": float(intrinsics[0, 0] * width),
            "depth_p1": float(p1),
            "depth_p99": float(p99),
            "valid": float(mask.mean()),
            "timings": {
                "load": loaded - start,
                "infer": inferred - loaded,
                "export": time.perf_counter() - inferred,
            },
            "gpu": torch.cuda.get_device_name(),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        },
    }
