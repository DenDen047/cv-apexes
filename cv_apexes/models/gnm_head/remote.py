"""GPU side of GNM Head: landmarks, regression, fitting and the overlay run on Modal."""

from collections.abc import Iterator

import modal

REPO = "https://github.com/google/GNM"
REVISION = "69a73d4e70c0daacdb2af9e71cc8e52260868781"  # same code as in the trial
CODE_DIR = "/opt/GNM"

WEIGHTS_DIR = "/weights"  # laid out as upstream's download cache, so that nothing is fetched
PREDICTION_DIR = f"{WEIGHTS_DIR}/prediction/v4_0"
# Hugging Face repo, pinned revision, files and target folder
HF_FILES = [
    (
        "google/glr-v4",
        "e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a",
        ["v4_0/tflite/glr_head_large/model.tflite", "v4_0/tflite/glr_head_large/metadata.json"],
        f"{PREDICTION_DIR}/landmarks/head/vit_large",
    ),
    (
        "google/glr-v4",
        "e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a",
        ["v4_0/tflite/glr_head_small/model.tflite", "v4_0/tflite/glr_head_small/metadata.json"],
        f"{PREDICTION_DIR}/landmarks/head/edge_xxs",
    ),
    (
        "google/gmr-v4",
        "d035e2875e132e7b82924862c5e05974b041364c",
        ["v4_0/tflite/gmr_head/model.tflite", "v4_0/tflite/gmr_head/metadata.json"],
        f"{PREDICTION_DIR}/gmr/head/vit_large",
    ),
    (
        "google/gnm-v4",
        "8d61589a34a9d2edbaf29a36bf280421f3aab632",
        ["v4_0/gnm_head.npz"],
        f"{WEIGHTS_DIR}/v4_0",
    ),
    (
        "google/gnm-expression-mapper-v4",
        "90363294a9c1d3cefc2e983c6ab9e75ae34d178f",
        [
            "v4_0/tflite/gnm_head_pca_to_openxr/model.tflite",
            "v4_0/tflite/gnm_head_pca_to_openxr/metadata.json",
        ],
        f"{WEIGHTS_DIR}/mappers/openxr/http/v4_0/tflite/gnm_head_pca_to_openxr",
    ),
]
SHA256 = {
    f"{PREDICTION_DIR}/landmarks/head/vit_large/model.tflite": (
        "78a9d416fa61f290d0c1a22be8a60626e0b6ce4befab048b8f8ba0e5039459cc"
    ),
    f"{PREDICTION_DIR}/landmarks/head/edge_xxs/model.tflite": (
        "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174"
    ),
    f"{PREDICTION_DIR}/gmr/head/vit_large/model.tflite": (
        "6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877"
    ),
    f"{WEIGHTS_DIR}/v4_0/gnm_head.npz": (
        "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44"
    ),
    f"{WEIGHTS_DIR}/mappers/openxr/http/v4_0/tflite/gnm_head_pca_to_openxr/model.tflite": (
        "3ad858ea7c74dc6f01af3a76f442717d99de555d19616254a2271d0b5df97ea1"
    ),
}

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
VIDEO_TYPES = (".mp4", ".mov", ".avi", ".mkv")
# Upstream's --landmark_preset; the first is its default
LANDMARK_PRESETS = ("vit_large", "edge_xxs")
# Upstream's presets: this many for a photo; for a video, this many to settle the head's shape on
# up to 100 frames and as many again for every 64 frames
DEFAULT_STEPS = 2000
DRAWN_AT_ONCE = 8  # frames of the overlay, to bound the memory

# The versions of the trial's pixi.lock; OpenCV without its windows, which need OpenGL
PACKAGES = [
    "absl-py==2.5.1",
    "ai-edge-litert==2.5.0",
    "chex==0.1.92",
    "drjit==1.6.0",
    "einops==0.8.2",
    "etils[epath]==1.15.0",
    "imageio==2.39.0",
    "immutabledict==4.3.1",
    "importlib_resources==7.1.0",
    "jax[cuda12]==0.12.2",
    "jaxtyping==0.3.11",
    "matplotlib==3.11.2",
    "mediapy==1.2.7",
    "mitsuba==3.10.0",
    "numpy==2.5.5",
    "opencv-python-headless==5.1.0.95",
    "opt-einsum==3.4.0",
    "optax==0.2.9",
    "pillow==13.0.0",
    "pygltflib==1.16.5",
    "rtree==1.4.1",
    "scipy==1.18.1",
    "tensorflow==2.22.1",
    "tqdm==4.70.2",
    "trimesh==5.2.6",
    "typeguard==2.13.3",
    "typing_extensions==4.16.0",
]


def _check_install() -> None:
    """Start the renderer once, so that a missing or too old LLVM fails the build."""
    import mitsuba
    from gnm.prediction.fitter.visualization import gnm_mesh

    with gnm_mesh.set_render_device(gnm_mesh.RenderDevice.CPU):
        print(mitsuba.Float(1.0) + 1.0)


# Mitsuba draws the overlay on the CPU, as upstream's default, through LLVM 18 or newer
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "ffmpeg", "libllvm19", "libatomic1")
    .run_commands(
        *(
            f"curl -fL --retry 5 --retry-all-errors --create-dirs -o {folder}/{file.split('/')[-1]}"
            f" https://huggingface.co/{repo}/resolve/{revision}/{file}"
            for repo, revision, files, folder in HF_FILES
            for file in files
        ),
        *(f"echo '{sha}  {path}' | sha256sum -c" for path, sha in SHA256.items()),
    )
    .pip_install(*PACKAGES)
    .run_commands(f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}")
    .env(
        {
            "PYTHONPATH": CODE_DIR,
            "GNM_CACHE_DIR": WEIGHTS_DIR,
            "DRJIT_LIBLLVM_PATH": "/usr/lib/x86_64-linux-gnu/libLLVM.so.19.1",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "TF_CPP_MIN_LOG_LEVEL": "3",
        }
    )
    .run_function(_check_install)
)

app = modal.App("cv-apexes-gnm-head", image=image)

with image.imports():
    import csv
    import dataclasses
    import io
    import tempfile
    import time
    from pathlib import Path

    import cv2
    import jax
    import mediapy
    import numpy as np
    from gnm.prediction import gnm_loader
    from gnm.prediction.fitter import collection as collection_module
    from gnm.prediction.fitter import (
        first_order_fitter,
        forward,
        pending,
        sample_data_loader,
        sampling,
    )
    from gnm.prediction.fitter import parameters as parameters_module
    from gnm.prediction.fitter.losses import face_losses
    from gnm.prediction.fitter.processors import (
        box,
        image_io,
        intrinsics,
        landmark_weights,
        pipeline,
        pnp_initializer,
    )
    from gnm.prediction.fitter.processors import gmr as gmr_processor
    from gnm.prediction.fitter.processors import landmarks as landmarks_processor
    from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
    from gnm.prediction.fitter.visualization import gnm_mesh
    from gnm.prediction.fitter.visualization import landmarks as landmark_drawing
    from gnm.prediction.predictors import gmr, landmarks
    from gnm.prediction.predictors.detectors import iterative_detector, sliding_window_detector
    from gnm.prediction.predictors.trackers import landmark_tracker
    from gnm.shape import gnm_jax, gnm_numpy
    from gnm.shape.conversion.openxr import openxr_conversion
    from gnm.shape.visualization import render_common, vertex_colors

    from cv_apexes.models.gnm_head.tflite_jax import JaxBackend


def _stages(video: bool, steps: int) -> tuple:
    """Upstream's preset with ``steps`` optimization steps where it has 2,000."""
    schedule = presets.warmup_cosine_schedule(steps)
    stages = []
    for stage in presets.video_preset() if video else presets.single_image_preset():
        changes = {"num_steps": steps, "learning_rate": schedule}
        if isinstance(stage.sampler, sampling.ChunkSampler):
            changes["sampler"] = dataclasses.replace(stage.sampler, steps_per_chunk=steps)
        stages.append(dataclasses.replace(stage, **changes))
    return tuple(stages)


def _openxr_csv(names: tuple[str, ...], values: "np.ndarray", fps: float | None) -> bytes:
    """One row per frame: its number, its time and the 68 blendshape weights."""
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(["frame", "seconds", *names])
    for i, row in enumerate(values):
        writer.writerow([i, f"{i / fps if fps else 0:.4f}", *(f"{v:.4f}" for v in row)])
    return table.getvalue().encode()


def _panels(
    images: "np.ndarray",
    observations: "collection_module.Collection",
    parameters: "parameters_module.FittingParameters",
    gnm_np: "gnm_numpy.GNM",
) -> "Iterator[np.ndarray]":
    """Yield each frame with its landmarks and its mesh next to it, drawn a few at a time.

    Drawing a whole video at once, as upstream does, took 33 GB for 150 frames of 1080 x 1920.
    """
    # upstream draws points and lines of a fixed size, which vanish in a large picture
    scale = max(1.0, max(images.shape[1:3]) / 480)
    landmark_drawer = landmark_drawing.LandmarkVisualizer(
        circle_radius=2.0 * scale, line_thickness=scale
    )
    mesh_drawer = gnm_mesh.GNMMeshVisualizer(gnm_np=gnm_np)
    try:
        for begin in range(0, len(images), DRAWN_AT_ONCE):
            part = slice(begin, begin + DRAWN_AT_ONCE)
            shown = observations[:, part]
            drawn = landmark_drawer.visualize(shown)[0, :, 0]
            rendered = mesh_drawer.visualize(shown, parameters[:, part])[0, :, 0]
            yield from map(np.hstack, zip(images[part], drawn, rendered, strict=True))
    finally:
        mesh_drawer.close()


@app.function(gpu=["L4", "A10"], cpu=8.0, memory=32768, timeout=3600)
def predict(media: bytes, suffix: str, settings: dict) -> dict:
    """Fit GNM Head to a photo or a video, as upstream's ``fit_gnm_to_image.py`` and ``_video.py``.

    Parameters
    ----------
    media
        The photo or video file as uploaded.
    suffix
        Its extension, one of ``IMAGE_TYPES`` or ``VIDEO_TYPES``.
    settings
        ``landmark_preset`` (one of ``LANDMARK_PRESETS``), ``steps`` (of each fitting stage),
        ``fov`` (degrees along the image's longer side, which the fit starts from and refines;
        ``None`` for upstream's guess, a focal length as long as that side), ``max_frames``
        (``None`` for all) and ``fps`` (of the results; ``None`` for the video's own).

    Returns
    -------
    dict
        ``files``: file name to content, empty when there are no landmarks at all: ``gnm.npz``
        (GNM's ``identity`` ``(253,)`` and, per frame, ``expression`` ``(383,)``, ``rotations``
        ``(4, 3)`` as axis-angle and ``translation``; ``vertices`` ``(frames, 17821, 3)`` in
        meters in the camera frame, x right, y down, z forward; ``faces``, ``colors``,
        ``landmarks``, ``landmark_weights``, ``landmark_vertices``, ``joint_names``, ``K``),
        ``openxr.csv`` (the expressions as 68 OpenXR blendshapes) and ``overlay.jpg`` or
        ``overlay.mp4`` (the input, the landmarks and the mesh, side by side). ``stats``:
        ``video``, ``frames``, ``tracked`` (frames with landmarks), ``fps``, ``width``,
        ``height``, ``focal_px`` (fitted), ``landmark_error_px`` (mean distance between the
        landmarks and the fitted mesh), ``timings`` (seconds of ``load``, ``landmarks``, ``fit`` and
        ``render``), ``gpu`` and ``peak_memory_gb``.
    """
    timings: dict[str, float] = {}
    start = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal start
        now = time.perf_counter()
        timings[stage] = now - start
        start = now

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"input{suffix}"
        path.write_bytes(media)
        sample = sample_data_loader.load_sample(path, max_frames=settings["max_frames"])
        video = sample.scenario == scenario.Scenario.SINGLE_PERSON_VIDEO
        fps = (settings["fps"] or image_io.get_video_fps(path, default_fps=25.0)) if video else None
    images = sample.images if video else sample.images[None]
    frames, height, width = images.shape[:3]

    landmark_model = landmarks.LandmarkModel.from_custom_dir(
        f"{PREDICTION_DIR}/landmarks/head/{settings['landmark_preset']}", backend_cls=JaxBackend
    )
    gmr_model = gmr.GMRModel.from_custom_dir(
        f"{PREDICTION_DIR}/gmr/head/vit_large",
        signature="inference_with_camera_to_image",
        backend_cls=JaxBackend,
    )
    release = {"version": gnm_numpy.GNMMajorVersion.V4, "variant": gnm_numpy.GNMVariant.HEAD}
    gnm_np = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, **release)
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    lap("load")

    if video:
        detector = sliding_window_detector.SlidingWindowDetector(model=landmark_model)
        boxes = box.DetectorTrackerBoxProcessor(
            tracker=landmark_tracker.LandmarkTracker(model=landmark_model, detector=detector)
        )
    else:
        detector = iterative_detector.IterativeDetector(model=landmark_model)
        boxes = box.IndependentImageBoxProcessor(detector=detector)
    read_images, *seed_parameters = collection_builder.CollectionBuilder.from_scenario(
        sample.scenario, gnm_np=gnm_np, image_processor=sample.image_processor
    ).processors
    observations, parameters = pipeline.ProcessorPipeline(
        processors=(
            read_images,
            boxes,
            landmarks_processor.DenseLandmarksProcessor(
                model=landmark_model, refinement_steps=1 if video else 0
            ),
            *seed_parameters,
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics.IntrinsicsFromImageSizeProcessor(fov_degrees=settings["fov"]),
            gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
            pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
        )
    ).process(collection_module.Collection(), parameters_module.FittingParameters())
    points = np.asarray(observations.landmarks.points[0, :, 0])  # (frames, 729, 2)
    weights = np.asarray(observations.landmarks.weights[0, :, 0])
    used = weights > 0
    lap("landmarks")
    stats = {
        "video": video,
        "frames": frames,
        "tracked": int(used.any(axis=1).sum()),
        "fps": fps,
        "width": width,
        "height": height,
        "gpu": jax.devices()[0].device_kind,
    }
    if not stats["tracked"]:
        return {"files": {}, "stats": stats}

    fitter = first_order_fitter.FirstOrderFitter(
        stages=_stages(video, settings["steps"]),
        forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
            gnm_jnp=gnm_jnp, parameters=parameters, collection=collection
        ),
        losses=face_losses.build_face_loss(gnm_np=gnm_np),
    )
    observations, parameters = fitter.process(observations, parameters)
    fitted = next(
        parameters_module.iter_parameter_batches(pending.require(parameters.gnm, "parameters.gnm"))
    )
    fitted = {k: fitted[k] for k in ("identity", "expression", "rotations", "translation")}
    lap("fit")

    vertices = np.asarray(gnm_np(**fitted), np.float32)
    K = np.asarray(parameters.camera.intrinsic_matrix, np.float32).reshape(-1, 3, 3)[0]
    landmark_vertices = np.asarray(landmark_model.decoder.metadata.landmark_indices)
    projected = vertices[:, landmark_vertices] @ K.T
    errors = np.linalg.norm(projected[..., :2] / projected[..., 2:] - points, axis=-1)
    # without the corneas, which would hide the irises, as in upstream's renderings
    faces, _ = render_common.resolve_gnm_triangles(gnm_np)
    joints = list(gnm_np.joint_names)
    arrays = io.BytesIO()
    np.savez_compressed(
        arrays,
        **{**fitted, "identity": fitted["identity"][0]},
        vertices=vertices,
        faces=faces,
        colors=(vertex_colors.get_vertex_colors(gnm_np) * 255).clip(0, 255).astype(np.uint8),
        landmarks=points,
        landmark_weights=weights,
        landmark_vertices=landmark_vertices,
        joint_names=np.array(joints),
        K=K,
    )
    mapper = openxr_conversion.OpenXRConversion.from_remote(release["version"])
    blendshapes = mapper.pca_to_openxr(
        fitted["expression"],
        left_eye_rotation=fitted["rotations"][:, joints.index("left_eye")],
        right_eye_rotation=fitted["rotations"][:, joints.index("right_eye")],
    )
    files = {
        "gnm.npz": arrays.getvalue(),
        "openxr.csv": _openxr_csv(mapper.output_expression_names, blendshapes, fps),
    }

    panels = _panels(images, observations, parameters, gnm_np)
    if video:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "overlay.mp4"
            with mediapy.VideoWriter(path, (height // 2 * 2, width * 3 // 2 * 2), fps=fps) as out:
                for panel in panels:
                    out.add_image(panel[: out.shape[0], : out.shape[1]])
            files["overlay.mp4"] = path.read_bytes()
    else:
        [panel] = panels
        _, jpeg = cv2.imencode(".jpg", panel[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        files["overlay.jpg"] = jpeg.tobytes()
    lap("render")
    return {
        "files": files,
        "stats": {
            **stats,
            "focal_px": float(K[0, 0]),
            "landmark_error_px": float(errors[used].mean()),
            "timings": timings,
            "peak_memory_gb": jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 1e9,
        },
    }
