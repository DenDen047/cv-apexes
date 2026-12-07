"""GPU side of TERZI: person mask, SMPL-X body and garment generation run on Modal."""

import modal

from cv_apexes.assets import MOUNT_PATH, SMPLX_ZIP, volume
from cv_apexes.config import load_config
from cv_apexes.models.terzi import prompthmr

# The masked models generate only the garments a garment mask selects; the students sample in one
# step instead of 12 + 12
MODEL_NAMES = ("terzi", "terzi_masked", "terzi_student", "terzi_masked_student")
MASKED_MODELS = ("terzi_masked", "terzi_masked_student")
# Hole filling of the garment surface: patch (TERZI's default) fills every hole, using the body
# for large ones; fast fills only holes below 10 cm, as in the paper's numbers
HOLES = ("patch", "fast", "none")
# Where the SMPL-X body comes from. PromptHMR is what the paper and the owner's trial used;
# SAM 3D Body is mapped from its MHR mesh; "uploaded" takes the caller's vertices.
BODY_SOURCES = ("prompthmr", "sam3dbody", "uploaded")
BODY_LABELS = {"prompthmr": "PromptHMR", "sam3dbody": "SAM 3D Body", "uploaded": "uploaded"}
# Parts of the automatic garment mask, as in the trial's sam_garment_mask.py
GARMENT_PARTS = ("top", "bottom")

TERZI_REPO = "https://github.com/emirhanbilgic/TERZI"
TERZI_REVISION = "7a02a2c9db1e178b4ada8a29ea0165a96a9930bd"  # TRELLIS.2 submodule at 5565d24
TERZI_DIR = "/opt/TERZI"
# The body comes from SAM 3D Body. Its MHR mesh is carried over to the SMPL-X topology with the
# barycentric map of MHR's SMPL conversion tool, the first step of that tool.
SAM3D_REPO = "https://github.com/facebookresearch/sam-3d-body"
SAM3D_REVISION = "b5c765a0d89d789985e186d396315e7590887b94"
SAM3D_DIR = "/opt/sam-3d-body"
MHR_MAP_URL = (
    "https://raw.githubusercontent.com/facebookresearch/MHR/"
    "eaa6b64da221e15cded4d0141bd85870beb5969d/tools/mhr_smpl_conversion/assets/"
    "mhr2smplx_mapping.npz"
)
MHR_MAP = "/opt/mhr/mhr2smplx_mapping.npz"
# SAM 3D Body loads its DINOv3 backbone code through torch.hub; this pinned copy is used instead.
DINOV3_REPO = "https://github.com/facebookresearch/dinov3"
DINOV3_REVISION = "6876159a11b4df116f30f667f8c9888617df0751"
DINOV3_DIR = "/opt/dinov3"
# CUDA extensions of TRELLIS.2 at the revisions of TRELLIS.2's setup.sh in the owner's trial
NVDIFFRAST = "git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0"
CUMESH = "git+https://github.com/JeffreyXiang/CuMesh.git@12289e1062f0603f2f0d0771b02e1395d247f26f"
FLEXGEMM = (
    "git+https://github.com/JeffreyXiang/FlexGEMM.git@6dd94a859c26ee8246888502eada3dd8ad85532e"
)
UTILS3D = (
    "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
)
FLASH_ATTN = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
)
CUDA_ARCHS = "8.6;8.9"  # A10 and L4

# Hugging Face repos: (revision, files). DINOv3, RMBG-2.0 and SAM 3D Body are gated.
HF_HOME = "/weights/hf"
HF_REPOS = {
    "emirhanbilgic/TERZI": (
        "5e68d1a6c2f9dadda4046f9b789c7577b1a41a35",
        [f"{name}/*" for name in MODEL_NAMES],
    ),
    "microsoft/TRELLIS.2-4B": (
        "af44b45f2e35a493886929c6d786e563ec68364d",
        ["pipeline.json", "ckpts/shape_dec_next_dc_f16c32_fp16.*"],
    ),
    "microsoft/TRELLIS-image-large": (
        "25e0d31ffbebe4b5a97464dd851910efc3002d96",
        ["ckpts/ss_dec_conv3d_16l8_fp16.*"],
    ),
    "facebook/dinov3-vitl16-pretrain-lvd1689m": ("ea8dc2863c51be0a264bab82070e3e8836b02d51", None),
    "briaai/RMBG-2.0": (
        "6a88d6a65119856a743be87ec1e6bee6f08e1f93",
        ["*.json", "*.py", "*.safetensors"],
    ),
    "facebook/sam-3d-body-dinov3": ("11aaa346c7204874a1cbafe3d39a979080b2c55a", None),
    "facebook/sam-vit-huge": (
        "87aecf0df4ce6b30cd7de76e87673c49644bdf67",
        ["config.json", "preprocessor_config.json", "model.safetensors"],
    ),
}
SAM3D_HF = "facebook/sam-3d-body-dinov3"
SAM_HF = "facebook/sam-vit-huge"
# Triton compiles and FlexGEMM autotunes the sparse-convolution kernels on first use, which took
# about two minutes on a fresh container. Both caches are kept on this volume across runs.
CACHE_DIR = "/cache"
cache = modal.Volume.from_name(
    "cv-apexes-terzi-cache",
    create_if_missing=True,
    environment_name=load_config().modal.environment,
)


def _download_weights() -> None:
    """Download the pinned Hugging Face files and check each against its SHA256.

    The library code asks for the ``main`` revision, so ``refs/main`` is pointed at the pinned
    revision and the cache works offline.
    """
    import hashlib
    import time
    from pathlib import Path

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    for repo, (revision, patterns) in HF_REPOS.items():
        for attempt in range(5):
            try:
                folder = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns))
                break
            except Exception as error:  # noqa: BLE001 - network errors of any kind are retried
                print(f"{repo}: download failed ({error}), retrying")
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError(f"could not download {repo}")
        for entry in api.list_repo_tree(repo, revision=revision, recursive=True):
            path = folder / entry.path
            lfs = getattr(entry, "lfs", None)
            if lfs is None or not path.exists():
                continue
            digest = hashlib.sha256()
            with path.open("rb") as file:
                while chunk := file.read(1 << 24):
                    digest.update(chunk)
            if digest.hexdigest() != lfs.sha256:
                raise RuntimeError(f"{repo}/{entry.path} is corrupted (SHA256 mismatch)")
        refs = Path(HF_HOME) / "hub" / f"models--{repo.replace('/', '--')}" / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(revision)


def _use_local_dinov3() -> None:
    """Make SAM 3D Body's ``torch.hub.load("facebookresearch/dinov3", ...)`` use the pinned copy."""
    import torch

    hub_load = torch.hub.load

    def load(repo: str, model: str, *args: object, source: str = "github", **kwargs: object):
        if repo == "facebookresearch/dinov3":
            return hub_load(DINOV3_DIR, model, *args, source="local", **kwargs)
        return hub_load(repo, model, *args, source=source, **kwargs)

    torch.hub.load = load


def _check_install() -> None:
    """Load the CPU-loadable models once at build time, so missing pieces fail the build."""
    from huggingface_hub import snapshot_download
    from sam_3d_body import load_sam_3d_body
    from transformers import AutoModelForImageSegmentation, DINOv3ViTModel

    _use_local_dinov3()
    folder = snapshot_download(SAM3D_HF)
    load_sam_3d_body(f"{folder}/model.ckpt", device="cpu", mhr_path=f"{folder}/assets/mhr_model.pt")
    DINOv3ViTModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m")
    AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-2.0", trust_remote_code=True)


# Everything is compiled and downloaded while the image is built (CPU), so GPU time goes to
# inference only. The CUDA extensions are compiled for the GPUs used below.
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "curl", "build-essential", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.8.0", "torchvision==0.23.0", index_url="https://download.pytorch.org/whl/cu128"
    )
    .pip_install(
        FLASH_ATTN,
        UTILS3D,
        # TERZI requirements.txt and TRELLIS.2 setup.sh --basic, at the versions of the owner's
        # trial; transformers stays on 4.x because 5.x renames the DINOv3 layers TRELLIS.2 uses
        "transformers==4.57.6",
        "huggingface_hub==0.36.2",
        "safetensors==0.8.0",
        "trimesh==5.2.2",
        "opencv-python-headless==5.1.0.95",
        "scipy==1.15.3",
        "pillow==12.3.0",
        "numpy==2.2.6",
        "smplx==0.1.28",
        "kornia==0.8.2",
        "timm==1.0.31",
        "easydict==1.15",
        "einops==0.8.2",
        "plyfile==1.1.2",
        "tqdm==4.67.1",
        # SAM 3D Body (inference only) and the DINOv3 hub code it loads
        "pytorch-lightning==2.5.5",
        "yacs==0.1.8",
        "roma==1.5.4",
        "braceexpand==0.1.7",
        "omegaconf==2.3.0",
        "termcolor==3.1.0",
        # cv_apexes.config, imported through cv_apexes.assets
        "pydantic==2.11.9",
        # build tools for the CUDA extensions
        "ninja==1.13.0",
        "setuptools==78.1.1",
        "wheel==0.45.1",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": CUDA_ARCHS,
            "MAX_JOBS": "8",
            # add_python's interpreter was built with clang, which this image does not have
            "CC": "gcc",
            "CXX": "g++",
            "LDSHARED": "g++ -shared",
            "LDCXXSHARED": "g++ -shared",
        }
    )
    .run_commands(
        f"git clone {TERZI_REPO} {TERZI_DIR} && cd {TERZI_DIR} && git checkout {TERZI_REVISION} "
        "&& git submodule update --init --recursive",
        f"pip install --no-build-isolation {NVDIFFRAST} {CUMESH} {FLEXGEMM}",
        f"pip install --no-build-isolation {TERZI_DIR}/TRELLIS.2/o-voxel",
        f"git clone {SAM3D_REPO} {SAM3D_DIR} && cd {SAM3D_DIR} && git checkout {SAM3D_REVISION}",
        f"git clone {DINOV3_REPO} {DINOV3_DIR} && cd {DINOV3_DIR} && git checkout {DINOV3_REVISION}",
        f"mkdir -p $(dirname {MHR_MAP}) && "
        f"curl -fsSL --retry 5 --retry-all-errors -o {MHR_MAP} {MHR_MAP_URL}",
    )
    .env({"PYTHONPATH": f"{TERZI_DIR}:{TERZI_DIR}/TRELLIS.2:{SAM3D_DIR}", "HF_HOME": HF_HOME})
    .run_function(_download_weights, secrets=[modal.Secret.from_name("huggingface")], timeout=3600)
    .env({"HF_HUB_OFFLINE": "1"})
    .run_function(_check_install, memory=24576)
    .env(
        {
            "TRITON_CACHE_DIR": f"{CACHE_DIR}/triton",
            "FLEX_GEMM_AUTOTUNE_CACHE_PATH": f"{CACHE_DIR}/flex_gemm_autotune.json",
        }
    )
)

app = modal.App("cv-apexes-terzi", image=image)


@app.function(
    image=prompthmr.image,
    gpu=["L4", "A10"],
    memory=32768,
    timeout=600,
    volumes={MOUNT_PATH: volume()},
)
def estimate_prompthmr(image_png: bytes, box: list[float], K: list[list[float]]) -> dict:
    """PromptHMR body in its own container; see ``prompthmr.estimate``."""
    return prompthmr.estimate(image_png, box, K)


with image.imports():
    import gc
    import io
    import tempfile
    import time
    import zipfile
    from pathlib import Path

    import cv2
    import numpy as np
    import torch
    import trimesh
    from PIL import Image, ImageOps


def _smplx_model() -> str:
    """Unpack ``SMPLX_NEUTRAL.npz`` from the registration-only zip on the assets volume."""
    path = Path("/tmp/smplx/SMPLX_NEUTRAL.npz")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(f"{MOUNT_PATH}/{SMPLX_ZIP}") as archive:
            path.write_bytes(archive.read("models/smplx/SMPLX_NEUTRAL.npz"))
    return str(path)


def _free() -> None:
    """Release the GPU memory of models deleted by the caller."""
    gc.collect()
    torch.cuda.empty_cache()


def _person_mask(image: "np.ndarray") -> "np.ndarray":
    """Mask of the largest person-like region, from BiRefNet (RMBG-2.0) as in ``--auto-mask``."""
    from trellis2.pipelines import rembg

    birefnet = rembg.BiRefNet(model_name="briaai/RMBG-2.0")
    birefnet.cuda()
    alpha = np.asarray(birefnet(Image.fromarray(image)).getchannel(3))
    del birefnet
    _free()
    count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 127).astype(np.uint8))
    if count <= 1:
        raise ValueError("No person was found in the photo.")
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _estimate_body(image: "np.ndarray", mask: "np.ndarray", K: "np.ndarray") -> "np.ndarray":
    """SMPL-X vertices in the camera frame (meters) from SAM 3D Body, prompted with the mask box."""
    from huggingface_hub import snapshot_download
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

    _use_local_dinov3()
    folder = snapshot_download(SAM3D_HF)
    model, config = load_sam_3d_body(
        f"{folder}/model.ckpt", device="cuda", mhr_path=f"{folder}/assets/mhr_model.pt"
    )
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=config)
    ys, xs = np.nonzero(mask)
    box = np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], dtype=np.float32)
    people = estimator.process_one_image(
        image, bboxes=box, cam_int=torch.tensor(K, dtype=torch.float32)[None]
    )
    if not people:
        raise ValueError("SAM 3D Body found no person in the photo.")
    mhr_vertices = people[0]["pred_vertices"] + people[0]["pred_cam_t"]
    mhr_faces = estimator.faces
    del estimator, model
    _free()
    mapping = np.load(MHR_MAP)
    triangles = mhr_vertices[mhr_faces[mapping["triangle_ids"]]]
    return np.einsum("nk,nkd->nd", mapping["baryc_coords"], triangles)


def _auto_garment_mask(
    image: "np.ndarray",
    person: "np.ndarray",
    vertices: "np.ndarray",
    K: "np.ndarray",
    parts: tuple[str, ...],
) -> "np.ndarray":
    """Garment mask from SAM ViT-H, prompted with points from the body's projected joints.

    This is the trial's ``sam_garment_mask.py``: the top is prompted on the spine and the bottom
    on the thighs and shins, with negative points on the head, elbows and wrists and on the other
    part. Each part keeps SAM's highest-scoring mask; their union is cut to the person mask.
    """
    from transformers import SamModel, SamProcessor

    joints = np.load(_smplx_model())["J_regressor"] @ vertices.astype(np.float64)

    def mid(a: int, b: int, t: float = 0.5) -> "np.ndarray":
        return (1 - t) * joints[a] + t * joints[b]

    def uv(point: "np.ndarray") -> "np.ndarray":
        return np.array(
            [
                K[0, 0] * point[0] / point[2] + K[0, 2],
                K[1, 1] * point[1] / point[2] + K[1, 2],
            ]
        )

    height, width = person.shape
    top = [mid(3, 6), joints[6], mid(6, 9)]
    bottom = [mid(1, 4, 0.4), mid(2, 5, 0.4), mid(4, 7, 0.4), mid(5, 8, 0.4)]
    negative = [joints[i] for i in (15, 18, 19, 20, 21)]
    prompts = {"top": (top, bottom[:2]), "bottom": (bottom, top[1:2])}

    def in_image(p: "np.ndarray") -> bool:
        return 0 <= p[0] < width and 0 <= p[1] < height

    processor = SamProcessor.from_pretrained(SAM_HF)
    model = SamModel.from_pretrained(SAM_HF).cuda().eval()
    embeddings = None
    masks = []
    for part in parts:
        positive, extra = prompts[part]
        pos = [p for p in map(uv, positive) if in_image(p) and person[int(p[1]), int(p[0])]]
        neg = [p for p in map(uv, negative + extra) if in_image(p)]
        if not pos:
            continue  # this part is out of the photo
        points = [[[float(x), float(y)] for x, y in pos + neg]]
        labels = [[1] * len(pos) + [0] * len(neg)]
        inputs = processor(
            Image.fromarray(image),
            input_points=[points],
            input_labels=[labels],
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad():
            if embeddings is None:
                embeddings = model.get_image_embeddings(inputs["pixel_values"])
            out = model(
                image_embeddings=embeddings,
                input_points=inputs["input_points"],
                input_labels=inputs["input_labels"],
                multimask_output=True,
            )
        candidates = processor.image_processor.post_process_masks(
            out.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0][0].numpy()
        best = int(np.argmax(out.iou_scores[0, 0].cpu().numpy()))
        masks.append(candidates[best] & person)
    del model
    _free()
    if not masks or not np.any(masks):
        raise ValueError("The automatic garment mask found no garment; paint the garments instead.")
    return np.any(masks, axis=0)


def _viewer_scenes(garment: "trimesh.Trimesh", body: "trimesh.Trimesh") -> dict[str, bytes]:
    """GLBs of the body and the garment, upright and centered, for the browser viewer.

    ``both`` holds the two meshes; ``garment`` and ``body`` hold one each, placed exactly as in
    ``both``, so switching between them keeps the view.

    The garment's triangle winding is not consistent, so it gets one normal per face and
    double-sided materials, as TERZI's README advises for rendering.
    """
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    flip = np.diag([1.0, -1.0, -1.0])  # camera frame (y down, z forward) to y up, facing us
    center = (body.vertices.min(0) + body.vertices.max(0)) / 2
    parts = {}
    for name, mesh, color in (
        ("body", body, [200, 200, 200, 255]),
        ("garment", garment, [214, 96, 64, 255]),
    ):
        part = trimesh.Trimesh((mesh.vertices - center) @ flip.T, mesh.faces, process=False)
        if name == "garment":
            part.unmerge_vertices()
        part.visual = TextureVisuals(
            material=PBRMaterial(
                baseColorFactor=color, metallicFactor=0.0, roughnessFactor=0.8, doubleSided=True
            )
        )
        _ = part.vertex_normals  # cached normals are written to the GLB
        parts[name] = part
    scenes = {"both": ("body", "garment"), "garment": ("garment",), "body": ("body",)}
    glbs = {}
    for key, names in scenes.items():
        scene = trimesh.Scene()
        for name in names:
            scene.add_geometry(parts[name], geom_name=name)
        glbs[key] = scene.export(file_type="glb")
    return glbs


def _png(array: "np.ndarray | Image.Image") -> bytes:
    image = array if isinstance(array, Image.Image) else Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@app.function(
    gpu=["L4", "A10"],
    cpu=4.0,
    memory=32768,
    timeout=900,
    volumes={MOUNT_PATH: volume(), CACHE_DIR: cache},
)
def predict(
    image_bytes: bytes,
    model_name: str,
    seed: int,
    body_source: str,
    body_npz: bytes | None,
    focal_px: float | None,
    garment_mask_png: bytes | None = None,
    auto_mask_parts: tuple[str, ...] = (),
    holes: str = "patch",
) -> dict:
    """Generate the garment mesh of the person in one photo.

    Parameters
    ----------
    image_bytes
        The photo file as uploaded.
    model_name
        One of ``MODEL_NAMES``.
    seed
        Sampling seed; the same seed gives the same garment.
    body_source
        One of ``BODY_SOURCES``.
    body_npz
        With ``body_source="uploaded"``: an ``.npz`` with SMPL-X ``vertices`` in the camera frame
        (meters; x right, y down, z forward).
    focal_px
        Focal length in pixels, with the principal point at the image center. Required for an
        uploaded body. ``None`` uses the image diagonal, the default of both estimators.
    garment_mask_png
        For the masked models: a PNG the size of the photo, white over the garments to generate.
    auto_mask_parts
        For the masked models without ``garment_mask_png``: the parts of ``GARMENT_PARTS`` the
        automatic mask covers.
    holes
        One of ``HOLES``.

    Returns
    -------
    dict
        Meshes as file bytes (``garment_glb``, ``garment_obj``, ``body_glb``, and the viewer
        scenes ``scene_glb``, ``scene_garment_glb`` and ``scene_body_glb``),
        ``cond_png`` (TERZI's input crop), ``mask_png``, ``garment_mask_png`` (the mask used, or
        ``None``), ``body_vertices`` and ``K``, and ``stats`` (timings, GPU, peak memory, mesh
        size).
    """
    from terzi import TerziPipeline, load_body

    torch.cuda.reset_peak_memory_stats()
    timings: dict[str, float] = {}
    start = time.perf_counter()
    image = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB"))
    height, width = image.shape[:2]
    focal = focal_px or float(np.hypot(height, width))
    K = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    smplx_model = _smplx_model()
    if body_source not in BODY_SOURCES:
        raise ValueError(f"Unknown body source {body_source!r}.")
    if body_source == "uploaded" and not body_npz:
        raise ValueError("Upload a body file, or choose an estimator.")
    garment_mask = None
    mask_source = None
    if model_name in MASKED_MODELS:
        if garment_mask_png is not None:
            garment_mask = np.asarray(Image.open(io.BytesIO(garment_mask_png)).convert("L"))
            if garment_mask.shape != (height, width):
                raise ValueError(
                    f"The garment mask is {garment_mask.shape}, the photo {(height, width)}."
                )
            if not garment_mask.any():
                raise ValueError("The garment mask is empty.")
            garment_mask = garment_mask > 127
            mask_source = "painted"
        elif auto_mask_parts and set(auto_mask_parts) <= set(GARMENT_PARTS):
            mask_source = "auto: " + " + ".join(auto_mask_parts)
        else:
            raise ValueError(f"{model_name} needs a garment mask: paint it or pick parts.")

    mask = _person_mask(image)
    timings["mask"] = time.perf_counter() - start

    step = time.perf_counter()
    if body_source == "prompthmr":
        ys, xs = np.nonzero(mask)
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        estimate = estimate_prompthmr.remote(_png(image), box, K.tolist())
        body = load_body(vertices=estimate["vertices"], smplx_model=smplx_model)
    elif body_source == "sam3dbody":
        body = load_body(vertices=_estimate_body(image, mask, K), smplx_model=smplx_model)
    else:
        with tempfile.NamedTemporaryFile(suffix=".npz") as file:
            file.write(body_npz or b"")
            file.flush()
            body = load_body(file.name, smplx_model=smplx_model)
    timings["body"] = time.perf_counter() - step

    step = time.perf_counter()
    if mask_source is not None and garment_mask is None:
        garment_mask = _auto_garment_mask(image, mask, body.vertices, K, tuple(auto_mask_parts))
    timings["garment_mask"] = time.perf_counter() - step

    step = time.perf_counter()
    pipe = TerziPipeline.from_pretrained(model_name)
    timings["load"] = time.perf_counter() - step
    step = time.perf_counter()
    out = pipe(
        image,
        mask.astype(np.uint8) * 255,
        K,
        body,
        garment_mask=None if garment_mask is None else garment_mask.astype(np.uint8) * 255,
        seed=seed,
        holes=holes,
    )
    torch.cuda.synchronize()
    timings["generate"] = time.perf_counter() - step
    timings["total"] = time.perf_counter() - start
    cache.commit()

    scenes = _viewer_scenes(out.garment, out.body)
    return {
        "garment_glb": out.garment.export(file_type="glb"),
        "garment_obj": out.garment.export(file_type="obj").encode(),
        "body_glb": out.body.export(file_type="glb"),
        "scene_glb": scenes["both"],
        "scene_garment_glb": scenes["garment"],
        "scene_body_glb": scenes["body"],
        "cond_png": _png(out.cond),
        "mask_png": _png(mask.astype(np.uint8) * 255),
        "garment_mask_png": None
        if garment_mask is None
        else _png(garment_mask.astype(np.uint8) * 255),
        "body_vertices": body.vertices.astype(np.float32),
        "K": K,
        "stats": {
            "timings": timings,
            "gpu": torch.cuda.get_device_name(),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
            "vertices": len(out.garment.vertices),
            "faces": len(out.garment.faces),
            "body_source": BODY_LABELS[body_source],
            "garment_mask_source": mask_source,
            "focal_source": "given" if focal_px else "image diagonal",
        },
    }
