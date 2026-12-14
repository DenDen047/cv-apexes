"""GPU side of ContextDepth: outpainting with OneReward and depth with MoGe-2, on Modal."""

import modal

REPO = "https://github.com/Zeyu-Xiao/contextdepth"
REVISION = "47c4f8cc6a9ea7db6a155bfcecd9653f63861391"  # the commit of the trial
CODE_DIR = "/opt/contextdepth"
# Hugging Face repos and pinned revisions. FLUX.1-Fill-dev is gated: the account of the Modal
# secret "huggingface" must have accepted its terms. Upstream's prepare_weights.py checks every
# file and tensor it uses against the hashes in install-contextdepth/weights.py.
FLUX = ("black-forest-labs/FLUX.1-Fill-dev", "7326a96224b2513681b5d97281c83af967926bb6")
ONEREWARD = ("bytedance-research/OneReward", "13f35c0ddf9a9fe24a19c19be1a5f5845791e974")
SIGLIP2 = ("google/siglip2-so400m-patch16-384", "dd658faac399427308559e2c3ac1e99cbe43845d")
# The optional DIODE reference bank, from MoGe's evaluation release (573 MB)
DIODE = (
    "Ruicheng/monocular-geometry-evaluation",
    "574610d77c0cc14d911a1ff46ec529ba934c8960",
    "DIODE.zip",
    "3f3047150d309f822fc5dc68aa9a67c7eb3a1eb358c65420e85ffb36274af98a",
)
DIODE_ROOT = f"{CODE_DIR}/data/moge_eval/DIODE"

# Upstream's defaults (models.yaml and docs/usage.md); the trial ran all of them
DEFAULT_EXPANSION = 0.1
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_DEPTH_BATCH_SIZE = 1
# Upstream does not resize; the trial shrank its own photos to about 1024 px on the longer side,
# which took 3 to 4 minutes each on an A100, where the full size takes much longer
DEFAULT_MAX_SIDE = 1024


def _download_weights() -> None:
    """Download and check the weights as docs/installation.md, sections 3 and 4."""
    import hashlib
    import shutil
    import subprocess
    import zipfile
    from pathlib import Path

    from huggingface_hub import hf_hub_download, snapshot_download

    def prepare(*args: str) -> None:
        subprocess.run(
            ["python", "install-contextdepth/prepare_weights.py", *args], cwd=CODE_DIR, check=True
        )

    weights = Path(CODE_DIR) / "weights"
    prepare("depth", "--model", "moge2")
    snapshot_download(
        FLUX[0],
        revision=FLUX[1],
        local_dir=weights / "FLUX.1-Fill-dev",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "text_encoder/*",
            "text_encoder_2/*",
            "vae/*",
            "LICENSE*",
            "POLICY.md",
            "README.md",
        ],
    )
    prepare("flux-base")
    # the original OneReward transformer becomes verified BF16 weights; the download goes
    original = Path("/tmp/OneReward-original")
    snapshot_download(
        ONEREWARD[0],
        revision=ONEREWARD[1],
        local_dir=original,
        allow_patterns=["flux.1-fill-dev-OneReward-transformer/*", "LICENSE*", "README.md"],
    )
    prepare("onereward", "--source", str(original / "flux.1-fill-dev-OneReward-transformer"))
    shutil.rmtree(original)
    # the reference bank: SigLIP2's vision tower and DIODE
    siglip = Path("/tmp/siglip2-original")
    snapshot_download(
        SIGLIP2[0],
        revision=SIGLIP2[1],
        local_dir=siglip,
        allow_patterns=["*.safetensors", "*.json"],
    )
    prepare("siglip2", "--source", str(siglip))
    shutil.rmtree(siglip)
    repo, revision, name, sha256 = DIODE
    archive = Path(
        hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir="/tmp/diode")
    )
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        raise ValueError(f"{name}: unexpected SHA256 {digest.hexdigest()}")
    with zipfile.ZipFile(archive) as z:
        z.extractall(Path(DIODE_ROOT).parent)
    shutil.rmtree("/tmp/diode")
    if not (Path(DIODE_ROOT) / ".index.txt").is_file():
        raise FileNotFoundError(f"{DIODE_ROOT}/.index.txt")


# Python 3.12, torch 2.7.0+cu128 and the pins of install-contextdepth/requirements.txt, as
# docs/installation.md. setup_upstreams.py clones OneReward, MoGe-2 and utils3d at upstream's
# pinned commits. MoGe-2's weights moved from Ruicheng/ to microsoft/moge-2-vitl-normal on
# 2026-12-11 with the same bytes; the trial changed prepare_weights.py's repo id the same way.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0", "libegl1")
    .pip_install("setuptools==80.10.2", "wheel")
    .pip_install(
        "torch==2.7.0", "torchvision==0.22.0", index_url="https://download.pytorch.org/whl/cu128"
    )
    .run_commands(
        f"git clone {REPO} {CODE_DIR} && cd {CODE_DIR} && git checkout {REVISION}",
        f'sed -i \'s#"Ruicheng/moge-2-vitl-normal"#"microsoft/moge-2-vitl-normal"#\' '
        f"{CODE_DIR}/install-contextdepth/prepare_weights.py",
        f"cd {CODE_DIR} && pip install -r install-contextdepth/requirements.txt",
        f"cd {CODE_DIR} && python install-contextdepth/setup_upstreams.py --install --group core",
        f"cd {CODE_DIR} && pip install --no-deps -e third_party/utils3d",
        f"cd {CODE_DIR} && python install-contextdepth/check_installation.py --with-bank",
    )
    .run_function(
        _download_weights,
        secrets=[modal.Secret.from_name("huggingface")],
        memory=65536,
        timeout=7200,
    )
)

app = modal.App("cv-apexes-context-depth", image=image)

with image.imports():
    import io
    import json
    import sys
    import tempfile
    import time
    from pathlib import Path

    import numpy as np
    import torch
    from PIL import Image, ImageOps

    sys.path.insert(0, CODE_DIR)
    from contextdepth import ContextDepthPipeline


def _intrinsics(prediction: "object", known: "np.ndarray | None") -> list | None:
    """Return the pixel intrinsics of a prediction: its estimate, or the camera that was given."""
    camera = getattr(prediction, "camera", None)
    if camera is not None and camera.intrinsics is not None:
        return np.asarray(camera.intrinsics, dtype=np.float64).tolist()
    return None if known is None else np.asarray(known, dtype=np.float64).tolist()


@app.function(gpu=["L40S", "A100-80GB"], memory=65536, timeout=1800)
def predict(image_bytes: bytes, camera: list | None, settings: dict) -> dict:
    """Outpaint a photo and estimate the depth of it and of each outpainting, as ``run.py infer``.

    Parameters
    ----------
    image_bytes
        The photo file as uploaded.
    camera
        Optional 3x3 pixel intrinsics of the photo as uploaded; ``None`` lets the model estimate
        the camera.
    settings
        ``max_side`` (longer side in pixels the photo is shrunk to, or ``None`` to keep it),
        ``expansion`` (fraction per side, or ``[top, bottom, left, right]``), ``seeds``,
        ``reference_bank`` (select a prediction with DIODE), ``offload`` (OneReward's model CPU
        offload) and ``depth_batch_size``.

    Returns
    -------
    dict
        ``files``: upstream's ``result.save()`` (``direct.npz``, ``candidate<i>.png`` and
        ``.npz``, ``result.json``, ``selected.npz`` with the reference bank), the photo as used
        (``query.png``) and ``cameras.json`` (the pixel intrinsics of each prediction).
        ``stats``: ``size`` (width and height used), ``scale`` (of the photo), ``selection``,
        ``timings`` (seconds of ``outpainting`` and ``depth``), ``gpu`` and ``peak_memory_gb``.
    """
    with Image.open(io.BytesIO(image_bytes)) as photo:
        rgb = ImageOps.exif_transpose(photo).convert("RGB")
    scale = 1.0
    max_side = settings["max_side"]
    if max_side and max(rgb.size) > max_side:
        scale = max_side / max(rgb.size)
        rgb = rgb.resize(
            (round(rgb.width * scale), round(rgb.height * scale)), Image.Resampling.LANCZOS
        )
    image = np.asarray(rgb)
    known = None
    if camera is not None:
        known = np.asarray(camera, dtype=np.float64)
        known[:2] *= scale  # fx, cx and fy, cy follow the resize

    expansion = settings["expansion"]
    options = {"offload": "model"} if settings["offload"] else {}
    torch.cuda.reset_peak_memory_stats()
    with ContextDepthPipeline(
        device="cuda:0",
        expansion=tuple(expansion) if isinstance(expansion, list) else expansion,
        seeds=tuple(settings["seeds"]),
        depth_batch_size=settings["depth_batch_size"],
        generation_options=options,
        reference_bank="diode" if settings["reference_bank"] else None,
        diode_root=DIODE_ROOT if settings["reference_bank"] else None,
    ) as pipeline:
        start = time.perf_counter()
        contexts = pipeline.generate(image)
        pipeline.release_generation()
        generated = time.perf_counter()
        result = pipeline(image, camera=known, outpaintings=contexts)
        torch.cuda.synchronize()
        done = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        result.save(out)
        Image.fromarray(image).save(out / "query.png")
        cameras = {"direct": _intrinsics(result.direct, known)}
        for i, item in enumerate(result.candidates):
            mapped = None if known is None else item.outpainting.map_intrinsics(known)
            cameras[f"candidate{i}"] = _intrinsics(item.prediction, mapped)
        if result.selected is not None:
            cameras["selected"] = _intrinsics(result.selected, known)
        (out / "cameras.json").write_text(json.dumps(cameras))
        files = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}

    selection = None
    if result.selection is not None:
        selection = {
            "arm": result.selection.selected_arm,
            "reference": result.reference_uid,
        }
    return {
        "files": files,
        "stats": {
            "size": [int(image.shape[1]), int(image.shape[0])],
            "scale": scale,
            "selection": selection,
            "timings": {"outpainting": generated - start, "depth": done - generated},
            "gpu": torch.cuda.get_device_name(),
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        },
    }
