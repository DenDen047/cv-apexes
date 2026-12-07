"""Upload registration-only model files to a private Modal volume.

Models that need SMPL, SMPL-X, MANO or PromptHMR mount this volume. The zips are uploaded as they
are, under fixed names, and each model unpacks what it needs.
"""

import modal

from cv_apexes.config import load_config

VOLUME_NAME = "cv-apexes-assets"
MOUNT_PATH = "/assets"
SMPLX_ZIP = "smplx/models_smplx_v1_1.zip"  # SMPL-X v1.1 (NPZ+PKL), smpl-x.is.tue.mpg.de
MANO_ZIP = "mano/mano_v1_2.zip"  # MANO "Models & Code", mano.is.tue.mpg.de
SMPL_ZIP = "smpl/SMPL_python_v.1.1.0.zip"  # SMPL "Python" v1.1.0, smpl.is.tue.mpg.de
PROMPTHMR_DIR = "prompthmr"  # PromptHMR's data/ folder: pretrain/phmr and body_models


def volume() -> modal.Volume:
    """Return the assets volume, creating it on first use."""
    return modal.Volume.from_name(
        VOLUME_NAME, create_if_missing=True, environment_name=load_config().modal.environment
    )


def upload() -> None:
    """Upload the files listed under ``[assets]`` in config.toml."""
    assets = load_config().assets
    files = {
        SMPLX_ZIP: assets.smplx_zip,
        MANO_ZIP: assets.mano_zip,
        SMPL_ZIP: assets.smpl_zip,
        PROMPTHMR_DIR: assets.prompthmr_dir,
    }
    with volume().batch_upload(force=True) as batch:
        for remote_path, local_path in files.items():
            if local_path is None or not local_path.exists():
                print(f"skip {remote_path}: {local_path or 'not set in config.toml'} not found")
                continue
            if local_path.is_dir():
                batch.put_directory(local_path, remote_path)
            else:
                batch.put_file(local_path, remote_path)
            print(f"upload {local_path} -> {VOLUME_NAME}:/{remote_path}")


if __name__ == "__main__":
    upload()
