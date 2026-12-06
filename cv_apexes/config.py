"""Personal settings read from config.toml, which git ignores."""

import tomllib
from pathlib import Path

from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.toml"


class Paths(BaseModel):
    """Local folders."""

    output_dir: Path = Path("outputs")


class ModalSettings(BaseModel):
    """Where GPU inference runs."""

    environment: str | None = None


class Assets(BaseModel):
    """Model files that need registration and cannot be redistributed.

    Relative zip paths start at ``dir``, which can be a mounted network share.
    """

    dir: Path = Path(".")
    smplx_zip: Path | None = None
    mano_zip: Path | None = None


class Config(BaseModel):
    """All personal settings."""

    paths: Paths = Paths()
    modal: ModalSettings = ModalSettings()
    assets: Assets = Assets()


def load_config(path: Path = CONFIG_PATH) -> Config:
    """Read config.toml, falling back to defaults when it does not exist.

    Relative paths are resolved against the repository root.
    """
    config = Config.model_validate(tomllib.loads(path.read_text())) if path.exists() else Config()
    output_dir = config.paths.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    config.paths.output_dir = output_dir

    assets = config.assets
    assets.dir = assets.dir.expanduser()
    if not assets.dir.is_absolute():
        assets.dir = REPO_ROOT / assets.dir
    if assets.smplx_zip is not None:
        assets.smplx_zip = assets.dir / assets.smplx_zip.expanduser()
    if assets.mano_zip is not None:
        assets.mano_zip = assets.dir / assets.mano_zip.expanduser()
    return config
