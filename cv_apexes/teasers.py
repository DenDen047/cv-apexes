"""Pictures of the models for the overview page, taken from their papers' pages.

The pictures belong to the papers' authors, so they are not in the repository. Each model names
its picture in ``TEASER``; the UI downloads it once in the background, takes one frame, crops it
to a card and keeps the result under ``.cache/teasers/``, which git ignores.
"""

import hashlib
import sys
import tempfile
import threading
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import av
from PIL import Image, ImageOps

from cv_apexes.config import REPO_ROOT

CACHE = REPO_ROOT / ".cache" / "teasers"
# Card pictures: 16:10, wide enough for a sharp card on a high-density screen
SIZE = (960, 600)
VIDEO_SUFFIXES = (".mp4", ".webm", ".mov")


@dataclass(frozen=True)
class Teaser:
    """Where a model's picture comes from.

    Parameters
    ----------
    url
        An image, an animated GIF or a video.
    frame
        The frame to take from a GIF or a video.
    crop
        ``(left, top, right, bottom)`` as fractions of the frame, applied before the picture is
        cut to 16:10 around its center.
    """

    url: str
    frame: int = 0
    crop: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

    def path(self, slug: str) -> Path:
        """Return the card picture's file, named after the source so that an edit fetches anew."""
        key = hashlib.sha1(repr(self).encode()).hexdigest()[:10]
        return CACHE / f"{slug}-{key}.webp"


def _frame(source: Path, teaser: Teaser) -> Image.Image:
    if teaser.url.lower().endswith(VIDEO_SUFFIXES):
        with av.open(str(source)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                if index == teaser.frame:
                    return frame.to_image()
        raise ValueError(f"{teaser.url} has fewer than {teaser.frame + 1} frames")
    image = Image.open(source)
    image.seek(teaser.frame)
    return ImageOps.exif_transpose(image).convert("RGB")


def fetch(slug: str, teaser: Teaser) -> Path:
    """Download the picture, cut it to a card and save it under ``CACHE``."""
    CACHE.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(teaser.url, headers={"User-Agent": "cv-apexes"})
    with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".download") as download:
        with urllib.request.urlopen(request, timeout=60) as response:
            while chunk := response.read(1 << 20):
                download.write(chunk)
        download.flush()
        image = _frame(Path(download.name), teaser)
    left, top, right, bottom = teaser.crop
    width, height = image.size
    image = image.crop(
        (round(left * width), round(top * height), round(right * width), round(bottom * height))
    )
    card = ImageOps.fit(image, SIZE, Image.Resampling.LANCZOS)
    path = teaser.path(slug)
    partial = path.with_suffix(".partial")
    card.save(partial, "WEBP", quality=85)
    partial.replace(path)
    # pictures of an earlier source of this model
    for old in CACHE.glob(f"{slug}-*.webp"):
        if old != path:
            old.unlink()
    return path


def fetch_missing(teasers: Iterable[tuple[str, Teaser]]) -> threading.Thread:
    """Fetch every picture not cached yet, one after the other, in a background thread.

    A picture that fails is reported and left out; its card shows a plain panel instead.
    """
    missing = [(slug, teaser) for slug, teaser in teasers if not teaser.path(slug).exists()]

    def work() -> None:
        for slug, teaser in missing:
            try:
                fetch(slug, teaser)
            except Exception as error:  # noqa: BLE001 - one bad picture must not stop the rest
                print(
                    f"Could not fetch the picture of {slug} from {teaser.url}: {error}",
                    file=sys.stderr,
                )

    thread = threading.Thread(target=work, name="teasers", daemon=True)
    thread.start()
    return thread
