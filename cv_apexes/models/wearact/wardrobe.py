"""Upstream's wardrobe and examples for the WearAct page, fetched once into ``.cache/wearact/``.

WearAct's web demo ships 95 garment pictures, each with an instruction in English and Chinese
(``captions.json``), and the README two short dance videos with a garment and an instruction.
They belong to the authors and are not in this repository: the page downloads them from GitHub at
the pinned commit in a background thread, the first time it is built, and picking one fills the
garment and the instruction in.
"""

import json
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from cv_apexes.config import REPO_ROOT
from cv_apexes.models.wearact.remote import REVISION

CACHE = REPO_ROOT / ".cache" / "wearact"
INDEX = CACHE / "wardrobe.json"
RAW = f"https://raw.githubusercontent.com/TaobaoTmall-AlgorithmProducts/WearAct/{REVISION}"
TREE = (
    "https://api.github.com/repos/TaobaoTmall-AlgorithmProducts/WearAct/git/trees/"
    f"{REVISION}?recursive=1"
)
GARMENTS = "demo/src/streamedit/assets/garment_reference"
EXAMPLES = ("dance_01", "dance_02")
EXAMPLE_FILES = ("input.mp4", "reference.png", "prompt.txt", "prompt_zh.txt")
THUMB = 360
# Raised when the cached layout changes, so that an older cache is fetched anew
FORMAT = 2
# Upstream's folders, as the kinds the page filters by, in the order shown
KINDS = {"up": "Top", "coat": "Coat", "dress": "Dress", "skirt": "Skirt", "pant": "Trousers"}


@dataclass(frozen=True)
class Garment:
    """One garment of the wardrobe."""

    key: str
    kind: str
    name: str
    prompt_en: str
    prompt_zh: str
    image: str
    thumb: str


@dataclass(frozen=True)
class Example:
    """One of the README's examples."""

    name: str
    video: str
    reference: str
    prompt_en: str
    prompt_zh: str


_thread: threading.Thread | None = None


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "cv-apexes"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _save(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(content)
    partial.replace(path)


def _fetch_garment(key: str, entry: dict[str, str], source: str) -> dict[str, str]:
    """Download one garment picture and make its thumbnail."""
    image = CACHE / "garments" / f"{key}{Path(source).suffix.lower()}"
    if not image.exists():
        _save(image, _get(f"{RAW}/{GARMENTS}/{source}"))
    thumb = CACHE / "thumbs" / f"{key}.webp"
    if not thumb.exists():
        picture = ImageOps.exif_transpose(Image.open(image)).convert("RGB")
        picture.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)
        thumb.parent.mkdir(parents=True, exist_ok=True)
        picture.save(thumb, "WEBP", quality=85)
    kind = KINDS.get(Path(source).parent.name, "Top")
    return {
        "key": key,
        "kind": kind,
        "name": entry.get("garment_en") or key,
        "prompt_en": entry["en_short"],
        "prompt_zh": entry["cn_short"],
        "image": str(image),
        "thumb": str(thumb),
    }


def _fetch() -> None:
    """Download the wardrobe and the examples, then write the index that marks them ready."""
    captions = json.loads(_get(f"{RAW}/{GARMENTS}/captions.json"))["captions"]
    # upstream's demo finds each picture by its file name without extension (server/app.py)
    tree = json.loads(_get(TREE))["tree"]
    sources = {
        Path(item["path"]).stem: item["path"].removeprefix(f"{GARMENTS}/")
        for item in tree
        if item["type"] == "blob"
        and item["path"].startswith(f"{GARMENTS}/")
        and not item["path"].endswith(".json")
    }
    found = {key: entry for key, entry in captions.items() if key in sources}
    with ThreadPoolExecutor(8) as pool:
        garments = list(pool.map(lambda key: _fetch_garment(key, found[key], sources[key]), found))
    order = list(KINDS.values())
    garments.sort(key=lambda g: (order.index(g["kind"]), g["key"]))

    examples = []
    for name in EXAMPLES:
        folder = CACHE / "examples" / name
        for file in EXAMPLE_FILES:
            # the video is kept under the example's name, which the saved runs then show
            local = folder / (f"{name}.mp4" if file == "input.mp4" else file)
            if not local.exists():
                _save(local, _get(f"{RAW}/assets/examples/{name}/{file}"))
        examples.append(
            {
                "name": name,
                "video": str(folder / f"{name}.mp4"),
                "reference": str(folder / "reference.png"),
                "prompt_en": (folder / "prompt.txt").read_text().strip(),
                "prompt_zh": (folder / "prompt_zh.txt").read_text().strip(),
            }
        )
    _save(
        INDEX,
        json.dumps(
            {"revision": REVISION, "format": FORMAT, "garments": garments, "examples": examples}
        ).encode(),
    )
    missing = len(captions) - len(found)
    print(
        f"WearAct wardrobe: {len(garments)} garments and {len(examples)} examples in {CACHE}"
        + (f" ({missing} captions without a picture left out)" if missing else ""),
        file=sys.stderr,
    )


def _index() -> dict | None:
    try:
        index = json.loads(INDEX.read_text())
    except (OSError, ValueError):
        return None
    # an index of another upstream commit or cache layout is fetched anew
    current = index.get("revision") == REVISION and index.get("format") == FORMAT
    return index if current else None


def fetch_in_background() -> None:
    """Start downloading what is missing, unless it is all there or a download is running."""
    global _thread
    if _index() is not None or (_thread is not None and _thread.is_alive()):
        return

    def work() -> None:
        try:
            _fetch()
        except Exception as error:  # noqa: BLE001 - the page works without the wardrobe
            print(f"Could not fetch WearAct's wardrobe from GitHub: {error}", file=sys.stderr)

    _thread = threading.Thread(target=work, name="wearact-wardrobe", daemon=True)
    _thread.start()


def fetching() -> bool:
    """Whether a download is still running."""
    return _thread is not None and _thread.is_alive()


def garments() -> list[Garment]:
    """Return the wardrobe, or an empty list while it is not fetched."""
    index = _index()
    return [Garment(**g) for g in index["garments"]] if index else []


def examples() -> list[Example]:
    """Return the README's examples, or an empty list while they are not fetched."""
    index = _index()
    return [Example(**e) for e in index["examples"]] if index else []


def static_dir() -> str:
    """Folder the pictures and videos are served from."""
    CACHE.mkdir(parents=True, exist_ok=True)
    return str(CACHE)
