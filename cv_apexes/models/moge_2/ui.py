"""MoGe-2: MoGe-3's page with MoGe-2's checkpoints, run in MoGe-3's Modal app."""

from cv_apexes.models.moge_3 import ui as moge_3
from cv_apexes.teasers import Teaser
from cv_apexes.theme import model_header

TASK = "image-to-depth"
NAME = "MoGe-2"
PAPER = "https://arxiv.org/abs/2507.02546"
CODE = "https://github.com/microsoft/MoGe"
ACCENT = ("#6B4A2B", "#D2AE86")  # walnut, a darker sibling of MoGe-3's burnt orange
OUTPUT_FOLDER = "moge_2"
LEDE = "Metric point map, depth, normals and field of view from one photo, without refinement."
TEASER = Teaser(
    "https://wangrc.site/MoGe2Page/static/videos/teaser/moge-2-demo_sound2_crf22.mp4",
    frame=1500,
)


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(TASK, NAME, LEDE, PAPER, CODE, "CC BY-NC-SA 4.0, non-commercial")
    moge_3.page(
        OUTPUT_FOLDER,
        "v2",
        "moge-2-vitl-normal",
        "Upstream's default is ViT-L with normals. ViT-L without normals gives no normal map, "
        "and its shaded 3D look keeps the photo's colors; ViT-B and ViT-S are smaller and faster.",
        "Overrides the level; upstream suggests 1200 to 2500 for MoGe-2.",
    )
