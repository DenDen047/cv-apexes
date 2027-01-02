"""Models shown in the web UI, grouped by task in the order listed."""

from types import ModuleType

from cv_apexes.models.context_depth import ui as context_depth
from cv_apexes.models.depth_pro_2 import ui as depth_pro_2
from cv_apexes.models.exmr import ui as exmr
from cv_apexes.models.face_anything import ui as face_anything
from cv_apexes.models.fdanyone import ui as fdanyone
from cv_apexes.models.fk4world import ui as fk4world
from cv_apexes.models.foundation_stereo import ui as foundation_stereo
from cv_apexes.models.gnm_head import ui as gnm_head
from cv_apexes.models.gvhmr import ui as gvhmr
from cv_apexes.models.moge_2 import ui as moge_2
from cv_apexes.models.moge_3 import ui as moge_3
from cv_apexes.models.moge_4d import ui as moge_4d
from cv_apexes.models.terzi import ui as terzi
from cv_apexes.models.unibody import ui as unibody
from cv_apexes.models.wearact import ui as wearact
from cv_apexes.models.worldmirror_3 import ui as worldmirror_3

MODELS: list[ModuleType] = [
    depth_pro_2,
    moge_3,
    moge_2,
    context_depth,
    foundation_stereo,
    exmr,
    gvhmr,
    unibody,
    fdanyone,
    terzi,
    wearact,
    gnm_head,
    face_anything,
    worldmirror_3,
    moge_4d,
    fk4world,
]


def slug(model: ModuleType) -> str:
    """Folder name of the model, such as ``depth_pro_2``."""
    return model.__name__.split(".")[-2]
