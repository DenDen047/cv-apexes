"""Models shown in the web UI, grouped by task in the order listed."""

from types import ModuleType

from cv_apexes.models.depth_pro_2 import ui as depth_pro_2

MODELS: list[ModuleType] = [depth_pro_2]
