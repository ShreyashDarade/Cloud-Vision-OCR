"""Chooses the resolution a page is rendered at for one engine."""

import math
from dataclasses import dataclass

from foliotext.modules.engines.contract import InputRules
from foliotext.modules.inspection.contract import PageInspection

LOWEST, HIGHEST = 200, 400
OUTLINED_DPI = 400


@dataclass(frozen=True)
class RenderPlan:
    dpi: int
    reason: str


def plan_render(page: PageInspection, rules: InputRules, *, asked: int | None = None) -> RenderPlan:
    signs = page.signs
    source = signs.source_dpi
    if asked:
        dpi, reason = float(asked), "You chose this resolution."
    elif page.kind == "outlined":
        dpi, reason = OUTLINED_DPI, "Drawn letters are rendered finely."
    elif source and page.kind in ("scanned", "scanned_ocr", "photographed"):
        dpi = min(max(source, LOWEST), HIGHEST)
        if source < LOWEST:
            reason = f"Enlarged from about {round(source)} DPI so small letters can be read."
        elif source > HIGHEST:
            reason = f"Reduced from about {round(source)} DPI."
        else:
            reason = "The page's own resolution."
    else:
        dpi, reason = float(rules.dpi), "The resolution this engine works best at."

    inches = signs.width_pt / 72, signs.height_pt / 72
    limits = []
    if rules.longest_side:
        limits.append(rules.longest_side / max(inches))
    if rules.most_pixels:
        limits.append(math.sqrt(rules.most_pixels / (inches[0] * inches[1])))
    if limits and min(limits) < dpi:
        dpi, reason = min(limits), "The largest image this engine accepts."
    return RenderPlan(max(int(dpi), 36), reason)
