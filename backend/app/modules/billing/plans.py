"""The plans an operator offers, from the file they wrote."""

from functools import lru_cache

import yaml
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import REPOSITORY_ROOT, get_settings


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]{1,38}$")
    name: str = Field(max_length=60)
    summary: str = Field(default="", max_length=200)
    monthly_pages: int = Field(ge=1)
    # In the smallest unit, as Paddle counts: 900 is 9.00.
    price: int = Field(ge=1)
    currency: str = Field(pattern=r"^[A-Z]{3}$")


def is_on() -> bool:
    return get_settings().paddle_api_key is not None


@lru_cache
def all_plans() -> dict[str, Plan]:
    """Smallest first, so moving down or up is a matter of order."""
    path = REPOSITORY_ROOT / get_settings().plans_file
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))["plans"] or []
    plans = sorted((Plan.model_validate(row) for row in rows), key=lambda plan: plan.monthly_pages)
    return {plan.id: plan for plan in plans}
