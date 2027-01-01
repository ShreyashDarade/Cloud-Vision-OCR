"""These addresses exist only when the operator turned payments on."""

from datetime import datetime

from fastapi import APIRouter, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.api.dependencies import SignedIn
from app.core.config import get_settings
from app.core.database import transaction
from app.modules.billing import service
from app.modules.billing.plans import Plan, all_plans

router = APIRouter(prefix="/billing", tags=["billing"])
LARGEST_EVENT = 512 * 1024


class ChoosePlan(BaseModel):
    plan: str = Field(max_length=40)


class CurrentPlan(BaseModel, from_attributes=True):
    plan: str
    status: str
    period_end: datetime | None
    ends: bool
    next_plan: str | None


class BillingView(BaseModel):
    plans: list[Plan]
    free_pages: int | None
    current: CurrentPlan | None


class Checkout(BaseModel):
    transaction_id: str
    client_token: str
    environment: str


class CustomerPage(BaseModel):
    address: str


@router.get("")
def billing(who: SignedIn) -> BillingView:
    with transaction() as session:
        row = service.subscription_of(session, who.user.id)
        return BillingView(
            plans=list(all_plans().values()),
            free_pages=get_settings().monthly_pages_per_account,
            current=CurrentPlan.model_validate(row) if row else None,
        )


@router.post("/checkout", status_code=201)
def checkout(chosen: ChoosePlan, who: SignedIn) -> Checkout:
    transaction_id, token, environment = service.start_checkout(who.user, chosen.plan)
    return Checkout(transaction_id=transaction_id, client_token=token, environment=environment)


@router.put("/plan", status_code=202)
def change_plan(chosen: ChoosePlan, who: SignedIn) -> None:
    service.change_plan(who.user, chosen.plan)


@router.post("/cancel", status_code=202)
def cancel(who: SignedIn) -> None:
    service.cancel(who.user)


@router.post("/keep", status_code=202)
def keep(who: SignedIn) -> None:
    service.keep(who.user)


@router.post("/customer-page", status_code=201)
def customer_page(who: SignedIn) -> CustomerPage:
    """Invoices and payment methods, on Paddle's own page."""
    return CustomerPage(address=service.customer_page(who.user))


@router.post("/paddle", include_in_schema=False)
async def paddle_event(request: Request, paddle_signature: str = Header(default="")) -> Response:
    body = b""
    async for part in request.stream():
        body += part
        if len(body) > LARGEST_EVENT:
            return Response(status_code=413)
    accepted = await run_in_threadpool(service.receive, body, paddle_signature)
    return Response(status_code=200 if accepted else 401)
