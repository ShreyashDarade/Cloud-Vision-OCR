"""Plans and payments. `apply` is the only code that changes what an account may use."""

import uuid
from datetime import datetime, timedelta
from functools import lru_cache

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.core import job_queue as jobs
from app.core.config import get_settings
from app.core.database import now, transaction
from app.core.exceptions import Conflict, Invalid, NotAllowed, NotFound
from app.core.logging import get_logger
from app.modules.accounts.models import User
from app.modules.billing.models import BillingEvent, CatalogEntry, Subscription
from app.modules.billing.paddle import Paddle
from app.modules.billing.plans import all_plans, is_on
from app.modules.billing.provider import BillingProblem, BillingProvider, Event, SubscriptionState

log = get_logger("billing")
# While Paddle tries a failed payment again, nothing is taken away.
STILL_PAID = {"active", "trialing", "past_due"}


@lru_cache
def provider() -> BillingProvider:
    key = get_settings().paddle_api_key
    if key is None:
        raise NotFound("payment")
    return Paddle(key.get_secret_value())


# Setting up


def set_up() -> list[str]:
    """Create what is missing at Paddle. Safe to repeat. Gives back what is left for a person."""
    found, left = provider().set_up(list(all_plans().values()), get_settings().public_url)
    with transaction() as session:
        for name, value in found.items():
            session.merge(CatalogEntry(name=name, value=value))
    return left


def catalog(session: Session) -> dict[str, str]:
    return {entry.name: entry.value for entry in session.scalars(select(CatalogEntry))}


def _price_of(session: Session, plan: str) -> str:
    price = catalog(session).get(f"price:{plan}")
    if plan not in all_plans() or price is None:
        raise Invalid("plan_unknown", "That plan is not offered.")
    return price


# What an account may use


def subscription_of(session: Session, user_id: uuid.UUID) -> Subscription | None:
    return session.get(Subscription, user_id)


def monthly_limit(session: Session, user_id: uuid.UUID) -> int | None:
    free = get_settings().monthly_pages_per_account
    if not is_on():
        return free
    row = subscription_of(session, user_id)
    plan = all_plans().get(row.plan) if row and row.status in STILL_PAID else None
    return max(plan.monthly_pages, free or 0) if plan else free


# What people do


def _require(user: User) -> Subscription:
    with transaction() as session:
        row = subscription_of(session, user.id)
    if row is None or row.status not in STILL_PAID:
        raise NotFound("plan")
    return row


def start_checkout(user: User, plan: str) -> tuple[str, str, str]:
    if user.email_confirmed_at is None:
        raise NotAllowed("email_not_confirmed", "Confirm your email address first.")
    with transaction() as session:
        row = subscription_of(session, user.id)
        if row and row.status in STILL_PAID:
            raise Conflict("has_plan", "You already have a plan. Change it instead.")
        price, known = _price_of(session, plan), catalog(session)
    transaction_id = provider().start_checkout(price, str(user.id), user.email)
    return transaction_id, known["client_token"], known["environment"]


def change_plan(user: User, plan: str) -> None:
    """Up: at once, and only the difference is charged. Down: from the next period."""
    row = _require(user)
    with transaction() as session:
        price = _price_of(session, plan)
    order = list(all_plans())
    if plan == row.plan:
        _plan_next(user.id, None)
    elif row.plan not in order or order.index(plan) > order.index(row.plan):
        if row.ends:
            provider().keep(row.provider_id)
        provider().change_price(row.provider_id, price, now=True)
        _plan_next(user.id, None)
    else:
        _plan_next(user.id, plan)


def _plan_next(user_id: uuid.UUID, plan: str | None) -> None:
    with transaction() as session:
        row = session.get(Subscription, user_id, with_for_update=True)
        if row is not None:
            row.next_plan = plan


def cancel(user: User) -> None:
    provider().cancel(_require(user).provider_id, now=False)


def keep(user: User) -> None:
    row = _require(user)
    if row.ends:
        provider().keep(row.provider_id)


def customer_page(user: User) -> str:
    with transaction() as session:
        row = subscription_of(session, user.id)
    if row is None:
        raise NotFound("plan")
    return provider().customer_page(row.customer_id)


# What Paddle says


def receive(body: bytes, signature: str) -> bool:
    """False when it was not signed by Paddle."""
    with transaction() as session:
        webhook = catalog(session).get("webhook")
    if webhook is None:
        return False
    event = provider().read_event(body, signature, webhook)
    if event is None:
        return False
    with transaction() as session:
        is_new = session.execute(
            insert(BillingEvent)
            .values(
                event_id=event.id,
                event_type=event.type,
                occurred_at=event.occurred_at,
                received_at=now(),
            )
            .on_conflict_do_nothing()
            .returning(BillingEvent.event_id)
        ).first()
        if is_new:
            _handle(session, event)
    return True


def _handle(session: Session, event: Event) -> None:
    if event.subscription:
        apply(session, event.subscription, event.occurred_at)
    if event.refunded:
        row = session.scalars(
            select(Subscription).where(Subscription.provider_id == event.refunded)
        ).first()
        if row is not None:
            row.status, row.as_of = "refunded", max(row.as_of, event.occurred_at)
            # Otherwise the next month would be charged for a plan that is gone.
            jobs.enqueue(session, "cancel_subscription", {"subscription": row.provider_id})


def apply(session: Session, state: SubscriptionState, as_of: datetime) -> None:
    """Events can arrive twice or in the wrong order, so only newer ones count."""
    row = session.scalars(
        select(Subscription).where(Subscription.provider_id == state.provider_id).with_for_update()
    ).first()
    if row is None:
        user = _account(session, state.account)
        if user is None:
            log.warning("subscription_without_account", subscription=state.provider_id)
            return
        row = session.get(Subscription, user.id, with_for_update=True)
        if row is not None and row.status in STILL_PAID and row.as_of >= as_of:
            return
        if row is None:
            row = Subscription(user_id=user.id, plan="")
        row.next_plan = None
    elif row.as_of >= as_of or row.status == "refunded":
        return
    prices = {value: name for name, value in catalog(session).items() if name.startswith("price:")}
    # An older price of the same plan is not in the catalogue, so the plan stays as it was.
    plan = prices.get(state.price_id, f"price:{row.plan}").removeprefix("price:")
    row.provider_id, row.customer_id, row.plan = state.provider_id, state.customer_id, plan
    row.status, row.period_end, row.ends = state.status, state.period_end, state.ends
    row.as_of = as_of
    if row.next_plan == plan:
        row.next_plan = None
    session.add(row)


def _account(session: Session, account: str | None) -> User | None:
    try:
        return session.get(User, uuid.UUID(account or ""))
    except ValueError:
        return None


# Regular work


def look_after() -> None:
    """Hourly: smaller plans that are due. Daily: the setup at Paddle, and anything that an event
    which got lost would have said."""
    if not is_on():
        return
    try:
        if _first_time_today():
            for step in set_up():
                log.warning("payment_setup_unfinished", step=step)
            _compare()
        _start_smaller_plans()
    except BillingProblem as problem:
        log.warning("billing_check_failed", reason=str(problem))


def _start_smaller_plans() -> None:
    with transaction() as session:
        due = list(
            session.scalars(
                select(Subscription).where(
                    Subscription.next_plan.is_not(None),
                    Subscription.period_end < now() + timedelta(hours=2),
                )
            )
        )
        prices = {row.user_id: _price_of(session, row.next_plan or "") for row in due}
    for row in due:
        provider().change_price(row.provider_id, prices[row.user_id], now=False)


def _first_time_today() -> bool:
    today = now().date().isoformat()
    with transaction() as session:
        last = catalog(session).get("checked_on")
        session.merge(CatalogEntry(name="checked_on", value=today))
    return last != today


def _compare() -> None:
    asked_at = now()
    for state in provider().subscriptions():
        with transaction() as session:
            apply(session, state, asked_at)


def cancel_now(payload: dict[str, str]) -> None:
    """After a refund, or when the account was deleted."""
    provider().cancel(payload["subscription"], now=True)


def forget_account(session: Session, user_id: uuid.UUID) -> None:
    """Called before an account is deleted, so nobody keeps paying for it."""
    row = subscription_of(session, user_id)
    if row is not None and is_on() and row.status in STILL_PAID:
        jobs.enqueue(session, "cancel_subscription", {"subscription": row.provider_id})
