"""What a payment provider must be able to do. Paddle is the one that is built."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from app.modules.billing.plans import Plan


class BillingProblem(Exception):
    """The provider refused or did not answer. The message is safe to show to the operator."""


@dataclass(frozen=True)
class SubscriptionState:
    provider_id: str
    customer_id: str
    # None when the payment did not come from this website.
    account: str | None
    price_id: str
    status: str
    period_end: datetime | None
    ends: bool


@dataclass(frozen=True)
class Event:
    id: str
    type: str
    occurred_at: datetime
    subscription: SubscriptionState | None = None
    # The subscription whose money went back to the customer.
    refunded: str | None = None


class BillingProvider(Protocol):
    environment: str

    def set_up(self, plans: list[Plan], website: str) -> tuple[dict[str, str], list[str]]:
        """Create what is missing. Gives back what to remember and what is left for a person."""

    def start_checkout(self, price_id: str, account: str, email: str) -> str:
        """Give back the number of a transaction that the checkout page can open."""

    def read_event(self, body: bytes, signature: str, webhook_id: str) -> Event | None:
        """None when the signature is wrong."""

    def change_price(self, subscription: str, price_id: str, *, now: bool) -> None: ...

    def cancel(self, subscription: str, *, now: bool) -> None: ...

    def keep(self, subscription: str) -> None: ...

    def customer_page(self, customer: str) -> str: ...

    def subscriptions(self) -> list[SubscriptionState]: ...
