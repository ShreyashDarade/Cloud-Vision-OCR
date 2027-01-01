"""Paddle Billing, as described at developer.paddle.com. Checked on 2 January 2027."""

import hashlib
import hmac
import json
import time
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import httpx

from app.modules.billing.plans import Plan
from app.modules.billing.provider import BillingProblem, Event, SubscriptionState

ADDRESSES = {"live": "https://api.paddle.com", "sandbox": "https://sandbox-api.paddle.com"}
# Paddle's own library allows 5 seconds. Servers with a slightly wrong clock need more.
OLDEST_SIGNATURE = 60
NAME = "Foliotext"
EVENTS = [
    "subscription.created",
    "subscription.activated",
    "subscription.trialing",
    "subscription.updated",
    "subscription.past_due",
    "subscription.paused",
    "subscription.resumed",
    "subscription.canceled",
    "adjustment.created",
    "adjustment.updated",
]
NEEDED = {
    "product.write",
    "price.write",
    "client_token.write",
    "notification_setting.write",
    "checkout_settings.write",
    "transaction.write",
    "subscription.write",
    "customer.write",
    "customer_portal_session.write",
}


def environment_of(key: str) -> str:
    """The key itself says where it belongs, so the operator never has to."""
    for mark, environment in (("pdl_live_", "live"), ("pdl_sdbx_", "sandbox")):
        if key.startswith(mark):
            return environment
    raise BillingProblem("This is not a Paddle API key. It starts with pdl_live_ or pdl_sdbx_.")


def _time(text: str | None) -> datetime | None:
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


class Paddle:
    def __init__(self, key: str) -> None:
        self.environment = environment_of(key)
        self.client = httpx.Client(
            base_url=ADDRESSES[self.environment],
            headers={"Authorization": f"Bearer {key}", "Paddle-Version": "1"},
            timeout=30,
        )
        self._secret, self._secret_from = "", 0.0

    def _ask(self, method: str, path: str, body: Any = None, **query: Any) -> Any:
        try:
            answer = self.client.request(method, path, json=body, params=query or None)
        except httpx.HTTPError:
            raise BillingProblem("Paddle could not be reached.") from None
        if answer.status_code >= 300:
            try:
                error = answer.json()["error"]
                reason = f"{error['code']}: {error['detail']}"
            except (ValueError, KeyError, TypeError):
                reason = f"error {answer.status_code}"
            raise BillingProblem(f"Paddle refused this. {reason}"[:300])
        return answer.json() if answer.content else {}

    def _all(self, path: str, **query: Any) -> Iterator[dict[str, Any]]:
        answer = self._ask("GET", path, per_page=100, **query)
        while True:
            yield from answer["data"]
            pagination = answer["meta"].get("pagination", {})
            if not pagination.get("has_more"):
                return
            answer = self._ask("GET", pagination["next"].removeprefix(str(self.client.base_url)))

    # Setting up

    def set_up(self, plans: list[Plan], website: str) -> tuple[dict[str, str], list[str]]:
        caller = self._ask("GET", "/")["data"]["caller"]
        if not caller.get("account"):
            raise BillingProblem("Paddle does not accept this API key.")
        missing = NEEDED - set(caller.get("permissions") or [])
        if missing:
            raise BillingProblem(f"The Paddle key also needs: {', '.join(sorted(missing))}.")
        found = {"environment": self.environment, "client_token": self._client_token()}
        for plan in plans:
            found[f"price:{plan.id}"] = self._price(plan)
        left: list[str] = []
        if not website.startswith("https://"):
            left.append("Payments need a website with https. Set FOLIOTEXT_PUBLIC_URL.")
            return found, left
        found["webhook"] = self._webhook(f"{website}/api/v1/billing/paddle")
        try:
            self._ask("PATCH", "/settings/checkout-url", {"default_url": f"{website}/pay"})
        except BillingProblem as problem:
            if "not_approved" not in str(problem):
                raise
            left.append("In Paddle, under Checkout, Website approval, ask for this website.")
        return found, left

    def _client_token(self) -> str:
        for token in self._all("/client-tokens"):
            if token["name"] == NAME and token["status"] == "active":
                return str(token["token"])
        made = self._ask("POST", "/client-tokens", {"name": NAME, "description": "Checkout"})
        return str(made["data"]["token"])

    def _price(self, plan: Plan) -> str:
        mark = {"foliotext_plan": plan.id}
        product = next(
            (p for p in self._all("/products") if (p.get("custom_data") or {}) == mark), None
        )
        if product is None:
            body = {"name": f"{NAME} {plan.name}", "tax_category": "saas", "custom_data": mark}
            product = self._ask("POST", "/products", body)["data"]
        amount = {"amount": str(plan.price), "currency_code": plan.currency}
        for price in self._all("/prices", product_id=product["id"]):
            # A changed price becomes a new one. People who already pay keep what they agreed to.
            if price["unit_price"] == amount and price.get("billing_cycle") == MONTHLY:
                return str(price["id"])
        body = {
            "product_id": product["id"],
            "description": f"{plan.name}, each month",
            "unit_price": amount,
            "billing_cycle": MONTHLY,
            "quantity": {"minimum": 1, "maximum": 1},
            "custom_data": mark,
        }
        return str(self._ask("POST", "/prices", body)["data"]["id"])

    def _webhook(self, address: str) -> str:
        wanted = {"destination": address, "subscribed_events": EVENTS, "active": True}
        for setting in self._all("/notification-settings"):
            if setting["destination"] == address:
                self._ask("PATCH", f"/notification-settings/{setting['id']}", wanted)
                return str(setting["id"])
        body = {
            "description": NAME,
            "type": "url",
            "destination": address,
            "api_version": 1,
            "traffic_source": "platform",
            "subscribed_events": EVENTS,
        }
        return str(self._ask("POST", "/notification-settings", body)["data"]["id"])

    # Events

    def read_event(self, body: bytes, signature: str, webhook_id: str) -> Event | None:
        parts = [part.partition("=") for part in signature.split(";")]
        stamp = next((value for name, _, value in parts if name.strip() == "ts"), "")
        given = [value for name, _, value in parts if name.strip() == "h1"]
        if not stamp.isdigit() or abs(time.time() - int(stamp)) > OLDEST_SIGNATURE:
            return None
        signed = stamp.encode() + b":" + body
        if not self._signed(signed, given):
            # The secret may have been replaced at Paddle. Strangers can cause this too, so it is
            # asked for only now and then.
            if time.monotonic() - self._secret_from < 60 and self._secret:
                return None
            setting = self._ask("GET", f"/notification-settings/{webhook_id}")["data"]
            self._secret, self._secret_from = setting["endpoint_secret_key"], time.monotonic()
            if not self._signed(signed, given):
                return None
        event = json.loads(body)
        kind, data = str(event["event_type"]), event["data"]
        happened = _time(event["occurred_at"])
        assert happened  # noqa: S101
        return Event(
            id=str(event["event_id"]),
            type=kind,
            occurred_at=happened,
            subscription=self._state(data) if kind.startswith("subscription.") else None,
            refunded=self._refunded(data) if kind.startswith("adjustment.") else None,
        )

    def _signed(self, content: bytes, given: list[str]) -> bool:
        right = hmac.new(self._secret.encode(), content, hashlib.sha256).hexdigest()
        return bool(self._secret) and any(hmac.compare_digest(right, value) for value in given)

    def _refunded(self, data: dict[str, Any]) -> str | None:
        """A part given back changes nothing. All of it, or a chargeback, ends the plan."""
        final = data.get("status") == "approved"
        parts = [item.get("type") for item in data.get("items") or []] or [data.get("type")]
        whole = data.get("action") == "chargeback" or (
            data.get("action") == "refund" and all(part == "full" for part in parts)
        )
        return data.get("subscription_id") if final and whole else None

    def _state(self, data: dict[str, Any]) -> SubscriptionState:
        period = data.get("current_billing_period") or {}
        change = data.get("scheduled_change") or {}
        return SubscriptionState(
            provider_id=str(data["id"]),
            customer_id=str(data["customer_id"]),
            account=(data.get("custom_data") or {}).get("account"),
            price_id=str(data["items"][0]["price"]["id"]),
            status=str(data["status"]),
            period_end=_time(period.get("ends_at")),
            ends=change.get("action") in ("cancel", "pause"),
        )

    # What people do

    def start_checkout(self, price_id: str, account: str, email: str) -> str:
        found = next(iter(self._all("/customers", email=email)), None)
        customer = found or self._ask("POST", "/customers", {"email": email})["data"]
        body = {
            "items": [{"price_id": price_id, "quantity": 1}],
            "customer_id": customer["id"],
            "custom_data": {"account": account},
        }
        return str(self._ask("POST", "/transactions", body)["data"]["id"])

    def change_price(self, subscription: str, price_id: str, *, now: bool) -> None:
        body = {
            "items": [{"price_id": price_id, "quantity": 1}],
            "proration_billing_mode": "prorated_immediately" if now else "do_not_bill",
        }
        self._ask("PATCH", f"/subscriptions/{subscription}", body)

    def cancel(self, subscription: str, *, now: bool) -> None:
        body = {"effective_from": "immediately" if now else "next_billing_period"}
        self._ask("POST", f"/subscriptions/{subscription}/cancel", body)

    def keep(self, subscription: str) -> None:
        self._ask("PATCH", f"/subscriptions/{subscription}", {"scheduled_change": None})

    def customer_page(self, customer: str) -> str:
        made = self._ask("POST", f"/customers/{customer}/portal-sessions", {})
        return str(made["data"]["urls"]["general"]["overview"])

    def subscriptions(self) -> list[SubscriptionState]:
        states = ",".join(("active", "trialing", "past_due", "paused", "canceled"))
        return [self._state(row) for row in self._all("/subscriptions", status=states)]


MONTHLY = {"interval": "month", "frequency": 1}
