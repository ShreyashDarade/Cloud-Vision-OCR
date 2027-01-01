"""The worker's side: hands a page to a paired computer and waits for its answer."""

import time
import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import delete

from app.core.database import now, transaction
from app.modules.connectors.models import Connector, ConnectorPage
from app.modules.connectors.service import is_online
from app.modules.engines.contract import EngineFailure
from app.modules.engines.settings import EngineSettings

PROBLEMS = {
    "not_allowed": "That computer does not allow this model.",
    "server_down": "The model server on that computer did not answer.",
    "server_refused": "The model server on that computer refused this page.",
    "too_slow": "The model server on that computer took too long.",
}


class ComputerOffline(Exception):
    """The pages wait until it is back."""


def require_online(connector_id: uuid.UUID) -> None:
    with transaction() as session:
        row = session.get(Connector, connector_id)
        if row is None:
            raise EngineFailure("connection_gone", "This computer was disconnected.")
        if not is_online(row):
            raise ComputerOffline


class ConnectorEngine:
    """Stands where a provider's web address would. It gives back the model server's own answer."""

    def __init__(self, engine: EngineSettings, connector_id: uuid.UUID) -> None:
        self.engine, self.connector_id = engine, connector_id

    def read(
        self, image: bytes, media_type: str, model: str | None, _languages: list[str]
    ) -> dict[str, Any]:
        page = ConnectorPage(
            connector_id=self.connector_id,
            engine_id=self.engine.id,
            model=model or "",
            media_type=media_type,
            image=image,
        )
        with transaction() as session:
            session.add(page)
            session.flush()
            page_id = page.id
        try:
            return self._wait(page_id)
        finally:
            with transaction() as session:
                session.execute(delete(ConnectorPage).where(ConnectorPage.id == page_id))

    def _wait(self, page_id: uuid.UUID) -> dict[str, Any]:
        until = time.monotonic() + self.engine.seconds + 60
        while time.monotonic() < until:
            time.sleep(1)
            with transaction() as session:
                page = session.get(ConnectorPage, page_id)
                connector = session.get(Connector, self.connector_id)
                if page is None or connector is None:
                    raise EngineFailure("connection_gone", "This computer was disconnected.")
                if page.problem:
                    raise EngineFailure(
                        "computer_problem",
                        PROBLEMS.get(page.problem, "That computer could not read this page."),
                        temporary=page.problem in ("server_down", "too_slow"),
                    )
                if page.answered_at is not None:
                    return page.answer or {}
                gone = connector.last_seen_at is None or connector.last_seen_at < now() - timedelta(
                    minutes=5
                )
            if gone:
                raise ComputerOffline
        raise EngineFailure("provider_slow", "Your computer took too long.", temporary=True)
