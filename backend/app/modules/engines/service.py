"""Enabling, installing and removing engines."""

import os
import shutil
import subprocess
import uuid

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core import job_queue as jobs
from app.core.database import now, transaction
from app.core.exceptions import Conflict, Invalid, NotFound
from app.core.logging import get_logger
from app.core.work_folder import work_folder
from app.modules.accounts.models import User
from app.modules.engines import runtime
from app.modules.engines.contract import EngineDescriptor, EngineFailure
from app.modules.engines.models import EnabledEngine, EngineInstall
from app.modules.engines.registry import ENGINES, offered

log = get_logger("engines")


def find(engine_id: str) -> EngineDescriptor:
    engine = ENGINES.get(engine_id)
    if engine is None or engine not in offered():
        raise NotFound("engine")
    return engine


def enabled_ids(session: Session, user_id: uuid.UUID) -> list[str]:
    return list(
        session.scalars(
            select(EnabledEngine.engine_id)
            .where(EnabledEngine.user_id == user_id)
            .order_by(EnabledEngine.created_at)
        )
    )


def ready_ids(session: Session, user_id: uuid.UUID) -> list[str]:
    """Engines this person enabled that are installed and working."""
    return list(
        session.scalars(
            select(EnabledEngine.engine_id)
            .join(EngineInstall, EngineInstall.engine_id == EnabledEngine.engine_id)
            .where(EnabledEngine.user_id == user_id, EngineInstall.status == "ready")
            .order_by(EnabledEngine.created_at)
        )
    )


def installs(session: Session) -> dict[str, EngineInstall]:
    return {row.engine_id: row for row in session.scalars(select(EngineInstall))}


def enable(user: User, engine_id: str, licence_version: str) -> None:
    engine = find(engine_id)
    if engine.runs_on != "instance":
        raise Invalid("not_installable", "This engine is connected with your own account.")
    if licence_version != engine.licence.version:
        raise Conflict(
            "licence_changed", "The licence has changed. Read it again before accepting."
        )
    with transaction() as session:
        if session.get(EnabledEngine, (user.id, engine_id)) is None:
            session.add(
                EnabledEngine(
                    user_id=user.id, engine_id=engine_id, licence_accepted=licence_version
                )
            )
        install = session.get(EngineInstall, engine_id, with_for_update=True)
        if install is None:
            install = EngineInstall(engine_id=engine_id)
            session.add(install)
        elif install.status == "ready":
            return
        if jobs.is_queued(session, "install_engine", {"engine_id": engine_id}):
            return
        install.status, install.step, install.problem_message = "waiting", "Waiting to start", None
        jobs.enqueue(session, "install_engine", {"engine_id": engine_id})


def disable(user: User, engine_id: str) -> None:
    """Turns it off for this person. Files stay, because others may use them."""
    with transaction() as session:
        session.execute(
            delete(EnabledEngine).where(
                EnabledEngine.user_id == user.id, EnabledEngine.engine_id == engine_id
            )
        )


def _update(engine_id: str, **values: object) -> None:
    with transaction() as session:
        row = session.get(EngineInstall, engine_id, with_for_update=True)
        if row is not None:
            for name, value in values.items():
                setattr(row, name, value)


def install_engine(payload: dict[str, str]) -> None:
    """Worker job: download from the official source, then prove that it starts."""
    engine_id = payload["engine_id"]
    try:
        if engine_id in runtime.DOWNLOADED:
            _update(engine_id, status="installing", step="Downloading from the official source")
            _install_environment(engine_id)
        _update(engine_id, status="installing", step="Checking that it starts")
        with work_folder() as folder, runtime.running(engine_id, folder) as engine:
            version = engine.version
    except EngineFailure as failure:
        _update(engine_id, status="failed", step=None, problem_message=failure.message)
        return
    _update(
        engine_id,
        status="ready",
        step=None,
        version=version,
        installed_at=now(),
        problem_message=None,
    )
    log.info("engine_ready", engine=engine_id, version=version)


def repair_installs() -> None:
    """Fetch engines again whose files are gone, for example after moving the data folder."""
    with transaction() as session:
        for install in installs(session).values():
            downloaded = install.engine_id in runtime.DOWNLOADED
            if (
                install.status == "ready"
                and downloaded
                and not runtime.environment_python(install.engine_id).exists()
            ):
                install.status, install.step = "waiting", "Waiting to start"
                jobs.enqueue(session, "install_engine", {"engine_id": install.engine_id})
                log.warning("engine_files_missing", engine=install.engine_id)


def give_up_installing(payload: dict[str, str]) -> None:
    _update(
        payload["engine_id"],
        status="failed",
        step=None,
        problem_message="Installing kept failing, so it was stopped. Try again.",
    )


def _install_environment(name: str) -> None:
    """Exact versions, each checked against the fingerprint in the lock file."""
    uv = shutil.which("uv")
    if uv is None:
        raise EngineFailure("installer_missing", "The uv program is needed to download engines.")
    folder = runtime.environment_folder(name)
    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA")
    result = subprocess.run(
        [uv, "sync", "--frozen", "--no-dev", "--project", str(runtime.ENGINE_FOLDERS / name)],
        env={key: os.environ[key] for key in keep if key in os.environ}
        | {"UV_PROJECT_ENVIRONMENT": str(folder), "UV_LINK_MODE": "copy"},
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    if result.returncode:
        log.warning("engine_download_failed", runtime=name, reason=result.stderr[-400:])
        raise EngineFailure(
            "download_failed", "The download did not finish. Try again in a moment."
        )
