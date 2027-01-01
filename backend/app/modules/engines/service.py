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
from app.modules.engines.contract import EngineFailure
from app.modules.engines.engine import (
    fetch_models,
    library_folder,
    library_python,
    open_engine,
    require_isolation,
)
from app.modules.engines.model_files import forget_models
from app.modules.engines.models import EnabledEngine, EngineInstall
from app.modules.engines.registry import offered
from app.modules.engines.settings import EngineSettings, LibraryRun, all_engines

log = get_logger("engines")


def find(engine_id: str) -> EngineSettings:
    engine = all_engines().get(engine_id)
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
    here = {engine.id for engine in offered()}
    found = session.scalars(
        select(EnabledEngine.engine_id)
        .join(EngineInstall, EngineInstall.engine_id == EnabledEngine.engine_id)
        .where(EnabledEngine.user_id == user_id, EngineInstall.status == "ready")
        .order_by(EnabledEngine.created_at)
    )
    return [engine_id for engine_id in found if engine_id in here]


def installs(session: Session) -> dict[str, EngineInstall]:
    return {row.engine_id: row for row in session.scalars(select(EngineInstall))}


def enable(user: User, engine_id: str, licence_version: str) -> None:
    engine = find(engine_id)
    if engine.needs_connection:
        raise Invalid("not_installable", "This engine is connected with your own account.")
    if licence_version != engine.agreement:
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
        # Before a download that may be large.
        require_isolation(all_engines()[engine_id])
        if all_engines()[engine_id].run.library:
            _update(engine_id, status="installing", step="Downloading from the official source")
            _install_library(engine_id)
            _update(engine_id, status="installing", step="Downloading its models")
            forget_models(library_folder(engine_id))
            fetch_models(engine_id)
        _update(engine_id, status="installing", step="Checking that it starts")
        with work_folder() as folder, open_engine(engine_id, folder) as engine:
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


def mark_changed(engine_id: str, message: str) -> None:
    """Somebody has to enable it again, which fetches its models anew."""
    _update(engine_id, status="failed", step=None, problem_message=message)


def repair_installs() -> None:
    """Fetch engines again whose files are gone, for example after moving the data folder."""
    with transaction() as session:
        for install in installs(session).values():
            settings = all_engines().get(install.engine_id)
            downloaded = settings is not None and settings.run.library is not None
            if (
                install.status == "ready"
                and downloaded
                and not library_python(install.engine_id).exists()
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


def _uv(*arguments: str) -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise EngineFailure("installer_missing", "The uv program is needed to download engines.")
    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA")
    result = subprocess.run(
        [uv, *arguments],
        env={key: os.environ[key] for key in keep if key in os.environ} | {"UV_LINK_MODE": "copy"},
        capture_output=True,
        text=True,
        check=False,
        timeout=3000,
    )
    if result.returncode:
        log.warning("engine_download_failed", step=arguments[1], reason=result.stderr[-500:])
        raise EngineFailure(
            "download_failed", "The download did not finish. Try again in a moment."
        )
    return result.stdout


def install_if_missing(engine_id: str) -> None:
    """For maintainers, who run an engine before it can be offered to anyone."""
    if all_engines()[engine_id].run.library and not library_python(engine_id).exists():
        _install_library(engine_id)


def _torch(run: LibraryRun) -> list[str]:
    """PyTorch for graphics cards is several gigabytes larger and needs one to be of any use."""
    return ["--torch-backend", "cpu"] if run.uses_torch else []


def _install_library(engine_id: str) -> None:
    """Exact versions, each checked against the fingerprint in the engine's lock file."""
    lock = all_engines()[engine_id].lock_file
    if not lock.exists():
        raise EngineFailure("not_locked", "This engine has no list of exact versions yet.")
    _uv("venv", "--allow-existing", "--python", "3.11", str(library_folder(engine_id)))
    run = all_engines()[engine_id].run.library
    assert run  # noqa: S101
    _uv(
        "pip",
        "sync",
        "--require-hashes",
        "--python",
        str(library_python(engine_id)),
        *_torch(run),
        str(lock),
    )


def lock_library(engine_id: str) -> None:
    """Write the exact versions and fingerprints of an engine's packages. For maintainers."""
    settings = all_engines()[engine_id]
    assert settings.run.library  # noqa: S101
    wanted = "\n".join(settings.run.library.packages)
    with work_folder() as folder:
        (folder / "wanted.in").write_text(wanted, encoding="utf-8")
        unwanted = "\n".join(
            f"{name} ; sys_platform == 'never'" for name in settings.run.library.leave_out
        )
        (folder / "leave-out.txt").write_text(unwanted, encoding="utf-8")
        locked = _uv(
            "pip",
            "compile",
            "--universal",
            "--generate-hashes",
            "--python-version",
            "3.11",
            "--no-header",
            *_torch(settings.run.library),
            "--no-annotate",
            "--override",
            str(folder / "leave-out.txt"),
            str(folder / "wanted.in"),
        )
    settings.lock_file.parent.mkdir(exist_ok=True)
    settings.lock_file.write_text(
        f"# Written by: uv run foliotext lock-engine {engine_id}\n{locked}",
        encoding="utf-8",
        newline="\n",
    )
