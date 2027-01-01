"""The worker: takes jobs from the queue and keeps its lock while it works."""

import signal
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any

from app.core import job_queue as jobs
from app.core.config import get_settings
from app.core.database import now, transaction
from app.core.logging import get_logger, set_up_logging
from app.core.rate_limiter import remove_old_limits
from app.core.storage import get_storage
from app.core.work_folder import remove_abandoned_folders
from app.modules.accounts import repository as accounts
from app.modules.accounts.emails import send_account_mail
from app.modules.connections import service as connections
from app.modules.documents import service as documents
from app.modules.engines.service import give_up_installing, install_engine, repair_installs
from app.modules.recognition.reader import (
    give_up_inspecting,
    give_up_reading,
    inspect_document,
    read_document,
)

log = get_logger("worker")


class TryLater(Exception):
    def __init__(self, reason: str, delay: float | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.delay = delay


def delete_files(payload: dict[str, Any]) -> None:
    get_storage().delete_prefix(payload["prefix"])


def tidy_up(_payload: dict[str, Any] | None = None) -> None:
    remove_old_limits()
    remove_abandoned_folders(older_than_hours=12)
    repair_installs()
    documents.delete_due()
    with transaction() as session:
        accounts.delete_expired(session, tokens_before=now() - timedelta(days=7))


HANDLERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "mail": send_account_mail,
    "delete_files": delete_files,
    "install_engine": install_engine,
    "fetch_link": documents.fetch_link,
    "inspect_document": inspect_document,
    "read_document": read_document,
    "read_with_provider": read_document,
    "check_connection": connections.check_connection,
}
# Called when a job has used all its attempts, so nothing stays "in progress" for ever.
ON_FAILURE: dict[str, Callable[[dict[str, Any]], None]] = {
    "install_engine": give_up_installing,
    "inspect_document": give_up_inspecting,
    "read_document": give_up_reading,
    "read_with_provider": give_up_reading,
    "check_connection": connections.give_up_checking,
}


def _work(job: jobs.Job) -> None:
    done = threading.Event()

    def keep_lock() -> None:
        while not done.wait(40):
            with transaction() as session:
                if not jobs.renew(session, job):
                    log.warning("lock_lost", job=str(job.id))
                    return

    keeper = threading.Thread(target=keep_lock, daemon=True)
    keeper.start()
    try:
        HANDLERS[job.kind](job.payload)
    except TryLater as later:
        _again(job, later.reason, later.delay)
    except Exception as error:
        log.exception("job_failed", job=str(job.id), kind=job.kind)
        _again(job, type(error).__name__, None)
    else:
        with transaction() as session:
            jobs.finish(session, job)
        log.info("job_done", job=str(job.id), kind=job.kind)
    finally:
        done.set()


def _again(job: jobs.Job, reason: str, delay: float | None) -> None:
    with transaction() as session:
        will_retry = jobs.put_back(session, job, reason, delay=delay)
    if not will_retry and job.kind in ON_FAILURE:
        ON_FAILURE[job.kind](job.payload)


# Jobs that need somebody's key. Only the caller process takes them.
PROVIDER_JOBS = {"read_with_provider", "check_connection"}


def run_worker(stop: threading.Event | None = None, *, providers: bool = False) -> None:
    kinds = [kind for kind in HANDLERS if (kind in PROVIDER_JOBS) == providers]
    settings = get_settings()
    set_up_logging(settings.log_level, settings.log_format)
    stop = stop or threading.Event()
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGINT", "SIGTERM"):
            signal.signal(getattr(signal, name), lambda *_: stop.set())
    slots = threading.Semaphore(settings.worker_parallel_documents)
    next_tidy = now()
    log.info("worker_started", providers=providers, parallel=settings.worker_parallel_documents)
    with ThreadPoolExecutor(settings.worker_parallel_documents) as pool:
        while not stop.is_set():
            slots.acquire()
            job = None
            try:
                if not providers and now() >= next_tidy:
                    tidy_up()
                    next_tidy = now() + timedelta(hours=1)
                with transaction() as session:
                    job = jobs.claim(session, kinds)
            except Exception as error:
                log.warning("queue_unavailable", reason=type(error).__name__)
                stop.wait(5)
            if job is None:
                slots.release()
                stop.wait(1)
                continue
            pool.submit(_work, job).add_done_callback(lambda _: slots.release())
    log.info("worker_stopped")
