"""Runs code that touches uploaded files or models in a separate, limited process.

Linux: no network, a read-only file system and only the work folder writable (bubblewrap).
Windows: a separate process with memory and time limits and an empty environment. It can
still reach the network, so engines that run code from model files are refused there.
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger("sandbox")
LONGEST_ANSWER = 64 * 1024 * 1024
SUSPENDED = 0x4


class SandboxRefused(Exception):
    """The file is at fault. The message is safe to show."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class SandboxFailed(Exception):
    """The process crashed, ran too long or used too much memory."""


def has_strong_isolation() -> bool:
    return sys.platform == "linux" and shutil.which("bwrap") is not None


class Sandbox:
    """One process for one document. Leaving the block always ends it."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        readable: Sequence[Path] = (),
        memory_mb: int | None = None,
        seconds: int | None = None,
        environment: dict[str, str] | None = None,
        folder: Path,
        writable: Iterable[Path] = (),
        scratch: Iterable[Path] = (),
        network: bool = False,
    ) -> None:
        settings = get_settings()
        self.command = list(command)
        self.readable = list(readable)
        self.writable, self.network = list(writable), network
        # Folders it may seem to change. What it writes there is gone when it ends.
        self.scratch = list(scratch)
        self.memory_mb = memory_mb or settings.sandbox_memory_mb
        self.seconds = seconds or settings.sandbox_seconds
        self.environment = environment or {}
        self.folder = folder
        self._answers: queue.Queue[bytes | None] = queue.Queue()

    def __enter__(self) -> Self:
        environment = {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", **self.environment}
        # Libraries ask for a home folder. They get the work folder, never the real one.
        homes = ("TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE")
        environment |= {name: str(self.folder) for name in homes}
        for name in ("SYSTEMROOT", "WINDIR"):
            if name in os.environ:
                environment[name] = os.environ[name]
        options: dict[str, Any] = {}
        command = self.command
        if sys.platform == "win32":
            # Frozen until its limits are attached, so nothing it starts can escape them.
            options["creationflags"] = subprocess.CREATE_NO_WINDOW | SUSPENDED
        elif has_strong_isolation():
            command = self._bubblewrap() + command
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=self.folder,
            env=environment,
            close_fds=True,
            **options,
        )
        self._limit_memory()
        threading.Thread(target=self._collect, daemon=True).start()
        return self

    def __exit__(
        self,
        _kind: type[BaseException] | None,
        _error: BaseException | None,
        _trace: TracebackType | None,
    ) -> None:
        if sys.platform == "win32" and self._job:
            _end_windows_job(self._job)
        else:
            self.process.kill()
        self.process.wait()

    def call(self, operation: str, *, seconds: int | None = None, **details: Any) -> Any:
        assert self.process.stdin  # noqa: S101
        message = json.dumps({"operation": operation, "details": details}) + "\n"
        try:
            self.process.stdin.write(message.encode())
            self.process.stdin.flush()
            line = self._answers.get(timeout=seconds or self.seconds)
        except queue.Empty:
            self.process.kill()
            raise SandboxFailed("took too long") from None
        except OSError:
            line = None
        if line is None:
            raise SandboxFailed(f"stopped with code {self.process.wait()}")
        answer = json.loads(line)
        if "refused" in answer:
            raise SandboxRefused(answer["refused"]["code"], answer["refused"]["message"])
        if "failed" in answer:
            raise SandboxFailed(str(answer["failed"])[:80])
        return answer["ok"]

    def _collect(self) -> None:
        assert self.process.stdout  # noqa: S101
        while line := self.process.stdout.readline(LONGEST_ANSWER):
            if not line.endswith(b"\n"):
                self.process.kill()
                break
            self._answers.put(line)
        self._answers.put(None)

    def _bubblewrap(self) -> list[str]:
        command = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
        ]
        for path in ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache", "/etc/fonts"):
            if Path(path).exists():
                command += ["--ro-bind", path, path]
        readable = {
            Path(sys.prefix),
            Path(sys.base_prefix),
            Path(__file__).parents[1],
            *self.readable,
        }
        for folder in readable:
            command += ["--ro-bind", str(folder), str(folder)]
        for folder in self.writable:
            command += ["--bind", str(folder), str(folder)]
        for folder in self.scratch:
            command += ["--overlay-src", str(folder), "--tmp-overlay", str(folder)]
        if self.network:
            # Only for fetching an engine's models, when no document is anywhere near.
            command += ["--share-net"]
            for path in ("/etc/resolv.conf", "/etc/ssl", "/etc/hosts"):
                command += ["--ro-bind-try", path, path]
        command += [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--bind",
            str(self.folder),
            str(self.folder),
        ]
        return [*command, "--chdir", str(self.folder), "--"]

    def _limit_memory(self) -> None:
        self._job = None
        limit = self.memory_mb * 1024 * 1024
        if sys.platform == "win32":
            try:
                self._job = _windows_job(int(self.process._handle), limit)  # type: ignore[attr-defined]
            except SandboxFailed:
                self.process.kill()
                raise
        elif sys.platform == "linux":
            import resource

            resource.prlimit(self.process.pid, resource.RLIMIT_AS, (limit * 4, limit * 4))
            resource.prlimit(self.process.pid, resource.RLIMIT_CORE, (0, 0))


def _windows_job(process: int, limit: int) -> int | None:
    """A job object ends the process, and anything it started, when the worker goes away."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = (
            ("process_time", ctypes.c_int64),
            ("job_time", ctypes.c_int64),
            ("flags", wintypes.DWORD),
            ("smallest", ctypes.c_size_t),
            ("largest", ctypes.c_size_t),
            ("processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", wintypes.DWORD),
            ("scheduling", wintypes.DWORD),
        )

    class Extended(ctypes.Structure):
        _fields_ = (
            ("basic", Basic),
            ("io", ctypes.c_uint64 * 6),
            ("process_memory", ctypes.c_size_t),
            ("job_memory", ctypes.c_size_t),
            ("peak_process", ctypes.c_size_t),
            ("peak_job", ctypes.c_size_t),
        )

    kernel = ctypes.windll.kernel32
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    )
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    job = kernel.CreateJobObjectW(None, None)
    rules = Extended()
    job_memory, end_with_job, no_dialog, process_count = 0x200, 0x2000, 0x400, 0x8
    rules.basic.flags = job_memory | end_with_job | no_dialog | process_count
    rules.basic.processes = 8
    rules.job_memory = limit
    good = kernel.SetInformationJobObject(job, 9, ctypes.byref(rules), ctypes.sizeof(rules))
    if not (good and kernel.AssignProcessToJobObject(job, process)):
        raise SandboxFailed("Windows refused the limits for this process")
    if ctypes.windll.ntdll.NtResumeProcess(wintypes.HANDLE(process)):
        raise SandboxFailed("Windows could not start this process")
    return int(job)


def _end_windows_job(job: int) -> None:
    """End every process in the job and wait until they have let go of their files."""
    import ctypes
    import time
    from ctypes import wintypes

    kernel = ctypes.windll.kernel32
    handle = wintypes.HANDLE(job)
    kernel.TerminateJobObject(handle, 1)
    counts = (ctypes.c_uint32 * 12)()
    active, basic_accounting = 10, 1
    for _ in range(200):
        kernel.QueryInformationJobObject(
            handle, basic_accounting, ctypes.byref(counts), ctypes.sizeof(counts), None
        )
        if counts[active] == 0:
            break
        time.sleep(0.02)
    kernel.CloseHandle(handle)


def python_sandbox(module: str, **options: Any) -> Sandbox:
    """A sandbox running one of Foliotext's own modules."""
    return Sandbox([sys.executable, "-I", "-m", f"app.sandbox.{module}"], **options)
