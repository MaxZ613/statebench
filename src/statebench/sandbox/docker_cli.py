"""Find the ``docker`` CLI and run it: always an argument list, never a shell, always with a timeout.

``docker`` is looked up on ``PATH`` first, then at Docker Desktop's per-user location on Windows
(``%LOCALAPPDATA%/Programs/DockerDesktop/resources/bin/docker.exe``). The CLI's own folder is put first on the
child's ``PATH``, because Docker Desktop's credential helper (``docker-credential-desktop``) lives next to it and a
pull or build fails without it.

The host environment is passed to the CLI itself (it needs ``DOCKER_HOST``, ``USERPROFILE`` and so on); nothing of it
reaches a container unless a caller passes ``-e`` explicitly, which the sandbox never does with host values.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

DEFAULT_TIMEOUT_S = 120.0
# Phrases the CLI prints when it can't reach the daemon (Docker Desktop stopped, WSL engine not up, ...).
_NOT_RUNNING_HINTS = (
    "cannot connect to the docker daemon",
    "error during connect",
    "failed to connect to the docker api",
    "is the docker daemon running",
    "pipe/dockerdesktoplinuxengine",  # Windows: the engine's named pipe is missing
    "pipe/docker_engine",
    "docker desktop is unable to start",
)


class DockerError(RuntimeError):
    """A docker command failed. ``returncode`` and ``stderr`` (decoded, trimmed) say how."""

    def __init__(self, message: str, *, returncode: int | None = None, stderr: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


class DockerNotFound(DockerError):
    """No ``docker`` CLI on this machine."""


class DockerNotRunning(DockerError):
    """The CLI is there but the daemon does not answer (start Docker Desktop)."""


class DockerTimeout(DockerError):
    """A docker command did not finish within its timeout (the CLI process was killed)."""


def find_docker() -> str | None:
    """Path to the docker CLI, or None. On Windows only a real ``.exe`` counts: a ``.cmd``/``.bat`` shim would run
    through cmd.exe, which parses its arguments."""
    found = shutil.which("docker")
    if found and (os.name != "nt" or found.lower().endswith(".exe")):
        return found
    candidates = []
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            candidates.append(os.path.join(local, "Programs", "DockerDesktop", "resources", "bin", "docker.exe"))
        for var in ("ProgramW6432", "ProgramFiles"):
            base = os.environ.get(var)
            if base:
                candidates.append(os.path.join(base, "Docker", "Docker", "resources", "bin", "docker.exe"))
    else:
        candidates += ["/usr/bin/docker", "/usr/local/bin/docker"]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


@dataclass(frozen=True)
class DockerResult:
    returncode: int
    stdout: bytes
    stderr: bytes

    @property
    def out(self) -> str:
        """stdout as text, trimmed (ids, inspect output)."""
        return self.stdout.decode("utf-8", errors="replace").strip()

    @property
    def err(self) -> str:
        return self.stderr.decode("utf-8", errors="replace").strip()


class DockerCLI:
    """A handle on one docker CLI binary. ``DockerCLI()`` finds it or raises ``DockerNotFound``."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path or find_docker()
        if not self.path:
            raise DockerNotFound("docker CLI not found on PATH or at Docker Desktop's per-user location")
        env = dict(os.environ)
        bindir = os.path.dirname(os.path.abspath(self.path))
        env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
        self.env = env

    def __repr__(self) -> str:
        return f"DockerCLI({self.path!r})"

    def argv(self, args: list[str]) -> list[str]:
        if isinstance(args, str) or not all(isinstance(a, str) for a in args):
            raise TypeError("docker arguments must be a list of strings (never a shell string)")
        return [self.path, *args]

    def popen(self, args: list[str], **kwargs) -> subprocess.Popen:
        """Start ``docker <args>`` without waiting (the caller owns the process and must reap it).

        On Windows the CLI gets its own process group, so a console Ctrl-C reaches only Python, which then decides
        (kill an exec, finish a ``docker rm`` in a close path) instead of the CLI dying half-way."""
        if os.name == "nt":
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            return subprocess.Popen(self.argv(args), env=self.env, **kwargs)
        except OSError as e:  # the binary vanished or isn't executable
            raise DockerNotFound(f"cannot start docker CLI {self.path!r}: {e}") from e

    def run(self, args: list[str], *, input: bytes | None = None, timeout_s: float = DEFAULT_TIMEOUT_S,
            check: bool = True) -> DockerResult:
        """Run ``docker <args>`` to completion. Raises ``DockerTimeout`` past ``timeout_s`` (the CLI is killed),
        ``DockerNotRunning`` when the daemon is down, ``DockerError`` on a non-zero exit when ``check``."""
        proc = self.popen(args, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            stdout, stderr = proc.communicate(input=input, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise DockerTimeout(f"docker {_short(args)} timed out after {timeout_s:g} s") from None
        except BaseException:  # Ctrl-C: don't leave the CLI behind
            proc.kill()
            proc.wait()
            raise
        res = DockerResult(proc.returncode, stdout, stderr)
        if check and res.returncode != 0:
            raise_for(args, res)
        return res

    def available(self, timeout_s: float = 30.0) -> tuple[bool, str]:
        """(True, server version) when the daemon answers, else (False, reason)."""
        try:
            res = self.run(["version", "--format", "{{.Server.Version}}"], timeout_s=timeout_s)
        except DockerError as e:
            return False, str(e)
        return True, res.out


def raise_for(args: list[str], res: DockerResult) -> None:
    err = res.err
    low = err.lower()
    if any(h in low for h in _NOT_RUNNING_HINTS):
        raise DockerNotRunning(f"Docker is not running (start Docker Desktop): {err[-300:]}",
                               returncode=res.returncode, stderr=err)
    raise DockerError(f"docker {_short(args)} failed (exit {res.returncode}): {err[-500:]}",
                      returncode=res.returncode, stderr=err)


def _short(args: list[str]) -> str:
    return " ".join(args[:3]) + (" ..." if len(args) > 3 else "")


_default: DockerCLI | None = None


def default_cli() -> DockerCLI:
    """A shared ``DockerCLI`` (found once per process)."""
    global _default
    if _default is None:
        _default = DockerCLI()
    return _default


def docker_available() -> tuple[bool, str]:
    """(True, version) or (False, reason); never raises. For test skips and friendly errors."""
    try:
        return default_cli().available()
    except DockerError as e:
        return False, str(e)
