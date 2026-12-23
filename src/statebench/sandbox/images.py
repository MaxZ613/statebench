"""Build the two sandbox images (``docs/architecture.md``, Sandbox (stage 2)).

- ``statebench-agent:<hash>``: from ``docker/agent.Dockerfile`` alone (no statebench code at all).
- ``statebench-grader:<hash>``: ``FROM`` that exact agent image, plus ``statebench/__init__.py``, ``statebench/core``
  and each ``statebench/tasks/<name>/{__init__.py, grading.py}`` under ``/opt/statebench`` (nothing else).

The build context is a tar made here in memory from exactly those files, so nothing else in the repo can slip in
(no ``.dockerignore`` to get wrong). The tag is a content hash of the Dockerfile plus every copied file (and, for the
grader, the agent tag), so it changes exactly when the content does and is the same across builds and machines.
``ensure_images()`` builds an image only when its tag is missing and returns the image ids.

``python -m statebench.sandbox.images [--rebuild] [--no-cache]`` builds both with one command.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import tarfile
from dataclasses import dataclass

import statebench
from statebench.sandbox.docker_cli import DockerCLI, DockerError, default_cli, raise_for

AGENT_REPO = "statebench-agent"
GRADER_REPO = "statebench-grader"
_HASH_LEN = 16
_HASH_SCHEME = b"statebench-image-v1\0"
BUILD_TIMEOUT_S = 1800.0

PACKAGE_DIR = os.path.dirname(os.path.abspath(statebench.__file__))  # .../src/statebench
REPO_ROOT = os.path.dirname(os.path.dirname(PACKAGE_DIR))
DOCKER_DIR = os.path.join(REPO_ROOT, "docker")


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def agent_context() -> dict[str, bytes]:
    """The agent build context: the Dockerfile and nothing else."""
    return {"Dockerfile": _read(os.path.join(DOCKER_DIR, "agent.Dockerfile"))}


def grader_sources(package_dir: str = PACKAGE_DIR) -> dict[str, bytes]:
    """``{arcname: bytes}`` of the statebench files the grader image gets (arcnames start with ``statebench/``)."""
    out: dict[str, bytes] = {"statebench/__init__.py": _read(os.path.join(package_dir, "__init__.py"))}
    core = os.path.join(package_dir, "core")
    for dirpath, dirnames, filenames in os.walk(core):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            if name.endswith(".py"):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, package_dir).replace(os.sep, "/")
                out[f"statebench/{rel}"] = _read(full)
    tasks = os.path.join(package_dir, "tasks")
    out["statebench/tasks/__init__.py"] = _read(os.path.join(tasks, "__init__.py"))
    for name in sorted(os.listdir(tasks)):
        tdir = os.path.join(tasks, name)
        grading = os.path.join(tdir, "grading.py")
        if os.path.isdir(tdir) and os.path.isfile(grading):
            out[f"statebench/tasks/{name}/__init__.py"] = _read(os.path.join(tdir, "__init__.py"))
            out[f"statebench/tasks/{name}/grading.py"] = _read(grading)
    return out


def grader_context(package_dir: str = PACKAGE_DIR) -> dict[str, bytes]:
    ctx = {"Dockerfile": _read(os.path.join(DOCKER_DIR, "grader.Dockerfile")),
           "statebench.pth": b"/opt/statebench\n"}
    ctx.update(grader_sources(package_dir))
    return ctx


def content_hash(context: dict[str, bytes], *extra: str) -> str:
    """A stable hash over file names and bytes (order-independent) plus ``extra`` strings."""
    h = hashlib.sha256(_HASH_SCHEME)
    for e in extra:
        h.update(b"x\0" + e.encode() + b"\0")
    for name in sorted(context):
        data = context[name]
        h.update(b"f\0" + name.encode() + b"\0" + str(len(data)).encode() + b"\0" + data)
    return h.hexdigest()[:_HASH_LEN]


def agent_tag() -> str:
    return f"{AGENT_REPO}:{content_hash(agent_context())}"


def grader_tag(agent: str | None = None) -> str:
    agent = agent or agent_tag()
    return f"{GRADER_REPO}:{content_hash(grader_context(), agent)}"


def context_tar(context: dict[str, bytes]) -> bytes:
    """A deterministic tar of the context (fixed owner, mode and mtime)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        dirs = sorted({"/".join(n.split("/")[:i]) for n in context for i in range(1, n.count("/") + 1)})
        for d in dirs:
            info = tarfile.TarInfo(d)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            tar.addfile(info)
        for name in sorted(context):
            info = tarfile.TarInfo(name)
            info.size = len(context[name])
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(context[name]))
    return buf.getvalue()


@dataclass(frozen=True)
class Images:
    """The two images an episode uses; record ``agent_id`` / ``grader_id`` with every episode."""

    agent_tag: str
    agent_id: str
    grader_tag: str
    grader_id: str

    def to_dict(self) -> dict[str, str]:
        return {"agent_tag": self.agent_tag, "agent_id": self.agent_id,
                "grader_tag": self.grader_tag, "grader_id": self.grader_id}


def image_id(tag: str, cli: DockerCLI | None = None) -> str | None:
    """The image id for ``tag``, or None when there is no such image."""
    cli = cli or default_cli()
    res = cli.run(["image", "inspect", "--format", "{{.Id}}", tag], check=False, timeout_s=60)
    if res.returncode != 0:
        if "no such image" in res.err.lower() or "not found" in res.err.lower():
            return None
        raise_for(["image", "inspect", tag], res)
    return res.out


def build(context: dict[str, bytes], tag: str, *, kind: str, build_args: dict[str, str] | None = None,
          no_cache: bool = False, cli: DockerCLI | None = None, quiet: bool = True) -> str:
    """Build ``tag`` from an in-memory context; return the image id."""
    cli = cli or default_cli()
    args = ["build", "--tag", tag, "--file", "Dockerfile", "--label", f"statebench.image={kind}",
            "--label", f"statebench.content_hash={tag.split(':', 1)[1]}"]
    for k, v in sorted((build_args or {}).items()):
        args += ["--build-arg", f"{k}={v}"]
    if no_cache:
        args.append("--no-cache")
    if quiet:
        args.append("--quiet")
    args.append("-")
    cli.run(args, input=context_tar(context), timeout_s=BUILD_TIMEOUT_S)
    built = image_id(tag, cli)
    if not built:
        raise DockerError(f"build of {tag} reported success but the image is missing")
    return built


def ensure_images(*, rebuild: bool = False, no_cache: bool = False, cli: DockerCLI | None = None) -> Images:
    """Both images, building each only when its tag is missing (or always with ``rebuild``)."""
    cli = cli or default_cli()
    a_tag = agent_tag()
    a_id = None if rebuild else image_id(a_tag, cli)
    if a_id is None:
        a_id = build(agent_context(), a_tag, kind="agent", no_cache=no_cache, cli=cli)
    g_tag = grader_tag(a_tag)
    g_id = None if rebuild else image_id(g_tag, cli)
    if g_id is None:
        g_id = build(grader_context(), g_tag, kind="grader", build_args={"AGENT_IMAGE": a_tag},
                     no_cache=no_cache, cli=cli)
    return Images(a_tag, a_id, g_tag, g_id)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m statebench.sandbox.images", description=__doc__.split("\n\n")[0])
    p.add_argument("--rebuild", action="store_true", help="build even when the tags exist")
    p.add_argument("--no-cache", action="store_true", help="pass --no-cache to docker build (implies --rebuild)")
    args = p.parse_args(argv)
    try:
        imgs = ensure_images(rebuild=args.rebuild or args.no_cache, no_cache=args.no_cache)
    except DockerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for k, v in imgs.to_dict().items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
