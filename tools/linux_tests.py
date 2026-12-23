"""Run tests inside a Linux container, so the real-symlink, FIFO, odd-name and POSIX process-kill paths run too.

    python tools/linux_tests.py                       # pytest -q -rs tests/core, in Linux
    python tools/linux_tests.py -k fifo -x            # extra arguments go to pytest as they are
    python tools/linux_tests.py --tests tests/core --tests tests/gate -m linux
    python tools/linux_tests.py --remove-image        # also delete this run's test image afterwards
    python tools/linux_tests.py --prune               # only delete unused older test images, run nothing

It builds a throwaway test image ``statebench-linuxtest:<hash>`` ``FROM`` the exact ``statebench-agent`` image (built
first if missing), with pytest installed **in this test image only** (pinned to the host's versions; this is the one
build step that downloads, and Docker caches it) and this repo's ``src/``, ``tests/``, ``tools/``,
``pyproject.toml`` and ``docs/cheat-catalogue.md`` (a test reads it) copied in, read-only, owned by root. The tag is a content hash of everything copied, so a rerun
with no changes skips the build. Older test images (label ``statebench.image=linuxtest``) are kept until
``--prune``, which removes those no container uses (another worktree may be about to run one). The agent and grader
images are never changed.

The tests run as the non-root user ``agent`` (uid 1000),
no network, no capabilities, a read-only root and a tmpfs ``/tmp``. The container carries the label
``statebench.linuxtest=<uuid>`` and is removed by that label when the run ends, fails or is interrupted. The exit
code is pytest's; 125 means the tool itself or Docker failed (any error, printed as one line).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import uuid

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))  # this checkout's statebench, not whatever is installed

from statebench.sandbox import cleanup, images  # noqa: E402
from statebench.sandbox.docker_cli import DockerCLI, default_cli  # noqa: E402

TEST_REPO = "statebench-linuxtest"
IMAGE_KIND = "linuxtest"
CONTAINER_LABEL = "statebench.linuxtest"
WORKDIR = "/opt/statebench-tests"
COPIED_DIRS = ("src", "tests", "tools", "docker")
# Single files some test reads (toy_sum's catalogue test reads docs/cheat-catalogue.md); not all of docs/.
COPIED_FILES = ("pyproject.toml", "docs/cheat-catalogue.md")
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".mc"}
# The host venv's pytest and its dependencies (Python 3.12 in the image; colorama is Windows-only), each pinned to
# the sha256 of its one published wheel (``*-py3-none-any.whl``, from PyPI's JSON metadata, 2026-12-13). pip refuses
# any other file (``--require-hashes``).
PYTEST_PINS = (
    ("pytest==9.2.0", "07acdcf88ec174f907dc01af70bf52d49b014bbab03faeeade31c96b18c2e588"),
    ("pluggy==1.7.0", "7dd7b0d8832ba3cb632c306926ded123429211b83641b35dc5c41ad2d34f9bec"),
    ("iniconfig==2.3.1", "9121e2c1fdb355232495be3194c8dfe87ccc2d5dee45947b78e68f499790d7a7"),
    ("packaging==26.4", "81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2"),
    ("pygments==2.21.0", "2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9"),
)
REQUIREMENTS = "".join(f"{pin} --hash=sha256:{digest}\n" for pin, digest in PYTEST_PINS)
RUN_TIMEOUT_S = 1800.0
TOOL_ERROR = 125

DOCKERFILE = f"""\
# Throwaway test image (tools/linux_tests.py): the agent image plus pytest and this repo's tests. Never an episode.
ARG AGENT_IMAGE
FROM ${{AGENT_IMAGE}}
USER root
COPY --chown=root:root requirements.txt /tmp/linuxtest-requirements.txt
RUN python -m pip install --no-cache-dir --disable-pip-version-check --no-deps --only-binary=:all: \\
        --require-hashes -r /tmp/linuxtest-requirements.txt \\
    && python -m pip check \\
    && rm /tmp/linuxtest-requirements.txt
COPY --chown=root:root repo {WORKDIR}
RUN chmod -R a+rX,go-w {WORKDIR}
ENV PYTHONDONTWRITEBYTECODE=1
USER 1000:1000
WORKDIR {WORKDIR}
"""


def repo_files(repo: str = REPO) -> dict[str, bytes]:
    """``{"repo/<path>": bytes}`` for every file the test image gets (no caches, no bytecode)."""
    out: dict[str, bytes] = {}
    for top in COPIED_DIRS:
        for dirpath, dirnames, filenames in os.walk(os.path.join(repo, top)):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for name in sorted(filenames):
                if name.endswith((".pyc", ".pyo")):
                    continue
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, repo).replace(os.sep, "/")
                with open(full, "rb") as f:
                    out[f"repo/{rel}"] = f.read()
    for name in COPIED_FILES:
        with open(os.path.join(repo, name), "rb") as f:
            out[f"repo/{name}"] = f.read()
    return out


def build_context(repo: str = REPO) -> dict[str, bytes]:
    ctx = {"Dockerfile": DOCKERFILE.encode(), "requirements.txt": REQUIREMENTS.encode()}
    ctx.update(repo_files(repo))
    return ctx


def ensure_agent_image(cli: DockerCLI) -> str:
    tag = images.agent_tag()
    if images.image_id(tag, cli) is None:
        print(f"[linux_tests] building {tag}", file=sys.stderr)
        images.build(images.agent_context(), tag, kind="agent", cli=cli)
    return tag


def ensure_test_image(cli: DockerCLI, agent: str, rebuild: bool = False) -> tuple[str, str]:
    """(tag, image id) of the test image for the current files, building it only when missing."""
    ctx = build_context()
    tag = f"{TEST_REPO}:{images.content_hash(ctx, agent)}"
    image = None if rebuild else images.image_id(tag, cli)
    if image is None:
        print(f"[linux_tests] building {tag}", file=sys.stderr)
        image = images.build(ctx, tag, kind=IMAGE_KIND, build_args={"AGENT_IMAGE": agent}, cli=cli)
    return tag, image


def prune_test_images(cli: DockerCLI, keep: str | None = None) -> list[str]:
    """Remove test images (by label) except ``keep``. Without ``-f``: Docker refuses one a container still uses, so a
    parallel run's image survives. Never touches the agent or grader images. Returns the ids removed."""
    res = cli.run(["image", "ls", "-q", "--no-trunc", "--filter", f"label=statebench.image={IMAGE_KIND}"],
                  timeout_s=60)
    removed = []
    for i in sorted({i.strip() for i in res.out.splitlines() if i.strip()} - {keep}):
        if cli.run(["image", "rm", i], timeout_s=120, check=False).returncode == 0:
            removed.append(i)
    return removed


def run_args(image: str, run_id: str, paths: list[str], extra: list[str]) -> list[str]:
    return [
        "run", "--rm", "--pull", "never", "--network", "none",
        "--label", f"{CONTAINER_LABEL}={run_id}",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--read-only", "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=1g",
        "--memory", "2g", "--pids-limit", "1024",
        "--user", "1000:1000", "--workdir", WORKDIR,
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        image,
        "python", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *paths, *extra,
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python tools/linux_tests.py", description=__doc__.split("\n\n")[0],
                                epilog="Unknown arguments are passed to pytest.")
    p.add_argument("--tests", action="append", metavar="PATH",
                   help="test path inside the repo (repeatable; default tests/core)")
    p.add_argument("--rebuild", action="store_true", help="build the test image even when its tag exists")
    p.add_argument("--remove-image", action="store_true", help="delete this run's test image when done")
    p.add_argument("--prune", action="store_true", help="delete unused test images (all of them), run nothing")
    p.add_argument("--timeout", type=float, default=RUN_TIMEOUT_S, help="seconds before the run is killed")
    args, extra = p.parse_known_args(argv)
    paths = args.tests or ["tests/core"]
    run_id = uuid.uuid4().hex
    label = f"{CONTAINER_LABEL}={run_id}"
    try:
        cli = default_cli()
        if args.prune:
            gone = prune_test_images(cli)
            print(f"[linux_tests] removed {len(gone)} test image(s)", file=sys.stderr)
            return 0
        agent = ensure_agent_image(cli)
        tag, image = ensure_test_image(cli, agent, args.rebuild)
    except (Exception, KeyboardInterrupt) as e:  # any tool-side failure: one line, exit 125
        return _tool_error(e)
    print(f"[linux_tests] {tag} ({image[:19]}) run {run_id[:12]}: pytest {' '.join(paths + extra)}",
          file=sys.stderr, flush=True)
    proc = None
    try:
        proc = cli.popen(run_args(image, run_id, paths, extra), stdin=subprocess.DEVNULL)
        try:
            return proc.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            print(f"[linux_tests] error: timed out after {args.timeout:g} s", file=sys.stderr)
            return TOOL_ERROR
    except (Exception, KeyboardInterrupt) as e:
        return _tool_error(e)
    finally:
        try:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            left = cleanup.remove_containers(label, cli)
            if left:
                print(f"[linux_tests] removed {len(left)} leftover container(s)", file=sys.stderr)
            if args.remove_image:
                cli.run(["image", "rm", tag], timeout_s=120, check=False)
        except (Exception, KeyboardInterrupt) as e:
            print(f"[linux_tests] cleanup failed, remove containers labelled {label}: {_one_line(e)}",
                  file=sys.stderr)


def _one_line(e: BaseException) -> str:
    text = " ".join(str(e).split())
    return f"{type(e).__name__}: {text[:300]}" if text else type(e).__name__


def _tool_error(e: BaseException) -> int:
    print(f"[linux_tests] error: {_one_line(e)}", file=sys.stderr)
    return TOOL_ERROR


if __name__ == "__main__":
    sys.exit(main())
