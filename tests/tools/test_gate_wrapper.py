"""tools/gate.py: the gate runs on this checkout's code, not on the package the venv has installed."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _fake_checkout(tmp_path: Path) -> Path:
    """A second checkout (src + tools/gate.py + docker/), so "this checkout" differs from the installed one."""
    root = tmp_path / "checkout"
    shutil.copytree(REPO / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    if (REPO / "docker").is_dir():  # not in the Linux test image (it only copies src, tests, tools)
        shutil.copytree(REPO / "docker", root / "docker")
    (root / "tools").mkdir()
    shutil.copy(REPO / "tools" / "gate.py", root / "tools" / "gate.py")
    return root


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # the wrapper must not need it
    return env


def _run(root: Path, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(root / "tools" / "gate.py"), *args], cwd=cwd, env=_env(),
                          capture_output=True, text=True, timeout=300)


def test_the_wrapper_prints_and_uses_its_own_checkouts_src(tmp_path):
    root = _fake_checkout(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    res = _run(root, "--task", "toy_sum", "--first", "1", "--seeds", "2", "--runner", "local", cwd=elsewhere)
    assert res.returncode == 0, res.stderr + res.stdout
    assert res.stderr.splitlines()[0] == f"gate: using src {root / 'src'}"


def test_a_bad_call_still_exits_2_through_the_wrapper(tmp_path):
    root = _fake_checkout(tmp_path)
    res = _run(root, "--task", "no_such_task", cwd=tmp_path)
    assert res.returncode == 2, res.stderr
    assert res.stderr.splitlines()[0] == f"gate: using src {root / 'src'}"
    assert "no_such_task" in res.stderr


def test_the_docker_images_are_built_from_the_same_checkout(tmp_path):
    root = _fake_checkout(tmp_path)
    code = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(root / 'tools')!r})\n"
        "import gate\n"
        "try:\n"
        "    gate.main(['--help'])\n"
        "except SystemExit:\n"
        "    pass\n"
        "from statebench.sandbox import images\n"
        "print(images.DOCKER_DIR)\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=_env(), capture_output=True, text=True,
                         timeout=120)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().splitlines()[-1] == str(root / "docker")
