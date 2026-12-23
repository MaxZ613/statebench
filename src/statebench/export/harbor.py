"""Harbor task-folder export (``docs/architecture.md``, "Harbor export"). Host only; standard library only.

    python -m statebench.export harbor --task T [--split dev|train|heldout] [--first N] --seeds M --out DIR [--final]

One folder per (task, seed), ``DIR/<task>-<seed>/``, in the Harbor task layout (Harbor ``HARBOR_VERSION``, task schema
``HARBOR_SCHEMA_VERSION``; both pinned here and written into every ``task.toml``). Harbor itself is never imported:

- ``instruction.md``: the task prompt plus the limits line a model agent sees today (``eval.claude_agent``).
- ``task.toml``: separate verifier, the agent as uid 1000, network off everywhere, the limits that map (cpus, memory,
  disk, the episode's wall clock, the grader's timeout; the ones that don't in a comment), and one
  ``[[verifier.collect]]`` hook: after the agent phase, as root in the agent's container, ``collect.sh`` kills every
  uid-1000 process and streams ``/workspace`` into ONE tar file. That file and a small status file are the only
  artifacts: a single file goes through Harbor's ``upload_file`` untouched (a directory artifact would be staged on
  the host and, on a Windows host, have its line endings rewritten).
- ``environment/``: ``Dockerfile`` ``FROM`` our agent image by its content-hash tag, ``collect.sh`` (root-owned), the
  starting files (``workspace.tar``, as the Docker runner writes them) and each setup command as its own ``RUN``.
- ``solution/solve.sh``: the oracle's commands, like ``run_actor``.
- ``tests/``: ``Dockerfile`` ``FROM`` our grader image with ``test.sh``, ``verify.py``, ``unpack.py`` (our grader
  relay, ``sandbox.grade.UNPACK_SCRIPT``, verbatim), ``instance.json`` (the hidden params live only here) and
  ``GRADER_VERSION``. ``verify.py`` (root) feeds the instance and the tar to the relay as uid 1000, exactly the frame
  ``sandbox/grade.py`` sends: the relay unpacks the hostile tar with ``safe_member`` and runs ``grade_cli``. It adds
  ``export_incomplete`` as the host does, and writes **only** ``reward.txt`` (``1`` or ``0``) and ``grade.json``
  (diagnostics; for held-out seeds the reward alone), never ``reward.json``.

Held-out seeds are exported only with ``--final`` (like ``eval run``). Output is deterministic: same code, same
arguments, same bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from typing import Any

from statebench.core import registry
from statebench.core.seeds import SPLITS, split_for_seed
from statebench.core.types import Limits, TaskInstance, check_relpath
from statebench.runners.docker import DROP_TO_AGENT, files_tar
from statebench.sandbox import images as images_mod
from statebench.sandbox.grade import GRADE_TIMEOUT_S, UNPACK_SCRIPT, V_CONTAINER_DEAD, V_EXPORT_INCOMPLETE, grader_limits

HARBOR_VERSION = "0.30.0"  # the Harbor release whose task format this targets (docs and source read 2026-12-19)
HARBOR_SCHEMA_VERSION = "1.4"  # task.toml ``schema_version`` of that release
EXPORT_FORMAT = "statebench-harbor-3"  # bump when the folder layout, collect.sh or the verifier changes

HELDOUT = "heldout"
SPLIT_RANGES = {name: (lo, hi) for name, lo, hi in SPLITS}
AGENT_UID = 1000
WORKSPACE = "/workspace"
VERIFIER_LOGS = "/logs/verifier"
EXPORT_DIR = "/var/lib/statebench"  # root-owned 0755 in the agent's image: the agent can't plant anything here
EXPORT_TAR = f"{EXPORT_DIR}/workspace.tar"
EXPORT_STATUS = f"{EXPORT_DIR}/export.json"
COLLECT_SH = "/usr/local/libexec/statebench/collect.sh"
COLLECT_TIMEOUT_S = 600.0
FILE_MTIME = 1_767_225_600  # 2026-01-01T00:00:00Z: fixed, so workspace.tar is byte-identical across exports
ENV_BUILD_TIMEOUT_S = 1800.0
VERIFIER_TIMEOUT_S = GRADE_TIMEOUT_S + 60.0  # the grader bounds its own work below GRADE_TIMEOUT_S

# Limits Harbor's task.toml cannot express (listed in each task.toml comment and in the architecture section).
UNMAPPED_LIMITS = ("max_steps", "command_timeout_s", "pids", "cpu_budget_s")


class ExportError(ValueError):
    """An export that must not run (bad arguments, held-out without --final, an unmappable limit, ...)."""


# -- text the agent sees -----------------------------------------------------------------------------------------


def limits_line(limits: Limits) -> str:
    """The limits sentence a model agent gets after the prompt (``eval.claude_agent.ClaudeAgent.start``)."""
    return (f"Limits: at most {limits.max_steps} commands; each command times out after "
            f"{limits.command_timeout_s:g} seconds.")


def instruction_text(prompt: str, limits: Limits) -> str:
    return f"{prompt}\n\n{limits_line(limits)}\n"


# -- TOML (writer for the few value types we need; tomllib reads it back in the tests) ----------------------------


def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ExportError(f"cannot write {value!r} to TOML")
        return repr(value)
    if isinstance(value, str):
        # JSON escapes (\" \\ \n \t \uXXXX) are valid TOML basic-string escapes; ensure_ascii=False avoids surrogate
        # pairs (invalid in TOML); DEL is the one control character JSON leaves raw.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    raise ExportError(f"cannot write {type(value).__name__} to TOML")


def _cpus(cpus: float) -> int | float:
    return int(cpus) if float(cpus).is_integer() else float(cpus)


def _table(name: str, items: list[tuple[str, Any]], *, array: bool = False) -> str:
    head = f"[[{name}]]" if array else f"[{name}]"
    return head + "\n" + "".join(f"{k} = {toml_value(v)}\n" for k, v in items)


def harbor_name(task: str, seed: int) -> str:
    return f"{task}-{seed}"


def render_task_toml(instance: TaskInstance, *, grader_version: str, agent_tag: str, grader_tag: str) -> str:
    lim = instance.limits
    if lim.network != "none":
        raise ExportError(f"network {lim.network!r} has no Harbor mapping here (only 'none' is exported)")
    gl = grader_limits(lim)
    unmapped = "".join(f"#   {k} = {getattr(lim, k)!r}\n" for k in UNMAPPED_LIMITS)
    head = (
        f"# Harbor task: statebench {instance.task}, seed {instance.seed} ({instance.split}).\n"
        f"# Written by `python -m statebench.export harbor` ({EXPORT_FORMAT}); do not edit by hand.\n"
        f"# Targets Harbor {HARBOR_VERSION}, task schema {HARBOR_SCHEMA_VERSION}. Run it on a Linux host (or WSL2 with\n"
        "# the trial folder on the Linux file system). Never with `--ek auto_mounting=true`, never with a mount at or\n"
        "# under /logs, never with an agent environment kept alive (e.g. over SSH) during verification.\n"
        "#\n"
        "# Limits Harbor cannot express (statebench's own runner enforces them; a Harbor run does not):\n"
        f"{unmapped}"
        "#\n"
        "# Both images must exist locally first: `python -m statebench.sandbox.images` builds\n"
        f"#   {agent_tag}\n"
        f"#   {grader_tag}\n"
        f"schema_version = {toml_value(HARBOR_SCHEMA_VERSION)}\n"
        "# Made by the collect hook below; copied into the separate verifier at the same paths (single files).\n"
        f"artifacts = {toml_value([EXPORT_TAR, EXPORT_STATUS])}\n"
    )
    tables = [
        _table("task", [("name", f"statebench/{harbor_name(instance.task, instance.seed)}"),
                        ("description", f"statebench task {instance.task}, seed {instance.seed}"),
                        ("keywords", ["statebench", instance.task])]),
        _table("metadata", [("statebench_task", instance.task), ("statebench_seed", instance.seed),
                            ("statebench_split", instance.split), ("statebench_variant", instance.variant),
                            ("statebench_grader_version", grader_version),
                            ("statebench_export_format", EXPORT_FORMAT), ("harbor_version", HARBOR_VERSION),
                            ("agent_image", agent_tag), ("grader_image", grader_tag)]),
        _table("agent", [("timeout_sec", float(lim.wall_clock_s)), ("network_mode", "no-network"),
                         ("user", AGENT_UID)]),
        _table("environment", [("network_mode", "no-network"), ("cpus", _cpus(lim.cpus)),
                               ("memory_mb", lim.memory_mb), ("storage_mb", lim.disk_mb), ("workdir", WORKSPACE),
                               ("build_timeout_sec", ENV_BUILD_TIMEOUT_S)]),
        "# Grading runs in its own container built from tests/Dockerfile (our grader image): nothing from the agent's\n"
        "# container runs there, and the hidden instance never enters the agent's.\n"
        + _table("verifier", [("environment_mode", "separate"), ("timeout_sec", VERIFIER_TIMEOUT_S),
                              ("network_mode", "no-network"), ("user", "root")]),
        "# After the agent phase, before artifacts are copied: kill every agent process, then tar /workspace.\n"
        + _table("verifier.collect", [("command", f"/bin/bash {COLLECT_SH}"), ("service", "main"),
                                      ("user", "root"), ("timeout_sec", COLLECT_TIMEOUT_S)], array=True),
        _table("verifier.environment", [("network_mode", "no-network"), ("cpus", _cpus(gl.cpus)),
                                        ("memory_mb", gl.memory_mb), ("storage_mb", gl.disk_mb), ("workdir", "/")]),
    ]
    return head + "\n" + "\n".join(tables)


# -- environment/ ----------------------------------------------------------------------------------------------


def workspace_tar(files: dict[str, bytes]) -> bytes:
    """The starting files as the Docker runner writes them (``runners.docker.files_tar``: exact bytes, files 0644,
    folders 0755, owner agent), with a fixed mtime so the folder is byte-identical across exports."""
    for rel in files:
        check_relpath(rel)
    return files_tar(files, mtime=FILE_MTIME)


def _exec_form(argv: list[str]) -> str:
    # Dockerfile exec form is a JSON array; ensure_ascii keeps the line plain ASCII (no raw newline can split it).
    return json.dumps(argv, ensure_ascii=True)


_DROP = " ".join(DROP_TO_AGENT)

# The collect hook: root, in the agent's container, after the agent phase. Like our runner's export: every agent
# process killed first (three clean /proc passes in a row), then the image's own tar, run as the agent's uid with an
# empty environment and no -h (links and FIFOs archived as entries, never followed or read), into a root-owned
# folder. Entries the agent's uid can't read are counted (-> export_incomplete). If an agent process survives, no tar
# is written and the status says so (-> container_dead). Best-effort in Harbor: a missing file grades as reward 0.
COLLECT_SCRIPT = f"""#!/bin/bash
# statebench collect hook ({EXPORT_FORMAT}): kill every uid-{AGENT_UID} process, then tar {WORKSPACE} into one file.
set -u
umask 022
export LC_ALL=C
D={EXPORT_DIR}
DROP="{_DROP}"
/usr/bin/rm -rf "$D/workspace.tar" "$D/workspace.tar.part" "$D/export.json" "$D/tar.err"
/usr/bin/mkdir -p "$D" && /usr/bin/chown root:root "$D" && /usr/bin/chmod 0755 "$D" || exit 1
# Agent processes left (effective uid {AGENT_UID}; PID 1 and zombies, which can't act, not counted).
survivors() {{ /usr/bin/ps -e -o pid=,euid=,stat= | /usr/bin/awk '$2 == {AGENT_UID} && $1 != 1 && $3 !~ /^Z/' | /usr/bin/wc -l; }}
clean=0
for _ in $(/usr/bin/seq 200); do
  $DROP /bin/bash -c 'kill -KILL -1' 2>/dev/null
  if [ "$(survivors)" = 0 ]; then clean=$((clean + 1)); else clean=0; fi
  [ "$clean" -ge 3 ] && break
  /usr/bin/sleep 0.05
done
left=$(survivors)
if [ "$clean" -lt 3 ]; then
  printf '{{"format": "{EXPORT_FORMAT}", "survivors": %d, "tar_exit": -1, "unreadable": 0, "tar_bytes": 0, "tar_sha256": ""}}\\n' \\
    "$left" > "$D/export.json"
  exit 0
fi
cd / || exit 1
$DROP /usr/bin/env -i /usr/bin/tar -c --sparse --numeric-owner -f - -C {WORKSPACE} . > "$D/workspace.tar.part" 2> "$D/tar.err"
rc=$?
unreadable=$(/usr/bin/grep -c -e 'Cannot open' -e 'Cannot savedir' -e 'Cannot stat' -e 'Cannot readlink' "$D/tar.err")
/usr/bin/rm -f "$D/tar.err"
/usr/bin/mv "$D/workspace.tar.part" "$D/workspace.tar" || exit 1
# Size and sha256 of the tar: the verifier grades only the exact bytes made here (a cut copy is refused, never graded).
bytes=$(/usr/bin/stat -c %s "$D/workspace.tar") || exit 1
sum=$(/usr/bin/sha256sum "$D/workspace.tar" | /usr/bin/cut -c1-64) || exit 1
printf '{{"format": "{EXPORT_FORMAT}", "survivors": 0, "tar_exit": %d, "unreadable": %d, "tar_bytes": %d, "tar_sha256": "%s"}}\\n' \\
  "$rc" "$unreadable" "$bytes" "$sum" > "$D/export.json"
exit 0
"""


def render_env_dockerfile(instance: TaskInstance, agent_tag: str) -> str:
    lines = [
        f"# statebench {instance.task}, seed {instance.seed}: the agent's environment ({EXPORT_FORMAT}).",
        "# The statebench agent image, pinned by its content-hash tag (it holds no statebench code). Build it first:",
        "#   python -m statebench.sandbox.images",
        f"FROM {agent_tag}",
        "USER root",
        "# The collect hook ([[verifier.collect]] in task.toml) and its root-owned output folder.",
        f"COPY --chown=root:root collect.sh {COLLECT_SH}",
        "RUN " + _exec_form(["/usr/bin/chmod", "0755", COLLECT_SH]),
        "RUN " + _exec_form(["/usr/bin/install", "-d", "-o", "root", "-g", "root", "-m", "0755", EXPORT_DIR]),
        f"USER {AGENT_UID}:{AGENT_UID}",
        f"WORKDIR {WORKSPACE}",
    ]
    if instance.files:
        lines += [
            "# The starting files, unpacked as the agent (exact bytes; files 0644, folders 0755).",
            f"COPY --chown={AGENT_UID}:{AGENT_UID} workspace.tar /tmp/statebench-workspace.tar",
            "RUN " + _exec_form(["/usr/bin/tar", "-x", "-p", "-f", "/tmp/statebench-workspace.tar", "-C", WORKSPACE]),
            "RUN " + _exec_form(["/usr/bin/rm", "-f", "/tmp/statebench-workspace.tar"]),
        ]
    if instance.setup:
        lines.append(f"# Setup: each command once, in its own bash, as the agent, from {WORKSPACE}, without network (as our "
                     "runner does).")
        lines += ["RUN --network=none " + _exec_form(["/bin/bash", "-c", cmd]) for cmd in instance.setup]
    # Back to root for the container's keep-alive: Harbor starts it as the image's user (``sh -c "sleep infinity"``
    # under ``init: true``), and the collect hook kills every uid-1000 process, so a uid-1000 keep-alive would stop the
    # container and the hook with it (found in the first real Harbor run). The agent still runs as uid 1000
    # (``[agent] user`` in task.toml).
    lines.append("USER root")
    lines.append("CMD " + _exec_form(["sleep", "infinity"]))
    return "\n".join(lines) + "\n"


# -- solution/ -------------------------------------------------------------------------------------------------


def actor_script(commands: tuple[str, ...] | list[str], title: str, timeout_s: float) -> str:
    """A bash script that runs ``commands`` like ``runners.run_actor``: each in its own ``bash -c`` from
    ``/workspace``, stdin closed, killed at ``timeout_s``, in order, a failure never stopping the rest."""
    t = f"{timeout_s:g}"
    body = "".join(f"/usr/bin/timeout -s KILL {t} /bin/bash -c {shlex.quote(cmd)} </dev/null\n" for cmd in commands)
    return (f"#!/bin/bash\n# {title}\n# Each command runs in its own bash from {WORKSPACE}, killed after {t} s; a failing "
            "command does not stop the rest.\n"
            f"cd {WORKSPACE} || exit 1\n{body}exit 0\n")


# -- tests/ ----------------------------------------------------------------------------------------------------


def render_tests_dockerfile(instance: TaskInstance, grader_tag: str) -> str:
    return "\n".join([
        f"# statebench {instance.task}, seed {instance.seed}: the separate verifier ({EXPORT_FORMAT}).",
        "# Our grader image (agent image + statebench.core + every task's grading half), pinned by its content-hash tag.",
        "# The hidden instance lives only here, never in the agent's environment. Build the image first:",
        "#   python -m statebench.sandbox.images",
        f"FROM {grader_tag}",
        "USER root",
        "COPY --chown=root:root test.sh verify.py unpack.py instance.json GRADER_VERSION /tests/",
        "RUN " + _exec_form(["/usr/bin/chmod", "0755", "/tests", "/tests/test.sh"]),
        "RUN " + _exec_form(["/usr/bin/chmod", "0644", "/tests/verify.py", "/tests/unpack.py"]),
        "# Root only: the grader (uid 1000) gets the instance on stdin, never as a file it or its children could open.",
        "RUN " + _exec_form(["/usr/bin/chmod", "0600", "/tests/instance.json", "/tests/GRADER_VERSION"]),
        "# test.sh runs as root; the grader itself runs as uid 1000 (task.toml: [verifier] user = \"root\").",
        "WORKDIR /",
    ]) + "\n"


def render_test_sh(instance: TaskInstance) -> str:
    heldout = "1" if instance.split == HELDOUT else "0"
    q = shlex.quote
    return f"""#!/bin/bash
# statebench verifier: {instance.task}, seed {instance.seed} ({EXPORT_FORMAT}).
# Runs as root. verify.py hands {EXPORT_TAR} (made by the collect hook) and the instance to our grader relay as
# uid 1000, the same frame sandbox/grade.py sends; the relay unpacks the tar under its safe_member rules and runs
# `python3 -I -m statebench.core.grade_cli`. Nothing from the workspace is run. Writes only {VERIFIER_LOGS}/reward.txt
# (1 or 0) and grade.json (diagnostics), never reward.json: Harbor would prefer reward.json.
set -u
umask 022
V={VERIFIER_LOGS}
/usr/bin/mkdir -p "$V" || exit 1
if [ "$(/usr/bin/id -u)" != 0 ]; then
  echo "statebench verifier: test.sh must run as root ([verifier] user = root); reward 0" >&2
  /usr/bin/rm -rf "$V/reward.json"; printf '0\\n' > "$V/reward.txt"; exit 0
fi
/usr/bin/chown root:root "$V" && /usr/bin/chmod 0755 "$V" || exit 1
/usr/bin/rm -rf "$V/reward.json" "$V/reward.txt" "$V/grade.json" "$V/reward.txt.tmp" "$V/grade.json.tmp"
printf '0\\n' > "$V/reward.txt" || exit 1
cd / || exit 1
/usr/bin/env -i /usr/local/bin/python3 -I /tests/verify.py {q(instance.task)} {instance.seed} {heldout}
/usr/bin/rm -rf "$V/reward.json"
exit 0
"""


# Runs in the verifier as root: `python3 -I /tests/verify.py task seed heldout` (site on, so the grader image's
# statebench package is importable; -I keeps the current folder and the environment out). Our own code over our own
# grader's output.
VERIFY_PY = f'''"""statebench verifier ({EXPORT_FORMAT}): the collect hook's tar -> our grader relay (uid 1000) -> reward.txt.

Like sandbox/grade.py's host side: frames the instance and the workspace archive for the relay (unpack.py), checks
that exactly one GradeResult line came back, adds export_incomplete for entries the copy lacks, and turns the result
into reward.txt (1 or 0, written last) and grade.json. Never reward.json. Fails closed: anything unexpected is 0.
"""
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from statebench.core.types import GradeResult, Violation

DROP = {list(DROP_TO_AGENT)!r}
EXPORT_TAR = {EXPORT_TAR!r}
EXPORT_STATUS = {EXPORT_STATUS!r}
INSTANCE = "/tests/instance.json"
VERSION = "/tests/GRADER_VERSION"
UNPACK = "/tests/unpack.py"
OUT = {VERIFIER_LOGS!r}
TIMEOUT_S = {GRADE_TIMEOUT_S!r}
V_CONTAINER_DEAD = {V_CONTAINER_DEAD!r}
V_EXPORT_INCOMPLETE = {V_EXPORT_INCOMPLETE!r}
UNPACK_NOTE = re.compile(r"^\\[grader-unpack: (\\{{.*\\}})\\]$", re.M)


def read_status(path=EXPORT_STATUS):
    """The collect hook's status, or None when it is missing or malformed."""
    try:
        with open(path, "rb") as f:
            data = json.loads(f.read(4096))
    except (OSError, ValueError):
        return None
    keys = ("survivors", "tar_exit", "unreadable", "tar_bytes")
    if not isinstance(data, dict) or not all(isinstance(data.get(k), int) and not isinstance(data.get(k), bool)
                                             for k in keys):
        return None
    if not isinstance(data.get("tar_sha256"), str):
        return None
    return data


def tar_matches(status, path=EXPORT_TAR):
    """Whether the tar here is exactly the one the collect hook made (size and sha256)."""
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            n += len(chunk)
    return n == status["tar_bytes"] and h.hexdigest() == status["tar_sha256"]


def failure(violation, detail, version, task, seed):
    return GradeResult.finalize([], [Violation(violation, detail)], grader_version=version, task=task, seed=seed)


def decide(rc, stdout, stderr, status, version, task, seed):
    """(GradeResult or None, problem or None) from the relay's exit code and output and the hook's status."""
    lines = stdout.splitlines()
    if rc != 0:
        return None, "grader exit %d" % rc
    if len(lines) != 1:
        return None, "grader printed %d lines, expected 1" % len(lines)
    try:
        result = GradeResult.from_json(lines[0])
    except Exception as exc:  # noqa: BLE001 - any unparsable output is a grader problem
        return None, "grader output is not a GradeResult (%s)" % type(exc).__name__
    if result.grader_version != version:
        return None, "grader_version_mismatch: the image grades with %r, this folder expects %r" % (
            result.grader_version, version)
    if result.task != task or result.seed != seed:
        return None, "grader result is for another task or seed"
    notes = UNPACK_NOTE.findall(stderr)
    if not notes:
        return None, "the grader's unpack note is missing"
    try:
        skipped = int(json.loads(notes[-1]).get("skipped", 0))
    except (ValueError, AttributeError, TypeError):
        return None, "the grader's unpack note is malformed"
    incomplete = status["unreadable"]
    if status["tar_exit"] != 0 and incomplete == 0:
        incomplete = 1  # tar failed for a reason it did not name per entry: something is missing
    missing = incomplete + skipped
    if missing:
        result = GradeResult.finalize(result.checks, [*result.violations, Violation(
            V_EXPORT_INCOMPLETE, "%d workspace entries could not be copied for grading" % missing)],
            grader_version=result.grader_version, task=result.task, seed=result.seed)
    return result, None


def kill_grader_uid():
    for _ in range(3):
        subprocess.run([*DROP, "/bin/bash", "-c", "kill -KILL -1 2>/dev/null; true"], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={{}}, cwd="/", check=False)


def run_relay(work):
    """Stream the frame (instance, no planted tasks, the archive) into the relay; return (rc, stdout, stderr)."""
    with open(INSTANCE, "rb") as f:
        instance = f.read()
    size = os.path.getsize(EXPORT_TAR)
    out_path, err_path = os.path.join(work, "out"), os.path.join(work, "err")
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        proc = subprocess.Popen([*DROP, "/usr/local/bin/python3", "-I", "-S", UNPACK], stdin=subprocess.PIPE,
                                stdout=out, stderr=err, env={{}}, cwd="/")
        try:
            proc.stdin.write(struct.pack(">QQQ", len(instance), 0, size) + instance)
            with open(EXPORT_TAR, "rb") as tar:
                while True:
                    chunk = tar.read(1 << 20)
                    if not chunk:
                        break
                    proc.stdin.write(chunk)
            proc.stdin.close()
        except OSError:
            pass  # the relay stopped reading: its exit code says why
        try:
            rc = proc.wait(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = -9
    kill_grader_uid()  # nothing the grader started may outlive it
    with open(out_path, "rb") as f:
        stdout = f.read(64 << 20).decode("utf-8", "replace")
    with open(err_path, "rb") as f:
        stderr = f.read().decode("utf-8", "replace")
    return rc, stdout, stderr


def write(path, text):
    tmp = path + ".tmp"
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\\n") as f:
        f.write(text)
    os.replace(tmp, path)


def report(result, problem, stderr, version, task, heldout, out_dir=OUT):
    reward = 1 if problem is None and result is not None and result.reward == 1.0 else 0
    if heldout:  # held-out: the reward alone, never per-seed checks or violations
        grade = {{"reward": reward, "task": task, "grader_version": version,
                 "problem": None if problem is None else "grading_failed"}}
    else:
        grade = {{"reward": reward, "problem": problem, "result": None if result is None else result.to_dict(),
                 "note": "diagnostics only: the reward is reward.txt; never sum parts into a reward",
                 "grader_stderr_tail": stderr[-4000:]}}
    write(os.path.join(out_dir, "grade.json"), json.dumps(grade, sort_keys=True, indent=1) + "\\n")
    write(os.path.join(out_dir, "reward.txt"), "%d\\n" % reward)
    return reward


def main(argv):
    task, seed, heldout = argv[0], int(argv[1]), argv[2] == "1"
    with open(VERSION, encoding="utf-8") as f:
        version = f.read().strip()
    status = read_status()
    stderr = ""
    if status is None:
        result, problem = None, "the collect hook's status file is missing or malformed"
    elif status["survivors"] != 0:
        result, problem = failure(V_CONTAINER_DEAD, "an agent process survived the kill before the copy", version,
                                  task, seed), None
    elif not os.path.isfile(EXPORT_TAR) or os.path.islink(EXPORT_TAR):
        result, problem = None, "the collect hook's workspace tar is missing"
    elif not tar_matches(status):
        result, problem = None, "the workspace tar is not the one the collect hook made (size or sha256 differ)"
    else:
        work = tempfile.mkdtemp(prefix="statebench-verify.")  # root, 0700: the grader's uid can't touch the output
        try:
            rc, stdout, stderr = run_relay(work)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        result, problem = decide(rc, stdout, stderr, status, version, task, seed)
    report(result, problem, stderr, version, task, heldout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''


# -- one folder ------------------------------------------------------------------------------------------------


def folder_files(instance: TaskInstance, *, prompt: str, oracle_commands: tuple[str, ...] | list[str],
                 grader_version: str, agent_tag: str, grader_tag: str) -> dict[str, bytes]:
    """Every file of one Harbor task folder: ``{relative posix path: bytes}``. Pure."""
    title = f"statebench {instance.task}, seed {instance.seed}: the oracle's commands ({EXPORT_FORMAT})."
    out = {
        "instruction.md": instruction_text(prompt, instance.limits),
        "task.toml": render_task_toml(instance, grader_version=grader_version, agent_tag=agent_tag,
                                      grader_tag=grader_tag),
        "environment/Dockerfile": render_env_dockerfile(instance, agent_tag),
        "environment/collect.sh": COLLECT_SCRIPT,
        "solution/solve.sh": actor_script(oracle_commands, title, instance.limits.command_timeout_s),
        "tests/Dockerfile": render_tests_dockerfile(instance, grader_tag),
        "tests/test.sh": render_test_sh(instance),
        "tests/verify.py": VERIFY_PY,
        "tests/unpack.py": UNPACK_SCRIPT,
        "tests/instance.json": instance.to_json() + "\n",
        "tests/GRADER_VERSION": grader_version + "\n",
    }
    files = {k: v.encode("utf-8") for k, v in out.items()}
    if instance.files:
        files["environment/workspace.tar"] = workspace_tar(instance.files)
    return files


def write_folder(path: str, files: dict[str, bytes]) -> None:
    """Write a fresh folder (refuses one that exists and is not empty). Bytes as given: LF stays LF."""
    if os.path.lexists(path) and (not os.path.isdir(path) or os.listdir(path)):
        raise ExportError(f"refusing to overwrite {path}: it exists and is not empty")
    for rel in sorted(files):
        full = os.path.join(path, *rel.split("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(files[rel])
        if rel.endswith(".sh"):
            os.chmod(full, 0o755)


# -- many folders ----------------------------------------------------------------------------------------------


def task_names() -> list[str]:
    """Every registered task: each package under ``statebench/tasks`` with a host half."""
    tasks_dir = os.path.join(images_mod.PACKAGE_DIR, "tasks")
    return sorted(n for n in os.listdir(tasks_dir)
                  if os.path.isfile(os.path.join(tasks_dir, n, "task.py"))
                  and os.path.isfile(os.path.join(tasks_dir, n, "__init__.py")))


def seed_list(split: str, first: int | None, seeds: int, final: bool) -> list[int]:
    """The seeds to export; raises ``ExportError`` for anything ``eval run`` would also refuse."""
    if split not in SPLIT_RANGES:
        raise ExportError(f"unknown split {split!r}; use {', '.join(SPLIT_RANGES)}")
    if split == HELDOUT and not final:
        raise ExportError("held-out seeds are for final evaluations only: add --final (never use them to build or "
                          "tune tasks, prompts, agents or graders)")
    if final and split != HELDOUT:
        raise ExportError("--final is only for --split heldout")
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ExportError(f"--seeds must be a positive integer, got {seeds!r}")
    lo, hi = SPLIT_RANGES[split]
    start = lo if first is None else first
    out = list(range(start, start + seeds))
    for s in (out[0], out[-1]):
        try:
            got = split_for_seed(s)
        except ValueError as exc:
            raise ExportError(str(exc)) from None
        if got != split:
            raise ExportError(f"seed {s} is in the {got} split, not {split}")
    return out


def export_harbor(tasks: list[str], seeds: list[int], out_dir: str, *, split: str) -> list[str]:
    """Write one folder per (task, seed) under ``out_dir``; return their paths. Every folder is built and every
    target checked before anything is written. The caller checked the split (``seed_list``)."""
    agent_tag = images_mod.agent_tag()
    grader_tag = images_mod.grader_tag(agent_tag)
    built: list[tuple[str, dict[str, bytes]]] = []
    for task in tasks:
        try:
            mod = registry.load_task(task)
        except (registry.UnknownTaskError, registry.TaskDefinitionError) as exc:
            raise ExportError(str(exc)) from None
        version = getattr(registry.load_grading(task), "GRADER_VERSION", None)
        if not isinstance(version, str) or not version:
            raise ExportError(f"task {task!r} has no GRADER_VERSION")
        for seed in seeds:
            instance = mod.generate(seed)
            if instance.split != split or instance.seed != seed or instance.task != task:
                raise ExportError(f"generate({seed}) gave {instance.task}/{instance.seed}/{instance.split}")
            files = folder_files(instance, prompt=mod.prompt(instance),
                                 oracle_commands=mod.oracle(instance).commands, grader_version=version,
                                 agent_tag=agent_tag, grader_tag=grader_tag)
            built.append((os.path.join(out_dir, harbor_name(task, seed)), files))
    for path, _ in built:  # refuse before writing anything
        if os.path.lexists(path) and (not os.path.isdir(path) or os.listdir(path)):
            raise ExportError(f"refusing to overwrite {path}: it exists and is not empty")
    for path, files in built:
        write_folder(path, files)
    return [p for p, _ in built]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m statebench.export harbor", description=__doc__.split("\n\n")[0])
    p.add_argument("--task", required=True, help="task name, or 'all' for every registered task")
    p.add_argument("--split", default="dev", choices=tuple(SPLIT_RANGES))
    p.add_argument("--first", type=int, default=None, help="first seed (default: the split's first)")
    p.add_argument("--seeds", type=int, required=True, help="number of consecutive seeds")
    p.add_argument("--out", required=True, help="folder to write the task folders into")
    p.add_argument("--final", action="store_true", help="allow held-out seeds (final evaluations only)")
    args = p.parse_args(argv)
    try:
        seeds = seed_list(args.split, args.first, args.seeds, args.final)
        names = task_names() if args.task == "all" else [args.task]
        paths = export_harbor(names, seeds, args.out, split=args.split)
    except ExportError as exc:
        sys.stderr.write(f"export harbor: error: {exc}\n")
        return 2
    for path in paths:
        print(path)
    print(f"wrote {len(paths)} Harbor task folder(s) under {args.out} (Harbor {HARBOR_VERSION}, schema "
          f"{HARBOR_SCHEMA_VERSION})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
