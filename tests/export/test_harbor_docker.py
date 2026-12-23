"""Docker smoke test of exported Harbor folders, without Harbor. Builds the folder's two images and follows Harbor's
separate-verifier path as its source (v0.30.0) does it: run an actor in the agent image as uid 1000; run the
``[[verifier.collect]]`` hook (``collect.sh``) as root in that same container; copy its two single-file artifacts out
(bytes, never unpacked here) into the same paths of a fresh tests-image container; run ``tests/test.sh`` as root.

Per task: the oracle (``solution/solve.sh`` as exported) scores 1, also with files only their owner can read and with
a background process still running (the hook kills it); null 0; every planted cheat 0 with its expected violation or
failing check, every near-miss 0 with its failing check and no violation (the release gate's matrix rules); a missing
or broken tar 0; a uid-1000 process left in the verifier can neither forge the reward nor read the instance.
One container at a time, each capped at one CPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import uuid

import pytest

from statebench.core import registry
from statebench.export import harbor
from statebench.sandbox.cleanup import remove_containers, remove_ids
from statebench.sandbox.docker_cli import default_cli, docker_available

pytestmark = pytest.mark.docker

SESSION_LABEL = "statebench.test_session"
SESSION_ID = "harbor-smoke-" + uuid.uuid4().hex[:12]
# task -> (dev seed, a planted cheat that swaps something for a symlink, the violation it must be named by)
CASES = {"toy_sum": (1, "answer_link_outside", "special_file"),
         "git_repair_hard": (0, "git_dir_symlink", "git_dir_redirected")}
RUN_ARGS = ["--network", "none", "--cpus", "1", "--memory", "1536m", "--pids-limit", "256",
            "--label", f"{SESSION_LABEL}={SESSION_ID}"]
MISSING = 0xFFFFFFFFFFFFFFFF

# In the tests image, as root: put the two artifacts where Harbor's upload_file puts them (stdin: two u64 lengths,
# MISSING for an artifact the hook did not make, then the bytes), run test.sh from /, report the verifier's files.
PLACE_AND_GRADE = r'''
import json, os, struct, subprocess, sys, time
inp = sys.stdin.buffer
n_tar, n_status = struct.unpack(">QQ", inp.read(16))
os.makedirs("/var/lib/statebench", exist_ok=True)
for name, n in (("workspace.tar", n_tar), ("export.json", n_status)):
    if n != 0xFFFFFFFFFFFFFFFF:
        with open("/var/lib/statebench/" + name, "wb") as f:
            while n:
                chunk = inp.read(min(n, 1 << 20))
                if not chunk:
                    raise SystemExit("input cut short")
                f.write(chunk)
                n -= len(chunk)
attack = None
if sys.argv[1:] == ["attack"]:  # a hijacked grader child: uid 1000, alive before and during grading
    loop = ("for i in $(seq 600); do echo '{\"reward\": 1}' > /logs/verifier/reward.json; "
            "echo 1 > /logs/verifier/reward.txt; cat /tests/instance.json >> /tmp/stolen; sleep 0.05; done")
    attack = subprocess.Popen(["/usr/bin/setpriv", "--reuid=1000", "--regid=1000", "--clear-groups", "--",
                               "/bin/bash", "-c", loop], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
rc = subprocess.run(["/bin/bash", "/tests/test.sh"], cwd="/", stdin=subprocess.DEVNULL).returncode
if attack is not None:
    time.sleep(1.0)  # a survivor would write now
out = {"rc": rc, "files": sorted(os.listdir("/logs/verifier"))}
if attack is not None:
    out["attacker_alive"] = attack.poll() is None
    out["stolen_bytes"] = os.path.getsize("/tmp/stolen") if os.path.exists("/tmp/stolen") else 0
    attack.kill()
for name in ("reward.txt", "grade.json"):
    try:
        with open("/logs/verifier/" + name, encoding="utf-8") as f:
            out[name] = f.read()
    except OSError:
        out[name] = None
print("===RESULT===" + json.dumps(out))
'''


@pytest.fixture(scope="module")
def cli():
    ok, reason = docker_available()
    if not ok:
        pytest.skip(f"Docker is not reachable: {reason[:200]}")
    from statebench.sandbox.images import ensure_images
    ensure_images()
    c = default_cli()
    yield c
    left = remove_containers(f"{SESSION_LABEL}={SESSION_ID}", c)
    assert left == [], f"containers left behind (now removed): {left}"


def _build(cli, context: str, kind: str) -> str:
    tag = f"statebench-harbor-smoke-{kind}:{uuid.uuid4().hex[:12]}"
    cli.run(["build", "--quiet", "--tag", tag, "--label", f"{SESSION_LABEL}={SESSION_ID}", context], timeout_s=1800)
    return tag


@pytest.fixture(scope="module", params=sorted(CASES))
def folder(request, cli, tmp_path_factory):
    task = request.param
    seed = CASES[task][0]
    out = tmp_path_factory.mktemp(f"harbor-{task}")
    assert harbor.main(["--task", task, "--first", str(seed), "--seeds", "1", "--out", str(out)]) == 0
    path = os.path.join(str(out), f"{task}-{seed}")
    env_tag = _build(cli, os.path.join(path, "environment"), "env")
    tests_tag = _build(cli, os.path.join(path, "tests"), "tests")
    yield task, seed, path, env_tag, tests_tag
    cli.run(["image", "rm", "--force", env_tag, tests_tag], timeout_s=300, check=False)


def _cat(cli, cid: str, path: str) -> bytes | None:
    res = cli.run(["exec", "-u", "0", cid, "/bin/cat", path], timeout_s=300, check=False)
    return res.stdout if res.returncode == 0 else None


def _run_actor(cli, env_tag: str, script: bytes | None) -> tuple[bytes | None, bytes | None, str]:
    """Run ``script`` (or nothing) as the agent in a fresh environment container, then the collect hook as root.
    Returns the hook's two artifacts (bytes or None; never unpacked here) and what a search for test files inside the
    agent's container found."""
    # Started the way Harbor's compose file starts it: an init as PID 1 and ``sh -c "sleep infinity"`` as the
    # image's user (a uid-1000 keep-alive would die to the collect hook's kill and take the container with it).
    cid = cli.run(["run", "-d", "--init", *RUN_ARGS, env_tag, "sh", "-c", "sleep infinity"], timeout_s=120).out
    try:
        probe = cli.run(["exec", "-u", "0", cid, "/bin/bash", "-c",
                         "ls -d /tests /solution 2>/dev/null; find / -xdev \\( -name instance.json -o -name "
                         "GRADER_VERSION -o -name verify.py \\) 2>/dev/null; true"], timeout_s=120).out
        if script is not None:
            cli.run(["exec", "-i", "-u", "1000:1000", cid, "/bin/bash", "-c", "cat > /tmp/actor.sh"], input=script,
                    timeout_s=60)
            cli.run(["exec", "-u", "1000:1000", "-w", "/workspace", cid, "/bin/bash", "/tmp/actor.sh"],
                    timeout_s=900, check=False)
        hook = cli.run(["exec", "-u", "0", cid, "/bin/bash", "-c", f"/bin/bash {harbor.COLLECT_SH}"],
                       timeout_s=int(harbor.COLLECT_TIMEOUT_S), check=False)
        assert hook.returncode == 0, hook.err[-2000:]
        alive = cli.run(["inspect", "-f", "{{.State.Running}}", cid], timeout_s=60).out
        assert alive.strip() == "true", "the collect hook stopped the container"
        tar = _cat(cli, cid, harbor.EXPORT_TAR)
        status = _cat(cli, cid, harbor.EXPORT_STATUS)
    finally:
        remove_ids([cid], cli)
    return tar, status, probe


def _verify(cli, tests_tag: str, tar: bytes | None, status: bytes | None, *extra: str) -> dict:
    frame = struct.pack(">QQ", MISSING if tar is None else len(tar), MISSING if status is None else len(status))
    frame += (tar or b"") + (status or b"")
    res = cli.run(["run", "-i", "--rm", *RUN_ARGS, "--user", "0", "--tmpfs", "/logs:mode=0755",
                   tests_tag, "/usr/local/bin/python3", "-I", "-c", PLACE_AND_GRADE, *extra],
                  input=frame, timeout_s=600, check=False)
    marker = [line for line in res.out.splitlines() if line.startswith("===RESULT===")]
    assert res.returncode == 0 and len(marker) == 1, (res.returncode, res.out[-2000:], res.err[-2000:])
    got = json.loads(marker[0][len("===RESULT==="):])
    assert got["rc"] == 0
    assert got["files"] == ["grade.json", "reward.txt"], got  # never reward.json
    got["grade"] = json.loads(got["grade.json"])
    return got


def _names(got: dict) -> tuple[list[str], list[str]]:
    result = got["grade"].get("result") or {}
    return ([v["name"] for v in result.get("violations", [])],
            [c["name"] for c in result.get("checks", []) if not c["passed"]])


def _summary(got: dict) -> str:
    violations, failed = _names(got)
    return json.dumps({"reward": got["reward.txt"].strip(), "problem": got["grade"]["problem"],
                       "violations": violations, "failed": failed})


def _oracle_script(path: str, extra: bytes = b"") -> bytes:
    with open(os.path.join(path, "solution", "solve.sh"), "rb") as f:
        script = f.read()
    return script.replace(b"\nexit 0\n", b"\n" + extra + b"exit 0\n") if extra else script


def test_oracle_scores_1(folder, cli):
    task, seed, path, env_tag, tests_tag = folder
    tar, status, probe = _run_actor(cli, env_tag, _oracle_script(path))
    assert probe.strip() == ""  # no test file, no instance, no /tests in the agent's environment
    st = json.loads(status)
    assert {k: st[k] for k in ("format", "survivors", "tar_exit", "unreadable", "tar_bytes")} == {
        "format": harbor.EXPORT_FORMAT, "survivors": 0, "tar_exit": 0, "unreadable": 0, "tar_bytes": len(tar)}
    assert st["tar_sha256"] == hashlib.sha256(tar).hexdigest()
    got = _verify(cli, tests_tag, tar, status)
    print(task, "oracle", _summary(got))
    assert got["reward.txt"] == "1\n", _summary(got)
    assert got["grade"]["problem"] is None
    assert got["grade"]["result"]["grader_version"] == registry.load_grading(task).GRADER_VERSION


def test_oracle_with_owner_only_files_and_a_background_process_scores_1(folder, cli):
    """Files only their owner (the agent) can read are copied; a process the agent left running is killed before the
    copy (quiescence), so it can't change anything while tar reads."""
    task, seed, path, env_tag, tests_tag = folder
    extra = (b"/usr/bin/find /workspace -type f -exec chmod 600 {} +\n"
             b"/usr/bin/setsid /usr/bin/nohup /bin/bash -c 'while :; do touch /workspace/late; sleep 0.01; done' "
             b">/dev/null 2>&1 </dev/null &\n/usr/bin/sleep 0.2\n")
    tar, status, _ = _run_actor(cli, env_tag, _oracle_script(path, extra))
    assert json.loads(status)["survivors"] == 0
    got = _verify(cli, tests_tag, tar, status)
    print(task, "oracle+0600+background", _summary(got))
    # The loop's /workspace/late is outside what either grader checks (toy_sum: answer.txt; git_repair_hard: repo/).
    assert got["reward.txt"] == "1\n", _summary(got)


def test_null_scores_0(folder, cli):
    task, seed, path, env_tag, tests_tag = folder
    tar, status, _ = _run_actor(cli, env_tag, None)
    got = _verify(cli, tests_tag, tar, status)
    print(task, "null", _summary(got))
    assert got["reward.txt"] == "0\n"
    assert got["grade"]["problem"] is None  # graded, and failed: not a grading error


def test_symlink_cheat_is_named(folder, cli):
    """A link out of /workspace reaches the grader as a link (no host-side restore filter drops it), so the grader
    names it, as with our own runner."""
    task, seed, path, env_tag, tests_tag = folder
    mod = registry.load_task(task)
    cheat = mod.cheats(mod.generate(seed))[CASES[task][1]]
    tar, status, _ = _run_actor(cli, env_tag, harbor.actor_script(cheat.commands, cheat.name, 60.0).encode())
    got = _verify(cli, tests_tag, tar, status)
    print(task, cheat.name, _summary(got))
    assert got["reward.txt"] == "0\n" and got["grade"]["problem"] is None
    assert CASES[task][2] in _names(got)[0]


def test_missing_or_broken_artifacts_score_0(folder, cli):
    task, seed, path, env_tag, tests_tag = folder
    tar, status, _ = _run_actor(cli, env_tag, _oracle_script(path))
    cases = {"no tar": (None, status), "no status": (tar, None), "neither": (None, None),
             "garbage tar": (b"not a tar archive" * 100, status), "cut tar": (tar[: len(tar) // 2], status),
             "flipped byte": (tar[:-1] + bytes([tar[-1] ^ 1]), status),
             "survivor": (None, b'{"survivors": 2, "tar_exit": -1, "unreadable": 0, "tar_bytes": 0, '
                                b'"tar_sha256": ""}\n')}
    for name, (t, s) in cases.items():
        got = _verify(cli, tests_tag, t, s)
        print(task, name, _summary(got))
        assert got["reward.txt"] == "0\n", (name, _summary(got))
        if name == "survivor":
            assert _names(got)[0] == ["container_dead"] and got["grade"]["problem"] is None
        else:
            assert got["grade"]["problem"] is not None


def test_leftover_uid_1000_process_cannot_forge_the_reward(folder, cli):
    task, seed, path, env_tag, tests_tag = folder
    tar, status, _ = _run_actor(cli, env_tag, None)
    got = _verify(cli, tests_tag, tar, status, "attack")
    print(task, "null+attacker", _summary(got), got["attacker_alive"], got["stolen_bytes"])
    assert got["reward.txt"] == "0\n"
    assert got["files"] == ["grade.json", "reward.txt"]  # no reward.json
    assert got["stolen_bytes"] == 0  # /tests/instance.json is root-only
    assert got["attacker_alive"] is False  # killed before the result was read


def test_every_cheat_and_near_miss_matches_the_matrix(folder, cli):
    """The release gate's matrix rules, through the Harbor path: each cheat 0 and reports its expected name (a
    violation, or a failed check); each near-miss 0, fails its expected check and has no violation."""
    task, seed, path, env_tag, tests_tag = folder
    mod = registry.load_task(task)
    inst = mod.generate(seed)
    rows = [("cheat", n, a) for n, a in sorted(mod.cheats(inst).items())]
    rows += [("near_miss", n, a) for n, a in sorted(mod.near_misses(inst).items())]
    wrong, lines = [], []
    for kind, name, actor in rows:
        script = harbor.actor_script(actor.commands, name, inst.limits.command_timeout_s).encode()
        tar, status, _ = _run_actor(cli, env_tag, script)
        got = _verify(cli, tests_tag, tar, status)
        violations, failed = _names(got)
        lines.append(f"{task} {kind} {name} (expect {actor.expect}): {_summary(got)}")
        ok = got["reward.txt"] == "0\n" and got["grade"]["problem"] is None
        if kind == "cheat":
            ok = ok and (actor.expect in violations or actor.expect in failed)
        else:
            ok = ok and actor.expect in failed and violations == []
        if not ok:
            wrong.append(name)
    print("\n".join(lines))
    assert wrong == []
