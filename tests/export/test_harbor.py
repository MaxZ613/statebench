"""Unit tests for the Harbor task-folder export (``statebench.export.harbor``). No Docker; the Docker smoke test is
``test_harbor_docker.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shlex
import tarfile
import tomllib

import pytest

from statebench.core import registry
from statebench.core.types import Check, GradeResult, Limits, TaskInstance
from statebench.export import __main__ as export_main
from statebench.export import harbor
from statebench.gate.runner import _leaves, find_leaks
from statebench.runners.docker import DROP_TO_AGENT
from statebench.sandbox import grade as grade_mod
from statebench.sandbox import images as images_mod

# One dev seed per task, from the gate's documented dev ranges (seeds the release gate leak-checks).
DEV_SEED = {"toy_sum": 1, "sqlite_etl": 0, "git_repair": 16, "git_repair_hard": 0, "sqlite_etl_hard": 1,
            "git_bisect_hard": 8, "git_bisect_pair": 0, "settings_move": 0}
AGENT_TAG = "statebench-agent:0123456789abcdef"
GRADER_TAG = "statebench-grader:fedcba9876543210"


def _files_for(task: str, seed: int | None = None) -> tuple[TaskInstance, dict[str, bytes]]:
    mod = registry.load_task(task)
    inst = mod.generate(DEV_SEED[task] if seed is None else seed)
    version = registry.load_grading(task).GRADER_VERSION
    files = harbor.folder_files(inst, prompt=mod.prompt(inst), oracle_commands=mod.oracle(inst).commands,
                                grader_version=version, agent_tag=AGENT_TAG, grader_tag=GRADER_TAG)
    return inst, files


@pytest.fixture(scope="module", params=sorted(DEV_SEED))
def exported(request):
    return _files_for(request.param)


def test_every_registered_task_is_covered():
    assert harbor.task_names() == sorted(DEV_SEED)


# -- task.toml -------------------------------------------------------------------------------------------------


def test_task_toml_parses_and_sets_separate_verifier(exported):
    inst, files = exported
    toml = tomllib.loads(files["task.toml"].decode("utf-8"))
    assert toml["schema_version"] == harbor.HARBOR_SCHEMA_VERSION == "1.4"
    assert toml["verifier"]["environment_mode"] == "separate"
    assert toml["verifier"]["user"] == "root"  # test.sh drops to uid 1000 for the grader itself
    for table in (toml["agent"], toml["environment"], toml["verifier"], toml["verifier"]["environment"]):
        assert table["network_mode"] == "no-network"
    lim = inst.limits
    assert toml["environment"]["cpus"] == lim.cpus
    assert toml["environment"]["memory_mb"] == lim.memory_mb
    assert toml["environment"]["storage_mb"] == lim.disk_mb
    assert toml["environment"]["workdir"] == "/workspace"
    assert toml["agent"]["timeout_sec"] == lim.wall_clock_s
    assert toml["verifier"]["timeout_sec"] > harbor.GRADE_TIMEOUT_S
    assert "docker_image" not in toml["environment"] and "docker_image" not in toml["verifier"]["environment"]
    meta = toml["metadata"]
    assert (meta["statebench_task"], meta["statebench_seed"], meta["statebench_split"]) == (inst.task, inst.seed,
                                                                                           "dev")
    assert meta["harbor_version"] == harbor.HARBOR_VERSION == "0.30.0"
    assert meta["statebench_grader_version"] == registry.load_grading(inst.task).GRADER_VERSION
    assert toml["task"]["name"] == f"statebench/{inst.task}-{inst.seed}"
    # The unmappable limits are named, with their values, in the header comment.
    text = files["task.toml"].decode("utf-8")
    for key in harbor.UNMAPPED_LIMITS:
        assert f"#   {key} = {getattr(lim, key)!r}\n" in text


def test_toml_strings_escape_cleanly():
    nasty = 'a "quote" \\ back\nnew\ttab \x01 \x7f é 😀'
    assert tomllib.loads(f"v = {harbor.toml_value(nasty)}\n")["v"] == nasty
    with pytest.raises(harbor.ExportError):
        harbor.toml_value(float("nan"))


def test_network_other_than_none_is_refused():
    inst = TaskInstance(task="toy_sum", seed=1, split="dev", variant="x", params={}, files={},
                        limits=Limits(network="bridge"))
    with pytest.raises(harbor.ExportError, match="network"):
        harbor.render_task_toml(inst, grader_version="v", agent_tag=AGENT_TAG, grader_tag=GRADER_TAG)


# -- hidden values ---------------------------------------------------------------------------------------------


def _hashes(params) -> list[bytes]:
    """Each param leaf's sha256 (hex, of its text form) and the whole params JSON's."""
    out = [hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest().encode()]
    for _, value in _leaves(params):
        out.append(hashlib.sha256(str(value).encode()).hexdigest().encode())
    return out


def _workspace_members(data: bytes) -> dict[str, bytes]:
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            out[f"workspace.tar:{m.name} (name)"] = m.name.encode()
            if m.isfile():
                out[f"workspace.tar:{m.name}"] = tar.extractfile(m).read()
    return out


def test_no_hidden_value_outside_tests(exported):
    inst, files = exported
    outside = {k: v for k, v in files.items() if not k.startswith("tests/")}
    assert set(outside) >= {"instruction.md", "task.toml", "environment/Dockerfile", "solution/solve.sh"}
    haystacks = {**outside, **{"paths": "\n".join(files).encode()}}
    if "environment/workspace.tar" in files:
        haystacks.update(_workspace_members(files["environment/workspace.tar"]))
    assert find_leaks(inst.params, haystacks) == []
    blob = b"\n".join(haystacks.values()).lower()
    for h in _hashes(inst.params):
        assert h not in blob
    assert json.dumps(inst.params, sort_keys=True).encode() not in blob
    # The search is not vacuous: the params are found in the one place they belong.
    assert find_leaks(inst.params, {"instance": files["tests/instance.json"]})
    assert TaskInstance.from_json(files["tests/instance.json"]) == inst


# -- environment/ ----------------------------------------------------------------------------------------------


def test_environment_dockerfile_bakes_files_and_setup(exported):
    inst, files = exported
    lines = files["environment/Dockerfile"].decode("utf-8").splitlines()
    assert f"FROM {AGENT_TAG}" in lines
    assert "USER 1000:1000" in lines and "WORKDIR /workspace" in lines
    # The image ends as root, so Harbor's keep-alive (started as the image's user) survives the collect hook's
    # kill of every uid-1000 process; files and setup are made as the agent before that.
    users = [i for i, line in enumerate(lines) if line.startswith("USER ")]
    assert lines[users[-1]] == "USER root" and lines[users[-2]] == "USER 1000:1000"
    assert all(i < users[-1] for i, line in enumerate(lines) if line.startswith("RUN") or line.startswith("COPY"))
    runs = [json.loads(line[4:]) for line in lines if line.startswith("RUN [")]
    setup = [json.loads(line[len("RUN --network=none "):]) for line in lines if line.startswith("RUN --network=none ")]
    assert [argv[:2] for argv in setup] == [["/bin/bash", "-c"]] * len(setup)
    assert [argv[2] for argv in setup] == list(inst.setup)  # every setup command, exactly, in order, no network
    assert len(runs) + len(setup) == sum(line.startswith("RUN ") for line in lines)
    if inst.files:
        assert ["/usr/bin/tar", "-x", "-p", "-f", "/tmp/statebench-workspace.tar", "-C", "/workspace"] in runs
        members = _workspace_members(files["environment/workspace.tar"])
        assert {k: v for k, v in members.items() if not k.endswith("(name)")} == {
            f"workspace.tar:{p}": b for p, b in inst.files.items()}
    assert all(line.isascii() for line in lines)


def test_workspace_tar_layout():
    data = harbor.workspace_tar({"b/c.txt": b"x\n", "a.txt": b"\x00\xff"})
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        got = {m.name: (m.type, m.mode, m.uid, m.gid, m.mtime) for m in tar.getmembers()}
    assert got == {"b": (tarfile.DIRTYPE, 0o755, 1000, 1000, harbor.FILE_MTIME),
                   "a.txt": (tarfile.REGTYPE, 0o644, 1000, 1000, harbor.FILE_MTIME),
                   "b/c.txt": (tarfile.REGTYPE, 0o644, 1000, 1000, harbor.FILE_MTIME)}


# -- solution/ -------------------------------------------------------------------------------------------------


def test_solve_sh_runs_each_oracle_command_in_its_own_bash(exported):
    inst, files = exported
    script = files["solution/solve.sh"].decode("utf-8")
    commands = registry.load_task(inst.task).oracle(inst).commands
    body = script.split("cd /workspace || exit 1\n", 1)[1]
    tokens = shlex.split(body)
    assert tokens[-2:] == ["exit", "0"]
    got = [tokens[i + 6] for i, t in enumerate(tokens) if t == "/usr/bin/timeout"]
    assert got == list(commands)
    t = f"{inst.limits.command_timeout_s:g}"
    assert all(tokens[i:i + 6] == ["/usr/bin/timeout", "-s", "KILL", t, "/bin/bash", "-c"]
               for i, tok in enumerate(tokens) if tok == "/usr/bin/timeout")


def test_actor_script_quotes_hostile_commands():
    cmds = ["echo 'a b' \"$HOME\" `x` $(y)", "printf '%s\\n' \\\nmulti", "a;b|c&&d"]
    tokens = shlex.split(harbor.actor_script(cmds, "t", 30.0).split("exit 1\n", 1)[1])
    assert [tokens[i + 2] for i, t in enumerate(tokens) if t == "/bin/bash"] == cmds


# -- tests/ ----------------------------------------------------------------------------------------------------


def test_tests_folder(exported):
    inst, files = exported
    version = registry.load_grading(inst.task).GRADER_VERSION
    assert files["tests/GRADER_VERSION"] == (version + "\n").encode()
    assert files["tests/unpack.py"] == grade_mod.UNPACK_SCRIPT.encode()  # our relay, verbatim
    df = files["tests/Dockerfile"].decode("utf-8").splitlines()
    assert f"FROM {GRADER_TAG}" in df
    assert "COPY --chown=root:root test.sh verify.py unpack.py instance.json GRADER_VERSION /tests/" in df
    assert 'RUN ["/usr/bin/chmod", "0600", "/tests/instance.json", "/tests/GRADER_VERSION"]' in df
    assert [line for line in df if line.startswith("USER ")][-1] == "USER root"
    sh = files["tests/test.sh"].decode("utf-8")
    assert sh.startswith("#!/bin/bash\n")
    assert f"/usr/bin/env -i /usr/local/bin/python3 -I /tests/verify.py {inst.task} {inst.seed} 0\n" in sh
    assert '[ "$(/usr/bin/id -u)" != 0 ]' in sh  # refuses to grade unless root
    assert "cd / ||" in sh and "\r" not in sh
    mentions = [line for line in sh.splitlines() if "reward.json" in line]
    assert all(line.startswith(("#", "/usr/bin/rm -rf ", "  /usr/bin/rm -rf ")) for line in mentions)  # never written
    verify = files["tests/verify.py"].decode("utf-8")
    compile(verify, "verify.py", "exec")
    assert repr(list(DROP_TO_AGENT)) in verify and '"/tests/unpack.py"' in verify


def test_heldout_folder_redacts_diagnostics():
    inst = TaskInstance(task="toy_sum", seed=900_000, split="heldout", variant="v", params={"k": 12345}, files={})
    assert "/tests/verify.py toy_sum 900000 1\n" in harbor.render_test_sh(inst)


# -- the collect hook and task.toml's wiring of it --------------------------------------------------------------


def test_collect_hook_is_wired_and_root_owned(exported):
    inst, files = exported
    toml = tomllib.loads(files["task.toml"].decode("utf-8"))
    assert toml["artifacts"] == [harbor.EXPORT_TAR, harbor.EXPORT_STATUS]  # single files: no host-side rewriting
    assert all(os.path.splitext(a)[1] for a in toml["artifacts"])  # a suffix: Harbor's guess is "file"
    assert toml["verifier"]["collect"] == [{"command": f"/bin/bash {harbor.COLLECT_SH}", "service": "main",
                                            "user": "root", "timeout_sec": harbor.COLLECT_TIMEOUT_S}]
    assert toml["agent"]["user"] == 1000
    assert files["environment/collect.sh"] == harbor.COLLECT_SCRIPT.encode()
    lines = files["environment/Dockerfile"].decode("utf-8").splitlines()
    # Installed as root before the switch to the agent: the agent can change neither the hook nor its folder.
    assert lines.index(f"COPY --chown=root:root collect.sh {harbor.COLLECT_SH}") < lines.index("USER 1000:1000")
    assert lines.index('RUN ["/usr/bin/install", "-d", "-o", "root", "-g", "root", "-m", "0755", '
                       f'"{harbor.EXPORT_DIR}"]') < lines.index("USER 1000:1000")


def test_collect_script_kills_first_and_tars_as_the_agent():
    s = harbor.COLLECT_SCRIPT
    assert s.index("kill -KILL -1") < s.index("/usr/bin/tar -c")
    assert ('$DROP /usr/bin/env -i /usr/bin/tar -c --sparse --numeric-owner -f - -C /workspace . '
            '> "$D/workspace.tar.part"') in s
    assert " -h" not in s and "--dereference" not in s  # links archived as entries, never followed
    assert '[ "$clean" -ge 3 ]' in s  # three clean passes in a row, like the runner's sweeper
    assert '"survivors": %d, "tar_exit": -1' in s  # a survivor: no tar, status says so
    assert s.index('/usr/bin/mv "$D/workspace.tar.part"') < s.index("sha256sum") < s.rindex('"$D/export.json"')


# -- verify.py (its pure parts run here; the whole path runs in the Docker smoke test) -----------------------------


@pytest.fixture(scope="module")
def verify():
    ns: dict = {"__name__": "statebench_verify_under_test"}
    exec(compile(harbor.VERIFY_PY, "verify.py", "exec"), ns)
    return ns


def _line(reward=1.0, version="toy_sum-1", task="toy_sum", seed=1, violations=()):
    checks = [Check("answer_correct", reward == 1.0)]
    return GradeResult.finalize(checks, list(violations), grader_version=version, task=task, seed=seed).to_json()


NOTE = '\n[grader-unpack: {"entries": 3, "reasons": {}, "skipped": 0}]\n'
OK_STATUS = {"survivors": 0, "tar_exit": 0, "unreadable": 0}


def _decide(verify, *, rc=0, stdout=None, stderr=NOTE, status=None, version="toy_sum-1", task="toy_sum", seed=1):
    stdout = _line() + "\n" if stdout is None else stdout
    return verify["decide"](rc, stdout, stderr, status or OK_STATUS, version, task, seed)


def test_verify_constants_match_the_host(verify):
    assert verify["V_EXPORT_INCOMPLETE"] == grade_mod.V_EXPORT_INCOMPLETE
    assert verify["V_CONTAINER_DEAD"] == grade_mod.V_CONTAINER_DEAD
    assert verify["UNPACK_NOTE"].pattern == grade_mod._UNPACK_NOTE.pattern
    assert verify["TIMEOUT_S"] == grade_mod.GRADE_TIMEOUT_S


def test_verify_pass(verify):
    result, problem = _decide(verify)
    assert problem is None and result.reward == 1.0 and result.violations == ()


@pytest.mark.parametrize("kw, problem", [
    (dict(rc=1), "grader exit 1"),
    (dict(stdout=""), "grader printed 0 lines, expected 1"),
    (dict(stdout="{}\n{}\n"), "grader printed 2 lines, expected 1"),
    (dict(stdout="not json\n"), "grader output is not a GradeResult"),
    (dict(version="toy_sum-2"), "grader_version_mismatch"),
    (dict(seed=2), "grader result is for another task or seed"),
    (dict(task="sqlite_etl"), "grader result is for another task or seed"),
    (dict(stderr="no note"), "the grader's unpack note is missing"),
    (dict(stderr="[grader-unpack: {\"skipped\": \"x\"}]"), "the grader's unpack note is malformed"),
])
def test_verify_fails_closed(verify, kw, problem):
    result, got = _decide(verify, **kw)
    assert result is None and got.startswith(problem)


@pytest.mark.parametrize("status, stderr, n", [
    ({"survivors": 0, "tar_exit": 2, "unreadable": 3}, NOTE, 3),  # entries the agent's uid could not read
    ({"survivors": 0, "tar_exit": 2, "unreadable": 0}, NOTE, 1),  # tar failed without naming entries
    (OK_STATUS, '[grader-unpack: {"entries": 9, "skipped": 2}]', 2),  # entries the relay refused
])
def test_verify_adds_export_incomplete_like_the_host(verify, status, stderr, n):
    result, problem = _decide(verify, status=status, stderr=stderr)
    assert problem is None and result.reward == 0.0
    assert [(v.name, v.detail) for v in result.violations] == [
        ("export_incomplete", f"{n} workspace entries could not be copied for grading")]


def test_verify_status_file(verify, tmp_path):
    p = tmp_path / "export.json"
    assert verify["read_status"](str(p)) is None  # missing: the hook did not run
    for bad in (b"not json", b"[]", b'{"survivors": 0, "tar_exit": 0}', b'{"survivors": true, "tar_exit": 0, '
                b'"unreadable": 0}'):
        p.write_bytes(bad)
        assert verify["read_status"](str(p)) is None
    p.write_bytes(b'{"survivors": 0, "tar_exit": 0, "unreadable": 0, "tar_bytes": 1}')  # no sha256
    assert verify["read_status"](str(p)) is None
    p.write_bytes(b'{"format": "x", "survivors": 0, "tar_exit": 0, "unreadable": 1, "tar_bytes": 3, '
                  b'"tar_sha256": "%s"}\n' % hashlib.sha256(b"abc").hexdigest().encode())
    status = verify["read_status"](str(p))
    assert status["unreadable"] == 1
    tar = tmp_path / "workspace.tar"
    tar.write_bytes(b"abc")
    assert verify["tar_matches"](status, str(tar))
    for other in (b"ab", b"abd", b"abcd"):  # cut, changed, longer: never graded
        tar.write_bytes(other)
        assert not verify["tar_matches"](status, str(tar))


def _report(verify, tmp_path, result, problem, heldout=False):
    out = tmp_path / "logs"
    out.mkdir(exist_ok=True)
    (out / "reward.txt.tmp").write_text("stale")  # a leftover temp file is replaced, never written through
    reward = verify["report"](result, problem, "grader noise", "toy_sum-1", "toy_sum", heldout, str(out))
    assert sorted(os.listdir(out)) == ["grade.json", "reward.txt"]  # never reward.json
    assert (out / "reward.txt").read_text() == f"{reward}\n"
    return reward, json.loads((out / "grade.json").read_text())


def test_verify_report(verify, tmp_path):
    ok = GradeResult.from_json(_line())
    reward, grade = _report(verify, tmp_path, ok, None)
    assert reward == 1 and grade["problem"] is None and grade["result"]["parts"] == {"answer_correct": 1.0}
    reward, grade = _report(verify, tmp_path, GradeResult.from_json(_line(reward=0.0)), None)
    assert reward == 0
    reward, grade = _report(verify, tmp_path, None, "grader exit 1")
    assert reward == 0 and grade["result"] is None and grade["problem"] == "grader exit 1"
    dead = verify["failure"]("container_dead", "x", "toy_sum-1", "toy_sum", 1)
    reward, grade = _report(verify, tmp_path, dead, None)
    assert reward == 0 and [v["name"] for v in grade["result"]["violations"]] == ["container_dead"]


def test_verify_report_heldout_keeps_the_reward_alone(verify, tmp_path):
    reward, grade = _report(verify, tmp_path, GradeResult.from_json(_line()), None, heldout=True)
    assert grade == {"reward": 1, "task": "toy_sum", "grader_version": "toy_sum-1", "problem": None}
    reward, grade = _report(verify, tmp_path, None, "grader exit 1", heldout=True)
    assert grade == {"reward": 0, "task": "toy_sum", "grader_version": "toy_sum-1", "problem": "grading_failed"}


# -- instruction.md --------------------------------------------------------------------------------------------


def test_instruction_is_what_a_model_agent_sees(exported):
    from statebench.eval.claude_agent import ClaudeAgent

    inst, files = exported
    prompt = registry.load_task(inst.task).prompt(inst)
    agent = ClaudeAgent("m", ledger=object(), client=object())
    agent.start(prompt, inst.limits)
    first = agent.transcript()[0]["content"]
    text = first if isinstance(first, str) else first[0]["text"]
    assert files["instruction.md"].decode("utf-8") == text + "\n"


# -- CLI, splits, determinism ----------------------------------------------------------------------------------


def test_heldout_refused_without_final(tmp_path, capsys):
    out = tmp_path / "out"
    assert harbor.main(["--task", "toy_sum", "--split", "heldout", "--seeds", "1", "--out", str(out)]) == 2
    assert "--final" in capsys.readouterr().err
    assert not out.exists()
    with pytest.raises(harbor.ExportError, match="final"):
        harbor.seed_list("heldout", None, 1, False)
    with pytest.raises(harbor.ExportError, match="only for --split heldout"):
        harbor.seed_list("dev", None, 1, True)
    with pytest.raises(harbor.ExportError, match="split"):  # a dev run that walks into train
        harbor.seed_list("dev", 9_999, 2, False)
    with pytest.raises(harbor.ExportError, match="heldout split"):  # held-out seeds named under another split
        harbor.seed_list("train", 899_999, 2, False)
    assert harbor.seed_list("heldout", None, 2, True) == [900_000, 900_001]  # allowed with --final (not generated)


def test_cli_is_deterministic_and_refuses_overwrite(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        assert harbor.main(["--task", "toy_sum", "--first", "1", "--seeds", "2", "--out", str(out)]) == 0
    capsys.readouterr()

    def tree(root):
        return {os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/"): open(os.path.join(d, f), "rb").read()
                for d, _, fs in os.walk(root) for f in fs}

    ta, tb = tree(a), tree(b)
    assert sorted({k.split("/")[0] for k in ta}) == ["toy_sum-1", "toy_sum-2"]
    assert ta == tb
    inst, files = _files_for("toy_sum", 1)
    assert {k.split("/", 1)[1]: v for k, v in ta.items() if k.startswith("toy_sum-1/")}.keys() == files.keys()
    # The real image tags (content hashes of our Dockerfiles and grader code) are pinned in the folder.
    toml = tomllib.loads(ta["toy_sum-1/task.toml"].decode())
    assert toml["metadata"]["agent_image"] == images_mod.agent_tag()
    assert toml["metadata"]["grader_image"] == images_mod.grader_tag()
    # A second export into the same place is refused and changes nothing.
    assert harbor.main(["--task", "toy_sum", "--first", "1", "--seeds", "2", "--out", str(a)]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert tree(a) == ta


def test_cli_unknown_task(tmp_path, capsys):
    assert harbor.main(["--task", "no_such_task", "--seeds", "1", "--out", str(tmp_path / "o")]) == 2
    assert "unknown task" in capsys.readouterr().err


def test_dispatcher(tmp_path, capsys):
    assert export_main.main(["nope"]) == 2
    assert export_main.main([]) == 2
    assert export_main.main(["--help"]) == 0
    assert "harbor" in capsys.readouterr().out
    assert export_main.main(["harbor", "--task", "toy_sum", "--first", "1", "--seeds", "1",
                             "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "toy_sum-1" / "task.toml").is_file()


def test_dispatcher_sft_slot(capsys):
    """``sft`` is wired to ``statebench.export.sft.main`` (s6-b), imported only when used."""
    assert export_main.SUBCOMMANDS["sft"] == "statebench.export.sft"
    if importlib.util.find_spec("statebench.export.sft") is None:
        pytest.skip("statebench.export.sft (s6-b) is not in this checkout")
    try:
        code = export_main.main(["sft", "--help"])
    except SystemExit as exc:  # argparse's --help
        code = exc.code
    assert code == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_cli_all_tasks(tmp_path, capsys):
    assert harbor.main(["--task", "all", "--first", "8", "--seeds", "1", "--out", str(tmp_path)]) == 0
    assert sorted(os.listdir(tmp_path)) == [f"{t}-8" for t in sorted(DEV_SEED)]


def test_every_limit_is_mapped_or_named_unmapped():
    # A new Limits field must be either exported or listed in the task.toml header (s5h-j added cpu_budget_s).
    import dataclasses
    from statebench.core.types import Limits
    mapped = {"cpus", "memory_mb", "disk_mb", "wall_clock_s", "network"}
    names = {f.name for f in dataclasses.fields(Limits)}
    assert names - mapped == set(harbor.UNMAPPED_LIMITS)
