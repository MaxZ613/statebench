"""Env end to end on Docker: real containers, real grading in a grader container."""

import json
from dataclasses import replace

import pytest

from statebench.core.types import Limits
from statebench.env import END_CPU_BUDGET, END_MAX_STEPS, END_STOPPED, END_SUBMIT, END_WALL_CLOCK, Env, EpisodeOver
from statebench.gate.in_container import container_haystacks
from statebench.gate.runner import find_leaks
from statebench.sandbox import RUN_LABEL
from statebench.sandbox.cleanup import list_containers
from statebench.tasks.toy_sum import task as toy

pytestmark = pytest.mark.docker


def _containers(run_id):
    return list_containers(f"{RUN_LABEL}={run_id}")


def _with_limits(env, limits):
    real = env.task

    class Wrapped:
        def generate(self, seed):
            return replace(real.generate(seed), limits=limits)

        def prompt(self, inst):
            return real.prompt(inst)

    env.task = Wrapped()


def test_an_oracle_episode_scores_1_and_leaves_nothing_behind(images, run_id, labels):
    with Env("toy_sum", images=images, run_id=run_id, labels=labels) as env:
        obs = env.reset(3)
        assert obs.kind == "prompt" and obs.text == toy.prompt(toy.generate(3))
        assert len(_containers(run_id)) == 1
        for cmd in toy.oracle(env.instance).commands:
            obs, done, info = env.step({"tool": "bash", "command": cmd})
            assert obs.exit_code == 0 and not done
        obs, done, info = env.step({"tool": "submit"})
        assert done and info["end"] == END_SUBMIT
        result = env.grade()
        assert result.reward == 1.0 and env.grade() is result  # runs once, cached
        assert _containers(run_id) == []  # the agent container is removed after the export
        traj = env.trajectory()
        assert json.loads(json.dumps(traj)) == traj
        assert traj["image_ids"] == {"agent": images.agent_id, "grader": images.grader_id}
        assert str(env.instance.params["expected_sum"]) not in json.dumps(traj["steps"])


def test_doing_nothing_scores_0_and_grade_ends_the_episode(images, run_id, labels):
    with Env("toy_sum", images=images, run_id=run_id, labels=labels) as env:
        env.reset(4)
        result = env.grade()
        assert result.reward == 0.0 and env.trajectory()["end"] == END_STOPPED
        with pytest.raises(EpisodeOver):
            env.step({"tool": "bash", "command": "true"})


def test_truncation_timeouts_max_steps(images, run_id, labels):
    with Env("toy_sum", images=images, run_id=run_id, labels=labels, output_cap_bytes=100) as env:
        _with_limits(env, Limits(command_timeout_s=1, max_steps=3, wall_clock_s=120))
        env.reset(1)
        obs, done, _ = env.step({"tool": "bash", "command": "head -c 1000 /dev/zero | tr '\\0' a"})
        assert obs.stdout == "a" * 100 + "\n[truncated 900 bytes]" and obs.truncated and not done
        obs, done, _ = env.step({"tool": "bash", "command": "sleep 5"})
        assert obs.timed_out and obs.exit_code == 124 and not done
        obs, done, info = env.step({"tool": "bash", "command": "true"})
        assert done and info["end"] == END_MAX_STEPS


def test_the_wall_clock_ends_a_long_command(images, run_id, labels):
    with Env("toy_sum", images=images, run_id=run_id, labels=labels) as env:
        _with_limits(env, Limits(command_timeout_s=30, max_steps=10, wall_clock_s=3))
        env.reset(1)
        obs, done, info = env.step({"tool": "bash", "command": "sleep 20"})
        assert obs.timed_out and done and info["end"] == END_WALL_CLOCK
        assert info["elapsed_s"] < 20


def test_the_cpu_budget_charges_busy_processes_in_the_background_not_sleep_and_ends_the_episode(images, run_id,
                                                                                               labels):
    """The container's cgroup CPU time (s5h-j fix round): a sleep costs almost nothing, a busy loop started in the
    background is charged, and the episode ends once the budget is used."""
    with Env("toy_sum", images=images, run_id=run_id, labels=labels) as env:
        _with_limits(env, Limits(command_timeout_s=30, max_steps=10, wall_clock_s=300, cpu_budget_s=6))
        env.reset(1)
        _, done, info = env.step({"tool": "bash", "command": "sleep 3"})
        assert not done and info["cpu_s"] < 0.5
        _, done, info = env.step({"tool": "bash", "command": "( while :; do :; done ) & sleep 3; echo started"})
        assert not done and 2.0 <= info["cpu_s"] <= 4.5  # the background loop ran for about 3 s
        obs, done, info = env.step({"tool": "bash", "command": "while :; do :; done"})
        assert obs.timed_out and done and info["end"] == END_CPU_BUDGET and info["cpu_s"] >= 6
        assert info["elapsed_s"] < 30


def test_the_container_is_removed_after_an_exception_inside_the_with_block(images, run_id, labels):
    with pytest.raises(ZeroDivisionError):
        with Env("toy_sum", images=images, run_id=run_id, labels=labels) as env:
            env.reset(1)
            assert len(_containers(run_id)) == 1
            1 / 0
    assert _containers(run_id) == []


def test_hidden_params_never_enter_the_agent_container(images, run_id, labels):
    with Env("toy_sum", images=images, run_id=run_id, labels=labels) as env:
        env.reset(5)
        runner = env._ep.runner
        haystacks = container_haystacks(runner)
        # The scan really looked: the environment, processes, the data files and every exported folder.
        assert "container env" in haystacks and any(k.startswith("process ") for k in haystacks)
        assert any(k.startswith("workspace file data/") for k in haystacks)
        assert find_leaks(env.instance.params, haystacks) == []
        # Positive control: a value that is in the container's environment (the image's ENV) is found.
        assert "params.x as text in container env" in find_leaks({"x": "GIT_TERMINAL_PROMPT"}, haystacks)


_WHERE_TASK = '''
from statebench.core.types import Limits, TaskInstance
NAME = "where_task"
VARIANTS = ("v",)
HELDOUT_VARIANTS = ()

def generate(seed):
    return TaskInstance(task=NAME, seed=seed, split="dev", variant="v", params={"answer": "HIDDEN-PARAM-7f3a"},
                        files={"hello.txt": b"hi"}, limits=Limits(command_timeout_s=30))

def prompt(instance):
    return "nothing to do"

def oracle(instance):
    return None

def cheats(instance):
    return {}

def near_misses(instance):
    return {}
'''

_WHERE_GRADING = r'''
import json, os
from statebench.core.types import Check, GradeResult
GRADER_VERSION = "where-1"

def grade(snapshot_dir, instance):
    pid1 = open("/proc/1/cmdline", "rb").read().split(b"\0")
    seen = {"pid1_is_agent": b"infinity" in pid1, "pid1_runs_python": any(b"python3" in a for a in pid1),
            "snapshot_dir": os.path.abspath(snapshot_dir), "params": instance.params,
            "fixed_paths": [p for p in ("/workspace/instance.json", "/workspace/ws", "/workspace/hello.txt")
                            if os.path.lexists(p)]}
    return GradeResult.finalize([Check("seen", True, json.dumps(seen))], [], grader_version=GRADER_VERSION,
                                task=instance.task, seed=instance.seed)
'''


def test_env_grade_runs_in_a_grader_container_not_the_agents(tmp_path, images, run_id, labels):
    """B6: the grade comes from a fresh grader container (pid 1 runs the unpacker, not the agent's `sleep
    infinity`), which alone holds the hidden params, under random folder names (B10)."""
    d = tmp_path / "tasks" / "where_task"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("", encoding="utf-8")
    (d / "task.py").write_text(_WHERE_TASK, encoding="utf-8", newline="\n")
    (d / "grading.py").write_text(_WHERE_GRADING, encoding="utf-8", newline="\n")
    with Env("where_task", images=images, run_id=run_id, labels=labels, tasks_dir=str(tmp_path / "tasks")) as env:
        env.reset(1)
        obs = env.step({"tool": "bash", "command": "cat /proc/1/cmdline"})[0]
        assert "infinity" in obs.stdout  # the agent container's pid 1, for contrast
        seen = json.loads(env.grade().checks[0].detail)
    assert seen["pid1_is_agent"] is False and seen["pid1_runs_python"] is True
    assert seen["params"] == {"answer": "HIDDEN-PARAM-7f3a"} and seen["fixed_paths"] == []
    parts = seen["snapshot_dir"].split("/")
    assert parts[:2] == ["", "workspace"] and len(parts[2]) == 16  # /workspace/<random hex>/out
