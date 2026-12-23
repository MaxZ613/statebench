"""Env logic without Docker: a fake runner, a fake grader and a fake clock (the Docker path is test_env_docker.py)."""

import json
from dataclasses import replace

import pytest

from statebench.core.types import Check, CommandResult, GradeResult, Limits
from statebench.env import (END_CONTAINER_DEAD, END_CPU_BUDGET, END_MAX_STEPS, END_STOPPED, END_SUBMIT,
                            END_WALL_CLOCK, Env, EnvError, EpisodeOver, Observation)
from statebench.runners.docker import ContainerDead
from statebench.runners.local import RunnerError


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class FakeRunner:
    """Records commands; each takes ``cost`` seconds of the fake clock."""

    def __init__(self, instance, clock, cost=1.0, results=None):
        self.instance = instance
        self.clock = clock
        self.cost = cost
        self.results = list(results or [])
        self.commands = []
        self.timeouts = []
        self.closed = 0
        self.dead = False
        self.image_ids = {"agent": "sha256:a", "grader": "sha256:g"}

    def run(self, command, timeout_s=None):
        if "\x00" in command:
            raise ValueError("NUL")
        self.commands.append(command)
        self.timeouts.append(timeout_s)
        self.clock.t += min(self.cost, timeout_s)
        if self.results:
            r = self.results.pop(0)
            if isinstance(r, BaseException):
                raise r
            return r
        if self.cost >= timeout_s:
            return CommandResult(124, "", "", timed_out=True)
        return CommandResult(0, f"ran {command}\n", "")

    def close(self):
        self.closed += 1


def make_env(limits=None, cost=1.0, results=None, grader=None):
    clock = Clock()
    runners = []

    def factory(instance):
        r = FakeRunner(instance, clock, cost, results)
        runners.append(r)
        return r

    calls = []

    def default_grader(runner, instance):
        calls.append(runner)
        runner.close()
        return GradeResult.finalize([Check("answer_correct", True, "")], [], grader_version="t-1",
                                    task=instance.task, seed=instance.seed)

    env = Env("toy_sum", runner_factory=factory, grader=grader or default_grader, clock=clock)
    if limits is not None:
        real = env.task

        class Wrapped:
            def generate(self, seed):
                return replace(real.generate(seed), limits=limits)

            def prompt(self, inst):
                return real.prompt(inst)

        env.task = Wrapped()
    return env, runners, calls, clock


def test_reset_gives_the_prompt_and_a_bash_step_gives_an_observation():
    env, runners, _, _ = make_env()
    obs = env.reset(3)
    assert obs.kind == "prompt" and "answer.txt" in obs.text
    obs, done, info = env.step({"tool": "bash", "command": "ls"})
    assert obs == Observation("bash", exit_code=0, stdout="ran ls\n", stderr="")
    assert not done and info["steps"] == 1 and "end" not in info
    assert runners[0].timeouts == [60.0]  # the instance's command_timeout_s


def test_max_steps_ends_the_episode_and_a_later_step_is_an_error():
    env, runners, _, _ = make_env(Limits(command_timeout_s=10, max_steps=2, wall_clock_s=1000))
    env.reset(1)
    assert env.step({"tool": "bash", "command": "a"})[1] is False
    obs, done, info = env.step({"tool": "bash", "command": "b"})
    assert done and info["end"] == END_MAX_STEPS and env.done
    with pytest.raises(EpisodeOver):
        env.step({"tool": "bash", "command": "c"})
    assert runners[0].commands == ["a", "b"]


def test_wall_clock_clips_the_timeout_and_ends_the_episode():
    env, runners, _, clock = make_env(Limits(command_timeout_s=10, max_steps=50, wall_clock_s=12), cost=7)
    env.reset(1)
    _, done, _ = env.step({"tool": "bash", "command": "a"})  # 7 s used, 5 left
    assert not done
    obs, done, info = env.step({"tool": "bash", "command": "b"})
    assert runners[0].timeouts == [10, 5]
    assert obs.timed_out and done and info["end"] == END_WALL_CLOCK


def test_a_step_after_the_time_ran_out_runs_nothing():
    env, runners, _, clock = make_env(Limits(command_timeout_s=10, max_steps=50, wall_clock_s=5))
    env.reset(1)
    clock.t += 6  # the agent thought for 6 s
    obs, done, info = env.step({"tool": "bash", "command": "a"})
    assert done and info["end"] == END_WALL_CLOCK and runners[0].commands == []
    assert obs.exit_code is None and "wall-clock" in obs.stderr
    traj = env.trajectory()
    assert [s["action"]["command"] for s in traj["steps"]] == ["a"] and traj["elapsed_s"] == 6.0
    clock.t += 50
    env.close()
    assert env.trajectory()["elapsed_s"] == 6.0  # frozen at the end, and readable after close()


def test_submit_ends_the_episode():
    env, _, _, _ = make_env()
    env.reset(1)
    obs, done, info = env.step({"tool": "submit"})
    assert obs.kind == "submit" and done and info["end"] == END_SUBMIT
    with pytest.raises(EpisodeOver):
        env.step({"tool": "submit"})


@pytest.mark.parametrize("action", ["ls", {"tool": "python"}, {"tool": "bash"}, {"tool": "bash", "command": 3},
                                    {"tool": "bash", "command": "ls", "x": 1}, {"tool": "submit", "x": 1}])
def test_malformed_actions_raise_and_change_nothing(action):
    env, runners, _, _ = make_env()
    env.reset(1)
    with pytest.raises(ValueError):
        env.step(action)
    assert runners[0].commands == [] and not env.done and env.trajectory()["steps"] == []


def test_a_command_the_sandbox_rejects_is_an_observation_and_a_step():
    env, runners, _, _ = make_env()
    env.reset(1)
    obs, done, info = env.step({"tool": "bash", "command": "a\x00b"})
    assert obs.exit_code == 126 and "rejected" in obs.stderr and info["steps"] == 1 and not done


def test_a_dead_container_ends_the_episode():
    env, runners, _, _ = make_env(results=[ContainerDead("gone")])
    env.reset(1)
    runners[0].dead = True
    obs, done, info = env.step({"tool": "bash", "command": "a"})
    assert done and info["end"] == END_CONTAINER_DEAD and obs.exit_code is None


def test_grade_ends_a_running_episode_runs_once_and_caches():
    env, runners, calls, _ = make_env()
    env.reset(1)
    env.step({"tool": "bash", "command": "a"})
    first = env.grade()
    assert env.done and env.trajectory()["end"] == END_STOPPED
    assert env.grade() is first and len(calls) == 1 and runners[0].closed >= 1
    with pytest.raises(EpisodeOver):
        env.step({"tool": "bash", "command": "b"})


def test_a_grading_error_is_raised_again_not_retried():
    seen = []

    def broken(runner, instance):
        seen.append(1)
        raise RuntimeError("grader down")

    env, runners, _, _ = make_env(grader=broken)
    env.reset(1)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="grader down"):
            env.grade()
    assert seen == [1] and runners[0].closed >= 1


def test_the_cached_grade_survives_close_and_a_missing_grade_does_not():
    env, _, calls, _ = make_env()
    env.reset(1)
    first = env.grade()
    env.close()
    assert env.grade() is first and len(calls) == 1
    env2, _, _, _ = make_env()
    env2.reset(1)
    env2.close()
    with pytest.raises(EnvError):
        env2.grade()


def test_ctrl_c_during_grading_is_not_cached_as_the_grade():
    def interrupted(runner, instance):
        runner.close()
        raise KeyboardInterrupt

    env, runners, _, _ = make_env(grader=interrupted)
    env.reset(1)
    with pytest.raises(KeyboardInterrupt):
        env.grade()
    with pytest.raises(EnvError, match="interrupted"):
        env.grade()
    assert runners[0].closed >= 1

def test_close_and_the_context_manager_close_the_runner_even_after_an_exception():
    env, runners, _, _ = make_env()
    with pytest.raises(KeyError):
        with env:
            env.reset(1)
            raise KeyError("boom")
    assert runners[0].closed == 1
    with pytest.raises(EnvError):
        env.reset(2)  # closed for good
    env.close()  # twice is fine
    assert runners[0].closed == 1


def test_reset_again_closes_the_previous_episode():
    env, runners, _, _ = make_env()
    env.reset(1)
    env.reset(2)
    assert runners[0].closed == 1 and runners[1].closed == 0 and env.instance.seed == 2


def test_out_of_order_calls_are_errors():
    env, _, _, _ = make_env()
    with pytest.raises(EnvError):
        env.step({"tool": "submit"})
    with pytest.raises(EnvError):
        env.grade()
    with pytest.raises(ValueError, match="Docker only"):
        Env("toy_sum", runner="local")


def test_trajectory_is_json_safe_and_never_holds_the_params():
    env, _, _, _ = make_env()
    env.reset(4)
    secret = env.instance.params["expected_sum"]
    env.step({"tool": "bash", "command": "ls"})
    env.step({"tool": "submit"})
    env.grade()
    traj = env.trajectory()
    text = json.dumps(traj)
    assert json.loads(text) == traj
    assert str(secret) not in text and "params" not in traj
    assert traj["end"] == END_SUBMIT and traj["image_ids"] == {"agent": "sha256:a", "grader": "sha256:g"}
    assert [s["action"] for s in traj["steps"]] == [{"tool": "bash", "command": "ls"}, {"tool": "submit"}]
    assert traj["grade"]["reward"] == 1.0 and traj["steps"][0]["duration_s"] == 1.0


# -- the CPU budget (s5h-j fix round) ----------------------------------------------------------------------------------
class CpuRunner(FakeRunner):
    """A fake runner whose container uses ``cpu`` CPU seconds per command (the setup used 3)."""

    def __init__(self, instance, clock, cost=1.0, results=None, cpu=2.0):
        super().__init__(instance, clock, cost, results)
        self.cpu_total = 3.0
        self.cpu = cpu

    def run(self, command, timeout_s=None):
        out = super().run(command, timeout_s)
        self.cpu_total += min(self.cpu, timeout_s)
        return out

    def cpu_usage_s(self):
        return self.cpu_total


def make_cpu_env(limits, cpu=2.0, cost=1.0, runner_cls=CpuRunner):
    env, runners, calls, clock = make_env(limits, cost=cost)

    def factory(instance):
        r = runner_cls(instance, clock, cost, None, cpu) if runner_cls is CpuRunner else runner_cls(instance, clock)
        runners.append(r)
        return r

    env._runner_factory = factory
    return env, runners, clock


def test_the_cpu_budget_counts_from_reset_clips_the_timeout_and_ends_the_episode():
    limits = Limits(command_timeout_s=10, max_steps=50, wall_clock_s=1000, cpu_budget_s=5)
    env, runners, clock = make_cpu_env(limits, cpu=2.0)
    env.reset(1)
    _, done, info = env.step({"tool": "bash", "command": "a"})  # setup's 3 s are not charged
    assert not done and info["cpu_s"] == 2.0
    clock.t += 500  # thinking costs no CPU
    _, done, info = env.step({"tool": "bash", "command": "b"})
    assert not done and info["cpu_s"] == 4.0
    _, done, info = env.step({"tool": "bash", "command": "c"})
    assert runners[0].timeouts == [5, 3, 1]  # at most the CPU time left (cpus 1.0)
    assert done and info["end"] == END_CPU_BUDGET and info["cpu_s"] == 5.0


def test_without_a_cpu_budget_nothing_is_read_and_a_runner_without_a_meter_is_refused():
    env, runners, clock = make_cpu_env(Limits(command_timeout_s=10, max_steps=50, wall_clock_s=1000), cpu=50.0)
    env.reset(1)
    _, done, info = env.step({"tool": "bash", "command": "a"})
    assert not done and "cpu_s" not in info and runners[0].timeouts == [10]
    env, runners, clock = make_cpu_env(Limits(command_timeout_s=10, max_steps=50, wall_clock_s=1000, cpu_budget_s=5),
                                       runner_cls=FakeRunner)
    with pytest.raises(EnvError, match="CPU"):
        env.reset(1)
    assert runners[0].closed == 1


def test_limits_take_an_optional_positive_cpu_budget():
    assert Limits().cpu_budget_s is None
    assert Limits.from_dict(Limits(cpu_budget_s=7.5).to_dict()).cpu_budget_s == 7.5
    for bad in (0, -1, True, "5"):
        with pytest.raises(ValueError):
            Limits(cpu_budget_s=bad)


def test_the_cpu_budget_ends_with_less_than_the_floor_left_and_is_in_the_trajectory():
    limits = Limits(command_timeout_s=10, max_steps=50, wall_clock_s=1000, cpu_budget_s=4.3)
    env, runners, clock = make_cpu_env(limits, cpu=2.0)
    env.reset(1)
    assert env.step({"tool": "bash", "command": "a"})[1] is False
    _, done, info = env.step({"tool": "bash", "command": "b"})  # 0.3 s left: under CPU_FLOOR_S
    assert done and info["end"] == END_CPU_BUDGET
    traj = env.trajectory()
    assert [s["cpu_s"] for s in traj["steps"]] == [2.0, 4.0]
    assert traj["cpu_s"] == 4.0 and traj["cpu_unread"] is False
    json.dumps(traj)


class UnreadableCpu(CpuRunner):
    """The CPU usage can be read at reset, then not (as if the agent left no room under the pid cap)."""

    def cpu_usage_s(self):
        if self.commands:
            raise RunnerError("can't read the container's CPU usage (exit 126)")
        return super().cpu_usage_s()


def test_an_unreadable_cpu_usage_ends_the_episode_fail_closed():
    limits = Limits(command_timeout_s=10, max_steps=50, wall_clock_s=1000, cpu_budget_s=100)
    env, runners, clock = make_cpu_env(limits, cpu=1.0)

    def factory(instance):
        r = UnreadableCpu(instance, clock, 1.0, None, 1.0)
        runners.append(r)
        return r

    env._runner_factory = factory
    env.reset(1)
    obs, done, info = env.step({"tool": "bash", "command": "a"})
    assert obs.exit_code == 0 and done and info["end"] == END_CPU_BUDGET
    assert env.trajectory()["cpu_unread"] is True


def test_without_a_cpu_budget_the_trajectory_has_no_cpu_fields():
    env, _, _, _ = make_env()
    env.reset(1)
    env.step({"tool": "bash", "command": "a"})
    traj = env.trajectory()
    assert "cpu_s" not in traj and "cpu_s" not in traj["steps"][0]
