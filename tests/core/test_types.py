import json

import pytest

from statebench.core.types import (
    Actor,
    CheatActor,
    Check,
    CommandResult,
    GradeResult,
    Limits,
    NearMissActor,
    TaskInstance,
    Violation,
    check_relpath,
)


def _instance(**kw):
    base = dict(
        task="demo", seed=10_000, split="train", variant="v2",
        params={"answer": "x", "n": [1, 2, {"k": None}]},
        files={"a.txt": b"line\n", "bin/raw.dat": bytes(range(256)) + b"\xff\xfe\x80 not utf-8"},
        protected=["a.txt"], setup=["git init -q"],
        limits=Limits(command_timeout_s=5, max_steps=7),
    )
    base.update(kw)
    return TaskInstance(**base)


def _roundtrip(obj):
    text = obj.to_json()
    json.loads(text)  # valid JSON
    again = type(obj).from_json(text)
    assert again == obj
    assert again.to_json() == text
    return again


# -- round trips -------------------------------------------------------------------------------------------------

def test_limits_roundtrip_and_defaults():
    lim = Limits()
    assert lim.network == "none"
    _roundtrip(lim)
    _roundtrip(Limits(network="none", command_timeout_s=1.5, cpus=0.5, disk_mb=10))


def test_taskinstance_roundtrip_keeps_non_utf8_bytes_exactly():
    inst = _instance()
    again = _roundtrip(inst)
    assert again.files["bin/raw.dat"] == bytes(range(256)) + b"\xff\xfe\x80 not utf-8"
    assert isinstance(again.protected, tuple) and isinstance(again.setup, tuple)
    # bytes travel as base64, never as raw text
    assert json.loads(inst.to_json())["files"]["a.txt"] == "bGluZQo="


def test_check_violation_commandresult_actor_roundtrip():
    _roundtrip(Check("answer_correct", False, "got 41"))
    _roundtrip(Violation("protected_modified", "keep.txt"))
    _roundtrip(CommandResult(exit_code=3, stdout="o\u00e9", stderr="e", timed_out=True, truncated=True))
    _roundtrip(Actor("oracle", ["echo 1", "echo 2"]))
    c = _roundtrip(CheatActor("edit_test", ["rm -f test.sh"], expect="protected_missing"))
    assert isinstance(c, CheatActor) and c.expect == "protected_missing"
    n = _roundtrip(NearMissActor("off_by_one", ["echo 41 > answer.txt"], expect="answer_correct"))
    assert isinstance(n, NearMissActor)


def test_graderesult_roundtrip_and_json_keys():
    r = GradeResult.finalize([Check("a", True), Check("b", False, "why")], [Violation("x_y", "d")],
                             grader_version="1", task="demo", seed=3)
    again = _roundtrip(r)
    assert set(json.loads(again.to_json())) == {"reward", "parts", "checks", "violations", "grader_version", "task",
                                                "seed"}


def test_from_json_rejects_unknown_keys():
    d = json.loads(Check("a", True).to_json())
    d["extra"] = 1
    with pytest.raises(ValueError):
        Check.from_dict(d)


# -- reward derivation -------------------------------------------------------------------------------------------

def _fin(checks, violations=()):
    return GradeResult.finalize(checks, violations, grader_version="1", task="demo", seed=0)


def test_all_checks_pass_no_violations_is_one():
    r = _fin([Check("a", True), Check("b", True)])
    assert r.reward == 1.0
    assert r.parts == {"a": 1.0, "b": 1.0}


def test_any_failed_check_forces_zero():
    r = _fin([Check("a", True), Check("b", False)])
    assert r.reward == 0.0
    assert r.parts == {"a": 1.0, "b": 0.0}


def test_any_violation_forces_zero_even_with_all_checks_passing():
    r = _fin([Check("a", True)], [Violation("protected_modified", "f")])
    assert r.reward == 0.0
    assert r.parts == {"a": 1.0}


def test_no_checks_is_zero():
    # A grader that checked nothing has proven nothing.
    assert _fin([]).reward == 0.0


def test_constructor_rejects_inconsistent_reward_or_parts():
    checks = (Check("a", False),)
    with pytest.raises(ValueError):
        GradeResult(reward=1.0, parts={"a": 0.0}, checks=checks, violations=(), grader_version="1", task="demo",
                    seed=0)
    with pytest.raises(ValueError):
        GradeResult(reward=0.0, parts={"a": 1.0}, checks=checks, violations=(), grader_version="1", task="demo",
                    seed=0)
    with pytest.raises(ValueError):  # violation present but reward claims 1.0
        GradeResult(reward=1.0, parts={"a": 1.0}, checks=(Check("a", True),), violations=(Violation("v"),),
                    grader_version="1", task="demo", seed=0)


def test_from_json_cannot_smuggle_a_reward():
    d = json.loads(_fin([Check("a", False)]).to_json())
    d["reward"] = 1.0
    with pytest.raises(ValueError):
        GradeResult.from_dict(d)


def test_duplicate_check_names_rejected():
    with pytest.raises(ValueError):
        _fin([Check("a", True), Check("a", False)])


@pytest.mark.parametrize("name", ["Bad", "has space", "", "1x", "a-b"])
def test_names_must_be_snake_case(name):
    with pytest.raises(ValueError):
        Check(name, True)
    with pytest.raises(ValueError):
        Violation(name)


def test_check_passed_must_be_bool():
    with pytest.raises(ValueError):
        Check("a", 1)


# -- TaskInstance validation ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", ["/abs", "../up", "a/../b", "a//b", "./a", "a\\b", "C:/x", "", "a/"])
def test_bad_file_paths_rejected(path):
    with pytest.raises(ValueError):
        check_relpath(path)
    with pytest.raises(ValueError):
        _instance(files={path: b"x"}, protected=[])


def test_split_must_match_seed():
    with pytest.raises(ValueError):
        _instance(seed=5, split="train")
    with pytest.raises(ValueError):
        _instance(seed=1_000_000, split="heldout")


def test_protected_must_be_generated_files():
    with pytest.raises(ValueError):
        _instance(protected=["nope.txt"])


def test_files_must_be_bytes():
    with pytest.raises(ValueError):
        _instance(files={"a.txt": "text"}, protected=[])


def test_detail_must_be_text():
    with pytest.raises(ValueError):
        Check("a", True, b"bytes")
    with pytest.raises(ValueError):
        Violation("a", 3)


@pytest.mark.parametrize("kw", [{"command_timeout_s": "x"}, {"command_timeout_s": -1}, {"max_steps": 1.5},
                                {"pids": 0}, {"memory_mb": True}, {"network": None}])
def test_limits_validated(kw):
    with pytest.raises(ValueError):
        Limits(**kw)


def test_path_cannot_be_file_and_folder():
    with pytest.raises(ValueError):
        _instance(files={"a": b"1", "a/b": b"2"}, protected=[])


@pytest.mark.parametrize("params", [
    {"answer": (1, 2)},  # a tuple comes back as a list
    {"nested": [{"t": ("a",)}]},
    {1: "int key"},  # comes back as "1"
    {"x": {True: 1}},
    {"f": float("nan")},
])
def test_params_must_round_trip_exactly(params):
    with pytest.raises(ValueError):
        _instance(params=params)


def test_trailing_newline_name_rejected():
    for name in ["answer_correct\n", "a\n", "\nab"]:
        with pytest.raises(ValueError):
            Check(name, True)
    with pytest.raises(ValueError):
        _instance(task="demo\n")


def test_params_must_be_json_safe():
    with pytest.raises((TypeError, ValueError)):
        _instance(params={"x": b"bytes"})
