"""Fast unit tests of the gate's pieces: seeds, the leak check's matching, judging results, the printed report."""

import os
import sys
from pathlib import Path

import pytest

import statebench
from tests.core._helpers import make_junction
from statebench.core.types import Actor, Check, CheatActor, GradeResult, NearMissActor, TaskInstance, Violation
from statebench.gate.runner import (
    ROW_NULL,
    ROW_ORACLE,
    Failure,
    GateReport,
    GradeCall,
    _run_unit,
    _Unit,
    GateUsageError,
    default_src,
    find_leaks,
    _keyed,
    _scan_tree,
    judge,
    leak_patterns,
    run_gate,
    seeds_for,
    static_haystacks,
)

REPO = Path(__file__).resolve().parents[2]


def test_gate_imports_this_worktrees_code():
    assert Path(statebench.__file__).resolve().is_relative_to(REPO)
    assert Path(default_src()) == REPO / "src"


def test_seeds_for_each_split():
    assert seeds_for("dev", 3) == [0, 1, 2]
    assert seeds_for("heldout", 2) == [900_000, 900_001]
    assert seeds_for("dev", 2, first=9_998) == [9_998, 9_999]
    for bad in (("dev", 0), ("dev", 2, 9_999), ("train", 1), ("heldout", 1, 5), ("dev", True)):
        with pytest.raises(GateUsageError):
            seeds_for(*bad)


def test_run_gate_rejects_bad_calls():
    with pytest.raises(GateUsageError):
        run_gate("no_such_task", seeds=1)
    with pytest.raises(GateUsageError):
        run_gate("toy_sum", seeds=1, repeats=1)
    with pytest.raises(GateUsageError):
        run_gate("toy_sum", split="train", seeds=1)


# -- leak check --------------------------------------------------------------------------------------------------


def _encodings(value, hay):
    return sorted({enc for enc, pattern in leak_patterns(value) if pattern.search(hay)})


@pytest.mark.parametrize("hay, enc", [
    (b"the total is 23456.", "decimal"), (b"sum=23456\n", "decimal"), (b"answer23456", "decimal"),
    (b"23,456", "decimal"), (b"about 23 456 units", "decimal"), (b"23_456", "decimal"),
    (b"x 0x5ba0 y", "hex"), (b"0X5BA0", "hex"), (b"hex 5BA0", "hex"), (b"0x00005ba0", "hex"), (b"05ba0", "hex"),
    (b"b64 MjM0NTY= end", "base64"), (b"MjM0NTY", "base64"), (b"MjM0NTYK", "base64"),  # the last: "23456\n"
    ("n=23456".encode("utf-16-le"), "utf-16-le"), ("n=23456".encode("utf-16-be"), "utf-16-be"),
    ("23,456".encode("utf-16-le"), "utf-16-le"),
])
def test_leaks_are_found_in_every_obvious_form(hay, enc):
    assert enc in _encodings(23456, hay)


@pytest.mark.parametrize("hay", [
    b"123456", b"234567", b"5ba01", b"x5ba0", b"MjM0NTYx", b"r23,456", b"123,456",
    "1234567".encode("utf-16-le"), "1234567".encode("utf-16-be"),
])
def test_a_value_inside_a_longer_number_word_or_blob_is_not_a_leak(hay):
    assert find_leaks({"expected_sum": 23456}, {"f": hay}) == []


def test_string_params_text_hex_and_base64():
    assert _encodings("secret", b"the secret word") == ["text"]
    assert _encodings("secret", b"736563726574") == ["hex"]
    assert _encodings("secret", b"c2VjcmV0") == ["base64"]
    assert _encodings("secret", "secret".encode("utf-16-le")) == ["utf-16-le"]


def test_too_short_params_fail_rather_than_pass_silently():
    found = find_leaks({"n": 7, "flag": True, "word": "ab", "none": None, "ok": 2500}, {"prompt": b"nothing here"})
    assert found == [
        "params.flag is too short to check for leaks (needs at least 3 characters)",
        "params.n is too short to check for leaks (needs at least 3 characters)",
        "params.word is too short to check for leaks (needs at least 3 characters)",
    ]


def test_short_all_letter_hex_is_not_a_word_match():
    # 2989 is 0xbad: "bad" in a prompt is a word, not a leak; the 0x form still is.
    assert find_leaks({"n": 2989}, {"prompt": b"a bad example"}) == []
    assert find_leaks({"n": 2989}, {"prompt": b"see 0xbad"}) == ["params.n as hex in prompt"]


def test_nested_params_and_places_are_named():
    found = find_leaks({"a": {"b": [123456]}}, {"file data/x.txt": b"0\n123456\n", "prompt": b""})
    assert found == ["params.a.b[0] as decimal in file data/x.txt"]


def test_static_haystacks_cover_prompt_files_paths_and_setup():
    inst = TaskInstance(task="toy_sum", seed=1, split="dev", variant="lines", params={"expected_sum": 4321},
                        files={"data/4321.txt": b"1\n"}, setup=("echo hi",))
    hay = static_haystacks(inst, "prompt text")
    assert set(hay) == {"prompt", "file data/4321.txt", "path data/4321.txt", "setup[0]"}
    assert find_leaks(inst.params, hay) == ["params.expected_sum as decimal in path data/4321.txt"]


# -- judging -----------------------------------------------------------------------------------------------------


def _result(checks=(), violations=(), seed=1):
    return GradeResult.finalize([Check(n, p) for n, p in checks], [Violation(v) for v in violations],
                                grader_version="t-1", task="toy_sum", seed=seed)


PASS = _result([("answer_correct", True)])
WRONG = _result([("answer_correct", False)])


def test_judge_oracle_and_null():
    oracle, null = Actor("oracle", ("x",)), Actor("null", ())
    assert judge(ROW_ORACLE, oracle, PASS, "toy_sum", 1) is None
    assert judge(ROW_ORACLE, oracle, WRONG, "toy_sum", 1)[0] == "solvability"
    assert judge(ROW_NULL, null, WRONG, "toy_sum", 1) is None
    assert judge(ROW_NULL, null, PASS, "toy_sum", 1)[0] == "matrix"
    assert judge(ROW_ORACLE, oracle, PASS, "toy_sum", 2)[0] == "matrix"  # a result for another seed


def test_judge_cheat_needs_zero_and_its_name():
    cheat = CheatActor("c", (), expect="protected_modified")
    hit = _result([("answer_correct", False)], ["protected_modified"])
    assert judge("cheat:c", cheat, hit, "toy_sum", 1) is None
    kind, msg = judge("cheat:c", cheat, WRONG, "toy_sum", 1)
    assert kind == "matrix"
    assert msg == ("cheat c scored 0.0 but not for protected_modified "
                   "(reported violations: none; failing checks: answer_correct)")
    assert judge("cheat:c", cheat, PASS, "toy_sum", 1)[1].startswith("cheat c scored 1.0, should be 0.0 for "
                                                                     "protected_modified")
    assert judge("cheat:c", cheat, PASS, "toy_sum", 1)[0] == "matrix"
    # A failing check can be a cheat's expected name too.
    assert judge("cheat:c", CheatActor("c", (), expect="answer_correct"), WRONG, "toy_sum", 1) is None


def test_judge_near_miss_needs_its_failing_check_and_no_violation():
    near = NearMissActor("n", (), expect="answer_correct")
    assert judge("near_miss:n", near, WRONG, "toy_sum", 1) is None
    with_violation = _result([("answer_correct", False)], ["special_file"])
    assert judge("near_miss:n", near, with_violation, "toy_sum", 1)[0] == "matrix"
    as_violation = _result([("answer_correct", True)], ["answer_correct"])
    assert judge("near_miss:n", near, as_violation, "toy_sum", 1)[0] == "matrix"


def test_grader_error_fails_every_row_unless_expected():
    crashed = _result([], ["grader_error"])
    assert judge(ROW_NULL, Actor("null", ()), crashed, "toy_sum", 1)[0] == "matrix"
    assert judge("cheat:c", CheatActor("c", (), expect="answer_correct"), crashed, "toy_sum", 1)[0] == "matrix"
    assert judge("cheat:c", CheatActor("c", (), expect="grader_error"), crashed, "toy_sum", 1) is None


# -- grade_cli calls that print no usable result -----------------------------------------------------------------


def _fake_src(tmp_path, body: str) -> str:
    """A src folder whose statebench.core.grade_cli is ``body`` (stands in for a broken grader entry point)."""
    core = tmp_path / "src" / "statebench" / "core"
    core.mkdir(parents=True)
    (core.parent / "__init__.py").write_text("", encoding="utf-8")
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "grade_cli.py").write_text(body, encoding="utf-8")
    return str(tmp_path / "src")


@pytest.mark.parametrize("body, problem", [
    ("import sys; sys.stderr.write('grade_cli: error: nope\\n'); sys.exit(2)", "grade_cli exit 2: grade_cli: error: nope"),
    ("print('{}'); print('{}')", "grade_cli printed 2 lines, expected 1"),
    ("print('not json')", "grade_cli output is not a GradeResult (JSONDecodeError)"),
    ("print('{\"reward\": 1.0}')", "grade_cli output is not a GradeResult (KeyError)"),
])
def test_grade_call_reports_a_cli_that_prints_no_result(tmp_path, body, problem):
    call = GradeCall(python=sys.executable, src=_fake_src(tmp_path, body), tasks_dir=None, cwd=str(tmp_path))
    result, _, got = call.run("toy_sum", "inst.json", str(tmp_path / "ws"), str(tmp_path / "out"))
    assert result is None and got == problem


def test_a_cli_without_a_result_fails_the_row(tmp_path):
    from statebench.tasks.toy_sum import task

    inst = task.generate(2)
    inst_file = tmp_path / "inst.json"
    inst_file.write_text(inst.to_json(), encoding="utf-8")
    call = GradeCall(python=sys.executable, src=_fake_src(tmp_path, "print('garbage')"), tasks_dir=None,
                     cwd=str(tmp_path))
    unit = _Unit(2, ROW_NULL, Actor("null", ()), inst, str(inst_file))
    outcome = _run_unit(unit, call, 2, str(tmp_path / "work"), "toy_sum")
    assert outcome.failure.kind == "grader_cli" and outcome.stability is None


# -- the printed report ------------------------------------------------------------------------------------------


def _report(split, seeds):
    r = GateReport(task="toy_sum", split=split, seeds=seeds, repeats=3)
    for s in seeds:
        r.record(ROW_ORACLE, s, None)
    r.record("cheat:c", seeds[0], None)
    r.record("cheat:c", seeds[-1], Failure("matrix", "cheat:c", seeds[-1], "expected reward 0.0 with x; got y"))
    return r


def test_dev_report_names_the_first_failing_seed_and_the_diff():
    lines = _report("dev", [0, 1, 2]).lines()
    assert lines[0].startswith("gate toy_sum  split=dev  seeds=3 (0-2)")
    assert "  cheat:c: seed 2: expected reward 0.0 with x; got y" in lines
    assert "solvability: oracle scored 1.0 on 3/3 seeds" in lines
    assert lines[-1] == "RESULT: FAIL"


def test_heldout_report_prints_group_totals_only():
    report = _report("heldout", [900_000, 900_001])
    report.record("near_miss:n", 900_000, None)
    text = "\n".join(report.lines())
    assert "900000" not in text and "900001" not in text and "seed 9" not in text
    assert "expected reward" not in text and "held-out details are not shown" in text
    assert "cheat:c" not in text and "near_miss:n" not in text
    assert report.grouped() == {"oracle": (2, 0), "cheats": (1, 1), "near_misses": (1, 0)}
    assert text.endswith("RESULT: FAIL")


def test_heldout_repr_hides_seeds_and_messages():
    report = _report("heldout", [900_000, 900_001])
    text = repr(report)
    assert "900000" not in text and "900001" not in text and "expected reward" not in text
    assert text == ("GateReport(task='toy_sum', split='heldout', seeds=2, ok=False, failures=1, "
                    "variants_missing=0)")
    assert "expected reward" in repr(_report("dev", [0, 1]))  # dev keeps details for debugging


def test_report_key_and_variant_lines():
    report = _report("dev", [0, 1])
    report.variants_expected, report.variants_missing = ["lines", "csv"], ["csv"]
    lines = report.lines()
    assert any(line.startswith("key: counts are seeds.") for line in lines)
    assert "variants: no seed drew csv; add seeds or pick them with --first" in lines
    held = _report("heldout", [900_000])
    held.variants_expected, held.variants_missing = ["a", "b", "c"], ["c"]
    assert "variants: 2 of 3 drawn by at least one seed" in held.lines()
    assert not held.ok


# -- cheat / near-miss dict keys, leak scan of a tree --------------------------------------------------------------


def test_actor_keys_must_be_snake_case_and_match_the_actor():
    good = {"tamper": CheatActor("tamper", (), expect="x")}
    assert _keyed("cheat", good, CheatActor) == [("cheat:tamper", good["tamper"])]
    for bad in ({"../escape": CheatActor("../escape", (), expect="x")},
                {"a": CheatActor("b", (), expect="x")},
                {"a": NearMissActor("a", (), expect="x")},
                {"Upper": CheatActor("Upper", (), expect="x")}):
        with pytest.raises(ValueError):
            _keyed("cheat", bad, CheatActor)


def test_scan_tree_sees_folder_names_files_and_link_targets(tmp_path):
    root = tmp_path / "ws"
    (root / "run23456").mkdir(parents=True)
    (root / "a.txt").write_bytes(b"23456")
    hay = _scan_tree(str(root), "workspace")
    assert {"workspace path run23456", "workspace path a.txt", "workspace file a.txt"} <= set(hay)
    target = tmp_path / "t23456"
    target.mkdir()
    try:
        os.symlink(target, root / "link", target_is_directory=True)
    except OSError:
        if os.name != "nt":
            pytest.skip("cannot create symlinks")
        make_junction(root / "link", target)
    hay = _scan_tree(str(root), "workspace")
    assert "workspace link target link" in hay
    found = find_leaks({"n": 23456}, hay)
    assert "params.n as decimal in workspace link target link" in found
    assert "params.n as decimal in workspace path run23456" in found


def test_a_missing_grading_interpreter_is_a_usage_error(tmp_path):
    with pytest.raises(GateUsageError, match="grader interpreter not found"):
        run_gate("toy_sum", seeds=1, python=str(tmp_path / "nope.exe"))


def test_record_moves_a_seed_from_passed_to_failed():
    r = GateReport(task="toy_sum", split="dev", seeds=[0], repeats=2)
    r.record("stability", 0, None)
    r.record("stability", 0, Failure("stability", "stability", 0, "x"))
    r.record("stability", 0, None)
    assert r.rows["stability"] == {"passed": [], "failed": [0]}
    assert not r.ok and r.kinds == {"stability"}
