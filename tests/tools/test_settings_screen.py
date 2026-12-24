"""tools/settings_screen.py on hand-made run folders whose losses are known. Seeds 0-39 only."""

from __future__ import annotations

import importlib.util
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from statebench.tasks.settings_move import grading, task
from tests.env._docker_fixtures import (  # noqa: F401 - fixtures
    _envgate_session_leftover_check,
    docker_state,
    images,
    labels,
)

TOOL = Path(__file__).resolve().parents[2] / "tools" / "settings_screen.py"
_spec = importlib.util.spec_from_file_location("settings_screen", TOOL)
ss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ss)

CONFIG = {"tasks": ["settings_move"], "split": "dev", "agent": "claude:claude-haiku-5-5:medium", "effort": "medium",
          "max_tokens": 16000}


def line(seed, reward, **kw):
    return {"task": "settings_move", "seed": seed, "attempt": 0, "scored": True, "reward": float(reward),
            "category": "pass" if reward else "check:values_correct", "grader_version": grading.GRADER_VERSION} | kw


def run_folder(root, lines, config=CONFIG, commands=None):
    (root / "trajectories").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config))
    (root / "episodes.jsonl").write_text("".join(json.dumps(ln) + "\n" for ln in lines))
    for seed, cmds in (commands or {}).items():
        steps = [{"action": {"tool": "bash", "command": c},
                  "observation": {"kind": "bash", "exit_code": 0, "stdout": "", "stderr": ""}} for c in cmds]
        steps.append({"action": {"tool": "submit"}, "observation": {"kind": "submit", "exit_code": None, "stderr": ""}})
        (root / "trajectories" / f"settings_move-{seed}-0.json").write_text(json.dumps({"env": {"steps": steps}}))
    return str(root)


def known(n, *groups):
    """n episodes; each group is (how many, the kinds they lost)."""
    out = [ss.Episode(100 + i, 0, False, "check:values_correct", lost=list(kinds))
           for i, kinds in enumerate(kinds for count, kinds in groups for _ in range(count))]
    return out + [ss.Episode(100 + i, 0, True) for i in range(len(out), n)]


# -- what an answer lost -------------------------------------------------------------------------------------------


def right(seed):
    return json.loads(json.dumps(task.answer(seed)))


def test_each_kind_is_found_from_the_values_it_decides():
    for seed in (0, 1):
        assert ss.losses(right(seed), seed) == ([], 0)
        for f in task.facts(seed):
            got = right(seed)
            got[f.shop][f.setting] = f.wrong
            assert ss.losses(got, seed) == ([f.kind], 0), f
            del got[f.shop][f.setting]
            assert ss.losses(got, seed) == ([f.kind], 0), f


def test_other_wrong_values_belong_to_no_kind():
    facts = task.facts(0)
    decided = {(f.shop, f.setting) for f in facts}
    got = right(0)
    shop, name = next((s, n) for s in got for n in got[s] if (s, n) not in decided and type(got[s][n]) is bool)
    got[shop][name] = int(got[shop][name])  # true is not 1
    assert ss.losses(got, 0) == ([], 1)
    got = right(0)
    got["other"], got[shop]["cart.colour"], got[shop][""] = {}, "red", 1
    assert ss.losses(got, 0) == ([], 3)
    floats = {s: {k: float(v) if type(v) is int else v for k, v in x.items()} for s, x in right(0).items()}
    assert ss.losses(floats, 0) == ([], 0)


def test_a_misspelt_name_taken_as_a_setting_is_that_kind():
    f = next(f for f in task.facts(0) if f.kind == "unknown_name")
    got = right(0)
    got[f.shop][f.extra_name] = 1
    assert ss.losses(got, 0) == (["unknown_name"], 0)


def archive(*members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data, kind in members:
            info = tarfile.TarInfo(name)
            info.type = kind
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_settings_come_out_of_the_archive_as_bytes():
    reg, link = tarfile.REGTYPE, tarfile.SYMTYPE
    assert ss.settings_bytes(archive(("./old/settings.json", b"no", reg), ("./settings.json", b"{}", reg))) == (b"{}", "")
    assert ss.settings_bytes(archive(("./x", b"", reg))) == (None, "no settings.json")
    assert ss.settings_bytes(archive(("./settings.json", b"", link)))[0] is None
    assert ss.settings_bytes(archive(("./settings.json", b" " * (1024 * 1024 + 1), reg)))[0] is None
    assert ss.settings_bytes(b"not a tar" * 200)[0] is None


# -- the rules -----------------------------------------------------------------------------------------------------


def test_live_is_six_of_eighty_and_the_mix_is_nearest_58():
    # iso 30, colon 6, quoted 5 (not live), repeat 2: the sets give {} 78, {colon} 72, {iso} 48, {colon, iso} 42 of 80
    r = ss.judge(known(80, (30, ["iso"]), (6, ["colon"]), (5, ["quoted"]), (2, ["repeat"])))
    assert r["live"] == ["colon", "iso"] and r["lost"]["quoted"] == {"episodes": 5, "alone": 5}
    assert r["mix"] == {"forms": ["iso"], "kept": 48, "of": 80, "percent": 60.0, "drop": False}  # 60% is nearer to 58% than 52.5%


def test_junk_and_the_repeat_rule_count_in_every_mix():
    r = ss.judge(known(80, (20, ["no_unit"]), (14, ["repeat"]), (8, ["iso"])))
    assert r["live"] == ["iso", "no_unit", "repeat"]
    assert (r["mix"]["forms"], r["mix"]["kept"]) == ([], 46)  # 57.5% without iso, 47.5% with it


def test_ties_take_the_larger_set_then_the_first_by_name():
    # colon and iso are lost by the same episodes: {colon}, {iso} and both give 46
    r = ss.judge(known(80, (34, ["colon", "iso"])))
    assert r["mix"]["forms"] == ["colon", "iso"]
    # one form gives 60 (75%), any pair 40 (50%, the nearest), all three 20
    r = ss.judge(known(80, (20, ["colon"]), (20, ["iso"]), (20, ["spaces"])))
    assert (r["mix"]["forms"], r["mix"]["kept"]) == (["colon", "iso"], 40)


@pytest.mark.parametrize("lost, drop", [(20, False), (19, True), (48, False), (49, True)])
def test_a_mix_outside_40_to_75_percent_is_a_drop(lost, drop):
    # a junk kind stays in every mix, so nothing can be left out to reach a better rate
    r = ss.judge(known(80, (lost, ["no_unit"])))
    assert r["mix"]["kept"] == 80 - lost and r["mix"]["drop"] is drop
    text = ss.render({}, 0, r)
    assert ("so drop the task" in text) is drop


def test_nothing_live_is_a_drop():
    r = ss.judge(known(80, (5, ["iso"]), (5, ["no_unit"])))
    assert r["live"] == [] and r["mix"] is None and "nothing is live, so drop the task" in ss.render({}, 0, r)


@pytest.mark.parametrize("n", [20, 40, 79, 81])
def test_any_other_number_of_episodes_only_prints_counts(n):
    r = ss.judge(known(n, (15, ["iso"])))
    text = ss.render({}, 1, r)
    assert "live" not in r and "mix" not in r and "This is not the screen" in text and "Decision" not in text
    assert r["lost"]["iso"]["episodes"] == 15


def test_unexplained_and_unmatched_episodes_are_listed_and_kept_apart():
    episodes = known(80, (30, ["iso"]))
    episodes[0].others_wrong = 4
    episodes[78] = ss.Episode(178, 0, False, "check:settings_readable", note="no settings.json")
    episodes[79] = ss.Episode(179, 0, False, "check:values_correct", replayed=False, note="the replay ended in another way")
    r = ss.judge(episodes)
    assert [e["seed"] for e in r["explained_by_no_kind"]] == [178] and r["also_wrong_elsewhere"] == ["100"]
    assert [e["seed"] for e in r["not_replayed"]] == [179]
    assert r["mix"]["forms"] == ["iso"] and (r["mix"]["kept"], r["mix"]["of"]) == (48, 79)  # 178 fails in every mix
    assert r["lost"]["iso"]["episodes"] == 29  # 100 had another mistake
    text = ss.render({}, 0, r)
    assert "seed 178 attempt 0: check:settings_readable; no settings.json" in text
    assert "seed 179 attempt 0: the replay ended in another way" in text and "Decision: none yet. 1 wrong" in text


def test_failures_no_kind_explains_give_no_decision():
    odd = [ss.Episode(i, 0, False, "check:values_correct", others_wrong=9) for i in range(140, 180)]
    for episodes in (known(40) + odd, known(40, (6, ["iso"])) + odd):
        assert "Decision: none yet. Most wrong" in ss.render({}, 0, ss.judge(episodes))
    wholesale = known(80, (30, ["iso", "no_unit"]))
    for e in wholesale[:16]:
        e.others_wrong = 500
    assert ss.judge(wholesale)["decision"].startswith("none yet")
    wholesale[0].others_wrong = 0  # 15 of 30 is not most
    assert ss.judge(wholesale)["decision"].startswith("use this mix")


def test_one_systematic_mistake_makes_no_kind_live():
    """Every duration in milliseconds: the values odd lines decide are wrong too, but not because of those lines."""
    episodes = known(80, (24, ["iso"]), (8, ["compound", "iso", "no_unit", "repeat", "spelled"]))
    for e in episodes[24:32]:
        e.others_wrong = 700
    r = ss.judge(episodes)
    assert r["live"] == ["iso"] and r["lost"]["iso"]["episodes"] == 24 and r["lost"]["spelled"]["episodes"] == 0
    assert (r["mix"]["forms"], r["mix"]["kept"]) == (["iso"], 48)  # the 8 fail whatever the mix


def test_only_the_designs_seeds_are_the_screen():
    assert "decision" not in ss.judge([ss.Episode(s, a, True) for s in range(100, 140) for a in (0, 1)])
    for first, screen in ((100, True), (300, True), (0, False), (200, False), (101, False)):
        assert ("decision" in ss.judge([ss.Episode(first + i, 0, True) for i in range(80)])) is screen


def test_a_replay_must_end_as_recorded():
    def result(reward, violations=(), failed=()):
        return SimpleNamespace(reward=reward, violations=[SimpleNamespace(name=v) for v in violations],
                               checks=[SimpleNamespace(name=c, passed=False) for c in failed])

    wrong = result(0.0, failed=["values_correct"])
    assert ss.same_end("check:values_correct", wrong) and ss.same_end("limit:max_steps", wrong)
    assert not ss.same_end("check:settings_readable", wrong) and not ss.same_end("pass", wrong)
    assert not ss.same_end("check:values_correct", result(1.0))
    dead = result(0.0, violations=["export_failed"], failed=["values_correct"])
    assert ss.same_end("violation:export_failed", dead) and not ss.same_end("check:values_correct", dead)


def test_a_replay_without_an_export_is_not_a_match(tmp_path, monkeypatch):
    class Dead:
        settings, note, exported = None, "no export (ContainerDead)", False

        def __init__(self, *_a, **_k): pass
        def __enter__(self): return self
        def __exit__(self, *_a): return None
        def reset(self, _seed): pass
        def step(self, _action): return None, False, None

        def grade(self):
            return SimpleNamespace(reward=0.0, violations=[], checks=[SimpleNamespace(name="values_correct", passed=False)])

    monkeypatch.setattr(ss, "_ReplayEnv", Dead)
    folder = run_folder(tmp_path / "r", [line(0, 0)], commands={0: ["ls"]})
    e = ss.replay(None, ss.Episode(0, 0, False, "check:values_correct", folder))
    assert not e.replayed and "ContainerDead" in e.note


# -- the run folders -----------------------------------------------------------------------------------------------


def test_two_folders_are_one_screen(tmp_path):
    a = run_folder(tmp_path / "a", [line(s, 1) for s in range(20)])
    b = run_folder(tmp_path / "b", [line(s, 1) for s in range(20, 40)] + [line(30, 0) | {"scored": False, "reward": None}])
    text, data = ss.run([a, b])
    assert data["scored"] == 39 and data["unscored"] == 1 and "39 scored episodes, 39 passed; 1 unscored" in text


@pytest.mark.parametrize("lines, config, message", [
    ([line(0, 1)], CONFIG, "two of the folders"),
    ([line(1, 1)], CONFIG | {"effort": "low"}, "another agent, effort"),
    ([line(1, 1)], CONFIG | {"tasks": ["toy_sum"]}, "not a dev run of settings_move"),
    ([line(1, 1, grader_version="settings_move-9")], CONFIG, "settings_move-9"),
])
def test_folders_that_do_not_fit_are_refused(tmp_path, lines, config, message, capsys):
    a = run_folder(tmp_path / "a", [line(0, 1)])
    b = run_folder(tmp_path / "b", lines, config)
    assert ss.main([a, b]) == 2 and message in capsys.readouterr().err


def test_a_folder_that_is_no_run_is_refused(tmp_path, capsys):
    assert ss.main([str(tmp_path)]) == 2 and "not a run folder" in capsys.readouterr().err


def test_out_writes_the_results(tmp_path, capsys):
    a = run_folder(tmp_path / "a", [line(0, 1)])
    out = tmp_path / "out.json"
    assert ss.main([a, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["passed"] == 1 and "not the screen" in capsys.readouterr().out


@pytest.mark.docker
def test_a_real_replay(tmp_path, request, labels):  # noqa: F811
    """Two kinds lost, a wrong answer for another reason, no file at all, and a recorded reward the replay can't match."""
    if not docker_state()[0]:
        pytest.skip("Docker is not reachable")
    images = request.getfixturevalue("images")
    *write, solve = task.oracle(task.generate(0)).commands
    both = [*write, f"{solve} --wrong iso && mv settings.json $HOME/a.json", f"{solve} --wrong no_unit",
            "python3 - <<'E'\nimport json, os\na = json.load(open(os.environ['HOME'] + '/a.json'))\n"
            "b = json.load(open('settings.json'))\nr = " + repr(task.answer(0)) + "\n"
            "json.dump({s: {k: a[s][k] if a[s][k] != v else b[s][k] for k, v in x.items()} for s, x in r.items()},"
            " open('settings.json', 'w'))\nE"]
    commands = {0: both, 1: [*write, f"{solve} --answer defaults"], 2: ["ls"], 3: [*write, solve]}
    folder = run_folder(tmp_path / "r", [line(0, 0), line(1, 0), line(2, 0, category="check:settings_readable"), line(3, 0),
                                          line(4, 1)], commands=commands)
    seen = []
    text, data = ss.run([folder], images=images, labels=labels, progress=seen.append)
    by_seed = {e["seed"]: e for e in data["episodes"]}
    assert (by_seed[0]["lost"], by_seed[0]["others_wrong"]) == (["iso", "no_unit"], 0)
    assert by_seed[1]["others_wrong"] > 1000
    assert by_seed[2]["note"] == "no settings.json" and by_seed[2]["replayed"]
    assert by_seed[3]["note"] == "the replay ended in another way" and not by_seed[3]["replayed"]
    assert len(seen) == 4 and "This is not the screen (5 scored episodes" in text
