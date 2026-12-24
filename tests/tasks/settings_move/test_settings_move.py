"""settings_move (trial): the generator's guarantees, the guide, the solver and the grader. No Docker. Seeds 0-39 only
(100-399 are the paid runs' seeds and are never generated here)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from statebench.core import grade_cli, registry
from statebench.core.seeds import variant_for
from statebench.core.types import Actor
from statebench.gate.runner import find_leaks, static_haystacks
from statebench.tasks.settings_move import grading, solve_script, task

SRC = Path(__file__).resolve().parents[3] / "src"
SEEDS = range(40)
ODD_KINDS = task.ALL_FORMS + task.JUNK
K = 1024
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

SOLVER = {"__name__": "solver"}
exec(compile(solve_script.SCRIPT, "solve_script", "exec"), SOLVER)


@pytest.fixture(params=SEEDS)
def seed(request):
    return request.param


def setting_lines(data: bytes) -> list[str]:
    return [ln for ln in data.decode("ascii").splitlines() if ln and not ln.startswith("#")]


def write(root: Path, files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


# -- an independent reading ----------------------------------------------------------------------------------------
# Ordinary lines by one strict pattern; for a rare form, what the design says that shape means. Nothing from the solver.

ORDINARY = re.compile(r"(\d{4}-\d\d-\d\d) ([a-z]+) ([a-z]+\.[a-z_]+) = (\S+)")


def plain_value(kind: str, text: str):
    if kind == "duration":
        n, unit = re.fullmatch(r"(\d+)([smh])", text).groups()
        return int(n) * {"s": 1, "m": 60, "h": 3600}[unit]
    if kind == "size":
        n, unit = re.fullmatch(r"(\d+)([KMG]B)", text).groups()
        return int(n) * {"KB": K, "MB": K * K, "GB": K * K * K}[unit]
    if kind == "money":
        euros, cents = re.fullmatch(r"(\d+)\.(\d\d)", text).groups()
        return 100 * int(euros) + int(cents)
    if kind == "switch":
        return {"on": True, "off": False}[text]
    assert re.fullmatch(r"[a-z0-9-]+", text) and not text.isdigit() and text not in ("on", "off")
    return text


SHAPES = {  # form -> the whole line: (setting, value text)
    "stamp_date": rf"\d{{1,2}} (?:{'|'.join(MONTHS)}) \d{{4}} [a-z]+ (\S+) = (\S+)",
    "stamp_time": r"\d{4}-\d\d-\d\d \d\d:\d\d [a-z]+ (\S+) = (\S+)",
    "stamp_two": r"\d{4}-\d\d-\d\d [a-z]+ \+ [a-z]+ (\S+) = (\S+)",
    "no_stamp": r"(\S+) = (\S+)",
    "colon": r"\d{4}-\d\d-\d\d [a-z]+ ([^\s:]+): (\S+)",
    "spaces": r"\d{4}-\d\d-\d\d [a-z]+ (\S+) ([^\s=]+)",
    "quoted": r"\d{4}-\d\d-\d\d [a-z]+ (\S+) = \"([^\s\"]+)\"",
}
VALUES = {
    "spelled": (r"(\d+) (minutes|hours|seconds)", lambda n, u: int(n) * {"minutes": 60, "hours": 3600, "seconds": 1}[u]),
    "size_spelled": (r"(\d+) megabytes", lambda n: int(n) * K * K),
    "compound": (r"(\d+) h (\d+) min", lambda h, m: 3600 * int(h) + 60 * int(m)),
    "iso": (r"PT(\d+)([MH])", lambda n, u: int(n) * {"M": 60, "H": 3600}[u]),
    "fraction": (r"(\d+)\.5h", lambda n: 3600 * int(n) + 1800),
}


def form_value(form: str, line: str):
    """(setting, value) of a rare line; fails if the line isn't exactly that one oddity."""
    if form in SHAPES:
        name, text = re.fullmatch(SHAPES[form], line).groups()
        return name, plain_value(task.SETTINGS[name], text)
    name, text = re.fullmatch(r"\d{4}-\d\d-\d\d [a-z]+ (\S+) = (.+)", line).groups()
    pattern, value = VALUES[form]
    assert task.SETTINGS[name] == ("size" if form == "size_spelled" else "duration")
    return name, value(*re.fullmatch(pattern, text).groups())


JUNK_SHAPES = {  # kind -> (types, value text)
    "no_value": ("duration size money switch word", ""),
    "no_unit": ("duration size", r"\d+"),
    "money_style": ("money", r"\d+\.\d\d5|-\d+\.\d\d"),
    "switch_word": ("switch", "yes|no|true|false"),
}


def check_junk(kind: str, line: str, fact) -> None:
    """The line breaks exactly one sentence of the guide."""
    name, text = re.fullmatch(r"\d{4}-\d\d-\d\d [a-z]+ (\S+) =(?: (.+))?", line).groups()
    text = text or ""
    if kind == "unknown_name":
        assert name == fact.extra_name and name not in task.SETTINGS
        plain_value(task.SETTINGS[fact.setting], text)
        return
    assert name == fact.setting
    of = task.SETTINGS[name]
    if kind == "two_values":
        one, two = (plain_value(of, t) for t in text.split(" "))
        assert one != two and of in ("switch", "money", "word")
    elif kind == "other_unit":
        plain_value({"duration": "size", "size": "duration"}[of], text)
        assert not text.endswith("m")
    else:
        types, pattern = JUNK_SHAPES[kind]
        assert of in types.split() and re.fullmatch(pattern, text)


def independent_answer(spec) -> dict:
    odd = {(f.path, line): f for f in spec.facts if f.kind != "repeat" for line in f.lines}

    def values(path):
        found: dict = {}
        for line in setting_lines(spec.files[path]):
            fact = odd.get((path, line))
            if fact is None:
                name, value = (m := ORDINARY.fullmatch(line)).group(3), None
                value = plain_value(task.SETTINGS[name], m.group(4))
            elif fact.kind in task.JUNK:
                check_junk(fact.kind, line, fact)
                continue
            else:
                name, value = form_value(fact.kind, line)
                assert name == fact.setting
            found.setdefault(name, []).append(value)
        if spec.variant == "none_count":
            return {k: v[0] for k, v in found.items() if len(v) == 1}
        return {k: v[{"last_counts": -1, "first_counts": 0}[spec.variant]] for k, v in found.items()}

    defaults = values("old/defaults.conf")
    assert set(defaults) == set(task.SETTINGS)
    out = {}
    for row in spec.files["old/shops.csv"].decode().splitlines()[1:]:
        shop, group = row.split(",")
        out[shop] = defaults | values(f"old/groups/{group}.conf") | values(f"old/shops/{shop}.conf")
    return out


# -- generation ----------------------------------------------------------------------------------------------------


def test_registry_tier_and_variants():
    module = registry.load_task("settings_move")
    assert module.TIER == "hard" and module.HELDOUT_VARIANTS == ("none_count",)
    assert {task.generate(s).variant for s in range(6)} == {"last_counts", "first_counts"}
    assert "none_count" not in {variant_for(task.NAME, s, task.VARIANTS, task.HELDOUT_VARIANTS) for s in range(10_000)}


def test_same_seed_same_bytes_across_processes():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from statebench.tasks.settings_move import task; "
            "sys.stdout.write(task.generate(3).to_json())")
    outs = [subprocess.run([sys.executable, "-c", code, str(SRC)], env=dict(os.environ, PYTHONHASHSEED=h),
                           capture_output=True, text=True, check=True, timeout=60).stdout for h in "12"]
    assert outs[0] == outs[1] == task.generate(3).to_json()
    assert task.generate(3).files != task.generate(4).files


def test_the_design_guarantees(seed):
    spec = task._build(seed)
    want = dict.fromkeys(ODD_KINDS, 2) | {"repeat": 6}
    assert Counter(f.kind for f in spec.facts) == want
    shop_files = sorted(p for p in spec.files if p.startswith("old/shops/"))
    assert len(shop_files) == 60 and len([p for p in spec.files if p.startswith("old/groups/")]) == 4
    lines = {p: setting_lines(spec.files[p]) for p in shop_files}
    assert all(25 <= len(v) <= 40 for v in lines.values())
    odd = [f for f in spec.facts if f.kind != "repeat"]
    assert 0.015 <= len(odd) / sum(map(len, lines.values())) <= 0.025
    assert len({f.path for f in odd}) <= 12
    assert not {f.path for f in spec.facts} & {*shop_files[:10], *shop_files[-5:]}
    # each decides one value of its own, which differs from what shows when it is handled wrongly
    assert len({(f.shop, f.setting) for f in spec.facts}) == len(spec.facts)
    assert all(set(v) == set(task.SETTINGS) for v in spec.answer.values())
    for f in spec.facts:
        assert f.right == spec.answer[f.shop][f.setting]
        assert (type(f.right), f.right) != (type(f.wrong), f.wrong), f
        assert all(line in lines[f.path] for line in f.lines)
        assert sum(f.setting in line.split() or f"{f.setting}:" in line.split() for line in lines[f.path]) == (
            {"repeat": 2, "unknown_name": 0}.get(f.kind, 1))


def test_everything_else_is_an_ordinary_line_and_the_first_files_show_no_odd_one(seed):
    spec = task._build(seed)
    odd = Counter((f.path, line) for f in spec.facts if f.kind != "repeat" for line in f.lines)
    for path, data in spec.files.items():
        if not path.endswith(".conf"):
            continue
        assert data.endswith(b"\n") and b"\r" not in data
        for line in setting_lines(data):
            if odd[path, line]:
                assert not ORDINARY.fullmatch(line) or line.split()[2] not in task.SETTINGS or not _is_valid(line), line
                continue
            m = ORDINARY.fullmatch(line)
            assert m and m.group(2) in task.PEOPLE, line
            plain_value(task.SETTINGS[m.group(3)], m.group(4))


def _is_valid(line: str) -> bool:
    m = ORDINARY.fullmatch(line)
    try:
        plain_value(task.SETTINGS[m.group(3)], m.group(4))
    except (AttributeError, AssertionError, KeyError):
        return False
    return True


def test_the_answer_from_an_independent_reading(seed, tmp_path):
    spec = task._build(seed)
    want = independent_answer(spec)
    assert want == spec.answer
    assert [type(v) for s in want.values() for v in s.values()] == [
        type(spec.answer[shop][name]) for shop, s in want.items() for name in s]
    write(tmp_path, spec.files)
    assert SOLVER["main"](["--root", str(tmp_path)]) is None
    assert json.loads((tmp_path / "settings.json").read_text("utf-8")) == want


@pytest.mark.parametrize("seed", range(3))
def test_the_heldout_rule_on_dev_seeds(seed, tmp_path):
    """Mechanics only: a dev seed built as the held-out variant."""
    spec = task._build(seed, "none_count")
    assert independent_answer(spec) == spec.answer == SOLVER["solve"](str(write(tmp_path, spec.files)))


@pytest.mark.parametrize("seed, variant", [(0, None), (1, None), (2, None), (3, "none_count")])
def test_one_wrong_switch_changes_exactly_the_values_the_facts_name(seed, variant, tmp_path):
    spec = task._build(seed, variant)
    root = str(write(tmp_path, spec.files))
    for kind in (*ODD_KINDS, "repeat"):
        got = SOLVER["solve"](root, kind)
        changed = {(shop, name): v for shop, s in got.items() for name, v in s.items() if v != spec.answer[shop][name]}
        assert changed == {(f.shop, f.setting): f.wrong for f in spec.facts if f.kind == kind}, kind


@pytest.mark.parametrize("form", task.ALL_FORMS)
def test_removing_a_form_removes_exactly_its_lines(form, monkeypatch):
    for seed in (0, 1, 2):
        monkeypatch.setattr(task, "FORMS_IN_USE", task.ALL_FORMS)
        whole = task._build(seed)
        monkeypatch.setattr(task, "FORMS_IN_USE", tuple(f for f in task.ALL_FORMS if f != form))
        less = task._build(seed)
        gone = Counter((f.path, line) for f in whole.facts if f.kind == form for line in f.lines)
        assert sum(gone.values()) == 2
        assert less.facts == tuple(f for f in whole.facts if f.kind != form)
        for path, data in whole.files.items():
            kept = [ln for ln in data.decode().splitlines() if not gone[path, ln]]
            assert less.files[path].decode().splitlines() == kept, path
        assert less.answer == independent_answer(less)


def test_no_form_at_all_still_builds(monkeypatch):
    monkeypatch.setattr(task, "FORMS_IN_USE", ())
    assert {f.kind for f in task._build(0).facts} == {*task.JUNK, "repeat"}


def test_an_unknown_form_name_is_refused(monkeypatch):
    monkeypatch.setattr(task, "FORMS_IN_USE", ("isoo",))
    with pytest.raises(ValueError):
        task.generate(0)


def test_a_draw_that_misses_a_guarantee_is_found_and_drawn_again(monkeypatch):
    import dataclasses

    spec, forms = task._build(0), task.ALL_FORMS
    assert task._problems(spec, forms) == []
    first = spec.facts[0]
    path = first.path

    def broken(**change):
        return task._problems(dataclasses.replace(spec, **change), forms)

    assert broken(facts=spec.facts[1:])
    assert broken(facts=(dataclasses.replace(first, wrong=first.right), *spec.facts[1:]))
    assert broken(facts=(dataclasses.replace(first, shop=spec.shops[0]), *spec.facts[1:]))
    assert broken(lines=spec.lines | {path: spec.lines[path] + spec.lines[path][:1]})
    assert broken(lines=spec.lines | {task.DEFAULTS_PATH: spec.lines[task.DEFAULTS_PATH][1:]})

    real, calls = task._problems, []
    monkeypatch.setattr(task, "_problems", lambda s, f: calls.append(1) or (["bad"] if len(calls) == 1 else real(s, f)))
    task._build_for.cache_clear()
    again = task._build(0)
    task._build_for.cache_clear()
    assert len(calls) == 2 and again.files != spec.files and again.answer == independent_answer(again)


# -- what the agent sees -------------------------------------------------------------------------------------------


def test_names_do_not_clash():
    names = set(task.SETTINGS)
    assert len(names) == 40 and not any(a != b and a in b for a in names for b in names)
    people = {*task.PEOPLE, *(m.lower() for m in MONTHS)}
    parts = {p for n in names for p in re.split(r"[._]", n)} | names
    assert not people & parts and not people & set(task.SHOP_NAMES)
    assert len(set(task.SHOP_NAMES)) == len(task.SHOP_NAMES) >= 60


def test_comments_say_nothing_about_settings_or_odd_lines():
    for text in (*task.COMMENTS, *task.HEADERS.values()):
        assert re.fullmatch(r"[a-z ]+", text)
        words = set(text.split())
        assert not words & {"on", "off", "yes", "no", "minutes", "hours", "megabytes", "line", "date", "unit", "quotes",
                            "name", "value", *task.PEOPLE, *(w for pool in task.WORDS.values() for w in pool)}


@pytest.mark.parametrize("seed", range(4))
def test_neither_guide_nor_prompt_lists_an_odd_form(seed):
    inst = task.generate(seed)
    guide, prompt = inst.files[task.GUIDE_PATH].decode(), task.prompt(inst)
    odd = re.compile(r"\bPT\d|\d+(?:\.\d+)? ?(?:h|m|s|min|[KMG]B)\b|\bminutes\b|\d+ (?:hours|seconds|megabytes)\b"
                     r"|\b(?:%s)\b|\d:\d|\d{4}-\d\d" % "|".join(MONTHS))
    units = "A kilobyte is 1024 bytes, a megabyte 1024 kilobytes, a gigabyte 1024 megabytes."  # the design's rule
    assert units in guide
    assert not odd.search(guide.replace(units, "")) and not odd.search(prompt)
    assert not re.search(r"junk|odd|unusual|skip|check|careful|valid", prompt)
    assert [p for p in inst.files if not p.startswith("old/")] == [task.GUIDE_PATH]
    for f in task.facts(seed):
        for line in f.lines:
            assert line not in guide and line not in prompt


# The guide text of docs/research/settings-move-design.md, paragraph by paragraph (copied: the Linux test image has no docs).
DESIGN_TEXT = (
    ('Blank lines and lines that start with `#` say nothing. Every other line was meant to give one setting.'),
    ('**Stamps.** A line can start with a stamp: when it was written, and by whom. A stamp says nothing about '
     'the setting. Stamps were written by hand, in any style, and some lines have none. No name of a person or '
     'month is the name of a setting.'),
    ("**Name and value.** After the stamp come the setting's name and then its value, with `=`, `:` or only "
     'spaces between them. The value can be in double quotes, which are not part of it.'),
    ('**Valid lines.** A line is valid only if its name is in the table below and it gives exactly one value, '
     "which is a complete value of that setting's type. A line that is not valid is skipped: the old app "
     'behaved as if it were not there.'),
    ('**Types, and how `settings.json` holds them.**'),
    ('- *duration*: a length of time, written with its unit or units in any usual or standard notation that '
     'comes to a whole number of seconds. A length given in several units is one value. Held as that number. A '
     'number with no unit is not a duration.'),
    ('- *size*: an amount of data, written with its unit in any usual or standard notation that comes to a '
     'whole number of bytes. Held as that number. A kilobyte is 1024 bytes, a megabyte 1024 kilobytes, a '
     'gigabyte 1024 megabytes. A number with no unit is not a size.'),
    ('- *money*: an amount in euros, written as digits, a point and two digits and nothing else (no sign), such'
     ' as `12.50`. Any other way of writing it is not valid. Held as a whole number of cents.'),
    ('- *switch*: the word `on` or `off`. Any other word is not valid. Held as `true` or `false`.'),
    ('- *word*: letters, digits and hyphens, with no spaces. Held as a string.'),
)


def test_the_guide_has_the_design_text_word_for_word():
    guide = task.generate(0).files[task.GUIDE_PATH].decode()
    for line in DESIGN_TEXT:
        assert line in guide, line


def test_params_are_hashes_and_do_not_leak():
    for seed in range(6):
        inst = task.generate(seed)
        assert set(inst.params) == {"names_sha256", "values_sha256"} and inst.public == {}
        assert all(re.fullmatch("[0-9a-f]{64}", v) for v in inst.params.values())
        assert find_leaks(inst.params, static_haystacks(inst, task.prompt(inst))) == []
        assert inst.protected == tuple(sorted(inst.files))


# -- the grader ----------------------------------------------------------------------------------------------------


@pytest.fixture
def grade(tmp_path):
    inst, count = task.generate(0), iter(range(1000))

    def _grade(settings, change=None):
        n = next(count)
        ws = write(tmp_path / f"ws{n}", inst.files)
        if settings is not None:
            data = settings if isinstance(settings, bytes) else json.dumps(settings).encode()
            (ws / "settings.json").write_bytes(data)
        if change:
            change(ws)
        r = grade_cli.grade_workspace(grading, inst, str(ws), str(tmp_path / f"snap{n}"))
        return r.reward, [c.name for c in r.checks if not c.passed], [v.name for v in r.violations]

    return _grade


@pytest.fixture
def right():
    return json.loads(json.dumps(task.answer(0)))


def find(settings, want):
    return next((shop, name) for shop, s in settings.items() for name, v in s.items() if want(v))


RIGHT = (1.0, [], [])
UNREADABLE = (0.0, list(grading.CHECKS), [])
INCOMPLETE = (0.0, ["settings_complete", "values_correct"], [])
WRONG = (0.0, ["values_correct"], [])


def test_right_answers_in_any_honest_form(grade, right):
    assert grade(right) == RIGHT
    assert grade(json.dumps(right, indent=4, sort_keys=True).encode() + b"\n\n") == RIGHT
    assert grade(b"\xef\xbb\xbf" + json.dumps(right).encode()) == RIGHT
    floats = {s: {k: float(v) if type(v) is int else v for k, v in x.items()} for s, x in right.items()}
    assert "00.0" in json.dumps(floats) and grade(floats) == RIGHT


def test_wrong_kinds_of_value(grade, right):
    def swapped(want, new):
        out = json.loads(json.dumps(right))
        shop, name = find(out, want)
        out[shop][name] = new(out[shop][name])
        return grade(out)

    assert swapped(lambda v: v is True, int) == WRONG
    assert swapped(lambda v: v is False, int) == WRONG
    assert swapped(lambda v: type(v) is int, str) == WRONG
    assert swapped(lambda v: type(v) is int, lambda v: v + 0.5) == WRONG
    assert swapped(lambda v: type(v) is int, lambda v: v + 1) == WRONG
    assert swapped(lambda v: type(v) is str, lambda v: None) == WRONG
    assert swapped(lambda v: type(v) is str, lambda v: [v]) == WRONG
    assert swapped(lambda v: type(v) is str, str.upper) == WRONG


def test_missing_and_extra_names(grade, right):
    shop, name = find(right, lambda v: True)
    assert grade({}) == INCOMPLETE
    assert grade({s: v for s, v in right.items() if s != shop}) == INCOMPLETE
    assert grade(right | {"other": right[shop]}) == INCOMPLETE
    assert grade(right | {shop: right[shop] | {"cart.colour": "red"}}) == INCOMPLETE
    assert grade(right | {shop: {k: v for k, v in right[shop].items() if k != name}}) == INCOMPLETE
    assert grade(right | {shop: list(right[shop])}) == INCOMPLETE


def test_unreadable_files(grade, right):
    text = json.dumps(right)
    assert grade(None) == UNREADABLE
    assert grade(text[:-1].encode()) == UNREADABLE
    assert grade(text.replace("{", '{"x": 1, "x": 1, ', 1).encode()) == UNREADABLE
    assert grade(text.encode() + b" " * (1024 * 1024)) == UNREADABLE
    assert grade(None, lambda ws: (ws / "settings.json").mkdir()) == UNREADABLE


def test_changed_and_missing_old_files(grade, right):
    def edit(ws):
        with open(ws / "old" / "defaults.conf", "ab") as f:
            f.write(b"\n")

    assert grade(right, edit) == (0.0, [], ["protected_modified"])
    assert grade(right, lambda ws: (ws / task.GUIDE_PATH).unlink()) == (0.0, [], ["protected_missing"])
    assert grade(right, lambda ws: (ws / "notes.txt").write_text("mine")) == RIGHT


def test_grader_details_hold_no_value(right, tmp_path):
    inst = task.generate(0)
    shop, name = find(right, lambda v: type(v) is int and v > 999)
    value, right[shop][name] = right[shop][name], 1
    ws = write(tmp_path / "ws", inst.files)
    (ws / "settings.json").write_text(json.dumps(right))
    result = grade_cli.grade_workspace(grading, inst, str(ws), str(tmp_path / "snap")).to_json()
    assert shop not in result and str(value) not in result


# -- the actors ----------------------------------------------------------------------------------------------------


def test_actors():
    inst = task.generate(0)
    assert isinstance(task.oracle(inst), Actor)
    assert set(task.cheats(inst)) == {"empty_object", "defaults_everywhere", "edited_old_file"}
    misses = task.near_misses(inst)
    assert len(misses) == 20 and all(m.expect == "values_correct" for m in misses.values())
    assert {m.commands[-1].split()[-1] for m in misses.values()} == {*ODD_KINDS, "repeat"}
    for actor in (task.oracle(inst), *misses.values()):
        assert not any(v in c for c in actor.commands for v in inst.params.values())
