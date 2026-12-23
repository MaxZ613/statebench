"""Release gate, stage 3 parts: public instance facts (round trip, overlap rule) and the leak check's git scan
(loose objects searched decompressed, packs fail the row). Local runner only; no Docker."""

from __future__ import annotations

import io
import json
import struct
import tarfile
import zlib
from pathlib import Path

import pytest

from statebench.core.types import TaskInstance
from statebench.gate import gitscan
from statebench.gate.gitscan import GitScanError, git_haystacks
from statebench.gate.runner import _scan_tree, find_leaks, run_gate, static_haystacks
from tests.gate.test_gate import _copy_toy, _messages, _patch

SECRET = 48213


def _instance(public: dict | None = None) -> TaskInstance:
    return TaskInstance(task="toy_sum", seed=0, split="dev", variant="lines", params={"expected_sum": SECRET},
                        files={"a.txt": b"x\n"}, public={} if public is None else public)


def _loose(body: bytes, kind: bytes = b"blob") -> bytes:
    return zlib.compress(b"%s %d\x00" % (kind, len(body)) + body)


# -- public --------------------------------------------------------------------------------------------------------


def test_public_round_trips_and_defaults_to_empty():
    inst = _instance({"branch": "main", "originals": ["a" * 40, "b" * 40], "identity": {"name": "Dev", "n": 1}})
    again = TaskInstance.from_json(inst.to_json())
    assert again == inst and again.public["originals"] == ["a" * 40, "b" * 40]
    assert _instance().public == {} and json.loads(_instance().to_json())["public"] == {}
    old = json.loads(_instance().to_json())
    del old["public"]  # an instance file written before the field existed still loads
    assert TaskInstance.from_dict(old).public == {}
    for bad in ({"t": (1, 2)}, {1: "x"}, ["not a dict"], {"f": float("nan")}):
        with pytest.raises(ValueError):
            _instance(bad)  # type: ignore[arg-type]


def test_public_survives_the_grader_container_framing():
    from statebench.sandbox.grade import _frame

    inst = _instance({"branch": "fix/é", "ids": ["c" * 40]})
    framed = _frame(inst, b"planted", b"archive")
    n_inst, n_planted, n_archive = struct.unpack(">QQQ", framed[:24])
    assert (n_planted, n_archive) == (7, 7)
    assert TaskInstance.from_json(framed[24:24 + n_inst]) == inst


def test_a_param_among_the_public_facts_is_a_leak():
    hay = static_haystacks(_instance({"branch": "main", "hint": {"deep": [f"the sum is {SECRET}"]}}), "prompt")
    assert find_leaks({"expected_sum": SECRET}, hay) == ["params.expected_sum as decimal in public.hint.deep[0]",
                                                         "params.expected_sum as decimal in public (json)"]
    hay = static_haystacks(_instance({"hint_hex": format(SECRET, "x")}), "prompt")
    assert find_leaks({"expected_sum": SECRET}, hay) == ["params.expected_sum as hex in public.hint_hex",
                                                         "params.expected_sum as hex in public (json)"]
    assert find_leaks({"expected_sum": SECRET}, static_haystacks(_instance({"branch": "main"}), "p")) == []
    hay = static_haystacks(_instance({str(SECRET): "a key, not a value"}), "prompt")
    assert find_leaks({"expected_sum": SECRET}, hay) == ["params.expected_sum as decimal in public (json)"]
    hay = static_haystacks(_instance({"ratio": 0.125}), "prompt")
    assert find_leaks({"r": 0.125}, hay) == ["params.r as decimal in public.ratio",
                                             "params.r as decimal in public (json)"]


def test_gate_fails_a_seed_whose_public_facts_hold_a_param(tmp_path):
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _patch(task_py, 'params={"expected_sum": spec.expected},',
           'params={"expected_sum": spec.expected}, public={"branch": "main", "total": spec.expected},')
    report = run_gate("toy_sum", seeds=[0], repeats=2, tasks_dir=_copy_toy(tmp_path))
    assert report.failed_rows() == {"leak_check"}
    assert "params.expected_sum as decimal in public.total" in _messages(report, "leak_check")[0]


def test_public_facts_reach_the_grader(tmp_path):
    """Harmless public facts pass the gate, and the grader subprocess sees them (it refuses to grade otherwise)."""
    tasks_dir = _copy_toy(tmp_path)
    _patch(tasks_dir / "toy_sum" / "task.py", 'params={"expected_sum": spec.expected},',
           'params={"expected_sum": spec.expected}, public={"branch": "main", "originals": ["a" * 40]},')
    _patch(tasks_dir / "toy_sum" / "grading.py", '    expected = instance.params["expected_sum"]\n',
           '    expected = instance.params["expected_sum"]\n'
           '    if instance.public != {"branch": "main", "originals": ["a" * 40]}:\n'
           '        raise RuntimeError("public facts did not arrive")\n')
    report = run_gate("toy_sum", seeds=[0], repeats=2, tasks_dir=tasks_dir)
    assert report.failed_rows() == set(), report.failures


# -- git objects in the leak check ---------------------------------------------------------------------------------


def test_loose_objects_are_searched_decompressed():
    data = _loose(f"answer {SECRET}\n".encode(), b"commit")
    assert str(SECRET).encode() not in data
    hay = git_haystacks("repo/.git/objects/ab/" + "c" * 38, data, "workspace", 1 << 20)
    assert list(hay) == ["workspace git object repo/.git/objects/ab/" + "c" * 38]
    assert find_leaks({"expected_sum": SECRET}, hay) == [
        "params.expected_sum as decimal in workspace git object repo/.git/objects/ab/" + "c" * 38]
    assert git_haystacks("objects/ab/" + "c" * 38, data, "w", 1 << 20)  # a bare repository at the root too
    for not_git in ("objects/ab/short", "objects/xy/" + "c" * 38, "a.txt", "ab/" + "c" * 39):
        assert git_haystacks(not_git, b"plain", "w", 1 << 20) == {}


@pytest.mark.parametrize("rel, data, why", [
    (".git/objects/pack/pack-" + "a" * 40 + ".pack", b"PACK", "a git pack"),
    (".git/objects/pack/tmp_pack_Xy12", b"PACK\x00\x00\x00\x02", "a git pack"),  # git's temporary pack
    (".git/objects/incoming-AbC/pack/pack-1.pack", b"PACK\x00\x00\x00\x02", "a git pack"),
    ("anywhere/blob.dat", b"PACK\x00\x00\x00\x02", "a git pack"),
    ("alt-store/ab/" + "c" * 38, b"not zlib", "not zlib data"),  # an object folder not named "objects"
    ("bare.git/objects/pack/x.pack", b"PACK", "a git pack"),
    (".git/objects/ab/" + "c" * 38, b"not zlib", "not zlib data"),
    (".git/objects/ab/" + "c" * 38, _loose(b"x" * 1000)[:20], "truncated"),
    (".git/objects/ab/" + "c" * 38, _loose(bytes(10_000)), "past the scan cap"),
    (".git/objects/ab/" + "c" * 38, _loose(b"x") + b"hidden tail", "bytes after the zlib stream"),
    ("repo.bundle", b"# v2 git bundle\n" + b"1" * 40 + b" refs/heads/main\n\nPACK\x00\x00\x00\x02", "a git pack"),
    ("v3.bin", b"x" * 4000 + b"PACK\x00\x00\x00\x03", "a git pack"),
])
def test_unsearchable_git_files_fail(rel, data, why):
    with pytest.raises(GitScanError, match=why):
        git_haystacks(rel, data, "workspace", 4096)


@pytest.mark.parametrize("rel, data", [
    ("PACKAGES.txt", b"PACKAGES\nnumpy\n"), ("notes.md", b"PACK your bags\n"), ("v9.bin", b"PACK\x00\x00\x00\x09"),
    ("late.bin", b"x" * 5000 + b"PACK\x00\x00\x00\x02"),  # past the first 4 KiB: an ordinary file
    (".git/objects/pack/pack-1.idx", b"\xfftOc\x00\x00\x00\x02"), (".git/packed-refs", b"# pack-refs with: peeled\n")])
def test_files_that_only_look_like_packs_are_searched_as_files(rel, data):
    assert git_haystacks(rel, data, "workspace", 4096) == {}


def test_public_numbers_are_compared_as_numbers():
    from statebench.gate.runner import public_number_overlaps

    big = 12345678901234567
    assert public_number_overlaps({"n": big}, {"approx": float(big)}) == ["params.n equals public.approx as a number"]
    assert public_number_overlaps({"n": 2500}, {"a": [1, "2.5e3"]}) == ["params.n equals public.a[1] as a number"]
    assert public_number_overlaps({"x": 0.125}, {"y": 0.125}) == ["params.x equals public.y as a number"]
    assert public_number_overlaps({"n": 2500}, {"a": 2501, "b": True, "c": "nan", "d": "2500 apples"}) == []
    assert public_number_overlaps({"s": "2500", "b": True}, {"a": 2500, "t": 1}) == []  # text leaves: the text search


def test_inflation_is_capped_not_unbounded():
    bomb = zlib.compress(bytes(64 * 1024 * 1024), 9)  # 64 MiB of zeros in about 64 KiB
    with pytest.raises(GitScanError, match="past the scan cap"):
        gitscan.inflate_capped(bomb, 1 << 20)


def test_local_scan_and_tar_scan_search_git_objects(tmp_path):
    rel = ".git/objects/12/" + "3" * 38
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    path.write_bytes(_loose(f"{SECRET}\n".encode()))
    hay = _scan_tree(str(tmp_path), "workspace")
    assert find_leaks({"expected_sum": SECRET}, hay) == [f"params.expected_sum as decimal in workspace git object {rel}"]

    from statebench.gate.in_container import tar_haystacks

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo("./" + rel)
        info.size = path.stat().st_size
        tar.addfile(info, io.BytesIO(path.read_bytes()))
    hay = tar_haystacks(buf.getvalue(), "workspace")
    assert find_leaks({"expected_sum": SECRET}, hay) == [f"params.expected_sum as decimal in workspace git object {rel}"]


_GIT_SETUP = ("git init -q && echo $(({base} + 1000)) > n.txt && git add n.txt && "
              "git -c user.name=t -c user.email=t@example.com -c commit.gpgsign=false commit -q -m init && rm n.txt"
              "{extra}")


@pytest.mark.parametrize("extra, expect", [
    ("", "params.expected_sum as decimal in workspace git object .git/objects/"),
    (" && git gc -q", "a git pack"),
])
def test_gate_finds_an_answer_hidden_in_a_git_object(tmp_path, extra, expect):
    """Setup commits the answer and deletes the file: it survives only zlib-compressed inside .git/objects."""
    task_py = _copy_toy(tmp_path) / "toy_sum" / "task.py"
    _patch(task_py, "protected=tuple(sorted(spec.files)),",
           "protected=tuple(sorted(spec.files)),\n        setup=(" + repr(_GIT_SETUP) +
           ".format(base=spec.expected - 1000, extra=" + repr(extra) + "),),")
    report = run_gate("toy_sum", seeds=[0], repeats=2, tasks_dir=_copy_toy(tmp_path))
    assert "leak_check" in report.failed_rows()
    message = _messages(report, "leak_check")[0]
    assert expect in message, message
    assert "setup[0]" not in message


def test_toy_sum_is_unchanged_by_public(tmp_path):
    from statebench.tasks.toy_sum import task

    for seed in range(5):
        assert task.generate(seed).public == {}
