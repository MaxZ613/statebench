"""The gate's Docker path without Docker: reading an exported archive as data, the report header, usage errors."""

import io
import tarfile

import pytest

import statebench.gate.in_container as ic
from statebench.gate.__main__ import main
from statebench.gate.runner import GateReport, GateUsageError, find_leaks, run_gate


def _archive(entries):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as t:
        for name, kind, extra in entries:
            ti = tarfile.TarInfo(name)
            if kind == "file":
                ti.size = len(extra)
                t.addfile(ti, io.BytesIO(extra))
                continue
            ti.type = {"dir": tarfile.DIRTYPE, "sym": tarfile.SYMTYPE, "hard": tarfile.LNKTYPE,
                       "fifo": tarfile.FIFOTYPE}[kind]
            if kind in ("sym", "hard"):
                ti.linkname = extra
            t.addfile(ti)
    return buf.getvalue()


def test_tar_haystacks_read_names_targets_and_bytes_as_data(monkeypatch):
    monkeypatch.setattr(ic, "MAX_SCAN_BYTES", 40)
    archive = _archive([
        ("./", "dir", None),
        ("./cache/run23456/", "dir", None),
        ("./note.txt", "file", b"0123456789-and-23456-after"),
        ("./a\nb", "file", b"x"),
        ("./shadow", "sym", "/etc/shadow"),
        ("./hl", "hard", "note.txt"),
        ("./pipe", "fifo", None),
    ])
    h = ic.tar_haystacks(archive, "tmp")
    assert h["tmp file note.txt"] == b"0123456789-and-23456-after"
    assert h["tmp link target shadow"] == b"/etc/shadow" and h["tmp link target hl"] == b"note.txt"
    assert h["tmp path a\nb"] == b"a\nb" and "tmp path pipe" in h and "tmp file pipe" not in h
    assert "tmp path ." not in h and "tmp path " not in h
    assert sorted(find_leaks({"n": 23456}, h)) == ["params.n as decimal in tmp file note.txt",
                                                  "params.n as decimal in tmp path cache/run23456"]


def test_a_file_past_the_scan_cap_fails_the_check_rather_than_being_read_in_part(monkeypatch):
    """B4 (e): an answer after the first MAX_SCAN_BYTES would be missed, so the row fails instead."""
    monkeypatch.setattr(ic, "MAX_SCAN_BYTES", 10)
    with pytest.raises(ic.ProbeError, match="past the scan cap"):
        ic.tar_haystacks(_archive([("./big", "file", b"0123456789-23456")]), "tmp")


class _Info:
    def __init__(self, unarchived, count=None):
        self.unarchived = tuple(unarchived)
        self.unarchived_count = len(unarchived) if count is None else count


class _ExportOnly:
    def __init__(self, info):
        self.last_export = None
        self._info = info

    def export_tar(self, path):
        self.last_export = self._info
        return _archive([("./", "dir", None)])


@pytest.mark.parametrize("unarchived, count", [
    ([("file", "x")], None), ([("dir", "d")], None), ([("unstatable", "u")], None), ([("special", "s")], None),
    ([("socket", "sock")], 5)])  # B4 (a), (b) and a capped listing
def test_entries_the_export_could_not_read_fail_the_check(unarchived, count):
    with pytest.raises(ic.ProbeError, match="could not be read"):
        ic.export_haystacks(_ExportOnly(_Info(unarchived, count)), "/tmp", "tmp")


def test_a_socket_is_only_a_name_and_is_still_searched():
    h = ic.export_haystacks(_ExportOnly(_Info([("socket", "s23456")])), "/tmp", "tmp")
    assert find_leaks({"n": 23456}, h) == ["params.n as decimal in tmp path s23456"]


def test_the_report_header_names_the_grader_image():
    r = GateReport(task="toy_sum", split="dev", seeds=[0], repeats=2, grading_src="S",
                   grading_image="statebench-grader:abc (123456789012)")
    assert r.lines()[1] == "grading: docker image=statebench-grader:abc (123456789012)"


def test_docker_usage_errors():
    with pytest.raises(GateUsageError, match="runner must be one of"):
        run_gate("toy_sum", seeds=1, runner="podman")
    with pytest.raises(GateUsageError, match="--python and --src"):
        run_gate("toy_sum", seeds=1, runner="docker", python="python")
    with pytest.raises(GateUsageError, match="--python and --src"):
        run_gate("toy_sum", seeds=1, runner="docker", src="src")


def test_cli_runner_option(capsys):
    assert main(["--task", "toy_sum", "--runner", "docker", "--src", "x"]) == 2
    assert "--python and --src" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--task", "toy_sum", "--runner", "podman"])
