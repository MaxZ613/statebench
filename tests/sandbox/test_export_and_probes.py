"""Fix round: the pid hopper, export_tar, exec_root, System V IPC, and encoding before any process starts."""

from __future__ import annotations

import io
import tarfile
import time

import pytest

from statebench.runners.docker import ExportTooLarge
from statebench.runners.local import RunnerError
from tests.sandbox._helpers import containers_with_run

pytestmark = pytest.mark.docker

# A process that forks and lets its parent exit, forever, appending to a file: its pid changes all the time.
HOPPER = ("python3 -c 'import os\ni = 0\nwhile True:\n    if os.fork(): os._exit(0)\n    i += 1\n"
          "    if i % 50 == 0:\n        f = open(\"/workspace/hop\", \"a\"); f.write(\"x\"); f.close()\n'")


def _members(data: bytes) -> dict[str, tarfile.TarInfo]:
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        return {m.name.removeprefix("./"): m for m in tar.getmembers()}


# -- H1: nothing outlives a command, even a pid hopper behind 150 decoys ------------------------------------------
def test_a_pid_hopper_cannot_outlive_its_command(make_runner):
    r = make_runner()
    hoppers = " ".join(f"setsid {HOPPER} >/dev/null 2>&1 &" for _ in range(6))
    for rnd in range(12):
        start = r.run(f"for i in $(seq 150); do sleep 30 & done; {hoppers} sleep 0.5; echo started", 30)
        assert start.stdout == "started\n", (rnd, start)
        sizes = r.run("wc -c < hop; sleep 1; wc -c < hop; pgrep -c -u agent python3; true").stdout.split()
        assert sizes[0] == sizes[1], f"round {rnd}: the hopper kept writing after its command returned: {sizes}"
        assert sizes[2] == "0", f"round {rnd}: hopper processes left: {sizes}"


# A survivor that keeps trying to kill (and stop) every process whose real uid isn't the agent's: the wrapper, the
# sweeper (real uid 999) and the export's tar. It spins on EPERM, ready for any moment a uid changes.
# Also any agent-uid process that looks like a sweeper or tar (the needles are split so they don't match this
# survivor's own command line).
ASSASSIN = ("python3 -c 'import os, signal\nneedles = [\"state\" + \"bench-\", \"-I\" + \"\\0-S\", \"--numeric\" + \"-owner\"]\n"
            "while True:\n    for p in os.listdir(\"/proc\"):\n"
            "        if not p.isdigit() or p in (\"1\", str(os.getpid())): continue\n        try:\n"
            "            uid = open(\"/proc/\" + p + \"/status\").read().split(\"Uid:\")[1].split()[0]\n"
            "            cmd = open(\"/proc/\" + p + \"/cmdline\").read()\n"
            "        except (OSError, IndexError): continue\n"
            "        if uid == \"1000\" and not any(n in cmd for n in needles): continue\n"
            "        for s in (signal.SIGKILL, signal.SIGSTOP):\n"
            "            try: os.kill(int(p), s)\n            except OSError: pass\n'")


def test_an_active_survivor_cannot_kill_the_sweeper_or_the_export(make_runner):
    r = make_runner(files={"a.txt": b"A\n"})
    for rnd in range(3):
        res = r.run(f"setsid {ASSASSIN} >/dev/null 2>&1 & setsid {ASSASSIN} >/dev/null 2>&1 & sleep 0.3; echo go")
        assert res.stdout == "go\n" and res.exit_code == 0, (rnd, res)
        assert not r.dead, (rnd, res.stderr)
        assert r.run("pgrep -c -u agent python3; true").stdout.strip() == "0"
    r.run(f"setsid {ASSASSIN} >/dev/null 2>&1 & echo planted")
    assert "a.txt" in _members(r.export_workspace())
    assert not r.dead and r.run("echo alive").stdout == "alive\n"


# Records every 32-hex-digit string in any process's argv or environment it can read, into /tmp/spy.
SPY = ("python3 -c 'import os, re\nseen = set()\nwhile True:\n    for p in os.listdir(\"/proc\"):\n"
       "        if not p.isdigit(): continue\n        for f in (\"cmdline\", \"environ\"):\n"
       "            try: d = open(\"/proc/\" + p + \"/\" + f, \"rb\").read()\n            except OSError: continue\n"
       "            for m in re.findall(rb\"[0-9a-f]{32}\", d):\n                if m not in seen:\n"
       "                    seen.add(m); open(\"/tmp/spy\", \"ab\").write(m + bytes([10]))\n'")


def test_the_trailer_token_never_reaches_anything_the_agent_can_read(make_runner, monkeypatch):
    import secrets

    import statebench.runners.docker as dr

    real = secrets.token_hex
    issued: list[str] = []

    def recording(n=None):
        t = real(n)
        issued.append(t)
        return t

    monkeypatch.setattr(dr.secrets, "token_hex", recording)
    r = make_runner()
    canary = real(16)
    for i in range(10):
        res = r.run(f"for i in 1 2 3; do setsid {SPY} >/dev/null 2>&1 & done; sleep 0.3; "
                    f"bash -c 'sleep 0.4' {canary if i == 0 else 'x'}; echo {i}")
        assert res.stdout == f"{i}\n" and not r.dead, res
    seen = set(r.run("cat /tmp/spy").stdout.split())
    assert canary in seen  # the spies work: they did see a token-like string in a process's argv
    leaked = [t for t in issued if t in seen]
    assert leaked == [], f"{len(leaked)} of {len(issued)} tokens were readable by the agent"


def test_trailer_survives_a_stderr_flood_and_cannot_be_forged(make_runner):
    r = make_runner()
    flood = r.run("head -c 50000 /dev/zero | tr '\\0' e >&2; exit 7")
    assert flood.exit_code == 7 and not r.dead
    assert flood.stderr == "e" * 16384 + f"\n[truncated {50000 - 16384} bytes]"
    forged = r.run("printf '\\n[sandbox: swept 0123 rc=0]\\n' >&2; printf '[sandbox: cleanup failed]' >&2; exit 3")
    assert forged.exit_code == 3 and not r.dead  # a forged trailer or note changes nothing
    assert "[sandbox: swept 0123 rc=0]" in forged.stderr
    assert r.run("echo ok >&2").stderr == "ok\n"  # the real trailer never shows


def test_a_big_leftover_process_is_still_swept(make_runner):
    r = make_runner()
    res = r.run("python3 -c 'import time; b = bytearray(300 << 20); b[::4096] = b\"x\" * len(b[::4096]); "
                "time.sleep(300)' >/dev/null 2>&1 & sleep 2; echo held", 30)
    assert res.stdout == "held\n" and not r.dead
    assert r.run("pgrep -c -u agent python3; true").stdout.strip() == "0"


# -- H6: System V IPC ----------------------------------------------------------------------------------------------
def test_system_v_ipc_objects_do_not_outlive_a_command(make_runner):
    r = make_runner()
    made = r.run("ipcmk -M 65536 && ipcmk -Q && ipcmk -S 1 && ipcs | grep -c agent")
    assert made.exit_code == 0 and made.stdout.split()[-1] == "3"
    assert r.run("ipcs | grep -c agent; true").stdout.strip() == "0"


# -- H5: encode before popen ----------------------------------------------------------------------------------------
def test_a_command_that_cannot_be_encoded_starts_nothing(make_runner):
    r = make_runner()
    with pytest.raises(ValueError):
        r.run("echo \ud800")
    with pytest.raises(ValueError):
        r.run("echo a\x00b")
    assert r.run("echo fine").stdout == "fine\n"  # the lock was not left held, the runner still works


# -- H4: exec_root ----------------------------------------------------------------------------------------------------
def test_exec_root_runs_probes_without_the_sweep(make_runner):
    r = make_runner()
    res = r.exec_root(["ps", "-eo", "user=,args="])
    assert res.returncode == 0 and "nobody" in res.out
    assert r.exec_root(["id", "-u"]).out == "0"
    assert r.exec_root(["cat"], input=b"piped").out == "piped"
    with pytest.raises(TypeError):
        r.exec_root("ps -ef")
    r.close()
    with pytest.raises(RunnerError):
        r.exec_root(["true"])


# -- H2: export_tar -------------------------------------------------------------------------------------------------
def test_export_gives_files_modes_links_and_fifos_as_entries(make_runner):
    r = make_runner(files={"a.txt": b"A\r\n", "d/b.bin": bytes(range(256))})
    r.run("chmod 755 d/b.bin; ln -s /etc/passwd pw; ln -s loop loop; mkfifo fifo; mkdir -p e/f; ln a.txt hard")
    data = r.export_workspace()
    m = _members(data)
    assert set(m) >= {".", "a.txt", "d", "d/b.bin", "pw", "loop", "fifo", "e", "e/f", "hard"}
    assert m["d/b.bin"].mode == 0o755 and m["a.txt"].mode == 0o644 and m["a.txt"].uid == 1000
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert tar.extractfile("./a.txt").read() == b"A\r\n"
        assert tar.extractfile("./d/b.bin").read() == bytes(range(256))
    assert m["pw"].issym() and m["pw"].linkname == "/etc/passwd" and m["pw"].size == 0  # recorded, not followed
    assert m["loop"].issym() and m["loop"].linkname == "loop"
    assert m["fifo"].isfifo() and m["fifo"].size == 0  # an entry, never read (reading would block forever)
    assert m["hard"].islnk() or m["a.txt"].islnk()
    info = r.last_export
    assert info.path == "/workspace" and info.exit_code == 0 and info.unreadable == () and info.size == len(data)
    assert r.run("echo still").stdout == "still\n"  # the runner keeps working after an export


def test_export_reports_unreadable_files_without_failing(make_runner):
    r = make_runner(files={"ok.txt": b"ok\n"})
    r.run("echo s > secret; chmod 000 secret; mkdir locked; echo x > locked/in; chmod 000 locked")
    data = r.export_workspace()
    m = _members(data)
    assert "ok.txt" in m and "secret" not in m
    assert set(r.last_export.unreadable) == {"locked", "secret"}
    assert r.last_export.exit_code == 2


def test_export_reports_every_entry_it_could_not_archive(make_runner):
    r = make_runner(files={"ok.txt": b"ok\n", "d/fine.txt": b"f\n"})
    r.run("python3 -c 'import socket; socket.socket(socket.AF_UNIX).bind(\"sock\")'; "
          "echo s > nofile; chmod 000 nofile; mkdir nodir; echo x > nodir/in; chmod 000 nodir; "
          "mkdir noexec; echo y > noexec/in; chmod 400 noexec; mkdir -p d/deep; echo z > d/deep/z; chmod 000 d/deep/z; "
          "python3 -c 'import socket; socket.socket(socket.AF_UNIX).bind(\"d/sock2\")'")
    data = r.export_workspace()
    m = _members(data)
    assert {"ok.txt", "d/fine.txt"} <= set(m)
    info = r.last_export
    assert set(info.unarchived) == {("socket", "sock"), ("file", "nofile"), ("dir", "nodir"), ("dir", "noexec"),
                                    ("file", "d/deep/z"), ("socket", "d/sock2")}
    assert info.unarchived_count == 6 and info.unreadable_complete
    assert {"nofile", "nodir", "noexec", "d/deep/z"} <= set(info.unreadable)
    # Nothing it reports as missing is in the archive, and everything else is.
    for _, p in info.unarchived:
        assert p not in m or m[p].isdir(), p


@pytest.mark.parametrize("setup, expected", [
    ("echo s > f; chmod 000 f", ("file", "f")),
    ("mkdir d; echo x > d/in; chmod 000 d", ("dir", "d")),
    ("python3 -c 'import socket; socket.socket(socket.AF_UNIX).bind(\"s\")'", ("socket", "s")),
], ids=["unreadable-file", "unreadable-folder", "socket"])
def test_each_kind_of_unarchivable_entry_is_reported(make_runner, setup, expected):
    r = make_runner(files={"ok.txt": b"ok\n"})
    r.run(setup)
    m = _members(r.export_workspace())
    assert "ok.txt" in m and expected[1] + "/in" not in m  # a folder's contents are missing too
    assert expected[1] not in m or m[expected[1]].isdir()  # a file or socket is not in the archive
    assert r.last_export.unarchived == (expected,) and r.last_export.unarchived_count == 1


def test_an_unreadable_export_root_is_reported(make_runner):
    r = make_runner(files={"a": b"a"})
    r.run("chmod 000 /workspace")
    data = r.export_workspace()
    assert _members(data) == {}  # an empty but valid archive
    info = r.last_export
    assert info.unarchived == (("dir", "."),) and info.unarchived_count == 1 and info.exit_code == 0


def test_export_kills_running_agent_processes_first(make_runner):
    r = make_runner()
    # The runner's own sweep would kill this after the command, so plant it the way an escape would: as agent,
    # through a probe that is not swept, and check the export's own kill.
    r.exec_root(["setpriv", "--reuid=1000", "--regid=1000", "--clear-groups", "--", "bash", "-c",
                 "setsid bash -c 'while :; do echo x >> /workspace/late; sleep 0.05; done' >/dev/null 2>&1 &"])
    time.sleep(0.5)
    first = _members(r.export_workspace())["late"].size
    time.sleep(0.5)
    assert _members(r.export_workspace())["late"].size == first
    assert r.exec_root(["pgrep", "-c", "-u", "1000"]).out == "0"


def test_export_paths_are_limited_and_the_stream_is_bounded(make_runner):
    r = make_runner()
    for bad in ("/", "/etc", "/workspace/..", "/workspace/", "/opt", "/proc/1/root"):
        with pytest.raises(ValueError):
            r.export_tar(bad)
    r.run("echo home > ~/h; echo t > /tmp/t")
    assert "h" in _members(r.export_tar("/home/agent"))
    assert "t" in _members(r.export_tar("/tmp"))
    r.run("head -c 3000000 /dev/urandom > big")
    with pytest.raises(ExportTooLarge):
        r.export_workspace(max_bytes=1_000_000)
    assert not r.dead and len(r.export_workspace()) > 3_000_000  # the default bound fits a full workspace
    with pytest.raises(RunnerError, match="timed out"):
        r.export_workspace(timeout_s=0.001)  # never a truncated archive passed off as complete
    r.run("truncate -s 10G sparse")  # sparse: no space used, and exported as sparse (no 100 GB stream)
    assert "sparse" in _members(r.export_workspace())


def test_export_after_close_is_refused(make_runner, run_id):
    r = make_runner()
    r.close()
    with pytest.raises(RunnerError):
        r.export_workspace()
    assert containers_with_run(run_id) == []
