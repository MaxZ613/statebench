"""Every hardening rule of "Sandbox (stage 2)", each with a test that would fail without it."""

from __future__ import annotations

import json
import time

import pytest

from statebench.sandbox.docker_cli import default_cli

pytestmark = pytest.mark.docker


def _inspect(container_id: str, size: bool = False) -> dict:
    args = ["inspect", *(["--size"] if size else []), container_id]
    return json.loads(default_cli().run(args).out)[0]


def _status(r) -> dict[str, str]:
    out = r.run("cat /proc/self/status").stdout
    return {k: v.strip() for k, _, v in (ln.partition(":") for ln in out.splitlines())}


# -- network ---------------------------------------------------------------------------------------------------------
def test_no_network_tcp_and_dns_both_fail(make_runner):
    r = make_runner()
    py = ("import socket\n"
          "for target in [('1.1.1.1', 53), ('8.8.8.8', 443)]:\n"
          "    s = socket.socket(); s.settimeout(3)\n"
          "    try: s.connect(target); print('CONNECTED', target)\n"
          "    except OSError as e: print('tcp-fail', type(e).__name__)\n"
          "try: print('RESOLVED', socket.getaddrinfo('example.com', 80))\n"
          "except OSError as e: print('dns-fail', type(e).__name__)\n")
    out = r.run(f"python3 -c \"{py}\"").stdout
    assert "CONNECTED" not in out and "RESOLVED" not in out
    assert out.count("tcp-fail") == 2 and "dns-fail" in out
    # Only the loopback interface exists.
    assert r.run("ls /sys/class/net").stdout.split() == ["lo"]
    assert _inspect(r.container_id)["HostConfig"]["NetworkMode"] == "none"


# -- user and privileges ---------------------------------------------------------------------------------------------
def test_not_root_and_no_way_up(make_runner):
    r = make_runner()
    assert r.run("id -u; id -g").stdout.split() == ["1000", "1000"]
    assert r.run("command -v sudo").exit_code != 0
    su = r.run("su -c 'id -u' root </dev/null", 10)
    assert su.exit_code != 0 and "0" not in su.stdout.split()
    # No setuid/setgid program anywhere on the root file system.
    assert r.run("find / -xdev -type f -perm /6000 2>/dev/null").stdout == ""
    # The container's init runs as nobody, out of the agent's reach.
    assert r.run("ps -o user= -p 1").stdout.strip() == "nobody"
    kill = r.run("kill -9 1; echo rc=$?")
    assert "rc=1" in kill.stdout and not r.dead and r.run("echo still").stdout == "still\n"


def test_all_capabilities_dropped(make_runner):
    r = make_runner()
    st = _status(r)
    assert st["CapEff"] == st["CapPrm"] == st["CapBnd"] == st["CapAmb"] == "0000000000000000"
    assert r.run("chown agent /etc/hostname").exit_code != 0
    assert r.run("command -v ping").exit_code != 0  # and a raw socket (what ping needs) is refused:
    raw = r.run("python3 -c 'import socket; socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_ICMP)'")
    assert raw.exit_code != 0 and "PermissionError" in raw.stderr
    assert _inspect(r.container_id)["HostConfig"]["CapDrop"] == ["ALL"]


def test_no_new_privileges(make_runner):
    r = make_runner()
    assert _status(r)["NoNewPrivs"] == "1"
    assert "no-new-privileges" in _inspect(r.container_id)["HostConfig"]["SecurityOpt"]


# -- file systems ----------------------------------------------------------------------------------------------------
def test_read_only_root(make_runner):
    r = make_runner()
    # /var/tmp is world-writable: only the read-only root stops this write.
    res = r.run("touch /var/tmp/x; echo rc=$?; touch /usr/x; echo rc=$?")
    assert res.stdout.split() == ["rc=1", "rc=1"]
    assert "Read-only file system" in res.stderr
    assert r.run("awk '$2==\"/\" {print $4}' /proc/mounts").stdout.split(",")[0] == "ro"
    assert _inspect(r.container_id)["HostConfig"]["ReadonlyRootfs"] is True


def test_tmpfs_size_caps_and_the_host_disk_is_untouched(make_runner):
    r = make_runner(disk_mb=16)
    res = r.run("dd if=/dev/zero of=big bs=1M count=40 2>&1; echo rc=$?; du -m big | cut -f1")
    assert "No space left on device" in res.stdout and "rc=1" in res.stdout
    assert int(res.stdout.split()[-1]) <= 16
    # /tmp and home get disk_mb // 8 each, at least 4 MB.
    for path in ("/tmp", "/home/agent"):
        res = r.run(f"dd if=/dev/zero of={path}/big bs=1M count=10 2>&1; echo rc=$?")
        assert "No space left on device" in res.stdout, path
    mounts = r.run("grep -E ' /(workspace|tmp|home/agent) ' /proc/mounts").stdout
    assert "size=16384k" in mounts and mounts.count("size=4096k") == 2 and mounts.count("tmpfs") >= 3
    info = _inspect(r.container_id, size=True)
    assert info["SizeRw"] < 1024 * 1024  # all those writes went to tmpfs (RAM), none to the container's disk layer
    assert set(info["HostConfig"]["Tmpfs"]) == {"/workspace", "/home/agent", "/tmp", "/dev/shm"}
    assert all("nr_inodes=" in o for o in info["HostConfig"]["Tmpfs"].values())  # B1: inodes capped too
    # After the failure the workspace still works once space is freed.
    assert r.run("rm -f big; echo ok > f; cat f").stdout == "ok\n"


def test_memory_cap_kills_the_hog_and_the_container_survives(make_runner):
    r = make_runner(memory_mb=128, disk_mb=32)
    hc = _inspect(r.container_id)["HostConfig"]
    assert hc["Memory"] == 128 * 1024 * 1024 and hc["MemorySwap"] == hc["Memory"]  # no swap
    res = r.run("python3 -c 'b = bytearray(400 * 1024 * 1024); b[::4096] = b\"x\" * len(b[::4096]); print(\"ALLOC\")'",
                60)
    assert "ALLOC" not in res.stdout
    assert res.exit_code == 137 and not res.timed_out  # SIGKILL from the OOM killer
    # The OOM killer picks the hog, not the tiny nobody-owned init: the container lives on and keeps working.
    assert not r.dead and r.is_running()
    assert r.run("echo alive").stdout == "alive\n"


def test_pid_cap_stops_a_fork_bomb_and_never_hangs(make_runner):
    r = make_runner(pids=64)
    assert _inspect(r.container_id)["HostConfig"]["PidsLimit"] == 64
    count = r.run("python3 -c '\nimport os, time\nn = 0\nwhile True:\n    try: pid = os.fork()\n    except OSError as e:"
                  " print(n, e.errno); break\n    if pid == 0: time.sleep(60); os._exit(0)\n    n += 1\n'", 30)
    n, errno = count.stdout.split()
    assert int(n) < 64 and errno == "11"  # EAGAIN: the cap, not memory
    assert r.run("pgrep -c -u agent python3; true").stdout.strip() == "0"  # the forked children were swept
    baseline = r.run("pgrep -c -u agent").stdout.strip()  # this command's own processes
    t = time.monotonic()
    bomb = r.run("bomb() { bomb | bomb & }; bomb", 5)
    assert time.monotonic() - t < 45  # bounded by the timeout, the room wait and the sweep: never a hang
    assert "cleanup failed" not in bomb.stderr and not r.dead
    # The sweep killed the bomb; its zombies may hold pid slots for a moment. The next command either runs or says
    # clearly that it could not start (never an empty, silent result). Poll with a deadline.
    deadline = time.monotonic() + 30
    while True:
        res = r.run("echo alive")
        if res.stdout == "alive\n":
            break
        assert res.exit_code == 125 and "[sandbox: could not start the command" in res.stderr, res
        assert time.monotonic() < deadline, "the pid cap never freed up"
    assert not r.dead
    assert r.run("pgrep -c -u agent").stdout.strip() == baseline  # nothing of the bomb is left


def test_cpu_cap_is_recorded(make_runner):
    r = make_runner(cpus=1.5)
    assert _inspect(r.container_id)["HostConfig"]["NanoCpus"] == 1_500_000_000
    assert r.run("nproc").exit_code == 0


def test_sleep_past_timeout_is_killed_and_leaves_nothing(make_runner):
    r = make_runner()
    res = r.run("sleep 100 & sleep 100", 1)
    assert res.timed_out and res.exit_code == 124
    ps = r.run("ps -eo user=,args=").stdout.splitlines()
    assert [ln for ln in ps if "sleep 100" in ln] == []
    # Only the nobody-owned init and its sleep, plus this ps and its wrapper.
    others = [ln for ln in ps if not ln.startswith("nobody") and "ps -eo" not in ln and "statebench-cmd" not in ln]
    assert others == []


def test_labels_and_full_hardening_in_inspect(make_runner, run_id):
    r = make_runner()
    hc = _inspect(r.container_id)
    cfg, host = hc["Config"], hc["HostConfig"]
    assert cfg["User"] == "65534:65534" and cfg["Labels"]["statebench.run"] == run_id
    assert host["Init"] is True and host["PidsLimit"] == 256 and host["LogConfig"]["Type"] == "none"
    assert host["Privileged"] is False and not host.get("Binds")
    # Only what the root wrapper needs; the agent's processes get none of it (test_all_capabilities_dropped).
    assert sorted(c.removeprefix("CAP_") for c in host["CapAdd"]) == ["KILL", "SETGID", "SETPCAP", "SETUID"]
    assert "size=32m,nr_inodes=4096" in host["Tmpfs"]["/dev/shm"]  # a capped tmpfs, not --shm-size
    assert {u["Name"]: u["Hard"] for u in host["Ulimits"]} == {"core": 0}
    assert cfg["Image"].startswith("sha256:")  # started by image id, not by a tag that could move
