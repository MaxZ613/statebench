"""The release gate's Docker path: the in-container leak check (stage 2 part). Host only.

**Leak check, after ``reset`` (files written, setup run).** Everything is read as data on the host; nothing from the
container is executed or unpacked to disk:
- the container's configured environment (``docker inspect``: the image's ``ENV`` and anything passed with ``-e``);
- every live process: its command line and environment, read by ``PROBE`` (our own script, run by ``exec_root``; it
  drops to each process's own uid in a child first, because root in the sandbox has no ``CAP_SYS_PTRACE``);
- ``/dev/shm`` (names, link targets, file bytes) and ``/dev/mqueue`` (names), read by ``PROBE`` as uid 1000, links
  never followed, FIFOs never opened;
- ``user.*`` extended attributes (names and values) of everything under ``/workspace``, ``/home/agent``, ``/tmp`` and
  ``/dev/shm`` (``PROBE``, as uid 1000, links not followed; ``tar`` does not archive them);
- ``/workspace``, ``/home/agent`` and ``/tmp`` through ``export_tar``: every entry's path, link targets and the bytes
  of regular files, read with ``tarfile`` from memory; plus the names of entries the export could not archive.

**A check that could not look fails the row** (``ProbeError``), never passes: an entry the agent's uid can't read
(the export's ``unarchived`` list, or the probe's), a capped listing, a file larger than ``MAX_SCAN_BYTES`` (a 1 TiB
sparse file fits in a small archive; reading only its first bytes would miss an answer at the end), a process whose
command line or environment can't be read. Not searched (contract note): metadata such as mtimes, sizes and modes.
Git loose objects are also searched decompressed (capped), and a git pack fails the row (``gate.gitscan``).
The local runner's equivalent is ``runner._scan_tree``; keep the place names of both in step.
"""

from __future__ import annotations

import base64
import io
import json
import tarfile

from statebench.gate.gitscan import git_haystacks
from statebench.runners.docker import DockerRunner

MAX_SCAN_BYTES = 16 * 1024 * 1024  # per file (the same cap as the local scan); bigger fails the row
PROBE_CAP = 1024 * 1024  # per process environment or command line, per /dev/shm file, per xattr value
EXPORTED = (("/workspace", "workspace"), ("/home/agent", "home"), ("/tmp", "tmp"))
XATTR_ROOTS = ("/workspace", "/home/agent", "/tmp", "/dev/shm")

# Run as root by exec_root (`python3 -I -S`, cwd /). Prints one JSON object. Root here holds only KILL, SETUID, SETGID
# and SETPCAP, so each read happens in a forked child that first becomes the owner of what it reads. Anything it
# can't read goes into "problems" (the host then fails the row).
PROBE = r'''
import base64, json, os, stat, sys
CAP = int(sys.argv[1])
XROOTS = sys.argv[2].split(":")
me = os.getpid()

def b64(data):
    return base64.b64encode(data).decode()

def as_user(uid, gid, fn):
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r)
            os.setgroups([])
            os.setresgid(gid, gid, gid)
            os.setresuid(uid, uid, uid)
            data = json.dumps(fn()).encode()
            view = memoryview(data)
            while view:
                view = view[os.write(w, view):]
        finally:
            os._exit(0)
    os.close(w)
    chunks = []
    while True:
        c = os.read(r, 1 << 16)
        if not c:
            break
        chunks.append(c)
    os.close(r)
    os.waitpid(pid, 0)
    return json.loads(b"".join(chunks) or b"null")

def read_capped(path, regular_only=True):
    # (base64 data, problem): problem is "unreadable" or "too_large" (never a silent partial read).
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None, "unreadable"
    try:
        st = os.fstat(fd)
        if regular_only and not stat.S_ISREG(st.st_mode):
            return None, "not_regular"
        if regular_only and st.st_size > CAP:
            return None, "too_large"
        out = b""
        while True:
            c = os.read(fd, 1 << 16)
            if not c:
                break
            out += c
            if len(out) > CAP:
                return None, "too_large"
        return b64(out), None
    except OSError:
        return None, "unreadable"
    finally:
        os.close(fd)

procs = []
for p in sorted((p for p in os.listdir("/proc") if p.isdigit()), key=int):
    if int(p) == me:
        continue
    try:
        with open("/proc/" + p + "/status") as f:
            ids = {line.split(":")[0]: line.split()[1] for line in f if line.startswith(("Uid:", "Gid:"))}
    except OSError:
        continue  # gone meanwhile
    uid, gid = int(ids["Uid"]), int(ids["Gid"])
    def look(p=p):
        out = {}
        for what in ("cmdline", "environ"):
            data, problem = read_capped("/proc/" + p + "/" + what, regular_only=False)
            out[what] = data
            if problem:
                out[what + "_problem"] = problem
        return out
    got = look() if uid == 0 else as_user(uid, gid, look)
    procs.append({"pid": int(p), "uid": uid, **(got or {"cmdline": None, "environ": None})})

def walk_user():
    dev, xattrs, problems = [], [], []
    def entries(top):
        # (path, mode) for top and everything below it, links not followed; unlistable folders are problems.
        try:
            yield top, os.lstat(top).st_mode
        except OSError:
            problems.append([top, "unreadable"])
            return
        stack = [top]
        while stack:
            d = stack.pop()
            try:
                names = sorted(os.listdir(d))
            except OSError:
                problems.append([d, "unreadable"])
                continue
            for n in names:
                full = d + "/" + n
                try:
                    m = os.lstat(full).st_mode
                except OSError:
                    problems.append([full, "unreadable"])
                    continue
                yield full, m
                if stat.S_ISDIR(m):
                    stack.append(full)
    for top in ("/dev/shm", "/dev/mqueue"):
        for full, m in entries(top):
            if full == top:
                continue
            e = {"path": b64(os.fsencode(full)), "type": "dir" if stat.S_ISDIR(m) else "link" if stat.S_ISLNK(m)
                 else "file" if stat.S_ISREG(m) else "other"}
            if stat.S_ISLNK(m):
                try:
                    e["target"] = b64(os.fsencode(os.readlink(full)))
                except OSError:
                    problems.append([full, "unreadable"])
            elif stat.S_ISREG(m) and top == "/dev/shm":
                e["data"], problem = read_capped(full)
                if problem:
                    problems.append([full, problem])
            elif stat.S_ISREG(m):  # a POSIX message queue: its file is "QSIZE:<bytes queued> ..."
                data, problem = read_capped(full)
                text = base64.b64decode(data).decode("ascii", "replace") if data else ""
                if problem or not text.startswith("QSIZE:0 "):
                    problems.append([full, problem or "messages_queued"])
            dev.append(e)
    for top in XROOTS:
        for full, m in entries(top):
            try:
                names = os.listxattr(full, follow_symlinks=False)
            except OSError:
                if stat.S_ISLNK(m):
                    continue
                problems.append([full, "xattrs_unreadable"])
                continue
            for name in names:
                try:
                    value = os.getxattr(full, name, follow_symlinks=False)
                except OSError:
                    problems.append([full, "xattrs_unreadable"])
                    continue
                if len(value) > CAP:
                    problems.append([full, "too_large"])
                    continue
                xattrs.append({"path": b64(os.fsencode(full)), "name": b64(os.fsencode(name)), "value": b64(value)})
    return {"dev": dev, "xattrs": xattrs, "problems": [[b64(os.fsencode(p)), why] for p, why in problems]}

sysv = []  # SysV IPC objects (shared memory, message queues, semaphores) can hold data; none should exist
for kind in ("shm", "msg", "sem"):
    try:
        with open("/proc/sysvipc/" + kind) as f:
            if len(f.read().strip().splitlines()) > 1:
                sysv.append(kind)
    except OSError:
        sysv.append(kind + " unreadable")

print(json.dumps({"procs": procs, "sysv": sysv, "user": as_user(1000, 1000, walk_user)}))
'''


class ProbeError(RuntimeError):
    """A leak probe could not look everywhere (the check then fails rather than pass silently)."""


def _b64(value: str | None) -> bytes:
    return base64.b64decode(value) if value else b""  # "" is a real empty value (an empty environment)


def _text(value: str) -> str:
    return _b64(value).decode("utf-8", "surrogateescape")


def tar_haystacks(archive: bytes, label: str) -> dict[str, bytes]:
    """Haystacks for one exported archive, read from memory as data: entry paths, link targets, file bytes. Same
    place names as the local scan (``"<label> path <rel>"``, ``"<label> file <rel>"``, ``"<label> link target
    <rel>"``). A file larger than ``MAX_SCAN_BYTES`` raises ``ProbeError``."""
    out: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for m in tar:
            rel = m.name
            while rel.startswith("./"):
                rel = rel[2:]
            rel = rel.rstrip("/")
            if rel in ("", "."):
                continue
            out[f"{label} path {rel}"] = rel.encode("utf-8", "surrogateescape")
            if m.issym() or m.islnk():
                out[f"{label} link target {rel}"] = m.linkname.encode("utf-8", "surrogateescape")
            elif m.isreg():
                if m.size > MAX_SCAN_BYTES:
                    raise ProbeError(f"{label} file {rel}: {m.size} bytes, past the scan cap of {MAX_SCAN_BYTES}")
                f = tar.extractfile(m)
                if f is not None:
                    data = f.read()
                    out[f"{label} file {rel}"] = data
                    out.update(git_haystacks(rel, data, label, MAX_SCAN_BYTES))  # loose objects inflated; packs fail
    return out


def probe_haystacks(runner: DockerRunner) -> dict[str, bytes]:
    """Container environment, process command lines and environments, /dev/shm, /dev/mqueue, user xattrs."""
    out: dict[str, bytes] = {}
    res = runner.cli.run(["inspect", "--format", "{{json .Config.Env}}", runner.container_id], timeout_s=60)
    out["container env"] = "\n".join(json.loads(res.out) or []).encode("utf-8", "surrogateescape")
    res = runner.exec_root(["/usr/local/bin/python3", "-I", "-S", "-c", PROBE, str(PROBE_CAP), ":".join(XATTR_ROOTS)],
                           timeout_s=120)
    if res.returncode != 0:
        raise ProbeError(f"the probe failed (exit {res.returncode})")
    data = json.loads(res.stdout)
    for p in data["procs"]:
        if p.get("cmdline") is None or p.get("environ") is None:  # a check that could not look must not pass
            raise ProbeError(f"process {p['pid']} (uid {p['uid']}): command line or environment unreadable")
        out[f"process {p['pid']} cmdline"] = _b64(p.get("cmdline"))
        out[f"process {p['pid']} environ"] = _b64(p.get("environ"))
    if data.get("sysv") != []:
        raise ProbeError(f"SysV IPC objects exist after setup ({data.get('sysv')}): their contents can't be checked")
    user = data.get("user")
    if not isinstance(user, dict):
        raise ProbeError("the uid-1000 walk gave no result")
    if user["problems"]:
        path, why = user["problems"][0]
        raise ProbeError(f"{len(user['problems'])} entries could not be checked, e.g. {_text(path)!r}: {why}")
    for e in user["dev"]:
        path = _text(e["path"])
        out[f"dev path {path}"] = _b64(e["path"])
        if "target" in e:
            out[f"dev link target {path}"] = _b64(e["target"])
        if e.get("data") is not None:
            out[f"dev file {path}"] = _b64(e["data"])
    for x in user["xattrs"]:
        place = f"xattr {_text(x['path'])} {_text(x['name'])}"
        out[place + " name"] = _b64(x["name"])
        out[place] = _b64(x["value"])
    return out


def export_haystacks(runner: DockerRunner, path: str, label: str) -> dict[str, bytes]:
    """One exported folder as haystacks. Anything the export could not archive (unreadable files or folders,
    sockets: names only) fails the row, except that a socket's name is still searched."""
    out = tar_haystacks(runner.export_tar(path), label)
    info = runner.last_export
    if info is None:
        raise ProbeError(f"export of {path} gave no listing")
    for kind, rel in info.unarchived:
        out[f"{label} path {rel}"] = rel.encode("utf-8", "surrogateescape")  # the name is still data we can search
    hidden = [(k, r) for k, r in info.unarchived if k != "socket"]
    hidden += [("tar could not read", r) for r in getattr(info, "unreadable", ())]  # tar's own complaints too
    if hidden or info.unarchived_count > len(info.unarchived) or not getattr(info, "unreadable_complete", True):
        example = hidden[0] if hidden else ("?", "(listing capped)")
        raise ProbeError(f"{info.unarchived_count} entries under {path} could not be read for the leak check, "
                         f"e.g. {example[1]!r} ({example[0]})")
    return out


def container_haystacks(runner: DockerRunner) -> dict[str, bytes]:
    """Everything the agent could find in its container after setup (see the module docstring)."""
    out = probe_haystacks(runner)  # first: the exports kill every agent process (none should be left anyway)
    for path, label in EXPORTED:
        out.update(export_haystacks(runner, path, label))
    return out
