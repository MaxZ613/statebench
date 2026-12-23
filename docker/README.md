# The sandbox images

Two images, both built from files in this folder by one command:

```
.venv/Scripts/python.exe -m statebench.sandbox.images            # build whatever is missing, print tags and ids
.venv/Scripts/python.exe -m statebench.sandbox.images --no-cache # rebuild both from scratch
```

The first build needs the network once and takes about 12 seconds: Docker fetches the base image (if not already
pulled) and four Debian packages. After that, nothing is ever downloaded: tests and episodes start containers with
`--pull never`. `--no-cache` tells Docker to ignore its saved build steps and redo every step (including the package
download); use it only to prove the images still build from nothing.

## What each image is for

- **statebench-agent** (`agent.Dockerfile`): the agent's whole world. Debian 12 slim with Python 3.12, plus bash,
  coreutils, git, sqlite3, gawk and procps. No compilers, no curl or wget, no setuid programs (every setuid/setgid bit
  is stripped, so `su` can't work). A user `agent` (uid/gid 1000, home `/home/agent`). `GIT_EDITOR=true` is set (the image has
  no editor), so `git merge` and `git revert` without `-m` take git's prepared message, and a plain `git commit`
  without `-m` fails at once ("empty commit message") instead of hanging. It holds **no statebench code**,
  so an agent can't read the grader.
- **statebench-grader** (`grader.Dockerfile`): built `FROM` the exact agent image, plus the grader core
  (`statebench/core`) and every task's grading half (`tasks/<name>/__init__.py` and `grading.py`) under
  `/opt/statebench`, found by Python through a `statebench.pth` file (so `python -I` still sees it). Nothing from
  `runners/`, `gate/`, `sandbox/` or any `task.py`.

Neither image has a network at run time: the runner always starts containers with `--network none`.

## Tags

Each tag is a content hash: a fingerprint computed from the Dockerfile and every file copied in (and, for the grader,
the agent tag). Change a byte, get a new tag; change nothing, get the same tag on any machine. `ensure_images()`
builds only when a tag is missing. The build context is a tar made in Python from exactly those files, so nothing else
in the repo can get in. Old tags are not deleted automatically; remove them with
`docker image rm statebench-agent:<old hash>` when you like.

## How the base was chosen

- Base: `python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64`.
  The part after `@` is a **digest**: a fingerprint of one exact published image. A name like `python:3.12-slim` can
  point at a newer image tomorrow; a digest never changes, so a rebuild can't silently pick up a different base. This
  is the digest Docker Hub served on **2026-12-13** (image created 2026-11-24, Debian 12, Python 3.12.16).
- Debian packages come from `snapshot.debian.org`, Debian's archive of the package lists exactly as they were at a
  given moment. We use `20261123T000000Z`, the moment the base itself was built from (named in the base's own apt
  sources), so a rebuild installs the same package versions. apt still checks Debian's signatures.
- To move to a newer base: `docker pull python:3.12-slim-bookworm`, read its digest with
  `docker image inspect python:3.12-slim-bookworm --format "{{json .RepoDigests}}"`, put it in `agent.Dockerfile`,
  set `DEBIAN_SNAPSHOT` to the date in that image's `/etc/apt/sources.list.d/debian.sources`, and update this file.
  The tags change by themselves.

## Leftover containers

Every sandbox container carries the label `statebench.run=<run id>` and is removed when its runner closes, also on
errors and Ctrl-C. If a crash leaves some behind:

```
docker ps -a --filter label=statebench.run                       # list them
.venv/Scripts/python.exe -m statebench.sandbox.cleanup --run ID  # remove one run's containers
.venv/Scripts/python.exe -m statebench.sandbox.cleanup --all     # remove every statebench container (also running ones)
```
