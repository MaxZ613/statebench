# statebench-agent: the agent's whole world. Holds NO statebench code (tests/sandbox/test_images.py proves it).
# Built by `python -m statebench.sandbox.images`; the build context holds this file only.
# No "# syntax=" line on purpose: it would make BuildKit download a frontend image.

# python:3.12-slim-bookworm, pinned by its multi-arch index digest (pulled 2026-12-13; see docker/README.md).
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

# Debian packages come from the snapshot the base image itself was built from (its sources.list names it), so a
# rebuild installs the same package versions. bash and coreutils are already in the base.
# Then, as defence in depth (the runner also sets no-new-privileges): strip every setuid/setgid bit, so `su` can't
# work; and add the user `agent` (uid/gid 1000).
ARG DEBIAN_SNAPSHOT=20261123T000000Z
RUN set -eux; \
    printf '%s\n' \
      "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT} bookworm main" \
      "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT} bookworm-updates main" \
      "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT} bookworm-security main" \
      > /etc/apt/sources.list; \
    rm -f /etc/apt/sources.list.d/debian.sources; \
    apt-get update; \
    apt-get install -y --no-install-recommends git sqlite3 gawk procps; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/* /var/cache/debconf/*-old /var/log/apt /var/log/dpkg.log; \
    find / -xdev -type f -perm /6000 -exec chmod a-s {} +; \
    groupadd --gid 1000 agent; \
    useradd --uid 1000 --gid 1000 --home-dir /home/agent --create-home --shell /bin/bash agent; \
    mkdir -p /workspace; \
    chown agent:agent /workspace

# GIT_EDITOR=true: the image has no editor, so `git merge`/`revert` without -m would hang or fail. `true` accepts
# git's prepared message unchanged; a plain `git commit` without -m fails at once (empty message). git checks GIT_EDITOR first (and uses it for the rebase todo list too),
# so EDITOR and VISUAL are not needed.
# PYTHONDONTWRITEBYTECODE=1 (s5h-i1 review B1): Python checks a cached .pyc only by the source's mtime in whole seconds
# and its size. A `git bisect run` step checks out a same-size edit (a number of the same width, `<=` for `>=`) within
# the same second, so without this the old bytecode runs and the step reports the previous commit's output. It also
# keeps stray __pycache__ files (hidden by a repo's .gitignore) out of the graded work tree.
ENV HOME=/home/agent \
    LC_ALL=C.UTF-8 \
    GIT_TERMINAL_PROMPT=0 \
    GIT_EDITOR=true \
    PYTHONDONTWRITEBYTECODE=1

USER 1000:1000
WORKDIR /workspace
CMD ["sleep", "infinity"]
