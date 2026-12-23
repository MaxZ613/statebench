# statebench-grader: the agent image plus the grader core and every task's grading half, nothing else.
# Built by `python -m statebench.sandbox.images`. The build context is made in Python and holds only this file,
# statebench.pth and statebench/{__init__.py, core/*.py, tasks/__init__.py, tasks/<name>/{__init__.py, grading.py}}.
# tests/sandbox/test_images.py proves nothing from runners/, gate/, sandbox/ or any task.py gets in.

# The exact agent image (tag = its content hash), passed in by images.py.
ARG AGENT_IMAGE
FROM ${AGENT_IMAGE}

USER root
COPY --chown=root:root statebench /opt/statebench/statebench
# `python -I` ignores PYTHONPATH, so the package is found through a .pth file in site-packages (which -I still reads).
COPY --chown=root:root statebench.pth /usr/local/lib/python3.12/site-packages/statebench.pth
RUN set -eux; \
    chmod -R a+rX,go-w /opt/statebench; \
    python -I -B -c "import statebench.core.grade_cli"
USER 1000:1000
WORKDIR /
