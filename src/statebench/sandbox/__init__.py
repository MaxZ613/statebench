"""The Docker sandbox (``docs/architecture.md``, Sandbox (stage 2)). Host-only: never shipped into any image.

- ``docker_cli``: find and run the docker CLI (argument lists, timeouts, clear errors).
- ``images``: build the pinned agent and grader images, tagged by content hash.
- ``cleanup``: remove containers by label (``python -m statebench.sandbox.cleanup``).

The runner itself is ``statebench.runners.docker.DockerRunner``.
"""

RUN_LABEL = "statebench.run"  # every sandbox container carries statebench.run=<run id>
CONTAINER_LABEL = "statebench.container"  # and a per-container uuid, for removal when the id was never seen
