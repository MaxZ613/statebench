"""Remove sandbox containers by label, never by name or image.

Every sandbox container carries ``statebench.run=<run id>`` (and ``statebench.container=<uuid>``). Close paths call
``remove_containers``; ``python -m statebench.sandbox.cleanup --run ID`` (or ``--all``) sweeps leftovers, for example
after a crash. ``--all`` removes every statebench container on this machine, including ones another run is using.
"""

from __future__ import annotations

import argparse
import sys

from statebench.sandbox import RUN_LABEL
from statebench.sandbox.docker_cli import DockerCLI, DockerError, default_cli


def list_containers(label: str, cli: DockerCLI | None = None) -> list[str]:
    """Ids of every container (running or not) matching a ``docker ps --filter label=...`` expression."""
    cli = cli or default_cli()
    res = cli.run(["ps", "-a", "-q", "--no-trunc", "--filter", f"label={label}"], timeout_s=60)
    return [line for line in res.out.splitlines() if line.strip()]


def remove_ids(ids: list[str], cli: DockerCLI | None = None) -> None:
    """``docker rm -f -v`` the given container ids (an id already gone is not an error)."""
    cli = cli or default_cli()
    if not ids:
        return
    res = cli.run(["rm", "-f", "-v", *ids], timeout_s=120, check=False)
    if res.returncode != 0 and "no such container" not in res.err.lower():
        raise DockerError(f"docker rm failed (exit {res.returncode}): {res.err[-500:]}",
                          returncode=res.returncode, stderr=res.err)


def remove_containers(label: str, cli: DockerCLI | None = None) -> list[str]:
    """Remove every container matching ``label`` (e.g. ``statebench.run=abc``); return the ids removed."""
    ids = list_containers(label, cli)
    remove_ids(ids, cli)
    return ids


def remove_run(run_id: str, cli: DockerCLI | None = None) -> list[str]:
    return remove_containers(f"{RUN_LABEL}={run_id}", cli)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m statebench.sandbox.cleanup",
                                description="Remove statebench sandbox containers by label.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", metavar="ID", help=f"remove containers labelled {RUN_LABEL}=ID")
    g.add_argument("--all", action="store_true", help=f"remove every container labelled {RUN_LABEL}")
    args = p.parse_args(argv)
    try:
        ids = remove_containers(RUN_LABEL if args.all else f"{RUN_LABEL}={args.run}")
    except DockerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"removed {len(ids)} container(s)")
    for i in ids:
        print(i[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
