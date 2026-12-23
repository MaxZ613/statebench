"""A recorder, not a check: prints the per-episode overhead (container start + files + one setup command + one
command + close), median of 10 runs. Run with ``-rP`` to see the line. It fails only if an episode itself fails."""

from __future__ import annotations

import statistics
import time

import pytest

from statebench.runners.docker import DockerRunner
from tests.sandbox._helpers import inst

pytestmark = pytest.mark.docker


def test_record_episode_overhead_median_of_10(images, run_id, labels):
    instance = inst(files={"a.txt": b"1\n2\n", "dir/b.txt": b"x\n"}, setup=["echo ready > setup.log"])
    times = []
    for _ in range(10):
        t = time.perf_counter()
        with DockerRunner(instance, images=images, run_id=run_id, labels=labels) as r:
            res = r.run("cat a.txt setup.log")
        times.append(time.perf_counter() - t)
        assert res.stdout == "1\n2\nready\n"
    print(f"episode overhead: median {statistics.median(times):.3f} s, min {min(times):.3f} s, "
          f"max {max(times):.3f} s, all {[round(x, 3) for x in times]}")
