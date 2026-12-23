"""Grader portability: the grading path loads only the standard library, statebench.core and the task's grading.py.

Runs in ``python -I`` (no PYTHONPATH, no user site, no cwd on sys.path), imports the CLI and the fake task's grading
module, grades a workspace end to end (so lazy imports count too), then checks every module in ``sys.modules``.
"""

import json
import subprocess
import sys
import textwrap

from tests.core._helpers import FAKE_TASK, SRC, make_instance, materialize, write_fake_task

PROBE = textwrap.dedent('''
    import json, sys
    src, fake_dir, inst_file, ws, out = sys.argv[1:6]
    sys.path.insert(0, src)
    import statebench.tasks
    statebench.tasks.__path__.append(fake_dir)
    import statebench.core.grade_cli as cli
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):  # the fake grading module prints at import time
        import statebench.tasks.%(task)s.grading
    code = cli.main(["--task", "%(task)s", "--instance", inst_file, "--workspace", ws, "--out", out])
    def allowed(name):
        top = name.split(".")[0]
        if top in sys.stdlib_module_names or name == "__main__":
            return True
        if name in ("statebench", "statebench.core", "statebench.tasks"):
            return True
        if name.startswith("statebench.core."):
            return True
        # the task's grading half only (and its package marker), never its host half
        return name in ("statebench.tasks.%(task)s", "statebench.tasks.%(task)s.grading")
    bad = sorted(m for m in sys.modules if not allowed(m))
    print(json.dumps({"code": code, "bad": bad,
                      "flags": [sys.flags.isolated, sys.flags.ignore_environment, sys.flags.no_user_site]}))
''') % {"task": FAKE_TASK}


def test_grading_path_imports_only_stdlib_core_and_task_grading(tmp_path):
    fake = tmp_path / "fake tasks"
    write_fake_task(fake)
    inst = make_instance()
    ws = materialize(inst, tmp_path / "work space")
    (ws / "answer.txt").write_bytes(b"42")
    inst_file = tmp_path / "inst.json"
    inst_file.write_text(inst.to_json(), encoding="utf-8")
    p = subprocess.run(
        [sys.executable, "-I", "-c", PROBE, str(SRC), str(fake), str(inst_file), str(ws), str(tmp_path / "snap")],
        capture_output=True, text=True, timeout=60, cwd=str(tmp_path),
    )
    assert p.returncode == 0, p.stderr
    result_line, report_line = p.stdout.strip().splitlines()  # the CLI's one line, then the probe's
    report = json.loads(report_line)
    assert report["flags"] == [1, 1, 1]
    assert report["code"] == 0
    assert json.loads(result_line)["reward"] == 1.0  # the whole path really ran
    assert report["bad"] == [], f"grading path loaded non-portable modules: {report['bad']}"
