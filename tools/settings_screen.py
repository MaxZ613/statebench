"""The settings_move screen: which kinds of line the wrong episodes lost, and the mix of forms to keep.

    .venv/Scripts/python.exe tools/settings_screen.py runs/<run id> [runs/<second run id> ...] [--out FILE]

Several run folders count as one screen (its first 20 episodes and the other 60). The rules are fixed in
``docs/research/settings-move-design.md`` ("Getting the difficulty without endless tuning").

- **Replay:** the recorded commands of every wrong episode run again in a fresh sandbox container, four at a time. The
  replay counts only if it ends as recorded (the same reward and first failed check or violation) and was exported. ``settings.json`` comes back as data: read from the exported
  archive in memory, parsed with ``core.jsonsafe``, never run and never written to disk.
- **Lost:** an episode lost a kind if any value that a line of that kind decides is wrong. A passed episode lost none.
- **Explained by no kind:** a wrong episode that lost nothing (another mistake, no readable file, a changed old file).
- **Another mistake:** a wrong episode explained by no kind, or with other wrong values as well (every duration in
  milliseconds, say). It says nothing about a kind, so it counts for none; it is a failure in every mix.
- **Live:** lost in 6 or more of 80 scored episodes, one per seed of the screen (100-179, or 300-379 for a repeat).
  With any other seeds only the counts are printed.
- **The mix:** for every set of live forms, count the episodes that lost none of the set, nor any junk or repeat kind.
  Episodes with another mistake never count. The set nearest 58% wins; on a tie the larger one, then the first by name. Outside 40-75%: drop the task.
- **No decision** is printed while a replay did not match, or when most wrong episodes have wrong values no kind explains.

``--out`` writes the same results as JSON. Needs Docker when an episode is wrong; makes no model call.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import os
import sys
import tarfile
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from statebench.core import jsonsafe  # noqa: E402
from statebench.env import Env  # noqa: E402
from statebench.eval.feedback_env import ran_command  # noqa: E402
from statebench.eval.run import ResumeError, latest_lines, read_episodes  # noqa: E402
from statebench.runners.docker import ContainerDead, ExportOOM, ExportTimeout, ExportTooLarge  # noqa: E402
from statebench.tasks.settings_move import grading, task  # noqa: E402

SCREENS = (range(100, 180), range(300, 380))  # the design's seeds: the screen, and its one repeat
SCREEN = 80  # scored episodes the live rule and the mix are meant for
LIVE = 6
TARGET, LOWEST, HIGHEST = 58, 40, 75  # percent
REPLAYS = 4
ALWAYS = (*task.JUNK, task.REPEAT)  # these kinds stay in every mix


class ScreenError(Exception):
    """The folders are not one settings_move run this script can judge."""


@dataclass
class Episode:
    seed: int
    attempt: int
    passed: bool
    category: str = "pass"
    run_dir: str = ""
    replayed: bool = True  # False: the replay failed or got another reward, so what was lost is unknown
    note: str = ""
    lost: list[str] = field(default_factory=list)
    others_wrong: int = 0  # wrong values that no odd line decides

    @property
    def other_mistake(self) -> bool:
        return not self.passed and (not self.lost or self.others_wrong > 0)

    @property
    def name(self) -> str:
        return f"{self.seed}" + (f" (attempt {self.attempt})" if self.attempt else "")


# -- one episode ----------------------------------------------------------------------------------------------------


class _ReplayEnv(Env):
    """Keeps the bytes of ``settings.json`` when the episode is graded."""

    settings: bytes | None = None
    note = ""
    exported = False

    def _grade_workspace(self, runner: Any, instance: Any, *, keep: bool = False) -> Any:
        try:
            self.settings, self.note = settings_bytes(runner.export_tar("/workspace"))
            self.exported = True
        except (ContainerDead, ExportOOM, ExportTimeout, ExportTooLarge) as exc:
            self.note = f"no export ({type(exc).__name__})"
        return super()._grade_workspace(runner, instance, keep=keep)


def settings_bytes(archive: bytes) -> tuple[bytes | None, str]:
    """(the bytes of settings.json, or None and why), from an exported archive held in memory."""
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            for m in tar:
                if m.name.removeprefix("./") != grading.SETTINGS_PATH:
                    continue
                if not m.isreg():
                    return None, "settings.json is not a regular file"
                if m.size > jsonsafe.MAX_BYTES:
                    return None, "settings.json is too large"
                f = tar.extractfile(m)
                return (f.read(), "") if f is not None else (None, "settings.json can't be read")
    except (tarfile.TarError, OSError, ValueError) as exc:
        return None, f"the archive can't be read ({type(exc).__name__})"
    return None, "no settings.json"


def losses(settings: dict[str, Any], seed: int) -> tuple[list[str], int]:
    """(the kinds lost, how many wrong values no odd line decides)."""
    answer, facts = task.answer(seed), task.facts(seed)

    def wrong(shop: str, name: str) -> bool:
        got = settings.get(shop)
        if not isinstance(got, dict) or name not in got:
            return True
        value, right = grading.plain(got[name]), answer[shop][name]
        return type(value) is not type(right) or value != right

    def extra(shop: str) -> set[str]:
        got = settings.get(shop)
        return set(got) - set(answer[shop]) if isinstance(got, dict) else set()

    lost = {f.kind for f in facts if wrong(f.shop, f.setting)
            or (f.extra_name and f.extra_name in extra(f.shop))}
    decided = {(f.shop, f.setting) for f in facts}
    typos = {(f.shop, f.extra_name) for f in facts if f.extra_name}
    others = sum(wrong(shop, name) for shop in answer for name in answer[shop] if (shop, name) not in decided)
    others += sum((shop, name) not in typos for shop in answer for name in extra(shop))
    others += len(set(settings) - set(answer))
    return [k for k in (*task.ALL_FORMS, *ALWAYS) if k in lost], others


def same_end(recorded: str, result: Any) -> bool:
    """Did the replay end as recorded? A dead container also scores 0, so the reward alone does not say. A recorded limit
    or plain ``fail`` names no check, so there only the reward is compared."""
    if (result.reward == 1.0) != (recorded == "pass"):
        return False
    if not recorded.startswith(("check:", "violation:")):
        return True
    violations = [v.name for v in result.violations]
    failed = [c.name for c in result.checks if not c.passed]
    return recorded == (f"violation:{violations[0]}" if violations else f"check:{failed[0]}" if failed else "fail")


def replay(images: Any, episode: Episode, labels: dict[str, str] | None = None) -> Episode:
    """Fill in what a wrong episode lost."""
    path = os.path.join(episode.run_dir, "trajectories", f"{task.NAME}-{episode.seed}-{episode.attempt}.json")
    try:
        with open(path, encoding="utf-8") as f:
            steps = json.load(f)["env"]["steps"]
        with _ReplayEnv(task.NAME, images=images, labels=labels) as env:
            env.reset(episode.seed)
            for step in steps:
                if ran_command(step) and env.step(step["action"])[1]:
                    break
            result = env.grade()
            data, note, exported = env.settings, env.note, env.exported
    except Exception as exc:  # noqa: BLE001 - one episode that can't be replayed is reported, not fatal
        episode.replayed, episode.note = False, f"replay failed ({type(exc).__name__})"
        return episode
    if not exported:
        episode.replayed, episode.note = False, f"replay failed ({note or 'never exported'})"
        return episode
    if not same_end(episode.category, result):
        episode.replayed, episode.note = False, "the replay ended in another way"
        return episode
    if data is None:
        episode.note = note
        return episode
    try:
        settings = jsonsafe.parse_object(data)
    except jsonsafe.JsonProblem as problem:
        episode.note = f"settings.json: {problem.reason}"
        return episode
    episode.lost, episode.others_wrong = losses(settings, episode.seed)
    return episode


# -- the run folders -----------------------------------------------------------------------------------------------


def load(run_dirs: list[str]) -> tuple[dict[str, Any], list[Episode], int]:
    """(the runs' shared set-up, the scored episodes, how many are unscored)."""
    setup: dict[str, Any] | None = None
    episodes: dict[tuple[int, int], Episode] = {}
    unscored = 0
    for run_dir in run_dirs:
        try:
            with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
                config = json.load(f)
            lines = latest_lines(read_episodes(run_dir))
        except (OSError, ValueError, KeyError, ResumeError) as exc:
            raise ScreenError(f"{run_dir} is not a run folder ({type(exc).__name__})") from None
        if config.get("tasks") != [task.NAME] or config.get("split") != "dev":
            raise ScreenError(f"{run_dir} is not a dev run of {task.NAME} alone")
        mine = {k: config.get(k) for k in ("agent", "effort", "max_tokens")}
        if setup not in (None, mine):
            raise ScreenError(f"{run_dir} has another agent, effort or token limit than the first folder")
        setup = mine
        for ln in lines:
            key = (ln["seed"], ln["attempt"])
            if key in episodes:
                raise ScreenError(f"seed {key[0]} attempt {key[1]} is in two of the folders")
            if not ln["scored"]:
                unscored += 1
                continue
            if ln["grader_version"] != grading.GRADER_VERSION:
                raise ScreenError(f"{run_dir} was graded by {ln['grader_version']}, this checkout has "
                                  f"{grading.GRADER_VERSION}: the data may differ")
            episodes[key] = Episode(*key, ln["reward"] == 1.0, ln["category"], run_dir)
    if not episodes:
        raise ScreenError("no scored episode")
    return setup or {}, [episodes[k] for k in sorted(episodes)], unscored


# -- the rules -----------------------------------------------------------------------------------------------------


def choose_mix(live_forms: list[str], known: list[Episode]) -> dict[str, Any]:
    """The design's rule over the episodes whose losses are known."""
    base = [set(e.lost) for e in known if not e.other_mistake and not set(e.lost) & set(ALWAYS)]
    total = len(known)
    best = None
    for size in range(len(live_forms) + 1):
        for forms in itertools.combinations(sorted(live_forms), size):
            kept = sum(not s & set(forms) for s in base)
            rank = (abs(100 * kept - TARGET * total), -size, forms)  # whole numbers: a tie is exact
            if best is None or rank < best[0]:
                best = (rank, forms, kept)
    _rank, forms, kept = best
    return {"forms": list(forms), "kept": kept, "of": total, "percent": 100 * kept / total,
            "drop": not LOWEST * total <= 100 * kept <= HIGHEST * total}


def decide(r: dict[str, Any]) -> str:
    """The design's table. No decision while the failures themselves are in doubt: that needs a person's reading."""
    if r["not_replayed"]:
        return (f"none yet. {len(r['not_replayed'])} wrong episodes did not replay, so what they lost is unknown and the "
                f"figures above may change.")
    doubtful = len(r["explained_by_no_kind"]) + len(r["also_wrong_elsewhere"])
    if 2 * doubtful > r["scored"] - r["passed"]:
        return ("none yet. Most wrong episodes have wrong values that no kind explains: read them first. If most failures "
                "are a bug or an unclear rule, fix it and repeat the screen, once (a second time: drop the task).")
    if r["mix"] is None:
        return "nothing is live, so drop the task."
    if r["mix"]["drop"]:
        return f"the nearest mix is outside {LOWEST}-{HIGHEST}%, so drop the task."
    return "use this mix (task.FORMS_IN_USE), then the confirmation run."


def judge(episodes: list[Episode]) -> dict[str, Any]:
    known = [e for e in episodes if e.replayed]
    clean = [e for e in known if not e.other_mistake]
    counts = Counter(k for e in clean for k in e.lost)
    alone = Counter(e.lost[0] for e in clean if len(e.lost) == 1)
    kinds = [k for k in (*task.ALL_FORMS, *ALWAYS) if k in (*task.FORMS_IN_USE, *ALWAYS)]
    out: dict[str, Any] = {
        "scored": len(episodes), "passed": sum(e.passed for e in episodes),
        "lost": {k: {"episodes": counts[k], "alone": alone[k]} for k in kinds},
        "explained_by_no_kind": [asdict(e) for e in known if not e.passed and not e.lost],
        "also_wrong_elsewhere": [e.name for e in known if e.lost and e.others_wrong],
        "not_replayed": [asdict(e) for e in episodes if not e.replayed],
        "is_the_screen": all(e.attempt == 0 for e in episodes) and [e.seed for e in episodes] in [list(s) for s in SCREENS],
    }
    if out["is_the_screen"]:
        out["live"] = [k for k in kinds if counts[k] >= LIVE]
        out["mix"] = choose_mix([k for k in out["live"] if k not in ALWAYS], known) if out["live"] else None
        out["decision"] = decide(out)
    return out


def render(setup: dict[str, Any], unscored: int, r: dict[str, Any]) -> str:
    out = ["# settings_move screen", "",
           f"Agent {setup.get('agent')}, grader {grading.GRADER_VERSION}. {r['scored']} scored episodes, {r['passed']} "
           f"passed; {unscored} unscored.", "",
           "Kind of line       episodes that lost it   lost nothing else"]
    for kind, n in r["lost"].items():
        out.append(f"{kind:<18} {n['episodes']:>21} {n['alone']:>19}")
    out += ["", f"Wrong, explained by no kind: {len(r['explained_by_no_kind'])}"]
    for e in r["explained_by_no_kind"]:
        why = e["note"] or f"{e['others_wrong']} other values wrong"
        out.append(f"  seed {e['seed']} attempt {e['attempt']}: {e['category']}; {why}")
    also = r["also_wrong_elsewhere"]
    out.append(f"Lost a kind and also had other values wrong (not in the table): {len(also)}" + (f" (seeds {', '.join(also)})" if also else ""))
    out.append(f"Replays that did not match: {len(r['not_replayed'])}")
    for e in r["not_replayed"]:
        out.append(f"  seed {e['seed']} attempt {e['attempt']}: {e['note']}")
    out.append("")
    if not r["is_the_screen"]:
        out.append(f"This is not the screen ({r['scored']} scored episodes; it needs seeds 100-179 once each): counts only, no kind is "
                   f"called live and no mix is chosen.")
        return "\n".join(out) + "\n"
    out.append(f"Live (lost in {LIVE} or more of {SCREEN}): {', '.join(r['live']) or 'none'}")
    mix = r["mix"]
    if mix is None:
        out.append(f"Decision: {r['decision']}")
        return "\n".join(out) + "\n"
    out.append(f"Mix nearest {TARGET}%: {', '.join(mix['forms']) or 'no form, only the junk and the repeat rule'}: "
               f"{mix['kept']} of {mix['of']} episodes lost none of it ({mix['percent']:.1f}%).")
    out.append(f"Decision: {r['decision']}")
    return "\n".join(out) + "\n"


def run(run_dirs: list[str], *, images: Any = None, labels: dict[str, str] | None = None,
        progress: Callable[[str], None] = lambda _text: None) -> tuple[str, dict[str, Any]]:
    setup, episodes, unscored = load(run_dirs)
    wrong = [e for e in episodes if not e.passed]
    if wrong:
        if images is None:
            from statebench.sandbox.images import ensure_images  # noqa: PLC0415
            images = ensure_images()
        with ThreadPoolExecutor(REPLAYS) as pool:
            for n, e in enumerate(pool.map(lambda e: replay(images, e, labels), wrong), 1):
                progress(f"replayed {n} of {len(wrong)}: seed {e.name}: {', '.join(e.lost) or e.note or 'no kind'}")
    result = judge(episodes)
    data = {"setup": setup, "unscored": unscored, **result, "episodes": [asdict(e) for e in episodes]}
    return render(setup, unscored, result), data


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir", nargs="+")
    p.add_argument("--out", default=None, help="also write the results as JSON to this file")
    args = p.parse_args(argv)
    try:
        text, data = run(args.run_dir, progress=lambda s: print(s, file=sys.stderr, flush=True))
    except ScreenError as exc:
        print(f"settings_screen: error: {exc}", file=sys.stderr)
        return 2
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=1)
            f.write("\n")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
