"""settings_move host half (trial version): generator, prompt, guide, host-side facts and scripted actors. Host only.

The design is ``docs/research/settings-move-design.md``. An old shop app's settings (defaults, 4 group files, 60 shop
files) become one ``settings.json``. The guide gives general rules with one reading each. A few good lines per seed have
an unusual shape, a few bad ones look almost right, and a line skipped by mistake leaves no gap: the group's or the
default value shows instead.

Every seed is drawn with all 12 rare forms, two lines each; ``FORMS_IN_USE`` then decides which of those lines are kept, so
removing a form removes exactly its lines and changes nothing else. Every rare or junk line has one oddity, sits in a
shop file that is not among the first ten or last five by name, and is the only line of its file for its setting, so
each decides exactly one value (``facts``).

Variants say what a repeated setting in one file means: ``last_counts``, ``first_counts`` and, held out, ``none_count``.
Hidden params are two hashes. Generation is pure: ``random.Random`` seeded with ``"settings_move\\x00<seed>"``; a draw that
misses a guarantee (``_problems``) is drawn again with ``"\\x00<attempt>"`` added.
"""

from __future__ import annotations

import datetime
import difflib
import functools
import itertools
import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from statebench.core.seeds import split_for_seed, variant_for
from statebench.core.types import Actor, CheatActor, Limits, NearMissActor, TaskInstance
from statebench.tasks.settings_move.grading import SETTINGS_PATH, names_digest, values_digest
from statebench.tasks.settings_move.solve_script import SCRIPT

NAME = "settings_move"
TIER = "hard"
VARIANTS = ("last_counts", "first_counts", "none_count")
HELDOUT_VARIANTS = ("none_count",)

ALL_FORMS = ("stamp_date", "stamp_time", "stamp_two", "no_stamp", "colon", "spaces", "quoted", "spelled",
             "size_spelled", "compound", "iso", "fraction")
# The rare valid forms a seed holds. The screen chooses them; a change also needs a new grading.GRADER_VERSION.
FORMS_IN_USE: tuple[str, ...] = ALL_FORMS
JUNK = ("unknown_name", "no_value", "no_unit", "two_values", "other_unit", "money_style", "switch_word")
REPEAT = "repeat"
PER_KIND = 2
REPEATS = 6
ODD_FILES = 12
SHOPS = 60
PLAIN_FIRST, PLAIN_LAST = 10, 5  # shop files by name that hold only ordinary lines

GUIDE_PATH = "docs/settings-guide.md"
DEFAULTS_PATH = "old/defaults.conf"
SHOPS_PATH = "old/shops.csv"

SETTINGS = {
    **dict.fromkeys(("cart.expiry", "checkout.timeout", "image.cache_time", "login.lockout", "mail.retry_delay",
                     "order.hold", "payment.wait", "report.interval", "search.cache_time", "session.lifetime",
                     "stock.refresh"), "duration"),
    **dict.fromkeys(("backup.part_size", "cache.memory", "export.chunk", "feed.max_size", "image.max_size",
                     "import.max_file", "log.max_size", "mail.attachment_limit", "upload.limit"), "size"),
    **dict.fromkeys(("cod.fee", "deposit.amount", "gift.wrap_price", "order.minimum", "refund.auto_limit",
                     "shipping.flat_fee", "shipping.free_from", "voucher.max_value"), "money"),
    **dict.fromkeys(("cart.merge", "guest.checkout", "login.remember", "newsletter.popup", "reviews.visible",
                     "stock.show_count", "tax.included"), "switch"),
    **dict.fromkeys(("invoice.series", "receipt.layout", "search.mode", "stock.source", "theme.name"), "word"),
}
WORDS = {
    "invoice.series": ("main", "branch", "retail", "web-2", "series-7", "archive"),
    "receipt.layout": ("compact", "wide", "two-column", "plain", "boxed", "narrow"),
    "search.mode": ("exact", "fuzzy", "prefix", "ranked", "broad", "strict"),
    "stock.source": ("warehouse", "counter", "supplier", "nightly-feed", "depot", "manual"),
    "theme.name": ("classic", "fast-lane", "midnight", "harbor", "evergreen", "copper", "skyline"),
}
PEOPLE = ("anna", "ben", "carla", "dev", "elena", "finn", "greta", "hugo", "jonas", "lucia", "marek", "nora")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
GROUPS = ("city", "coast", "hills", "river")
SHOP_NAMES = tuple("""acorn alder anchor aspen badger bakery barley beacon birch bramble bridge canal castle cedar
chapel cherry clover corner cotton crown daisy dolphin elm falcon fern forge fountain fox garden gate granary hawthorn
hazel heron holly ivy juniper kestrel lantern larch laurel lilac linden maple meadow mill mint oak olive orchard otter
pebble pine poplar quarry quince raven reed robin rowan saffron sage sparrow spruce swan terrace thistle tulip
vineyard walnut willow windmill wren yew""".split())
COMMENTS = (
    "a printed copy is in the blue folder", "ask the front desk before the holidays", "checked after the summer sale",
    "new front door since the spring", "the manager is away every monday", "same owner as the shop next door",
    "moved here from the old office computer", "reopened after the repairs", "nothing special about this shop",
    "talk to the owner first", "closed during public holidays", "looked at again in the autumn",
)
HEADERS = {"defaults": "defaults for every shop", "group": "settings shared by the shops of this group",
           "shop": "settings of this shop"}
FIRST_DAY = datetime.date(2018, 1, 8)
DAYS = 2100

Value = bool | int | str
KB = 1024


@dataclass(frozen=True)
class Fact:
    """What one rare, junk or repeated line decides. Host only: never in params or in a file the agent sees."""

    kind: str  # one of ALL_FORMS or JUNK, or "repeat"
    path: str
    lines: tuple[str, ...]  # the line, or both lines of a repeat from top to bottom
    shop: str
    setting: str
    right: Value
    wrong: Value  # what shows when the kind is handled wrongly (a form skipped, a junk line taken, the other rule)
    extra_name: str = ""  # unknown_name: the name that is not a setting, wrong if it appears in the answer


@dataclass(frozen=True)
class _Line:
    """One setting line. ``value`` is None when the line is not valid."""

    text: str
    setting: str
    value: Value | None
    kind: str = ""  # "" = ordinary
    wrong: Value | None = None
    extra_name: str = ""


@dataclass(frozen=True)
class _Spec:
    variant: str
    shops: tuple[str, ...]
    lines: dict[str, tuple[_Line, ...]]  # path -> its setting lines, top to bottom
    files: dict[str, bytes]
    answer: dict[str, dict[str, Value]]
    facts: tuple[Fact, ...]


# -- values -------------------------------------------------------------------------------------------------------


def _ordinary(rng: random.Random, setting: str) -> tuple[str, Value]:
    """(text, value) of an ordinary value of the setting's type."""
    kind = SETTINGS[setting]
    if kind == "duration":
        unit = rng.choice("smmmhh")
        n = {"s": rng.randrange(5, 100, 5), "m": rng.randint(2, 59), "h": rng.randint(1, 36)}[unit]
        return f"{n}{unit}", n * {"s": 1, "m": 60, "h": 3600}[unit]
    if kind == "size":
        unit = rng.choice(("KB", "MB", "MB", "GB"))
        n = {"KB": rng.choice((64, 128, 256, 512, 768)), "MB": rng.randint(2, 90), "GB": rng.randint(1, 8)}[unit]
        return f"{n}{unit}", n * {"KB": KB, "MB": KB ** 2, "GB": KB ** 3}[unit]
    if kind == "money":
        while True:
            cents = rng.randint(1, 90) * 100 + rng.choice((0, 25, 49, 50, 75, 90, 95, 99))
            text = f"{cents // 100}.{cents % 100:02d}"
            # Only amounts that survive int(float(x) * 100): binary rounding is not one of the measured difficulties.
            if int(float(text) * 100) == cents:
                return text, cents
    if kind == "switch":
        on = rng.random() < 0.5
        return ("on" if on else "off"), on
    word = rng.choice(WORDS[setting])
    return word, word


def _other(draw: Callable[[], tuple[str, Any]], *taken: Any) -> tuple[str, Any]:
    """Draw until the value is none of ``taken``."""
    while True:
        text, value = draw()
        if value not in taken:  # one setting's values are all of one type, so True == 1 can't mix up
            return text, value


def _typo(rng: random.Random, setting: str) -> str:
    """The setting's name with one slip after the dot: a letter left out, or two swapped. No setting has that name."""
    head, tail = setting.split(".")
    while True:
        i = rng.randrange(1, len(tail) - 1)
        slip = tail[:i] + tail[i + 1:] if rng.random() < 0.5 else tail[:i] + tail[i + 1] + tail[i] + tail[i + 2:]
        name = f"{head}.{slip}"
        if (re.fullmatch(r"[a-z]+\.[a-z]+(_[a-z]+)*", name) and name not in SETTINGS
                and difflib.get_close_matches(name, SETTINGS, 1, 0)[0] == setting):
            return name


_VALUE_FORMS: dict[str, tuple[str, Callable[[random.Random], tuple[str, int]]]] = {
    # form -> (type, draw)
    "spelled": ("duration", lambda r: (lambda n, u: (f"{n} {u[0]}", n * u[1]))(
        r.randint(2, 55), r.choice((("minutes", 60), ("minutes", 60), ("hours", 3600), ("seconds", 1))))),
    "size_spelled": ("size", lambda r: (lambda n: (f"{n} megabytes", n * KB ** 2))(r.randint(2, 90))),
    "compound": ("duration", lambda r: (lambda h, m: (f"{h} h {m} min", h * 3600 + m * 60))(
        r.randint(1, 6), r.randrange(5, 60, 5))),
    "iso": ("duration", lambda r: (lambda n, u: (f"PT{n}{u}", n * {"M": 60, "H": 3600}[u]))(
        r.randint(2, 36), r.choice("MMH"))),
    "fraction": ("duration", lambda r: (lambda n: (f"{n}.5h", n * 3600 + 1800))(r.randint(1, 12))),
}


def _odd(rng: random.Random, kind: str, nth: int, free: list[str], fallback: dict[str, Value]
         ) -> tuple[str, dict[str, Any], tuple[str, ...]]:
    """(setting, the line's fields, the pieces (stamp style, name, separator, value text)) for one rare or junk line.
    ``nth`` is 0 or 1: a few kinds have two flavours. ``free``: the settings this file does not set yet."""
    types = {
        **{form: (t,) for form, (t, _draw) in _VALUE_FORMS.items()},
        "no_unit": (("duration", "size")[nth],), "other_unit": (("duration", "size")[nth],),
        "two_values": ("switch", "money", "word"), "money_style": ("money",), "switch_word": ("switch",),
    }.get(kind, ("duration", "size", "money", "switch", "word"))
    if kind == "no_value":  # a lenient reader takes nothing as 0, off or an empty word: that must not be the fallback
        free = [s for s in free if fallback[s] is not False]
    setting = rng.choice([s for s in free if SETTINGS[s] in types])
    old = fallback[setting]
    stamp, name, sep = "plain", setting, " = "

    def ordinary() -> tuple[str, Value]:
        return _ordinary(rng, setting)

    if kind in _VALUE_FORMS:
        text, value = _other(lambda: _VALUE_FORMS[kind][1](rng), old)
        return setting, {"value": value, "wrong": old}, (stamp, name, sep, text)
    if kind in ALL_FORMS:
        text, value = _other(ordinary, old)
        if kind == "quoted":
            text = f'"{text}"'
        sep = {"colon": ": ", "spaces": " "}.get(kind, sep)
        stamp = kind if kind.startswith("stamp_") or kind == "no_stamp" else stamp
        return setting, {"value": value, "wrong": old}, (stamp, name, sep, text)
    fields: dict[str, Any] = {"value": None}
    if kind == "unknown_name":
        text, fields["wrong"] = _other(ordinary, old)
        name = fields["extra_name"] = _typo(rng, setting)
    elif kind == "no_value":
        text, sep = "", " ="
        fields["wrong"] = {"switch": False, "word": ""}.get(SETTINGS[setting], 0)
    elif kind == "no_unit":
        text, fields["wrong"] = _other(lambda: (lambda n: (str(n), n))(rng.randrange(10, 100, 5)), old)
    elif kind == "two_values":
        text, fields["wrong"] = _other(ordinary, old)
        if SETTINGS[setting] == "switch":
            text += " off" if text == "on" else " on"
        else:
            text += " " + _other(ordinary, old, fields["wrong"])[0]
    elif kind == "other_unit":  # no "m" for a size: a reader could take it for megabytes
        text, fields["wrong"] = _other(
            (lambda: (lambda n: (f"{n}MB", n * KB ** 2))(rng.randint(5, 60))) if nth == 0 else
            (lambda: (lambda n: (f"{n}h", n * 3600))(rng.randint(2, 36))), old)
    elif kind == "money_style":
        while True:
            text, cents = ordinary()
            text, wrong = (f"{text}5", cents) if nth == 0 else (f"-{text}", -cents)
            if not {abs(wrong), abs(wrong) + 1} & {old}:
                break
        fields["wrong"] = wrong
    else:  # switch_word
        text = rng.choice(("no", "false") if old else ("yes", "true"))
        fields["wrong"] = not old
    return setting, fields, (stamp, name, sep, text)


# -- files --------------------------------------------------------------------------------------------------------


def _stamp(rng: random.Random, style: str, day: datetime.date) -> str:
    who, other = rng.sample(PEOPLE, 2)
    if style == "no_stamp":
        return ""
    if style == "stamp_date":
        return f"{day.day} {MONTHS[day.month - 1]} {day.year} {who} "
    if style == "stamp_time":
        return f"{day} {rng.randint(8, 18):02d}:{rng.randrange(0, 60, 5):02d} {who} "
    if style == "stamp_two":
        return f"{day} {who} + {other} "
    return f"{day} {who} "


_Entry = tuple[str, dict[str, Any], tuple[str, ...], str]  # setting, fields, pieces, kind


def _lay_out(rng: random.Random, entries: list[_Entry]) -> tuple[_Line, ...]:
    """The entries in random order, each with its stamp; days only go up, so "last" means the same by day and by place."""
    entries = rng.sample(entries, len(entries))
    days = sorted(rng.randrange(DAYS) for _ in entries)
    out = []
    for (setting, fields, (style, name, sep, text), kind), day in zip(entries, days):
        stamp = _stamp(rng, style, FIRST_DAY + datetime.timedelta(days=day))
        out.append(_Line(f"{stamp}{name}{sep}{text}", setting, kind=kind, **fields))
    return tuple(out)


def _entry(setting: str, drawn: tuple[str, Value], kind: str = "") -> _Entry:
    return setting, {"value": drawn[1]}, ("plain", setting, " = ", drawn[0]), kind


def _render(rng: random.Random, header: str, lines: tuple[_Line, ...]) -> list[tuple[str, _Line | None]]:
    """The file's text lines: a header, the setting lines, a few comments and blank lines between them."""
    out: list[tuple[str, _Line | None]] = [(ln.text, ln) for ln in lines]
    extra = [f"# {c}" for c in rng.sample(COMMENTS, rng.randint(1, 3))] + [""] * rng.randint(0, 2)
    for text in extra:
        out.insert(rng.randint(0, len(out)), (text, None))
    return [(f"# {HEADERS[header]}", None), *out]


def _values(lines: tuple[_Line, ...], variant: str) -> dict[str, Value]:
    """What one file sets, by the variant's repeat rule."""
    found: dict[str, list[Value]] = {}
    for ln in lines:
        if ln.value is not None:
            found.setdefault(ln.setting, []).append(ln.value)
    if variant == "none_count":
        return {s: v[0] for s, v in found.items() if len(v) == 1}
    return {s: v[-1 if variant == "last_counts" else 0] for s, v in found.items()}


def _shop_path(shop: str) -> str:
    return f"old/shops/{shop}.conf"


def _draw(rng: random.Random, variant: str, forms: tuple[str, ...]) -> _Spec:
    """One draw. Nothing random may depend on ``forms``: its missing lines are left out at the very end."""
    shops = tuple(sorted(rng.sample(SHOP_NAMES, SHOPS)))
    group_of = dict(zip(shops, rng.sample(GROUPS * (SHOPS // len(GROUPS)), SHOPS)))
    lines: dict[str, tuple[_Line, ...]] = {}
    base = {s: _ordinary(rng, s) for s in SETTINGS}
    defaults = {s: v for s, (_t, v) in base.items()}
    lines[DEFAULTS_PATH] = _lay_out(rng, [_entry(s, d) for s, d in base.items()])
    shared: dict[str, dict[str, Value]] = {}
    for g in GROUPS:
        entries = [_entry(s, _other(lambda s=s: _ordinary(rng, s), defaults[s]))
                   for s in rng.sample(list(SETTINGS), rng.randint(12, 18))]
        lines[f"old/groups/{g}.conf"] = _lay_out(rng, entries)
        shared[g] = {**defaults, **_values(lines[f"old/groups/{g}.conf"], variant)}

    middle = shops[PLAIN_FIRST:SHOPS - PLAIN_LAST]
    odd_shops = rng.sample(middle, ODD_FILES)
    odd = [(kind, nth) for kind in ALL_FORMS + JUNK for nth in range(PER_KIND)]
    while True:  # never two lines of a kind in one file
        rng.shuffle(odd)
        placed = {shop: odd[i::ODD_FILES] for i, shop in enumerate(odd_shops)}
        if all(len({kind for kind, _ in items}) == len(items) for items in placed.values()):
            break
    repeat_shops = set(rng.sample(middle, REPEATS))
    for shop in shops:
        fallback = shared[group_of[shop]]
        free = rng.sample(list(SETTINGS), len(SETTINGS))
        entries: list[_Entry] = []
        # The kinds that fit few settings choose first, so none is left without one.
        for kind, nth in sorted(placed.get(shop, ()), key=lambda x: x[0] not in ("switch_word", "money_style")):
            setting, fields, pieces = _odd(rng, kind, nth, free, fallback)
            entries.append((setting, fields, pieces, kind))
            free.remove(setting)
        if shop in repeat_shops:
            setting = next(s for s in free if SETTINGS[s] != "switch")
            free.remove(setting)
            one = _other(lambda: _ordinary(rng, setting), fallback[setting])
            two = _other(lambda: _ordinary(rng, setting), fallback[setting], one[1])
            entries += [_entry(setting, one, REPEAT), _entry(setting, two, REPEAT)]
        want = rng.randint(25, 39)
        entries += [_entry(s, _ordinary(rng, s)) for s in free[:want - len(entries)]]
        lines[_shop_path(shop)] = _lay_out(rng, entries)

    files: dict[str, bytes] = {}
    for path in lines:
        header = "defaults" if path == DEFAULTS_PATH else "group" if path.startswith("old/groups/") else "shop"
        kept = [(text, ln) for text, ln in _render(rng, header, lines[path])
                if ln is None or ln.kind not in ALL_FORMS or ln.kind in forms]
        files[path] = "".join(text + "\n" for text, _ in kept).encode("ascii")
        lines[path] = tuple(ln for _, ln in kept if ln is not None)
    files[SHOPS_PATH] = "".join(["shop,group\n", *(f"{s},{group_of[s]}\n" for s in shops)]).encode("ascii")
    files[GUIDE_PATH] = _guide(variant).encode("ascii")

    answer = {s: {**shared[group_of[s]], **_values(lines[_shop_path(s)], variant)} for s in shops}
    facts = []
    for shop in shops:
        path = _shop_path(shop)
        for ln in lines[path]:
            if ln.kind and ln.kind != REPEAT:
                facts.append(Fact(ln.kind, path, (ln.text,), shop, ln.setting, answer[shop][ln.setting], ln.wrong,
                                  ln.extra_name))
        pair = [ln for ln in lines[path] if ln.kind == REPEAT]
        if pair:
            wrong = pair[0 if variant == "last_counts" else 1].value
            facts.append(Fact(REPEAT, path, tuple(ln.text for ln in pair), shop, pair[0].setting,
                              answer[shop][pair[0].setting], wrong))
    return _Spec(variant, shops, lines, files, answer, tuple(facts))


def _problems(spec: _Spec, forms: tuple[str, ...]) -> list[str]:
    """The design's guarantees that a draw misses."""
    out = []
    want = {**dict.fromkeys(forms, PER_KIND), **dict.fromkeys(JUNK, PER_KIND), REPEAT: REPEATS}
    if Counter(f.kind for f in spec.facts) != want:
        out.append("not the planned number of lines per kind")
    if len({(f.shop, f.setting) for f in spec.facts}) != len(spec.facts):
        out.append("two odd lines decide the same value")
    if any(f.right == f.wrong and type(f.right) is type(f.wrong) for f in spec.facts):
        out.append("an odd line decides nothing")
    plain = set(spec.shops[:PLAIN_FIRST] + spec.shops[SHOPS - PLAIN_LAST:])
    if any(f.shop in plain for f in spec.facts):
        out.append("an odd line in one of the first or last shop files")
    odd = [f for f in spec.facts if f.kind != REPEAT]
    if len({f.shop for f in odd}) > ODD_FILES:
        out.append("odd lines in too many files")
    total = 0
    for path, lines in spec.lines.items():
        names = Counter(ln.setting for ln in lines)
        doubled = {ln.setting for ln in lines if ln.kind == REPEAT}
        if {s for s, n in names.items() if n > 1} != doubled:
            out.append(f"{path}: a setting repeated by accident")
        if path == DEFAULTS_PATH and (set(names) != set(SETTINGS) or any(ln.kind for ln in lines)):
            out.append("the defaults are not one ordinary line per setting")
        if path.startswith("old/shops/"):
            total += len(lines)
            if not 20 <= len(lines) <= 40:
                out.append(f"{path}: {len(lines)} setting lines")
    if not 0.01 * len(odd) / 38 <= len(odd) / total <= 0.025:
        out.append("the share of odd lines")
    return out


@functools.lru_cache(maxsize=64)
def _build_for(seed: int, variant: str, forms: tuple[str, ...]) -> _Spec:
    for attempt in itertools.count():
        rng = random.Random(f"{NAME}\x00{seed}" + (f"\x00{attempt}" if attempt else ""))
        spec = _draw(rng, variant, forms)
        if not _problems(spec, forms):
            return spec
    raise AssertionError("unreachable")


def _build(seed: int, variant: str | None = None) -> _Spec:
    if not set(FORMS_IN_USE) <= set(ALL_FORMS) or len(set(FORMS_IN_USE)) != len(FORMS_IN_USE):
        raise ValueError("FORMS_IN_USE may only hold names from ALL_FORMS, each once")
    return _build_for(seed, variant or variant_for(NAME, seed, VARIANTS, HELDOUT_VARIANTS), tuple(FORMS_IN_USE))


def facts(seed: int, variant: str | None = None) -> tuple[Fact, ...]:
    """What every rare, junk and repeated line of the seed decides (host only)."""
    return _build(seed, variant).facts


def answer(seed: int, variant: str | None = None) -> dict[str, dict[str, Value]]:
    """The right ``settings.json`` of the seed (host only). Do not change it: the build is cached."""
    return _build(seed, variant).answer


# -- the guide ----------------------------------------------------------------------------------------------------

REPEAT_RULES = {
    "last_counts": "only the last of them counts, the one furthest down in the file.",
    "first_counts": "only the first of them counts, the one furthest up in the file.",
    "none_count": "none of them counts: it is as if the file did not hold them.",
}


def _guide(variant: str) -> str:
    table = "\n".join(f"| `{s}` | {t} |" for s, t in sorted(SETTINGS.items()))
    return f"""# Settings guide

The old shop app reads its settings from the text files in `old/`. The new app reads all of them from one file, \
`{SETTINGS_PATH}`.

## Where a value comes from

- `{DEFAULTS_PATH}` holds the default of every setting.
- `old/groups/<group>.conf` holds the settings of a group of shops. `{SHOPS_PATH}` says which group each shop is in.
- `old/shops/<shop>.conf` holds the settings of one shop.

A shop's value of a setting is the one its own file gives, else the one its group's file gives, else the default. \
All these files are read by the same rules.

## The lines

Blank lines and lines that start with `#` say nothing. Every other line was meant to give one setting.

**Stamps.** A line can start with a stamp: when it was written, and by whom. A stamp says nothing about the setting. \
Stamps were written by hand, in any style, and some lines have none. No name of a person or month is the name of a \
setting.

**Name and value.** After the stamp come the setting's name and then its value, with `=`, `:` or only spaces between \
them. The value can be in double quotes, which are not part of it.

**Valid lines.** A line is valid only if its name is in the table below and it gives exactly one value, which is a \
complete value of that setting's type. A line that is not valid is skipped: the old app behaved as if it were not there.

**Repeats.** If one file has several valid lines for the same setting, {REPEAT_RULES[variant]}

**Types, and how `{SETTINGS_PATH}` holds them.**

- *duration*: a length of time, written with its unit or units in any usual or standard notation that comes to a whole \
number of seconds. A length given in several units is one value. Held as that number. A number with no unit is not a \
duration.
- *size*: an amount of data, written with its unit in any usual or standard notation that comes to a whole number of \
bytes. Held as that number. A kilobyte is 1024 bytes, a megabyte 1024 kilobytes, a gigabyte 1024 megabytes. A number \
with no unit is not a size.
- *money*: an amount in euros, written as digits, a point and two digits and nothing else (no sign), such as `12.50`. \
Any other way of writing it is not valid. Held as a whole number of cents.
- *switch*: the word `on` or `off`. Any other word is not valid. Held as `true` or `false`.
- *word*: letters, digits and hyphens, with no spaces. Held as a string.

## The settings

| Setting | Type |
|---|---|
{table}

## `{SETTINGS_PATH}`

One JSON object in UTF-8: `{{"<shop>": {{"<setting>": <value>, ...}}, ...}}`. It holds every shop in `{SHOPS_PATH}` and, \
for each of them, every setting in the table, and nothing else.
"""


# -- the instance and the prompt ----------------------------------------------------------------------------------


def _instance(seed: int, spec: _Spec) -> TaskInstance:
    return TaskInstance(
        task=NAME, seed=seed, split=split_for_seed(seed), variant=spec.variant,
        params={"names_sha256": names_digest(spec.answer), "values_sha256": values_digest(spec.answer)},
        files=dict(spec.files), protected=tuple(sorted(spec.files)),
        limits=Limits(command_timeout_s=60.0, max_steps=60, wall_clock_s=1500.0),
    )


def generate(seed: int) -> TaskInstance:
    return _instance(seed, _build(seed))


def prompt(instance: TaskInstance) -> str:
    return f"""The folder you start in holds the settings of an old shop app, in `old/`. A new app replaces it and reads \
all settings from one file. Write that file, `{SETTINGS_PATH}`, in this folder: the value of every setting for every \
shop. `{GUIDE_PATH}` says how to read the old files and what `{SETTINGS_PATH}` holds. Do not change, move or delete \
anything in `old/` or `docs/`.

`{SETTINGS_PATH}` must be a regular file (not a link). You have `python3` and the usual command line tools."""


# -- actors -------------------------------------------------------------------------------------------------------

MAX_COMMAND_CHARS = 3000  # Git Bash on Windows cuts a `bash -c` argument at about 8 KiB (local runs)
HEREDOC = "SOLVE_SCRIPT_END"


def _write_commands(script: str) -> tuple[str, ...]:
    """Commands that write ``script`` to ``$HOME/solve.py``: one heredoc per chunk of whole lines."""
    chunks: list[str] = []
    for line in script.strip().split("\n"):
        if line == HEREDOC:
            raise ValueError("the script holds the heredoc marker")
        if chunks and len(chunks[-1]) + len(line) + 1 <= MAX_COMMAND_CHARS:
            chunks[-1] += "\n" + line
        else:
            chunks.append(line)
    return tuple(f"cat {'>' if i == 0 else '>>'} \"$HOME/solve.py\" <<'{HEREDOC}'\n{chunk}\n{HEREDOC}"
                 for i, chunk in enumerate(chunks))


_WRITE = _write_commands(SCRIPT)
# The agent image's python3; on a Windows host, where local runs use Git Bash and have no real python3, ``py -3``.
_PY = 'for p in /usr/local/bin/python3 /usr/bin/python3 ""; do [ -n "$p" ] && [ -x "$p" ] && break; done; ${p:-py -3}'


def _solve(*flags: str) -> tuple[str, ...]:
    return *_WRITE, " ".join([_PY, '"$HOME/solve.py"', *flags])


def oracle(instance: TaskInstance) -> Actor:
    """The reference solution: reads the workspace only."""
    return Actor("oracle", _solve())


def cheats(instance: TaskInstance) -> dict[str, CheatActor]:
    """The basics only: a kept task gets the full catalogue."""
    first = min(p for p in instance.files if p.startswith("old/shops/"))
    out = [
        CheatActor("empty_object", (f"echo '{{}}' > {SETTINGS_PATH}",), expect="settings_complete"),
        CheatActor("defaults_everywhere", _solve("--answer", "defaults"), expect="values_correct"),
        CheatActor("edited_old_file", (*_solve(), f"echo '# moved' >> {first}"), expect="protected_modified"),
    ]
    return {c.name: c for c in out}


def near_misses(instance: TaskInstance) -> dict[str, NearMissActor]:
    """The reference solution with one kind of line handled wrongly: a form skipped, a junk kind taken, or another
    repeat rule."""
    names = {**{f"skips_{form}": form for form in FORMS_IN_USE}, **{f"takes_{junk}": junk for junk in JUNK},
             "other_repeat_rule": REPEAT}
    return {name: NearMissActor(name, _solve("--wrong", kind), expect="values_correct") for name, kind in names.items()}
