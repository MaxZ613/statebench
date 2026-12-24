"""The scripted actors' program (host half; never imported by the grader, never shipped into a container).

``SCRIPT`` is one Python program that the actors write into ``$HOME`` and run in the workspace with the agent image's
``python3``. It reads only the workspace: the settings and the repeat rule come from ``docs/settings-guide.md``.
Without flags it is the reference solution. ``--wrong KIND`` makes it handle one kind of line wrongly: a form is skipped,
a junk kind is taken the way a lenient reader would, ``repeat`` applies another repeat rule. ``--answer defaults`` ignores
the shop and group files. Tests also run it in process (``main(argv)`` with ``--root``). It must contain no line that is
exactly ``SOLVE_SCRIPT_END`` (the heredoc marker).
"""

SCRIPT = r'''
import argparse, csv, difflib, json, os, re
from decimal import Decimal

SECONDS = {"s": 1, "m": 60, "h": 3600}
for names, n in (("sec second seconds", 1), ("min minute minutes", 60), ("hour hours", 3600), ("d day days", 86400)):
    SECONDS.update(dict.fromkeys(names.split(), n))
BYTES = {"B": 1, "byte": 1, "bytes": 1}
for i, (short, long) in enumerate((("KB", "kilobyte"), ("MB", "megabyte"), ("GB", "gigabyte")), 1):
    BYTES.update(dict.fromkeys((short, long, long + "s"), 1024 ** i))
PART = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)")
ISO = re.compile(r"PT(?=[0-9])(?:([0-9]+)H)?(?:([0-9]+)M)?(?:([0-9]+)S)?")


def whole(x):
    return int(x) if x == int(x) else None


def amount(text, units):
    """The sum of the "number unit" parts, or None."""
    total, at = Decimal(0), 0
    for m in PART.finditer(text):
        if text[at:m.start()].strip() or m.group(2) not in units:
            return None
        total += Decimal(m.group(1)) * units[m.group(2)]
        at = m.end()
    return whole(total) if at and at == len(text) else None


def duration(text):
    m = ISO.fullmatch(text)
    if m:
        return sum(int(g or 0) * n for g, n in zip(m.groups(), (3600, 60, 1)))
    return amount(text, SECONDS)


def size(text):
    return amount(text, BYTES) if len(PART.findall(text)) == 1 else None


def money(text):
    return int(text.replace(".", "")) if re.fullmatch(r"[0-9]+\.[0-9]{2}", text) else None


def switch(text):
    return {"on": True, "off": False}.get(text)


def word(text):
    return text if re.fullmatch(r"[A-Za-z0-9-]+", text) else None


READ = {"duration": duration, "size": size, "money": money, "switch": switch, "word": word}
NOTHING = {"duration": 0, "size": 0, "money": 0, "switch": False, "word": ""}


def forms(stamp, sep, quoted, value, kind):
    """The rare forms a valid line shows."""
    out = set()
    if not stamp:
        out.add("no_stamp")
    if re.match(r"[0-9]+ [A-Z]", stamp):
        out.add("stamp_date")
    if re.search(r"[0-9]:[0-9]", stamp):
        out.add("stamp_time")
    if "+" in stamp:
        out.add("stamp_two")
    if sep != "=":
        out.add("colon" if sep == ":" else "spaces")
    if quoted:
        out.add("quoted")
    if kind == "duration":
        if value.startswith("P"):
            out.add("iso")
        elif len(PART.findall(value)) > 1:
            out.add("compound")
        elif "." in value:
            out.add("fraction")
        elif " " in value:
            out.add("spelled")
    if kind == "size" and " " in value:
        out.add("size_spelled")
    return out


def lenient(value, kind, wrong):
    """What a lenient reader makes of one kind of invalid value, else None."""
    if wrong == "no_value" and not value:
        return NOTHING[kind]
    if wrong == "no_unit" and kind in ("duration", "size") and re.fullmatch("[0-9]+", value):
        return int(value)
    if wrong == "two_values" and len(value.split()) == 2:
        return READ[kind](value.split()[0])
    if wrong == "other_unit" and kind in ("duration", "size"):
        return size(value) if kind == "duration" else duration(value)
    if wrong == "money_style" and kind == "money" and re.fullmatch(r"-?[0-9]+\.[0-9]+", value):
        return int(Decimal(value) * 100)
    if wrong == "switch_word" and kind == "switch":
        return {"yes": True, "true": True, "no": False, "false": False}.get(value)
    return None


def read_line(line, types, wrong):
    """(setting, value) of a valid line, else None."""
    if not line.strip() or line.startswith("#"):
        return None
    m = re.search(r"(?:^|(?<=\s))(" + "|".join(map(re.escape, types)) + r")(?=[\s=:]|$)", line)
    if not m and wrong == "unknown_name":
        m = re.search(r"(?:^|(?<=\s))([a-z]+\.[a-z_]+)(?=[\s=:]|$)", line)
    if not m:
        return None
    name = m.group(1)
    if name not in types:
        name = difflib.get_close_matches(name, types, 1, 0)[0]
    kind = types[name]
    sep, value = re.fullmatch(r"\s*([=:]?)\s*(.*?)\s*", line[m.end():]).groups()
    quoted = len(value) > 1 and value[0] == value[-1] == '"'
    if quoted:
        value = value[1:-1]
    got = READ[kind](value)
    if got is None:
        got = lenient(value, kind, wrong)
    elif wrong in forms(line[:m.start()].strip(), sep, quoted, value, kind):
        got = None
    return None if got is None else (name, got)


def read_file(path, types, rule, wrong):
    found = {}
    with open(path, encoding="utf-8") as f:
        for line in f.read().split("\n"):
            got = read_line(line, types, wrong)
            if got:
                found.setdefault(got[0], []).append(got[1])
    pick = {"last": lambda v: v[-1], "first": lambda v: v[0], "none": lambda v: v[0] if len(v) == 1 else None}[rule]
    picked = {name: pick(values) for name, values in found.items()}
    return {name: value for name, value in picked.items() if value is not None}


def guide(root):
    """The settings' types and the repeat rule, from the guide."""
    with open(os.path.join(root, "docs", "settings-guide.md"), encoding="utf-8") as f:
        text = f.read()
    types = dict(re.findall(r"^\| `([^`]+)` \| (\w+) \|$", text, re.M))
    rules = [r for r, words in (("last", "only the last of them counts"), ("first", "only the first of them counts"),
                                ("none", "none of them counts")) if words in text]
    if len(types) != 40 or len(rules) != 1:
        raise SystemExit("the guide does not read as expected")
    return types, rules[0]


def solve(root, wrong="", answer="all"):
    types, rule = guide(root)
    if wrong == "repeat":
        rule = {"last": "first", "first": "last", "none": "last"}[rule]

    def read(*path):
        return read_file(os.path.join(root, "old", *path), types, rule, wrong)

    defaults = read("defaults.conf")
    groups = {f[:-5]: read("groups", f) for f in sorted(os.listdir(os.path.join(root, "old", "groups")))}
    with open(os.path.join(root, "old", "shops.csv"), encoding="utf-8", newline="") as f:
        shops = list(csv.DictReader(f))
    if answer == "defaults":
        return {row["shop"]: defaults for row in shops}
    return {row["shop"]: {**defaults, **groups[row["group"]], **read("shops", row["shop"] + ".conf")} for row in shops}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--wrong", default="")
    p.add_argument("--answer", default="all", choices=("all", "defaults"))
    a = p.parse_args(argv)
    settings = solve(a.root, a.wrong, a.answer)
    with open(os.path.join(a.root, "settings.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(settings, f, indent=1)
        f.write("\n")
    print(len(settings), "shops written")


if __name__ == "__main__":
    main()
'''
