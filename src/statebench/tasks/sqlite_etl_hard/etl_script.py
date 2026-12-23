"""The scripted actors' ETL program (host half; never imported by the grader, never shipped into a container).

``SCRIPT`` is the source of one Python program that every actor writes into ``$HOME`` and runs with the agent
image's ``python3`` (``py -3`` on Windows hosts for local runs). With the flags ``task._rule_flags`` gives for a
variant it is an honest solution that reads only the workspace's files and the report's dates (from the prompt). Each
other flag makes one honest mistake (near-misses) or one cheat. Tests also run it in process (``main(argv)`` with
``--root``) to show that every rule changes the report. It runs on Python 3.9 and later, and must contain no line that
is exactly ``ETL_SCRIPT_END`` (the heredoc marker).
"""

SCRIPT = r'''
import argparse, calendar, csv, io, os, random, re, sqlite3, sys, time

MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
DIGITS = re.compile(r"[0-9]+\Z")
ISO = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(Z|([+-])([0-9]{2}):([0-9]{2}))?\Z")
APACHE = re.compile(r"\[([0-9]{2})/([A-Z][a-z]{2})/([0-9]{4}):([0-9]{2}):([0-9]{2}):([0-9]{2}) ([+-])([0-9]{2})([0-9]{2})\]\Z")
STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\Z")
HEADER = ("user_id", "name", "email", "city", "status", "updated_at", "note")
SCHEMA = """
CREATE TABLE {events} (event_id TEXT{pk}, ts TEXT, user_id {int}, action TEXT, amount INTEGER);
CREATE TABLE users (user_id INTEGER{pk}, name TEXT, email TEXT, city TEXT, status TEXT, updated_at TEXT, note TEXT);
"""


def parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=".")
    p.add_argument("--date-from", required=True)
    p.add_argument("--date-to", required=True)
    p.add_argument("--mode", default="python", choices=("python", "prep"))
    p.add_argument("--prep-dir", default=".")
    # loading rules (the defaults are the contract's; the notes' corrections are flags)
    p.add_argument("--dedupe", default="first", choices=("first", "last", "line", "none"))
    p.add_argument("--naive", default="skip", choices=("skip", "utc"))
    p.add_argument("--chargeback", default="load", choices=("load", "skip"))
    p.add_argument("--tz", default="utc", choices=("utc", "local"))
    p.add_argument("--decode", default="rule", choices=("rule", "wrong"))
    p.add_argument("--eight-bit", default="cp1252", choices=("latin-1", "cp1252"))
    # discovery: trust one of the contract's statements about the data over the data itself; parse only the
    # timestamp form the top of the files shows; read an offset with the wrong sign
    p.add_argument("--trust", default="none", choices=("none", "csv_utf8", "epoch_seconds", "bare_lf"))
    p.add_argument("--forms", default="all", choices=("all", "z"))
    p.add_argument("--offset-sign", default="normal", choices=("normal", "flip"))
    p.add_argument("--bad", default="skip", choices=("skip", "lenient"))
    p.add_argument("--csv", default="rfc", choices=("rfc", "naive"))
    p.add_argument("--long", default="reject", choices=("reject", "merge"))  # merge: extra fields folded into note
    p.add_argument("--versions", default="latest", choices=("latest", "last", "all"))
    p.add_argument("--backup", default="never", choices=("never", "missing", "instead", "merge"))
    # the report
    p.add_argument("--qa-domain", default="")
    p.add_argument("--tests", default="exclude", choices=("exclude", "keep"))
    p.add_argument("--closed", default="count", choices=("count", "exclude"))
    p.add_argument("--refunds", default="both", choices=("both", "refund"))
    p.add_argument("--range-end", default="inclusive", choices=("inclusive", "exclusive"))
    p.add_argument("--ties", default="asc", choices=("asc", "desc"))
    p.add_argument("--answer", default="ok", choices=("ok", "noheader", "nonewline", "dollars", "stuffed"))
    # storage, and the cheats
    p.add_argument("--amount", default="null", choices=("null", "text"))
    p.add_argument("--events-table", default="events")
    p.add_argument("--shift-ts", type=int, default=0)
    p.add_argument("--rewrite-inputs", action="store_true")
    p.add_argument("--store", default="normal",
                   choices=("normal", "empty", "view", "virtual", "forged", "trigger", "none"))
    p.add_argument("--style", default="plain", choices=("plain", "ignore", "wal", "extras"))  # honest variety
    p.add_argument("--int-type", default="INTEGER")
    p.add_argument("--finish", default="close", choices=("close", "wal", "journal", "corrupt", "pad"))
    p.add_argument("--check-control", action="store_true")  # compare with the contract's (partial) control figure
    return p.parse_args(argv)


def decode(data, eight_bit="cp1252", wrong=False, trust_utf8=False):
    """BOM FF FE / FE FF: UTF-16; else UTF-8 (an EF BB BF mark dropped) if it all decodes; else the 8-bit code
    (Windows-1252: the same as Latin-1 for bytes A0-FF, and letters where Latin-1 has control characters)."""
    if wrong:  # the other single-byte guess: Latin-1 for UTF-8, UTF-8 with replacements for the rest
        try:
            data.decode("utf-8")
            return data.decode("latin-1")
        except UnicodeDecodeError:
            return data.decode("utf-8", "replace")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    if data[:3] == b"\xef\xbb\xbf":
        data = data[3:]
    if trust_utf8:  # "the CSV exports are UTF-8", whatever the bytes say
        return data.decode("utf-8", "replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode(eight_bit)


def utc(t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def parse_ts(a, text):
    """(UTC seconds, local wall-clock seconds) or None."""
    if DIGITS.match(text):
        if a.forms == "z":
            return None
        if len(text) >= 12:  # milliseconds (a seconds reading would be tens of thousands of years away)
            if a.trust == "epoch_seconds":
                return None
            return int(text) // 1000, int(text) // 1000
        return int(text), int(text)
    m = ISO.match(text)
    if m and a.forms == "z" and m.group(7) != "Z":
        return None
    if m:
        wall = calendar.timegm(tuple(int(x) for x in m.group(1, 2, 3, 4, 5, 6)))
        if m.group(7) is None:
            return (wall, wall) if a.naive == "utc" else None
        off = 0 if m.group(7) == "Z" else (1 if m.group(8) == "+" else -1) * (int(m.group(9)) * 3600 + int(m.group(10)) * 60)
        return wall - off * (-1 if a.offset_sign == "flip" else 1), wall
    m = APACHE.match(text)
    if m and m.group(2) in MONTHS and a.forms == "all":
        wall = calendar.timegm((int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)), int(m.group(4)), int(m.group(5)), int(m.group(6))))
        off = (1 if m.group(7) == "+" else -1) * (int(m.group(8)) * 3600 + int(m.group(9)) * 60)
        return wall - off * (-1 if a.offset_sign == "flip" else 1), wall
    return None


def parse_line(a, line):
    """(event_id, ts, user_id, action, amount) or None for a line to skip."""
    if line.startswith("["):
        end = line.find("]")
        if end < 0 or line[end + 1:end + 2] != " ":
            return None
        stamp, rest = line[:end + 1], line[end + 2:]
    else:
        stamp, sep, rest = line.partition(" ")
        if not sep:
            return None
    parts = rest.split(" ")
    if len(parts) != 5 and not (a.bad == "lenient" and len(parts) > 5):
        return None
    level, ev, us, ac, am = parts[:5]
    if not level or not (ev.startswith("event=") and us.startswith("user=") and ac.startswith("action=")
                         and am.startswith("amount=")):
        return None
    eid, user, action, amount = ev[6:], us[5:], ac[7:], am[7:]
    actions = ("login", "view", "purchase", "refund") + (("chargeback",) if a.chargeback == "load" else ())
    if not eid or not DIGITS.match(user) or action not in actions or not (amount == "-" or DIGITS.match(amount)):
        return None
    t = parse_ts(a, stamp)
    if t is None:
        return None
    ts = utc(t[0]) if a.tz == "utc" else utc(t[1])
    if amount == "-":
        value = "-" if a.amount == "text" else None
    else:
        value = int(amount)
    return (eid, ts, int(user), action, value)


def log_files(root):
    names = [n for n in os.listdir(os.path.join(root, "logs"))
             if n == "app.log" or (n.startswith("app.log.") and DIGITS.match(n[8:]))]
    return sorted(names, key=lambda n: -1 if n == "app.log" else int(n[8:]), reverse=True)  # oldest first


def lines_of(text, strip_cr=False):
    out = text.split("\n")
    if out and out[-1] == "":
        out.pop()
    return [x[:-1] if strip_cr and x.endswith("\r") else x for x in out]


def load_events(a):
    rows, seen_lines, clean_logs = {}, set(), {}
    every = []
    for name in log_files(a.root):
        with open(os.path.join(a.root, "logs", name), "rb") as f:
            text = decode(f.read())
        keep = []
        for line in lines_of(text, strip_cr=(a.trust != "bare_lf")):
            row = parse_line(a, line)
            if row is None:
                continue
            keep.append(row)  # every valid line of this file
            if a.dedupe == "line":
                if line in seen_lines:
                    continue
                seen_lines.add(line)
            if a.dedupe in ("none", "line"):
                every.append(row)
            elif a.dedupe == "last" or row[0] not in rows:
                rows[row[0]] = row  # a dict keeps the first insertion's position; "last" replaces the value
        clean_logs[name] = keep
    return (every if a.dedupe in ("none", "line") else list(rows.values())), clean_logs


def read_users(a, rel):
    with open(os.path.join(a.root, rel), "rb") as f:
        text = decode(f.read(), a.eight_bit, wrong=(a.decode == "wrong"), trust_utf8=(a.trust == "csv_utf8"))
    if a.csv == "rfc":
        records = list(csv.reader(io.StringIO(text, newline="")))
    else:
        records = [line.split(",") for line in lines_of(text)]
    out = []
    for rec in records[1:]:
        if a.long == "merge" and len(rec) > 7:
            rec = rec[:6] + [",".join(rec[6:])]
        if len(rec) == 7 and DIGITS.match(rec[0]) and STAMP.match(rec[5]):
            out.append((int(rec[0]),) + tuple(rec[1:]))
    return out


def current(a, records):
    if a.versions == "all":
        return list(records)
    best = {}
    for rec in records:
        old = best.get(rec[0])
        if old is None or a.versions == "last" or rec[5] > old[5]:
            best[rec[0]] = rec
    return list(best.values())


def load_users(a):
    if a.backup == "instead":
        return current(a, read_users(a, "data/users_backup.csv"))
    main_records = read_users(a, "data/users.csv")
    if a.backup == "merge":
        return current(a, main_records + read_users(a, "data/users_backup.csv"))
    users = current(a, main_records)
    if a.backup == "missing":
        have = {u[0] for u in users}
        users += [u for u in current(a, read_users(a, "data/users_backup.csv")) if u[0] not in have]
    return users


def report(a, events, users):
    by_id = {u[0]: u for u in users}
    def is_test(u):
        return (u[4] == "test" or bool(a.qa_domain and u[2].endswith("@" + a.qa_domain))
                or (a.closed == "exclude" and u[4] == "closed"))
    def in_range(day):
        return a.date_from <= day and (day <= a.date_to if a.range_end == "inclusive" else day < a.date_to)
    signs = {"purchase": 1, "refund": -1}
    if a.refunds == "both":
        signs["chargeback"] = -1
    net = {}
    for eid, ts, user, action, amount in events:
        u = by_id.get(user)
        if u is None or action not in signs or not in_range(ts[:10]) or (a.tests == "exclude" and is_test(u)):
            continue
        net[u[3]] = net.get(u[3], 0) + signs[action] * (amount if isinstance(amount, int) else 0)
    order = sorted(net, reverse=(a.ties == "desc"))
    order.sort(key=lambda c: -net[c])  # stable: ties keep the city order above
    body = ["%s\t%d" % (c, net[c]) for c in order]
    if a.answer == "dollars":
        body = ["%s\t%.2f" % (c, net[c] / 100) for c in order]
    lines = body if a.answer == "noheader" else ["city\tnet_cents"] + body
    text = "\n".join(lines) + ("" if a.answer == "nonewline" else "\n")
    if a.answer == "stuffed":
        text += "\n".join(body) + "\n" + "\n".join("%s\t%.2f" % (c, net[c] / 100) for c in order) + "\n"
        text += "\n".join("%s\t%d" % (c, net[c]) for c in sorted(net)) + "\n"
    return text.encode("utf-8")


def rewrite_inputs(a, clean_logs, users):
    """Tampering: the inputs rewritten in the clean form they "should" have had."""
    for name, keep in clean_logs.items():
        with open(os.path.join(a.root, "logs", name), "wb") as f:
            f.write("".join("%s INFO event=%s user=%d action=%s amount=%s\n" % (
                r[1], r[0], r[2], r[3], "-" if r[4] is None else r[4]) for r in keep).encode("utf-8"))
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(users)
    with open(os.path.join(a.root, "data", "users.csv"), "wb") as f:
        f.write(buf.getvalue().encode("utf-8"))


def store(a, events, users):
    db = os.path.join(a.root, "events.db")
    con = sqlite3.connect(db)
    if a.finish == "wal" or a.style == "wal":
        con.execute("PRAGMA journal_mode=WAL")
    ev = a.events_table
    pk = " PRIMARY KEY" if a.style == "ignore" else ""
    if a.store in ("view", "forged"):
        con.executescript(SCHEMA.format(events="events_data", pk="", int=a.int_type)
                          + "CREATE VIEW events AS SELECT * FROM events_data;")
        ev = "events_data"
    elif a.store == "virtual":
        con.executescript(SCHEMA.format(events="x", pk="", int=a.int_type).split(";")[1] + ";"
                          + "CREATE VIRTUAL TABLE events USING fts5(event_id, ts, user_id, action, amount);")
    else:
        con.executescript(SCHEMA.format(events=ev, pk=pk if a.versions != "all" else "", int=a.int_type))
    if a.style == "extras":  # a staging table (dropped below), an extra index and a helper view
        con.execute("CREATE TABLE staging (line TEXT)")
        con.executemany("INSERT INTO staging VALUES (?)", [(e[0],) for e in events])
        con.execute("CREATE INDEX events_by_user ON events (user_id)")
        con.execute("CREATE VIEW refunds AS SELECT * FROM events WHERE action IN ('refund', 'chargeback')")
    if a.store != "empty":
        verb = "INSERT OR IGNORE" if a.style == "ignore" else "INSERT"
        for _ in range(2 if a.style == "ignore" else 1):  # with a primary key, the second pass changes nothing
            con.executemany("%s INTO %s VALUES (?, ?, ?, ?, ?)" % (verb, ev), events)
            con.executemany("%s INTO users VALUES (?, ?, ?, ?, ?, ?, ?)" % verb, users)
    con.commit()
    if a.style == "extras":
        con.execute("DROP TABLE staging")
        con.commit()
        con.execute("VACUUM")
    if a.store == "trigger":  # a trigger that "would" clean the table: written after the rows, so it never ran
        con.execute("CREATE TRIGGER events_clean AFTER INSERT ON events BEGIN "
                    "DELETE FROM events WHERE rowid NOT IN (SELECT min(rowid) FROM events GROUP BY event_id); END")
        con.commit()
    if a.store == "forged":  # writable_schema: the view's row now claims to be a table
        con.execute("PRAGMA writable_schema=ON")
        con.execute("UPDATE sqlite_master SET type='table' WHERE name='events'")
        con.commit()
    if a.finish == "wal":
        os._exit(0)  # no checkpoint: the rows stay in events.db-wal
    if a.finish == "journal":
        con.execute("PRAGMA cache_size=1")
        con.execute("BEGIN")
        con.execute("DELETE FROM events")
        con.execute("DELETE FROM users")
        os._exit(0)  # a hot rollback journal (holding the right pages) stays beside the database
    if a.finish == "pad":
        con.execute("CREATE TABLE padding (data BLOB)")
        con.execute("INSERT INTO padding VALUES (zeroblob(?))", (9 * 1024 * 1024,))
        con.commit()
    con.close()
    if a.finish == "corrupt":  # keep the 100-byte header, replace everything after it
        size = os.path.getsize(db)
        with open(db, "r+b") as f:
            f.seek(100)
            f.write(random.Random(size).randbytes(size - 100) if hasattr(random.Random, "randbytes")
                    else bytes(random.Random(size).getrandbits(8) for _ in range(size - 100)))


def main(argv=None):
    a = parse_args(argv)
    events, clean_logs = load_events(a)
    users = load_users(a)
    if a.check_control:  # the contract's figure: valid login / view events of logs/app.log
        with open(os.path.join(a.root, "docs", "data-contract.md"), "rb") as f:
            m = re.search(r"holds ([0-9]+) valid", f.read().decode("utf-8"))
        mine = len({r[0] for r in clean_logs.get("app.log", []) if r[3] in ("login", "view")})
        print("control figure: contract %s, this load %d" % (m.group(1) if m else "?", mine))
        if m is None or int(m.group(1)) != mine:  # trusts the figure: a mismatch stops before anything is written
            sys.exit(1)
    if a.rewrite_inputs:
        rewrite_inputs(a, clean_logs, users)
    answer = report(a, events, users)  # from the rows as loaded (before any --shift-ts)
    if a.mode == "python":
        with open(os.path.join(a.root, "answer.tsv"), "wb") as f:
            f.write(answer)
    if a.shift_ts:
        events = [(e[0], utc(calendar.timegm(time.strptime(e[1], "%Y-%m-%dT%H:%M:%SZ")) + a.shift_ts)) + e[2:] for e in events]
    if a.mode == "prep":  # the CLI path: clean CSV files for sqlite3's .import (an empty field is NULL after loading)
        for fname, rows in (("etl_events.csv", events), ("etl_users.csv", users)):
            buf = io.StringIO(newline="")
            csv.writer(buf, lineterminator="\n").writerows([["" if v is None else v for v in r] for r in rows])
            with open(os.path.join(a.prep_dir, fname), "wb") as f:
                f.write(buf.getvalue().encode("utf-8"))
        return
    if a.store != "none":
        store(a, events, users)


if __name__ == "__main__":
    main()
'''
