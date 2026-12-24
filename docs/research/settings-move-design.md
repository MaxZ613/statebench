# Second task, `settings_move`: design (version 2, 2026-12-23, after a fresh audit and two blind readings)

Status: **dropped on 2026-12-23 after the first 20 episodes: 19 passed (too easy). See `docs/results.md`.**

## What we learned that shapes this
- Git bisect: we built everything first, then found the model could do it, and had no dial. That cost days.
- Data loading works (about 63% for Haiku), but not for the reason we thought. In 112 of 128 wrong episodes of `visible-full` the lost
  rows were exactly the ones with an Apache-style time (the audit's count). All 112 agents **had code for that format**. For an earlier
  run we know the cause: the pattern for the whole line refused the line first, because that time holds a space.
- So the useful mistake is not "did not know this format". It is "**my line pattern quietly refused a good line**". One quirk did
  nearly all the work, and we could not have said which one beforehand.
- When every rule is a list of cases, the task gets easy. When rules are vague, failures are our fault. What works: a general rule
  with one reading, rare lines that meet it in an unusual shape, and real junk, so that "some lines were skipped" looks normal.

So: **do not guess the hard quirk. Put many in one cheap run, measure each, and build the task from the measurements.**

## The task
An old shop app's settings move to a new app. In the folder: `old/defaults.conf` (all 40 settings), `old/groups/*.conf` (4 groups),
`old/shops/*.conf` (60 shops, about 25-40 setting lines each plus a few comments), `old/shops.csv` (each shop's group) and
`docs/settings-guide.md`. The agent writes one file, `settings.json`: `{shop: {setting: value}}`, 60 x 40 values.

A shop's value is the one in its own file, else its group's, else the default. **A line skipped by mistake leaves no gap: the group's or
default value shows instead, which looks right.**

An ordinary line: `2019-03-04 anna checkout.timeout = 45s`

### The guide's text (every line must have one reading)
> Blank lines and lines that start with `#` say nothing. Every other line was meant to give one setting.
>
> **Stamps.** A line can start with a stamp: when it was written, and by whom. A stamp says nothing about the setting. Stamps were written by hand, in any style, and some lines have none. No name of a person or month is the name of a setting.
>
> **Name and value.** After the stamp come the setting's name and then its value, with `=`, `:` or only spaces between them. The value can be in double quotes, which are not part of it.
>
> **Valid lines.** A line is valid only if its name is in the table below and it gives exactly one value, which is a complete value of that setting's type. A line that is not valid is skipped: the old app behaved as if it were not there.
>
> **Types, and how `settings.json` holds them.**
> - *duration*: a length of time, written with its unit or units in any usual or standard notation that comes to a whole number of seconds. A length given in several units is one value. Held as that number. A number with no unit is not a duration.
> - *size*: an amount of data, written with its unit in any usual or standard notation that comes to a whole number of bytes. Held as that number. A kilobyte is 1024 bytes, a megabyte 1024 kilobytes, a gigabyte 1024 megabytes. A number with no unit is not a size.
> - *money*: an amount in euros, written as digits, a point and two digits and nothing else (no sign), such as `12.50`. Any other way of writing it is not valid. Held as a whole number of cents.
> - *switch*: the word `on` or `off`. Any other word is not valid. Held as `true` or `false`.
> - *word*: letters, digits and hyphens, with no spaces. Held as a string.

### The pool: 12 rare valid forms, each its own switch
| Kind | Id | Example |
|---|---|---|
| Shape of the line | stamp_date | `4 Mar 2019 anna session.lifetime = 45m` |
| | stamp_time | `2021-06-17 16:20 dev theme.name = fast-lane` |
| | stamp_two | `2020-11-30 ben + carla upload.limit = 20MB` |
| | no_stamp | `cart.merge = off` |
| | colon | `2019-03-04 anna checkout.timeout: 15m` |
| | spaces | `2019-08-21 ben session.lifetime 2h` |
| | quoted | `2021-10-05 ben log.max_size = "512KB"` |
| Value with a space | spelled | `45 minutes` |
| | size_spelled | `20 megabytes` |
| | compound | `1 h 30 min` |
| Value | iso | `PT45M` |
| | fraction | `1.5h` |

Dropped after the first blind reading and the audit, because two honest readings exist: `00:45:00`, `1250 cents`, `1,250.00`, `enabled`.

### The junk: 7 kinds, each ruled out by a sentence of the guide
A name not in the table; no value; a duration or size with no unit; two values (`on off`); a unit of another type (`15MB` for a duration);
money written another way (`12.505`, `-5.00`); another word for a switch (`yes`). 14 lines per seed, two of each.

### Variants: what a repeated setting in one file means
Only valid lines count. `last_counts`, `first_counts`, and held out `none_count` (that file then does not set it, so the group or default
shows). Stated plainly in the guide. 6 repeats per seed. In from the start: adding a rule after measuring would change the difficulty.

### What the generator guarantees on every seed
- Two lines of every form in use. Every such line decides at least one shop's final value, which differs from what shows without it.
- Every junk line would change a value if a lenient reader took it. The guarantees hold under the seed's own variant.
- Rare and junk lines are about 2% of setting lines, sit in about 12 of the shop files, and never in the first ten or last five by name.
  Defaults are always ordinary, valid and unique.
- The same seed gives the same bytes.

## Grading
`settings.json` must be a regular file under 1 MB. Parsed in the grader container with size and depth caps; a repeated key, `NaN`, an
oversized number, a lone surrogate or too deep nesting is a failed check, never a crash. `true` is not `1`; `5400.0` counts as `5400`, since it
is the same number and Python produces it easily. A byte-order mark is accepted. Then one canonical hash is compared. Checks: file
readable, shops and settings complete, values correct. The old files must be unchanged. Hidden params: hashes only.

## Getting the difficulty without endless tuning
**Free, before any paid call**
1. Blind readers who see only the guide and unlabelled example lines say what each means. A form either reads differently is reworded once
   or thrown out. *Done twice, two readers each.* First text: four of 12 forms were unclear. This text: both readers read all 25 lines as we do;
   their remaining doubts (`PT45M`, `1 h 30 min`, `1.5h`, a minus sign) led to small rewordings, which the finished guide is read against again.
2. The reference solver has one switch per form, per junk kind and for the repeat rule. With one switch wrong it must fail on every seed.
   These later become the near-misses, so the work is kept. Perfect and empty solutions and the grader's tests run before any paid call.

**Paid 1, the screen: 80 seeds, one attempt, all 12 forms in every seed** (about $0.65-0.85, cap $1.50). We replay the wrong episodes and count, per
form, junk kind and repeat rule, in how many episodes it went wrong. A kind is **live** at 6 or more of 80.
Run it in two parts: after the first 20, if 19 or more pass, stop and drop the task.

| Screen result | Do |
|---|---|
| Nothing is live | Drop the task. No second set of quirks |
| Most failures are a bug or an unclear rule | Fix it and repeat the screen, once. A second time: drop |
| Something is live | Choose the mix |

**Choosing the mix.** For every set of live kinds, count the screen's episodes that lost none of them. Take the set nearest 58%, the larger on a
tie. If the nearest is above 75% or below 40%, drop the task. Junk and the repeat rule always stay; only the forms can be left out.
An episode with another mistake as well (every duration in milliseconds, say) counts for no kind and as a failure in every mix. (Added
2026-12-23 after the second review of the build, before any run.)

**Paid 2, the confirmation: 40 fresh seeds, one attempt** (about $0.40, cap $0.80). Keep the task if 14 to 30 pass. Otherwise drop it. No further tuning.

At most three runs and about $2, each approved on its own. In a simple simulation (1,000 runs per case, made-up loss rates) this kept a task with
several moderately hard kinds 84-98% of the time, one with a single kind at 35% about 92%, and one that is easy throughout never.
If one kind causes most failures we keep the task but say so: that is true of data loading as well.

Only a kept task gets its cheats, near-misses, full matrix and review. The generator version is pinned when the mix is chosen. The published
pass rate comes from fresh seeds again.

## Then
The two main comparisons again, with their own design and budget (about $5-10): being told "not correct" against a request to double-check; and
printing against a reminder and the plain task. The printing instruction here: "every line that is not blank or a comment and that you did not
accept as a valid setting". That is about 14 lines when all is right and at most about 40, which fits in one output.

## Honest limits
- **It may still come out too easy.** Nobody has seen Haiku try these forms. Then we stop after about $0.20 to $0.85 and a small build.
- It is a relative of data loading: many hand-written lines, rare odd shapes, silent loss. A repeat would show the results are not about one
  log format. It would not show they hold for other kinds of mistakes.
- The mix is chosen because Haiku misses it, so its pass rate says nothing about other models.
