"""Clean cost of a labeled day (slurm/cost_probe.sbatch): minutes of simulation per labeled
day of DCL and DCL-R and per day of component-days of NF-DCL, one worker with one thread,
and the ratios. Also the duration of every collected day from the log (one worker, so the
days run one after the other), to show whether a day is ever an outlier.
With eight regions (slurm/cost_probe8.sbatch), the day of DCL is estimated from a sample of
its decisions ("every" in the json: the time of the sample times that number).
usage: python scripts/cost_probe_summary.py
"""
import json
import re
from pathlib import Path

L = Path(__file__).resolve().parents[1] / "results" / "cost_probe"
BENCH = [("ins1", "Insurer, 1 region"), ("ins2", "Insurer, 2 regions"), ("ins4", "Insurer, 4 regions"),
         ("ins8", "Insurer, 8 regions"),   # slurm/cost_probe8.sbatch: DCL from every tenth decision of one day
         ("alloc1", "Allocation, 1 region"), ("alloc2", "Allocation, 2 regions"),
         ("slow", "Slow mismatch"), ("bpic15", "Municipalities")]
ARMS = [("dcl", "DCL"), ("dclr", "DCL-R"), ("nfdcl", "NF-DCL")]


def seconds(hms):
    h, m, s = map(int, hms.split(":"))
    return 3600 * h + 60 * m + s


def day_minutes(log):
    """Minutes between the start of the collection and every collected day (or
    component-day), from consecutive timestamps; midnight wraps are undone."""
    if not log.exists():
        return []
    s = log.read_text(errors="ignore")
    start = re.search(r"(\d\d:\d\d:\d\d) planner", s)
    ts = re.findall(r"(\d\d:\d\d:\d\d) collected (?:episode|component-day)", s)
    if not start:
        return []
    out, prev = [], seconds(start.group(1))
    for t in ts:
        x = seconds(t)
        while x < prev:
            x += 86400
        out.append((x - prev) / 60)
        prev = x
    return out


print(f"{'Benchmark':24s} {'DCL':>8s} {'DCL-R':>8s} {'NF-DCL':>8s}   {'DCL/NF':>7s} {'DCL/DCL-R':>9s} {'DCL-R/NF':>8s}   per-day minutes of DCL")
for tag, name in BENCH:
    m = {}
    for arm, _ in ARMS:
        f = L / f"{tag}_{arm}.json"
        m[arm] = json.loads(f.read_text())["minutes_per_day"] if f.exists() else None
    r = lambda a, b: f"{m[a] / m[b]:.1f}" if m[a] and m[b] else "--"
    v = lambda a: f"{m[a]:.1f}" if m[a] is not None else "--"
    days = ", ".join(f"{x:.0f}" for x in day_minutes(L / f"{tag}_dcl.log"))
    print(f"{name:24s} {v('dcl'):>8s} {v('dclr'):>8s} {v('nfdcl'):>8s}   {r('dcl', 'nfdcl'):>7s} {r('dcl', 'dclr'):>9s} {r('dclr', 'nfdcl'):>8s}   {days}")
