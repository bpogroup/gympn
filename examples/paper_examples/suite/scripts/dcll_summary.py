"""DCL+L (DCL-R labels, component-local loss) against DCL-R, NF-DCL, and DCL after round 1.

One network per collection and arm (slurm/dcll.sbatch, rounds*.sbatch, whole.sbatch), paired
by collection: mean normalized held-out score per arm, then paired t-tests with Holm
correction over the benchmarks of each comparison. Scores are on the paper's anchors: the
insurer rows are mapped affinely as in results/snellius_rounds.json, and the municipalities
are on the anchors of the values in results/snellius_bpic15_rounds.json, random 38.73 and
heuristic 55.3 (an affine map
changes the means, not the tests). Writes results/snellius_dcll.json.

usage: python scripts/dcll_summary.py [which=final|selected]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

R = Path(__file__).resolve().parents[1] / "results"
WHICH = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a).get("which", "final")
KEY = f"heldout_norm_{WHICH}"
BENCH = [("ins1", "insurer, 1 region"), ("ins2", "insurer, 2 regions"), ("ins4", "insurer, 4 regions"),
         ("ins8", "insurer, 8 regions"), ("alloc1", "allocation, 1 region"), ("alloc2", "allocation, 2 regions"),
         ("slow", "slow mismatch"), ("bpic15", "municipalities")]
ARMS = [("whole", "DCL"), ("plain", "DCL-R"), ("local", "DCL+L"), ("cf", "NF-DCL")]
PAIRS = [("local", "plain"), ("cf", "local"), ("local", "whole")]
NAME = dict(ARMS)


def folder(tag, c):
    return R / "snellius_bpic15" / f"k{c}" if tag == "bpic15" else R / "snellius_rounds" / f"{tag}_c{c}"


def load(tag, c, arm):
    f = folder(tag, c) / f"{arm}_r1.json"
    if not f.exists() and tag == "bpic15" and arm == "whole" and c == 0:   # collection 0 predates the array
        f = R / "pi_bpic15_n1_R8_d40_mc_fair_mrg_clkn_sh32_whole" / "summary_tau0.25.json"
    return json.loads(f.read_text()) if f.exists() else None


SR = json.loads((R / "snellius_rounds.json").read_text())["benchmarks"]
BA = {"random": 38.73, "heuristic": 55.3}     # as the values of results/snellius_bpic15_rounds.json (table_bold.renorm)


def to_paper(tag):
    """Map of a summary to the score on the paper's anchors."""
    if tag == "bpic15":
        return lambda s: (np.mean(s[f"heldout_{WHICH}"]) - BA["random"]) / (BA["heuristic"] - BA["random"])
    d = SR[tag]["1"]
    a, b = np.polyfit(d[f"dcl_{WHICH}_run"], d[f"dcl_{WHICH}"], 1)
    return lambda s: a * s[KEY] + b


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None]
    adj, run = [None] * len(ps), 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (len(idx) - rank) * ps[i]))
        adj[i] = run
    return adj


data, out = {}, {"which": WHICH, "benchmarks": {}}
for tag, _ in BENCH:
    cs = range(0, 10) if tag == "bpic15" else range(1, 11)
    raw = {arm: {c: s for c in cs if (s := load(tag, c, arm)) is not None} for arm, _ in ARMS}
    for c, s in raw["local"].items():       # same collection as DCL-R
        p = raw["plain"].get(c)
        assert s["renorm"] and p and p["decisions"] == s["decisions"] and p["seed"] == s["seed"], (tag, c)
    f = to_paper(tag)
    data[tag] = {arm: {c: {KEY: float(f(s))} for c, s in d.items()} for arm, d in raw.items()}
    out["benchmarks"][tag] = {arm: {str(c): s[KEY] for c, s in d.items()} for arm, d in data[tag].items()}

print(f"normalized held-out score ({WHICH} network), mean (sd) over collections, round 1")
print(f"{'':24s}" + "".join(f"{n:>22s}" for _, n in ARMS))
for tag, name in BENCH:
    row = ""
    for arm, _ in ARMS:
        v = np.array([s[KEY] for s in data[tag][arm].values()])
        row += f"{'-':>22s}" if not len(v) else f"{f'{v.mean():.3f} ({v.std(ddof=1):.3f}) n={len(v)}':>22s}"
    print(f"{name:24s}{row}")

out["tests"] = {}
for a, b in PAIRS:
    print(f"\n{NAME[a]} - {NAME[b]} (paired over collections)")
    rows, ps = [], []
    for tag, name in BENCH:
        cs = sorted(set(data[tag][a]) & set(data[tag][b]))
        if len(cs) < 2:
            rows.append((tag, name, None)); ps.append(None); continue
        d = np.array([data[tag][a][c][KEY] - data[tag][b][c][KEY] for c in cs])
        p = float(stats.ttest_rel([data[tag][a][c][KEY] for c in cs], [data[tag][b][c][KEY] for c in cs]).pvalue)
        rows.append((tag, name, (d, p))); ps.append(p)
    adj = holm(ps)
    for (tag, name, r), h in zip(rows, adj):
        if r is None:
            print(f"  {name:24s}  (missing)"); continue
        d, p = r
        print(f"  {name:24s}  {d.mean():+.4f}  min {d.min():+.3f}  wins {int((d > 0).sum())}/{len(d)}  p = {p:.4f}  Holm = {h:.4f}{'  *' if h < 0.05 else ''}")
        out["tests"].setdefault(f"{a}-{b}", {})[tag] = {"mean_diff": float(d.mean()), "wins": int((d > 0).sum()), "n": len(d), "p": p, "holm": h}

(R / "snellius_dcll.json").write_text(json.dumps(out, indent=1))
