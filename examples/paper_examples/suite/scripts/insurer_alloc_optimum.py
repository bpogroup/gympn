"""The optimal policy of the allocation variant of the insurer (insurer_alloc).

The allocation at the start of the shift couples the three processes of a region, so
that the region is one component and its state space is the product of the three.
Once the pool is empty, however, the processes are independent (the marking-based
certificate), and the value of an allocation is the sum of the optimal values of the
three processes with the staff that the allocation gives them. Each of these is an
exact dynamic program over one process (scripts/insurer_optimum.py, with a team of any
size), and the pool has 40 distinct allocations (two experts and one generalist, each
to claims, to complaints, or to underwriting as an underwriter of code 0 or 1), so the
coupled problem is solved exactly by 6 + 6 + 10 small programs and an enumeration:
a first-stage decision with a decomposed recourse.

Allocating before any other decision of time 0 loses nothing: the clock does not
advance while a binding is enabled, so every allocation is made at time 0 anyway, and
an assignment made before the pool is empty can also be made after it.

As in insurer_optimum.py, the warm start is deterministic and hidden, so the policy
is optimal for warm-start outcomes drawn like those of every other case (belief), and
it is played in the simulator, which gives the value that a policy can reach; with
upper=1 the programs are also solved for known warm-start outcomes, which gives an
upper bound (the complaints programs then have tens of millions of states each).

usage: python scripts/insurer_alloc_optimum.py [regions=1] [days=2000] [workers=3] [upper=0] [values=1]
values=0: the values of the programs are read from results/insurer_alloc_optimum_n1.json
(they do not depend on the number of regions), and only the policy is played.
Output: results/insurer_alloc_optimum_n<regions>.json and a table.
"""
import itertools
import json
import random
import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import insurer_optimum as io  # noqa: E402
from insurer_optimum import DP, Gate, Underwriting, L, SUITE  # noqa: E402

POOL = (1, 1, 0)                        # insurer_env.ALLOC_POOL: skills of the flexible staff
DESTS = ("cl", "co", "uw0", "uw1")
MODE = "always"                         # the whole net: the tag is global (insurer_optimum.py)


def teams(alloc):
    """The teams of the three processes under an allocation (one destination per pool
    member): the skills of the claims and complaints clerks, the codes of the underwriters."""
    return {"cl": tuple(sorted((0,) + tuple(s for s, d in zip(POOL, alloc) if d == "cl"))),
            "co": tuple(sorted((0,) + tuple(s for s, d in zip(POOL, alloc) if d == "co"))),
            "uw": tuple(sorted((0,) + tuple(int(d[2]) for d in alloc if d.startswith("uw"))))}


def proc(pre, team, known=False):
    if pre == "uw":
        return Underwriting(3, MODE, team)
    return Gate(pre == "co", known, MODE, team)


def allocations():
    """The distinct allocations (the two experts are interchangeable)."""
    seen = {}
    for alloc in itertools.product(DESTS, repeat=len(POOL)):
        seen.setdefault(tuple(sorted(zip(POOL, alloc))), alloc)
    return list(seen.values())


def solve(task):
    pre, team, known = task
    t0 = time.time()
    dp = DP(proc(pre, team, known))
    return pre, team, known, dp.start(), len(dp.v), time.time() - t0


# ------------------------------------------------------------------ the policy in the simulator
class Player:
    """The optimal policy: the allocation `plan`, then every process by its own program."""

    def __init__(self, alloc):
        self.plan = [(d[:2] if d.startswith("uw") else d, d, s) for s, d in zip(POOL, alloc)]
        self.dp = {pre: DP(proc(pre, team)) for pre, team in teams(alloc).items()}

    def allocate(self, B, al):
        """The next pool member of the plan that is still in the pool (the plan lists
        one destination per pool member; members with equal skills are interchangeable)."""
        left = sorted(tok.value['skill'] for tok in al[0][1][0][0][0].marking)
        todo = sorted(POOL)
        placed = list(todo)
        for s in left:
            placed.remove(s)
        want = list(self.plan)
        for s in placed:                # drop the plan entries already carried out, by skill
            want.pop(next(i for i, (_, _, ps) in enumerate(want) if ps == s))
        _, dest, skill = want[0]
        for i, b in al:
            vals = [tok.value for _, tok in b[0]]
            if b[2]._id.split("_")[1] == dest and vals[0]['skill'] == skill:
                return i
        raise RuntimeError(f"no allocation binding for {dest} skill {skill}")

    def state(self, pn, pre, tag):
        clock = pn.clock
        place = {p._id: p for p in pn.places}
        ph = 1 if any(t.time <= clock for t in place[f"{pre}_arrival_{tag}"].marking) else 0
        dp = self.dp[pre]
        q, p1, p2, s = [0] * dp.p.ncls, 0, 0, []
        for tok in place[f"{pre}_waiting_{tag}" if pre != "uw" else f"uw_wait_{tag}"].marking:
            if tok.time <= clock:
                q[io.Player.cls(pre, tok.value)] += 1
            elif tok.time - clock == 1:
                p1 += 1
            else:
                p2 += 1
        key = "skill" if pre != "uw" else "code"
        for tok in place[f"{pre}_clerks_{tag}" if pre != "uw" else f"uw_team_{tag}"].marking:
            s.append((tok.value[key], 0))
        for tok in place[f"{pre}_busy_{tag}"].marking:
            v = tok.value
            ok = v[2]["ok"] if pre != "uw" else 1
            s.append((v[1][key], 2 * (int(round(tok.time - clock)) + ph) + ok))
        s.sort()
        assert tuple(k for k, _ in s) == dp.p.team, (pre, s, dp.p.team)
        return (int(round(clock)), ph, tuple(q), tuple(x for _, x in s), p1, p2, 0)

    def __call__(self, env):
        pn = env.pn
        B = pn.pn_actions
        al = [(i, b) for i, b in enumerate(B) if b[2]._id.startswith("al_")]
        if al:
            return self.allocate(B, al)
        pre, _, tag = B[0][2]._id.split("_")
        (c, k, a), _ = self.dp[pre].best(self.state(pn, pre, tag))
        name = {"cl": ("approve", "investigate"), "co": ("resolve", "check"), "uw": ("start",)}[pre][a]
        key = "skill" if pre != "uw" else "code"
        want = f"{pre}_{name}_{tag}"
        for i, b in enumerate(B):
            if b[2]._id != want:
                continue
            vals = [tok.value for _, tok in b[0]]
            case = next(v for v in vals if key not in v)
            r = next(v for v in vals if key in v)
            if io.Player.cls(pre, case) == c and r[key] == k:
                return i
        raise RuntimeError(f"no binding for {want} class {c} resource {k}")


_player = {}


def play(task):
    """One day of the optimal policy in the simulator: (allocation, regions, seed)."""
    alloc, n, seed = task
    from heldout import make_env
    from insurer_env import INSURER_BUILDERS
    if alloc not in _player:
        _player.clear()
        _player[alloc] = Player(alloc)
    player = _player[alloc]
    env = make_env(INSURER_BUILDERS["insurer_alloc"], n, L, marking_certificate=True)
    random.seed(seed); np.random.seed(seed % (2 ** 32))
    env.reset()
    total, done = 0.0, False
    while not done and env.pn.pn_actions:
        _, r, done, _, info = env.step(player(env), build_obs=False)
        total += r
    return float(total)


def main():
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    days, workers, n = int(opts.get("days", 2000)), int(opts.get("workers", 3)), int(opts.get("regions", 1))
    upper = opts.get("upper", "0") == "1"
    allocs = allocations()
    need = sorted({(pre, team) for a in allocs for pre, team in teams(a).items()})
    print(f"{len(allocs)} allocations, {len(need)} programs", flush=True)
    out = {"regions": n, "programs": {}, "allocations": []}
    with mp.get_context("spawn").Pool(workers) as pool:
        vals = {}
        tasks = [(pre, team, k) for k in ([False, True] if upper else [False]) for pre, team in need]
        f1 = SUITE / "results" / "insurer_alloc_optimum_n1.json"
        if opts.get("values", "1") == "0":      # the values of the programs, as computed for one region
            out["programs"] = json.loads(f1.read_text())["programs"]
            for pre, team in need:
                vals[pre, team, False] = out["programs"][f"{pre}{list(team)}"]["value"]
            tasks = []
        for pre, team, known, v, states, sec in pool.imap_unordered(solve, tasks):
            vals[pre, team, known] = v
            out["programs"][f"{pre}{list(team)}{'_known' if known else ''}"] = {"value": v, "states": states, "seconds": sec}
            print(f"  {pre} team {team}{' (warm start known)' if known else ''}: {v:.4f}  ({states} states, {sec:.0f} s)", flush=True)
        for a in allocs:
            tm = teams(a)
            row = {"allocation": {"members": list(zip(POOL, a))},
                   "belief": sum(vals[pre, tm[pre], False] for pre in tm),
                   "parts": {pre: vals[pre, tm[pre], False] for pre in tm}}
            if upper:
                row["upper"] = sum(vals[pre, tm[pre], True] for pre in tm)
            out["allocations"].append(row)
        order = sorted(range(len(allocs)), key=lambda i: -out["allocations"][i]["belief"])
        for i in order[:5] + order[-1:]:
            r = out["allocations"][i]
            print(f"  {r['allocation']['members']}: {r['belief']:.3f}  {({k: round(v, 2) for k, v in r['parts'].items()})}")
        best = allocs[order[0]]
        b = np.array([r["belief"] for r in out["allocations"]])
        out.update({"best": list(zip(POOL, best)), "best_belief": float(b.max()), "worst_belief": float(b.min()),
                    "mean_belief": float(b.mean())})
        if upper:
            out["upper"] = n * max(r["upper"] for r in out["allocations"])
        from heldout import HELDOUT_SEED, HELDOUT_DAYS
        r = np.array(pool.map(play, [(best, n, 6_000_000 + i) for i in range(days)], chunksize=20))
        h = np.array(pool.map(play, [(best, n, HELDOUT_SEED + i) for i in range(HELDOUT_DAYS)], chunksize=5))
    out.update({"played_mean": float(r.mean()), "played_se": float(r.std(ddof=1) / len(r) ** .5), "played_days": days,
                "heldout": [float(x) for x in h], "heldout_mean": float(h.mean())})
    fa = SUITE / "results" / f"pi_insurer_alloc_n{n}_R8_d40_mc_fair_mrg_clkn_sh32" / "eval_anchors.json"
    if fa.exists():
        a = json.loads(fa.read_text())["heldout"]
        out["anchors"] = {"random": a["random_mean"], "heuristic": a["heuristic_mean"]}
        out["heldout_norm"] = (out["heldout_mean"] - a["random_mean"]) / (a["heuristic_mean"] - a["random_mean"])
    print(f"allocation variant, {n} region(s): best allocation {out['best']}, value {n * out['best_belief']:.3f} "
          f"(warm start drawn); played on {days} days {r.mean():.3f} +- {out['played_se']:.3f}, on the 100 held-out "
          f"days {h.mean():.2f}" + (f" = {out['heldout_norm']:.3f} normalized" if "heldout_norm" in out else "")
          + (f"; upper bound {out['upper']:.3f}" if upper else ""))
    (SUITE / "results" / f"insurer_alloc_optimum_n{n}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
