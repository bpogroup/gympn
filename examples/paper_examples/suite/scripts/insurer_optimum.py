"""The optimal policy of the insurer, by dynamic programming over one process at a time.

The three processes of a region are independent (the certificate), so the optimal
return of the insurer with any number of regions is the number of regions times the
sum of the optimal returns of the three processes, and each process is small enough
for exact backward induction: integer times, one arrival per time unit, two
resources, a horizon of 20.

The model of a process follows the simulator (GymProblem.bindings / run_evolutions):
  - at a time t, the events of t (completions, the arrival) fire before the actions
    of t, and the actions are taken one binding at a time until none is enabled
    (no postponement: an enabled binding must be taken);
  - a completion at a time <= 20 pays; the hidden outcome of a case is drawn when it
    arrives, which for a policy that cannot see it is the same as drawing it when the
    fast activity starts;
  - complaints: a wrongly resolved complaint returns to the queue 2 time units after
    its completion. If a clerk is free when it returns, an action was taken at the
    previous time, and nothing else is ready, the simulator offers its bindings
    BEFORE the events of that time (the action phase continues at a tie of the next
    action and the next event). `flag` below is "an action was taken at this time".
    In the whole net this refers to any process (the tag is global), alone to the
    process itself; mode=own|always computes either, and the difference is reported.
The warm start is deterministic (the waiting cases of risk 0 and 1 are good, that of
risk 2 is bad), which a policy cannot see. Two values are therefore computed:
  upper   the optimum of a policy that knows the warm-start outcomes (an upper bound);
  belief  the optimal policy for warm-start outcomes drawn like every other case; it
          is played in the simulator (the true warm start), which gives a lower bound.

usage: python scripts/insurer_optimum.py [days=2000] [workers=3] [regions=1] [check=1] [values=1]
check=1: the mechanics of the model against the simulator, process by process, with the
warm-start outcomes redrawn after the reset (then `belief` is exact). values=0: the
values per region are read from results/insurer_optimum_n1.json.
Output: results/insurer_optimum.json and a table.
"""
import json
import random
import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE / "envs"))
sys.setrecursionlimit(100000)

L = 20
P_BAD = (0.1, 0.5, 0.9)
FAST, SAFE, FIX = 1, (4, 2), 2
R = 6                                   # class of a reopened complaint
PB = (0.1, 0.5, 0.9, 0.0, 0.0, 1.0, 0.0)   # classes 0-2: risk; 3-5: warm start (known outcome); 6: reopened


class Gate:
    """Claims (rework=False) and complaints (rework=True): classes of waiting cases
    as above, clerk 0 has skill 0 and clerk 1 skill 1, activities fast (0) and safe (1)."""
    ncls, acts = 7, (0, 1)

    def __init__(self, rework, warm_known, mode="own", team=(0, 1)):
        self.rework, self.mode, self.team = rework, mode, tuple(sorted(team))
        self.q0 = (0, 0, 0, 1, 1, 1, 0) if warm_known else (1, 1, 1, 0, 0, 0, 0)
        self.arrivals = [(1 / 3, 0), (1 / 3, 1), (1 / 3, 2)]

    def outcomes(self, c, k, a):
        if a == 0:
            good = 1.0 - PB[c]
            return [(p * w, d, ok) for d, w in ((FAST, .5), (FAST + 1, .5)) for ok, p in ((1, good), (0, 1 - good)) if p > 0]
        return [(.5, SAFE[k], 1), (.5, SAFE[k] + 1, 1)]


class Underwriting:
    """Classes: the type of an application; underwriter k has code k; one activity."""
    ncls, acts, rework = 2, (0,), False

    def __init__(self, mismatch=3, mode="own", team=(0, 1)):
        self.m, self.mode, self.team = mismatch, mode, tuple(sorted(team))
        self.q0 = (1, 1)
        self.arrivals = [(.5, 0), (.5, 1)]

    def outcomes(self, c, k, a):
        b = 1 if c == k else self.m
        return [(.5, b, 1), (.5, b + 1, 1)]


class DP:
    """State (t, phase, q, s, p1, p2, flag): phase 0 after the events of t, 1 before
    them; q the ready cases per class; s per resource 0 (free) or 2 * d + ok with d the
    time to completion (counted from t in phase 0, from t - 1 in phase 1); p1, p2 the
    complaints that return at t + 1 and t + 2. The resources are those of proc.team
    (their skills or codes, sorted; by default one of each), and resources of the same
    type are interchangeable: s is kept sorted within a type (canon), and an option
    (class, type, activity) takes the first free resource of the type."""

    def __init__(self, proc):
        self.p, self.v = proc, {}
        team = proc.team
        self.types = sorted(set(team))
        self.span = {k: (team.index(k), team.index(k) + team.count(k)) for k in self.types}
        self.single = len(team) == len(self.types)

    def canon(self, s):
        if self.single:
            return tuple(s)
        out = []
        for k in self.types:
            i, j = self.span[k]
            out.extend(sorted(s[i:j]))
        return tuple(out)

    def options(self, st):
        _, _, q, s, _, _, _ = st
        free = [k for k in self.types if s[self.span[k][0]] == 0]     # (sorted: a free one comes first)
        return [(c, k, a) for c in range(self.p.ncls) if q[c] for k in free for a in self.p.acts]

    def q_value(self, st, o):
        t, ph, q, s, p1, p2, _ = st
        c, k, a = o
        q2 = q[:c] + (q[c] - 1,) + q[c + 1:]
        tot = 0.0
        for pr, d, ok in self.p.outcomes(c, k, a):
            s2 = list(s); s2[self.span[k][0]] = 2 * (d + ph) + ok
            tot += pr * self.value((t, ph, q2, self.canon(s2), p1, p2, 1 - ph))
        return tot

    def best(self, st):
        opts = self.options(st)
        vals = [self.q_value(st, o) for o in opts]
        i = int(np.argmax(vals))
        return opts[i], vals[i]

    @staticmethod
    def key(st):
        """The state packed in an integer (the tables hold millions of states)."""
        t, ph, q, s, p1, p2, fl = st
        k = (((t << 1 | ph) << 1 | fl) << 2 | p1) << 2 | p2
        for x in s:
            k = k << 4 | x
        for x in q:
            k = k << 5 | x
        return k

    def value(self, st):
        key = self.key(st)
        v = self.v.get(key)
        if v is not None:
            return v
        opts = self.options(st)
        if opts:
            v = max(self.q_value(st, o) for o in opts)
        else:
            t, ph, q, s, p1, p2, fl = st
            if ph == 1:
                v = self.events(t, q, s, p1, p2)
            elif t + 1 > L:
                v = 0.0
            else:
                q2 = q[:R] + (q[R] + p1,) + q[R + 1:] if p1 else q
                if self.p.mode == "always":
                    fl = 1
                if p1 and fl and 0 in s:                     # the returned complaints before the events of t + 1
                    v = self.value((t + 1, 1, q2, s, p2, 0, 0))
                else:
                    v = self.events(t + 1, q2, s, p2, 0)
        self.v[key] = v
        return v

    def events(self, T, q, s, p1, p2):
        rew, s2 = 0.0, []
        for x in s:
            if x and x >> 1 == 1:
                rew += x & 1
                if self.p.rework and not x & 1:
                    p2 += 1
                s2.append(0)
            else:
                s2.append(x - 2 if x else 0)
        s2 = self.canon(s2)
        return rew + sum(pr * self.value((T, 0, q[:c] + (q[c] + 1,) + q[c + 1:], s2, p1, p2, 0))
                         for pr, c in self.p.arrivals)

    def start(self):
        return self.events(0, self.p.q0, (0,) * len(self.p.team), 0, 0)


def procs(warm_known, mode):
    return {"cl": Gate(False, warm_known, mode), "uw": Underwriting(3, mode), "co": Gate(True, warm_known, mode)}


# ------------------------------------------------------------------ the policy in the simulator
class Player:
    """The optimal policy (belief model) as a base policy env -> action index."""

    def __init__(self, mode):
        self.dp = {k: DP(p) for k, p in procs(False, mode).items()}

    def state(self, pn, pre, tag):
        clock = pn.clock
        place = {p._id: p for p in pn.places}
        ph = 1 if any(t.time <= clock for t in place[f"{pre}_arrival_{tag}"].marking) else 0
        proc = self.dp[pre].p
        q, p1, p2, s = [0] * proc.ncls, 0, 0, [None, None]
        for tok in place[f"{pre}_waiting_{tag}" if pre != "uw" else f"uw_wait_{tag}"].marking:
            if tok.time <= clock:
                q[self.cls(pre, tok.value)] += 1
            elif tok.time - clock == 1:
                p1 += 1
            else:
                p2 += 1
        res = f"{pre}_clerks_{tag}" if pre != "uw" else f"uw_team_{tag}"
        key = "skill" if pre != "uw" else "code"
        for tok in place[res].marking:
            s[tok.value[key]] = 0
        for tok in place[f"{pre}_busy_{tag}"].marking:
            v = tok.value
            ok = v[2]["ok"] if pre != "uw" else 1
            s[v[1][key]] = 2 * (int(round(tok.time - clock)) + ph) + ok
        return (int(round(clock)), ph, tuple(q), tuple(s), p1, p2, 0)

    @staticmethod
    def cls(pre, value):
        if pre == "uw":
            return value["task_type"]
        return R if value.get("reworked", 0) else value["risk"]

    def __call__(self, env):
        pn = env.pn
        B = pn.pn_actions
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
            if self.cls(pre, case) == c and r[key] == k:
                return i
        raise RuntimeError(f"no binding for {want} class {c} resource {k}")


_player = {}


def play(task):
    """One day of the optimal policy in the simulator: (builder, regions, seed, resample)."""
    name, n, seed, resample = task
    mode = "always" if name == "insurer" else "own"
    from heldout import make_env
    from insurer_env import INSURER_BUILDERS, insurer_resample_hidden
    if mode not in _player:
        _player.clear()                 # one set of tables at a time
        _player[mode] = Player(mode)
    player = _player[mode]
    env = make_env(INSURER_BUILDERS[name], n, L, marking_certificate=True)
    random.seed(seed); np.random.seed(seed % (2 ** 32))
    env.reset()
    if resample:                        # warm-start outcomes drawn like every other case
        insurer_resample_hidden(env.pn)
        env.pn.compute_pn_actions()     # the bindings refer to the replaced tokens
    total, done = 0.0, False
    while not done and env.pn.pn_actions:
        _, r, done, _, info = env.step(player(env), build_obs=False)
        total += r
    return float(total)


def main():
    opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    days, workers, n = int(opts.get("days", 2000)), int(opts.get("workers", 3)), int(opts.get("regions", 1))
    out = {"values": {}}
    labels = (("upper", True, "always"), ("upper_own", True, "own"), ("belief", False, "always"), ("belief_own", False, "own"))
    if opts.get("values", "1") == "0":      # the values per region, as computed for one region
        out["values"] = json.loads((SUITE / "results" / "insurer_optimum_n1.json").read_text())["values"]
        labels = ()
    for label, known, mode in labels:
        t0 = time.time()
        vals = {}
        for k, p in procs(known, mode).items():
            dp = DP(p)
            vals[k] = dp.start()
            vals[k + "_states"] = len(dp.v)
        out["values"][label] = vals
        print(f"{label:11s} claims {vals['cl']:.4f}  underwriting {vals['uw']:.4f}  complaints {vals['co']:.4f}  "
              f"sum {vals['cl'] + vals['uw'] + vals['co']:.4f}  ({vals['cl_states'] + vals['uw_states'] + vals['co_states']} states, "
              f"{time.time() - t0:.0f} s)", flush=True)
    with mp.get_context("spawn").Pool(workers) as pool:
        if opts.get("check", "1") == "1":
            b = out["values"]["belief_own"]
            for name, k in (("insurer_claims", "cl"), ("insurer_underwriting", "uw"), ("insurer_complaints", "co")):
                r = np.array(pool.map(play, [(name, 1, 5_000_000 + i, True) for i in range(days)], chunksize=20))
                out[f"check_{k}"] = {"sim": float(r.mean()), "se": float(r.std(ddof=1) / len(r) ** .5), "dp": b[k]}
                print(f"check {name}: simulated {r.mean():.3f} +- {r.std(ddof=1) / len(r) ** .5:.3f}, DP {b[k]:.3f}", flush=True)
        from heldout import HELDOUT_SEED, HELDOUT_DAYS
        r = np.array(pool.map(play, [("insurer", n, 6_000_000 + i, False) for i in range(days)], chunksize=20))
        h = np.array(pool.map(play, [("insurer", n, HELDOUT_SEED + i, False) for i in range(HELDOUT_DAYS)], chunksize=5))
    up = out["values"]["upper"]
    out.update({"regions": n, "upper": n * (up["cl"] + up["uw"] + up["co"]),
                "played_mean": float(r.mean()), "played_se": float(r.std(ddof=1) / len(r) ** .5), "played_days": days,
                "heldout": [float(x) for x in h], "heldout_mean": float(h.mean())})
    print(f"insurer, {n} region(s): upper bound {out['upper']:.3f}; the belief-optimal policy played on {days} days "
          f"{r.mean():.3f} +- {out['played_se']:.3f}, on the 100 held-out days {h.mean():.2f}")
    (SUITE / "results" / f"insurer_optimum_n{n}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
