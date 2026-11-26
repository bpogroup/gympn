"""How far does a decision's effect spread in a net with a pool shared task by task?
(paper/INFLUENCE_FRONT.md)

At every decision of days played by the heuristic, every other option of the decision's
static component is rolled out next to the heuristic's option, with the same keyed random
numbers and the heuristic afterwards, on the whole net. The net is cut at its shared
places into regions, and the state of every region (marking and firing counts) is logged
at every firing. A region is diverged at a time when its state differs between the two
rollouts. Reported, over the rollouts of the non-base options and the regions of the
decision's static component:

- lazy: the share of region-time that is diverged, i.e. the cost of an ideal lookahead
  that simulates only the diverged regions, relative to simulating the component;
- any: the share of time at which some region or the pool differs, i.e. the cost of the
  whole-net lookahead with the existing fingerprint stop;
- own / other: the diverged share of the region of the decision and of the other regions;
- spread: the share of rollouts in which another region diverges at all.

usage: python scripts/divergence_probe.py variant=shared|pooled|floater [N=1] [days=4] [J=3]
  shared  : insurer_shared (claims and complaints of a region share all four clerks)
  pooled  : one generalist per process, the experts of all regions in one pool
  floater : full teams per process plus one expert floater for all regions
"""
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE / "envs"))

from gympn.simulator import GymProblem                                   # noqa: E402
from gympn.policy_iteration import HeuristicBase, option_key              # noqa: E402
import insurer_env as ie                                                   # noqa: E402
from heldout import make_env                                               # noqa: E402

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
VARIANT, N = opts.get("variant", "shared"), int(opts.get("N", 1))
DAYS, J, H = int(opts.get("days", 4)), int(opts.get("J", 3)), 20
OUT = SUITE / "results" / "divergence_probe.jsonl"


def make_floating(regions, dedicated, floaters, allow_postpone=False):
    """The insurer with `dedicated` clerk skills per process and a pool of expert
    floaters that the claims and complaints of every region use task by task."""
    ag = GymProblem(allow_postpone=allow_postpone)
    hidden = {}
    pool = ag.add_var("floaters", var_attributes=['skill'])
    for _ in range(floaters):
        pool.put({'skill': 1})
    place = lambda name: next(p for p in ag.places if p._id == name)
    for i in range(regions):
        tag = str(i)
        cl = ag.add_var(f"cl_clerks_{tag}", var_attributes=['skill'])
        co = ag.add_var(f"co_clerks_{tag}", var_attributes=['skill'])
        for s in dedicated:
            cl.put({'skill': s}); co.put({'skill': s})
        ie._add_claims(ag, tag, hidden, cl)
        ie._add_underwriting(ag, tag, 3)
        ie._add_complaints(ag, tag, hidden, co)
        w = place(f"cl_waiting_{tag}")
        b = ag.add_var(f"cl_fbusy_{tag}", var_attributes=['risk', 'skill', 'activity', 'ok'])
        ag.add_action([w, pool], [b], behavior=ie._cl_approve, name=f"cl_approve_f_{tag}")
        ag.add_action([w, pool], [b], behavior=ie._cl_investigate, name=f"cl_investigate_f_{tag}")
        ag.add_event([b], [pool], ie._cl_done, name=f"cl_done_f_{tag}", reward_function=lambda x: x[2]['ok'])
        w = place(f"co_waiting_{tag}")
        b = ag.add_var(f"co_fbusy_{tag}", var_attributes=['risk', 'reworked', 'skill', 'activity', 'ok'])
        ag.add_action([w, pool], [b], behavior=ie._co_resolve, name=f"co_resolve_f_{tag}")
        ag.add_action([w, pool], [b], behavior=ie._co_check, name=f"co_check_f_{tag}")
        ag.add_event([b], [pool, w], ie._co_done, name=f"co_done_f_{tag}", reward_function=lambda x: x[2]['ok'])
    ag.set_unobservable(token_attrs=hidden)
    return ag


BUILD = {
    "shared": lambda n, allow_postpone=False: ie.make_insurer(n, shared_clerks=True),
    "pooled": lambda n, allow_postpone=False: make_floating(n, (0,), 2 * n),
    "floater": lambda n, allow_postpone=False: make_floating(n, (0, 1), 1),
}
INTERFACE = lambda pid: pid.startswith("clerks_") or pid == "floaters"


def regions_of(pn):
    """Region of every transition and place after cutting the net at the interface
    places (which get region -1)."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    trans = list(pn.events) + list(pn.actions)
    for t in trans:
        for p in list(t.incoming) + list(t.outgoing):
            if not INTERFACE(p._id):
                parent[find(('t', t._id))] = find(('p', p._id))
    roots = sorted({find(('t', t._id)) for t in trans})
    rid = {r: i for i, r in enumerate(roots)}
    reg_t = {t._id: rid[find(('t', t._id))] for t in trans}
    reg_p = {p._id: (-1 if INTERFACE(p._id) else rid[find(('p', p._id))]) for p in pn.places
             if INTERFACE(p._id) or ('p', p._id) in parent}
    touches = {t._id: any(INTERFACE(p._id) for p in list(t.incoming) + list(t.outgoing)) for t in trans}
    return reg_t, reg_p, touches


class Logger:
    """Logs (clock, state) of the region of every fired transition."""

    def __init__(self, pn):
        self.pn = pn
        self.reg_t, self.reg_p, self.touches = regions_of(pn)
        self.places = {}
        for p in pn.places:
            if p._id in self.reg_p:
                self.places.setdefault(self.reg_p[p._id], []).append(p)
        self.trans = {}
        for t, r in self.reg_t.items():
            self.trans.setdefault(r, []).append(t)
        self.log = None
        orig = pn.fire

        def fire(tb):
            res = orig(tb)
            if self.log is not None:
                tid = tb[2]._id
                self.snap(self.reg_t[tid])
                if self.touches[tid]:
                    self.snap(-1)
            return res
        pn.fire = fire

    def state(self, r):
        fires = self.pn.__dict__.get('_fires', {})
        return (tuple((p._id, tuple(sorted((repr(t.value), t.time) for t in p.marking)))
                      for p in self.places.get(r, [])),
                tuple(fires.get(t, 0) for t in self.trans.get(r, [])))

    def snap(self, r):
        self.log[r].append((self.pn.clock, self.state(r)))

    def start(self):
        self.log = {r: [] for r in list(self.trans) + [-1]}
        for r in self.log:
            self.snap(r)

    def stop(self):
        out, self.log = self.log, None
        return out


def diverged(a, b, t0):
    """Total time in [t0, H] at which the piecewise-constant states a and b differ,
    as a list of (start, end) intervals."""
    def at(log, t):
        s = log[0][1]
        for c, st in log:
            if c <= t:
                s = st
            else:
                break
        return s
    cuts = sorted({min(max(c, t0), H) for c, _ in a + b} | {t0, H})
    return [(x, y) for x, y in zip(cuts, cuts[1:]) if at(a, x) != at(b, x)]


def length(iv):
    return sum(y - x for x, y in iv)


def union_length(ivs):
    pts = sorted(x for iv in ivs for x in iv)
    tot, end = 0.0, None
    for x, y in pts:
        if end is None or x > end:
            tot += y - x; end = y
        elif y > end:
            tot += y - end; end = y
    return tot


def rollout(env, lg, snap, key, sd, base):
    env.set_state(snap)
    random.seed(sd); np.random.seed(sd)
    ie.insurer_resample_hidden(env.pn)
    env.pn.compute_pn_actions()
    a = [option_key(b) for b in env.pn.pn_actions].index(key)
    env.pn.stream_seed = sd
    env.pn.stream_isolated = False
    lg.start()
    while True:
        _, _, done, _, _ = env.step(a, build_obs=False)
        if done or not env.pn.pn_actions:
            break
        a = base(env)
    return lg.stop()


def main():
    env = make_env(BUILD[VARIANT], N, H)
    base = HeuristicBase(ie.insurer_heuristic)
    acc = dict(pairs=0, L=0.0, lazy=0.0, any=0.0, own=0.0, other=0.0, other_rt=0.0, spread=0, nreg=0)
    t_start = time.time()
    ret = []
    for day in range(DAYS):
        random.seed(777_000 + day); np.random.seed(777_000 + day)
        env.reset()
        lg = Logger(env.pn)
        part = env.pn.net_partition()
        step, total = 0, 0.0
        while env.pn.pn_actions:
            pn = env.pn
            B = pn.pn_actions
            h = base(env)
            t0 = pn.clock
            c = part.get(B[h][2]._id)
            comp_regions = sorted({lg.reg_t[t] for t, cc in part.items() if cc == c and t in lg.reg_t})
            own = lg.reg_t[B[h][2]._id]
            keys = []
            for b in B:
                k = option_key(b)
                if part.get(b[2]._id) == c and k not in keys:
                    keys.append(k)
            hk = option_key(B[h])
            if len(keys) > 1 and t0 < H and len(comp_regions) > 1:
                snap = env.get_state()
                try:
                    for j in range(J):
                        sd = zlib.crc32(repr((day, step, j)).encode())
                        ref = rollout(env, lg, snap, hk, sd, base)
                        for k in keys:
                            if k == hk:
                                continue
                            alt = rollout(env, lg, snap, k, sd, base)
                            L = H - t0
                            iv = {r: diverged(ref[r], alt[r], t0) for r in comp_regions + [-1]}
                            d = {r: length(iv[r]) for r in comp_regions}
                            acc["pairs"] += 1
                            acc["L"] += L
                            acc["nreg"] += len(comp_regions)
                            acc["lazy"] += sum(d.values()) / len(comp_regions)
                            acc["any"] += union_length(list(iv.values()))
                            acc["own"] += d[own]
                            others = [r for r in comp_regions if r != own]
                            acc["other"] += sum(d[r] for r in others)
                            acc["other_rt"] += L * len(others)
                            acc["spread"] += any(d[r] > 0 for r in others)
                finally:
                    env.pn.stream_isolated = True
                    env.set_state(snap)
            _, r, done, _, _ = env.step(h, build_obs=False)
            total += r; step += 1
            if done:
                break
        ret.append(total)
        print(f"day {day}: {step} decisions, return {total:.0f}, {acc['pairs']} pairs, "
              f"{(time.time() - t_start) / 60:.1f} min", flush=True)
    res = {"variant": VARIANT, "N": N, "days": DAYS, "J": J, "pairs": acc["pairs"],
           "regions_per_component": acc["nreg"] / max(1, acc["pairs"]),
           "heuristic_return": float(np.mean(ret)),
           "lazy": acc["lazy"] / acc["L"], "any": acc["any"] / acc["L"],
           "own": acc["own"] / acc["L"], "other": acc["other"] / max(1e-9, acc["other_rt"]),
           "spread": acc["spread"] / max(1, acc["pairs"])}
    print(json.dumps(res))
    with open(OUT, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
