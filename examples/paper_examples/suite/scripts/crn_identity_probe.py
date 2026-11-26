"""Do random numbers keyed to the CASE couple the rollouts of two options more tightly
than random numbers keyed to the transition and its firing count? (paper/INFLUENCE_FRONT.md)

Same setting as divergence_probe.py (insurer variants with a pool shared task by task,
heuristic base policy, whole-net rollouts). At every decision, every other option is
rolled out next to the heuristic's option, J times, in two modes:

- transition: the k-th firing of a transition draws from stream (j, transition, k), as
  the lookahead of the paper does;
- case: the draws of an activity come from stream (j, activity, case), where the case is
  identified by its token (value and arrival time), whoever serves it and whenever.

Reported per mode, over the pairs (decision, other option):
- var: mean sample variance over the J rollouts of the paired difference in return;
- se_ratio: rollouts needed for the precision of the transition mode (variance ratio);
- split: share of pairs whose mean difference has the same sign on the two halves of the
  rollouts (how reliably a budget of J/2 ranks the pair);
- zero: share of rollout pairs with exactly equal returns;
- lazy / lazy_m: diverged share of region-time with and without the firing counts in the
  state (the counts stop mattering for the future once draws are keyed to cases);
- any_m: share of time at which some region or the pool differs in marking.

usage: python scripts/crn_identity_probe.py variant=floater [N=1] [days=1] [J=8]
"""
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import divergence_probe as dp                                   # noqa: E402
from divergence_probe import (BUILD, VARIANT, N, DAYS, J, H, Logger, diverged, length,   # noqa: E402
                              union_length, make_env, HeuristicBase, option_key, ie)

OUT = dp.SUITE / "results" / "crn_identity_probe.jsonl"


class CaseKeys:
    """Reseeds the draws of every action by (stream seed, activity, case) when on."""

    def __init__(self, pn):
        self.pn, self.on, self.key = pn, False, None
        prev = pn.fire

        def fire(tb):
            self.key = next(((repr(tok.value), tok.time) for (place, tok) in tb[0]
                             if 'wait' in place._id), None)
            return prev(tb)
        pn.fire = fire
        for t in pn.actions:
            t.behavior = self._wrap(t.behavior, t._id.replace('_f_', '_'))

    def _wrap(self, orig, activity):
        def behavior(*args):
            if self.on and self.key is not None and self.pn.stream_seed is not None:
                sd = zlib.crc32(repr((self.pn.stream_seed, activity, self.key)).encode())
                random.seed(sd); np.random.seed(sd)
            return orig(*args)
        return behavior


def rollout(env, lg, ck, snap, key, sd, base, case_mode):
    env.set_state(snap)
    random.seed(sd); np.random.seed(sd)
    ie.insurer_resample_hidden(env.pn)
    env.pn.compute_pn_actions()
    a = [option_key(b) for b in env.pn.pn_actions].index(key)
    env.pn.stream_seed = sd
    env.pn.stream_isolated = False
    ck.on = case_mode
    lg.start()
    total = 0.0
    while True:
        _, r, done, _, _ = env.step(a, build_obs=False)
        total += r
        if done or not env.pn.pn_actions:
            break
        a = base(env)
    ck.on = False
    return lg.stop(), total


def marking_only(log):
    return [(c, st[0]) for c, st in log]


def main():
    env = make_env(BUILD[VARIANT], N, H)
    base = HeuristicBase(ie.insurer_heuristic)
    modes = ("transition", "case")
    acc = {m: dict(var=[], dbar=[], split=[], zero=0, n=0, L=0.0, lazy=0.0, lazy_m=0.0, any_m=0.0)
           for m in modes}
    t_start = time.time()
    for day in range(DAYS):
        random.seed(777_000 + day); np.random.seed(777_000 + day)
        env.reset()
        lg = Logger(env.pn)
        ck = CaseKeys(env.pn)
        part = env.pn.net_partition()
        step = 0
        while env.pn.pn_actions:
            pn = env.pn
            B = pn.pn_actions
            h = base(env)
            t0 = pn.clock
            c = part.get(B[h][2]._id)
            regs = sorted({lg.reg_t[t] for t, cc in part.items() if cc == c and t in lg.reg_t})
            keys = []
            for b in B:
                k = option_key(b)
                if part.get(b[2]._id) == c and k not in keys:
                    keys.append(k)
            hk = option_key(B[h])
            if len(keys) > 1 and t0 < H and len(regs) > 1:
                snap = env.get_state()
                try:
                    for m in modes:
                        cm = m == "case"
                        A = acc[m]
                        D = {k: [] for k in keys if k != hk}
                        for j in range(J):
                            sd = zlib.crc32(repr((day, step, j)).encode())
                            ref, g_ref = rollout(env, lg, ck, snap, hk, sd, base, cm)
                            for k in D:
                                alt, g = rollout(env, lg, ck, snap, k, sd, base, cm)
                                D[k].append(g - g_ref)
                                L = H - t0
                                iv = {r: diverged(ref[r], alt[r], t0) for r in regs}
                                ivm = {r: diverged(marking_only(ref[r]), marking_only(alt[r]), t0)
                                       for r in regs + [-1]}
                                A["n"] += 1
                                A["zero"] += g == g_ref
                                A["L"] += L
                                A["lazy"] += sum(length(v) for v in iv.values()) / len(regs)
                                A["lazy_m"] += sum(length(ivm[r]) for r in regs) / len(regs)
                                A["any_m"] += union_length(list(ivm.values()))
                        for k, d in D.items():
                            d = np.array(d)
                            A["var"].append(d.var(ddof=1))
                            A["dbar"].append(d.mean())
                            A["split"].append(np.sign(d[:J // 2].mean()) == np.sign(d[J // 2:].mean()))
                finally:
                    env.pn.stream_isolated = True
                    env.set_state(snap)
            _, _, done, _, _ = env.step(h, build_obs=False)
            step += 1
            if done:
                break
        print(f"day {day}: {step} decisions, {len(acc['case']['var'])} pairs, "
              f"{(time.time() - t_start) / 60:.1f} min", flush=True)
    res = {"variant": VARIANT, "N": N, "days": DAYS, "J": J, "pairs": len(acc["case"]["var"])}
    for m in modes:
        A = acc[m]
        res[m] = {"var": float(np.mean(A["var"])), "mean_abs_diff": float(np.mean(np.abs(A["dbar"]))),
                  "mean_diff": float(np.mean(A["dbar"])),
                  "split": float(np.mean(A["split"])), "zero": A["zero"] / A["n"],
                  "lazy": A["lazy"] / A["L"], "lazy_m": A["lazy_m"] / A["L"], "any_m": A["any_m"] / A["L"]}
    res["se_ratio"] = res["case"]["var"] / res["transition"]["var"]
    print(json.dumps(res, indent=1))
    with open(OUT, "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
