"""Is a pool shared task by task a weak coupling IN VALUE?

scripts/divergence_probe.py showed that a decision in one process changes the
trajectory of another process in most rollouts, so that no exact decomposition exists
under a shared pool. This probe asks the question that matters for an approximate one:
by how much does a decision change the RETURN of the other processes, compared with
the differences between its options, and what would a lookahead lose that ranked the
options by the return of the deciding process alone?

The net is cut at its shared places into regions (divergence_probe.regions_of). At
every decision of days played by the heuristic, every option of the decision's static
component (the heuristic's included) is rolled out J times on the whole net, with the
same keyed random numbers and the heuristic afterwards, and the reward of every region
is recorded: G_own (the region of the decision's option) and G_oth (the other regions
of the component). Reported:

- size: the root mean square over the options of the true difference to the
  heuristic's option, for G_own and for G_oth (cross-products of the two halves of the
  rollouts, so that rollout noise does not count as signal), and their correlation;
- choice: the options are ranked on the first half of the rollouts, by G_own + G_oth
  (the whole-net lookahead) and by G_own (a lookahead that ignores the other
  processes), and both choices are valued on the second half by G_own + G_oth. The
  gain of each over the heuristic's option, per decision, and the share of the
  whole-net gain that the local ranking keeps; how often the two choose the same option.
- the same for the options that take a token of a shared place and for those that do not.

usage: python scripts/coupling_value_probe.py [variants=shared,pooled,floater] [N=1]
                                              [days=6] [J=16] [workers=8]
Output: results/coupling_value_probe.jsonl (one line per variant) and a table.
"""
import json
import random
import sys
import time
import zlib
import multiprocessing as mp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import divergence_probe as dp  # noqa: E402  (BUILD, regions_of; parses the same command line)
from divergence_probe import SUITE, H, ie, make_env, HeuristicBase, option_key  # noqa: E402

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
VARIANTS = opts.get("variants", "shared,pooled,floater").split(",")
N, DAYS, J, WORKERS = int(opts.get("N", 1)), int(opts.get("days", 6)), int(opts.get("J", 16)), int(opts.get("workers", 8))
OUT = SUITE / "results" / "coupling_value_probe.jsonl"


class RegionReward:
    """The reward of every region, accrued as its transitions fire."""

    def __init__(self, pn):
        self.pn = pn
        self.reg_t, _, self.touches = dp.regions_of(pn)
        self.acc = None
        orig = pn.update_reward

        def update(tb, result_tokens=None):
            r0 = pn.reward
            out = orig(tb, result_tokens)
            if self.acc is not None:
                r = self.reg_t[tb[2]._id]
                self.acc[r] = self.acc.get(r, 0.0) + pn.reward - r0
            return out
        pn.update_reward = update


def rollout(env, rr, snap, key, sd, base):
    env.set_state(snap)
    random.seed(sd); np.random.seed(sd)
    ie.insurer_resample_hidden(env.pn)
    env.pn.compute_pn_actions()
    a = [option_key(b) for b in env.pn.pn_actions].index(key)
    env.pn.stream_seed = sd
    env.pn.stream_isolated = False
    rr.acc = {}
    while True:
        _, _, done, _, _ = env.step(a, build_obs=False)
        if done or not env.pn.pn_actions:
            break
        a = base(env)
    out, rr.acc = rr.acc, None
    return out


def day(task):
    """The decisions of one day: per decision, (touches per option, G_own, G_oth) with the
    heuristic's option first; arrays options x J."""
    variant, n, d = task
    env = make_env(dp.BUILD[variant], n, H)
    base = HeuristicBase(ie.insurer_heuristic)
    random.seed(778_000 + d); np.random.seed(778_000 + d)
    env.reset()
    rr = RegionReward(env.pn)
    part = env.pn.net_partition()
    recs, step = [], 0
    while env.pn.pn_actions:
        pn = env.pn
        B = pn.pn_actions
        h = base(env)
        c = part.get(B[h][2]._id)
        comp_regions = sorted({rr.reg_t[t] for t, cc in part.items() if cc == c and t in rr.reg_t})
        own = rr.reg_t[B[h][2]._id]
        keys, tids = [option_key(B[h])], [B[h][2]._id]
        for b in B:
            k = option_key(b)
            if part.get(b[2]._id) == c and k not in keys:
                keys.append(k); tids.append(b[2]._id)
        if len(keys) > 1 and pn.clock < H and len(comp_regions) > 1:
            snap = env.get_state()
            try:
                g_own, g_oth = np.zeros((len(keys), J)), np.zeros((len(keys), J))
                for j in range(J):
                    sd = zlib.crc32(repr((variant, d, step, j)).encode())
                    for i, k in enumerate(keys):
                        r = rollout(env, rr, snap, k, sd, base)
                        # the region of option i (an option of the other process of the
                        # component is scored by its own region)
                        o = rr.reg_t[tids[i]]
                        g_own[i, j] = r.get(o, 0.0)
                        g_oth[i, j] = sum(v for q, v in r.items() if q in comp_regions and q != o)
                recs.append(([bool(rr.touches[t]) for t in tids],
                             [rr.reg_t[t] == own for t in tids], g_own.tolist(), g_oth.tolist()))
            finally:
                env.pn.stream_isolated = True
                env.set_state(snap)
        _, _, done, _, _ = env.step(h, build_obs=False)
        step += 1
        if done:
            break
    return recs


def summarize(recs):
    h1, h2 = slice(0, J // 2), slice(J // 2, J)
    acc = {g: dict(n=0, own2=0.0, oth2=0.0, cross=0.0) for g in ("all", "shared", "dedicated")}
    gain_tot = gain_loc = 0.0
    agree = dec = 0
    for touches, same, g_own, g_oth in recs:
        g_own, g_oth = np.array(g_own), np.array(g_oth)
        same = np.array(same)
        if not same.all():      # options of another region of the component: compared within the deciding region only
            keep = np.where(same)[0]
            g_own, g_oth, touches = g_own[keep], g_oth[keep], [touches[i] for i in keep]
            if len(keep) < 2:
                continue
        tot = g_own + g_oth
        d_own, d_oth = g_own[1:] - g_own[0], g_oth[1:] - g_oth[0]
        for i in range(len(d_own)):
            a1, a2 = d_own[i, h1].mean(), d_own[i, h2].mean()
            b1, b2 = d_oth[i, h1].mean(), d_oth[i, h2].mean()
            for g in ("all", "shared" if touches[i + 1] else "dedicated"):
                acc[g]["n"] += 1
                acc[g]["own2"] += a1 * a2
                acc[g]["oth2"] += b1 * b2
                acc[g]["cross"] += (a1 * b2 + a2 * b1) / 2
        ct, cl = int(np.argmax(tot[:, h1].mean(1))), int(np.argmax(g_own[:, h1].mean(1)))
        ev = tot[:, h2].mean(1)
        gain_tot += ev[ct] - ev[0]
        gain_loc += ev[cl] - ev[0]
        agree += ct == cl
        dec += 1
    out = {"decisions": dec, "gain_whole_net": gain_tot / max(1, dec), "gain_local": gain_loc / max(1, dec),
           "share_kept": gain_loc / gain_tot if gain_tot else float("nan"), "same_choice": agree / max(1, dec)}
    for g, a in acc.items():
        n = max(1, a["n"])
        own, oth = max(a["own2"] / n, 0.0) ** .5, max(a["oth2"] / n, 0.0) ** .5
        out[g] = {"options": a["n"], "rms_own": own, "rms_other": oth,
                  "corr": (a["cross"] / n) / (own * oth) if own > 0 and oth > 0 else float("nan")}
    return out


def main():
    t0 = time.time()
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for v in VARIANTS:
            recs = [r for rs in pool.map(day, [(v, N, d) for d in range(DAYS)]) for r in rs]
            res = {"variant": v, "N": N, "days": DAYS, "J": J, **summarize(recs)}
            with open(OUT, "a") as f:
                f.write(json.dumps(res) + "\n")
            a = res["all"]
            print(f"{v:8s} N={N}: {res['decisions']} decisions; difference to the heuristic's option, rms: own "
                  f"{a['rms_own']:.3f}, other processes {a['rms_other']:.3f} (corr {a['corr']:+.2f}); "
                  f"shared-token options {res['shared']['rms_own']:.3f} / {res['shared']['rms_other']:.3f}, "
                  f"dedicated {res['dedicated']['rms_own']:.3f} / {res['dedicated']['rms_other']:.3f}; "
                  f"gain per decision: whole net {res['gain_whole_net']:+.4f}, local {res['gain_local']:+.4f} "
                  f"(kept {100 * res['share_kept']:.0f}%), same choice {100 * res['same_choice']:.0f}%  "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
