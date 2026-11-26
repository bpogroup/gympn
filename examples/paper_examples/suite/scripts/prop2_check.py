"""Empirical check of the exact restricted lookahead (Proposition 2 of the paper).

Days are played by the heuristic on the whole net. At every decision with at
least two options in the deciding component c, every option is rolled out R
times with the heuristic, under keyed random numbers:
  restricted: on N|_c (RolloutPlanner restrict=True), scored by the return of c,
              twice with independent seeds (the second run gives the agreement
              of the lookahead with itself, the noise floor);
  whole net:  on N (restrict=False), scored by the return of c (G^c) and by the
              return of the whole net (G), in the same rollouts.
The samples of G^c on N and on N|_c are not the same numbers, although the
streams are keyed: the order of simultaneous evolutions is drawn from a counter
of the whole net (GymProblem.run_evolutions, '#choice'). The proposition is
about laws, and the check is statistical. Per decision, appended to
results/prop2_check.jsonl:
  (i)   mean and variance of G^c on N|_c and on N (same law);
  (ii)  the advantage of every option over the heuristic's, estimated by G on N
        and by G^c on N|_c (same expectation), the variance of the paired
        advantage in both, and whether the best option by mean return is the same;
  (iii) the variances over the rollouts of G^c, G and G - G^c on N (mean over
        the options) and the covariance of G^c and G - G^c;
  cost: decision steps and seconds of the restricted and of the whole-net rollouts.

usage: python scripts/prop2_check.py [days=2] [R=16] [workers=8]
                                     [envs=insurer:1,insurer:2,insurer_alloc:1,bpic15:1]
"""
import json
import random
import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE / "envs"))

opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
DAYS, R, WORKERS = int(opts.get("days", 2)), int(opts.get("R", 16)), int(opts.get("workers", 8))
ENVS = [(e.split(":")[0], int(e.split(":")[1]))
        for e in opts.get("envs", "insurer:1,insurer:2,insurer_alloc:1,bpic15:1").split(",")]
FAIR, COAL = opts.get("fair", "1") == "1", opts.get("coalesce", "1") == "1"
OUT = SUITE / "results" / (opts.get("out", "prop2_check") + ".jsonl")
BASE = 3_000_000                      # days used by nothing else


def _setup(name, n):
    from heldout import make_env
    if name.startswith("bpic15"):
        from bpic15_env import BPIC15_BUILDERS as B, BPIC15_HEURISTICS as H, bpic15_resample_hidden as rs
    else:
        from insurer_env import INSURER_BUILDERS as B, INSURER_HEURISTICS as H, insurer_resample_hidden as rs
    env = make_env(B[name], n, 20, marking_certificate=True)
    env.pn.merge_options = env.frozen_pn.merge_options = True
    return env, H[name], rs


def day(task):
    name, n, i = task
    torch.set_num_threads(1)
    from gympn.policy_iteration import RolloutPlanner, HeuristicBase
    env, heur, rs = _setup(name, n)
    base = HeuristicBase(heur)
    rs = rs if FAIR else None
    pr = RolloutPlanner(base, rollouts=R, seed=1, resample=rs, restrict=True, coalesce=COAL)
    pw = RolloutPlanner(base, rollouts=R, seed=1, resample=rs, restrict=False, coalesce=COAL)
    pr2 = RolloutPlanner(base, rollouts=R, seed=2, resample=rs, restrict=True, coalesce=COAL)
    random.seed(BASE + i); np.random.seed(BASE + i)
    env.reset()
    step, recs = 0, []
    while env.pn.pn_actions:
        B, h, reps, h_rep, scored = pr._prepare(env)
        if len(reps) > 1:
            tag = (name, n, i, step)
            snap = env.get_state()
            s0, t0 = pr.steps[0], time.time()
            pr2._prepare(env)
            g_r = pr._returns(env, snap, B, reps, scored, tag, h_rep)            # options x R
            s_r, sec_r = pr.steps[0] - s0, time.time() - t0
            B2, h2, reps2, h_rep2, scored2 = pw._prepare(env)
            assert (h2, reps2, h_rep2) == (h, reps, h_rep)
            both = lambda r, info: complex(scored2(r, info), r)     # (G^c, G) in one accumulator
            s0, t0 = pw.steps[0], time.time()
            g_w = pw._returns(env, snap, B2, reps, both, tag, h_rep)             # options x R, complex
            s_w, sec_w = pw.steps[0] - s0, time.time() - t0
            gc, g = g_w.real, g_w.imag
            rest = g - gc
            g_r2 = pr2._returns(env, snap, B, reps, scored, tag, h_rep)
            k = reps.index(h_rep)
            oth = [o for o in range(len(reps)) if o != k]
            cov = float(np.mean([np.cov(gc[o], rest[o])[0, 1] for o in range(len(reps))]))
            best = lambda x: int(np.argmax(x.mean(1)))
            adv = lambda x: (x - x[k])[oth]                                     # paired advantages, options x R
            recs.append({"env": name, "N": n, "day": i, "step": step, "options": len(reps),
                         "mean_r": float(g_r.mean()), "mean_wc": float(gc.mean()),
                         "var_r": float(g_r.var(axis=1, ddof=1).mean()),
                         "var_c": float(gc.var(axis=1, ddof=1).mean()),
                         "var_g": float(g.var(axis=1, ddof=1).mean()),
                         "var_rest": float(rest.var(axis=1, ddof=1).mean()), "cov": cov,
                         "adv_r": float(adv(g_r).mean()), "adv_w": float(adv(g).mean()),
                         "var_adv_r": float(adv(g_r).var(axis=1, ddof=1).mean()),
                         "var_adv_w": float(adv(g).var(axis=1, ddof=1).mean()),
                         "agree_floor": int(best(g_r) == best(g_r2)),
                         "agree_whole": int(best(g) == best(g_r2)),
                         "agree_whole_c": int(best(gc) == best(g_r2)),
                         "steps_r": s_r, "steps_w": s_w, "sec_r": sec_r, "sec_w": sec_w})
        _, _, done, _, _ = env.step(h, build_obs=False)
        step += 1
        if done:
            break
    with open(OUT, "a") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return name, n, i, len(recs)


def main():
    done = set()
    if OUT.exists():
        done = {(z["env"], z["N"], z["day"]) for z in map(json.loads, open(OUT))}
    tasks = [(e, n, i) for e, n in ENVS for i in range(DAYS) if (e, n, i) not in done]
    t0 = time.time()
    if tasks:
        with mp.get_context("spawn").Pool(min(WORKERS, len(tasks))) as pool:
            for res in pool.imap_unordered(day, tasks):
                print(f"  {res} ({(time.time() - t0) / 60:.0f} min)", flush=True)
    res = [json.loads(l) for l in open(OUT)]
    for e, n in ENVS:
        x = [z for z in res if z["env"] == e and z["N"] == n]
        if not x:
            continue
        from scipy import stats
        m = lambda k: float(np.mean([z[k] for z in x]))
        col = lambda k: np.array([z[k] for z in x])
        pm = stats.ttest_rel(col("mean_r"), col("mean_wc")).pvalue
        pa = stats.ttest_rel(col("adv_r"), col("adv_w")).pvalue
        print(f"{e} N={n}: {len(x)} decisions on {len({z['day'] for z in x})} days\n"
              f"  (i)   mean G^c on N|c {m('mean_r'):.3f}, on N {m('mean_wc'):.3f} (paired p={pm:.2f}); "
              f"Var {m('var_r'):.2f} and {m('var_c'):.2f}\n"
              f"  (ii)  mean advantage over the heuristic's option: N|c {m('adv_r'):+.3f}, N {m('adv_w'):+.3f} "
              f"(paired p={pa:.2f}); variance of a paired advantage {m('var_adv_r'):.2f} vs {m('var_adv_w'):.2f}; "
              f"best option equal to a second restricted lookahead: restricted {100 * m('agree_floor'):.1f}%, "
              f"whole net by G {100 * m('agree_whole'):.1f}%, by G^c {100 * m('agree_whole_c'):.1f}%\n"
              f"  (iii) on N: Var G^c {m('var_c'):.2f} + Var rest {m('var_rest'):.2f} (cov {m('cov'):+.2f}) "
              f"vs Var G {m('var_g'):.2f}; Var G^c / Var G = {m('var_c') / m('var_g'):.2f}\n"
              f"  cost: steps {m('steps_r'):.0f} vs {m('steps_w'):.0f}, "
              f"seconds {m('sec_r'):.2f} vs {m('sec_w'):.2f} per decision")


if __name__ == "__main__":
    main()
