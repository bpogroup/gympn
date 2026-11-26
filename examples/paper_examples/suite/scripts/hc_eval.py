"""The trained NF-DCL networks with the coupling decisions left to the heuristic.

Every first-round NF-DCL network of the allocation variant and of the
municipalities is scored again on the 100 held-out days, with the allocation
decisions (the bindings of al_* transitions) taken by the env's heuristic and
all other decisions by the network (heldout.score_policy_coupled). The
difference with the network's own score (its summary) is what learning the
coupling decision is worth over the heuristic's coupling, for the same
decisions inside the processes.

usage: python scripts/hc_eval.py [workers=8]
Output: results/hc_eval.jsonl (one line per network, resumable) and a table.
"""
import glob
import json
import sys
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE / "envs"))
R = SUITE / "results"
opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
WORKERS = int(opts.get("workers", 8))
OUT = R / "hc_eval.jsonl"
B15 = "pi_bpic15_n1_R8_d40_mc_fair_mrg_clkn_sh32_cf35-24-58-56"
DIRS = {("insurer_alloc", 1): ["pi_insurer_alloc_n1_R8_d40_mc_fair_mrg_clkn_sh32_cf40_dyn"],
        ("insurer_alloc", 2): ["pi_insurer_alloc_n2_R8_d40_mc_fair_mrg_clkn_sh32_cf40-40_dyn"],
        ("bpic15", 1): [B15 + s for s in ("", "_cset1", "_cset2", "_dyn", "_dyn_cset1", "_dyn_cset2")]}


def one(task):
    env_name, n, d, name = task
    torch.set_num_threads(1)
    from heldout import make_env, score_policy_coupled, HELDOUT_SEED, HELDOUT_DAYS
    from insurer_env import INSURER_BUILDERS, INSURER_HEURISTICS
    from bpic15_env import BPIC15_BUILDERS, BPIC15_HEURISTICS
    build = {**INSURER_BUILDERS, **BPIC15_BUILDERS}[env_name]
    heur = {**INSURER_HEURISTICS, **BPIC15_HEURISTICS}[env_name]
    env = make_env(build, n, 20, flat_obs=True, global_view='edges', marking_certificate=True)
    env.pn.merge_options = env.frozen_pn.merge_options = True      # as run_pi merge=1 clocknode=1
    env.pn.clock_node = env.frozen_pn.clock_node = True
    policy = torch.load(R / d / name, weights_only=False)
    ret = score_policy_coupled(env, policy, heur, HELDOUT_SEED, HELDOUT_DAYS)
    anc = json.loads((R / d / "eval_anchors.json").read_text())["heldout"]
    own = json.loads((R / d / name.replace("policy_", "summary_").replace("_final.pth", ".json")).read_text())
    rec = {"env": env_name, "N": n, "dir": d, "policy": name,
           "coupled": float((np.mean(ret) - anc["random_mean"]) / (anc["heuristic_mean"] - anc["random_mean"])),
           "own": own["heldout_norm_final"], "coupled_returns": ret, "own_returns": own["heldout_final"]}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main():
    done = set()
    if OUT.exists():
        done = {(z["dir"], z["policy"]) for z in map(json.loads, open(OUT))}
    tasks = []
    for (e, n), dirs in DIRS.items():
        for d in dirs:
            for f in sorted(glob.glob(str(R / d / "policy_tau0.25*_final.pth"))):
                name = Path(f).name
                if "_rn" not in name and (d, name) not in done:
                    tasks.append((e, n, d, name))
    if tasks:
        with mp.get_context("spawn").Pool(min(WORKERS, len(tasks))) as pool:
            for r in pool.imap_unordered(one, tasks):
                print(f"  {r['dir'][-28:]} {r['policy']}: own {r['own']:.3f}, heuristic coupling {r['coupled']:.3f}",
                      flush=True)
    from scipy import stats
    res = [json.loads(l) for l in open(OUT)]
    for (e, n), dirs in DIRS.items():
        groups = [("", dirs)] if e != "bpic15" else [(" static", dirs[:3]), (" marking-based", dirs[3:])]
        for label, ds in groups:
            x = [z for z in res if z["dir"] in ds]
            if not x:
                continue
            own, cp = np.array([z["own"] for z in x]), np.array([z["coupled"] for z in x])
            p = stats.ttest_rel(own, cp).pvalue if len(x) > 1 else float("nan")
            print(f"{e} N={n}{label}: {len(x)} networks, own coupling {own.mean():.3f}, heuristic coupling "
                  f"{cp.mean():.3f}, difference {np.mean(own - cp):+.3f} (paired over networks p={p:.3g})")


if __name__ == "__main__":
    main()
