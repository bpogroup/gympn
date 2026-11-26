"""DCL per component: the baseline of a practitioner who knows that the
processes are independent and runs DCL on each of them separately, by hand.

Every component of the static certificate (policy_iteration.episode_components)
gets its own network, trained on the labeled component-days of that component
only, with the protocol of run_pi (soft targets, 15 epochs, Adam). The labels
are the ones NF-DCL learns from: in round 1 the decisions.pt of the NF-DCL run
with the same arguments is loaded when it exists (results/pi_..._cf.../), and
collected in the same way otherwise. The only difference from NF-DCL is then
one network per component instead of one network for all of them.

At decision time the K networks are played together on the whole net: every
enabled binding is scored by the network of its component, and the binding
with the highest score fires. Within a component this is the choice of its own
network (the logits of a network for a component read that component only),
and the order in which components act within an instant does not affect their
futures (the certificate), so that this is each department following its own
network. With K copies of one network it is that network's greedy play
(check=).

usage: python scripts/run_percomp.py <the arguments of the NF-DCL run of run_pi,
           cf= included> [round=k pcbase=<percomp_...pth of round k-1>]
       joint=1: also train one network on the same labels (NF-DCL) and score it.
       check=<policy.pth>: score that single network through the per-component
           player instead (must reproduce its held-out score in run_pi).
Round k > 1: the restricted lookahead of a component runs over the network of
that component from round k-1 (pcbase), which also initializes the training.

Output: results/pc_<name of the run_pi directory>/ with summary_tau<tau>.json
(heldout_norm_final on the anchors of the run_pi directory),
percomp_tau<tau>_final.pth (the list of networks, in the order of
episode_components) and, when collected here, decisions.pt.
"""
import ast
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pi as rp  # noqa: E402  (parses the same command line)
from heldout import EVAL_SEED, EVAL_DAYS, HELDOUT_SEED, HELDOUT_DAYS, machine_info  # noqa: E402

PCBASE = os.path.abspath(rp.opts["pcbase"]) if "pcbase" in rp.opts else None
CHECK = os.path.abspath(rp.opts["check"]) if "check" in rp.opts else None
OUTDIR = rp.OUTDIR.parent / ("pc_" + rp.OUTDIR.name[len("pi_"):])
_COMPS = None


def components():
    global _COMPS
    if _COMPS is None:
        from gympn.policy_iteration import episode_components
        _COMPS = episode_components(rp.make_env)
    return _COMPS


class PerComponentBase:
    """K networks as one base policy: every enabled binding is scored by the
    network of its component, and the binding with the highest score fires."""

    needs_obs = True
    deterministic = True

    def __init__(self, policies, comps):
        self.policies = [p.eval() for p in policies]
        self.of = {t: k for k, m in enumerate(comps) for t in m}

    def __call__(self, env) -> int:
        return self.act(env.pn.pn_actions, env.pn.get_graph_observation())

    def act(self, B, obs) -> int:
        ks = [self.of[b[2]._id] for b in B]
        p = torch.empty(len(B))
        with torch.no_grad():
            for k in sorted(set(ks)):       # every binding is scored by the network of its component
                pk = self.policies[k](obs).reshape(-1)
                mine = torch.tensor([j == k for j in ks])
                p[mine] = pk[mine]
        return int(torch.argmax(p).item())


def make_planner(env):
    """run_pi's planner, with the networks of the previous round as its base."""
    planner = rp.make_planner(env)
    if PCBASE is not None:
        torch.set_num_threads(1)
        planner.base = PerComponentBase(torch.load(PCBASE, weights_only=False), components())
    return planner


def score(base, seed, days):
    """Greedy returns per day of a PerComponentBase, seeded like score_policy."""
    env = rp.make_env()
    out = []
    state = (random.getstate(), np.random.get_state())
    try:
        for i in range(days):
            random.seed(seed + i)
            np.random.seed((seed + i) % (2 ** 32))
            obs, done, info = env.reset(), False, {'pn_reward': 0}
            while not done and env.pn.pn_actions:
                obs, _, done, _, info = env.step(base.act(env.pn.pn_actions, obs))
            out.append(float(info['pn_reward']))
    finally:
        random.setstate(state[0]); np.random.set_state(state[1])
    return out


def main():
    from gympn.policy_iteration import collect_component_decisions, distill
    assert rp.CF, "cf= is required: the component-days of every component"
    assert not rp.POSTPONE, "postpone pseudo-bindings are not dispatched here"
    comps = components()
    assert len(comps) == len(rp.CF), f"cf= needs {len(comps)} day counts, one per component"
    anc = json.loads((rp.OUTDIR / "eval_anchors.json").read_text()) if (rp.OUTDIR / "eval_anchors.json").exists() else None
    if anc is None:
        env = rp.make_env()
        anc = {"eval": rp._anchors(env, EVAL_SEED, EVAL_DAYS), "heldout": rp._anchors(env, HELDOUT_SEED, HELDOUT_DAYS)}
    nrm = lambda v, a: (v - a["random_mean"]) / (a["heuristic_mean"] - a["random_mean"])

    if CHECK:
        net = torch.load(CHECK, weights_only=False)
        r = score(PerComponentBase([net] * len(comps), comps), HELDOUT_SEED, HELDOUT_DAYS)
        rp.log(f"check {os.path.basename(CHECK)}: held-out {nrm(np.mean(r), anc['heldout']):.4f} through the per-component player")
        return

    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "eval_anchors.json").write_text(json.dumps(anc, indent=1))
    t0 = time.time()
    fd = next((d / "decisions.pt" for d in ([OUTDIR, rp.OUTDIR] if rp.ROUND == 1 else [OUTDIR])
               if (d / "decisions.pt").exists()), None)
    if fd is not None:
        graphs = torch.load(fd, weights_only=False)
        rp.log(f"loaded {len(graphs)} recorded decisions from {fd.parent.name}")
    else:
        rp.log(f"collecting {sum(rp.CF)} component-days (round {rp.ROUND}, base "
               f"{'networks of ' + os.path.basename(PCBASE) if PCBASE else 'heuristic'}), {rp.WORKERS} workers")
        tasks = [(rp.TRAIN_SEED + d, m) for m, n in zip(comps, rp.CF) for d in range(n)]
        graphs = collect_component_decisions(rp.make_env, make_planner, tasks, workers=rp.WORKERS, log=rp.log,
                                             dynamic=rp.DYN)
        torch.save(graphs, OUTDIR / "decisions.pt")
    collect_min = (time.time() - t0) / 60

    of = {t: k for k, m in enumerate(comps) for t in m}
    parts = [[] for _ in comps]
    for g in graphs:                    # the component of a decision: that of its chosen transition
        parts[of[ast.literal_eval(g.t_keys.split(" -> ")[1])[0]]].append(g)
    t1 = time.time()
    prev = torch.load(PCBASE, weights_only=False) if PCBASE else None
    env = rp.make_env()
    nets = []
    for k, gk in enumerate(parts):
        net = prev[k] if prev is not None else rp.make_policy(env)
        hist = distill(net, gk, epochs=rp.EPOCHS, seed=rp.SEED, tau=rp.TAU, lr=rp.LR, renorm=rp.RENORM)
        rp.log(f"component {k}: {len(gk)} decisions, loss {hist['loss'][0]:.3f} -> {hist['loss'][-1]:.3f}")
        nets.append(net.eval())
    train_min = (time.time() - t1) / 60
    tag = f"tau{rp.TAU:g}" + (f"_{rp.NAME}" if rp.NAME else "")
    torch.save(nets, OUTDIR / f"percomp_{tag}_final.pth")
    ho = score(PerComponentBase(nets, comps), HELDOUT_SEED, HELDOUT_DAYS)
    res = {"env": rp.ENV, "N": rp.N, "method": "dcl_per_component", "cf": rp.CF, "dyn": rp.DYN, "cset": rp.CSET,
           "seed": rp.SEED, "round": rp.ROUND, "pcbase": PCBASE, "epochs": rp.EPOCHS, "tau": rp.TAU,
           "decisions": [len(p) for p in parts], "labels_from": fd.parent.name if fd is not None else OUTDIR.name,
           "heldout_norm_final": float(nrm(np.mean(ho), anc["heldout"])), "heldout_final": ho,
           "collect_minutes": collect_min, "train_minutes": train_min,
           "machine": machine_info(workers=rp.WORKERS, threads=torch.get_num_threads())}
    if rp.opts.get("joint", "0") == "1":    # NF-DCL on the same labels: one network for all components
        torch.manual_seed(rp.SEED)
        one = rp.make_policy(env)
        distill(one, graphs, epochs=rp.EPOCHS, seed=rp.SEED, tau=rp.TAU, lr=rp.LR, renorm=rp.RENORM)
        hj = rp.score_policy(rp.make_env(), one.eval(), HELDOUT_SEED, HELDOUT_DAYS)
        res["nfdcl_heldout_norm_final"], res["nfdcl_heldout_final"] = float(nrm(np.mean(hj), anc["heldout"])), hj
        rp.log(f"NF-DCL on the same labels (one network): held-out {res['nfdcl_heldout_norm_final']:.3f}")
    (OUTDIR / f"summary_{tag}.json").write_text(json.dumps(res, indent=1))
    rp.log(f"DCL per component ({len(comps)} networks): held-out {res['heldout_norm_final']:.3f} "
           f"(random 0, heuristic 1 on the same days)")


if __name__ == "__main__":
    main()
