"""Agreement of the trained networks with the lookahead, within the deciding component.

A labeled decision records the options of the deciding component that the
lookahead compared, their mean rollout returns, and the chosen one. For a
network, the probabilities of the bindings are summed per option and
renormalized over the compared options, so that only the ranking within the
component counts (which component acts first within an instant does not
change the return, by the certificate). Per network and test collection:
  agree   share of the decisions at which the network's best option is the
          lookahead's choice;
  regret  mean rollout return of the lookahead's best option minus that of the
          network's best option (0 when they agree);
  ce      cross-entropy of the renormalized probabilities with the soft target
          (tau = 0.25);
  inside  probability the network puts on the compared options before
          renormalizing (the rest is on the bindings of other components).
A network is tested on the labeled whole days of DCL collections it was not
trained on (decisions with at least two options, at most `n` per collection,
drawn with a fixed seed).

usage: python scripts/agreement_check.py [n=1500] [envs=bpic15,alloc1,alloc2]
Output: results/agreement_check.json and a table.
"""
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE / "envs"))
R = SUITE / "results"
opts = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
NMAX = int(opts.get("n", 1500))
ENVS = opts.get("envs", "bpic15,alloc1,alloc2").split(",")
TAU = 0.25

B15 = "pi_bpic15_n1_R8_d40_mc_fair_mrg_clkn_sh32"
A1, A2 = "pi_insurer_alloc_n1_R8_d40_mc_fair_mrg_clkn_sh32", "pi_insurer_alloc_n2_R8_d40_mc_fair_mrg_clkn_sh32"
# env -> {method: [(training directory, test directories)]}; the networks of a directory are
# its policy_tau0.25*_final.pth files ("_rn": DCL with the component-local loss).
SETS = {
    "bpic15": {"DCL": [(B15 + s, [B15 + t for t in ("", "_cset1", "_cset2") if t != s])
                       for s in ("", "_cset1", "_cset2")],
               "NF-DCL": [(B15 + "_cf35-24-58-56" + s, [B15 + t for t in ("", "_cset1", "_cset2") if t != s])
                          for s in ("", "_cset1", "_cset2")]},
    # One collection per method: each method is tested on the other's labels (for NF-DCL the
    # whole days of DCL, for DCL the component-days of NF-DCL, which show one component only).
    "alloc1": {"DCL": [(A1, [A1 + "_cf40_dyn"])], "NF-DCL": [(A1 + "_cf40_dyn", [A1])]},
    "alloc2": {"DCL": [(A2, [A2 + "_cf40-40_dyn"])], "NF-DCL": [(A2 + "_cf40-40_dyn", [A2])]},
}
_cache = {}


def test_set(d):
    if d not in _cache:
        from gympn.policy_iteration import soft_targets
        g = torch.load(R / d / "decisions.pt", weights_only=False)
        g = [x for x in g if int(x.t_ncls) > 1 and not torch.isnan(x.t_scores).any()]
        random.Random(0).shuffle(g)
        _cache[d] = soft_targets(g[:NMAX], TAU)
    return _cache[d]


def score(policy, graphs, bs=64):
    from torch_geometric.data import Batch
    policy.eval()
    agree, regret, ce, inside = [], [], [], []
    for i in range(0, len(graphs), bs):
        chunk = graphs[i:i + bs]
        b = Batch.from_data_list(chunk)
        with torch.no_grad():
            probs = policy({'graph': b}).reshape(-1)
        gidx = torch.cat([b.batch[b.a_idx], b.batch[b.p_idx]])
        cls = torch.cat([b.t_cls_a.reshape(-1), b.t_cls_p.reshape(-1)])
        ncls = b.t_ncls.reshape(-1)
        off = torch.cumsum(ncls, 0) - ncls
        keep = cls >= 0
        P = torch.zeros(int(ncls.sum())).index_add(0, cls[keep] + off[gidx[keep]], probs[keep])
        for k, g in enumerate(chunk):
            p = P[int(off[k]):int(off[k]) + int(ncls[k])]
            tot = float(p.sum())
            p = p / max(tot, 1e-8)
            a = int(torch.argmax(p))
            agree.append(float(a == int(g.t_chosen)))
            regret.append(float(g.t_scores.max() - g.t_scores[a]))
            ce.append(float(-(g.t_q * p.clamp_min(1e-8).log()).sum()))
            inside.append(tot)
    return {"agree": float(np.mean(agree)), "regret": float(np.mean(regret)), "ce": float(np.mean(ce)),
            "inside": float(np.mean(inside)), "n": len(graphs)}


def main():
    out = []
    for env in ENVS:
        for method, pairs in SETS[env].items():
            for train, tests in pairs:
                for f in sorted(glob.glob(str(R / train / "policy_tau0.25*_final.pth"))):
                    name = Path(f).name
                    if "timing" in name:
                        continue
                    m = "DCL, local loss" if "_rn" in name else method
                    policy = torch.load(f, weights_only=False)
                    for t in tests:
                        rec = {"env": env, "method": m, "train": train, "policy": name, "test": t,
                               **score(policy, test_set(t))}
                        out.append(rec)
                        print(f"{env} {m:16s} {name:34s} on {t[-22:]:22s} agree {rec['agree']:.3f} "
                              f"regret {rec['regret']:.3f} ce {rec['ce']:.3f} inside {rec['inside']:.3f}", flush=True)
    (R / "agreement_check.json").write_text(json.dumps(out, indent=1))
    from scipy import stats
    print()
    for env in ENVS:
        by = {}
        for r in (r for r in out if r["env"] == env):
            by.setdefault(r["method"], {}).setdefault((r["train"], r["policy"]), []).append(r)
        net = {m: {k: {q: float(np.mean([r[q] for r in v])) for q in ("agree", "regret", "ce", "inside")}
                   for k, v in nets.items()} for m, nets in by.items()}
        for m, nets in net.items():
            print(f"{env} {m:16s} {len(nets):2d} networks: " + ", ".join(
                f"{q} {np.mean([v[q] for v in nets.values()]):.3f}" for q in ("agree", "regret", "ce", "inside")))
        if "DCL" in net and "NF-DCL" in net:
            for q in ("agree", "regret", "ce"):
                a, b = [v[q] for v in net["NF-DCL"].values()], [v[q] for v in net["DCL"].values()]
                if min(len(a), len(b)) > 1:
                    print(f"   NF-DCL - DCL, {q}: {np.mean(a) - np.mean(b):+.3f} "
                          f"(Welch p={stats.ttest_ind(a, b, equal_var=False).pvalue:.3g})")


if __name__ == "__main__":
    main()
