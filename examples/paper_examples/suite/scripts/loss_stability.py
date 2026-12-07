"""Stability of the first-round training of DCL, DCL-R, DCL+L, and NF-DCL.

The loss of DCL on a label of the restricted lookahead is the component-local loss plus
-log of the probability on the deciding component, so that the final training loss of
DCL-R minus that of DCL+L (same labels, same seed) is what DCL-R leaves unlearned of that
term, plus what it loses within the components. Per benchmark, over the ten collections
(results/snellius_rounds, results/snellius_bpic15; history of every summary):
  final    mean training loss of the last epoch;
  excess   final loss of DCL-R minus that of DCL+L, paired by collection;
  rise     largest increase of the training loss between two consecutive epochs;
  eval sd  standard deviation of the evaluation return over the last eight epochs.
Paired t-tests of DCL-R against DCL+L over the collections. Writes
results/snellius_loss_stability.json.

usage: python scripts/loss_stability.py
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

R = Path(__file__).resolve().parents[1] / "results"
BENCH = [("ins1", "insurer, 1 region"), ("ins2", "insurer, 2 regions"), ("ins4", "insurer, 4 regions"),
         ("ins8", "insurer, 8 regions"), ("alloc1", "allocation, 1 region"), ("alloc2", "allocation, 2 regions"),
         ("slow", "slow mismatch"), ("bpic15", "municipalities")]
ARMS = [("whole", "DCL"), ("plain", "DCL-R"), ("local", "DCL+L"), ("cf", "NF-DCL")]


def load(tag, c, arm):
    d = R / "snellius_bpic15" / f"k{c}" if tag == "bpic15" else R / "snellius_rounds" / f"{tag}_c{c}"
    f = d / f"{arm}_r1.json"
    return json.loads(f.read_text())["history"] if f.exists() else None


def stats_of(h):
    loss = np.array(h["loss"])
    ev = np.array([e["eval_norm"] for e in h["evals"]])
    return {"final": float(loss[-1]), "rise": float(max(np.diff(loss).max(), 0.0)), "eval_sd": float(ev[-8:].std(ddof=1))}


out = {}
print(f"{'':24s}{'excess':>8s}  " + "".join(f"{'rise ' + n:>13s}" for _, n in ARMS) + f"{'p':>8s}"
      + f"{'eval sd DCL-R':>15s}{'DCL+L':>8s}{'p':>8s}")
for tag, name in BENCH:
    cs = range(0, 10) if tag == "bpic15" else range(1, 11)
    per = {arm: {c: stats_of(h) for c in cs if (h := load(tag, c, arm)) is not None} for arm, _ in ARMS}
    col = lambda arm, k: np.array([per[arm][c][k] for c in sorted(per[arm])])
    excess = col("plain", "final") - col("local", "final")
    p_rise = float(stats.ttest_rel(col("plain", "rise"), col("local", "rise")).pvalue)
    p_sd = float(stats.ttest_rel(col("plain", "eval_sd"), col("local", "eval_sd")).pvalue)
    out[tag] = {"excess_loss": float(excess.mean()), "excess_loss_min": float(excess.min()),
                "p_rise": p_rise, "p_eval_sd": p_sd,
                **{arm: {k: float(col(arm, k).mean()) for k in ("final", "rise", "eval_sd")} for arm, _ in ARMS if per[arm]}}
    rises = "".join(f"{col(arm, 'rise').mean():13.3f}" if per[arm] else f"{'-':>13s}" for arm, _ in ARMS)
    print(f"{name:24s}{excess.mean():8.2f}  {rises}{p_rise:8.3f}"
          f"{col('plain', 'eval_sd').mean():15.3f}{col('local', 'eval_sd').mean():8.3f}{p_sd:8.3f}")
(R / "snellius_loss_stability.json").write_text(json.dumps(out, indent=1))
