"""Supplement figure: held-out normalized return of one round of DCL and of NF-DCL on the
municipalities as a function of the number of collected days (10, 20, 30, 40), final network,
three collections per size (one at 30 days), two training seeds per collection; the ten-collection means of Table 3 at 40 days as hollow
markers; heuristic, lookahead and the best model-free method as reference lines.
Reuses the style of paper/bpm_aux/make_figures.py."""
import json
import os
import sys
from pathlib import Path

import numpy as np

AUX = Path(r"C:\Users\lobia\PycharmProjects\gympn\examples\paper_examples\suite\paper\bpm_aux")
sys.path.insert(0, str(AUX))
import make_figures as mf  # noqa: E402  (sets rcParams, colours, OUT)
plt = mf.plt

R = Path(r"C:\Users\lobia\PycharmProjects\gympn\examples\paper_examples\suite\results")
DAYS = [10, 20, 30, 40]
CF = {10: "cf9-6-15-14", 20: "cf18-12-29-28", 30: "cf26-18-44-42", 40: "cf35-24-58-56"}


def finals(d, seeds=(0, 1)):
    out = []
    for s in seeds:
        name = "summary_tau0.25.json" if s == 0 else f"summary_tau0.25_s{s}.json"
        f = R / d / name
        if not f.exists():
            f = R / d / f"summary_tau0.25_s{s}.json"
        # the paper's anchors on the held-out days (random 38.73, heuristic 55.3), as the model-free runs
        out.append((np.mean(json.load(open(f))["heldout_final"]) - 38.73) / (55.3 - 38.73))
    return np.array(out)


# Three collections at 10, 20 and 40 days, one at 30.
SETS = {10: ("", "_cset1", "_cset2"), 20: ("", "_cset1", "_cset2"), 30: ("",), 40: ("", "_cset1", "_cset2")}
dcl = {n: np.concatenate([finals(f"pi_bpic15_n1_R8_d{n}_mc_fair_mrg_clkn_sh32{c}") for c in SETS[n]]) for n in DAYS}
nf = {n: np.concatenate([finals(f"pi_bpic15_n1_R8_d{n}_mc_fair_mrg_clkn_sh32_{CF[n]}{c}") for c in SETS[n]])
      for n in DAYS}
rounds = json.load(open(R / "snellius_bpic15_rounds.json"))["rounds"]["1"]
ten = {"DCL": rounds["dcl_mean"], "NF-DCL": rounds["nfdcl_mean"]}
for n in DAYS:
    print(n, "DCL", dcl[n].round(3), dcl[n].mean().round(3), "NF-DCL", nf[n].round(3), nf[n].mean().round(3))
from scipy import stats  # noqa: E402
cm = lambda v: v.reshape(-1, 2).mean(1)      # collection means
for a_, b_ in ((10, 20), (20, 40)):
    print(f"equal time: DCL {a_} days {dcl[a_].mean():.3f} vs NF-DCL {b_} days {nf[b_].mean():.3f}, "
          f"Welch over collections p={stats.ttest_ind(cm(nf[b_]), cm(dcl[a_]), equal_var=False).pvalue:.3g}")
for n in (10, 20, 40):
    print(f"{n} days: NF-DCL - DCL {nf[n].mean() - dcl[n].mean():+.3f}, "
          f"Welch over collections p={stats.ttest_ind(cm(nf[n]), cm(dcl[n]), equal_var=False).pvalue:.3g}")
print(f"NF-DCL 20 vs DCL 40: {nf[20].mean():.3f} vs {dcl[40].mean():.3f}")
print("ten collections at 40:", {k: round(v, 3) for k, v in ten.items()})

LOOKAHEAD, NFPPO = (61.8 - 38.73) / (55.3 - 38.73), 0.869   # lookahead: 61.8 permits per day (planner_heldout_bpic15_n1.jsonl)
DCLC, NFC = mf.PPO, mf.NFGAE

# Minutes of simulation per collected day on one worker (Table 4 of the paper, municipalities).
RATE = {"DCL": 5.7, "NF-DCL": 2.9}
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
x = np.array(DAYS)
for ax, cost in zip(axes, (False, True)):
    for C, color, label, ls, off in ((dcl, DCLC, "DCL", (0, (3, 2)), -0.35), (nf, NFC, "NF-DCL", "-", 0.35)):
        k = RATE[label] / 60 if cost else 1.0
        o = 0.0 if cost else off
        m = np.array([C[n].mean() for n in DAYS])
        ax.plot(x * k, m, color=color, ls=ls, marker="o", ms=3.5, label=label, zorder=3)
        for n in DAYS:
            ax.scatter([n * k + o] * len(C[n]), C[n], s=7, color=color, alpha=0.55, lw=0, zorder=2)
        ax.scatter([40 * k + o], [ten[label]], s=28, facecolors="none", edgecolors=color, lw=1.0, zorder=4)
    ax.set_ylim(0.82, 1.45)
    if cost:
        ax.set_xlim(0, 4.1)
        ax.set_xlabel("simulation time of the collection (worker-hours)")
    else:
        ax.set_xlim(7, 43)
        ax.set_xticks(DAYS)
        ax.set_xlabel("collected days")
        ax.set_ylabel("normalized return (held-out)")
    mf.ref_line(ax, 1.0, "heuristic")
    mf.ref_line(ax, LOOKAHEAD, "lookahead")
    mf.ref_line(ax, NFPPO, "NF-PPO")
from matplotlib.lines import Line2D  # noqa: E402
proxy = Line2D([], [], marker="o", mfc="none", mec=mf.MUTED, ls="none", ms=5.5, label="ten collections (Table 3)")
h, l = axes[0].get_legend_handles_labels()
axes[0].legend(h + [proxy], l + [proxy.get_label()], loc="upper left", frameon=False, fontsize=8,
               handlelength=2.4, borderaxespad=0.3, labelspacing=0.3)
for ax, t in zip(axes, "ab"):
    ax.set_title(f"({t})", loc="left", fontsize=9)
fig.tight_layout()
out = Path(mf.OUT) / "fig_dclcurve.pdf"
fig.savefig(out)
print("written", out)
