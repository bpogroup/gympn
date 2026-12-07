# Reproducing the BPM paper experiments

Everything here runs from this directory with the repository's virtual environment
(`../../../.venv`). Hyperparameters are shared by all arms (`envs/common.py`); no arm is
tuned separately.

## Layout

| Folder | Contents |
|---|---|
| `envs/` | A-E PN environment builders and heuristics: `insurer_env.py` (claims, underwriting, complaints; `insurer`, `insurer_shared`, `insurer_slow`, and the three single-process variants), `bpm_envs.py` (building blocks and the BPM nets), `multisite_env.py` (multi-site routing), `common.py` (shared hyperparameters and metrics). |
| `scripts/` | Runners and analyses: `run_bpm.py`, `run_multisite_protocol.py`, `postpone_behaviour.py`, `bpi2012_parse.py`. |
| `results/` | One folder per experiment (`<name>/cells/*.json` holds one evaluation curve per seed, `summary.json` the aggregate, `baselines*.json` the random and heuristic anchors). `results/ablations/` holds the PPO-variant runs. `train/` subfolders hold the trained policies and are not versioned. |
| `paper/` | `bpm/` is a local clone of the Overleaf manuscript (not tracked in this repository), `bpm_aux/` the figure script and local notes, `NFGAE_THEORY.md` the theory note, `BPM_OUTLINE.md` the experiment log. |

Runners are resumable: a cell that already exists is skipped, so adding seeds means
re-running the same command with a larger `seeds=` value. The trailing integer is the
number of parallel workers; `threads=1` gives each worker one torch thread.

Observation view. Since 2026-10-17 the library scores every action from the whole visible
net by default (`GymProblem.global_view='edges'`: reverse edges, plus global attention and
count aggregation in the AEPN encoder). Every results directory listed below was produced
with the earlier forward-only graph: add `view=local` to `run_bpm.py` and
`run_multisite_protocol.py` commands to reproduce them. Without it the runners use the new
view and write to `*_fv` directories, never into the old ones. Since 2026-10-19 the
critic's attention reads across components (the actor's stays inside its component);
`*_fv_cm` directories hold runs with the earlier critic, masked like the actor, and
`critic_mask=1` reproduces them.

## EJOR paper: Net-Factored DCL

The journal paper (Net-Factored DCL against DCL) ran on Snellius (`rome` partition, one
node per array task). `slurm/setup.sh` builds the environment there and `slurm/env.sh`
activates it in every job. Every chain is one collection of training days per array task
(`cset=c`, `seed=c`): the training days of different collections and rounds are disjoint,
and all arms of one collection label the same days, so that every comparison is paired by
collection. A task that hits its time limit can be submitted again: a finished collection
(`decisions.pt`) and a finished round (summary and final network) are kept.

| What | Command | Results |
|---|---|---|
| DCL-R and NF-DCL, three rounds, ten collections: insurer with 1 and 2 regions, allocation variant with 1 and 2 regions, slow mismatch | `sbatch --export=ALL,NC=10 --array=0-49 slurm/rounds.sbatch` | `results/snellius_rounds/<benchmark>_c<c>/{plain,cf}_r<r>.{log,json}` (`plain` = DCL-R, `cf` = NF-DCL) |
| The same, insurer with 4 and 8 regions | `sbatch --array=0-9 slurm/rounds_ins4.sbatch`, `sbatch --array=0-9 slurm/rounds_ins8.sbatch` | `results/snellius_rounds/ins{4,8}_c<c>/` |
| The same, municipalities (BPIC 2015) | `sbatch --array=0-9 slurm/bpic15_rounds.sbatch` | `results/snellius_bpic15/k<c>/` |
| DCL (lookahead over the whole net, `run_pi.py whole=1`), first round, every benchmark | `sbatch --export=ALL,ROUNDS=1 --array=0-49,60-69 slurm/whole.sbatch`; four regions: `sbatch --export=ALL,ROUNDS=1 -c 40 -t 72:00:00 --array=50-59 slurm/whole.sbatch` | `.../whole_r1.{log,json}` next to the rounds |
| DCL, rounds 2 and 3, three smallest benchmarks | `sbatch --export=ALL,ROUNDS=3 --array=0-9,20-29,40-49 slurm/whole.sbatch` | `.../whole_r{2,3}.{log,json}` |
| Cost of a labeled day, one worker and one thread (Table 2 of the paper, Table 1 of the supplement) | `sbatch --array=0-20 -t 72:00:00 slurm/cost_probe.sbatch`, then `python scripts/cost_probe_summary.py` | `results/cost_probe/<benchmark>_<arm>.{log,json}` |
| Cost of a labeled day with eight regions (DCL from every tenth decision of one day, `run_pi every=10`) | `sbatch --array=0-2 slurm/cost_probe8.sbatch`, then `python scripts/cost_probe_summary.py` | `results/cost_probe/ins8_{dcl,dclr,nfdcl}.{log,json}` |
| DCL on the insurer with eight regions, first round, one collection (rollouts of a decision on the cores of a node, days split over ten tasks; same labels as the sequential code) | `J=$(sbatch --parsable --array=0-9 slurm/whole8.sbatch)`, then `sbatch --dependency=afterok:$J --array=10 slurm/whole8.sbatch` | `results/snellius_rounds/ins8_c1/whole_r1.{log,json}` |
| DCL+L (DCL-R's first-round labels, component-local loss), every benchmark | `sbatch --array=0-79 slurm/dcll.sbatch` (reuses the DCL-R collections), then `python scripts/dcll_summary.py` and `python scripts/loss_stability.py` | `.../local_r1.{log,json}` next to the rounds; `results/snellius_dcll.json`, `results/snellius_loss_stability.json` |
| DCL+L, rounds 2 and 3 (collects with its own network; four and eight regions first) | `sbatch -c 24 -t 12:00:00 --array=50-59 slurm/dcll_rounds.sbatch`, `sbatch -c 40 -t 30:00:00 --array=70-79 slurm/dcll_rounds.sbatch`; the others: `sbatch --array=0-49,60-69 slurm/dcll_rounds.sbatch` | `.../local_r{2,3}.{log,json}` |
| DCL with one network per component (supplement) | `sbatch --export=ALL,N=8 --array=0-9 slurm/percomp.sbatch` (N = 1, 2, 4, 8) | `.../pc_r<r>.{log,json}` |
| The lookahead and the heuristic on the held-out days | `sbatch slurm/planner_ins4.sbatch`, `sbatch slurm/planner_ins8.sbatch` | `results/planner_heldout_insurer_n{4,8}.jsonl` |
| PPO and NF-PPO (Appendix B) | `slurm/insurer_rl.sbatch`, `alloc_rl.sbatch`, `slow_rl.sbatch`, `insurer4.sbatch` (task 0), `insurer8_rl.sbatch` | `results/bpm_*` |
| Exact optima of the insurer and of its allocation variant | `python scripts/insurer_optimum.py`, `python scripts/insurer_alloc_optimum.py` (one worker: memory) | printed |

Every summary (`*.json`) holds the normalized return of the final network on the 100
held-out days (`heldout_norm_final`) and the collection time (`collect_minutes`).
`scripts/table_bold.py` renormalizes the insurer to the anchors of the paper and prints
the tables; `scripts/holm_headline.py` gives the Holm-corrected comparisons. The
wall-clock times of the collections are not a measure of cost (a collection of 40 days
on 32 workers runs in two waves, the second with most workers idle); the costs of the
paper come from `cost_probe.sbatch`. `slurm/equal_budget.sbatch` (one round of NF-DCL
with its component-days scaled to the cost of DCL) is provided but was not used in the
paper, which compares at equal cost by rounds instead.

The sections below reproduce the earlier BPM conference experiments (PPO against NF-GAE).

## Insurer (RQ1): PPO versus NF-GAE

Since 2026-10-29 `run_bpm.py` recomputes the certificate at the current marking by
default (`*_mc` directories); the commands below add `cert=static` to reproduce the
runs with the certificate at the initial marking.

```
python scripts/run_bpm.py env=insurer        N=1 methods=ppo,nfgae seeds=20 flat=1 threads=1 cert=static 8
python scripts/run_bpm.py env=insurer        N=2 methods=ppo,nfgae seeds=20 flat=1 threads=1 cert=static 10
python scripts/run_bpm.py env=insurer_shared N=1 methods=ppo,nfgae seeds=10 flat=1 threads=1 cert=static 8
```

Per-process controls (one process alone, PPO only; the per-process learner baseline):

```
for p in claims underwriting complaints; do
  python scripts/run_bpm.py env=insurer_$p N=1 methods=ppo seeds=10 flat=1 threads=1 cert=static 2
done
```

Results: `results/bpm_insurer_n1_ep40_nopp_aepn_flat`, `..._n2_...`,
`results/bpm_insurer_shared_n1_ep40_nopp_aepn_flat`,
`results/bpm_insurer_{claims,underwriting,complaints}_n1_ep40_nopp_aepn_flat`.

## Postponement (RQ2): insurer_slow, 1 and 2 regions

Arms: no postponement (PPO, NF-GAE), global postponement (PPO only; NF-GAE with global
postponement is unsound and refused), component-scoped postponement (PPO, NF-GAE).

```
for N in 1 2; do
  C="env=insurer_slow N=$N seeds=20 flat=1 threads=1 cert=static"
  python scripts/run_bpm.py $C postpone=0         methods=ppo,nfgae 6
  python scripts/run_bpm.py $C postpone=1         methods=ppo       4
  python scripts/run_bpm.py $C postpone=component methods=ppo,nfgae 6
done
```

Results: `results/bpm_insurer_slow_n{1,2}_ep40_nopp_aepn_flat` (none),
`..._ep40_aepn_flat` (global), `..._ep40_ppc_aepn_flat` (component).

Behaviour replay of the trained policies (where do they wait?), which needs the
`train/best_policy.pth` files of the six folders above:

```
python scripts/postpone_behaviour.py regions=1 workers=5
python scripts/postpone_behaviour.py regions=2 workers=5
```

Output: `results/postpone_behaviour_results.json` and `..._n2.json`.

## Multi-site routing

```
python scripts/run_multisite_protocol.py 8 seeds=20 methods=ppo,nfgae net=aepn flat=1 threads=1
python scripts/run_multisite_protocol.py 8 seeds=20 methods=ppo       net=hgt         threads=1
```

Results: `results/multisite_protocol_aepn_flat` (AEPN encoder, both arms) and
`results/multisite_protocol` (HGT encoder, PPO only; the network-artifact check).

## PPO variants on the 2-region insurer (`results/ablations/`)

```
C="env=insurer N=2 methods=ppo seeds=5 flat=1 threads=1 cert=static"
python scripts/run_bpm.py $C episodes=16   5    # ..._eps16_flat
python scripts/run_bpm.py $C plr=0.00015   4    # ..._plr0.00015_flat
python scripts/run_bpm.py $C plr=0.0006    4    # ..._plr0.0006_flat (also run with methods=nfgae)
python scripts/run_bpm.py env=insurer N=2 methods=nfgae seeds=5 flat=1 threads=1 cert=static local=1 5   # ..._flat_local (component turns)
```

These write to `results/`; the archived copies were moved to `results/ablations/` by hand.

## Figures and tables

```
python paper/bpm_aux/make_figures.py
```

reads the cells in `results/` and writes `paper/bpm/figures/*.pdf`; the printed tables are
the source of the numbers in the manuscript. Commit and push inside `paper/bpm` to update
Overleaf. The figure PDFs embed a timestamp, so only commit them when the data changed.

## BPI Challenge 2012 statistics

`scripts/bpi2012_parse.py` flattens the public XES log (expected at
`paper/BPI_Challenge_2012.xes`, 4TU.ResearchData
doi:10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f) into
`results/bpi2012_events.csv.gz`. Neither file is versioned.

## Budget

On an 8-core CPU, one 1-region insurer cell takes about 25 minutes, one 2-region cell
about an hour, and one 2-region insurer_slow cell about two hours.
