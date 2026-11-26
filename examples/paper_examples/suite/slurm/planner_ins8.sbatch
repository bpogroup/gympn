#!/bin/bash
# The Sequential Halving lookahead (and the heuristic) on the 100 held-out days of
# the insurer with eight regions (slurm/planner_ins4.sbatch with N=8), normalized with
# the held-out anchors of the rounds (slurm/rounds_ins8.sbatch, collection 1).
# planner_heldout.py appends every finished day and skips days already in the
# output, so a resubmission resumes where a time limit stopped it.
#   sbatch slurm/planner_ins8.sbatch
# Results: results/planner_heldout_insurer_n8.jsonl
#SBATCH -J gympn-planner8
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=64
#SBATCH -t 24:00:00
#SBATCH -o slurm/logs/%x-%j.out
source slurm/env.sh
N=8
python -u scripts/planner_heldout.py env=insurer N=$N workers=$W rules=heuristic,sh32 \
    anchors=results/pi_insurer_n${N}_R8_d40_mc_fair_mrg_clkn_sh32_cset1/eval_anchors.json
