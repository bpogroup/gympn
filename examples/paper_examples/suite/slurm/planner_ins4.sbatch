#!/bin/bash
# The Sequential Halving lookahead (and the heuristic) on the 100 held-out days of
# the insurer with four regions, alone: the last step of insurer_dcl.sbatch with N=4.
# planner_heldout.py appends every finished day and skips days already in the
# output, so a resubmission resumes where a time limit stopped it.
#   sbatch slurm/planner_ins4.sbatch
#SBATCH -J gympn-planner4
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH -t 12:00:00
#SBATCH -o slurm/logs/%x-%j.out
source slurm/env.sh
N=4
python -u scripts/planner_heldout.py env=insurer N=$N workers=$W rules=heuristic,sh32 \
    anchors=results/pi_insurer_n${N}_R8_d40_mc_fair_mrg_clkn_sh32/eval_anchors.json
