#!/bin/bash
# Component agents with a full batch on the insurer with four regions (K = 12), the
# paper's protocol (150 epochs, beta 0.05, options and clock node, marking certificate),
# 10 seeds in parallel: the Agents cell of the four-region row of Table 3. About 12 min
# per epoch and seed on one core (scripts/cost_table.py), hence the long time limit.
#   sbatch slurm/insurer4_agents.sbatch
#SBATCH -J gympn-ins4-agents
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH -t 60:00:00
#SBATCH -o slurm/logs/%x-%j.out
source slurm/env.sh
python scripts/run_bpm.py env=insurer N=4 10 seeds=10 methods=agents cert=marking flat=1 threads=1 \
    beta=0.05 epochs=150 clock=node merge=1 abatch=full
