#!/bin/bash
# PPO and NF-PPO on the insurer with eight regions (K = 24 components), the paper's
# protocol (task 0 of slurm/insurer4.sbatch with N=8): 10 seeds each, 150 epochs,
# beta 0.05, options and clock node, marking certificate, the 20 cells in parallel,
# one thread each. The node features are 48 wide at this size, hence maxin=48.
#   sbatch slurm/insurer8_rl.sbatch
# Results: results/bpm_insurer_n8_ep150_smoke150_beta0.05_nopp_aepn_flat_mc_fv_clkn_mrg/cells/
# A finished cell is kept, so a resubmission only runs the cells that are missing.
#SBATCH -J gympn-ins8-rl
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH -t 96:00:00
#SBATCH -o slurm/logs/%x-%j.out
source slurm/env.sh
python scripts/run_bpm.py env=insurer N=8 20 seeds=10 methods=ppo,nfgae cert=marking flat=1 threads=1 \
    beta=0.05 epochs=150 clock=node merge=1 maxin=48
