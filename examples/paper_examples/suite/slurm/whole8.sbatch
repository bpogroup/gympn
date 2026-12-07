#!/bin/bash
# DCL as published (run_pi whole=1) on the insurer with eight regions (K = 24), first
# round, one collection (C, default 1: cset=C, seed=C, the training days of collection C
# of slurm/rounds_ins8.sbatch, so that it is paired with DCL-R, DCL+L, and NF-DCL there).
# A labeled day takes about ten days of one core at this size (extrapolated; measured by
# slurm/cost_probe8.sbatch), so the collection is organized differently from
# slurm/whole.sbatch, with the same labels (verified bit for bit on one region):
#   - the rollouts of every decision run on all the cores of the task (run_pi rw=),
#     one day at a time, and every finished day is saved (days/day_<seed>.pt);
#   - the 40 days are split over the array tasks 0 to NP-1 (run_pi part=K/NP);
#   - task NP loads the 40 days and trains (15 epochs), as every other arm.
#   J=$(sbatch --parsable --array=0-9 slurm/whole8.sbatch)
#   sbatch --dependency=afterok:$J --array=10 slurm/whole8.sbatch
# One task first, to read the time of a day in its log: sbatch --array=0 slurm/whole8.sbatch
# A task that hits the time limit can be submitted again: finished days are kept.
# Results: results/snellius_rounds/ins8_c<C>/whole_r1.{log,json}; the collection logs are
#          results/snellius_rounds/ins8_c<C>/whole_r1_part<K>.log
#SBATCH -J gympn-whole8
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=64
#SBATCH -t 96:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
K=${SLURM_ARRAY_TASK_ID:-0}
NP=${NP:-10}
C=${C:-1}
COMMON="env=insurer N=8 maxin=48 days=40 sh=32 fair=1 merge=1 clocknode=1 tau=0.25 epochs=15 seed=$C cset=$C workers=1 whole=1 rw=$W"
L=results/snellius_rounds/ins8_c$C; mkdir -p $L
D=results/pi_insurer_n8_R8_d40_mc_fair_mrg_clkn_sh32_cset${C}_whole
if [ $K -lt $NP ]; then
    OMP_NUM_THREADS=1 python -u scripts/run_pi.py $COMMON part=$K/$NP > $L/whole_r1_part$K.log 2>&1 || exit 1
else
    if [ $(ls $D/days/day_*.pt 2>/dev/null | wc -l) -lt 40 ]; then
        echo "days missing in $D/days: run the tasks 0 to $((NP - 1)) first"; exit 1
    fi
    OMP_NUM_THREADS=$W python -u scripts/run_pi.py $COMMON > $L/whole_r1.log 2>&1 || exit 1
    cp $D/summary_tau0.25.json $L/whole_r1.json
fi
