#!/bin/bash
# DCL+L, rounds 2 and 3: DCL-R (restricted lookahead, whole days) trained with the
# component-local loss (run_pi renorm=1), continued from its first round
# (slurm/dcll.sbatch). Round r labels 40 new days with the restricted lookahead over the
# DCL+L network of round r - 1 and starts training from it, on the training days and with
# the seed of the DCL-R chain of slurm/rounds*.sbatch and slurm/bpic15_rounds.sbatch, so
# that DCL-R, DCL+L, and NF-DCL are paired by collection in every round. Unlike the first
# round, these rounds collect: the cost of a task is that of rounds 2 and 3 of DCL-R.
# Benchmark b = K / NC, collection c = K % NC + 1 (municipalities: c = K % NC).
#   b: 0 ins1  1 ins2  2 alloc1  3 alloc2  4 slow  5 ins4  6 bpic15  7 ins8
#   four regions (about 6 h per task on 24 cores):
#     sbatch -c 24 -t 12:00:00 --array=50-59 slurm/dcll_rounds.sbatch
#   eight regions (about 16 h per task on 40 cores):
#     sbatch -c 40 -t 30:00:00 --array=70-79 slurm/dcll_rounds.sbatch
#   the other benchmarks (16 cores, at most a few hours):
#     sbatch --array=0-49,60-69 slurm/dcll_rounds.sbatch
# A task that hits the time limit can be submitted again: a finished round (summary and
# final network) is kept, and a finished collection (decisions.pt) is loaded.
# Results: results/snellius_rounds/<benchmark>_c<c>/local_r{2,3}.{log,json}
#          (municipalities: results/snellius_bpic15/k<c>/local_r{2,3}.{log,json})
#SBATCH -J gympn-dcllr
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH -t 12:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
K=${SLURM_ARRAY_TASK_ID:-0}
NC=${NC:-10}
ROUNDS=${ROUNDS:-3}
B=$((K / NC)); C=$((K % NC + 1))
MAXIN=""
case $B in
  0) TAG=ins1;   ENV=insurer;       N=1; PP="" ;;
  1) TAG=ins2;   ENV=insurer;       N=2; PP="" ;;
  2) TAG=alloc1; ENV=insurer_alloc; N=1; PP="" ;;
  3) TAG=alloc2; ENV=insurer_alloc; N=2; PP="" ;;
  4) TAG=slow;   ENV=insurer_slow;  N=1; PP="postpone=component" ;;
  5) TAG=ins4;   ENV=insurer;       N=4; PP="" ;;
  6) TAG=bpic15; ENV=bpic15;        N=1; PP=""; C=$((K % NC)) ;;
  7) TAG=ins8;   ENV=insurer;       N=8; PP=""; MAXIN="maxin=48" ;;
  *) echo "no benchmark for task $K"; exit 1 ;;
esac
COMMON="env=$ENV N=$N $PP $MAXIN days=40 sh=32 fair=1 merge=1 clocknode=1 tau=0.25 epochs=15 seed=$C cset=$C workers=$W renorm=1"
if [ $ENV = bpic15 ]; then L=results/snellius_bpic15/k$C; else L=results/snellius_rounds/${TAG}_c$C; fi
mkdir -p $L
PPD=$([ -n "$PP" ] && echo _ppc)
CS=$([ $C -gt 0 ] && echo _cset$C)
# the network of the first round: next to the DCL-R collection it was trained on
D=results/pi_${ENV}_n${N}_R8_d40_mc${PPD}_fair_mrg_clkn_sh32${CS}
NET=$D/policy_tau0.25_rn_final.pth
if [ ! -f $NET ]; then
    echo "missing $NET (the DCL+L network of round 1): run slurm/dcll.sbatch for task $K first"; exit 1
fi
for r in $(seq 2 $ROUNDS); do
    D=results/pi_${ENV}_n${N}_R8_d40_mc${PPD}_r${r}_fair_mrg_clkn_sh32${CS}_rn
    if [ -f $D/summary_tau0.25_rn.json ] && [ -f $D/policy_tau0.25_rn_final.pth ]; then
        echo "round $r done: kept $D"
    else
        OMP_NUM_THREADS=$W python -u scripts/run_pi.py $COMMON round=$r base=$NET init=$NET > $L/local_r$r.log 2>&1 || exit 1
    fi
    cp $D/summary_tau0.25_rn.json $L/local_r$r.json
    NET=$D/policy_tau0.25_rn_final.pth
done
