#!/bin/bash
# DCL as published (run_pi whole=1: the lookahead compares the options of all components by
# rollouts of the whole net, loss over all options) on every benchmark, in the protocol of
# slurm/rounds*.sbatch and slurm/bpic15_rounds.sbatch: one collection per array task, the
# same collections and seeds as the DCL and NF-DCL chains there, so that the three arms are
# paired by collection. Benchmark b = K / NC, collection c = K % NC + 1 (cset=c, seed=c);
# the municipalities use c = K % NC (cset=0 is the first collection, as in bpic15_rounds).
# Round r > 1 labels with the whole-net lookahead over the network of round r - 1 and
# starts training from it. ROUNDS=1 stops after the first round (Table 4 of the paper).
#   b: 0 ins1  1 ins2  2 alloc1  3 alloc2  4 slow  5 ins4  6 bpic15
#   first round, ten collections of the insurer with one region:
#     sbatch --export=ALL,ROUNDS=1 --array=0-9 slurm/whole.sbatch
#   first round, every benchmark but the four regions:
#     sbatch --export=ALL,ROUNDS=1 --array=0-49,61-69 slurm/whole.sbatch
#   the four regions need a longer limit:
#     sbatch --export=ALL,ROUNDS=1 -t 48:00:00 --array=50-59 slurm/whole.sbatch
# The municipalities' collection 0 exists locally (results/pi_bpic15_..._sh32_whole).
# A task that hits the time limit can be submitted again: a finished round (summary and
# final network) is kept as it is, and a finished collection (decisions.pt) is loaded,
# so the chain resumes at the training of that round. Rounds 2 and 3 after round 1:
#   sbatch --export=ALL,ROUNDS=3 --array=0-9,20-29,40-49 slurm/whole.sbatch
# Results: results/snellius_rounds/<benchmark>_c<c>/whole_r<r>.{log,json}
#          (municipalities: results/snellius_bpic15/k<c>/whole_r<r>.{log,json})
#SBATCH -J gympn-whole
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH -t 24:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
K=${SLURM_ARRAY_TASK_ID:-0}
NC=${NC:-10}
ROUNDS=${ROUNDS:-3}
B=$((K / NC)); C=$((K % NC + 1))
case $B in
  0) TAG=ins1;   ENV=insurer;       N=1; PP="" ;;
  1) TAG=ins2;   ENV=insurer;       N=2; PP="" ;;
  2) TAG=alloc1; ENV=insurer_alloc; N=1; PP="" ;;
  3) TAG=alloc2; ENV=insurer_alloc; N=2; PP="" ;;
  4) TAG=slow;   ENV=insurer_slow;  N=1; PP="postpone=component" ;;
  5) TAG=ins4;   ENV=insurer;       N=4; PP="" ;;
  6) TAG=bpic15; ENV=bpic15;        N=1; PP=""; C=$((K % NC)) ;;
  *) echo "no benchmark for task $K"; exit 1 ;;
esac
COMMON="env=$ENV N=$N $PP days=40 sh=32 fair=1 merge=1 clocknode=1 tau=0.25 epochs=15 seed=$C cset=$C workers=$W whole=1"
if [ $ENV = bpic15 ]; then L=results/snellius_bpic15/k$C; else L=results/snellius_rounds/${TAG}_c$C; fi
mkdir -p $L
PPD=$([ -n "$PP" ] && echo _ppc)
CS=$([ $C -gt 0 ] && echo _cset$C)
P=""
for r in $(seq 1 $ROUNDS); do
    R=$([ $r -gt 1 ] && echo _r$r)
    D=results/pi_${ENV}_n${N}_R8_d40_mc${PPD}${R}_fair_mrg_clkn_sh32${CS}_whole
    if [ -f $D/summary_tau0.25.json ] && [ -f $D/policy_tau0.25_final.pth ]; then
        echo "round $r done: kept $D"           # a finished round is never trained again
    else
        OMP_NUM_THREADS=$W python -u scripts/run_pi.py $COMMON round=$r $P > $L/whole_r$r.log 2>&1 || exit 1
    fi
    cp $D/summary_tau0.25.json $L/whole_r$r.json
    P="base=$D/policy_tau0.25_final.pth init=$D/policy_tau0.25_final.pth"
done
