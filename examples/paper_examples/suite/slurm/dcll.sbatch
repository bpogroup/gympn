#!/bin/bash
# DCL+L: DCL-R (restricted lookahead, whole days) trained with the component-local loss
# (run_pi renorm=1), on the first-round labels of DCL-R in slurm/rounds*.sbatch and
# slurm/bpic15_rounds.sbatch. The collection (decisions.pt of the DCL-R round-1 directory)
# is reused, so a task only trains; it writes summary_tau0.25_rn.json next to DCL-R's own
# summary, with the same seed, so that DCL-R, DCL+L, NF-DCL, and DCL are paired by
# collection. Benchmark b = K / NC, collection c = K % NC + 1 (municipalities: c = K % NC).
#   b: 0 ins1  1 ins2  2 alloc1  3 alloc2  4 slow  5 ins4  6 bpic15  7 ins8
#   every benchmark, ten collections:  sbatch --array=0-79 slurm/dcll.sbatch
# A missing decisions.pt stops the task (collecting it again costs a DCL-R collection);
# RECOLLECT=1 collects it instead (needs -t 24:00:00, 72:00:00 with eight regions).
# Results: results/snellius_rounds/<benchmark>_c<c>/local_r1.{log,json}
#          (municipalities: results/snellius_bpic15/k<c>/local_r1.{log,json})
#SBATCH -J gympn-dcll
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH -t 06:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
K=${SLURM_ARRAY_TASK_ID:-0}
NC=${NC:-10}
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
COMMON="env=$ENV N=$N $PP $MAXIN days=40 sh=32 fair=1 merge=1 clocknode=1 tau=0.25 epochs=15 seed=$C cset=$C workers=$W"
if [ $ENV = bpic15 ]; then L=results/snellius_bpic15/k$C; else L=results/snellius_rounds/${TAG}_c$C; fi
mkdir -p $L
PPD=$([ -n "$PP" ] && echo _ppc)
CS=$([ $C -gt 0 ] && echo _cset$C)
D=results/pi_${ENV}_n${N}_R8_d40_mc${PPD}_fair_mrg_clkn_sh32${CS}
if [ ! -f $D/decisions.pt ] && [ "${RECOLLECT:-0}" != 1 ]; then
    echo "missing $D/decisions.pt (the DCL-R round-1 collection); RECOLLECT=1 collects it"; exit 1
fi
if [ -f $D/summary_tau0.25_rn.json ]; then
    echo "done: kept $D/summary_tau0.25_rn.json"
else
    OMP_NUM_THREADS=$W python -u scripts/run_pi.py $COMMON renorm=1 round=1 > $L/local_r1.log 2>&1 || exit 1
fi
cp $D/summary_tau0.25_rn.json $L/local_r1.json
