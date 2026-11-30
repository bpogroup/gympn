#!/bin/bash
# Equal compute against DCL as published: one round of NF-DCL whose collection is scaled
# so that it costs about as much as one collection of DCL (slurm/whole.sbatch) on the same
# collection. NF-DCL gets MULT times the component-days of the paper (40 per component,
# 35-24-58-56 on the municipalities), where MULT is the median ratio of the worker-minutes
# per labeled day of DCL and of NF-DCL measured on Snellius (Table 2 of the paper):
#   ins1 10, ins2 37, alloc1 4.5 -> 4, alloc2 18, slow 11, bpic15 38 (laptop, indicative).
# MULT=<m> overrides it, e.g. a cap that keeps the training set small enough:
#   MULT=10 caps every benchmark at ten times the component-days.
# Same layout as whole.sbatch: benchmark b = K / NC, collection c = K % NC + 1 (cset=c,
# seed=c; the municipalities use c = K % NC). The paired arms are those of whole.sbatch
# (DCL) and rounds.sbatch (DCL-R, NF-DCL), on the same collection.
#   b: 0 ins1  1 ins2  2 alloc1  3 alloc2  4 slow  5 ins4  6 bpic15
#   sbatch --array=0-49,60-69 slurm/equal_budget.sbatch
#   sbatch --export=ALL,MULT=10 --array=0-49,60-69 slurm/equal_budget.sbatch
# The four regions need the measured ratio of their DCL collection first:
#   sbatch --export=ALL,MULT=<ratio> -t 48:00:00 --array=50-59 slurm/equal_budget.sbatch
# The training set grows with MULT (about 2 700 decisions per 40 days and component group
# on the insurer, 7 200 on the municipalities), and so does the training time per epoch.
# Results: results/snellius_rounds/<benchmark>_c<c>/eq<m>_r1.{log,json}
#          (municipalities: results/snellius_bpic15/k<c>/eq<m>_r1.{log,json})
#SBATCH -J gympn-eqbudget
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH -t 24:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
K=${SLURM_ARRAY_TASK_ID:-0}
NC=${NC:-10}
B=$((K / NC)); C=$((K % NC + 1))
case $B in
  0) TAG=ins1;   ENV=insurer;       N=1; PP="";                   BASE=40; NCOMP=3;  DYN=1; M=10 ;;
  1) TAG=ins2;   ENV=insurer;       N=2; PP="";                   BASE=40; NCOMP=6;  DYN=1; M=37 ;;
  2) TAG=alloc1; ENV=insurer_alloc; N=1; PP="";                   BASE=40; NCOMP=1;  DYN=1; M=4 ;;
  3) TAG=alloc2; ENV=insurer_alloc; N=2; PP="";                   BASE=40; NCOMP=2;  DYN=1; M=18 ;;
  4) TAG=slow;   ENV=insurer_slow;  N=1; PP="postpone=component"; BASE=40; NCOMP=3;  DYN=1; M=11 ;;
  5) TAG=ins4;   ENV=insurer;       N=4; PP="";                   BASE=40; NCOMP=12; DYN=1; M="" ;;
  6) TAG=bpic15; ENV=bpic15;        N=1; PP="";                   BASE="35 24 58 56"; NCOMP=4; DYN=0; M=38; C=$((K % NC)) ;;
  *) echo "no benchmark for task $K"; exit 1 ;;
esac
M=${MULT:-$M}
[ -z "$M" ] && { echo "$TAG: set MULT to the measured cost ratio"; exit 1; }
if [ "$ENV" = bpic15 ]; then
  CF=$(for d in $BASE; do echo -n "$((d * M)),"; done); CF=${CF%,}
else
  CF=$(printf "$((BASE * M)),%.0s" $(seq $NCOMP)); CF=${CF%,}
fi
COMMON="env=$ENV N=$N $PP days=40 sh=32 fair=1 merge=1 clocknode=1 tau=0.25 epochs=15 seed=$C cset=$C workers=$W"
if [ $ENV = bpic15 ]; then L=results/snellius_bpic15/k$C; else L=results/snellius_rounds/${TAG}_c$C; fi
mkdir -p $L
PPD=$([ -n "$PP" ] && echo _ppc)
CS=$([ $C -gt 0 ] && echo _cset$C)
DS=$([ $DYN = 1 ] && echo _dyn)
OMP_NUM_THREADS=$W python -u scripts/run_pi.py $COMMON cf=$CF dyn=$DYN round=1 > $L/eq${M}_r1.log 2>&1 || exit 1
D=results/pi_${ENV}_n${N}_R8_d40_mc${PPD}_fair_mrg_clkn_sh32_cf$(echo $CF | tr ',' '-')${DS}${CS}
cp $D/summary_tau0.25.json $L/eq${M}_r1.json
