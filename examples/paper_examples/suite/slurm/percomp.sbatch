#!/bin/bash
# DCL per component (scripts/run_percomp.py) on the insurer, three rounds, in the protocol
# of slurm/rounds*.sbatch: one collection per array task (c = task + 1: cset=c, seed=c).
# One network per component of the static certificate, each trained on the component-days
# of its own component. Round 1 uses the labels of the NF-DCL run of the same collection
# (results/pi_insurer_n<N>_..._cf..._dyn_cset<c>/decisions.pt, loaded when it is there,
# collected again otherwise), so that the only difference from NF-DCL is one network per
# component instead of one for all. Rounds 2 and 3 label with the restricted lookahead
# over the networks of the previous round and start training from them.
#   sbatch --export=ALL,N=8 --array=0-9 slurm/percomp.sbatch     (N = 1, 2, 4, 8)
# Results: results/snellius_rounds/ins<N>_c<c>/pc_r<r>.{log,json}
#SBATCH -J gympn-percomp
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=32
#SBATCH -t 48:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
C=$((${SLURM_ARRAY_TASK_ID:-0} + 1))
N=${N:-8}
CF=$(printf '40,%.0s' $(seq 1 $((3 * N)))); CF=${CF%,}
MX=$([ $N -ge 8 ] && echo "maxin=48")
COMMON="env=insurer N=$N days=40 sh=32 fair=1 merge=1 clocknode=1 tau=0.25 epochs=15 $MX seed=$C cset=$C cf=$CF dyn=1 workers=$W"
L=results/snellius_rounds/ins${N}_c$C; mkdir -p $L
CFD=_cf$(echo $CF | tr ',' '-')_dyn
P=""
for r in 1 2 3; do
    R=$([ $r -gt 1 ] && echo _r$r)
    OMP_NUM_THREADS=$W python -u scripts/run_percomp.py $COMMON round=$r $P > $L/pc_r$r.log 2>&1 || exit 1
    D=results/pc_insurer_n${N}_R8_d40_mc${R}_fair_mrg_clkn_sh32${CFD}_cset$C
    cp $D/summary_tau0.25.json $L/pc_r$r.json
    P="pcbase=$D/percomp_tau0.25_final.pth"
done
