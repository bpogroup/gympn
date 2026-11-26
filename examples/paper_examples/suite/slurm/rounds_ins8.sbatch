#!/bin/bash
# DCL and certificate-factored DCL on the insurer with eight regions (K = 24), three
# rounds of policy iteration, in the protocol of slurm/rounds.sbatch and
# slurm/rounds_ins4.sbatch: one collection per array task (c = task + 1: cset=c, training
# days disjoint from every other collection and round, seed=c). Round r > 1 labels with
# the lookahead over the network of round r - 1 and starts training from it. The node
# features are 48 wide at this size, hence maxin=48. The two chains run side by side:
# DCL collects one day per worker, so it gets 40 cores (one per day), and the
# component-days the other 24.
#   sbatch --array=0-9 slurm/rounds_ins8.sbatch       (one task first: --array=0)
# Results: results/snellius_rounds/ins8_c<c>/{plain,cf}_r<r>.{log,json}
# A task that hits the time limit can be submitted again: a finished collection
# (decisions.pt) is loaded, so the chain resumes at the training of that round.
#SBATCH -J gympn-rounds8
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=64
#SBATCH -t 72:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
C=$((${SLURM_ARRAY_TASK_ID:-0} + 1))
WP=$((W * 5 / 8)); WC=$((W - WP))
ENV=insurer; N=8
CF=$(printf '40,%.0s' $(seq 1 $((3 * N)))); CF=${CF%,}
COMMON="env=$ENV N=$N days=40 sh=32 fair=1 merge=1 clocknode=1 tau=0.25 epochs=15 maxin=48 seed=$C cset=$C"
L=results/snellius_rounds/ins8_c$C; mkdir -p $L
CFD=_cf$(echo $CF | tr ',' '-')_dyn

chain() {  # $1 = log tag, $2 = directory suffix of the method, $3 = its extra args, $4 = cores
    P=""
    for r in 1 2 3; do
        R=$([ $r -gt 1 ] && echo _r$r)
        OMP_NUM_THREADS=$4 python -u scripts/run_pi.py $COMMON workers=$4 $3 round=$r $P > $L/$1_r$r.log 2>&1 || return 1
        D=results/pi_${ENV}_n${N}_R8_d40_mc${R}_fair_mrg_clkn_sh32$2_cset$C
        cp $D/summary_tau0.25.json $L/$1_r$r.json
        P="base=$D/policy_tau0.25_final.pth init=$D/policy_tau0.25_final.pth"
    done
}
chain plain "" "" $WP &
chain cf "$CFD" "cf=$CF dyn=1" $WC &
wait
