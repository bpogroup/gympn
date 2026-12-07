#!/bin/bash
# Cost of a labeled day on the insurer with eight regions (K = 24), in the protocol of
# slurm/cost_probe.sbatch: one worker with one thread, a separate collection (cset=90).
# A whole day of DCL (whole=1) is out of reach at this size (about ten days of one core,
# extrapolated from 11, 116, and 1 351 minutes with one, two, and four regions), so DCL
# labels every tenth decision of ONE day and the heuristic takes the others
# (run_pi every=10): a sample of about 55 decisions spread over the whole day, whose
# time is multiplied by ten. DCL-R and NF-DCL collect two whole days (two component-days
# per component).
#   arm a = task: 0 DCL (sampled), 1 DCL-R, 2 NF-DCL
#   sbatch --array=0-2 slurm/cost_probe8.sbatch
# The time of the collection is in the log as soon as it ends ("decisions recorded");
# the training (one epoch) and the evaluation that follow are not part of the measurement.
# EVERY and DAYS change the sample of DCL (defaults 10 and 1).
# Results: results/cost_probe/ins8_<arm>.{log,json}; summary: scripts/cost_probe_summary.py
#SBATCH -J gympn-costprobe8
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH -t 96:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
A=${SLURM_ARRAY_TASK_ID:-0}
ENV=insurer; N=8; NC=24
EVERY=${EVERY:-10}
case $A in
  0) ARM=dcl;   D=${DAYS:-1}; E=$EVERY; X="whole=1 every=$EVERY"; SUF=_cset90_whole_ev$EVERY ;;
  1) ARM=dclr;  D=2; E=1; X="";                SUF=_cset90 ;;
  2) ARM=nfdcl; D=2; E=1; CF=$(printf "$D,%.0s" $(seq $NC)); CF=${CF%,}
     X="cf=$CF dyn=1"; SUF=_cf$(echo $CF | tr ',' '-')_dyn_cset90 ;;
  *) echo "no arm for task $A"; exit 1 ;;
esac
L=results/cost_probe; mkdir -p $L
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u scripts/run_pi.py env=$ENV N=$N maxin=48 days=$D sh=32 fair=1 merge=1 \
    clocknode=1 tau=0.25 epochs=1 seed=90 cset=90 workers=1 $X > $L/ins8_${ARM}.log 2>&1 || exit 1
S=results/pi_${ENV}_n${N}_R8_d${D}_mc_fair_mrg_clkn_sh32${SUF}/summary_tau0.25.json
python - "$S" "$L/ins8_${ARM}.json" $D $E <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1])); d, e = int(sys.argv[3]), int(sys.argv[4])
json.dump({"summary": sys.argv[1], "days": d, "every": e, "collect_minutes": s["collect_minutes"],
           "minutes_per_day": s["collect_minutes"] * e / d, "decisions": s["decisions"]},
          open(sys.argv[2], "w"), indent=1)
PYEOF
