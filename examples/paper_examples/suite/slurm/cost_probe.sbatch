#!/bin/bash
# Clean cost of a labeled day: DCL (whole=1), DCL-R, and NF-DCL collect a few days on ONE
# worker with one thread, one task per (benchmark, arm), nothing else in the process. The
# collections of the paper ran 40 days on 32 workers, so that the last 8 days ran while 24
# workers idled, and with four regions the second wave stalled for about 43 hours; their
# wall-clock times are not a measure of cost. This probe is.
#   arm a = K % 3 (0 DCL, 1 DCL-R, 2 NF-DCL), benchmark b = K / 3:
#   b: 0 ins1  1 ins2  2 ins4  3 alloc1  4 alloc2  5 slow  6 bpic15
#   sbatch --array=0-20 slurm/cost_probe.sbatch
# Days per probe: 4, and 2 with four regions and on the municipalities (a day of DCL takes
# hours there); NF-DCL collects that many component-days per component, i.e. that many
# days of component-days. A separate collection (cset=90) leaves the runs of the paper
# untouched; training is one epoch and is not part of the measurement.
# Results: results/cost_probe/<benchmark>_<arm>.{log,json}; summary: scripts/cost_probe_summary.py
#SBATCH -J gympn-costprobe
#SBATCH -p rome
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH -t 16:00:00
#SBATCH -o slurm/logs/%x-%A_%a.out
source slurm/env.sh
K=${SLURM_ARRAY_TASK_ID:-0}
A=$((K % 3)); B=$((K / 3))
case $B in
  0) TAG=ins1;   ENV=insurer;       N=1; PP="";                   D=4; NC=3;  DYN=1 ;;
  1) TAG=ins2;   ENV=insurer;       N=2; PP="";                   D=4; NC=6;  DYN=1 ;;
  2) TAG=ins4;   ENV=insurer;       N=4; PP="";                   D=2; NC=12; DYN=1 ;;
  3) TAG=alloc1; ENV=insurer_alloc; N=1; PP="";                   D=4; NC=1;  DYN=1 ;;
  4) TAG=alloc2; ENV=insurer_alloc; N=2; PP="";                   D=4; NC=2;  DYN=1 ;;
  5) TAG=slow;   ENV=insurer_slow;  N=1; PP="postpone=component"; D=4; NC=3;  DYN=1 ;;
  6) TAG=bpic15; ENV=bpic15;        N=1; PP="";                   D=2; NC=4;  DYN=0 ;;
  *) echo "no benchmark for task $K"; exit 1 ;;
esac
CF=$(printf "$D,%.0s" $(seq $NC)); CF=${CF%,}
DS=$([ $DYN = 1 ] && echo _dyn)
case $A in
  0) ARM=dcl;   X="whole=1";          SUF=_cset90_whole ;;
  1) ARM=dclr;  X="";                 SUF=_cset90 ;;
  2) ARM=nfdcl; X="cf=$CF dyn=$DYN";  SUF=_cf$(echo $CF | tr ',' '-')${DS}_cset90 ;;
esac
PPD=$([ -n "$PP" ] && echo _ppc)
L=results/cost_probe; mkdir -p $L
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u scripts/run_pi.py env=$ENV N=$N $PP days=$D sh=32 fair=1 merge=1 \
    clocknode=1 tau=0.25 epochs=1 seed=90 cset=90 workers=1 $X > $L/${TAG}_${ARM}.log 2>&1 || exit 1
S=results/pi_${ENV}_n${N}_R8_d${D}_mc${PPD}_fair_mrg_clkn_sh32${SUF}/summary_tau0.25.json
python - "$S" "$L/${TAG}_${ARM}.json" $D <<'PYEOF'
import json, sys
s = json.load(open(sys.argv[1])); d = int(sys.argv[3])
json.dump({"summary": sys.argv[1], "days": d, "collect_minutes": s["collect_minutes"],
           "minutes_per_day": s["collect_minutes"] / d, "decisions": s["decisions"]},
          open(sys.argv[2], "w"), indent=1)
PYEOF
