#!/bin/bash
# 03  Annealing: NPT at ANNEAL_P, T from ANNEAL_T0 to ANNEAL_T1 over ANNEAL_NS
#     (default 550 -> 300 K in 20 ns at 1 bar), continuing from 02.
#                                           -> 03_anneal/md.gro, md.cpt
#     Interrupted? Submit again: continues from md.cpt.
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=03_anneal
##SBATCH --time=...
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
# source ~/venvs/mdp/bin/activate       # python3 environment
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$RUN/02_compress/md.gro" "$RUN/02_compress/md.cpt"

D="$RUN/03_anneal"; mkdir -p "$D"; cd "$D"
cp "$RUN/02_compress/topol.top" .
# the ramp starts at the end time of 02 (gro title: "... t= <ps> step= ...")
tinit=$(awk 'NR == 1 {for (i = 1; i < NF; i++) if ($i == "t=") print $(i + 1) + 0; exit}' "$RUN/02_compress/md.gro")
tinit=${tinit:-0}
tend=$(awk -v t="$tinit" -v ns="$ANNEAL_NS" 'BEGIN {print t + ns*1000}')
render anneal.mdp.template anneal.mdp NSTEPS="$(nsteps "$ANNEAL_NS")" PRESS="$ANNEAL_P" \
    T0="$ANNEAL_T0" T1="$ANNEAL_T1" TINIT="$tinit" TEND="$tend"
echo "annealing $ANNEAL_T0 -> $ANNEAL_T1 K from t = $tinit to $tend ps"
run_md anneal.mdp "$RUN/02_compress/md.gro" "$RUN/02_compress/md.cpt"
echo "== 03 done: $D/md.gro"
