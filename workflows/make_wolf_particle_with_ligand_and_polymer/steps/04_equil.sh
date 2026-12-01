#!/bin/bash
# 04  Equilibration: NPT at EQUIL_T, EQUIL_P for EQUIL_NS (default 300 K, 1 bar,
#     30 ns), continuing from 03.          -> 04_equil/md.gro
#     Interrupted? Submit again: continues from md.cpt.
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=04_equil
##SBATCH --time=...
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
# source ~/venvs/mdp/bin/activate       # python3 environment
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$RUN/03_anneal/md.gro" "$RUN/03_anneal/md.cpt"

D="$RUN/04_equil"; mkdir -p "$D"; cd "$D"
cp "$RUN/03_anneal/topol.top" .
render npt.mdp.template npt.mdp NSTEPS="$(nsteps "$EQUIL_NS")" TEMP="$EQUIL_T" PRESS="$EQUIL_P" \
    CONTINUATION=yes GEN_VEL=no
run_md npt.mdp "$RUN/03_anneal/md.gro" "$RUN/03_anneal/md.cpt"
echo "== 04 done: $D/md.gro"
