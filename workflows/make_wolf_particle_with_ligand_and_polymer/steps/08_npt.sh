#!/bin/bash
# 08  NPT of the filled system at NPT_T, NPT_P (default 300 K, 1 bar), NPT_NS
#     (-1: until stopped), one job per dcrit:  sbatch steps/08_npt.sh 0.5
#                                           -> ads_<dcrit>/08_npt/md.*
#     Interrupted? Submit again with the same dcrit: continues from md.cpt.
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=08_npt
##SBATCH --time=...
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
DCRIT=${1:?usage: 08_npt.sh <dcrit>, one of: $DCRITS}
A="$RUN/ads_$DCRIT"
need "$A/07_fill/md.gro" "$A/07_fill/topol.top"

D="$A/08_npt"; mkdir -p "$D"; cd "$D"
cp "$A/07_fill/topol.top" .
render npt.mdp.template npt.mdp NSTEPS="$(nsteps "$NPT_NS")" TEMP="$NPT_T" PRESS="$NPT_P" \
    CONTINUATION=no GEN_VEL=yes
run_md npt.mdp "$A/07_fill/md.gro"
echo "== 08 done: $D/md.*"
