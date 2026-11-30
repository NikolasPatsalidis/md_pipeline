#!/bin/bash
# 02  Compression: NPT at COMP_T, COMP_P for COMP_NS (default 550 K, 1000 bar,
#     50 ns), new velocities.               -> 02_compress/md.gro, md.cpt
#     Interrupted by the wall time? Submit the same script again: it continues
#     from md.cpt.
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=02_compress
##SBATCH --time=...
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
# source ~/venvs/mdp/bin/activate       # python3 environment
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$RUN/01_build/md.gro"

D="$RUN/02_compress"; mkdir -p "$D"; cd "$D"
cp "$RUN/01_build/topol.top" .
render npt.mdp.template npt.mdp NSTEPS="$(nsteps "$COMP_NS")" TEMP="$COMP_T" PRESS="$COMP_P" \
    CONTINUATION=no GEN_VEL=yes
run_md npt.mdp "$RUN/01_build/md.gro"
echo "== 02 done: $D/md.gro"
