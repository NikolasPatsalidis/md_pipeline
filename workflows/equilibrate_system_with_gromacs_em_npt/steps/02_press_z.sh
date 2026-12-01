#!/bin/bash
# 02  Pressing along z: NPT at TEMP with PRESS_Z bar on z only (x/y box fixed) for PRESS_NS,
#     new velocities. Pushes the liquid onto the surface and removes the gap.
#                                           -> 02_press_z/md.gro, md.cpt
#     Interrupted by the wall time? Submit the same script again: it continues from md.cpt.
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=02_press_z
##SBATCH --time=24:00:00
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$RUN/01_em/md.gro"

D="$RUN/02_press_z"; mkdir -p "$D"; cd "$D"
render press_z.mdp.template press_z.mdp NSTEPS="$(nsteps "$PRESS_NS")" PRESS_Z="$PRESS_Z" \
    COMPRESSIBILITY="$COMPRESSIBILITY"
run_md press_z.mdp "$RUN/01_em/md.gro"
echo "== 02 done: $D/md.gro"
