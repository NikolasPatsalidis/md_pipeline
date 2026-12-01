#!/bin/bash
# 03  NPT at TEMP and NPT_PRESS for NPT_NS (-1: until stopped), continuing from 02.
#     NPT_COUPLING semiisotropic (slabs) or isotropic (bulk).
#                                           -> 03_npt/md.*
#     Interrupted? Submit again: continues from md.cpt.
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=03_npt
##SBATCH --time=24:00:00
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$RUN/02_press_z/md.gro" "$RUN/02_press_z/md.cpt"

D="$RUN/03_npt"; mkdir -p "$D"; cd "$D"
case $NPT_COUPLING in
    isotropic)     comp="$COMPRESSIBILITY";            pref="$NPT_PRESS" ;;
    semiisotropic) comp="$COMPRESSIBILITY $COMPRESSIBILITY"; pref="$NPT_PRESS $NPT_PRESS" ;;
    *) echo "NPT_COUPLING=$NPT_COUPLING: use isotropic or semiisotropic"; exit 1 ;;
esac
render npt.mdp.template npt.mdp NSTEPS="$(nsteps "$NPT_NS")" PCOUPLTYPE="$NPT_COUPLING" \
    COMPRESSIBILITY_NPT="$comp" PRESS_NPT="$pref"
run_md npt.mdp "$RUN/02_press_z/md.gro" "$RUN/02_press_z/md.cpt"
echo "== 03 done: $D/md.*"
