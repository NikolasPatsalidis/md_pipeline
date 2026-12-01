#!/bin/bash
# 05  Adsorbed chains (minutes, python + md_pipeline). For every dcrit in DCRITS:
#     keep the polymer chains with an atom closer than dcrit to any particle atom
#     (minimum image), remove the others, make every molecule whole and put the
#     particle centre of mass in the middle of a BOX_FINAL box.
#                                           -> ads_<dcrit>/start.gro, topol.top
# ---- scheduler: fill in if you submit it (submit from the run folder) --------
##SBATCH --job-name=05_select
##SBATCH --time=00:30:00
##SBATCH --ntasks=1
# source ~/venvs/mdp/bin/activate       # python3 with numpy/numba (md_pipeline)
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$RUN/04_equil/md.gro"

D="$RUN/05_select"; mkdir -p "$D"; cd "$D"
py molnum_gro.py "$RUN/04_equil/md.gro" equil_molnum.gro $ITPS_ALL

for d in $DCRITS; do
    A="$RUN/ads_$d"; mkdir -p "$A"
    py select_adsorbed_chains.py equil_molnum.gro "$A/selected.gro" "$d" $ITPS_MD
    # chains stay within dcrit of the particle after making them whole (no PBC check)
    py center_whole_box.py "$A/selected.gro" "$A/start.gro" "$BOX_FINAL" $ITPS_MD \
        "$(awk -v d="$d" 'BEGIN {print d + 0.01}')"
    write_top "$A/topol.top" "$A/start.gro"
done
echo "== 05 done: $(for d in $DCRITS; do printf 'ads_%s/start.gro ' "$d"; done)"
