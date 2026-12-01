#!/bin/bash
# 01  Prepare one short run per time START_NS, START_NS+STRIDE_NS, ... < END_NS of the long run
#     (minutes, login node is fine):
#       sh<t>/start.gro      frame at t ns (gmx trjconv -dump), with velocities if the trr has them
#       sh<t>/short.mdp      SHORT_NS of NPT with dense output (NSTXOUT)
#       sh<t>/run_short.sh   grompp (once) + mdrun with checkpoint continuation; submit it with 02
#                                           -> sh<t>/
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$RUN/$TPR" "$RUN/$TRR" "$RUN/$TOP"

case $NPT_COUPLING in
    isotropic)     comp="$COMPRESSIBILITY";                  pref="$NPT_PRESS" ;;
    semiisotropic) comp="$COMPRESSIBILITY $COMPRESSIBILITY"; pref="$NPT_PRESS $NPT_PRESS" ;;
    *) echo "NPT_COUPLING=$NPT_COUPLING: use isotropic or semiisotropic"; exit 1 ;;
esac

for t in $(seq "$START_NS" "$STRIDE_NS" "$((END_NS - 1))"); do
    D="$RUN/sh$t"; mkdir -p "$D"
    echo "=== sh$t: frame at $t ns"
    if [ ! -f "$D/start.gro" ]; then
        echo 0 | $GMX trjconv -s "$RUN/$TPR" -f "$RUN/$TRR" -o "$D/start.gro" -dump "$t" -tu ns
    fi
    (cd "$D" && render short.mdp.template short.mdp NSTEPS="$(nsteps "$SHORT_NS")" GEN_VEL="$GEN_VEL" \
        PCOUPLTYPE="$NPT_COUPLING" COMPRESSIBILITY_NPT="$comp" PRESS_NPT="$pref")
    cat > "$D/run_short.sh" <<RUN
#!/bin/bash
# short run sh$t (written by steps/01_prepare.sh). Submit from this folder: sbatch run_short.sh
# ---- scheduler: fill in for your cluster --------------------------------------
##SBATCH --job-name=sh$t
##SBATCH --time=24:00:00
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
set -euo pipefail
cd "\${SLURM_SUBMIT_DIR:-\$(dirname "\$0")}"
if [ ! -f md.tpr ]; then
    $GMX grompp -f short.mdp -c start.gro -r start.gro -p "$RUN/$TOP" -o md.tpr -po mdout.mdp -maxwarn $MAXWARN
fi
$GMX mdrun -deffnm md -cpi md.cpt $MDRUN_FLAGS
RUN
    chmod +x "$D/run_short.sh"
done
echo "== 01 done: $(ls -d "$RUN"/sh*/ | wc -l) short-run folders; next: bash steps/02_submit.sh"
