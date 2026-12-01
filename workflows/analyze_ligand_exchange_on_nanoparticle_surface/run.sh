#!/bin/bash
# Ligand exchange on a nanoparticle surface: area -> adsorbed masses vs time -> plot.
# Run from the run folder (a copy of this workflow in local_runs/), e.g.
#     bash run.sh            all steps
#     bash run.sh plot       only the plot (after changing SPECIES/SMOOTH in config.sh)
# ---- scheduler: uncomment and fill in to submit with sbatch run.sh -----------------
##SBATCH --job-name=exchange
##SBATCH --time=04:00:00
##SBATCH --ntasks=1
##SBATCH --cpus-per-task=8
# source ~/venvs/mdp/bin/activate      # python environment with md_pipeline
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$RUN_DIR"
source config.sh
[ -n "${MDP_ROOT:-}" ] && export PYTHONPATH="$MDP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p output
OUT=output/exchange_dads${DADS}.pickle

if [ "${1:-all}" != plot ]; then
    for f in "$GRO" "$TRR" $ITPS; do
        [ -f "$f" ] || { echo "missing $f (run: bash get_test_data.sh, or edit config.sh)"; exit 1; }
    done

    echo "== 1/3 particle surface area"
    if [ -z "${AREA:-}" ]; then
        $PYTHON python/estimate_np_area.py "$GRO" --resname "$SURFACE" --radius "$ATOM_RADIUS"
        AREA=$($PYTHON python/estimate_np_area.py "$GRO" --resname "$SURFACE" --radius "$ATOM_RADIUS" --value)
    fi
    echo "A = $AREA nm^2"

    echo "== 2/3 adsorbed masses vs time (streams the trajectory)"
    $PYTHON python/compute_exchange.py --gro "$GRO" --trr "$TRR" --itps $ITPS \
        --surface "$SURFACE" --dads "$DADS" --area "$AREA" --out "$OUT"
fi

echo "== 3/3 plot"
$PYTHON python/plot_exchange.py "$OUT" --species "$SPECIES" --smooth "$SMOOTH"
echo "== done: $OUT and ${OUT%.pickle}.png"
