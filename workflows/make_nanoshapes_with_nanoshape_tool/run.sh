#!/bin/bash
# make_nanoshapes_with_nanoshape_tool: pores, spheres, tubes, shafts and wrapped sheets cut from a
# bulk crystal or slab with tools/make_nanoshape_tool.py (one call per line of SHAPES in config.sh).
# Run from the run folder (a copy of this workflow in local_runs/):   bash run.sh [prefix ...]
#     bash run.sh            all shapes
#     bash run.sh p1 s1      only these prefixes
# ---- scheduler: uncomment and fill in to submit with sbatch run.sh -----------------
##SBATCH --job-name=nanoshapes
##SBATCH --time=02:00:00
##SBATCH --ntasks=1
##SBATCH --cpus-per-task=8
# source ~/venvs/mdp/bin/activate      # python environment with md_pipeline
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$RUN_DIR"
source config.sh
[ -n "${MDP_ROOT:-}" ] || { echo "set MDP_ROOT in config.sh to the repository folder (it holds tools/)"; exit 1; }
export PYTHONPATH="$MDP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
TOOL="$MDP_ROOT/tools/make_nanoshape_tool.py"
[ -f "$TOOL" ] || { echo "missing $TOOL"; exit 1; }
mkdir -p output

echo "$SHAPES" | while IFS='|' read -r prefix set args; do
    prefix=$(echo "$prefix" | xargs); set=$(echo "$set" | xargs)
    [ -n "$prefix" ] || continue
    if [ $# -gt 0 ] && [[ " $* " != *" $prefix "* ]]; then continue; fi
    read -r gro itp top <<< "${!set}"
    for f in "$gro" "$itp" "$top"; do
        [ -f "$f" ] || { echo "missing $f (run: bash get_test_data.sh, or edit config.sh)"; exit 1; }
    done
    echo "== $prefix: $args"
    # the tool writes <prefix>_<shape>/ in the current folder
    (cd output && $PYTHON "$TOOL" -c "../$gro" -i "../$itp" -top "../$top" -prefix "$prefix" $args \
        > "$prefix.log" 2>&1) || { echo "failed, see output/$prefix.log"; tail -5 "output/$prefix.log"; exit 1; }
    ls -d output/"$prefix"_*/
done
echo "== done: shapes in $RUN_DIR/output"
