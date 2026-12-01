#!/bin/bash
# analyze_trajectory_with_make_analysis_tool: run analyses from the command line with
# tools/make_analysis_tool.py (no python code needed), then plot the results.
# Run from the run folder (a copy of this workflow in local_runs/):   bash run.sh
# ---- scheduler: uncomment and fill in to submit with sbatch run.sh -----------------
##SBATCH --job-name=analysis_tool
##SBATCH --time=08:00:00
##SBATCH --ntasks=1
##SBATCH --cpus-per-task=8
# source ~/venvs/mdp/bin/activate      # python environment with md_pipeline
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$RUN_DIR"
source config.sh
[ -n "${MDP_ROOT:-}" ] || { echo "set MDP_ROOT in config.sh to the repository folder (it holds tools/)"; exit 1; }
export PYTHONPATH="$MDP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
TOOL="$MDP_ROOT/tools/make_analysis_tool.py"
mkdir -p output

# "a+b c" -> python literal [{'../a', '../b'}, '../c'] (paths relative to output/, where the tool runs)
traj_literal() {
    local parts=() p
    for p in $1; do
        if [[ $p == *+* ]]; then
            parts+=("{$(echo "$p" | tr '+' '\n' | sed "s#.*#'../&'#" | paste -sd,)}")
        else
            parts+=("'../$p'")
        fi
    done
    [ ${#parts[@]} -eq 1 ] && { echo "${parts[0]}"; return; }      # one file, or one set of replicas
    echo "[$(IFS=,; echo "${parts[*]}")]"
}

# analysis <name> <property> <args> <kwargs> <trajectories> <result prefix> [extra tool args]
analysis() {
    local name=$1 prop=$2 pargs=$3 pkwargs=$4 traj=$5 result=$6; shift 6
    for f in $GRO $ITPS $(echo "$traj" | tr '+' ' '); do
        [ -f "$f" ] || { echo "missing $f (run: bash get_test_data.sh, or edit config.sh)"; exit 1; }
    done
    local itps="[$(for i in $ITPS; do printf "'../%s'," "$i"; done)]"
    local kf=(); [ -n "${MAX_FRAMES:-}" ] && kf=(-kf 0 "$MAX_FRAMES")
    echo "== $name: $prop $pargs $pkwargs on $(traj_literal "$traj")"
    (cd output && $PYTHON "$TOOL" -p "$prop" -pargs "$pargs" -pkwargs "$pkwargs" \
        -t "../$GRO" -c "$itps" -f "$(traj_literal "$traj")" -rf "$result" "${kf[@]}" "$@" \
        > "$name.log" 2>&1) || { echo "failed, see output/$name.log"; tail -5 "output/$name.log"; exit 1; }
    echo "   -> output/$result-$prop.pickle"
}

[[ " $ANALYSES " == *" msd "* ]] && analysis msd "$MSD_PROPERTY" "$MSD_ARGS" "$MSD_KWARGS" "$MSD_TRAJ" "$MSD_RESULT"
[[ " $ANALYSES " == *" density "* ]] && analysis density "$DENS_PROPERTY" "$DENS_ARGS" "$DENS_KWARGS" "$DENS_TRAJ" \
    "$DENS_RESULT" $DENS_TOOL_ARGS

echo "== plots"
$PYTHON python/plot_results.py output/*.pickle
echo "== done: results in $RUN_DIR/output"
