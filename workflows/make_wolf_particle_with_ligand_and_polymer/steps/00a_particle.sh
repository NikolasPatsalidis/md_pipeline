#!/bin/bash
# 00a Particle (seconds to minutes, login node is fine; python3 with ase + scipy).
#     Wulff-shaped fcc NP_ELEMENT particle (colleague's wulff_au/ag data) with
#     diameter NP_DIAMETER, or NP_NATOMS atoms if set.
#                                           -> data/$PARTICLE.gro, data/$PARTICLE.itp
#     Skip this step if you bring your own particle files (PARTICLE_GRO/ITP).
# ---- scheduler: fill in if you submit it (sbatch steps/00a_particle.sh) ------
##SBATCH --job-name=00a_np
##SBATCH --time=00:30:00
##SBATCH --ntasks=1
# source ~/venvs/mdp/bin/activate       # python3 with ase, scipy
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"

for f in "$IN/$PARTICLE.gro" "$IN/$PARTICLE.itp"; do
    [ -f "$f" ] && mv "$f" "$f.bak" && echo "kept the previous $f as $f.bak"
done
if [ -n "${NP_NATOMS:-}" ]; then
    size=(--natoms "$NP_NATOMS")
else
    size=(--diameter "$NP_DIAMETER")
fi
py build_particle.py --element "$NP_ELEMENT" "${size[@]}" --name "$PARTICLE" --out-dir "$IN"
echo "== 00a done: $IN/$PARTICLE.gro, $IN/$PARTICLE.itp"
