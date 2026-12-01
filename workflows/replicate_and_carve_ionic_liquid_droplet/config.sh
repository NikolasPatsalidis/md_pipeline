# Settings of replicate_and_carve_ionic_liquid_droplet. Edit THIS COPY in your run folder
# (local_runs/replicate_and_carve_ionic_liquid_droplet/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)

# --- slab (bottom) ------------------------------------------------------------------
SLAB_GRO=data/ALU.gro
SLAB_ITPS="data/ALU.itp"
SLAB_TOP=data/ALU.top
SLAB_MOLECULE=ALU             # molecule name of the slab (everything else is liquid)

# --- liquid (placed above the slab) ---------------------------------------------------
LIQ_GRO=data/IL.gro
LIQ_ITPS="data/bmim+.itp data/tf2N-.itp"
LIQ_TOP=data/IL.top

# --- geometry (nm) ----------------------------------------------------------------------
REPLICATE="1 1 0"             # extra periodic images of both boxes along x y z (1 1 0: 2x2 in xy)
GAP=0.7                       # slab top to liquid bottom
SPACE_ABOVE=1.0               # empty space above the liquid
RADIUS=5.0                    # droplet: keep whole liquid molecules with all atoms within RADIUS
                              # of the liquid centre (geometric mean of its atoms)

# --- merging / output --------------------------------------------------------------------
TYPE_SUFFIX=w                 # appended to the liquid's atom types (empty: keep names)
NAME=ALU-IL                   # output/<NAME>_replicated.* and output/<NAME>_droplet.*
