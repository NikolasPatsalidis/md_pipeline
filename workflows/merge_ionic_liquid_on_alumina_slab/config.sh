# Settings of merge_ionic_liquid_on_alumina_slab. Edit THIS COPY in your run folder
# (local_runs/merge_ionic_liquid_on_alumina_slab/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)

# --- slab (bottom) ------------------------------------------------------------------
SLAB_GRO=data/ALU.gro
SLAB_ITPS="data/ALU.itp"
SLAB_TOP=data/ALU.top

# --- liquid (placed above the slab) ---------------------------------------------------
LIQ_GRO=data/IL.gro
LIQ_ITPS="data/bmim+.itp data/tf2N-.itp"
LIQ_TOP=data/IL.top

# --- geometry (nm) ----------------------------------------------------------------------
REPLICATE="0 0 0"             # extra periodic images of BOTH boxes along x y z before merging
                              # (0 0 0: as they are; 1 1 0: 2x2 in xy)
GAP=0.7                       # distance between the top of the slab and the bottom of the liquid
SPACE_ABOVE=1.0               # empty space above the liquid (new box z = liquid top + this)

# --- merging ------------------------------------------------------------------------------
TYPE_SUFFIX=w                 # appended to the liquid's atom type names (merge_system add=...), so
                              # types with the same name in both systems stay distinct; empty: keep names

# --- output -------------------------------------------------------------------------------
NAME=ALU-IL                   # output/<NAME>.gro, .top and the itps
