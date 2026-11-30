# Settings of cut_cylindrical_pore_from_bulk_alumina. Edit THIS COPY in your run folder
# (local_runs/cut_cylindrical_pore_from_bulk_alumina/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)

# --- input: bulk crystal --------------------------------------------------------------
GRO=data/ALUbulk.gro
ITPS="data/ALUbulk.itp"
TOP=data/ALU.top

# --- geometry -------------------------------------------------------------------------
# periodic replications applied one after the other (extra images along x y z), separated by ","
REPLICATE="0 0 1, 1 1 1"      # bulk -> 1x1x2 -> 2x2x4
RADIUS=5.0                    # nm, atoms closer than this to the pore axis (z, through the
                              # x/y centre of the atoms) are removed

# --- output -------------------------------------------------------------------------------
NAME=ALU_pore                 # output/<NAME>.gro, .top and the itp
