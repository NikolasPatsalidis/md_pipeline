# Settings of add_position_restrained_walls_to_liquid. Edit THIS COPY in your run folder
# (local_runs/add_position_restrained_walls_to_liquid/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)

# --- input: liquid box ------------------------------------------------------------------
GRO=data/IL.gro
ITPS="data/bmim+.itp data/tf2N-.itp"
TOP=data/IL.top

# --- box and walls (nm) ------------------------------------------------------------------
BOX_Z=20.0                    # new box height; the liquid is centred in z
WALL_Z="1.0 18.0"             # z positions of the wall planes (x/y grids)
SPACING=0.4                   # target grid spacing; adjusted so the grid is periodic in x/y
WALL_TYPE=Wa                  # atom type / atom name of the wall atoms
WALL_MOLECULE=WM              # molecule name of the walls (WM.itp)
WALL_MASS=10.0                # amu
WALL_SIGMA=0.4                # nm   LJ sigma of the wall atom type (repulsive walls: small epsilon)
WALL_EPSILON=0.01             # kJ/mol
WALL_K=1000000                # kJ/mol/nm^2, position restraint force constant of the wall atoms

# --- output -------------------------------------------------------------------------------
NAME=wall_system              # output/<NAME>.gro, .top and the itps
