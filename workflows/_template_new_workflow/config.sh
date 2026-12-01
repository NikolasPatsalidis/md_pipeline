# Settings of <workflow_name>. Edit THIS COPY in your run folder
# (local_runs/<workflow_name>/<run>/), never the one in workflows/.
# Paths are relative to the run folder. Every setting lives here; nothing is hard-coded
# in run.sh or python/.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)
GMX=gmx                       # only for GROMACS workflows

# --- input (test data is downloaded to data/ by get_test_data.sh) ----------------
GRO=data/<system>.gro
ITPS="data/<molecule>.itp"
TRR=data/<traj>.trr

# --- settings of the analysis / simulation ----------------------------------------
<SETTING>=<value>             # <unit, meaning>
