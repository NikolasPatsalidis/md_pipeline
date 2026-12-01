# Settings of analyze_trajectory_with_make_analysis_tool. Edit THIS COPY in your run folder
# (local_runs/analyze_trajectory_with_make_analysis_tool/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder (start_run.sh fills it); the tool is $MDP_ROOT/tools/make_analysis_tool.py
MAX_FRAMES=                   # read at most this many frames per trajectory (empty: all)

# --- system (test data: CO2/N2 gas | PVDF | ionic liquid membrane) ------------------------------
GRO=data/confout.gro
ITPS="data/CO2.itp data/N2.itp data/bmim+.itp data/tf2N-.itp data/PVDF.itp data/WM.itp"
ANALYSES="msd density"        # which of the two analyses below to run

# --- analysis "msd": in-plane (xy) MSD of CO2 per z layer --------------------------------------
# trajectories: space = parts joined in time, "+" = replicas averaged ("a+b c" -> [{a, b}, c])
MSD_TRAJ="data/tnj0.trr+data/tnj75.trr+data/tnj150.trr+data/tnj225.trr data/tnj.trr"
MSD_PROPERTY=segmental_msd
MSD_ARGS='("CO2",)'                                               # python tuple: property arguments
MSD_KWARGS='dict(direction=[1, 1, 0], filters=dict(z=[(0, 22), (22.5, 23.5), (23.5, 28.0), (28, 1e3)]))'
MSD_RESULT=CO2                # output/CO2-segmental_msd.pickle

# --- analysis "density": mass density profile along z, per molecule type ------------------------
DENS_TRAJ="data/tnj.trr"
DENS_PROPERTY=density_profile
DENS_ARGS='(0.03, 40)'                                            # bin width, max distance (nm)
DENS_KWARGS='dict(option="bymol")'                                # one profile per molecule type
DENS_TOOL_ARGS="-ct zdir -polymer PVDF -particle PVDF"            # confined backend, distance along z
DENS_RESULT=N2                # output/N2-density_profile.pickle
