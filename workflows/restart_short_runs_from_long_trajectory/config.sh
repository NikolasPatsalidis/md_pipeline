# Settings of restart_short_runs_from_long_trajectory. Edit THIS COPY in your run folder
# (local_runs/restart_short_runs_from_long_trajectory/<run>/). Every step script sources it.

# --- software ----------------------------------------------------------------
GMX=gmx
MDRUN_FLAGS=""                # extra mdrun flags, e.g. "-ntomp 8 -nb gpu"
MAXWARN=1                     # grompp -maxwarn (tutorial: 1)
SUBMIT="sbatch"               # how 02_submit.sh starts each short run: "sbatch" or "bash" (one after the other)

# --- input: the long run (in <run>/data/) --------------------------------------------
TPR=data/tp.tpr               # run input of the long run (for gmx trjconv)
TRR=data/traj.trr             # its trajectory
TOP=data/full.top             # topology; its #include itps must be next to it in data/

# --- which frames: one short run per time (ns) ------------------------------------------
START_NS=0
STRIDE_NS=75
END_NS=625                    # sh0, sh75, ..., sh600
SKIP_FIRST=yes                # yes: do not run sh<START_NS> (the long run itself covers it, as in the tutorial)

# --- short runs ------------------------------------------------------------------------------
SHORT_NS=1                    # ns per short run
DT=0.001                      # ps
NSTXOUT=1000                  # trr positions every n steps (much denser than the long run)
NSTLOG=10000
NSTENERGY=10000
RC=1.0
PERIODIC_MOLECULES=yes
CONSTRAINTS=none
DEFINE=""
TEMP=413                      # K
GEN_VEL=no                    # no: keep the velocities of the frame (needs velocities in the trr); yes: new ones
BAROSTAT=C-rescale
TAU_P=10
NPT_COUPLING=semiisotropic    # semiisotropic or isotropic
NPT_PRESS=1
COMPRESSIBILITY=2.5e-5
