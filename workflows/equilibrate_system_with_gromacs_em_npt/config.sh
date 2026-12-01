# Settings of equilibrate_system_with_gromacs_em_npt. Edit THIS COPY in your run folder
# (local_runs/equilibrate_system_with_gromacs_em_npt/<run>/). Every step script sources it.
# Defaults: the alumina / ionic-liquid system of merge_ionic_liquid_on_alumina_slab, 413 K.

# --- software ----------------------------------------------------------------
GMX=gmx                       # gmx, gmx_mpi, ...
MDRUN_FLAGS=""                # extra mdrun flags, e.g. "-ntomp 8 -nb gpu"
MAXWARN=0                     # grompp -maxwarn

# --- input (in <run>/data/; the test data downloads there) --------------------------
GRO=data/ALU-IL.gro           # start configuration (e.g. output of merge_ionic_liquid_on_alumina_slab)
TOP=data/ALU-IL.top           # topology; its #include itps must be next to it in data/
DEFINE=""                     # mdp define, e.g. "-DPOSRES" to switch on position restraints

# --- MD common ---------------------------------------------------------------------
DT=0.001                      # ps
NSTXOUT=10000                 # trr positions every n steps
NSTLOG=10000
NSTENERGY=10000
RC=1.0                        # nm, Coulomb and van der Waals cut-off
PERIODIC_MOLECULES=yes        # yes for crystals bonded across the box (alumina slab)
CONSTRAINTS=none              # none, h-bonds, ...
TEMP=413                      # K, all steps
BAROSTAT=C-rescale            # C-rescale (GROMACS >= 2021), Berendsen (tutorial), Parrinello-Rahman (production)
TAU_P=10                      # ps

# --- 01 energy minimisation --------------------------------------------------------------
EM_NSTEPS=10000

# --- 02 pressing along z (x/y box fixed): pushes the liquid onto the surface ---------------
PRESS_NS=1                    # ns
PRESS_Z=1000                  # bar along z
COMPRESSIBILITY=2.5e-5        # 1/bar along z (z only; x/y are not coupled)

# --- 03 NPT ------------------------------------------------------------------------------------
NPT_NS=10                     # ns; -1 runs until stopped (continue with the same script)
NPT_COUPLING=semiisotropic    # semiisotropic: xy and z separately (slabs); isotropic for bulk
NPT_PRESS=1                   # bar
