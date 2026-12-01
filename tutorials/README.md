# Tutorials

Three Jupyter notebooks that teach `md_pipeline` step by step. Each section also exists as a
ready-to-run workflow in [`../workflows/`](../workflows/README.md) (table below).

| notebook | what you learn |
|---|---|
| [Tutorial-0_Reading_Gromacs_and_Playing_with_Attributes.ipynb](Tutorial-0_Reading_Gromacs_and_Playing_with_Attributes.ipynb) | read GROMACS systems and trajectories (`Analysis`, `Analysis_Confined`); topology, force-field and frame attributes |
| [Tutorial-1_Building_New_Systems_From_Existing_Ones.ipynb](Tutorial-1_Building_New_Systems_From_Existing_Ones.ipynb) | merge, replicate and filter systems; droplets, pores, nanoshapes, walls; write GROMACS files |
| [Tutorial-2_Making_Analysis_of_MD_Trajectories.ipynb](Tutorial-2_Making_Analysis_of_MD_Trajectories.ipynb) | segmental/chain dynamics, filters, kinetics, `supraClass`, multiple trajectories, `make_analysis_tool.py` |

## Start (never run the notebooks inside `tutorials/`)

From the repository root:
```bash
pip install -e .                                # once: md_pipeline importable
bash tutorials/start_tutorials.sh my_tutorials  # copy to local_runs/tutorials/my_tutorials + data
cd local_runs/tutorials/my_tutorials
jupyter lab                                     # or open the folder in VS Code
```
`start_tutorials.sh` copies the notebooks and figures to `local_runs/tutorials/<name>/`
(ignored by git) and runs `get_tutorial_data.sh` there, which downloads the data from the link
in `data_url.txt`. Until the link is set, copy the `system0` … `system5` folders into the run
folder by hand. Everything the notebooks write (`builded_tut_1/`, pickles, nanoshape folders)
stays in the run folder.

## Data (shared drive, not in git)

| folder | system | used in |
|---|---|---|
| `system0` | bulk cis-1,4 polybutadiene, 200 × 30-mers, united atom; `twh.trr` (whole), `tnj.trr` (no-jump), 1 µs | T0, T2 |
| `system1` | the same polymer on an alumina slab; `twh.trr`, `tnj.trr` | T0, T2 |
| `system2` | alumina slab (`ALU.gro/.itp/.top`) | T1 |
| `system3` | ionic liquid [bmim][Tf2N] (`IL.gro`, `bmim+.itp`, `tf2N-.itp`, `IL.top`) | T1 |
| `system4` | bulk alumina (`ALUbulk.gro/.itp`, `ALU.top`) | T1 |
| `system5` | CO₂/N₂ gas, PVDF, ionic liquid, walls; `tnj.trr` and short replicas `tnj0/75/150/225.trr` | T2 |

## Notebooks ↔ workflows

| tutorial section | workflow |
|---|---|
| T0 0.1–0.3 | `read_gromacs_system_and_inspect_attributes` |
| T0 0.4 | `read_confined_polymer_on_alumina_system` |
| T1 1.1 | `merge_ionic_liquid_on_alumina_slab` |
| T1 1.3–1.4.1 | `replicate_and_carve_ionic_liquid_droplet` |
| T1 1.4.2 | `cut_cylindrical_pore_from_bulk_alumina` |
| T1 1.5 | `make_nanoshapes_with_nanoshape_tool` |
| T1 1.6 | `add_position_restrained_walls_to_liquid` |
| T1 equilibration protocol | `equilibrate_system_with_gromacs_em_npt` |
| T2 1.1–1.2 (bulk) | `compute_segmental_dynamics_of_bulk_polymer` |
| T2 1.2–1.3 (confined) | `compute_filtered_dynamics_of_confined_polymer` |
| T2 2.1–2.2 | `compute_properties_with_supraclass` |
| T2 3 | `analyze_trajectory_with_make_analysis_tool` |
| helper scripts (short runs) | `restart_short_runs_from_long_trajectory` |

The notebooks call the command-line tools as `../../../tools/...`, i.e. relative to
`local_runs/tutorials/<name>/`. In Tutorial-1 §1.4.1 the droplet selection also removes the
alumina slab (it applies the distance criterion to all atoms); the workflow
`replicate_and_carve_ionic_liquid_droplet` keeps the slab.
