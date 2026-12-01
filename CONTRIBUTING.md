# Contributing

Everyone in the team can add workflows and improve the library. All changes go through a
branch and a pull request (PR); nobody commits to `main` directly.

## One-time setup

```bash
git clone https://github.com/NikolasPatsalidis/md_pipeline.git
cd md_pipeline
pip install -e ".[test]"       # md_pipeline importable everywhere, plus pytest
```

## Add a workflow

1. **Branch** from an up-to-date `main`:
   ```bash
   git switch main && git pull
   git switch -c wf/<workflow_name>
   ```
2. **Copy the template** and choose the name (lowercase, `_`-separated, at most 7 words,
   starting with a verb, self-explanatory):
   ```bash
   cp -r workflows/_template_new_workflow workflows/<workflow_name>
   ```
3. **Fill it in:**
   - `config.sh`: every setting (paths relative to the run folder, units in comments);
   - `run.sh` (or `steps/NN_<stage>.sh` for long GROMACS stages, one per scheduler job) and
     `python/` helpers;
   - `README.md`: all 7 sections of the template.
4. **Test data:** zip the small input files a test run needs (`zip -r <workflow_name>.zip
   <files>`; shorten trajectories, e.g. `gmx trjconv -e`), upload it to the shared drive and
   put the direct download link in `data_url.txt`. Never commit the data itself.
5. **Test it like a user would**, in `local_runs/`:
   ```bash
   bash workflows/start_run.sh <workflow_name> test
   cd local_runs/<workflow_name>/test && bash run.sh
   ```
   Fix scripts in `workflows/<workflow_name>/` (not in the run copy), then refresh the run with
   `bash workflows/start_run.sh <workflow_name> test --update`.
6. **Register it:** add one line to the table in `workflows/README.md`.
7. **Commit and open a PR:**
   ```bash
   git status                      # only files of your workflow; no data
   git add workflows/<workflow_name> workflows/README.md
   git commit -m "Add workflow <workflow_name>"
   git push -u origin wf/<workflow_name>
   ```
   Then open the pull request on GitHub; it is merged after review.

## PR checklist

- [ ] Name rule (lowercase, `_`, ≤ 7 words, verb first).
- [ ] README with the 7 template sections; the run commands in it work as written.
- [ ] All settings in `config.sh`; no absolute paths, user names or cluster paths in scripts.
- [ ] `##SBATCH` lines commented (each user fills in their cluster).
- [ ] No data files (`git status` shows only scripts, templates, docs).
- [ ] No confidential material: unpublished parameters, client or company names
      (this repository is public).
- [ ] Tested from a clean `start_run.sh` copy; the workflow is listed in `workflows/README.md`.

## Change the library (`md_pipeline/`)

- Branch `fix/<topic>` or `feat/<topic>`, keep changes small and focused.
- Run `python -m pytest` before the PR; add a test for what you fix or add.
- Do not rename public names (`mdp.Analysis`, `mdp.ass.make_dir`, ...): scripts and
  workflows of other people use them.

## Where things go

| what | where | in git |
|---|---|---|
| reusable workflow | `workflows/<name>/` | yes |
| library code | `md_pipeline/` | yes |
| command-line tool | `tools/` | yes |
| your runs | `local_runs/` | no |
| your own scripts, data, notes | `local_files/` | no |
