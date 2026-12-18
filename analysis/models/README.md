# Model-batch analysis scripts

Each script has knobs at the top (`RUN_DIR`, filters, plot flags). Edit those, then run from the repo root. Outputs go under `logs/<script_name>/<batch_run_id>/`. Shared whole/partial NAV scores live in `logs/score_cache/<batch_run_id>/` and are reused across the scoring scripts; ignore that cache with `OVERWRITE_SCORES=1`. Shared delayed-drug trajectories live in `logs/traj_cache/<batch_run_id>/`; ignore that cache with `OVERWRITE_TRAJ=1`.

## Agreement and subset scores

**`agreement_consensus.py`**  
Reads every exported `*_score.csv` under each `seed_*/` and reports consensus agreement by observed node, cell line, and intervened node (median, spread, strips, heatmaps).

**`score_cell_line_vs_whole.py`**  
Scores **base + starts + every seed model** on the full experiment set and again on each cell line (cross-line comparatives dropped, provenance weights rebuilt). Start may match base. Scatter: one panel per cell line, all models shown, with base / start / seed markers and the two-score Pareto front ringed. Reads and writes `logs/score_cache/<batch_run_id>/`.

## Edge strength (CANA)

**`edge_effectiveness.py`**  
CANA activity / edge-effectiveness metrics on every exported `.bnet` under each `seed_*/`. Consensus tables, heatmaps, and metric-pair scatters across models. Needs `pip install 'boolmore[cana]'`.

**`pareto_edge_effectiveness.py`**  
Sibling of `edge_effectiveness.py`. Re-scores every exported seed model on whole data and **each** cell line (same partial scoring as `score_cell_line_vs_whole.py`), takes each line's global two-score Pareto front, and plots edge effectiveness vs specificity (`cell_line% − whole%`) on that front. Outputs go under `logs/pareto_edge_effectiveness/<batch_run_id>/<cell_line>/`. Reads and writes `logs/score_cache/<batch_run_id>/`.

## Dynamics / NAV

**`drug_trajectories.py`**  
Per cell line: LDOI-score all models on that cell line's partial experiment set, keep the LDOI top-N, and plot delayed-drug trajectories (`PLOT_DRUG` clamped to 1 at `PHASE_STEPS`). Outputs go under `logs/drug_trajectories/<batch_run_id>/<drug>/`, with CSVs/plots under each `<cell_line>/`. Partial scores are cached in `logs/score_cache/<batch_run_id>/`. Trajectories are cached in `logs/traj_cache/<batch_run_id>/` and reused unless `OVERWRITE_TRAJ=1`.

**`combo_synergy.py`**  
Per cell line: take the model with the best cached partial score, then simulate delayed full-media trajectories for untreated, 18 single drugs, and all 153 pairs. For each pair, score the untreated / A / B / A+B quadruple against training Apoptosis and Proliferation rows (coverage out of 10 pooled slots; last 50 steps as NAV). Plot pairs where the model is synergistic (A+B proliferation at least `SYNERGY_THRESHOLD` below both singles, or A+B apoptosis at least `SYNERGY_THRESHOLD` above both singles; default 0.1). Outputs go under `logs/combo_synergy/<batch_run_id>/`. Smoke with `CELL_LINE_FILTER` and `PAIR_FILTER`. Trajectories are cached in `logs/traj_cache/<batch_run_id>/` with a `_full_` tag.
