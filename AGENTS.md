# AGENTS.md

Scope: `n21_strategy_suite` compares N=21 phase-estimation strategies and saves
their `MSE(phi)`, `BMSE`, and `sqrt(BMSE) / delta_phi` data.

## Main Files

- `common.py`: shared numeric code for GHZ, feedback tree, online feedback, CSS,
  OQI, BMSE scans, optimization, and `.npz` saving.
- `strategy_*.py`: one script per strategy. Scripts call `common.py`, generate one
  `.npz` file, and print key results.
- `plot_from_data.py`: reads saved `.npz` files and draws comparison figures.
- `data/`: generated outputs. Treat existing changes here as user data unless
  asked to regenerate or restore them.

## Do Not Break

- Keep the shared `.npz` schema compatible:
  `strategy_id`, `strategy_label`, `measurement_sizes`,
  `control_phases_initial`, `control_phases_opt`, `delta_phi_target`,
  `phi_plot`, `mse_phi`, `bmse`, `delta_phi_scan`, `bmse_scan`,
  `bmse_ratio_scan`.
- Feedback tree files may also store:
  `tree_control_phases_initial`, `tree_control_phases_opt`,
  `tree_level_offsets`.
- Do not change the BMSE/MSE definitions in `compute_scheme`,
  `compute_tree_scheme`, `compute_css_scheme`, or `compute_oqi_scheme` unless
  explicitly requested.
- Keep online feedback separate from fixed adaptive, tree, CSS, and OQI logic.

## Current Conventions

- Online feedback uses direct GHZ schedule `4,4,4,2,2,2,1,1,1`.
- Online `control_phases_opt` comes from one representative simulated trajectory;
  it is not a globally optimized fixed phase vector.
- `compute_feedback_average_bmse` estimates one prior width.
- `compute_feedback_trajectory_bmse_scan` scans many prior widths and supports
  `n_jobs` for parallel scan points.
- `plot_from_data.py` should not rewrite Excel output unless `EXPORT_EXCEL=True`.

## Editing Rules

- Prefer changes in `common.py` over duplicated logic in scripts.
- Keep comments and docstrings short, ASCII, and directly useful.
- Preserve user data files unless regeneration is explicitly requested.
- Avoid broad refactors while changing numerical code.
- If adding fields to saved data, keep old fields unchanged.

## Minimum Checks

- After changing shared code, run:
  `python -m py_compile common.py`
- After changing scripts, run py_compile on affected scripts.
- For online sampling changes, check that scan arrays contain no NaN/Inf and that
  representative `control_phases_opt` length matches `measurement_sizes`.
