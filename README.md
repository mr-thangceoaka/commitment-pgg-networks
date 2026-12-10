# Code and data: Rewarding promises can undermine cooperation

Simulation code, network generation, random seeds and figure data for the paper
"Rewarding promises can undermine cooperation" (Nguyen, Perc, Nguyen-Ngoc and Han, submitted to PNAS Nexus).

Archived version: https://doi.org/10.5281/zenodo.25059808

## Requirements
Python 3.12, numpy 2.5, scipy 1.18, matplotlib 3.11, numba 0.68, networkx 3.7.

## Contents
- `sim_lattice_fast.py`, `sim_lattice_rc.py`: public goods game with prior commitment on the square lattice (Monte Carlo, pairwise imitation with noise K).
- `sim_graph_fast.py`, `sim_graph_ext.py`: the same game on scale-free, random regular and rewired networks; network generation and seeds are set inside the run scripts.
- `wellmixed_split.py`, `wm_fast.py`, `wm_sim.py`: well-mixed population with rare mutations and without mutation.
- Run scripts: `lattice_budget_dense.py`, `sf_runs_dense.py`, `lattice_checks.py`, `lifetime_size.py`, `cycle_controls.py`, `ctrl_runs.py`, `ctrl_interfaces.py`, `ctrl_wm_mut.py`, `checks_runs.py`, `wm_beta50.py` and others. Each writes an `.npz` file to `data/`.
- Figures: `p2_model_figure.py` draws main text Figure 1 and `main5.py` Figures 2 to 5; `make_figures.py`, `p2_figures.py` and `ctrl_analyze.py` draw the SI figures; `best_alpha.py` gives SI Table S3.
- `data/`: the simulation output used for every figure and table.
- `results/`: text summaries of the runs.

## Reproducing a figure
Run the figure scripts from this folder, for example `python main5.py f3` for Figure 3. They read the files in `data/` and write the figures to `figures/`.

## License
Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
