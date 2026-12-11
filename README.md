# Optimal transport hybrid model for B → Xᵤℓν

This repository accompanies the paper

> *Mapping quark-level kinematics to hadrons in a new hybrid model of semileptonic B meson decays*
> P. Horak, R. Kowalewski, T. Martinov (2025)

and provides an implementation of the optimal transport (OT) hybrid method for constructing simulation models of inclusive semileptonic B → Xᵤℓν decays.

## Background

Precision measurements of |V_ub| from inclusive B → Xᵤℓν decays rely on combining two types of simulation: an inclusive prediction from the Heavy Quark Expansion (HQE), and separate exclusive simulations of the low-mass resonances (π, ρ, ω, ...) whose branching fractions have been measured independently. Merging them into a single "hybrid" model has traditionally been done bin-by-bin, which introduces discontinuities in kinematic spectra and can produce negative weights.

The OT hybrid replaces the bin-by-bin subtraction with an optimal transport problem in the 2D light-cone variable space (P+, P-). Rather than adjusting each bin independently, it finds a global redistribution of probability mass from the inclusive prediction to the resonant component that minimizes the aggregate displacement in phase space. The result is smooth kinematic distributions with better preservation of HQE spectral moments.

## Installation

```bash
pip install -r requirements.txt
```

The main dependency for the OT solver is [POT](https://pythonot.github.io/) (Python Optimal Transport).

## Quick start

1. Edit `config.yaml` — set `mode`, the paths to your generator-level $X_u\ell\nu$ files for that B charge, and the output file name, and adjust the branching fractions if needed.
2. Run the script:
   ```bash
   python3 compute_weights.py --config config.yaml
   ```
3. This produces `hybrid_weights.csv` — a table of OT hybrid weights indexed by (P+, P-) bin edges. Pass `--plot` to also generate kinematic distribution and moment comparison plots. 
- The script prints a `WARNING` for config values that fall back to defaults and for inputs that do not match `mode`.
4. Repeat steps 1–3 with the other `mode`, inputs and output name to get the table for the other B charge.

See `example_notebook.ipynb` for a step-by-step walkthrough.

## Reproducing the paper results

The simulation samples used in the paper are archived on Zenodo:

> **Simulation samples for "Mapping quark-level kinematics to hadrons in a new hybrid model of semileptonic B meson decays"**
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19055004.svg)](https://doi.org/10.5281/zenodo.19055004)

The EvtGen decay files used to generate all samples in the paper (B⁺ and B⁰, DFN and BLNP) are included in the Zenodo record alongside the simulation samples.

Download the parquet files, set the paths in `config.yaml`:

```yaml
input:
  inclusive: /path/to/BplusToXuenu_central.pq
  resonant:  /path/to/BplusToExclenu.pq
```

then either run the script:

```bash
python3 compute_weights.py --config config.yaml --plot
```

or open `example_notebook.ipynb`, set `PATH_INCLUSIVE` and `PATH_RESONANT` in the configuration cell, and run all cells in order. The moments differ slightly from the published ones because of the normalisation fix described under [Changes](#changes).

## Input format

The script expects two pure generator-level $B\to X_u\ell\nu$ simulation samples (no reconstruction, no selection) of the B charge set by `mode` — an inclusive HQE sample and a combined resonant sample — in ROOT or parquet format. The following columns must be present (names are configurable in `config.yaml`):

| Column | Description |
|--------|-------------|
| `genPplus` | P+ = E_X - \|p_X\| in the B rest frame [GeV] |
| `genPminus` | P- = E_X + \|p_X\| in the B rest frame [GeV] |
| `X_gen_PDG` | PDG code of the hadronic system |
| `input_weight` | Optional per-event weight (e.g. form-factor corrections). Column name is configurable; omit entirely if not needed. |
| `genMx` | Hadronic system invariant mass [GeV] |
| `genq2` | Lepton-neutrino invariant mass squared [GeV²] |
| `gen_lep_E_B` | Lepton energy in B rest frame [GeV] |
| `genCosThetaL` | Lepton helicity angle cos θ_ℓ |

## Output

The primary output is `hybrid_weights.csv` — a weight table with one row per (P+, P-) bin:

| Column | Description |
|--------|-------------|
| `pplus_low` | Lower edge of the P+ bin [GeV] |
| `pplus_high` | Upper edge of the P+ bin [GeV] |
| `pminus_low` | Lower edge of the P- bin [GeV] |
| `pminus_high` | Upper edge of the P- bin [GeV] |
| `ot_hybrid_weight` | Fraction of inclusive events in this bin that remain after resonances are placed |

To apply the weights to your reconstructed analysis samples, find each event's generated (P+, P-) bin and multiply its existing weight by `ot_hybrid_weight`. Values close to 1 mean the bin is unaffected by resonances; values close to 0 mean it is fully covered. The resonant events keep their own weights unchanged.

A table is only valid for the samples and event weights it was derived with. For other model parameters or a reweighted Xᵤℓν simulation, derive your own table (regenerated samples, form-factor weights as input_weight, branching fractions in the config). For systematics, vary one source at a time (inclusive model parameters, resonant form-factor eigenvariations, branching fractions) and add the shifts in quadrature.

## Config reference

Key parameters in `config.yaml`:

| Parameter | Description |
|-----------|-------------|
| `mode` | `charged` (B+) or `neutral` (B0) |
| `input.signal_filter_col` | Optional: keep only events with this column `> 0`. Leave empty for pure signal samples. |
| `optimal_transport.bin_width` | Grid spacing in (P+, P-) [GeV]. 0.08 GeV is the default. |
| `optimal_transport.window` | Spatial window limiting transport connections. `null` = no restriction. |
| `optimal_transport.lambda_reg` | Entropy regularization (0 = exact EMD, recommended). |
| `branching_fractions` | PDG code → absolute branching fraction for each exclusive mode. |
| `inclusive_branching_fraction` | B(B → Xᵤℓν) for the full phase space, resonances included, per mode (`charged`, `neutral`). The resonances take the share Σ B(exclusive) / B(B → Xᵤℓν) of the inclusive sample. |
| `conventional_hybrid.binning` | Bin edges for the bin-by-bin method (for comparison). |

## Using the library directly

The `hybrid` package can also be imported in your own scripts or notebooks:

```python
from hybrid import (
    build_phase_space_grid,
    solve_ot,
    extract_reweights,
    apply_ot_weights,
    compute_normalization,
)

# Build 2D histograms
Pinc, Pres = build_phase_space_grid(df_incl, df_excl, bin_width=0.08,
                                     pminus_range=(0, 5.31), pplus_range=(0, 3.01))

# Solve the transport problem
G, src_coords, src_shape = solve_ot(Pinc, Pres, bin_width=0.08, verbose=True)

# Extract per-bin reweights and apply to events
reweight_map = extract_reweights(G, src_coords, src_shape, Pinc)
df_incl["ot_hybrid_weight"] = apply_ot_weights(df_incl, reweight_map, bin_width=0.08)
```

## Changes

- **December 2026:** the resonances are normalised to their share of the full inclusive rate, Σ B(exclusive) / B(B → Xᵤℓν). Before, the code used Σ B(exclusive) / (Σ B(exclusive) + B(B → Xᵤℓν)), which is only correct if `inclusive_branching_fraction` is the non-resonant remainder. All filled (P+, P-) bins now enter the transport (before, bins with less than 1 in units of the event weights were left out, which mattered for small samples). The weight tables are regenerated, and moments differ slightly from the paper. The version used for the paper is tagged [`paper-v1`](../../tree/paper-v1). Input checks, warnings and plots contributed by Tia Crane.

## Citation

If you use this code in your work, please cite:

```
@article{horak2025hybrid,
  title   = {Mapping quark-level kinematics to hadrons in a new hybrid model
             of semileptonic $B$ meson decays},
  author  = {Horak, Philipp and Kowalewski, Robert and Martinov, Tommy},
  year    = {2025},
}
```
