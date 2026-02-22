# SSN Core

Stabilised Supralinear Network (SSN) model with 4 neural populations (PYR, PV, SOM, VIP).
Simulates size-tuning curves and surround suppression under interneuron-specific perturbations.

## Quick-start

```bash
uv sync                    # install core deps
uv sync --extra explorer   # + Streamlit explorer (optional)
```

## Cheat sheet

### Single runs

```bash
ssn-core                                  # defaults (baseline + suppression, W&B on)
ssn-core logger=none                      # no logging
ssn-core save_figures=true                # also write PNGs
ssn-core seed=42                          # reproducible
ssn-core experiment=baseline              # use a named experiment config
ssn-core model.pop.S.k=0.01 model.pop.V.k=0.3   # override specific params
```

Output lands in `logs/ssn/runs/<date>/<time>/`.

### Sweeps (multirun)

```bash
# Optuna sweep over SOM/VIP gain (20 trials, maximise SI_active)
ssn-core -m hparams_search=optuna

# Manual grid sweep
ssn-core -m model.w_PS=1,2,3 model.w_SE=1,2,3,4,5
```

Output lands in `logs/ssn/multiruns/<date>/<time>/<job_num>/`.

### Browse results

```bash
just explore                              # launch Streamlit (empty path, enter in UI)

# or pass a multirun dir directly
uv run streamlit run scripts/explorer.py -- logs/ssn/multiruns/2026-02-22/17-57-44
```

Three views: **Gallery** (thumbnail grid) | **Single Run Overview** (all plots, prev/next) | **Compare Runs** (overlay).

### Useful overrides

| Override | Effect |
|---|---|
| `logger=none` | Disable W&B |
| `logger.offline=true` | W&B offline mode |
| `save_figures=true` | Write PNG plots alongside CSVs |
| `run_baseline=false` | Skip baseline simulation |
| `run_suppression=false` | Skip suppression experiment |
| `seed=42` | Fix random seed |
| `optimized_metric=SI_active` | Return this metric to Optuna |
| `tags=[foo,bar]` | Tag the W&B run |

### Output files per run

| File | Contents |
|---|---|
| `curves_baseline.csv` | Baseline tuning curves (stimulus_size, E, P, S, V) |
| `curves_active.csv` | Active-condition firing rates |
| `curves_SOM_off.csv` | SOM-suppressed firing rates |
| `curves_VIP_off.csv` | VIP-suppressed firing rates |
| `metrics.yaml` | SI_baseline, SI_active, SI_som_off, SI_vip_off |
| `*.png` | Figures (only when `save_figures=true`) |
| `.hydra/` | Resolved config + overrides for this run |

### Key metrics

- **SI** (Suppression Index) on PYR: measures surround suppression strength.
- Compare `SI_active` vs `SI_som_off` / `SI_vip_off` to see which interneuron population mediates suppression.

### Project layout

```
configs/
  config.yaml             # main config (composes the groups below)
  model/default.yaml      # all model parameters
  logger/{wandb,none}.yaml
  experiment/baseline.yaml
  hparams_search/optuna.yaml
  hydra/default.yaml      # output dir patterns
src/ssn_core/
  run.py                  # CLI entry point (@hydra.main)
  model.py                # SSN simulation + SI computation
  plotting.py             # matplotlib figures
  config.py               # Config / PopParams dataclasses
  types.py                # SimResult, Conn
scripts/
  explorer.py             # Streamlit multi-run explorer
logs/                     # all outputs (gitignored)
```

### Typical research workflow

1. **Explore a hypothesis** -- override one or two parameters in a single run:
   ```bash
   ssn-core model.w_SE=3 save_figures=true logger=none
   ```
2. **Sweep** -- vary the parameter systematically:
   ```bash
   ssn-core -m model.w_SE=1,2,3,4,5 model.w_PS=1,2,3 logger=none
   ```
3. **Browse** -- open the multirun in the explorer:
   ```bash
   uv run streamlit run scripts/explorer.py -- logs/ssn/multiruns/<date>/<time>
   ```
   Use the Gallery to scan all runs, click into Single Run Overview for detail.
4. **Optimise** -- let Optuna find the best parameters:
   ```bash
   ssn-core -m hparams_search=optuna
   ```
5. **Record** -- enable W&B for runs you want to keep:
   ```bash
   ssn-core model.pop.S.k=0.01 tags=[final,som_sweep]
   ```
