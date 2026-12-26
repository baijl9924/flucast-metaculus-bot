# flucast-metaculus-bot

Calibrated probabilistic epidemiological forecasting engine and reusable Metaculus API harness for the [Flucasting Tournament 2026/27](https://www.metaculus.com/tournament/flucasting-2026/), with pluggable support for `minibench` and Spring 2027 FutureEval.

Core runtime depends only on Python 3.10+ standard library and `numpy` (no `scipy`, `pandas`, or `requests` required).

## Live data sources

- `cdcepi/FluSight-forecast-hub` `target-hospital-admissions.csv` (53 US jurisdictions, updated weekly through 2026-12-19) and leading `target-ed-visits-prop.csv`
- CDC NHSN Weekly Hospital Respiratory Data (`https://data.cdc.gov/resource/ua7e-t2fy.json`, field `totalconfflunewadmper100k`, plus hospital reporting completeness `totalconfflunewadmperchosprep` for lag adjustment)
- CDC FluView weekly surveillance reports (`https://www.cdc.gov/fluview/surveillance/`) for cumulative public health lab A(H1N1)pdm09 vs H3N2 counts and preliminary severity assessments
- CMU Delphi Epidata FluView API (`https://api.delphi.cmu.edu/epidata/fluview/`) for national ILINet `wILI`

## Model architecture

For weekly influenza hospital admission rates, season peak height, and season peak week, `src/flucast/models/ensemble.py` simulates 4,000 jointly coherent trajectories through May using strictly prior completed seasons (`season < current_season`, zero lookahead):

1. Kernel-weighted seasonal trajectory analogues across all 53 jurisdictions (weighted by log-growth slope, log-level, epiweek offset, and a 3x same-jurisdiction match bonus).
2. Log-scale damped-trend AR(1) state-space model with heavy-tailed Student-t (`df=7`) innovations, empirical seasonal mean-drift reversion, epidemic saturation damping, reporting-completeness uncertainty adjustment, optional leading ED-visit slope blending, and a calibrated late-season second-wave hazard.
3. Hierarchical national-state shrinkage (default 0.30 toward the US growth slope) for state targets such as Virginia.

For non-hospitalization questions in Flucasting 2026/27, `src/flucast/models/subquestions.py` adds:

- Beta-Binomial posterior plus late-season H3N2 replacement mixture for A(H1N1)pdm09 share of Influenza A (`post 44977`, `QID 45130`).
- Ordered peak-rate threshold model anchored to live FluView preliminary severity and ILINet `wILI` for CDC In-Season Severity (`post 44967`, `QID 45113`).
- Subtype-conditioned historical CDC VE Student-t distribution with antigenic drift adjustment (`post 46546`, `QID 46810`).
- Damped AR(1) trend over official CDC FluVaxView seasonal coverage history for pediatric and adult cohorts (`post 46545`, `QIDs 46808, 46809`).

`src/flucast/cdf.py` standardizes and validates all continuous CDF payloads against the exact rules from `Metaculus/forecasting-tools` (201 points for numeric/date, `inbound_outcome_count + 1` points for discrete, open/closed tail bounds, `5e-05` minimum step size, max single-bin PMF cap, and optional log-scaling `zero_point`).

## Expanding-window backtest (zero lookahead)

Evaluated across 1,656 forecast-horizon pairs (seasons `2023-2024`, `2024-2025`, `2025-2026`; locations `US`, `51` VA, `06` CA, `12` FL, `36` NY, `48` TX; horizons 1 to 4 weeks; origins EW44 through EW14):

| Model | CRPS | WIS | Log Score | Cov 50% | Cov 80% | Cov 90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble | 1.0001 | 0.8955 | -1.5314 | 57.5% | 89.5% | 96.9% |
| persistence | 1.5483 | 1.4100 | -2.4682 | 22.4% | 45.5% | 59.0% |
| seasonal | 2.2327 | 2.0703 | -3.6578 | 25.8% | 40.2% | 48.2% |

Paired bootstrap (2,000 resamples):

- vs persistence: CRPS diff `-0.5482` (95% CI `[-0.6077, -0.4899]`, `p=0.0000`), WIS diff `-0.5145` (95% CI `[-0.5712, -0.4591]`, `p=0.0000`), log score gain `+0.9368`.
- vs seasonal: CRPS diff `-1.2325` (95% CI `[-1.3362, -1.1313]`, `p=0.0000`), WIS diff `-1.1748` (95% CI `[-1.2730, -1.0778]`, `p=0.0000`), log score gain `+2.1264`.
- Peak rate calibration (306 pre-late origins): CRPS `2.2377`, Cov80 `91.8%`, Cov90 `98.0%`.

Reproduce offline using the bundled real FluSight snapshot:

```bash
python3 -m flucast backtest --flusight-csv tests/fixtures/flusight_target.csv --samples 1200
```

## Quickstart

```bash
python3 -m pip install -e ".[dev]"
pytest -v

# Fetch live Metaculus + CDC data and save forecasts_latest.json / forecasts_latest.md
python3 -m flucast dry-run

# Submit forecasts plus private rationale comments
METACULUS_TOKEN=your_token python3 -m flucast submit

# List open questions in another tournament (MiniBench, FutureEval)
python3 -m flucast list-questions --tournament minibench
```

See [ACTIVATION_GUIDE.md](ACTIVATION_GUIDE.md) for 60-second setup instructions, GitHub Actions scheduling, and the `exclude_and_show` bot leaderboard note for `flucasting-2026`.

## License

MIT
