# MSAE

The motion-state adaptive ensemble (MSAE) forecasts the signed increment in landslide displacement for the next day in millimetres. Adding the increment to the last observed position gives the predicted position. Each forecast includes the reference, the analogue, both gain scores, the weight assigned to the analogue and the individual corrections.

## Forecast from daily records

The reference environment uses Python 3.13.5 on a CPU. Install the pinned dependencies with `python -m pip install -r requirements.txt` and import the module from the repository root. The first call compiles the numerical update routines. The following example uses the two input frames described below.

```python
from msae import forecast

inputs = dict(positions=positions, observations=observations, first_year=2019, start_year=2021)
daily = forecast(**inputs)
latest = daily.groupby("station").tail(1)
print(latest[["station", "origin", "target", "forecast"]])
```

Supply two numeric pandas DataFrames for one slope. Both must use the same complete, strictly increasing daily calendar without time zones. Preserve gaps as `NaN`. Use unique string column names.

* `positions` contains cumulative displacement in mm, one column per station. A forecast requires 29 consecutive positions through the issue day. A missing target leaves the forecast available and its error undefined.
* `observations` contains measurements and trailing summaries on the **measurement date**. For an issue date of 10 June, the default uses environmental measurements through 9 June and displacement observations through 10 June to predict the increment on 11 June. Pass unshifted inputs so the model applies the lag once.
* `first_year` starts the historical forecast library and defaults to two years before `start_year`. Each station needs at least 90 eligible training targets before an annual fit. The fusion and residual histories start in `start_year`.

Use one primary hydrological driver per slope. Column order matters when reproducing fitted trees. The following conventions specify the input preparation used with each driver.

| Driver | Measurement-date inputs in order |
| --- | --- |
| Reservoir stage | Rainfall totals over 1, 3, 7 and 28 days in mm, `level` in m, then stage changes over 1, 7 and 28 days (current minus earlier stage). |
| Groundwater | For each screen, a depth column ending in `_depth_m` followed by its age in days at issue. Carry a reading forward for at most 13 additional measurement days. Age is one on the first eligible issue day and is capped at 15. |
| Snowpack | `swe` in mm, one- and seven-day SWE loss, seven- and 28-day precipitation totals in mm, daily temperature and seven-day mean temperature in °C. Exclude negative precipitation differences and the 1 October accumulation reset. |

The three input families use the same prediction equations. A positive hydrological change denotes reservoir drawdown, a decrease in standardised depth to water, or snowpack depletion. The index uses the preceding 360 days to scale each change and takes its neutral value of 0.5 when unavailable.

## From measurements to a forecast

MSAE estimates how much a historical analogue can improve a hydrologically conditioned reference. Three calculations determine its contribution.

1. **Trajectory matching.** Earlier trajectories supply evidence about which predictors improved on the reference. Their current estimates determine the direction of the adjustment. Its magnitude decreases when the total similarity weight or the effective number of matches is small.
2. **Motion-state adaptation.** The three most recent daily increments are compared with the preceding seven. Memberships in falling, steady and rising motion states determine how much verified evidence from similar states contributes alongside the station record.
3. **Dual-loss weighting.** The lower of the two standardised gain scores under absolute and squared loss sets the analogue weight. If the scores disagree in sign, the initial blend retains the reference. Bounded local adjustments and three reliability-weighted residual terms then yield the issued forecast.

| Operation | Entry points | Main equations | Supplementary equations |
| --- | --- | --- | --- |
| Signed daily increment and forecast composition | [`forecast`](msae/forecast.py), [`fusion`](msae/model.py) | 1, 2 | |
| Motion scales and conditioned reference | [features](msae/features.py), [annual fits](msae/annual.py), [`context`, `motion_terms`](msae/components.py) | 3, 4 | S1–S6, S21 |
| Trajectory similarity and analogue adjustment | [`upstream`](msae/model.py), [`analogue_shift`](msae/components.py) | 5, 6 | S7–S9 |
| State memberships, gain scores and local adjustment | [`local_inputs`](msae/model.py), [`blend_trials`](msae/components.py) | 7–10 | S10–S12 |
| Recursive correction, reliability and adjustment bounds | [`residual`, `fusion`](msae/model.py), [`residual_updates`, `reliability`](msae/components.py), [`adjustment_bound`](msae/selection.py) | 11 | S13–S17, S20, S22–S24 |
| Group contributions, interactions and response curvature | [`reference_dates`, `attribution`, `band_departures`](msae/attribution.py) | 12, 13 | S18, S19, S25 |
| Paired refits and station-averaged errors | [`forecast`](msae/forecast.py), [`station_errors`](msae/selection.py) | 14, 15 | |

The analogue search begins after 15 earlier forecast origins at the same station. A trajectory contributes to the gain history when its outcome is known. The distance bandwidth is 0.48 and the exponential time scale is 730 days. The analogue and local trial weights become active after 14 verified outcomes. The analogue weight lies in [0, 1]. Its effect on the forecast, in mm, is the weight times the difference between the analogue and the reference.

The persistence, reversal and disagreement channels update after each verified outcome. They contribute after 24 outcomes and have half-lives of 210, 130 and 180 days. Calendar decay continues across gaps. Each reported residual term includes the common reliability factor and the 0.20 multiplier. The following identities check the forecast in its original units.

```python
import numpy as np

blend = daily.reference + daily.analogue_weight * (daily.analogue - daily.reference)
correction = daily.persistent_mm + daily.reversal_mm + daily.disagreement_mm
np.testing.assert_allclose(daily.baseline, blend + daily.local_mm, atol=1e-10, rtol=0)
np.testing.assert_allclose(daily.forecast, daily.baseline + correction, atol=1e-10, rtol=0)
```

## Configuration and timing

The fixed configuration (ID 35) uses six motion trials. Pass a target-year schedule to reproduce annual selection. Annual expert fits use seed 5612. `parameters(i)` returns the full-precision half-life, maximum state share, local amplitude, gain threshold, trial step and trial-set code. IDs 0 to 3 are the global and three state-dependent controls. IDs 4 to 63 use the first 60 draws of a scrambled six-dimensional Sobol design of size 64 with seed 5675. Trial-set codes 0, 1 and 2 select the combined, motion and expert sets with 11, 6 and 5 trials, respectively. `adjustment_bound(i)` returns the maximum distance from the initial blend in local scale units.

Annual fitting uses outcomes verified before 1 January of the **issue year**. Annual fusion selection uses outcomes verified before 1 January of the **target year**. A forecast issued on 31 December retains that year's fitted experts and uses the next year's fusion decision. Each candidate maintains its own gain and residual history from the first reporting origin.

For retrospective annual selection, let `sites` map each site name to its `positions`, `observations`, `first_year` and `start_year` arguments. Supply `benchmark_errors` with the keys `site`, `station` and `origin` plus one absolute error column in mm for each of 19 conventional benchmarks. The origin column must contain pandas dates. Include the first reporting year for history.

```python
import pandas as pd
from msae import annual_schedule, forecast

paths = pd.concat(
    [forecast(**args, configuration="all").assign(site=name)
     for name, args in sites.items()],
    ignore_index=True,
)
schedule = annual_schedule(paths, benchmark_errors)
annual = {name: forecast(**args, configuration=schedule) for name, args in sites.items()}
```

The selector first maximises the number of site and metric combinations in which a candidate beats the best conventional benchmark by more than 10⁻⁸ mm. Ties favour the smallest sum of the mean error ratio, half the maximum ratio and 0.2 times the 80th percentile of ratios across four calendar segments per site. The reference for these ratios is configuration 0. A remaining tie favours the smaller ID. The same selected ID applies across sites for a target year. The first target year at each site contributes history and is excluded from annual scoring.

## Interpretation and paired comparisons

* `reference_dates` in [attribution.py](msae/attribution.py) selects four earlier dates at one station. `attribution(values)` takes the mean forecast across the four fixed-history replays for each subset. Supply four subset means for two input groups or sixteen for four. In increasing bit order the groups are local motion and groundwater, or local motion, peer motion, hydrology and weather. The empty subset uses historical inputs and the full subset restores the issued forecast. The caller supplies the subset forecasts, keeping the calendar and fitted histories fixed while recomputing input-dependent quantities.
* The function returns signed contributions in mm, full pair interactions in mm and absolute shares as fractions. The background plus the contributions equals the forecast. Each pair interaction is already divided between its groups. Shares are undefined when all contributions vanish.
* `band_departures(exposure, response)` measures the three interior departures from the line through the two outer band means at each origin. Average by station before calculating the site mean for each band.
* Use `motion_only=True` to mask environmental measurements throughout a separate refit. Use `global_only=True` to set the state share to zero. Set `observation_lag` to 3, 7, 14 or 28 days to compare earlier observation cutoffs. Keep the same configuration or annual schedule across paired runs.
* Match the two runs by site, station and target date. Retain common verified outcomes. Within each site, `station_errors(errors, stations)` computes MAE and RMSE at each station before averaging equally across stations. A positive difference between the comparator error and the full-model error indicates an improvement.

For one site, `daily` and `motion` below contain the complete and motion-only forecasts from the same configuration or schedule. The returned vector reports the reduction in mean absolute error followed by the reduction in root mean squared error, both in mm.

```python
from msae import station_errors

motion = forecast(**inputs, motion_only=True)
keys = ["station", "origin", "target"]
cols = keys + ["observed", "forecast"]
pair = daily[cols].merge(
    motion[cols], on=keys, suffixes=("_full", "_motion"), validate="one_to_one"
).dropna()
np.testing.assert_allclose(pair.observed_full, pair.observed_motion)
errors = pair[["forecast_full", "forecast_motion"]].to_numpy() - pair.observed_full.to_numpy()[:, None]
scores = station_errors(errors, pair.station)
reduction_mm = scores[:, 1] - scores[:, 0]
```

## Contact

Tianlong Wang

[tianlong_wang@zju.edu.cn](mailto:tianlong_wang@zju.edu.cn)
