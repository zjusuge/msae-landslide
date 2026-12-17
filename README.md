# MSAE

A motion-state adaptive ensemble for daily displacement forecasts.

A slope can move by the same amount on two days while accelerating on one and slowing on the other. MSAE uses the recent sequence of increments to assess how much weight a historical analogue deserves. It predicts the signed change in displacement from day `t` to day `t + 1`, in millimetres, and returns the components of each forecast.

## How the forecast is formed

1. **Reference forecast.** Annual models use verified observations from earlier years to learn a reference for each station.
2. **Historical analogues.** Similar past conditions provide a second estimate. The adjustment towards historical experience shrinks when the matches carry little weight or rely on too few distinct observations.
3. **Adaptive weighting.** Once an outcome is observed, the model compares the two forecasts under absolute and squared loss. It pools evidence across all motion states and gives more influence to similar states as their verified history grows. The lower of the two gain scores limits the analogue weight.
4. **Residual correction.** Three recursive estimates track persistence, reversal and disagreement among forecasts. A common reliability factor scales their contributions to the next increment.

## Run the synthetic example

From the repository root, use a clean Python environment. The example and tests were checked with Python 3.13 on a CPU. The first run includes compilation of numerical routines.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest -v test_forecast
```

The example generates two synthetic displacement records with a seasonal reservoir cycle and intermittent rainfall. It prints the final forecast for each instrument. The tests cover forecast timing, missing future observations, reconstruction from individual contributions, initialisation and input validation.

```python
from example import records
from msae import forecast

positions, observations = records()
daily = forecast(positions, observations, start_year=2021)
latest = daily.groupby("station").tail(1)
print(latest[["station", "origin", "target", "forecast"]])
```

## Prepare daily inputs

Supply two numeric pandas DataFrames for a single slope. Both must have the same complete daily index, with one local calendar date per row in ascending order and no time zone. Use unique string column names. Preserve missing measurements as `NaN`.

- **`positions`** contains one column of cumulative displacement in millimetres per station. Keep a consistent sign convention. A forecast at an eligible origin uses 29 consecutive positions through that day.
- **`observations`** contains environmental measurements indexed by the date of observation. Choose one primary driver family, either reservoir stage (`level`, m), snow water equivalent (`swe`, mm), or groundwater depth (one or more names ending in `_depth_m`, m). Additional columns may contain rainfall or other trailing summaries available on the measurement date. The function applies a one-day delay internally. Pass unshifted records.
- **`start_year`** is the first reporting year. Each annual fit requires at least 90 eligible training targets verified before that year. **`first_year`** controls the start of the historical forecast library and defaults to two years before `start_year`. Online gain and residual histories start in `start_year`.

## Inspect a forecast

Each output row identifies the station, origin and target date. The target increment is the position on the target date minus the position at the origin. The `observed` field remains missing until the target position is available.

The following identities reconstruct the forecast in millimetres. The three residual terms already include reliability scaling.

```python
import numpy as np

d = daily
blend = d.reference + d.analogue_weight * (d.analogue - d.reference)
np.testing.assert_allclose(d.baseline, blend + d.local_mm, atol=1e-10)
adjustment = d.persistent_mm + d.reversal_mm + d.disagreement_mm
np.testing.assert_allclose(d.forecast, d.baseline + adjustment, atol=1e-10)
```

The `state_share` records the influence of state-specific evidence on the gain scores. The `analogue_weight` determines how much of the analogue forecast enters the blend. These quantities answer different questions and can vary independently.

For a paired comparison, repeat the call with `motion_only=True`. This refits the pipeline with environmental observations masked throughout its history. Compare forecasts on common station and target dates with observed increments. The synthetic sequence illustrates the calculation. Evaluating predictive skill requires observations from the intended monitoring setting.

## Contact

Tianlong Wang  
[tianlong_wang@zju.edu.cn](mailto:tianlong_wang@zju.edu.cn)
