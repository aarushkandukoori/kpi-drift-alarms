# kpi-drift-alarms

Does an alarm threshold set once at a 2.5% false-alarm rate still hold when normal 5G traffic changes?
This is a small, reproducible test on public 5G testbed data (TelecomTS), using simple stand-ins for the
KPI anomaly detector in [KAC](https://arxiv.org/abs/2610.25510) (Salavati et al., 2026).

After a 200 MB download, the whole thing runs in about 3 minutes on a laptop CPU.

![False alarms over time](results/fig1_false_alarms_over_time.png)

## The question

For its alert-budget results, KAC calibrates a threshold on validation normal windows at a 2.5%
false-positive rate (about 25 false alarms per 1,000 normal windows) and evaluates it on the test
split. Real traffic keeps moving after calibration: a user changes spot, the network gets busy,
someone starts walking. So what happens to the alarm rate, and what do simple fixes cost?

## What I did

1. **Data** - [TelecomTS](https://huggingface.co/datasets/AliMaatouk/TelecomTS) (Feng et al., 2025, MIT
   license), 16 numeric KPIs at 10 Hz from one user device on a 5G testbed. I cut the logs into 12.8-second
   windows (128 steps, same as TelecomTS and KAC).
2. **A stream of normal traffic, in time order** - for each app (YouTube, Twitch, file download), the
   recordings are replayed back to back in this order: Zone A, Zone A busy, Zone A, Zone B, Zone B busy,
   Zone B, Zone C, Zone C busy, Zone C, moving.
   That is 2,226 windows (about 7.9 hours), and TelecomTS labels every one of them normal. "Busy" is
   the dataset's congested-network recording.
3. **Labeled anomalies mixed in** - TelecomTS's anomaly windows from the same zone (its synthetic fault
   types, like interference and antenna failure, plus real over-the-air jamming): 4% single windows,
   plus one burst of 15 windows in a row (3.2 minutes, one fault type) per zone.
4. **Detectors** - logistic regression on three feature sets.
   - **Residual features** - forecast every step from the 20 steps before it and keep how far off the
     forecast was. These are the same five numbers per KPI that KAC uses (r, m-, m+, w and relative
     error), summarized per window. The forecaster is naive (quantiles of the last 20 values), where
     KAC uses Chronos-2.
   - **Level features** - mean, std, min and max of each KPI in the window.
   - **Residual + level** - both, like the paper's Residual+Level baseline.

   Trained on the first 40% of the Zone A recordings plus half of the Zone A anomalies. The threshold is
   set once on the next 15% at 2.5% false alarms. Isolation Forest versions are in the results too.
5. **Upkeep rules** - none of them use labels.
   - **Frozen** - never change anything (the paper's protocol).
   - **Periodic refit** - every 100 windows (about 21 minutes), re-center the inputs on the last 100
     windows and re-set the threshold on them.
   - **Drift-gated refit** - the same refit on the last 50 windows, but only when 7 or more of them
     alarmed (very unlikely at a true 2.5% rate, p < 0.001).
   - **Rolling-quantile threshold** - the threshold is the 97.5th percentile of the last 100 scores.
   - **Per-context threshold** - one threshold per known context (zone, busy, moving), set from the
     first 50 windows of that context and reused when it comes back.
6. **Seeds** - 42, 123, 456, 789 and 1337 (the seeds in KAC's public code). They change the anomaly
   split, where anomalies land and which fault type forms each burst.

## Results (mean over 5 seeds, 3 apps pooled)

False alarms per 1,000 normal windows with the threshold **frozen** (budget = 25):

| Logistic regression on | Zone A (later) | Zone A busy | Zone B | Zone B busy | Zone C | Zone C busy | Moving | Whole stream |
|---|---|---|---|---|---|---|---|---|
| Residual features | 21 | 24 | 151 | 57 | 99 | 48 | 653 | 119 |
| Level features | 176 | 14 | 3 | 21 | 2 | 9 | 58 | 33 |
| Residual + level | 100 | 15 | 4 | 44 | 4 | 30 | 320 | 33 |

What each upkeep rule buys and costs (R = residual features, RL = residual + level):

| Upkeep rule | False alarms per 1,000, whole stream (R / RL) | While moving (R / RL) | Single anomalies caught (R / RL) | Burst windows caught (R / RL) |
|---|---|---|---|---|
| Frozen (paper protocol) | 119 / 33 | 653 / 320 | 0.69 / 0.53 | 0.71 / 0.65 |
| Periodic refit | 28 / 27 | 188 / 161 | 0.48 / 0.53 | 0.63 / 0.72 |
| Drift-gated refit | 8 / 5 | 29 / 23 | 0.28 / 0.29 | 0.29 / 0.27 |
| Rolling-quantile threshold | 19 / 18 | 75 / 79 | 0.48 / 0.53 | 0.33 / 0.33 |
| Per-context threshold | 35 / 78 | 285 / 159 | 0.49 / 0.62 | 0.58 / 0.69 |

### In plain words

- **The frozen threshold drifts, and where it breaks depends on the features.** Residual features
  stay on budget in the training zone (21 per 1,000) but jump to 151 in Zone B and 653 while moving.
  Adding level features keeps the zone change quiet (4, though it also catches fewer anomalies there)
  but breaks inside Zone A itself (100). Most of that comes from the file-download stream, whose
  traffic changed later in its own recording (uplink packets per step fell from about 70 to 49).
- **The ranking holds up better than the threshold.** Residual-feature AUROC goes from 0.95 in Zone A to
  0.89 in Zone B, while the false-alarm rate goes up about 7 times. Mostly the operating point moved.
- **Most label-free fixes trade false alarms for missed incidents.** The rolling threshold stays on
  budget but catches only a third of each 3-minute burst: the threshold climbs into the incident, so
  the catch rate fades as the burst goes on. The drift gate is the quietest, but about two thirds of its
  refits (23 of 36 for residual features) had a real incident inside the windows it refit on, so it
  learned the incident as normal. Periodic refit kept most of the burst detection here, but moving users
  still broke it. With residual + level features it was the one rule that cut false alarms (33 to 27)
  while catching about as much.
- **The jump depends a lot on the app.** Residual features in Zone B: 417 per 1,000 for YouTube, 25 for
  file download, 13 for Twitch.

Full numbers with standard deviations are in `results/summary_by_phase.csv`, and per-run numbers in
`results/summary_by_run.csv`. A 3-page write-up with both figures and tables is in
[`note/threshold-drift-telecomts.pdf`](note/threshold-drift-telecomts.pdf).

![Trade-off](results/fig2_tradeoff.png)

## Run it

```bash
pip install -r requirements.txt
bash reproduce.sh
```

`reproduce.sh` downloads the TelecomTS files it needs (about 200 MB) into `data/`, builds the features,
runs all 450 streams (3 feature sets x 2 detectors x 5 rules x 5 seeds x 3 apps), and rewrites
everything in `results/`. Tested with Python 3.14 on macOS.

`src/chronos_check.py` (optional) redoes the residual features with Chronos-2 on a small subset of
windows (needs `pip install chronos-forecasting`; about 2 seconds per window on a laptop). It is not
part of the numbers above, which all use the naive forecaster.

## Files

- `src/kpidrift.py` - loads the windows and computes both feature sets
- `src/run_all.py` - builds the streams, trains the detectors, runs the five upkeep rules
- `src/make_report.py` - tables, `headline.json` and the two figures
- `src/describe_drift.py` - how far each KPI moved between regimes (`results/kpi_shifts.csv`)
- `src/download_data.py`, `src/build_features.py` - data download and feature cache

## Limits

- The detectors are simple stand-ins for KAC, with a naive forecaster in place of Chronos-2, no text
  branch and no contrastive training.
- One user device on one testbed. The regime changes are separate recordings stitched together, so every
  change is sudden. The busy recordings sit at about the same signal level in every zone (RSRP -103 to
  -106 dBm), so each one changes load and signal at once.
- The anomaly windows come from separate TelecomTS recordings. Features are computed per window, so
  this matters less, but it differs from an anomaly inside the live stream.
- Busy and moving segments are short (78 windows per app), so their rates are noisy.
- The rule settings (100 and 50 windows, p < 0.001) were picked once and never tuned.

## Credit

- Data - TelecomTS, Feng et al., arXiv:2510.06063 (2025), MIT license.
- Setup - follows the KAC paper by Salavati, Wu, Wan, Darbari and Hong, "KPI-Aware Multimodal Anomaly
  Detection for 5G and Open RAN Telemetry", arXiv:2610.25510 (2026).

Made by Aarush Kandukoori
