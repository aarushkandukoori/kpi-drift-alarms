# kpi-drift-alarms

Does an alarm threshold set once at a 2.5% false-alarm rate still hold when normal 5G traffic changes?
This is a small, reproducible test on public 5G testbed data (TelecomTS), using simple stand-ins for the
KPI anomaly detector in [KAC](https://arxiv.org/abs/2610.25510) (Salavati et al., 2026).

After a 200 MB download, the whole thing runs in about 3 minutes on a laptop CPU.

**Update, December 2026 - KAC itself on the same stream.** KAC's public code, trained on the same data with
the same threshold rule, drifts too: over budget later in the training zone and while moving, nearly silent
but less sensitive in the new zones. See [KAC itself on the same stream](#kac-itself-on-the-same-stream-december-2026).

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

## KAC itself on the same stream (December 2026)

The detectors above are cheap stand-ins for KAC. This part runs KAC itself, with its public code
([kac-telecom-anomaly-detection](https://github.com/ChimanSalavati/kac-telecom-anomaly-detection), commit
8e6ded0), on the same replayed stream, with the same training data, the same threshold rule (set once at 2.5%
on early Zone A, never changed) and the same 5 seeds. A 2-page write-up is in
[`note/kac-replay-telecomts.pdf`](note/kac-replay-telecomts.pdf).

![KAC false alarms over time](results/kac/fig_kac_false_alarms_over_time.png)

False alarms per 1,000 normal windows with the threshold **frozen** (budget = 25, mean of 5 seeds, 3 apps pooled):

| Model | Zone A (later) | Zone A busy | Zone B | Zone B busy | Zone C | Zone C busy | Moving | Whole stream |
|---|---|---|---|---|---|---|---|---|
| KAC full model (V3) | 69 | 2.6 | 1.0 | 13 | 1.8 | 3.4 | 53 | 14 |
| KAC residual-only (V1) | 52 | 7.7 | 0.2 | 15 | 1.7 | 12 | 87 | 13 |
| Stand-in, residual features | 21 | 24 | 151 | 57 | 99 | 48 | 653 | 119 |
| Stand-in, residual + level | 100 | 15 | 4.0 | 44 | 4.3 | 30 | 320 | 33 |

Share of anomalies caught at that threshold, and AUROC, by zone (Zone A / B / C):

| Model | Single windows caught | Burst windows caught | AUROC |
|---|---|---|---|
| KAC full model (V3) | 0.94 / 0.41 / 0.44 | 1.00 / 0.52 / 0.33 | 0.99 / 0.79 / 0.73 |
| KAC residual-only (V1) | 0.93 / 0.43 / 0.45 | 0.98 / 0.56 / 0.43 | 0.99 / 0.70 / 0.71 |
| Stand-in, residual features | 0.74 / 0.64 / 0.73 | 0.75 / 0.78 / 0.61 | 0.95 / 0.89 / 0.87 |
| Stand-in, residual + level | 0.95 / 0.42 / 0.46 | 0.99 / 0.56 / 0.41 | 0.98 / 0.89 / 0.90 |

False alarms per 1,000 normal windows by zone and load, frozen threshold, given as KAC full model /
residual stand-in / residual + level stand-in. "Busy" is the dataset's congested recording (about 52% DL PRB
use, against about 22% in the others). In the normal-load recordings DL PRB use is set by the app, so the
30%-and-up bucket is the file download and the under-30% bucket is mostly the two video apps.

| Zone | Normal load, DL PRB use under 30% | Normal load, DL PRB use 30% and up | Busy recording |
|---|---|---|---|
| Zone A (later) | 48 / 24 / 58 | 118 / 15 / 200 | 2.6 / 24 / 15 |
| Zone B | 1.1 / 201 / 4.2 | 0.9 / 21 / 3.4 | 13 / 57 / 44 |
| Zone C | 2.2 / 117 / 4.7 | 0.9 / 56 / 3.2 | 3.4 / 48 / 30 |
| Moving | 57 / 794 / 436 | 44 / 366 / 83 | none |

### In plain words

- **KAC's false-alarm rate drifts too, up in some places and down in others.** Later in Zone A, the zone it
  was trained and calibrated in, it gives 69 per 1,000. It climbs over time, from 38 in the first stretch
  after calibration to 100 after the busy break, and is highest on the file download (113). Moving costs 53.
- **In the new zones it goes quiet, and it also misses more.** Zones B and C get 1 to 2 false alarms per
  1,000, but KAC catches only about 4 in 10 single anomalous windows there (9 in 10 in Zone A), and its AUROC
  drops from 0.99 to 0.79 and 0.73. Both stand-ins rank the new zones better (0.87 to 0.90).
- **Congestion is fine.** In the busy recordings KAC stays under budget in every zone (2.6 to 13), below
  both stand-ins (15 to 57).
- **The text branch moves false alarms around more than it removes them.** Without it, the moving and busy
  segments get more (87 against 53 while moving) and later Zone A gets fewer (52 against 69).
- **One overall number hides all of this.** Over the whole stream KAC averages 14 per 1,000, under budget.
- **Threshold-only upkeep on KAC's scores** works like it did for the stand-ins. A rolling 97.5th percentile
  threshold gives 20 per 1,000 over the whole stream but catches 0.36 of burst windows (0.62 frozen); one
  threshold per context gives 47. The refit rules would need KAC retrained, so they were not run.

Standard deviations, per-app numbers and the upkeep rules are in `results/kac/` (`summary_by_phase.csv`,
`table_by_app.csv`, `by_load.csv`, `headline.json`).

### How KAC was run

- **KAC's own code** - its model, losses, training loop and text masking
  (`experiments/_shared/kac_ablation.py`) are called unchanged, with its settings (DistilBERT with the last two
  blocks trained, hidden size 64, batch 16, up to 80 epochs, early stopping on validation F1). Its residual
  normalization is repeated line for line, because its loader reads split files that are not public.
- **Same data as the stand-ins** - training is the first 40% of each Zone A recording plus 80% of the
  stand-ins' training half of the Zone A anomaly windows (1,171 windows). Validation is the next 15% plus the
  other 20% (410 windows). The threshold is the 97.5th percentile of KAC's scores on the 351 validation normal
  windows.
- **Inputs** - Chronos-2 residuals with KAC's recipe (each step forecast from the 20 before it, five numbers
  per KPI and step) and each window's TelecomTS description, masked with KAC's word list.
- **Two versions** - V3 is full KAC. V1 is KAC's residual-only ablation (no text branch, no KPI-level
  contrastive loss).

### What had to change

- KAC's `compute_chronos_residuals.py` asks for `amazon/chronos-2-base`, which is not on Hugging Face (the
  public model is `amazon/chronos-2`). `ChronosPipeline` cannot load it (`BaseChronosPipeline` can), and
  Chronos-2 returns quantiles with a length-1 prediction axis, so `z = (a - q50) / width` cannot broadcast.
  With that axis dropped, `src/kac_residuals.py` gives the same five numbers as KAC's own per-window function.
- The KAC repo has no trained checkpoint and no TelecomTS split files (both are git-ignored), and
  `download_telecomts.py` expects train, validation and test splits that the Hugging Face copy of TelecomTS
  does not have. So KAC was trained here, on the stand-ins' split. TelecomTS chunks overlap (one every 32
  steps), so this also keeps the replay unseen.
- On an Apple GPU, PyTorch's fused attention refuses dropout in DistilBERT's frozen blocks (PyTorch 2.13), so
  DistilBERT runs its plain attention code (same math).
- 277 of the 7,965 normal windows have no TelecomTS chunk starting at their first step. They use the nearest
  chunk's description (32 or 64 steps away).

## Run it

```bash
pip install -r requirements.txt
bash reproduce.sh
```

`reproduce.sh` downloads the TelecomTS files it needs (about 200 MB) into `data/`, builds the features,
runs all 450 streams (3 feature sets x 2 detectors x 5 rules x 5 seeds x 3 apps), and rewrites
everything in `results/`. Tested with Python 3.14 on macOS.

KAC itself (needs the stand-in run first):

```bash
pip install -r requirements-kac.txt
bash reproduce_kac.sh
```

It clones KAC at the pinned commit into `third_party/kac`, then builds the text and the Chronos-2 residuals,
trains and scores KAC for 5 seeds, replays the stream and rewrites `results/kac/`. On a laptop with an Apple
GPU (the only setup tested) the residuals take about 3 hours and KAC about 7 to 12 minutes per seed. Every
window's KAC score is saved in `results/kac/scores/`, so `python src/kac_stream.py` and
`python src/kac_report.py` rerun the replay and the report in a few seconds, without any training.

`src/chronos_check.py` (optional) redoes the residual features with Chronos-2 on a small subset of
windows (needs `pip install chronos-forecasting`; about 2 seconds per window on a laptop). It is not
part of the numbers above, which all use the naive forecaster.

## Files

- `src/kpidrift.py` - loads the windows and computes both feature sets
- `src/run_all.py` - builds the streams, trains the detectors, runs the five upkeep rules
- `src/make_report.py` - tables, `headline.json` and the two figures
- `src/describe_drift.py` - how far each KPI moved between regimes (`results/kpi_shifts.csv`)
- `src/download_data.py`, `src/build_features.py` - data download and feature cache
- `src/kac_descriptions.py` - the TelecomTS description of every window
- `src/kac_residuals.py` - Chronos-2 residuals with KAC's recipe
- `src/kac_train_score.py` - trains KAC with its own code and scores every window
- `src/kac_stream.py` - replays the stream with KAC's scores
- `src/kac_report.py` - KAC tables, `results/kac/headline.json` and the KAC figure

## Limits

- The detectors in the first part are simple stand-ins for KAC, with a naive forecaster in place of
  Chronos-2, no text branch and no contrastive training.
- In the KAC part, KAC was trained here on 1,171 Zone A windows (the stand-ins' split), not with the
  paper's split or a released checkpoint. A KAC trained on more places may hold up better after the zone change.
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
- KAC code - [kac-telecom-anomaly-detection](https://github.com/ChimanSalavati/kac-telecom-anomaly-detection)
  by the same authors (Apache 2.0), cloned at run time and not copied here.
- Models - Chronos-2 (`amazon/chronos-2`, Ansari et al., arXiv:2510.15821) and DistilBERT
  (`distilbert-base-uncased`).

Made by Aarush Kandukoori
