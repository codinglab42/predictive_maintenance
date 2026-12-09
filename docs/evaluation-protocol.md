# Predictive maintenance evaluation protocol

This protocol specifies how to compare models for predictive maintenance; it
does not implement a benchmark or establish industrial performance. The
existing [library performance benchmarks](https://github.com/codinglab42/machineLearning#performance-benchmarks) measure
training and inference on synthetic tasks and are not evaluations under this
protocol.

## 1. Define the experiment before running it

For each dataset and task, record the dataset source, version and checksum;
asset and sensor identifiers; timestamps and sampling frequency; operating
regimes; missing data; and any preprocessing already applied by the provider.
Document the failure definition and event times, label source and quality,
the prediction horizon, and whether each trajectory is run-to-failure or
right-censored. Describe differences between assets and sensors and any known
data contamination. Synthetic datasets must include their generator, parameters
and seeds. Do not treat synthetic labels or proxy failure labels as verified
industrial failures.

Before inspecting test results, specify:

- The deployment question, target, unit of prediction and input window; the
  information and labels available at each prediction and training time.
- The exact train, validation and test split rules, asset IDs, time boundaries,
  window stride, purge/embargo rule, seeds and treatment of censored records.
- Models, feature sets, baselines, search space, selection metric, threshold
  selection rule, and which aggregate and subgroup metrics will be reported.
- For alarm evaluation, the event matching window, minimum useful lead time,
  alert deduplication/cooldown and false-alarm budget. Choose these from the
  intended operational scenario, not the test results.

Record assumptions and deviations; if the dataset cannot support a task or an
independent split, report the limitation instead of claiming a valid result.
Use more than one public or synthetic dataset when drawing conclusions beyond a
single scenario. Keep results for different datasets separate.

## 2. Split without leakage

Evaluate these questions separately; do not combine their scores into one
estimate:

1. **Future on observed assets.** For each eligible asset, train on earlier
   observations, validate on later observations and test on still later
   observations. Use chronological cutoffs, optionally repeated as rolling
   origins. A test asset must have training history available under the stated
   deployment assumptions.
2. **Unseen assets.** Assign whole assets to disjoint train, validation and
   test groups. Use only data and labels available at the training cutoff;
   record time boundaries and account for time-dependent effects. If adapting
   to an unseen asset using its initial history is allowed, describe it as a
   separate scenario and use only history available before each prediction.

Split raw trajectories before constructing windows. For each window, track its
asset, feature interval, prediction time, target interval and label
availability time. No training or validation information may use a label
unavailable at the corresponding model-training or selection cutoff. Purge
windows whose feature or target intervals cross a split boundary or overlap
information reserved for a later split; add an embargo where necessary for
overlapping windows, target horizons or delayed labels. Specify interval
boundary conventions and the gap in time or samples. Never allow the same
source observations or failure event to leak across partitions.

Fit imputation, scaling, feature selection and any learned preprocessing on
the training portion of each split only; apply the fitted transformations to
validation and test. Features and per-asset normalization must use only
information available at prediction time. Hyperparameter selection, early
stopping, model choice, alarm smoothing and thresholds use validation only.
Freeze the selected pipeline before evaluating the held-out test; if the test
influences a decision, label that analysis exploratory and use a new
independent test for a confirmatory claim. Out-of-bag estimates are
diagnostics, not substitutes for these temporal or asset-held-out tests.

## 3. Tasks, metrics and baselines

Compare all applicable models and baselines on the same splits, eligible
prediction times and target definitions. Fit any baseline parameters using
training data only. Report support counts and class/event prevalence, per-split
and per-asset results, and the aggregation method; do not treat overlapping
windows as independent assets. Report variability across independent splits,
assets or runs where feasible, and distinguish it from timing variation.

### Failure classification

Define the positive event and forecast horizon explicitly. Report precision,
recall and F1 at a threshold selected on validation, plus the confusion
matrix and class prevalence. For rare positives also report a precision-recall
curve and its area: state whether this is average precision or trapezoidal
PR-AUC, since the definitions differ. Compare with a constant probability or
majority-class predictor fitted on training, and a simple supervised baseline
when applicable.

If a split lacks a class or a metric denominator is zero, report the metric as
undefined with the relevant counts and reason; do not silently replace it with
a success-shaped value. Report scores separately from thresholded predictions
and do not call scores calibrated without an appropriate validation.

### Remaining useful life (RUL)

Define the target units, reference failure time, prediction times and any
target cap. Report MAE and RMSE in target units, plus separate overestimation
and underestimation counts and error magnitudes. Use a constant predictor
fitted on training as a baseline. Describe whether results weight windows or
assets equally and report both when their interpretations differ.

Do not treat a censored trajectory's end as a failure. Exclude censored
observations from metrics requiring exact RUL unless a suitable censored-data
method is explicitly defined; report exclusions and their effect on scope. Use
an asymmetric metric such as PHM08 only when its penalty matches the
operational decision; document the formula, units and direction of errors.

### Anomaly detection

Use continuous anomaly scores and state their direction. Select threshold,
optional smoothing and confirmation rules on validation according to a
predeclared false-alarm budget; freeze them for test. Define healthy intervals,
event onset and the allowed detection window. Count independent alerts after
the stated deduplication/cooldown rule, specify how alerts match events, and
report false alarms per unit of monitored healthy time, missed events and
detection delay or lead time. Report the number of events and monitored time;
if either denominator is zero, mark the affected metric undefined.

Include a simple training-derived threshold baseline and, where appropriate,
a no-alarm baseline. Report results by operating regime and asset when
possible, and discuss contamination of the nominally healthy training and
validation data. Unlabelled data alone cannot establish missed-event rates:
report those only when independently identified events are available.

## 4. Run and report

For each run, preserve the experiment configuration, dataset checksums or
generator settings, split assignments, excluded windows and reasons, feature
and label definitions, fitted preprocessing, seeds, model parameters and
selected thresholds. Record the repository revision and local modifications,
library and dependency versions, platform, hardware, thread settings and build
options. Save predictions, ground truth where available, and enough metadata to
recompute metrics without refitting. Note any nondeterministic components.

Report per-split results and a clearly defined summary for each dataset, task
and deployment question, including baseline comparisons, support counts and
undefined metrics. Measure fit time and inference cost or latency separately,
with batch size, warm-up, repetitions and measurement scope stated; do not
compare incompatible measurements. Explain label quality, censoring, data
coverage, sensitivity to splits and remaining limitations. A lab or synthetic
result is not evidence that an alarm or maintenance decision is safe in a
real plant.

## 5. Exploratory NASA classification

The separate `benchmark_nasa_classification.py` evaluates held-out assets on
two NASA-hosted datasets. These experiments do not estimate prediction on the
future of an already observed asset: the retrospective labels require the
eventual failure or experiment outcome. Models use the same fixed baseline,
Decision Tree and Random Forest configurations as the synthetic example;
thresholds maximize validation F1. No learned scaling or per-asset baseline
normalization is applied. Each seed has an original run and a control with
training labels permuted within each training asset. Validation and test labels
are unchanged. This control is diagnostic, not proof of no leakage.

Run from the root of this application project using its Python 3.11
environment. The application loader uses an installed `ml_core` or the sibling
`machineLearning/build-dev` or `build` directory. Pass explicit input
directories and new output directories:

```bash
python scripts/benchmark_nasa_classification.py \
  --dataset cmapss --data-dir /path/to/cmapss \
  --horizon 30 --seeds 42 43 44 45 46 \
  --output-dir data/processed/evaluation/nasa-cmapss-fd001

python scripts/benchmark_nasa_classification.py \
  --dataset ims --data-dir /path/to/ims-feature-cache \
  --seeds 42 43 44 45 46 --output-dir data/processed/evaluation/nasa-ims-proxy
```

For **C-MAPSS FD001**, positive means RUL at most 30 cycles, evaluated before
failure. Of the official training engines, a seeded 80% are used for fitting
and 20% for validation. Each validation engine contributes one retrospectively
selected prefix with RUL drawn uniformly from 1 to 125 cycles (limited by its
length); this artificial distribution need not match deployment or test.
The official test uses the final available observation and supplied RUL for
each engine. Engine IDs and time are excluded from model features. The
simulated trajectories lack a shared calendar, so this is an offline fleet
comparison assuming training failures have already been observed.

For **IMS**, the input consists of existing `ims_train_features.npz` and
`ims_test_features.npz` caches. They are read only; feature extraction from
raw vibrations is not reproduced here. Training uses `1st_test`, validation
`2nd_test` and test `3rd_test`, checking their chronological ordering and
bearing identities. The loader checks that cached labels match the existing
proxy policy: the final 25% of each documented failed bearing is positive,
and other observed samples are negative. These are retrospective proxy
labels, not verified failure-onset times; nonfailed bearings are censored at
the end of the experiment. Only one failed bearing is present in IMS
validation and one in test.

Each output has a `summary.json` and per-seed, per-control reports and CSVs
containing split assignments, true labels and evaluation scores. The C-MAPSS
seeds change training/validation engine membership and validation prefixes;
the IMS split is fixed and only model/control randomness changes. Seeds reuse
the same official or experimental test set, so their range is descriptive,
not independent test uncertainty. The official C-MAPSS test and the IMS test
experiment have also been used in prior exploratory analyses; do not treat
these results as fresh confirmatory estimates. Report the two datasets
separately. Neither simulated engines nor accelerated laboratory bearings
validate an industrial alarm policy.

### Exploratory robustness follow-up

The separate `evaluate_nasa_robustness.py` compares IMS cached features with
independently computed statistics for the first, middle and last raw
acquisition of each experiment and all four bearings. It checks all raw
timestamps against the cache, but does **not** reproduce every acquisition.
It reports per-bearing feature quantiles, extrema and proxy prevalence; the
loader rejects non-finite cached values.

The comparison excludes the first 30 acquisitions of every bearing from
both conditions. One condition uses raw features; the other subtracts the
mean and divides by the population standard deviation of those first 30
observations for each bearing and feature, replacing zero standard deviations
with 1. This is a separate adaptation scenario requiring the initial history;
there are no scores during warm-up. The same models and validation-only F1
threshold rule are used in each condition. The report retains the fitted
baselines, per-bearing scores, confusion matrices and proxy-label metrics.

Three rotations assign one entire IMS experiment each to training, validation
and test. The first is chronological; the others train or select using later
experiments and are **not** deployment simulations. They describe sensitivity
to the experiment, not independent samples or confirmatory performance. A
proxy episode is a contiguous run of positive predictions in acquisition
order; its start is counted according to the proxy label at that point. Gaps
do not break runs, there is no cooldown or event matching, and starts in a
proxy-negative interval are not verified real false alarms.

The same command summarizes the validation engine IDs, selected prefixes,
positive counts and thresholds from existing C-MAPSS runs, without retuning
on their test results. Its source reports and prediction files are hashed.
The previously viewed tests remain exploratory; these analyses cannot make
them fresh holdouts.

```bash
python scripts/evaluate_nasa_robustness.py \
  --data-dir /path/to/ims-feature-cache --raw-dir /path/to/ims-raw \
  --cmapss-reports data/processed/evaluation/nasa-cmapss-fd001 \
  --output-dir data/processed/evaluation/nasa-robustness --seed 42
```

The output directory must be new. It contains a summary and one report and
prediction CSV per rotation and preprocessing condition. C-MAPSS summaries
require the per-seed `original/report.json` and `predictions.csv` from the
earlier NASA benchmark.

### Exploratory C-MAPSS RUL

`benchmark_cmapss_rul.py` reuses the FD001 engine groups and validation
prefixes above, but predicts uncapped remaining cycles instead of a binary
label. The final available official-test observation is used for each engine;
no censored trajectory end is treated as its failure. The constant baseline
is the mean RUL of all training cycles; fixed Decision Tree and Random Forest
regressors use the same features and training rows. No model or parameter is
selected on test. Reported MAE, RMSE, over/underestimation counts and
conditional mean magnitudes use one evaluation observation per engine.
The same metrics are also reported by true RUL band: 1–30, 31–60, 61–90
and over 90 cycles. Signed error is prediction minus true RUL; positive values
are overestimates. Empty bands are explicitly marked undefined. These bands
are a retrospective diagnostic, not information available at prediction time.

The same previously inspected official test is reused for every seed, so
these are exploratory results, not an independent confirmation or confidence
interval. Training weights cycles rather than engines equally; validation
prefixes have an artificial distribution and use eventual failure times
offline. The simulated dataset has no shared fleet calendar.
See the [exploratory results](./predictive-maintenance-results.md) for a
versioned summary of the RUL and synthetic anomaly runs.

```bash
python scripts/benchmark_cmapss_rul.py \
  --data-dir /path/to/cmapss --output-dir data/processed/evaluation/cmapss-rul \
  --seeds 42 43 44 45 46
```

### Synthetic anomaly baseline

`benchmark_synthetic_anomaly.py` uses only the `gradual` synthetic generator:
its degradation component begins at step 41 of each 64-step cycle and failure
occurs at step 63. This known onset is synthetic ground truth, not a real
failure annotation. For each existing observed-asset and unseen-asset split,
fit the mean and population standard deviation of the five-step window mean
using only training windows ending before onset. The score is the absolute
z-score relative to that training-healthy distribution; compare it with a
no-alarm baseline and `IsolationForest` fitted on the same training-healthy
window means. The forest uses 100 trees, automatic subsampling, the run seed
and one worker. Its score increases with anomaly; its threshold is selected
independently using the same validation procedure and false-alarm budget.
The availability of reliably healthy training intervals is an explicit oracle
assumption in this example.

Select the score threshold on validation only: maximize detected events subject
to at most **0.01 false episode starts per healthy prediction step**, breaking
ties by fewer false episodes and then the higher threshold. A consecutive run
of above-threshold predictions is an episode. A start before onset is a false
alarm; a start from onset until immediately before failure detects the event.
An episode starting before onset and continuing through it is not also a
detection. There is no cooldown. The first four steps and failure step are not
monitored; report event counts, false starts per monitored healthy step and
delay from onset for detected events. Test is not guaranteed to satisfy the
validation budget. Steps are not physical time units, and the small synthetic
splits and five seeds do not establish industrial performance. This is a
controlled synthetic comparison, not validation on operational faults.

```bash
python scripts/benchmark_synthetic_anomaly.py \
  --output-dir data/processed/evaluation/synthetic-anomaly --seeds 42 43 44 45 46
```

Both commands require new output directories and save per-seed reports and
prediction CSVs alongside summaries. Reports record data and source hashes,
split and threshold details, and environment information.

## 6. Synthetic executable example

The initial benchmark is a synthetic **failure classification** example, not
an implementation of all tasks or evidence of generalization to real assets.
After building or installing the Python bindings, run from this project's
root with its compatible Python 3.11 environment:

```bash
python scripts/benchmark_predictive_maintenance.py \
  --seed 42 --output-dir data/processed/evaluation/predictive-maintenance-example
```

The output directory must not already exist. The script writes `report.json`
and one CSV per scenario. Each CSV records asset, cycle, window and target
times, labels, features and split assignments, including excluded samples;
training rows include the labels used for fitting, while validation and test
rows contain model scores and thresholded predictions.
The report includes the generator and sample hashes, configuration, revision,
binding hash, thresholds, confusion matrices, precision, recall, F1, average
precision and precision-recall points, both overall and per asset. It also
records undefined metrics and single-run fit and batched inference timings.

The default `gradual` generator creates five independent run-to-failure cycles
for each of 12 assets, with one failure at the final step of every 64-step cycle. Features
use a five-step window; the label is positive when failure occurs in the next
four steps. The first four steps and the failure step of each cycle are not
prediction times. Windows and targets never cross cycle boundaries. All assets
share the same synthetic clock: cycles 0-2 are training, cycle 3 validation,
and cycle 4 test. In the unseen-asset scenario, a seeded 8/2/2 asset split
also excludes all other cycles of each group. The training and selection
cutoffs are the starts of cycles 3 and 4, respectively.

The constant-probability baseline is fitted on training prevalence. A
Decision Tree and a Random Forest use fixed configurations; each model's
threshold maximizes F1 on validation, with the highest threshold breaking
ties. No hyperparameter search, model selection, normalization or adaptation
to unseen assets is performed. Scores are not claimed to be calibrated.
The command above runs one seed and one split per scenario. Timings are a
single measurement without warm-up;
the report records nearby CMake cache options when available, but the cache
may not match the compiled binding. Verify the build configuration separately.
These limitations prevent broader performance conclusions.

### Repeated splits and negative control

To run paired original and shuffled-label experiments across several seeds and
two chronological cutoffs, use a new output directory:

```bash
python scripts/benchmark_predictive_maintenance.py \
  --seeds 42 43 44 45 46 \
  --output-dir data/processed/evaluation/predictive-maintenance-repeated
```

For each seed the script tests both 2 and 3 training cycles, followed by one
validation and one test cycle. Later cycles, if any, are excluded. The seed
changes the generated observations, model random state and unseen-asset
assignment together; these effects are not separated. Each run checks window
and target bounds, label availability, event isolation and the scenario's
asset constraints before training.

The control permutes **training labels only**, separately within each
asset-cycle and with a recorded deterministic seed. Features, validation and
test labels remain unchanged. Models are trained again and their thresholds
are selected on the same validation split. The control disrupts the
training-time association, but is diagnostic rather than a proof that leakage
is absent: overlapping windows and validation-based threshold selection can
still produce apparent signal by chance.

`summary.json` reports each paired test result and the mean, minimum and maximum
for original results, shuffled results and their paired differences, grouped
by cutoff, scenario, model and metric. Undefined values are counted and
excluded from those descriptive aggregates. Individual runs retain their CSVs
and full reports. Runs share trajectories or split structure and are not
independent confidence samples.

### Second synthetic dataset

The `regime_shift` dataset retains the same assets, failure schedule, split
rules and target, but generates different signals: alternating operating
regimes, randomly varying degradation onset, higher noise and random spikes.
Run it separately using the same seeds:

```bash
python scripts/benchmark_predictive_maintenance.py \
  --dataset regime_shift --seeds 42 43 44 45 46 \
  --output-dir data/processed/evaluation/predictive-maintenance-regime-shift
```

Keep its summaries separate from `gradual`. Both datasets use the same
simplified failure schedule and feature construction, and neither represents
real plant data. Results from these two synthetic scenarios are not industrial
validation.

## 7. MetroPT-3 anomaly detection (real compressor data)

Fixed before any score was computed. MetroPT-3 (UCI, CC BY 4.0) holds 15
sensor signals of a metro-train air compressor from 1 February to 1 September
2020. It is unlabeled; only four company failure windows (air leaks) are
published: 18 Apr 00:00–23:59, 29 May 23:30–30 May 06:00, 5 Jun 10:00–7 Jun
14:30 and 15 Jul 14:30–19:00. The report table is ambiguous (duplicate numbering,
maintenance dates that do not align with the rows), so these windows are
approximate, not verified onsets. The documentation states both 1 Hz and 0.1 Hz;
the timestamps are nominally 10 s apart but jittered (9–13 s) with 230 gaps
longer than 10 minutes, the longest 48 h. The raw file is in
`/mnt/shared/predictive-maintenance/raw/metropt3/` (archive checksum in
the report).

- **Windows:** non-overlapping 10-minute windows by timestamp, dropped when
  fewer than 48 samples. Features: mean and standard deviation of the seven
  analogue signals and mean of the eight digital signals (22 features), so the
  duty cycle is part of the representation; no operating-state conditioning.
- **Split by time, no leakage:** train before 10 Apr (fit only on healthy
  windows), validation 10 Apr–3 Jun (reports 1 and 2), test from 3 Jun
  (reports 3 and 4). Scores come from the training fit; there is no refit.
- **Zones:** a window is *event* from 24 h before a report start through its end,
  *excluded* for 72 h after the end (maintenance timing is uncertain), and
  *healthy* otherwise. Healthy status is an assumption.
- **Methods:** `IsolationForest` (100 trees, automatic subsampling, run seed,
  one worker) on the 22 features; baseline maximum absolute training z-score
  over features with nonzero training variance; no-alarm baseline.
- **Alarm and threshold:** an episode is confirmed by three consecutive
  contiguous windows at or above the threshold. The threshold is the lowest
  validation value whose false episode starts in healthy windows do not exceed
  **0.5 per healthy day**; event labels are not used for selection. A false start
  is a confirmation in a healthy window; one from 24 h before a report start
  through its end detects that event; episodes in excluded zones are ignored.
  Report detected events, false starts per healthy day, hours from the report
  start to the first alarm and the alarm-window fraction by month (seasonal
  drift). The validation budget is not guaranteed on test.
- **Limits:** two events per evaluation split, so recall is not a robust
  estimate; training covers only Feb–early Apr; unreported degradation may be
  counted as false alarms; a detected anomalous state is not a failure forecast.

```bash
python scripts/benchmark_metropt3_anomaly.py \
  --output-dir data/processed/evaluation/metropt3-anomaly --seeds 42 43 44 45 46
```

### 7.1 Protocol 2: alarm-time budget, cooldown and operating states

Written after protocol 1 showed alarms lasting 17–33% of healthy time; the test
period was therefore already seen, and these results cannot be presented as an
untouched confirmation. Parameters below were fixed before running protocol 2
and are not tuned afterwards. Same data, windows, features, splits, zones,
seeds and event rules as above, with these changes:

- **Operating states:** *off* (window mean motor current below 1 A), *loaded*
  (mean `DV_eletric` at least 0.5) and *offloaded* otherwise. Each state has its
  own z-score statistics and `IsolationForest`, fitted only on healthy training
  windows of that state, and a state with fewer than 200 such windows is not
  monitored (all three currently have at least 295). Off windows stay monitored
  because leaks can show as pressure decay while the compressor is off.
- **Threshold:** a single threshold over the validation windows, lowest value
  such that (a) at most **2%** of healthy validation windows are at or above it and
  (b) false episode starts stay within 0.5 per healthy day with a **6 h
  cooldown**: a confirmation less than 6 h after the previous counted one is part
  of the same episode. Event labels are not used.
- **Reported:** per-event detection and hours from the report start, false starts
  per healthy day with cooldown, healthy and event alarm fractions and their
  ratio, per-month fractions and state coverage.
- **Interpretation rule:** the result counts as informative only if on test the
  healthy alarm fraction is at most 5% and event windows are at least five times
  more often in alarm than healthy ones. Otherwise report it as not informative,
  without changing the parameters. Seasonal drift is not corrected (no refit).

```bash
python scripts/benchmark_metropt3_anomaly.py --protocol 2 \
  --output-dir data/processed/evaluation/metropt3-anomaly-v2 --seeds 42 43 44 45 46
```

### 7.2 Protocol 3: cycle-aware features and rolling reference

Status: **implemented and run on 9 December 2026; see the results document.** Written after protocols 1 and 2 had
been evaluated on the same test events (reports 3 and 4), so it cannot be an
untouched confirmation; the choices below come from the physics of an air leak
(more loaded time, shorter unloaded intervals, faster pressure decay when off,
slower pressure rise when loaded) and from the failure of protocol 2, not from
inspecting test scores. Parameters are fixed here and will not be tuned after
running. If any needs changing, write protocol 4 and keep this record.

- **Why protocol 2 is not enough:** 10-minute windows split compressor cycles
  arbitrarily and state conditioning removes the duty-cycle information in which
  a leak should appear; February–April training also cannot follow seasonal drift.
- **Windows:** non-overlapping 1-hour windows by timestamp, dropped below 288
  samples (80% of nominal). Consecutive row pairs more than 15 s apart are not
  used for rates. Zones, splits, events and exclusions as in protocol 1.
- **Features (10):** loaded fraction (mean `DV_eletric`); motor-on fraction (share
  of rows with motor current at least 1 A); load cycles per hour (0→1
  transitions of `DV_eletric`); `TP3` mean, minimum and maximum; `TP3` change per
  hour over row pairs with the motor off; `TP3` change per hour over row pairs
  with `DV_eletric` active; mean motor current while on; mean oil temperature. A
  rate or current with no qualifying rows in a window is imputed with the median
  of the same feature over the reference windows, and the window is flagged.
- **Rolling reference (no leakage):** validation and test are scored in 7-day
  blocks starting on 10 Apr. For a block, z-score statistics (maximum absolute
  z over features with nonzero variance) and an `IsolationForest` (100 trees,
  automatic subsampling, run seed, one worker) are fitted only on healthy-zone
  windows in the 56 days before the block start. A block with fewer than 500
  reference windows is not scored and its coverage is reported. No state
  conditioning: duty-cycle features carry that information.
- **Alarm and threshold:** an episode is confirmed by **2** consecutive contiguous
  windows at or above the threshold, with a 6 h cooldown. One threshold chosen on
  validation, lowest value such that at most 2% of healthy validation windows are in
  alarm and false starts stay at or below 0.5 per healthy day. Event labels are not
  used. Detection if confirmed from 24 h before a report start through its end;
  excluded zones are ignored.
- **Reported:** detections and hours from the report start, false starts per
  healthy day, healthy and event alarm fractions and their ratio, scored-window
  coverage, imputation share, and a chance reference: the share of randomly
  placed healthy test intervals with the same length as each report window that
  contain a confirmation (a second reference using the report window plus the 24 h
  lead was added at implementation time, as it matches the detection zone).
- **Informative only if all hold on test**, for the z-score and for the
  forest in every seed separately: healthy alarm fraction at most 5%; event/healthy
  alarm ratio at least 5; at least one of the two test events detected; false starts
  at most 1 per healthy day. Otherwise report as not informative. A pass would
  still rest on two events and a reused test period, so describe it as exploratory
  evidence of separation, not validated detection.
- **Seeds:** 42–46 (z-score is deterministic).

```bash
python scripts/benchmark_metropt3_anomaly.py --protocol 3 \
  --output-dir data/processed/evaluation/metropt3-anomaly-v3 --seeds 42 43 44 45 46
```

## 8. Hydraulic Systems anomaly detection (test rig, induced faults)

Status: **proposal, written before any result was computed.** Nothing has been run
on this dataset beyond counting cycles per condition in `profile.txt`.

- **Data:** UCI "Condition Monitoring of Hydraulic Systems" (ZeMA, id 447, CC BY 4.0),
  2205 cycles of 60 s on a test rig; four components (cooler, valve, pump leakage,
  accumulator) set to known conditions per cycle in `profile.txt`. Files stored under
  `/mnt/shared/predictive-maintenance/raw/hydraulic` (zip sha256
  `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2`).
- **What it is not:** a fleet or a run-to-failure history. Faults are induced and
  stepwise on a lab rig, so results show whether a detector can see a known
  degradation in controlled conditions, not field performance.
- **Why not a single "healthy" class:** only 21 of 2205 cycles have all four
  components optimal (10 with the stable flag). Instead there are **four
  one-component tasks**: for component C, "normal" means C at its optimal value
  (cooler 100, valve 100, leakage 0, accumulator 130) with the other three components
  in any condition; "anomalous" means C degraded. The other components act as
  nuisance variation.
- **Features (no labels):** per cycle, for each of the 14 physical sensors (PS1–PS6,
  EPS1, FS1, FS2, TS1–TS4, VS1) mean, standard deviation, minimum and maximum: 56
  features. The virtual sensors CE, CP, SE are excluded because they are computed
  from other sensors (CE/CP are essentially cooler labels). Features are
  standardised with statistics from the training cycles only.
- **Split without leakage:** cycles are grouped by the full condition combination
  (144 groups); consecutive cycles of one group are near-duplicates. Per task,
  groups are assigned at random to train/validation/test (50/25/25% of groups,
  stratified normal vs degraded) so that no combination appears in two parts.
  Only normal-group cycles are used for fitting. Repeated over seeds 42–46.
- **Detectors:** Isolation Forest (100 trees, `n_jobs=1`, seed per run) and a
  z-score baseline (maximum absolute z over features, fitted on the same
  training cycles). Reference of no skill: AUC 0.5.
- **Threshold:** chosen on validation only, as the 95th percentile of normal
  validation scores (target 5% false alarms); applied unchanged to test.
- **Reported per task and seed:** test AUC (anomalous vs normal), recall at that
  threshold overall and per degraded level (e.g. valve 90/80/73), false-alarm
  rate on normal test cycles, group counts per part. AUC is also given per
  level, because slight degradations are expected to be harder.
- **Interpretation rule, fixed now:** a task counts as *detected* for a detector
  if the mean test AUC over seeds is at least 0.8 **and** the false-alarm rate on
  test normal cycles is at most 10% in every seed. A mean AUC below 0.65 means no
  useful separation; in between is inconclusive. Severe and slight levels are
  stated separately. Since the set is one rig and one campaign, a pass is
  evidence of separability only, not of generalisation to other machines.
- **No tuning on test:** no feature, threshold, or model changes after the first
  run; any change becomes a numbered new protocol, like sections 7.1–7.2.

```bash
python scripts/benchmark_hydraulic_anomaly.py \
  --output-dir data/processed/evaluation/hydraulic-anomaly --seeds 42 43 44 45 46
```

### 8.1 Protocol 2: threshold from out-of-fold scores of unseen groups

Status: **proposal, written before running it.** Motivated by the protocol 1 result
(section 8): the cooler is ranked almost perfectly (AUC about 0.995) but the
95th-percentile threshold chosen on 3–6 normal validation groups failed on test in
some seeds (false alarms up to 65%). Only the threshold changes; the question is
whether a threshold estimated on more unseen groups is stable. The test period is the
same as in protocol 1 (same seeds, same group split), so the comparison is like for
like, but the test cycles were already seen: this is not an independent confirmation.

- **Unchanged:** data, four tasks, 56 features, group split by condition combination
  with seeds 42–46, detectors (Isolation Forest 100 trees; z-score), and the
  interpretation rule of section 8 (mean AUC at least 0.8 and false alarms at most
  10% in every seed for "detected"; below 0.65 no separation).
- **Threshold:** the normal training and normal validation groups are pooled. Their
  groups are divided into 5 folds (seeded shuffle, by group). For each fold the
  detector (and standardisation) is fitted on the normal cycles of the other four
  folds and scores the held-out fold, so every pooled normal cycle gets a score from a
  model that has not seen its condition group. The threshold is the 95th percentile of
  these out-of-fold scores.
- **Final model:** fitted on all pooled normal cycles and applied to test with that
  threshold. Degraded groups of train and validation are not used by the detectors.
  The score of a model fitted on 100% of the pooled data is slightly less
  pessimistic than the out-of-fold ones, so false alarms may be a little below 5%.
- **Reported:** as in protocol 1 (AUC, recall, false-alarm rate per seed, per-level
  AUC), plus the false-alarm rate gap between protocol 1 and 2 per seed. Test
  degraded and normal groups are the same as in protocol 1.
- **Interpretation, fixed now:** the threshold is considered stable if, for a task
  that has AUC at least 0.8, false alarms on test are at most 10% in every seed
  (the same criterion that decides "detected"). The expected outcome is that cooler
  moves from inconclusive to detected; if false alarms still exceed 10% in any seed,
  the conclusion is that group-level shift in normal behaviour, not threshold
  sampling, limits the threshold. Valve and pump leakage are expected to stay
  without separation, since the scores do not change; any other result is reported
  as found.
- **No tuning on test:** the number of folds and the percentile are fixed here; no
  further changes after the first run, only a new numbered protocol.

```bash
python scripts/benchmark_hydraulic_anomaly.py --protocol 2 \
  --output-dir data/processed/evaluation/hydraulic-anomaly-v2 --seeds 42 43 44 45 46
```

### 8.2 Protocol 3: group-balanced training and group-weighted evaluation

Status: **proposal, written before running it.** Motivated by protocol 2 (section 8.1):
the condition group with 230 cycles dominates cycle-weighted rates, and three groups of
about 200 cycles weigh as much as all others together (typical group: 10 cycles). Both
the models and the metrics are therefore driven by a few long runs. Protocol 3 balances
groups in both places. It uses the same group split and seeds as protocols 1 and 2, so
the test groups are not new (this is a re-weighting of results already seen, not an
independent confirmation).

- **Unchanged:** data, four tasks, 56 features, detectors, group split (seeds 42–46),
  the out-of-fold threshold of section 8.1 (5 folds by group, 95th percentile).
- **Training balance:** at most **10 cycles per group** are used for fitting, for the
  out-of-fold scores, and for the threshold (a seeded random subset of each larger
  group). Test cycles are not subsampled.
- **Group-weighted metrics on test:** each condition group counts once.
  - false-alarm rate = mean over normal test groups of the share of the group's
    cycles at or above the threshold;
  - recall = the same over degraded test groups;
  - AUC = weighted AUC with each cycle weighted by 1 / (size of its group), so every
    normal group and every degraded group has equal total weight.
  Cycle-weighted values from protocols 1 and 2 are kept in the reports for comparison.
- **Also reported:** the number of normal test groups with a false-alarm share above 50%
  (atypical normal conditions), and per-level group-weighted AUC.
- **Interpretation, fixed now:** same thresholds as section 8: *detected* if the mean
  group-weighted AUC is at least 0.8 and the group-weighted false-alarm rate is at most
  10% in every seed; below 0.65 no separation; otherwise inconclusive. I expect the
  cooler to separate (AUC about 0.99) and no longer be dominated by one group, but I do
  not know whether seed 42 will drop under 10%: if a group-weighted rate stays above
  10% the cooler remains inconclusive and that is the result. Valve and pump leakage
  are expected to stay without separation.
- **No tuning on test:** the cap (10), the weights and the thresholds are fixed here;
  no further changes after the first run, only a new numbered protocol.

```bash
python scripts/benchmark_hydraulic_anomaly.py --protocol 3 \
  --output-dir data/processed/evaluation/hydraulic-anomaly-v3 --seeds 42 43 44 45 46
```

### 8.3 Confirmation of protocol 3 on new group splits

Status: **proposal, written before running it.** Protocol 3 (section 8.2) was chosen
after seeing protocols 1 and 2 on the same test groups, and its pump-leakage result was
unexpected. This run checks whether the verdicts survive other splits of the same data.

- **Unchanged:** everything in section 8.2, with no code change: features, detectors,
  cap of 10 cycles per group, out-of-fold threshold, group-weighted metrics, and the
  verdict rule. Only the seeds change.
- **Seeds:** 101–110 (ten new splits instead of five; none used before). Each seed also
  reseeds the Isolation Forest, the out-of-fold folds and the group cap.
- **What it is and is not:** a new random assignment of condition groups to train,
  validation and test, so new test groups for each seed, but the same rig, the same
  campaign and the same 144 groups. Some groups will appear in the test of both runs. It
  therefore tests robustness to the split, not generalisation to other machines or
  datasets.
- **Interpretation, fixed now:** for each task and detector, *confirmed* if the verdict of
  section 8 on the ten new seeds is the same as in protocol 3 (detected / inconclusive /
  no separation). With ten seeds the "at most 10% false alarms in every seed" condition is
  stricter than with five, so a detector that is separable (mean AUC at least 0.8) but
  fails that condition in one or two seeds is reported as inconclusive, together with the
  number of seeds that passed it. Also reported: the range of the AUC across seeds and
  the share of seeds with AUC at least 0.8. The pump-leakage forest is the result to
  watch: I expect it to be the least stable, and if the mean AUC falls below 0.8 or the
  share of seeds is small, it is reported as not confirmed.
- **No changes after the run:** no further tuning; further ideas become a new protocol.

```bash
python scripts/benchmark_hydraulic_anomaly.py --protocol 3 \
  --output-dir data/processed/evaluation/hydraulic-anomaly-v3-confirm \
  --seeds 101 102 103 104 105 106 107 108 109 110
```

## 9. CARE to Compare: wind turbine SCADA anomaly detection

Status: **proposal, written before any detector was run on this data.** Only the file
structure, the event table and status counts were inspected (they are quoted below as
reasons for design choices; no sensor values were scored).

- **Data:** CARE to Compare v6 (Fraunhofer IEE, Zenodo 15846963, CC BY-SA 4.0), zip
  sha256 `ca61379e98956d891041ad45c885109bd8a14199fde0688d0184a11c2d4194f1`
  (md5 matches Zenodo), stored in `/mnt/shared/predictive-maintenance/raw/care`. 95
  datasets of 10-minute SCADA averages, each with about one year of `train` rows followed
  by a `prediction` period that contains exactly one event: an anomaly (a labelled
  window leading up to a failure) or normal behaviour. Version 5 was downloaded first and
  discarded: v6 corrects units and event descriptions.
- **Farms and their role (fixed now):** **Farm B** (offshore, 15 datasets, 6 anomalies and
  9 normal, 257 columns) is the **primary** evaluation. **Farm A** (onshore, 22
  datasets, 12 anomalies and 10 normal, 86 columns) is **secondary**, for the reason
  below. **Farm C** (58 datasets, 957 columns) is **not touched** here and is reserved as
  an untouched confirmation set for a later run of the unchanged protocol.
- **Why farm A is secondary:** `status_type_id` there comes from the failure logbook. In
  the prediction period, 86% of rows inside anomaly events have an abnormal status
  (downtime, service) against 0% in normal events, so a detector that notices a stopped
  turbine, or the status flag itself, looks excellent without detecting anything
  developing. In farm B it is 5.7% against 5.4% (anomaly against normal datasets), so
  status is not a shortcut. For farm A a status baseline is reported and the
  verdicts are read against it.
- **Per-dataset models, no cross-dataset leakage:** every dataset is its own task. Fit
  on that dataset's own `train` rows with status 0 or 2 (normal operation or idling, as
  the data providers define), score the `prediction` rows. Nothing is shared between
  datasets, so no random split is used and the time order is respected. Several datasets
  belong to the same turbine (`asset_id`), so datasets are not independent: asset
  counts are reported.
- **Features (no labels):** the 10-minute `_avg` columns only, because the data providers
  state that Min, Max and Std are often implausible; sensors flagged `is_angle` or
  `is_counter` are excluded (wraparound, accumulation), and columns constant over the
  training rows are dropped. This gives 56 features in farm B and 42 in farm A (per
  `feature_description.csv`). Missing values: none were found in a first pass of two
  datasets; if present, they are filled with the training median and the share reported.
  Standardisation uses training rows only.
- **Detectors:** Isolation Forest (100 trees, `n_jobs=1`, seeds 42–46) and a z-score
  baseline (maximum absolute z over features, as in section 8). For farm A also a
  **status baseline** (score 1 when `status_type_id` is not 0 or 2) and, in all farms, a
  no-alarm reference.
- **Score and threshold:** the row score is the trailing mean over 144 rows (one day) of
  the detector score, computed on the full time series. The threshold is the 99th
  percentile of out-of-fold smoothed scores of the normal-status training rows: the
  training rows are cut into **5 contiguous time blocks**; each block is scored by a
  model fitted on the other four, so the threshold reflects seasons the model has not
  seen. The final model is fitted on all normal-status training rows. Event labels are
  never used.
- **Alarm and detection:** an *alarm episode* is at least 144 consecutive rows (one
  day) at or above the threshold. In an anomaly dataset the event is *detected* if an
  episode overlaps the labelled event window (from its start to its end); the time from
  the first row of the episode to the event start is reported (negative = before the
  event start). In a normal dataset, any episode in the prediction period is a *false
  alarm*.
- **Reported per farm, detector and seed:** detected anomalies (TPR), normal datasets with
  a false alarm (FPR), dataset-level AUC with the maximum smoothed score over the
  prediction period (anomaly against normal datasets), the alarm-row fraction inside event
  windows of anomaly datasets against the alarm-row fraction in normal datasets' event
  windows and their ratio, the lead time, per-dataset outcomes, and the training-row
  counts. For farm A the analysis is repeated on status 0 or 2 rows only, and the number
  of event rows kept is stated.
- **Interpretation, fixed now:** per farm and detector (mean of seeds for the forest),
  *positive evidence* only if all hold: dataset-level AUC at least 0.8; TPR at least 0.5;
  FPR at most 0.2; alarm-row ratio at least 5. *No skill* if the AUC is below 0.65 or TPR
  is not above FPR. Otherwise inconclusive. With 6 anomaly and 9 normal datasets in farm B
  a single dataset moves TPR by 17 and FPR by 11 points, so even a pass is weak evidence
  and the counts are reported next to every rate. In farm A, a result is not credited if
  the status baseline reaches an equal or higher AUC. Farm C is the intended replication.
- **Limits stated in advance:** one year of training per dataset can hide seasonal
  behaviour; operating conditions (wind, power) are not modelled separately and may be
  flagged as anomalies; labelled windows are logbook-derived; the data are anonymised so
  turbine type, site and calendar are unknown; farm B has only 6 anomalies.
- **No tuning on results:** every number above (smoothing 144, percentile 99, 5 blocks,
  episode length 144, features) is fixed now; any change becomes a numbered new protocol.

```bash
python scripts/benchmark_care_anomaly.py --farms B A \
  --output-dir data/processed/evaluation/care-anomaly --seeds 42 43 44 45 46
```

### 9.1 Implementation details fixed before the run

Added at implementation time, before any detector ran on CARE; they only make precise
what section 9 left implicit.

- **Smoothing:** the trailing 144-row mean is computed separately on the out-of-fold
  training series and on the prediction series, with no warm-up borrowed from the
  training period (training scores of the final model are in-sample and would bias the
  first day). The first 143 rows of each series have no smoothed value and never alarm.
- **Out-of-fold blocks:** normal-status training rows are cut into 5 equal contiguous
  groups by row order; every training row, whatever its status, is scored by the model that
  excluded the block it falls in (rows before the first normal row belong to block 1,
  later non-normal rows to the preceding block). The threshold uses only normal-status
  rows with a smoothed value.
- **Status baseline (farm A):** its row score is 1 when `status_type_id` is not 0 or 2;
  it has no training variation, so its alarm threshold is fixed at a smoothed value of
  0.5 (at least half of the last day abnormal), with the same 144-row episode rule.
- **Dataset-level AUC and ratio:** AUC compares the maximum smoothed prediction score of
  anomaly datasets against normal datasets (ties count one half). The alarm-row ratio is
  the pooled alarm-row fraction inside event windows of anomaly datasets divided by the
  same for normal datasets; if the denominator is 0 and the numerator is positive the
  ratio counts as at least 5. Over seeds the forest's AUC, TPR, FPR and the two fractions
  are averaged before the rule is applied.
- **Status 0/2 restriction (farm A):** maximum scores and event-row alarm fractions are
  recomputed on prediction rows with status 0 or 2; datasets with fewer than 144 such rows
  inside the event window are reported as not evaluable.

## 9.2 CARE protocol 2: less conservative threshold, replicated on farm C

Status: **proposal, written before any protocol 2 run.** Section 9 stays valid as the
first protocol; nothing in it is edited.

- **What protocol 1 showed (farms A and B, already seen):** farm B had 0/6 detections and
  0/9 false alarms for both detectors, yet a dataset-level AUC of 0.78 (z-score) and 0.70
  (forest): the scores rank datasets somewhat, but the 99th-percentile out-of-fold
  threshold with one-day smoothing was above every prediction score. The detectors were
  too quiet, not demonstrably wrong.
- **Single change:** the threshold quantile of the out-of-fold smoothed training scores
  goes from 0.99 to **0.95**. Everything else is identical to sections 9 and 9.1
  (features, smoothing 144, 5 blocks, episode 144 rows, seeds 42–46, status baseline,
  verdict rules). One change only, so any difference is attributable to it. The value 0.95
  is the conventional step below 0.99 and is fixed now, not searched.
- **Operating conditions are still not modelled.** That would be a second, separate
  protocol so its effect can be told apart from the threshold's.
- **Roles, fixed now:** farms B and A are **exploratory and not independent**: the
  protocol was motivated by their protocol 1 result, so their numbers show the effect of
  the threshold, never confirmation. **Farm C (58 datasets) is the confirmation**, scored
  here for the first time with this single protocol; the verdict is read on farm C only.
  Farm C is run once regardless of how B and A come out, so the choice to run it cannot
  depend on results. Only `Wind Farm C.zip` is extracted (to the same raw directory).
- **Farm C specifics:** same `_avg` rule and exclusions per `feature_description.csv`;
  the status baseline is reported as for farm A and the same "not credited if the status
  baseline reaches an equal or higher AUC" rule applies, since status leakage cannot be
  excluded in advance. Dataset counts, asset counts and the 0/2 restriction are reported.
- **Interpretation:** unchanged (section 9). With 0.95, about 5% of normal rows exceed the
  threshold by construction; false alarms are the price of the change and are read
  against the FPR limit of 0.2, not excused.
- **Limits stated in advance:** a pass on C is evidence for this configuration only on
  this data family; a fail means the threshold was not the only problem. Datasets of the
  same asset are not independent. Results on B and A cannot be used to adjust C.

```bash
python scripts/benchmark_care_anomaly.py --farms B A C --threshold-quantile 0.95 \
  --output-dir data/processed/evaluation/care-anomaly-v2 --seeds 42 43 44 45 46
```
