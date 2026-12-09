# Exploratory RUL and anomaly results

These are descriptive experiments, not evidence of industrial performance or
an operational maintenance policy. Methods and reproduction commands are in
the [evaluation protocol](./evaluation-protocol.md#exploratory-c-mapss-rul).
The historical per-seed JSON reports and prediction CSVs were saved locally
under `data/processed/evaluation/` in this repository, which is ignored by
Git; this document preserves a concise versioned summary. The scripts have since moved
to this application repository, so the historical source hashes below refer
to the original files, not necessarily their current versions.

## C-MAPSS FD001 RUL

Run on 9 December 2026 with seeds 42–46. The three fixed models predict
uncapped RUL in cycles. Each seed uses disjoint training and validation
engines, one retrospective validation prefix per engine, and the final
available observation of each of the same 100 official test engines. The
test has already been inspected in earlier work. Its reuse across seeds does
not produce five independent test sets.

| Model | Test MAE, mean (range) | Test RMSE, mean (range) |
| --- | ---: | ---: |
| Training-mean constant | 41.29 (40.30–42.07) | 53.22 (51.76–54.36) |
| Decision Tree | 26.83 (25.90–27.75) | 34.28 (32.89–35.59) |
| Random Forest | 23.47 (22.71–24.39) | 30.96 (29.95–32.05) |

Random Forest overestimated the RUL of 81–90 of 100 engines, depending on
seed. The following diagnostic groups engines by **true** test RUL, not by
information available when predicting. Error is prediction minus true RUL.
The signed error and MAE are averaged across the five seeds; counts show their
range. Bands were specified for this retrospective analysis after the test
had already been inspected.

| True RUL (cycles) | Engines | Overestimated per seed | Mean signed error (cycles) | Mean MAE (cycles) |
| --- | ---: | ---: | ---: | ---: |
| 1–30 | 25 | 21–22 | +12.33 | 13.28 |
| 31–60 | 14 | 11–13 | +12.72 | 15.01 |
| 61–90 | 15 | 12–13 | +32.96 | 39.64 |
| 91+ | 46 | 37–42 | +22.83 | 26.32 |

In the 1–30 band, overestimation could mean an overly optimistic forecast
near failure; the experiment does not quantify the consequences for any
actual maintenance decision. The cause of the pattern is not established.
Random Forest validation MAE ranges from 19.14 to 39.76 across seeds, each
with only 20 validation engines and artificially sampled prefixes. Test-band
results must not be used to tune a model and then claimed as independent
validation.

The inputs' SHA-256 hashes were:

- `train_FD001.txt`: `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8`
- `test_FD001.txt`: `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851`
- `RUL_FD001.txt`: `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca`

The benchmark script hash was
`4fe5f73493dcd318679baa71614517df50520330a831e6b3a26dcc3ddfee7ad5`.
Python 3.11.14, NumPy 2.2.6 and the local `ml_core` binding with SHA-256
`423ee6570e67ebf5a853a8018f8030103177818bc8941f0828099a1f42d98c17`
were used. The base Git revision was `11bf5e4`; the benchmark script was
untracked at execution time. Input and environment hashes are recorded in
each full report.

## Synthetic anomaly baseline

Run on 9 December 2026 with seeds 42–46. A training-healthy absolute z-score
baseline is evaluated against known synthetic degradation onsets. The
validation threshold maximizes event recall subject to at most 0.01 false
episode starts per monitored healthy prediction step. The no-alarm baseline
detects no events and produces no false alarms. There is no Isolation Forest
in this experiment.

| Scenario | Test events per seed | Detected per seed | Test false starts per healthy step, range |
| --- | ---: | ---: | ---: |
| Previously observed assets | 12 | 3–5 | 0–0.0113 |
| Unseen assets | 2 | 0–1 | 0–0.0270 |

The validation budget does not guarantee a test budget. Two events per seed
in the unseen-asset scenario are insufficient for a robust generalization
estimate. Onsets and clean training intervals are known by construction;
prediction steps are not physical time units. The generator and anomaly
script SHA-256 values were respectively
`c147ada7adb2723e0d5421076d8fca9bc3cf5c32819e4c51b8e3e6633498c386`
and `6128647abe7a7882d0384ee87211643d3675af9641602e038a36ebb2fbed30a3`.
The same Python, NumPy and binding versions as above were used. The base
Git revision was `11bf5e4`, with the anomaly script untracked.

## Synthetic anomaly: Isolation Forest comparison

Run on 9 December 2026 with seeds 42–46 in
`data/processed/evaluation/synthetic-anomaly-if-20261209`, using the same
splits and five-step window-mean feature as the z-score baseline. The
`IsolationForest` (100 trees, automatic subsampling, run seed, one worker) is
fitted on the training-healthy windows only; its threshold is selected on
validation with the same 0.01 false-episode-start budget per healthy step.
The anomaly script SHA-256 was
`773a779a98bda61c8b486648ac1926418611883a0a8328e07f951bc5f0351396`
(engine `IsolationForest` at `46bac7d`).

| Scenario | Method | Detected per seed (of test events) | Mean event recall | Test false starts per healthy step, mean (range) |
| --- | --- | --- | ---: | --- |
| Previously observed assets | z-score | 5, 3, 5, 3, 5 (of 12) | 0.35 | 0.0068 (0–0.0113) |
| Previously observed assets | Isolation Forest | 4, 8, 5, 5, 5 (of 12) | 0.45 | 0.0131 (0.0023–0.0315) |
| Unseen assets | z-score | 1, 1, 0, 0, 0 (of 2) | 0.20 | 0.0081 (0–0.0270) |
| Unseen assets | Isolation Forest | 2, 0, 0, 1, 0 (of 2) | 0.30 | 0.0243 (0–0.0676) |

On observed assets the forest detects more events on average but exceeds the
0.01 budget on the test split in three of five seeds (mean 0.0131 versus
0.0068 for z-score). The comparison is therefore not at equal false-alarm
rate and does not show an improvement. The unseen-asset scenario has only two
events per seed, so its numbers carry almost no evidence. Results are
synthetic, onsets and healthy training intervals are known by construction,
and prediction steps are not physical time units.

## MetroPT-3 anomaly detection (real compressor data)

Run on 9 December 2026 (seeds 42–46, output `data/processed/evaluation/metropt3-anomaly-20261209`)
following [section 7 of the protocol](./evaluation-protocol.md#7-metropt-3-anomaly-detection-real-compressor-data):
10-minute windows, 22 features, training on 1 Feb–10 Apr, validation 10 Apr–3 Jun
(reports 1 and 2), test from 3 Jun (reports 3 and 4), threshold chosen on
validation for at most 0.5 false episode starts per healthy day. The dataset
checksum and source hashes are in each report. The company failure windows are
approximate, not verified onsets.

| Split | Method | Events detected | False starts per healthy day | Healthy windows above threshold | Event windows above threshold |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | z-score | 2/2 | 0.478 | 17% | 66% |
| Validation | Isolation Forest | 2/2 (all seeds) | 0.478 | 21–25% | 68–70% |
| Test | z-score | 2/2 | 0.471 | 33% | 62% |
| Test | Isolation Forest | 2/2 (all seeds) | 0.65–1.64 | 19–25% | 74–77% |
| Test | No alarm | 0/2 | 0 | 0% | 0% |

Both methods detect all four reported events, but the result is **not
evidence of useful detection**. The thresholds selected under the episode-start
budget leave 17–33% of healthy windows in alarm: long continuous episodes count
as few starts, so the budget is easy to meet while the detector is almost
always alarming. With such coverage, detecting a window of hours is expected
by chance; event windows are only about 2–4 times more often above threshold
than healthy ones. On test the forest exceeds the 0.5 false-start budget in all
five seeds (up to 1.64/day), whereas the z-score stays at 0.47. The z-score is
also deterministic, so its seeds are identical. For report 1 the first
alarm (z-score and forest) is about 14 h before the report start, which could be
a genuine precursor or an operating-state change; this was not investigated.
Alarm fractions by month in each report show drift: for the z-score the alarm
window fraction is 3% in February and 59% in August, so seasonal change
dominates; with training limited to February–early April, this is a main
limitation. A better design would budget alarm time or use a cooldown and
condition on operating state; that is a new protocol, not a tuning of this run.

### MetroPT-3, protocol 2 (operating states, alarm-time budget, cooldown)

Run on 9 December 2026 (output `data/processed/evaluation/metropt3-anomaly-v2`) following
[section 7.1](./evaluation-protocol.md#71-protocol-2-alarm-time-budget-cooldown-and-operating-states).
It was designed after protocol 1 on the same data, so it is not an untouched
confirmation. Parameters were fixed before running and not tuned.

| Split | Method | Events detected | False starts per healthy day | Healthy windows in alarm | Event / healthy alarm ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | z-score | 1/2 | 0 | 1.1% | 6.7 |
| Validation | Isolation Forest | 0/2 in 4 seeds, 1/2 in 1 | 0–0.09 | 1.0–1.8% | 0–11 |
| Test | z-score | 0/2 | 0.015 | 0.4% | 0 |
| Test | Isolation Forest | 0/2 in all seeds | 0.015–0.061 | 0.6–1.3% | 0.6–2.4 |

Alarm time is now within budget and the monthly alarm fraction no longer
rises towards August, so the large drift-driven alarm share seen in protocol 1
disappears once windows are compared with the model for their operating state.
But neither method detects any test event, and the forest detects at most one
validation event (report 1, about 14 h before its start) in one seed. By the
interpretation rule fixed beforehand (test ratio of at least 5) the result is **not
informative**: the 4/4 detections of protocol 1 reflected near-continuous
alarming, not detection ability. These features and a window-level Isolation
Forest do not separate the reported air-leak periods from normal operation on
this data. Possible causes, not tested: leaks are subtle relative to normal
cycle variation; the reported windows are approximate; cycle-level rather than
10-minute features may be needed. Only two events per split, so this is not
evidence that the method fails on other equipment.

### MetroPT-3, protocol 3 (cycle-aware hourly features, rolling reference)

Run on 9 December 2026 (output `data/processed/evaluation/metropt3-anomaly-v3`) following
[section 7.2](./evaluation-protocol.md#72-protocol-3-proposal-not-yet-run-cycle-aware-features-and-rolling-reference),
implemented exactly as defined and not tuned. As with protocol 2, the test events had already
been seen, so this is not an independent confirmation. All 977 validation and 1,758 test
windows were scored (21 weekly blocks, 707–1,112 reference windows each); 15% and 9% were
partly imputed (no qualifying rows for a rate or current).

| Split | Method | Events detected | False starts per healthy day | Healthy windows in alarm | Event / healthy alarm ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | z-score | 1/2 | 0.031 | 1.9% | 10.3 |
| Validation | Isolation Forest | 0/2 in all seeds | 0.031–0.062 | 1.9% | 0–0.7 |
| Test | z-score | 0/2 | 0.031 | 4.6% | 0.2 |
| Test | Isolation Forest | 1/2 in 4 seeds, 0/2 in 1 | 0.015–0.031 | 4.2–4.5% | 0.3–0.8 |

By the rule fixed beforehand (healthy alarm fraction at most 5%, event/healthy
ratio at least 5, at least one test event detected, at most 1 false start per day) the
result is **not informative** for the z-score and for every Isolation Forest seed. The
alarm budget holds, but the ratio is below 1: windows near reported failures are
in alarm no more often than healthy ones, and the share in alarm on test (4–5%) is
more than double that on validation (1.9%), so the reference still does not follow
the changes. The only detection is report 4 by the forest in four seeds, 4.5 h after
the report start; the chance reference for a random interval of the detection-zone
length is 1.6–3.1% (report 4), so this is a single event slightly above chance and is
not evidence of separation. The z-score does not detect it.

Across the three protocols, neither a window-level Isolation Forest nor a
simple z-score separates the four reported air-leak periods of MetroPT-3 from normal
operation in a way that survives an alarm-time budget. The company windows are
approximate and only four exist, so this does not show the method is unsuitable
elsewhere, but further feature iteration on this test period would be overfitting.

