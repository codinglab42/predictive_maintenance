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
[section 7.2](./evaluation-protocol.md#72-protocol-3-cycle-aware-features-and-rolling-reference),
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


## Hydraulic Systems (test rig, induced faults)

Protocol: [section 8](./evaluation-protocol.md#8-hydraulic-systems-anomaly-detection-test-rig-induced-faults),
implemented as written and run once, without tuning. Four one-component tasks, 2205 cycles
in 144 condition groups, split by group (test: 9–12 normal and 24–27 degraded groups),
56 per-cycle features, fit on normal cycles only, threshold = 95th percentile of
normal validation scores, seeds 42–46. Values are means over seeds on test.

| Task | Method | AUC | Recall | False alarms per seed | Verdict |
| --- | --- | ---: | ---: | --- | --- |
| Cooler | z-score | 0.995 | 1.00 | 0.58, 0.03, 0.05, 0.00, 0.20 | inconclusive |
| Cooler | Isolation Forest | 0.996 | 1.00 | 0.65, 0.07, 0.10, 0.01, 0.00 | inconclusive |
| Valve | z-score | 0.438 | 0.09 | 0.03, 0.03, 0.01, 0.39, 0.09 | no separation |
| Valve | Isolation Forest | 0.397 | 0.09 | 0.06, 0.01, 0.01, 0.59, 0.08 | no separation |
| Pump leakage | z-score | 0.617 | 0.21 | 0.10, 0.29, 0.01, 0.03, 0.03 | no separation |
| Pump leakage | Isolation Forest | 0.522 | 0.21 | 0.23, 0.03, 0.00, 0.03, 0.00 | no separation |
| Accumulator | z-score | 0.787 | 0.39 | 0.07, 0.02, 0.07, 0.00, 0.01 | inconclusive |
| Accumulator | Isolation Forest | 0.877 | 0.26 | 0.01, 0.01, 0.04, 0.00, 0.01 | detected |

Reading, by the rule fixed beforehand:

- **Cooler:** the ranking is essentially perfect (AUC about 0.995 for both methods, for
  both degraded levels), but the verdict is inconclusive because the validation threshold
  failed on some seeds (false alarms up to 58–65% on test when the few normal
  validation groups did not represent the normal test groups). Separability is clear;
  the 95th-percentile threshold on so few groups is not reliable.
- **Accumulator:** only the Isolation Forest passes (AUC 0.88, false alarms at most 4%),
  with recall of 26% at the threshold; the slight level (115 bar) is the hardest (AUC 0.83).
  The z-score is inconclusive (AUC 0.79).
- **Valve and pump leakage:** no separation. The valve AUC is below 0.5 for both methods,
  meaning degraded cycles look slightly more normal than normal ones with these
  whole-cycle statistics. Pump leakage is near chance for the forest.
- Normal for one component includes any state of the other three, so other faults are
  nuisance variation; this probably explains part of the weak results, and is a property
  of the task, not proof that the faults are undetectable (published work uses
  supervised models and richer features).

Limits: one test rig and one campaign with induced stepwise faults, so this shows
separability, not generalisation to other machines; with 9–12 normal test groups the
per-seed false-alarm rate is noisy. The z-score baseline is not clearly worse overall
(better on pump leakage), so the forest is not shown to be superior. Nothing was tuned
on the test; any change becomes a new numbered protocol.

### Hydraulic Systems, protocol 2 (out-of-fold threshold)

Protocol: [section 8.1](./evaluation-protocol.md#81-protocol-2-threshold-from-out-of-fold-scores-of-unseen-groups),
run once as written (same seeds and group split as protocol 1, so the test cycles are
not new). Protocol 1 was re-run through the refactored code and gives identical
numbers. Means over seeds on test; false alarms per seed in brackets.

| Task | Method | AUC | Recall | False alarms per seed | Verdict |
| --- | --- | ---: | ---: | --- | --- |
| Cooler | z-score | 0.998 | 1.00 | 0.60, 0.00, 0.01, 0.00, 0.00 | inconclusive |
| Cooler | Isolation Forest | 0.993 | 1.00 | 0.63, 0.00, 0.00, 0.00, 0.00 | inconclusive |
| Valve | z-score | 0.484 | 0.03 | 0.00, 0.05, 0.00, 0.11, 0.04 | no separation |
| Valve | Isolation Forest | 0.401 | 0.04 | 0.01, 0.00, 0.01, 0.57, 0.01 | no separation |
| Pump leakage | z-score | 0.639 | 0.15 | 0.10, 0.06, 0.01, 0.01, 0.03 | no separation |
| Pump leakage | Isolation Forest | 0.548 | 0.20 | 0.09, 0.01, 0.00, 0.01, 0.01 | no separation |
| Accumulator | z-score | 0.747 | 0.40 | 0.07, 0.02, 0.05, 0.00, 0.01 | inconclusive |
| Accumulator | Isolation Forest | 0.877 | 0.33 | 0.01, 0.00, 0.01, 0.00, 0.00 | detected |

Against the expectation fixed beforehand: the threshold is much more stable (cooler
false alarms 0–1% in four seeds for both methods, instead of up to 20%), but seed 42
still gives 60–63%, so the cooler stays **inconclusive**, which was the stated
alternative outcome. Valve and pump leakage stay without separation, as expected,
and the accumulator is unchanged for the forest.

A descriptive check after the run (nothing was changed because of it) explains seed 42:
the condition group (valve 100, leakage 0, accumulator 90) has 230 cycles, over twenty
times the typical 10; in that seed it falls in test, makes up most of the normal test
cycles, and its scores (median 10.4 against a threshold of 3.3) are far from every
other normal group, which are almost all below the threshold. So cycle-weighted rates
are dominated by a few long runs: three groups have about 200 cycles each. The cooler
therefore separates well, and the remaining failure is one atypical normal operating
condition that no training group resembles, not the threshold sampling. A group-weighted
evaluation, or treating long runs separately, would be a new numbered protocol.

### Hydraulic Systems, protocol 3 (group-balanced)

Protocol: [section 8.2](./evaluation-protocol.md#82-protocol-3-group-balanced-training-and-group-weighted-evaluation),
run once as written: at most 10 training cycles per group, out-of-fold threshold, and
test metrics where each condition group counts once (AUC weighted by 1/group size).
Same seeds and test groups as protocols 1 and 2, which are therefore reused. Protocol 2
was re-run through the extended code and gives identical numbers. Means over seeds;
false alarms per seed in brackets; "atypical" is the number of normal test groups with
more than 50% of cycles in alarm, per seed.

| Task | Method | AUC | Recall | False alarms per seed | Atypical groups | Verdict |
| --- | --- | ---: | ---: | --- | --- | --- |
| Cooler | z-score | 1.000 | 1.00 | 0.16, 0.00, 0.08, 0.00, 0.00 | 2, 0, 1, 0, 0 | inconclusive |
| Cooler | Isolation Forest | 1.000 | 1.00 | 0.08, 0.00, 0.07, 0.02, 0.00 | 1, 0, 0, 0, 0 | **detected** |
| Valve | z-score | 0.570 | 0.08 | 0.07, 0.02, 0.01, 0.08, 0.01 | 0, 0, 0, 1, 0 | no separation |
| Valve | Isolation Forest | 0.471 | 0.04 | 0.02, 0.00, 0.01, 0.10, 0.00 | 0, 0, 0, 1, 0 | no separation |
| Pump leakage | z-score | 0.591 | 0.17 | 0.08, 0.05, 0.02, 0.04, 0.01 | none | no separation |
| Pump leakage | Isolation Forest | 0.839 | 0.22 | 0.09, 0.04, 0.02, 0.04, 0.01 | 1, 0, 0, 0, 0 | **detected** |
| Accumulator | z-score | 0.756 | 0.31 | 0.11, 0.02, 0.06, 0.00, 0.01 | none | inconclusive |
| Accumulator | Isolation Forest | 0.896 | 0.28 | 0.06, 0.01, 0.05, 0.00, 0.03 | none | **detected** |

By the rule fixed beforehand:

- **Cooler:** with group weighting the false-alarm rate is at most 8% in every seed for the
  Isolation Forest, so it is detected (AUC 1.00 at both degraded levels); the z-score
  stays inconclusive because seed 42 gives 16%. Seed 42 still has one (forest) or two
  (z-score) atypical normal groups, so the earlier failure was a few atypical normal
  conditions, now weighted once each instead of by their length.
- **Accumulator:** forest detected again (AUC 0.90, also 0.88 at the slight level); recall is
  low (28%) at a 5% false-alarm target.
- **Pump leakage:** unexpected. The forest moves from near chance (0.52–0.55) to
  **detected** (AUC 0.84, 0.81 for weak leakage), contrary to the stated expectation of no
  separation. The z-score stays at 0.59. Re-weighting and the 10-cycle cap changed together,
  so which of them is responsible cannot be told apart from this run; the recall at the
  threshold is only 22%.
- **Valve:** still no separation for either method.

Cautions: these are the third look at the same test groups (the choices of each protocol
were made after seeing the previous one), so the verdicts are exploratory and the number of
comparisons should be kept in mind, especially for the pump leakage result that rests on
the change of metric and training balance. The rig is a single campaign with induced
faults. The recall at the validation-fixed threshold is low for every task apart from the
cooler, so the separability shown by AUC does not mean a deployed alarm would catch most
degraded cycles at 5% false alarms. A confirmation would need other seeds of the group
split or a separate dataset (CARE is the next candidate); nothing was tuned on the test.

### Hydraulic Systems, confirmation of protocol 3 on new splits

Protocol: [section 8.3](./evaluation-protocol.md#83-confirmation-of-protocol-3-on-new-group-splits),
run once as written: protocol 3 unchanged, seeds 101–110 (ten new group splits, same rig
and data). Means over ten seeds; "AUC ≥ 0.8" and "FA ≤ 10%" count the seeds meeting each
condition.

| Task | Method | Mean AUC (range) | AUC ≥ 0.8 | FA ≤ 10% | Max FA | Recall | Verdict | Protocol 3 verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Cooler | z-score | 0.999 (1.00–1.00) | 10/10 | 7/10 | 0.15 | 0.97 | inconclusive | inconclusive: confirmed |
| Cooler | Isolation Forest | 0.999 (1.00–1.00) | 10/10 | 8/10 | 0.13 | 1.00 | inconclusive | detected: **not confirmed** |
| Valve | z-score | 0.540 (0.45–0.65) | 0/10 | 9/10 | 0.10 | 0.06 | no separation | confirmed |
| Valve | Isolation Forest | 0.415 (0.31–0.54) | 0/10 | 9/10 | 0.24 | 0.04 | no separation | confirmed |
| Pump leakage | z-score | 0.597 (0.52–0.66) | 0/10 | 9/10 | 0.17 | 0.25 | no separation | confirmed |
| Pump leakage | Isolation Forest | 0.829 (0.71–0.92) | 7/10 | 9/10 | 0.12 | 0.26 | inconclusive | detected: **not confirmed** |
| Accumulator | z-score | 0.734 (0.61–0.83) | 1/10 | 7/10 | 0.13 | 0.33 | inconclusive | confirmed |
| Accumulator | Isolation Forest | 0.883 (0.71–0.97) | 9/10 | 10/10 | 0.09 | 0.30 | **detected** | detected: confirmed |

Reading, by the rule fixed beforehand:

- **Confirmed:** the accumulator is detected by the Isolation Forest (mean AUC 0.88, FA at most
  9% in all ten seeds; the slight 115 bar level is the weakest at 0.86). The valve and the
  pump-leakage z-score show no separation, and the cooler z-score and accumulator z-score stay
  inconclusive, exactly as before.
- **Not confirmed:** the cooler forest ranks cycles perfectly in every seed (AUC 1.00) but
  exceeds 10% false alarms in 2 of 10 seeds (up to 13%), so under the stricter ten-seed rule it
  is inconclusive. The pump-leakage forest keeps a mean AUC of 0.83 but reaches 0.8 in only 7
  of 10 seeds (range 0.71–0.92) and exceeds 12% false alarms once, so it is inconclusive, as I
  had expected it to be the least stable. Its separability is plausible but not robust.
- Recall at the 5% target stays low everywhere except the cooler (26–33% for pump leakage and
  accumulator), so these AUCs do not translate into alarms that catch most degraded cycles.
- The earlier cooler failures were never about ranking: the only open issue is a threshold
  that, with 5 or 10 groups of normal training data, occasionally misses by a few points when
  an atypical normal condition lands in test.

Conclusion for Hydraulic Systems: the Isolation Forest shows robust separability for the
accumulator, perfect ranking for the cooler (with an unreliable threshold), borderline
separability for pump leakage, and no separation for the valve with these whole-cycle
statistics. All of this concerns one test rig with induced faults; it is not evidence for
field data. The next step is a different dataset (CARE), not more iterations here.

## CARE to Compare (wind turbines, v6)

Protocol: [sections 9 and 9.1](./evaluation-protocol.md#9-care-to-compare-wind-turbine-scada-anomaly-detection),
run once as written, no tuning: one model per dataset trained on that dataset's own
normal-status year, smoothed over one day, threshold at the 99th percentile of 5-block
out-of-fold scores, alarm episode of at least one day. Farm B (6 anomaly and 9 normal
datasets) is the primary evaluation, farm A (12 and 10) the secondary one; farm C was not
opened. Isolation Forest means over seeds 42–46; the z-score is deterministic.

| Farm | Detector | Dataset AUC | Anomalies detected (TPR) | Normal datasets with false alarm (FPR) | Alarm rows in event windows: anomaly / normal | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| B | z-score | 0.778 | 0 of 6 (0.00) | 0 of 9 (0.00) | 0.3% / 0.0% | no skill |
| B | Isolation Forest | 0.696 | 0 of 6 (0.00) | 0 of 9 (0.00) | 0.1% / 0.0% | no skill |
| A | status baseline | 1.000 | 12 of 12 | 0 of 10 | - | reference |
| A | z-score | 0.517 | 2 of 12 (0.17) | 0 of 10 | 9.8% / 0.0% | no skill, not credited |
| A | Isolation Forest | 0.647 | 1.4 of 12 (0.12) | 0 of 10 | 2.4% / 0.0% | no skill, not credited |

Reading, by the rule fixed beforehand:

- **Farm B (primary): no detection at all.** Neither detector raised a day-long alarm in any
  of the 6 anomaly events (the forest had a single day-long episode in the anomaly dataset 27, in
  all five seeds, but starting 90 time steps after the labelled event ended, so it does
  not count as a detection), and none in the 9 normal datasets. The detectors were quiet, not
  noisy: the 99th-percentile out-of-fold threshold, with one day of smoothing, is above
  every smoothed prediction score. The dataset-level AUC of the z-score (0.78) shows the
  maximum score of anomaly datasets tends to be higher than that of normal ones, but with
  6 against 9 datasets this is within noise (one dataset changes the AUC by 0.02 to 0.1)
  and it never crossed an alarm threshold, so by the rule this is **no skill**, not
  evidence of separation. The status 0/2 restriction does not change this (AUC 0.72
  and 0.54).
- **Farm A (secondary): the status baseline is perfect.** Reading the turbine status flag
  alone detects all 12 anomaly events and has no false alarm in 10 normal datasets (AUC
  1.00): in this farm the labels are derived from the failure logbook, so the benchmark is
  mostly a status benchmark, as anticipated in advance. The detectors are far below it
  (z-score 2 of 12, forest about 1 of 12) and are not credited. Restricted to status 0/2
  rows there is only one evaluable anomaly dataset (no other has 144 or more normal-status
  rows in its event window), so no conclusion can be drawn from that analysis.
- No false alarms anywhere, so the false-alarm side of the budget holds, but at the cost of
  essentially no detections.

Limits: per-dataset models trained on one year of one turbine, with wind and power
conditions not modelled separately; 6 anomalies in the primary farm; datasets of the same
turbine are not independent; farm C (58 datasets) is still untouched and remains the
intended replication. Nothing was tuned: the protocol parameters (99th percentile, one-day
smoothing and episodes, five blocks, 56 and 42 average-only features) are the ones fixed
beforehand. A less conservative threshold or an operating-condition model would be a
new numbered protocol evaluated on farm C, not a tweak of this run.

### CARE to Compare, protocol 2 (95th-percentile threshold, farm C replication)

Protocol section 9.2, one run, no tuning; single change from protocol 1: threshold
quantile 0.99 to 0.95. Output: `data/processed/evaluation/care-anomaly-v2`. Farms B and A
are exploratory (not independent); the verdict is read on farm C (27 anomaly and 31 normal
datasets, 22 assets, so datasets of the same turbine are not independent).

| Farm | Detector | AUC | TPR | FPR | Alarm-row ratio (anomaly / normal) | Verdict |
|---|---|---|---|---|---|---|
| B (exploratory) | z-score | 0.778 | 0.50 | 0.00 | 0.026 / 0.003 | inconclusive |
| B (exploratory) | Isolation Forest | 0.696 | 0.17 | 0.13 | 0.014 / 0.017 | inconclusive |
| A (exploratory) | z-score | 0.517 | 0.25 | 0.00 | 0.144 / 0.005 | no skill |
| A (exploratory) | Isolation Forest | 0.647 | 0.20 | 0.00 | 0.067 / 0.002 | no skill |
| A | status baseline | 1.000 | 1.00 | 0.00 | 0.823 / 0.000 | - |
| **C (confirmation)** | z-score | 0.821 | 0.63 | 0.19 | 0.390 / 0.059 | positive evidence, **not credited** |
| **C (confirmation)** | Isolation Forest | 0.801 | 0.50 | 0.17 | 0.167 / 0.037 | inconclusive, not credited |
| C | status baseline | 0.910 | 0.52 | 0.03 | 0.172 / 0.009 | - |

- The lower threshold made the detectors alarm in farm B (z-score TPR 0 to 0.5 with no
  false alarm), but the dataset-level AUC is unchanged by construction.
- On farm C the z-score passes the pre-fixed thresholds (AUC at least 0.8, TPR at least
  0.5, FPR at most 0.2, ratio at least 5 with 6.6) but its AUC is below the status
  baseline's (0.91), so by the rule fixed in advance it is **not credited**. The forest
  does not meet the TPR/ratio criteria and is inconclusive.
- The FPR of the z-score (0.194) is just under the limit of 0.2; a single dataset more
  with a false alarm would have crossed it.
- Status leakage is present in farm C as well (status alone: AUC 0.91), so most of what
  the detectors see may be the turbine being stopped or serviced rather than a developing
  fault; no analysis separating the two was fixed in advance for farm C, so none is
  claimed.

Limits: the threshold quantile was chosen after seeing farm B's protocol 1 result; datasets
of the same asset are not independent; operating conditions are not modelled; the
labelled windows are logbook-derived. A condition-aware model would be a separate new
protocol, and farm C is now used up as a confirmation set for this configuration.
