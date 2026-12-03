# Decision log (Part E)

Authors: Ketaki and Claude (Claude Code, Anthropic).

Companion to `preprocessing_log.md` (every preprocessing step, with rows affected), `insights.md` and
`anomaly_detection.md`. Numbers quoted here come from the run described in the README; the generated files
carry the exact values of whatever data `run.py` was last run on.

## 1. Alternatives considered and rejected

| # | alternative | why rejected (evidence) |
|---|---|---|
| R1 | **Train on the first 40 % of each series' clean record** (the first version). | One EDFA lost 28 % of its pump power at constant current on day 5-8, inside that window. The model learned the loss as normal and raised almost nothing, while the expert rule flagged 94 % of the later bins. Degradation is cumulative, so the baseline must be the earliest clean stretch (first 4 days, like beginning-of-life limits). The cost is a shorter baseline, so thresholds rest on fewer bins; the sigma floors (below) keep them from being too tight. |
| R2 | **Isolation Forest as the main detector.** Generic, multivariate, cheap. | Kept only as the comparison method. Same features, training bins and threshold rule, yet it misses single-signal EDFA faults that the residual models catch (see the fault-injection table): a feature that never varied in training (TEC-held pump temperature) cannot be split on, and its score saturates beyond the training range. Its alerts also name no signal, so they are not actionable as tickets. |
| R3 | **Use the SFP `Previous 15min` window.** It is the device's own 15-min average and lines up with our 15-min bins. | It does not track `Current`: for laser bias the correlation is negative (insight 7), and day by day it agrees with `Previous Day` on one port and with `Current` on the other. With no ground truth for which window is right, the choice went to the only instantaneous gauge, which we aggregate ourselves. One window per metric; mixing windows would turn their disagreement into anomalies. |
| R4 | **1-min or 5-min analysis interval.** | At 5 min, about twice as many sensor-bins hold fewer than 3 good readings as at 15 min (`preprocessing_log.md`, B1). The poll phase drifts, so 1-min rows are ragged. The faults of interest develop over hours to weeks. |
| R5 | **Global (fleet-wide) scaling.** | Operating points differ by design (POUT 7 vs 15 dBm, pump 66 vs 167 mA, Rx set by span loss). Globally scaled features mostly encode *which asset*; per-asset robust scaling keeps the signal. |
| R6 | **Fill outages and long gaps** (forward fill or interpolation). | An outage is missing data, not a measurement. Filling it would create flat stretches that look healthy, or steps at both ends. Only polling misses of 30 min or less inside reachable stretches are interpolated. |
| R7 | **Alert on every 15-min bin over threshold.** | A single bin is too noisy (quantised registers flip between levels). The design is 1-h smoothing, at least 2 consecutive bins, and runs less than 24 h apart merged into one event, so one degradation is one ticket. |
| R8 | **No sigma floor** (pure training MAD). | Several registers are quantised with zero training spread, so each level flip scored "infinite sigma"; 12 % of *training* bins alerted. The floor is a quarter of the smallest change an engineer would act on. |

## 2. Assumptions

| assumption | status |
|---|---|
| ICMP loss is the % of 3 probes lost, so only 0 / 33 / 67 / 100 are real | **verified**: 98 % of readings are exactly those levels; the rest are far off (-309, 366) |
| During an outage the device kept running (management path down, not the device) | **verified** for EDFAs: SNMP uptime advanced by the elapsed time across every data gap > 1 h, with no reset |
| Day windows roll over at IST midnight | **verified**: `Current Day: Timestamp` = 18:30 UTC every day |
| Pump2 registers are unpopulated on these EDFAs (single pump) | **verified**: Pump2 Itec is always 0 and the other Pump2 values are noise around 0 |
| SFP Tx/Rx are in dBm, bias in mA, temperature in °C, voltage in V | **plausible**: values match SFF-8472 DDM ranges for STM-4 optics; no unit metadata |
| Unmapped SFP ids are real but unnamed sensors (two look like a -48 V supply rail and a temperature) | **plausible**: value ranges fit; without names they are excluded |
| The first 4 clean days of each series are healthy | **guess**: nothing in the data proves it; a device already degraded at the start would set a degraded baseline (the fleet comparison in section 5 would catch it) |
| An EDFA case-temperature step shared by several amplifiers on the same day is environmental (site cooling) | **plausible**: simultaneity points to the site; site metadata was not provided |
| Pump TEC current is a linear function of case temperature (r = 1.00) | **verified** in the data; physically surprising, so possibly computed by the device rather than measured |

## 3. What surprised me

- **The four SFP reporting windows do not agree.** `Current Day` reports about 0.7-0.8x the dBm of the other windows, and `Previous 15min` laser bias is anti-correlated with `Current`. I expected windows to be nested averages of one counter. This is the main monitoring finding, and the question to put to the vendor.
- **Much of the data is collection, not device.** More than half of all asset-bins are `no_data`, and every asset goes silent at the same time. There is also a state I had not planned for: the device answers ping but no SNMP value is stored (`snmp_silent`).
- **TEC current is a perfect linear copy of case temperature.** A real TEC loop is not that clean.
- **Laser bias has a clear daily sawtooth**, so any bias rule without temperature context would alert every day.
- **The telemetry covers only 3 of the 25 assets in the mapping** (2 EDFAs, 1 SFP shelf with 2 optical ports). The pipeline is written for the full fleet, but every fleet-level statement here rests on a sample of 2-3 devices.

## 4. Time spent (hours)

| part | hours |
|---|---|
| A - wrangling (data exploration, loader, name parsing, inventory) | 0.75 |
| B - preprocessing (gap states, junk rules, window choice, log) | 0.75 |
| C - insights | 0.5 |
| D - anomaly detection (models, fault injection, comparison) | 1.0 |
| E - decision log, README, final checks | 0.5 |
| **total** | **3.5** |

Estimated from the working session's timestamps (about 17:05-20:00, plus review). The work was AI-assisted
throughout (see README), which is why it took well under the brief's 8-10 h budget.

## 5. With 10x the data and two more weeks

- **Fleet baselines.** Compare each device with its peers (same card type, same POUT set-point) as well as with its own history. That catches devices that were already degraded at the start (the baseline "guess" in section 2) and site-wide events.
- **Labels from operations.** Join tickets and replacement records to measure precision and lead time, and calibrate thresholds to a target false-alarm budget per site.
- **Remaining-useful-life trend models.** Fit Theil-Sen slopes on pump efficiency and laser bias, project the crossing of the vendor's end-of-life limit, and report "weeks to EOL" instead of a binary alert.
- **Seasonality and longer baselines.** With a year of data, model the seasonal temperature cycle and re-baseline after a confirmed repair.
- **Event correlation.** Group alerts that share a site and time, the way insight 4's shared temperature step does, into one ticket.
- **Scale.** At 10x volume, move the ingest to partitioned parquet or DuckDB as it arrives; the per-asset streaming design already keeps memory flat.

## 6. Deployment sketch

- **Offline mode.** Every 15 minutes, a job reads the last bins of each device, applies the Part B rules (states, ranges, spikes, window choice) and scores with the frozen per-device models. Cost: a dot product per signal; the whole fleet fits on one small VM or the NMS server itself.
- **Retraining.**
  - Baselines are refitted only on an explicit trigger: a repair, card swap or re-provisioning (new POUT set-point, ifIndex change), or an operator marking an alert "expected / new normal".
  - A monthly job recomputes thresholds from the latest quiet month and reports any threshold that moved by more than 25 %, for review rather than auto-acceptance.
  - Automatic retraining is deliberately avoided: it would teach the model the degradation it is supposed to catch (R1).
- **False-alarm feedback.**
  - Each event is a ticket carrying the signal, the expected and measured values, and a plot link.
  - Closing codes are "real fault / expected change / monitoring artefact / unclear".
  - "Expected change" re-baselines that series; "monitoring artefact" feeds a junk-rule backlog.
  - The per-model false-alarm rate is tracked, and a model whose events are mostly rejected has its floor raised.
- **Monitoring the monitoring.** A separate alarm fires when a whole site or the whole fleet goes `no_data`, or a device is `snmp_silent`. It goes to the NMS team, never to field operations.
- **Compute.** Training is seconds per device on a laptop CPU. The full pipeline on the data provided runs in 35 s from the raw files (README, run record); at fleet scale the CSV ingest dominates, and it is cached.
