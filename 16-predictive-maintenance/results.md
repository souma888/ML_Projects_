# Results

## What was fixed before evaluation

Each engine contributes one first-alert outcome. Scoring begins at cycle 20, once a full causal sensor window exists. Any first warning when remaining useful life (RUL) exceeds 30 cycles counts against the budget, even if that engine eventually enters the useful window. RUL of 5–30 is useful, RUL below 5 is late, and an engine may finish with no alert. This definition assumes there is value in acting at least five cycles before termination and a cost to intervening more than 30 cycles ahead. The experiment reports cycles, which have no conversion to maintenance hours here.

| Split from complete FD001 runs | Engines | Scored cycles |
| --- | ---: | ---: |
| Fit and grouped CV | 55 | 10,206 |
| Alert threshold selection | 20 | 3,938 |
| Locked holdout | 25 | 4,587 |

The fitting engines lasted 128–341 cycles, with a median of 200. There were no duplicate engine-cycle keys and 1,705 fitting cycles met the RUL ≤30 label. Six constant sensors were removed based on fitting data. Cycle and labels were calculated within each engine. The age model uses cycle only. The sensor models use the current reading, trailing mean and change since the start of the 20-cycle window for each retained sensor. Engine identity and any future readings are excluded from model inputs.

![Fitting-engine sensor audit](figures/sensor_audit.png)

## Model selection and threshold choice

The four shared CV folds held out whole engines. Each candidate was ranked by mean cycle-level average precision (AP). AP was used for ranking within training folds because near-failure cycles are uncommon. The alert policy was calibrated separately by useful warnings per engine under a premature first-alert budget.

| Model | Candidate count | Mean CV AP ± fold SD | Locked cycle AP |
| --- | ---: | ---: | ---: |
| Age-only logistic | 2 | 0.622 ± 0.108 | 0.617 |
| Sensor logistic | 3 | 0.959 ± 0.008 | 0.962 |
| Histogram boosting | 6 | 0.950 ± 0.011 | 0.956 |

A 10% budget allowed two premature first alerts on the 20 calibration engines. Age-only used both and found just two useful alerts. Sensor logistic and boosting each used zero of the premature-alert allowance, with 20 and 19 useful warnings respectively. Boosting's remaining engine had a late alert. The notebook records the search parameters, selected cutoffs and the 5%, 10% and 20% budget sweep.

## Complete holdout

| Frozen 10% policy | Useful | Premature | Late | No alert | Median lead, useful only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Age-only logistic | 0 | 0 | 0 | 25 | — |
| Sensor logistic | 25 | 0 | 0 | 0 | 13 |
| Histogram boosting | 25 | 0 | 0 | 0 | 10 |
| Boosting with snapshot inputs | 24 | 0 | 1 | 0 | 8.5 |
| Boosting with two-cycle confirmation | 25 | 0 | 0 | 0 | 12 |

Both sensor models hit the ceiling for useful alerts on these 25 runs. Across paired engines, the median difference in useful lead for sensor logistic minus boosting was **3 cycles**, with a 95% paired engine bootstrap interval of **0–6 cycles**. The predictive rankings were close, and the interval includes a zero median gain. The observed count of zero premature alerts is compatible with a one-sided 95% exact binomial upper bound of about **11.3%** under independent, representative engine sampling. A 10% calibration cap is a threshold selection rule. The experiment gives limited evidence about whether that cap holds on a new fleet.

- **Age as a proxy for wear.** At the 20% calibration budget, the age baseline warned in time on 4/25 holdout engines but alerted prematurely on 8/25. Lifetimes vary enough that alerting near a fixed cycle is a poor policy.
- **What the trailing history buys.** Boosting's snapshot ablation had almost the same cycle AP as rolling boosting (0.956 vs 0.956 after rounding). Its effective alerting was weaker by one useful warning and 1.5 cycles of median useful lead.
- **Confirmation has a threshold trade-off.** Two consecutive crossings raised median useful lead from 10 to 12 cycles with the recalibrated cutoff. This compares two policies. A confirmation step at an unchanged cutoff can only delay or suppress an alert.
- **Check the edges of the useful window.** Boosting first warned on engines 1, 45 and 74 with exactly five cycles left. Engine 56 was at the other end with 28 cycles left. Those cases are more informative for examining timing than the 25/25 count alone.

![Lead times and engine-level outcomes](figures/holdout_results.png)

## Official truncated trajectories

The exact same policies were applied to 100 official test prefixes. The archive gives each prefix's terminal RUL, which is used for scoring. Only 25 engines reach at least one scored cycle in the useful window.

| Policy | Useful / eligible prefixes | Premature / all prefixes | Median useful lead |
| --- | ---: | ---: | ---: |
| Age-only logistic | 0/25 | 1/100 | — |
| Sensor logistic | 8/25 | 0/100 | 13 |
| Histogram boosting | 7/25 | 0/100 | 12 |
| Boosting with snapshot inputs | 5/25 | 0/100 | 11 |
| Boosting with two-cycle confirmation | 8/25 | 0/100 | 13.5 |

An engine can end observation inside the useful window with no alert and still cross later. The 75 prefixes without any useful-window observation were excluded from the useful-warning denominator and retained when reporting observed premature alerts. These prefixes test what could actually be seen by the cutoff. The comparison cannot tell how the policies would have behaved over their unobserved suffixes.

## Limitations

- FD001 simulates one operating condition and fault mode. Cross-condition and unseen-fault performance remain open.
- Twenty calibration engines give a five-percentage-point step in the alert-budget counts. The sensor policies also selected the same behavior across the tested budgets, so the sweep does not trace out a continuous operating curve.
- A fresh engine's readings may drift, drop out or start mid-life. The archive contains regular cycles and the policy scores after a full window. Between-cycle gaps and changing sensor quality are outside the measured experiment.
- Each engine is assumed to have one end-of-life event. The study does not measure repeated interventions, alerts on indefinitely healthy equipment, or operational maintenance cost.
