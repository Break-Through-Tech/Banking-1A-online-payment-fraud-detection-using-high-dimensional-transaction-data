# Banking 1A Technical Speaker Guide

Present slides 1–12. The timed sections total **10:20**, leaving **0:40** for transitions. Slides 13–15 are backups.

| Lead | Slides | Time |
|---|---|---|
| Mohit | 1–3, with all four introducing themselves on slide 2 | 1:50 |
| Leo | 4–7 | 4:05 |
| Refilwe | 8–9 | 2:10 |
| Orator | 10–12 | 2:15 |

[Google Slides](https://docs.google.com/presentation/d/1EvQKjLAaFOMc2Uphr5F91gjYZDFGpqwf8M9NT67DmCY/edit) · [Streamlit and demo video](https://banking-1a-review.streamlit.app/) · [Technical Q&A](speaker-qa.md)

## Slide 1 · Which payment gets the next review?

**Mohit · 0:25**

Imagine an analyst with one review slot left. One payment looks more suspicious. The other could cost the bank much more. Which payment do we send to the analyst? We built and tested a way for a fraud team to make that choice when it has a fixed daily workload.

**Cue** Open with the question. Hand off to the team.

**Evidence** Business objective

## Slide 2 · Meet the Banking 1A team

**All presenters · 0:30**

- **Mohit** I turned the staffing constraint into a daily review policy and tuned XGBoost.
- **Refilwe** I built shared metrics so we could compare fraud dollars and workload fairly.
- **Leo** I split the data by time and tested whether combining models was worth it.
- **Orator** I built the scoring workflow so analysts can see why a payment was flagged and export the ranked queue.

**Cue** Give each speaker one sentence, then hand back to Mohit for the two-payment example. The slide lists schools and credits Faizah and Nicholas.

**Evidence** Team contributions in the repository

## Slide 3 · Which losses should a fixed queue prioritize?

**Mohit · 0:55**

The analyst has one slot. Payment A is forty-five dollars and has an eighty-four percent estimated fraud probability. Payment B is six hundred twenty dollars with a thirty-eight percent probability. If we sort just by probability, A goes first. If we multiply the calibrated probability by the amount plus an assumed chargeback fee, B goes first. We asked whether that second queue would put more fraud dollars in front of analysts over a later month with the same workload. We also measured what happened to case recall and false alarms.

**Cue** Point to both examples. The probabilities are illustrative. The $20 fee is an assumption. Handoff: “Leo, show us what data we had and how the team tested the models.”

**Evidence** Business objective and Streamlit sample queue

## Slide 4 · What was in the dataset?

**Leo · 0:50**

We used IEEE-CIS and Vesta’s labeled online-payment data. We kept all 590,540 transactions and joined identity records by transaction ID wherever they existed. The 435 joined columns include the target, transaction details such as amount and time, payment and product signals, and optional device or identity fields. About three and a half percent were labeled fraud, and only about a quarter had an identity record. We retained missingness and used a flag for whether identity existed. The timed split and training-only transformations help keep later information out of model fitting.

**Cue** Show the left join. TransactionDT is relative time, and the dataset is anonymized.

**Evidence** Dataset card and dataset summary

## Slide 5 · How we built and evaluated the queue

**Leo · 0:45**

In September, we joined the source tables, explored imbalance and missingness, and set up chronological comparisons. In October, we tested boosted trees and neural baselines, engineered amount, time and frequency features, and evaluated calibration. In November and December, we finalized the model and review policy, tested the frozen setup on a later month, and built a scoring app. The scoring pipeline turns a payment into a calibrated probability, then into a queue position and readable model reasons.

**Cue** Follow the arrows. The history proxy was tested and excluded after a matched ablation.

**Evidence** September milestone, October progress report and final project report

## Slide 6 · Later payments were the final test

**Leo · 1:00**

The first block trained the model and fitted frequency and category mappings. The middle block supported tuning and calibration. We then froze the seed-42 XGBoost model and policy before the final scoring run on the last 85,430 transactions. We use average precision because fraud is rare. It summarizes the precision–recall trade-off as we move down the risk ranking. A random ranking would score about the fraud rate, or 0.035 on this final month. The frozen model dropped from 0.680 on validation to 0.588 later. For transparency, an earlier untuned baseline accessed the same final month, so we describe this as one scoring run of the final frozen configuration.

**Cue** Point out each window and the AP drop. Calibration maps model scores to estimated fraud probabilities.

**Evidence** Blind-test results and final freeze record

## Slide 7 · Why we chose one tuned XGBoost model

**Leo · 1:30**

We made the decision in two steps. First, we compared individual models on the same full validation window. Tuned XGBoost led on average precision and also led at the five-percent review budget among the baselines shown. It improved on the raw XGBoost baseline, and both tuned LightGBM and the neural baseline remained below it on average precision. Second, we asked whether combining XGBoost, LightGBM, and CatBoost would help the business objective. We trained the stack on the earlier half of validation and judged it on the later half. It gained about 0.021 in average precision. Estimated savings were also higher, but the paired confidence intervals included zero for all three seeds at our primary one-percent budget. Our predeclared rule kept the single model when that savings advantage was uncertain. Only the chosen model went through the final frozen test.

**Cue** Call the stack a credible challenger. Full validation and judge-half are separate comparisons. Single-seed baselines and three-seed means have different uncertainty. Handoff: “Refilwe, what did that model choice mean for the same 868 reviews?”

**Evidence** Model comparison, ensemble results and final candidate comparison

## Slide 8 · Same 868 reviews, two different outcomes

**Refilwe · 1:15**

This is the client result. We used the same model scores, same later payments and same 868 total review slots across 30 days. Expected-loss ranking put 39.2 percent of labeled fraud dollars in the queue, versus 16 percent for probability ranking. Probability ranking caught more fraud cases and a higher fraction of its alerts were fraud. The estimated savings line assumes each reviewed fraud loss can be prevented, plus five dollars per review and a twenty-dollar chargeback fee. These results show the trade-off. If Mastercard’s goal is dollars, expected loss is the policy we’d take into the pilot. If the goal is finding more individual fraud events or limiting false alerts, probability ranking is a useful comparison.

**Cue** The daily one-percent quota rounded up to a whole review, producing 1.02% overall. Present four metrics together.

**Evidence** Frozen operating points and final report

## Slide 9 · Staffing and coverage risks for the pilot

**Refilwe · 0:55**

A fixed cutoff of $107.74 would have sent 953 payments to review, or 85 more than our fixed daily budget. It also captured more dollars, so that comparison changes both the policy and the staffing. The second risk is coverage. At the frozen five-percent probability cutoff, recall was 65.1 percent overall and 43.8 percent for product W payments lacking both identity and device type. This is one diagnostic slice on one later month. We’d track it in a pilot and use actual review costs and prevention rates before making a rollout decision.

**Cue** Keep the 1% staffing experiment separate from the 5% probability coverage diagnostic. Handoff: “Orator, show us how an analyst would use that queue and what we’d test next.”

**Evidence** Operating points and segment analysis

## Slide 10 · What the analyst sees

**Orator · 1:15**

I’ll switch the sample queue from probability to expected loss and show which payment moves to the top. The results tab is built from archived blind-test aggregates. The sample payments are synthetic. For live scoring, our local app runs the frozen XGBoost model and applies its fitted calibration. Here, the estimated expected loss clears the cutoff. The reasons use TreeSHAP to show what moved the underlying model score. The batch screen can export the ranked queue with the model and policy details. That’s the handoff to an analyst.

**Cue** Use the 63-second video if needed. If playback fails, go to appendix slide 14, then return to slide 11.

**Evidence** Dashboard guide and video transcript

## Slide 11 · Pilot decision for the fraud team

**Orator · 0:45**

We’d ask the fraud team for a fixed daily review capacity and a fresh set of labeled payments. We’d compare expected loss with the probability queue at the exact same staffing level. Track fraud dollars, case recall, legitimate alerts and reviewer effort, especially in the missing-identity segment. Before committing, agree on what improvement and what level of customer friction would justify continuing. Verify actual review costs and what portion of reviewed fraud can be prevented.

**Cue** Keep it a proposed pilot. Ask for the staffing limit and what the sponsor would measure.

**Evidence** Business objective and final report

## Slide 12 · Thank you

**Orator · 0:15**

Thank you to our challenge advisor Debasmita Das, our AI Studio coach Harshini Donepudi, and Break Through Tech. We’d welcome questions about the review policy or how we tested it.

**Cue** Leave the closing slide up. Slides 13–15 support questions.

**Evidence** Banking 1A project

# Backup slides

## Slide 13 · Evaluation audit

**Leo · Backup**

The final model, boosting rounds, Platt calibration and operating policy were fixed before the frozen model’s one blind scoring run. An earlier untuned baseline accessed the test period. Exact export checks reproduced validation calibration deciles and all four archived policy operating points.

**Cue** Use if asked about provenance or leakage.

**Evidence** Blind-test provenance and serving export

## Slide 14 · Offline scoring walkthrough

**Orator · Backup**

This local screenshot uses the frozen model on a synthetic payment. Point out the 4.41 percent calibrated probability, $133.14 expected loss and $107.74 cutoff. The queue screenshot shows how an analyst can export ranked transactions for review.

**Cue** Then return to slide 11 for the client decision.

**Evidence** Dashboard screenshots

## Slide 15 · Technical questions

**All presenters · Backup**

Use the Q&A in the speaker guide. The 1B deck used a different holdout window and evaluation setup. Our quantitative comparisons use aligned data and definitions within Banking 1A.

**Cue** Ask which outcome the question refers to before quoting a metric.

**Evidence** Banking 1A evidence and Banking 1B final presentation
