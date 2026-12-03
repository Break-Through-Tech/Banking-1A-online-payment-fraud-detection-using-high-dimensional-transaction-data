# Banking 1A Technical Speaker Guide

[Google Slides](https://docs.google.com/presentation/d/1EvQKjLAaFOMc2Uphr5F91gjYZDFGpqwf8M9NT67DmCY/edit) · [Streamlit and demo video](https://banking-1a-review.streamlit.app/) · [Technical Q&A](speaker-qa.md)

Target 11:00. The slide timings total 10:20, including demo actions and slide-level pauses. Hold 0:40 for handoffs, audience reaction and pacing. Planned live time by speaker: Mohit 2:29, Refilwe 2:21, Leo 2:44, Orator 2:46.

The same pair stays together for each block. Slide 2 is a quick four-person introduction. Slides 13–15 are for Q&A.

## Slides 1–4 · Client problem and data · Mohit + Orator · 2:40

### Slide 1 · Which payment gets the next review? · 0:25

**Mohit (0:18)**

Imagine an analyst with one review slot left. One payment looks more suspicious. The other has more money at risk. Which do we send to the analyst? That is the decision we tested for Mastercard.

**Orator (0:07)**

We turned that choice into a ranked queue an analyst can use.

**Cue** Pause after the question.

### Slide 2 · Meet the Banking 1A team · 0:30

**Mohit (0:07)**

I’m Mohit. I tuned XGBoost and designed the daily review policy.

**Refilwe (0:07)**

I’m Refilwe. I built the shared evaluation and measured fraud-dollar capture.

**Leo (0:08)**

I’m Leo. I built the time splits and tested whether combining models helped.

**Orator (0:08)**

I’m Orator. I built the scoring workflow, explanations and ranked queue export.

**Cue** Mohit picks up the example on the next slide.

### Slide 3 · Which losses should a fixed queue prioritize? · 0:55

**Mohit (0:42)**

The analyst has one slot. Payment A is $45 with an estimated fraud probability of 84%. Payment B is $620 with a 38% probability. If we rank by probability alone, A goes first. If we rank by expected loss, B goes first. We get that score by multiplying the fraud probability by the payment amount plus a $20 chargeback fee assumption. We wanted to test whether that change finds more fraud dollars when staffing stays fixed.

**Orator (0:13)**

Both queues get exactly one slot in this example. We measured what that choice does to dollars, cases and false alerts over a later month.

**Cue** Point to A and B as the ranking changes. The example payments are synthetic.

### Slide 4 · What was in the dataset? · 0:50

**Mohit (0:35)**

We used IEEE-CIS and Vesta’s labeled online-payment data. We kept all 590,540 transactions and joined identity records by transaction ID when available. The joined table has 435 columns, including the fraud label, amount, relative time, payment signals and optional identity or device fields. Only 3.5% were labeled fraud, and only 24.4% had an identity record.

**Orator (0:15)**

We kept missing values and added a flag for identity coverage. Leo, walk us through how the team built the features and kept later information out of training.

**Cue** End the first block here.

## Slides 5–7 · Build and model evaluation · Leo + Refilwe · 2:50

### Slide 5 · How we built and evaluated the queue · 0:45

**Leo (0:34)**

In September we joined the tables, checked missingness and set up chronological baselines. In October we tested boosted trees and neural baselines, built time and frequency features, and calibrated the scores. In November and December we chose the model and policy, tested the frozen setup on a later month, and built a scoring app. The process ends with a calibrated probability and a position in the analyst queue.

**Refilwe (0:11)**

Calibrating the scores lets the policy estimate dollars at risk. We still had to test whether that ranking helped at the review budget.

**Cue** Trace the three milestones, then the scoring flow.

### Slide 6 · Later payments were the final test · 1:00

**Leo (0:45)**

We trained on the first window and fitted frequency and category mappings there. The next window supported tuning and calibration. The last 85,430 payments formed a later test. The final model and policy were fixed before its one scoring run. An earlier untuned baseline had accessed that same later period, so we describe the freeze precisely. We use average precision because fraud is rare. It summarizes precision and recall across the ranked list. The frozen model went from 0.680 on validation to 0.588 on the later month.

**Refilwe (0:15)**

A random ranking is near 0.035 here, roughly the fraud rate. Average precision tells us about the full ranking. On the client slide, we’ll measure what happens at a specific workload.

**Cue** Point to each window, then to the average-precision drop.

### Slide 7 · Why we chose one tuned XGBoost model · 1:05

**Leo (0:50)**

We made the choice in two steps. On the same full validation window, tuned XGBoost led the shown baselines on average precision at 0.682. It also led those models in case recall at the five-percent review budget. Next we compared it with a three-tree stack. We fitted the stack on the earlier half of validation and compared both candidates on the later half. The stack improved average precision by about 0.021 and had higher estimated savings. But at the primary one-percent budget, each paired 95% interval included zero. We followed the predeclared rule and kept the single model.

**Refilwe (0:15)**

The stack was a credible challenger. The savings advantage was uncertain at the intended workload. Next we put two ranking policies on the same frozen scores and gave them the same 868 reviews.

**Cue** The stack comparison uses the later validation half. Only the chosen model went through the final frozen test. Refilwe continues into the results.

## Slides 8–9 · Results and trade-offs · Refilwe + Mohit · 2:20

### Slide 8 · Same 868 reviews, two different outcomes · 1:20

**Refilwe (0:55)**

Both rankings used the same calibrated scores, the same 30-day blind period and the same 868 reviews. Expected loss put 39.2% of labeled fraud dollars in the queue. Fraud probability put in 16.0%. That changes when we count cases: probability caught 25% of the fraud cases, versus 14.7% for expected loss. Precision tells us what share of reviews were actually fraud. Probability ranking had 86.3% precision, versus 50.6% for expected loss. So expected loss surfaced larger exposures, while probability prioritization caught more fraud cases and produced fewer false alerts at the same workload.

**Mohit (0:25)**

The savings estimates assume $5 per review, a $20 chargeback fee, and full prevention for every reviewed fraud payment. We haven’t measured that prevention rate in a live pilot. If protecting more dollars is the client’s priority, we’d pilot expected loss and keep probability as the comparison.

**Cue** Point first to the dollar bars, then walk across the case and precision rows. Daily rounding made the final review share 1.02%.

### Slide 9 · Staffing and coverage risks for the pilot · 1:00

**Refilwe (0:38)**

A fixed validation cutoff of $107.74 flagged 953 later payments, or 85 more than the fixed daily quota. It also captured more dollars, with the extra review work. Our other risk was segment coverage. At the frozen five-percent probability cutoff, recall was 65.1% overall and 43.8% for product W payments missing both identity and device type. That’s one diagnostic slice on one test month.

**Mohit (0:22)**

This is why our pilot recommendation uses a fixed number of slots and monitors that missing-data group. We’d ask the client to agree on staffing and acceptable false alerts before comparing the two queues. Orator, show us the analyst’s workflow.

**Cue** Keep the one-percent staffing experiment separate from the five-percent coverage diagnostic.

## Slides 10–12 · Demo and pilot · Orator + Leo · 2:30

### Slide 10 · What the analyst sees · 1:20

**Orator (1:10)**

I’ll open the sample queue and give the analyst one review slot. When I switch from fraud probability to expected loss, watch which payment moves to the top. The public app uses synthetic examples and archived aggregate results. The local scoring app runs the actual frozen XGBoost model. It calibrates the risk score and turns it into an expected-loss estimate. Here, the estimate clears the cutoff. The reasons underneath use TreeSHAP to show contributions to the model’s score. Finally, the batch export gives the analyst a ranked CSV with the model and policy identifiers.

**Leo (0:10)**

The example inputs are synthetic. The monthly policy comparison comes from the held-out data.

**Cue** Use the screen-change pauses. The 63-second recording replaces Orator’s live walkthrough if needed. If it stalls, use slide 14 and then go to slide 11.

### Slide 11 · Pilot decision for the fraud team · 0:50

**Orator (0:40)**

We’d ask the fraud team for a fixed number of daily review slots and a fresh labeled evaluation period. Run both rankings at the same capacity. Track fraud dollars and cases in the queue, legitimate alerts, and time spent per review. Monitor the missing-identity slice as a separate check. Before going live, agree on the improvement in dollars that would justify the policy and the level of false alerts the team can tolerate.

**Leo (0:10)**

Then use measured intervention rates and actual costs to decide whether the policy is worth expanding.

**Cue** End with the decision you want the client to make about the pilot.

### Slide 12 · Thank you · 0:20

**Orator (0:13)**

Thank you to our challenge advisor Debasmita Das, our coach Harshini Donepudi, and Break Through Tech for supporting Banking 1A.

**Leo (0:07)**

We’re happy to take questions about the model or the review policy.

**Cue** Leave slide 12 up. Use slides 13–15 for questions.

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
