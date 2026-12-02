# Banking 1A Presentation Script

Use with [Banking 1A Final Presentation](banking-1a-final.pptx). Plan for about 9–11 minutes, including the live demo. The script gives the five presenters individual speaking parts and a shared team introduction. Adjust speaking times at rehearsal.

## Slide 1 · One review slot · Mohit

> “Good afternoon. We’re Banking 1A from Break Through Tech AI Studio, working with Mastercard on online payment fraud. Suppose we can review one payment out of every hundred. Which one should go to the analyst first?”

Pause before advancing. The audience will see the actual choice on slide 4.

## Slide 2 · Who built Banking 1A · Everyone

Mohit introduces the team, then each presenter takes one line.

- **Mohit** — “I’m Mohit Unecha. I worked on the business objective, tuned XGBoost, and calibrated the thresholds and review costs.”
- **Refilwe** — “I’m Refilwe Pitso. I built shared evaluation metrics and worked on fraud-dollar capture and drift analysis.”
- **Emily** — “I’m Emily Silkina. I worked on exploratory analysis, customer history features, and error analysis.”
- **Leo** — “I’m Leonel Andrade. I built the dataset and chronological splits, tuned CatBoost, and worked on the ensemble and blind evaluation.”
- **Orator** — “I’m Orator Murambiwa. I worked on feature engineering and model comparisons, and built the SHAP explanations, scoring API, and dashboard.”

Mohit closes the introductions with “Faizah contributed missingness and categorical analysis, and Nicholas helped build the experiment registry and module contracts.”

## Slide 3 · Project overview · Refilwe

> “We built three connected pieces. First, a model ranks online payments for fraud risk. Second, a review policy decides which payments fit a daily analyst budget. Third, the dashboard explains each model decision and lets the analyst export the selected queue. The workbench on the right lets us examine the real blind-test results and try out the workflow.”

## Slide 4 · Probability versus exposure · Mohit

> “Suppose these two payments are competing for one slot. The forty-five dollar payment has the higher assigned fraud probability. The six hundred twenty dollar payment has the greater expected loss. Once we multiply the fraud probability by the payment amount plus our assumed chargeback fee, the larger payment moves to the front. The choice depends on what the analyst team is trying to capture.”

The probabilities are synthetic. The project used a $20 chargeback-fee assumption.

## Slide 5 · Chronological evaluation · Leo

> “We joined the transaction and identity tables from IEEE-CIS. Then we trained on the first 420,066 payments, tuned and calibrated on the next 85,044, and evaluated the frozen model on the last 85,430. The frozen model’s average precision fell from 0.680 on validation to 0.588 on the blind month. That is the performance we use when discussing later payments.”

Training alone supplies the frequency and category mappings. The audit slide covers the earlier untuned baseline.

## Slide 6 · Matched review capacity · Refilwe

> “Both rankings got exactly 868 reviews over the blind month. Expected loss captured 39.2 percent of fraud dollars, while fraud probability captured 16.0 percent. When we count fraud cases or the share of alerts that are correct, probability does better. Holding the number of reviews fixed makes that trade-off visible.”

Point to both bars, then to the case recall and alert precision beneath them. The daily 1% quota was rounded up, so the realized monthly share was 1.02%.

## Slide 7 · Cutoff drift · Emily

> “A fixed cutoff behaves differently from a fixed workload. The validation cutoff of one hundred seven dollars and seventy-four cents flagged 953 payments in the blind month. That is 85 more reviews, and it caught 44.1 percent of the dollars. The review share also rose from 0.95 percent in week one to 1.30 percent in week four. A cutoff’s staffing demand moves with the data.”

## Slide 8 · Model comparison graph · Leo, then Orator

**Leo**

> “On the full chronological validation split, tuned XGBoost led at 0.682 average precision. LightGBM and CatBoost came close. Average precision works well here because fraud is rare and we care about the order at the top of the queue.”

**Orator**

> “The tabular neural network and transformer both trailed the tuned trees in this experiment. The chart uses the same validation window for all models. Next we asked whether combining the best trees would improve the business result.”

## Slide 9 · Final model choice · Leo

> “The stack did improve average precision by about 0.021 on the later half of validation. When we checked the 1 percent savings comparison, every bootstrap interval included zero. We went with the simpler tuned XGBoost. The past-only history proxy also reduced average precision, so those features did not enter the final configuration.”

The model graph uses full validation. The stack was fitted on the first half and compared on the second half.

## Slide 10 · Error analysis · Emily

> “The model has a clear weak segment. At the frozen 5 percent probability cutoff, it caught 65.1 percent of fraud cases overall, and 43.8 percent for product W payments that had neither identity records nor device type. This group accounted for about 78 percent of blind payments. That makes it a priority to monitor in the next evaluation.”

This is a descriptive overlap. The frozen 5% probability cutoff and primary 1% expected-loss queue are different policies.

## Slide 11 · Working demo · Orator

> “Here’s the decision workflow. These policy results come from the archived blind test. The payment examples are synthetic, and this scoring tab calls our actual frozen model.”

1. Open **Review policy** and show **1% / Fixed daily count**. Switch to **Frozen cutoff** to show the workload difference.
2. Open **Sample queue**. Toggle the ranking with one review slot and read the first payment ID under each setting.
3. Open **Transaction scoring** and score **Sample 2**. Point to **4.41%** calibrated probability, **$133.14** expected loss, **$107.74** cutoff, and one TreeSHAP reason.
4. If time allows, upload the synthetic CSV in **Batch scoring** and download the selected review queue. Mention that the export records the model, ranking and cutoff.

Keep the [narrated video](../demo/banking-1a-demo.mp4) open as a fallback. [Local setup and demo steps](../dashboard.md)

## Slide 12 · Pilot and close · Mohit

> “If the goal is fraud dollars, our proposal is a capacity-limited expected-loss pilot on a fresh labeled period. We would measure actual review costs and loss prevention, track both dollars and customer friction, and watch the missing-identity segment. Thank you to our advisor Debasmita Das, our coach Harshini Donepudi, Break Through Tech, and the whole Banking 1A team. We’re happy to take questions.”

## Slide 13 · Audit appendix · Leo

Use this in Q&A. The final seed-42 model was frozen before its one blind scoring run. A separate untuned baseline scored the blind month earlier. The final calibration and cutoffs came from validation. The serving export reproduced the committed validation deciles and all four operating points. Modeled net savings depend on the $5 review cost, $20 chargeback fee and review-prevents-loss assumption.

[Final report](final-project-report.md) · [Blind-test provenance](../blind_test_results.md) · [Operating points](../operating_points.md)
