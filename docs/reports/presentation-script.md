# Banking 1A Presentation Script

Use with [Banking 1A Final Presentation](banking-1a-final.pptx). Plan for about 10–12 minutes, including the live demo. The script gives the five presenters individual speaking parts and a shared team introduction. Adjust speaking times at rehearsal.

## Slide 1 · One review slot · Mohit

> “Good afternoon. We’re Banking 1A from Break Through Tech AI Studio, working with Mastercard on online payment fraud. Suppose we can review one payment out of every hundred. Which one should go to the analyst first?”

Pause before advancing. The audience will see the actual choice on slide 7.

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

## Slide 4 · Milestone 1: September · Leo and Refilwe

> “First we built the foundation. We joined the transaction and identity data, explored missingness and time drift, and froze a chronological split. We measured baselines on the same validation rows. From the start, we judged the queue by a fixed analyst workload and the fraud dollars it could capture.”

[September milestone report](milestone1_eda_and_baselines.pdf) · [Business objective](../business_objective.md)

## Slide 5 · Milestone 2: October · Mohit and Orator

> “October was about finding a stronger model and making its decisions usable. We built on the feature set used in the September baseline, tuned boosted trees, tested tabular deep learning, and used SHAP to identify what drove scores. We also calibrated probabilities and translated them into review policies for a 1 percent or 5 percent workload.”

[October progress report](progress_report_oct2026.pdf) · [Milestone review](../october_milestone_review.md)

## Slide 6 · Milestone 3: November–December · Emily and Orator

> “We finished model selection, froze the final XGBoost configuration and scoring policy, and ran the final evaluation on the blind month. This milestone also included drift and segment checks and the development of the API and review dashboard. The next slides explain what the final queue did with the same review capacity.”

[Blind-test report](../blind_test_results.md) · [Demo setup](../dashboard.md)

## Slide 7 · Probability versus exposure · Mohit

> “Suppose these two payments are competing for one slot. The forty-five dollar payment has the higher assigned fraud probability. The six hundred twenty dollar payment has the greater expected loss. We add the chargeback fee to the payment amount, then multiply that total by fraud probability. That puts the larger payment first. The choice depends on what the analyst team is trying to capture.”

The probabilities are synthetic. The project used a $20 chargeback-fee assumption.

## Slide 8 · Chronological evaluation · Leo

> “We joined the transaction and identity tables from IEEE-CIS. Then we trained on the first 420,066 payments, tuned and calibrated on the next 85,044, and evaluated the frozen model on the last 85,430. The frozen model’s average precision fell from 0.680 on validation to 0.588 on the blind month. That is the performance we use when discussing later payments.”

Training alone supplies the frequency and category mappings. The audit slide covers the earlier untuned baseline.

## Slide 9 · Matched review capacity · Refilwe

> “Both rankings got exactly 868 reviews over the blind month. Expected loss captured 39.2 percent of fraud dollars, while fraud probability captured 16.0 percent. When we count fraud cases or the share of alerts that are correct, probability does better. Holding the number of reviews fixed makes that trade-off visible.”

Point to both bars, then to the case recall and alert precision beneath them. The daily 1% quota was rounded up, so the realized monthly share was 1.02%.

## Slide 10 · Cutoff drift · Emily

> “A fixed cutoff behaves differently from a fixed workload. The validation cutoff of one hundred seven dollars and seventy-four cents flagged 953 payments in the blind month. That is 85 more reviews, and it caught 44.1 percent of the dollars. The review share also rose from 0.95 percent in week one to 1.30 percent in week four. A cutoff’s staffing demand moves with the data.”

## Slide 11 · Model comparison graph · Leo, then Orator

**Leo**

> “On the full chronological validation split, tuned XGBoost led at 0.682 average precision. LightGBM and CatBoost came close. Average precision summarizes the precision–recall trade-off across thresholds when fraud is rare.”

**Orator**

> “The tabular neural network and transformer both trailed the tuned trees in this experiment. The chart uses the same validation window for all models. Next we asked whether combining the best trees would improve the business result.”

## Slide 12 · Final model choice · Leo

> “The stack did improve average precision by about 0.021 on the later half of validation. When we checked the 1 percent savings comparison, every bootstrap interval included zero. We went with the simpler tuned XGBoost. The past-only history proxy also reduced average precision, so those features did not enter the final configuration.”

The model graph uses full validation. The stack was fitted on the first half and compared on the second half.

## Slide 13 · Error analysis · Emily

> “The model has a clear weak segment. At the frozen 5 percent probability cutoff, it caught 65.1 percent of fraud cases overall, and 43.8 percent for product W payments that had neither identity records nor device type. This group accounted for about 78 percent of blind payments. That makes it a priority to monitor in the next evaluation.”

This is a descriptive overlap. The frozen 5% probability cutoff and primary 1% expected-loss queue are different policies.

## Slide 14 · Working demo · Orator

> “These policy results come from the archived blind test, and the payment examples are synthetic. We’ll start with how the review queue changes, then show what the frozen model returned for one payment.”

1. Open **Review policy** and show **1% / Fixed daily count**. Switch to **Frozen cutoff** to show the workload difference.
2. Open **Sample queue**. Toggle the ranking with one review slot and read the first payment ID under each setting.
3. In the **local** dashboard, open **Transaction scoring** and score **Sample 2**. Point to **4.41%** calibrated probability, **$133.14** expected loss, **$107.74** cutoff, and one TreeSHAP reason.
4. If time allows, upload the synthetic CSV in **Batch scoring** and download the selected review queue. Mention that the export records the model, ranking and cutoff.

The hosted Streamlit edition supports steps 1 and 2. Use the recording or slide 17 for the local scoring and export portion if the local dashboard is unavailable.

Download the [narrated video](https://raw.githubusercontent.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/64bd50ccf3e4b84fc3c3fdbfdac4aa9347649ec3/docs/demo/banking-1a-demo.mp4) before presenting. If neither the app nor video loads, go to slide 17, use the offline talk track, and return to slide 15. [Local setup and demo steps](../dashboard.md)

## Slide 15 · Pilot and close · Mohit

> “If the goal is fraud dollars, our proposal is a capacity-limited expected-loss pilot on a fresh labeled period. We would measure actual review costs and loss prevention, track both dollars and customer friction, and watch the missing-identity segment. Thank you to our advisor Debasmita Das, our coach Harshini Donepudi, Break Through Tech, and the whole Banking 1A team. We’re happy to take questions.”

## Slide 16 · Audit appendix · Leo

Use this in Q&A. The final seed-42 model was frozen before its one blind scoring run. A separate untuned baseline scored the blind month earlier. The final calibration and cutoffs came from validation. The serving export reproduced the committed validation deciles and all four operating points. Modeled net savings depend on the $5 review cost, $20 chargeback fee and review-prevents-loss assumption.

[Final report](final-project-report.md) · [Blind-test provenance](../blind_test_results.md) · [Operating points](../operating_points.md)

## Slide 17 · Offline demo · Orator

> “I’ll use the saved example from the frozen model. This synthetic payment received a calibrated probability of 4.41% and expected loss of $133.14, enough to cross our $107.74 cutoff. The model’s reasons are shown below. At the same 868 reviews on the blind month, the expected-loss ranking captured 39.2% of fraud dollars, compared with 16.0% for probability ranking.”

Point to the score card and the reason codes. Then return to slide 15 for Mohit to close.

## Slide 18 · Question guide · All speakers

Use [Speaker Q&A](speaker-qa.md) for short answers by owner. Refilwe handles metric denominators, Emily handles drift and the weak segment, Leo handles model selection and provenance, Mohit handles costs and pilot design, and Orator handles the scoring, explanations and export.
