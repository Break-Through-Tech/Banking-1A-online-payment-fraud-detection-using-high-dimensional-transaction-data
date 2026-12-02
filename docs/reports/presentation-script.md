# Banking 1A Speaker Script

Plan for 10–12 minutes. Present slides **1–15**, then jump to **19** to thank the audience. Keep **16–18** handy for questions and the offline demo. Words under each slide are written to say out loud. The **Cue** lines are for the presenters.

[Live demo](https://banking-1a-review.streamlit.app/) · [Download the recording](https://raw.githubusercontent.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/c0ce0d01676fe84df06561b6f0f24925dcb4c40f/docs/demo/banking-1a-demo.mp4) · [Speaker Q&A](speaker-qa.md) · [Final report](final-project-report.md)

## Slide 1 · One review slot · Mohit

“Hi, we’re Banking 1A. Imagine you’re an analyst and you only have time to check one payment. How do you pick which one goes first?”

**Cue** Pause, then advance to the team slide. Come back to the question on slide 7.

## Slide 2 · Team introductions · Everyone

- **Mohit** “I’m Mohit. I worked on the business goal, tuned XGBoost, and tested the review thresholds and costs.”
- **Refilwe** “I’m Refilwe. I built shared evaluation metrics and looked at which rankings caught more fraud dollars.”
- **Emily** “I’m Emily. I explored the data, worked on customer-history features, and looked at which payments we missed.”
- **Leo** “I’m Leo. I built the dataset and time splits and worked on CatBoost, model comparisons, and the blind evaluation.”
- **Orator** “I’m Orator. I worked on features and model comparisons and built the explanations, scoring API, and dashboard.”

**Cue** Mohit can thank Faizah and Nicholas for their contributions, then hand off to Refilwe.

## Slide 3 · What we built · Refilwe

“We built a tool that ranks payments for review. The model gives us a fraud score. The review policy turns those scores into a queue that fits the team’s workload. The dashboard shows why a payment was flagged, and the local version lets an analyst export the queue.”

**Cue** Point to the dashboard preview. Hand off to Leo for the milestones.

## Slide 4 · September · Leo, then Refilwe

**Leo** “In September we joined the transaction and identity data and split it in time order, so we could test on later payments.”

**Refilwe** “Then we explored the data and ran baseline models. That gave everyone the same starting point.”

## Slide 5 · October · Mohit, then Orator

**Mohit** “In October we tuned boosted trees and tested which features helped. We also checked how the scores translated into a workable review queue.”

**Orator** “We tested a neural baseline and looked at what the models were using to make their predictions.”

## Slide 6 · November–December · Emily, then Orator

**Emily** “We locked the final XGBoost setup and tested it on a later month. We looked at how the workload changed and which types of fraud were still slipping through.”

**Orator** “We also built the scoring API and dashboard so someone could try the review process.”

## Slide 7 · Two payments, one slot · Mohit

“The smaller payment looks more suspicious. The larger payment has more money at stake. If our goal is to catch as many fraud cases as possible, we might check the smaller one first. If our goal is fraud dollars, the larger payment moves to the top.”

**Cue** Point to the two example payments. If asked, the expected-loss calculation multiplies the fraud probability by the amount plus an assumed chargeback fee.

## Slide 8 · The later test window · Leo

“We trained on early payments, tuned and calibrated on the next block, then tested the locked model on the final month. The score dropped on that later data. That later result is the one we use to discuss how the model held up.”

**Cue** Point to the time split. Keep sample counts and model scores on screen.

## Slide 9 · Same review capacity · Refilwe

“We gave both rankings the same 868 reviews. Expected loss put 39.2% of the fraud dollars in the queue. Probability ranking put 16% in the queue, but it caught more individual fraud cases and generated fewer false alarms. The right choice depends on what the fraud team is trying to improve.”

**Cue** Point to the bars first. Then point to case recall and precision.

## Slide 10 · Staffing and cutoff drift · Emily

“A fixed cutoff can send the team more work than it planned for. Our cutoff added 85 reviews over the month. It caught more dollars, but that came with extra workload.”

**Cue** Use the weekly rates on the slide if someone asks how much the workload moved.

## Slide 11 · Model comparison · Leo, then Orator

**Leo** “Tuned XGBoost led on validation. LightGBM and CatBoost were close.”

**Orator** “The neural models trailed the tuned trees here. We then asked whether combining the strongest trees would actually help the review team.”

## Slide 12 · Why we chose XGBoost · Leo

“The stack improved the ranking score, but we couldn’t establish that it improved savings at our target workload. We kept the single XGBoost model. The extra history features also failed to improve the result.”

**Cue** The benchmark used full validation. The stack comparison used the later half of validation.

## Slide 13 · What the model missed · Emily

“One large group was harder to catch. For product W payments missing both identity and device information, the model picked up fewer fraud cases than it did overall. That’s a segment we’d track closely in a pilot.”

**Cue** These recall results use the frozen probability cutoff for the 5% validation target. The headline dollar comparison uses the matched 1% review budget.

## Slide 14 · Demo · Orator

“Let’s try the two rankings with one review slot. Watch which payment moves to the top.”

1. Open **Sample queue**. Switch from **Fraud probability** to **Expected loss** with one slot.
2. Open **Review policy**. Point out the matched workload, then switch to **Frozen cutoff** to show the staffing change.
3. In the **local** app, score **Sample 2** and point out one reason it was flagged. Show the ranked CSV if time allows.

**Cue** The public app uses archived results and example payments. Use its **Demo video** tab to show local scoring and export. If the app and video both stall, jump to **17** and return to **15** afterward.

## Slide 15 · What we'd test next · Mohit

“If the goal is to protect more dollars, we’d pilot the expected-loss queue with a fixed daily workload. We’d track fraud dollars, false alarms, real review costs, and how often analysts can stop the loss.”

**Cue** Jump to **slide 19** for the close.

## Slide 16 · Evaluation audit · Leo

Use during Q&A. The final seed-42 model and its policy were fixed before the final blind scoring run. An earlier untuned baseline had accessed the same month. The cost savings on the slide are modeled using stated assumptions.

## Slide 17 · Offline demo · Orator

“Here’s a saved run using an example payment. The model flagged it when expected loss passed the cutoff. The reasons are underneath. On the right, you can see the queue an analyst can export.”

**Cue** Point to the decision, reasons, and CSV control. Return to **slide 15**.

## Slide 18 · Questions by speaker · Everyone

**Mohit** Costs and pilot design · **Refilwe** Metrics · **Emily** Drift and the weak segment · **Leo** Model choice and evidence · **Orator** Scoring, explanations and CSV export.

## Slide 19 · Thank you · Mohit

“Thank you to our challenge advisor Debasmita Das, our AI Studio coach Harshini Donepudi, and Break Through Tech. Thanks for being here. We’d love to hear your questions.”

**Cue** Leave this slide up during Q&A. Use slides 16–18 only when they help answer a question.
