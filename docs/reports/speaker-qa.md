# Banking 1A Speaker Q&A and Demo Backup

## If the app or video stalls

Orator can switch to the backup slide after one retry. Read the short line below, show the screenshot on slide 18, then return to slide 15. Advance to slide 16 to close.

> “I’ll use the saved example from the frozen model. The input is synthetic. It received a calibrated fraud probability of 4.41% and $133.14 expected loss. That clears the frozen $107.74 cutoff. The screenshot also shows the TreeSHAP reasons and the analyst queue. In the actual test comparison, both rankings received 868 reviews. Expected loss captured 39.2% of fraud dollars, and fraud probability captured 16.0%.”

Before presenting, save the PowerPoint and the [direct MP4 download](https://raw.githubusercontent.com/Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/f252238630934ee34833a31fb0e1658efeddff5d/docs/demo/banking-1a-demo.mp4) on the presenting laptop. Open the MP4 in QuickTime or VLC and test the room audio. The video runs about 63 seconds. The [transcript](../demo/transcript.md) covers the same walkthrough.

## Questions by speaker

### Mohit · Slides 5, 7 and 15

**Why rank by expected loss?**

When the objective is fraud dollars, value matters along with risk. We multiply calibrated fraud probability by (payment amount + the assumed $20 chargeback fee). A smaller chance of losing a large amount can warrant the scarce review slot.

**Did the team save $183,543?**

That is modeled net savings for the 868-review expected-loss queue. It assumes $5 per review, a $20 chargeback fee, and full prevention of each reviewed fraud. A pilot needs measured reviewer time, actual fees and a prevention rate. [Operating points](../operating_points.md)

**What would you do first in production?**

Run a monitored pilot on a fresh labeled period. Agree on staffing, count and dollar goals, customer friction and chargeback economics. Use the daily quota for analyst triage after a scoring window. An instant transaction decision needs its own workflow and latency validation.

### Refilwe · Slides 3, 4 and 9

**How can the dollar policy catch fewer fraud cases and still do better?**

It prioritized larger losses. With the same 868 reviews, expected loss caught 39.2% of dollars and 14.7% of cases. Probability caught 16.0% of dollars and 25.0% of cases. Alert precision was 50.6% versus 86.3%. Precision means the share of the reviewed payments that were fraud. Dollar capture divides captured labeled fraud dollars by all labeled fraud dollars in the blind month. [Matched-queue report](../operating_points.md)

**Why is the 1% review budget reported as 1.02%?**

We rounded each day's fixed quota up to a whole payment. Both rankings used that same quota and therefore the same 868 reviews over 85,430 payments.

**What does 0.588 AUPRC mean?**

Average precision summarizes ranking quality across precision–recall operating points. It is separate from the case recall and dollar capture at one staffing budget. The blind window had 3.50% fraud, the approximate average-precision baseline for a random ranking. [Blind test](../blind_test_results.md)

### Emily · Slides 6, 10 and 13

**Why cite 39.2% instead of 44.1%?**

The 39.2% result used 868 slots at matched capacity. The frozen cutoff at $107.74 used 953 reviews and captured 44.1%. Its realized rate was 1.12%, and its weekly rate moved from 0.95% in week one to 1.30% in week four. The extra 85 reviews matter for the comparison.

**What is the weak segment, and is that a fairness finding?**

At the probability cutoff fitted to the 5% validation target, blind-test recall was 65.1% overall and 43.8% for product W payments without identity or device type. The cutoff reviewed 5.76% of blind-test payments. The overlap counted 66,743 payments. This is an observed performance gap in one dataset. The data do not establish causes or provide demographic evidence for a fairness claim. [Segment analysis](../robustness_by_segment.md)

### Leo · Slides 4, 8, 11, 12 and 17

**How did you prevent leakage? Was the blind set always sealed?**

We split chronologically and fitted encoders and frequency mappings on training rows. The final XGBoost model, calibration, and cutoffs were fixed before its one final blind scoring run. A separate untuned baseline accessed the blind month earlier. That prior access is disclosed. Its outputs were not used to tune the final model or policy. [Scoring provenance](../blind_test_results.md)

**Why do slides show both 0.682 and 0.680 on validation?**

0.682 is the tuned XGBoost mean across three seeds on the full validation window. 0.680 is the frozen seed-42 model's validation score before it reached 0.588 on the blind month.

**Why didn't you pick the stack?**

The stack added about 0.021 AUPRC on the later half of validation and showed about $6,100 higher modeled savings over 15 days on average. The paired 95% savings intervals still crossed zero in all three seed runs at the primary 1% workload. The predeclared decision kept one tuned XGBoost model. The stack was evaluated on validation. [Model comparison](../final_model_comparison.md)

### Orator · Slides 5, 6, 11, 14 and 18

**Does the shareable demo run the XGBoost model live?**

The shareable Streamlit edition uses aggregate archived results and a synthetic queue. The local transaction-scoring demo serves the real frozen XGBoost model through FastAPI, using synthetic requests. The recording shows the local model and its ranked CSV export. [Demo setup](../dashboard.md) · [Cloud edition](../streamlit_deploy.md)

**What can SHAP tell us?**

TreeSHAP attributes how features shifted this model’s raw score. The dashboard groups selected contributions into readable reasons. Treat them as model explanations rather than causes or proof of fraud. Anonymized inputs limit interpretation. [SHAP reason codes](../shap_reason_codes.md)

**What happens if the batch changes halfway through?**

The dashboard retains the scoring results and flags mixed or incomplete batches. It exports a ranked analyst queue only for a complete batch scored under one consistent model and policy. Each queue export records the ranking, model ID and cutoff.

## If a question goes beyond the evidence

State the scope of the result, say what measurement would answer the question, and offer to point the team to the source after the talk. An example is: “That would need a later labeled period and real review costs. Our comparison uses one blind month and the documented cost assumptions.”
