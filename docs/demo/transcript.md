# Banking 1A Demo Transcript

The walkthrough opens with the public Streamlit demo and then shows the local frozen XGBoost API. The payments in the sample queue and scoring demonstration are synthetic. The policy results are archived IEEE-CIS blind-test aggregates. Narration uses the [Piper LJSpeech voice](https://huggingface.co/rhasspy/piper-voices/raw/main/en/en_US/ljspeech/high/MODEL_CARD).

## 1. Same budget, different outcomes

This is the Banking One A fraud review dashboard. The public demo opens on archived blind-month results. Both ranking methods got the same eight hundred sixty-eight review slots. Expected loss captured thirty-nine point two percent of fraud dollars. Probability ranking captured sixteen percent.

## 2. A frozen cutoff changes the workload

Switch the queue policy to the frozen cutoff. It flags nine hundred fifty-three payments and captures forty-four point one percent of fraud dollars. That required eighty-five extra reviews. Compare ranking methods at a matched workload when staffing is fixed.

## 3. Rank a sample queue by expected loss

Here is an illustrative queue with one review slot. Ranking by expected loss puts the six hundred twenty dollar payment first.

## 4. Compare the decision under fraud probability

Now rank by fraud probability. The forty-five dollar payment moves into the first slot. The right ranking depends on which outcome the analyst team wants.

## 5. Run the frozen model on a synthetic request

The local dashboard calls the actual frozen X G Boost model. This synthetic payment gets a calibrated probability of four point four one percent. Its expected loss is one hundred thirty-three dollars and fourteen cents. That clears the fixed cutoff of one hundred seven dollars and seventy-four cents. The Tree Shap reasons show which signals raised the model score.

## 6. Export the ranked review queue

The local batch flow builds a review queue sized for the analyst team. Download the selected payments with the ranking, model identifier, and cutoff. The public dashboard and this recording are available without the local model bundle.
